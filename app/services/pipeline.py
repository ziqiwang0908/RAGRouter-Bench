import asyncio
import hashlib
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import UploadFile
from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.rag import Chunk, Corpus, Document
from app.schemas.chunking import ChunkingConfig, ChunkingStrategy, ChunkRecord
from app.services.chunking.engine import ChunkerFactory
from app.services.indexing.qdrant_adapter import LocalEmbedder, QdrantVectorStore
from app.services.ingestion.parsers import get_parser


async def ingest_and_index_file(
    *,
    db: AsyncSession,
    llm_client: Optional[AsyncOpenAI] = None,  # محفوظ للتوافق مع الواجهة السابقة
    vector_store: QdrantVectorStore,
    file: UploadFile,
    corpus_name: str,
    config: ChunkingConfig,
    embedder: Optional[LocalEmbedder] = None,
) -> dict:
    _ = llm_client  # Groq/OpenAI client يُستخدم في الاستعلام والتوليد وليس في الـ local embeddings

    suffix = Path(file.filename or "upload.json").suffix.lower()
    if suffix not in {".pdf", ".json"}:
        raise ValueError("Only .pdf and .json files are supported.")

    raw_bytes = await file.read()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    # منع إعادة الفهرسة لنفس الملف بنفس الهاش
    existing = await db.execute(select(Corpus).where(Corpus.content_hash == content_hash))
    corpus = existing.scalar_one_or_none()
    if corpus is not None:
        return {
            "corpus_id": str(corpus.id),
            "name": corpus.name,
            "deduplicated": True,
            "status": corpus.status,
        }

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        docs = await asyncio.to_thread(get_parser(tmp_path).parse, tmp_path)

        active_embedder = embedder or LocalEmbedder(model_name=settings.EMBEDDING_MODEL)
        embed_fn = (
            active_embedder.embed_texts_sync
            if config.strategy == ChunkingStrategy.SEMANTIC
            else None
        )

        chunker = ChunkerFactory.create(config=config, embed_fn=embed_fn)
        chunks_by_doc: dict[str, list[ChunkRecord]] = {}
        all_chunks: list[ChunkRecord] = []

        for doc in docs:
            doc_chunks = await asyncio.to_thread(chunker.chunk_document, doc)
            chunks_by_doc[doc.doc_id] = doc_chunks
            all_chunks.extend(doc_chunks)

        corpus = Corpus(
            id=uuid.uuid4(),
            name=corpus_name,
            content_hash=content_hash,
            source_type=suffix.lstrip("."),
            chunking_config=config.model_dump(),
            embedding_model=active_embedder.model_name,
            status="processing",
        )
        db.add(corpus)
        await db.flush()

        doc_id_map: dict[str, uuid.UUID] = {}
        for doc in docs:
            db_doc = Document(
                id=uuid.uuid4(),
                corpus_id=corpus.id,
                external_id=doc.doc_id,
                title=doc.title,
                metadata_json=doc.metadata,
            )
            db.add(db_doc)
            doc_id_map[doc.doc_id] = db_doc.id

        await db.flush()

        for doc_ext_id, doc_chunks in chunks_by_doc.items():
            db_doc_id = doc_id_map[doc_ext_id]
            for ch in doc_chunks:
                db.add(
                    Chunk(
                        id=uuid.uuid4(),
                        corpus_id=corpus.id,
                        document_id=db_doc_id,
                        external_chunk_id=ch.chunk_id,
                        chunk_index=ch.chunk_index,
                        parent_chunk_id=ch.parent_chunk_id,
                        text=ch.text,
                        token_estimate=ch.token_estimate,
                        metadata_json=ch.metadata,
                    )
                )

        if all_chunks:
            vectors = await active_embedder.embed_texts([c.text for c in all_chunks])
            await vector_store.upsert_chunks(
                corpus_id=str(corpus.id),
                chunks=all_chunks,
                vectors=vectors,
            )

        corpus.status = "ready"
        await db.commit()

        return {
            "corpus_id": str(corpus.id),
            "name": corpus.name,
            "deduplicated": False,
            "documents_count": len(docs),
            "chunks_count": len(all_chunks),
            "status": corpus.status,
        }
    except Exception:
        await db.rollback()
        raise
    finally:
        tmp_path.unlink(missing_ok=True)