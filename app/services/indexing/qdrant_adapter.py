import asyncio
import threading
import uuid
from typing import List
import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import settings
from app.schemas.chunking import ChunkRecord
from app.services.retrieval.naive_and_llm import RetrievedChunk


class LocalEmbedder:
    _model_cache: dict[str, "SentenceTransformer"] = {}
    _cache_lock = threading.Lock()

    def __init__(self, model_name: str = settings.EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        with self._cache_lock:
            if model_name not in self._model_cache:
                self._model_cache[model_name] = SentenceTransformer(model_name)
            self.model = self._model_cache[model_name]

        dim = self.model.get_sentence_embedding_dimension()
        self.dim = int(dim) if dim is not None else settings.EMBEDDING_DIM

    def embed_texts_sync(
        self, texts: List[str], batch_size: int = settings.EMBEDDING_BATCH_SIZE
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    async def embed_texts(
        self, texts: List[str], batch_size: int = settings.EMBEDDING_BATCH_SIZE
    ) -> np.ndarray:
        return await asyncio.to_thread(self.embed_texts_sync, texts, batch_size)

    async def embed_query(self, text: str) -> List[float]:
        vec = await asyncio.to_thread(self.embed_texts_sync, [text], 1)
        return vec[0].tolist()


class QdrantVectorStore:
    def __init__(
        self,
        url: str = settings.QDRANT_URL,
        collection_name: str = settings.QDRANT_COLLECTION,
        vector_size: int = settings.EMBEDDING_DIM,
    ):
        self.client = AsyncQdrantClient(url=url)
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._collection_ready = False
        self._init_lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self.client.close()

    async def ensure_collection(self) -> None:
        if self._collection_ready:
            return
        async with self._init_lock:
            if self._collection_ready:
                return
            exists = await self.client.collection_exists(self.collection_name)
            if not exists:
                await self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
                )
            self._collection_ready = True

    async def upsert_chunks(
        self, corpus_id: str, chunks: List[ChunkRecord], vectors: np.ndarray
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors lengths must match.")

        await self.ensure_collection()

        points: List[PointStruct] = []
        for chunk, vec in zip(chunks, vectors):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{corpus_id}:{chunk.chunk_id}"))
            metadata = {
                k: v for k, v in (chunk.metadata or {}).items() if k != "parent_text"
            }
            payload = {
                "corpus_id": corpus_id,
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "parent_chunk_id": chunk.parent_chunk_id,
                "text": chunk.text,
                "parent_text": (chunk.metadata or {}).get("parent_text"),
                "metadata": metadata,
            }
            points.append(PointStruct(id=point_id, vector=vec.tolist(), payload=payload))

        for i in range(0, len(points), 256):
            await self.client.upsert(
                collection_name=self.collection_name, points=points[i : i + 256]
            )

    async def search(
        self, corpus_id: str, vector: List[float], top_k: int = 5
    ) -> List[RetrievedChunk]:
        await self.ensure_collection()
        query_filter = Filter(
            must=[FieldCondition(key="corpus_id", match=MatchValue(value=corpus_id))]
        )
        res = await self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: List[RetrievedChunk] = []
        seen_parents: set[str] = set()
        for pt in res.points:
            payload = pt.payload or {}
            parent_id = payload.get("parent_chunk_id")
            parent_text = payload.get("parent_text")

            if parent_text and parent_id:
                if parent_id in seen_parents:
                    continue
                seen_parents.add(parent_id)
                text = parent_text
            else:
                text = payload.get("text", "")

            results.append(
                RetrievedChunk(
                    chunk_id=payload.get("chunk_id", str(pt.id)),
                    doc_id=payload.get("doc_id", ""),
                    text=text,
                    score=float(pt.score or 0.0),
                    metadata=payload.get("metadata", {}),
                )
            )
        return results