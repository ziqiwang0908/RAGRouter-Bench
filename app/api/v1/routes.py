import uuid
from typing import Literal, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from openai import AsyncOpenAI
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.models.rag import RetrievalRun
from app.schemas.chunking import ChunkingConfig, ChunkingStrategy
from app.services.indexing.qdrant_adapter import OpenAIEmbedder, QdrantVectorStore
from app.services.pipeline import ingest_and_index_file
from app.services.retrieval.naive_and_llm import LLMDirectRetriever, NaiveRAGRetriever

router = APIRouter(prefix="/v1", tags=["RAG"])


class QueryRequest(BaseModel):
    query: str
    method: Literal["llm_direct", "naive_rag"] = "naive_rag"
    corpus_id: Optional[str] = None
    top_k: int = 5
    model: Optional[str] = None


def get_llm_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.OPENAI_API_KEY or None,
        base_url=settings.LLM_BASE_URL,
    )


def get_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore()


@router.post("/ingest")
async def ingest_endpoint(
    file: UploadFile = File(...),
    corpus_name: str = Form(...),
    strategy: ChunkingStrategy = Form(ChunkingStrategy.RECURSIVE),
    chunk_size: int = Form(512),
    chunk_overlap: int = Form(64),
    parent_chunk_size: int = Form(1536),
    similarity_threshold: float = Form(0.75),
    db: AsyncSession = Depends(get_db),
):
    config = ChunkingConfig(
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        parent_chunk_size=parent_chunk_size,
        similarity_threshold=similarity_threshold,
    )
    client = get_llm_client()
    store = get_vector_store()
    try:
        return await ingest_and_index_file(
            db=db,
            llm_client=client,
            vector_store=store,
            file=file,
            corpus_name=corpus_name,
            config=config,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        await client.close()


@router.post("/query")
async def query_endpoint(req: QueryRequest, db: AsyncSession = Depends(get_db)):
    model_name = req.model or settings.LLM_MODEL
    client = get_llm_client()
    store = get_vector_store()

    try:
        if req.method == "llm_direct":
            retriever = LLMDirectRetriever(client=client, model=model_name)
            resp = await retriever.run(query=req.query)
        else:
            if not req.corpus_id:
                raise HTTPException(status_code=400, detail="corpus_id is required for naive_rag.")
            embedder = OpenAIEmbedder(client=client, model=settings.EMBEDDING_MODEL)
            retriever = NaiveRAGRetriever(
                client=client,
                model=model_name,
                embedder=embedder,
                vector_store=store,
            )
            resp = await retriever.run(query=req.query, corpus_id=req.corpus_id, top_k=req.top_k)

        run_row = RetrievalRun(
            corpus_id=uuid.UUID(req.corpus_id) if req.corpus_id else None,
            method=resp.method,
            model=resp.model,
            query_text=req.query,
            answer_text=resp.answer,
            retrieved_chunk_ids=[c.chunk_id for c in resp.retrieved_chunks],
            latency_ms=resp.latency_ms,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )
        db.add(run_row)
        await db.commit()

        return {
            "run_id": str(run_row.id),
            "method": resp.method,
            "model": resp.model,
            "answer": resp.answer,
            "latency_ms": resp.latency_ms,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "retrieved_chunks": [c.__dict__ for c in resp.retrieved_chunks],
        }
    finally:
        await client.close()