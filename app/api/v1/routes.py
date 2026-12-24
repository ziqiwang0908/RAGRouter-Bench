import uuid
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from openai import AsyncOpenAI
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.models.rag import RetrievalRun
from app.schemas.chunking import ChunkingConfig, ChunkingStrategy
from app.services.indexing.qdrant_adapter import LocalEmbedder, QdrantVectorStore
from app.services.pipeline import ingest_and_index_file
from app.services.retrieval.naive_and_llm import LLMDirectRetriever, NaiveRAGRetriever

router = APIRouter(prefix="/v1", tags=["RAG"])


class QueryRequest(BaseModel):
    query: str
    method: Literal["llm_direct", "naive_rag"] = "naive_rag"
    corpus_id: Optional[str] = None
    top_k: int = 5
    model: Optional[str] = None


def get_llm_client(request: Request) -> AsyncOpenAI:
    client = getattr(request.app.state, "llm_client", None)
    if client is not None:
        return client
    return AsyncOpenAI(
        api_key=settings.active_llm_api_key or None,
        base_url=settings.LLM_BASE_URL,
    )


def get_vector_store(request: Request) -> QdrantVectorStore:
    store = getattr(request.app.state, "vector_store", None)
    if store is not None:
        return store
    return QdrantVectorStore()


def get_embedder(request: Request) -> LocalEmbedder:
    embedder = getattr(request.app.state, "embedder", None)
    if embedder is not None:
        return embedder
    return LocalEmbedder(model_name=settings.EMBEDDING_MODEL)


@router.post("/ingest")
async def ingest_endpoint(
    request: Request,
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
    client = get_llm_client(request)
    store = get_vector_store(request)
    embedder = get_embedder(request)

    owns_client = not hasattr(request.app.state, "llm_client")
    owns_store = not hasattr(request.app.state, "vector_store")

    try:
        return await ingest_and_index_file(
            db=db,
            llm_client=client,
            vector_store=store,
            embedder=embedder,
            file=file,
            corpus_name=corpus_name,
            config=config,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if owns_client:
            await client.close()
        if owns_store:
            await store.aclose()


@router.post("/query")
async def query_endpoint(
    request: Request,
    req: QueryRequest,
    db: AsyncSession = Depends(get_db),
):
    model_name = req.model or settings.LLM_MODEL
    client = get_llm_client(request)
    store = get_vector_store(request)
    embedder = get_embedder(request)

    owns_client = not hasattr(request.app.state, "llm_client")
    owns_store = not hasattr(request.app.state, "vector_store")

    try:
        if req.method == "llm_direct":
            retriever = LLMDirectRetriever(client=client, model=model_name)
            resp = await retriever.run(query=req.query)
        else:
            if not req.corpus_id:
                raise HTTPException(status_code=400, detail="corpus_id is required for naive_rag.")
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
        if owns_client:
            await client.close()
        if owns_store:
            await store.aclose()