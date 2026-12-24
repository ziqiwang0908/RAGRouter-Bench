import tempfile
from pathlib import Path
from typing import Literal, Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from openai import AsyncOpenAI
from pydantic import BaseModel

from app.schemas.chunking import ChunkingConfig, ChunkingStrategy
from app.services.chunking.engine import ChunkerFactory
from app.services.ingestion.parsers import get_parser
from app.services.retrieval.naive_and_llm import LLMDirectRetriever, NaiveRAGRetriever

router = APIRouter(prefix="/rag", tags=["Chunking & Naive RAG"])


class QueryRequest(BaseModel):
    query: str
    method: Literal["llm_direct", "naive_rag"] = "llm_direct"
    corpus_id: Optional[str] = None
    top_k: int = 5
    model: str = "gpt-4o-mini"


@router.post("/preview-chunks")
async def preview_chunks(
    file: UploadFile = File(...),
    strategy: ChunkingStrategy = Form(ChunkingStrategy.RECURSIVE),
    chunk_size: int = Form(512),
    chunk_overlap: int = Form(64),
):
    suffix = Path(file.filename or "upload.json").suffix.lower()
    if suffix not in {".pdf", ".json"}:
        raise HTTPException(status_code=400, detail="Only .pdf and .json files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        docs = get_parser(tmp_path).parse(tmp_path)
        config = ChunkingConfig(
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunker = ChunkerFactory.create(config)
        chunks = [ch for doc in docs for ch in chunker.chunk_document(doc)]

        return {
            "documents_parsed": len(docs),
            "chunks_created": len(chunks),
            "sample_chunks": [c.model_dump() for c in chunks[:5]],
        }
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/query")
async def run_query(req: QueryRequest):
    client = AsyncOpenAI()  # يقرأ OPENAI_API_KEY أو اضبط base_url لـ DeepSeek/OpenAI-compatible

    if req.method == "llm_direct":
        retriever = LLMDirectRetriever(client=client, model=req.model)
        result = await retriever.run(query=req.query)
        return result.__dict__

    # في وضع naive_rag اربط embedder و vector_store (مثلاً Qdrant) هنا
    raise HTTPException(
        status_code=501,
        detail="Wire EmbedderProtocol and VectorStoreProtocol (e.g., Qdrant) to enable naive_rag.",
    )