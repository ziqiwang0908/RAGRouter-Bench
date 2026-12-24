from contextlib import asynccontextmanager

from fastapi import FastAPI
from openai import AsyncOpenAI

from app.api.v1.routes import router as v1_router
from app.core.config import settings
from app.core.database import Base, engine
from app.services.indexing.qdrant_adapter import LocalEmbedder, QdrantVectorStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    store = QdrantVectorStore()
    await store.ensure_collection()

    embedder = LocalEmbedder(model_name=settings.EMBEDDING_MODEL)
    llm_client = AsyncOpenAI(
        api_key=settings.active_llm_api_key or None,
        base_url=settings.LLM_BASE_URL,
    )

    app.state.vector_store = store
    app.state.embedder = embedder
    app.state.llm_client = llm_client

    try:
        yield
    finally:
        await llm_client.close()
        await store.aclose()
        await engine.dispose()


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)
app.include_router(v1_router, prefix=settings.API_V1_PREFIX)


@app.get("/health")
async def health():
    return {"status": "ok"}