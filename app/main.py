from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.v1.routes import router as v1_router
from app.core.config import settings
from app.core.database import Base, engine
from app.services.indexing.qdrant_adapter import QdrantVectorStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    # للتجربة السريعة؛ في الإنتاج اعتمد Alembic migrations
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    store = QdrantVectorStore()
    try:
        await store.ensure_collection()
    finally:
        await store.client.close()

    yield
    await engine.dispose()


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)
app.include_router(v1_router, prefix=settings.API_V1_PREFIX)


@app.get("/health")
async def health():
    return {"status": "ok"}