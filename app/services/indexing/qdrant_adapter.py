import uuid
from typing import List
import numpy as np
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from app.core.config import settings
from app.schemas.chunking import ChunkRecord
from app.services.retrieval.naive_and_llm import RetrievedChunk


class OpenAIEmbedder:
    def __init__(self, client: AsyncOpenAI, model: str = settings.EMBEDDING_MODEL):
        self.client = client
        self.model = model

    async def embed_texts(self, texts: List[str], batch_size: int = settings.EMBEDDING_BATCH_SIZE) -> np.ndarray:
        vectors: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = await self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in resp.data)
        return np.array(vectors, dtype=np.float32)

    async def embed_query(self, text: str) -> List[float]:
        resp = await self.client.embeddings.create(model=self.model, input=[text])
        return resp.data[0].embedding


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

    async def ensure_collection(self) -> None:
        exists = await self.client.collection_exists(self.collection_name)
        if not exists:
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )

    async def upsert_chunks(self, corpus_id: str, chunks: List[ChunkRecord], vectors: np.ndarray) -> None:
        if not chunks:
            return
        await self.ensure_collection()

        points: List[PointStruct] = []
        for chunk, vec in zip(chunks, vectors):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{corpus_id}:{chunk.chunk_id}"))
            payload = {
                "corpus_id": corpus_id,
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "text": chunk.text,
                "parent_text": chunk.metadata.get("parent_text"),
                "metadata": chunk.metadata,
            }
            points.append(PointStruct(id=point_id, vector=vec.tolist(), payload=payload))

        for i in range(0, len(points), 256):
            await self.client.upsert(collection_name=self.collection_name, points=points[i : i + 256])

    async def search(self, corpus_id: str, vector: List[float], top_k: int = 5) -> List[RetrievedChunk]:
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
        for pt in res.points:
            payload = pt.payload or {}
            # لو hierarchical child chunk وله parent_text نقدر نستخدمه كسياق أغنى
            text = payload.get("parent_text") or payload.get("text", "")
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