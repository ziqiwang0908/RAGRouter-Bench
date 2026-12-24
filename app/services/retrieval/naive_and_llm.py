import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol
from openai import AsyncOpenAI


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: Dict[str, Any]


@dataclass
class RetrievalResponse:
    method: str
    model: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0


class EmbedderProtocol(Protocol):
    async def embed_query(self, text: str) -> List[float]: ...


class VectorStoreProtocol(Protocol):
    async def search(
        self,
        corpus_id: str,
        vector: List[float],
        top_k: int = 5,
    ) -> List[RetrievedChunk]: ...


class BaseRetriever(ABC):
    method_name: str

    @abstractmethod
    async def run(self, query: str, corpus_id: Optional[str] = None, top_k: int = 5) -> RetrievalResponse:
        raise NotImplementedError


class LLMDirectRetriever(BaseRetriever):
    method_name = "llm_direct"

    def __init__(self, client: AsyncOpenAI, model: str, system_prompt: Optional[str] = None):
        self.client = client
        self.model = model
        self.system_prompt = system_prompt or (
            "You are a precise assistant. Answer the user's question directly and concisely."
        )

    async def run(self, query: str, corpus_id: Optional[str] = None, top_k: int = 5) -> RetrievalResponse:
        start = time.perf_counter()
        resp = await self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": query},
            ],
        )
        latency_ms = int((time.perf_counter() - start) * 1000)
        usage = resp.usage
        answer = resp.choices[0].message.content or ""

        return RetrievalResponse(
            method=self.method_name,
            model=self.model,
            answer=answer,
            retrieved_chunks=[],
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )


class NaiveRAGRetriever(BaseRetriever):
    method_name = "naive_rag"

    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        embedder: EmbedderProtocol,
        vector_store: VectorStoreProtocol,
        system_prompt: Optional[str] = None,
    ):
        self.client = client
        self.model = model
        self.embedder = embedder
        self.vector_store = vector_store
        self.system_prompt = system_prompt or (
            "Answer strictly using the provided context. If the context is insufficient, say you don't know."
        )

    async def run(self, query: str, corpus_id: Optional[str] = None, top_k: int = 5) -> RetrievalResponse:
        if not corpus_id:
            raise ValueError("corpus_id is required for NaiveRAGRetriever.")

        start = time.perf_counter()
        query_vector = await self.embedder.embed_query(query)
        chunks = await self.vector_store.search(corpus_id=corpus_id, vector=query_vector, top_k=top_k)

        context_block = "\n\n".join(
            f"[{i+1}] ({c.doc_id}:{c.chunk_id}) {c.text}" for i, c in enumerate(chunks)
        )
        user_prompt = f"Context:\n{context_block}\n\nQuestion:\n{query}"

        resp = await self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        latency_ms = int((time.perf_counter() - start) * 1000)
        usage = resp.usage
        answer = resp.choices[0].message.content or ""

        return RetrievalResponse(
            method=self.method_name,
            model=self.model,
            answer=answer,
            retrieved_chunks=chunks,
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )