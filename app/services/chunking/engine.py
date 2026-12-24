import re
from abc import ABC, abstractmethod
from typing import Callable, List, Optional
import numpy as np
from app.schemas.chunking import ChunkingConfig, ChunkingStrategy, ChunkRecord, DocumentRecord


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


class BaseChunker(ABC):
    def __init__(self, config: ChunkingConfig):
        self.config = config

    @abstractmethod
    def chunk_document(self, doc: DocumentRecord) -> List[ChunkRecord]:
        raise NotImplementedError


class FixedChunker(BaseChunker):
    def chunk_document(self, doc: DocumentRecord) -> List[ChunkRecord]:
        words = doc.text.split()
        if not words:
            return []

        size = self.config.chunk_size
        overlap = min(self.config.chunk_overlap, size - 1)
        step = max(1, size - overlap)

        chunks: List[ChunkRecord] = []
        idx = 0
        for start in range(0, len(words), step):
            segment = " ".join(words[start : start + size]).strip()
            if not segment:
                continue
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{doc.doc_id}_c{idx}",
                    doc_id=doc.doc_id,
                    chunk_index=idx,
                    text=segment,
                    token_estimate=estimate_tokens(segment),
                    metadata={**doc.metadata, "strategy": ChunkingStrategy.FIXED.value},
                )
            )
            idx += 1
            if start + size >= len(words):
                break
        return chunks


class RecursiveChunker(BaseChunker):
    def _split(self, text: str, separators: List[str]) -> List[str]:
        if estimate_tokens(text) <= self.config.chunk_size or not separators:
            return [text.strip()] if text.strip() else []

        sep = separators[0]
        rest = separators[1:]
        parts = text.split(sep) if sep else list(text)

        merged: List[str] = []
        current = ""

        for part in parts:
            candidate = f"{current}{sep}{part}" if current else part
            if estimate_tokens(candidate) <= self.config.chunk_size:
                current = candidate
            else:
                if current.strip():
                    merged.append(current.strip())
                if estimate_tokens(part) > self.config.chunk_size and rest:
                    merged.extend(self._split(part, rest))
                    current = ""
                else:
                    current = part

        if current.strip():
            merged.append(current.strip())
        return merged

    def chunk_document(self, doc: DocumentRecord) -> List[ChunkRecord]:
        raw_chunks = self._split(doc.text, self.config.separators)
        chunks: List[ChunkRecord] = []

        for idx, text in enumerate(raw_chunks):
            prefix = ""
            if idx > 0 and self.config.chunk_overlap > 0:
                prev_words = raw_chunks[idx - 1].split()
                overlap_words = prev_words[-self.config.chunk_overlap :]
                prefix = " ".join(overlap_words) + " "

            final_text = (prefix + text).strip()
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{doc.doc_id}_c{idx}",
                    doc_id=doc.doc_id,
                    chunk_index=idx,
                    text=final_text,
                    token_estimate=estimate_tokens(final_text),
                    metadata={**doc.metadata, "strategy": ChunkingStrategy.RECURSIVE.value},
                )
            )
        return chunks


class SemanticChunker(BaseChunker):
    def __init__(
        self,
        config: ChunkingConfig,
        embed_fn: Callable[[List[str]], np.ndarray],
    ):
        super().__init__(config)
        self.embed_fn = embed_fn

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?؟।])\s+", text) if s.strip()]
        return sentences if sentences else [text.strip()]

    def chunk_document(self, doc: DocumentRecord) -> List[ChunkRecord]:
        sentences = self._split_sentences(doc.text)
        if len(sentences) == 1:
            return RecursiveChunker(self.config).chunk_document(doc)

        embeddings = self.embed_fn(sentences).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
        normed = embeddings / norms

        groups: List[List[str]] = [[sentences[0]]]
        for i in range(1, len(sentences)):
            sim = float(np.dot(normed[i - 1], normed[i]))
            current_text = " ".join(groups[-1])
            if sim >= self.config.similarity_threshold and estimate_tokens(current_text) < self.config.chunk_size:
                groups[-1].append(sentences[i])
            else:
                groups.append([sentences[i]])

        chunks: List[ChunkRecord] = []
        for idx, grp in enumerate(groups):
            text = " ".join(grp).strip()
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{doc.doc_id}_c{idx}",
                    doc_id=doc.doc_id,
                    chunk_index=idx,
                    text=text,
                    token_estimate=estimate_tokens(text),
                    metadata={**doc.metadata, "strategy": ChunkingStrategy.SEMANTIC.value},
                )
            )
        return chunks


class HierarchicalChunker(BaseChunker):
    def chunk_document(self, doc: DocumentRecord) -> List[ChunkRecord]:
        parent_cfg = self.config.model_copy(
            update={"chunk_size": self.config.parent_chunk_size, "chunk_overlap": 0}
        )
        child_cfg = self.config.model_copy(
            update={
                "chunk_size": self.config.chunk_size,
                "chunk_overlap": self.config.chunk_overlap,
            }
        )

        parents = RecursiveChunker(parent_cfg).chunk_document(doc)
        child_chunker = RecursiveChunker(child_cfg)

        all_chunks: List[ChunkRecord] = []
        child_counter = 0

        for p_idx, parent in enumerate(parents):
            parent_id = f"{doc.doc_id}_p{p_idx}"
            parent.chunk_id = parent_id
            parent.metadata = {
                **parent.metadata,
                "strategy": ChunkingStrategy.HIERARCHICAL.value,
                "level": "parent",
            }
            all_chunks.append(parent)

            parent_doc = DocumentRecord(
                doc_id=doc.doc_id,
                title=doc.title,
                text=parent.text,
                metadata=doc.metadata,
            )
            children = child_chunker.chunk_document(parent_doc)
            for child in children:
                child.chunk_id = f"{doc.doc_id}_ch{child_counter}"
                child.chunk_index = child_counter
                child.parent_chunk_id = parent_id
                child.metadata = {
                    **child.metadata,
                    "strategy": ChunkingStrategy.HIERARCHICAL.value,
                    "level": "child",
                    "parent_text": parent.text,
                }
                all_chunks.append(child)
                child_counter += 1

        return all_chunks


class ChunkerFactory:
    @staticmethod
    def create(
        config: ChunkingConfig,
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    ) -> BaseChunker:
        if config.strategy == ChunkingStrategy.FIXED:
            return FixedChunker(config)
        if config.strategy == ChunkingStrategy.RECURSIVE:
            return RecursiveChunker(config)
        if config.strategy == ChunkingStrategy.SEMANTIC:
            if embed_fn is None:
                raise ValueError("SemanticChunker requires an embed_fn.")
            return SemanticChunker(config, embed_fn)
        if config.strategy == ChunkingStrategy.HIERARCHICAL:
            return HierarchicalChunker(config)
        raise ValueError(f"Unknown chunking strategy: {config.strategy}")