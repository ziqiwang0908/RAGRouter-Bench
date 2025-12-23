# -*- coding: utf-8 -*-
"""
Index Builder for Query Generation

This module builds entity-to-document indices from triplet_sources
for use in multi-hop chain building and summary clustering.
"""
import json
import os
from typing import Dict, List, Any, Set, Tuple
from collections import defaultdict

from Config.PathConfig import PathConfig


class IndexBuilder:
    """Build indices for query generation preprocessing"""

    def __init__(self, dataset_name: str):
        """Initialize Index Builder

        Args:
            dataset_name: Name of the dataset
        """
        self.dataset_name = dataset_name
        self.corpus: Dict[int, str] = {}  # doc_id -> text
        self.triplet_sources: Dict[Tuple[str, str, str], List[Dict]] = {}
        self.entity_to_docs: Dict[str, List[Dict[str, Any]]] = {}  # entity -> [{doc_id, text}, ...]
        self.doc_to_entities: Dict[int, Set[str]] = {}  # doc_id -> set of entities

        self._load_corpus()
        self._load_triplet_sources()

    def _load_corpus(self):
        """Load corpus from dataset"""
        corpus_path = PathConfig.get_corpus_path(self.dataset_name)

        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"Corpus not found: {corpus_path}")

        with open(corpus_path, 'r', encoding='utf-8') as f:
            corpus_data = json.load(f)

        # Handle different corpus formats
        if isinstance(corpus_data, list):
            # List of documents: [{id, text, ...}, ...]
            for doc in corpus_data:
                doc_id = doc.get("id", doc.get("doc_id"))
                text = doc.get("text", doc.get("content", ""))
                if doc_id is not None and text:
                    self.corpus[int(doc_id)] = text
        elif isinstance(corpus_data, dict):
            # Dict format: {doc_id: text, ...} or {doc_id: {text: ...}, ...}
            for doc_id, doc_content in corpus_data.items():
                if isinstance(doc_content, str):
                    self.corpus[int(doc_id)] = doc_content
                elif isinstance(doc_content, dict):
                    text = doc_content.get("text", doc_content.get("content", ""))
                    if text:
                        self.corpus[int(doc_id)] = text

        print(f"Loaded corpus: {len(self.corpus)} documents")

    def _load_triplet_sources(self):
        """Load triplet_sources from processed data"""
        triplet_dir = PathConfig.get_triplet_path(self.dataset_name)
        resource_path = os.path.join(triplet_dir, "triplet_resource.json")

        if not os.path.exists(resource_path):
            print(f"Warning: triplet_resource.json not found at {resource_path}")
            print("Run graph processing first: python Run/Process/run_graph.py --dataset <name>")
            return

        with open(resource_path, 'r', encoding='utf-8') as f:
            resource_data = json.load(f)

        # Convert string keys back to tuples
        for key, sources in resource_data.items():
            parts = key.split("|||")
            if len(parts) == 3:
                self.triplet_sources[tuple(parts)] = sources

        print(f"Loaded triplet_sources: {len(self.triplet_sources)} triplets")

    def build_entity_doc_index(self) -> Dict[str, List[Dict[str, Any]]]:
        """Build entity -> documents index from triplet_sources

        Returns:
            Dict mapping entity -> [{doc_id, text}, ...]
        """
        entity_docs = defaultdict(dict)  # entity -> {doc_id: text}

        for (subject, relation, obj), sources in self.triplet_sources.items():
            for source_info in sources:
                doc_id = source_info.get("doc_id")

                # Get full document text from corpus (not chunk)
                if doc_id in self.corpus:
                    doc_text = self.corpus[doc_id]
                else:
                    # Fallback to source_text if corpus not available
                    doc_text = source_info.get("source_text", "")

                if doc_id is not None and doc_text:
                    # Add doc for subject entity
                    if subject and subject.strip():
                        entity_docs[subject][doc_id] = doc_text

                    # Add doc for object entity
                    if obj and obj.strip():
                        entity_docs[obj][doc_id] = doc_text

        # Convert to list format
        self.entity_to_docs = {
            entity: [{"doc_id": doc_id, "text": text} for doc_id, text in docs.items()]
            for entity, docs in entity_docs.items()
        }

        # Build reverse index: doc_id -> entities
        self.doc_to_entities = defaultdict(set)
        for entity, docs in self.entity_to_docs.items():
            for doc_info in docs:
                self.doc_to_entities[doc_info["doc_id"]].add(entity)

        print(f"Built entity index: {len(self.entity_to_docs)} entities")
        print(f"Built doc-entity index: {len(self.doc_to_entities)} documents")

        return self.entity_to_docs

    def get_entities_in_doc(self, doc_id: int) -> Set[str]:
        """Get all entities mentioned in a document

        Args:
            doc_id: Document ID

        Returns:
            Set of entity names
        """
        return self.doc_to_entities.get(doc_id, set())

    def get_docs_for_entity(self, entity: str) -> List[Dict[str, Any]]:
        """Get all documents containing an entity

        Args:
            entity: Entity name

        Returns:
            List of {doc_id, text} dicts
        """
        return self.entity_to_docs.get(entity, [])

    def get_shared_entities(self, doc_id1: int, doc_id2: int) -> Set[str]:
        """Get entities shared between two documents

        Args:
            doc_id1: First document ID
            doc_id2: Second document ID

        Returns:
            Set of shared entity names
        """
        entities1 = self.get_entities_in_doc(doc_id1)
        entities2 = self.get_entities_in_doc(doc_id2)
        return entities1 & entities2

    def get_document_text(self, doc_id: int) -> str:
        """Get document text by ID

        Args:
            doc_id: Document ID

        Returns:
            Document text or empty string if not found
        """
        return self.corpus.get(doc_id, "")

    def get_all_doc_ids(self) -> List[int]:
        """Get all document IDs in corpus

        Returns:
            List of document IDs
        """
        return list(self.corpus.keys())

    def get_multi_doc_entities(self, min_docs: int = 2) -> Dict[str, List[Dict[str, Any]]]:
        """Get entities that appear in multiple documents

        Args:
            min_docs: Minimum number of documents required

        Returns:
            Dict mapping entity -> [{doc_id, text}, ...] for entities with >= min_docs
        """
        return {
            entity: docs
            for entity, docs in self.entity_to_docs.items()
            if len(docs) >= min_docs
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get index statistics

        Returns:
            Dict with statistics
        """
        if not self.entity_to_docs:
            self.build_entity_doc_index()

        doc_counts = [len(docs) for docs in self.entity_to_docs.values()]
        entity_counts = [len(entities) for entities in self.doc_to_entities.values()]

        return {
            "corpus_size": len(self.corpus),
            "triplet_count": len(self.triplet_sources),
            "entity_count": len(self.entity_to_docs),
            "avg_docs_per_entity": sum(doc_counts) / len(doc_counts) if doc_counts else 0,
            "max_docs_per_entity": max(doc_counts) if doc_counts else 0,
            "avg_entities_per_doc": sum(entity_counts) / len(entity_counts) if entity_counts else 0,
            "entities_in_multiple_docs": len(self.get_multi_doc_entities(min_docs=2)),
        }


# Usage example
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build entity-document index")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    args = parser.parse_args()

    builder = IndexBuilder(args.dataset)
    builder.build_entity_doc_index()

    stats = builder.get_statistics()
    print("\nIndex Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
