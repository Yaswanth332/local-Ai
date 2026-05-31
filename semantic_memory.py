"""
Semantic Memory — Phase 7.
Stores conversation facts as embeddings in a dedicated ChromaDB collection
so that semantically similar (not just keyword-matching) queries can retrieve them.

Separate from documents_db (your RAG knowledge base).
Directory layout:
    chroma_db/
        documents_db/   ← your existing RAG store
        memory_db/      ← this module's store
"""

import json
import os
from uuid import uuid4
from datetime import datetime

MEMORY_DB_DIR = os.path.join("chroma_db", "memory_db")

_collection = None
_embedding_fn = None


# ------------------------------------------------------------------
# Initialisation
# ------------------------------------------------------------------

def _get_collection():
    global _collection, _embedding_fn

    if _collection is not None:
        return _collection

    from langchain_huggingface import HuggingFaceEmbeddings
    import chromadb
    from chromadb.utils.embedding_functions import EmbeddingFunction

    if _embedding_fn is None:
        _lc_embedder = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        class _Wrapper(EmbeddingFunction):
            def __call__(self, input):
                return _lc_embedder.embed_documents(input)

        _embedding_fn = _Wrapper()

    os.makedirs(MEMORY_DB_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=MEMORY_DB_DIR)
    _collection = client.get_or_create_collection(
        name="memories",
        embedding_function=_embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    return _collection


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def add_memory(text: str, tags: list[str] | None = None) -> str:
    """
    Store a piece of text as a semantic memory.
    Returns the generated memory ID.
    """
    col = _get_collection()
    mem_id = str(uuid4())
    metadata = {
        "timestamp": datetime.utcnow().isoformat(),
        "tags": json.dumps(tags or []),
    }
    col.add(documents=[text], metadatas=[metadata], ids=[mem_id])
    return mem_id


def search_memories(query: str, k: int = 5, threshold: float = 0.45) -> list[dict]:
    """
    Return the top-k memories semantically similar to query.
    Each result: {"text": ..., "score": ..., "timestamp": ..., "id": ...}
    Filters out results with cosine distance > threshold (0=identical, 1=opposite).
    """
    col = _get_collection()
    if col.count() == 0:
        return []

    results = col.query(
        query_texts=[query],
        n_results=min(k, col.count()),
        include=["documents", "metadatas", "distances"],
    )

    memories = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        if dist <= threshold:
            memories.append({
                "text": doc,
                "score": round(1 - dist, 3),   # similarity 0-1
                "timestamp": meta.get("timestamp", ""),
                "tags": json.loads(meta.get("tags", "[]")),
            })

    return sorted(memories, key=lambda x: x["score"], reverse=True)


def delete_memory(mem_id: str):
    """Remove a specific memory by ID."""
    _get_collection().delete(ids=[mem_id])


def list_all_memories() -> list[dict]:
    """Return every stored memory (use sparingly — no pagination)."""
    col = _get_collection()
    if col.count() == 0:
        return []
    results = col.get(include=["documents", "metadatas"])
    return [
        {
            "id": mid,
            "text": doc,
            "timestamp": meta.get("timestamp", ""),
            "tags": json.loads(meta.get("tags", "[]")),
        }
        for mid, doc, meta in zip(
            results["ids"], results["documents"], results["metadatas"]
        )
    ]


def memory_count() -> int:
    return _get_collection().count()


# ------------------------------------------------------------------
# Auto-extract memories from conversation turns
# ------------------------------------------------------------------

IMPORTANT_PATTERNS = [
    "my name is", "i am", "i'm", "i study", "i work", "i work as",
    "my goal is", "i want to", "i like", "i prefer", "i hate",
    "i live in", "i'm from", "my college", "my university",
    "remember that", "don't forget", "note that",
    "i'm learning", "i'm building",
]


def maybe_extract_memory(user_text: str) -> str | None:
    """
    If user_text looks like a personal fact, store it and return it.
    Returns None if nothing was stored.
    """
    lower = user_text.lower()
    for pattern in IMPORTANT_PATTERNS:
        if pattern in lower:
            add_memory(user_text, tags=["auto-extracted"])
            return user_text
    return None
