from __future__ import annotations

"""
Stores law chunks and their vectors in ChromaDB, saved on disk, and searches them.
Vectors are made by our own Embedder and passed in, so Chroma never downloads
a model of its own and the index always matches the model in the metadata.

Search is hybrid: meaning (vectors) and keywords (BM25), joined by Reciprocal Rank Fusion.
See keyword_search.py for why and how.
"""

from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings

from src.chunking.chunker import Chunk
from src.vector_store.keyword_search import KeywordIndex, fuse

COLLECTION = "aml_law"

# A law chunk less similar in meaning than this is never returned, even if keywords ranked it high.
# Chosen from measurements (see README, "Minimum similarity"): every right answer in the retrieval eval
# scored 0.337 or more, while 10 of 15 questions with no answer in this law scored below 0.30 on every chunk.
# Below the minimum, "no relevant law found" is the honest answer, not three weak guesses.
MIN_SIMILARITY = 0.30


class LawStore:
    def __init__(self, path: Path) -> None:
        # Telemetry off: nothing about this index is sent to Chroma.
        self._client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        self._chunks: Optional[dict] = None    # every chunk's id, text and metadata, read once
        self._keywords: Optional[KeywordIndex] = None

    def rebuild(self, chunks: List[Chunk], vectors: List[List[float]], model_name: str) -> int:
        """Replaces the whole collection, so a rebuild never leaves old chunks behind."""
        if COLLECTION in [c.name for c in self._client.list_collections()]:
            self._client.delete_collection(COLLECTION)
        col = self._client.create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine", "embedding_model": model_name}
        )
        col.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=vectors,
        )
        self._chunks = self._keywords = None
        return col.count()

    def _load(self) -> None:
        """Read all chunks once and build the keyword index. The law index is small (about 300 chunks)."""
        if self._chunks is None:
            self._chunks = self._client.get_collection(COLLECTION).get(include=["documents", "metadatas"])
            # The section title is searched too: it often holds the exact words a question uses.
            self._keywords = KeywordIndex(
                f"{m.get('title', '')} {d}" for d, m in zip(self._chunks["documents"], self._chunks["metadatas"])
            )

    def jurisdictions(self) -> set[str]:
        """Which law the index holds, e.g. {"US"} in CI, {"US", "UAE", "International"} locally."""
        self._load()
        return {m["jurisdiction"] for m in self._chunks["metadatas"]}

    def search(self, question: str, query_vector: List[float], k: int = 3,
               jurisdiction: Optional[str] = None, min_similarity: float = MIN_SIMILARITY) -> List[dict]:
        """Top k law sections, one chunk each; jurisdiction (e.g. "UAE") limits the search to that law.

        1. Every chunk is ranked by meaning (vector similarity) and by keywords (BM25).
        2. The two rankings are fused (RRF), so a law found by either search can reach the top.
        3. Chunks below the minimum similarity are dropped: a keyword match alone is not enough.
        4. Only the best chunk of each section is kept, so k results are k different laws.
        "similarity" in each result is the vector similarity: how close in meaning it is.
        Fewer than k results, or none, means no more law is close enough to the question.
        """
        self._load()
        ids, docs, metas = self._chunks["ids"], self._chunks["documents"], self._chunks["metadatas"]
        allowed = [i for i, m in enumerate(metas) if jurisdiction is None or m["jurisdiction"] == jurisdiction]
        if not allowed:
            return []

        res = self._client.get_collection(COLLECTION).query(
            query_embeddings=[query_vector], n_results=len(allowed),
            where={"jurisdiction": jurisdiction} if jurisdiction else None,
        )
        similarity = {cid: 1 - dist for cid, dist in zip(res["ids"][0], res["distances"][0])}
        by_meaning = sorted(allowed, key=lambda i: -similarity[ids[i]])
        keyword_scores = self._keywords.scores(question)
        by_keywords = sorted((i for i in allowed if keyword_scores[i] > 0), key=lambda i: -keyword_scores[i])

        hits = [{"text": docs[i], "metadata": metas[i], "similarity": round(similarity[ids[i]], 3)}
                for i in fuse([by_meaning, by_keywords]) if similarity[ids[i]] >= min_similarity]
        return best_chunk_per_section(hits, k)

    def model_name(self) -> str:
        return self._client.get_collection(COLLECTION).metadata.get("embedding_model", "")


def best_chunk_per_section(hits: List[dict], k: int) -> List[dict]:
    """Hits come best first, so the first chunk seen for a citation is that section's best one."""
    seen, kept = set(), []
    for hit in hits:
        citation = hit["metadata"]["citation"]
        if citation not in seen:
            seen.add(citation)
            kept.append(hit)
        if len(kept) == k:
            break
    return kept
