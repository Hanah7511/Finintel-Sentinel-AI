"""Removing repeated sections from the search results. No model, no index."""
from src.vector_store.chroma_store import best_chunk_per_section


def chunk(citation: str, part: int, similarity: float) -> dict:
    return {"text": "", "metadata": {"citation": citation, "part": part}, "similarity": similarity}


def test_two_chunks_of_one_section_take_one_place():
    hits = [chunk("A", 1, 0.9), chunk("A", 2, 0.8), chunk("B", 1, 0.7), chunk("C", 1, 0.6)]
    kept = best_chunk_per_section(hits, 3)
    assert [h["metadata"]["citation"] for h in kept] == ["A", "B", "C"]
    assert kept[0]["metadata"]["part"] == 1  # the better chunk of A is kept


def test_fewer_sections_than_k_returns_what_there_is():
    assert len(best_chunk_per_section([chunk("A", 1, 0.9), chunk("A", 2, 0.8)], 3)) == 1


# --- the whole search on a tiny real index with made-up 2-number vectors (no model) ---

import math  # noqa: E402

from src.chunking.chunker import Chunk  # noqa: E402
from src.vector_store.chroma_store import LawStore  # noqa: E402


def unit(degrees: float) -> list[float]:
    """A 2-number vector at an angle; cosine similarity to unit(0) is cos(angle)."""
    return [math.cos(math.radians(degrees)), math.sin(math.radians(degrees))]


def tiny_store(tmp_path) -> LawStore:
    chunks = [
        Chunk("a1", "suspicious activity report filing", {"citation": "A", "part": "1", "title": "SAR", "jurisdiction": "US"}),
        Chunk("b1", "currency transaction report", {"citation": "B", "part": "1", "title": "CTR", "jurisdiction": "US"}),
        Chunk("c1", "pancakes recipe flour", {"citation": "C", "part": "1", "title": "Other", "jurisdiction": "UAE"}),
    ]
    store = LawStore(tmp_path)
    # similarity to the question vector unit(0): A 0.94, B 0.50, C 0.09
    store.rebuild(chunks, [unit(20), unit(60), unit(85)], "fake-model")
    return store


def test_a_keyword_match_below_the_minimum_similarity_is_not_returned(tmp_path):
    """C shares the word 'pancakes' with the question, but its meaning is far away: it must not come back."""
    found = tiny_store(tmp_path).search("pancakes report", unit(0), k=3, min_similarity=0.30)
    assert [h["metadata"]["citation"] for h in found] == ["A", "B"]


def test_nothing_close_enough_returns_nothing(tmp_path):
    assert tiny_store(tmp_path).search("pancakes", unit(0), k=3, min_similarity=0.99) == []


def test_jurisdiction_filter_and_what_the_index_holds(tmp_path):
    store = tiny_store(tmp_path)
    assert store.jurisdictions() == {"US", "UAE"}
    assert [h["metadata"]["citation"] for h in store.search("report", unit(0), jurisdiction="UAE", min_similarity=0.0)] == ["C"]
