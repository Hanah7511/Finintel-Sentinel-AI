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
