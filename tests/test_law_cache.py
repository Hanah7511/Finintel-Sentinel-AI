"""The law-search cache, with a fake search and a temporary file. No model, no index."""
from __future__ import annotations

from src.rag.law_cache import LawSearchCache

RESULT = [{"text": "Every bank shall file a report...", "metadata": {"citation": "31 CFR 1020.320(a)"}, "similarity": 0.71}]


class FakeSearch:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, question, k, jurisdiction):
        self.calls += 1
        return RESULT


def test_second_ask_is_a_hit_and_does_not_search(tmp_path):
    search = FakeSearch()
    cache = LawSearchCache(search, tmp_path / "cache.json")
    assert cache.search("When must a bank file a SAR?") == RESULT
    assert cache.search("When must a bank file a SAR?") == RESULT
    assert search.calls == 1
    assert (cache.hits, cache.misses) == (1, 1)


def test_spacing_and_case_do_not_matter(tmp_path):
    search = FakeSearch()
    cache = LawSearchCache(search, tmp_path / "cache.json")
    cache.search("When must a bank file a SAR?")
    cache.search("  when must a BANK   file a sar?")
    assert search.calls == 1


def test_jurisdiction_and_k_are_part_of_the_key(tmp_path):
    search = FakeSearch()
    cache = LawSearchCache(search, tmp_path / "cache.json")
    cache.search("SAR rule")
    cache.search("SAR rule", jurisdiction="UAE")
    cache.search("SAR rule", k=5)
    assert search.calls == 3


def test_cache_survives_a_restart(tmp_path):
    path = tmp_path / "cache.json"
    LawSearchCache(FakeSearch(), path).search("SAR rule")
    search = FakeSearch()
    again = LawSearchCache(search, path)
    assert again.search("SAR rule") == RESULT
    assert search.calls == 0


def test_deleted_file_means_a_fresh_search(tmp_path):
    """build_index deletes the file after a rebuild, so old answers never come back."""
    path = tmp_path / "cache.json"
    LawSearchCache(FakeSearch(), path).search("SAR rule")
    path.unlink()
    search = FakeSearch()
    LawSearchCache(search, path).search("SAR rule")
    assert search.calls == 1


def test_answers_from_an_older_search_version_are_not_reused(tmp_path):
    """After the search changes (e.g. vector -> hybrid), the old cached answers must not come back."""
    path = tmp_path / "cache.json"
    LawSearchCache(FakeSearch(), path, version="vector-1").search("SAR rule")
    search = FakeSearch()
    LawSearchCache(search, path, version="hybrid-1").search("SAR rule")
    assert search.calls == 1
