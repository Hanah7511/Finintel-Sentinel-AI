"""A cache for law searches: the same law question gets the stored answer instead of a new search.

Safe to cache because the law index holds only public law, and the questions come from fixed
templates (see compliance_agent.LAW_QUESTIONS), never from case text: the cache holds no customer data.
What it saves is time, not money: law search runs locally, but a miss loads the embedding model
(several seconds); a hit does not load it at all.

The file lives inside vector_db/ (never committed), and build_index deletes it after every rebuild,
so an answer can never come from an older index. Each answer is also stamped with the search version:
when the way results are chosen changes (e.g. hybrid search), older answers are dropped on load.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, List, Optional

from src.vector_store.keyword_search import SEARCH_VERSION

CACHE_FILE = Path(__file__).resolve().parents[2] / "vector_db" / "law_cache.json"

Search = Callable[[str, int, Optional[str]], List[dict]]


class LawSearchCache:
    def __init__(self, search: Optional[Search] = None, path: Path = CACHE_FILE,
                 version: str = SEARCH_VERSION) -> None:
        self._search = search  # None: the real law search, loaded on the first miss
        self.path = path
        self.version = version
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        # Answers from an older search version are dropped, never reused.
        self._entries: dict[str, dict] = {key: e for key, e in saved.items() if e.get("search_version") == version}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(question: str, k: int, jurisdiction: Optional[str]) -> str:
        """Same question in different case or spacing -> same key. k and jurisdiction are part of it."""
        normal = " ".join(question.lower().split())
        return hashlib.sha256(json.dumps([normal, k, jurisdiction]).encode("utf-8")).hexdigest()

    def search(self, question: str, k: int = 3, jurisdiction: Optional[str] = None) -> List[dict]:
        key = self.key(question, k, jurisdiction)
        if key in self._entries:
            self.hits += 1
            return self._entries[key]["results"]
        self.misses += 1
        results = self._run(question, k, jurisdiction)
        self._entries[key] = {"question": question, "k": k, "jurisdiction": jurisdiction,
                              "search_version": self.version, "results": results}
        self._save()
        return results

    def _run(self, question: str, k: int, jurisdiction: Optional[str]) -> List[dict]:
        if self._search is None:
            from src.rag.query import retrieve  # imported here so a cache hit never loads the model
            self._search = retrieve
        return self._search(question, k, jurisdiction)

    def _save(self) -> None:
        """Write to a temporary file, then swap it in, so a crash never leaves half a cache."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entries, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)
