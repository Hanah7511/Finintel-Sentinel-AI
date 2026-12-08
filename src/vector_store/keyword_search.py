"""Keyword search (BM25) over the law chunks, and the fusion that joins it with the vector search.

Why both: vector search finds law by meaning ("sued" is close to "liability"), keyword search finds
law that shares rare, exact words with the question ("beneficial ownership", "proceeds"). Each finds
answers the other misses; on the retrieval eval, together they found more than either alone.

BM25 in short: a chunk scores higher when it contains the question's words, more so for rare words
(a word in every chunk, like "bank", counts for little), with a cap so one word repeated many times
cannot win alone, and a correction so long chunks do not win just by being long.

Reciprocal Rank Fusion (RRF) joins the two rankings by position only: a chunk at place r in a list
gets 1 / (60 + r) from that list. The two searches score on different scales (similarity 0 to 1,
BM25 0 to about 20), so positions are compared, not scores. 60 is the value from the RRF paper.

Written here in a few lines instead of adding a library: the law index has about 300 chunks.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, List

# Small words that say nothing about which law is meant.
STOP_WORDS = frozenset("""
a an the of to in on for and or is are be by with as at that this it its from must should can may do does
what when how which who whom whose any all not no if than then there their they them was were has have had
will would shall into such other per each
""".split())

RRF_K = 60

# Change this whenever the way law results are chosen changes. The law-search cache keeps only
# answers made with the current version, so an answer from an older search is never reused.
# (Kept here, not in chroma_store, so the cache can read it without loading ChromaDB.)
SEARCH_VERSION = "hybrid-2-min-0.30"


def words(text: str) -> List[str]:
    """Lower-case words without stop words, with a light stem so 'reports', 'reported' and 'reporting' match."""
    found = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]
    return [re.sub(r"(ings|ing|ies|ied|es|ed|s)$", "", w) if len(w) > 4 else w for w in found]


class KeywordIndex:
    """BM25 over a fixed list of texts. scores(question) gives one score per text, in the same order."""

    def __init__(self, texts: Iterable[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._docs = [Counter(words(t)) for t in texts]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._average = sum(self._lengths) / max(len(self._docs), 1)
        self._df = Counter(w for d in self._docs for w in d)  # in how many texts each word appears
        self._k1, self._b = k1, b

    def idf(self, word: str) -> float:
        """Rare words weigh more; a word in every text weighs almost nothing."""
        n, df = len(self._docs), self._df[word]
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def scores(self, question: str) -> List[float]:
        query = words(question)
        out = []
        for doc, length in zip(self._docs, self._lengths):
            score = 0.0
            for w in query:
                tf = doc.get(w, 0)
                if tf:
                    score += self.idf(w) * tf * (self._k1 + 1) / (tf + self._k1 * (1 - self._b + self._b * length / self._average))
            out.append(score)
        return out


def fuse(rankings: List[List[int]], k: int = RRF_K) -> List[int]:
    """Reciprocal Rank Fusion: items ranked high in any list come first, items high in both come first of all."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for place, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + 1 / (k + place)
    return sorted(score, key=lambda item: -score[item])
