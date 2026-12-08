"""Keyword search (BM25) and Reciprocal Rank Fusion. No model, no index."""
from __future__ import annotations

from src.vector_store.keyword_search import KeywordIndex, fuse, words


def test_words_drop_small_words_and_match_word_forms():
    assert words("The bank reported the reports") == ["bank", "report", "report"]


def test_the_text_with_the_question_words_scores_highest():
    index = KeywordIndex([
        "A bank shall keep records for five years.",
        "No bank shall be liable to any person for a disclosure in a suspicious activity report.",
        "Beneficial ownership of legal entity customers.",
    ])
    scores = index.scores("Is a bank liable for a suspicious activity report?")
    assert scores.index(max(scores)) == 1


def test_a_rare_word_counts_more_than_a_common_one():
    index = KeywordIndex(["bank cash", "bank records", "bank proceeds"])
    assert index.idf("proceeds") > index.idf("bank")


def test_no_shared_words_means_score_zero():
    assert KeywordIndex(["cash transaction report"]).scores("beneficial ownership") == [0.0]


def test_fusion_puts_an_item_found_by_both_searches_first():
    by_meaning, by_keywords = [1, 2, 3], [3, 4]
    assert fuse([by_meaning, by_keywords])[0] == 3  # 3rd by meaning but 1st by keywords beats 1 alone


def test_fusion_keeps_an_item_only_one_search_found():
    assert 4 in fuse([[1, 2, 3], [4]])
