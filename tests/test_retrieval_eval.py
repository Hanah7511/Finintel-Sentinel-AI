"""The retrieval eval's scoring, with a fake search. No model, no index."""
from __future__ import annotations

from evals.run_retrieval_eval import (
    EVAL_SET, NO_ANSWER_SET, load_items, no_answer_regressions, rank_of_answer, regressions, run, run_no_answer,
    summarise,
)


def hit(citation: str) -> dict:
    return {"metadata": {"citation": citation}, "text": "", "similarity": 0.5}


ITEMS = [
    {"id": "a", "topic": "T", "question": "qa", "jurisdiction": None, "expected": ["X"]},
    {"id": "b", "topic": "T", "question": "qb", "jurisdiction": None, "expected": ["Y", "Z"]},
    {"id": "c", "topic": "T", "question": "qc", "jurisdiction": None, "expected": ["W"]},
    {"id": "d", "topic": "Local", "question": "qd", "jurisdiction": "UAE", "expected": ["V"]},
]
ANSWERS = {"qa": [hit("X"), hit("Q")], "qb": [hit("Q"), hit("Q"), hit("Z")], "qc": [hit("Q")], "qd": None}


def fake_search(question, k, jurisdiction):
    answer = ANSWERS[question]
    return None if answer is None else answer[:k]


def test_rank_is_the_first_expected_citation():
    assert rank_of_answer(ITEMS[1], ANSWERS["qb"]) == 3
    assert rank_of_answer(ITEMS[2], ANSWERS["qc"]) is None


def test_scores():
    s = summarise(run(ITEMS, fake_search))
    assert s["n"] == 3 and s["skipped"] == 1          # d: the index holds no UAE law
    assert s["hit_at_1"] == round(1 / 3, 3)           # only a
    assert s["hit_at_3"] == round(2 / 3, 3)           # a and b
    assert s["mrr"] == round((1 + 1 / 3) / 3, 3)


def test_a_question_that_used_to_pass_and_now_fails_is_a_regression():
    rows = run(ITEMS, fake_search)
    assert regressions(rows, {"passed": ["a", "c"]}) == ["c"]
    assert regressions(rows, {"passed": ["a", "b"]}) == []


def test_the_real_eval_set_is_well_formed():
    items = load_items(EVAL_SET)
    ids = [item["id"] for item in items]
    assert len(ids) == len(set(ids))
    for item in items:
        assert item["question"] and item["expected"] and item["topic"]
        assert item["jurisdiction"] in (None, "US", "UAE", "International")


def test_nothing_above_the_minimum_is_a_miss_not_a_skip():
    """[] means the law is indexed but nothing was close enough: that must count against the score."""
    item = {"id": "e", "topic": "T", "question": "qe", "jurisdiction": "US", "expected": ["X"]}
    rows = run([item], lambda q, k, j: [])
    assert rows[0]["skipped"] is False and rows[0]["rank"] is None


def test_an_unanswerable_question_that_now_gets_law_is_a_regression():
    items = [{"id": "n1", "kind": "off-topic", "question": "q1"}, {"id": "n2", "kind": "off-topic", "question": "q2"}]
    rows = run_no_answer(items, lambda q, k, j: [hit("X")] if q == "q1" else [])
    assert no_answer_regressions(rows, {"answered_with_nothing": ["n1", "n2"]}) == ["n1"]
    assert no_answer_regressions(rows, {}) == []  # an older baseline without the list: nothing to compare


def test_the_no_answer_set_is_well_formed():
    items = load_items(NO_ANSWER_SET)
    assert len({item["id"] for item in items}) == len(items)
    assert all(item["question"] and item["kind"] in ("off-topic", "near-topic") for item in items)
