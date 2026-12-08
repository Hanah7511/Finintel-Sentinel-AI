"""Scores the law search against questions with known answers.

For each question in retrieval_eval_set.json it asks the law index for the top K sections and
checks whether one of the expected citations is among them. It reports:
  hit@1  the right law is the first result
  hit@K  the right law is somewhere in the top K (the agents use K = 3)
  MRR    mean reciprocal rank: 1 if first, 1/2 if second, 1/3 if third, 0 if missing

Re-run it after ANY change to chunking, the embedding model, K or the index. It compares the run
with the saved baseline and fails (exit code 1) if a question that used to pass now fails.

It searches the index directly, never through the law-search cache: the cache would hide a change.

It also asks questions this law cannot answer (no_answer_set.json). For those the right result is
nothing at all: the minimum similarity should drop every chunk. A question that returned nothing in
the baseline and returns law now also counts as a regression.

Run from the repo root:
  python -m evals.run_retrieval_eval                    compare with the baseline
  python -m evals.run_retrieval_eval --save-baseline    accept this run as the new baseline
  python -m evals.run_retrieval_eval --review           write a sheet for checking every question by eye
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
EVAL_SET = ROOT / "evals" / "retrieval_eval_set.json"
NO_ANSWER_SET = ROOT / "evals" / "no_answer_set.json"
BASELINE = ROOT / "evals" / "retrieval_baseline.json"
REVIEW_SHEET = ROOT / "evals" / "review_sheet.txt"  # holds law text, so it is gitignored
REVIEW_CHARS = 1500
K = 3

# Returns None when the index holds no law for that jurisdiction (the question is skipped),
# and [] when it holds the law but nothing is close enough (the question is scored as missed).
Search = Callable[[str, int, Optional[str]], Optional[list[dict]]]


def load_items(path: Path = EVAL_SET) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def rank_of_answer(item: dict, hits: list[dict]) -> Optional[int]:
    """1-based rank of the first result whose citation is one of the expected ones, or None."""
    for rank, hit in enumerate(hits, start=1):
        if hit["metadata"]["citation"] in item["expected"]:
            return rank
    return None


def run(items: list[dict], search: Search, k: int = K) -> list[dict]:
    """One row per question. A question limited to a jurisdiction the index does not hold is skipped."""
    rows = []
    for item in items:
        hits = search(item["question"], k, item.get("jurisdiction"))
        if hits is None:
            rows.append({"id": item["id"], "topic": item["topic"], "skipped": True})
            continue
        rows.append({"id": item["id"], "topic": item["topic"], "skipped": False,
                     "rank": rank_of_answer(item, hits), "got": [h["metadata"]["citation"] for h in hits]})
    return rows


def summarise(rows: list[dict], k: int = K) -> dict:
    scored = [r for r in rows if not r["skipped"]]
    n = len(scored)
    if n == 0:
        return {"n": 0, "skipped": len(rows), "hit_at_1": 0.0, f"hit_at_{k}": 0.0, "mrr": 0.0}
    return {
        "n": n,
        "skipped": len(rows) - n,
        "hit_at_1": round(sum(r["rank"] == 1 for r in scored) / n, 3),
        f"hit_at_{k}": round(sum(r["rank"] is not None for r in scored) / n, 3),
        "mrr": round(sum(1 / r["rank"] for r in scored if r["rank"]) / n, 3),
    }


def run_no_answer(items: list[dict], search: Search, k: int = K) -> list[dict]:
    """One row per unanswerable question: what came back. Right is nothing."""
    rows = []
    for item in items:
        hits = search(item["question"], k, None) or []
        rows.append({"id": item["id"], "kind": item["kind"], "question": item["question"],
                     "got": [(h["metadata"]["citation"], h["similarity"]) for h in hits]})
    return rows


def no_answer_regressions(rows: list[dict], baseline: dict) -> list[str]:
    """Unanswerable questions that returned nothing in the baseline and return law now."""
    before = baseline.get("answered_with_nothing", [])
    return [r["id"] for r in rows if r["got"] and r["id"] in before]


def regressions(rows: list[dict], baseline: dict) -> list[str]:
    """Questions that were found in the baseline and are missed now. Only questions scored in both count."""
    before = baseline.get("passed", [])
    return [r["id"] for r in rows if not r["skipped"] and r["rank"] is None and r["id"] in before]


def _law_text() -> dict[str, dict]:
    """Every law section by citation, from the knowledge-base files (the local file only if present)."""
    sections = {}
    for name in ("us_aml_regulations.json", "aml_regulations_local.json"):
        path = ROOT / "data" / "knowledge_base" / name
        if path.exists():
            for doc in json.loads(path.read_text(encoding="utf-8"))["documents"]:
                sections[doc["citation"]] = doc
    return sections


def write_review_sheet(items: list[dict], rows: list[dict], path: Path = REVIEW_SHEET) -> None:
    """One file for checking every question by eye: the question, the expected law and its text, what the search found."""
    law, by_id = _law_text(), {r["id"]: r for r in rows}
    out = ["How to check each question: read the expected law's text below. Does it answer the question?",
           "If yes, set \"verified\": true for that id in evals/retrieval_eval_set.json. If not, fix the question",
           "or the expected citation. Never change an expected citation only because the search found something else.", ""]
    for item in items:
        row = by_id[item["id"]]
        out += ["=" * 100, f"{item['id']}   [{item['topic']}]   verified: {item.get('verified', False)}",
                f"QUESTION:  {item['question']}", f"EXPECTED:  {' OR '.join(item['expected'])}", f"WHERE:     {item['why']}"]
        if row["skipped"]:
            out.append("SEARCH:    skipped (this law is not in the index)")
        else:
            verdict = f"PASS, at rank {row['rank']}" if row["rank"] else "MISS, expected law not in the top results"
            out += [f"SEARCH:    {verdict}"] + [f"           {i}. {c}" for i, c in enumerate(row["got"], start=1)]
        for citation in item["expected"]:
            doc = law.get(citation)
            text = " ".join(doc["text"].split()) if doc else "(not in the knowledge base on this computer)"
            short = text if len(text) <= REVIEW_CHARS else text[:REVIEW_CHARS] + " ..."
            out += ["", f"LAW TEXT of {citation}:", f"  {short}"] + ([f"  source: {doc['source_url']}"] if doc else [])
        out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


def _real_search() -> Search:
    from src.embeddings.embedder import Embedder
    from src.rag.build_index import INDEX_DIR
    from src.vector_store.chroma_store import LawStore

    store, embedder = LawStore(INDEX_DIR), Embedder()  # loaded once, not once per question
    if store.model_name() != embedder.model_name:
        raise RuntimeError("The index was built with another model: run python -m src.rag.build_index")
    held = store.jurisdictions()

    def search(question: str, k: int, jurisdiction: Optional[str]) -> Optional[list[dict]]:
        if jurisdiction and jurisdiction not in held:
            return None  # e.g. UAE questions in CI, where only US law is indexed
        return store.search(question, embedder.embed([question])[0], k, jurisdiction)
    return search


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Score the law search against known answers.")
    parser.add_argument("--save-baseline", action="store_true", help="accept this run as the new baseline")
    parser.add_argument("--review", action="store_true", help="write evals/review_sheet.txt for checking questions by eye")
    args = parser.parse_args()

    items = load_items()
    search = _real_search()
    rows = run(items, search)
    no_answer = run_no_answer(load_items(NO_ANSWER_SET), search)
    if args.review:
        write_review_sheet(items, rows)
        print(f"\nreview sheet written: {REVIEW_SHEET.relative_to(ROOT)}  (open it in VS Code)")
        return 0
    summary = summarise(rows)
    unverified = sum(not item.get("verified") for item in items)

    by_topic: dict[str, list[dict]] = {}
    for r in rows:
        by_topic.setdefault(r["topic"], []).append(r)
    print(f"\nLaw retrieval eval: {len(items)} questions, top {K}\n")
    print(f"  {'topic':<22}{'scored':>7}{'hit@1':>8}{'hit@' + str(K):>8}{'MRR':>7}")
    for topic, topic_rows in by_topic.items():
        s = summarise(topic_rows)
        if s["n"]:
            print(f"  {topic:<22}{s['n']:>7}{s['hit_at_1']:>8}{s[f'hit_at_{K}']:>8}{s['mrr']:>7}")
        else:
            print(f"  {topic:<22}{'skipped (not in the index)':>30}")
    print(f"  {'ALL':<22}{summary['n']:>7}{summary['hit_at_1']:>8}{summary[f'hit_at_{K}']:>8}{summary['mrr']:>7}")

    missed = [r for r in rows if not r["skipped"] and r["rank"] is None]
    if missed:
        print("\nmissed (expected law not in the top results):")
        expected = {item["id"]: item["expected"] for item in items}
        for r in missed:
            print(f"  {r['id']}: expected {expected[r['id']]}\n          got      {r['got']}")
    empty = [r["id"] for r in no_answer if not r["got"]]
    print(f"\nquestions this law cannot answer: {len(empty)} of {len(no_answer)} correctly got nothing")
    for r in no_answer:
        if r["got"]:
            top = max(sim for _, sim in r["got"])
            print(f"  {r['id']} ({r['kind']}) got {len(r['got'])} section(s), best similarity {top}: {r['question']}")

    if unverified:
        print(f"\nnote: {unverified} of {len(items)} questions are not yet checked by a person ('verified': false)")

    if args.save_baseline:
        passed = [r["id"] for r in rows if not r["skipped"] and r["rank"] is not None]
        BASELINE.write_text(json.dumps({**summary, "k": K, "passed": passed, "answered_with_nothing": empty},
                                       indent=2) + "\n", encoding="utf-8")
        print(f"\nbaseline saved: {BASELINE.relative_to(ROOT)}")
        return 0
    if not BASELINE.exists():
        print("\nno baseline yet: run again with --save-baseline to accept this run")
        return 0
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    broken, now_answered = regressions(rows, baseline), no_answer_regressions(no_answer, baseline)
    if broken:
        print(f"\nFAIL: {len(broken)} question(s) passed in the baseline and fail now: {broken}")
    if now_answered:
        print(f"\nFAIL: {len(now_answered)} unanswerable question(s) got nothing in the baseline and get law now: {now_answered}")
    if broken or now_answered:
        return 1
    print("\nOK: no question that passed in the baseline fails now")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
