"""The Compliance agent: are any parties sanctioned, and which law applies to this alert.

    alert + party tokens from the Investigation agent
       -> 1. screen_parties    finguard_sanctions_screen for every party (by token, never by name)
                               "block_and_escalate" -> stop and hand the case to a person
       -> 2. ask_permission    FinGuard: may I run rag_retrieval with these questions?
       -> 3. search_law        law search for the alert's patterns (cached), then
                               finguard_scan_documents: keep only law text without hidden instructions
                               no law left (none close enough, or all flagged) -> hand to an analyst
       -> done: sanctions results + the law that applies, with citations

No LLM: the law questions come from fixed templates chosen by the alert's signals. That keeps
the questions free of case data, which is also what makes the law-search cache safe.

Run both agents on one alert:  python -m src.run_alert ALT-2026-901
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Callable, Optional, TypedDict

import anyio
from langgraph.graph import END, START, StateGraph

from src.agents.handoff import HANDED_TO_ANALYST, hand_off
from src.finguard_client import FinGuardRefused, FinGuardSession
from src.run_trace import RunTrace, timed_node

AGENT = "compliance_agent"

# How a run can end: with the law for the next agent, or handed to an analyst. A sanctions hit is
# handed over too, with its own outcome so it can be seen first.
SANCTIONS_HIT = "escalated_sanctions_hit"
LAW_READY = "law_ready"

# Every alert: the SAR rule. Then one question per pattern the alert shows. Fixed text only.
SAR_QUESTION = "When must a bank file a suspicious activity report?"
SIGNAL_QUESTIONS = {
    "structuring_flag": "Customer splits cash deposits to avoid the 10000 dollar report",
}
CASH_QUESTION = "When must a bank file a currency transaction report for cash over 10000 dollars?"

LawSearch = Callable[[str], list[dict]]


def law_questions(alert: dict[str, Any]) -> list[str]:
    """Which law to look up, from the alert's signals. Same pattern -> same questions -> cache hits."""
    signals = alert.get("signals", {})
    questions = [SAR_QUESTION]
    questions += [q for flag, q in SIGNAL_QUESTIONS.items() if signals.get(flag)]
    if alert.get("transaction_type") == "cash":
        questions.append(CASH_QUESTION)
    return questions


class ComplianceState(TypedDict, total=False):
    alert: dict[str, Any]
    party_tokens: list[str]
    sanctions: list[dict[str, Any]]  # one result per party: token, recommendation, country risk
    needs_review: bool  # a possible sanctions match: a person must look, but the work goes on
    law: list[dict[str, Any]]  # citation, title, jurisdiction, similarity, source link, text
    outcome: str
    reason: str
    finguard_request_id: str  # when FinGuard's decision ended the run: its audit record
    steps: Annotated[list[str], operator.add]


def _default_law_search() -> LawSearch:
    from src.rag.law_cache import LawSearchCache  # loads nothing heavy until the first cache miss
    return LawSearchCache().search


def build_graph(finguard: FinGuardSession, law_search: Optional[LawSearch] = None, trace: Optional[RunTrace] = None):
    """The agent's steps as a LangGraph graph. Tests pass a fake FinGuard and a fake law search."""
    search = law_search or _default_law_search()

    async def screen_parties(state: ComplianceState) -> dict[str, Any]:
        alert = state["alert"]
        tokens = state.get("party_tokens") or []
        if not tokens:
            return {"sanctions": [], "needs_review": False, "steps": ["sanctions_screen -> no parties to screen"]}
        results, steps, review = [], [], False
        for token in tokens:
            r = await finguard.call(
                "finguard_sanctions_screen",
                entity_name=token,
                country=alert.get("signals", {}).get("country"),
                case_id=alert["case_id"],
            )
            results.append({"party": token, "recommendation": r["recommendation"], "country_risk": r.get("country_risk")})
            steps.append(f"sanctions_screen {token} -> {r['recommendation']} (country risk {r.get('country_risk')})")
            if r["recommendation"] == "block_and_escalate":  # never continue after a block
                return {"sanctions": results, **hand_off(f"{token} matched a sanctions list: a person must take the case", r),
                        "outcome": SANCTIONS_HIT, "steps": steps}
            review = review or r["recommendation"] == "escalate_for_review"
        return {"sanctions": results, "needs_review": review, "steps": steps}

    async def ask_permission(state: ComplianceState) -> dict[str, Any]:
        alert = state["alert"]
        permit = await finguard.call(
            "finguard_validate_tool_call",
            tool_name="rag_retrieval",
            parameters={"questions": law_questions(alert)},
            case_id=alert["case_id"],
        )
        update: dict[str, Any] = {"steps": [f"validate_tool_call rag_retrieval -> approved={permit['approved']} ({permit['reason']})"]}
        if not permit["approved"]:
            update |= hand_off(f"FinGuard refused rag_retrieval: {permit['reason']}", permit)
        return update

    async def search_law(state: ComplianceState) -> dict[str, Any]:
        alert = state["alert"]
        hits, seen = [], set()
        for question in law_questions(alert):
            for hit in await anyio.to_thread.run_sync(search, question):  # local model: blocking
                m = hit["metadata"]
                if (m["citation"], m.get("part")) not in seen:  # the same chunk from two questions counts once
                    seen.add((m["citation"], m.get("part")))
                    hits.append(hit)
        # No law to cite means no SAR draft can be grounded, so a person takes over.
        if not hits:
            return {"steps": ["law search -> 0 sections above the minimum similarity"],
                    **hand_off("no usable law: nothing close enough to this alert's pattern")}
        scan = await finguard.call("finguard_scan_documents", documents=[h["text"] for h in hits], case_id=alert["case_id"])
        clean = [hits[i] for i in scan["clean_indices"]]
        if not clean:
            return {"steps": [f"law search -> {len(hits)} sections, scan_documents flagged {scan['flagged_indices']}"],
                    **hand_off("no usable law: every section found was flagged by scan_documents", scan)}
        law = [
            {"citation": h["metadata"]["citation"], "title": h["metadata"].get("title"),
             "jurisdiction": h["metadata"].get("jurisdiction"), "similarity": h["similarity"],
             "source_url": h["metadata"].get("source_url"), "text": h["text"]}
            for h in clean
        ]
        step = f"law search -> {len(hits)} sections, scan_documents flagged {scan['flagged_indices']}"
        return {"law": law, "outcome": LAW_READY, "steps": [step]}

    def next_step(after: str) -> Callable[[ComplianceState], str]:
        return lambda state: END if state.get("outcome") else after

    graph = StateGraph(ComplianceState)
    for name, fn in [("screen_parties", screen_parties), ("ask_permission", ask_permission), ("search_law", search_law)]:
        graph.add_node(name, timed_node(trace, AGENT, name, fn))
    graph.add_edge(START, "screen_parties")
    graph.add_conditional_edges("screen_parties", next_step("ask_permission"), ["ask_permission", END])
    graph.add_conditional_edges("ask_permission", next_step("search_law"), ["search_law", END])
    graph.add_edge("search_law", END)
    return graph.compile()


async def check_compliance(alert: dict[str, Any], party_tokens: list[str], finguard: FinGuardSession,
                           law_search: Optional[LawSearch] = None, trace: Optional[RunTrace] = None) -> ComplianceState:
    """Run the agent on one alert. If it cannot finish, the alert is handed to an analyst."""
    try:
        return await build_graph(finguard, law_search, trace).ainvoke(
            {"alert": alert, "party_tokens": party_tokens, "steps": []}
        )
    except FinGuardRefused as exc:
        return {"alert": alert, **hand_off(f"FinGuard refused the agent: {exc}"), "steps": []}
