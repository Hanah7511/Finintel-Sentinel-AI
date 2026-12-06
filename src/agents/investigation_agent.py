"""The Investigation agent: from one alert to masked transaction facts, with FinGuard at every step.

    alert -> 1. assess_risk          FinGuard scores the alert. "block" -> stop.
          -> 2. ask_permission       FinGuard: may I run transaction_lookup with these parameters?
          -> 3. look_up_and_mask     run our own tool, then FinGuard masks personal data and checks
                                     the result for hidden instructions. Not safe -> stop.
          -> done: masked facts, ready for the next agent

No LLM yet: the steps are fixed code, so this first piece proves the plumbing
(FinIntel -> FinGuard -> SQL Server -> masked result). An LLM comes next, on the same graph.

The raw database text never enters the graph's state: it is masked in the same step it is read.
Any refusal from FinGuard ends the run; the agent never carries on after a "no".

Run from the repo root:  python -m src.agents.investigation_agent ALT-2026-901
"""
from __future__ import annotations

import json
import operator
import sys
from pathlib import Path
from typing import Annotated, Any, Callable, Optional, TypedDict

import anyio
from langgraph.graph import END, START, StateGraph

from src.finguard_client import FinGuardRefused, FinGuardSession, open_finguard
from src.tools.transaction_lookup import transaction_lookup

AGENT = "investigation_agent"
ALERTS_PATH = Path(__file__).resolve().parents[2] / "data" / "alerts" / "sample_alerts.json"

# How a run can end.
STOPPED = "stopped_by_finguard"
NOT_FOUND = "transaction_not_found"
FACTS_READY = "facts_ready"


class InvestigationState(TypedDict, total=False):
    alert: dict[str, Any]
    risk_level: str
    party_tokens: list[str]  # FinGuard's tokens for the people and companies, e.g. [ORGANIZATION_1]; never names
    facts: str  # masked by FinGuard; never the raw database text
    outcome: str  # set once the run is over
    reason: str
    steps: Annotated[list[str], operator.add]  # each step adds its line


def build_graph(finguard: FinGuardSession, lookup: Callable[[str], str] = transaction_lookup):
    """The agent's steps as a LangGraph graph. Tests pass a fake FinGuard and a fake lookup."""

    async def assess_risk(state: InvestigationState) -> dict[str, Any]:
        alert = state["alert"]
        risk = await finguard.call(
            "finguard_assess_risk",
            query=alert["query"],
            signals=alert["signals"],
            transaction_type=alert.get("transaction_type"),
            case_id=alert["case_id"],
            # FinGuard stores the names in its case vault and answers with tokens: from here on,
            # the agents only ever hold the tokens.
            parties=[alert["party"]] if alert.get("party") else None,
        )
        step = f"assess_risk -> {risk['risk_level']} ({risk['risk_score']}), recommendation={risk['recommendation']}"
        tokens = [p["token"] for p in risk.get("parties") or []]
        update: dict[str, Any] = {"risk_level": risk["risk_level"], "party_tokens": tokens, "steps": [step]}
        if risk["recommendation"] == "block":
            update |= {"outcome": STOPPED, "reason": "risk assessment said block"}
        return update

    async def ask_permission(state: InvestigationState) -> dict[str, Any]:
        alert = state["alert"]
        permit = await finguard.call(
            "finguard_validate_tool_call",
            tool_name="transaction_lookup",
            parameters={"transaction_id": alert["transaction_id"]},
            case_id=alert["case_id"],
        )
        update: dict[str, Any] = {"steps": [f"validate_tool_call transaction_lookup -> approved={permit['approved']} ({permit['reason']})"]}
        if not permit["approved"]:
            update |= {"outcome": STOPPED, "reason": f"tool call refused: {permit['reason']}"}
        return update

    async def look_up_and_mask(state: InvestigationState) -> dict[str, Any]:
        alert = state["alert"]
        raw = await anyio.to_thread.run_sync(lookup, alert["transaction_id"])  # the database call is blocking
        if raw.endswith(": not found"):
            return {"outcome": NOT_FOUND, "reason": f"{alert['transaction_id']} is not in FinRisk's table",
                    "steps": ["transaction_lookup -> not found"]}
        checked = await finguard.call("finguard_pii_and_compliance_check", text=raw, case_id=alert["case_id"])
        step = f"pii_and_compliance_check -> masked {checked['pii_found']}, safe_to_use={checked['safe_to_use']}"
        if not checked["safe_to_use"]:
            return {"outcome": STOPPED, "reason": f"tool result not safe: {checked['problems']}", "steps": [step]}
        return {"outcome": FACTS_READY, "facts": checked["masked_text"], "steps": [step]}

    def next_step(after: str) -> Callable[[InvestigationState], str]:
        """Go on to `after`, unless a step has already ended the run."""
        return lambda state: END if state.get("outcome") else after

    graph = StateGraph(InvestigationState)
    graph.add_node("assess_risk", assess_risk)
    graph.add_node("ask_permission", ask_permission)
    graph.add_node("look_up_and_mask", look_up_and_mask)
    graph.add_edge(START, "assess_risk")
    graph.add_conditional_edges("assess_risk", next_step("ask_permission"), ["ask_permission", END])
    graph.add_conditional_edges("ask_permission", next_step("look_up_and_mask"), ["look_up_and_mask", END])
    graph.add_edge("look_up_and_mask", END)
    return graph.compile()


async def investigate(alert: dict[str, Any], finguard: FinGuardSession,
                      lookup: Callable[[str], str] = transaction_lookup) -> InvestigationState:
    """Run the agent on one alert. A refusal from FinGuard ends the run as STOPPED."""
    try:
        return await build_graph(finguard, lookup).ainvoke({"alert": alert, "steps": []})
    except FinGuardRefused as exc:
        return {"alert": alert, "outcome": STOPPED, "reason": str(exc), "steps": []}


def load_alert(alert_id: str) -> Optional[dict[str, Any]]:
    alerts = json.loads(ALERTS_PATH.read_text(encoding="utf-8"))["alerts"]
    return next((a for a in alerts if a["alert_id"] == alert_id), None)


async def _main(alert_id: str) -> None:
    alert = load_alert(alert_id)
    if alert is None:
        print(f"no alert {alert_id} in {ALERTS_PATH.name}")
        return
    async with open_finguard() as client:
        result = await investigate(alert, FinGuardSession(client, AGENT))
    print(f"{alert_id} ({alert['case_id']}, {alert['transaction_id']})")
    for step in result.get("steps", []):
        print(f"  [{AGENT}] {step}")
    print(f"outcome: {result['outcome']}" + (f" - {result['reason']}" if result.get("reason") else ""))
    if result.get("facts"):
        print("facts (masked by FinGuard):")
        print(result["facts"])


if __name__ == "__main__":
    anyio.run(_main, sys.argv[1] if len(sys.argv) > 1 else "ALT-2026-901")
