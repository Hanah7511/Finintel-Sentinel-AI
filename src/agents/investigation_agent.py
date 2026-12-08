"""The Investigation agent: from one alert to masked facts and the money trail, with FinGuard at every step.

    alert -> 1. assess_risk            FinGuard scores the alert. "block" -> stop.
          -> 2. ask_permission         FinGuard: may I run transaction_lookup with these parameters?
          -> 3. look_up_and_mask       run our own tool, then FinGuard masks personal data and checks
                                       the result for hidden instructions. Not safe -> stop.
          -> 4. ask_trail_permission   FinGuard: may I run money_trail for this payment's customer?
          -> 5. trace_and_mask         who the customer paid and was paid by, circles in date order,
                                       many-into-one; masked and checked by FinGuard the same way.
          -> done: masked facts and masked money trail, ready for the next agent

No LLM yet: the steps are fixed code. The customer id for step 4 comes from the payment found in
step 3, so the trail always belongs to the alert's own payment.

Raw database text never enters the graph's state: it is masked in the same step it is read.
Any refusal from FinGuard ends the run; the agent never carries on after a "no". A run that cannot
finish hands the alert to an analyst (see handoff.py): an alert is never just dropped.

Run from the repo root:  python -m src.agents.investigation_agent ALT-2026-901
"""
from __future__ import annotations

import json
import operator
import re
import sys
from pathlib import Path
from typing import Annotated, Any, Callable, Optional, TypedDict

import anyio
from langgraph.graph import END, START, StateGraph

from src.agents.handoff import HANDED_TO_ANALYST, hand_off
from src.finguard_client import FinGuardRefused, FinGuardSession, open_finguard
from src.run_trace import RunTrace, timed_node
from src.tools.money_trail import money_trail
from src.tools.transaction_lookup import transaction_lookup

AGENT = "investigation_agent"
ALERTS_PATH = Path(__file__).resolve().parents[2] / "data" / "alerts" / "sample_alerts.json"

# How a run can end: with facts for the next agent, or handed to an analyst.
FACTS_READY = "facts_ready"

# FinRisk's internal customer number in the looked-up payment. It is not personal data, and it is
# read before masking so that a masked or reworded line can never send the trail to the wrong customer.
CUSTOMER_LINE = re.compile(r"^\s*customer_id:\s*([0-9]{1,12})\s*$", re.MULTILINE)


class InvestigationState(TypedDict, total=False):
    alert: dict[str, Any]
    risk_level: str
    party_tokens: list[str]  # FinGuard's tokens for the people and companies, e.g. [ORGANIZATION_1]; never names
    facts: str  # masked by FinGuard; never the raw database text
    customer_id: str  # CUST-<n>, from the looked-up payment
    trail: str  # the money trail, masked by FinGuard
    outcome: str  # set once the run is over
    reason: str
    finguard_request_id: str  # when FinGuard's decision ended the run: its audit record
    steps: Annotated[list[str], operator.add]  # each step adds its line


def build_graph(finguard: FinGuardSession, lookup: Callable[[str], str] = transaction_lookup,
                trail: Callable[[str], str] = money_trail, trace: Optional[RunTrace] = None):
    """The agent's steps as a LangGraph graph. Tests pass a fake FinGuard, lookup and trail."""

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
            update |= hand_off("FinGuard's risk assessment said block", risk)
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
            update |= hand_off(f"FinGuard refused transaction_lookup: {permit['reason']}", permit)
        return update

    async def look_up_and_mask(state: InvestigationState) -> dict[str, Any]:
        alert = state["alert"]
        raw = await anyio.to_thread.run_sync(lookup, alert["transaction_id"])  # the database call is blocking
        if raw.endswith(": not found"):
            return {**hand_off(f"{alert['transaction_id']} is not in FinRisk's table: check the alert"),
                    "steps": ["transaction_lookup -> not found"]}
        found = CUSTOMER_LINE.search(raw)
        checked = await finguard.call("finguard_pii_and_compliance_check", text=raw, case_id=alert["case_id"])
        step = f"pii_and_compliance_check -> masked {checked['pii_found']}, safe_to_use={checked['safe_to_use']}"
        if not checked["safe_to_use"]:
            return {**hand_off(f"the payment record failed FinGuard's check ({checked['problems']}); "
                               "it was kept away from the AI", checked), "steps": [step]}
        update: dict[str, Any] = {"facts": checked["masked_text"], "steps": [step]}
        if found:
            update["customer_id"] = f"CUST-{found.group(1)}"
        else:  # nothing to follow: finish with the facts alone
            update |= {"outcome": FACTS_READY, "steps": [step, "money_trail -> skipped: no customer id in the payment"]}
        return update

    async def ask_trail_permission(state: InvestigationState) -> dict[str, Any]:
        permit = await finguard.call(
            "finguard_validate_tool_call",
            tool_name="money_trail",
            parameters={"customer_id": state["customer_id"]},
            case_id=state["alert"]["case_id"],
        )
        update: dict[str, Any] = {"steps": [f"validate_tool_call money_trail -> approved={permit['approved']} ({permit['reason']})"]}
        if not permit["approved"]:
            update |= hand_off(f"FinGuard refused money_trail: {permit['reason']}", permit)
        return update

    async def trace_and_mask(state: InvestigationState) -> dict[str, Any]:
        raw = await anyio.to_thread.run_sync(trail, state["customer_id"])  # reads the payments table: blocking
        if raw.endswith(": not found"):
            return {"outcome": FACTS_READY, "steps": ["money_trail -> customer not in the payments graph"]}
        checked = await finguard.call("finguard_pii_and_compliance_check", text=raw, case_id=state["alert"]["case_id"])
        step = f"money_trail + pii_and_compliance_check -> masked {checked['pii_found']}, safe_to_use={checked['safe_to_use']}"
        if not checked["safe_to_use"]:
            return {**hand_off(f"the money trail failed FinGuard's check ({checked['problems']}); "
                               "it was kept away from the AI", checked), "steps": [step]}
        return {"outcome": FACTS_READY, "trail": checked["masked_text"], "steps": [step]}

    def next_step(after: str) -> Callable[[InvestigationState], str]:
        """Go on to `after`, unless a step has already ended the run."""
        return lambda state: END if state.get("outcome") else after

    graph = StateGraph(InvestigationState)
    for name, fn in [("assess_risk", assess_risk), ("ask_permission", ask_permission),
                     ("look_up_and_mask", look_up_and_mask), ("ask_trail_permission", ask_trail_permission),
                     ("trace_and_mask", trace_and_mask)]:
        graph.add_node(name, timed_node(trace, AGENT, name, fn))
    graph.add_edge(START, "assess_risk")
    graph.add_conditional_edges("assess_risk", next_step("ask_permission"), ["ask_permission", END])
    graph.add_conditional_edges("ask_permission", next_step("look_up_and_mask"), ["look_up_and_mask", END])
    graph.add_conditional_edges("look_up_and_mask", next_step("ask_trail_permission"), ["ask_trail_permission", END])
    graph.add_conditional_edges("ask_trail_permission", next_step("trace_and_mask"), ["trace_and_mask", END])
    graph.add_edge("trace_and_mask", END)
    return graph.compile()


async def investigate(alert: dict[str, Any], finguard: FinGuardSession,
                      lookup: Callable[[str], str] = transaction_lookup,
                      trail: Callable[[str], str] = money_trail, trace: Optional[RunTrace] = None) -> InvestigationState:
    """Run the agent on one alert. If it cannot finish, the alert is handed to an analyst."""
    try:
        return await build_graph(finguard, lookup, trail, trace).ainvoke({"alert": alert, "steps": []})
    except FinGuardRefused as exc:
        return {"alert": alert, **hand_off(f"FinGuard refused the agent: {exc}"), "steps": []}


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
    if result["outcome"] == HANDED_TO_ANALYST and result.get("finguard_request_id"):
        print(f"FinGuard audit record: {result['finguard_request_id']}")
    if result.get("facts"):
        print("facts (masked by FinGuard):")
        print(result["facts"])
    if result.get("trail"):
        print("money trail (masked by FinGuard):")
        print(result["trail"])


if __name__ == "__main__":
    anyio.run(_main, sys.argv[1] if len(sys.argv) > 1 else "ALT-2026-901")
