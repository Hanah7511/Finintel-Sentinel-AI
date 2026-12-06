"""The one rule for every agent: when the AI cannot finish an alert, the alert goes to a person.

An alert is never just dropped. Whatever stopped the run (FinGuard blocked or refused something,
a tool result was unsafe, the payment is missing), the run ends as HANDED_TO_ANALYST with:
  - the reason, in words an analyst can act on;
  - FinGuard's request id when FinGuard made the decision, so the analyst can find the exact
    record in FinGuard's audit log.

Unsafe text itself is still kept away from the AI: only the reason travels, never the text.
"""
from __future__ import annotations

from typing import Any, Optional

HANDED_TO_ANALYST = "needs_analyst_review"


def hand_off(reason: str, finguard_answer: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """The state update that ends a run and hands the alert to a person."""
    update: dict[str, Any] = {"outcome": HANDED_TO_ANALYST, "reason": reason}
    if finguard_answer and finguard_answer.get("request_id"):
        update["finguard_request_id"] = finguard_answer["request_id"]
    return update
