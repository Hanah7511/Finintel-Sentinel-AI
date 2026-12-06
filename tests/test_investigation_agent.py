"""The Investigation agent and the FinGuard client, with a fake FinGuard. No FinGuard, no SQL Server."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anyio
import pytest

from src.agents.handoff import HANDED_TO_ANALYST
from src.agents.investigation_agent import FACTS_READY, investigate
from src.finguard_client import FinGuardRefused, FinGuardSession

ALERT = {
    "alert_id": "ALT-TEST-1",
    "case_id": "CASE-TEST-1",
    "transaction_id": "TXN-1",
    "query": "Review one payment.",
    "transaction_type": "card",
    "signals": {"velocity_score": 0.2},
}
IBAN = "GB82 WEST 1234 5698 7654 32"
RAW = f"TXN-1:\n  customer_id: 1\n  note: paid from IBAN {IBAN}"
MASKED = "TXN-1:\n  customer_id: 1\n  note: paid from IBAN [IBAN_CODE_1]"
TRAIL = f"CUST-1 money trail\nreceived from: 1 account(s)\n  ACCT-9 -> CUST-1 via IBAN {IBAN} [TXN-1]"


def fake_mask(text: str, **_: Any) -> dict[str, Any]:
    """Like FinGuard's Tool 3: the same IBAN gets the same token wherever it appears."""
    return {"masked_text": text.replace(IBAN, "[IBAN_CODE_1]"), "pii_found": ["IBAN_CODE"] if IBAN in text else [],
            "safe_to_use": True, "problems": []}


class FakeFinGuard:
    """Answers like FinGuard. Change `answers` to make it block, refuse or flag."""

    def __init__(self, **answers: dict[str, Any]) -> None:
        self.calls: list[str] = []
        self.answers = {
            "finguard_assess_risk": {"risk_level": "LOW", "risk_score": 0.18, "recommendation": "proceed",
                                     "parties": [{"token": "[ORGANIZATION_1]", "type": "company", "aliases": []}]},
            "finguard_validate_tool_call": {"approved": True, "reason": "within_allowlist"},
            "finguard_pii_and_compliance_check": fake_mask,
            **answers,
        }
        self.arguments: list[dict[str, Any]] = []

    async def call(self, tool: str, **arguments: Any) -> dict[str, Any]:
        self.calls.append(tool)
        self.arguments.append(arguments)
        answer = self.answers[tool]
        if isinstance(answer, Exception):
            raise answer
        return answer(**arguments) if callable(answer) else answer


class FakeLookup:
    def __init__(self, text: str = RAW) -> None:
        self.text, self.called = text, False

    def __call__(self, transaction_id: str) -> str:
        self.called = True
        return self.text


class FakeTrail:
    def __init__(self, text: str = TRAIL) -> None:
        self.text, self.asked = text, None

    def __call__(self, customer_id: str) -> str:
        self.asked = customer_id
        return self.text


def run(finguard: FakeFinGuard, lookup: FakeLookup, trail: FakeTrail | None = None) -> dict[str, Any]:
    return anyio.run(investigate, ALERT, finguard, lookup, trail or FakeTrail())


# --- the agent ---

def test_happy_path_keeps_only_the_masked_text():
    result = run(FakeFinGuard(), FakeLookup())
    assert result["outcome"] == FACTS_READY
    assert result["facts"] == MASKED
    assert "GB82" not in str(result)  # the raw text never entered the graph's state


def test_steps_follow_finguards_order():
    finguard = FakeFinGuard()
    run(finguard, FakeLookup())
    assert finguard.calls == ["finguard_assess_risk",
                              "finguard_validate_tool_call", "finguard_pii_and_compliance_check",   # the payment
                              "finguard_validate_tool_call", "finguard_pii_and_compliance_check"]   # the money trail


def test_risk_block_stops_before_the_database():
    lookup = FakeLookup()
    result = run(FakeFinGuard(finguard_assess_risk={"risk_level": "HIGH", "risk_score": 0.9, "recommendation": "block"}), lookup)
    assert result["outcome"] == HANDED_TO_ANALYST
    assert not lookup.called


def test_refused_tool_call_stops_before_the_database():
    lookup = FakeLookup()
    result = run(FakeFinGuard(finguard_validate_tool_call={"approved": False, "reason": "not_in_allowlist"}), lookup)
    assert result["outcome"] == HANDED_TO_ANALYST
    assert "not_in_allowlist" in result["reason"]
    assert not lookup.called


def test_unsafe_tool_result_is_dropped():
    flagged = {"masked_text": "x", "pii_found": [], "safe_to_use": False, "problems": ["hidden_instruction"]}
    result = run(FakeFinGuard(finguard_pii_and_compliance_check=flagged), FakeLookup())
    assert result["outcome"] == HANDED_TO_ANALYST
    assert "facts" not in result


def test_missing_transaction_is_not_sent_to_finguard():
    finguard = FakeFinGuard()
    result = run(finguard, FakeLookup("TXN-1: not found"))
    assert result["outcome"] == HANDED_TO_ANALYST
    assert "finguard_pii_and_compliance_check" not in finguard.calls


def test_hard_refusal_ends_the_run():
    result = run(FakeFinGuard(finguard_assess_risk=FinGuardRefused("refused: invalid_agent_key")), FakeLookup())
    assert result["outcome"] == HANDED_TO_ANALYST
    assert "invalid_agent_key" in result["reason"]


# --- the FinGuard client ---

class FakeClient:
    """Stands in for the MCP client: records what was sent, answers with a CallToolResult shape."""

    def __init__(self, is_error: bool = False) -> None:
        self.sent: dict[str, Any] = {}
        self.is_error = is_error

    async def call_tool(self, tool: str, arguments: dict[str, Any], read_timeout_seconds: float) -> Any:
        self.sent = arguments
        return SimpleNamespace(is_error=self.is_error, content=[SimpleNamespace(text="refused: invalid_agent_key")],
                               structured_content={"ok": True})


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("AGENT_KEY_INVESTIGATION", "test-key-not-real")
    return "test-key-not-real"


def test_session_signs_case_tools(key):
    client = FakeClient()
    anyio.run(lambda: FinGuardSession(client, "investigation_agent").call("finguard_assess_risk", query="q"))
    assert client.sent["agent_name"] == "investigation_agent"
    assert client.sent["agent_key"] == key


def test_session_does_not_send_the_key_where_it_is_not_needed(key):
    client = FakeClient()
    anyio.run(lambda: FinGuardSession(client, "investigation_agent").call("finguard_get_policy_info"))
    assert "agent_key" not in client.sent


def test_key_never_shows_when_printed(key):
    assert key not in repr(FinGuardSession(FakeClient(), "investigation_agent"))


def test_error_from_finguard_becomes_a_refusal(key):
    session = FinGuardSession(FakeClient(is_error=True), "investigation_agent")
    with pytest.raises(FinGuardRefused, match="invalid_agent_key"):
        anyio.run(lambda: session.call("finguard_assess_risk", query="q"))


def test_party_names_become_tokens():
    """The agent keeps FinGuard's token for each party, never the name."""
    result = run(FakeFinGuard(), FakeLookup())
    assert result["party_tokens"] == ["[ORGANIZATION_1]"]


# --- the money trail ---

def test_trail_is_for_the_customer_of_the_looked_up_payment():
    finguard, trail = FakeFinGuard(), FakeTrail()
    run(finguard, FakeLookup(), trail)
    assert trail.asked == "CUST-1"
    assert {"tool_name": "money_trail", "parameters": {"customer_id": "CUST-1"}, "case_id": "CASE-TEST-1"} \
        in finguard.arguments


def test_only_the_masked_trail_is_kept():
    result = run(FakeFinGuard(), FakeLookup())
    assert result["outcome"] == FACTS_READY
    assert "[IBAN_CODE_1]" in result["trail"]
    assert IBAN not in str(result)  # neither raw text entered the graph's state


def test_refused_trail_stops_before_the_graph_is_read():
    trail = FakeTrail()
    answers = iter([{"approved": True, "reason": "within_allowlist"},
                    {"approved": False, "reason": "tool_not_in_allowlist"}])
    result = run(FakeFinGuard(finguard_validate_tool_call=lambda **_: next(answers)), FakeLookup(), trail)
    assert result["outcome"] == HANDED_TO_ANALYST and "tool_not_in_allowlist" in result["reason"]
    assert trail.asked is None


def test_unsafe_trail_is_dropped():
    masks = iter([fake_mask(RAW),
                  {"masked_text": "x", "pii_found": [], "safe_to_use": False, "problems": ["hidden_instruction"]}])
    result = run(FakeFinGuard(finguard_pii_and_compliance_check=lambda **_: next(masks)), FakeLookup())
    assert result["outcome"] == HANDED_TO_ANALYST
    assert "trail" not in result


def test_payment_without_a_customer_id_finishes_with_the_facts_alone():
    trail = FakeTrail()
    result = run(FakeFinGuard(), FakeLookup("TXN-1:\n  amount_usd_equivalent: 10.0"), trail)
    assert result["outcome"] == FACTS_READY and "trail" not in result
    assert trail.asked is None


def test_customer_missing_from_the_graph_finishes_with_the_facts_alone():
    finguard = FakeFinGuard()
    result = run(finguard, FakeLookup(), FakeTrail("CUST-1: not found"))
    assert result["outcome"] == FACTS_READY and "trail" not in result
    assert finguard.calls.count("finguard_pii_and_compliance_check") == 1


# --- handing over to an analyst ---

def test_an_unsafe_trail_hands_the_alert_over_with_finguards_record():
    flagged = {"masked_text": "x", "pii_found": [], "safe_to_use": False,
               "problems": ["tool.result_injection"], "request_id": "REQ-TEST-42"}
    masks = iter([fake_mask(RAW), flagged])
    result = run(FakeFinGuard(finguard_pii_and_compliance_check=lambda **_: next(masks)), FakeLookup())
    assert result["outcome"] == HANDED_TO_ANALYST
    assert result["finguard_request_id"] == "REQ-TEST-42"   # the analyst can find FinGuard's audit record
    assert "money trail" in result["reason"] and "kept away from the AI" in result["reason"]
    assert "trail" not in result                             # the unsafe text itself is never kept
