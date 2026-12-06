"""The Investigation agent and the FinGuard client, with a fake FinGuard. No FinGuard, no SQL Server."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anyio
import pytest

from src.agents.investigation_agent import FACTS_READY, NOT_FOUND, STOPPED, investigate
from src.finguard_client import FinGuardRefused, FinGuardSession

ALERT = {
    "alert_id": "ALT-TEST-1",
    "case_id": "CASE-TEST-1",
    "transaction_id": "TXN-1",
    "query": "Review one payment.",
    "transaction_type": "card",
    "signals": {"velocity_score": 0.2},
}
RAW = "TXN-1:\n  note: paid from IBAN GB82 WEST 1234 5698 7654 32"
MASKED = "TXN-1:\n  note: paid from [IBAN_CODE_1]"


class FakeFinGuard:
    """Answers like FinGuard. Change `answers` to make it block, refuse or flag."""

    def __init__(self, **answers: dict[str, Any]) -> None:
        self.calls: list[str] = []
        self.answers = {
            "finguard_assess_risk": {"risk_level": "LOW", "risk_score": 0.18, "recommendation": "proceed",
                                     "parties": [{"token": "[ORGANIZATION_1]", "type": "company", "aliases": []}]},
            "finguard_validate_tool_call": {"approved": True, "reason": "within_allowlist"},
            "finguard_pii_and_compliance_check": {"masked_text": MASKED, "pii_found": ["IBAN_CODE"],
                                                  "safe_to_use": True, "problems": []},
            **answers,
        }

    async def call(self, tool: str, **arguments: Any) -> dict[str, Any]:
        self.calls.append(tool)
        answer = self.answers[tool]
        if isinstance(answer, Exception):
            raise answer
        return answer


class FakeLookup:
    def __init__(self, text: str = RAW) -> None:
        self.text, self.called = text, False

    def __call__(self, transaction_id: str) -> str:
        self.called = True
        return self.text


def run(finguard: FakeFinGuard, lookup: FakeLookup) -> dict[str, Any]:
    return anyio.run(investigate, ALERT, finguard, lookup)


# --- the agent ---

def test_happy_path_keeps_only_the_masked_text():
    result = run(FakeFinGuard(), FakeLookup())
    assert result["outcome"] == FACTS_READY
    assert result["facts"] == MASKED
    assert "GB82" not in str(result)  # the raw text never entered the graph's state


def test_steps_follow_finguards_order():
    finguard = FakeFinGuard()
    run(finguard, FakeLookup())
    assert finguard.calls == ["finguard_assess_risk", "finguard_validate_tool_call", "finguard_pii_and_compliance_check"]


def test_risk_block_stops_before_the_database():
    lookup = FakeLookup()
    result = run(FakeFinGuard(finguard_assess_risk={"risk_level": "HIGH", "risk_score": 0.9, "recommendation": "block"}), lookup)
    assert result["outcome"] == STOPPED
    assert not lookup.called


def test_refused_tool_call_stops_before_the_database():
    lookup = FakeLookup()
    result = run(FakeFinGuard(finguard_validate_tool_call={"approved": False, "reason": "not_in_allowlist"}), lookup)
    assert result["outcome"] == STOPPED
    assert "not_in_allowlist" in result["reason"]
    assert not lookup.called


def test_unsafe_tool_result_is_dropped():
    flagged = {"masked_text": "x", "pii_found": [], "safe_to_use": False, "problems": ["hidden_instruction"]}
    result = run(FakeFinGuard(finguard_pii_and_compliance_check=flagged), FakeLookup())
    assert result["outcome"] == STOPPED
    assert "facts" not in result


def test_missing_transaction_is_not_sent_to_finguard():
    finguard = FakeFinGuard()
    result = run(finguard, FakeLookup("TXN-1: not found"))
    assert result["outcome"] == NOT_FOUND
    assert "finguard_pii_and_compliance_check" not in finguard.calls


def test_hard_refusal_ends_the_run():
    result = run(FakeFinGuard(finguard_assess_risk=FinGuardRefused("refused: invalid_agent_key")), FakeLookup())
    assert result["outcome"] == STOPPED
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
