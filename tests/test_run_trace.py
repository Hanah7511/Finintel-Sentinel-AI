"""The step timer: every agent step is timed, and FinGuard's share is counted inside the step that called it."""
from __future__ import annotations

from types import SimpleNamespace

import anyio

from src.finguard_client import FinGuardSession
from src.run_trace import RunTrace


class FakeClient:
    async def call_tool(self, tool, arguments, read_timeout_seconds):
        await anyio.sleep(0.01)
        return SimpleNamespace(is_error=False, content=[], structured_content={"ok": True})


def test_a_node_is_timed_and_finguard_calls_count_inside_it(monkeypatch):
    monkeypatch.setenv("AGENT_KEY_INVESTIGATION", "test-key-not-real")
    trace = RunTrace()
    session = FinGuardSession(FakeClient(), "investigation_agent", trace)

    async def node(state):
        await session.call("finguard_assess_risk", query="q")
        await session.call("finguard_validate_tool_call", tool_name="t", parameters={})
        return {}

    anyio.run(trace.node("investigation_agent", "assess_risk", node), {})
    step = trace.steps[0]
    assert (step.agent, step.name, step.finguard_calls) == ("investigation_agent", "assess_risk", 2)
    assert step.ms >= step.finguard_ms >= 20  # two calls of about 10 ms, inside the step's own time


def test_a_finguard_call_outside_any_step_is_not_lost_or_misplaced(monkeypatch):
    monkeypatch.setenv("AGENT_KEY_INVESTIGATION", "test-key-not-real")
    trace = RunTrace()
    anyio.run(lambda: FinGuardSession(FakeClient(), "investigation_agent", trace).call("finguard_get_policy_info"))
    assert trace.steps == []


def test_the_table_lists_every_step_and_the_whole_run():
    trace = RunTrace()
    trace.record("run", "start FinGuard", 1200)
    with trace.step("compliance_agent", "search_law"):
        pass
    table = trace.table()
    assert "start FinGuard" in table and "search_law" in table and "whole run" in table


def test_the_trace_holds_names_and_times_only():
    """Safe to print or store: a step has no field that could carry case data."""
    trace = RunTrace()
    with trace.step("investigation_agent", "look_up_and_mask"):
        pass
    assert set(vars(trace.steps[0])) == {"agent", "name", "ms", "finguard_ms", "finguard_calls"}
