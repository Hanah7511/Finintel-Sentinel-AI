"""Run one alert through the agents that exist so far: Investigation, then Compliance.

One FinGuard process serves both agents; each agent signs its calls with its own key.
The Compliance agent runs only if the investigation finished with facts. An alert that cannot be
finished is handed to an analyst. Every run ends with the time each step took.

The data comes from the source chosen by DATA_SOURCE in .env (FinRisk by default); the agents
are the same for every source.

Run from the repo root:  python -m src.run_alert ALT-2026-901
"""
from __future__ import annotations

import sys
import time
from typing import Optional

import anyio

from src.agents import compliance_agent, investigation_agent
from src.agents.handoff import HANDED_TO_ANALYST
from src.data_sources.source import DataSource, get_source
from src.finguard_client import FinGuardSession, open_finguard
from src.rag.law_cache import LawSearchCache
from src.run_trace import RunTrace


def _print_steps(agent: str, result: dict) -> None:
    for step in result.get("steps", []):
        print(f"  [{agent}] {step}")
    print(f"  [{agent}] outcome: {result['outcome']}" + (f" - {result['reason']}" if result.get("reason") else ""))


def _handed_over(result: dict) -> bool:
    """True if the run ended by handing the alert to a person; prints the hand-over."""
    if result["outcome"] not in (HANDED_TO_ANALYST, compliance_agent.SANCTIONS_HIT):
        return False
    print(f"\nHANDED TO ANALYST: {result['reason']}")
    if result.get("finguard_request_id"):
        print(f"  FinGuard audit record: {result['finguard_request_id']}")
    return True


async def _run_agents(alert: dict, source: DataSource, law_cache: LawSearchCache,
                      trace: RunTrace) -> tuple[dict, Optional[dict]]:
    """Both agents through one FinGuard process. The second result is None if the first handed over."""
    started = time.perf_counter()
    async with open_finguard() as client:
        trace.record("run", "start FinGuard", (time.perf_counter() - started) * 1000)
        found = await investigation_agent.investigate(
            alert, FinGuardSession(client, investigation_agent.AGENT, trace), source.lookup, source.trail, trace=trace)
        _print_steps(investigation_agent.AGENT, found)
        if _handed_over(found):
            return found, None
        checked = await compliance_agent.check_compliance(
            alert, found.get("party_tokens", []), FinGuardSession(client, compliance_agent.AGENT, trace),
            law_cache.search, trace=trace)
        _print_steps(compliance_agent.AGENT, checked)
        _handed_over(checked)
        return found, checked


def _print_results(found: dict, checked: dict) -> None:
    print("\nfacts (masked by FinGuard):")
    print(found["facts"])
    if found.get("trail"):
        print("\nmoney trail (masked by FinGuard):")
        print(found["trail"])
    if checked.get("needs_review"):
        print("\nsanctions: possible match, a person must review")
    if checked.get("law"):
        print("\nlaw that applies:")
        for item in checked["law"]:
            print(f"  [{item['jurisdiction']}] {item['citation']}  {item['title']}  (similarity {item['similarity']})")


async def main(alert_id: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # law titles have dashes Windows consoles may not print
    source = get_source()
    alert = source.load_alert(alert_id)
    if alert is None:
        print(f"no alert {alert_id} in {source.alerts_file.name} (data source: {source.name})")
        return
    print(f"{alert_id} ({alert['case_id']}, {alert['transaction_id']})  data source: {source.name}")
    law_cache, trace = LawSearchCache(), RunTrace()
    try:
        found, checked = await _run_agents(alert, source, law_cache, trace)
        if checked is not None and checked["outcome"] == compliance_agent.LAW_READY:
            _print_results(found, checked)
    finally:  # timings are printed even when a run fails: that is when they are most useful
        print("\ntime per step (ms):")
        print(trace.table())
        print(f"\nlaw-search cache: {law_cache.hits} hits, {law_cache.misses} misses")


if __name__ == "__main__":
    anyio.run(main, sys.argv[1] if len(sys.argv) > 1 else "ALT-2026-901")
