"""Run one alert through the agents that exist so far: Investigation, then Compliance.

One FinGuard process serves both agents; each agent signs its calls with its own key.
The Compliance agent runs only if the investigation finished with facts.

Run from the repo root:  python -m src.run_alert ALT-2026-901
"""
from __future__ import annotations

import sys

import anyio

from src.agents import compliance_agent, investigation_agent
from src.finguard_client import FinGuardSession, open_finguard
from src.rag.law_cache import LawSearchCache


def _print_steps(agent: str, result: dict) -> None:
    for step in result.get("steps", []):
        print(f"  [{agent}] {step}")
    print(f"  [{agent}] outcome: {result['outcome']}" + (f" - {result['reason']}" if result.get("reason") else ""))


async def main(alert_id: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # law titles have dashes Windows consoles may not print
    alert = investigation_agent.load_alert(alert_id)
    if alert is None:
        print(f"no alert {alert_id}")
        return
    print(f"{alert_id} ({alert['case_id']}, {alert['transaction_id']})")
    law_cache = LawSearchCache()

    async with open_finguard() as client:
        found = await investigation_agent.investigate(alert, FinGuardSession(client, investigation_agent.AGENT))
        _print_steps(investigation_agent.AGENT, found)
        if found["outcome"] != investigation_agent.FACTS_READY:
            return
        checked = await compliance_agent.check_compliance(
            alert, found.get("party_tokens", []), FinGuardSession(client, compliance_agent.AGENT), law_cache.search
        )
        _print_steps(compliance_agent.AGENT, checked)

    print("\nfacts (masked by FinGuard):")
    print(found["facts"])
    if checked.get("needs_review"):
        print("\nsanctions: possible match, a person must review")
    if checked.get("law"):
        print("\nlaw that applies:")
        for item in checked["law"]:
            print(f"  [{item['jurisdiction']}] {item['citation']}  {item['title']}  (similarity {item['similarity']})")
    print(f"\nlaw-search cache: {law_cache.hits} hits, {law_cache.misses} misses")


if __name__ == "__main__":
    anyio.run(main, sys.argv[1] if len(sys.argv) > 1 else "ALT-2026-901")
