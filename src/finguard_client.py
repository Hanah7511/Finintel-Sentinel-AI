"""How FinIntel talks to FinGuard.

FinIntel never imports FinGuard's code. It starts FinGuard's MCP server as a separate program,
with FinGuard's own Python and FinGuard's own .env, and talks to it over stdin/stdout: the same
door any agent uses.

Each agent gets its own FinGuardSession. The session adds the agent's name and secret key to
every call in code, so the key never appears in a prompt, a tool parameter or a log line.
If FinGuard refuses, the session raises FinGuardRefused: the caller must stop, never continue.

Needs in .env:  FINGUARD_DIR and AGENT_KEY_INVESTIGATION (same value as in FinGuard's .env).
Run from the repo root:  python -m src.finguard_client     (checks that both sides connect)
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import anyio
from dotenv import load_dotenv
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from src.run_trace import RunTrace

# FinGuard tools that ask who is calling. The others (scan_documents, get_policy_info) do not.
SIGNED_TOOLS = frozenset({
    "finguard_assess_risk",
    "finguard_validate_tool_call",
    "finguard_pii_and_compliance_check",
    "finguard_sanctions_screen",
    "finguard_validate_grounding",
    "finguard_finalize_check",
})

# Which .env variable holds each agent's key.
KEY_VARIABLES = {
    "investigation_agent": "AGENT_KEY_INVESTIGATION",
    "compliance_agent": "AGENT_KEY_COMPLIANCE",
}

# The first call loads FinGuard's models, which can take a minute on a laptop.
CALL_TIMEOUT_SECONDS = 180.0


class FinGuardError(Exception):
    """FinGuard could not be started, or FinIntel is missing a setting."""


class FinGuardRefused(Exception):
    """FinGuard said no (or failed). Stop: never continue after this."""


def finguard_server() -> StdioServerParameters:
    """How to start FinGuard: its own Python, run inside its own folder so it reads its own .env.

    No env is passed, so FinGuard gets only the basic system variables, never FinIntel's secrets.
    """
    load_dotenv()
    folder = os.getenv("FINGUARD_DIR")
    if not folder:
        raise FinGuardError("FINGUARD_DIR is not set in .env")
    root = Path(folder)
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        raise FinGuardError(f"FinGuard's Python was not found at {python}")
    return StdioServerParameters(command=str(python), args=["-m", "src.mcp_server.server"], cwd=str(root))


@asynccontextmanager
async def open_finguard() -> AsyncIterator[Client]:
    """Start FinGuard, connect, and stop it again at the end of the block. One FinGuard for all agents."""
    async with Client(finguard_server()) as client:
        yield client


class FinGuardSession:
    """One agent's line to FinGuard. Holds the agent's key; never shows it."""

    def __init__(self, client: Client, agent_name: str, trace: Optional[RunTrace] = None) -> None:
        variable = KEY_VARIABLES.get(agent_name)
        if variable is None:
            raise FinGuardError(f"unknown agent {agent_name!r}")
        load_dotenv()
        key = os.getenv(variable)
        if not key:
            raise FinGuardError(f"{variable} is not set in .env")
        self._client = client
        self._key = key
        self.agent_name = agent_name
        self._trace = trace  # optional: times each call inside the agent step that made it

    def __repr__(self) -> str:
        return f"FinGuardSession(agent_name={self.agent_name!r})"  # the key stays out of logs

    async def call(self, tool: str, **arguments: Any) -> dict[str, Any]:
        """Call one FinGuard tool and return its answer. A refusal raises FinGuardRefused."""
        if tool in SIGNED_TOOLS:
            arguments = {**arguments, "agent_name": self.agent_name, "agent_key": self._key}
        started = time.perf_counter()
        result = await self._client.call_tool(tool, arguments, read_timeout_seconds=CALL_TIMEOUT_SECONDS)
        if self._trace is not None:
            self._trace.finguard_call((time.perf_counter() - started) * 1000)
        if result.is_error:
            reason = result.content[0].text if result.content else "no reason given"
            raise FinGuardRefused(f"{tool}: {reason}")
        return result.structured_content or {}


async def _check() -> None:
    """Connect, read the policy version, and ask permission for one lookup. Nothing is run."""
    async with open_finguard() as client:
        investigation = FinGuardSession(client, "investigation_agent")
        policy = await investigation.call("finguard_get_policy_info")
        print(f"connected: FinGuard policy {policy.get('active_policy_version')}")
        permit = await investigation.call(
            "finguard_validate_tool_call",
            tool_name="transaction_lookup",
            parameters={"transaction_id": "TXN-1"},
            case_id="CASE-2026-901",
        )
        print(f"may investigation_agent run transaction_lookup TXN-1? approved={permit['approved']} ({permit['reason']})")


if __name__ == "__main__":
    anyio.run(_check)
