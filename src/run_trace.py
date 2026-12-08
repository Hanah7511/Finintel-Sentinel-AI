"""Time per step for one alert run, across every agent: which step is slow, and how much of it is FinGuard.

Every agent step (a LangGraph node) is timed, and every FinGuard call is timed and counted inside the
step that made it. At the end, table() shows one line per step:

    agent                step                    ms   of which FinGuard
    investigation_agent  assess_risk            410   405 (1 call)
    investigation_agent  trace_and_mask        3150   120 (1 call)   <- the rest is building the graph

Only names and times are recorded, never data, so the trace is safe to print or store.
"""
from __future__ import annotations

import functools
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterator, Optional


@dataclass
class Step:
    agent: str
    name: str
    ms: float = 0.0
    finguard_ms: float = 0.0
    finguard_calls: int = 0


class RunTrace:
    def __init__(self) -> None:
        self.steps: list[Step] = []
        self._active: Optional[Step] = None
        self._started = time.perf_counter()

    @contextmanager
    def step(self, agent: str, name: str) -> Iterator[Step]:
        """Time one step. Steps run one after another, so one active step at a time is enough."""
        current, outer = Step(agent, name), self._active
        self._active = current
        started = time.perf_counter()
        try:
            yield current
        finally:
            current.ms = (time.perf_counter() - started) * 1000
            self._active = outer
            self.steps.append(current)

    def node(self, agent: str, name: str, fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        """Wrap a LangGraph node so it is timed as one step."""
        @functools.wraps(fn)
        async def timed(*args: Any, **kwargs: Any) -> Any:
            with self.step(agent, name):
                return await fn(*args, **kwargs)
        return timed

    def record(self, agent: str, name: str, ms: float) -> None:
        """Add a step that was timed elsewhere, e.g. starting FinGuard inside an `async with`."""
        self.steps.append(Step(agent, name, ms))

    def finguard_call(self, ms: float) -> None:
        """Called by FinGuardSession after each call: counted inside the step that made it."""
        if self._active is not None:
            self._active.finguard_ms += ms
            self._active.finguard_calls += 1

    def total_ms(self) -> float:
        return (time.perf_counter() - self._started) * 1000

    def table(self) -> str:
        rows = [f"  {'agent':<20} {'step':<24} {'ms':>8}   of which FinGuard"]
        for s in self.steps:
            fg = f"{s.finguard_ms:>8.0f} ({s.finguard_calls} call{'s' if s.finguard_calls != 1 else ''})" if s.finguard_calls else ""
            rows.append(f"  {s.agent:<20} {s.name:<24} {s.ms:>8.0f}   {fg}")
        timed = sum(s.ms for s in self.steps if s.agent != "run")  # "run" steps are outside the agents
        rows.append(f"  {'':<20} {'whole run':<24} {self.total_ms():>8.0f}   (agent steps: {timed:.0f})")
        return "\n".join(rows)


def timed_node(trace: Optional[RunTrace], agent: str, name: str, fn: Callable[..., Awaitable[Any]]):
    """The node itself when there is no trace (tests), otherwise the timed node."""
    return trace.node(agent, name, fn) if trace else fn
