"""Where FinIntel's transaction data comes from: one small layer, so the agents never need to know.

A data source is three things:
  lookup(transaction_id) -> text   one payment, as "TXN-<n>:" followed by "  name: value" lines
  trail(customer_id)     -> text   the money trail around one account
  alerts file                       alerts in FinGuard's alert format

The agents, FinGuard's checks, the law search and the SAR draft are the same for every source.
Only this layer changes. Choose the source with DATA_SOURCE in .env:
  DATA_SOURCE=finrisk   FinRisk's payments table in SQL Server (the default)
  DATA_SOURCE=ibm       IBM's labelled AML transactions (added later: right answers known, for measuring)

Rules every source must keep, because FinGuard's policy and the agent rely on them:
- transaction ids are TXN-<digits>, account ids for the trail are CUST-<digits>
  (FinGuard checks these exact shapes before a tool may run);
- lookup text has a "customer_id: <digits>" line, which tells the agent whose trail to follow;
- lookup returns "<id>: not found" for an unknown payment, and trail returns a line containing
  "not found" for an unknown account (both are normal answers, not errors);
- no answer columns: a source never shows the labels its data is graded on.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from dotenv import load_dotenv

DEFAULT_SOURCE = "finrisk"


@dataclass(frozen=True)
class DataSource:
    name: str
    lookup: Callable[[str], str]
    trail: Callable[[str], str]
    alerts_file: Path

    def load_alert(self, alert_id: str) -> Optional[dict[str, Any]]:
        """One alert by id from this source's alerts file, or None."""
        alerts = json.loads(self.alerts_file.read_text(encoding="utf-8"))["alerts"]
        return next((a for a in alerts if a["alert_id"] == alert_id), None)


def _finrisk() -> DataSource:
    from src.data_sources.finrisk import FINRISK  # imported only when chosen
    return FINRISK


# Each source is built only when it is chosen, so choosing one never loads another's database code.
SOURCES: dict[str, Callable[[], DataSource]] = {"finrisk": _finrisk}


class UnknownDataSource(Exception):
    """DATA_SOURCE names a source that does not exist."""


def get_source(name: Optional[str] = None) -> DataSource:
    """The source named here, else DATA_SOURCE from .env, else FinRisk."""
    if name is None:
        load_dotenv()
        name = os.getenv("DATA_SOURCE") or DEFAULT_SOURCE
    key = name.strip().lower()
    if key not in SOURCES:
        raise UnknownDataSource(f"unknown DATA_SOURCE {name!r}: choose one of {sorted(SOURCES)}")
    return SOURCES[key]()
