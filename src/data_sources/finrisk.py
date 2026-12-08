"""The FinRisk data source: FinRisk's payments table in SQL Server, read-only.

This is the same code FinIntel used before the data source layer existed: transaction_lookup and
money_trail, unchanged. Only where they are chosen from has moved.

Good for: showing the three systems working together (FinRisk detects, FinIntel investigates,
FinGuard checks). Not for measuring accuracy: the table has no planted laundering to compare with.
"""
from __future__ import annotations

from pathlib import Path

from src.data_sources.source import DataSource
from src.tools.money_trail import money_trail
from src.tools.transaction_lookup import transaction_lookup

ALERTS_FILE = Path(__file__).resolve().parents[2] / "data" / "alerts" / "sample_alerts.json"

FINRISK = DataSource(name="finrisk", lookup=transaction_lookup, trail=money_trail, alerts_file=ALERTS_FILE)
