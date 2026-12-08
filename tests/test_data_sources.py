"""The data source layer: which source is chosen, and that FinRisk's source is the same code as before."""
from __future__ import annotations

import pytest

from src.data_sources.source import DEFAULT_SOURCE, UnknownDataSource, get_source
from src.tools.money_trail import money_trail
from src.tools.transaction_lookup import transaction_lookup


def test_finrisk_is_the_default(monkeypatch):
    monkeypatch.setattr("src.data_sources.source.load_dotenv", lambda: None)  # ignore the real .env
    monkeypatch.delenv("DATA_SOURCE", raising=False)
    assert DEFAULT_SOURCE == "finrisk"
    assert get_source().name == "finrisk"


def test_data_source_from_the_environment(monkeypatch):
    monkeypatch.setattr("src.data_sources.source.load_dotenv", lambda: None)
    monkeypatch.setenv("DATA_SOURCE", " FinRisk ")
    assert get_source().name == "finrisk"


def test_an_unknown_source_is_refused_with_the_choices():
    with pytest.raises(UnknownDataSource, match="finrisk"):
        get_source("bigquery")


def test_finrisk_source_is_the_same_code_as_before():
    """The layer moved where the tools are chosen from; it did not change them."""
    source = get_source("finrisk")
    assert source.lookup is transaction_lookup and source.trail is money_trail


def test_finrisk_alerts_load_by_id():
    source = get_source("finrisk")
    alert = source.load_alert("ALT-2026-901")
    assert alert["transaction_id"] == "TXN-1" and alert["case_id"] == "CASE-2026-901"
    assert source.load_alert("ALT-NOPE") is None
