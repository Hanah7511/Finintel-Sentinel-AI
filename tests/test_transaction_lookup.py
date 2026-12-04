"""transaction_lookup against a tiny in-memory copy of FinRisk's table. No SQL Server needed."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from src.tools.transaction_lookup import COLUMNS, TransactionLookupError, to_payment_id, transaction_lookup


@pytest.fixture
def engine():
    """SQLite stand-in for FinRiskIntelDB: same table name (dbo.finrisk_modeling_dataset), plus a label column."""
    eng = create_engine("sqlite://", poolclass=StaticPool)  # one shared connection, so the ATTACH stays
    with eng.begin() as conn:
        conn.exec_driver_sql("ATTACH DATABASE ':memory:' AS dbo")
        columns = ", ".join(COLUMNS + ("fraud_label",))
        conn.exec_driver_sql(f"CREATE TABLE dbo.finrisk_modeling_dataset ({columns})")
        conn.exec_driver_sql(
            "INSERT INTO dbo.finrisk_modeling_dataset VALUES "
            "(1, 1, '2026-04-05 03:45:12', 4.32912, 'CARD', 'INBOUND', 'Singapore', 3.53818, 5, 0, 0.2, 1, 1)"
        )
    return eng


def test_good_id_becomes_a_number():
    assert to_payment_id("TXN-1") == 1
    assert to_payment_id("TXN-000123") == 123


@pytest.mark.parametrize("bad", ["1", "TXN-", "TXN-1 OR 1=1", "TXN-1; DROP TABLE x", "txn-1", "TXN-1234567890123"])
def test_bad_ids_are_refused_before_the_database(bad):
    with pytest.raises(TransactionLookupError):
        to_payment_id(bad)


def test_amounts_come_back_in_real_dollars(engine):
    text = transaction_lookup("TXN-1", engine)
    assert "amount_usd_equivalent: 4329.12" in text
    assert "customer_avg_amount_30d: 3538.18" in text


def test_answer_columns_are_never_shown(engine):
    text = transaction_lookup("TXN-1", engine)
    assert "fraud_label" not in text
    assert "payment_id" not in text  # the id is already in the first line as TXN-1


def test_missing_payment_says_not_found(engine):
    assert transaction_lookup("TXN-99", engine) == "TXN-99: not found"
