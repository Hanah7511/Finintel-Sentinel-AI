"""FinIntel's own tool: read ONE transaction from FinRisk's SQL Server.

Read-only. The agent never writes SQL: it gives an id such as TXN-1, and this file runs one
fixed query with the id as a parameter. The answer columns FinRisk is graded on
(fraud_label, label_source, fraud_rule_name) are never selected.

Run from the repo root:  python -m src.tools.transaction_lookup TXN-1
"""
from __future__ import annotations

import os
import re
import sys
import warnings
from functools import lru_cache
from typing import Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SAWarning

# SQL Server 2025 reports version 17, which SQLAlchemy 2.0.46 does not know yet. Our one
# plain SELECT does not depend on it, so only this exact warning is silenced.
warnings.filterwarnings("ignore", message="Unrecognized server version info", category=SAWarning)

TABLE = "dbo.finrisk_modeling_dataset"

# The table stores amounts in THOUSANDS of USD; FinRisk multiplies the same two columns.
AMOUNT_MULTIPLIER = 1000.0
AMOUNT_COLUMNS = ("amount_usd_equivalent", "customer_avg_amount_30d")

# What the agent may see. Never add the answer columns here.
COLUMNS = (
    "payment_id",
    "customer_id",
    "payment_timestamp",
    "amount_usd_equivalent",
    "payment_method",
    "transaction_direction",
    "counterparty_country",
    "customer_avg_amount_30d",
    "transaction_frequency_24h",
    "structuring_flag",
    "velocity_score",
    "new_device_flag",
)

# Same shape FinGuard's policy allows: TXN- and 1 to 12 digits.
TXN_ID = re.compile(r"^TXN-([0-9]{1,12})$")


class TransactionLookupError(Exception):
    """The id is not in the TXN-<digits> form."""


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """One connection pool, made on first use. Same settings as FinRisk (Windows login)."""
    server = os.getenv("FINRISK_SQL_SERVER", r"localhost\SQLEXPRESS")
    database = os.getenv("FINRISK_SQL_DATABASE", "FinRiskIntelDB")
    driver = os.getenv("FINRISK_SQL_DRIVER", "ODBC Driver 17 for SQL Server")
    url = (
        f"mssql+pyodbc://@{server}/{database}"
        f"?driver={driver.replace(' ', '+')}&trusted_connection=yes"
    )
    return create_engine(url, pool_pre_ping=True)


def to_payment_id(transaction_id: str) -> int:
    """TXN-1 -> 1. Anything else is refused before the database is touched."""
    match = TXN_ID.match(transaction_id)
    if not match:
        raise TransactionLookupError(f"bad transaction id {transaction_id!r}: expected TXN-<digits>")
    return int(match.group(1))


def transaction_lookup(transaction_id: str, engine: Optional[Engine] = None) -> str:
    """Return one payment as plain text, or a 'not found' line. Tests pass their own engine."""
    payment_id = to_payment_id(transaction_id)
    query = text(f"SELECT {', '.join(COLUMNS)} FROM {TABLE} WHERE payment_id = :pid")
    with (engine or get_engine()).connect() as conn:
        row = conn.execute(query, {"pid": payment_id}).mappings().first()

    if row is None:
        return f"{transaction_id}: not found"

    facts = dict(row)
    for col in AMOUNT_COLUMNS:
        if facts[col] is not None:
            facts[col] = round(float(facts[col]) * AMOUNT_MULTIPLIER, 2)

    lines = [f"{transaction_id}:"]
    lines += [f"  {name}: {value}" for name, value in facts.items() if name != "payment_id"]
    return "\n".join(lines)


if __name__ == "__main__":
    print(transaction_lookup(sys.argv[1] if len(sys.argv) > 1 else "TXN-1"))
