"""IBM's AML transactions in a DuckDB file: loaded once, then read-only lookups for the IBM data source.

The data: IBM "Transactions for Anti Money Laundering", HI-Small (Altman et al., 2023; data licence
CDLA-Sharing-1.0). About 5 million synthetic transactions between bank accounts, and 370 laundering
cases, each labelled with its pattern (FAN-IN, CYCLE, SCATTER-GATHER, ...) and its exact transactions.
The files stay where FinRisk keeps them; FinIntel only reads them. The data is never committed.

What the load makes (one DuckDB file, outside OneDrive, see IBM_DB_PATH):
  accounts          account_number <-> bank + account. Shown to the agents as CUST-<account_number>
  payments          one row per transaction, txn_number = its line in the CSV. Shown as TXN-<txn_number>
  answer_labels     is_laundering per transaction        } the answers. Kept in their own tables, so
  laundering_cases  pattern of each of the 370 cases     } the agents' tools (which read only accounts
  case_payments     which transactions make up each case } and payments) cannot show them by mistake

Why the numbers: FinGuard only lets money_trail and transaction_lookup run on ids shaped CUST-<digits>
and TXN-<digits>. IBM's ids (bank "021174", account "800737690") are mapped to numbers, so FinGuard's
policy needs no change.

Why DuckDB: a database in one file, no server. It loads the 454 MB CSV in about a minute and finds
all payments of one account in milliseconds, without holding 5 million payments in memory.

Amounts keep their own currency (15 currencies, including Bitcoin): no exchange rates are invented.

Run from the repo root (once, takes a few minutes):  python -m src.data_sources.ibm_store
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

import duckdb
from dotenv import load_dotenv

TRANS_FILE = "HI-Small_Trans.csv"
PATTERNS_FILE = "HI-Small_Patterns.txt"
DEFAULT_DB_PATH = Path.home() / "finintel_data" / "ibm_aml.duckdb"  # outside OneDrive: never synced
MEMORY_LIMIT = "2GB"  # this laptop has 7.7 GB, shared with SQL Server, FinGuard and the search model

# The CSV header repeats "Account", so columns are named here, by position. Everything is read as
# text first: bank codes have leading zeros ("010"), and matching the patterns file is done on the text.
RAW_COLUMNS = {
    "ts": "VARCHAR", "from_bank": "VARCHAR", "from_account": "VARCHAR", "to_bank": "VARCHAR",
    "to_account": "VARCHAR", "amount_received": "VARCHAR", "receiving_currency": "VARCHAR",
    "amount_paid": "VARCHAR", "payment_currency": "VARCHAR", "payment_format": "VARCHAR",
    "is_laundering": "VARCHAR",
}
MATCH_COLUMNS = [c for c in RAW_COLUMNS if c != "is_laundering"]

TXN_ID = re.compile(r"^TXN-([0-9]{1,12})$")
BEGIN = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z-]+)(?::\s*(.*))?$")


class IbmStoreError(Exception):
    """Missing files or database, or an id in the wrong shape."""


def paths() -> tuple[Optional[Path], Path]:
    """IBM_AML_DIR (where FinRisk keeps the IBM files) and IBM_DB_PATH, from .env."""
    load_dotenv()
    data_dir = os.getenv("IBM_AML_DIR")
    return (Path(data_dir) if data_dir else None), Path(os.getenv("IBM_DB_PATH") or DEFAULT_DB_PATH)


def parse_patterns(lines: list[str]) -> list[dict]:
    """The patterns file -> one dict per laundering case: number, pattern, detail, rows (as text fields)."""
    cases, current = [], None
    for line in (raw.strip() for raw in lines):
        begin = BEGIN.match(line)
        if begin:
            current = {"case_number": len(cases) + 1, "pattern": begin.group(1),
                       "detail": (begin.group(2) or "").strip(), "rows": []}
            cases.append(current)
        elif line.startswith("END LAUNDERING ATTEMPT"):
            current = None
        elif line and current is not None:
            current["rows"].append(line.split(","))
    return cases


def load(trans_csv: Path, patterns_txt: Path, db_path: Path) -> dict:
    """Build the DuckDB file from IBM's two files. Replaces an older file. Returns counts for the report."""
    for f in (trans_csv, patterns_txt):
        if not f.exists():
            raise IbmStoreError(f"not found: {f}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".loading")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    try:
        con.execute(f"SET memory_limit = '{MEMORY_LIMIT}'")
        con.execute("SET preserve_insertion_order = true")  # so txn_number is the line order of the file
        columns = ", ".join(f"'{name}': '{kind}'" for name, kind in RAW_COLUMNS.items())
        con.execute(f"""
            CREATE TEMP TABLE raw AS
            SELECT row_number() OVER () AS txn_number, *
            FROM read_csv(?, header = true, columns = {{{columns}}})
        """, [str(trans_csv)])

        con.execute("""
            CREATE TABLE accounts AS
            SELECT row_number() OVER (ORDER BY bank, account) AS account_number, bank, account
            FROM (SELECT from_bank AS bank, from_account AS account FROM raw
                  UNION SELECT to_bank, to_account FROM raw)
        """)
        con.execute("""
            CREATE TABLE payments AS
            SELECT r.txn_number,
                   strptime(r.ts, '%Y/%m/%d %H:%M') AS ts,
                   p.account_number AS payer, q.account_number AS payee,
                   CAST(r.amount_paid AS DOUBLE) AS amount_paid, r.payment_currency AS paid_currency,
                   CAST(r.amount_received AS DOUBLE) AS amount_received, r.receiving_currency AS received_currency,
                   r.payment_format
            FROM raw r
            JOIN accounts p ON p.bank = r.from_bank AND p.account = r.from_account
            JOIN accounts q ON q.bank = r.to_bank AND q.account = r.to_account
            ORDER BY r.txn_number
        """)
        con.execute("CREATE TABLE answer_labels AS SELECT txn_number, CAST(is_laundering AS INTEGER) AS is_laundering FROM raw")

        cases = parse_patterns(patterns_txt.read_text(encoding="utf-8").splitlines())
        con.execute("CREATE TABLE laundering_cases (case_number INTEGER, pattern VARCHAR, detail VARCHAR)")
        con.executemany("INSERT INTO laundering_cases VALUES (?, ?, ?)",
                        [(c["case_number"], c["pattern"], c["detail"]) for c in cases])
        con.execute(f"CREATE TEMP TABLE case_rows (case_number INTEGER, row_in_case INTEGER, "
                    f"{', '.join(f'{c} VARCHAR' for c in RAW_COLUMNS)})")
        con.executemany(f"INSERT INTO case_rows VALUES ({', '.join('?' * (len(RAW_COLUMNS) + 2))})",
                        [(c["case_number"], i, *row) for c in cases for i, row in enumerate(c["rows"], 1)
                         if len(row) == len(RAW_COLUMNS)])
        # A case's transaction is found in the CSV by all its fields. The same fields can appear on more
        # than one line; the report counts that, so nothing is matched silently.
        on = " AND ".join(f"c.{col} = r.{col}" for col in MATCH_COLUMNS)
        con.execute(f"""
            CREATE TABLE case_payments AS
            SELECT DISTINCT c.case_number, c.row_in_case, r.txn_number
            FROM case_rows c JOIN raw r ON {on}
        """)

        for table, column in (("payments", "txn_number"), ("payments", "payer"), ("payments", "payee")):
            con.execute(f"CREATE INDEX idx_{table}_{column} ON {table}({column})")

        report = {
            "transactions": con.execute("SELECT count(*) FROM payments").fetchone()[0],
            "accounts": con.execute("SELECT count(*) FROM accounts").fetchone()[0],
            "laundering_transactions": con.execute("SELECT sum(is_laundering) FROM answer_labels").fetchone()[0],
            "cases": len(cases),
            "case_rows": sum(len(c["rows"]) for c in cases),
            "case_rows_found": con.execute("SELECT count(DISTINCT (case_number, row_in_case)) FROM case_payments").fetchone()[0],
            "case_rows_on_several_lines": con.execute(
                "SELECT count(*) FROM (SELECT case_number, row_in_case FROM case_payments "
                "GROUP BY ALL HAVING count(*) > 1)").fetchone()[0],
            "cases_by_pattern": dict(con.execute(
                "SELECT pattern, count(*) FROM laundering_cases GROUP BY pattern ORDER BY 2 DESC").fetchall()),
        }
    finally:
        con.close()
    db_path.unlink(missing_ok=True)
    tmp.replace(db_path)  # the finished file replaces the old one only when the whole load worked
    return report


def connect(db_path: Optional[Path] = None) -> duckdb.DuckDBPyConnection:
    """Read-only: the tools can never change the data. Several runs may read at once."""
    path = db_path or paths()[1]
    if not path.exists():
        raise IbmStoreError(f"no IBM database at {path}: run python -m src.data_sources.ibm_store")
    return duckdb.connect(str(path), read_only=True)


def to_txn_number(transaction_id: str) -> int:
    match = TXN_ID.match(transaction_id)
    if not match:
        raise IbmStoreError(f"bad transaction id {transaction_id!r}: expected TXN-<digits>")
    return int(match.group(1))


def ibm_lookup(transaction_id: str, con: Optional[duckdb.DuckDBPyConnection] = None) -> str:
    """One IBM payment as text, in the shape every data source uses. Reads only the payments table."""
    number = to_txn_number(transaction_id)
    own = con is None
    con = con or connect()
    try:
        row = con.execute("""
            SELECT ts, payer, payee, amount_paid, paid_currency, amount_received, received_currency, payment_format
            FROM payments WHERE txn_number = ?
        """, [number]).fetchone()
    finally:
        if own:
            con.close()
    if row is None:
        return f"{transaction_id}: not found"
    ts, payer, payee, paid, paid_cur, received, received_cur, fmt = row
    return "\n".join([
        f"{transaction_id}:",
        f"  customer_id: {payer}",
        f"  payment_timestamp: {ts:%Y-%m-%d %H:%M}",
        f"  from_account: CUST-{payer}",
        f"  to_account: CUST-{payee}",
        f"  amount_paid: {paid:.2f} {paid_cur}",
        f"  amount_received: {received:.2f} {received_cur}",
        f"  payment_format: {fmt}",
    ])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir, db_path = paths()
    if data_dir is None:
        raise SystemExit("set IBM_AML_DIR in .env: the folder with HI-Small_Trans.csv and HI-Small_Patterns.txt")
    started = time.perf_counter()
    r = load(data_dir / TRANS_FILE, data_dir / PATTERNS_FILE, db_path)
    print("\n--- IBM AML data loaded ------------------------")
    print(f"Transactions          : {r['transactions']:,}")
    print(f"Accounts              : {r['accounts']:,}")
    print(f"Laundering txns       : {r['laundering_transactions']:,} (labels kept in answer_labels)")
    print(f"Laundering cases      : {r['cases']}  {r['cases_by_pattern']}")
    print(f"Case rows found in CSV: {r['case_rows_found']:,} of {r['case_rows']:,}"
          f"  ({r['case_rows_on_several_lines']} matched more than one line)")
    print(f"Saved to              : {db_path}  ({db_path.stat().st_size / 1e6:,.0f} MB)")
    print(f"Time                  : {time.perf_counter() - started:,.0f} s")
    print("------------------------------------------------\n")


if __name__ == "__main__":
    main()
