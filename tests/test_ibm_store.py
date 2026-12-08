"""Loading IBM's AML files into DuckDB, with tiny made-up files in IBM's exact format. No real data needed."""
from __future__ import annotations

import pytest

from src.data_sources.ibm_store import IbmStoreError, connect, ibm_lookup, load, parse_patterns

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering")
CYCLE = [  # A -> B -> C -> A, all laundering
    "2022/09/01 00:03,010,800A,020,800B,100.00,Euro,100.00,Euro,ACH,1",
    "2022/09/01 02:52,020,800B,0030,800C,90.00,Euro,90.00,Euro,ACH,1",
    "2022/09/02 08:44,0030,800C,010,800A,80.00,Euro,80.00,Euro,ACH,1",
]
NORMAL = [
    "2022/09/01 00:20,010,800A,010,800A,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0",
    "2022/09/01 00:21,020,800B,0030,800D,0.01,US Dollar,0.01,US Dollar,Cheque,0",
    "2022/09/01 00:21,020,800B,0030,800D,0.01,US Dollar,0.01,US Dollar,Cheque,0",  # same fields twice
]
PATTERNS = "\n".join([
    "BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops", *CYCLE, "END LAUNDERING ATTEMPT - CYCLE", "",
    "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out",
    "2022/09/03 10:00,010,800A,020,800B,5.00,Yuan,5.00,Yuan,ACH,1",  # not in the CSV
    NORMAL[1],                                                       # matches two CSV lines
    "END LAUNDERING ATTEMPT - FAN-OUT", "",
])


@pytest.fixture()
def store(tmp_path):
    csv, patterns, db = tmp_path / "trans.csv", tmp_path / "patterns.txt", tmp_path / "out" / "ibm.duckdb"
    csv.write_text("\n".join([HEADER, *CYCLE, *NORMAL]) + "\n", encoding="utf-8")
    patterns.write_text(PATTERNS, encoding="utf-8")
    report = load(csv, patterns, db)
    con = connect(db)
    yield report, con
    con.close()


def test_patterns_file_is_read_case_by_case():
    cases = parse_patterns(PATTERNS.splitlines())
    assert [(c["pattern"], c["detail"], len(c["rows"])) for c in cases] == [
        ("CYCLE", "Max 3 hops", 3), ("FAN-OUT", "Max 2-degree Fan-Out", 2)]


def test_the_report_counts_everything(store):
    report, _ = store
    assert report["transactions"] == 6
    assert report["accounts"] == 4                      # banks + accounts: 010_800A, 020_800B, 0030_800C, 0030_800D
    assert report["laundering_transactions"] == 3
    assert report["cases_by_pattern"] == {"CYCLE": 1, "FAN-OUT": 1}
    assert (report["case_rows"], report["case_rows_found"], report["case_rows_on_several_lines"]) == (5, 4, 1)


def test_transaction_numbers_follow_the_file_lines(store):
    _, con = store
    first = con.execute("SELECT amount_paid, paid_currency FROM payments WHERE txn_number = 1").fetchone()
    last = con.execute("SELECT payment_format FROM payments WHERE txn_number = 6").fetchone()
    assert first == (100.0, "Euro") and last == ("Cheque",)


def test_bank_codes_keep_their_leading_zeros(store):
    _, con = store
    assert ("0030", "800C") in con.execute("SELECT bank, account FROM accounts").fetchall()


def test_a_cycle_case_points_to_its_three_transactions(store):
    _, con = store
    rows = con.execute("""SELECT p.txn_number FROM case_payments p JOIN laundering_cases c USING (case_number)
                          WHERE c.pattern = 'CYCLE' ORDER BY p.row_in_case""").fetchall()
    assert [r[0] for r in rows] == [1, 2, 3]


def test_lookup_shows_one_payment_in_the_source_shape(store):
    _, con = store
    text = ibm_lookup("TXN-2", con)
    assert text.splitlines()[0] == "TXN-2:"
    assert "  amount_paid: 90.00 Euro" in text and "payment_format: ACH" in text
    payer = con.execute("SELECT payer FROM payments WHERE txn_number = 2").fetchone()[0]
    assert f"  customer_id: {payer}" in text and f"from_account: CUST-{payer}" in text


def test_lookup_never_shows_the_answer(store):
    _, con = store
    text = ibm_lookup("TXN-1", con).lower()
    assert "laundering" not in text and "pattern" not in text and "cycle" not in text


def test_unknown_payment_is_not_found_and_a_bad_id_is_refused(store):
    _, con = store
    assert ibm_lookup("TXN-999", con) == "TXN-999: not found"
    with pytest.raises(IbmStoreError):
        ibm_lookup("TXN-1; DROP TABLE payments", con)


def test_the_tools_cannot_write(store):
    _, con = store
    with pytest.raises(Exception):
        con.execute("DELETE FROM payments")


def test_missing_database_says_how_to_build_it(tmp_path):
    with pytest.raises(IbmStoreError, match="python -m src.data_sources.ibm_store"):
        connect(tmp_path / "none.duckdb")
