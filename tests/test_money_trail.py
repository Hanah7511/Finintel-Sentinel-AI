"""money_trail on small made-up graphs, and on an in-memory copy of FinRisk's table. No SQL Server."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from src.tools.money_trail import (COLUMNS, MoneyTrailError, build_graph, circles_through, load_graph, money_trail,
                                   to_customer_number)

_next_id = iter(range(1, 10_000))


def pay(customer, counterparty, direction="OUTBOUND", amount=1.0, day="2026-04-01"):
    """One row as FinRisk stores it: amounts in thousands of USD."""
    return SimpleNamespace(payment_id=next(_next_id), customer_id=customer, counterparty_account_id=counterparty,
                           transaction_direction=direction, amount_usd_equivalent=amount, payment_timestamp=day)


def test_good_id_becomes_a_number():
    assert to_customer_number("CUST-1") == 1


@pytest.mark.parametrize("bad", ["1", "CUST-", "CUST-1 OR 1=1", "cust-1", "TXN-1", "CUST-1234567890123"])
def test_bad_ids_are_refused_before_the_database(bad):
    with pytest.raises(MoneyTrailError):
        to_customer_number(bad)


def test_arrows_follow_the_direction_column():
    pg = build_graph([pay(1, 500, "OUTBOUND"), pay(1, 600, "INBOUND")])
    assert pg.graph.has_edge(1, 500)  # customer 1 paid 500
    assert pg.graph.has_edge(600, 1)  # 600 paid customer 1
    assert not pg.graph.has_edge(1, 600)


def test_repeated_payments_add_up_on_one_link():
    pg = build_graph([pay(1, 500, amount=2.0, day="2026-04-01"), pay(1, 500, amount=3.0, day="2026-04-09")])
    e = pg.graph[1][500]
    assert e["count"] == 2 and e["total"] == 5000.0  # thousands -> dollars
    assert (e["first"], e["last"]) == ("2026-04-01", "2026-04-09")


def test_a_circle_back_to_the_customer_is_found_with_its_payments():
    rows = [pay(1, 2, day="2026-04-01"), pay(2, 3, day="2026-04-02"), pay(3, 1, day="2026-04-03"), pay(1, 900)]
    pg = build_graph(rows)
    circles, out_of_order = circles_through(pg, 1)
    assert [c for c, _ in circles] == [[1, 2, 3]] and out_of_order == 0
    trail = money_trail("CUST-1", pg)
    assert "CUST-1 -> CUST-2 -> CUST-3 -> CUST-1" in trail
    assert f"TXN-{rows[0].payment_id} 2026-04-01" in trail


def test_a_circle_whose_payments_are_out_of_date_order_is_not_money_going_round():
    rows = [pay(1, 2, day="2026-04-05"), pay(2, 3, day="2026-04-01"), pay(3, 1, day="2026-04-09")]  # 2 paid 3 first
    circles, out_of_order = circles_through(build_graph(rows), 1)
    assert circles == [] and out_of_order == 1
    assert "not in date order" in money_trail("CUST-1", build_graph(rows))


def test_a_later_payment_on_the_same_link_can_complete_the_circle():
    rows = [pay(1, 2, day="2026-04-05"), pay(2, 3, day="2026-04-01"), pay(2, 3, day="2026-04-06"),
            pay(3, 1, day="2026-04-09")]
    circles, _ = circles_through(build_graph(rows), 1)
    assert [day for day, _ in circles[0][1]] == ["2026-04-05", "2026-04-06", "2026-04-09"]


def test_no_circle_says_none():
    assert "(up to 4 payments): none" in money_trail("CUST-1", build_graph([pay(1, 2)]))


def test_an_account_with_unusually_many_senders_is_flagged():
    rows = [pay(c, 777) for c in range(1, 41)]                            # 40 customers pay ACCT-777
    rows += [pay(c, 1000 + c) for c in range(1, 201)]                     # 200 accounts with one sender each
    trail = money_trail("CUST-1", build_graph(rows))
    assert "ACCT-777 receives from 40 accounts" in trail


def test_customers_and_outside_accounts_are_labelled_differently():
    trail = money_trail("CUST-1", build_graph([pay(1, 2), pay(2, 1), pay(1, 900)]))
    assert "CUST-2" in trail and "ACCT-900" in trail


def test_unknown_customer_says_not_found():
    assert money_trail("CUST-99", build_graph([pay(1, 2)])) == "CUST-99: not found"


def test_the_answer_columns_are_never_read():
    """Built from a table that HAS a label column: the query must not select it."""
    eng = create_engine("sqlite://", poolclass=StaticPool)
    with eng.begin() as conn:
        conn.exec_driver_sql("ATTACH DATABASE ':memory:' AS dbo")
        conn.exec_driver_sql(f"CREATE TABLE dbo.finrisk_modeling_dataset ({', '.join(COLUMNS + ('fraud_label',))})")
        conn.exec_driver_sql("INSERT INTO dbo.finrisk_modeling_dataset VALUES "
                             "(1, 1, 500, 'OUTBOUND', 4.32912, '2026-04-05 03:45:12', 1)")
    pg = load_graph(eng)
    assert pg.graph[1][500]["total"] == 4329.12
    assert "fraud_label" not in COLUMNS
