"""FinIntel's money-trail tool: who a customer paid, who paid them, where the money went next,
whether money came back round, and whether an account receives from unusually many senders.

Read-only, like transaction_lookup. The agent gives an id such as CUST-1; this file reads the
payment links from FinRisk's table with one fixed query and never selects the answer columns
FinRisk is graded on (fraud_label, label_source, fraud_rule_name).

How the graph is made:
- Every account is a point; every payment is an arrow from the payer to the payee.
- The arrow follows transaction_direction: OUTBOUND = customer -> counterparty,
  INBOUND = counterparty -> customer.
- Customer ids and counterparty account ids are one number space (as in FinRisk's own graph
  code): account 597 in either column is the same account. It is shown as CUST-597 if the bank
  has it as a customer, otherwise as ACCT-597.
- It is built in memory with NetworkX. The whole table (64,000 payments) takes a few seconds,
  so it is built once per run. A graph database such as Neo4j would only replace load_graph().

Facts, not accusations: FinRisk's own permutation test found no ring signal in this table, so a
circle here may be chance. The tool reports what the payments show, with payment ids as evidence.
Whether it is suspicious is decided by FinRisk's score and by the analyst.

Run from the repo root:  python -m src.tools.money_trail CUST-1
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Optional

import networkx as nx
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.tools.transaction_lookup import AMOUNT_MULTIPLIER, TABLE, get_engine

# What the graph is built from. Never add the answer columns here.
COLUMNS = ("payment_id", "customer_id", "counterparty_account_id", "transaction_direction",
           "amount_usd_equivalent", "payment_timestamp")

# Same shape FinGuard's policy allows for money_trail: CUST- and 1 to 12 digits.
CUST_ID = re.compile(r"^CUST-([0-9]{1,12})$")

TOP = 5                # accounts listed per section, largest amounts first
IDS_SHOWN = 3          # payment ids shown per link
MAX_CIRCLE_LENGTH = 4  # A -> B -> C -> D -> A at most
FAN_IN_PERCENTILE = 99  # "many into one": more senders than 99% of the accounts that receive money


class MoneyTrailError(Exception):
    """The id is not in the CUST-<digits> form."""


def to_customer_number(customer_id: str) -> int:
    """CUST-1 -> 1. Anything else is refused before the database is touched."""
    match = CUST_ID.match(customer_id)
    if not match:
        raise MoneyTrailError(f"bad customer id {customer_id!r}: expected CUST-<digits>")
    return int(match.group(1))


@dataclass
class PaymentGraph:
    graph: nx.DiGraph  # each arrow: count, total (USD), payments [(date, TXN id)] oldest first, first, last
    customers: set[int]
    fan_in_line: int  # number of senders at FAN_IN_PERCENTILE of all accounts that receive money

    def label(self, account: int) -> str:
        return f"CUST-{account}" if account in self.customers else f"ACCT-{account}"


def build_graph(rows: Iterable[Any]) -> PaymentGraph:
    """Rows with the COLUMNS fields, in any order. Pure: tests build graphs from made-up rows."""
    g, customers = nx.DiGraph(), set()
    for r in rows:
        customers.add(r.customer_id)
        if r.transaction_direction == "OUTBOUND":
            payer, payee = r.customer_id, r.counterparty_account_id
        elif r.transaction_direction == "INBOUND":
            payer, payee = r.counterparty_account_id, r.customer_id
        else:
            continue  # unknown direction: no arrow rather than a guessed one
        amount = float(r.amount_usd_equivalent or 0) * AMOUNT_MULTIPLIER
        when = str(r.payment_timestamp)[:10]
        if g.has_edge(payer, payee):
            e = g[payer][payee]
            e["count"] += 1
            e["total"] += amount
            e["payments"].append((when, f"TXN-{r.payment_id}"))
            e["first"], e["last"] = min(e["first"], when), max(e["last"], when)
        else:
            g.add_edge(payer, payee, count=1, total=amount, payments=[(when, f"TXN-{r.payment_id}")],
                       first=when, last=when)
    for _, _, e in g.edges(data=True):
        e["payments"].sort()

    senders = sorted(d for _, d in g.in_degree() if d > 0)
    line = senders[max(0, math.ceil(len(senders) * FAN_IN_PERCENTILE / 100) - 1)] if senders else 0
    return PaymentGraph(g, customers, line)


def load_graph(engine: Optional[Engine] = None) -> PaymentGraph:
    query = text(f"SELECT {', '.join(COLUMNS)} FROM {TABLE}")
    with (engine or get_engine()).connect() as conn:
        return build_graph(conn.execute(query))


@lru_cache(maxsize=1)
def _graph_for_this_run() -> PaymentGraph:
    """Built on first use and kept for the rest of the run, so a new run always sees new payments."""
    return load_graph()


def _ids(edge: dict) -> str:
    shown = ", ".join(txn for _, txn in edge["payments"][:IDS_SHOWN])
    more = len(edge["payments"]) - IDS_SHOWN
    return shown + (f", +{more} more" if more > 0 else "")


def _link(pg: PaymentGraph, payer: int, payee: int) -> str:
    e = pg.graph[payer][payee]
    dates = e["first"] if e["first"] == e["last"] else f"{e['first']} to {e['last']}"
    return (f"{pg.label(payer)} -> {pg.label(payee)}: ${e['total']:,.2f} in {e['count']} payment(s), "
            f"{dates} [{_ids(e)}]")


def _largest(pg: PaymentGraph, pairs: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    return sorted(pairs, key=lambda p: pg.graph[p[0]][p[1]]["total"], reverse=True)


def payments_in_time_order(pg: PaymentGraph, cycle: list[int]) -> Optional[list[tuple[str, str]]]:
    """One payment per step of the circle, each on or after the one before, or None if there is no such order.

    Without this, four payments made in any order would look like money going round. Taking the
    earliest payment that still fits at every step finds an order whenever one exists.
    """
    chosen, after = [], ""
    for a, b in zip(cycle, cycle[1:] + cycle[:1]):
        fits = [p for p in pg.graph[a][b]["payments"] if p[0] >= after]
        if not fits:
            return None
        chosen.append(fits[0])
        after = fits[0][0]
    return chosen


def circles_through(pg: PaymentGraph, account: int) -> tuple[list[tuple[list[int], list]], int]:
    """Circles that leave this account and come back within MAX_CIRCLE_LENGTH payments, in time order.

    Returns (circles with their payments, how many more circles exist only if the dates are ignored).
    """
    near = nx.single_source_shortest_path_length(pg.graph, account, cutoff=MAX_CIRCLE_LENGTH - 1)
    in_order, out_of_order = [], 0
    for cycle in nx.simple_cycles(pg.graph.subgraph(near), length_bound=MAX_CIRCLE_LENGTH):
        if account in cycle:
            start = cycle.index(account)
            cycle = cycle[start:] + cycle[:start]
            payments = payments_in_time_order(pg, cycle)
            if payments:
                in_order.append((cycle, payments))
            else:
                out_of_order += 1
    return sorted(in_order, key=lambda c: len(c[0])), out_of_order


def money_trail(customer_id: str, graph: Optional[PaymentGraph] = None) -> str:
    """The trail for one customer as plain text, or a 'not found' line. Tests pass their own graph."""
    me = to_customer_number(customer_id)
    pg = graph or _graph_for_this_run()
    g = pg.graph
    if me not in pg.customers or me not in g:
        return f"{customer_id}: not found"

    out_links = _largest(pg, ((me, n) for n in g.successors(me)))
    in_links = _largest(pg, ((n, me) for n in g.predecessors(me)))
    lines = [f"{customer_id} money trail",
             "  (CUST-<n> = a customer of the bank, ACCT-<n> = another account. Facts from the payments, "
             "not a finding of wrongdoing.)"]

    def section(title: str, links: list[tuple[int, int]]) -> None:
        total = sum(g[a][b]["total"] for a, b in links)
        count = sum(g[a][b]["count"] for a, b in links)
        lines.append(f"{title}: {len(links)} account(s), {count} payment(s), ${total:,.2f}")
        lines.extend(f"  {_link(pg, a, b)}" for a, b in links[:TOP])
        if len(links) > TOP:
            lines.append(f"  ... and {len(links) - TOP} more")

    section("sent to", out_links)
    section("received from", in_links)

    onward = _largest(pg, ((n, nxt) for _, n in out_links for nxt in g.successors(n) if nxt != me))
    followed = sum(1 for _, n in out_links if n in pg.customers)
    lines.append(f"next step: {followed} of the {len(out_links)} accounts it paid are customers of the bank; they "
                 f"sent money on to {len({b for _, b in onward})} account(s) (not necessarily the same money). "
                 "Payments by outside accounts are not in the data, so they cannot be followed.")
    lines.extend(f"  {_link(pg, a, b)}" for a, b in onward[:TOP])

    circles, out_of_order = circles_through(pg, me)
    lines.append(f"money coming back round, payments in date order (up to {MAX_CIRCLE_LENGTH} payments): "
                 f"{len(circles) or 'none'}")
    for cycle, payments in circles[:TOP]:
        path = " -> ".join(pg.label(a) for a in cycle + cycle[:1])
        lines.append(f"  {path} [{', '.join(f'{txn} {day}' for day, txn in payments)}]")
    if out_of_order:
        lines.append(f"  ({out_of_order} more circle(s) of accounts exist, but their payments are not in date order, "
                     "so they are not money going round)")

    many = [n for n in [me] + [b for _, b in out_links] if g.in_degree(n) > pg.fan_in_line]
    lines.append(f"many into one (more than {pg.fan_in_line} senders, which {FAN_IN_PERCENTILE}% of receiving "
                 f"accounts do not exceed): {len(many) or 'none'}")
    lines.extend(f"  {pg.label(n)} receives from {g.in_degree(n)} accounts" for n in many[:TOP])
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(money_trail(sys.argv[1] if len(sys.argv) > 1 else "CUST-1"))
