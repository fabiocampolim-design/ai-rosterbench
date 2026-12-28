"""Money, interruption, contention and privacy tests using private temporary databases."""

import asyncio
import json
import multiprocessing
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import localcontext
from types import SimpleNamespace

import pytest

from aieval import access_cli
from aieval.access import Access, Connector, Refused
from aieval.access.ledger import Ledger, money


@pytest.mark.parametrize(
    "bad",
    [
        "1.00000000000000000000000000000001",
        "1000000.000000000000000000000001",
        "1e9999999",
        "1_0",
        "1e-6",
        "+1",
        " 1 ",
        "٣",
        "1.0000000",
        "1.",
        "1e-9999999",
        "-1e-9999999",
        "1000000.000001",
    ],
)
def test_never_round_or_overflow_a_ceiling(bad):
    with pytest.raises(Refused):
        money(bad)


@pytest.mark.parametrize(
    "usd,expected",
    [
        ("0.000001", 1),
        ("0", 0),
        ("1.123456", 1123456),
        ("999999.999999", 999999999999),
        ("1000000", 10**12),
    ],
)
def test_ceiling_is_independent_of_application_decimal_precision(usd, expected):
    with localcontext() as ctx:
        ctx.prec = 4
        assert money(usd) == expected


@pytest.fixture
def account(tmp_path):
    a = Access(tmp_path / "personal")
    a.ledger.open("test", "0.10", turns=3)
    q = a.request("local-qwen", "private input", max_tokens=32)
    quote = asyncio.run(a.prepare(q, budget="test", operation="op"))
    return a, q, quote


@pytest.mark.parametrize(
    "bad",
    [dict(micro_usd=-1), dict(turns=-1), dict(turns=True), dict(micro_usd=1.5), dict(operation="")],
)
def test_invalid_reservations_cannot_increase_remaining_allowance(account, bad):
    a, _, quote = account
    with pytest.raises(Refused):
        a.ledger.reserve(replace(quote, **bad))
    assert a.ledger.history() == []


@pytest.mark.parametrize("status", ["pending", "cancelled", "", None])
def test_only_final_states_can_settle_requests_or_tools(account, status):
    a, _, quote = account
    ledger = a.ledger
    ledger.reserve(quote)
    ledger.start_tool("test", "tool", "example", "digest", "policy")
    with pytest.raises(Refused):
        ledger.finish(quote, status, {})
    with pytest.raises(Refused):
        ledger.end_tool("test", "tool", status, None)
    assert ledger.balances()[0]["pending"] == 1
    assert ledger.tools()[0]["status"] == "pending"


def test_unresolved_includes_closed_budgets_without_exposing_receipts(
    account, tmp_path, monkeypatch, capsys
):
    a, _, quote = account
    ledger = a.ledger
    for op in ("ok", "uncertain", "failed", "pending"):
        q = replace(quote, operation=op)
        ledger.reserve(q)
        if op != "pending":
            ledger.finish(q, op, {"note": "private note"})
    ledger.start_tool("test", "acted", "example", "sensitive", "policy")
    ledger.end_tool("test", "acted", "uncertain", None)
    ledger.close("test")
    ledger.open("second")
    ledger.start_tool("second", "pending2", "example", "sensitive", "policy")
    original = ledger.path.read_bytes()
    pending = Ledger(a.folder).unresolved()
    assert {(x["kind"], x["operation"]) for x in pending} == {
        ("request", "pending"),
        ("request", "uncertain"),
        ("tool", "acted"),
        ("tool", "pending2"),
    }
    assert not any(s in json.dumps(pending) for s in ("private", "sensitive", quote.approval))
    monkeypatch.chdir(tmp_path)
    assert access_cli.main(["unresolved", "--budget", "test"]) == 2
    assert json.loads(capsys.readouterr().out) == [x for x in pending if x["budget"] == "test"]
    assert ledger.path.read_bytes() == original


def test_unresolved_never_creates_an_empty_ledger(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert access_cli.main(["unresolved"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert not list(tmp_path.iterdir())


def _reserve_in_process(folder, i):
    ledger = Ledger(folder)
    q = SimpleNamespace(
        budget="trial",
        operation=f"op{i}",
        route="example",
        micro_usd=500000,
        turns=1,
        approval=f"approved{i}",
    )
    try:
        ledger.reserve(q)
    except Refused:
        return False
    return True


def test_processes_share_durable_reservation_ceiling(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.open("trial", "1", turns=6)
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        assert sum(pool.map(_reserve_in_process, [tmp_path] * 8, range(8))) == 2
    ledger = Ledger(tmp_path)
    assert ledger.balances()[0]["reserved_micro_usd"] == 1000000
    assert ledger.balances()[0]["pending"] == 2


@pytest.mark.parametrize(
    "alter", ["budget", "operation", "prompt", "tokens", "day", "seed", "stop"]
)
def test_stale_approval_fails_before_reservation(account, alter, monkeypatch):
    a, request, quote = account
    kwargs = dict(budget="test", operation="op", approval=quote.approval)
    if alter in ("budget", "operation"):
        kwargs[alter] = "other"
    elif alter == "day":
        tomorrow = datetime.now(UTC) + timedelta(days=1)
        monkeypatch.setattr(
            "aieval.access.session.datetime", SimpleNamespace(now=lambda tz: tomorrow)
        )
    else:
        opts = dict(
            prompt={"input": "changed"},
            tokens={"max_tokens": 33},
            seed={"seed": 1},
            stop={"stop_sequences": ("X",)},
        )
        request = request.model_copy(update=opts[alter])
    monkeypatch.setattr(Connector, "run", lambda *_: pytest.fail("unapproved dispatch"))
    with pytest.raises(Refused):
        asyncio.run(a.send(request, **kwargs))
    assert not a.ledger.history()


def test_loopback_lost_reply_counts_as_uncertain(account, monkeypatch):
    a, q, quote = account

    async def lost(self, route, plan, mark_attempt):
        mark_attempt()
        raise TimeoutError("private response")

    monkeypatch.setattr(Connector, "_send", lost)
    result = asyncio.run(a.send(q, budget="test", operation="op", approval=quote.approval))
    assert not result.ok
    assert a.ledger.history()[0]["status"] == "uncertain"
    assert "private" not in json.dumps(a.ledger.history())


def test_reservation_calculation_is_independent_of_decimal_precision():
    from aieval.access.session import allowance

    rate = SimpleNamespace(per_mtok=(1.1, 2.3), source="documented")
    account = SimpleNamespace(billing="per-token", credential=True, price_on=lambda *args: rate)
    route = SimpleNamespace(account=account, configured_model="model")
    plan = SimpleNamespace(request_bytes=17, max_tokens=41)
    with localcontext() as ctx:
        ctx.prec = 3
        assert allowance(route, plan, datetime.now(UTC).date()) == 3479


def test_all_inspection_is_read_only_even_on_a_legacy_ledger(account):
    a, _, quote = account
    a.ledger.reserve(quote)
    with closing(sqlite3.connect(a.ledger.path)) as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='annotations'").fetchall()

    os.utime(a.ledger.path, (123456, 123456))
    assert a.ledger.history() and a.ledger.balances() and a.ledger.unresolved()
    assert not a.ledger.tools()
    assert a.ledger.path.stat().st_mtime == 123456


def test_outsize_integer_ceiling_uses_standard_refusal():
    with pytest.raises(Refused):
        money(10**5000)
