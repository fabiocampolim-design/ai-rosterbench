"""Settlement is an explicit operator action on an eligible paid call."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx2
import pytest

from aieval import access_cli
from aieval.access import Access, Connector, Refused
from aieval.access.fixtures import simulation
from aieval.access.ledger import Ledger

PROOF = "c" * 64
APPROVAL = "d" * 64


def quote(budget="b", operation="call", amount=10000):
    return SimpleNamespace(
        budget=budget,
        operation=operation,
        route="paid",
        micro_usd=amount,
        turns=0,
        approval=APPROVAL,
    )


def prepare(ledger, budget="b", operation="call", status="ok", **changes):
    q = quote(budget, operation)
    ledger.reserve(q)
    if status != "pending":
        ledger.mark_dispatch(q, {"dispatch": "attempted"})
        receipt = dict(
            dispatch="attempted",
            activity={"origin": "live"},
            cost={"billing": "per-token", "estimated_usd": 0.0001},
            status_code=200,
            error=None,
        )
        ledger.finish(q, status, receipt | changes)


def settle(ledger, final="0.002", evidence=PROOF, approval=APPROVAL, operation="call"):
    return ledger.settle("b", operation, final, approval, evidence)


def test_opt_in_holds_full_amount_until_independent_confirmation(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.open("b", "0.010", turns=2, allow_settlement=True)
    prepare(ledger)
    original = ledger.call("b", "call")
    with pytest.raises(Refused, match="Insufficient"):
        ledger.reserve(quote(operation="two", amount=1))
    settle(ledger)
    ledger = Ledger(tmp_path)
    assert ledger.call("b", "call") == original
    (row,) = ledger.balances()
    assert (row["reserved_micro_usd"], row["released_micro_usd"], row["committed_micro_usd"]) == (
        10000,
        8000,
        2000,
    )
    assert row["turns_reserved"] == 0 and row["allow_settlement"]
    with pytest.raises(Refused, match="Insufficient"):
        ledger.reserve(quote(operation="two", amount=8001))
    ledger.reserve(quote(operation="two", amount=8000))
    assert ledger.balances()[0]["committed_micro_usd"] == 10000
    assert ledger.settlements("b")[0]["evidence_sha256"] == PROOF


def test_no_retroactive_opt_in_or_evidence_reuse(tmp_path):
    ledger = Ledger(tmp_path)
    assert ledger.settlements() == [] and not ledger.path.exists()
    ledger.open("old", "1")
    prepare(ledger, "old")
    with pytest.raises(Refused):
        ledger.open("old", "1", allow_settlement=True)
    ledger.open("b", "1", allow_settlement=True)
    with pytest.raises(Refused):
        ledger.settle("old", "call", "0.002", APPROVAL, PROOF)
    prepare(ledger)
    prepare(ledger, operation="two")
    settle(ledger)
    with pytest.raises(Refused):
        settle(ledger, operation="two")
    with pytest.raises(Refused):
        settle(ledger, evidence="e" * 64)
    old, new = ledger.balances()
    assert not old["allow_settlement"] and old["committed_micro_usd"] == 10000
    assert new["committed_micro_usd"] == 12000


@pytest.mark.parametrize(
    "status,changes",
    [
        ("pending", {}),
        ("failed", {}),
        ("uncertain", {}),
        ("over_limit", {}),
        ("ok", {"dispatch": "unknown"}),
        ("ok", {"activity": {"origin": "simulated"}}),
        ("ok", {"cost": {"billing": "local"}}),
        ("ok", {"cost": {"billing": "plan"}}),
        ("ok", {"error": "invalid_usage"}),
        ("ok", {"status_code": 402}),
    ],
)
def test_ineligible_receipts_keep_entire_reservation(tmp_path, status, changes):
    ledger = Ledger(tmp_path)
    ledger.open("b", "1", allow_settlement=True)
    prepare(ledger, status=status, **changes)
    if status in {"pending", "uncertain"}:
        ledger.reconcile("request", "b", "call", "no-effect-observed", "a" * 64)
    with pytest.raises(Refused):
        settle(ledger)
    assert ledger.settlements() == [] and ledger.balances()[0]["committed_micro_usd"] == 10000


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(final="-1"),
        dict(final=None),
        dict(final="1_0"),
        dict(final="0.0000000000001"),
        dict(evidence=""),
        dict(evidence=12),
        dict(approval="a" * 64),
        dict(operation="other"),
    ],
)
def test_missing_malformed_or_mismatched_proof(tmp_path, kwargs):
    ledger = Ledger(tmp_path)
    ledger.open("b", "1", allow_settlement=True)
    prepare(ledger)
    with pytest.raises(Refused):
        settle(ledger, **kwargs)
    assert ledger.settlements() == []


def test_final_overrun_automatically_closes_without_rewriting_original(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.open("b", "1", allow_settlement=True)
    prepare(ledger)
    settle(ledger, final="0.010001")
    (row,) = ledger.balances()
    assert row["closed"] and row["committed_micro_usd"] == 10001
    assert row["released_micro_usd"] == 0 and row["overrun_micro_usd"] == 1
    assert ledger.call("b", "call")["status"] == "ok"


def test_competing_settlements_and_closed_budget(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.open("b", "1", allow_settlement=True)
    prepare(ledger)

    def race(digit):
        try:
            settle(Ledger(tmp_path), evidence=digit * 64)
            return 1
        except Refused:
            return 0

    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(race, "1234")) == 1
    assert ledger.balances()[0]["released_micro_usd"] == 8000
    prepare(ledger, operation="two")
    ledger.close("b")
    with pytest.raises(Refused):
        settle(ledger, operation="two")
    assert ledger.balances()[0]["closed"]


def test_cli_settles_managed_payment_after_independent_review(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    day = datetime.now(UTC).date()
    alias = "or-llama-4-maverick"
    (tmp_path / "personal").mkdir(mode=0o700)
    (tmp_path / "personal" / "access.toml").touch(mode=0o600)
    (tmp_path / "personal" / "access.toml").write_text(f"""[desktop]
openrouter="aieval"
[rates."{alias}"]
per_mtok=[1,3]
valid_from="{day}"
valid_until="{day}"
source="https://example.org/test"
""")
    a = Access()
    assert access_cli.main(["budget", "open", "b", "--usd", "1", "--allow-settlement"]) == 0

    async def fake(self, route, plan, mark):
        mark()
        _, body = await simulation(a.registry, "ok")(plan)
        return httpx2.Response(200, json=body)

    monkeypatch.setattr(Connector, "_send", fake)
    asyncio.run(a.ask(alias, "offline", budget="b", operation="one", confirm=lambda _: True))
    row = a.ledger.call("b", "one")
    assert row["status"] == "ok" and row["reserved"] > 2000
    assert (
        access_cli.main(
            [
                "settle",
                "--budget",
                "b",
                "--id",
                "one",
                "--final-usd",
                "0.002",
                "--approval",
                row["fingerprint"],
                "--evidence-sha256",
                PROOF,
            ]
        )
        == 0
    )
    assert a.ledger.balances()[0]["committed_micro_usd"] == 2000
    capsys.readouterr()
    assert access_cli.main(["settlements", "--budget", "b"]) == 0
    assert PROOF in capsys.readouterr().out


def test_sub_micro_billing_preserves_invoice_and_rounds_commitment_up(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.open("b", "1", allow_settlement=True)
    prepare(ledger)
    settle(ledger, final="0.000093156")
    (item,) = ledger.settlements()
    assert item["final_usd"] == "0.000093156"
    assert item["final_micro_usd"] == 94
    assert ledger.balances()[0]["released_micro_usd"] == 9906


def test_no_unbounded_or_unsigned_policy_inputs(tmp_path):
    ledger = Ledger(tmp_path)
    with pytest.raises(Refused):
        ledger.open("b", "1", allow_settlement=1)
    ledger.open("b", "1", allow_settlement=True)
    prepare(ledger)
    for invalid in ("0.0000000000001", "1000000.000000000001", "1e-6", ".00001", 0.1, True):
        with pytest.raises(Refused):
            settle(ledger, final=invalid)


def test_only_explicit_final_settlement_reports_an_actual_charge(tmp_path, capsys):
    ledger = Ledger(tmp_path)
    ledger.open("b", "0.010", allow_settlement=True)
    prepare(ledger)
    settle(ledger, "0.002000000001")
    out, err = capsys.readouterr()
    assert not out and "actual_usd=0.002000000001" in err and "reserved_micro_usd=10000" in err
    assert PROOF not in err and APPROVAL not in err
    with pytest.raises(Refused):
        settle(ledger, "0.003")
    err = capsys.readouterr().err
    assert "failed" in err and "actual_usd=0.003" not in err
