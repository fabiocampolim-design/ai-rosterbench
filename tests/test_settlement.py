"""Managed sends against synthetic priced routes and inert subscription clients."""

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx2
import pytest

from aieval import access_cli
from aieval.access import Access, Account, AgentRuntime, ClaudeUsage, Connector, Refused
from aieval.access.fixtures import agent_events, simulation
from aieval.access.ledger import Ledger

PAID = "or-llama-4-maverick"


@pytest.fixture
def paid(tmp_path, monkeypatch):
    tmp_path = tmp_path / "personal"
    tmp_path.mkdir(mode=0o700)
    day = datetime.now(UTC).date()
    (tmp_path / "access.toml").touch(mode=0o600)
    (tmp_path / "access.toml").write_text(f"""[desktop]
openrouter="aieval"
[rates."{PAID}"]
per_mtok=[1, 3]
valid_from="{day}"
valid_until="{day}"
source="https://example.org/pricing"
""")
    a = Access(tmp_path)
    a.ledger.open("test", "1")

    async def forbidden(*args):
        pytest.fail("unexpected transport")

    monkeypatch.setattr(Connector, "_send", forbidden)
    return a


def prepared(a, route=PAID, operation="one"):
    q = a.request(route, "synthetic")
    quote = asyncio.run(a.prepare(q, budget="test", operation=operation))
    return q, quote


def submit(a, q, quote, **options):
    return asyncio.run(
        a.send(q, budget="test", operation=quote.operation, approval=quote.approval, **options)
    )


@pytest.mark.parametrize("cost", ["reported", "estimated", "equal", "lower"])
def test_managed_overrun_closes_only_above_reserved_amount(paid, monkeypatch, cost, capsys):
    q, quote = prepared(paid)
    reserved = quote.micro_usd
    assert reserved > 1000

    async def respond(self, route, plan, mark):
        assert paid.ledger.history()[0]["status"] == "pending"
        mark()
        _, data = await simulation(paid.registry, "ok")(plan)
        data["usage"] = dict(
            prompt_tokens=reserved + 1 if cost == "estimated" else 1,
            completion_tokens=1,
            cost=(reserved + {"reported": 1, "equal": 0}.get(cost, -1)) / 1e6,
        )
        return httpx2.Response(200, json=data)

    monkeypatch.setattr(Connector, "_send", respond)
    assert submit(paid, q, quote).ok
    (row,) = paid.ledger.history()
    over = cost in ("reported", "estimated")
    assert row["status"] == ("over_limit" if over else "ok")
    assert bool(paid.ledger.balances()[0]["closed"]) == over
    assert row["reserved"] == reserved
    err = capsys.readouterr().err
    assert ("warning over limit" in err) == over
    assert f"reported_usd={row['receipt']['cost']['reported_usd']}" in err
    assert "actual_usd=unknown" in err and "synthetic" not in err


def test_unsourced_price_refused_before_reservation(paid, monkeypatch):
    q, quote = prepared(paid)
    original = Account.price_on

    def unverified(self, model, day):
        return original(self, model, day).model_copy(update={"source": ""})

    monkeypatch.setattr(Account, "price_on", unverified)
    with pytest.raises(Refused, match="verified price"):
        submit(paid, q, quote)
    assert paid.ledger.history() == []


def test_day_changes_during_send_after_rechecking_quote(paid, monkeypatch):
    q, quote = prepared(paid)
    today = datetime.fromisoformat(quote.day).replace(tzinfo=UTC)
    times = iter([today, today + timedelta(days=1)])
    monkeypatch.setattr(
        "aieval.access.session.datetime", SimpleNamespace(now=lambda tz: next(times))
    )
    with pytest.raises(Refused, match="Price day"):
        submit(paid, q, quote)
    assert paid.ledger.history() == []


@pytest.fixture
def subscription(tmp_path, monkeypatch):
    profile = tmp_path / ".claude"
    profile.mkdir()
    a = Access(tmp_path, runtimes={"claude": AgentRuntime(program="/bin/true", profile=profile)})
    a.ledger.open("test", turns=1)
    q, quote = prepared(a, "claude-sonnet")
    launches = []

    async def client(rt, name, args, text=""):
        if args[0] == "auth":
            return 0, '{"loggedIn":true,"authMethod":"claude.ai"}', ""
        if args[-1] == "/usage":
            return 0, "currently using your subscription", ""
        launches.append(1)
        return 0, agent_events(quote.inspection, "ok"), ""

    monkeypatch.setattr("aieval.access.agents.execute", client)
    monkeypatch.setattr("aieval.access.runtime.execute", client)
    return a, q, quote, launches


@pytest.mark.parametrize("percent", [None, 75, 100])
def test_ineligible_plan_never_consumes_a_turn(subscription, percent):
    a, q, quote, launches = subscription
    usage = (
        ClaudeUsage(quote.approval, datetime.now(UTC), (percent,), "disabled") if percent else None
    )
    with pytest.raises(Refused, match="headroom"):
        submit(a, q, quote, claude_usage=usage)
    assert not launches and not a.ledger.history()
    assert a.ledger.balances()[0]["turns_reserved"] == 0


def test_eligible_managed_turn_has_reviewed_status_commands(subscription):
    a, q, quote, launches = subscription
    usage = ClaudeUsage(quote.approval, datetime.now(UTC), (74,), "disabled")
    assert submit(a, q, quote, claude_usage=usage).require_output() == "ok"
    assert launches == [1]
    (row,) = a.ledger.history()
    assert row["turns"] == 1 and row["receipt"]["quota_source"] == "operator"
    assert "/usage" in json.dumps(quote.summary()["preflight"])
    assert row["receipt"]["dispatch"] == "attempted"


@pytest.mark.parametrize("fault", ["decoder", "usage", "echo", "infinite_cost"])
def test_invalid_metadata_after_dispatch_retains_charge_and_receipt(paid, monkeypatch, fault):
    q, quote = prepared(paid)

    async def respond(self, route, plan, mark):
        mark()
        _, data = await simulation(paid.registry, "private answer")(plan)
        if fault == "decoder":

            class FailedDecoder(httpx2.Response):
                def json(self, **kwargs):
                    raise RecursionError("private body")

            return FailedDecoder(200, content=b"{}")
        if fault == "usage":
            data["usage"]["prompt_tokens"] = 10**400
        elif fault == "echo":
            data["temperature"] = 10**400
        else:
            data["usage"]["cost"] = 1e309
        return httpx2.Response(200, content=json.dumps(data).replace("Infinity", "1e999").encode())

    monkeypatch.setattr(Connector, "_send", respond)
    result = submit(paid, q, quote)
    assert not result.ok
    (row,) = Ledger(paid.folder).history()
    assert row["status"] == "uncertain" and row["reserved"] == quote.micro_usd
    assert row["receipt"]["dispatch"] == "attempted"
    assert "private" not in json.dumps(row)
    with pytest.raises(Refused):
        submit(paid, q, quote)


def test_cancellation_propagates_with_durable_dispatch_marker(paid, monkeypatch, capsys):
    q, quote = prepared(paid)

    async def cancel(self, route, plan, mark):
        mark()
        raise asyncio.CancelledError()

    monkeypatch.setattr(Connector, "_send", cancel)
    with pytest.raises(asyncio.CancelledError):
        submit(paid, q, quote)
    (row,) = Ledger(paid.folder).history()
    assert row["status"] == "uncertain"
    assert row["receipt"]["dispatch"] == "attempted"
    events = Ledger(paid.folder).events("test")
    assert [e["phase"] for e in events] == ["reserved", "dispatch", "finished"]
    assert events[-1]["outcome"] == "uncertain"
    err = capsys.readouterr().err
    assert "warning interrupted" in err and "managed live request interrupted" in err
    assert quote.approval not in err and "synthetic" not in err


def test_storage_failure_leaves_reservation_and_evidence_of_attempt(paid, monkeypatch):
    q, quote = prepared(paid)

    async def respond(self, route, plan, mark):
        mark()
        _, data = await simulation(paid.registry, "ok")(plan)
        return httpx2.Response(200, json=data)

    def storage_error(*args):
        raise sqlite3.OperationalError("unavailable")

    monkeypatch.setattr(Connector, "_send", respond)
    monkeypatch.setattr(paid.ledger, "finish", storage_error)
    with pytest.raises(sqlite3.OperationalError):
        submit(paid, q, quote)
    (row,) = Ledger(paid.folder).unresolved()
    assert row["status"] == "pending" and row["dispatch"] == "attempted"
    with pytest.raises(Refused):
        paid.ledger.reserve(quote)


def test_bad_receipt_never_leaks_or_replays(paid, monkeypatch):
    q, quote = prepared(paid)

    async def fail(self, request):
        raise RuntimeError("private response")

    monkeypatch.setattr(Connector, "run", fail)
    with pytest.raises(Refused, match="uncertain"):
        submit(paid, q, quote)
    (row,) = paid.ledger.history()
    assert row["status"] == "uncertain" and "private" not in json.dumps(row)
    with pytest.raises(Refused):
        submit(paid, q, quote)


@pytest.mark.parametrize("kind", ["request", "tool"])
def test_reconciliation_is_append_only_and_cannot_restore_allowance(
    paid, monkeypatch, capsys, kind
):
    _, quote = prepared(paid)
    ledger = paid.ledger
    ledger.reserve(quote)
    ledger.start_tool("test", "one", "count_words", "a", "b")
    ledger.end_tool("test", "one", "uncertain", None)
    ledger.close("test")
    before = ledger.balances()
    monkeypatch.chdir(paid.folder.parent)
    for finding in ("inconclusive", "effect-observed"):
        assert (
            access_cli.main(
                ["annotate", kind, "--budget", "test", "--id", "one", "--finding", finding]
            )
            == 0
        )
        capsys.readouterr()
    assert access_cli.main(["unresolved"]) == 2
    rows = json.loads(capsys.readouterr().out)
    (annotated,) = [r for r in rows if r["kind"] == kind]
    assert [x["finding"] for x in annotated["annotations"]] == ["inconclusive", "effect-observed"]
    assert all(not r.get("annotations") for r in rows if r["kind"] != kind)
    after = Ledger(paid.folder)
    assert after.balances() == before
    assert after.history()[0]["status"] == "pending" and after.tools()[0]["status"] == "uncertain"
    with pytest.raises(Refused):
        after.reserve(quote)


def test_reported_overrun_still_closes_when_token_counts_are_invalid(paid, monkeypatch):
    q, quote = prepared(paid)

    async def respond(self, route, plan, mark):
        mark()
        _, data = await simulation(paid.registry, "ok")(plan)
        data["usage"] = {"prompt_tokens": -1, "completion_tokens": 2, "cost": 1.0}
        return httpx2.Response(200, json=data)

    monkeypatch.setattr(Connector, "_send", respond)
    result = submit(paid, q, quote)
    assert not result.ok and result.cost.reported_usd == 1.0
    assert paid.ledger.history()[0]["status"] == "over_limit"
    assert paid.ledger.balances()[0]["closed"]


def test_cancellation_survives_failure_to_write_settlement(paid, monkeypatch):
    q, quote = prepared(paid)

    async def interrupt(self, route, plan, mark):
        mark()
        raise asyncio.CancelledError

    def failed_write(*args):
        raise sqlite3.OperationalError

    monkeypatch.setattr(Connector, "_send", interrupt)
    monkeypatch.setattr(paid.ledger, "finish", failed_write)
    with pytest.raises(asyncio.CancelledError):
        submit(paid, q, quote)
    assert paid.ledger.unresolved()[0]["status"] == "pending"
    assert [e["phase"] for e in paid.ledger.events()] == ["reserved", "dispatch"]


@pytest.mark.parametrize("fault", ["oversized", "echo", "ok"])
def test_http_limits_apply_at_the_transport_before_parsing(paid, monkeypatch, fault):
    from pydantic import SecretStr

    from aieval.access.credentials import CredentialManager

    # Exercise the real HTTP boundary with an inert local transport and synthetic label.
    from aieval.access.engine import Inference

    q, quote = prepared(paid)
    fake = "fixture-private-marker"
    calls = []

    async def exchange(request):
        calls.append(request.method)
        (active,) = paid.ledger.unresolved()
        assert active["dispatch"] == "attempted"
        if fault == "oversized":
            return httpx2.Response(200, content=b" " * 4_194_305)
        _, data = await simulation(paid.registry, fake if fault == "echo" else "ok")(
            quote.inspection
        )
        return httpx2.Response(200, json=data)

    monkeypatch.setattr(Connector, "_send", Inference._send)
    monkeypatch.setattr(CredentialManager, "read", lambda *_: SecretStr(fake))
    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", lambda **kw: httpx2.MockTransport(exchange))
    result = submit(paid, q, quote)
    (row,) = paid.ledger.history()
    assert calls == ["POST"] and fake not in json.dumps(row)
    if fault == "ok":
        assert result.require_output() == "ok" and row["status"] == "ok"
    else:
        assert result.error == "transport_failure" and result.output is None
        assert row["status"] == "uncertain"


@pytest.mark.parametrize("fault", ["missing", "settled", "unknown-finding", "wrong-kind"])
def test_annotate_refuses_invalid_or_settled_operations(paid, fault):
    _, quote = prepared(paid)
    ledger = paid.ledger
    if fault != "missing":
        ledger.reserve(quote)
    if fault == "settled":
        ledger.finish(quote, "ok", {})
    before = ledger.history()
    with pytest.raises(Refused):
        ledger.annotate(
            "tool" if fault == "wrong-kind" else "request",
            "test",
            "one",
            "free text" if fault == "unknown-finding" else "inconclusive",
        )
    assert ledger.history() == before
    assert all("annotations" not in r for r in ledger.unresolved())


@pytest.mark.parametrize("scenario", ["eligible", "exhausted", "absent"])
def test_managed_codex_gates_and_client_only_identity(tmp_path, monkeypatch, scenario):
    profile = tmp_path / ".codex"
    profile.mkdir()
    a = Access(tmp_path, runtimes={"codex": AgentRuntime(program="/bin/true", profile=profile)})
    a.ledger.open("test", turns=1)
    q, quote = prepared(a, "gpt-6-luna")
    commands = []

    async def status(rt):
        commands.append(("app-server",))
        return {
            "rateLimits": {"primary": {"usedPercent": 75 if scenario == "exhausted" else 10}}
        }, [{"model": "other" if scenario == "absent" else quote.inspection.model}]

    async def client(rt, name, args, text=""):
        commands.append(tuple(args))
        if args[0] == "login":
            return 0, "Logged in using ChatGPT", ""
        return 0, agent_events(quote.inspection, "ok"), ""

    monkeypatch.setattr("aieval.access.quota.codex_status", status)
    monkeypatch.setattr("aieval.access.agents.execute", client)
    if scenario == "eligible":
        result = submit(a, q, quote)
        assert result.require_output() == "ok" and result.record.reported_model is None
        assert a.ledger.balances()[0]["turns_reserved"] == 1
        assert [cmd[0] for cmd in quote.summary()["preflight"]] == [cmd[0] for cmd in commands[:-1]]
    else:
        with pytest.raises(Refused, match="headroom|absent"):
            submit(a, q, quote)
        assert not a.ledger.history() and len(commands) == 2


@pytest.mark.parametrize("role", ["agent", "user"])
def test_large_interactive_calls_are_opt_in_and_quotes_bind_limit(paid, role, monkeypatch):
    operation = f"eval.{'a' * 24}.1.0.{role}.0"
    args = dict(budget="test", operation=operation)
    q = paid.request(PAID, "x" * 18000, max_tokens=123)
    with pytest.raises(Refused):
        asyncio.run(paid.prepare(q, **args))
    big = asyncio.run(paid.prepare(q, **args, long_history=True))
    assert big.summary()["paid_body_limit"] == 96 * 1024
    assert big.micro_usd == 2 * (big.inspection.request_bytes + 1024 + 123 * 3) + 1000
    small = paid.request(PAID, "x")
    old = asyncio.run(paid.prepare(small, **args))
    opted = asyncio.run(paid.prepare(small, **args, long_history=True))
    assert old.approval != opted.approval
    with pytest.raises(Refused):
        asyncio.run(paid.send(small, **args, approval=old.approval, long_history=True))
    with pytest.raises(Refused):
        asyncio.run(
            paid.prepare(
                q, **(args | dict(operation=operation.replace(role, "model"))), long_history=True
            )
        )
    with pytest.raises(Refused):
        asyncio.run(paid.prepare(q, **args, long_history=1))
    for bad in (paid.request(PAID, "x" * 98304), paid.request(PAID, "x", max_tokens=8193)):
        with pytest.raises(Refused):
            asyncio.run(paid.prepare(bad, **args, long_history=True))
    assert paid.ledger.history() == []

    async def fake(self, route, plan, mark):
        mark()
        _, body = await simulation(paid.registry, "ok")(plan)
        return httpx2.Response(200, json=body)

    monkeypatch.setattr(Connector, "_send", fake)
    asyncio.run(paid.send(q, **args, approval=big.approval, long_history=True))
    assert paid.ledger.call("test", operation)["receipt"]["paid_body_limit"] == 98304


@pytest.mark.parametrize("status", [429, 402])
def test_legacy_keyword_warning_is_not_a_billing_diagnosis(paid, status):
    from aieval.access.status import routes

    _, quote = prepared(paid)
    paid.ledger.reserve(quote)
    paid.ledger.finish(
        quote,
        "failed",
        dict(
            error=f"http_{status}",
            warnings=["Provider rejection: billing"],
            identity={"account": paid.registry.resolve(PAID).account.id},
        ),
    )
    row = next(r for r in routes(paid) if r["route"] == PAID)
    assert row["setup"] == ("check limits" if status == 429 else "check billing")
