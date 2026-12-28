"""Managed operations exercise fake transports and disposable private workspaces only."""

import asyncio
import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, patch

import httpx2
import pytest

from aieval import access_cli
from aieval.access import Access, ClaudeUsage, Connector, Refused, Unavailable
from aieval.access.agents import _event_kinds, _parse
from aieval.access.discovery import _models
from aieval.access.fixtures import simulation
from aieval.access.ledger import Ledger, money
from aieval.access.quota import check_plan, windows
from aieval.access.status import routes
from aieval.access.traffic import coverage


def local(a, text="private prompt"):
    request = a.request("local-qwen", text, max_tokens=64)
    quote = asyncio.run(a.prepare(request, budget="trial", operation="one"))
    return request, quote


def test_authorization_replay_and_redaction(tmp_path):
    a = Access(tmp_path)
    a.ledger.open("trial")
    q, quote = local(a)

    async def respond(self, route, plan, mark):
        mark()
        code, data = await simulation(a.registry, "private answer")(plan)
        return httpx2.Response(code, json=data)

    run = Connector.run

    async def launch_with_untrusted_labels(self, request):
        result = await run(self, request)
        return result.model_copy(
            update={
                "response": result.response.model_copy(
                    update={"reported_effort": "private prompt", "finish_reason": "private answer"}
                )
            }
        )

    kw = dict(budget="trial", operation="one", approval=quote.approval)
    with (
        patch.object(Connector, "_send", respond),
        patch.object(
            Connector, "run", autospec=True, side_effect=launch_with_untrusted_labels
        ) as launch,
    ):
        with pytest.raises(Refused):
            asyncio.run(a.send(local(a, "changed")[0], **kw))
        with pytest.raises(Refused):
            asyncio.run(
                a.ask("local-qwen", "no", budget="trial", operation="cancel", confirm=lambda _: 1)
            )
        assert not launch.called
        assert asyncio.run(a.send(q, **kw)).require_output() == "private answer"
        with pytest.raises(Refused):
            asyncio.run(Access(tmp_path).send(q, **kw))
        launch.assert_awaited_once()
    rows = a.ledger.history()
    assert len(rows) == 1 and rows[0]["status"] == "ok"
    assert "private" not in json.dumps(rows)
    assert coverage(a)["verified"] == 1
    assert a.ledger.path.stat().st_mode & 0o077 == 0


def test_cancelled_calls_stay_reserved_and_uncertain(tmp_path):
    a = Access(tmp_path)
    a.ledger.open("trial")
    q, quote = local(a)
    with patch.object(Connector, "run", side_effect=asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(a.send(q, budget="trial", operation="one", approval=quote.approval))
    other = Access(tmp_path)
    assert other.ledger.history()[0]["status"] == "uncertain"
    with pytest.raises(Refused):
        other.ledger.reserve(quote)


@pytest.mark.parametrize("dollars,turns", [("0.01", 0), ("0", 1)])
def test_separate_connections_reserve_once(tmp_path, dollars, turns):
    a = Access(tmp_path)
    a.ledger.open("trial", dollars, turns)
    _, quote = local(a)

    def submit(i):
        copy = replace(quote, micro_usd=money(dollars), turns=turns, operation=f"id{i}")
        try:
            Ledger(tmp_path).reserve(copy)
            return copy
        except Refused:
            return None

    with ThreadPoolExecutor(6) as pool:
        (winner,) = filter(None, pool.map(submit, range(12)))
    a.ledger.finish(winner, "over_limit", {})
    assert a.ledger.balances()[0]["closed"]
    with pytest.raises(Refused):
        a.ledger.reserve(quote)
    with pytest.raises(Refused):
        a.ledger.open("trial", 1, 1)
    with pytest.raises(Refused):
        a.ledger.finish(winner, "ok", {})


@pytest.mark.parametrize("dollars", ["NaN", "inf", "-1", "0.0000001", "bad"])
def test_invalid_money(dollars):
    with pytest.raises(Refused):
        money(dollars)


def test_rate_review_and_listing_guard(tmp_path):
    path = tmp_path / "access.toml"
    path.touch(mode=0o600)
    day = datetime.now(UTC).date()
    path.write_text(f"""[desktop]
openai="rosterbench"
[rates."gpt-6-luna-api"]
per_mtok=[12,34]
source="https://example.org/price"
valid_from="{day}"
valid_until="{day}"
""")
    a = Access(tmp_path)
    q = a.request("gpt-6-luna-api", "test", max_tokens=10)
    with patch("aieval.access.CredentialManager.read", side_effect=AssertionError):
        plan = asyncio.run(a.prepare(q, budget="trial", operation="one"))
        assert plan.micro_usd == 2 * ((plan.inspection.request_bytes + 1024) * 12 + 10 * 34) + 1000
        (tmp_path / "catalog.json").write_text('{"openai":{"status":"listed","models":{}}}')
        with pytest.raises(Refused, match="absent"):
            asyncio.run(a.prepare(q, budget="trial", operation="one"))
        assert next(r for r in routes(a) if r["route"] == q.route_id)["setup"] == "not listed"
    path.write_text(path.read_text().replace("https://", "http://"))
    with pytest.raises(ValueError):
        Access(tmp_path)


def test_discovery_paging_and_safety():
    def response(rows):
        r = Mock(status_code=200)
        r.json.return_value = rows
        return r

    c = Mock()
    first = response(dict(models=[dict(name="models/x")], nextPageToken="two"))
    second = response(
        dict(models=[dict(name="models/y", supportedGenerationMethods=["generateContent"])])
    )
    c.get.side_effect = [first, second]
    assert _models(c, "google", "dummy-key") == {"y": {}}
    assert c.get.call_args.kwargs["params"] == {"pageToken": "two"}
    assert not c.get.call_args.kwargs["follow_redirects"]
    c.get.side_effect = [first, first]
    with pytest.raises(Unavailable, match="cursor"):
        _models(c, "google", "dummy-key")
    c.get.side_effect = [response(dict(data=[dict(id="dummy-key")]))]
    with pytest.raises(Unavailable):
        _models(c, "openai", "dummy-key")


def test_quota_gate():
    now = datetime.now(UTC)
    usage = ClaudeUsage("a", now, (3, 6), "zero-no-reload")
    assert usage.valid_for("a") and not usage.valid_for("b")
    assert not replace(usage, checked=now - timedelta(minutes=6)).valid_for("a")
    assert not replace(usage, credits="on").valid_for("a")
    assert not replace(usage, used_percent=(3, 75)).valid_for("a")
    with (
        patch("aieval.access.agents._login", return_value=True),
        patch(
            "aieval.access.runtime.execute",
            return_value=(0, "currently using your subscription", ""),
        ),
    ):
        assert not asyncio.run(check_plan(None, "claude"))["eligible"]
        assert asyncio.run(check_plan(None, "claude", usage=usage, approval="a"))["eligible"]
    assert windows({"rateLimits": {"primary": {"usedPercent": 1}}}) == [1]
    for n in (75, True, None, -1):
        with pytest.raises(ValueError):
            windows(
                {"rateLimits": {"primary": {"usedPercent": 1}, "secondary": {"usedPercent": n}}}
            )


@pytest.mark.parametrize("phase", ["item.started", "item.completed"])
def test_rejected_native_tool_has_fixed_label(phase):
    events = [
        {"type": "thread.started"},
        {"type": "turn.started"},
        {"type": phase, "item": {"type": "tool_call", "tool": "sensitive-name"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "later"}},
        {"type": "turn.completed", "usage": {}},
    ]
    lines = "\n".join(map(json.dumps, events))
    with pytest.raises(Refused, match="unexpected_activity"):
        _parse("codex", lines)
    assert _event_kinds(lines) == (
        "thread.started",
        "turn.started",
        "tool_call",
        "agent_message",
        "turn.completed",
    )
    assert _event_kinds(lines.replace("tool_call", "sensitive-kind"))[2] == "other"


def test_exact_render_notice_only(tmp_path):
    from aieval.access.fixtures import agent_events

    a = Access(tmp_path)
    plan = asyncio.run(Connector().preview(a.request("claude-sonnet", "test")))
    assert '{"fastMode":false}' in plan.cli_arguments
    body = agent_events(plan, "ok")
    notice = dict(
        type="system", subtype="ui_invalidate", event="ui.render", uuid="u", session_id="s"
    )
    lines = json.dumps(notice) + "\n" + body
    assert _parse("claude", lines)[0] == "ok"
    assert "ui_render" in _event_kinds(lines)
    for change in ({"event": "other"}, {"tool": "x"}, {"subtype": "other"}):
        with pytest.raises(Refused):
            _parse("claude", json.dumps(notice | change) + "\n" + body)


def test_filtered_menu_and_offline_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    fake = io.StringIO()
    fake.isatty = lambda: True
    monkeypatch.setattr("sys.stdin", fake)
    replies = iter(["/local-qwen", "1", "s", "64", "secret prompt", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    with patch.object(Connector, "run", side_effect=AssertionError):
        assert access_cli.main([]) == 0
    out = capsys.readouterr().out
    assert '"route": "local-qwen"' in out and '"offline": true' in out
    assert "secret prompt" not in out
    assert access_cli.main(["routes", "--mode", "text", "--kind", "agent_cli", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 14
    assert access_cli.main(["budget", "open", "short", "--usd", "0.01"]) == 0
    assert access_cli.main(["budget", "close", "short"]) == 0
    assert Access().ledger.balances()[0]["closed"] == 1


def test_service_menu_and_client_catalog(tmp_path, monkeypatch, capsys):
    from aieval.access.quota import save_offering

    monkeypatch.chdir(tmp_path)
    a = Access()
    save_offering(a.folder, ["gpt-6-luna"])
    assert access_cli.main(["surfaces", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert sorted(alias for s in data for alias in s["aliases"]) == sorted(a.registry.routes)
    assert next(s for s in data if s["surface"] == "ChatGPT")["aliases"] == []
    assert not next(r for r in routes(a) if r["route"] == "gpt-5.6-sol")["listed"]
    assert next(r for r in routes(a) if r["route"] == "gpt-6-luna")["listed"]
