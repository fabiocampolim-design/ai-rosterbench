"""All packaged aliases, inert transports and private disposable records."""

import asyncio
import json
from datetime import UTC, date, datetime

import httpx2
import pytest
from pydantic import SecretStr

from aieval.access import Access, AgentRuntime, CredentialManager, load_registry, traffic
from aieval.access.fixtures import agent_events, simulation

ALIASES = load_registry().routes


@pytest.fixture
def profile(tmp_path):
    day = datetime.now(UTC).date().isoformat()
    accounts = {r.account.id: "aieval" for r in ALIASES.values() if r.kind == "remote_api"}
    rates = {
        r.id: dict(per_mtok=[1, 2], valid_from=day, valid_until=day, source="https://example.org")
        for r in ALIASES.values()
        if r.kind == "remote_api"
    }
    reg = load_registry(desktop=accounts, rates=rates)
    clients = {}
    for name in ("claude", "codex"):
        folder = tmp_path / ("." + name)
        folder.mkdir()
        clients[name] = AgentRuntime(program="/bin/true", profile=folder)
    a = Access(tmp_path / "private", registry=reg, runtimes=clients)
    a.ledger.open("matrix", "1", turns=1)
    return a


def stage(a, alias):
    q = a.request(alias, "private input")
    kwargs = dict(budget="matrix", operation="one")
    quote = asyncio.run(a.prepare(q, **kwargs))

    def submit():
        return asyncio.run(a.send(q, **kwargs, approval=quote.approval))

    return quote, submit


def fake_cli(monkeypatch, quote, *, fault=None):
    async def quota(*args, **kwargs):
        return {
            "eligible": True,
            "usage_percent": [13],
            "source": "client",
            "models": [quote.inspection.model],
        }

    async def execute(rt, name, args, text=""):
        if not text:
            return (
                0,
                '{"loggedIn":true,"authMethod":"claude.ai","email":"private-login"}',
                "Logged in using ChatGPT",
            )
        events = agent_events(quote.inspection, "private answer")
        err = "diagnostic from vendor"
        if fault == "secret":
            err = "Authorization: Bearer fixture-token"
        if fault == "exit":
            return 3, "malformed vendor error", err
        return 0, events, err

    monkeypatch.setattr("aieval.access.session.check_plan", quota)
    monkeypatch.setattr("aieval.access.agents.execute", execute)


@pytest.mark.parametrize("alias", sorted(ALIASES))
@pytest.mark.usefixtures("expected_snapshot_warning")
def test_each_route_binds_preflight_and_native_response(profile, alias, monkeypatch):
    # Exercise every historical wire adapter with a synthetic pre-redirect date.
    # Current dispatch refusals are covered separately in test_route_policy.
    monkeypatch.setattr("aieval.access.policy.today", lambda: date(2026, 12, 14))
    a = profile
    route = a.registry.resolve(alias)
    quote, submit = stage(a, alias)
    native = route.lane.program
    if native:
        fake_cli(monkeypatch, quote)
    else:

        async def exchange(request):
            code, data = await simulation(a.registry, "private answer")(quote.inspection)
            data["vendorExtension"] = {"nested": [13, "private field"]}
            return httpx2.Response(
                code,
                json=data,
                headers={
                    "anthropic-ratelimit-input-tokens-reset": "2026-12-26T17:02:10Z",
                    "X-Groq-Region": "test-a",
                    "openai-processing-ms": "487",
                    "X-Unrecognized": "sensitive",
                    "Set-Cookie": "private cookie",
                    "Authorization": "Bearer secret",
                },
            )

        monkeypatch.setattr(CredentialManager, "read", lambda *_: SecretStr("fixture-key-xyz"))
        monkeypatch.setattr(
            httpx2, "AsyncHTTPTransport", lambda **kw: httpx2.MockTransport(exchange)
        )
    assert submit().require_output() == "private answer"
    row = a.ledger.call("matrix", "one")
    assert "private" not in json.dumps(row) and "diagnostic from vendor" not in json.dumps(row)
    assert traffic.verify_call(a.folder, row) == ("client" if native else "http")
    req, body, res, reply = traffic.read_call(a.folder, row)
    assert req["quote"]["approval"] == quote.approval
    assert req["quote"]["provider"] == route.provider.id
    assert req["quote"]["lane"] == route.lane.id
    assert req["quote"]["deployment"] == route.deployment.id
    assert req["quote"]["protocol"] == route.protocol
    if native:
        assert req["argv"] == list(quote.inspection.cli_arguments)
        assert body == quote.inspection.cli_stdin.encode()
        assert req["headroom"]["usage_percent"] == [13]
        assert res["exit_code"] == 0 and res["stderr"] == "diagnostic from vendor"
        assert reply.decode() == agent_events(quote.inspection, "private answer")
        assert "private-login" not in json.dumps([req, res])
        assert traffic.verify(a.folder, row) == "opaque"
    else:
        assert body == quote.inspection.raw_body
        assert json.loads(reply)["vendorExtension"]["nested"][1] == "private field"
        assert res["headers"]["openai-processing-ms"] == "487"
        assert res["headers"]["x-groq-region"] == "test-a"
        assert res["headers"]["anthropic-ratelimit-input-tokens-reset"].endswith("Z")
        assert res["transport"]["http_version"] == "HTTP/1.1"
        assert res["transport"]["headers_ms"] <= res["transport"]["body_ms"]
        assert not {"set-cookie", "authorization", "x-unrecognized"} & res["headers"].keys()


@pytest.mark.parametrize("fault", ["secret", "exit", "damage", "blocked"])
def test_client_nonzero_exit_and_storage_gaps(profile, monkeypatch, fault):
    quote, submit = stage(profile, "gpt-6-luna")
    fake_cli(monkeypatch, quote, fault=fault)
    root = profile.folder / "client-v1" / quote.approval
    if fault == "blocked":
        root.parent.touch()
    result = submit()
    row = profile.ledger.call("matrix", "one")
    if fault == "damage":
        assert result.ok
        (root / "response.bin").write_bytes(b"changed")
        assert traffic.verify_call(profile.folder, row) == "invalid"
    elif fault == "exit":
        assert not result.ok and traffic.verify_call(profile.folder, row) == "client"
        _, _, res, reply = traffic.read_call(profile.folder, row)
        assert res["exit_code"] == 3 and reply == b"malformed vendor error"
    else:
        assert not result.ok and not (root / "response.bin").exists()
        assert traffic.verify_call(profile.folder, row) == "incomplete"
        assert row["receipt"]["dispatch"] == ("unknown" if fault == "blocked" else "attempted")


def test_counter_counts_only_scoped_high_water_marks():
    from aieval.access.packet_meter import Samples

    meter = Samples()
    meter.observe(
        "ESTAB sk:1 cgroup:/own segs_out:2 bytes_sent:30\nESTAB sk:2 cgroup:/other segs_in:500",
        "/own",
    )
    meter.observe(
        "ESTAB sk:1 cgroup:/own segs_out:4 bytes_sent:42 segs_in:3\nESTAB sk:3 cgroup:/own segs_out:1",
        "/own",
    )
    result = meter.report()
    assert result["tcp_segments_out"] == 5 and result["tcp_segments_in"] == 3
    assert result["bytes_sent"] == 42 and result["observed_sockets"] == 2
    assert "sk:" not in str(result)
    assert Samples().report()["tcp_segments_out"] is None


def test_measurement_on_isolated_loopback_excludes_unrelated_connections(tmp_path):
    import os
    from pathlib import Path

    from aieval.access.packet_meter import CURRENT, Samples
    from aieval.access.runtime import execute

    if not Path(f"/run/user/{os.getuid()}/bus").is_socket() or not all(
        Path("/usr/bin", p).is_file() for p in ("ss", "systemd-run", "python3", "bwrap")
    ):
        pytest.skip("requires a Linux user scope and sandbox")
    folder = tmp_path / ".codex"
    folder.mkdir()
    program = tmp_path / "client"
    program.write_text("""#!/usr/bin/python3
import socket,sys,time
assert sys.stdin.read()=="probe"
with socket.socket() as server:
    server.bind(("127.0.0.1",0))
    server.listen()
    with socket.create_connection(server.getsockname(),timeout=2) as t,server.accept()[0] as u:
        t.sendall(b"known-size")
        assert u.recv(30)==b"known-size"
        time.sleep(0.8)
        print("done")
""")
    program.chmod(0o700)
    m = Samples()
    rt = AgentRuntime(program=program, profile=folder)
    token = CURRENT.set(m)
    try:
        code, out, _ = asyncio.run(asyncio.wait_for(execute(rt, "codex", [], "probe"), 5))
    finally:
        CURRENT.reset(token)
    assert code == 0 and out == "done\n"
    stats = m.report()
    assert stats["observed_sockets"] == 2
    assert stats["bytes_sent"] == stats["bytes_received"] == 10
    assert min(stats["tcp_segments_in"], stats["tcp_segments_out"]) >= 1


def test_route_inventory_lists_native_field_coverage_without_values(profile, monkeypatch):
    from unittest.mock import patch

    from aieval import access_cli

    quote, submit = stage(profile, "aieval-groq20")

    async def exchange(request):
        code, data = await simulation(profile.registry, "private answer")(quote.inspection)
        data.update(
            x_groq={"seed": 42, "id": "sensitive-id"},
            system_fingerprint="sensitive",
            private_key_label="do not emit",
        )
        data["usage"]["queue_time"] = 0.02
        return httpx2.Response(
            code, json=data, headers={"X-Request-ID": "sensitive-id", "Retry-After": "5"}
        )

    monkeypatch.setattr(CredentialManager, "read", lambda *_: SecretStr("fixture-key-xyz"))
    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", lambda **kw: httpx2.MockTransport(exchange))
    assert submit().ok
    with (
        patch("aieval.access.Access", return_value=profile),
        patch.object(access_cli, "dump") as out,
    ):
        assert access_cli.main(["audit-calls", "--budget", "matrix", "--by-route"]) == 0
    (r,) = out.call_args.args[0]["routes"]
    assert r["route"] == "aieval-groq20" and r["provider"] == "groq" and r["lane"] == "api"
    assert (
        r["evidence"]["http"] == r["fields"]["x_groq.seed"] == r["fields"]["usage.queue_time"] == 1
    )
    assert r["fields"]["header.x-request-id"] == 1
    assert "private" not in json.dumps(r) and "sensitive" not in json.dumps(r)
