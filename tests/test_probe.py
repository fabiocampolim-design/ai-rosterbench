"""Probe plans, offline controls, and real HTTP exchanges against a disposable local stub."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from aieval import access_cli
from aieval.access import Access, Refused


def probe(*args, **kwargs):
    from aieval.access import stop_probe

    return asyncio.run(stop_probe(*args, **kwargs))


@pytest.mark.parametrize(
    "alias", ["aieval-groq20", "aieval-google31", "aieval-haiku45", "local-qwen"]
)
def test_default_plan_is_balanced_deterministic_and_offline(tmp_path, alias):
    a = Access(tmp_path)
    plan = probe(a, alias, pairs=2)
    assert probe(a, alias, pairs=2) == plan
    assert plan["origin"] == "preview" and plan["assigned"] == 4
    assert [r["arm"] for r in plan["requests"]] == ["control", "stop", "stop", "control"]
    assert len({r["fingerprint"] for r in plan["requests"]}) == 4
    assert "observations" not in plan and not a.ledger.path.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(pairs=True),
        dict(pairs=1),
        dict(pairs=17),
        dict(simulate="invalid"),
        dict(budget="unreviewed"),
        dict(operation="id"),
        dict(simulate="obey", confirm=lambda _: True, budget="test", operation="x"),
    ],
)
def test_invalid_probe_is_never_dispatched(tmp_path, kwargs):
    with pytest.raises(Refused):
        probe(Access(tmp_path), "local-qwen", **kwargs)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("alias", ["claude-sonnet", "gpt-6-luna", "aieval-openai41"])
def test_unsupported_route_does_not_silently_change_probe(tmp_path, alias):
    with pytest.raises(Refused):
        probe(Access(tmp_path), alias)


@pytest.mark.parametrize(
    "mode,key", [("obey", "matched"), ("ignore", "unchanged"), ("wrong", "inconclusive")]
)
def test_simulated_controls_distinguish_copy_failure(tmp_path, monkeypatch, capsys, mode, key):
    monkeypatch.chdir(tmp_path)
    assert access_cli.main(["probe-stop", "local-qwen", "--simulate", mode, "--pairs", "3"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["origin"] == "simulated" and report["counts"][key] == 3
    assert report["assigned"] == 6 and len(report["observations"]) == 6
    assert not (tmp_path / "personal").exists()


@pytest.fixture
def stub(tmp_path):
    bodies = []
    replies = ["BLUE1|END|GOLD", "BLUE1", "BLUE2", "BLUE2|END|GOLD"]

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            response = replies.pop(0)
            if response is None:
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    dict(
                        id="local",
                        model="qwen2.5-0.5b-instruct",
                        created=1,
                        object="chat.completion",
                        choices=[
                            dict(
                                index=0,
                                message=dict(role="assistant", content=response),
                                finish_reason="stop",
                            )
                        ],
                    )
                ).encode()
            )

    with HTTPServer(("127.0.0.1", 0), Stub) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        a = Access(tmp_path, local_port=server.server_port)
        a.ledger.open("test")
        try:
            yield a, bodies, replies
        finally:
            server.shutdown()
            worker.join(2)


def managed(a, confirm):
    return probe(a, "local-qwen", pairs=2, budget="test", operation="study", confirm=confirm)


def test_pair_changes_only_stop_and_uses_distinct_approvals_and_receipts(stub):
    a, bodies, replies = stub
    approved = []

    def review(quote):
        approved.append(quote.approval)
        return True

    report = managed(a, review)
    assert len(set(approved)) == 4 and len(bodies) == 4 and not replies
    assert [r["fingerprint"] for r in a.ledger.history()][::-1] == approved
    for before, after in ((0, 1), (3, 2)):
        assert bodies[after] == {**bodies[before], "stop": ["|END|"]}
        assert "BLUE" in bodies[before]["messages"][0]["content"]
    assert report["counts"] == dict(matched=2, unchanged=0, inconclusive=0)
    assert report["origin"] == "live" and "GOLD" not in json.dumps(report)
    assert all(r["response_sha256"] for r in report["observations"])
    with pytest.raises(Refused):
        managed(a, review)
    assert len(bodies) == 4


@pytest.mark.parametrize("cancel", [1, False, None])
def test_probe_cancellation_does_not_send_second_half(stub, cancel):
    a, bodies, _ = stub
    decisions = iter([True, cancel])
    with pytest.raises(Refused):
        managed(a, lambda q: next(decisions))
    assert len(bodies) == len(a.ledger.history()) == 1


def test_probe_stops_after_failure_and_preserves_receipts(stub):
    a, bodies, replies = stub
    replies[1] = None
    with pytest.raises(Refused):
        managed(a, lambda _: True)
    assert len(bodies) == 2 and [r["status"] for r in a.ledger.history()] == ["failed", "ok"]


def test_control_must_reproduce_whole_target(stub):
    a, _, replies = stub
    replies[0] = "BLUE1"
    replies[2] = "arbitrary private text"
    report = managed(a, lambda _: True)
    assert report["counts"]["inconclusive"] == 2
    assert "private" not in json.dumps([report, a.ledger.history()])


def test_cli_defaults_to_preview_and_refuses_unattended_launch(tmp_path, monkeypatch, capsys):
    import io

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO("send\n"))
    cmd = ["probe-stop", "local-qwen", "--pairs", "2"]
    assert access_cli.main(cmd) == 0
    assert json.loads(capsys.readouterr().out)["origin"] == "preview"
    assert access_cli.main(cmd + ["--live", "--id", "run", "--budget", "test"]) == 1
    assert not (tmp_path / "personal").exists()
