"""The managed transport is inert. The audit path and the ledger are real and disposable."""

import asyncio
import json
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from types import SimpleNamespace

import httpx2
import pytest
from pydantic import SecretStr

from aieval import access_cli
from aieval.access import Access, Connector, CredentialManager, Refused
from aieval.access.fixtures import simulation

KEY = "fixture-provider-key"
PROMPT = "private prompt é"
ANSWER = "private answer"
ALIAS = "aieval-groq20"


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    today = datetime.now(UTC).date()
    folder = tmp_path / "personal"
    folder.mkdir(mode=0o700)
    (folder / "access.toml").touch(mode=0o600)
    (folder / "access.toml").write_text(f"""[desktop]
groq="aieval"
[rates."{ALIAS}"]
per_mtok=[1, 1]
valid_from="{today}"
valid_until="{today}"
source="https://example.org"
""")
    a = Access()
    a.ledger.open("demo", "1")
    opts = dict(budget="demo", operation="one")
    q = a.request(ALIAS, PROMPT)
    quote = asyncio.run(a.prepare(q, **opts))
    root = a.folder / "http-v1" / quote.approval

    def send():
        return asyncio.run(a.send(q, approval=quote.approval, **opts))

    calls = []
    spec = SimpleNamespace(
        access=a,
        quote=quote,
        root=root,
        send=send,
        calls=calls,
        status=200,
        body=None,
        headers={},
        observed=[],
    )

    async def exchange(request):
        calls.append(request.content)
        spec.observed.append((root / "request.bin").is_file())
        if spec.body is None:
            _, data = await simulation(a.registry, ANSWER)(quote.inspection)
            spec.body = json.dumps(data, indent=2).encode() + b"\n"
        return httpx2.Response(spec.status, content=spec.body, headers=spec.headers)

    monkeypatch.setattr(CredentialManager, "read", lambda *_: SecretStr(KEY))
    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", lambda **kw: httpx2.MockTransport(exchange))
    return spec


def unpack(path):
    assert path.stat().st_mode & 0o777 == 0o600
    header, body = path.read_bytes().split(b"\n", 1)
    return json.loads(header), body


@pytest.mark.parametrize("mode", ["ok", "limited", "malformed", "empty"])
def test_private_exact_pair_before_parsing_and_no_authentication_data(case, mode, capsys):
    c = case
    assert not c.root.exists()
    assert c.quote.summary()["http_audit"] == "http-audit-v1"
    c.headers = {
        "X-Request-ID": "req_fixture",
        "X-RateLimit-Remaining-Requests": "7",
        "Retry-After": "6.2",
        "Set-Cookie": "private-cookie",
        "Authorization": KEY,
        "X-Other": PROMPT[:-1],
        "X-Ratelimit-Limit-Tokens": KEY,
        "request-id": KEY,
    }
    if mode == "limited":
        c.status = 429
        c.body = (
            b'{"error":{"message":"private details see /billing","code":"rate_limit_exceeded"}}'
        )
    elif mode == "malformed":
        c.body = b"\xff{invalid"
    elif mode == "empty":
        c.body = b""
    result = c.send()
    assert result.ok == (mode == "ok")
    assert c.observed == [True] and c.calls == [c.quote.inspection.raw_body]
    (row,) = c.access.ledger.history()
    assert "private details" not in json.dumps(row)
    assert c.root.stat().st_mode & 0o777 == 0o700
    assert c.root.parent.stat().st_mode & 0o777 == 0o700
    req, body = unpack(c.root / "request.bin")
    assert req["method"] == "POST" and req["endpoint"] == c.quote.inspection.endpoint
    assert body == c.calls[0]
    reply, raw = unpack(c.root / "response.bin")
    assert raw == c.body and reply["status"] == c.status
    assert reply["headers"] == {
        "x-request-id": "req_fixture",
        "x-ratelimit-remaining-requests": "7",
        "retry-after": "6.2",
    }
    audit = row["receipt"]["http_audit"]
    assert audit["state"] == "complete"
    for part in ("request", "response"):
        blob = (c.root / (part + ".bin")).read_bytes()
        assert KEY.encode() not in blob and b"private-cookie" not in blob
        assert sha256(blob).hexdigest() == audit[part + "_sha256"]
    assert access_cli.main(["audit-http", "--budget", "demo"]) == 0
    report = capsys.readouterr().out
    assert json.loads(report)["verified"] == 1
    for secret in [KEY, PROMPT, ANSWER, "req_fixture", "private details"]:
        assert secret not in report and secret not in json.dumps(row, ensure_ascii=False)


@pytest.mark.parametrize(
    "damage", ["request", "response", "absent", "link", "permissions", "status", "body_hash"]
)
def test_offline_verifier_rejects_lost_or_mixed_evidence(case, damage, capsys):
    c = case
    assert c.send().ok
    p = c.root / "response.bin"
    if damage == "absent":
        p.unlink()
    elif damage == "link":
        other = p.rename(c.root / "other")
        p.symlink_to(other)
    elif damage == "permissions":
        p.chmod(0o644)
    elif damage in ("body_hash", "status"):
        receipt = c.access.ledger.history()[0]["receipt"]
        receipt.update(
            {"response_sha256": "0" * 64} if damage == "body_hash" else {"status_code": 400}
        )
        with c.access.ledger.transaction() as db:
            db.execute("UPDATE calls SET receipt=?", (json.dumps(receipt),))
    else:
        (c.root / (damage + ".bin")).write_bytes(b"damaged")
    assert access_cli.main(["audit-http"]) == 2
    assert json.loads(capsys.readouterr().out)["invalid"] == 1


@pytest.mark.parametrize("fault", ["file", "symlink", "permissive", "collision"])
def test_unavailable_private_store_prevents_post(case, fault):
    c = case
    if fault == "file":
        c.root.parent.touch()
    elif fault == "symlink":
        c.root.parent.symlink_to(c.access.folder.resolve())
    elif fault == "permissive":
        c.root.parent.mkdir()
        c.root.parent.chmod(0o755)
    else:
        c.root.mkdir(mode=0o700, parents=True)
        (c.root / "request.bin").write_bytes(b"old")
    assert not c.send().ok and not c.calls
    assert c.access.ledger.history()[0]["receipt"]["http_audit"]["state"] == "request_write_failed"
    if fault == "collision":
        assert (c.root / "request.bin").read_bytes() == b"old"


@pytest.mark.parametrize("mode", ["plain", "escaped", "other_token", "oversized"])
def test_unsafe_or_unbounded_responses_have_an_explicit_gap(case, mode, capsys):
    c = case
    c.body = {
        "plain": KEY.encode(),
        "escaped": b'{"echo":"fixture-\\u0070rovider-key"}',
        "other_token": b"gsk_" + b"x" * 45,
        "oversized": b" " * 4_194_305,
    }[mode]
    assert not c.send().ok
    assert not (c.root / "response.bin").exists()
    row = c.access.ledger.history()[0]
    assert row["status"] == "uncertain" and row["receipt"]["http_audit"]["state"] == "request_only"
    assert access_cli.main(["audit-http"]) == 2
    assert json.loads(capsys.readouterr().out)["incomplete"] == 1


def test_response_storage_failure_keeps_overrun_guard_and_suppresses_answer(case, monkeypatch):
    from aieval.access import traffic

    c = case

    async def post(self, route, plan, mark):
        mark()
        _, data = await simulation(c.access.registry, ANSWER)(plan)
        data["usage"] = {"prompt_tokens": 900000, "completion_tokens": 3}
        return httpx2.Response(200, json=data)

    def fail(*args, **kwargs):
        raise OSError("private directory")

    monkeypatch.setattr(Connector, "_send", post)
    monkeypatch.setattr(traffic.Capture, "response", fail)
    result = c.send()
    assert not result.ok and result.output is None and result.response.text is None
    row = c.access.ledger.history()[0]
    assert row["status"] == "over_limit" and c.access.ledger.balances()[0]["closed"]
    assert row["receipt"]["http_audit"]["state"] == "response_write_failed"
    assert "private directory" not in json.dumps(row)
    with pytest.raises(Refused):
        c.send()


def test_pre_policy_cli_and_empty_sets_never_pass_as_audited(case, capsys):
    assert access_cli.main(["audit-http", "--budget", "absent"]) == 2
    assert json.loads(capsys.readouterr().out)["verified"] == 0
    with case.access.ledger.transaction() as db:
        for i in (0, 1):
            db.execute(
                "INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?)",
                ("demo", str(i), "old", "date", "a" * 64, 0, i, "ok", "{}"),
            )
    assert access_cli.main(["audit-http"]) == 2
    summary = json.loads(capsys.readouterr().out)
    assert summary["legacy"] == summary["opaque"] == 1 and summary["verified"] == 0


@pytest.mark.parametrize("status", [200, 429])
def test_account_check_is_one_scoped_audited_get_and_keeps_existing_snapshot(
    case, monkeypatch, capsys, status
):
    from aieval.access.discovery import URLS

    folder = case.access.folder
    (folder / "catalog.json").write_bytes(b"{}")
    sent = []

    def get(request):
        sent.append((request.method, str(request.url)))
        return httpx2.Response(
            status,
            json={"data": [{"id": "openai/gpt-oss-20b", "active": True}]},
            headers={
                "Set-Cookie": "private-cookie",
                "x-ratelimit-limit-tokens": "1234",
                "x-request-id": "unique-id",
            },
        )

    real_client = httpx2.Client
    monkeypatch.setattr(
        httpx2,
        "Client",
        lambda **kwargs: real_client(transport=httpx2.MockTransport(get), **kwargs),
    )
    assert access_cli.main(["check-catalog", "groq"]) == (0 if status == 200 else 2)
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["inference_capacity"] == "unknown"
    assert data["pages"][0]["status"] == status
    assert data["pages"][0]["limits"] == {"x-ratelimit-limit-tokens": "1234"}
    assert sent == [("GET", URLS["groq"])]
    assert (folder / "catalog.json").read_bytes() == b"{}" and case.access.ledger.history() == []
    (report,) = list((folder / "catalog-audit").rglob("record.bin"))
    assert KEY not in out and "unique-id" not in out
    for path in report.parent.iterdir():
        assert KEY.encode() not in path.read_bytes() and b"private-cookie" not in path.read_bytes()
    meta, _ = unpack(report)
    for part in ("request", "response"):
        assert (
            meta[part + "_sha256"]
            == sha256((report.parent / (part + ".bin")).read_bytes()).hexdigest()
        )
    assert access_cli.main(["check-catalog", "unbound"]) != 0
    assert len(sent) == 1


def test_managed_success_requires_the_capture_callback(case, monkeypatch):
    c = case
    old = c.access.client

    def missing(*args, **kwargs):
        kwargs.pop("on_response", None)
        return old(*args, **kwargs)

    monkeypatch.setattr(c.access, "client", missing)
    result = c.send()
    assert not result.ok and result.error == "http_audit_failure"
    assert c.access.ledger.history()[0]["status"] == "uncertain"


def test_retention_policy_is_bound_to_approval(case, monkeypatch):
    approval = case.quote.approval
    monkeypatch.setattr("aieval.access.session.POLICY", "different-retention")
    assert case.quote.approval != approval
    with pytest.raises(Refused):
        asyncio.run(
            case.access.send(
                case.access.request(ALIAS, PROMPT),
                budget="demo",
                operation="one",
                approval=approval,
            )
        )
    assert not case.calls and not case.access.ledger.history()


@pytest.mark.parametrize("change", ["budget", "operation", "reserved", "connector_sha256"])
def test_verified_record_cannot_be_moved_to_a_different_operation_or_build(case, change):
    from aieval.access.traffic import verify

    assert case.send().ok
    (row,) = case.access.ledger.history()
    assert verify(case.access.folder, row) == "verified"
    if change == "connector_sha256":
        row["receipt"][change] = "a" * 64
    elif change == "reserved":
        row[change] += 1
    else:
        row[change] = "other"
    assert verify(case.access.folder, row) == "invalid"


def test_response_loss_still_records_safe_headers_and_sent_protocol(case):
    c = case
    c.headers = {
        "x-ratelimit-remaining-tokens": "745",
        "set-cookie": "do-not-copy",
        "x-request-id": "test-specific",
    }
    c.body = KEY.encode()
    assert not c.send().ok
    (row,) = c.access.ledger.history()
    meta, body = unpack(c.root / "partial.bin")
    assert body == b"" and meta["status"] == 200
    assert meta["headers"]["x-ratelimit-remaining-tokens"] == "745"
    assert (
        row["receipt"]["http_audit"]["partial_sha256"]
        == sha256((c.root / "partial.bin").read_bytes()).hexdigest()
    )
    assert meta["transport"]["request_headers"]["content-length"] == str(
        len(c.quote.inspection.raw_body)
    )
    assert "authorization" not in meta["transport"]["request_headers"]
    assert "do-not-copy" not in str(meta) and KEY not in str(meta)
    assert row["status"] == "uncertain" and not (c.root / "response.bin").exists()


def test_progress_separates_price_estimate_from_settlement_and_private_evidence(case, capsys):
    result = case.send()
    assert result.ok and result.require_output() == ANSWER
    out, err = capsys.readouterr()
    assert not out
    assert "live" in err and "warnings=" in err and "attempts=1" in err
    assert f"reservation_usd={case.quote.micro_usd / 1e6}" in err
    assert f"estimated_usd={result.cost.estimated_usd}" in err
    assert "reported_usd=unknown" in err and "actual_usd=unknown" in err
    for private in (KEY, PROMPT, ANSWER, case.quote.approval, case.quote.inspection.account_id):
        assert private not in err
    assert (case.root / "response.bin").exists()


def test_managed_event_order_deadline_and_private_runtime(case, monkeypatch, capsys):
    """A transport must observe its write-ahead events before returning any response."""
    from ai_rosterbench.access.ledger import Ledger
    from ai_rosterbench.access.traffic import Capture

    seen = []
    save = Capture.response

    def observe(self, *args):
        seen.extend(e["phase"] for e in Ledger(case.access.folder).events())
        return save(self, *args)

    monkeypatch.setattr(Capture, "response", observe)
    monkeypatch.setenv("ROSTERBENCH_DISPATCHER", "automation")
    a = Access()
    assert a.ledger.events() == []
    result = asyncio.run(
        a.send(
            a.request(ALIAS, PROMPT),
            budget="demo",
            operation="one",
            approval=case.quote.approval,
            execution_timeout=15,
        )
    )
    assert result.ok
    assert seen == ["reserved", "dispatch"]
    events = a.ledger.events("demo")
    assert [e["phase"] for e in events] == ["reserved", "dispatch", "finished"]
    assert events[-1]["outcome"] == "ok" and not a.ledger.events("other")
    assert all(datetime.fromisoformat(e["at"]).tzinfo == UTC for e in events)
    env = events[0]["context"]
    assert env["dispatcher"] == "automation" and env["effective_timeout_s"] == 15
    assert env["request_timeout_s"] == 120 and env["execution_timeout_s"] == 15
    assert env["python"] and env["platform"] and env["libraries"]
    assert access_cli.main(["events", "--budget", "demo"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == events
    for secret in (KEY, PROMPT, ANSWER, case.quote.approval):
        assert secret not in err and secret not in out
    assert "dispatch marker" in err and "settlement recorded" in err


def test_dispatcher_is_a_closed_role_and_never_an_identity(case, monkeypatch, capsys):
    monkeypatch.setenv("ROSTERBENCH_DISPATCHER", PROMPT)
    with pytest.raises(Refused):
        Access()
    with pytest.raises(Refused):
        Access(dispatcher=ANSWER)
    assert not case.calls
    out, err = capsys.readouterr()
    assert PROMPT not in out + err and ANSWER not in out + err


def test_legacy_event_read_is_nonmutating(tmp_path):
    import sqlite3

    from ai_rosterbench.access.ledger import Ledger

    ledger = Ledger(tmp_path)
    ledger.path.touch(mode=0o600)
    with closing(sqlite3.connect(ledger.path)) as db, db:
        db.execute("CREATE TABLE historic(id INTEGER PRIMARY KEY)")
    before = ledger.path.read_bytes()
    assert ledger.events() == []
    assert ledger.path.read_bytes() == before
