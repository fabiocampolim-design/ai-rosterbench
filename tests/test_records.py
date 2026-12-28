"""Round trips and operator evidence use only disposable records."""

import asyncio
import json
from hashlib import sha256

import pytest
from pydantic import BaseModel, ValidationError

from aieval import access_cli
from aieval.access import Access, Connector, InferenceRequest, Refused


@pytest.mark.parametrize("alias", ["local-qwen", "aieval-openai41", "gpt-6-luna", "claude-sonnet"])
@pytest.mark.usefixtures("expected_snapshot_warning")
def test_preview_survives_request_json_roundtrip(tmp_path, alias):
    a = Access(tmp_path)
    q = a.request(alias, "test\nα")
    restored = type(q).model_validate_json(q.model_dump_json())
    assert restored == q and type(q).model_validate(q.model_dump(mode="json")) == q
    c = Connector(a.registry)
    assert asyncio.run(c.preview(q)).fingerprint == asyncio.run(c.preview(restored)).fingerprint


def test_structured_type_must_be_explicitly_bound_on_load(tmp_path):
    class Answer(BaseModel):
        answer: int

    q = Access(tmp_path).request("local-qwen", "question", output_type=Answer)
    assert q.model_dump()["output_type"] is Answer
    raw = q.model_dump_json()
    assert json.loads(raw)["output_type"]["schema"] == Answer.model_json_schema()
    with pytest.raises(ValidationError):
        InferenceRequest.model_validate_json(raw)
    assert InferenceRequest.model_validate_json(raw, context={"output_type": Answer}) == q
    payload = json.loads(raw)
    payload["output_type"]["schema"] = {}
    with pytest.raises(ValidationError):
        InferenceRequest.model_validate(payload, context={"output_type": Answer})
    with pytest.raises(ValidationError):
        InferenceRequest.model_validate(payload | {"output_type": "untrusted.Type"})


@pytest.fixture
def unresolved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = Access()
    q = asyncio.run(a.prepare(a.request("local-qwen", "question"), budget="b", operation="call"))
    ledger = a.ledger
    ledger.open("b")
    ledger.reserve(q)
    ledger.start_tool("b", "call", "record", "arg", "policy")
    ledger.end_tool("b", "call", "uncertain", None)
    ledger.close("b")
    return ledger, q


PROOF = sha256(b"operator evidence fixture").hexdigest()


@pytest.mark.parametrize("kind", ["request", "tool"])
def test_reconciliation_is_a_separate_final_finding(kind, unresolved, capsys):
    ledger, q = unresolved
    before = ledger.balances(), ledger.history(), ledger.tools()
    args = [
        "reconcile",
        kind,
        "--budget",
        "b",
        "--id",
        "call",
        "--finding",
        "effect-observed",
        "--evidence-sha256",
        PROOF,
    ]
    assert access_cli.main(args) == 0
    capsys.readouterr()
    assert access_cli.main(["unresolved"]) == 2
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 2
    decision = next(r for r in rows if r["kind"] == kind)["reconciliation"]
    assert decision["finding"] == "effect-observed" and decision["evidence_sha256"] == PROOF
    assert access_cli.main(["unresolved", "--outstanding"]) == 2
    (other,) = json.loads(capsys.readouterr().out)
    assert other["kind"] != kind
    ledger.reconcile(other["kind"], "b", "call", "no-effect-observed", PROOF)
    assert access_cli.main(["unresolved", "--outstanding"]) == 0
    assert before == (ledger.balances(), ledger.history(), ledger.tools())
    with pytest.raises(Refused):
        ledger.reconcile(kind, "b", "call", "no-effect-observed", PROOF)
    with pytest.raises(Refused):
        ledger.reserve(q)


@pytest.mark.parametrize("failure", ["nonexistent", "bad_digest", "inconclusive", "settled"])
def test_reconciliation_rejects_invalid_evidence(unresolved, failure):
    ledger, q = unresolved
    if failure == "settled":
        ledger.finish(q, "ok", {})
    with pytest.raises(Refused):
        ledger.reconcile(
            "request",
            "b",
            "absent" if failure == "nonexistent" else "call",
            "inconclusive" if failure == "inconclusive" else "effect-observed",
            "bad" if failure == "bad_digest" else PROOF,
        )
    assert all("reconciliation" not in r for r in ledger.unresolved())


def test_late_settlement_keeps_original_reconciliation_auditable(unresolved):
    ledger, q = unresolved
    ledger.reconcile("request", "b", "call", "no-effect-observed", PROOF)
    ledger.finish(q, "uncertain", {})
    assert any(r["kind"] == "request" for r in ledger.unresolved(outstanding=True))
    (decision,) = ledger.reconciliations("b")
    assert decision["status"] == "pending"
