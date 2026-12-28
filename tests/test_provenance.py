"""Separation of measurements, environment pins and exact approvals."""

import asyncio
import json
import shutil
import tomllib
from pathlib import Path

import pytest

from aieval import access_cli, runner, stats
from aieval.access import Access, Connector, load_registry
from aieval.catalog import Case, Suite


@pytest.mark.parametrize("alias", ["local-qwen", "gpt-6-luna", "claude-sonnet"])
def test_every_receipt_names_implementation_and_effective_configuration(tmp_path, alias):
    a = Access(tmp_path)
    q = a.request(alias, "sample")
    client = Connector(a.registry)
    plan = asyncio.run(client.preview(q))
    result = asyncio.run(client.simulate(q, "ok"))
    record = result.audit().model_dump(mode="json")
    for key in ["connector_sha256", "pricing_sha256", "routing_sha256", "configuration_sha256"]:
        assert len(record[key]) == 64 and record[key] == getattr(plan, key)
    assert record["connector_sha256"] != record["configuration_sha256"]
    assert "applied_effort" not in record
    if alias == "local-qwen":
        from aieval.access import AuditRecord

        record["applied_effort"] = record.pop("reported_effort")
        for key in ("connector_sha256", "pricing_sha256", "routing_sha256"):
            record.pop(key)
        old = AuditRecord.model_validate(record)
        assert old.connector_sha256 is None and old.reported_effort is None


def test_dependency_change_alone_invalidates_the_quote(tmp_path, monkeypatch):
    from aieval.access import inspection

    access = Access(tmp_path)
    req = access.request("local-qwen", "synthetic")

    def quote():
        return asyncio.run(access.prepare(req, budget="fixture", operation="once"))

    current = quote()
    versions = dict(inspection.VERSIONS)
    assert versions["pydantic-ai-slim"] != "2.70.0"
    versions["pydantic-ai-slim"] = "2.70.0"
    monkeypatch.setattr(inspection, "VERSIONS", tuple(versions.items()))
    previous = quote()
    assert current.inspection.raw_body == previous.inspection.raw_body
    assert current.inspection.fingerprint != previous.inspection.fingerprint
    assert current.approval != previous.approval
    assert not access.ledger.path.exists()


def test_price_only_change_keeps_route_identity_but_requires_new_approval():
    rate = dict(source="https://example.org", valid_from="2027-01-01", valid_until="2027-01-02")
    left, right = [
        load_registry(rates={"aieval-openai41": dict(rate, per_mtok=[x, 1])}) for x in (1, 2)
    ]
    assert left.routing_sha256 == right.routing_sha256
    assert left.pricing_sha256 != right.pricing_sha256
    assert left.configuration_sha256 != right.configuration_sha256
    other = load_registry(local_port=45678, rates={"aieval-openai41": dict(rate, per_mtok=[1, 1])})
    assert other.routing_sha256 != left.routing_sha256
    assert other.pricing_sha256 == left.pricing_sha256


def test_connector_digest_tracks_source_independent_of_checkout_location(tmp_path):
    import aieval.access.provenance as prov

    package = Path(prov.__file__).resolve().parents[1]
    copy = tmp_path / "aieval"
    shutil.copytree(package, copy)
    before = prov.connector_digest(copy)
    assert before == prov.connector_digest(package)
    with (copy / "access" / "session.py").open("a") as f:
        f.write("\n# revision\n")
    assert prov.connector_digest(copy) != before


def test_environment_drift_remains_visible_without_reclassifying_the_grader(tmp_path, monkeypatch):
    suite = Suite("demo", [Case("one", "?", {}), Case("two", "?", {})], lambda *_: {"pass": True})

    def plan():
        return runner.plan(suite, "sample", suite.cases, 1, 0, {})

    before = plan()
    monkeypatch.setattr(runner, "PINS", tmp_path)
    (tmp_path / "uv.lock").write_text("other dependencies")
    after = plan()
    assert before["implementation"] == after["implementation"]
    assert before["lock_sha256"] != after["lock_sha256"]
    rows = [runner.attempt(suite, lambda *_: {"output": "ok"}, c, 0) for c in suite.cases]
    delta = stats.compare((before, rows), (after, rows))
    assert delta["lock_changed"] and delta["difference"] == 0
    assert "few" in delta["method"].lower()
    after["packages"]["nltk"] = "different"
    with pytest.raises(ValueError, match="packages"):
        stats.compare((before, rows), (after, rows))


def test_bundled_price_crosscheck_is_advisory_and_keeps_rate_template(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    assert access_cli.main(["rates", "--provider", "deepseek"]) == 0
    text = capsys.readouterr().out
    assert text.count("differs") == 2
    assert tomllib.loads(text)["rates"]["deepseek-flash"]["per_mtok"] == [0.3, 1.2]
    assert not list(tmp_path.iterdir())


def test_managed_model_mismatch_is_diagnosable_without_retaining_free_text(tmp_path, monkeypatch):
    import httpx2

    from aieval.access.fixtures import simulation

    a = Access(tmp_path)
    a.ledger.open("trial")
    q = a.request("local-qwen", "demo")

    async def unexpected(self, route, plan, mark):
        mark()
        _, reply = await simulation(a.registry, "ok")(plan)
        return httpx2.Response(200, json=reply | {"model": "private alias"})

    monkeypatch.setattr(Connector, "_send", unexpected)
    result = asyncio.run(
        a.ask(q.route_id, "demo", budget="trial", operation="one", confirm=lambda _: True)
    )
    assert not result.ok
    (row,) = a.ledger.history()
    assert "private alias" not in json.dumps(row)
    assert len(row["receipt"]["reported_model_sha256"]) == 64
