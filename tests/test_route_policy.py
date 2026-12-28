"""No live client, credential or provider is needed to verify route eligibility."""

import asyncio
import io
import json
from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from ai_rosterbench import routes
from ai_rosterbench.access import Access, Connector, Refused
from ai_rosterbench.cli import main


def test_strict_preflight_binds_the_policy_without_changing_provider_bytes(tmp_path):
    access = Access(tmp_path)
    client = Connector(access.registry)
    strict = access.request("local-qwen", "fixture", strict_text_only=True)
    plan = asyncio.run(client.preview(strict))
    ordinary = asyncio.run(client.preview(access.request("local-qwen", "fixture")))
    assert plan.raw_body == ordinary.raw_body and plan.fingerprint != ordinary.fingerprint
    assert json.loads(plan.settings_json)["strict_text_only"] is True
    assert "strict_text_only" not in plan.payload
    with pytest.raises(ValidationError):
        access.request("local-qwen", "fixture", strict_text_only=1)
    with pytest.raises(Refused, match="strict text"):
        asyncio.run(
            client.preview(
                strict.model_copy(
                    update={"controls": strict.controls.model_copy(update={"no_tools": False})}
                )
            )
        )


@pytest.mark.parametrize(
    "alias,level", [("gpt-6-luna", "detection_only"), ("claude-sonnet", "client_declared")]
)
def test_unverified_clients_stop_before_runtime_or_ledger(
    tmp_path, monkeypatch, capsys, alias, level
):
    monkeypatch.chdir(tmp_path)
    access = Access()
    rows = {r["alias"]: r for r in routes(verbosity=2)["routes"]}
    assert rows[alias]["tool_prevention"] == level
    monkeypatch.setattr(Access, "client", lambda *a, **kw: pytest.fail("client setup"))
    req = access.request(alias, "fixture", strict_text_only=True)
    with pytest.raises(Refused, match="strict text"):
        asyncio.run(access.prepare(req, budget="none", operation="forbidden"))
    with pytest.raises(Refused, match="strict text"):
        asyncio.run(Connector().preview(req))
    monkeypatch.setattr("sys.stdin", io.StringIO("sensitive-fixture"))
    assert main(["access", "preview", alias, "--strict-text-only"]) == 1
    out, err = capsys.readouterr()
    assert level in err and "sensitive-fixture" not in out + err
    assert not access.ledger.path.exists()
    assert not asyncio.run(Connector().preview(access.request(alias, "fixture"))).tools


@pytest.mark.parametrize(
    "alias,day,kind",
    [
        ("aieval-openai41", "2027-01-14", "shutdown"),
        ("aieval-google31", "2027-05-07", "shutdown"),
        ("gemini-4-argon", "2026-12-15", "redirect"),
    ],
)
@pytest.mark.usefixtures("expected_snapshot_warning")
def test_lifecycle_boundaries_retain_identity_and_refuse_before_dispatch(
    tmp_path, monkeypatch, alias, day, kind
):
    from aieval.access import policy

    access = Access(tmp_path)
    route = access.registry.resolve(alias)
    when = date.fromisoformat(day)
    monkeypatch.setattr(policy, "today", lambda: when - timedelta(days=1))
    assert not policy.lifecycle(route)["blocked"]
    policy.check_live(route)
    monkeypatch.setattr(policy, "today", lambda: when)
    row = next(r for r in routes(verbosity=2)["routes"] if r["alias"] == alias)
    assert row["lifecycle"] == {"event": kind, "effective": day, "blocked": True}
    assert row["model"] == route.remote_model_id
    req = access.request(alias, "fixture")
    client = Connector(access.registry)
    plan = asyncio.run(client.preview(req))
    assert plan.model == route.remote_model_id
    assert asyncio.run(client.simulate(req, "ok")).ok
    with pytest.raises(Refused, match="lifecycle"):
        asyncio.run(access.prepare(req, budget="synthetic", operation="blocked"))
    monkeypatch.setattr(Connector, "_send", lambda *a: pytest.fail("attempted dispatch"))
    with pytest.raises(Refused, match="lifecycle"):
        asyncio.run(Connector(access.registry, live_fingerprint=plan.fingerprint).run(req))
    assert not access.ledger.path.exists()


def test_deprecation_alone_is_advisory(tmp_path):
    from aieval.access import policy

    route = Access(tmp_path).registry.resolve("magistral-medium")
    assert policy.lifecycle(route) == {"event": "deprecated", "effective": None, "blocked": False}
    policy.check_live(route)
