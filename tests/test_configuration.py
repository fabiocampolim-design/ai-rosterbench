"""Configuration paths run with mock transports and isolated temporary ledgers."""

import asyncio
import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx2
import pytest
from pydantic import ValidationError

from aieval import access_cli
from aieval.access import (
    Access,
    Connector,
    Preset,
    Refused,
    ToolPermissions,
    load_preset,
    parameters,
    workflow,
)
from aieval.access.fixtures import simulation
from aieval.access.inventory import drift, read_inventory
from aieval.access.session import parameter_evidence
from aieval.access.traffic import coverage


def preview(a, alias, **params):
    return asyncio.run(Connector(a.registry).preview(a.request(alias, "example", **params)))


def test_controls_and_native_contracts(tmp_path):
    a = Access(tmp_path)
    for r in a.registry.routes.values():
        data = parameters(r)
        json.dumps(data)
        if r.protocol == "unavailable":
            assert not data["options"]
            continue
        assert data["source"] and data["inventory"]
        if r.lane.program:
            continue
        for option, invalid in (
            ("temperature", 2.1),
            ("top_p", 0.0),
            ("seed", -1),
            ("stop_sequences", [""]),
            ("min_p", True),
            ("top_k", 1.5),
        ):
            with pytest.raises(ValidationError):
                a.request(r.id, "example", **{option: invalid})
    for alias in (
        "claude-sonnet-api",
        "claude-fable-api",
        "gemini-4-neon",
        "gemini-3.8-flash",
        "gemini-4-carbon",
        "claude-opus-api",
        "claude-haiku-api",
        "gemini-4-argon",
        "gemini-4-hydrogen",
    ):
        for key, n in (("temperature", 0), ("top_p", 0.5), ("top_k", 4)):
            with pytest.raises(Refused):
                preview(a, alias, **{key: n})
    for opts in ({"temperature": 1.1}, {"temperature": 0, "top_p": 1}):
        with pytest.raises(Refused):
            preview(a, "aieval-haiku45", **opts)
    with pytest.raises(Refused):
        preview(a, "aieval-ministral3", max_tokens=10, min_tokens=11)
    with pytest.raises(Refused):
        preview(a, "aieval-google31", native={"generationConfig.seed": 1}, seed=1)
    for opts in ({"tools": []}, {"store": True}, {"url": "example"}, {"--profile": "bad"}):
        with pytest.raises(Refused):
            preview(a, "aieval-openai41", native=opts)
    assert (
        preview(a, "aieval-google31", seed=0, top_p=0.8).payload["generationConfig"]["topP"] == 0.8
    )
    assert preview(a, "aieval-google31", native={"generationConfig.seed": 1}) == preview(
        a, "aieval-google31", seed=1
    )
    assert preview(a, "aieval-ministral3", seed=42).payload["random_seed"] == 42
    assert preview(a, "gpt-6-luna-api", verbosity="low").payload["text"]["verbosity"] == "low"
    assert "--verbosity" in preview(a, "gpt-6-luna", native={"--verbosity": "high"}).cli_arguments
    assert preview(a, "claude-sonnet", instructions="abc").cli_arguments[-1] == "abc"
    with pytest.raises(Refused):
        preview(a, "claude-sonnet", instructions="--extra")
    assert (
        preview(a, "local-qwen", seed=0).fingerprint != preview(a, "local-qwen", seed=1).fingerprint
    )


@pytest.mark.parametrize("limit", [None, 4096])
def test_matching_model_limits_and_fingerprints(tmp_path, monkeypatch, capsys, limit):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO("example"))
    argv = ["preview", "local-qwen"]
    options = {}
    if limit is not None:
        argv += ["--max-tokens", str(limit)]
        options["max_tokens"] = limit
    assert access_cli.main(argv) == 0
    cli = json.loads(capsys.readouterr().out)
    access = Access()
    plan = preview(access, "local-qwen", **options)
    assert plan.max_tokens == (limit or 512)
    assert cli["fingerprint"] == plan.fingerprint
    data = parameters(access.registry.resolve("local-qwen"))["options"]["max_tokens"]
    assert data["default"] == data["cli_default"] == 512
    assert access.request("gpt-6-luna", "example").for_inspection().max_tokens is None


def test_presets_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO("private question"))
    assert (
        access_cli.main(
            [
                "configure",
                "local-qwen",
                "--seed",
                "0",
                "--fields",
                '{"color":"string"}',
                "--save",
                "demo",
                "--pin",
            ]
        )
        == 0
    )
    a = Access()
    p = load_preset(a, "@demo")
    assert p.settings["seed"] == 0
    assert access_cli.main(["validate", "@demo"]) == 0
    assert access_cli.main(["simulate", "local-qwen", "--preset", "@demo"]) == 0
    assert "private question" not in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        p.save(a, "demo")
    with pytest.raises(Refused):
        p.options(Access(local_port=1234))
    with pytest.raises(Refused):
        p.save(a, "../wrong")
    assert access_cli.main(["compare-config", "local-qwen", "gpt-6-luna"]) == 0
    assert access_cli.main(["tools", "gpt-6-luna"]) == 0
    assert access_cli.main(["presets", "compare", "demo", "demo"]) == 0
    assert access_cli.main(["parameters", "local-qwen", "--json"]) == 0
    assert access_cli.main(["configure", "local-qwen", "--set", "tools=[]", "--save", "bad"]) == 1
    assert not (tmp_path / "personal/presets/bad.json").exists()
    file = tmp_path / "test.toml"
    file.write_text('version=1\nroute="aieval-google31"\n[native]\n"generationConfig.seed"=21')
    assert access_cli.main(["validate", str(file)]) == 0


def test_preset_history_and_schema(tmp_path):
    a = Access(tmp_path)
    p = Preset(
        version=1,
        route="aieval-google31",
        settings=dict(
            history=[{"role": "assistant", "content": "hi"}], output_fields={"color": "string"}
        ),
    )
    assert len(asyncio.run(p.validate(a)).payload["contents"]) == 2
    with pytest.raises(Refused):
        asyncio.run(Preset(version=1, route="aieval-openai41", settings=p.settings).validate(a))


def test_reported_settings_unknown_without_echo(tmp_path):
    a = Access(tmp_path)
    q = a.request("local-qwen", "test", seed=7, temperature=0, stop_sequences=["sensitive"])
    r = asyncio.run(Connector().simulate(q, "test"))
    data = parameter_evidence(q, r)
    assert data["temperature"]["echo"] == "unknown"
    assert data["temperature"]["accepted_request"] is None
    assert "sensitive" not in json.dumps(data)


def test_changed_metadata():
    original = read_inventory()["surfaces"]["openai"]
    with patch(
        "aieval.access.inventory.observe", return_value=original | {"fields": {"new": "test"}}
    ):
        changes = drift()["openai"]
    assert (
        changes["status"] == "review"
        and changes["added"] == ["new"]
        and "model" in changes["removed"]
    )


def run_tools(a, replies, policy, approve=lambda *_: True):
    async def fake(route, plan, mark):
        mark()
        code, data = await simulation(a.registry, next(outputs))(plan)
        return httpx2.Response(code, json=data)

    outputs = iter(replies)
    with patch.object(Connector, "_send", side_effect=fake):
        return asyncio.run(
            workflow(
                a,
                Preset(version=1, route="local-qwen"),
                "private",
                budget="b",
                operation="op",
                permissions=policy,
                confirm_request=lambda _: True,
                confirm_tool=approve,
            )
        )


def test_tool_policy(tmp_path):
    a = Access(tmp_path)
    a.ledger.open("b")
    policy = ToolPermissions(
        choice="required",
        allow=["count_words", "sum_integers"],
        parallel=True,
        required="count_words",
    )
    step = '{"calls":[{"name":"count_words","arguments":{"text":"sensitive"}},{"name":"sum_integers","arguments":{"values":[1,2]}}]}'
    assert run_tools(a, [step, '{"answer":"done"}'], policy) == "done"
    assert len(a.ledger.tools()) == 2
    assert "sensitive" not in json.dumps(a.ledger.tools())
    with pytest.raises(Refused):
        run_tools(a, [step], policy)
    with pytest.raises(ValidationError):
        ToolPermissions(choice="required", allow=["count_words"], deny=["count_words"])
    assert len(a.ledger.tools()) == 2


@pytest.mark.parametrize(
    "step",
    [
        '{"answer":"skip"}',
        '{"calls":[{"name":"shell","arguments":{}}]}',
        '{"calls":[{"name":"sum_integers","arguments":{"values":[true]}}]}',
        '{"calls":[{"name":"sum_integers","arguments":{"values":[1]}},{"name":"sum_integers","arguments":{"values":[1]}}]}',
        '{"calls":[{"name":"sum_integers","arguments":{"values":[1]}}]}',
        '{"answer":"skip","answer":"skip2"}',
    ],
)
def test_tool_rejection(tmp_path, step):
    a = Access(tmp_path)
    a.ledger.open("b")
    with pytest.raises(Refused):
        run_tools(
            a,
            [step],
            ToolPermissions(choice="required", allow=["sum_integers"], max_calls=1),
            lambda *_: False,
        )
    assert a.ledger.tools() == []


def test_bounded_delegate(tmp_path):
    a = Access(tmp_path)
    a.ledger.open("b")
    policy = ToolPermissions(choice="required", allow=["delegate"], delegate="local-qwen")
    assert (
        run_tools(
            a,
            [
                '{"calls":[{"name":"delegate","arguments":{"text":"subtask"}}]}',
                "delegated",
                '{"answer":"done"}',
            ],
            policy,
        )
        == "done"
    )
    assert len(a.ledger.history()) == 3
    assert coverage(a)["verified"] == 3
    assert a.ledger.tools()[0]["name"] == "delegate"


def test_option_inventory_and_verifier(tmp_path):
    from aieval.access.verification import verify

    inventory = read_inventory()["surfaces"]
    assert {
        "codex",
        "claude",
        "opencode",
        "qwen",
        "agy",
        "kimi",
        "gemini",
        "local",
    } <= inventory.keys()
    assert "--allowedTools" in inventory["claude"]["fields"]
    a = Access(tmp_path)
    results = asyncio.run(
        verify(
            a,
            [
                a.registry.resolve("local-qwen"),
                a.registry.resolve("gpt-6-luna"),
                SimpleNamespace(id="stub", protocol="unavailable"),
            ],
        )
    )
    assert results["local-qwen"]["status"] == "offline_pass"
    assert results["gpt-6-luna"]["status"] == "offline_pass"
    assert results["stub"]["status"] == "unavailable"


def test_tool_cancel_and_replay(tmp_path):
    a = Access(tmp_path)
    a.ledger.open("b")
    a.ledger.start_tool("b", "pending", "sum_integers", "hash", "policy")
    with pytest.raises(Refused):
        a.ledger.start_tool("b", "pending", "sum_integers", "hash", "policy")
    assert a.ledger.tools()[0]["status"] == "pending"
    a.ledger.close("b")
    with pytest.raises(Refused):
        a.ledger.start_tool("b", "new", "sum_integers", "hash", "policy")


def test_first_preset_uses_private_parent_under_normal_umask(tmp_path):
    import os

    access = Access(tmp_path / "personal")
    preset = Preset(version=1, route="local-qwen")
    old = os.umask(0o022)
    try:
        saved = preset.save(access, "demo")
    finally:
        os.umask(old)
    assert not access.folder.stat().st_mode & 0o077
    assert load_preset(Access(access.folder), "@demo") == preset
    saved.chmod(0o644)
    with pytest.raises(Refused):
        load_preset(access, "@demo")
