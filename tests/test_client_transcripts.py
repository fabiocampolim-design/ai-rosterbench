"""Synthetic native client output. No binary, profile, provider or private logs."""

import asyncio
import io
import json
from hashlib import sha256

import pytest

from aieval import access_cli
from aieval.access import AgentRequest, Connector, Refused
from aieval.access.agents import _run_agent
from aieval.access.fixtures import agent_events


def inspect(*args, **kwargs):
    from aieval.access import inspect_transcript

    return inspect_transcript(*args, **kwargs)


@pytest.fixture
def claude():
    plan = asyncio.run(Connector().preview(AgentRequest(route_id="claude-sonnet", input="task")))
    return plan, [json.loads(s) for s in agent_events(plan, "private reply").splitlines()]


def lines(rows):
    return "\n".join(map(json.dumps, rows))


@pytest.mark.parametrize(
    "mutation",
    [
        "late init",
        "duplicate key",
        "invalid turns",
        "unknown number",
        "unexpected tool",
        "invalid ratio",
        "overage",
        "wrong model",
        "no assistant",
        "empty message",
    ],
)
def test_ambiguous_claude_turns_fail_in_managed_reader(claude, mutation):
    plan, rows = claude
    if mutation == "late init":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutation == "invalid turns":
        rows[2]["num_turns"] = True
    elif mutation == "unknown number":
        rows[0]["extra"] = float("nan")
    elif mutation == "unexpected tool":
        rows[1]["message"]["content"].append(dict(type="tool_use"))
    elif mutation == "wrong model":
        rows[1]["message"]["model"] = "private"
    elif mutation == "empty message":
        rows[1]["message"]["content"] = []
    elif mutation == "no assistant":
        rows[2]["modelUsage"] = {plan.model: {}}
        rows.pop(1)
    elif mutation in ("invalid ratio", "overage"):
        rows.insert(
            2,
            dict(
                type="rate_limit_event",
                rate_limit_info=dict(
                    status="allowed", utilization=-0.1, isUsingOverage=mutation == "overage"
                ),
            ),
        )
    data = lines(rows)
    if mutation == "duplicate key":
        data = data.replace('"tools": []', '"tools":["private"],"tools": []')
    result = asyncio.run(_run_agent(plan, fixture=data))
    assert not result.ok and result.output is None
    assert "private" not in result.audit().model_dump_json()


@pytest.mark.parametrize("name", ["claude", "codex", "agy"])
def test_import_returns_minimal_evidence_no_model_inference(name, claude):
    plan, rows = claude
    if name == "codex":
        plan = asyncio.run(Connector().preview(AgentRequest(route_id="gpt-6-luna", input="task")))
        data = agent_events(plan, "private reply")
    elif name == "agy":
        data = json.dumps(
            dict(status="success", response="private reply", usage=dict(input_tokens=20))
        )
    else:
        data = lines(rows)
    report = inspect(name, data, expected_model=plan.model)
    assert report["origin"] == "imported" and report["client"] == name
    assert report["identity"] == ("matches" if name == "claude" else "unavailable")
    assert report["output_sha256"] == sha256(b"private reply").hexdigest()
    assert "private" not in json.dumps(report)
    assert report["usage"]["input_tokens"] == 20
    assert report["usage"]["output_tokens"] == (None if name == "agy" else 10)


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "failed"},
        {"status": "timeout"},
        {"status": "cancelled"},
        {"status": "unexpected"},
        {"response": " "},
        {"result": "extra"},
        {"is_error": True},
        {"usage": {"output_tokens": -1}},
        {"model": "unmatched"},
        {"tool_calls": [{}]},
        {"stop_reason": "length"},
        {"response": 42},
    ],
)
def test_antigravity_rejects_errors_and_ambiguous_answers(bad):
    data = json.dumps({"response": "private answer", "status": "success"} | bad)
    with pytest.raises(Refused) as err:
        inspect("agy", data, expected_model="expected")
    assert "private" not in str(err.value)


@pytest.mark.parametrize(
    "data",
    [
        '{"result":"one","result":"two"}',
        "not json",
        "[]",
        '{"result":"x"}' * 2,
        '{"result":"x","usage":{"input_tokens":NaN}}',
    ],
)
def test_import_rejects_bad_envelopes(data):
    with pytest.raises(Refused):
        inspect("agy", data)


def test_import_cli_accepts_legacy_shape_without_model_disclosure(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = '{"result":"private answer","model":"private ID","is_error":false}'
    monkeypatch.setattr("sys.stdin", io.StringIO(data))
    assert access_cli.main(["check-events", "agy"]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["identity"] == "uncompared"
    assert "private" not in out.out + out.err
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr("sys.stdin", io.StringIO(data))
    assert access_cli.main(["check-events", "agy", "--expected-model", "other"]) == 1
    assert "private" not in capsys.readouterr().err


def test_import_unknown_program_does_not_assume_claude(claude):
    with pytest.raises(Refused):
        inspect("other", lines(claude[1]))


def test_import_preserves_unicode_line_separator_inside_a_json_string(claude):
    plan, rows = claude
    text = "café\u2028lua"
    rows[1]["message"]["content"][0]["text"] = text
    rows[2]["result"] = text
    data = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    assert (
        inspect("claude", data, expected_model=plan.model)["output_sha256"]
        == sha256(text.encode()).hexdigest()
    )


def test_claude_thinking_estimates_are_not_usage(claude):
    plan, rows = claude
    notice = dict(
        type="system",
        subtype="thinking_tokens",
        estimated_tokens=12,
        estimated_tokens_delta=3,
        uuid="u",
        session_id="s",
    )
    rows[1:1] = [notice, notice | {"estimated_tokens": 15, "uuid": "v"}]
    result = asyncio.run(_run_agent(plan, fixture=lines(rows)))
    assert result.ok and result.output == "private reply"
    assert "thinking_tokens" in result.audit().event_kinds
    assert result.audit().usage.output_tokens == 10
    assert result.audit().usage.reasoning_tokens is None
    assert inspect("claude", lines(rows))["usage"]["reasoning_tokens"] is None
    for bad in (
        {"type": "user"},
        {"subtype": "unknown"},
        {"estimated_tokens": True},
        {"estimated_tokens": 2**63},
        {"estimated_tokens_delta": -1},
        {"estimated_tokens_delta": 13},
        {"estimated_tokens_delta": 3.0},
        {"session_id": None},
        {"uuid": ""},
        {"tool": "private"},
    ):
        rows[1] = notice | bad
        with pytest.raises(Refused):
            inspect("claude", lines(rows))
    rows[1] = {k: v for k, v in notice.items() if k != "estimated_tokens"}
    with pytest.raises(Refused):
        inspect("claude", lines(rows))
    rows[0], rows[1] = notice, rows[0]
    with pytest.raises(Refused):
        inspect("claude", lines(rows))
