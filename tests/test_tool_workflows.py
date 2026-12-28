"""Real workflow state machine, disposable ledger and deterministic model replies."""

import asyncio
import json

import httpx2
import pytest
from pydantic import ValidationError

from aieval import access_cli
from aieval.access import (
    Access,
    Arguments,
    Connector,
    Preset,
    Refused,
    Tool,
    ToolPermissions,
    workflow,
)
from aieval.access.fixtures import simulation
from aieval.access.traffic import coverage


class Input(Arguments):
    text: str


def step(*texts):
    return json.dumps({"calls": [{"name": "record", "arguments": {"text": t}} for t in texts]})


DONE = '{"answer":"done"}'


@pytest.fixture
def context(tmp_path, monkeypatch):
    a = Access(tmp_path)
    a.ledger.open("trial")
    seen = []

    async def run(replies, *, override=None, allow=lambda *_: True, handler=None, **settings):
        answers = iter(replies)

        async def respond(self, route, plan, mark):
            mark()
            code, data = await simulation(a.registry, next(answers))(plan)
            return httpx2.Response(code, json=data)

        monkeypatch.setattr(Connector, "_send", respond)
        policy = dict(choice="auto", allow=["record"], max_calls=3) | settings
        return await workflow(
            a,
            Preset(version=1, route="local-qwen"),
            "Synthetic task",
            budget="trial",
            operation="session",
            permissions=ToolPermissions(**policy),
            confirm_request=lambda quote: True,
            confirm_tool=allow,
            tools={
                "record": override
                or Tool("Record once", Input, handler or (lambda args: seen.append(args.text)))
            },
        )

    return a, seen, run


@pytest.mark.parametrize("parallel", [True, False])
def test_tool_ceiling_applies_to_combined_batch_before_any_approval(context, parallel):
    a, seen, run = context
    with pytest.raises(Refused, match="limit"):
        asyncio.run(
            run(
                [step("first", "next")],
                limits=[dict(name="record", max_calls=1)],
                parallel=parallel,
                allow=lambda *_: pytest.fail("partial approval"),
            )
        )
    assert seen == [] and not a.ledger.tools()


def test_tool_ceiling_survives_turn_boundary(context):
    a, seen, run = context
    with pytest.raises(Refused, match="limit"):
        asyncio.run(run([step("first"), step("second")], limits=[dict(name="record", max_calls=1)]))
    assert seen == ["first"]
    assert [t["status"] for t in a.ledger.tools()] == ["ok"]


@pytest.mark.parametrize(
    "bad",
    [
        [{"name": "missing", "max_calls": 1}],
        [{"name": "record", "max_calls": 0}],
        [{"name": "record", "max_calls": True}],
        [{"name": "record", "max_result_bytes": 8193}],
        [{"name": "record", "max_calls": 1}] * 2,
        [{"name": "record", "max_argument_bytes": -1}],
    ],
)
def test_invalid_limits_rejected_before_first_model_request(context, bad):
    a, seen, run = context
    with pytest.raises(ValidationError):
        asyncio.run(run([DONE], limits=bad))
    assert not a.ledger.history()


@pytest.mark.parametrize("timeout", [True, "5", 0, -1, float("inf")])
def test_policy_timeout_is_strict(timeout):
    with pytest.raises(ValidationError):
        ToolPermissions(timeout=timeout)


def test_arguments_bound_checked_before_whole_batch(context):
    a, seen, run = context
    with pytest.raises(Refused, match="argument"):
        asyncio.run(
            run(
                [step("ok", "private content")], limits=[dict(name="record", max_argument_bytes=15)]
            )
        )
    assert seen == [] and not a.ledger.tools()


def test_result_limit_does_not_forward_oversized_reply(context):
    a, seen, run = context
    with pytest.raises(Refused):
        asyncio.run(
            run(
                [step("private argument"), DONE],
                handler=lambda _: "private result",
                limits=[dict(name="record", max_result_bytes=5)],
            )
        )
    assert len(a.ledger.history()) == 1
    assert a.ledger.tools()[0]["status"] == "uncertain"
    assert "private" not in json.dumps([a.ledger.tools(), a.ledger.history()])


@pytest.mark.parametrize("why", ["cancel", "timeout", "lost"])
def test_interrupted_custom_handler_is_uncertain_and_not_repeated(context, why):
    a, seen, run = context

    async def handler(args):
        seen.append(args.text)
        if why == "cancel":
            raise asyncio.CancelledError()
        if why == "timeout":
            await asyncio.Event().wait()
        raise RuntimeError("private diagnostic")

    with pytest.raises(asyncio.CancelledError if why == "cancel" else Refused):
        asyncio.run(run([step("private value")], handler=handler, timeout=0.01))
    assert [t["status"] for t in a.ledger.tools()] == ["uncertain"]
    assert len(a.ledger.history()) == 1
    with pytest.raises(Refused):
        asyncio.run(run([step("again")], handler=handler))
    assert seen == ["private value"]
    assert "private" not in json.dumps(a.ledger.tools())


def test_cancel_last_tool_aborts_entire_batch(context):
    a, seen, run = context
    with pytest.raises(Refused):
        asyncio.run(run([step("one", "two")], allow=lambda _, data: data["text"] == "one"))
    assert not seen and not a.ledger.tools()


def test_non_schema_tool_fails_in_preflight(context):
    a, seen, run = context
    with pytest.raises(Refused):
        asyncio.run(run([DONE], override=Tool("Broken", None, None)))
    assert not a.ledger.history()


def test_policy_preview_cli_needs_no_account(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    policy = dict(
        choice="auto",
        allow=["sum_integers", "count_words"],
        deny=["count_words"],
        limits=[dict(name="sum_integers", max_calls=1)],
    )
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    cmd = ["tools", "local-qwen", "--policy", str(path)]
    assert access_cli.main(cmd) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["enabled"] == ["sum_integers"]
    assert result["policy"]["limits"][0]["max_calls"] == 1
    assert not (tmp_path / "personal").exists()
    path.write_text(json.dumps(policy | {"allow": ["unavailable"]}))
    assert access_cli.main(cmd) == 1


def test_exact_argument_and_result_bounds_admit_the_call(context):
    a, seen, run = context
    # Canonical JSON {"text":"ok"} has 13 bytes. The handler returns null (four bytes).
    result = asyncio.run(
        run(
            [step("ok"), DONE],
            limits=[dict(name="record", max_calls=1, max_argument_bytes=13, max_result_bytes=4)],
        )
    )
    assert result == "done" and seen == ["ok"]
    assert len(a.ledger.history()) == 2 and a.ledger.tools()[0]["status"] == "ok"
    assert a.ledger.unresolved() == []


def test_parallel_failure_preserves_individual_outcomes_without_followup(context):
    a, seen, run = context

    async def handler(args):
        if args.text == "succeeds":
            return 42
        raise RuntimeError("unconfirmed")

    with pytest.raises(Refused):
        asyncio.run(run([step("succeeds", "fails"), DONE], parallel=True, handler=handler))
    assert {r["operation"]: r["status"] for r in a.ledger.tools()} == {
        "session.t0": "ok",
        "session.t1": "uncertain",
    }
    assert len(a.ledger.history()) == 1
    assert [row["operation"] for row in a.ledger.unresolved()] == ["session.t1"]


@pytest.mark.parametrize("stage", ["review", "execution"])
def test_delegate_only_times_execution(tmp_path, monkeypatch, stage):
    a = Access(tmp_path)
    a.ledger.open("trial")
    calls = []

    async def run(self, route, plan, mark):
        mark()
        calls.append(plan)
        if len(calls) == 2 and stage == "execution":
            await asyncio.sleep(5)
        code, data = await simulation(
            a.registry,
            ['{"calls":[{"name":"delegate","arguments":{"text":"subtask"}}]}', "result", DONE][
                len(calls) - 1
            ],
        )(plan)
        return httpx2.Response(code, json=data)

    monkeypatch.setattr(Connector, "_send", run)
    original = a.prepare

    async def delayed_review(request, **kw):
        if kw["operation"].endswith(".child") and stage == "review":
            await asyncio.sleep(0.15)
        return await original(request, **kw)

    monkeypatch.setattr(a, "prepare", delayed_review)
    turn = workflow(
        a,
        Preset(version=1, route="local-qwen"),
        "synthetic",
        budget="trial",
        operation="w",
        confirm_request=lambda _: True,
        confirm_tool=lambda *_: True,
        permissions=ToolPermissions(
            choice="auto", allow=["delegate"], delegate="local-qwen", timeout=0.1
        ),
    )
    if stage == "execution":
        with pytest.raises(Refused, match="Tool timeout"):
            asyncio.run(turn)
        assert {r["operation"]: r["status"] for r in a.ledger.unresolved()} == {
            "w.t0": "uncertain",
            "w.t0.child": "uncertain",
        }
        assert len(calls) == 2
        assert coverage(a)["incomplete"] == 1
    else:
        assert asyncio.run(turn) == "done"
        assert not a.ledger.unresolved()


@pytest.mark.parametrize("value", [None, 1, "yes"])
def test_only_literal_true_can_authorize_a_tool(context, value):
    a, seen, run = context
    with pytest.raises(Refused, match="cancelled"):
        asyncio.run(run([step("test"), DONE], allow=lambda *_: value))
    assert not seen and not a.ledger.tools()


@pytest.mark.parametrize("parallel", [False, True])
def test_cancelled_tool_still_propagates_when_write_fails(context, monkeypatch, parallel):
    a, seen, run = context

    async def handler(args):
        seen.append(args.text)
        raise asyncio.CancelledError()

    def unavailable(*args):
        raise OSError("offline")

    monkeypatch.setattr(a.ledger, "end_tool", unavailable)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run([step("first")], handler=handler, parallel=parallel))
    assert seen == ["first"]
    (row,) = a.ledger.unresolved()
    assert row["kind"] == "tool" and row["status"] == "pending"
