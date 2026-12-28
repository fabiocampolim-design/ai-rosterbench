"""Bounded agent turns, adapted from AIEval panel 4 and the original connector's CLI event readers."""

import asyncio
from datetime import UTC, datetime
from hashlib import sha256
from time import monotonic
from typing import Literal

from pydantic import Field, StrictBool

from ..evidence import decode
from .contracts import Controls, InferenceRequest, Inspection, Provenance, Timing, Usage
from .errors import Refused, Unavailable
from .guard import check_text
from .packet_meter import CURRENT, Samples
from .quota import status_commands
from .registry import Effort, Frozen
from .runtime import AgentRuntime, execute


class AgentRequest(Frozen):
    """One text turn in a fresh CLI process. Internal provider calls remain opaque."""

    route_id: str
    strict_text_only: StrictBool = False
    input: str = Field(min_length=1, repr=False)
    instructions: str = Field(default="", repr=False)
    verbosity: Literal["low", "medium", "high"] | None = None
    reasoning_summary: Literal["auto", "detailed", "concise", "none"] | None = None
    effort: Effort | None = None
    timeout: float = Field(default=120.0, gt=0, le=3600)
    configuration_sha256: str | None = None

    def for_inspection(self):
        # This request type explicitly selects product-level guarantees. A
        # model request is never converted into a less restrictive agent turn.
        return InferenceRequest(
            **self.model_dump(),
            max_tokens=None,
            controls=Controls(
                no_tools=False,
                no_subagents=False,
                no_retries=False,
                no_fallback=False,
                one_request=False,
                identity="observe",
            ),
        )


class AgentPlan(Inspection):
    runtime: AgentRuntime | None = Field(repr=False)
    binary_sha256: str | None
    preflight: tuple[tuple[str, ...], ...] = ()
    policy: Literal["isolated-subscription-v1"] = "isolated-subscription-v1"


class AgentAudit(Provenance):
    version: Literal[1] = 1
    origin: Literal["live", "simulated"]
    route_id: str
    account_id: str
    lane: str
    provider: str
    deployment: str
    requested_model: str
    reported_model: str | None
    requested_effort: Effort | None
    configuration_sha256: str
    plan_sha256: str
    binary_sha256: str | None
    output_sha256: str | None
    timing: Timing
    usage: Usage
    error: str | None
    # A login status probe isn't a prompt. An attempted launch does not prove
    # delivery, or establish a count of internal requests, retries or charges.
    launch_attempted: bool
    login_checked: bool
    event_kinds: tuple[str, ...] = ()


class AgentResult(Frozen):
    output: str | None = Field(repr=False)
    record: AgentAudit

    @property
    def ok(self):
        return self.record.error is None and self.output is not None

    @property
    def error(self):
        return self.record.error

    def require_output(self):
        if not self.ok:
            raise ValueError(self.error or "No usable output")
        return self.output

    def audit(self):
        return self.record


def _check(ok, category):
    if not ok:
        raise Refused(category)


# Codex 0.180 emits this exact warning before turn.started when our
# restrictions are in effect. It is a startup diagnostic, never a tool call.
HOST_DISABLED = (
    "Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; "
    "enable `features.code_mode_host` and install `codex-code-mode-host`."
)


def _host_notice(event):
    item = event.get("item")
    return (
        event.get("type") == "item.completed"
        and isinstance(item, dict)
        and set(item) == {"id", "type", "severity", "message"}
        and item["type"] == "error"
        and item["severity"] == "warning"
        and item["message"] == HOST_DISABLED
    )


def _render_notice(event):
    return (
        event.get("type") == "system"
        and event.get("subtype") == "ui_invalidate"
        and event.get("event") == "ui.render"
        and set(event) == {"type", "subtype", "event", "session_id", "uuid"}
    )


def _thinking_notice(event):
    """Claude progress estimates are neither actions nor measured usage."""
    return (
        event.get("type") == "system"
        and event.get("subtype") == "thinking_tokens"
        and set(event)
        == {"type", "subtype", "estimated_tokens", "estimated_tokens_delta", "session_id", "uuid"}
        and all(isinstance(event[k], str) and event[k].strip() for k in ("session_id", "uuid"))
        and type(event["estimated_tokens"]) is int
        and type(event["estimated_tokens_delta"]) is int
        and 0 <= event["estimated_tokens_delta"] <= event["estimated_tokens"] < 2**63
    )


def _event_kinds(lines):
    """Only fixed labels may leave the parser, including when a turn is rejected."""
    known = {
        "thread.started",
        "turn.started",
        "turn.completed",
        "turn.failed",
        "assistant",
        "result",
        "system",
        "user",
        "rate_limit_event",
        "error",
        "agent_message",
        "plan",
        "reasoning",
        "command_execution",
        "tool_call",  # Activity only. Never copy tool names, arguments or an inferred effect.
        "file_change",
        "mcp_tool_call",
        "web_search",
        "collab_tool_call",
        "todo_list",
        "warning",
    }
    labels = []
    for line in lines.split("\n"):
        if not line.strip():
            continue
        try:
            event = decode(line)
            if isinstance(event, dict) and _host_notice(event):
                labels.append("code_mode_host_disabled")
                continue
            if isinstance(event, dict) and _render_notice(event):
                labels.append("ui_render")
                continue
            if isinstance(event, dict) and _thinking_notice(event):
                labels.append("thinking_tokens")
                continue
            kind = event["type"]
            if kind in ("item.started", "item.completed"):
                kind = event["item"]["type"]
            labels.append(kind if kind in known else "other")
        except ValueError, KeyError, TypeError, RecursionError:
            labels.append("malformed")
    return tuple(dict.fromkeys(labels))


def _parse(name, lines):
    """Reject unknown activity, ambiguous terminations and truncated event streams."""
    _check(name in ("codex", "claude"), "unknown_client")
    events = [decode(line) for line in lines.split("\n") if line.strip()]
    _check(events, "missing_events")
    if name == "codex":
        _check(
            [e["type"] for e in events if e["type"] in ("thread.started", "turn.started")]
            == ["thread.started", "turn.started"],
            "incomplete_turn",
        )
        _check(events[0]["type"] == "thread.started", "incomplete_turn")
        answers, completed = [], []
        started = False
        for index, e in enumerate(events):
            kind = e["type"]
            if kind in ("item.started", "item.completed"):
                if index == 1 and _host_notice(e):
                    continue
                _check(started, "unexpected_activity")
                item = e["item"]
                _check(
                    item["type"] in ("agent_message", "reasoning", "plan"), "unexpected_activity"
                )
                if kind == "item.completed" and item["type"] == "agent_message":
                    answers.append(item["text"])
            elif kind == "turn.completed":
                completed.append(e)
            else:
                _check(kind in ("thread.started", "turn.started"), "unexpected_event")
                started = kind == "turn.started"
        _check(len(completed) == 1 and events[-1] is completed[0] and answers, "incomplete_turn")
        u = completed[0].get("usage", {})
        return (
            answers[-1],
            None,
            Usage(
                input_tokens=u.get("input_tokens"),
                cached_tokens=u.get("cached_input_tokens"),
                output_tokens=u.get("output_tokens"),
                reasoning_tokens=u.get("reasoning_output_tokens"),
            ),
        )

    results, models, initial = [], set(), []
    visible = False
    for e in events:
        kind = e["type"]
        _check(not e.get("parent_tool_use_id"), "unexpected_activity")
        if _render_notice(e) or (initial and _thinking_notice(e)):
            continue
        if kind == "system" and e.get("subtype") == "init":
            _check(e.get("fast_mode_state", "off") == "off", "unexpected_fast_mode")
            _check(e.get("tools") == [] and not e.get("mcp_servers"), "unexpected_activity")
            initial.append(e)
        elif kind == "assistant":
            _check(initial, "incomplete_turn")
            message = e["message"]
            models.add(message["model"])
            for part in message["content"]:
                _check(
                    part["type"] in ("text", "thinking", "redacted_thinking"), "unexpected_activity"
                )
                if (
                    part["type"] == "text"
                    and isinstance(part.get("text"), str)
                    and part["text"].strip()
                ):
                    visible = True
        elif kind == "rate_limit_event":
            limit = e["rate_limit_info"]
            ratio = limit.get("utilization", 0)
            _check(
                limit.get("status") == "allowed"
                and limit.get("isUsingOverage", False) is False
                and type(ratio) in (float, int)
                and 0 <= ratio <= 0.8,
                "quota_stop",
            )
        elif kind == "result":
            results.append(e)
        else:
            raise Refused("unexpected_event")
    _check(
        visible and len(initial) == len(results) == 1 and events[-1] is results[0],
        "incomplete_turn",
    )
    result = results[0]
    _check(
        result.get("is_error") is False
        and type(result["num_turns"]) is int
        and result["num_turns"] == 1
        and result.get("stop_reason") in ("end_turn", "stop_sequence"),
        "incomplete_turn",
    )
    models.update(result.get("modelUsage", {}).keys())
    _check(len(models) == 1, "ambiguous_model")
    u = result.get("usage", {})
    usage = Usage(
        input_tokens=u.get("input_tokens"),
        output_tokens=u.get("output_tokens"),
        cached_tokens=u.get("cache_read_input_tokens"),
        cache_write_tokens=u.get("cache_creation_input_tokens"),
    )
    return result["result"], models.pop(), usage


async def _login(runtime, name):
    if name == "claude":
        code, out, _ = await execute(runtime, name, list(status_commands(name)[0]))
        status = decode(out)
        return (
            code == 0 and status.get("loggedIn") is True and status.get("authMethod") == "claude.ai"
        )
    code, out, err = await execute(runtime, name, list(status_commands(name)[0]))
    return code == 0 and "Logged in using ChatGPT" in (out + "\n" + err).splitlines()


async def _run_agent(
    plan: AgentPlan, *, fixture: str | None = None, on_dispatch=None, on_response=None
):
    """After authorization, check the login class before one prompt. Keep login data out of the turn capture."""
    started, tick = datetime.now(UTC), monotonic()
    name, *args = plan.cli_arguments
    attempted = checked = False
    events = ""
    answer = observed = error = None
    usage = Usage()
    try:
        if fixture is None:
            async with asyncio.timeout(plan.timeout):
                _check(await _login(plan.runtime, name), "subscription_unverified")
                checked = True
                if on_dispatch:
                    on_dispatch()
                attempted = True
                samples = Samples() if on_response else None
                token = CURRENT.set(samples)
                try:
                    code, events, stderr = await execute(plan.runtime, name, args, plan.cli_stdin)
                finally:
                    CURRENT.reset(token)
                if on_response:
                    on_response(code, events, stderr, samples.report())
                    events.encode("utf-8")
                _check(code == 0, "client_error")
        else:
            events = fixture
        text, reported, usage = _parse(name, events)
        if name == "claude":
            _check(reported == plan.model, "identity_mismatch")
            observed = reported
        _check(isinstance(text, str) and text.strip(), "empty_answer")
        check_text(text, "client output")
        answer = text
    except Refused as exc:
        error = str(exc)
    except TimeoutError:
        error = "timeout"
    except OSError, Unavailable:
        error = "client_unavailable"
    except ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError:
        error = "malformed_client_output"
    record = AgentAudit(
        **plan.provenance(),
        origin="simulated" if fixture is not None else "live",
        route_id=plan.route_id,
        account_id=plan.account_id,
        lane=plan.lane,
        provider=plan.provider,
        deployment=plan.deployment,
        requested_model=plan.model,
        reported_model=observed,
        requested_effort=plan.effort,
        configuration_sha256=plan.configuration_sha256,
        plan_sha256=plan.fingerprint,
        binary_sha256=plan.binary_sha256,
        output_sha256=sha256(answer.encode()).hexdigest() if answer else None,
        timing=Timing(started=started, ended=datetime.now(UTC), seconds=monotonic() - tick),
        usage=usage,
        error=error,
        launch_attempted=attempted,
        login_checked=checked,
        event_kinds=_event_kinds(events),
    )
    return AgentResult(output=answer, record=record)
