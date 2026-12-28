"""Subscription checks through the CLI. No direct session or credential inspection."""

import asyncio
import json
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..diagnostics import operation
from ..evidence import decode
from .errors import Refused
from .runtime import AgentRuntime, _sandbox


def status_commands(name):
    """Exact login and quota arguments consumed by the managed subscription paths."""
    if name == "claude":
        return (
            ("auth", "status", "--json"),
            (
                "--safe-mode",
                "--restricted",
                "--strict-mcp-config",
                "--tools",
                "",
                "--no-session-persistence",
                "--print",
                "/usage",
            ),
        )
    if name == "codex":
        return (
            ("login", "status"),
            ("app-server", "--forced-login-method", "chatgpt", "--log-dir", "/tmp"),
        )
    raise Refused("No managed subscription for this client")


def runtime(name):
    return AgentRuntime(program=shutil.which(name), profile=Path.home() / ("." + name))


async def codex_status(rt):
    args = status_commands("codex")[1]
    proc = await asyncio.create_subprocess_exec(
        *_sandbox(rt, "codex", args),
        env={},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=1024 * 1024,
    )

    async def rpc(i, method, params):
        proc.stdin.write((json.dumps(dict(id=i, method=method, params=params)) + "\n").encode())
        await proc.stdin.drain()
        while line := await proc.stdout.readline():
            reply = decode(line)
            if not isinstance(reply, dict):
                raise Refused("Invalid status reply")
            if type(reply.get("id")) is int and reply["id"] == i:
                if "result" not in reply or "error" in reply:
                    raise RuntimeError("Unsupported status request")
                return reply["result"]
        raise RuntimeError("No status reply")

    try:
        async with asyncio.timeout(45):
            await rpc(
                0, "initialize", dict(clientInfo=dict(name="aieval", title="aieval", version="1.0"))
            )
            proc.stdin.write(b'{"method":"initialized"}\n')
            limits = await rpc(1, "account/rateLimits/read", None)
            models = await rpc(2, "model/list", {"limit": 100})
            return limits, models["data"]
    finally:
        if proc.returncode is None:
            proc.terminate()
        await proc.communicate()


def windows(limits):
    """Conservative headroom gate for the CLI's applicable plan windows."""
    x = limits.get("rateLimits") if isinstance(limits, dict) else None
    if not isinstance(x, dict) or x.get("rateLimitReachedType") or not x.get("primary"):
        raise Refused("Quota unknown or exhausted")
    result = []
    for name in ("primary", "secondary"):
        w = x.get(name)
        if w is None:
            continue
        pct = w.get("usedPercent") if isinstance(w, dict) else None
        if type(pct) not in (int, float) or not 0 <= pct < 75:
            raise Refused("Inadequate verified headroom")
        result.append(pct)
    return result


@dataclass(frozen=True)
class ClaudeUsage:
    """One user-read Usage page, tied to the exact approved turn."""

    approval: str
    checked: datetime
    used_percent: tuple[float, ...]
    credits: str

    def valid_for(self, approval):
        return (
            isinstance(approval, str)
            and bool(approval)
            and self.approval == approval
            and isinstance(self.checked, datetime)
            and self.checked.tzinfo is not None
            and 0 <= (datetime.now(UTC) - self.checked).total_seconds() <= 300
            and self.credits in ("disabled", "zero-no-reload")
            and isinstance(self.used_percent, tuple)
            and bool(self.used_percent)
            and all(type(p) in (int, float) and 0 <= p < 75 for p in self.used_percent)
        )


def _validate_ids(models):
    if (
        not isinstance(models, list)
        or not models
        or not all(
            isinstance(m, str) and re.fullmatch(r"[A-Za-z0-9_.:/+-]{1,128}", m) for m in models
        )
        or len(set(models)) != len(models)
    ):
        raise Refused("Invalid client model inventory")


@operation("live quota check", "eligible")
async def check_plan(rt, name, model=None, *, usage=None, approval=None):
    from .agents import _login
    from .runtime import execute

    if name not in ("claude", "codex"):
        raise Refused("No managed subscription for this client")
    async with asyncio.timeout(60):
        if not await _login(rt, name):
            raise Refused("Subscription login not verified")
        if name == "codex":
            limits, models = await codex_status(rt)
            used = windows(limits)
            if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
                raise Refused("Invalid client model inventory")
            ids = [m.get("model") for m in models]
            _validate_ids(ids)
            if model and model not in ids:
                raise Refused("Model absent from the signed-in client")
            observed = {}
            for period in ("primary", "secondary"):
                window = limits["rateLimits"].get(period)
                if window:
                    observed[period] = {"usedPercent": window["usedPercent"]}
                    for field in ("windowDurationMins", "resetsAt"):
                        value = window.get(field)
                        if type(value) is int and 0 <= value <= 2**63 - 1:
                            observed[period][field] = value
            return {
                "usage_percent": used,
                "models": ids,
                "eligible": True,
                "windows": observed,
                "checked": datetime.now(UTC).isoformat(),
            }
        # /usage in print mode sometimes reports local activity shares.
        # No percentage in that output is sufficient to authorize a turn.
        code, out, _ = await execute(
            rt,
            "claude",
            list(status_commands(name)[1]),
        )
        subscribed = code == 0 and "currently using your subscription" in out.lower()
        if subscribed and approval and isinstance(usage, ClaudeUsage) and usage.valid_for(approval):
            return dict(
                subscription=True,
                eligible=True,
                usage_percent=usage.used_percent,
                source="operator",
                credit_guard=usage.credits,
                checked=usage.checked.isoformat(),
            )
        return {
            "subscription": subscribed,
            "eligible": False,
            "reason": "No machine-verifiable quota window",
        }


def save_offering(folder, models):
    """Cache only client selector names. Never reuse a quota check."""
    from tempfile import NamedTemporaryFile

    _validate_ids(models)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = dict(checked=datetime.now(UTC).isoformat(), models=models, status="listed")
    with NamedTemporaryFile("w", dir=folder, delete=False) as f:
        json.dump(data, f)
    Path(f.name).replace(folder / "codex-models.json")
