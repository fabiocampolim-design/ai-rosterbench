"""Public API for AI RosterBench model and agent access."""

from functools import wraps

from .. import diagnostics
from .agents import AgentAudit, AgentPlan, AgentRequest, AgentResult
from .broker import Arguments, Tool, ToolLimit, ToolPermissions
from .broker import workflow as _workflow
from .configuration import Preset, compare, load_preset, parameters
from .connector import Connector
from .contracts import AuditRecord, Controls, InferenceRequest, Inspection, Result, Turn
from .credentials import CredentialManager
from .engine import Inference
from .errors import Refused, Unavailable
from .local import local_server
from .probe import stop_probe
from .quota import ClaudeUsage
from .registry import (
    AccessKind,
    Account,
    Deployment,
    Developer,
    Effort,
    Lane,
    Model,
    OutputMode,
    Provider,
    Registry,
    Route,
    load_registry,
)
from .runtime import AgentRuntime
from .session import Access, Quote
from .transcripts import inspect_transcript


# The underlying broker is a pinned input to an archived study.
@wraps(_workflow)
async def workflow(*args, **kwargs):
    with diagnostics.progress("managed workflow"):
        policy = kwargs.get("permissions")
        if isinstance(policy, ToolPermissions):
            diagnostics.status(
                "workflow limits",
                tools=len(policy.enabled),
                max_calls=policy.max_calls,
                max_steps=policy.max_steps,
                timeout_s=policy.timeout,
            )
        return await _workflow(*args, **kwargs)


__all__ = [
    "ClaudeUsage",
    "Access",
    "Arguments",
    "Tool",
    "ToolLimit",
    "ToolPermissions",
    "workflow",
    "Preset",
    "parameters",
    "stop_probe",
    "inspect_transcript",
    "compare",
    "load_preset",
    "Quote",
    "local_server",
    "AccessKind",
    "Account",
    "AgentAudit",
    "AgentPlan",
    "AgentRequest",
    "AgentResult",
    "AgentRuntime",
    "AuditRecord",
    "Connector",
    "Controls",
    "CredentialManager",
    "Deployment",
    "Developer",
    "Effort",
    "Inference",
    "InferenceRequest",
    "Inspection",
    "Lane",
    "Model",
    "OutputMode",
    "Provider",
    "Refused",
    "Registry",
    "Result",
    "Route",
    "Turn",
    "Unavailable",
    "load_registry",
]
