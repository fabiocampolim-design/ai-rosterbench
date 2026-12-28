"""Offline evidence for route selection. Only dated shutdowns and redirects close a route."""

from datetime import UTC, date, datetime

from ..diagnostics import status
from .errors import Refused

# Index by provider and exact deployed model. Aliases and prior grades stay intact.
# Sources and review dates are recorded in the public catalog maintenance notes.
EVENTS = {
    ("google", "gemini-4-argon"): ("redirect", date(2026, 12, 15)),
    ("openai", "gpt-4.1-mini-2025-04-14"): ("shutdown", date(2027, 1, 14)),
    ("google", "gemini-3.1-flash-lite"): ("shutdown", date(2027, 5, 7)),
    ("mistral", "magistral-medium-latest"): ("deprecated", None),
}


def today():
    return datetime.now(UTC).date()


def lifecycle(route):
    """A missing notice means unassessed, never a claim of availability."""
    event = EVENTS.get((route.provider.id, route.remote_model_id))
    if event is None:
        return None
    kind, day = event
    return dict(
        event=kind, effective=day.isoformat() if day else None, blocked=bool(day and today() >= day)
    )


def check_live(route):
    """Recheck before dispatch even if the caller holds an older approval."""
    notice = lifecycle(route)
    if notice:
        # Only reviewed event names and dates from EVENTS enter progress output.
        status(
            f"warning model {notice['event']} {notice['effective'] or 'date unknown'}",
            blocked=notice["blocked"],
        )
        if notice["blocked"]:
            raise Refused("Model lifecycle prevents dispatch. Review the exact route.")


def tool_prevention(route):
    """Opaque clients can report a restricted configuration without proving enforcement."""
    if route.isolated:
        return "request_enforced"
    if route.lane.program:
        level = route.caps.no_tools()
        if level == "proven":
            return "client_declared"
        if level == "checked":
            return "detection_only"
    return "unverified"


def check_text_only(route, request):
    if not request.strict_text_only:
        return
    level = tool_prevention(route)
    # Fail before inspecting a native runtime, even if its tool list appears empty.
    if (
        level != "request_enforced"
        or request.output_mode != "text"
        or not request.controls.no_tools
        or not request.controls.no_subagents
    ):
        status(f"strict text-only preflight refused ({level})")
        raise Refused("Cannot establish strict text-only participation")
