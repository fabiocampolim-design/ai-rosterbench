"""Offline import of bounded text turns. Never launches a client or issues a receipt."""

from hashlib import sha256

from ..diagnostics import operation
from ..evidence import decode
from .agents import _parse
from .contracts import Usage
from .errors import Refused
from .guard import check_text

MAX_BYTES = 4 * 1024 * 1024


def _antigravity(data):
    """Conservative subset of the two Panel 4 envelopes. No native tool activity."""
    obj = decode(data)
    allowed = {"result", "response", "model", "is_error", "status", "usage", "stop_reason"}
    if (
        not isinstance(obj, dict)
        or obj.keys() - allowed
        or len(obj.keys() & {"result", "response"}) != 1
        or obj.get("is_error", False) is not False
        or obj.get("status", "success") not in ("success", "completed")
        or obj.get("stop_reason", "stop") not in ("end_turn", "stop", "STOP")
    ):
        raise Refused("Unsupported Antigravity result")
    usage = obj.get("usage", {})
    return (
        obj.get("response", obj.get("result")),
        obj.get("model"),
        Usage(input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens")),
    )


@operation("offline transcript check")
def inspect_transcript(client, data, *, expected_model=None):
    """Check a saved transcript. Matching model labels do not authenticate the source."""
    try:
        if not isinstance(data, str) or len(data.encode()) > MAX_BYTES:
            raise Refused("Missing or oversized input")
        if client == "agy":
            text, model, usage = _antigravity(data)
        else:
            text, model, usage = _parse(client, data)
        if not isinstance(text, str) or not text.strip():
            raise Refused("Empty result")
        check_text(text, "client output")
        identity = "unavailable"
        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise Refused("Invalid model")
            if expected_model is not None and model != expected_model:
                raise Refused("Model mismatch")
            identity = "matches" if expected_model is not None else "uncompared"
        return dict(
            origin="imported",
            client=client,
            identity=identity,
            usage=usage.model_dump(mode="json"),
            transcript_sha256=sha256(data.encode()).hexdigest(),
            output_sha256=sha256(text.encode()).hexdigest(),
        )
    except ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError:
        raise Refused("Transcript malformed, inconsistent or unsupported") from None
