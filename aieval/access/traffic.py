"""A-1 v1. Private HTTP application bodies, separated from redacted receipts."""

import json
import os
import re
import stat
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256

from ..diagnostics import operation
from .errors import Refused
from .guard import CREDENTIAL_TEXT

POLICY = "http-audit-v1"
CLIENT_POLICY = "client-audit-v1"
MAX_RESPONSE = 4_194_304
# A strict allowlist. Keep provider identifiers private even in ledger exports.
_DIAGNOSTICS = {
    **{
        name: r"[A-Za-z0-9_.:/+-]{1,160}"
        for name in (
            "x-groq-region",
            "x-groq-request-id",
            "x-cloud-trace-context",
            "x-goog-api-client",
            "x-correlation-id",
            "x-trace-id",
            "x-ms-request-id",
            "cf-ray",
            "openai-version",
            "x-api-version",
            "anthropic-version",
            "x-openrouter-generation-id",
            "x-mistral-request-id",
            "x-goog-trace-id",
            "x-goog-generation-id",
            "x-amzn-requestid",
            "x-server-id",
            "x-request-type",
            "x-goog-model-version",
            "x-model-id",
            "x-served-by",
            "x-cache",
            "cf-cache-status",
        )
    },
    **{
        name: r"[0-9.]{1,32}"
        for name in (
            "openai-processing-ms",
            "x-envoy-upstream-service-time",
            "x-response-time-ms",
            "x-processing-ms",
            "retry-after-ms",
            "x-ratelimit-retry-after-ms",
            "x-groq-processing-ms",
            "x-queue-time-ms",
            "x-token-usage",
            "x-inference-time",
            "x-prompt-tokens",
            "x-completion-tokens",
        )
    },
    **{
        f"anthropic-ratelimit-{unit}-{field}": r"[0-9.TZ:+-]{1,48}"
        for unit in (
            "requests",
            "tokens",
            "input-tokens",
            "output-tokens",
            "priority-input-tokens",
            "priority-output-tokens",
        )
        for field in ("limit", "remaining", "reset")
    },
    "date": r"[A-Za-z0-9,: ]{1,64}",
    "content-type": r"[a-zA-Z0-9.+/;= _-]{1,96}",
    "content-encoding": r"[a-zA-Z0-9,-]{1,32}",
    "retry-after": r"[A-Za-z0-9,.: ]{1,64}",
    **{
        k: r"[A-Za-z0-9._:/-]{1,160}"
        for k in (
            "x-request-id",
            "request-id",
            "x-groq-id",
            "openai-request-id",
            "x-goog-request-id",
        )
    },
    **{
        f"{prefix}-{field}-{unit}": r"[0-9.dhms]{1,48}"
        for prefix in ("x-ratelimit", "ratelimit")
        for field in ("limit", "remaining", "reset")
        for unit in (
            "requests",
            "tokens",
            "input-tokens",
            "output-tokens",
            "req-minute",
            "req-day",
            "tokens-minute",
            "tokens-month",
            "requests-minute",
            "requests-day",
        )
    },
}


def request_headers(protocol):
    """Shared by the HTTP transport and its non-authenticated record."""
    headers = {"content-type": "application/json", "accept-encoding": "identity"}
    if protocol == "messages":
        headers["anthropic-version"] = "2023-06-01"
    return headers


def diagnostics(headers, key):
    return {
        name: value
        for name, pattern in _DIAGNOSTICS.items()
        if (value := headers.get(name))
        and re.fullmatch(pattern, value)
        and not (key and key in value)
        and not CREDENTIAL_TEXT.search(value)
    }


def check_body(body, key=None):
    """Check the bounded body before it crosses the authenticated transport boundary."""
    text = body.decode("utf-8", errors="replace")
    # Guard ordinary JSON escapes even when the enclosing document is malformed.
    decoded = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text).replace(r"\/", "/")
    if (
        (key and (key in text or key in decoded))
        or CREDENTIAL_TEXT.search(text)
        or CREDENTIAL_TEXT.search(decoded)
    ):
        raise Refused("Unsafe provider content")


def _private(path, *, directory):
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        not expected(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
        or (not directory and info.st_nlink != 1)
    ):
        raise Refused("Use owner-only local storage for managed access")


def _sync(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save(folder, part, metadata, body):
    # One JSON line then the original bytes. No JSON round trip of either body.
    header = (
        json.dumps(dict(metadata, at=datetime.now(UTC).isoformat()), sort_keys=True).encode()
        + b"\n"
    )
    path = folder / (part + ".bin")
    _private(folder, directory=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as dest:
        dest.write(header)
        dest.write(body)
        dest.flush()
        os.fsync(dest.fileno())
    _sync(folder)
    return sha256(header + body).hexdigest()


class Capture:
    """Per-invocation state, also used for a redacted pending or interrupted receipt."""

    policy = POLICY
    directory = "http-v1"

    def __init__(self, folder, approval):
        if not re.fullmatch("[0-9a-f]{64}", approval):
            raise Refused("Invalid capture identity")
        self.root = folder / self.directory / approval
        self.details = {"policy": self.policy, "state": "not_dispatched"}

    def request(self, method, endpoint, headers, body, *, quote=None, extra=None):
        parent = self.root.parent
        parent.mkdir(mode=0o700, exist_ok=True)
        _private(parent, directory=True)
        _sync(parent.parent)
        self.root.mkdir(mode=0o700)
        _sync(parent)
        meta = dict(approval=self.root.name, method=method, endpoint=endpoint, headers=headers)
        if quote is not None:
            meta["quote"] = quote.summary()
            meta.update(extra or {})
            meta["binding"] = dict(
                budget=quote.budget,
                operation=quote.operation,
                route=quote.route,
                reserved=quote.micro_usd,
                paid_body_limit=quote.paid_body_limit,
                configuration_sha256=quote.inspection.configuration_sha256,
                **quote.inspection.provenance(),
            )
        self.details.update(
            request_sha256=_save(self.root, "request", meta, body), state="request_only"
        )

    def response(self, status, headers, body, transport=None):
        if self.details["state"] != "request_only":
            raise Refused("Missing HTTP request capture")
        meta = dict(
            approval=self.root.name, status=status, headers=headers, transport=transport or {}
        )
        if body is None:
            self.details["partial_sha256"] = _save(self.root, "partial", meta, b"")
            return
        self.details.update(
            response_sha256=_save(self.root, "response", meta, body), state="complete"
        )

    def record_catalog(self, page):
        """Discovery has no spending allowance or inference receipt."""
        return _save(self.root, "record", dict(self.details, page=page), b"")


class ClientCapture(Capture):
    policy = CLIENT_POLICY
    directory = "client-v1"

    def launch(self, quote, headroom):
        plan = quote.inspection
        args = list(plan.cli_arguments)
        stdin = plan.cli_stdin.encode()
        check_body(stdin)
        for arg in args:
            check_body(arg.encode())
        extra = dict(
            argv=args,
            headroom=headroom,
            binary_sha256=plan.binary_sha256,
            plan_sha256=plan.fingerprint,
            sandbox=plan.policy,
        )
        self.request("EXEC", None, {}, stdin, quote=quote, extra=extra)

    def response(self, code, events, stderr, meter):
        if self.details["state"] != "request_only":
            raise Refused("Missing client launch capture")
        stdout = events.encode("utf-8", "surrogateescape")
        err = stderr.encode("utf-8", "surrogateescape")
        for blob in (stdout, err):
            check_body(blob)
            if re.search(
                rb"(?i)(?:authorization|set-cookie|cookie|x-api-key|access_token|refresh_token|api_key)[\"']?\s*[:=]|bearer\s+\S+",
                blob,
            ):
                raise Refused("Unsafe client output")
        header = dict(
            approval=self.root.name,
            exit_code=code,
            stdout_bytes=len(stdout),
            stderr_bytes=len(err),
            network=meter,
        )
        self.details.update(
            response_sha256=_save(self.root, "response", header, stdout + err),
            state="complete",
            exit_code=code,
        )


def _read(root, part, digest):
    path = root / (part + ".bin")
    _private(path, directory=False)
    with path.open("rb") as source:
        data = source.read(2 * MAX_RESPONSE + 262144)
        if source.read(1):
            raise ValueError
    if sha256(data).hexdigest() != digest:
        raise ValueError
    header, body = data.split(b"\n", 1)
    meta = json.loads(header)
    if meta["approval"] != root.name:
        raise ValueError
    return meta, body


def _load(folder, row):
    receipt = row["receipt"]
    client = bool(row["turns"])
    cls = ClientCapture if client else Capture
    evidence = receipt["client_audit" if client else "http_audit"]
    if (
        evidence["policy"] != cls.policy
        or evidence["state"] != "complete"
        or row["status"] == "pending"
    ):
        raise ValueError
    root = cls(folder, row["fingerprint"]).root
    _private(root.parent, directory=True)
    _private(root, directory=True)
    req, q = _read(root, "request", evidence["request_sha256"])
    res, r = _read(root, "response", evidence["response_sha256"])
    binding = req["binding"]
    if (
        receipt["dispatch"] != "attempted"
        or any(binding[k] != row[k] for k in ("budget", "operation", "route", "reserved"))
        or any(
            binding[k] != receipt[k]
            for k in (
                "paid_body_limit",
                "configuration_sha256",
                "connector_sha256",
                "routing_sha256",
                "pricing_sha256",
                "libraries",
            )
        )
    ):
        raise ValueError
    if client:
        length = res["stdout_bytes"]
        if (
            req["method"] != "EXEC"
            or req["plan_sha256"] != receipt["plan_sha256"]
            or req["binary_sha256"] != receipt["binary_sha256"]
            or row["route"] != receipt["route_id"]
            or res["exit_code"] != evidence["exit_code"]
            or not 0 <= length <= len(r)
            or len(r) - length != res["stderr_bytes"]
            or not receipt["launch_attempted"]
        ):
            raise ValueError
        res["stderr"] = r[length:].decode("utf-8", "surrogateescape")
        r = r[:length]
    elif (
        req["method"] != "POST"
        or req["endpoint"] != receipt["endpoint"]
        or res["status"] != receipt["status_code"]
        or sha256(q).hexdigest() != receipt["request_sha256"]
        or len(q) != receipt["request_bytes"]
        or sha256(r).hexdigest() != receipt["response_sha256"]
        or receipt["identity"]["selected_alias"] != row["route"]
    ):
        raise ValueError
    return req, q, res, r


def read_call(folder, row):
    """Private only. Return verified native request metadata, input, response metadata and output."""
    try:
        return _load(folder, row)
    except OSError, ValueError, KeyError, TypeError, RecursionError, AttributeError:
        raise Refused("Incomplete or invalid native exchange") from None


def verify_call(folder, row):
    receipt = row.get("receipt") or {}
    if not isinstance(receipt, dict):
        return "invalid"
    client = bool(row["turns"])
    evidence = receipt.get("client_audit" if client else "http_audit")
    if row["status"] == "pending":
        return "incomplete"
    if evidence is None:
        return "opaque" if client else "legacy"
    if not isinstance(evidence, dict) or evidence.get("policy") != (
        CLIENT_POLICY if client else POLICY
    ):
        return "invalid"
    if evidence.get("state") != "complete":
        return "incomplete"
    try:
        read_call(folder, row)
    except Refused:
        return "invalid"
    return "client" if client else "http"


def verify(folder, row):
    """A complete observable client turn never certifies its internal HTTP exchanges."""
    if row["turns"]:
        return "opaque"
    result = verify_call(folder, row)
    return "verified" if result == "http" else result


@operation(
    "offline audit",
    "incomplete",
    "invalid",
    "legacy",
    "opaque",
    summary=lambda r: dict(
        total=sum(r.values()), verified=sum(r.get(k, 0) for k in ("http", "client", "verified"))
    ),
)
def coverage(access, budget=None, *, native=False):
    check = verify_call if native else verify
    counts = Counter(check(access.folder, row) for row in access.ledger.history(budget))
    keys = ("http", "client") if native else ("verified",)
    return {k: counts[k] for k in (*keys, "incomplete", "invalid", "legacy", "opaque")}
