"""One inference path for an offline preview, a fixture or a separately authorized request."""

import asyncio
from datetime import UTC, datetime
from threading import Lock
from time import monotonic

import httpx2 as httpx

from ..diagnostics import operation
from .adapters import invoke
from .contracts import InferenceRequest, Inspection, Result, Timing
from .credentials import CredentialManager
from .errors import Refused
from .inspection import inspection, validate
from .policy import check_live
from .receipts import receipt
from .registry import Registry
from .traffic import MAX_RESPONSE, check_body, diagnostics, request_headers


def preview_counts(plan):
    return dict(
        max_tokens=plan.max_tokens, timeout_s=plan.timeout, request_bytes=plan.request_bytes
    )


def result_counts(result):
    # Distinguish a client launch from a visible model request. Never serialize
    # a result or use provider-supplied strings, even for errors and warnings.
    if isinstance(result, Result):
        source, usage = result.activity, result.usage
        counts = dict(
            max_tokens=result.request.max_tokens,
            timeout_s=result.request.timeout,
            attempts=source.attempts,
            warnings=len(result.warnings),
            http_status=result.response.status_code,
            estimated_usd=result.cost.estimated_usd,
            reported_usd=result.cost.reported_usd,
        )
    else:
        source, usage = result.record, result.record.usage
        counts = dict(launch_attempted=source.launch_attempted)
    simulated = source.origin == "simulated"
    return dict(
        ok=result.ok,
        simulated=simulated,
        live=not simulated,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        actual_usd=0 if simulated else None,
        **counts,
    )


class Inference:
    """An immutable registry plus a small amount of per-client operational state.

    The default constructor permits preview only. A fixture receives an Inspection
    and returns a (status code, JSON object) pair. It never receives client headers.
    A separately authorized live client must pin the exact preview fingerprint.
    """

    def __init__(
        self,
        registry: Registry,
        *,
        simulator=None,
        live_fingerprint=None,
        credentials=None,
        on_dispatch=None,
        on_response=None,
    ):
        if simulator is not None and live_fingerprint is not None:
            raise Refused("Choose simulation or live execution")
        self.registry = registry
        self._simulate = simulator
        self._on_dispatch = on_dispatch
        self._on_response = on_response
        if live_fingerprint is not None and type(live_fingerprint) is not str:
            raise Refused("Expected a preview fingerprint")
        self._lock = Lock()
        self._permission = live_fingerprint
        self._requires_reference = credentials is None
        self._credentials = credentials if credentials is not None else CredentialManager()

    def _consume(self, plan):
        with self._lock:
            if self._permission != plan.fingerprint:
                raise Refused("Live execution disabled or request not approved")
            self._permission = None

    @operation("offline preview", summary=preview_counts, batch=True)
    async def preview(self, request: InferenceRequest) -> Inspection:
        """Build the actual SDK request into a mock transport. No account lookup."""
        route = validate(self.registry, request)
        if route.lane.program:
            return inspection(self.registry, route, request)
        return await self._exchange(request, route, None)

    @operation("model request", summary=result_counts, batch=True)
    async def run(self, request: InferenceRequest) -> Result:
        # Always prepare offline first. An unsupported setting or an edited
        # approval fails before any credential access, provider call or billing.
        plan = await self.preview(request)
        route = self.registry.resolve(request.route_id)
        if route.lane.program:
            raise Refused("Use an explicit AgentRequest with Connector for a subscription client")
        if self._simulate is None:
            check_live(route)
            self._consume(plan)
            if (
                self._requires_reference
                and route.protocol != "loopback"
                and not route.account.credential
            ):
                raise Refused("No desktop reference selected for this account")
        return await self._exchange(request, route, plan)

    async def _send(self, route, plan, mark_attempt):
        # This is the only real POST. Reconstruct minimal headers from scratch.
        # Never forward SDK defaults, simulated credentials, cookies or redirects.
        headers = request_headers(route.protocol)
        key = None
        if route.protocol != "loopback":
            reference = await asyncio.to_thread(self._credentials.read, route.account)
            key = reference.get_secret_value()
            if route.protocol == "messages":
                headers["x-api-key"] = key
            elif route.protocol == "google":
                headers["x-goog-api-key"] = key
            else:
                headers["Authorization"] = "Bearer " + key
        check_body(plan.raw_body, key)
        transport = httpx.AsyncHTTPTransport(retries=0, trust_env=False)
        async with httpx.AsyncClient(
            transport=transport, trust_env=False, follow_redirects=False, timeout=plan.timeout
        ) as client:
            # Send the checked bytes verbatim. The API key stays in this scope.
            mark_attempt()
            sent = monotonic()
            async with client.stream(
                "POST", plan.endpoint, content=plan.raw_body, headers=headers
            ) as reply:
                observed = monotonic()
                safe = diagnostics(reply.headers, key)
                sent_headers = {
                    k: v
                    for k, v in reply.request.headers.items()
                    if k
                    in (
                        "content-type",
                        "accept",
                        "content-length",
                        "user-agent",
                        "accept-encoding",
                        "connection",
                        "host",
                        "anthropic-version",
                    )
                    and not (key and key in v)
                }
                transport_info = dict(
                    http_version=reply.http_version
                    if reply.http_version in ("HTTP/1.0", "HTTP/1.1", "HTTP/2", "HTTP/3")
                    else None,
                    headers_ms=(observed - sent) * 1000,
                    request_headers=sent_headers,
                    excluded_response_headers=len(reply.headers) - len(safe),
                )
                body = bytearray()
                try:
                    async for block in reply.aiter_bytes():
                        if len(body) + len(block) > MAX_RESPONSE:
                            raise Refused("Response size limit exceeded")
                        body.extend(block)
                    transport_info["body_ms"] = (monotonic() - sent) * 1000
                    check_body(body, key)
                except Exception, asyncio.CancelledError:
                    if self._on_response:
                        self._on_response(reply.status_code, safe, None, transport_info)
                    raise
            # Only filtered diagnostics can cross the authenticated boundary.
            return httpx.Response(
                reply.status_code,
                content=bytes(body),
                headers={"content-type": "application/json"},
                extensions={
                    "aieval_diagnostics": safe,
                    "aieval_transport": transport_info,
                },
            )

    async def _exchange(self, q, route, expected):
        # Per-invocation state lives in this closure, never on a shared route.
        captured = reply = output = error = None
        attempts = 0
        started, tick = datetime.now(UTC), monotonic()

        async def intercept(request):
            nonlocal captured, reply, attempts, error
            if captured is not None:
                raise Refused("A second request was attempted")
            captured = inspection(self.registry, route, q, request)
            if expected is None:
                # A local rejection lets the SDK stop without fabricating an answer.
                return httpx.Response(400, json={"error": {"message": "preview only"}})
            if captured != expected:
                raise Refused("The final request differs from its offline inspection")
            if self._simulate is not None:
                attempts = 1
                code, data = await self._simulate(captured)
                reply = httpx.Response(code, json=data)
            else:
                # Count only requests entering the HTTP transport, even when
                # authentication or preflight fails before an actual POST.
                def mark_attempt():
                    nonlocal attempts
                    check_live(route)
                    if self._on_dispatch:
                        self._on_dispatch()
                    attempts = 1

                try:
                    reply = await self._send(route, captured, mark_attempt)
                    if self._on_response:
                        self._on_response(
                            reply.status_code,
                            reply.extensions.get("aieval_diagnostics", {}),
                            reply.content,
                            reply.extensions.get("aieval_transport", {}),
                        )
                except Exception:
                    if not attempts and route.protocol != "loopback":
                        error = "credential_or_setup_failure"
                    raise
            return reply

        # Both SDKs and the direct adapter see only the instrumented transport.
        # The overall timeout includes SDK construction and any credential lookup.
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(intercept), trust_env=False, follow_redirects=False
        ) as client:
            try:
                async with asyncio.timeout(q.timeout):
                    output = await invoke(route, q, client)
            except Exception as exc:  # noqa: BLE001 - redact SDK errors at this boundary
                # Provider exceptions can contain headers or full prompts. Return
                # only stable categories, never raw exception strings or tracebacks.
                if captured is None:
                    raise Refused("Request construction or inspection failed") from None
                if expected is not None and error is None:
                    error = (
                        "timeout"
                        if isinstance(exc, (TimeoutError, httpx.TimeoutException))
                        else ("invalid_output" if reply is not None else "transport_failure")
                    )
        if expected is None:
            if captured is None:
                raise Refused("SDK did not produce an inspectable request")
            return captured
        timing = Timing(started=started, ended=datetime.now(UTC), seconds=monotonic() - tick)
        return receipt(
            route,
            captured,
            reply,
            output,
            error,
            timing,
            "simulated" if self._simulate is not None else "live",
            attempts,
        )
