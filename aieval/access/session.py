"""Managed AI RosterBench entry point. A quote is inspectable before one authorized operation."""

import asyncio
import json
import os
import re
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from hashlib import sha256
from math import ceil
from pathlib import Path

from ..diagnostics import operation
from ..diagnostics import status as report_status
from .agents import AgentRequest
from .connector import Connector
from .contracts import InferenceRequest, Inspection
from .engine import result_counts
from .errors import Refused
from .ledger import DISPATCHERS, Ledger, label
from .options import native_options, requested
from .policy import check_live, check_text_only
from .quota import check_plan, runtime
from .registry import Effort, PriceWindow, load_registry
from .traffic import CLIENT_POLICY, POLICY, Capture, ClientCapture, _private, request_headers

DEFAULT_BODY_LIMIT = 16 * 1024
INTERACTIVE_BODY_LIMIT = 96 * 1024


@dataclass(frozen=True)
class Quote:
    budget: str
    operation: str
    route: str
    day: str
    micro_usd: int
    turns: int
    inspection: Inspection
    paid_body_limit: int = DEFAULT_BODY_LIMIT
    protocol: str | None = None
    rate: PriceWindow | None = None

    @property
    def approval(self):
        parts = [
            "aieval-session-v1",
            self.budget,
            self.operation,
            self.day,
            self.micro_usd,
            self.turns,
            self.inspection.fingerprint,
        ]
        if self.paid_body_limit != DEFAULT_BODY_LIMIT:
            parts.extend(["interactive-body-limit", self.paid_body_limit])
        parts.append(CLIENT_POLICY if self.turns else POLICY)
        return sha256(json.dumps(parts).encode()).hexdigest()

    def summary(self):
        p = self.inspection
        return dict(
            route=self.route,
            provider=p.provider,
            model=p.model,
            protocol=self.protocol,
            deployment=p.deployment,
            configured_model=p.configured_model,
            plan_sha256=p.fingerprint,
            account=p.account_id,
            lane=p.lane,
            endpoint=p.endpoint,
            effort=p.effort,
            max_tokens=p.max_tokens,
            mode=p.mode,
            parameters=json.loads(p.settings_json),
            preflight=getattr(p, "preflight", ()),
            **p.provenance(),
            policy=p.controls.model_dump(mode="json"),
            timeout=p.timeout,
            bytes=p.byte_counts(),
            budget=self.budget,
            operation=self.operation,
            day=self.day,
            reserve_usd=self.micro_usd / 1e6,
            rate_usd_per_million=list(self.rate.per_mtok) if self.rate else None,
            rate_source=self.rate.source if self.rate else None,
            rate_valid_from=str(self.rate.valid_from)
            if self.rate and self.rate.valid_from
            else None,
            rate_valid_until=str(self.rate.valid_until)
            if self.rate and self.rate.valid_until
            else None,
            paid_body_limit=self.paid_body_limit,
            turns=self.turns,
            http_audit=POLICY if not self.turns else "opaque-client",
            retention="private HTTP bodies including errors and selected diagnostics"
            if not self.turns
            else "private argument list, input, event output, stderr, exit status and TCP samples",
            client_audit=CLIENT_POLICY if self.turns else None,
            approval=self.approval,
        )


def allowance(route, plan, day, *, long_history=False):
    if type(long_history) is not bool:
        raise Refused("Expected explicit interactive history selection")
    if route.account.billing != "per-token":
        return 0
    if not route.account.credential:
        raise Refused("No explicit keyring binding for this API account")
    price = route.account.price_on(route.configured_model, day)
    if not price or not price.source or min(price.per_mtok) <= 0:
        raise Refused("No verified price for this date and model")
    # A conservative short-message allowance, not an exact tokenizer or invoice.
    limit = INTERACTIVE_BODY_LIMIT if long_history else DEFAULT_BODY_LIMIT
    if plan.max_tokens is None or plan.request_bytes > limit or plan.max_tokens > 8192:
        raise Refused(f"Managed requests are limited to {limit // 1024} KiB and 8192 output tokens")
    return reservation_micro_usd(plan.request_bytes, plan.max_tokens, price.per_mtok)


def reservation_micro_usd(request_bytes, max_tokens, per_mtok):
    """Shared arithmetic for binding quotes and nonbinding campaign capacity bounds."""
    # The caller may have changed the process's decimal precision or traps.
    pi, po = (Fraction(str(n)) for n in per_mtok)
    return ceil(2 * ((request_bytes + 1024) * pi + max_tokens * po) + 1000)


class Access:
    """One route picker, confirmation protocol and durable ledger for all three lanes."""

    def __init__(
        self, folder="personal", *, registry=None, runtimes=None, local_port=None, dispatcher=None
    ):
        # Attribute the launcher independently of the participant, without taking an identity.
        if dispatcher is None:
            dispatcher = os.environ.get("ROSTERBENCH_DISPATCHER", "unknown")
        if type(dispatcher) is not str or dispatcher not in DISPATCHERS:
            raise Refused("Choose a supported dispatcher role")
        self.dispatcher = dispatcher
        self.folder = Path(folder)
        # The profile controls account selection, prices and the budget boundary.
        if self.folder.exists() or self.folder.is_symlink():
            _private(self.folder, directory=True)
        self.ledger = Ledger(self.folder)
        self.runtimes = runtimes or {}
        config = self.folder / "access.toml"
        if registry is not None and local_port is not None:
            raise ValueError("Set the port in the supplied registry")
        if registry is None:
            settings = {}
            if config.exists() or config.is_symlink():
                _private(config, directory=False)
                settings = tomllib.loads(config.read_text(encoding="utf-8"))
            if set(settings) - {"desktop", "rates"}:
                raise Refused("Use desktop and rates sections in access.toml")
            registry = load_registry(
                desktop=settings.get("desktop"), rates=settings.get("rates"), local_port=local_port
            )
        self.registry = registry

    @operation(
        "offline request setup",
        batch=True,
        summary=lambda q: dict(timeout_s=q.timeout, max_tokens=getattr(q, "max_tokens", None)),
    )
    def request(self, alias, prompt, **options):
        route = self.registry.resolve(alias)
        normalized = native_options(route, options.pop("native", {}))
        if normalized.keys() & options.keys():
            raise Refused("Conflicting managed and native options")
        options.update(normalized)
        cls = AgentRequest if route.lane.program else InferenceRequest
        return cls(
            route_id=alias,
            input=prompt,
            configuration_sha256=self.registry.configuration_sha256,
            **options,
        )

    def client(self, route, approval=None, *, on_dispatch=None, on_response=None):
        rt = None
        if route.lane.program:
            name = route.lane.program.executable
            rt = self.runtimes.get(name) or runtime(name)
        return Connector(
            self.registry,
            runtime=rt,
            live_fingerprint=approval,
            on_dispatch=on_dispatch,
            on_response=on_response,
        )

    @operation(
        "offline quote",
        batch=True,
        summary=lambda q: dict(
            reservation_usd=q.micro_usd / 1e6,
            turns=q.turns,
            body_limit_bytes=q.paid_body_limit,
            request_bytes=q.inspection.request_bytes,
            max_tokens=q.inspection.max_tokens,
            timeout_s=q.inspection.timeout,
        ),
    )
    async def prepare(self, request, *, budget, operation, long_history=False):
        label(operation)
        if type(long_history) is not bool or (
            long_history
            and not re.fullmatch(
                r"eval\.[0-9a-f]{24}\.[1-9][0-9]*\.[0-9]+\.(agent|user)\.[0-9]+", operation
            )
        ):
            raise Refused("Extended history requires an interactive campaign operation")
        route = self.registry.resolve(request.route_id)
        check_text_only(route, request)
        check_live(route)
        if route.protocol == "unavailable":
            raise Refused("No qualified adapter")
        if route.kind == "remote_api":
            from .status import snapshot

            saved = snapshot(self).get(route.account.id, {})
            if saved.get("status") == "listed" and route.remote_model_id not in saved["models"]:
                raise Refused("Model absent from saved account catalog. Refresh the catalog first.")
        plan = await self.client(route).preview(request)
        day = datetime.now(UTC).date()
        return Quote(
            label(budget),
            label(operation),
            route.id,
            day.isoformat(),
            allowance(route, plan, day, long_history=long_history),
            int(bool(route.lane.program)),
            plan,
            INTERACTIVE_BODY_LIMIT if long_history else DEFAULT_BODY_LIMIT,
            route.protocol,
            route.account.price_on(route.configured_model, day)
            if route.account.billing == "per-token"
            else None,
        )

    @operation("managed live request", summary=result_counts, batch=True)
    async def send(
        self,
        request,
        *,
        budget,
        operation,
        approval,
        claude_usage=None,
        execution_timeout=None,
        long_history=False,
    ):
        quote = await self.prepare(
            request, budget=budget, operation=operation, long_history=long_history
        )
        report_status(
            "live preflight",
            reservation_usd=quote.micro_usd / 1e6,
            max_tokens=quote.inspection.max_tokens,
            turns=quote.turns,
            body_limit_bytes=quote.paid_body_limit,
        )
        if type(approval) is not str or quote.approval != approval:
            raise Refused("The reviewed request, budget or configuration changed")
        route = self.registry.resolve(quote.route)
        status = None
        if route.lane.program:
            status = await check_plan(
                quote.inspection.runtime,
                route.lane.program.executable,
                quote.inspection.model,
                usage=claude_usage,
                approval=approval,
            )
            if not status["eligible"]:
                raise Refused("Unverified subscription headroom")
        if quote.day != datetime.now(UTC).date().isoformat():
            raise Refused("Price day changed. Review a fresh quote")
        metadata = {
            **quote.inspection.provenance(),
            "dispatch": "unknown",
            "paid_body_limit": quote.paid_body_limit,
            "configuration_sha256": quote.inspection.configuration_sha256,
        }

        native = bool(route.lane.program)
        capture = (ClientCapture if native else Capture)(self.folder, approval)
        metadata["client_audit" if native else "http_audit"] = capture.details

        def dispatch():
            try:
                if native:
                    capture.launch(quote, status)
                else:
                    capture.request(
                        "POST",
                        quote.inspection.endpoint,
                        request_headers(route.protocol),
                        quote.inspection.raw_body,
                        quote=quote,
                    )
            except Exception:
                capture.details["state"] = "request_write_failed"
                raise Refused("request_capture_failed") from None
            self.ledger.mark_dispatch(quote, dict(metadata, dispatch="attempted"))
            metadata["dispatch"] = "attempted"

        def received(*parts):
            try:
                capture.response(*parts)
            except Exception:
                # Preserve any usage and cost overrun even when evidence storage failed.
                capture.details["state"] = "response_write_failed"

        self.ledger.reserve(quote, dispatcher=self.dispatcher, execution_timeout=execution_timeout)
        try:
            client = self.client(
                route, quote.inspection.fingerprint, on_dispatch=dispatch, on_response=received
            )
            async with asyncio.timeout(execution_timeout):
                result = await client.run(request)
            audit_failure = capture.details["state"] != "complete" and (
                result.ok
                or (not native and result.response.status_code is not None)
                or capture.details["state"] in ("request_write_failed", "response_write_failed")
            )
            if audit_failure:
                if native:
                    record = result.record.model_copy(update={"error": "client_audit_failure"})
                    result = result.model_copy(update=dict(output=None, record=record))
                else:
                    result = result.model_copy(
                        update=dict(
                            output=None,
                            error="http_audit_failure",
                            response=result.response.model_copy(update={"text": None}),
                        )
                    )
            state, audit = self._settlement(request, quote, route, status, result)
            if audit_failure and metadata["dispatch"] == "attempted" and state != "over_limit":
                state = "uncertain"
            audit.update(metadata)
        except (asyncio.CancelledError, Exception) as exc:
            # Preserve cancellation and never expose arbitrary exception strings.
            # A crash or a storage failure still leaves the durable pending row.
            report_status("warning interrupted request, inspect pending or uncertain receipts")
            try:
                self.ledger.finish(quote, "uncertain", dict(metadata, error="interrupted"))
            except Exception:
                if isinstance(exc, asyncio.CancelledError):
                    exc.add_note("Settlement failed. Inspect the pending reservation.")
                    raise exc from None
                raise
            if isinstance(exc, (asyncio.CancelledError, TimeoutError)):
                raise
            raise Refused(
                "Request outcome uncertain. Inspect receipts before further action."
            ) from None
        self.ledger.finish(quote, state, audit)
        if state == "over_limit":
            report_status("warning over limit, budget closed")
        elif state == "uncertain":
            report_status("warning uncertain outcome, inspect receipts before any retry")
        return result

    @staticmethod
    def _settlement(request, quote, route, status, result):
        audit = result.audit().model_dump(mode="json")
        audit["parameters"] = parameter_evidence(request, result)
        if status:
            audit["quota_percent"] = status["usage_percent"]
            audit["quota_source"] = status.get("source", "client")
            if "credit_guard" in status:
                audit["credit_guard"] = status["credit_guard"]
        else:
            # Omit free-form provider identifiers from the private operational log as well.
            audit["identity"].pop("provider_response_id", None)
            audit["identity"].pop("upstream", None)
            if audit["identity"]["reported_model"] not in (
                route.remote_model_id,
                *route.approved_reports,
            ):
                reported = audit["identity"]["reported_model"]
                if reported:
                    audit["reported_model_sha256"] = sha256(reported.encode()).hexdigest()
                audit["identity"]["reported_model"] = None
            audit["activity"].pop("reported_tools", None)
            if audit["reported_effort"] not in tuple(Effort):
                audit["reported_effort"] = None
            if audit["finish_reason"] not in (
                "stop",
                "STOP",
                "completed",
                "end_turn",
                "stop_sequence",
                "length",
                "max_tokens",
                "MAX_TOKENS",
                "incomplete",
                "content_filter",
            ):
                audit["finish_reason"] = None
        state = "ok" if result.ok else "failed"
        if (
            not status
            and result.activity.attempts
            and (
                result.response.status_code is None
                or result.error in ("malformed_response", "invalid_usage", "invalid_metadata")
                or "Invalid usage metadata" in result.warnings
            )
        ):
            state = "uncertain"
        if not status and route.account.billing == "per-token":
            cost = max(result.cost.estimated_usd or 0, result.cost.reported_usd or 0)
            if Fraction(str(cost)) * 1_000_000 > quote.micro_usd:
                state = "over_limit"
        if status and result.error in ("timeout", "client_unavailable", "client_error"):
            state = "uncertain"
        return state, audit

    @operation("managed question", summary=lambda r: dict(ok=r.ok))
    async def ask(self, alias, prompt, *, budget, operation, confirm, **options):
        """Interactive helper. Only a literal True from the caller permits execution."""
        q = self.request(alias, prompt, **options)
        quote = await self.prepare(q, budget=budget, operation=operation)
        if confirm(quote) is not True:
            raise Refused("Cancelled before dispatch")
        return await self.send(q, budget=budget, operation=operation, approval=quote.approval)


def parameter_evidence(request, result):
    """Separate client delivery from provider acceptance and provider echoes."""
    agent = isinstance(request, AgentRequest)
    simulated = (result.record.origin if agent else result.activity.origin) == "simulated"
    if agent:
        sent = result.record.launch_attempted
        accepted = None
        echoes = {}
    else:
        reply = result.response
        sent = bool(result.activity.attempts)
        accepted = 200 <= reply.status_code < 300 if reply.status_code is not None else None
        echoes = {
            "temperature": reply.temperature,
            "top_p": reply.top_p,
            "effort": reply.reported_effort,
            "max_tokens": reply.reported_max_tokens,
        }
    return {
        k: dict(
            requested=v,
            delivery="client timeout"
            if k == "timeout"
            else "simulation"
            if simulated
            else ("CLI launched" if agent else "HTTP attempted")
            if sent
            else "no attempt",
            accepted_request=None if simulated or k == "timeout" else accepted,
            echo=(
                "unknown"
                if simulated or echoes.get(k) is None
                else "matches"
                if echoes[k] == v
                else "differs"
            ),
            applied="unknown",
        )
        for k, v in requested(request).items()
    }
