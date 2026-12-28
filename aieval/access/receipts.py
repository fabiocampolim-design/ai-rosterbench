"""Normalize observed response metadata. Never infer missing usage from an SDK default."""

from hashlib import sha256
from math import isfinite

from .adapters import direct_text
from .contracts import Activity, Cost, Identity, Response, Result, Usage, Verification
from .registry import OutputMode


def verify(route, requested, reported, policy):
    # Approved aliases belong to one explicit route. Equality is case-sensitive.
    if not reported or not requested:
        status = "unavailable"
    elif reported == requested:
        status = "exact"
    elif reported in route.approved_reports:
        status = "approved"
    else:
        status = "mismatch"
    return Verification(
        status=status,
        policy=policy,
        accepted=(
            status == "exact"
            or (status == "approved" and policy == "approved")
            or policy == "observe"
        ),
    )


def usage_of(protocol, data):
    if protocol == "google":
        u = data.get("usageMetadata") or {}
        n, total = u.get("promptTokenCount"), u.get("totalTokenCount")
        # This reproduces the study's inclusive output convention. Keep thoughts
        # as a subset. Missing totals prevent this subtraction.
        out = total - n if type(total) is int and type(n) is int else None
        return Usage(
            input_tokens=n,
            output_tokens=out,
            total_tokens=total,
            reasoning_tokens=u.get("thoughtsTokenCount"),
            cached_tokens=u.get("cachedContentTokenCount"),
        )
    u = data.get("usage") or {}
    if protocol == "messages":
        return Usage(
            input_tokens=u.get("input_tokens"),
            output_tokens=u.get("output_tokens"),
            cached_tokens=u.get("cache_read_input_tokens"),
            cache_write_tokens=u.get("cache_creation_input_tokens"),
        )
    first, last = (
        ("input_tokens", "output_tokens")
        if protocol == "responses"
        else ("prompt_tokens", "completion_tokens")
    )
    return Usage(
        input_tokens=u.get(first),
        output_tokens=u.get(last),
        total_tokens=u.get("total_tokens"),
        cached_tokens=(u.get(first + "_details") or {}).get("cached_tokens"),
        reasoning_tokens=(u.get(last + "_details") or {}).get("reasoning_tokens"),
    )


def visible(route, data, inspection):
    # Return visible text, the provider finish label and names of observed tools.
    # An unexpected tool response is always a failure, even if text is also present.
    if route.protocol == "responses":
        parts = data["output"]
        tools = tuple(
            p.get("name") or p["type"] for p in parts if p["type"] not in ("message", "reasoning")
        )
        if inspection.mode == OutputMode.TOOL:
            text = next((p.get("arguments") for p in parts if p["type"] == "function_call"), None)
        else:
            text = "".join(
                t["text"]
                for p in parts
                if p["type"] == "message"
                for t in p["content"]
                if t["type"] == "output_text"
            )
        return text, data.get("status"), tools
    if route.protocol == "messages":
        finish = data.get("stop_reason")
        tools = tuple(
            t.get("name", "unknown") for t in data["content"] if t["type"].endswith("tool_use")
        )
    elif route.protocol == "google":
        (candidate,) = data["candidates"]
        finish = candidate.get("finishReason")
        tools = tuple(
            "functionCall"
            for p in candidate["content"]["parts"]
            if any(k in p for k in ("functionCall", "executableCode", "codeExecutionResult"))
        )
    else:
        (choice,) = data["choices"]
        finish = choice.get("finish_reason")
        msg = choice["message"]
        tools = tuple(
            t.get("function", {}).get("name", "unknown") for t in msg.get("tool_calls") or []
        )
        if msg.get("function_call"):
            tools += ("function_call",)
    return direct_text(route, data), finish, tools


def rejection_category(reply):
    """Keep only fixed local labels. Provider messages can contain prompt or account data."""
    if reply.status_code == 402:
        return "billing"
    fallback = "http_429" if reply.status_code == 429 else None
    try:
        detail = reply.json()["error"]
        # Help links can contain "billing" even on a per-minute throttle.
        for field in ("code", "type"):
            value = detail.get(field)
            if value in ("rate_limit_exceeded", "rate_limit_error"):
                return "rate_limit_error"
            if value == "insufficient_quota":
                return "insufficient_quota"
            if value in ("billing_hard_limit_reached", "billing_error"):
                return "billing"
        if fallback:
            return fallback
        message = detail.get("message")
        if isinstance(message, str):
            lowered = message.lower()
            for phrase, label in (
                ("reached your api usage limits", "api_usage_limit"),
                ("credit balance", "insufficient_credit"),
                ("payment required", "billing"),
                ("not have access", "model_access"),
                ("not supported", "unsupported_parameter"),
                ("deprecated", "deprecated"),
            ):
                if phrase in lowered:
                    return label
        kind = detail.get("type")
        if kind in (
            "invalid_request_error",
            "authentication_error",
            "permission_error",
            "rate_limit_error",
            "overloaded_error",
            "not_found_error",
        ):
            return kind
    except ValueError, KeyError, TypeError, AttributeError, RecursionError:
        pass
    return fallback


def receipt(route, preview, reply, output, error, timing, origin, attempts):
    # Never log provider error bodies. They may include echoed request headers.
    warnings = []
    data = {}
    code = reply.status_code if reply is not None else None
    if code is not None and not 200 <= code < 300:
        error = f"http_{code}"
        if label := rejection_category(reply):
            warnings.append("Provider rejection: " + label)
    elif reply is not None:
        try:
            data = reply.json()
            if not isinstance(data, dict):
                raise TypeError
        except TypeError, ValueError, UnicodeError, RecursionError:
            data = {}
            error = "malformed_response"

    def string(value):
        return value if isinstance(value, str) and value.strip() else None

    google = route.protocol == "google"
    reported = string(data.get("modelVersion" if google else "model"))
    verification = verify(
        route, preview.model if attempts else None, reported, preview.controls.identity
    )
    identity = Identity(
        selected_alias=route.id,
        model_id=route.model.id,
        configured_model=route.configured_model,
        deployment=route.deployment.id,
        provider=route.provider.id,
        lane=route.lane.id,
        account=route.account.id,
        requested_model=preview.model if attempts else None,
        reported_model=reported,
        provider_response_id=string(data.get("responseId" if google else "id")),
        upstream=string(data.get("provider")),
    )
    if verification.status != "exact":
        warnings.append("Model identity " + verification.status)
    if not verification.accepted and data:
        error = "identity_" + verification.status
    usage = Usage()
    price = route.account.price_on(route.configured_model, timing.started.date())
    estimated = reported_cost = None
    try:
        usage = usage_of(route.protocol, data)
        if usage.input_tokens is not None and usage.output_tokens is not None:
            if price:
                # List estimate at uncached rates. Cache prices and promotions
                # require separate treatment. This is never called an invoice.
                pi, po = price.per_mtok
                estimated = (pi * usage.input_tokens + po * usage.output_tokens) / 1_000_000
                if not isfinite(estimated):
                    estimated = None
                    raise ValueError
                warnings.append("List estimate uses reported input and output at base rates")
        else:
            warnings.append("Incomplete provider usage")
    except ValueError, TypeError, AttributeError, OverflowError:
        warnings.append("Invalid usage metadata")
        error = error or "invalid_usage"

    # Gateway charges are independent evidence even if another usage field is invalid.
    try:
        if route.provider.kind == "gateway":
            reported_cost = (data.get("usage") or {}).get("cost")
            if reported_cost is not None and (
                type(reported_cost) not in (int, float)
                or not 0 <= reported_cost < float("inf")
                or (type(reported_cost) is int and reported_cost > 2**63 - 1)
            ):
                reported_cost = None
                raise ValueError
    except ValueError, TypeError, AttributeError, OverflowError:
        if "Invalid usage metadata" not in warnings:
            warnings.append("Invalid usage metadata")
        error = error or "invalid_usage"
    cost = Cost(
        billing=route.account.billing,
        price=price,
        estimated_usd=estimated,
        reported_usd=reported_cost,
    )

    text = finish = tools = None
    if data:
        try:
            text, finish, tools = visible(route, data, preview)
            if tools != preview.tools:
                error = "unexpected_tools"
            if finish not in ("stop", "STOP", "completed", "end_turn", "stop_sequence"):
                error = error or "incomplete_finish"
            if not isinstance(text, str) or not text.strip():
                error = error or "empty_answer"
                text = None
        except ValueError, TypeError, KeyError, AttributeError, IndexError:
            error = error or "malformed_response"
    reasoning = data.get("reasoning")
    applied = string(reasoning.get("effort")) if isinstance(reasoning, dict) else None
    if preview.effort is not None and applied is None:
        warnings.append("Reported effort unavailable")
    if preview.effort and applied and applied != preview.effort:
        error = "effort_mismatch"
    if origin == "simulated":
        warnings.append("Fixture only. No provider or account was verified.")

    # Only use parameters actually echoed by the response. An omitted value
    # stays unknown even if we sent a perfectly valid value in the request.
    def observed_number(key):
        value = data.get(key)
        nonlocal error
        if (type(value) is int and abs(value) <= 2**63 - 1) or (
            type(value) is float and isfinite(value)
        ):
            return value
        if value is not None:
            warnings.append("Invalid echoed " + key)
            error = error or "invalid_metadata"
        return None

    temperature, top_p = observed_number("temperature"), observed_number("top_p")
    limit = data.get("max_output_tokens", data.get("max_tokens"))
    if limit is not None and (type(limit) is not int or not 0 <= limit <= 2**63 - 1):
        error = error or "invalid_metadata"
        limit = None
    for name, want, actual in (
        ("temperature", preview.temperature, temperature),
        ("top_p", preview.top_p, top_p),
        ("max_tokens", preview.max_tokens, limit),
    ):
        if want is not None and actual is not None and actual != want:
            error = error or name + "_mismatch"
    if route.provider.kind == "gateway" and not identity.upstream:
        warnings.append("Gateway did not identify the upstream")
    response = Response(
        text=text,
        status_code=code,
        finish_reason=string(finish),
        reported_effort=applied,
        temperature=temperature,
        top_p=top_p,
        reported_max_tokens=limit,
        body_sha256=sha256(reply.content).hexdigest() if reply is not None else None,
    )
    activity = Activity(origin=origin, attempts=attempts, retries=0, reported_tools=tools)
    return Result(
        output=None if error else output,
        identity=identity,
        verification=verification,
        request=preview,
        response=response,
        usage=usage,
        cost=cost,
        timing=timing,
        activity=activity,
        warnings=tuple(warnings),
        error=error,
    )
