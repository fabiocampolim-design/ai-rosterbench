"""Compare caller intent with the exact serialized request, before any credential lookup."""

import json

from .adapters import cli_plan, direct_body, endpoint
from .contracts import Inspection
from .errors import Refused
from .guard import check_text
from .options import body_options, requested, validate_options
from .policy import check_text_only
from .provenance import CONNECTOR_SHA256, VERSIONS
from .registry import OutputMode


def check(ok, reason):
    # Unlike assert, this guard stays active under python -O.
    if not ok:
        raise Refused(reason)


def validate(registry, q):
    route = registry.resolve(q.route_id)
    check_text_only(route, q)
    for wanted, actual in [
        (q.account_id, route.account.id),
        (q.provider_id, route.provider.id),
        (q.model_id, route.model.id),
        (q.lane_id, route.lane.id),
        (q.configuration_sha256, registry.configuration_sha256),
    ]:
        check(wanted is None or wanted == actual, "Selected route contradicts request")
    validate_options(route, q)
    check_text(q.instructions, "instructions")
    check_text(q.input, "input")
    for turn in q.history:
        check_text(turn.content, "history")
    check(not q.tools, "Executable tools are not implemented")
    if q.history:
        check(
            not q.controls.no_history and route.protocol in ("messages", "chat", "google"),
            "This policy or adapter excludes message history",
        )
    if q.effort:
        check(q.effort in route.efforts, "Unsupported reasoning effort")
    if q.controls.no_tools:
        check(
            route.caps.no_tools() == "proven" and q.output_mode != OutputMode.TOOL,
            "Proven tool isolation is required",
        )
    if q.controls.no_subagents:
        check(route.caps.subagents == "impossible", "Subagents cannot be ruled out")
    if route.protocol == "cli":
        # An opaque CLI cannot prove single-request execution. Relaxations are
        # explicit even for a reconstruction, which never launches a program.
        c = q.controls
        check(
            not any((c.one_request, c.no_retries, c.no_fallback)) and c.identity == "observe",
            "CLI internals cannot satisfy the requested guarantees",
        )
        check(
            q.output_mode == OutputMode.TEXT
            and q.max_tokens is None
            and q.temperature is None
            and q.top_p is None,
            "Unsupported CLI option",
        )
        return route
    check(q.output_mode in route.modes, "Unsupported output method")
    check(q.max_tokens is not None, "An HTTP token ceiling is required")
    check(
        q.controls.identity == "observe" or route.identity_verifiable,
        "This route does not report identity",
    )
    check(q.temperature is None or route.deployment.temperature, "Unsupported temperature")
    check(q.top_p is None or route.deployment.top_p, "Unsupported top_p")
    endpoint(route)
    return route


def inspection(registry, r, q, request=None):
    # Build this common header from the resolved immutable records. Never copy
    # request headers, which can include user or authentication information.
    shared = {
        "route_id": r.id,
        "settings_json": json.dumps(requested(q), sort_keys=True),
        "account_id": r.account.id,
        "provider": r.provider.id,
        "lane": r.lane.id,
        "deployment": r.deployment.id,
        "configured_model": r.configured_model,
        "mode": q.output_mode,
        "effort": q.effort,
        "max_tokens": q.max_tokens,
        "timeout": q.timeout,
        "temperature": q.temperature,
        "top_p": q.top_p,
        "controls": q.controls,
        "configuration_sha256": registry.configuration_sha256,
        "connector_sha256": CONNECTOR_SHA256,
        "libraries": VERSIONS,
        "routing_sha256": registry.routing_sha256,
        "pricing_sha256": registry.pricing_sha256,
        "instructions": q.instructions,
        "input": q.input,
        "history": q.history,
        "tools": ("answer",) if q.output_mode == OutputMode.TOOL else (),
        "output_schema_json": None
        if q.output_type is str
        else json.dumps(q.output_type.model_json_schema()),
    }
    if request is None:
        args, stdin = cli_plan(r, q)
        return Inspection(
            **shared,
            model=r.remote_model_id,
            endpoint=None,
            raw_body=None,
            cli_arguments=args,
            cli_stdin=stdin,
            visibility="reconstructed_cli",
        )

    check(request.method == "POST" and str(request.url) == endpoint(r), "Unexpected endpoint")
    body = json.loads(request.content)
    check_text(request.content.decode(), "serialized body")
    # A Google deployment is in the URL, which we compared above. All other
    # transports must serialize the exact configured model in the body.
    model = (
        str(request.url).split("/models/")[-1].removesuffix(":generateContent")
        if r.protocol == "google"
        else body.get("model")
    )
    check(model == r.remote_model_id, "Unexpected wire model")
    if r.protocol in ("responses", "loopback"):
        verify_sdk(r, q, body)
    else:
        if r.protocol == "google":
            system = body.get("systemInstruction", {}).get("parts", [{}])[0].get("text", "")
        elif r.protocol == "messages":
            system = body.get("system", "")
        else:
            first = body["messages"][0]
            system = first["content"] if first["role"] == "system" else ""
        verify_system(system, q)
        # Equality checks every field including all supplied history, limits,
        # sampling, gateway restrictions and provider-specific reasoning fields.
        check(body == direct_body(r, q, system), "Unexpected provider parameters")
    return Inspection(
        **shared,
        model=model,
        endpoint=str(request.url),
        visibility="exact_http_body",
        raw_body=request.content,
    )


def verify_system(system, q):
    if q.output_mode == OutputMode.PROMPTED:
        check(
            system.startswith(q.instructions)
            and len(system) > len(q.instructions)
            and "schema" in system.lower(),
            "Missing prompted schema",
        )
    else:
        check(system == q.instructions, "Unexpected instructions")


def verify_sdk(r, q, b):
    # These allowlists deliberately exclude stateful session links, attachments,
    # background tasks and any provider tool not selected by this caller.
    local = r.protocol == "loopback"
    allowed = {"model", "stream", "store", "top_p", "temperature", "tools", "tool_choice"}
    if local:
        allowed.update({"messages", "max_completion_tokens", "response_format"})
        for k, v in body_options(r, q).items():
            allowed.add(k)
            check(b.get(k) == v, "Local decoding option changed")
    else:
        allowed.update(
            {"input", "instructions", "max_output_tokens", "include", "reasoning", "text"}
        )
    check(
        b.keys() <= allowed and b.get("store") is False and b.get("stream") is False,
        "Unexpected SDK options",
    )
    if not local:
        text = b.get("text", {})
        check(
            text.keys() <= {"format", "verbosity"} and text.get("verbosity") == q.verbosity,
            "Unexpected text settings",
        )
    messages = b["messages" if local else "input"]
    check(messages[-1:] == [{"role": "user", "content": q.input}], "Unexpected user input")
    check(
        all(m.get("role") == "system" and set(m) == {"role", "content"} for m in messages[:-1]),
        "Unexpected conversation history",
    )
    system = b.get("instructions", "") or "\n".join(m["content"] for m in messages[:-1])
    check(not (b.get("instructions") and messages[:-1]), "Duplicate instruction channel")
    verify_system(system, q)
    reasoning = b.get("reasoning", {})
    check(
        reasoning.keys() <= {"effort", "context", "summary"}
        and reasoning.get("summary") == q.reasoning_summary
        and reasoning.get("effort") == q.effort,
        "Reasoning effort changed",
    )
    check(
        b.get("max_completion_tokens" if local else "max_output_tokens") == q.max_tokens,
        "Token cap changed",
    )
    check(b.get("temperature") == q.temperature and b.get("top_p") == q.top_p, "Sampling changed")
    if q.output_mode == OutputMode.TOOL:
        tools = b.get("tools", [])
        check(
            len(tools) == 1
            and tools[0].get("type") == "function"
            and tools[0].get("name") == "answer"
            and tools[0].get("strict") is True
            and b.get("tool_choice") == "required",
            "Unexpected output tool",
        )
    else:
        check(not b.get("tools") and b.get("tool_choice", "none") == "none", "Unexpected tools")
    fmt = b.get("response_format", {}) if local else b.get("text", {}).get("format", {})
    if q.output_mode == OutputMode.NATIVE:
        details = fmt.get("json_schema", {}) if local else fmt
        check(
            fmt.get("type") == "json_schema"
            and details.get("strict") is True
            and details.get("schema"),
            "Missing native schema",
        )
    elif q.output_mode == OutputMode.PROMPTED:
        check(fmt.get("type") == "json_object", "Prompted output changed")
    else:
        check(not fmt, "Unexpected output mode")
