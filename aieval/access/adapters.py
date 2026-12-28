"""No network ownership here. The engine supplies a guarded client for each call.

OpenAI and loopback use PydanticAI's existing SDK models. The other protocols use
a small PydanticAI Model adapted from aieval's screen/remote.py. In particular
Gemini puts its model ID in the URL and Anthropic separates its system text.
"""

from __future__ import annotations

from datetime import UTC, datetime

from openai import AsyncOpenAI
from pydantic_ai import Agent, NativeOutput, PromptedOutput, ToolOutput, UsageLimits
from pydantic_ai.messages import InstructionPart, ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai import OpenAIProvider

from .contracts import InferenceRequest
from .errors import Refused
from .options import body_options
from .registry import OutputMode, Route

# Restrict live destinations independently of the personal configuration.
# The lookup that retrieves a key must be bound to its intended provider.
HOSTS = {
    "openai": ("responses", "api.openai.com"),
    "anthropic": ("messages", "api.anthropic.com"),
    "google": ("google", "generativelanguage.googleapis.com"),
    "groq": ("chat", "api.groq.com"),
    "deepseek": ("chat", "api.deepseek.com"),
    "moonshotai": ("chat", "api.moonshot.ai"),
    "mistral": ("chat", "api.mistral.ai"),
    "openrouter": ("chat", "openrouter.ai"),
    "local": ("loopback", "127.0.0.1"),
}


def endpoint(route):
    from urllib.parse import urlsplit

    protocol, host = HOSTS[route.provider.id]
    target = route.transport.endpoint.format(model=route.remote_model_id)
    parts = urlsplit(target)
    local = protocol == "loopback"
    if (
        protocol != route.protocol
        or parts.hostname != host
        or parts.username is not None
        or parts.query
        or parts.fragment
        or parts.scheme != ("http" if local else "https")
        or (not local and parts.port not in (443, None))
    ):
        raise Refused("Unapproved provider destination")
    if protocol == "google" and not parts.path.endswith(
        "/" + route.remote_model_id + ":generateContent"
    ):
        raise Refused("Deployment is absent from URL")
    return target


def user_messages(q):
    # History arrives only through a caller's explicit Turn objects. No notebooks,
    # application memory or automatic previous-response links are consulted.
    return [t.model_dump() for t in q.history] + [{"role": "user", "content": q.input}]


def direct_body(route, q, system):
    """Construct the actual payload for an aieval-style direct POST."""
    messages = user_messages(q)
    sampling = body_options(route, q)
    if q.temperature is not None:
        sampling["temperature"] = q.temperature
    if q.top_p is not None:
        sampling["topP" if route.protocol == "google" else "top_p"] = q.top_p
    if route.protocol == "google":
        options = dict(maxOutputTokens=q.max_tokens, **sampling)
        if q.effort:
            options["thinkingConfig"] = {"thinkingLevel": q.effort.value.upper()}
        body = {
            "contents": [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": [{"text": m["content"]}],
                }
                for m in messages
            ],
            "generationConfig": options,
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    body = dict(model=route.remote_model_id, messages=messages, max_tokens=q.max_tokens, **sampling)
    if route.protocol == "messages":
        if system:
            body["system"] = system
    elif system:
        messages.insert(0, {"role": "system", "content": system})
    if route.provider.id == "groq" and route.remote_model_id.startswith("openai/gpt-oss"):
        body["max_completion_tokens"] = body.pop("max_tokens")
        if q.effort:
            body["reasoning_effort"] = q.effort.value
    if route.provider.kind == "gateway":
        # Pin the deployment, turn provider fallback off and require parameter
        # support. Pin the applicable price and allow no per-request surcharge.
        body["provider"] = {"allow_fallbacks": False, "require_parameters": True}
        if route.remote_model_id.endswith(":free"):
            body["provider"]["max_price"] = {"prompt": 0, "completion": 0, "request": 0}
        elif price := route.account.price_on(route.configured_model, datetime.now(UTC).date()):
            pi, po = price.per_mtok
            body["provider"]["max_price"] = {"prompt": pi, "completion": po, "request": 0}
    return body


def direct_text(route, data):
    # Only visible text reaches the output parser. Never concatenate internal
    # thought blocks or execute anything resembling a tool in a provider response.
    if route.protocol == "google":
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if route.protocol == "messages":
        return "".join(p["text"] for p in data["content"] if p["type"] == "text")
    return data["choices"][0]["message"]["content"]


class DirectModel(Model):
    """PydanticAI owns prompted schema generation, output parsing and validation."""

    def __init__(self, route, request, client):
        super().__init__()
        self.route, self.q, self.client = route, request, client

    @property
    def model_name(self):
        return self.route.remote_model_id

    @property
    def system(self):
        return self.route.provider.id

    async def request(self, messages, model_settings, model_request_parameters):
        _, params = self.prepare_request(model_settings, model_request_parameters)
        if params.function_tools or params.native_tools or params.output_tools:
            raise Refused("This adapter does not offer tools")
        system = InstructionPart.join(params.instruction_parts or []) or ""
        body = direct_body(self.route, self.q, system)
        response = await self.client.post(endpoint(self.route), json=body, timeout=self.q.timeout)
        response.raise_for_status()
        data = response.json()
        # Usage and identity are parsed separately from the actual wire response.
        # We deliberately ignore any library fallback to a configured model name.
        return ModelResponse(
            parts=[TextPart(direct_text(self.route, data))],
            model_name=data.get("modelVersion") or data.get("model"),
        )


async def invoke(route: Route, q: InferenceRequest, client):
    """Build one fresh agent with exactly the requested output method."""
    options = {"max_tokens": q.max_tokens, "max_retries": 0, "timeout": q.timeout}
    if route.protocol in ("responses", "loopback"):
        url = endpoint(route)
        suffix = "/responses" if route.protocol == "responses" else "/chat/completions"
        # The SDK only sees an inert placeholder. Authentication is attached
        # separately by the live transport after inspecting the serialized bytes.
        sdk = AsyncOpenAI(
            base_url=url.removesuffix(suffix), api_key="offline", http_client=client, max_retries=0
        )
        provider = OpenAIProvider(openai_client=sdk)
        if route.protocol == "responses":
            model = OpenAIResponsesModel(route.remote_model_id, provider=provider)
        else:
            profile = OpenAIModelProfile(supports_json_schema_output=True)
            model = OpenAIChatModel(route.remote_model_id, provider=provider, profile=profile)
        if route.protocol == "loopback" and (extra := body_options(route, q)):
            options["extra_body"] = extra
        if q.verbosity:
            options["openai_text_verbosity"] = q.verbosity
        if q.reasoning_summary:
            options["openai_reasoning_summary"] = q.reasoning_summary
        options["openai_store"] = False
        if q.effort:
            options["openai_reasoning_effort"] = q.effort.value
        if q.temperature is not None:
            options["temperature"] = q.temperature
        if q.top_p is not None:
            options["top_p"] = q.top_p
    else:
        model = DirectModel(route, q, client)

    # ToolOutput is a schema-return function only. The default policy forbids
    # even that function. There is no shell, search, MCP or delegation capability.
    output = str
    if q.output_mode == OutputMode.NATIVE:
        output = NativeOutput(q.output_type, strict=True)
    elif q.output_mode == OutputMode.PROMPTED:
        output = PromptedOutput(q.output_type)
    elif q.output_mode == OutputMode.TOOL:
        output = ToolOutput(q.output_type, name="answer", strict=True, max_retries=0)
    agent = Agent(
        model,
        instructions=q.instructions or None,
        output_type=output,
        tools=[],
        retries=0,
        model_settings=options,
    )
    result = await agent.run(q.input, usage_limits=UsageLimits(request_limit=1))
    return result.output


def cli_plan(route, q):
    # Adapted from the original drivers. Only the agent runner can launch these arguments.
    # The hidden provider body, CLI retries and active subscription are opaque.
    p = route.lane.program
    flags = dict(p.arguments)["none"]
    if route.lane.driver == "claude-code":
        args = [
            p.executable,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--settings",
            '{"fastMode":false}',
            "--model",
            route.remote_model_id,
            *flags,
        ]
        if q.instructions:
            args += ["--system-prompt", q.instructions]
        if q.effort:
            args += ["--effort", q.effort.value]
        return tuple(args), q.input
    args = [
        p.executable,
        "exec",
        "-m",
        route.remote_model_id,
        *flags,
        "--color",
        "never",
        "--json",
    ]
    if q.effort:
        args += ["--effort", q.effort.value]
    if q.verbosity:
        args += ["--verbosity", q.verbosity]
    if q.reasoning_summary:
        args += ["--reasoning-summary", q.reasoning_summary]
    return tuple(args + ["-"]), (q.instructions + "\n\n" if q.instructions else "") + q.input
