"""Versioned controls. The route map is shared by validation, serialization and discovery."""

from typing import Annotated, Literal

from pydantic import Field, StrictBool

from .errors import Refused
from .guard import check_text
from .registry import Frozen

Stop = Annotated[str, Field(min_length=1, max_length=128)]


class Generation(Frozen):
    seed: int | None = Field(default=None, strict=True, ge=0, le=2147483647)
    top_k: int | None = Field(default=None, strict=True, ge=1, le=1000)
    min_p: float | None = Field(default=None, strict=True, ge=0, le=1)
    presence_penalty: float | None = Field(default=None, strict=True, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, strict=True, ge=-2, le=2)
    repetition_penalty: float | None = Field(default=None, strict=True, gt=0, le=2)
    stop_sequences: tuple[Stop, ...] | None = Field(
        default=None, min_length=1, max_length=4, repr=False
    )
    verbosity: Literal["low", "medium", "high"] | None = None
    reasoning_summary: Literal["auto", "detailed", "concise", "none"] | None = None
    safe_prompt: StrictBool | None = None
    min_tokens: int | None = Field(default=None, strict=True, ge=0, le=8192)


EXTRA = {
    "local": {
        "seed": "seed",
        "stop_sequences": "stop",
        "top_k": "top_k",
        "min_p": "min_p",
        "repetition_penalty": "repeat_penalty",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
    },
    "openrouter": {
        "seed": "seed",
        "stop_sequences": "stop",
        "top_k": "top_k",
        "min_p": "min_p",
        "repetition_penalty": "repetition_penalty",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
    },
    "mistral": {
        "seed": "random_seed",
        "stop_sequences": "stop",
        "top_k": "top_k",
        "repetition_penalty": "repetition_penalty",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "safe_prompt": "safe_prompt",
        "min_tokens": "min_tokens",
    },
    "groq": {"seed": "seed", "stop_sequences": "stop"},
    "deepseek": {"stop_sequences": "stop"},
    "moonshotai": {"stop_sequences": "stop"},
    "google": {
        "seed": "seed",
        "stop_sequences": "stopSequences",
        "presence_penalty": "presencePenalty",
        "frequency_penalty": "frequencyPenalty",
    },
    "anthropic": {"stop_sequences": "stop_sequences"},
}


def mapping(r):
    """Map selectable settings to exact API paths or CLI switches."""
    if r.protocol == "unavailable":
        return {}
    if r.lane.program:
        fields = {"effort": "--effort"} if r.efforts else {}
        if r.lane.driver == "codex-exec":
            fields.update(
                verbosity="--verbosity",
                reasoning_summary="--reasoning-summary",
                instructions="stdin prefix",
            )
        else:
            fields["instructions"] = "--system-prompt"
        return fields
    provider = r.provider.id
    fields = EXTRA.get(provider, {}).copy()
    if r.protocol == "responses" and not r.remote_model_id.startswith("gpt-4"):
        fields.update(verbosity="text.verbosity", reasoning_summary="reasoning.summary")
    token = {
        "responses": "max_output_tokens",
        "loopback": "max_completion_tokens",
        "google": "maxOutputTokens",
    }.get(r.protocol, "max_tokens")
    if provider == "groq" and r.remote_model_id.startswith("openai/gpt-oss"):
        token = "max_completion_tokens"
    fields.update(max_tokens=token)
    if r.deployment.temperature:
        fields["temperature"] = "temperature"
    if r.deployment.top_p:
        fields["top_p"] = "topP" if provider == "google" else "top_p"
    if r.deployment.temperature and provider in ("anthropic", "google"):
        fields["top_k"] = "topK" if provider == "google" else "top_k"
    if r.efforts:
        fields["effort"] = {
            "responses": "reasoning.effort",
            "google": "thinkingConfig.thinkingLevel",
        }.get(r.protocol, "reasoning_effort")
    if provider == "google":
        fields = {k: "generationConfig." + v for k, v in fields.items()}
    fields["instructions"] = {
        "messages": "system",
        "google": "systemInstruction.parts[0].text",
        "responses": "instructions",
    }.get(r.protocol, "messages[system]")
    return fields


def validate_options(r, q):
    supported = mapping(r)
    for key in (
        *Generation.model_fields,
        "temperature",
        "top_p",
        "max_tokens",
        "effort",
        "instructions",
    ):
        if (
            getattr(q, key) is not None
            and (key != "instructions" or q.instructions)
            and key not in supported
        ):
            raise Refused(f"Unsupported option {key} for {r.id}")
    for stop in q.stop_sequences or ():
        check_text(stop, "stop sequence")
    if r.protocol == "messages":
        if q.temperature is not None and q.top_p is not None:
            raise Refused("Select either temperature or top_p for Claude")
        if q.temperature is not None and q.temperature > 1:
            raise Refused("Claude temperature exceeds 1")
    if q.min_tokens is not None and q.min_tokens > q.max_tokens:
        raise Refused("min_tokens exceeds the output cap")
    if r.protocol == "responses" and q.reasoning_summary == "none":
        raise Refused("Omit the summary instead")
    if r.lane.driver == "claude-code" and (
        q.instructions.startswith("-") or "\x00" in q.instructions
    ):
        raise Refused("Unsafe system prompt for CLI option")


def body_options(r, q):
    fields = mapping(r)
    return {
        fields[k].split(".")[-1]: list(v) if isinstance(v, tuple) else v
        for k in Generation.model_fields
        if (v := getattr(q, k)) is not None and k in fields
    }


def native_options(r, values):
    """Normalize reviewed native names without accepting arbitrary request bodies."""
    keys = {v: k for k, v in mapping(r).items()}
    if values.keys() - keys.keys():
        raise Refused("Unknown or restricted native option. See parameters for this route.")
    return {keys[k]: v for k, v in values.items()}


def requested(q):
    values = {}
    if q.strict_text_only:
        values["strict_text_only"] = True
    for key in (
        *Generation.model_fields,
        "temperature",
        "top_p",
        "max_tokens",
        "effort",
        "timeout",
    ):
        value = getattr(q, key, None)
        if value is not None:
            values[key] = value if key != "stop_sequences" else {"count": len(value)}
    return values
