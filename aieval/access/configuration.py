"""Versioned route settings, private presets and machine-readable configuration help."""

import json
import re
import tomllib
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, TypeAdapter, create_model

from ..diagnostics import operation
from .agents import AgentRequest
from .connector import Connector
from .contracts import InferenceRequest
from .errors import Refused
from .guard import check_text
from .inventory import read_inventory
from .ledger import label
from .options import mapping, native_options
from .registry import Frozen, _unique
from .traffic import _private as require_private

TYPES = {"string": str, "integer": int, "boolean": bool, "number": float}
DOCS = {
    "openai": "https://developers.openai.com/api/docs/guides/reasoning",
    "google": "https://aistudio.google.com/api-reference/generate-content",
    "anthropic": "https://platform.claude.com/docs/en/build-with-claude/working-with-messages",
    "local": "https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md",
    "claude": "https://code.claude.com/docs/en/cli-reference",
    "codex": "https://developers.openai.com/codex/cli/reference",
    "groq": "https://console.groq.com/docs/api-reference",
    "mistral": "https://docs.mistral.ai/api/endpoint/chat",
    "openrouter": "https://openrouter.ai/docs/api/reference/parameters",
    "deepseek": "https://api-docs.deepseek.com/api/create-chat-completion/",
    "moonshotai": "https://platform.kimi.ai/docs/api/chat",
}


@operation(
    "offline parameters",
    batch=True,
    summary=lambda r: dict(options=len(r["options"]), unavailable=len(r["unavailable"])),
)
def parameters(route):
    inventory = read_inventory()
    name = route.lane.program.executable if route.lane.program else route.provider.id
    source = inventory["surfaces"].get(name, {})
    agent = bool(route.lane.program)
    cls = AgentRequest if agent else InferenceRequest
    fields = mapping(route)
    if route.protocol != "unavailable":
        fields["timeout"] = "client"
        if route.isolated:
            fields["strict_text_only"] = "preflight"
        if not agent:
            fields.update(
                mode="output adapter", identity="identity policy", output_fields="Pydantic schema"
            )
            if route.protocol in ("google", "messages", "chat"):
                fields["history"] = "messages" if route.protocol != "google" else "contents"
    rows = {}
    for key, wire in fields.items():
        if key in cls.model_fields:
            field = cls.model_fields[key]
            info = TypeAdapter(field.rebuild_annotation()).json_schema()
            info.pop("$defs", None)
            if "anyOf" in info:
                info = info["anyOf"][0]
            if "$ref" in info:
                info = {"type": "string"}
            info["default"] = field.default
        else:
            info = {"type": "object", "default": None}
        if key == "identity":
            info = dict(type="string", enum=["exact", "approved", "observe"], default="exact")
        if key == "mode":
            info = dict(type="string", enum=list(route.modes), default="text")
        if key == "effort":
            info["enum"] = list(route.efforts)
        if key == "reasoning_summary" and not agent:
            info["enum"] = ["auto", "concise", "detailed"]
        if key == "temperature" and name == "anthropic":
            info["maximum"] = 1
        if key == "max_tokens":
            info.update(
                cli_default=info["default"],
                managed_maximum=8192 if route.kind == "remote_api" else None,
            )
        if key == "history":
            info.update(default=[], items={"role": ["user", "assistant"], "content": "string"})
        rows[key] = dict(native=wire, **info)
    unavailable = {}
    if route.protocol != "unavailable":
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "effort",
            "seed",
            "stop_sequences",
            "verbosity",
            "reasoning_summary",
            "history",
            "max_tokens",
            "strict_text_only",
            "instructions",
        ):
            if key not in rows:
                reason = "unsupported or unverified"
                if key in ("temperature", "top_p", "top_k") and not agent:
                    if name == "google":
                        reason = "ignored by provider"
                    if name == "anthropic":
                        reason = "unsupported by provider"
                unavailable[key] = reason
    fixed = {
        "stream",
        "store",
        "model",
        "messages",
        "input",
        "contents",
        "tools",
        "tool_choice",
        "provider",
    }
    if name == "local":
        fixed = {
            "--alias",
            "--model",
            "--host",
            "--port",
            "--no-webui",
            "--threads",
            "--threads-batch",
            "--ctx-size",
            "--parallel",
            "--no-cache-prompt",
            "--seed",
        }
    if agent:
        fixed.update(dict(route.lane.program.arguments)["none"])
        fixed.update(
            {"--model", "--json", "--color"}
            if name == "codex"
            else {"--model", "--output-format", "--print", "--verbose", "--settings"}
        )
    upstream = {}
    for key, shape in source.get("fields", {}).items():
        matches = [k for k, v in fields.items() if v == key or v.startswith(key + ".")]
        upstream[key] = dict(
            type=shape,
            status="mapped" if matches else "managed" if key in fixed else "unexposed",
            options=matches,
        )
    rules = ["Selectors are route-specific. Omitted sampling values use provider defaults."]
    if name == "anthropic" and route.deployment.temperature:
        rules.append("Select at most one of temperature and top_p.")
    if name == "claude":
        rules.append("System instructions appear in the native process argument list.")
    if name == "codex":
        rules.append("Instructions are prepended to stdin as user text.")
    if "min_tokens" in fields:
        rules.append("min_tokens must not exceed max_tokens.")
    if not agent:
        rules.append(
            "Supply output_fields for structured modes. History requires explicit consent in Python."
        )
    return dict(
        version=1,
        route=route.id,
        model=route.remote_model_id,
        lane=route.lane.id,
        source=source.get("source"),
        documentation=DOCS.get(name),
        reviewed=inventory["reviewed"],
        client_version=source.get("version"),
        options=rows,
        unavailable=unavailable,
        constraints=rules,
        inventory=upstream,
    )


def output_type(fields):
    if (
        not isinstance(fields, dict)
        or not 1 <= len(fields) <= 32
        or any(
            not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,63}", k)
            or k.startswith("model_")
            or t not in TYPES
            for k, t in fields.items()
        )
    ):
        raise Refused("Expected 1–32 named fields of type string, integer, boolean or number")
    return create_model(
        "Answer",
        __config__=ConfigDict(extra="forbid", strict=True),
        **{k: (TYPES[t], ...) for k, t in fields.items()},
    )


def normalized(route, settings, native):
    opts = native_options(route, native)
    if opts.keys() & settings.keys():
        raise Refused("Duplicate native and unified settings")
    opts.update(settings)
    allowed = set(mapping(route)) | {"timeout", "strict_text_only"}
    if not route.lane.program:
        allowed.update(["identity", "mode", "output_fields", "history"])
    if opts.keys() - allowed or any(v is None for v in opts.values()):
        raise Refused("Unsupported or null setting. Check parameters for this route.")
    if route.lane.program:
        return opts
    if "output_fields" in opts:
        opts["output_type"] = output_type(opts.pop("output_fields"))
        if "mode" not in opts:
            opts["mode"] = "native" if "native" in route.modes else "prompted"
    opts["controls"] = dict(
        no_history="history" not in opts,
        no_tools=opts.get("mode") != "tool",
        identity=opts.pop("identity", "exact"),
    )
    return opts


class Preset(Frozen):
    version: Literal[1]
    route: str
    settings: dict = Field(default_factory=dict, repr=False)
    native: dict = Field(default_factory=dict, repr=False)
    registry_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")

    def options(self, access):
        if self.registry_sha256 and self.registry_sha256 != access.registry.configuration_sha256:
            raise Refused("Preset registry changed. Review the configuration.")
        return normalized(access.registry.resolve(self.route), self.settings, self.native)

    def request(self, access, prompt):
        return access.request(self.route, prompt, **self.options(access))

    @operation(
        "offline preset validation",
        batch=True,
        summary=lambda p: dict(max_tokens=p.max_tokens, timeout_s=p.timeout),
    )
    async def validate(self, access):
        request = self.request(access, "Offline configuration check")
        return await Connector(access.registry).preview(request)

    @property
    def digest(self):
        return sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    @operation("offline save preset")
    def save(self, access, name):
        self.request(access, "Offline preset check")
        target = access.folder / "presets" / (label(name) + ".json")
        # mkdir(parents=True) does not apply the mode to intermediate directories.
        access.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        require_private(access.folder, directory=True)
        target.parent.mkdir(mode=0o700, exist_ok=True)
        require_private(target.parent, directory=True)
        data = self.model_dump_json(indent=2)
        check_text(data, "preset")
        if len(data.encode()) >= 131072:
            raise Refused("Oversized preset")
        with open(target, "x", opener=_private) as f:
            f.write(data + "\n")
        return target


def _private(path, flags):
    import os

    return os.open(path, flags, 0o600)


@operation("offline load preset")
def load_preset(access, ref):
    if str(ref).startswith("@"):
        path = access.folder / "presets" / (label(str(ref)[1:]) + ".json")
        if path.exists() or path.is_symlink():
            require_private(access.folder, directory=True)
            require_private(path.parent, directory=True)
            require_private(path, directory=False)
    else:
        path = Path(ref)
    if not path.is_file() or path.stat().st_size > 131072:
        raise Refused("Missing or oversized preset")
    text = path.read_text()
    data = (
        tomllib.loads(text)
        if path.suffix == ".toml"
        else json.loads(text, object_pairs_hook=_unique)
    )
    check_text(json.dumps(data), "preset")
    return Preset.model_validate(data)


@operation("offline compare presets", summary=lambda r: dict(differences=len(r)))
def compare(left, right):
    a, b = parameters(left)["options"], parameters(right)["options"]
    return {
        k: {left.id: a.get(k), right.id: b.get(k)}
        for k in sorted(set(a) | set(b))
        if a.get(k) != b.get(k)
    }
