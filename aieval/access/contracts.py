"""Public request, inspection and receipt types. These know nothing about a particular task."""

from __future__ import annotations

import json
from datetime import datetime
from hashlib import sha256
from typing import Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    NonNegativeFloat,
    SerializeAsAny,
    StrictBool,
    StrictInt,
    field_serializer,
    field_validator,
    model_validator,
)

from .options import Generation
from .registry import Effort, Frozen, OutputMode, PriceWindow

# Share the model limit across direct requests, saved presets and the CLI.
# Native agent clients do not provide this control.
DEFAULT_MAX_TOKENS = 512


class Controls(Frozen):
    # These flags express minimum requirements. Relaxing one never causes the
    # library to acquire extra tools, run a fallback or send a second request.
    no_history: StrictBool = True
    no_tools: StrictBool = True
    no_subagents: StrictBool = True
    no_retries: StrictBool = True
    no_fallback: StrictBool = True
    one_request: StrictBool = True
    identity: Literal["exact", "approved", "observe"] = "exact"


class Turn(Frozen):
    role: Literal["user", "assistant"]
    content: str = Field(repr=False)


def _output_descriptor(cls):
    if cls is str:
        return "str"
    return {"model": f"{cls.__module__}.{cls.__qualname__}", "schema": cls.model_json_schema()}


class InferenceRequest(Generation):
    route_id: str = Field(min_length=1)
    strict_text_only: StrictBool = False
    instructions: str = Field(default="", repr=False)
    input: str = Field(min_length=1, repr=False)
    # A class carries its own validation rules. Pass the class, not an instance.
    output_type: type[BaseModel | str] = str
    mode: OutputMode | None = None
    effort: Effort | None = None
    max_tokens: int | None = Field(default=DEFAULT_MAX_TOKENS, gt=0, strict=True)
    timeout: float = Field(default=120.0, gt=0, le=3600)
    temperature: float | None = Field(default=None, strict=True, ge=0, le=2)
    top_p: float | None = Field(default=None, strict=True, gt=0, le=1)
    tools: tuple[str, ...] = ()
    history: tuple[Turn, ...] = ()
    controls: Controls = Controls()
    # Optional expectations protect a request from an accidentally re-pointed alias.
    account_id: str | None = None
    provider_id: str | None = None
    model_id: str | None = None
    lane_id: str | None = None
    configuration_sha256: str | None = None

    @field_serializer("output_type", when_used="json")
    def output_descriptor(self, value):
        return _output_descriptor(value)

    @field_validator("output_type", mode="before")
    @classmethod
    def restore_output(cls, value, info):
        # Never import a type named by a record. A schema cannot reproduce validators.
        if isinstance(value, str) and value == "str":
            return str
        if isinstance(value, dict):
            model = (info.context or {}).get("output_type")
            if (
                not isinstance(model, type)
                or not issubclass(model, BaseModel)
                or value != _output_descriptor(model)
            ):
                raise ValueError("Bind the original output model through validation context")
            return model
        return value

    @model_validator(mode="after")
    def validate_shape(self):
        if not self.input.strip() or self.output_type is BaseModel:
            raise ValueError("Supply input and a concrete output type")
        if self.output_type is not str and not issubclass(self.output_type, BaseModel):
            raise ValueError("Expected str or a Pydantic model class")
        if (self.output_type is str) != (self.output_mode == OutputMode.TEXT):
            raise ValueError("Text mode needs str. Structured modes need a Pydantic model.")
        return self

    @property
    def output_mode(self):
        # This default never switches to a weaker method to make a route work.
        if self.mode is not None:
            return self.mode
        return OutputMode.TEXT if self.output_type is str else OutputMode.NATIVE


class Provenance(Frozen):
    # Missing in historical receipts. Never backfill using current source.
    connector_sha256: str | None = None
    routing_sha256: str | None = None
    pricing_sha256: str | None = None
    libraries: tuple[tuple[str, str], ...] = ()

    def provenance(self):
        return self.model_dump(mode="json", include=set(Provenance.model_fields))


class Inspection(Provenance):
    # The original bytes are authoritative. Each .payload access produces a
    # fresh object, so editing a displayed dictionary cannot alter the evidence.
    route_id: str
    account_id: str
    provider: str
    lane: str
    deployment: str
    model: str
    configured_model: str
    endpoint: str | None
    mode: OutputMode
    effort: Effort | None
    max_tokens: int | None
    timeout: float
    temperature: float | None
    top_p: float | None
    controls: Controls
    visibility: Literal["exact_http_body", "reconstructed_cli"]
    configuration_sha256: str
    instructions: str = Field(repr=False)
    input: str = Field(repr=False)
    history: tuple[Turn, ...] = Field(repr=False)
    tools: tuple[str, ...]
    output_schema_json: str | None = Field(repr=False)
    raw_body: bytes | None = Field(repr=False)
    cli_arguments: tuple[str, ...] = Field(default=(), repr=False)
    cli_stdin: str | None = Field(default=None, repr=False)
    settings_json: str = "{}"

    @property
    def payload(self):
        return json.loads(self.raw_body) if self.raw_body is not None else None

    @property
    def request_sha256(self):
        return sha256(self.raw_body).hexdigest() if self.raw_body is not None else None

    @property
    def request_bytes(self):
        return len(self.raw_body) if self.raw_body is not None else None

    @property
    def source_sha256(self):
        # Hash the original text separately. Different schemas and parameters
        # can produce different payloads from this same source.
        return sha256(self.input.encode()).hexdigest()

    def byte_counts(self):
        # Measure exact total and independent components. Component sizes are
        # UTF-8 text sizes before JSON escaping. They need not add up to the
        # wire size, especially if an SDK rewrites or embeds a schema.
        return {
            "serialized_body": self.request_bytes,
            "input_text": len(self.input.encode()),
            "instructions_text": len(self.instructions.encode()),
            "history_text": sum(len(turn.content.encode()) for turn in self.history),
            "source_schema": len(self.output_schema_json.encode())
            if self.output_schema_json
            else None,
        }

    @property
    def fingerprint(self):
        # Include account, contract, endpoint, controls and bytes in the approval
        # binding. Equal user text alone is insufficient for authorizing a send.
        return sha256(self.model_dump_json().encode()).hexdigest()


class Identity(Frozen):
    selected_alias: str
    model_id: str
    configured_model: str
    deployment: str
    provider: str
    lane: str
    account: str
    requested_model: str | None
    reported_model: str | None
    provider_response_id: str | None
    upstream: str | None = None


class Verification(Frozen):
    status: Literal["exact", "approved", "mismatch", "unavailable"]
    policy: Literal["exact", "approved", "observe"]
    accepted: bool

    @property
    def identity_verified(self):
        # This verifies consistency of observable identifiers only.
        return self.status in ("exact", "approved")


class Response(Frozen):
    # Capture the user-visible answer as returned, independent of any mutable
    # lists on the validated output instance. Never retain authentication headers.
    text: str | None = Field(repr=False)
    status_code: int | None
    finish_reason: str | None
    reported_effort: str | None = Field(
        default=None, validation_alias=AliasChoices("reported_effort", "applied_effort")
    )
    temperature: float | None = None
    top_p: float | None = None
    reported_max_tokens: StrictInt | None = Field(
        default=None, validation_alias=AliasChoices("reported_max_tokens", "applied_max_tokens")
    )
    body_sha256: str | None = None

    @property
    def applied_effort(self):
        """Legacy spelling. This is a provider report only."""
        return self.reported_effort

    @property
    def applied_max_tokens(self):
        return self.reported_max_tokens


class Usage(Frozen):
    input_tokens: StrictInt | None = Field(default=None, ge=0, le=2**63 - 1)
    output_tokens: StrictInt | None = Field(default=None, ge=0, le=2**63 - 1)
    cached_tokens: StrictInt | None = Field(default=None, ge=0, le=2**63 - 1)
    cache_write_tokens: StrictInt | None = Field(default=None, ge=0, le=2**63 - 1)
    reasoning_tokens: StrictInt | None = Field(default=None, ge=0, le=2**63 - 1)
    total_tokens: StrictInt | None = Field(default=None, ge=0, le=2**63 - 1)


class Cost(Frozen):
    billing: str
    price: PriceWindow | None
    estimated_usd: NonNegativeFloat | None = None
    reported_usd: NonNegativeFloat | None = None


class Timing(Frozen):
    started: datetime
    ended: datetime
    seconds: NonNegativeFloat


class Activity(Frozen):
    origin: Literal["simulated", "live"]
    attempts: int
    retries: int
    # These are observations made by our client, not a claim about provider internals.
    client_tool_calls: int = 0
    client_subagents: int = 0
    reported_tools: tuple[str, ...] | None = None


class AuditRecord(Provenance):
    # All children of this record are immutable. A request and a response can
    # contain sensitive text, so the audit summary retains only their digests.
    # No write, publication or keyring access happens when building this object.
    version: Literal[1] = 1
    configuration_sha256: str
    request_sha256: str | None
    request_bytes: int | None
    response_sha256: str | None
    endpoint: str | None
    identity: Identity
    mode: OutputMode
    requested_effort: Effort | None
    reported_effort: str | None = Field(
        validation_alias=AliasChoices("reported_effort", "applied_effort")
    )
    finish_reason: str | None
    status_code: int | None
    usage: Usage
    cost: Cost
    timing: Timing
    activity: Activity
    verification: Verification
    warnings: tuple[str, ...]
    error: str | None

    @property
    def applied_effort(self):
        return self.reported_effort


class Result(Frozen):
    output: SerializeAsAny[BaseModel] | str | None = Field(repr=False)
    identity: Identity
    request: Inspection
    response: Response
    usage: Usage
    cost: Cost
    timing: Timing
    activity: Activity
    verification: Verification
    warnings: tuple[str, ...] = ()
    error: str | None = None

    @property
    def ok(self):
        return self.error is None and self.output is not None

    def audit(self) -> AuditRecord:
        # The application owns its parsed result, which may contain mutable lists.
        # Snapshot only the observed metadata. Editing output later changes none of it.
        return AuditRecord(
            **self.request.provenance(),
            configuration_sha256=self.request.configuration_sha256,
            request_sha256=self.request.request_sha256,
            request_bytes=self.request.request_bytes,
            response_sha256=self.response.body_sha256,
            endpoint=self.request.endpoint,
            identity=self.identity,
            mode=self.request.mode,
            requested_effort=self.request.effort,
            reported_effort=self.response.reported_effort,
            finish_reason=self.response.finish_reason,
            status_code=self.response.status_code,
            usage=self.usage,
            cost=self.cost,
            timing=self.timing,
            activity=self.activity,
            verification=self.verification,
            warnings=self.warnings,
            error=self.error,
        )

    def require_output(self):
        # Consumers must never mistake a failed or mismatched call for a success.
        if not self.ok:
            raise ValueError(self.error or "No usable output")
        return self.output
