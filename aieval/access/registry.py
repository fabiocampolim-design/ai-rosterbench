# SPDX-License-Identifier: Apache-2.0
"""Shared model and route definitions. Loading this catalog performs only local file reads."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, StrictBool

from ..diagnostics import operation

ROOT = Path(__file__).resolve().parent


# One vocabulary for the notebook, catalog and worker. None means "omit effort".
class Effort(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class Frozen(BaseModel):
    # Tuples and frozen nested records keep shared values immutable all the way down.
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Capabilities(Frozen):
    efforts: tuple[Effort, ...]
    shows_tool_use: StrictBool
    shows_model: StrictBool
    shows_finish_reason: StrictBool
    tools_left: tuple[str, ...] | Literal["unknown"]
    fails_closed: tuple[str, ...] = ()
    subagents: Literal["impossible", "possible", "unknown"]

    def no_tools(self):
        # "checked" means a violation might be seen afterwards. It is insufficient here.
        if self.tools_left == () and self.subagents == "impossible":
            return "proven"
        return "checked" if self.shows_tool_use else "unsure"

    def narrow(self, changes):
        # Revalidate overrides. model_copy(update=...) alone would skip validation.
        if not isinstance(changes, dict):
            raise TypeError("Expected a capability table")
        if not changes:
            return self
        new = Capabilities.model_validate(self.model_dump() | changes)
        risk = ("impossible", "possible", "unknown")
        reports = ("shows_tool_use", "shows_model", "shows_finish_reason")
        if (
            set(new.efforts) - set(self.efforts)
            or any(getattr(new, k) and not getattr(self, k) for k in reports)
            or set(new.fails_closed) - set(self.fails_closed)
            or risk.index(new.subagents) < risk.index(self.subagents)
            or (
                new.tools_left != "unknown"
                and (self.tools_left == "unknown" or set(self.tools_left) - set(new.tools_left))
            )
        ):
            raise ValueError("A route cannot widen lane capabilities")
        return new


class Program(Frozen):
    # CLI launch settings are separate from HTTP transport configuration.
    executable: str
    arguments: tuple[tuple[str, tuple[str, ...]], ...]
    env_set: tuple[tuple[str, str], ...]
    env_remove: tuple[str, ...]
    price_list: str | None = None


class ToolPolicy(Frozen):
    answer_tools: tuple[str, ...] = ()
    subagent_tools: tuple[str, ...] = ()
    web_tools: tuple[str, ...] = ()
    file_tools: tuple[str, ...] = ()


class Lane(Frozen):
    id: str
    driver: Literal["pydantic-ai", "codex-exec", "claude-code", "llama.cpp"]
    credentials: Literal["keyring", "cli-login", "none"]
    checked: str
    program: Program | None
    tools: ToolPolicy
    can: Capabilities
    source_sha256: str


class PriceWindow(Frozen):
    model: str
    per_mtok: tuple[NonNegativeFloat, NonNegativeFloat]
    valid_from: date | None = None
    valid_until: date | None = None
    source: str = ""

    def applies(self, model, day):
        return self.model == model and (self.valid_from or date.min) <= day <= (
            self.valid_until or date.max
        )


# Provenance describes bytes and where they came from. The path alone does not
# establish which version was used. Both fields travel with a registry snapshot.
class Source(Frozen):
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Developer(Frozen):
    id: str


class Model(Frozen):
    id: str
    developer: Developer
    best_for: str = ""
    quality_tier: int | None = Field(default=None, ge=1, le=5)
    cost_tier: int | None = Field(default=None, ge=1, le=5)


class Provider(Frozen):
    id: str
    kind: Literal["local", "direct", "gateway"]


class Transport(Frozen):
    # A lane describes HOW we connect. A transport describes the protocol and
    # destination for a particular provider. CLI programs carry no HTTP URL.
    protocol: Literal["responses", "messages", "chat", "google", "loopback", "cli", "unavailable"]
    endpoint: str | None = None


class CredentialRef(Frozen):
    # These are lookup coordinates only. There is no slot for the secret value.
    id: str
    provider: Provider
    service: Literal["rosterbench", "aieval"]
    username: str = Field(min_length=1, repr=False)


class Account(Frozen):
    id: str
    provider: Provider
    billing: Literal["per-token", "plan", "local"]
    credential: CredentialRef | None = None
    terms: tuple[str, ...] = ()
    terms_read: str = ""
    note: str = ""
    prices: tuple[PriceWindow, ...] = ()

    def price_on(self, model: str, day: date):
        # Preserve the original connector's last-matching-window rule for dated promotions.
        return next((p for p in reversed(self.prices) if p.applies(model, day)), None)


class Deployment(Frozen):
    # The same developer's model can have different IDs at different providers.
    id: str
    model: Model
    provider: Provider
    remote_model_id: str = Field(pattern=r"^[A-Za-z0-9_.:/+~-]+$")
    efforts: tuple[Effort, ...] = ()
    temperature: StrictBool = False
    top_p: StrictBool = False


class OutputMode(StrEnum):
    TEXT = "text"
    NATIVE = "native"
    PROMPTED = "prompted"
    TOOL = "tool"


class AccessKind(StrEnum):
    REMOTE_API = "remote_api"
    LOCAL_MODEL = "local_model"
    AGENT_CLI = "agent_cli"


class Route(Frozen):
    # Only IDs in the input files. After resolution, these are shared objects.
    id: str
    deployment: Deployment
    account: Account
    lane: Lane
    transport: Transport
    caps: Capabilities
    approved_reports: tuple[str, ...] = ()
    note: str = ""
    best_for: str = ""

    @property
    def model(self):
        return self.deployment.model

    @property
    def provider(self):
        return self.deployment.provider

    @property
    def remote_model_id(self):
        return self.deployment.remote_model_id

    @property
    def kind(self) -> AccessKind:
        if self.lane.program:
            return AccessKind.AGENT_CLI
        if self.protocol == "loopback":
            return AccessKind.LOCAL_MODEL
        return AccessKind.REMOTE_API

    @property
    def configured_model(self):
        # Keep the provider prefix for matching the original connector's account pricing keys.
        prefix = self.provider.id + ":" if self.account.billing == "per-token" else ""
        return prefix + self.remote_model_id

    @property
    def protocol(self):
        return self.transport.protocol

    @property
    def efforts(self):
        # Lane declarations are an upper bound. Intersect with adapter support.
        if self.lane.program:
            return self.caps.efforts
        return tuple(e for e in self.deployment.efforts if e in self.caps.efforts)

    @property
    def modes(self):
        # Explicit opt-in to prompted JSON is required on non-native transports.
        if self.protocol in ("unavailable", "cli"):
            return ()
        if self.protocol == "responses":
            return (OutputMode.TEXT, OutputMode.NATIVE, OutputMode.PROMPTED, OutputMode.TOOL)
        if self.protocol == "loopback":
            return (OutputMode.TEXT, OutputMode.NATIVE, OutputMode.PROMPTED)
        return (OutputMode.TEXT, OutputMode.PROMPTED)

    @property
    def isolated(self):
        return bool(
            self.modes and self.caps.no_tools() == "proven" and self.caps.subagents == "impossible"
        )

    @property
    def identity_verifiable(self):
        return bool(self.modes and self.caps.shows_model)


class Observation(Frozen):
    # Evidence concerns a named deployment or product. No assumption is made
    # about which current account could repeat a historical observation.
    date: date
    source: Source
    subject: str
    deployment: Deployment | None
    kind: Literal["listing", "screen", "panel2", "workflow"]
    listed: bool | None = None
    status: str | None = None
    reported: str | None = None
    requested_effort: str | None = None
    mode: str | None = None
    count: int | None = None
    graded: int | None = None
    passed: int | None = None
    mean_seconds: NonNegativeFloat | None = None


@dataclass(frozen=True)
class Registry:
    # MappingProxyType prevents replacing objects through public indexes.
    # Reloading files creates a fresh registry. It never rewrites a running one.
    developers: Mapping[str, Developer]
    models: Mapping[str, Model]
    providers: Mapping[str, Provider]
    credentials: Mapping[str, CredentialRef]
    accounts: Mapping[str, Account]
    lanes: Mapping[str, Lane]
    deployments: Mapping[str, Deployment]
    transports: Mapping[str, Transport]
    routes: Mapping[str, Route]
    sources: Mapping[str, Source]
    observations: tuple[Observation, ...]
    configuration_sha256: str
    routing_sha256: str
    pricing_sha256: str

    @property
    def efforts(self):
        return tuple(Effort)

    @property
    def capabilities(self):
        return tuple(dict.fromkeys(r.caps for r in self.routes.values()))

    def resolve(self, alias: str) -> Route:
        # Never fall back to a similarly named model, account or transport.
        if alias not in self.routes:
            raise ValueError(f"Unknown route {alias!r}")
        return self.routes[alias]

    def evidence(self, alias: str):
        route = self.resolve(alias)
        # A shared name is insufficient to attribute direct API results to a CLI.
        if route.lane.program:
            return ()
        return tuple(o for o in self.observations if o.deployment is route.deployment)

    @operation("offline route search", summary=lambda rows: dict(matches=len(rows)), batch=True)
    def find_routes(
        self,
        *,
        kind=None,
        model=None,
        developer=None,
        provider=None,
        account=None,
        lane=None,
        deployment=None,
        protocol=None,
        structured_output=None,
        tools_disabled=None,
        identity_verifiable=None,
        effort=None,
        mode=None,
    ):
        # Small catalogs benefit from a readable linear filter. Exact resolution
        # and entity lookup are constant-time dictionary operations.
        # A schema-return tool still counts as an offered tool. Exclude that
        # combination instead of presenting it as compatible with pure inference.
        if tools_disabled and mode == OutputMode.TOOL:
            return ()

        def matches(r):
            return (
                all(
                    want is None or want == actual
                    for want, actual in (
                        (kind, r.kind),
                        (model, r.model.id),
                        (developer, r.model.developer.id),
                        (provider, r.provider.id),
                        (account, r.account.id),
                        (lane, r.lane.id),
                        (deployment, r.deployment.id),
                        (protocol, r.protocol),
                        (structured_output, any(m != OutputMode.TEXT for m in r.modes)),
                        (tools_disabled, r.isolated),
                        (identity_verifiable, r.identity_verifiable),
                    )
                )
                and (effort is None or Effort(effort) in r.efforts)
                and (
                    mode is None
                    or OutputMode(mode) in r.modes
                    or (r.lane.program and mode == OutputMode.TEXT)
                )
            )

        return tuple(r for r in self.routes.values() if matches(r))

    find = find_routes


def _unique(pairs):
    # Ordinary json.loads silently takes the last duplicate. That could redirect an alias.
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated catalog key {key!r}")
        result[key] = value
    return result


@operation(
    "offline registry",
    summary=lambda r: dict(routes=len(r.routes), models=len(r.models)),
    batch=True,
)
def load_registry(
    personal: Path | None = None,
    *,
    desktop: Mapping[str, str] | None = None,
    local_port: int | None = None,
    root: Path = ROOT,
    rates: Mapping[str, dict] | None = None,
) -> Registry:
    """Resolve the packaged catalog, or a complete private profile supplied by the caller.

    desktop maps a packaged API account ID to one explicit keyring service.
    No lookup occurs here. A custom profile supplies its own bindings.
    """
    if personal is not None and desktop is not None:
        raise ValueError("Choose one source of account bindings")
    if desktop is not None and not isinstance(desktop, Mapping):
        raise ValueError("Expected a desktop table")
    if rates is not None and (
        not isinstance(rates, Mapping)
        or not all(isinstance(value, Mapping) for value in rates.values())
    ):
        raise ValueError("Expected a table of rates")
    # The general catalog can be shared. Account and route configuration stays
    # in a separate private file, selected explicitly at initialization.
    personal = personal or root / "data/routes.json"
    paths = {
        "knowledge": root / "data/knowledge.json",
        "accounts": personal,
        "lanes": root / "lanes.toml",
        "history": root / "data/observations-v1.json",
        "provenance": root / "data/sources-v1.json",
    }
    raw = {k: path.read_bytes() for k, path in paths.items()}
    if local_port is not None:
        if type(local_port) is not int or not 1 <= local_port <= 65535:
            raise ValueError("Expected a loopback port in 1..65535")
        catalog = json.loads(raw["knowledge"], object_pairs_hook=_unique)
        catalog["transports"]["local"]["endpoint"] = (
            f"http://127.0.0.1:{local_port}/v1/chat/completions"
        )
        raw["knowledge"] = json.dumps(catalog, sort_keys=True).encode()
    if desktop:
        profiles = json.loads(raw["accounts"], object_pairs_hook=_unique)
        for key, service in desktop.items():
            account = profiles["accounts"][key]
            if account["billing"] != "per-token" or service not in (
                "rosterbench",
                "aieval",
            ):
                raise ValueError("Expected an API account and one desktop service")
            ref = "desktop-" + key
            profiles["credentials"][ref] = {
                "provider": account["provider"],
                "service": service,
                "username": account["provider"],
            }
            account["credential"] = ref
        raw["accounts"] = json.dumps(profiles, sort_keys=True).encode()
    if rates:
        profiles = json.loads(raw["accounts"], object_pairs_hook=_unique)
        general = json.loads(raw["knowledge"], object_pairs_hook=_unique)
        for alias, values in sorted(rates.items()):
            entry = profiles["routes"][alias]
            account = profiles["accounts"][entry["account"]]
            remote = general["deployments"][entry["deployment"]]["remote_model_id"]
            window = PriceWindow(model=f"{account['provider']}:{remote}", **values)
            if (
                account["billing"] != "per-token"
                or not window.valid_from
                or not window.valid_until
                or not window.source.startswith("https://")
            ):
                raise ValueError("Expected a dated API rate with an HTTPS source")
            account.setdefault("prices", []).append(window.model_dump(mode="json"))
        raw["accounts"] = json.dumps(profiles, sort_keys=True).encode()
    # Hash effective configuration, including explicit in-memory settings.
    # No date, path or random process state affects this fingerprint.
    hashes = {k: sha256(b).hexdigest() for k, b in raw.items()}
    digest = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    general, private, history, origins = (
        json.loads(raw[k], object_pairs_hook=_unique)
        for k in ("knowledge", "accounts", "history", "provenance")
    )
    # These diagnostic identities supplement the full configuration binding.
    # Canonicalize JSON so an equivalent local port or reformatting preserves routing.
    if not isinstance(private, dict) or any(
        not isinstance(private.get(key), dict)
        or not all(isinstance(item, dict) for item in private[key].values())
        for key in ("credentials", "accounts", "routes")
    ):
        raise ValueError("Expected account, credential and route mappings")
    accounts = {k: dict(v) for k, v in private["accounts"].items()}
    prices = {k: a.pop("prices", []) for k, a in accounts.items()}
    routing = [general, private | {"accounts": accounts}, hashes["lanes"]]
    routing_digest = sha256(json.dumps(routing, sort_keys=True).encode()).hexdigest()
    price_digest = sha256(json.dumps(prices, sort_keys=True).encode()).hexdigest()
    sources = {k: Source(**v) for k, v in origins.items()}
    for k, path in paths.items():
        sources["snapshot/" + k] = Source(path=path.name, sha256=hashes[k])
    spec = tomllib.loads(raw["lanes"].decode())
    if (
        set(general) != {"developers", "models", "providers", "deployments", "transports"}
        or set(private) != {"credentials", "accounts", "routes"}
        or set(spec) - {"lanes", "env_remove"}
    ):
        raise ValueError("Unexpected registry section")
    facts = raw["lanes"]
    # Intern identical immutable capability records within this snapshot.
    pool, lanes, billing = {}, {}, {}
    for name, row in spec["lanes"].items():
        args = row.pop("args")
        if "none" not in args:
            raise ValueError("No isolated reach defined")
        billing[name] = row.pop("billing")
        policy = ToolPolicy(**{k: row.pop(k) for k in ToolPolicy.model_fields if k in row})
        caps = Capabilities(**row.pop("can"))
        program = None
        if "program" in row:
            program = Program(
                executable=row.pop("program"),
                arguments=tuple(args.items()),
                env_set=tuple(row.pop("env_set", {}).items()),
                env_remove=row.pop("env_remove", spec["env_remove"]),
                price_list=row.pop("price_list", None),
            )
        elif args != {"none": []}:
            raise ValueError("API lane cannot supply executable flags")
        lanes[name] = Lane(
            id=name,
            can=pool.setdefault(caps, caps),
            tools=policy,
            program=program,
            source_sha256=sha256(facts).hexdigest(),
            **row,
        )

    # Resolve references from leaves to roots. A missing dictionary key fails
    # loading before any credential is fetched or transport is constructed.
    developers = {k: Developer(id=k) for k in general["developers"]}
    if len(developers) != len(general["developers"]):
        raise ValueError("Duplicate developer")
    providers = {k: Provider(id=k, **v) for k, v in general["providers"].items()}
    models = {
        k: Model(id=k, developer=developers[v.pop("developer")], **v)
        for k, v in general["models"].items()
    }
    transports = {k: Transport(**v) for k, v in general["transports"].items()}
    if not transports.keys() <= providers.keys():
        raise ValueError("A transport names an unknown provider")
    cli, unavailable = Transport(protocol="cli"), Transport(protocol="unavailable")
    deployments = {}
    for k, v in general["deployments"].items():
        deployment = Deployment(
            id=k, model=models[v.pop("model")], provider=providers[v.pop("provider")], **v
        )
        if ".." in deployment.remote_model_id:
            raise ValueError("Invalid deployment name")
        deployments[k] = deployment

    credentials = {
        k: CredentialRef(id=k, provider=providers[v.pop("provider")], **v)
        for k, v in private["credentials"].items()
    }
    accounts = {}
    for k, v in private["accounts"].items():
        provider = providers[v.pop("provider")]
        ref = credentials[v.pop("credential")] if "credential" in v else None
        account = Account(id=k, provider=provider, credential=ref, **v)
        if ref and (ref.provider is not provider or account.billing != "per-token"):
            raise ValueError("Credential reference belongs to a different provider or billing path")
        if any((w.valid_from or date.min) > (w.valid_until or date.max) for w in account.prices):
            raise ValueError("Reversed price window")
        accounts[k] = account

    routes = {}
    for alias, v in private["routes"].items():
        dep = deployments[v.pop("deployment")]
        account = accounts[v.pop("account")]
        lane = lanes[v.pop("lane")]
        if dep.provider is not account.provider or billing[lane.id] != account.billing:
            raise ValueError("Deployment, account and lane disagree")
        transport = cli if lane.program else transports.get(dep.provider.id, unavailable)
        expected = {"plan": "cli-login", "per-token": "keyring", "local": "none"}[account.billing]
        if (
            lane.credentials != expected
            or (account.billing == "plan") != bool(lane.program)
            or (account.billing == "local") != (transport.protocol == "loopback")
            or (lane.program and lane.program.price_list != account.provider.id)
        ):
            raise ValueError("Incompatible access path")
        caps = lane.can.narrow(v.pop("can", {}))
        v.setdefault("best_for", dep.model.best_for)
        routes[alias] = Route(
            id=alias,
            deployment=dep,
            account=account,
            lane=lane,
            transport=transport,
            caps=pool.setdefault(caps, caps),
            **v,
        )
    observations = []
    for item in history:
        key = item.pop("deployment")
        observations.append(
            Observation(
                source=sources[item.pop("source")],
                deployment=deployments[key] if key else None,
                **item,
            )
        )
    indexes = (
        developers,
        models,
        providers,
        credentials,
        accounts,
        lanes,
        deployments,
        transports,
        routes,
        sources,
    )
    return Registry(
        *(MappingProxyType(d) for d in indexes),
        tuple(observations),
        digest,
        routing_digest,
        price_digest,
    )
