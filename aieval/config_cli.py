"""Configuration commands use the same validation and route options as Python."""

import asyncio
import json
import sys

ACTIONS = (
    "probe-stop",
    "parameters",
    "inventory",
    "configure",
    "validate",
    "compare-config",
    "presets",
    "drift",
    "verify",
    "tools",
    "workflow",
    "tool-history",
)


def add_commands(actions):
    probe = actions.add_parser("probe-stop", help="preview paired stop-sequence checks offline")
    probe.add_argument("route")
    probe.add_argument("--pairs", type=int, default=4)
    mode = probe.add_mutually_exclusive_group()
    mode.add_argument("--simulate", choices=("obey", "ignore", "wrong"))
    mode.add_argument("--live", action="store_true", help="review each real request interactively")
    probe.add_argument("--budget")
    probe.add_argument("--id")
    probe.add_argument("--port", type=int, help="existing loopback server")
    actions.add_parser(
        "inventory", help="list versioned source inventories, including unattached clients"
    ).add_argument("source", nargs="?")
    sub = actions.add_parser("verify", help="exercise managed settings and native mappings offline")
    sub.add_argument("alias", nargs="?")
    sub = actions.add_parser("workflow", help="interactive tool loop with approval for each action")
    sub.add_argument("route")
    sub.add_argument("--policy", required=True, help="ToolPermissions JSON file")
    sub.add_argument("--budget", required=True)
    sub.add_argument("--id", required=True)
    sub.add_argument("--port", type=int)
    add_options(sub)
    actions.add_parser("tool-history", help="inspect tool receipts").add_argument("--budget")
    for name in ("parameters", "tools", "configure", "compare-config"):
        sub = actions.add_parser(
            name,
            help={
                "parameters": "list route controls and native inventory",
                "tools": "show tool permissions and limits",
                "configure": "build an offline preset",
                "compare-config": "compare route capabilities",
            }[name],
        )
        sub.add_argument("route")
        if name == "compare-config":
            sub.add_argument("other")
        if name == "tools":
            sub.add_argument("--policy", help="inspect a workflow policy offline")
        if name == "parameters":
            sub.add_argument("--json", action="store_true")
            sub.add_argument(
                "--all",
                action="store_true",
                help="include native fields outside the managed options",
            )
        if name == "configure":
            add_options(sub)
            sub.add_argument("--save", help="create a private named preset without overwriting")
            sub.add_argument("--pin", action="store_true", help="require an exact registry match")
    actions.add_parser(
        "validate", help="validate a JSON/TOML file or @preset offline"
    ).add_argument("ref")
    sub = actions.add_parser("presets", help="list, inspect or compare saved presets")
    sub.add_argument("action", choices=("list", "show", "compare"), default="list", nargs="?")
    sub.add_argument("names", nargs="*")
    sub = actions.add_parser("drift", help="check local CLI and SDK changes against the inventory")
    sub.add_argument(
        "--online",
        action="store_true",
        help="also fetch public provider schemas without credentials",
    )


def add_options(sub):
    sub.add_argument(
        "--strict-text-only",
        action="store_true",
        default=None,
        help="require a verified text-only request before dispatch",
    )
    sub.add_argument("--preset", help="JSON/TOML file or @name")
    sub.add_argument(
        "--set", action="append", default=[], metavar="NAME=JSON", help="repeatable managed setting"
    )
    sub.add_argument(
        "--native",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help="reviewed provider option or CLI switch",
    )
    for key, kind in (
        ("effort", str),
        ("max-tokens", int),
        ("temperature", float),
        ("top-p", float),
        ("timeout", float),
        ("seed", int),
        ("top-k", int),
        ("min-p", float),
        ("presence-penalty", float),
        ("frequency-penalty", float),
        ("repetition-penalty", float),
        ("verbosity", str),
        ("reasoning-summary", str),
        ("mode", str),
        ("identity", str),
        ("instructions", str),
    ):
        sub.add_argument("--" + key, type=kind)
    sub.add_argument("--stop", dest="stop_sequences", action="append")
    sub.add_argument(
        "--fields", dest="output_fields", help="JSON object of field names and scalar types"
    )
    sub.add_argument("--history", help="JSON array of explicit user and assistant turns")


def parse_entries(entries):
    from .access.registry import _unique

    result = {}
    for entry in entries:
        k, sep, v = entry.partition("=")
        if not sep or not k or k in result:
            raise ValueError("Expected unique key=value pairs")
        try:
            result[k] = json.loads(v, object_pairs_hook=_unique)
        except json.JSONDecodeError:
            result[k] = v
    return result


def command_preset(access, args):
    from .access import Refused
    from .access.configuration import Preset, load_preset
    from .access.contracts import DEFAULT_MAX_TOKENS
    from .access.options import Generation
    from .access.registry import _unique

    settings = parse_entries(args.set)
    native = parse_entries(args.native)
    for k in (
        *Generation.model_fields,
        "strict_text_only",
        "effort",
        "max_tokens",
        "temperature",
        "top_p",
        "timeout",
        "mode",
        "identity",
        "instructions",
        "output_fields",
        "history",
    ):
        value = getattr(args, k, None)
        if value is not None:
            if k in settings:
                raise Refused("Repeated setting")
            settings[k] = (
                json.loads(value, object_pairs_hook=_unique)
                if k in ("output_fields", "history")
                else value
            )
    if args.preset:
        saved = load_preset(access, args.preset)
        if args.route != saved.route or settings or native:
            raise Refused("Use the exact preset route without additional overrides")
        return saved
    if not access.registry.resolve(args.route).lane.program and "max_tokens" not in settings:
        from .access.options import native_options

        if "max_tokens" not in native_options(access.registry.resolve(args.route), native):
            settings["max_tokens"] = DEFAULT_MAX_TOKENS
    return Preset(
        version=1,
        route=args.route,
        settings=settings,
        native=native,
        registry_sha256=access.registry.configuration_sha256
        if getattr(args, "pin", False)
        else None,
    )


def show_parameters(d, full=False):
    print(d["route"], d["lane"], d["model"], "· review", d["reviewed"])
    print("Parameter             Native field                        Type and constraints")
    for k, v in d["options"].items():
        print(f"{k:21} {v['native']:35}", json.dumps({a: b for a, b in v.items() if a != "native"}))
    for note in d["constraints"]:
        print(note)
    for k, v in d["unavailable"].items():
        print("Unavailable", k, "·", v)
    if full:
        for key, row in d["inventory"].items():
            print(f"{row['status']:12} {key:38}", row["type"])
    print("Reference", d["documentation"] or "unavailable")
    if d.get("observations"):
        print("Last live observations per parameter. Applied behavior remains unknown.")
        for key, item in d["observations"].items():
            print(
                key,
                item["checked"][:10],
                item["delivery"],
                "request accepted",
                item["accepted_request"],
                "echo",
                item["echo"],
                "· same registry" if item["same_configuration"] else "· different registry",
            )


def run(access, args):
    from .access.configuration import compare, load_preset, parameters
    from .access.inventory import drift
    from .access_cli import dump

    cmd = args.operation
    if cmd == "probe-stop":
        from .access import Refused, stop_probe

        if args.port is not None and access.registry.resolve(args.route).protocol != "loopback":
            raise Refused("Port applies to loopback only")
        if args.live and not sys.stdin.isatty():
            raise Refused("Interactive approval required")

        def confirm(quote):
            dump(quote.summary())
            dump(quote.inspection.payload)
            return input("Type send to authorize this request > ").strip() == "send"

        dump(
            asyncio.run(
                stop_probe(
                    access,
                    args.route,
                    pairs=args.pairs,
                    simulate=args.simulate,
                    budget=args.budget,
                    operation=args.id,
                    confirm=confirm if args.live else None,
                )
            )
        )
        return 0
    if cmd == "inventory":
        from .access.inventory import read_inventory

        entries = read_inventory()["surfaces"]
        if args.source:
            dump(entries[args.source])
        else:
            for name, row in sorted(entries.items()):
                print(
                    f"{name:14} {len(row['fields']):4} fields   {row['version']:24} {row['source']}"
                )
        return 0
    if cmd == "tool-history":
        dump(access.ledger.tools(args.budget))
        return 0
    if cmd == "workflow":
        return run_workflow(access, args)
    if cmd == "verify":
        from .access.verification import verify

        targets = (
            [access.registry.resolve(args.alias)] if args.alias else access.registry.routes.values()
        )
        data = asyncio.run(verify(access, targets))
        dump(data)
        return int(any(row["status"] == "failed" for row in data.values()))
    if cmd == "drift":
        result = drift(args.online)
        dump(result)
        return int(any(v["status"] in ("review", "unavailable") for v in result.values()))
    if cmd == "presets":
        if args.action == "list":
            for f in sorted((access.folder / "presets").glob("*.json")):
                print("@" + f.stem)
            return 0
        if len(args.names) != (1 if args.action == "show" else 2):
            raise ValueError("Wrong number of presets")
        profiles = [load_preset(access, "@" + n.removeprefix("@")) for n in args.names]

        def describe(p):
            plan = asyncio.run(p.validate(access))
            return dict(
                route=p.route,
                digest=p.digest,
                parameters=json.loads(plan.settings_json),
                mode=plan.mode,
                bytes=plan.byte_counts(),
                fingerprint=plan.fingerprint,
            )

        if len(profiles) == 1:
            dump(describe(profiles[0]))
        else:
            from .access.options import native_options

            def merged(p):
                return p.settings | native_options(access.registry.resolve(p.route), p.native)

            a, b = map(merged, profiles)
            dump(
                dict(
                    presets=[describe(p) for p in profiles],
                    different_settings=sorted(
                        k for k in a.keys() | b.keys() if a.get(k) != b.get(k)
                    ),
                )
            )
        return 0
    if cmd == "validate":
        preset = load_preset(access, args.ref)
        plan = asyncio.run(preset.validate(access))
        dump(
            dict(
                valid=True,
                offline=True,
                route=preset.route,
                digest=preset.digest,
                mode=plan.mode,
                parameters=json.loads(plan.settings_json),
            )
        )
        return 0
    r = access.registry.resolve(args.route)
    if cmd == "compare-config":
        dump(compare(r, access.registry.resolve(args.other)))
    elif cmd == "parameters":
        from .access.status import observed_options

        info = parameters(r)
        info["observations"] = observed_options(access, r.id)
        if args.json:
            dump(info)
        else:
            show_parameters(info, args.all)
    elif cmd == "tools":
        from .access.broker import describe_tools

        dump(describe_tools(r, read_policy(access, args.policy) if args.policy else None))
    elif cmd == "configure":
        if (
            sys.stdin.isatty()
            and not args.preset
            and not args.set
            and not args.native
            and not args.save
        ):
            show_parameters(parameters(r))
            print("Enter one setting at a time. Use name=value or an empty line to finish.")
            while value := input("Setting > ").strip():
                args.set.append(value)
            args.save = input("Private preset name or blank to discard > ").strip()
        preset = command_preset(access, args)
        plan = asyncio.run(preset.validate(access))
        if args.save:
            preset.save(access, args.save)
        dump(
            dict(
                valid=True,
                offline=True,
                saved=args.save or None,
                digest=preset.digest,
                parameters=json.loads(plan.settings_json),
                mode=plan.mode,
            )
        )
    return 0


def read_policy(access, path):
    from pathlib import Path

    from .access import ToolPermissions
    from .access.registry import _unique

    policy = ToolPermissions.model_validate(
        json.loads(Path(path).read_text(), object_pairs_hook=_unique)
    )
    if policy.delegate:
        access.registry.resolve(policy.delegate)
    return policy


def run_workflow(access, args):
    from contextlib import nullcontext

    from .access import Access, Refused, local_server, workflow
    from .access.broker import describe_tools
    from .access_cli import dump, read_usage

    if not sys.stdin.isatty():
        raise Refused("Interactive approval required. Use Python for automated review.")
    preset = command_preset(access, args)
    policy = read_policy(access, args.policy)
    route = access.registry.resolve(args.route)
    describe_tools(route, policy)
    local = route.protocol == "loopback" or (
        policy.delegate and access.registry.resolve(policy.delegate).protocol == "loopback"
    )
    if args.port is not None and not local:
        raise Refused("Port applies to loopback only")
    dump(policy.model_dump(mode="json"))
    prompt = input("Task > ")

    def confirm(q):
        dump(q.summary())
        p = q.inspection
        dump(p.payload if p.raw_body else dict(args=p.cli_arguments, stdin=p.cli_stdin))
        return input("Type send to authorize > ").strip() == "send"

    def approve(name, arguments):
        dump(dict(tool=name, arguments=arguments))
        return input("Type run to approve this tool > ").strip() == "run"

    with local_server() if local and not args.port else nullcontext() as port:
        if port:
            access = Access(access.folder, local_port=port)
        result = asyncio.run(
            workflow(
                access,
                preset,
                prompt,
                budget=args.budget,
                operation=args.id,
                permissions=policy,
                confirm_request=confirm,
                confirm_tool=approve,
                usage=read_usage,
            )
        )
        print(result)
    return 0
