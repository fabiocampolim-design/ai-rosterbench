"""Guided console and scriptable commands. Network actions require an explicit choice."""

import argparse
import asyncio
import json
import shutil
import sqlite3
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from uuid import uuid4

from . import config_cli
from .diagnostics import Parser, operation
from .diagnostics import status as report_status

FILTERS = (
    "kind",
    "developer",
    "provider",
    "model",
    "lane",
    "account",
    "protocol",
    "deployment",
    "mode",
    "effort",
)


def configure(p):
    actions = p.add_subparsers(dest="operation")
    config_cli.add_commands(actions)
    actions.add_parser(
        "surfaces", help="show known services and products, including gaps"
    ).add_argument("--json", action="store_true")
    for name in ("menu", "routes", "doctor"):
        sub = actions.add_parser(
            name,
            help={
                "menu": "interactive route picker",
                "routes": "list configured routes",
                "doctor": "check setup and saved receipts offline",
            }[name],
        )
        for field in FILTERS:
            sub.add_argument("--" + field)
        if name != "menu":
            sub.add_argument("--json", action="store_true")
    sub = actions.add_parser(
        "catalog", help="search cached provider models, including unconfigured IDs"
    )
    sub.add_argument("query", nargs="?", default="")
    sub.add_argument("--provider")
    sub.add_argument(
        "--refresh", action="store_true", help="contact all explicitly bound catalog APIs"
    )
    sub.add_argument("--json", action="store_true")
    actions.add_parser(
        "check-catalog",
        help="query one bound account without changing the saved catalog or sending inference",
    ).add_argument("account")
    sub = actions.add_parser("rates", help="print the latest rate references for manual review")
    sub.add_argument("--provider")
    sub = actions.add_parser("show", help="one route's settings, price and evidence")
    sub.add_argument("route")
    for name in ("preview", "simulate", "quote", "send", "ask"):
        sub = actions.add_parser(
            name,
            help={
                "quote": "review a live operation without sending",
                "send": "submit a reviewed operation",
                "ask": "confirm interactively before sending",
                "preview": "inspect offline",
                "simulate": "parse an offline fixture",
            }[name],
        )
        sub.add_argument("route")
        config_cli.add_options(sub)
        sub.add_argument("--port", type=int, help="use an already running local model")
        if name in ("preview", "simulate", "quote"):
            sub.add_argument("--show-payload", action="store_true")
        if name in ("quote", "send", "ask"):
            sub.add_argument("--budget", required=name != "ask")
            sub.add_argument("--id", required=name != "ask")
        if name == "send":
            sub.add_argument("--approve", required=True)
    sub = actions.add_parser(
        "budget", help="open, list or close durable spending and turn allowances"
    )
    sub.add_argument("action", choices=["open", "list", "close"], default="list", nargs="?")
    sub.add_argument("name", nargs="?")
    sub.add_argument("--usd", default="0")
    sub.add_argument("--turns", type=int, default=0)
    sub.add_argument("--allow-settlement", action="store_true", help="opt in on creation only")
    sub = actions.add_parser("settle", help="attest to an independently verified final charge")
    sub.add_argument("--budget", required=True)
    sub.add_argument("--id", required=True)
    sub.add_argument("--approval", required=True, help="original request approval fingerprint")
    sub.add_argument("--final-usd", required=True)
    sub.add_argument("--evidence-sha256", required=True, help="unique final billing line digest")
    actions.add_parser("settlements", help="read recorded final charges").add_argument("--budget")
    from .access.ledger import FINDINGS

    sub = actions.add_parser(
        "unresolved", help="list pending and uncertain requests and tools offline"
    )
    sub.add_argument("--budget")
    sub.add_argument(
        "--outstanding", action="store_true", help="only states without a final operator finding"
    )
    actions.add_parser(
        "reconciliations", help="read operator findings including superseded states"
    ).add_argument("--budget")
    for command in ("annotate", "reconcile"):
        sub = actions.add_parser(
            command, help="record operator evidence without changing reservations"
        )
        sub.add_argument("kind", choices=("request", "tool"))
        sub.add_argument("--budget", required=True)
        sub.add_argument("--id", required=True)
        sub.add_argument(
            "--finding", required=True, choices=FINDINGS if command == "annotate" else FINDINGS[1:]
        )
        if command == "reconcile":
            sub.add_argument("--evidence-sha256", required=True)
    sub = actions.add_parser(
        "audit-calls", help="verify native HTTP exchanges and CLI turns separately"
    )
    sub.add_argument("--budget")
    sub.add_argument(
        "--by-route", action="store_true", help="group counts of observed fields by route and lane"
    )
    sub = actions.add_parser("history", help="private receipts without prompts or answers")
    sub.add_argument("--budget")
    sub.add_argument("--json", action="store_true")
    sub = actions.add_parser(
        "events", help="private managed call lifecycle and runtime, offline JSON"
    )
    sub.add_argument("--budget")
    sub = actions.add_parser(
        "audit-http", help="verify private HTTP evidence offline without displaying bodies"
    )
    sub.add_argument("--budget")
    check = actions.add_parser(
        "check-events", help="inspect a saved client transcript from stdin offline"
    )
    check.add_argument("client", choices=("codex", "claude", "agy"))
    check.add_argument("--expected-model")
    sub = actions.add_parser("quota", help="contact the signed-in CLI for status only")
    sub.add_argument("client", choices=["codex", "claude"])


def dump(obj):
    print(json.dumps(obj, indent=2))


def table(rows):
    print(
        "  #  Route                     Provider     Lane         Setup            Last live result"
    )
    for i, row in enumerate(rows, 1):
        print(f"{i:3}  " + "{route:25} {provider:12} {lane:12} {setup:16} {last}".format(**row))
    print(
        f"{len(rows)} routes. Setup uses local metadata. Last result covers the recorded request only."
    )


def catalog(access, args):
    from .access.discovery import refresh
    from .access.status import snapshot

    data = refresh(access.registry, access.folder) if args.refresh else snapshot(access)
    aliases = {
        (r.account.id, r.remote_model_id): r.id for r in access.registry.find(kind="remote_api")
    }
    rows = []
    for account, item in data.items():
        if args.provider and item["provider"] != args.provider:
            continue
        if not args.json:
            print(account, item["status"], len(item["models"]), item["checked"][:10])
        for model in sorted(item["models"]):
            if args.query.lower() in model.lower():
                rows.append(dict(account=account, model=model, route=aliases.get((account, model))))
    if args.json:
        dump(rows)
    else:
        for row in rows:
            print(row["account"], row["model"], row["route"] or "(catalog only)")
        print(len(rows), "matches. Listing does not verify inference.")
        if not data:
            print("No saved catalog. Use catalog --refresh to query bound accounts.")


def limits(access):
    for row in access.ledger.balances():
        print(
            row["name"],
            "closed" if row["closed"] else "open",
            f"USD committed {row['committed_micro_usd'] / 1e6:.6f}/{row['limit_micro_usd'] / 1e6:.6f}",
            f"reserved {row['reserved_micro_usd'] / 1e6:.6f}",
            f"released {row['released_micro_usd'] / 1e6:.6f}"
            if row["allow_settlement"]
            else "fixed",
            f"turns {row['turns_reserved']}/{row['turn_limit']}",
            f"pending {row['pending']}",
        )


def choose_budget(access, route):
    limits(access)
    if route.protocol == "loopback":
        if not any(x["name"] == "local" for x in access.ledger.balances()):
            access.ledger.open("local")
        if not next(x["closed"] for x in access.ledger.balances() if x["name"] == "local"):
            return "local"
    name = input("Budget name (new or existing, blank cancels) > ").strip()
    if name and not any(x["name"] == name for x in access.ledger.balances()):
        if route.protocol == "loopback":
            access.ledger.open(name)
        elif route.lane.program:
            access.ledger.open(name, turns=int(input("Maximum subscription turns > ")))
        else:
            access.ledger.open(name, usd=input("Total USD ceiling > "))
    return name


def read_usage(quote):
    from .access import ClaudeUsage

    print("Use the signed-in Claude plan Usage page. Include every applicable window.")
    used = tuple(
        float(v) for v in input("Percent USED in each window, separated by spaces > ").split()
    )
    guard = input(
        "Credits disabled or zero balance with auto-reload off [disabled/zero-no-reload] > "
    ).strip()
    usage = ClaudeUsage(quote.approval, datetime.now(UTC), used, guard)
    if not usage.valid_for(quote.approval):
        raise ValueError("Insufficient quota information")
    return usage


def print_answer(value):
    """Protect an interactive terminal. Keep piped results and private captures exact."""
    if sys.stdout.isatty():
        value = "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in value)
    print(value)


async def interact(access, args, text):
    from .access import Access, Connector, local_server
    from .access.policy import lifecycle, tool_prevention

    route = access.registry.resolve(args.route)
    action = args.operation
    if args.port is not None and route.protocol != "loopback":
        raise ValueError("Port applies to loopback only")
    preset = config_cli.command_preset(access, args)
    options = preset.options(access)
    if route.lane.driver == "claude-code" and options.get("instructions"):
        print(
            "Claude system instructions are visible in the native argument list.", file=sys.stderr
        )
    if action in ("preview", "simulate"):
        q = access.request(route.id, text, **options)
        client = Connector(access.registry)
        plan = await client.preview(q)
        report = dict(
            offline=True,
            route=route.id,
            kind=route.kind,
            visibility=plan.visibility,
            tool_prevention=tool_prevention(route),
            lifecycle=lifecycle(route),
            model=plan.model,
            account=plan.account_id,
            lane=plan.lane,
            endpoint=plan.endpoint,
            fingerprint=plan.fingerprint,
            bytes=plan.byte_counts(),
            parameters=json.loads(plan.settings_json),
            mode=plan.mode,
            policy=plan.controls.model_dump(mode="json"),
        )
        if args.show_payload:
            report["payload"] = (
                plan.payload
                if plan.raw_body
                else dict(args=plan.cli_arguments, stdin=plan.cli_stdin)
            )
        if action == "simulate":
            answer = "Synthetic connector response"
            if plan.mode != "text":
                values = {"string": "example", "integer": 1, "boolean": True, "number": 1.0}
                answer = q.output_type(
                    **{
                        k: values[v["type"]]
                        for k, v in q.output_type.model_json_schema()["properties"].items()
                    }
                )
            result = await client.simulate(q, answer)
            report.update(audit=result.audit().model_dump(mode="json"), ok=result.ok)
        dump(report)
        return 0 if report.get("ok", True) else 1
    budget = args.budget or choose_budget(access, route)
    if not budget:
        print("Cancelled")
        return 0
    op = args.id or uuid4().hex
    start = action == "ask" and route.protocol == "loopback" and args.port is None
    with local_server() if start else nullcontext() as port:
        if port is not None:
            access = Access(access.folder, local_port=port)
            options = preset.options(access)
        q = access.request(route.id, text, **options)
        quote = await access.prepare(q, budget=budget, operation=op)
        if action == "quote":
            report = quote.summary()
            if args.show_payload:
                report["payload"] = quote.inspection.payload or dict(
                    args=quote.inspection.cli_arguments, stdin=quote.inspection.cli_stdin
                )
            dump(report)
            return 0
        usage = None
        if action == "ask":
            dump(quote.summary())
            if route.lane.driver == "claude-code":
                usage = read_usage(quote)
            if input("Type send to authorize this request > ").strip() != "send":
                print("Cancelled")
                return 0
            approval = quote.approval
        else:
            approval = args.approve
        result = await access.send(
            q, budget=budget, operation=op, approval=approval, claude_usage=usage
        )
        if result.ok:
            value = result.require_output()
            print_answer(value if isinstance(value, str) else value.model_dump_json())
            return 0
        report_status("Request failed. Inspect the receipt before any retry.")
        return 1


def surfaces(access, as_json=False):
    from .access.registry import ROOT
    from .access.status import routes

    rows = list(routes(access))
    items = json.loads((ROOT / "data/surfaces.json").read_text())
    for item in items:
        matches = [
            r
            for r in rows
            if r["provider"] == item.get("provider") and r["lane"] == item.get("lane")
        ]
        item["aliases"] = [r["route"] for r in matches]
        item["latest_ok"] = sum(r["last"] == "ok" for r in matches)
        if not as_json:
            detail = (
                f"{item['latest_ok']}/{len(matches)} last OK    --provider {item['provider']} --lane {item['lane']}"
                if matches and any(r["protocol"] != "unavailable" for r in matches)
                else "manual product"
                if item["kind"] == "product"
                else "no managed adapter"
            )
            print(f"{item['surface']:35} {item['kind']:8} {detail}")
    if as_json:
        dump(items)
    else:
        print("Use routes with the filters shown. Counts use the last receipt per alias.")


def menu(access, filters):
    from .access.contracts import DEFAULT_MAX_TOKENS
    from .access.status import routes

    rows = list(routes(access, **filters))
    if not sys.stdin.isatty():
        table(rows)
        return 0
    while True:
        print("\nAI RosterBench  /  Access")
        table(rows)
        answer = input(
            "\nRoute number or alias · /filter · v services · c catalog · b budgets · h history · q quit > "
        ).strip()
        if answer in ("q", ""):
            return 0
        options = rows
        if answer.startswith("/"):
            term = answer[1:].lower()
            options = [r for r in rows if term in " ".join(str(v) for v in r.values()).lower()]
            table(options)
            answer = input("Enter matching number or alias or blank to go back > ").strip()
        elif answer == "v":
            surfaces(access)
            continue
        elif answer == "b":
            limits(access)
            continue
        elif answer == "h":
            history(access)
            continue
        elif answer == "c":
            catalog(
                access,
                argparse.Namespace(
                    provider=None, refresh=False, json=False, query=input("Search model ID > ")
                ),
            )
            continue
        row = next((r for i, r in enumerate(options, 1) if answer in (str(i), r["route"])), None)
        if not row:
            continue
        dump(row)
        choice = input(
            "[p]review  [s]imulate  [a]sk live  [i]nventory  [t]ools  [e]dit settings  [u]se preset  [Enter] back > "
        ).strip()
        if choice in ("i", "e", "t"):
            main(
                [{"i": "parameters", "t": "tools", "e": "configure"}[choice], row["route"]]
                + (["--all"] if choice == "i" else [])
            )
            input("Enter to return > ")
            continue
        if choice == "u":
            main(["presets", "list"])
            profile = input("Preset name > ").strip().removeprefix("@")
            command = input("preview, simulate or ask > ").strip()
            if command in ("preview", "simulate", "ask") and profile:
                main([command, row["route"], "--preset", "@" + profile])
                input("Enter to return > ")
            continue
        if choice not in ("p", "s", "a"):
            continue
        command = {"p": "preview", "s": "simulate", "a": "ask"}[choice]
        argv = [command, row["route"]]
        if row["efforts"]:
            effort = input(
                "Effort (" + ", ".join(row["efforts"]) + ", blank for default) > "
            ).strip()
            if effort:
                if effort not in row["efforts"]:
                    print("Unknown effort")
                    continue
                argv += ["--effort", effort]
        if row["kind"] != "agent_cli":
            n = input(f"Maximum output tokens [{DEFAULT_MAX_TOKENS}] > ").strip()
            if n:
                if not n.isdecimal():
                    print("Use a positive token count")
                    continue
                argv += ["--max-tokens", n]
        main(argv)
        if input("Enter to return to the menu · q quit > ").strip() == "q":
            return 0
        rows = list(routes(access, **filters))


def history(access, budget=None, as_json=False):
    rows = access.ledger.history(budget)
    if as_json:
        dump(rows)
    else:
        for r in rows:
            print(
                r["started"][:19],
                r["budget"],
                r["operation"],
                r["route"],
                r["status"],
                (r["receipt"] or {}).get("error") or "",
            )


@operation("access CLI", summary=lambda code: dict(exit_code=code))
def run(args):
    from .access import Access, Refused, Unavailable
    from .access.status import routes

    try:
        cmd = args.operation or "menu"
        if (
            cmd in ("quota", "check-catalog")
            or getattr(args, "refresh", False)
            or getattr(args, "online", False)
        ):
            report_status("live status check")
        elif cmd not in ("ask", "send", "workflow", "menu", "probe-stop", "simulate"):
            report_status("offline access")
        if cmd == "check-events":
            from .access.transcripts import MAX_BYTES, inspect_transcript

            dump(
                inspect_transcript(
                    args.client, sys.stdin.read(MAX_BYTES + 1), expected_model=args.expected_model
                )
            )
            return 0
        try:
            access = Access(local_port=getattr(args, "port", None))
        except ValueError, TypeError, KeyError, OSError:
            report_status(
                "Check private folder permissions and access.toml desktop and rates tables."
            )
            return 1
        if cmd == "check-catalog":
            from .access.discovery import inspect_account

            account = access.registry.accounts[args.account]
            data = inspect_account(account, access.folder)
            models = data.pop("models")
            data["listed"] = {
                r.id: r.remote_model_id in models if data["status"] == "listed" else None
                for r in access.registry.routes.values()
                if r.account.id == account.id
            }
            dump(data)
            return 0 if data["status"] == "listed" else 2
        if cmd in config_cli.ACTIONS:
            return config_cli.run(access, args)
        if cmd in ("routes", "menu", "doctor", "show"):
            filters = {f: getattr(args, f, None) for f in FILTERS}
            if cmd == "menu":
                return menu(access, filters)
            rows = list(routes(access, **filters))
            report_status("offline route selection", count=len(rows))
            if cmd == "show":
                access.registry.resolve(args.route)
                dump(next(x for x in rows if x["route"] == args.route))
            elif args.json:
                dump(rows)
            else:
                table(rows)
                if cmd == "doctor":
                    limits(access)
                    for name in (
                        "bwrap",
                        "codex",
                        "claude",
                        "agy",
                        "kimi",
                        "qwen",
                        "gemini",
                        "opencode",
                    ):
                        found = "on PATH" if shutil.which(name) else "missing"
                        print(
                            name,
                            found,
                            "· no managed adapter"
                            if name not in ("bwrap", "codex", "claude")
                            else "",
                        )
            return 0
        if cmd == "surfaces":
            surfaces(access, args.json)
        elif cmd == "catalog":
            catalog(access, args)
        elif cmd == "rates":
            from .access.status import rate_check

            print("# Verify the source, dates and USD rates per million input and output tokens.")
            print("# Copy only reviewed entries to personal/access.toml. Times are UTC.")
            for r in access.registry.find(kind="remote_api", provider=args.provider):
                window = next(
                    (
                        w
                        for w in reversed(r.account.prices)
                        if w.model == r.configured_model and w.source
                    ),
                    None,
                )
                if window:
                    print(f"\n[rates.{json.dumps(r.id)}]")
                    print("#", rate_check(r, window))
                    print("per_mtok =", list(window.per_mtok))
                    print("source =", json.dumps(window.source))
                    for field in ("valid_from", "valid_until"):
                        print(field, "=", json.dumps(str(getattr(window, field))))
                else:
                    print("# No sourced rate for", r.id)
        elif cmd == "budget":
            if args.allow_settlement and args.action != "open":
                raise Refused("Only new budgets can opt into settlement")
            if args.action != "list" and not args.name:
                raise Refused("Budget name required")
            if args.action == "open":
                access.ledger.open(
                    args.name, args.usd, args.turns, allow_settlement=args.allow_settlement
                )
            elif args.action == "close":
                access.ledger.close(args.name)
            limits(access)
        elif cmd == "settle":
            access.ledger.settle(
                args.budget, args.id, args.final_usd, args.approval, args.evidence_sha256
            )
            limits(access)
        elif cmd == "settlements":
            dump(access.ledger.settlements(args.budget))
        elif cmd == "annotate":
            access.ledger.annotate(args.kind, args.budget, args.id, args.finding)
            print("Observation recorded. Status and allowance unchanged.")
        elif cmd == "reconcile":
            access.ledger.reconcile(
                args.kind, args.budget, args.id, args.finding, args.evidence_sha256
            )
            print("Operator finding recorded. Original status and allowance unchanged.")
        elif cmd == "reconciliations":
            dump(access.ledger.reconciliations(args.budget))
        elif cmd == "unresolved":
            rows = access.ledger.unresolved(args.budget, outstanding=args.outstanding)
            dump(rows)
            return 2 if rows else 0
        elif cmd == "history":
            history(access, args.budget, args.json)
        elif cmd == "events":
            dump(access.ledger.events(args.budget))
        elif cmd == "audit-calls":
            from .access.traffic import coverage

            if args.by_route:
                from .access.field_report import by_route

                result = by_route(access, args.budget)
                counts = result["counts"]
                dump(result)
            else:
                counts = coverage(access, args.budget, native=True)
                dump(counts)
            return (
                0
                if sum(counts.values())
                and counts["http"] + counts["client"] == sum(counts.values())
                else 2
            )
        elif cmd == "audit-http":
            from .access.traffic import coverage

            counts = coverage(access, args.budget)
            dump(counts)
            return 0 if counts["verified"] and counts["verified"] == sum(counts.values()) else 2
        elif cmd == "quota":
            from .access.quota import check_plan, runtime, save_offering

            rt, _ = runtime(args.client).inspect(args.client)
            status = asyncio.run(check_plan(rt, args.client))
            if args.client == "codex":
                save_offering(access.folder, status["models"])
            dump(status)
        else:
            if cmd == "send" and access.registry.resolve(args.route).lane.driver == "claude-code":
                raise Refused(
                    "Claude Code requires fresh usage confirmation. Use ask or Python send with ClaudeUsage."
                )
            if cmd == "ask" and not sys.stdin.isatty():
                raise Refused("Use quote then send for noninteractive calls")
            text = input("Prompt > ") if sys.stdin.isatty() else sys.stdin.read()
            return asyncio.run(interact(access, args, text))
        return 0
    except Refused, Unavailable:
        report_status("Access refused. Check settings, approval, limits and receipts.")
        return 1
    except KeyboardInterrupt:
        report_status("Interrupted. Check history before retrying a live operation.")
        return 130
    except sqlite3.Error:
        report_status(
            "Ledger unavailable. Check storage and inspect receipts before any new action."
        )
        return 1
    except ValueError, KeyError, TypeError, OSError, RuntimeError, EOFError:
        report_status("Access request refused. Check route, input and supported settings.")
        return 1


def main(argv=None, *, prog="ai"):
    # Preserve the original launcher while showing the actual command in help.
    p = Parser(prog=prog)
    configure(p)
    return run(p.parse_args(argv))
