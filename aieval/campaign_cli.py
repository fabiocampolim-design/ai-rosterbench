"""Campaign commands. The only dispatching subcommand requires interactive review."""

import json
import sys
from pathlib import Path

from . import campaign, catalog, inference
from .access import Access, Refused
from .access_cli import read_usage
from .diagnostics import status
from .evidence import decode


def configure(commands):
    sub = commands.add_parser("power", help="independent-pair design calculation")
    sub.add_argument("pairs", type=int)
    sub.add_argument("--discordance", type=float, required=True)
    sub.add_argument("--effect", type=float, required=True)
    sub = commands.add_parser(
        "campaign", help="freeze, rehearse, run and report a benchmark matrix"
    )
    actions = sub.add_subparsers(dest="action", required=True)
    for action in ("plan", "rehearse", "run", "report", "verify-links"):
        cmd = actions.add_parser(action)
        cmd.add_argument("id")
        if action == "verify-links":
            cmd.add_argument(
                "--require-http",
                action="store_true",
                help="require complete HTTP bodies for every linked call",
            )
            continue
        if action == "plan":
            cmd.add_argument("--route", action="append")
            cmd.add_argument("--suite", action="append", choices=catalog.SUITES)
            size = cmd.add_mutually_exclusive_group()
            size.add_argument("--limit", type=int, default=1)
            size.add_argument("--full", action="store_true")
            cmd.add_argument("--trials", type=int, default=1)
            cmd.add_argument("--seed", type=int, default=2026)
            cmd.add_argument("--max-tokens", type=int, default=256)
            cmd.add_argument("--settings", type=Path)
            cmd.add_argument("--interleave", action="store_true", help="GSM8K paired AB/BA order")
            cmd.add_argument("--exclude", type=Path, help="JSON array of pilot case IDs")
            cmd.add_argument("--simulator")
            cmd.add_argument(
                "--long-history",
                action="store_true",
                help="Opt into 96 KiB paid requests for both interactive roles",
            )
            cmd.add_argument("--baseline")
            cmd.add_argument("--independent-pairs", action="store_true")
        elif action == "report":
            cmd.add_argument("--rehearsal", action="store_true")
            cmd.add_argument("--json", action="store_true")
        else:
            select = cmd.add_mutually_exclusive_group(required=True)
            select.add_argument("--cell", type=int)
            select.add_argument("--all", action="store_true")
            cmd.add_argument("--allow-code", action="store_true")
            if action == "run":
                cmd.add_argument("--budget", required=True)
                cmd.add_argument("--live", action="store_true", required=True)
                cmd.add_argument("--retain-answers", action="store_true", required=True)


def _confirm(quote):
    plan = quote.inspection
    payload = plan.payload or dict(arguments=plan.cli_arguments, stdin=plan.cli_stdin)
    # The exact proposal is for the operator only. Never copy it to a redirected
    # diagnostic stream or continue to confirmation without displaying it.
    try:
        with open("/dev/tty", "w", encoding="utf-8") as terminal:
            print(
                json.dumps(dict(quote=quote.summary(), payload=payload), indent=2),
                file=terminal,
                flush=True,
            )
    except OSError:
        raise Refused("Private approval requires a working terminal") from None
    return (
        input("Send this request and save the answer in this private run? Type SEND > ") == "SEND"
    )


def execute(args, root):
    if args.action == "report":
        result = campaign.report(root, rehearsal=args.rehearsal)
        print(json.dumps(result, indent=2) if args.json else campaign.markdown(result))
        return 0
    access = Access()
    if args.action == "verify-links":
        print(json.dumps(campaign.verify_accounting(root, access, require_http=args.require_http)))
        return 0
    if args.action == "plan":
        result = campaign.create(
            root,
            access,
            routes=args.route,
            suites=args.suite,
            limit=None if args.full else args.limit,
            trials=args.trials,
            seed=args.seed,
            max_tokens=args.max_tokens,
            simulator=args.simulator,
            long_history=args.long_history,
            interleave=args.interleave,
            exclude=decode(args.exclude.read_text()) if args.exclude else (),
            baseline=args.baseline,
            independent_pairs=args.independent_pairs,
            settings=decode(args.settings.read_text()) if args.settings else None,
        )
        print(json.dumps(result, indent=2))
        return 0
    rehearsal = args.action == "rehearse"
    if not rehearsal and not sys.stdin.isatty():
        raise Refused("Campaign sends need an interactive terminal")
    plan = campaign.load(root)
    cells = [c["number"] for c in plan["cells"] if not c["reason"]] if args.all else [args.cell]
    if not cells or any(n < 1 or n > len(plan["cells"]) for n in cells):
        raise ValueError("No eligible campaign cells or invalid number")
    if any(plan["cells"][n - 1]["code_consent"] for n in cells) and not args.allow_code:
        raise Refused("HumanEval requires --allow-code")
    if any(campaign.cell_path(root, n, rehearsal).exists() for n in cells):
        raise Refused("Run directory already exists. Inspect it before further action.")
    if "first_arm" in plan:
        if not args.all:
            raise Refused("Use --all for an interleaved campaign")
        runs = campaign.exercise_pair(
            root,
            access,
            rehearsal=rehearsal,
            budget=getattr(args, "budget", None),
            confirm=_confirm,
            retain_answers=getattr(args, "retain_answers", False),
        )
        print(json.dumps(dict(interleaved=True, assignments=sum(len(rows) for _, rows in runs))))
        return 2 if any(r["status"] != "scored" for _, rows in runs for r in rows) else 0
    failed = False
    for number in cells:
        p, rows = campaign.exercise(
            root,
            access,
            number,
            rehearsal=rehearsal,
            allow_code=args.allow_code,
            budget=getattr(args, "budget", None),
            confirm=_confirm,
            usage=read_usage,
            retain_answers=getattr(args, "retain_answers", False),
        )
        print(json.dumps(dict(cell=number, mode=p["settings"]["mode"], attempts=len(rows))))
        if any(r["status"] != "scored" for r in rows):
            failed = True
            if not rehearsal:
                break
    return 2 if failed else 0


def power(args):
    status(
        "offline power calculation",
        pairs=args.pairs,
        discordance=args.discordance,
        effect=args.effect,
    )
    print(
        json.dumps(
            dict(
                pairs=args.pairs,
                effect=args.effect,
                discordance=args.discordance,
                assumption="Independent binary pairs, two-sided exact McNemar test at 5%",
                power=inference.power(args.pairs, args.discordance, args.effect),
                zero_event_upper_95=inference.zero_event_upper(args.pairs),
            ),
            indent=2,
        )
    )
    return 0
