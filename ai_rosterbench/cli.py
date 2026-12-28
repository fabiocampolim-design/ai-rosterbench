"""Command line for the same offline reports available from Python."""

import argparse
import json
import os
import shutil
import sys
import tomllib
from pathlib import Path

from aieval.diagnostics import Parser, status
from aieval.evidence import decode

from . import Preferences, capabilities, export_baseline, plan, recommend, rehearse, routes, screen

SKILL = Path(__file__).with_name("skills") / "ai-rosterbench"


def parser():
    root = Parser(
        prog="rosterbench",
        description="Compare configurations and design new experiments offline.",
    )
    root.add_argument("--version", action="version", version="AI RosterBench 0.1.1")
    commands = root.add_subparsers(dest="command", required=True)

    # These switches belong to reports. The access and benchmark drivers retain
    # their original argument grammars, including every confirmation prompt.
    common = argparse.ArgumentParser(add_help=False)
    verbosity = common.add_mutually_exclusive_group()
    verbosity.add_argument("-q", "--quiet", action="store_true", help="show only the summary")
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="add details (-v) or audit evidence (-vv)",
    )
    common.add_argument("--json", action="store_true", help="write a machine-readable report")
    for name, help_text in (
        ("routes", "inspect the packaged catalog without reading a profile"),
        ("capabilities", "show baseline scores by task"),
        ("recommend", "choose configurations to test under local restrictions"),
        ("plan", "cover feasible factor pairs or triples"),
        ("screen", "select overlapping panels of routes and suites"),
        ("rehearse", "grade a synthetic screening panel on installed datasets"),
    ):
        sub = commands.add_parser(name, help=help_text, parents=[common])
        if name == "routes":
            sub.add_argument("--provider")
        elif name == "capabilities":
            sub.add_argument("activity", nargs="?")
        elif name == "recommend":
            sub.add_argument("activity")
            sub.add_argument("--config", type=Path, help="TOML file of explicit preferences")
        else:
            sub.add_argument("design", type=Path, help="JSON or TOML design file")
            if name == "rehearse":
                sub.add_argument("--cases", type=int, default=1)
                sub.add_argument("--seed", type=int, default=2026)
                sub.add_argument("--simulator", help="registered simulator for interactive suites")
                sub.add_argument(
                    "--allow-code",
                    action="store_true",
                    help="permit isolated execution of the synthetic HumanEval fixture",
                )

    sub = commands.add_parser("baseline", help="export a discovery baseline to a new folder")
    sub.add_argument("directory", type=Path)
    commands.add_parser("examples", help="print the directory of bundled quick start files")
    sub = commands.add_parser("skill", help="locate or copy the bundled Agent Skill")
    sub.add_argument(
        "--install",
        type=Path,
        metavar="SKILLS_DIRECTORY",
        help="copy into a new ai-rosterbench subdirectory",
    )
    commands.add_parser("mcp", help="serve offline analysis tools over stdio")
    commands.add_parser("access", help="open the managed connector CLI")
    commands.add_parser("bench", help="open the full evaluation CLI")
    return root


def _read(path):
    """Reject duplicate settings and keep the file separate from runtime options."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".toml":
        return tomllib.loads(text)
    if path.suffix == ".json":
        return decode(text)
    raise ValueError("Choose a .toml or .json file")


def _report(args, level):
    if args.command == "routes":
        return routes(args.provider, verbosity=level)
    if args.command == "capabilities":
        return capabilities(args.activity, verbosity=level)
    if args.command == "recommend":
        settings = Preferences.model_validate(_read(args.config)) if args.config else None
        return recommend(args.activity, settings, verbosity=level)

    # A shared design file can never consent to code execution or choose a new
    # operation. Only command line arguments select these actions.
    design = _read(args.design)
    if args.command == "plan":
        allowed = {"factors", "exclude", "strength", "limit"}
    else:
        allowed = {"routes", "suites", "anchor", "per_route", "eligible"}
    if not isinstance(design, dict) or design.keys() - allowed:
        raise ValueError(
            "Unexpected design fields. Supported fields are " + ", ".join(sorted(allowed))
        )
    if args.command == "plan":
        return plan(**design, verbosity=level)
    if args.command == "screen":
        return screen(**design, verbosity=level)
    return rehearse(
        **design,
        verbosity=level,
        cases=args.cases,
        seed=args.seed,
        simulator=args.simulator,
        allow_code=args.allow_code,
    )


def _display(data):
    """Keep human tables compact. JSON always preserves the exact requested detail."""
    if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        keys = list(data[0])
        if all(list(row) == keys for row in data):
            rows = [keys] + [[str(row[k]) for k in keys] for row in data]
            widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
            return "\n".join(
                "  ".join(cell.ljust(size) for cell, size in zip(row, widths, strict=True)).rstrip()
                for row in rows
            )
    if isinstance(data, (dict, list)):
        return json.dumps(data, ensure_ascii=False, indent=2)
    return str(data)


def _print(result):
    # The common view fits the main capability table on one terminal screen.
    synthetic = result.get("status") == "synthetic"
    if synthetic:
        print("Synthetic demonstration · fictional participants and outcomes · no live selections")
    if "activities" in result:
        if not synthetic:
            print(f"Historical screening · {result['version']} · no qualified defaults")
        for key, entry in result["activities"].items():
            print(f"\n{key} · {entry['description']} · {entry['cases']} cases")
            if "participants" in entry:
                print(f"{entry['participants']} configurations")
            if "scores" in entry:
                print(
                    _display(
                        [dict(configuration=k, **score) for k, score in entry["scores"].items()]
                    )
                )
            if "groups" in entry:
                print("Perfect-selection upper bounds")
                print(_display(entry["groups"]))
        for key in ("configurations", "sources"):
            if key in result:
                print(key, _display(result[key]), sep="\n")
        return
    if "upper_bounds" in result:
        print(
            f"{result['activity']} · screening only · {result['version']} · no automatic fallback"
        )
        if result["priority"]:
            print(
                _display([dict(configuration=k, **result["scores"][k]) for k in result["priority"]])
            )
            print("\nGroup coverage assumes perfect selection")
            for size, group in result["upper_bounds"].items():
                if group is not None:
                    print(
                        f"{size} participants · {', '.join(group['members'])} · "
                        f"{group['union']}/{result['cases']}"
                    )
            if result["fallback_tests"]:
                print(f"\nFallback tests after {result['priority'][0]}")
                print(_display(result["fallback_tests"]))
        else:
            print("No eligible, completely measured configuration.")
        for key in ("description", "excluded", "unmeasured", "groups", "source_sha256"):
            if key in result:
                print(key, _display(result[key]), sep="\n")
        return
    for key, value in result.items():
        print(
            key.replace("_", " "),
            _display(value),
            sep="\n" if isinstance(value, (dict, list)) and value else "  ",
        )


def main(argv=None):
    """Return a shell exit status. Keep diagnostics off the JSON output stream."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    argv = list(sys.argv[1:] if argv is None else argv)
    root = parser()
    if not argv:
        root.print_help()
        return 0
    try:
        # Forward argv verbatim so the connector retains its security decisions.
        if argv[0] == "access":
            from aieval.access_cli import main as access

            return access(argv[1:], prog="rosterbench access")
        if argv[0] == "bench":
            from aieval.cli import main as bench

            return bench(argv[1:] or ["--help"], prog="rosterbench bench")
        args = root.parse_args(argv)
        if args.command == "mcp":
            from .server import create_server

            status("offline MCP serving over stdio")
            create_server().run(transport="stdio")
        elif args.command == "examples":
            # Resolve from the installed package, never the caller's working directory.
            package = Path(__file__).resolve().parent
            directory = package / "examples"
            if not directory.exists() and (package.parent / "pyproject.toml").is_file():
                directory = package.parent / "examples"
            files = ("factors.toml", "panel.toml", "rosterbench.toml")
            if not all((directory / name).is_file() for name in files):
                raise FileNotFoundError
            print(directory)
            status("offline examples ready", files=len(files))
        elif args.command == "skill":
            if args.install:
                # copytree refuses an existing target, preserving any local customizations.
                print(shutil.copytree(SKILL, args.install / SKILL.name))
            else:
                print(SKILL)
            status("offline skill ready", installed=bool(args.install))
        elif args.command == "baseline":
            export_baseline(args.directory)
            print(args.directory)
        else:
            level = 0 if args.quiet else 1 + args.verbose
            result = _report(args, level)
            if args.json:
                print(json.dumps(result, ensure_ascii=False))
            else:
                _print(result)
        return 0
    except KeyboardInterrupt:
        status("Interrupted. Check run records and receipts before any further operation.")
        return 130
    except EOFError:
        status("Input ended. Check the run status before continuing.")
        return 1
    except ModuleNotFoundError:
        extra = "mcp" if argv[0] == "mcp" else "bench"
        print(f"Missing module. Check the [{extra}] dependencies.", file=sys.stderr)
    except FileExistsError:
        print("Destination already exists. Choose a new directory.", file=sys.stderr)
    except ValueError, TypeError, OSError, RuntimeError, KeyError:
        # Never echo arbitrary profile contents, prompts or provider output.
        hints = {
            "rehearse": "Check the design, simulator and local datasets. Review rosterbench bench fetch before downloading.",
            "recommend": "Check the activity and preferences. List activities with rosterbench capabilities -q.",
            "capabilities": "Check the activity. List activities with rosterbench capabilities -q.",
            "plan": "Check factors, exclusions and limits with rosterbench plan --help.",
            "screen": "Check routes, eligibility and the anchor suite with rosterbench screen --help.",
        }
        status(
            "Operation failed. "
            + hints.get(argv[0], "Check installation, input formats and permissions.")
        )
    return 1
