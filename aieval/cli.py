import hashlib
import json
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

from . import access_cli, assets, audit, campaign_cli, catalog, runner, stats
from .diagnostics import Parser, operation, status
from .participants import Local


def path_for(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", name):
        raise ValueError("invalid run ID")
    return Path("runs") / name


def parser(prog="aieval"):
    p = Parser(prog=prog)
    commands = p.add_subparsers(dest="command", required=True)
    campaign_cli.configure(commands)
    access_cli.configure(commands.add_parser("access", help="manage model and agent access"))
    coverage = commands.add_parser(
        "coverage",
        help="show paired score coverage for two sealed runs",
        description="Read two sealed runs and count pairs with scores on both, one or neither "
        "arm. Outputs JSON without regrading or modifying the runs.",
    )
    coverage.add_argument("baseline", help="baseline run ID under runs/")
    coverage.add_argument("candidate", help="candidate run ID under runs/")
    for name in (
        "list",
        "fetch",
        "audit",
        "replay",
        "export",
        "score",
        "local",
        "control",
        "verify",
        "report",
        "compare",
    ):
        sub = commands.add_parser(name)
        if name in ("list", "fetch"):
            continue
        if name == "audit":
            sub.add_argument("runs", nargs="+")
            continue
        if name == "compare":
            sub.add_argument("baseline")
            sub.add_argument("candidate")
            sub.add_argument("--markdown", action="store_true")
            continue
        if name in ("report", "verify"):
            sub.add_argument("id")
            if name == "verify":
                sub.add_argument("--regrade", action="store_true")
                sub.add_argument("--allow-code", action="store_true")
            else:
                sub.add_argument("--json", action="store_true")
            continue
        sub.add_argument("suite", choices=catalog.SUITES)
        sub.add_argument("--limit", type=int)
        sub.add_argument("--seed", type=int, default=0)
        if name == "export":
            continue
        sub.add_argument("id")
        if name != "local":
            sub.add_argument("--resume", action="store_true")
        if name in ("score", "local"):
            sub.add_argument("--trials", type=int, default=1)
            sub.add_argument("--name", required=True)
            sub.add_argument(
                "--allow-code", action="store_true", help="allow HumanEval code in Linux isolation"
            )
        if name == "replay":
            sub.add_argument("--archive", required=True)
        if name == "score":
            sub.add_argument("--input", type=Path, required=True)
        if name == "local":
            sub.add_argument("--endpoint", required=True, help="http://127.0.0.1:PORT")
            sub.add_argument("--user-model", help="separate simulator chat for tau suites")
            sub.add_argument("--max-tokens", type=int, default=256)
            sub.add_argument("--temperature", type=float, default=0)
            sub.add_argument("--timeout", type=int, default=120)
            sub.add_argument(
                "--revision", required=True, help="identity of weights and inference engine"
            )
    return p


def report(p, rows):
    s = stats.summarize(p, rows)
    headline = (
        f"**{s['passed']}/{s['assigned']}** passed · {s['scored']} scored"
        if s["assigned"] == s["scored"]
        else f"**No valid success rate** · {s['scored']} of {s['assigned']} attempts usable"
    )
    lines = [
        f"# {s['suite']} · {s['participant']}",
        "",
        f"**{s['mode']}** · {s['cases']} of {s['total_cases']} cases · {s['trials']} trial(s) each",
        "",
        headline,
        "",
        "| Measure | Value |",
        "|---|---:|",
    ]
    for k, v in s.items():
        if k.startswith(("pass@", "pass^", "instruction_", "prompt_loose", "macro_")):
            lines.append(f"| {k} | {v:.4%} |" if v is not None else f"| {k} | unavailable |")
        elif k in (
            "calls",
            "truncated",
            "prompt_tokens",
            "completion_tokens",
            "restored_payments",
            "tool_calls",
            "observation_differences",
            "instructions",
            "archive_passed",
            "terminated",
            "steps",
            "cost",
            "cost_per_pass",
        ):
            lines.append(f"| {k} | {v if v is not None else 'unknown'} |")
    if "subtasks" in s:
        lines += ["", "| BBH subtask | Accuracy |", "|---|---:|"]
        lines.extend(f"| {k} | {v:.4%} |" for k, v in s["subtasks"].items())
    if "archive_disagreements" in s:
        lines += ["", f"Archive label disagreements · {len(s['archive_disagreements'])}"]
    if s["assigned"] != s["scored"]:
        lines += [
            "",
            f"**Incomplete scoring** · success bounds {s['bounds'][0]:.2%} to {s['bounds'][1]:.2%}",
            str(s["statuses"]),
        ]
    if s.get("fallback_cases"):
        lines += ["", "Seeded fallback for punctuation in cases " + ", ".join(s["fallback_cases"])]
    if s["mode"] == "archive":
        check = audit.assess(s)
        lines += ["", "Reference comparison · " + check["result"]]
        if check.get("differences"):
            lines += ["", "```json", json.dumps(check["differences"], indent=2), "```"]
        lines += ["", "Rescored stored outputs. Runtime measures local grading only."]
    if s["mode"] == "control":
        lines += ["", "Canonical solutions check the grader. This is not a model result."]
    lines += [
        "",
        f"Run started {p['started']} · grading implementation `{p['implementation'][:16]}`",
    ]
    return "\n".join(lines) + "\n"


def comparison_report(baseline, candidate, delta):
    low, high = delta["interval"]
    lines = [
        f"# {delta['suite']} · paired comparison",
        "",
        f"**{100 * delta['difference']:+.2f} percentage points** in single-attempt success "
        f"(candidate minus baseline, descriptive 95% interval {100 * low:+.2f} to {100 * high:+.2f}).",
        "",
        "| Role | Participant | Mode | Trials per case | Passed | Success | Total cost |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for label, data in [("Baseline", baseline), ("Candidate", candidate)]:
        s = stats.summarize(*data)
        cost = s["cost"] if s["cost"] is not None else "unknown"
        lines.append(
            f"| {label} | {s['participant']} | {s['mode']} | {s['trials']} | "
            f"{s['passed']}/{s['assigned']} | {s['pass@1']:.2%} | {cost} |"
        )
    lines.extend(
        [
            "",
            f"Across {delta['tasks']} cases, {delta['improved']} improved, "
            f"{delta['regressed']} regressed and {delta['tied']} tied.",
            "",
            delta["method"],
        ]
    )
    if delta["trials"][0] != delta["trials"][1]:
        lines.extend(["", "Unequal trial counts. Each case receives equal weight."])
    return "\n".join(lines)


def verify(path, regrade, allow_code):
    p, rows = runner.read(path)
    if regrade:
        if p["suite"] == "humaneval" and not allow_code:
            raise ValueError("HumanEval regrading requires --allow-code")
        if p["sources"] != assets.SOURCES:
            if audit.input_digest(p["suite"], p["sources"]) != audit.input_digest(
                p["suite"], assets.SOURCES
            ):
                raise ValueError("changed suite sources")
            print("Source manifest changed outside this suite", file=sys.stderr)
        if p["implementation"] != runner.fingerprint():
            print(
                "Rechecking stored grades with a different implementation",
                runner.fingerprint(),
                file=sys.stderr,
            )
        suite = catalog.load(
            p["suite"], check_state=p["settings"].get("mode") in ("rehearsal", "managed")
        )
        cases = {c.id: c for c in suite.cases}
        if p["cases"] != runner.digest([vars(cases[i]) for i in p["ids"]]):
            raise ValueError("case drift")
        for row in rows:
            if (
                row["status"] != "scored"
                or suite.grade(cases[row["id"]], row["answer"]["output"]) != row["grade"]
            ):
                raise ValueError(f"regrade mismatch for {row['id']}, trial {row['trial']}")
    print("Verified", path, len(rows), "attempts")
    return 0


@operation("benchmark CLI", summary=lambda code: dict(exit_code=code))
def main(argv=None, *, prog="aieval"):
    a = parser(prog).parse_args(argv)
    cmd = a.command
    if cmd == "campaign":
        return campaign_cli.execute(a, path_for(a.id))
    if cmd == "power":
        return campaign_cli.power(a)
    if cmd == "access":
        return access_cli.run(a)
    if cmd == "list":
        status("offline suite catalog", suites=len(catalog.SUITES))
        print(json.dumps(catalog.SUITES, indent=2))
        return 0
    if cmd == "fetch":
        status("live dataset fetch", sources=len(assets.SOURCES))
        # Older pinned loaders print progress. Keep those messages off stdout.
        with redirect_stdout(sys.stderr):
            assets.fetch()
        return 0
    if cmd == "audit":
        results = {}
        for name in a.runs:
            path = path_for(name)
            p, rows = runner.read(path)
            s = stats.summarize(p, rows)
            results[name] = dict(
                metrics=s,
                audit=audit.assess(s),
                attempts_sha256=audit.attempt_digest(rows),
                cases_sha256=p["cases"],
                sources_sha256=runner.digest(p["sources"]),
                suite_sources_sha256=audit.input_digest(p["suite"], p["sources"]),
                implementation=p["implementation"],
                lock_sha256=p.get("lock_sha256"),
                seal=json.loads((path / "complete.json").read_text()),
                started=p["started"],
            )
        print(json.dumps(results, indent=2))
        return (
            2
            if any(
                r["audit"]["result"] in ("different", "invalid")
                or r["audit"].get("all_pass") is False
                for r in results.values()
            )
            else 0
        )
    if cmd in ("coverage", "compare"):
        left, right = (runner.read(path_for(name)) for name in (a.baseline, a.candidate))
        if cmd == "coverage":
            from ai_rosterbench.reports import paired_coverage

            print(json.dumps(paired_coverage(left, right), indent=2))
            return 0
        delta = stats.compare(left, right)
        print(comparison_report(left, right, delta) if a.markdown else json.dumps(delta, indent=2))
        return 0
    if cmd == "verify":
        return verify(path_for(a.id), a.regrade, a.allow_code)
    if cmd == "report":
        data = runner.read(path_for(a.id))
        print(json.dumps(stats.summarize(*data), indent=2) if a.json else report(*data))
        return 0
    suite = catalog.load(a.suite)
    cases = runner.select(suite, a.limit, a.seed)
    if cmd == "export":
        status("offline export", cases=len(cases))
        if suite.name.startswith("tau-"):
            raise ValueError("interactive benchmark, use local or archived trajectories")
        for c in cases:
            print(runner.encode(dict(id=c.id, prompt=c.prompt)))
        return 0
    path = path_for(a.id)
    trials = getattr(a, "trials", 1)
    settings = dict(mode=cmd)
    if cmd == "replay":
        name = a.archive
        settings["mode"] = "archive"
        items = suite.archive(name)
        trials = catalog.SUITES[a.suite][name]
    if cmd == "control":
        if a.suite != "humaneval":
            raise ValueError("canonical control only applies to HumanEval")
        name = "canonical"

        def participant(c, t):
            return dict(output=c.key["canonical_solution"])

    if cmd in ("score", "local"):
        name = a.name
        if suite.name == "humaneval" and not a.allow_code:
            raise ValueError("HumanEval requires --allow-code and Linux isolation")
    if cmd == "score":
        submitted = a.input.read_bytes()
        items = runner.parse_submissions(submitted, cases, trials)
        settings["submission_sha256"] = hashlib.sha256(submitted).hexdigest()
    if cmd in ("score", "replay"):

        def participant(c, t):
            return items[c.id, t]

    if cmd == "local":
        if suite.name.startswith("tau-") != bool(a.user_model):
            raise ValueError("--user-model required for tau suites only")
        settings.update(
            endpoint=a.endpoint,
            revision=a.revision,
            temperature=a.temperature,
            max_tokens=a.max_tokens,
            timeout=a.timeout,
            user_model=a.user_model,
            adapter=hashlib.sha256(
                (assets.ROOT / "aieval/participants.py").read_bytes()
            ).hexdigest(),
        )

        def client(model):
            return Local(a.endpoint, model, a.max_tokens, a.temperature, a.timeout)

        agent = client(name)
        sim = client(a.user_model) if a.user_model else None

        def participant(c, t):
            return agent.solve(suite.name, c, sim)

    data = runner.run(
        path,
        suite,
        name,
        participant,
        trials=trials,
        limit=a.limit,
        seed=a.seed,
        settings=settings,
        resume=getattr(a, "resume", False),
    )
    summary = stats.summarize(*data)
    (path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = report(*data)
    (path / "report.md").write_text(md)
    print(md)
    return (
        2
        if audit.assess(summary)["result"] in ("invalid", "different")
        or audit.assess(summary).get("all_pass") is False
        else 0
    )


def entry():
    try:
        return main()
    except ValueError, KeyError, TypeError, OSError, RuntimeError, EOFError:
        status("Benchmark failed. Check inputs, permissions and run integrity.")
        return 1
