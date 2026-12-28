"""Offline route discovery and evidence reports. No user account is inspected here."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

from aieval.diagnostics import operation
from aieval.evidence import decode, validate_assignments
from aieval.stats import measurement_rows

BASELINE = Path(__file__).with_name("baseline.json")


def detail(verbosity: int) -> int:
    """Use the same four levels for Python, CLI and MCP reports."""
    if type(verbosity) is not int or not 0 <= verbosity <= 3:
        raise ValueError("Verbosity must be 0 (brief), 1 (normal), 2 (detail) or 3 (audit)")
    return verbosity


@operation(
    "offline paired coverage", "pairs", "both_scored", "one_scored", "neither_scored", "rehearsal"
)
def paired_coverage(baseline, candidate) -> dict:
    """Count scored arms per assigned (case ID, trial) across two runner results.

    A failing grade is still a score. Errors need explicit rows on each affected
    arm. Coverage alone says nothing about performance or comparability.
    """
    left, left_rows = baseline
    right, right_rows = candidate
    validate_assignments(left, left_rows)
    validate_assignments(right, right_rows)
    for field in ("suite", "ids", "cases", "trials"):
        if left[field] != right[field]:
            raise ValueError(f"Unmatched {field}")
    a, b = left["settings"], right["settings"]
    mode = a.get("mode")
    campaign = a.get("campaign_sha256")
    if (
        mode != b.get("mode")
        or campaign != b.get("campaign_sha256")
        or (mode == "managed" and not campaign)
    ):
        raise ValueError("Paired coverage requires matching modes and campaign identity")

    def scored(plan, rows):
        return {
            (row["id"], row["trial"])
            for row in measurement_rows(plan, rows)
            if row["status"] == "scored"
        }

    first, second = scored(left, left_rows), scored(right, right_rows)
    return dict(
        pairs=len(left_rows),
        both_scored=len(first & second),
        one_scored=len(first ^ second),
        neither_scored=len(left_rows) - len(first | second),
        rehearsal=mode == "rehearsal",
    )


@operation("offline routes", "count")
def routes(provider: str | None = None, *, verbosity: int = 1) -> dict:
    """List packaged route definitions. Availability and current prices are unknown."""
    from aieval.access import load_registry
    from aieval.access.policy import lifecycle, tool_prevention

    level = detail(verbosity)
    registry = load_registry()  # The packaged registry contains no credential bindings.
    selected = registry.find_routes(provider=provider)
    result = {"count": len(selected), "availability": "unknown"}
    if level:
        rows = []
        for route in selected:
            row = dict(alias=route.id, provider=route.provider.id, kind=route.kind.value)
            if level >= 2:
                row.update(model=route.remote_model_id, protocol=route.protocol)
                row.update(tool_prevention=tool_prevention(route), lifecycle=lifecycle(route))
            if level >= 3:
                row.update(
                    deployment=route.deployment.id,
                    efforts=list(route.efforts),
                    modes=list(route.modes),
                )
            rows.append(row)
        result["routes"] = rows
    if level == 3:
        result["routing_sha256"] = registry.routing_sha256
    return result


@operation("offline capabilities", summary=lambda r: dict(activities=len(r["activities"])))
def capabilities(activity: str | None = None, *, verbosity: int = 1) -> dict:
    """Return counts first, then configuration identities and pair/triple evidence."""
    level = detail(verbosity)
    # A fresh object on each call lets a caller edit its own report safely.
    data = decode(BASELINE.read_text(encoding="utf-8"))
    if activity is not None:
        if activity not in data["activities"]:
            raise ValueError("Unknown activity. Choose from " + ", ".join(data["activities"]))
        data["activities"] = {activity: data["activities"][activity]}
    if level < 3:
        data.pop("sources")
    if level < 2:
        data.pop("configurations")
    for entry in data["activities"].values():
        if level < 3:
            entry.pop("groups")
        if not level:
            entry["participants"] = len(entry.pop("scores"))
    return data


class Preferences(BaseModel):
    """Hard restrictions come first. Preferences order the surviving candidates."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    providers: list[str] | None = None
    allowed: list[str] | None = None
    preferred: list[str] = []
    local_only: bool = False
    different_providers: bool = False

    @field_validator("providers", "allowed", "preferred")
    @classmethod
    def unique(cls, value):
        # An explicitly empty allowlist denies all. Absence imposes no filter.
        if value is not None and (
            len(set(value)) != len(value) or any(not x.strip() for x in value)
        ):
            raise ValueError("Use distinct nonempty identifiers")
        return value


@operation("offline exploratory recommendation", "candidates", "automatic_fallback")
def recommend(activity: str, preferences: Preferences | None = None, *, verbosity: int = 1) -> dict:
    """Order complete arms. Synthetic examples never nominate a real route."""
    level = detail(verbosity)
    policy = Preferences() if preferences is None else Preferences.model_validate(preferences)
    data = capabilities(activity, verbosity=3)
    entry = data["activities"][activity]
    scores = entry["scores"]
    synthetic = data["status"] == "synthetic"
    people = data["configurations"]
    if synthetic and any(not name.startswith("demo-") for name in people):
        raise ValueError("Synthetic participants must use the demo namespace")
    priority = {alias: i for i, alias in enumerate(policy.preferred)}
    excluded = {}
    eligible = []
    for alias, person in people.items():
        provider = person["provider"]
        if policy.allowed is not None and alias not in policy.allowed:
            excluded[alias] = "outside allowed configurations"
        elif policy.providers is not None and provider not in policy.providers:
            excluded[alias] = "outside allowed providers"
        elif policy.local_only and person["kind"] != "local_model":
            excluded[alias] = "requires remote access"
        elif alias.startswith("historical-"):
            # A product observation cannot supply a current selector.
            excluded[alias] = "historical product only"
        elif alias not in scores:
            excluded[alias] = "unknown"
        elif scores[alias]["scored"] != entry["cases"]:
            excluded[alias] = "incomplete"
        else:
            eligible.append(alias)

    # The tie breaker makes repeated reports stable. A preference cannot make
    # an unmeasured model eligible or turn a partial result into a full result.
    eligible.sort(key=lambda k: (priority.get(k, len(priority)), -scores[k]["passed"], k))
    result = dict(
        activity=activity,
        version=data["version"],
        status=data["status"],
        qualified=[],
        automatic_fallback=False,
        candidates=len(eligible),
        next_test=eligible[0] if eligible and not synthetic else None,
    )
    if not level:
        return result

    result["cases"] = entry["cases"]
    result["priority"] = eligible
    result["scores"] = {k: scores[k] for k in eligible}
    # A complementary set is useful only if it can be formed inside this
    # policy. Count shared errors once and never infer actual selector accuracy.
    groups = []
    alternatives = []
    for group in entry["groups"]:
        members = group["members"]
        if not set(members) <= set(eligible):
            continue
        if policy.different_providers and len({people[k]["provider"] for k in members}) < len(
            members
        ):
            continue
        ordered = sorted(members, key=eligible.index)
        groups.append(
            dict(
                members=ordered,
                union=group["union"],
                gain_over_first=group["union"] - scores[ordered[0]]["passed"],
            )
        )
        # The best union can omit the preferred primary. For a fallback
        # comparison always hold that first candidate fixed.
        if len(ordered) == 2 and ordered[0] == eligible[0]:
            item = dict(
                candidate=ordered[1], additional_cases=group["union"] - scores[ordered[0]]["passed"]
            )
            if "invalid_overlap" in group:
                item["after_invalid_action"] = group["invalid_overlap"][ordered[0]]
            alternatives.append(item)

    groups.sort(key=lambda g: (-g["union"], [eligible.index(k) for k in g["members"]]))
    result["upper_bounds"] = {
        str(size): next((g for g in groups if len(g["members"]) == size), None) for size in (2, 3)
    }
    alternatives.sort(key=lambda row: (-row["additional_cases"], eligible.index(row["candidate"])))
    result["fallback_tests"] = alternatives
    if level >= 2:
        result["excluded"] = excluded
        result["unmeasured"] = sorted(set(policy.allowed or []) - set(people))
        result["description"] = entry["description"]
    if level == 3:
        result["groups"] = groups
        result["source_sha256"] = data["sources"][str(entry["panel"])]
    return result


@operation("offline baseline export")
def export_baseline(directory: Path) -> None:
    """Write a portable research baseline to a new directory, never over an existing one."""
    data = capabilities(verbosity=3)
    synthetic = data["status"] == "synthetic"
    header = f'schema = 1\nversion = "{data["version"]}"\nstatus = "{data["status"]}"\n'
    priorities = [header, "# Priorities for independent qualification only.\n"]
    fallbacks = [
        header,
        "automatic_fallback = false\nqualified = []\n",
        "# Candidates to test with a real detector and a reset environment.\n",
    ]
    report = [
        "# AI RosterBench · " + data["version"],
        "",
        "Synthetic demonstration. All participants and outcomes are fictional."
        if synthetic
        else "Exploratory results. No production routes are qualified.",
        "Each cell shows passes out of scored trials. A dash means unmeasured.",
        "Partial measurements (†) cannot set priorities.",
        "Compare reasoning with reasoning_correct to see the effect of formatting."
        if synthetic
        else "The two Python columns use the same submissions. The agent and state samples overlap.",
        "",
        "| Configuration | " + " | ".join(data["activities"]) + " |",
        "|---|" + "---:|" * len(data["activities"]),
    ]
    # Always retain the denominator. For example, a partial 2/2 result must
    # remain distinguishable from a complete 24/24 result.
    for name in data["configurations"]:
        cells = []
        for entry in data["activities"].values():
            score = entry["scores"].get(name)
            if score is None:
                cells.append("—")
            else:
                mark = "†" if score["scored"] < entry["cases"] else ""
                cells.append(f"{score['passed']}/{score['scored']}{mark}")
        report.append(f"| {name} | " + " | ".join(cells) + " |")
    report += [
        "",
        "Group comparisons include only eligible, complete arms.",
        "Coverage assumes perfect selection. A possible gain counts cases",
        "solved only by the second participant in separate trials. The last column",
        "of each fallback table counts how often the first produced an invalid action",
        "on those cases. Neither measure establishes safe recovery after a retry.",
        "",
    ]
    for key, entry in data["activities"].items():
        result = recommend(key)
        # JSON arrays of these packaged ASCII identifiers are also valid TOML arrays.
        priorities += [f"[activities.{key}]\n", f"priority = {json.dumps(result['priority'])}\n"]
        # Do not nominate a second route whose historical coverage is a subset
        # of the primary. This filter does not provide execution permission.
        challengers = [x["candidate"] for x in result["fallback_tests"] if x["additional_cases"]]
        fallbacks += [f"[activities.{key}]\n", f"test = {json.dumps(challengers)}\n"]
        report += [
            f"## {key}",
            "",
            f"{entry['description']} · {entry['cases']} cases",
            "",
        ]
        for size, group in result["upper_bounds"].items():
            if group:
                members = ", ".join(group["members"])
                report.append(
                    f"- Best {size}-way union among eligible participants · {members} · "
                    f"{group['union']}/{entry['cases']}"
                )
        report.append("")
        if key in ("agent", "state"):
            report += [
                f"Fallback experiments after {result['priority'][0]}",
                "",
                "| Candidate | Possible gain | After invalid action |",
                "|---|---:|---:|",
            ]
            for row in result["fallback_tests"]:
                report.append(
                    f"| {row['candidate']} | {row['additional_cases']} | "
                    f"{row['after_invalid_action']} |"
                )
            report.append("")
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = {
        "capabilities.json": json.dumps(data, indent=2, sort_keys=True) + "\n",
        "baseline.toml": "".join(priorities),
        "fallbacks.toml": "".join(fallbacks),
        "qualification.json": json.dumps(
            {k: data[k] for k in ("schema", "version", "status", "qualified", "configurations")},
            indent=2,
        )
        + "\n",
        "report.md": "\n".join(report),
        "changes.md": "# Synthetic demonstration\n\nFictional outcomes only.\n"
        if synthetic
        else "# Initial baseline\n\nHistorical screening results only. No prior release.\n",
    }
    for name, text in files.items():
        (directory / name).write_text(text, encoding="utf-8")
