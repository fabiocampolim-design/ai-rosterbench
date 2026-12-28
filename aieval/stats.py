"""Keep case weighting separate from trial weighting and instruction weighting."""

import math
import random
from collections import Counter, defaultdict
from statistics import fmean, median

from .diagnostics import operation
from .evidence import validate_assignments


def measurement_rows(p, rows):
    """Retain raw rewards on disk but quarantine invalid interactions in new studies."""
    if not p["suite"].startswith("tau-") or p["settings"].get("mode") == "archive":
        return rows
    result = []
    for r in rows:
        if r["status"] == "scored":
            opening = r["answer"]["output"][1].get("content")
            if not isinstance(opening, str) or not opening.strip() or "###STOP###" in opening:
                r = {**r, "status": "invalid_simulator"}
            elif r["grade"]["observation_differences"]:
                r = {**r, "status": "inconsistent_observation"}
        result.append(r)
    return result


def by_case(rows):
    values = defaultdict(list)
    for r in rows:
        if r["status"] == "scored":
            values[r["id"]].append(int(r["grade"]["pass"]))
    return values


@operation(
    "offline scoring summary",
    "assigned",
    "scored",
    "passed",
    "trials",
    summary=lambda r: dict(unresolved=r["assigned"] - r["scored"], recorded_cost=r["cost"]),
)
def summarize(p, rows):
    validate_assignments(p, rows)
    n = p["trials"]
    total = len(p["ids"]) * n
    rows = measurement_rows(p, rows)
    statuses = Counter(r["status"] for r in rows)
    scored = statuses["scored"]
    groups = by_case(rows)
    passes = sum(map(sum, groups.values()))
    costs = [r.get("answer", {}).get("cost") for r in rows]
    cost = math.fsum(costs) if None not in costs else None
    labels = [r for r in rows if "label" in r.get("answer", {})]
    out = dict(
        suite=p["suite"],
        participant=p["participant"],
        mode=p["settings"].get("mode", "library"),
        cases=len(p["ids"]),
        total_cases=p["total"],
        trials=n,
        assigned=total,
        passed=passes,
        statuses=dict(statuses),
        scored=scored,
        bounds=[passes / total, (passes + total - scored) / total],
        cost=cost,
        cost_per_pass=cost / passes if cost is not None and passes else None,
        median_attempt_s=median(r["elapsed_s"] for r in rows),
    )
    if s_usage := usage(rows):
        out.update(s_usage)
    if labels:
        out["archive_passed"] = sum(r["answer"]["label"] for r in labels)
        out["archive_disagreements"] = [
            [r["id"], r["trial"]]
            for r in labels
            if r["status"] != "scored" or r["grade"]["pass"] != r["answer"]["label"]
        ]
    if scored != total:
        out["pass@1"] = None
        return out
    for k in sorted({1, min(n, 2), min(n, 3), min(n, 4), min(n, 8), n}):
        denom = math.comb(n, k)
        out[f"pass@{k}"] = fmean(1 - math.comb(n - sum(g), k) / denom for g in groups.values())
        out[f"pass^{k}"] = fmean(math.comb(sum(g), k) / denom for g in groups.values())
    grades = [r["grade"] for r in rows]
    if p["suite"].startswith("ifeval"):
        out["fallback_cases"] = [r["id"] for r in rows if r["grade"].get("random_letter_fallback")]
        out["prompt_loose"] = fmean(g["loose"] for g in grades)
        for level in ["strict", "loose"]:
            flags = [v for g in grades for v in g[level + "_flags"]]
            out["instructions"] = len(flags)
            out["instruction_" + level] = fmean(flags)
    if p["suite"].startswith("tau-"):
        out["restored_payments"] = sum(r["answer"].get("restored_payments", 0) for r in rows)
        for key in ["tool_calls", "steps", "observation_differences", "terminated"]:
            out[key] = sum(g[key] for g in grades)
    if p["suite"] == "bbh":
        types = defaultdict(list)
        for r in rows:
            types[r["id"].split("/")[0]].append(r["grade"]["pass"])
        out["subtasks"] = {k: fmean(v) for k, v in types.items()}
        out["macro_subtask"] = fmean(out["subtasks"].values())
        if out["mode"] == "archive" and out["cases"] == out["total_cases"]:
            expected = {r["id"].split("/")[0]: r["answer"]["reference_accuracy"] for r in rows}
            out["subtask_disagreements"] = {
                k: v for k, v in expected.items() if not math.isclose(v, out["subtasks"][k])
            }
    if p["suite"] == "humaneval":
        out["outcomes"] = dict(Counter(g["outcome"] for g in grades))
    return out


@operation(
    "offline paired comparison",
    "tasks",
    "improved",
    "regressed",
    "tied",
    "independent_units",
    summary=lambda r: dict(
        warning_few_units=r["independent_units"] < 30, warning_lock_changed=r["lock_changed"]
    ),
)
def compare(a, b):
    p, x = a
    q, y = b
    modes = {p["settings"].get("mode"), q["settings"].get("mode")}
    if "rehearsal" in modes:
        raise ValueError("Synthetic rehearsal rows cannot measure participant differences")
    if "managed" in modes and (
        len(modes) > 1
        or not p["settings"].get("campaign_sha256")
        or p["settings"]["campaign_sha256"] != q["settings"].get("campaign_sha256")
    ):
        raise ValueError("Managed comparisons require the same frozen campaign")
    validate_assignments(p, x)
    validate_assignments(q, y)
    for k in ["suite", "cases", "ids", "sources", "implementation", "python", "packages"]:
        if p[k] != q[k]:
            raise ValueError(f"unmatched {k}")
    x, y = measurement_rows(p, x), measurement_rows(q, y)
    if any(r["status"] != "scored" for rows in [x, y] for r in rows):
        raise ValueError("unresolved attempts")
    left, right = by_case(x), by_case(y)
    if len(left) < 2:
        raise ValueError("need at least two cases")
    effects = [fmean(right[i]) - fmean(left[i]) for i in p["ids"]]
    rng = random.Random(2026)
    if p["suite"] == "bbh":
        clusters = defaultdict(list)
        for case, effect in zip(p["ids"], effects, strict=True):
            clusters[case.split("/")[0]].append(effect)
        units = [(sum(group), len(group)) for group in clusters.values()]
        if len(units) < 2:
            raise ValueError("need two or more BBH subtasks")

        def draw():
            sample = rng.choices(units, k=len(units))
            return sum(v for v, n in sample) / sum(n for v, n in sample)

        samples = sorted(draw() for _ in range(2000))
        count = len(units)
        unit = "subtask"
    else:
        samples = sorted(fmean(rng.choices(effects, k=len(effects))) for _ in range(2000))
        count = len(effects)
        unit = "case"
    method = f"Descriptive paired {unit} bootstrap, 95%, 2000 draws, seed 2026. No budget or independence guarantee."
    if count < 30:
        method += " Caution: few independent units. Coverage can fall below 95%."
    if p["trials"] > 1 or q["trials"] > 1:
        method += (
            " Repeats are averaged within each case. Run variability is not estimated separately."
        )
    lock_changed = p.get("lock_sha256") != q.get("lock_sha256")
    if lock_changed:
        method += " Dependency locks differ. Review environment changes before interpretation."
    return dict(
        suite=p["suite"],
        lock_changed=lock_changed,
        baseline=p["participant"],
        candidate=q["participant"],
        tasks=len(effects),
        difference=fmean(effects),
        interval=[samples[49], samples[1949]],
        improved=sum(v > 0 for v in effects),
        regressed=sum(v < 0 for v in effects),
        tied=effects.count(0),
        trials=[p["trials"], q["trials"]],
        independent_units=count,
        method=method,
    )


def usage(rows):
    calls = []
    for r in rows:
        roles = r.get("answer", {}).get("usage")
        if (
            not isinstance(roles, dict)
            or not roles
            or not all(isinstance(v, list) and v for v in roles.values())
        ):
            return {}
        for group in roles.values():
            if not all(isinstance(c, dict) for c in group):
                return {}
            calls.extend(group)
    totals = dict(calls=len(calls), truncated=sum(c.get("finish") == "length" for c in calls))
    for k in ("prompt_tokens", "completion_tokens"):
        if all(
            isinstance(c.get("usage"), dict)
            and type(c["usage"].get(k)) is int
            and c["usage"][k] >= 0
            for c in calls
        ):
            totals[k] = sum(c["usage"][k] for c in calls)
    return totals
