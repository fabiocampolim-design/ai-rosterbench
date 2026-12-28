"""Deterministic offline experiment designs. Nothing here grants permission to send."""

import re
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb, prod

from aieval.diagnostics import operation, status

from .reports import detail


def _names(items, label):
    """The order given by the caller is our final tie breaker."""
    if (
        not isinstance(items, list)
        or not items
        or any(not isinstance(x, str) or not x.strip() for x in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError(f"Use a nonempty list of distinct names for {label}")


@operation("offline plan", "strength", "feasible", "selected", "covered", "possible", "complete")
def plan(
    factors: dict[str, list[str]],
    *,
    exclude: list[dict[str, str]] | None = None,
    strength: int = 2,
    limit: int | None = None,
    verbosity: int = 1,
) -> dict:
    """Greedily cover every feasible pair or triple of factor values.

    Exclusions are partial assignments. A row matching all fields of any one
    exclusion is impossible. Only interactions in at least one valid row count.
    The greedy choice is deterministic and makes no optimality claim.
    """
    level = detail(verbosity)
    if not isinstance(factors, dict):
        raise ValueError("Expected a mapping of factor names to levels")
    names = list(factors)
    _names(names, "factors")
    for key in names:
        _names(factors[key], key)
    if type(strength) is not int or strength not in (2, 3) or strength > len(names):
        raise ValueError("Choose strength 2 or 3 with at least that many factors")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Use a positive row limit")

    # Bound the in-memory design search before expanding a Cartesian product.
    # Large rosters belong in screen(). Factor planning works on smaller panels.
    total = prod(len(v) for v in factors.values())
    if total > 8192 or total * comb(len(names), strength) > 250_000:
        raise ValueError("Split large designs into panels with shared anchors")
    blocks = [] if exclude is None else exclude
    if not isinstance(blocks, list):
        raise ValueError("Expected a list of exclusions")
    for block in blocks:
        if (
            not isinstance(block, dict)
            or not block
            or any(k not in factors or v not in factors[k] for k, v in block.items())
        ):
            raise ValueError("An exclusion must use known factors and levels")

    # Each interaction points to all rows that can cover it. When a new row
    # covers an interaction, subtract one point from those candidates exactly once.
    candidates = []
    by_interaction = defaultdict(list)
    for values in product(*factors.values()):
        row = dict(zip(names, values, strict=True))
        if any(block.items() <= row.items() for block in blocks):
            continue
        for tag in combinations(row.items(), strength):
            by_interaction[tag].append(len(candidates))
        candidates.append(row)
    if not candidates:
        raise ValueError("No feasible configurations")

    possible = len(by_interaction)
    scores = [comb(len(names), strength)] * len(candidates)
    rows = []
    while by_interaction and (limit is None or len(rows) < limit):
        # list.index returns the first maximum, preserving the input order.
        row = candidates[scores.index(max(scores))]
        rows.append(row)
        for tag in combinations(row.items(), strength):
            for index in by_interaction.pop(tag, ()):
                scores[index] -= 1

    result = dict(
        strength=strength,
        feasible=len(candidates),
        selected=len(rows),
        covered=possible - len(by_interaction),
        possible=possible,
        complete=not by_interaction,
    )
    if level:
        result["rows"] = rows
    if level >= 2:
        result.update(excluded=total - len(candidates), untested=len(candidates) - len(rows))
    if level >= 3:
        result["missing"] = [dict(tag) for tag in by_interaction]
    return result


@operation("offline screen", "selected", "total", summary=lambda r: dict(skipped=len(r["skipped"])))
def screen(
    routes: list[str],
    suites: list[str],
    *,
    anchor: str,
    per_route: int = 2,
    eligible: dict[str, list[str]] | None = None,
    verbosity: int = 1,
) -> dict:
    """Assign a shared anchor and rotate scarce slots toward less sampled suites.

    Rows describe what to investigate. Even a complete design says nothing about
    entitlement, available capacity or the reliability of a participant.
    """
    from aieval.access import load_registry
    from aieval.catalog import SUITES

    level = detail(verbosity)
    _names(routes, "routes")
    _names(suites, "suites")
    catalog = load_registry()
    if set(routes) - catalog.routes.keys() or set(suites) - SUITES.keys():
        raise ValueError("Unknown route or suite")
    if anchor not in suites or type(per_route) is not int or not 1 <= per_route <= len(suites):
        raise ValueError("Choose an included anchor and a valid panel size")
    if eligible is None:
        eligible = dict.fromkeys(routes, suites)
    # If eligibility is provided, require an explicit decision about every route.
    # An empty list excludes a participant. Never fill gaps by silently widening it.
    if not isinstance(eligible, dict) or eligible.keys() != set(routes):
        raise ValueError("Supply eligible suites for every selected route")

    counts = Counter()
    cells = []
    skipped = {}
    for name in routes:
        choices = eligible[name]
        if choices != []:
            _names(choices, "eligible suites")
        if set(choices) - set(suites):
            raise ValueError("Eligibility references an unselected suite")
        if anchor not in choices:
            skipped[name] = "anchor unavailable"
            continue
        # Ties follow suite order. The anchor keeps all sampled arms connected.
        others = sorted((s for s in suites if s != anchor and s in choices), key=counts.__getitem__)
        for suite in [anchor, *others[: per_route - 1]]:
            cells.append(dict(route=name, suite=suite))
            counts[suite] += 1

    result = dict(
        anchor=anchor,
        selected=len(cells),
        total=len(routes) * len(suites),
        skipped=skipped,
        coverage={s: counts[s] for s in suites},
    )
    if level:
        result["cells"] = cells
    if level >= 2:
        result["untested"] = result["total"] - len(cells)
        result["uncovered_suites"] = [s for s in suites if not counts[s]]
    if level >= 3:
        result["eligible"] = {name: list(values) for name, values in eligible.items()}
    return result


@operation("offline paired schedule", "pairs", "assignments", "ab", "ba")
def paired_schedule(
    suite: str,
    baseline_ids: list[str],
    candidate_ids: list[str],
    *,
    baseline_settings: dict,
    candidate_settings: dict,
    baseline_cases_sha256: str | None = None,
    candidate_cases_sha256: str | None = None,
    seed: int = 2026,
) -> dict:
    """Check two ordered selections and preview one trial per arm without loading cases.

    Each first_arm entry names the lead for that position (1 baseline, 2 candidate).
    Supply both selections' "cases" digests to check prompt and grading key identity.
    Route support and permission to execute remain separate campaign checks.
    """
    from aieval import campaign, catalog, runner

    if not isinstance(suite, str) or suite not in catalog.SUITES or type(seed) is not int:
        raise ValueError("Choose a known suite and an integer seed")
    _names(baseline_ids, "baseline case IDs")
    _names(candidate_ids, "candidate case IDs")
    if baseline_ids != candidate_ids:
        raise ValueError("Both arms require the same case IDs in the same order")
    if (
        not isinstance(baseline_settings, dict)
        or not isinstance(candidate_settings, dict)
        or runner.encode(baseline_settings) != runner.encode(candidate_settings)
    ):
        raise ValueError("Both arms require matching generation settings")

    digests = [d for d in (baseline_cases_sha256, candidate_cases_sha256) if d is not None]
    if any(not isinstance(d, str) or not re.fullmatch("[0-9a-f]{64}", d) for d in digests):
        raise ValueError("Expected a lowercase SHA-256 case digest")
    if len(digests) == 2:
        if digests[0] != digests[1]:
            raise ValueError("Selected case digests differ")
        status("offline paired schedule case digests match")
    elif digests:
        status("warning offline paired schedule skipped case comparison with only one digest")

    pairs = len(baseline_ids)
    first_arm = campaign._first_arm(pairs, seed)
    return dict(
        suite=suite,
        pairs=pairs,
        assignments=2 * pairs,
        first_arm=first_arm,
        ab=first_arm.count(1),
        ba=first_arm.count(2),
    )


@operation("simulated rehearsal", "assigned", "completed")
def rehearse(
    routes: list[str],
    suites: list[str],
    *,
    anchor: str,
    per_route: int = 2,
    eligible: dict[str, list[str]] | None = None,
    seed: int = 2026,
    cases: int = 1,
    simulator: str | None = None,
    allow_code: bool = False,
    verbosity: int = 1,
) -> dict:
    """Rehearse only the selected cells against local data with synthetic replies.

    Each suite shares the same case sample across routes. Temporary plans and
    dummy replies disappear when this function returns, including on failure.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from aieval import campaign
    from aieval.access import Access, load_registry

    level = detail(verbosity)
    # Reuse the same selected cells for execution and the audit report.
    design = screen(
        routes,
        suites,
        anchor=anchor,
        per_route=per_route,
        eligible=eligible,
        verbosity=max(1, level),
    )
    by_suite = defaultdict(list)
    for cell in design["cells"]:
        by_suite[cell["suite"]].append(cell["route"])
    if not by_suite:
        raise ValueError("No eligible cells to rehearse")
    if "humaneval" in by_suite and allow_code is not True:
        raise ValueError("HumanEval requires explicit code consent")
    if any(s.startswith("tau-") for s in by_suite) and not simulator:
        raise ValueError("Interactive suites require a simulator alias")
    if type(cases) is not int or cases < 1:
        raise ValueError("Choose a positive number of cases per suite")

    results = []
    with TemporaryDirectory() as tmp:
        # No local profile, runtime, active budget or approval enters the run.
        access = Access(Path(tmp) / "empty", registry=load_registry())
        for suite, names in by_suite.items():
            folder = Path(tmp) / suite
            frozen = campaign.create(
                folder,
                access,
                routes=names,
                suites=[suite],
                limit=cases,
                seed=seed,
                simulator=simulator if suite.startswith("tau-") else None,
            )
            for cell in frozen["cells"]:
                campaign.exercise(
                    folder, access, cell["number"], rehearsal=True, allow_code=allow_code
                )
            # Read back the sealed assignments. Synthetic pass rates have no
            # scientific meaning, so only report counts and provenance.
            report = campaign.report(folder, rehearsal=True)
            if report["completed"] != len(names):
                raise ValueError("Incomplete synthetic rehearsal")
            results.append(
                dict(
                    suite=suite,
                    routes=names,
                    assigned=sum(c["assigned"] for c in frozen["cells"]),
                    cases_sha256=frozen["selections"][suite]["cases"],
                )
            )

    result = dict(
        mode="synthetic",
        completed=design["selected"],
        assigned=sum(r["assigned"] for r in results),
        seed=seed,
    )
    if level:
        result["suites"] = results
    if level >= 2:
        result["design"] = design
    return result
