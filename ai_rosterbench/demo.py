"""Build the fictional demonstration from hand-authored outcomes, entirely offline."""

import json
import sys
from hashlib import sha256
from itertools import combinations

# Each column is the same invented case across participants in a row.
# A pass is +, a failure is -, and ! marks an invalid action. Missing
# trailing cases are unscored. No model output or measured grade is used.
NAMES = ("demo-cedar", "demo-fern", "demo-reed", "demo-birch")
ACTIVITIES = {
    "state": (
        "Correct state, timeout handling and explicit finish",
        "+++!+-",
        "++-++-",
        "-+!+-+",
        "++",
    ),
    "agent": (
        "Actions accepted and task completed in a simulated dialogue",
        "+!++-+",
        "++!+++",
        "++--!+",
        "!!++++",
    ),
    "reasoning": ("Correct answer in the required format", "++--+-", "+--+++", "++-+-+", "-++--+"),
    "reasoning_correct": (
        "Correct answer regardless of format",
        "+++++-",
        "+--+++",
        "++++-+",
        "+++--+",
    ),
    "instructions": ("All instructions satisfied", "-++-++", "++-++-", "++----", "+-++-+"),
    "python": ("Raw submission passes the example checks", "++--+-", "+-+-+-", "--++--", "++--++"),
    "python_clean": (
        "Same submission after formatting cleanup",
        "++-+++",
        "+++++-",
        "+-+++-",
        "++-+++",
    ),
}


def build_demo():
    """Recompute all counts and complementary coverage from the published fixture."""
    people = {
        name: dict(provider=provider, model=name, kind=kind, effort="fixed")
        for name, provider, kind in zip(
            NAMES,
            ("demo-grove", "demo-grove", "demo-pond", "demo-hill"),
            ("remote_api", "remote_api", "local_model", "agent_cli"),
            strict=True,
        )
    }
    activities, sources = {}, {}
    for number, (key, (description, *columns)) in enumerate(ACTIVITIES.items(), 1):
        cases = 6
        results = dict(zip(NAMES, columns, strict=True))
        if any(not 0 < len(s) <= cases or set(s) - set("+-!") for s in columns):
            raise ValueError("Invalid synthetic outcome")
        sources[str(number)] = sha256(json.dumps(results, sort_keys=True).encode()).hexdigest()
        complete = [n for n, s in results.items() if len(s) == cases]
        passed = {n: {i for i, c in enumerate(s) if c == "+"} for n, s in results.items()}
        scores = {n: dict(passed=len(passed[n]), scored=len(s)) for n, s in results.items()}
        groups = []
        for size in (2, 3):
            for group in combinations(complete, size):
                solved = set().union(*(passed[n] for n in group))
                item = dict(members=list(group), union=len(solved))
                if size == 2 and key in ("state", "agent"):
                    left, right = group
                    item["invalid_overlap"] = {
                        a: sum(results[a][i] == "!" for i in passed[b])
                        for a, b in ((left, right), (right, left))
                    }
                groups.append(item)
        activities[key] = dict(
            panel=number, cases=cases, description=description, scores=scores, groups=groups
        )
    return dict(
        schema=1,
        version="synthetic-v1",
        status="synthetic",
        qualified=[],
        sources=sources,
        configurations=people,
        activities=activities,
    )


def demo_bytes():
    """Stable serialization shared by the public build and the offline verifier."""
    return (json.dumps(build_demo(), sort_keys=True, indent=2) + "\n").encode()


if __name__ == "__main__":
    print("AI RosterBench | offline synthetic demonstration started", file=sys.stderr)
    sys.stdout.buffer.write(demo_bytes())
    print(
        "AI RosterBench | synthetic demonstration ready",
        len(ACTIVITIES),
        "activities",
        file=sys.stderr,
    )
