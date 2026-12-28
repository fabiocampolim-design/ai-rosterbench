"""Validation shared by file import, run recovery and statistical analysis."""

import json
import math
import sys


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    return value


def decode(text):
    return json.loads(text, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)


def nonnegative(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def validate_cost(answer):
    if not isinstance(answer, dict) or (
        answer.get("cost") is not None and not nonnegative(answer["cost"])
    ):
        raise ValueError("invalid answer or cost")


def validate_trial(row):
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("id"), str)
        or type(row.get("trial")) is not int
        or not nonnegative(row.get("elapsed_s"))
    ):
        raise ValueError("invalid trial metadata")
    if row.get("status") == "scored":
        grade = row.get("grade")
        if not isinstance(grade, dict) or type(grade.get("pass")) is not bool:
            raise ValueError("invalid grade")
    elif row.get("status") not in ("participant_error", "grader_error"):
        raise ValueError("unknown trial status")
    validate_cost(row.get("answer", {}))


def validate_assignments(plan, rows):
    """Each assigned case and repetition must occur exactly once, including errors."""
    ids, n = plan["ids"], plan["trials"]
    if (
        type(n) is not int
        or n < 1
        or not ids
        or len(rows) != len(ids) * n
        or not all(isinstance(i, str) for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("expected a complete run with unique case IDs")
    missing = {(i, t) for i in ids for t in range(n)}
    for row in rows:
        validate_trial(row)
        slot = row["id"], row["trial"]
        if slot not in missing:
            raise ValueError("duplicate or unassigned trial")
        missing.remove(slot)
