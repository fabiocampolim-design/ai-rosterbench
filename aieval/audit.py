"""Independent comparison targets for complete archived runs. Never change individual grades."""

import math

from .runner import digest

_IFEVAL = {
    "evaluation_lib.py",
    "instructions.py",
    "instructions_registry.py",
    "instructions_util.py",
    "punkt_tab.zip",
}
_OLD = _IFEVAL | {"input_2023.jsonl", "input_response_data_gpt4_20231107_145030.jsonl"}
INPUTS = {
    "tau-airline": {"tau-env.tar.gz", "tau.tar.gz"},
    "tau-retail": {"tau-env.tar.gz", "tau.tar.gz"},
    "bbh": {"bbh.tar.gz"},
    "gsm8k": {"test.jsonl", "example_model_solutions.jsonl"},
    "humaneval": {"HumanEval.jsonl.gz"},
    "ifeval": _OLD,
    "ifeval-literal": _OLD,
    "ifeval-current": _IFEVAL | {"input_data.jsonl"},
}


def input_digest(suite, sources):
    """Pin every asset of this suite, including its archive and evaluator."""
    names = INPUTS.get(suite, set(sources))
    if missing := names - sources.keys():
        raise ValueError(f"missing suite sources: {sorted(missing)}")
    return digest({key: sources[key] for key in names})


def attempt_digest(rows):
    """Compare ordered outputs and grading details independently of run time."""
    return digest(
        [
            [
                r["id"],
                r["trial"],
                r["status"],
                r.get("answer", {}).get("output"),
                r.get("grade"),
                r.get("error"),
            ]
            for r in rows
        ]
    )


# τ-bench README at 59a200c6. Entries correspond to all-success k=1..4.
TAU = {
    ("tau-retail", "gpt-4o"): [0.604, 0.491, 0.430, 0.383],
    ("tau-retail", "sonnet-35-new"): [0.692, 0.576, 0.509, 0.462],
    ("tau-airline", "gpt-4o"): [0.420, 0.273, 0.220, 0.200],
    ("tau-airline", "sonnet-35-new"): [0.460, 0.326, 0.263, 0.225],
}
# Zhou et al., Table 3, reported to 0.01 percentage points.
IFEVAL = {
    "pass@1": 0.7689,
    "instruction_strict": 0.8357,
    "prompt_loose": 0.7930,
    "instruction_loose": 0.8537,
}


def assess(s):
    suite = s["suite"]
    if s["scored"] != s["assigned"]:
        return dict(result="invalid")
    if s["mode"] == "control":
        return dict(result="control", all_pass=s["passed"] == s["assigned"])
    if s["mode"] != "archive":
        return dict(result="new run")
    if s["cases"] != s["total_cases"]:
        return dict(result="partial")
    model = s["participant"].removesuffix("-raw")
    differences = {}
    reference = {}
    if suite.startswith("tau-"):
        reference = {f"pass^{i}": v for i, v in enumerate(TAU[suite, model], 1)}
        if s["observation_differences"]:
            differences["tool_observations"] = s["observation_differences"]
    if suite.startswith("ifeval"):
        reference = IFEVAL
    if suite == "bbh":
        differences.update(s.get("subtask_disagreements", {}))
    tolerance = 0.00005000001 if suite.startswith("ifeval") else 0.00050000001
    for key, value in reference.items():
        if not math.isclose(s[key], value, abs_tol=tolerance):
            differences[key] = dict(reference=value, observed=s[key])
    if s.get("archive_disagreements"):
        differences["labels"] = s["archive_disagreements"]
    return dict(
        result="different" if differences else "match", differences=differences, reference=reference
    )
