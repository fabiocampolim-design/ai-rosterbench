"""Native case adapters. Only prompt data goes to direct participants."""

import gzip
import json
import re
from dataclasses import dataclass
from typing import Callable

from . import tau
from .assets import asset, runtime

MATH = ("6b_finetuning", "6b_verification", "175b_finetuning", "175b_verification")
TAU = {"gpt-4o": 4, "sonnet-35-new": 8}
SUITES = {
    "gsm8k": dict.fromkeys(MATH, 1),
    "ifeval": {"gpt4": 1},
    "ifeval-literal": {"gpt4": 1},
    "ifeval-current": {},
    "tau-airline": {**TAU, "sonnet-35-new-raw": 8},
    "bbh": {"direct": 1, "cot": 1},
    "tau-retail": TAU,
    "humaneval": {},
}


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    key: dict


@dataclass
class Suite:
    name: str
    cases: list[Case]
    grade: Callable
    read: Callable | None = None

    def __post_init__(self):
        if not self.cases or len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("empty suite or duplicate case ID")

    def archive(self, model):
        if model not in SUITES[self.name]:
            raise ValueError("unknown archive")
        records = self.read(model)
        if set(records) != {(c.id, t) for c in self.cases for t in range(SUITES[self.name][model])}:
            raise ValueError("archive trials do not match suite")
        return records


def lines(name):
    return [json.loads(s) for s in asset(name).read_text().splitlines()]


def number(text):
    match = re.search(r"#### (\-?[0-9\.,]+)", text)
    return match[1].replace(",", "") if match else None


def math_suite():
    cases = [Case(str(i), row["question"], row) for i, row in enumerate(lines("test.jsonl"))]

    def read(model):
        result = {}
        for case, row in zip(cases, lines("example_model_solutions.jsonl"), strict=True):
            if (
                case.prompt != row["question"]
                or case.key["answer"].replace("#### ", "A: ") != row["ground_truth"]
            ):
                raise ValueError("misaligned math archive")
            # "A:" also occurs within questions about job A. Normalize line starts only.
            output = re.sub(r"(?m)^A: ", "#### ", row[model]["solution"])
            result[case.id, 0] = dict(output=output, label=row[model]["is_correct"])
        return result

    def grade(case, output):
        expected = number(case.key["answer"])
        if expected is None:
            raise ValueError("invalid GSM8K key")
        value = number(output)
        return {"pass": expected == value, "extracted": value}

    return Suite("gsm8k", cases, grade, read)


def instructions(name):
    import random

    runtime("ifeval")
    from instruction_following_eval import evaluation_lib as lib

    cases = [
        Case(str(row["key"]), row["prompt"], row)
        for row in lines("input_data.jsonl" if name == "ifeval-current" else "input_2023.jsonl")
    ]

    def grade(case, output):
        inp = lib.InputExample(**case.key)
        responses = {case.prompt: output}
        # The upstream checker silently draws random ASCII letters for "#" and "!".
        # Give both metrics identical, per-case draws. Avoid mutating the process RNG.
        from instruction_following_eval import instructions as checks

        symbols = [
            kw["letter"] for kw in inp.kwargs if "letter" in kw and not kw["letter"].isalpha()
        ]

        class LiteralRandom(random.Random):
            def choice(self, seq):
                if (
                    symbols
                    and name == "ifeval-literal"
                    and seq == list(checks.string.ascii_letters)
                ):
                    return symbols[0]
                return super().choice(seq)

        original = checks.random
        try:
            checks.random = LiteralRandom(inp.key)
            strict = lib.test_instruction_following_strict(inp, responses)
            checks.random = LiteralRandom(inp.key)
            loose = lib.test_instruction_following_loose(inp, responses)
        finally:
            checks.random = original
        return {
            "random_letter_fallback": bool(symbols) and name != "ifeval-literal",
            "pass": strict.follow_all_instructions,
            "loose": loose.follow_all_instructions,
            "strict_flags": strict.follow_instruction_list,
            "loose_flags": loose.follow_instruction_list,
        }

    def read(model):
        rows = lines("input_response_data_gpt4_20231107_145030.jsonl")
        by_prompt = {row["prompt"]: row["response"] for row in rows}
        if len(rows) != len(by_prompt) or len(rows) != len(cases):
            raise ValueError("duplicate or missing prompts")
        return {(c.id, 0): dict(output=by_prompt[c.prompt]) for c in cases}

    return Suite(name, cases, grade, read)


def load(name, *, check_state=False):
    if name not in SUITES:
        raise ValueError(f"unknown suite: {name}")
    if name == "bbh":
        return bbh()
    if name == "gsm8k":
        return math_suite()
    if name.startswith("ifeval"):
        return instructions(name)
    if name.startswith("tau-"):
        domain = name.removeprefix("tau-")
        env = tau.environment(domain)
        cases = [Case(str(i), env.wiki, t.model_dump()) for i, t in enumerate(env.tasks)]
        return Suite(
            name,
            cases,
            lambda c, y: tau.replay(env, c, y, check_state=check_state),
            lambda m: tau.archive(env, domain, m),
        )
    from .sandbox import grade

    with gzip.open(asset("HumanEval.jsonl.gz"), "rt") as f:
        return Suite(name, [Case(x["task_id"], x["prompt"], x) for x in map(json.loads, f)], grade)


def bbh():
    import tarfile

    with tarfile.open(asset("bbh.tar.gz")) as tar:
        root = tar.getnames()[0].split("/")[0]
        cases = []
        for path in sorted(tar.getnames()):
            if not path.startswith(root + "/bbh/") or not path.endswith(".json"):
                continue
            group = path.split("/")[-1][:-5]
            for i, row in enumerate(json.load(tar.extractfile(path))["examples"]):
                cases.append(Case(f"{group}/{i}", row["input"], row))

    def read(model):
        records = {}
        with tarfile.open(asset("bbh.tar.gz")) as tar:
            for path in tar.getnames():
                if f"/code-davinci-002-{model}/" not in path or not path.endswith(".json"):
                    continue
                group = path.split("/")[-1].split("_few_shot")[0]
                reference = (
                    json.load(tar.extractfile(path[:-5] + "_eval_metrics.jsonl"))["accuracy"] / 100
                )
                outputs = json.load(tar.extractfile(path))["outputs"]
                selected = [c for c in cases if c.id.startswith(group + "/")]
                for c, r in zip(selected, outputs, strict=True):
                    if c.prompt not in r["input"] or c.key["target"] != r["target"]:
                        raise ValueError("unmatched subtask")
                    records[c.id, 0] = dict(output=r["prediction"], reference_accuracy=reference)
        return records

    def grade(c, output):
        if "So the answer is " in output:
            output = output.rsplit("So the answer is ", 1)[1].strip().removesuffix(".")
        return {"pass": output.strip() == c.key["target"]}

    return Suite("bbh", cases, grade, read)
