"""Exercise each configured option against a mock transport. Zero inference."""

import json

from ..diagnostics import operation
from .configuration import Preset, parameters
from .errors import Refused
from .options import mapping

SAMPLES = {
    "strict_text_only": True,
    "top_p": 0.85,
    "top_k": 12,
    "temperature": 0.4,
    "min_p": 0.1,
    "seed": 42,
    "presence_penalty": 0.2,
    "frequency_penalty": 0.3,
    "repetition_penalty": 1.1,
    "min_tokens": 1,
    "max_tokens": 128,
    "stop_sequences": ["DONE"],
    "safe_prompt": True,
    "timeout": 50,
    "instructions": "Answer briefly.",
    "identity": "exact",
    "verbosity": "low",
    "reasoning_summary": "auto",
    "history": [{"role": "assistant", "content": "Example."}],
    "output_fields": {"value": "string"},
    "mode": "prompted",
}


def matches(plan, key, value, native):
    if key == "strict_text_only":
        return json.loads(plan.settings_json).get(key) is value
    if key == "timeout":
        return plan.timeout == value
    if key == "mode":
        return plan.mode == value and bool(plan.output_schema_json)
    if key == "output_fields":
        return bool(plan.output_schema_json)
    if key == "identity":
        return plan.controls.identity == value
    if key == "history":
        return plan.history[0].content == value[0]["content"]
    if plan.cli_arguments:
        if native == "stdin prefix":
            return plan.cli_stdin.startswith(value + "\n")
        return plan.cli_arguments[plan.cli_arguments.index(native) + 1] == value
    if key == "instructions":
        return plan.instructions == value
    body = plan.payload
    for part in native.split("."):
        body = body[part]
    return body == (value.upper() if native.endswith("thinkingLevel") else value)


@operation(
    "offline configuration verification",
    batch=True,
    summary=lambda results: dict(
        routes=len(results),
        checks=sum(len(r.get("checks", ())) for r in results.values()),
        failures=sum(len(r.get("failures", ())) for r in results.values()),
        unavailable=sum(r["status"] == "unavailable" for r in results.values()),
    ),
)
async def verify(access, routes):
    results = {}
    for r in routes:
        if r.protocol == "unavailable":
            results[r.id] = {"status": "unavailable"}
            continue
        failures = []
        exercised = []
        options = parameters(r)["options"]
        for k, info in options.items():
            for value in info["enum"] if k in ("mode", "effort") else [SAMPLES[k]]:
                settings = {k: value}
                if k == "mode" and value != "text":
                    settings["output_fields"] = {"value": "string"}
                try:
                    plan = await Preset(version=1, route=r.id, settings=settings).validate(access)
                    if k == "mode" and value == "text":
                        ok = plan.mode == value and not plan.output_schema_json
                    else:
                        ok = matches(plan, k, value, info["native"])
                    if k in mapping(r):
                        alt = await Preset(
                            version=1, route=r.id, native={info["native"]: value}
                        ).validate(access)
                        ok = ok and alt == plan
                    if not ok:
                        raise Refused("Setting lost")
                    exercised.append(k if k not in ("mode", "effort") else f"{k}={value}")
                except ValueError, TypeError, KeyError, IndexError:
                    failures.append(k)
        results[r.id] = dict(
            status="failed" if failures else "offline_pass", checks=exercised, failures=failures
        )
    return results
