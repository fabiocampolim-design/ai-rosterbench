"""Offline coverage counts. No arbitrary provider field names or values leave this module."""

import json
from collections import Counter

from ..diagnostics import operation
from .traffic import _DIAGNOSTICS, read_call, verify_call

# Display a stable vocabulary. Native files retain vendor extensions of any shape.
_FIELDS = """
id object created created_at model modelVersion responseId system_fingerprint
service_tier provider provider_name status error error.code error.type stop_reason
stop_sequence finish_reason temperature top_p max_tokens max_output_tokens
choices choices.finish_reason choices.message.content choices.message.reasoning
choices.message.reasoning_content choices.message.tool_calls choices.logprobs
choices.message.refusal choices.message.annotations choices.message.reasoning_details
content content.type content.text content.thinking content.citations
output output.type output.content output.summary reasoning.effort incomplete_details
candidates candidates.finishReason candidates.safetyRatings candidates.avgLogprobs
candidates.groundingMetadata candidates.content.parts.text promptFeedback
usageMetadata.promptTokenCount usageMetadata.totalTokenCount usageMetadata.candidatesTokenCount
usageMetadata.thoughtsTokenCount usageMetadata.cachedContentTokenCount
usageMetadata.promptTokensDetails usageMetadata.candidatesTokensDetails
usageMetadata.toolUsePromptTokenCount x_groq.id x_groq.seed usage_breakdown
usage.prompt_tokens usage.completion_tokens usage.total_tokens usage.input_tokens
usage.output_tokens usage.input_tokens_details.cached_tokens usage.output_tokens_details.reasoning_tokens
usage.completion_tokens_details.reasoning_tokens usage.prompt_tokens_details.cached_tokens
usage.prompt_cache_hit_tokens usage.prompt_cache_miss_tokens usage.cache_creation_input_tokens
usage.cache_read_input_tokens usage.cache_creation usage.server_tool_use usage.service_tier
usage.cost usage.cost_details usage.queue_time usage.prompt_time usage.completion_time usage.total_time
usage.prompt_tokens_details.cache_write_tokens usage.is_byok timings
thread_id session_id item.type item.text message.model message.usage result
modelUsage is_error num_turns total_cost_usd duration_ms duration_api_ms rate_limit_info
usage.cached_input_tokens usage.reasoning_output_tokens
""".split()


def _present(obj, path):
    if not path:
        return obj is not None
    if isinstance(obj, list):
        return any(_present(element, path) for element in obj)
    return isinstance(obj, dict) and path[0] in obj and _present(obj[path[0]], path[1:])


def _native_fields(request, response, raw, kind):
    result = {
        "request." + k
        for k in (
            "method",
            "endpoint",
            "headers",
            "quote",
            "binding",
            "headroom",
            "binary_sha256",
            "argv",
            "sandbox",
        )
        if request.get(k) is not None
    }
    if kind == "http":
        result.update("header." + name for name in response["headers"] if name in _DIAGNOSTICS)
        result.update(
            "transport." + k
            for k in ("headers_ms", "body_ms", "http_version")
            if response.get("transport", {}).get(k) is not None
        )
        lines = [raw]
    else:
        result.update(("client.exit_code", "client.stdout", "client.stderr"))
        if response["network"]["status"] == "sampled":
            result.add("client.tcp_samples")
        lines = raw.splitlines()
    for line in lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            result.update(field for field in _FIELDS if _present(obj, field.split(".")))
        except ValueError, TypeError, RecursionError:
            result.add("unparsed_body")
    return result


@operation(
    "offline route audit",
    summary=lambda r: dict(
        total=sum(r["counts"].values()),
        invalid=r["counts"]["invalid"],
        incomplete=r["counts"]["incomplete"],
    ),
)
def by_route(access, budget=None):
    rows = {}
    counts = Counter()
    for row in access.ledger.history(budget):
        outcome = verify_call(access.folder, row)
        counts[outcome] += 1
        fields = set()
        quote = {}
        if outcome in ("http", "client"):
            request, _, response, raw = read_call(access.folder, row)
            fields = _native_fields(request, response, raw, outcome)
            quote = request.get("quote", {})
        # Retired and pre-policy records must not be relabeled from the current registry.
        key = (row["route"], quote.get("provider"), quote.get("lane"), quote.get("protocol"))
        item = rows.setdefault(
            key,
            dict(
                route=key[0],
                provider=key[1],
                lane=key[2],
                protocol=key[3],
                calls=0,
                evidence=Counter(),
                fields=Counter(),
            ),
        )
        item["calls"] += 1
        item["evidence"][outcome] += 1
        item["fields"].update(sorted(fields))
    return dict(counts=counts, routes=sorted(rows.values(), key=lambda r: r["route"]))
