"""Offline response builders for teaching and testing. Never used by the live path.

The supplied output is the experimenter's answer. We mimic just enough of each
provider's envelope to exercise the same parsing and verification as the client.
"""

from .registry import OutputMode


def simulation(registry, answer):
    # Accept either a literal string or a typed example. Use a string to test
    # malformed JSON. The deliberately small token numbers are invented.
    text = answer if isinstance(answer, str) else answer.model_dump_json()

    async def respond(plan):
        route = registry.resolve(plan.route_id)
        base = {"id": "fixture-001", "model": plan.model}
        if route.protocol == "responses":
            part = {
                "type": "message",
                "id": "msg_offline",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
            if plan.mode == OutputMode.TOOL:
                part = {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "answer",
                    "arguments": text,
                    "status": "completed",
                }
            return 200, dict(
                **base,
                object="response",
                created_at=1,
                status="completed",
                output=[part],
                usage={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            )
        if route.protocol == "google":
            return 200, {
                "modelVersion": plan.model,
                "responseId": "fixture-001",
                "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 20, "totalTokenCount": 30},
            }
        if route.protocol == "messages":
            return 200, dict(
                **base,
                content=[{"type": "text", "text": text}],
                stop_reason="end_turn",
                usage={"input_tokens": 20, "output_tokens": 10},
            )
        return 200, dict(
            **base,
            object="chat.completion",
            created=1,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            usage={"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        )

    return respond


def agent_events(plan, text: str) -> str:
    """Exercise both event parsers without executing a program or reading a profile."""
    import json

    if plan.cli_arguments[0] == "claude":
        events = [
            {"type": "system", "subtype": "init", "tools": []},
            {
                "type": "assistant",
                "message": {"model": plan.model, "content": [{"type": "text", "text": text}]},
            },
            {
                "type": "result",
                "is_error": False,
                "num_turns": 1,
                "stop_reason": "end_turn",
                "result": text,
                "usage": {"input_tokens": 20, "output_tokens": 10},
            },
        ]
    else:
        events = [
            {"type": "thread.started"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
            {"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 10}},
        ]
    return "\n".join(json.dumps(row) for row in events)
