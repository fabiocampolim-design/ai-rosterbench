"""Sierra τ-bench. Execute actions against reset upstream environments."""

import ast
import copy
import json
import math
import operator

from .assets import runtime
from .evidence import decode


def action(message):
    calls = message.get("tool_calls") or []
    if not calls:
        if not isinstance(message.get("content"), str):
            raise ValueError("missing text")
        return "respond", {"content": message["content"]}
    if len(calls) != 1:
        raise ValueError("expected a single tool call")
    f = calls[0]["function"]
    args = f["arguments"]
    if isinstance(args, str):
        args = decode(args)
    else:
        json.dumps(args, allow_nan=False)
    if (
        not isinstance(args, dict)
        or not isinstance(f.get("name"), str)
        or not f["name"].strip()
        or f["name"] == "respond"
    ):
        raise ValueError("invalid tool request")
    return f["name"], args


def validate_tool_reply(message, name, observation):
    call_id = message["tool_calls"][0].get("id")
    if (
        not isinstance(call_id, str)
        or not call_id.strip()
        or observation.get("tool_call_id") != call_id
        or observation.get("name") != name
    ):
        raise ValueError("unmatched tool observation")


def calculate(expression):
    """Bound arithmetic rather than passing model text to upstream eval()."""
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * visit(node.operand)
        raise ValueError("unsupported operator")

    if (
        not isinstance(expression, str)
        or len(expression) > 512
        or any(c not in "0123456789+-*/(). " for c in expression)
    ):
        return "Error: invalid characters in expression"
    try:
        result = float(visit(ast.parse(expression.strip(), mode="eval").body))
        if not math.isfinite(result):
            raise ValueError("nonfinite result")
        return str(round(result, 2))
    except (ValueError, ArithmeticError, SyntaxError, RecursionError) as e:
        return f"Error: {e}"


class Arithmetic:
    @staticmethod
    def invoke(data, expression):
        return calculate(expression)


def environment(domain):
    runtime("tau")
    from tau_bench.envs import get_env

    env = get_env(domain, "human", "unused", "test", task_index=0)
    env.tools_map["calculate"] = Arithmetic
    return env


class RecordedUser:
    def __init__(self, replies):
        self.replies = iter(replies)

    def step(self, content):
        return next(self.replies)

    def get_total_cost(self):
        return 0.0


def replay(env, case, traj, *, check_state=False):
    from tau_bench.types import Action

    if (
        not isinstance(traj, list)
        or len(traj) < 4
        or len(traj) % 2
        or len(traj) > 62
        or traj[0]["role"] != "system"
        or traj[0]["content"] != env.wiki
        or traj[1]["role"] != "user"
    ):
        raise ValueError("invalid trajectory prefix or length")
    env.task = env.tasks[int(case.id)].model_copy(deep=True)
    env.data = env.data_load_func()
    env.actions = []
    env.user = RecordedUser(m["content"] for m in traj[3::2] if m["role"] == "user")
    calls = drift = 0
    for i in range(2, len(traj), 2):
        message, observation = traj[i : i + 2]
        name, kwargs = action(message)
        tool = name != "respond"
        if message["role"] != "assistant" or observation["role"] != ("tool" if tool else "user"):
            raise ValueError("out of turn")
        if tool:
            validate_tool_reply(message, name, observation)
        result = env.step(Action(name=name, kwargs=copy.deepcopy(kwargs)))
        if tool:
            calls += 1
            drift += not same_observation(result.observation, observation["content"])
        if result.done and i + 2 != len(traj):
            raise ValueError("trailing actions after termination")
    if not result.done and len(traj) < 62:
        raise ValueError("incomplete trajectory")
    grade = {
        "pass": bool(result.reward),
        "tool_calls": calls,
        "observation_differences": drift,
        "steps": (len(traj) - 2) // 2,
        "terminated": result.done,
    }
    if check_state:
        # The original reward checks either outputs or state. On the former path
        # the final database is still intact. Apply the native state test separately.
        outputs = bool(env.task.outputs)
        state = None
        if result.done:
            state = grade["pass"]
            if outputs:
                task = env.task
                try:
                    env.task = task.model_copy(update={"outputs": []})
                    state = bool(env.calculate_reward().info.r_actions)
                finally:
                    env.task = task
        grade.update(
            reward_rule="outputs" if outputs else "state",
            state_matches=state,
            joint_pass=grade["pass"] and state is True,
        )
    return grade


def archive(env, domain, model):
    root, _ = runtime("tau")
    records = {}
    raw = model.endswith("-raw")
    model = model.removesuffix("-raw")
    for row in json.loads((root / f"{model}-{domain}.json").read_text()):
        i = row["task_id"]
        key = str(i), row["trial"]
        if key in records or row["info"]["task"] != env.tasks[i].model_dump():
            raise ValueError(f"duplicate trial or wrong task revision: {key}")
        restored = 0 if raw else restore_payments(row["traj"])
        records[key] = dict(
            output=row["traj"], label=bool(row["reward"]), restored_payments=restored
        )
    return records


def restore_payments(traj):
    """Undo only archived aliasing corroborated by the raw request, never by reward."""
    import re

    restored = 0
    for message in traj:
        for call in message.get("tool_calls") or []:
            f = call["function"]
            if f["name"] != "book_reservation" or not isinstance(f["arguments"], dict):
                continue
            match = re.search(
                r'<antml:parameter name="payment_methods">(.*?)</antml:parameter>',
                message["content"] or "",
                re.S,
            )
            if not match:
                continue
            original = json.loads(match[1])
            saved = f["arguments"]["payment_methods"]
            if saved == original:
                continue
            refunds = [{"payment_id": p["payment_id"], "amount": -p["amount"]} for p in original]
            if saved != original + refunds:
                raise ValueError("unrecognized payment discrepancy")
            f["arguments"]["payment_methods"] = original
            restored += 1
    return restored


def same_observation(actual, recorded):
    """JSON object order is immaterial. Keep numbers, booleans and array order distinct."""
    if actual == recorded:
        return True
    try:
        return json.dumps(decode(actual), sort_keys=True) == json.dumps(
            decode(recorded), sort_keys=True
        )
    except TypeError, ValueError:
        return False
