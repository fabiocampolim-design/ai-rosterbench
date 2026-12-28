"""Explicit, loopback-only Chat Completions transport. No credential discovery or retries."""

import copy
import http.client
import json
import time
from urllib.parse import urlsplit

from . import tau
from .runner import encode


class Local:
    def __init__(self, endpoint, model, tokens, temperature, timeout):
        url = urlsplit(endpoint)
        if (
            url.scheme != "http"
            or url.hostname != "127.0.0.1"
            or url.username is not None
            or url.port is None
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("expected http://127.0.0.1:PORT")
        if not 1 <= tokens <= 65536 or not 0 <= temperature <= 2 or not 0 < timeout <= 3600:
            raise ValueError("invalid generation limits")
        self.port = url.port
        self.model = model
        self.tokens = tokens
        self.temperature = temperature
        self.timeout = timeout
        self.calls = []

    def chat(self, messages, tools=None):
        payload = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.tokens,
        )
        if tools:
            payload["tools"] = tools
        start = time.monotonic()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                encode(payload).encode(),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"local model HTTP {response.status}")
            body = response.read(4_194_305)
            if len(body) > 4_194_304:
                raise ValueError("oversized response")
            data = json.loads(body)
        finally:
            conn.close()
        choice = data["choices"][0]
        self.calls.append(
            dict(
                usage=data.get("usage"),
                model=data.get("model"),
                finish=choice.get("finish_reason"),
                elapsed_s=time.monotonic() - start,
            )
        )
        m = choice["message"]
        if m["role"] != "assistant":
            raise ValueError("wrong response role")
        return {k: m[k] for k in ("role", "content", "tool_calls") if k in m}

    def solve(self, suite, case, simulator=None):
        self.calls.clear()
        if suite.startswith("tau-"):
            if simulator is None or simulator is self:
                raise ValueError("use a distinct client for the user simulator")
            simulator.calls.clear()
            result = interact(suite[4:], case, self, simulator)
            return dict(
                output=result, usage={"agent": self.calls.copy(), "user": simulator.calls.copy()}
            )
        prompt = direct_prompt(suite, case.prompt)
        message = self.chat([{"role": "user", "content": prompt}])
        return dict(output=message["content"], usage={"model": self.calls.copy()})


def direct_prompt(suite, text):
    if suite == "gsm8k":
        return (
            text
            + "\nEnd with a new line containing #### followed by a space and the numeric answer."
        )
    if suite == "bbh":
        return text + "\nReturn only the answer. For multiple choice use the letter in parentheses."
    if suite == "humaneval":
        return (
            "Return only the missing Python function body with indentation, without Markdown.\n"
            + text
        )
    return text


def interact(domain, case, agent, simulator):
    env = tau.environment(domain)
    from tau_bench.envs.user import build_system_prompt
    from tau_bench.types import Action

    env.task = env.tasks[int(case.id)].model_copy(deep=True)
    user_messages = [
        dict(role="system", content=build_system_prompt(env.task.instruction)),
        dict(role="user", content="Hi! How can I help you today?"),
    ]

    def reply():
        msg = simulator.chat(copy.deepcopy(user_messages))
        user_messages.append(msg)
        return msg["content"]

    class User:
        def step(self, content):
            user_messages.append(dict(role="user", content=content))
            return reply()

        def get_total_cost(self):
            return 0.0

    env.user = User()
    messages = [dict(role="system", content=env.wiki), dict(role="user", content=reply())]
    for _ in range(30):
        message = agent.chat(copy.deepcopy(messages), copy.deepcopy(env.tools_info))
        messages.append(message)
        name, args = tau.action(message)
        result = env.step(Action(name=name, kwargs=copy.deepcopy(args)))
        if name == "respond":
            messages.append(dict(role="user", content=result.observation))
        else:
            messages.append(
                dict(
                    role="tool",
                    name=name,
                    content=result.observation,
                    tool_call_id=message["tool_calls"][0]["id"],
                )
            )
        if result.done:
            break
    return messages
