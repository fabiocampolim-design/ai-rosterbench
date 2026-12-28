"""No sockets, credentials, subscription clients or model downloads in these tests."""

import asyncio
import hashlib
import json
import tempfile
import unittest
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import Mock, patch

import httpx2 as httpx
import pytest
from pydantic import BaseModel, ValidationError

from aieval.access import (
    Controls,
    CredentialManager,
    Effort,
    Inference,
    InferenceRequest,
    OutputMode,
    Refused,
    Turn,
    Unavailable,
    load_registry,
)
from aieval.access.fixtures import simulation
from aieval.access.inspection import inspection

ROOT = Path(__file__).resolve().parents[1]
PERSONAL = ROOT / "aieval/access/data/routes.json"
REGISTRY = load_registry()
ALIAS = "gpt-6-luna-api"


class Label(BaseModel):
    # This unrelated example demonstrates independence from the notebook form.
    category: str
    score: int


LABEL = Label(category="fruit", score=7)


def request(**options):
    # Validate replacements by constructing the entire request each time.
    return InferenceRequest(
        **(
            {"route_id": ALIAS, "input": "Açai", "instructions": "Classify", "output_type": Label}
            | options
        )
    )


def modified(edit):
    # Edit a disposable copy. Real accounts are never touched.
    data = json.loads(PERSONAL.read_text())
    edit(data)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "accounts.json"
        p.write_text(json.dumps(data))
        return load_registry(p)


class RegistryTests(unittest.TestCase):
    def test_resolution(self):
        r = REGISTRY
        api, cli = r.resolve(ALIAS), r.resolve("gpt-6-luna")
        self.assertIs(api.model, cli.model)
        self.assertIs(api.provider, cli.provider)
        self.assertIsNot(api.account, cli.account)
        self.assertIs(api.caps, api.lane.can)
        self.assertEqual(cli.caps.no_tools(), "checked")
        self.assertEqual(
            [
                x.id
                for x in r.find_routes(
                    model=api.model.id,
                    structured_output=True,
                    tools_disabled=True,
                    identity_verifiable=True,
                    effort=Effort.MEDIUM,
                )
            ],
            [ALIAS],
        )
        self.assertEqual(len(r.routes), 51)
        self.assertIsNot(r.resolve("aieval-groq20").model.developer, r.providers["groq"])
        with self.assertRaises(TypeError):
            r.routes["new"] = api
        with self.assertRaises(ValidationError):
            api.caps.efforts = ()
        with self.assertRaises(ValueError):
            r.resolve("Gpt-6-luna")
        self.assertEqual(r.configuration_sha256, load_registry().configuration_sha256)

    def test_account_selection(self):
        def add(data):
            # A second account may use the same deployment, but references
            # another specifically selected desktop entry.
            data["credentials"]["B"] = {
                "service": "rosterbench",
                "username": "example",
                "provider": "openai",
            }
            data["accounts"]["second"] = {
                "billing": "per-token",
                "credential": "B",
                "provider": "openai",
            }
            data["routes"]["second"] = data["routes"][ALIAS] | {"account": "second"}

        other = modified(add)
        self.assertNotEqual(other.configuration_sha256, REGISTRY.configuration_sha256)
        self.assertIs(other.resolve("second").deployment, other.resolve(ALIAS).deployment)
        self.assertEqual(other.find_routes(account="second")[0].account.credential.id, "B")

    def test_invalid_configuration(self):
        changes = [
            {"deployment": "nonexistent"},
            {"lane": "codex-cli"},
            {"account": "anthropic"},
            {"can": {"efforts": ["turbo"]}},
            {"typo": "a"},
        ]
        for edits in changes:
            with self.subTest(edits=edits), self.assertRaises((KeyError, ValueError)):
                modified(lambda d, edits=edits: d["routes"][ALIAS].update(edits))
        with self.assertRaises(ValueError):
            modified(
                lambda d: (
                    d["credentials"].update(
                        other=dict(service="aieval", provider="google", username="example")
                    ),
                    d["accounts"]["openai"].update(credential="other"),
                )
            )
        with self.assertRaises(ValueError):
            modified(lambda d: d["routes"]["gpt-6-luna"].update(can={"shows_model": True}))

    def test_dates_and_history(self):
        # Synthetic dated promotion, independent of provider price history.
        def promotion(data):
            data["accounts"]["google"]["prices"] = [
                dict(model="google:gemini-4-carbon", per_mtok=[1, 2], valid_until="2026-11-30"),
                dict(model="google:gemini-4-carbon", per_mtok=[3, 4], valid_from="2026-12-01"),
            ]

        route = modified(promotion).resolve("gemini-4-carbon")
        before = route.account.price_on(route.configured_model, date(2026, 11, 30))
        after = route.account.price_on(route.configured_model, date(2026, 12, 1))
        self.assertNotEqual(before.per_mtok, after.per_mtok)
        self.assertFalse(REGISTRY.evidence("gpt-6-luna"))

    def test_storage_adapter(self):
        # Mock the entire desktop API. Verify one exact locator and no fallback,
        # including when the entry is missing, locked or ambiguous.
        item = Mock()
        item.is_locked.return_value = False
        item.get_secret.return_value = b"fake"
        manager = CredentialManager()
        with (
            patch("secretstorage.dbus_init") as bus,
            patch("secretstorage.check_service_availability", return_value=True),
            patch("secretstorage.search_items") as lookup,
        ):
            for alias in (ALIAS, "aieval-groq20"):
                account = (
                    load_registry(desktop={"openai": "rosterbench", "groq": "aieval"})
                    .resolve(alias)
                    .account
                )
                lookup.return_value = [item]
                self.assertNotIn("fake", repr(manager.read(account)))
                lookup.assert_called_with(
                    bus.return_value,
                    {
                        "service": account.credential.service,
                        "username": account.credential.username,
                    },
                )
            item.is_locked.return_value = True
            for items in ([], [item, item], [item]):
                lookup.reset_mock()
                lookup.return_value = items
                with self.assertRaises(Unavailable):
                    manager.read(account)
                self.assertEqual(lookup.call_count, 1)


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Fail loudly if a fixture or preview attempts to use a real network.
        for name in (
            "httpx2.AsyncHTTPTransport.handle_async_request",
            "aieval.access.credentials.CredentialManager.read",
        ):
            guard = patch(name, side_effect=AssertionError("offline only"))
            guard.start()
            self.addCleanup(guard.stop)

    @pytest.mark.usefixtures("expected_snapshot_warning")
    async def test_matrix(self):
        count = 0
        for route in REGISTRY.routes.values():
            for mode in route.modes:
                with self.subTest(route=route.id, mode=mode):
                    answer = "fruit" if mode == OutputMode.TEXT else LABEL
                    q = request(
                        route_id=route.id,
                        output_type=type(answer),
                        mode=mode,
                        controls=Controls(no_tools=mode != OutputMode.TOOL),
                    )
                    engine = Inference(REGISTRY, simulator=simulation(REGISTRY, answer))
                    preview = await engine.preview(q)
                    result = await engine.run(q)
                    self.assertEqual(preview, result.request)
                    self.assertEqual(result.require_output(), answer)
                    self.assertEqual(result.activity.origin, "simulated")
                    self.assertEqual(result.activity.attempts, 1)
                    self.assertTrue(result.verification.identity_verified)
                    self.assertEqual(result.identity.requested_model, route.remote_model_id)
                    self.assertEqual(result.usage.input_tokens, 20)
                    self.assertEqual(result.usage.output_tokens, 10)
                    self.assertIsNone(result.usage.reasoning_tokens)
                    self.assertEqual(
                        preview.request_sha256, hashlib.sha256(preview.raw_body).hexdigest()
                    )
                    self.assertEqual(preview.request_bytes, len(preview.raw_body))
                    self.assertNotIn(b"Authorization", preview.raw_body)
                    self.assertNotIn(b"desktop-", preview.raw_body)
                    count += 1
        self.assertEqual(count, 91)

    async def test_default_locked_and_cli_plans(self):
        engine = Inference(REGISTRY)
        with self.assertRaises(Refused):
            await engine.run(request())
        # An opaque CLI has no captured wire payload and cannot be run.
        for alias in REGISTRY.find_routes(lane="codex-cli") + REGISTRY.find_routes(
            lane="claude-cli"
        ):
            with self.assertRaises(Refused):
                await engine.preview(request(route_id=alias.id))
            controls = Controls(
                no_tools=False,
                no_subagents=False,
                no_retries=False,
                one_request=False,
                no_fallback=False,
                identity="observe",
            )
            q = request(route_id=alias.id, controls=controls, max_tokens=None, output_type=str)
            plan = await engine.preview(q)
            self.assertIsNone(plan.raw_body)
            self.assertIn(alias.remote_model_id, plan.cli_arguments)
            with self.assertRaises(Refused):
                await engine.run(q)

    async def test_blocked_options(self):
        for change in [
            {"model_id": "other"},
            {"provider_id": "groq"},
            {"account_id": "openai-plan"},
            {"lane_id": "codex-cli"},
            {"configuration_sha256": "changed"},
            {"temperature": 0},
            {"top_p": 0.2},
            {"effort": "max"},
            {"tools": ("shell",)},
            {"history": (Turn(role="user", content="history"),)},
            {"mode": "tool"},
            {"route_id": "gemini-3.5-flash-lite"},
            {"input": "sk-" + "A" * 30},
            {"input": "gsk_" + "A" * 40},
        ]:
            with self.subTest(change=tuple(change)), self.assertRaises(Refused):
                await Inference(REGISTRY).preview(request(**change))
        with self.assertRaises(ValidationError):
            request(mode="native", output_type=str)

    async def test_wire_integrity(self):
        q = request(effort="medium")
        plan = await Inference(REGISTRY).preview(q)
        self.assertEqual(plan.payload["input"], [{"role": "user", "content": "Açai"}])
        self.assertEqual(plan.payload["instructions"], q.instructions)
        for change in [
            {"model": "other"},
            {"previous_response_id": "prior"},
            {"store": True},
            {"input": []},
            {"tools": [{"type": "web_search"}]},
            {"instructions": "new"},
            {"reasoning": {"effort": "low"}},
            {"max_output_tokens": 100},
        ]:
            raw = httpx.Request("POST", plan.endpoint, json=plan.payload | change)
            with self.subTest(change=change), self.assertRaises(Refused):
                inspection(REGISTRY, REGISTRY.resolve(ALIAS), q, raw)

    async def test_explicit_history_and_parameters(self):
        # History has to be both present and explicitly permitted by the caller.
        plan = await Inference(REGISTRY).preview(
            request(
                route_id="gemini-3.5-flash-lite",
                controls=Controls(no_history=False),
                mode="prompted",
                temperature=0,
                effort="medium",
                history=(Turn(role="user", content="first"), Turn(role="assistant", content="ok")),
            )
        )
        self.assertEqual(len(plan.payload["contents"]), 3)
        self.assertEqual(
            plan.payload["generationConfig"]["thinkingConfig"]["thinkingLevel"], "MEDIUM"
        )
        self.assertEqual(plan.payload["generationConfig"]["temperature"], 0)

    async def modified_reply(self, modify, *, policy="exact", registry=REGISTRY, **options):
        # Modify the provider response before any SDK interprets or fills defaults.
        async def fake(plan):
            code, d = await simulation(registry, LABEL)(plan)
            modify(d)
            return code, d

        return await Inference(registry, simulator=fake).run(
            request(controls=Controls(identity=policy), **options)
        )

    async def test_identity(self):
        version = "gpt-6-luna-2026-12-01"

        def different(d):
            d["model"] = version

        unexpected = await self.modified_reply(different)
        self.assertEqual(unexpected.error, "identity_mismatch")
        self.assertIsNone(unexpected.output)
        self.assertEqual(unexpected.identity.reported_model, version)
        missing = await self.modified_reply(lambda d: d.pop("model"))
        self.assertEqual(missing.verification.status, "unavailable")
        self.assertIsNone(missing.identity.reported_model)
        self.assertFalse(missing.ok)
        observed = await self.modified_reply(different, policy="observe")
        self.assertTrue(observed.ok and observed.warnings)
        self.assertFalse(observed.verification.identity_verified)
        approved = modified(lambda d: d["routes"][ALIAS].update(approved_reports=[version]))
        mapped = await self.modified_reply(different, registry=approved, policy="approved")
        self.assertEqual(mapped.verification.status, "approved")
        self.assertTrue(mapped.ok)
        self.assertFalse((await self.modified_reply(different, registry=approved)).ok)

    async def test_missing_usage_and_cost(self):
        result = await self.modified_reply(lambda d: d.pop("usage"))
        self.assertIsNone(result.usage.output_tokens)
        self.assertIsNone(result.cost.estimated_usd)
        self.assertIsNone(result.cost.reported_usd)
        self.assertTrue(result.warnings)
        today = datetime.now(UTC).date()
        rate = dict(
            per_mtok=[1, 2], valid_from=today, valid_until=today, source="https://example.org"
        )
        r = await self.modified_reply(
            lambda d: d.update(usage={"input_tokens": 10, "output_tokens": 4}),
            registry=load_registry(rates={"gpt-6.2-sol-api": rate}),
            route_id="gpt-6.2-sol-api",
        )
        self.assertIsNotNone(r.cost.estimated_usd)
        self.assertIsNone(r.cost.reported_usd)

    async def test_malformed_and_unexpected(self):
        bad = await Inference(REGISTRY, simulator=simulation(REGISTRY, "{broken")).run(request())
        self.assertFalse(bad.ok)
        self.assertEqual(bad.activity.attempts, 1)
        self.assertIsNone(bad.output)
        self.assertIsNotNone(bad.response.text)
        wrong = await self.modified_reply(
            lambda d: d.update(reasoning={"effort": "high"}), effort="low"
        )
        self.assertEqual(wrong.error, "effort_mismatch")
        tools = await self.modified_reply(
            lambda d: d["output"].append({"type": "web_search_call", "id": "ws_1"})
        )
        self.assertEqual(tools.error, "unexpected_tools")
        self.assertFalse(tools.ok)
        truncated = await self.modified_reply(lambda d: d.update(status="incomplete"))
        self.assertFalse(truncated.ok)

    async def test_rejected_forced_choice_never_resubmits_or_changes_output_mode(self):
        # Count SDK submissions separately from the final adapter boundary. One
        # local preview precedes the simulated exchange and never hits a provider.
        for detail in (
            {"param": "tool_choice", "message": "synthetic refusal"},
            {"message": 'only "auto" is supported for tool_choice'},
        ):
            sdk, dispatch = [], []
            original = httpx.MockTransport.handle_async_request

            async def observe(transport, req, sdk=sdk, original=original):
                sdk.append(json.loads(req.content))
                return await original(transport, req)

            async def refuse(plan, dispatch=dispatch, detail=detail):
                dispatch.append(plan)
                return 400, {"error": detail}

            q = request(mode="tool", controls=Controls(no_tools=False))
            with patch.object(httpx.MockTransport, "handle_async_request", observe):
                result = await Inference(REGISTRY, simulator=refuse).run(q)
            self.assertEqual(len(dispatch), 1)
            self.assertEqual(sdk, [dispatch[0].payload] * 2)
            self.assertEqual(sdk[0]["tool_choice"], "required")
            self.assertEqual(result.error, "http_400")
            self.assertIsNone(result.output)
            self.assertEqual(result.activity.attempts, 1)
            self.assertEqual(result.activity.retries, 0)
            self.assertNotIn(detail["message"], result.model_dump_json())
            # Chat-compatible endpoints that can downgrade a forced choice
            # must reject this mode even before reaching the SDK.
            for alias in ("local-qwen", "aieval-groq20"):
                with self.assertRaises(Refused):
                    await Inference(REGISTRY, simulator=refuse).run(
                        request(route_id=alias, mode="tool", controls=Controls(no_tools=False))
                    )
            self.assertEqual(len(dispatch), 1)

    async def test_second_sdk_request_is_stopped_at_transport(self):
        from aieval.access import engine

        q = request(mode="tool", controls=Controls(no_tools=False))
        plan = await Inference(REGISTRY).preview(q)
        delivered = []
        rejected = []

        async def refuse(captured):
            delivered.append(captured)
            return 400, {"error": {"param": "tool_choice", "message": "unsupported"}}

        async def resubmit(route, req, client):
            # Simulate an SDK which ignores the request budget after a rejection.
            await client.post(plan.endpoint, content=plan.raw_body)
            try:
                await client.post(plan.endpoint, json=plan.payload | {"tool_choice": "auto"})
            except Refused:
                rejected.append(True)
                raise

        with patch.object(engine, "invoke", resubmit):
            result = await Inference(REGISTRY, simulator=refuse).run(q)
        self.assertEqual(rejected, [True, True])
        self.assertEqual(delivered, [plan])
        self.assertEqual(result.error, "http_400")
        self.assertFalse(result.ok)

    async def test_no_resends(self):
        for code in (401, 429, 500):
            calls = []

            async def fail(plan, calls=calls, code=code):
                calls.append(plan)
                return code, {"error": {"message": "never echo this provider detail"}}

            r = await Inference(REGISTRY, simulator=fail).run(request())
            self.assertEqual(r.error, f"http_{code}")
            self.assertNotIn("never echo", r.model_dump_json())
            self.assertEqual(len(calls), 1)

        async def slow(plan):
            await asyncio.sleep(5)

        r = await Inference(REGISTRY, simulator=slow).run(request(timeout=0.2))
        self.assertFalse(r.ok)
        self.assertEqual(r.activity.retries, 0)

    @pytest.mark.usefixtures("expected_snapshot_warning")
    async def test_every_selectable_effort(self):
        # Exercise every effort offered by an HTTP adapter. Schema generation
        # without instructions is a useful separate case for prompted output.
        for route in REGISTRY.routes.values():
            if not route.modes:
                continue
            for setting in (None, *route.efforts):
                choices = {}
                if route.deployment.temperature:
                    choices["temperature"] = 0.3
                if route.deployment.top_p and route.protocol != "messages":
                    choices["top_p"] = 0.9
                plan = await Inference(REGISTRY).preview(
                    request(
                        route_id=route.id,
                        mode="prompted",
                        effort=setting,
                        instructions="",
                        **choices,
                    )
                )
                self.assertEqual(plan.effort, setting)
                self.assertEqual(plan.byte_counts()["serialized_body"], len(plan.raw_body))

    async def test_final_dispatch_with_in_memory_transport(self):
        # Exercise the otherwise locked branch with an in-memory HTTP transport
        # and dummy SecretStr. The outer guard still blocks every real socket.
        from pydantic import SecretStr

        for alias in (ALIAS, "aieval-haiku45", "gemini-3.5-flash-lite", "local-qwen", "or-glm-5.3"):
            q = request(route_id=alias, output_type=str)
            plan = await Inference(REGISTRY).preview(q)
            manager = Mock()
            manager.read.return_value = SecretStr("test-only-noncredential")
            calls = []

            async def receiver(req, calls=calls, plan=plan):
                calls.append(req)
                code, data = await simulation(REGISTRY, "accepted")(plan)
                return httpx.Response(code, json=data)

            with patch(
                "aieval.access.engine.httpx.AsyncHTTPTransport",
                return_value=httpx.MockTransport(receiver),
            ):
                client = Inference(REGISTRY, live_fingerprint=plan.fingerprint, credentials=manager)
                # Changing even one parameter invalidates the pinned request.
                with self.assertRaises(Refused):
                    await client.run(request(route_id=alias, output_type=str, max_tokens=48))
                self.assertFalse(calls)
                result = await client.run(q)
                self.assertEqual(result.require_output(), "accepted")
                self.assertEqual(calls[0].content, plan.raw_body)
                self.assertNotIn("test-only-noncredential", result.model_dump_json())
                if alias == "local-qwen":
                    manager.read.assert_not_called()
                else:
                    manager.read.assert_called_once_with(REGISTRY.resolve(alias).account)
                # An identical second request still requires a fresh permission.
                with self.assertRaises(Refused):
                    await client.run(q)
                self.assertEqual(len(calls), 1)

    async def test_provider_breakdowns(self):
        # Keep provider-reported amounts independent of list-rate estimates.
        def gateway(d):
            d.update(provider="fixture upstream")
            d["usage"].update(cost=0.001, completion_tokens_details={"reasoning_tokens": 3})

        result = await self.modified_reply(gateway, route_id="or-glm-5.3", mode="prompted")
        self.assertEqual(result.identity.upstream, "fixture upstream")
        self.assertEqual(result.usage.reasoning_tokens, 3)
        self.assertEqual(result.cost.reported_usd, 0.001)
        self.assertNotEqual(result.cost.estimated_usd, result.cost.reported_usd)
        wrong = await self.modified_reply(lambda d: d.update(max_output_tokens=42))
        self.assertEqual(wrong.error, "max_tokens_mismatch")
        missing = await self.modified_reply(
            lambda d: d.pop("modelVersion"), route_id="aieval-google31", mode="prompted"
        )
        self.assertFalse(missing.ok)
        self.assertEqual(missing.verification.status, "unavailable")
        from pydantic_ai.usage import UsageExtractionFailedWarning

        with self.assertWarns(UsageExtractionFailedWarning):
            data = await self.modified_reply(lambda d: d["usage"].update(input_tokens=-1))
        self.assertFalse(data.ok)
        self.assertIsNone(data.usage.input_tokens)

    async def test_immutable_record_and_independent_output(self):
        # Later edits to the consumer's output cannot rewrite the request or
        # the receipt describing what the provider reported.
        result = await Inference(REGISTRY, simulator=simulation(REGISTRY, LABEL)).run(request())
        evidence = result.audit()
        self.assertNotIn("Açai", evidence.model_dump_json())
        self.assertEqual(evidence.version, 1)
        original = result.response.text
        result.output.category = "changed"
        self.assertEqual(result.response.text, original)
        self.assertEqual(evidence, result.audit())
        self.assertEqual(evidence.request_sha256, result.request.request_sha256)
        self.assertEqual(REGISTRY.find_routes(tools_disabled=True, mode="tool"), ())
        with self.assertRaises(ValidationError):
            evidence.activity.attempts = 99
