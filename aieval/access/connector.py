"""A single entry point with distinct contracts for a model call and a product turn."""

import asyncio
from hashlib import sha256

from ..diagnostics import operation
from .agents import AgentPlan, AgentRequest, AgentResult, _run_agent
from .contracts import InferenceRequest, Inspection, Result
from .engine import Inference, preview_counts, result_counts
from .errors import Refused
from .fixtures import agent_events, simulation
from .quota import status_commands
from .registry import ROOT, Registry, load_registry
from .runtime import AgentRuntime


class Connector(Inference):
    """Default to offline operation. One explicit fingerprint permits at most one live run."""

    def __init__(
        self,
        registry: Registry | None = None,
        *,
        runtime: AgentRuntime | None = None,
        live_fingerprint: str | None = None,
        on_dispatch=None,
        on_response=None,
    ):
        super().__init__(
            registry or load_registry(),
            live_fingerprint=live_fingerprint,
            on_dispatch=on_dispatch,
            on_response=on_response,
        )
        self.runtime = runtime

    @operation("offline preview", summary=preview_counts, batch=True)
    async def preview(self, request: InferenceRequest | AgentRequest) -> Inspection | AgentPlan:
        route = self.registry.resolve(request.route_id)
        if isinstance(request, InferenceRequest):
            if route.lane.program:
                raise Refused("Agent routes require AgentRequest")
            return await super().preview(request)
        if not isinstance(request, AgentRequest) or not route.lane.program:
            raise Refused("Expected an agent route for AgentRequest")
        plan = await super().preview(request.for_inspection())
        runtime = digest = None
        if self.runtime is not None:
            # A custom profile can select routes, never supply launch flags.
            if route.lane.source_sha256 != sha256((ROOT / "lanes.toml").read_bytes()).hexdigest():
                raise Refused("Unrecognized subscription launch settings")
            runtime, digest = await asyncio.to_thread(self.runtime.inspect, plan.cli_arguments[0])
        login, quota = status_commands(plan.cli_arguments[0])
        return AgentPlan(
            **plan.model_dump(),
            runtime=runtime,
            binary_sha256=digest,
            # Managed send checks the login again at the launch boundary.
            preflight=(login, quota, login),
        )

    @operation("simulated request", summary=result_counts, batch=True)
    async def simulate(
        self, request: InferenceRequest | AgentRequest, answer
    ) -> Result | AgentResult:
        """Parse an illustrative response. This cannot consume or exercise a live grant."""
        if isinstance(request, AgentRequest):
            if not isinstance(answer, str):
                raise Refused("Agent simulations require text")
            plan = await self.preview(request)
            return await _run_agent(plan, fixture=agent_events(plan, answer))
        return await Inference(self.registry, simulator=simulation(self.registry, answer)).run(
            request
        )

    @operation("live request", summary=result_counts, batch=True)
    async def run(self, request: InferenceRequest | AgentRequest) -> Result | AgentResult:
        if isinstance(request, InferenceRequest):
            return await super().run(request)
        plan = await self.preview(request)
        if not plan.runtime:
            raise Refused("Explicit subscription client and dedicated profile required")
        self._consume(plan)
        return await _run_agent(plan, on_dispatch=self._on_dispatch, on_response=self._on_response)
