"""Frozen campaign rosters and managed benchmark participants.

Only the public prompt or the current role's transcript crosses the adapter.
Each provider invocation still requires its own quote and exact approval.
"""

import asyncio
import math
import random
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from . import catalog, inference, participants, runner, stats
from .access import Connector, Refused
from .access.ledger import charge_picodollars, label
from .access.options import mapping
from .access.provenance import CONNECTOR_SHA256, VERSIONS
from .access.session import (
    DEFAULT_BODY_LIMIT,
    INTERACTIVE_BODY_LIMIT,
    parameter_evidence,
    reservation_micro_usd,
)
from .access.status import routes as inspect_routes
from .access.traffic import verify as verify_http
from .access.traffic import verify_call
from .diagnostics import operation
from .evidence import decode


def _versions(access):
    reg = access.registry
    return dict(
        configuration=reg.configuration_sha256,
        routing=reg.routing_sha256,
        prices=reg.pricing_sha256,
        connector=CONNECTOR_SHA256,
        libraries=dict(VERSIONS),
        sources=runner.digest(runner.SOURCES),
        grader=runner.fingerprint(),
        lock=sha256((runner.PINS / "uv.lock").read_bytes()).hexdigest(),
        protocol=runner.digest(
            [Path(f).read_text(encoding="utf-8") for f in (__file__, inference.__file__)]
        ),
    )


def _selection(suite, limit, seed, *, exclude=(), shuffle=False):
    cases = runner.select(suite, limit, seed, exclude=exclude, shuffle=shuffle)
    return dict(
        ids=[c.id for c in cases],
        cases=runner.digest([vars(c) for c in cases]),
        total=len(suite.cases),
    )


def _roster(names, available):
    items = list(available) if names is None else list(names)
    if not items or len(items) != len(set(items)) or set(items) - set(available):
        raise ValueError("Choose distinct known routes and suites")
    return items


def _capacity(route, user, n, cap, body_limit):
    """Maximum approved invocations if each episode reaches its step cap."""
    roles = [(route, n)] if user is None else [(route, n * 30), (user, n * 31)]
    paid = turns = total = 0
    known = True
    for r, count in roles:
        if r["billing"] == "plan":
            turns += count
        if r["billing"] == "per-token":
            paid += count
            if r["per_mtok"] is None:
                known = False
            else:
                total += count * reservation_micro_usd(body_limit, cap, r["per_mtok"])
    return dict(
        max_turns=turns,
        max_paid_calls=paid,
        fixed_micro_usd_at_max_calls=paid * 1000,
        reservation_upper_micro_usd=total if known else None,
    )


def _first_arm(n, seed):
    """Within each block of two adjacent cases, use both AB and BA once."""
    rng = random.Random(f"aieval-pair-v1/{seed}")
    return [a for _ in range((n + 1) // 2) for a in rng.sample([1, 2], 2)][:n]


def _plan_counts(plan):
    cells = plan["cells"]
    bounds = [c["capacity"]["reservation_upper_micro_usd"] for c in cells if c["capacity"]]
    return dict(
        cells=len(cells),
        blocked=len(cells) - len(bounds),
        assigned=sum(c["assigned"] for c in cells),
        interleaved="first_arm" in plan,
        max_tokens=plan["max_tokens"],
        trials=plan["trials"],
        reservation_upper_micro_usd=sum(bounds) if None not in bounds else None,
    )


@operation("offline campaign plan", summary=_plan_counts)
def create(
    root,
    access,
    *,
    routes=None,
    suites=None,
    limit=1,
    trials=1,
    seed=2026,
    simulator=None,
    max_tokens=256,
    baseline=None,
    independent_pairs=False,
    long_history=False,
    interleave=False,
    exclude=(),
    settings=None,
):
    """Freeze selections before any run. No prompt or grading key is exported."""
    routes = _roster(routes, access.registry.routes)
    suites = _roster(suites, catalog.SUITES)
    if (
        type(trials) is not int
        or trials < 1
        or type(seed) is not int
        or (limit is not None and (type(limit) is not int or limit < 1))
        or type(max_tokens) is not int
        or not 1 <= max_tokens <= 8192
        or (baseline is not None and baseline not in routes)
        or (independent_pairs and trials != 1)
    ):
        raise ValueError("Invalid selection, token cap or replication design")
    if type(long_history) is not bool or (
        long_history and (not simulator or not any(s.startswith("tau-") for s in suites))
    ):
        raise ValueError("Extended history requires an interactive suite and simulator")
    if simulator is not None:
        access.registry.resolve(simulator)
    settings = {} if settings is None else settings
    if not isinstance(settings, dict) or set(settings) - set(routes) - {simulator}:
        raise ValueError("Settings must name scheduled participants")
    for alias, options in settings.items():
        allowed = set(mapping(access.registry.resolve(alias))) - {"instructions", "max_tokens"}
        if (
            not isinstance(options, dict)
            or set(options) - allowed
            or any(v is None for v in options.values())
        ):
            raise ValueError("Expected route-specific generation controls")
        q = _request(access, alias, "Offline protocol check", max_tokens, settings)
        asyncio.run(Connector(access.registry).preview(q))
    roster = {r["route"]: r for r in inspect_routes(access)}
    if (
        type(interleave) is not bool
        or not isinstance(exclude, (list, tuple))
        or (exclude and not interleave)
    ):
        raise ValueError("Exclusions require an interleaved design")
    if interleave and (
        suites != ["gsm8k"]
        or len(routes) != 2
        or trials != 1
        or simulator is not None
        or baseline != routes[0]
        or any(roster[r]["protocol"] in ("cli", "unavailable") for r in routes)
        or settings.get(routes[0], {}) != settings.get(routes[1], {})
    ):
        raise ValueError("Interleaving requires two matched GSM8K model arms, baseline first")
    sets = {
        s: _selection(catalog.load(s), limit, seed, exclude=exclude, shuffle=interleave)
        for s in suites
    }
    cells = []
    for s in suites:
        interactive = s.startswith("tau-")
        body_limit = INTERACTIVE_BODY_LIMIT if interactive and long_history else DEFAULT_BODY_LIMIT
        for alias in routes:
            route = roster[alias]
            reason = None
            if route["protocol"] == "unavailable":
                reason = "no adapter"
            elif interactive and not simulator:
                reason = "requires a user simulator"
            elif interactive and roster[simulator]["protocol"] == "unavailable":
                reason = "no simulator adapter"
            n = len(sets[s]["ids"]) * trials
            cells.append(
                dict(
                    number=len(cells) + 1,
                    suite=s,
                    route=alias,
                    lane=route["lane"],
                    kind=route["kind"],
                    model=route["remote_id"],
                    setup=route["setup"],
                    simulator_setup=roster[simulator]["setup"]
                    if interactive and simulator
                    else None,
                    reason=reason,
                    assigned=n,
                    adapter="role-json-v1" if interactive else "direct-v1",
                    code_consent=s == "humaneval",
                    output_cap=None if route["protocol"] == "cli" else max_tokens,
                    paid_body_limit=body_limit,
                    max_requests=n * (61 if interactive else 1),
                    capacity=None
                    if reason
                    else _capacity(
                        route, roster[simulator] if interactive else None, n, max_tokens, body_limit
                    ),
                )
            )
    plan = dict(
        format=1,
        created=datetime.now(UTC).isoformat(),
        versions=_versions(access),
        selections=sets,
        seed=seed,
        limit=limit,
        trials=trials,
        simulator=simulator,
        baseline=baseline,
        max_tokens=max_tokens,
        independent_pairs=independent_pairs,
        generation=settings,
        cells=cells,
    )
    if interleave:
        plan["exclude"] = sorted(exclude)
        plan["first_arm"] = _first_arm(len(sets["gsm8k"]["ids"]), seed)
    plan["sha256"] = runner.digest(plan)
    root.mkdir(mode=0o700, parents=True)
    runner.write_metadata(root / "campaign.json", plan)
    return plan


def load(root):
    plan = decode((root / "campaign.json").read_text(encoding="utf-8"))
    checksum = plan.pop("sha256", None)
    if plan.get("format") != 1 or runner.digest(plan) != checksum:
        raise ValueError("Campaign checksum mismatch")
    plan["sha256"] = checksum
    return plan


def cell_path(root, number, rehearsal):
    return root / ("rehearsal" if rehearsal else "managed") / f"{number:04d}"


def _request(access, alias, prompt, cap, settings):
    options = {} if access.registry.resolve(alias).lane.program else {"max_tokens": cap}
    return access.request(alias, prompt, **options, **settings.get(alias, {}))


class _Turn:
    """A participant view with a fresh role context, exact approvals and call accounting."""

    def __init__(self, access, plan, cell, slot, rehearsal, budget, confirm, usage):
        self.access = access
        self.plan = plan
        self.cell = cell
        self.rehearsal = rehearsal
        self.budget = budget
        self.confirm = confirm
        self.usage = usage
        self.body_limit = cell.get("paid_body_limit", DEFAULT_BODY_LIMIT)
        if self.body_limit != DEFAULT_BODY_LIMIT and (
            self.body_limit != INTERACTIVE_BODY_LIMIT
            or cell["adapter"] != "role-json-v1"
            or not cell["suite"].startswith("tau-")
        ):
            raise ValueError("Invalid campaign body limit")
        self.calls = defaultdict(list)
        self.prefix = f"eval.{plan['sha256'][:24]}.{cell['number']}.{slot}"

    async def send(self, role, prompt, fixture):
        alias = self.plan["simulator"] if role == "user" else self.cell["route"]
        request = _request(
            self.access, alias, prompt, self.plan["max_tokens"], self.plan["generation"]
        )
        op = f"{self.prefix}.{role}.{len(self.calls[role])}"
        call = dict(operation=op, route=alias, origin="simulated" if self.rehearsal else "managed")
        self.calls[role].append(call)
        if self.rehearsal:
            result = await Connector(self.access.registry).simulate(request, fixture)
            call["receipt_sha256"] = runner.digest(result.audit().model_dump(mode="json"))
        else:
            long_history = (
                self.body_limit == INTERACTIVE_BODY_LIMIT
                and self.access.registry.resolve(alias).account.billing == "per-token"
            )
            quote = await self.access.prepare(
                request, budget=self.budget, operation=op, long_history=long_history
            )
            if self.confirm(quote) is not True:
                raise Refused("Cancelled before dispatch")
            reading = (
                self.usage(quote) if self.usage and quote.inspection.lane == "claude-cli" else None
            )
            call.update(
                budget=self.budget,
                approval=quote.approval,
            )
            try:
                result = await self.access.send(
                    request,
                    budget=self.budget,
                    operation=op,
                    approval=quote.approval,
                    claude_usage=reading,
                    long_history=long_history,
                )
            except Exception, asyncio.CancelledError:
                # A send can fail after reservation. Keep the original failure
                # and bind only a matching receipt, even if capture is partial.
                try:
                    self._link_receipt(call)
                except Exception:
                    call["receipt_unresolved"] = True
                raise
            self._link_receipt(call)
        call["parameters"] = parameter_evidence(request, result)
        if hasattr(result, "request"):
            call["request_bytes"] = result.request.request_bytes
            call["exceeds_paid_size_limit"] = (
                self.access.registry.resolve(alias).account.billing == "per-token"
                and result.request.request_bytes > self.body_limit
            )
        audit = result.audit()
        counts = audit.usage
        call.update(
            usage=dict(prompt_tokens=counts.input_tokens, completion_tokens=counts.output_tokens)
        )
        if hasattr(result, "cost"):
            call.update(
                estimated_usd=result.cost.estimated_usd,
                reported_usd=result.cost.reported_usd,
                finish=result.response.finish_reason,
                identity=result.verification.status,
            )
        else:
            call.update(identity="reported" if audit.reported_model else "client only")
        if not self.rehearsal and call["settlement"] != "ok":
            raise Refused("Review the managed receipt")
        return result.require_output()

    def _link_receipt(self, call):
        row = self.access.ledger.call(self.budget, call["operation"])
        if row["fingerprint"] != call["approval"] or row["route"] != call["route"]:
            raise Refused("Receipt mismatch")
        call.update(
            receipt_sha256=runner.digest(row["receipt"]),
            settlement=row["status"],
            reserved_micro_usd=row["reserved"],
            turns=row["turns"],
        )

    def solve(self, case):
        suite = self.cell["suite"]
        if self.cell["adapter"] == "role-json-v1":
            output = participants.interact(
                suite[4:], case, _Role(self, "agent"), _Role(self, "user")
            )
        else:
            fixture = "    pass\n" if suite == "humaneval" else "fixture"
            output = asyncio.run(
                self.send("model", participants.direct_prompt(suite, case.prompt), fixture)
            )
        return dict(output=output, usage=dict(self.calls))


def tool_dictionary(tools):
    """Deduplicate repeated parameter definitions without dropping descriptions or constraints."""
    types = []
    functions = {}
    for tool in tools:
        f = tool["function"]
        if (
            tool.get("type") != "function"
            or set(f) != {"name", "description", "parameters"}
            or f["name"] in functions
        ):
            raise ValueError("Unsupported benchmark tool")
        params = f["parameters"]
        if params["type"] != "object" or set(params) != {"type", "properties", "required"}:
            raise ValueError("Unexpected benchmark schema")
        args = {}
        for key, field in params["properties"].items():
            if field not in types:
                types.append(field)
            args[key] = types.index(field)
        functions[f["name"]] = dict(
            description=f["description"], arguments=args, required=params["required"]
        )
    return dict(types=types, functions=functions)


class _Role:
    def __init__(self, turn, role):
        self.turn = turn
        self.role = role

    def chat(self, messages, tools=None):
        # All tool execution stays in the reset benchmark environment.
        if self.role == "user":
            prompt = (
                "Play only the user. Follow the system instruction in your transcript. Return the next user utterance as text.\n"
                + runner.encode(messages)
            )
            fixture = "Hello, I need help." if len(messages) == 2 else "###STOP###"
            content = asyncio.run(self.turn.send("user", prompt, fixture))
            return dict(role="assistant", content=content)
        prompt = (
            "Play the assistant. Follow the supplied policy. Return exactly one JSON object, "
            '{"reply":"text"} or {"tool":"name","arguments":{}}.\n'
            + "Each function takes an object. Argument values in the catalog are zero-based indexes into types.\n"
            + runner.encode(dict(messages=messages, catalog=tool_dictionary(tools)))
        )
        data = decode(asyncio.run(self.turn.send("agent", prompt, '{"reply":"Hello."}')))
        if isinstance(data, dict):
            if (
                data.keys() == {"reply"}
                and isinstance(data["reply"], str)
                and data["reply"].strip()
            ):
                return dict(role="assistant", content=data["reply"])
            if (
                data.keys() == {"tool", "arguments"}
                and isinstance(data["arguments"], dict)
                and data["tool"] in {t["function"]["name"] for t in tools}
            ):
                f = dict(name=data["tool"], arguments=runner.encode(data["arguments"]))
                return dict(
                    role="assistant",
                    content=None,
                    tool_calls=[dict(id=f"call-{len(messages)}", type="function", function=f)],
                )
        raise ValueError("Invalid assistant decision")


@operation("campaign cell", summary=lambda data: dict(assigned=len(data[1])))
def exercise(root, access, number, **options):
    plan = load(root)
    if "first_arm" in plan:
        raise Refused("Run an interleaved pair together")
    for _ in _steps(root, access, number, plan=plan, failures=[], **options):
        pass
    return runner.read(cell_path(root, number, options.get("rehearsal", True)))


@operation(
    "paired campaign", summary=lambda runs: dict(assignments=sum(len(rows) for _, rows in runs))
)
def exercise_pair(root, access, **options):
    """Interleave two locked, append-only streams. Stop both at the first failure."""
    plan = load(root)
    order = plan.get("first_arm")
    if (
        not order
        or len(plan["cells"]) != 2
        or plan["trials"] != 1
        or any(c["suite"] != "gsm8k" or c["assigned"] != len(order) for c in plan["cells"])
        or order != _first_arm(len(order), plan["seed"])
    ):
        raise ValueError("Expected a frozen interleaved campaign")
    rehearsal = options.get("rehearsal", True)
    paths = [cell_path(root, n, rehearsal) for n in (1, 2)]
    if any(path.exists() for path in paths):
        raise FileExistsError("Inspect existing paired runs before further action")
    failures = []
    with ExitStack() as stack:
        streams = {
            n: stack.enter_context(
                closing(_steps(root, access, n, plan=plan, failures=failures, **options))
            )
            for n in (1, 2)
        }
        _interleave(order, streams)
    return [runner.read(path) for path in paths]


def _interleave(order, streams):
    """Wait for both streams, advance each pair in order, then exhaust both."""
    for stream in streams.values():
        next(stream)
    for first in order:
        next(streams[first])
        next(streams[3 - first])
    for stream in streams.values():
        if next(stream, None) is not None:
            raise ValueError("Unexpected extra paired assignment")


def _steps(
    root,
    access,
    number,
    *,
    plan,
    failures,
    rehearsal=True,
    allow_code=False,
    retain_answers=False,
    budget=None,
    confirm=None,
    usage=None,
):
    if type(number) is not int or not 1 <= number <= len(plan["cells"]):
        raise ValueError("Unknown campaign cell")
    cell = plan["cells"][number - 1]
    if cell["reason"]:
        raise Refused(cell["reason"])
    if cell["code_consent"] and allow_code is not True:
        raise Refused("HumanEval needs explicit code consent")
    if rehearsal is not True:
        if rehearsal is not False or retain_answers is not True or not callable(confirm):
            raise Refused(
                "Live runs require explicit answer retention and per-request confirmation"
            )
        label(budget)
    if plan["versions"] != _versions(access):
        raise ValueError("Implementation or configuration changed. Create a fresh plan")
    suite = (
        catalog.load(cell["suite"], check_state=True)
        if cell["suite"].startswith("tau-")
        else catalog.load(cell["suite"])
    )
    selection = dict(exclude=plan.get("exclude", ()), shuffle="first_arm" in plan)
    if (
        _selection(suite, plan["limit"], plan["seed"], **selection)
        != plan["selections"][suite.name]
    ):
        raise ValueError("Cases changed")
    settings = dict(
        mode="rehearsal" if rehearsal else "managed",
        campaign_sha256=plan["sha256"],
        cell=cell,
        versions=plan["versions"],
        simulator=plan["simulator"],
        generation=plan["generation"],
        budget=budget,
    )
    slots = {key: i for i, key in enumerate(plan["selections"][suite.name]["ids"])}

    def attempt(case, trial):
        if failures:
            raise runner.ParticipantFailure("not_attempted", {})
        slot = slots[case.id] * plan["trials"] + trial
        turn = _Turn(access, plan, cell, slot, rehearsal, budget, confirm, usage)
        try:
            return turn.solve(case)
        except Exception as exc:
            raise runner.ParticipantFailure(type(exc).__name__, dict(turn.calls)) from None

    def progress(i, total, row):
        if row["status"] != "scored":
            failures.append(i)

    return runner.stream_attempts(
        cell_path(root, number, rehearsal),
        suite,
        cell["route"],
        attempt,
        settings=settings,
        limit=plan["limit"],
        seed=plan["seed"],
        trials=plan["trials"],
        progress=progress,
        **selection,
    )


def _read_cell(root, plan, cell, rehearsal):
    path = cell_path(root, cell["number"], rehearsal)
    p, rows = runner.read(path)
    settings = p["settings"]
    selection = plan["selections"][cell["suite"]]
    if (
        p["suite"] != cell["suite"]
        or p["participant"] != cell["route"]
        or settings.get("mode") != ("rehearsal" if rehearsal else "managed")
        or settings.get("campaign_sha256") != plan["sha256"]
        or settings.get("cell") != cell
        or settings.get("versions") != plan["versions"]
        or settings.get("generation") != plan["generation"]
        or settings.get("simulator") != plan["simulator"]
        or runner.digest(p["sources"]) != plan["versions"]["sources"]
        or p["trials"] != plan["trials"]
        or p["seed"] != plan["seed"]
        or any(p[k] != v for k, v in selection.items())
        or p["implementation"] != plan["versions"]["grader"]
        or p["lock_sha256"] != plan["versions"]["lock"]
    ):
        raise ValueError("Run does not belong to this plan")
    return p, rows


def _calls(rows):
    return [
        c
        for row in rows
        for group in row.get("answer", {}).get("usage", {}).values()
        for c in group
    ]


def _accounting(calls):
    result = {
        "call_records": len(calls),
        "reserved_micro_usd": sum(c.get("reserved_micro_usd", 0) for c in calls),
        "turns": sum(c.get("turns", 0) for c in calls),
    }
    # Distinguish missing evidence from a confirmed zero, including older runs.
    if any("approval" in c and "reserved_micro_usd" not in c for c in calls):
        result.update(reserved_micro_usd=None, turns=None)
    for key in ("estimated_usd", "reported_usd"):
        values = [c[key] for c in calls if c.get(key) is not None]
        result[key + "_known"] = len(values)
        result[key + "_subtotal"] = math.fsum(values) if values else None
    result["identity"] = dict(Counter(c.get("identity", "unknown") for c in calls))
    result["finishes"] = dict(Counter(c.get("finish") or "unknown" for c in calls))
    result["settlement"] = dict(Counter(c.get("settlement", "unconfirmed") for c in calls))
    result["echoes"] = dict(
        Counter(
            v["echo"]
            for c in calls
            for k, v in c.get("parameters", {}).items()
            if k not in {"timeout", "max_tokens"}
        )
    )
    result["application"] = "unknown"
    return result


def _linked_calls(plan, cell, rows):
    for slot, row in enumerate(rows):
        answer = row.get("answer", {})
        groups = answer.get("usage", {})
        scored = row["status"] == "scored"
        direct = cell["adapter"] == "direct-v1"
        if scored:
            if direct:
                expected = {"model": 1}
            else:
                output = answer["output"]
                expected = {
                    "agent": (len(output) - 2) // 2,
                    "user": sum(m["role"] == "user" for m in output),
                }
            if {k: len(v) for k, v in groups.items()} != expected:
                raise ValueError("Missing or extra receipt for a scored assignment")
        for role, calls in groups.items():
            if role not in ({"model"} if direct else {"agent", "user"}):
                raise ValueError("Unexpected receipt role")
            route = plan["simulator"] if role == "user" else cell["route"]
            for index, call in enumerate(calls):
                operation = f"eval.{plan['sha256'][:24]}.{cell['number']}.{slot}.{role}.{index}"
                if (
                    call.get("operation") != operation
                    or call.get("route") != route
                    or call.get("origin") != "managed"
                    or (scored and ("approval" not in call or call.get("settlement") != "ok"))
                ):
                    raise ValueError("Managed receipt does not match its assignment")
                if "approval" in call:
                    yield call


@operation(
    "offline receipt verification",
    "verified_receipts",
    "paid_calls",
    "final_charges",
    "without_final_charge",
    "reserved_micro_usd",
    "overrun_micro_usd",
    summary=lambda r: dict(
        actual_subtotal_usd=Decimal(r["final_subtotal_usd"]) if r["final_charges"] else None
    ),
)
def verify_accounting(root, access, *, require_http=False):
    """Rejoin sealed calls to receipts and later billing evidence without exposing private rows."""
    plan = load(root)
    checked = set()
    charges = {}
    paid = reserved = settled = final = released = overrun = exact = 0
    for cell in plan["cells"]:
        path = cell_path(root, cell["number"], False)
        if not path.exists():
            continue
        p, rows = _read_cell(root, plan, cell, False)
        for call in _linked_calls(plan, cell, rows):
            key = (call["budget"], call["operation"])
            if not access.ledger.path.is_file() or key in checked:
                raise ValueError("Missing or duplicate receipt")
            row = access.ledger.call(*key)
            if (
                call["budget"] != p["settings"]["budget"]
                or row["fingerprint"] != call["approval"]
                or row["route"] != call["route"]
                or row["status"] != call.get("settlement")
                or row["reserved"] != call.get("reserved_micro_usd")
                or row["turns"] != call.get("turns")
                or runner.digest(row["receipt"]) != call.get("receipt_sha256")
            ):
                raise ValueError("Managed receipt mismatch")
            if row["status"] == "pending":
                raise ValueError("Pending reservation requires reconciliation")
            if (require_http or "http_audit" in (row["receipt"] or {})) and verify_http(
                access.folder, row
            ) != "verified":
                raise ValueError("Managed HTTP audit incomplete or inconsistent")
            if (
                "client_audit" in (row["receipt"] or {})
                and verify_call(access.folder, row) != "client"
            ):
                raise ValueError("Managed client evidence incomplete or inconsistent")
            checked.add(key)
            if row["reserved"]:
                paid += 1
                reserved += row["reserved"]
                budget, operation = key
                if budget not in charges:
                    charges[budget] = {s["operation"]: s for s in access.ledger.settlements(budget)}
                if item := charges[budget].get(operation):
                    if (
                        item["approval"] != row["fingerprint"]
                        or item["reserved_micro_usd"] != row["reserved"]
                    ):
                        raise ValueError("Final charge does not match receipt")
                    settled += 1
                    exact += charge_picodollars(item["final_usd"])
                    final += item["final_micro_usd"]
                    delta = row["reserved"] - item["final_micro_usd"]
                    released += max(delta, 0)
                    overrun += max(-delta, 0)
    if require_http and not checked:
        raise ValueError("No managed HTTP records to verify")
    return dict(
        verified_receipts=len(checked),
        paid_calls=paid,
        final_charges=settled,
        without_final_charge=paid - settled,
        final_subtotal_usd=f"{exact // 10**12}.{exact % 10**12:012d}" if settled else None,
        final_subtotal_micro_usd=final if settled else None,
        reserved_micro_usd=reserved,
        released_micro_usd=released,
        overrun_micro_usd=overrun,
        committed_micro_usd=reserved - released + overrun,
    )


def verify_links(root, access):
    return verify_accounting(root, access)["verified_receipts"]


@operation(
    "offline campaign report",
    "scheduled",
    "completed",
    "interleaved",
    "trials",
    summary=lambda r: dict(
        simulated=r["phase"] == "rehearsal",
        incomplete=r["scheduled"] - r["completed"],
        comparisons=len(r["comparisons"]),
    ),
)
def report(root, *, rehearsal=False):
    plan = load(root)
    rows = []
    complete = {}
    for cell in plan["cells"]:
        key = cell["suite"], cell["route"]
        path = cell_path(root, cell["number"], rehearsal)
        row = dict(cell, status="blocked" if cell["reason"] else "not run", scored=0, success=None)
        rows.append(row)
        if not path.exists():
            continue
        if cell["reason"]:
            raise ValueError("Unexpected run for a blocked cell")
        if not (path / "complete.json").is_file():
            row.update(status="interrupted")
            continue
        data = _read_cell(root, plan, cell, rehearsal)
        s = stats.summarize(*data)
        ok = s["scored"] == s["assigned"]
        row.update(
            status="complete" if ok else "incomplete",
            scored=s["scored"],
            statuses=s["statuses"],
            seal=decode((path / "complete.json").read_text(encoding="utf-8")),
            errors=dict(Counter(r["error"] for r in data[1] if "error" in r)),
        )
        calls = _calls(data[1])
        row["max_request_bytes"] = max((c.get("request_bytes", 0) for c in calls), default=0)
        row["oversize_calls"] = sum(bool(c.get("exceeds_paid_size_limit")) for c in calls)
        if not rehearsal:
            if cell["suite"].startswith("tau-"):
                valid = [
                    r["grade"] for r in stats.measurement_rows(*data) if r["status"] == "scored"
                ]
                row["state_diagnostic"] = dict(
                    output_rule=sum(g["reward_rule"] == "outputs" for g in valid),
                    evaluated=sum(g["state_matches"] is not None for g in valid),
                    joint_pass=sum(g["joint_pass"] for g in valid),
                    reward_without_state=sum(
                        g["pass"] and g["state_matches"] is False for g in valid
                    ),
                )
            row.update(
                success=s["pass@1"],
                bounds=s["bounds"],
                passed=s["passed"],
                median_attempt_s=s["median_attempt_s"],
                accounting=_accounting(calls),
                metrics={
                    k: v
                    for k, v in s.items()
                    if k.startswith(("pass@", "pass^", "instruction_", "prompt_loose", "macro_"))
                },
            )
            if ok:
                complete[key] = cell

    comparisons = []
    baseline = plan["baseline"]
    if baseline and not rehearsal:
        for s, selection in plan["selections"].items():
            if (s, baseline) not in complete or len(selection["ids"]) < 2:
                continue
            if s == "bbh" and len({x.split("/")[0] for x in selection["ids"]}) < 2:
                continue
            left = _read_cell(root, plan, complete[s, baseline], False)
            for (suite, alias), cell in complete.items():
                if s != suite or alias == baseline:
                    continue
                right = _read_cell(root, plan, cell, False)
                delta = stats.compare(left, right)
                if plan["independent_pairs"] and s != "bbh":
                    delta["exact"] = inference.paired(delta)
                comparisons.append(delta)
        tests = [d["exact"] for d in comparisons if "exact" in d]
        # Preserve family size even when a candidate is missing or invalid.
        family = sum(c["route"] != baseline and c["suite"] != "bbh" for c in plan["cells"])
        if tests:
            adjusted = inference.holm([d["p"] for d in tests] + [1.0] * (family - len(tests)))
            for i, test in enumerate(tests):
                test.update(holm_p=adjusted[i], family_size=family)

    return dict(
        phase="rehearsal" if rehearsal else "managed",
        generation=plan["generation"],
        plan_sha256=plan["sha256"],
        versions=plan["versions"],
        created=plan["created"],
        baseline=baseline,
        simulator=plan["simulator"],
        seed=plan["seed"],
        trials=plan["trials"],
        scheduled=len(rows),
        interleaved="first_arm" in plan,
        excluded=len(plan.get("exclude", [])),
        completed=sum(r["status"] == "complete" for r in rows),
        disposition=dict(Counter(r["status"] for r in rows)),
        rows=rows,
        comparisons=comparisons,
    )


def markdown(data):
    lines = [
        f"# AI RosterBench campaign · {data['phase']}",
        "",
        f"Plan `{data['plan_sha256']}` · {data['created']}",
        f"Seed {data['seed']} · {data['trials']} trial(s) per case · simulator {data['simulator'] or 'none'}",
        f"Completed {data['completed']} of {data['scheduled']} planned cells.",
        f"Grader `{data['versions']['grader']}` · connector `{data['versions']['connector']}`",
        f"Baseline {data['baseline'] or 'none'} · omitted generation controls use provider defaults.",
        "",
    ]
    if data["phase"] == "rehearsal":
        lines += ["**Synthetic fixtures only. No participant performance was measured.**", ""]
    else:
        lines += [
            "Success is per assigned trial. Incomplete cells have bounds only. "
            "CLI products and direct APIs have different controls. "
            "Elapsed time includes operator review. Costs are overlapping partial observations.",
            "",
        ]
    lines += [
        "| Cell | Suite | Participant | Lane | Status | Scored / assigned | Success or bounds |",
        "|---:|---|---|---|---|---:|---:|",
    ]
    for r in data["rows"]:
        value = "—"
        if r["success"] is not None:
            value = f"{r['success']:.2%}"
        elif "bounds" in r:
            value = " to ".join(f"{x:.2%}" for x in r["bounds"])
        lines.append(
            f"| {r['number']} | {r['suite']} | {r['route']} | {r['lane']} | {r['reason'] or r['status']} | {r['scored']}/{r['assigned']} | {value} |"
        )
    for limit in (DEFAULT_BODY_LIMIT, INTERACTIVE_BODY_LIMIT):
        oversized = [
            str(r["number"])
            for r in data["rows"]
            if r.get("oversize_calls") and r.get("paid_body_limit", DEFAULT_BODY_LIMIT) == limit
        ]
        if oversized:
            lines += [
                "",
                f"Paid request over {limit // 1024} KiB in cells "
                + ", ".join(oversized)
                + ". Live approval would be refused.",
            ]
    if data["phase"] == "managed":
        lines += [
            "",
            "## Resource observations",
            "",
            "| Cell | Call records | Reserved USD | Plan turns | Estimated USD (known) | Reported USD (known) | Median seconds |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in data["rows"]:
            if accounting := row.get("accounting"):
                values = []
                for key in ("estimated_usd", "reported_usd"):
                    total = accounting[key + "_subtotal"]
                    values.append(
                        f"{total:.10g} ({accounting[key + '_known']})"
                        if total is not None
                        else "unknown"
                    )
                amount = accounting["reserved_micro_usd"]
                reserved = "unknown" if amount is None else f"{amount / 1e6:.6f}"
                turns = "unknown" if accounting["turns"] is None else accounting["turns"]
                lines.append(
                    f"| {row['number']} | {accounting['call_records']} | {reserved} | {turns} | {values[0]} | {values[1]} | {row['median_attempt_s']:.3f} |"
                )
        lines += [
            "",
            "τ-bench retains the historical reward. The secondary database check is reported separately.",
        ]
        for row in data["rows"]:
            if state := row.get("state_diagnostic"):
                lines.append(
                    f"- Cell {row['number']} had {state['joint_pass']} joint passes, {state['evaluated']} state checks and {state['reward_without_state']} rewards with a mismatched state."
                )
    for d in data["comparisons"]:
        lo, hi = d["interval"]
        lines.extend(
            [
                "",
                f"## {d['suite']} · {d['candidate']} relative to {d['baseline']}",
                f"Difference {d['difference']:+.2%} · descriptive 95% interval {lo:+.2%} to {hi:+.2%}.",
                f"{d['improved']} improved, {d['regressed']} regressed, {d['tied']} tied.",
                d["method"],
            ]
        )
        if test := d.get("exact"):
            lines.append(
                f"{test['method']}. p = {test['p']:.5g}, Holm p = {test['holm_p']:.5g} across {test['family_size']} planned contrasts."
            )
    return "\n".join(lines) + "\n"
