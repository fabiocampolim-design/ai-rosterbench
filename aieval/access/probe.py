"""A small paired behavioral check for routes exposing stop sequences."""

from ..diagnostics import operation, status
from .connector import Connector
from .errors import Refused
from .ledger import label
from .options import mapping

MARKER = "|END|"


def _pairs(count):
    for i in range(1, count + 1):
        prefix = f"BLUE{i}"
        target = prefix + MARKER + "GOLD"
        arms = ("control", "stop") if i % 2 else ("stop", "control")
        for arm in arms:
            yield i, arm, prefix, target


def _classify(outcomes):
    if outcomes["control"] != "full":
        return "inconclusive"
    return {"prefix": "matched", "full": "unchanged"}.get(outcomes["stop"], "inconclusive")


@operation(
    "stop probe",
    "pairs",
    "assigned",
    summary=lambda r: dict(
        matched=r.get("counts", {}).get("matched"),
        inconclusive=r.get("counts", {}).get("inconclusive"),
    ),
)
async def stop_probe(
    access, route, *, pairs=4, simulate=None, budget=None, operation=None, confirm=None
):
    """Preview by default. Each managed request requires a separate synchronous confirmation.

    The returned counts describe exact observed contrasts for this copy task only.
    The durable ledger keeps ordinary per-call receipts, never raw answer text.
    """
    if type(pairs) is not int or not 2 <= pairs <= 16:
        raise Refused("Choose 2 to 16 pairs")
    if simulate not in (None, "obey", "ignore", "wrong"):
        raise Refused("Unknown simulation")
    if "stop_sequences" not in mapping(access.registry.resolve(route)):
        raise Refused("This route has no managed stop sequences")
    live = any(v is not None for v in (budget, operation, confirm))
    if live:
        if simulate is not None or not callable(confirm) or not budget or not operation:
            raise Refused("Managed probes require a budget, operation and per-request review")
        label(budget)
        label(operation + ".16.control")
    origin = "live" if live else "simulated" if simulate else "preview"
    status("probe " + origin, pairs=pairs)
    client = Connector(access.registry)
    report = dict(
        version=1,
        route=route,
        origin=origin,
        pairs=pairs,
        assigned=2 * pairs,
        configuration_sha256=access.registry.configuration_sha256,
        requests=[],
    )
    schedule = []
    # Build both sides before the first possible send. Pin each request to this registry.
    for i, arm, prefix, target in _pairs(pairs):
        options = {"stop_sequences": [MARKER]} if arm == "stop" else {}
        prompt = "Copy exactly the following line. Return only the line.\n" + target
        request = access.request(route, prompt, max_tokens=64, **options)
        plan = await client.preview(request)
        info = dict(pair=i, arm=arm, fingerprint=plan.fingerprint)
        if origin == "preview":
            info["payload"] = plan.payload
        report["requests"].append(info)
        schedule.append((i, arm, prefix, target, request, plan))
    if origin == "preview":
        return report

    rows = []
    counts = dict(matched=0, unchanged=0, inconclusive=0)
    for i, arm, prefix, target, request, plan in schedule:
        row = dict(pair=i, arm=arm)
        if live:
            op = f"{operation}.{i}.{arm}"
            quote = await access.prepare(request, budget=budget, operation=op)
            if quote.inspection.fingerprint != plan.fingerprint:
                raise Refused("Probe plan changed")
            if confirm(quote) is not True:
                raise Refused("Probe cancelled. Check earlier receipts.")
            result = await access.send(
                request, budget=budget, operation=op, approval=quote.approval
            )
            row.update(budget=budget, operation=op, approval=quote.approval)
        else:
            answer = prefix if simulate == "obey" and arm == "stop" else target
            result = await client.simulate(request, "other" if simulate == "wrong" else answer)
        if (
            not result.ok
            or result.activity.origin != origin
            or result.request.fingerprint != plan.fingerprint
            or result.verification.status != "exact"
            or result.activity.attempts != 1
            or result.activity.retries
            or result.response.finish_reason not in ("stop", "STOP", "end_turn", "stop_sequence")
        ):
            raise Refused("Unusable probe result. Stop and inspect the receipts.")
        text = result.require_output()
        row.update(
            response_sha256=result.response.body_sha256,
            outcome="prefix" if text == prefix else "full" if text == target else "other",
        )
        rows.append(row)
        if len(rows) % 2 == 0:
            counts[_classify({r["arm"]: r["outcome"] for r in rows[-2:]})] += 1
    return dict(report, counts=counts, observations=rows)
