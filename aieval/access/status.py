"""Describe configuration, saved catalog observations and live receipts independently."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from .local import PIN
from .policy import lifecycle, tool_prevention


def snapshot(access):
    path = access.folder / "catalog.json"
    return json.loads(path.read_text()) if path.exists() else {}


def routes(access, **filters):
    catalog = snapshot(access)
    offered = access.folder / "codex-models.json"
    if offered.is_file():
        catalog["openai-plan"] = json.loads(offered.read_text())
    recent = {}
    blocked = set()
    limits = set()
    for record in access.ledger.history():
        recent.setdefault(record["route"], record)
    for row in recent.values():
        audit = row.get("receipt") or {}
        warnings = audit.get("warnings", [])
        account = audit.get("identity", {}).get("account")
        # Historical HTTP 429 receipts used a free-text billing keyword.
        if audit.get("error") == "http_429" and not (
            audit.get("http_audit") and "Provider rejection: billing" in warnings
        ):
            limits.add(account)
        elif audit.get("error") == "http_402" or "Provider rejection: billing" in warnings:
            blocked.add(account)
    day = datetime.now(UTC).date()
    for r in access.registry.find_routes(**filters):
        row = recent.get(r.id, {})
        receipt = row.get("receipt") or {}
        last = receipt.get("error") or row.get("status", "untested")
        saved = catalog.get(r.account.id, {})
        listed = r.remote_model_id in saved["models"] if saved.get("status") == "listed" else None
        price = r.account.price_on(r.configured_model, day)
        if price and not price.source:
            price = None
        notice = lifecycle(r)
        if notice and notice["blocked"]:
            ready = "lifecycle blocked"
        elif r.protocol == "unavailable":
            ready = "no adapter"
        elif r.lane.program:
            name = r.lane.program.executable
            if not shutil.which(name) and name not in access.runtimes:
                ready = "CLI missing"
            elif listed is False:
                ready = "not offered"
            elif not Path("/usr/bin/bwrap").exists():
                ready = "sandbox missing"
            else:
                ready = "quota check" if name == "codex" else "verify quota"
        elif r.protocol == "loopback":
            ready = (
                "local runtime"
                if all((Path(".cache/local") / p).is_file() for p in PIN)
                else "server needed"
            )
        elif not r.account.credential:
            ready = "bind account"
        elif listed is False:
            ready = "not listed"
        elif not price:
            ready = "price needed"
        elif r.account.id in blocked:
            ready = "check billing"
        elif r.account.id in limits:
            ready = "check limits"
        else:
            ready = "configured"
        yield dict(
            route=r.id,
            tool_prevention=tool_prevention(r),
            lifecycle=notice,
            kind=r.kind,
            developer=r.model.developer.id,
            model=r.model.id,
            provider=r.provider.id,
            deployment=r.deployment.id,
            remote_id=r.remote_model_id,
            account=r.account.id,
            lane=r.lane.id,
            billing=r.account.billing,
            protocol=r.protocol,
            modes=["text"] if r.lane.program else list(r.modes),
            efforts=list(r.efforts),
            temperature=r.deployment.temperature and not r.lane.program,
            top_p=r.deployment.top_p and not r.lane.program,
            history=r.protocol in ("messages", "chat", "google"),
            per_mtok=price.per_mtok if price else None,
            price_source=price.source if price else None,
            listed=listed,
            catalog_date=saved.get("checked"),
            setup=ready,
            last=last,
            last_at=row.get("started"),
            identity=receipt.get("verification", {}).get("status")
            or (
                ("reported" if receipt.get("reported_model") else "unverified") if receipt else None
            ),
            reported_model=receipt.get("reported_model")
            if r.lane.program
            else receipt.get("identity", {}).get("reported_model"),
            price_until=price.valid_until.isoformat() if price and price.valid_until else None,
            same_configuration=(
                receipt.get("configuration_sha256") == access.registry.configuration_sha256
                if receipt
                else None
            ),
        )


def observed_options(access, alias):
    """Last real attempt for each setting, separate from the current declarations."""
    found = {}
    for row in access.ledger.history():
        if row["route"] != alias:
            continue
        receipt = row.get("receipt") or {}
        if receipt.get("origin", receipt.get("activity", {}).get("origin")) != "live":
            continue
        for key, entry in receipt.get("parameters", {}).items():
            found.setdefault(
                key,
                dict(
                    **entry,
                    checked=row["started"],
                    same_configuration=receipt["configuration_sha256"]
                    == access.registry.configuration_sha256,
                ),
            )
    return found


def rate_check(route, window):
    """Advisory small-request comparison against the bundled catalog. Never updates prices."""
    from genai_prices import Usage
    from genai_prices.data import providers
    from genai_prices.data_snapshot import DataSnapshot

    if not window.valid_from:
        return "Undated rate. Check manually."
    day = datetime.combine(window.valid_from, datetime.min.time(), tzinfo=UTC)
    try:
        cost = DataSnapshot(providers=providers, from_auto_update=False).calc(
            Usage(input_tokens=1000, output_tokens=1000),
            route.remote_model_id,
            route.provider.id,
            None,
            day,
        )
        reference = [round(float(v) * 1000, 9) for v in (cost.input_price, cost.output_price)]
    except LookupError, ValueError, TypeError, ArithmeticError:
        return "Bundled comparison unavailable. Check manually."
    status = "agrees" if reference == list(window.per_mtok) else "differs"
    return f"Bundled genai-prices small-request estimate {status} at {reference}. Verify independently."
