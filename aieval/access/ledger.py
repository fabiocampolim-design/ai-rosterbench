"""Private write-ahead receipts. Money is integer microdollars throughout."""

import json
import math
import platform
import re
import sqlite3
import sys
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from ..diagnostics import operation
from ..diagnostics import status as report_status
from .errors import Refused
from .traffic import _private

FINDINGS = ("inconclusive", "effect-observed", "no-effect-observed")
DISPATCHERS = ("unknown", "human", "agent", "codex", "claude", "automation")


def dispatch_context(dispatcher, quote, execution_timeout):
    """Safe runtime facts only. The declared caller role conveys no authorization."""
    if type(dispatcher) is not str or dispatcher not in DISPATCHERS:
        raise Refused("Choose a supported dispatcher role")
    request_timeout = quote.inspection.timeout
    if execution_timeout is not None and (
        type(execution_timeout) not in (int, float)
        or not math.isfinite(execution_timeout)
        or execution_timeout <= 0
    ):
        raise Refused("Invalid execution timeout")
    # Do not collect the host name, cwd, general environment, argv or usernames.
    arch = platform.machine()
    kernel = re.match(r"[0-9]+(?:\.[0-9]+){0,3}", platform.release())
    return dict(
        dispatcher=dispatcher,
        python=platform.python_version(),
        implementation=sys.implementation.name,
        platform=sys.platform,
        architecture=arch if arch in {"x86_64", "aarch64", "arm64", "AMD64", "i686"} else "other",
        kernel_version=kernel[0] if kernel else None,
        libraries=quote.inspection.provenance()["libraries"],
        request_timeout_s=request_timeout,
        execution_timeout_s=execution_timeout,
        effective_timeout_s=min(request_timeout, execution_timeout or request_timeout),
    )


def money(value):
    """Parse unsigned ASCII dollars without rounding or ambient decimal settings."""
    if type(value) is str or (type(value) is int and 0 <= value <= 1_000_000):
        raw = str(value)
        if re.fullmatch(r"[0-9]{1,7}(?:[.][0-9]{1,6})?", raw):
            dollars, _, fraction = raw.partition(".")
            amount = int(dollars) * 1_000_000 + int(fraction.ljust(6, "0"))
            if amount <= 10**12:
                return amount
    raise Refused("Supply 0 to 1000000 USD in plain digits with at most six decimals")


def charge_picodollars(value):
    """Keep final invoice precision independent of the coarser allowance units."""
    if type(value) is str and re.fullmatch(r"[0-9]{1,7}(?:[.][0-9]{1,12})?", value):
        whole, _, fraction = value.partition(".")
        exact = int(whole) * 10**12 + int(fraction.ljust(12, "0"))
        if exact <= 10**18:
            return exact
    raise Refused("Provide an exact final USD amount in plain digits with up to twelve decimals")


def label(name):
    if not isinstance(name, str) or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name):
        raise Refused("Expected a short budget or operation ID")
    return name


class Ledger:
    def __init__(self, folder: Path):
        self.path = folder / "receipts.sqlite3"

    @contextmanager
    def transaction(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _private(self.path.parent, directory=True)
        try:
            self.path.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            pass
        _private(self.path, directory=False)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS budgets(
                name TEXT PRIMARY KEY, ceiling INTEGER, turns INTEGER, closed INTEGER DEFAULT 0)""")
            db.execute("""CREATE TABLE IF NOT EXISTS calls(
                budget TEXT, operation TEXT, route TEXT, started TEXT,
                fingerprint TEXT, reserved INTEGER, turns INTEGER, status TEXT, receipt TEXT,
                PRIMARY KEY(budget, operation))""")
            db.execute("""CREATE TABLE IF NOT EXISTS tools(
                budget TEXT, operation TEXT, started TEXT, name TEXT, arguments_sha256 TEXT,
                policy_sha256 TEXT,status TEXT,result_sha256 TEXT,PRIMARY KEY(budget,operation))""")
            db.execute("""CREATE TABLE IF NOT EXISTS call_events(
                budget TEXT, operation TEXT, phase TEXT, at TEXT, outcome TEXT, context TEXT,
                PRIMARY KEY(budget,operation,phase))""")
            yield db

    @contextmanager
    def reader(self):
        _private(self.path.parent, directory=True)
        _private(self.path, directory=False)
        uri = self.path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            yield db

    @operation("offline budget open")
    def open(self, name, usd="0", turns=0, *, allow_settlement=False):
        if type(allow_settlement) is not bool:
            raise Refused("Settlement requires an explicit budget policy")
        if type(turns) is not int or not 0 <= turns <= 100000:
            raise Refused("Invalid turn limit")
        with self.transaction() as db:
            if not db.execute(
                "INSERT OR IGNORE INTO budgets(name,ceiling,turns) VALUES(?,?,?)",
                (label(name), money(usd), turns),
            ).rowcount:
                raise Refused("Budget already exists. Use its existing balance.")
            if allow_settlement:
                # The only path to opt in is the original budget creation transaction.
                db.execute("CREATE TABLE IF NOT EXISTS billing_budgets(name TEXT PRIMARY KEY)")
                db.execute("""CREATE TABLE IF NOT EXISTS final_charges(
                    budget TEXT, operation TEXT, approval TEXT, recorded TEXT,
                    reserved_micro_usd INTEGER, final_micro_usd INTEGER, final_usd TEXT NOT NULL,
                    evidence_sha256 TEXT NOT NULL UNIQUE, PRIMARY KEY(budget,operation))""")
                db.execute("INSERT INTO billing_budgets VALUES(?)", (name,))

        report_status(
            "budget limits",
            ceiling_micro_usd=money(usd),
            turns=turns,
            settlement_enabled=allow_settlement,
        )

    @staticmethod
    def _opted_in(db, name):
        return bool(
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='billing_budgets'"
            ).fetchone()
            and db.execute("SELECT 1 FROM billing_budgets WHERE name=?", (name,)).fetchone()
        )

    @staticmethod
    def _commitment(db, name, gross):
        opted = Ledger._opted_in(db, name)
        released = overrun = 0
        if opted:
            released, overrun = db.execute(
                """SELECT coalesce(sum(max(reserved_micro_usd-final_micro_usd,0)),0),
                          coalesce(sum(max(final_micro_usd-reserved_micro_usd,0)),0)
                   FROM final_charges WHERE budget=?""",
                (name,),
            ).fetchone()
        return dict(
            allow_settlement=opted,
            released_micro_usd=released,
            overrun_micro_usd=overrun,
            committed_micro_usd=gross - released + overrun,
        )

    @operation("offline settlement")
    def settle(self, budget, operation, final_usd, approval, evidence_sha256):
        """Attest to a final line item. The deposited proof stays with the operator."""
        label(budget)
        label(operation)
        final = (charge_picodollars(final_usd) + 999_999) // 1_000_000
        if not all(
            isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)
            for s in (approval, evidence_sha256)
        ):
            raise Refused(
                "Supply the exact approval and the SHA-256 of independent final billing evidence"
            )
        if not self.path.exists():
            raise Refused("No ledger to settle")
        with self.transaction() as db:
            if not self._opted_in(db, budget):
                raise Refused("This budget did not opt into settlement at creation")
            row = db.execute(
                """SELECT c.reserved FROM calls c JOIN budgets b ON b.name=c.budget
                   WHERE c.budget=? AND c.operation=? AND c.fingerprint=? AND b.closed=0
                   AND c.status='ok' AND c.turns=0 AND c.reserved>0
                   AND json_extract(c.receipt,'$.dispatch')='attempted'
                   AND json_extract(c.receipt,'$.activity.origin')='live'
                   AND json_extract(c.receipt,'$.cost.billing')='per-token'
                   AND json_extract(c.receipt,'$.status_code') BETWEEN 200 AND 299
                   AND json_type(c.receipt,'$.error')='null'""",
                (budget, operation, approval),
            ).fetchone()
            if not row:
                raise Refused("Expected a matching successful paid request on an open budget")
            if not db.execute(
                "INSERT OR IGNORE INTO final_charges VALUES(?,?,?,?,?,?,?,?)",
                (
                    budget,
                    operation,
                    approval,
                    datetime.now(UTC).isoformat(),
                    row["reserved"],
                    final,
                    final_usd,
                    evidence_sha256,
                ),
            ).rowcount:
                raise Refused("Charge already settled or evidence already used")
            if final > row["reserved"]:
                db.execute("UPDATE budgets SET closed=1 WHERE name=?", (budget,))

        report_status(
            "final charge",
            actual_usd=Decimal(final_usd),
            reserved_micro_usd=row["reserved"],
            over_limit=final > row["reserved"],
        )

    @operation("offline settlements", summary=lambda rows: dict(count=len(rows)))
    def settlements(self, budget=None):
        if budget is not None:
            label(budget)
        if not self.path.exists():
            return []
        with self.reader() as db:
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='final_charges'"
            ).fetchone():
                return []
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM final_charges WHERE ? IS NULL OR budget=? ORDER BY rowid",
                    (budget, budget),
                )
            ]

    @operation("offline budget close")
    def close(self, name):
        with self.transaction() as db:
            if not db.execute("UPDATE budgets SET closed=1 WHERE name=?", (name,)).rowcount:
                raise Refused("Unknown budget")

    @operation("offline balances", summary=lambda rows: dict(count=len(rows)))
    def balances(self):
        if not self.path.exists():
            return []
        with self.reader() as db:
            return [
                dict(r) | self._commitment(db, r["name"], r["reserved_micro_usd"])
                for r in db.execute("""SELECT b.name,b.closed,b.ceiling AS limit_micro_usd,
                    b.turns AS turn_limit,coalesce(sum(c.reserved),0) AS reserved_micro_usd,
                    coalesce(sum(c.turns),0) AS turns_reserved,
                    count(CASE WHEN c.status='pending' THEN 1 END) AS pending
                    FROM budgets b LEFT JOIN calls c ON b.name=c.budget GROUP BY b.name ORDER BY b.rowid""")
            ]

    @operation("budget reservation")
    def reserve(self, quote, *, dispatcher=None, execution_timeout=None):
        # Serialize across processes. A crash after this commit retains the
        # entire allowance. Never silently replay an uncertain external effect.
        label(quote.budget)
        label(quote.operation)
        if (
            type(quote.micro_usd) is not int
            or quote.micro_usd < 0
            or type(quote.turns) is not int
            or quote.turns not in (0, 1)
        ):
            raise Refused("Invalid reservation amounts")
        with self.transaction() as db:
            budget = db.execute("SELECT * FROM budgets WHERE name=?", (quote.budget,)).fetchone()
            if not budget or budget["closed"]:
                raise Refused("Open a new budget first")
            reserved, turns = db.execute(
                "SELECT coalesce(sum(reserved),0),coalesce(sum(turns),0) FROM calls WHERE budget=?",
                (quote.budget,),
            ).fetchone()
            committed = self._commitment(db, quote.budget, reserved)["committed_micro_usd"]
            if (
                committed + quote.micro_usd > budget["ceiling"]
                or turns + quote.turns > budget["turns"]
            ):
                raise Refused("Insufficient budget or turn allowance")
            started = datetime.now(UTC).isoformat()
            if not db.execute(
                "INSERT OR IGNORE INTO calls VALUES(?,?,?,?,?,?,?,'pending',NULL)",
                (
                    quote.budget,
                    quote.operation,
                    quote.route,
                    started,
                    quote.approval,
                    quote.micro_usd,
                    quote.turns,
                ),
            ).rowcount:
                raise Refused("Operation already recorded. Check its receipt.")
            if dispatcher is not None:
                context = dispatch_context(dispatcher, quote, execution_timeout)
                db.execute(
                    "INSERT INTO call_events VALUES(?,?,'reserved',?,NULL,?)",
                    (quote.budget, quote.operation, started, json.dumps(context, allow_nan=False)),
                )

        report_status("reserved", reserved_micro_usd=quote.micro_usd, turns=quote.turns)

    @staticmethod
    def _event(db, quote, phase, outcome=None):
        # Same transaction as the ledger transition. Never invent events for old reservations.
        db.execute(
            """INSERT INTO call_events
            SELECT budget,operation,?,?,?,NULL FROM call_events
            WHERE budget=? AND operation=? AND phase='reserved'""",
            (phase, datetime.now(UTC).isoformat(), outcome, quote.budget, quote.operation),
        )

    @operation("offline call events", summary=lambda rows: dict(count=len(rows)))
    def events(self, budget=None):
        """Read the private event stream in insertion order, including unfinished calls."""
        if not self.path.exists():
            return []
        with self.reader() as db:
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='call_events'"
            ).fetchone():
                return []
            return [
                dict(r) | {"context": json.loads(r["context"]) if r["context"] else None}
                for r in db.execute(
                    """SELECT e.*,c.route FROM call_events e
                        JOIN calls c USING(budget,operation)
                        WHERE ? IS NULL OR e.budget=? ORDER BY e.rowid""",
                    (budget, budget),
                )
            ]

    def mark_dispatch(self, quote, metadata):
        """Write intent at the transport boundary. Delivery itself remains unobservable."""
        with self.transaction() as db:
            if not db.execute(
                """UPDATE calls SET receipt=? WHERE budget=? AND operation=?
                   AND fingerprint=? AND status='pending' AND receipt IS NULL""",
                (
                    json.dumps(metadata, allow_nan=False),
                    quote.budget,
                    quote.operation,
                    quote.approval,
                ),
            ).rowcount:
                raise Refused("Missing or already dispatched reservation")
            self._event(db, quote, "dispatch")
        report_status("dispatch marker recorded", turns=quote.turns)

    def finish(self, quote, status, receipt):
        if status not in ("ok", "failed", "uncertain", "over_limit"):
            raise Refused("Invalid request settlement")
        with self.transaction() as db:
            if not db.execute(
                """UPDATE calls SET status=?,receipt=? WHERE budget=? AND operation=?
                    AND status='pending' AND fingerprint=?""",
                (
                    status,
                    json.dumps(receipt, allow_nan=False),
                    quote.budget,
                    quote.operation,
                    quote.approval,
                ),
            ).rowcount:
                raise Refused("Missing pending reservation")
            self._event(db, quote, "finished", status)
            if status == "over_limit":
                db.execute("UPDATE budgets SET closed=1 WHERE name=?", (quote.budget,))
        report_status(
            "settlement recorded",
            ok=status == "ok",
            uncertain=status == "uncertain",
            over_limit=status == "over_limit",
        )

    @operation("offline annotate")
    def annotate(self, kind, budget, operation, finding):
        """Append an operator observation. Never change the operation or its allowance."""
        if kind not in ("request", "tool") or finding not in FINDINGS:
            raise Refused("Unknown operation kind or finding")
        if not self.path.exists():
            raise Refused("No ledger to annotate")
        table = "calls" if kind == "request" else "tools"
        with self.transaction() as db:
            row = db.execute(
                f"SELECT status FROM {table} WHERE budget=? AND operation=?",
                (label(budget), label(operation)),
            ).fetchone()
            if not row or row["status"] not in ("pending", "uncertain"):
                raise Refused("Expected an unresolved operation")
            db.execute("""CREATE TABLE IF NOT EXISTS annotations(
                kind TEXT, budget TEXT, operation TEXT, noted TEXT, finding TEXT)""")
            db.execute(
                "INSERT INTO annotations VALUES(?,?,?,?,?)",
                (kind, budget, operation, datetime.now(UTC).isoformat(), finding),
            )

    @operation("offline reconcile")
    def reconcile(self, kind, budget, operation, finding, evidence_sha256):
        """Record an operator decision for the observed state, without changing settlement."""
        if kind not in ("request", "tool") or finding not in FINDINGS[1:]:
            raise Refused("A conclusive operator finding is required")
        if not isinstance(evidence_sha256, str) or not re.fullmatch(
            "[a-f0-9]{64}", evidence_sha256
        ):
            raise Refused("Supply the SHA-256 of independently reviewed evidence")
        if not self.path.exists():
            raise Refused("No ledger to reconcile")
        with self.transaction() as db:
            rows = self._queue(db, label(budget))
            row = next(
                (r for r in rows if r["kind"] == kind and r["operation"] == label(operation)), None
            )
            if not row:
                raise Refused("Expected an unresolved operation")
            db.execute("""CREATE TABLE IF NOT EXISTS reconciliations(
                kind TEXT,budget TEXT,operation TEXT,status TEXT,dispatch TEXT,
                noted TEXT,finding TEXT,evidence_sha256 TEXT,
                PRIMARY KEY(kind,budget,operation,status,dispatch))""")
            if not db.execute(
                """INSERT OR IGNORE INTO reconciliations VALUES(?,?,?,?,?,?,?,?)""",
                (
                    kind,
                    budget,
                    operation,
                    row["status"],
                    row["dispatch"],
                    datetime.now(UTC).isoformat(),
                    finding,
                    evidence_sha256,
                ),
            ).rowcount:
                raise Refused("Already reconciled for this state")

    @staticmethod
    def _decisions(db, budget):
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reconciliations'"
        ).fetchone():
            return []
        return [
            dict(r)
            for r in db.execute(
                "SELECT * FROM reconciliations WHERE ? IS NULL OR budget=? ORDER BY rowid",
                (budget, budget),
            )
        ]

    @operation("offline reconciliations", summary=lambda rows: dict(count=len(rows)))
    def reconciliations(self, budget=None):
        if not self.path.exists():
            return []
        with self.reader() as db:
            return self._decisions(db, budget)

    @staticmethod
    def _queue(db, budget):
        return [
            dict(row)
            for row in db.execute(
                """
                SELECT * FROM (
                    SELECT 'request' AS kind,budget,operation,route AS target,started,status,
                        coalesce(json_extract(receipt,'$.dispatch'),'unknown') AS dispatch FROM calls
                    UNION ALL
                    SELECT 'tool',budget,operation,name,started,status,'unknown' FROM tools
                ) WHERE status IN ('pending','uncertain') AND (? IS NULL OR budget=?)
                ORDER BY started,kind,budget,operation""",
                (budget, budget),
            )
        ]

    @operation("offline unresolved", summary=lambda rows: dict(count=len(rows)))
    def unresolved(self, budget=None, *, outstanding=False):
        """Read only the reconciliation queue. Never replay, settle or release funds."""
        if budget is not None:
            label(budget)
        if not self.path.exists():
            return []
        with self.reader() as db:
            rows = self._queue(db, budget)
            by_key = {(r["kind"], r["budget"], r["operation"]): r for r in rows}
            for decision in self._decisions(db, budget):
                key = decision["kind"], decision["budget"], decision["operation"]
                row = by_key.get(key)
                if row and all(row[k] == decision[k] for k in ("status", "dispatch")):
                    row["reconciliation"] = decision
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='annotations'"
            ).fetchone():
                for note in db.execute(
                    "SELECT * FROM annotations WHERE ? IS NULL OR budget=? ORDER BY rowid",
                    (budget, budget),
                ):
                    key = (note["kind"], note["budget"], note["operation"])
                    if key in by_key:
                        by_key[key].setdefault("annotations", []).append(
                            dict(noted=note["noted"], finding=note["finding"])
                        )
            return [r for r in rows if "reconciliation" not in r] if outstanding else rows

    def call(self, budget, operation):
        """Look up an exact receipt without loading the entire campaign."""
        with self.reader() as db:
            row = db.execute(
                "SELECT * FROM calls WHERE budget=? AND operation=?",
                (label(budget), label(operation)),
            ).fetchone()
            if not row:
                raise Refused("Missing request")
            return dict(row) | {"receipt": json.loads(row["receipt"]) if row["receipt"] else None}

    @operation("offline history", summary=lambda rows: dict(count=len(rows)))
    def history(self, budget=None):
        if not self.path.exists():
            return []
        with self.reader() as db:
            rows = db.execute(
                "SELECT * FROM calls WHERE (? IS NULL OR budget=?) ORDER BY rowid DESC",
                (budget, budget),
            )
            return [
                dict(row) | {"receipt": json.loads(row["receipt"]) if row["receipt"] else None}
                for row in rows
            ]

    def start_tool(self, budget, operation, name, arguments, policy):
        with self.transaction() as db:
            if not db.execute(
                "SELECT 1 FROM budgets WHERE name=? AND closed=0", (budget,)
            ).fetchone():
                raise Refused("Budget closed")
            if not db.execute(
                "INSERT OR IGNORE INTO tools VALUES(?,?,?,?,?,?,?,NULL)",
                (
                    budget,
                    operation,
                    datetime.now(UTC).isoformat(),
                    name,
                    arguments,
                    policy,
                    "pending",
                ),
            ).rowcount:
                raise Refused("Tool operation already recorded")

    def end_tool(self, budget, operation, status, result):
        if status not in ("ok", "failed", "uncertain"):
            raise Refused("Invalid tool settlement")
        with self.transaction() as db:
            if not db.execute(
                "UPDATE tools SET status=?, result_sha256=? WHERE budget=? AND operation=? AND status='pending'",
                (status, result, budget, operation),
            ).rowcount:
                raise Refused("Missing tool reservation")

        report_status("tool outcome", ok=status == "ok", uncertain=status == "uncertain")

    @operation("offline tools", summary=lambda rows: dict(count=len(rows)))
    def tools(self, budget=None):
        if not self.path.exists():
            return []
        with self.reader() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM tools WHERE ? IS NULL OR budget=? ORDER BY rowid DESC",
                    (budget, budget),
                )
            ]
