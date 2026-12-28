"""Ordered custom work using existing APIs. Only the in-memory fixture may answer."""

import asyncio

import httpx2
import pytest

from ai_rosterbench import runner
from ai_rosterbench.access import Access, Connector, fixtures, traffic
from ai_rosterbench.api import catalog


@pytest.mark.parametrize("stop", ["declined", "uncertain", "grader_error", None])
def test_ordered_managed_study(tmp_path, monkeypatch, stop):
    # Preserve the operator's order. Each ID already contains its trial.
    order = ["item2.b.1", "item1.a.2", "item2.a.1"]
    cases = [
        catalog.Case(key, f"Fixture {i}", {"expected": "private-key"})
        for i, key in enumerate(order)
    ]
    approvals = {}
    dispatched = []
    access = Access(tmp_path / "profile", dispatcher="automation")
    access.ledger.open("fixture")
    route = "local-qwen"

    # Never replace this stub with a real provider in a test.
    async def fake_send(self, selected, plan, mark):
        mark()
        dispatched.append(plan.fingerprint)
        assert b"private-key" not in plan.raw_body
        if stop == "uncertain" and len(dispatched) == 2:
            raise TimeoutError
        code, data = await fixtures.simulation(access.registry, "synthetic")(plan)
        return httpx2.Response(code, json=data)

    monkeypatch.setattr(Connector, "_send", fake_send)

    def grade(case, output):
        if stop == "grader_error" and case.id == order[1]:
            raise ValueError
        return {"pass": output == case.key["expected"]}

    suite = catalog.Suite("ordered-fixture", cases, grade)

    def request(case):
        return access.request(route, case.prompt, strict_text_only=True, max_tokens=32)

    # This synthetic review pass never sends. Production approvals come from
    # the operator's separate review of each exact quote and payload.
    for case in cases:
        quote = asyncio.run(access.prepare(request(case), budget="fixture", operation=case.id))
        if stop != "declined" or case.id != order[1]:
            approvals[case.id] = quote.approval

    halted = False

    def solve(case, trial):
        if halted or access.ledger.unresolved():
            raise runner.ParticipantFailure("not_attempted", {})
        if case.id not in approvals:
            raise runner.ParticipantFailure("declined", {})
        operation = dict(budget="fixture", operation=case.id, approval=approvals[case.id])
        try:
            answer = asyncio.run(access.send(request(case), **operation))
            (row,) = [r for r in access.ledger.history("fixture") if r["operation"] == case.id]
            if (
                row["status"] != "ok"
                or row["fingerprint"] != approvals[case.id]
                or traffic.verify_call(access.folder, row) != "http"
            ):
                raise ValueError
            return dict(
                output=answer.require_output(),
                usage=dict(operation, receipt_sha256=runner.digest(row["receipt"])),
            )
        except TimeoutError, ValueError:
            raise runner.ParticipantFailure("inspect_ledger", operation) from None

    def progress(position, total, row):
        nonlocal halted
        halted |= row["status"] != "scored"

    target = tmp_path / "result"
    runner.run(
        target,
        suite,
        route,
        solve,
        settings={"mode": "rehearsal", "grader": "fixture-v1"},
        progress=progress,
    )
    plan, rows = runner.read(target)
    assert plan["ids"] == order and plan["cases"] == runner.digest([vars(c) for c in cases])
    assert [r["id"] for r in rows] == order
    expected = {None: 3, "declined": 1, "uncertain": 2, "grader_error": 2}[stop]
    assert len(set(dispatched)) == len(dispatched) == len(access.ledger.history()) == expected
    assert [e["phase"] for e in access.ledger.events()] == [
        "reserved",
        "dispatch",
        "finished",
    ] * expected
    assert bool(access.ledger.unresolved()) == (stop == "uncertain")
    assert rows[0]["status"] == "scored" and not rows[0]["grade"]["pass"]
    if stop:
        assert rows[1]["status"] != "scored" and rows[2]["error"] == "not_attempted"
    else:
        assert all(r["status"] == "scored" for r in rows)
