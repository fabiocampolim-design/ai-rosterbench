"""Campaign contracts use disposable runs, synthetic answers and no live clients."""

import json
from pathlib import Path

import httpx2
import pytest

from ai_rosterbench.planning import paired_schedule
from ai_rosterbench.reports import paired_coverage
from aieval import campaign, catalog, cli, runner
from aieval.access import Access, Connector, Refused
from aieval.access.fixtures import simulation


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def tiny(name):
        return catalog.Suite(
            name,
            [
                catalog.Case(str(i), "sample " + str(i), {"target": "private-key-label"})
                for i in range(3)
            ],
            lambda c, out: {"pass": out == "ok"},
        )

    monkeypatch.setattr(catalog, "load", tiny)
    return Path("runs/demo"), Access()


def test_all_suites_and_routes_have_a_disposition(project):
    root, a = project
    plan = campaign.create(root, a, limit=1)
    cells = plan["cells"]
    assert len(cells) == 51 * 8
    assert len({(r["route"], r["suite"]) for r in cells}) == len(cells)
    assert "grok-4.7" not in {r["route"] for r in cells}
    assert all(r["reason"] for r in cells if r["suite"].startswith("tau-"))
    assert not a.ledger.path.exists()
    assert "private-key-label" not in (root / "campaign.json").read_text()
    report = campaign.report(root)
    assert report["scheduled"] == 408 and report["completed"] == 0 and len(report["rows"]) == 408


def test_rehearsal_is_sealed_and_never_counts_as_live(project, monkeypatch):
    root, a = project
    monkeypatch.setattr(Access, "send", lambda *args, **kw: pytest.fail("real send"))
    campaign.create(
        root, a, routes=["local-qwen", "claude-sonnet"], suites=["gsm8k"], limit=2, trials=2
    )
    for cell in (1, 2):
        p, rows = campaign.exercise(root, a, cell, rehearsal=True)
        assert p["settings"]["mode"] == "rehearsal" and len(rows) == 4
        assert all(r["answer"]["usage"]["model"][0]["origin"] == "simulated" for r in rows)
    assert campaign.report(root)["completed"] == 0
    summary = campaign.report(root, rehearsal=True)
    assert summary["completed"] == 2 and summary["comparisons"] == []
    assert all(r["success"] is None for r in summary["rows"])
    assert "rehearsal" in campaign.markdown(summary).lower()
    assert not a.ledger.path.exists()


def test_managed_exact_approval_and_receipt_join(project, monkeypatch):
    root, a = project
    a.ledger.open("test")
    campaign.create(root, a, routes=["local-qwen"], suites=["gsm8k"], limit=2, trials=2)
    approvals = []

    def accept(quote):
        assert "private-key-label" not in quote.inspection.input
        assert "####" in quote.inspection.input
        approvals.append(quote.approval)
        return True

    async def answer(self, route, plan, mark):
        mark()
        _, data = await simulation(a.registry, "ok")(plan)
        return httpx2.Response(200, json=data)

    monkeypatch.setattr(Connector, "_send", answer)
    opts = dict(rehearsal=False, budget="test", confirm=accept)
    with pytest.raises(Refused):
        campaign.exercise(root, a, 1, **opts)
    assert not approvals
    _, rows = campaign.exercise(root, a, 1, **opts, retain_answers=True)
    ledger = {r["operation"]: r for r in a.ledger.history()}
    assert len(ledger) == len(set(approvals)) == 4
    for r in rows:
        call = r["answer"]["usage"]["model"][0]
        entry = ledger[call["operation"]]
        assert entry["fingerprint"] == call["approval"] and entry["status"] == "ok"
        assert runner.digest(entry["receipt"]) == call["receipt_sha256"]
    assert campaign.report(root)["rows"][0]["success"] == 1
    with pytest.raises(FileExistsError):
        campaign.exercise(root, a, 1, **opts, retain_answers=True)
    assert len(approvals) == 4
    assert campaign.verify_accounting(root, a, require_http=True)["verified_receipts"] == 4
    (a.folder / "http-v1" / approvals[0] / "response.bin").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="HTTP audit"):
        campaign.verify_links(root, a)


def test_declining_stops_remaining_requests_and_preserves_denominators(project, monkeypatch):
    root, a = project
    seen = []
    campaign.create(root, a, routes=["local-qwen"], suites=["gsm8k"], limit=3)
    monkeypatch.setattr(Access, "send", lambda *a, **kw: pytest.fail("sent"))
    campaign.exercise(
        root,
        a,
        1,
        rehearsal=False,
        budget="demo",
        retain_answers=True,
        confirm=lambda q: seen.append(q) or 1,
    )
    assert len(seen) == 1 and not a.ledger.path.exists()
    row = campaign.report(root)["rows"][0]
    assert row["assigned"] == 3 and row["scored"] == 0 and row["success"] is None
    assert row["bounds"] == [0, 1] and row["status"] == "incomplete"


def test_tampering_and_selection_changes_stop_execution(project, monkeypatch):
    root, a = project
    campaign.create(root, a, routes=["local-qwen"], suites=["gsm8k"])
    monkeypatch.setattr(
        catalog,
        "load",
        lambda name: catalog.Suite(name, [catalog.Case("0", "changed", {})], lambda *_: None),
    )
    with pytest.raises(ValueError, match="changed"):
        campaign.exercise(root, a, 1, rehearsal=True)
    manifest = root / "campaign.json"
    manifest.write_text(manifest.read_text().replace("local-qwen", "other"))
    with pytest.raises(ValueError, match="checksum"):
        campaign.report(root)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trials": 0},
        {"routes": ["local-qwen"] * 2},
        {"routes": ["unknown"]},
        {"suites": []},
        {"limit": 0},
        {"independent_pairs": True, "trials": 2},
    ],
)
def test_invalid_plan_rejected_before_creating_runs(project, kwargs):
    root, a = project
    with pytest.raises(ValueError):
        campaign.create(root, a, **kwargs)
    assert not root.exists()


def test_cli_outputs_machine_readable_plan_and_report(project, capsys):
    root, a = project
    assert cli.main(["campaign", "plan", "demo", "--route", "local-qwen", "--suite", "gsm8k"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["cells"][0]["route"] == "local-qwen"
    assert "offline campaign plan" in err and "assigned=1" in err and "local-qwen" not in err
    assert cli.main(["campaign", "rehearse", "demo", "--cell", "1"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["attempts"] == 1 and "simulated rehearsal" in err
    assert "private-key-label" not in err and "sample " not in err
    assert cli.main(["campaign", "report", "demo", "--rehearsal", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["completed"] == 1


@pytest.mark.integration
@pytest.mark.parametrize("suite", list(catalog.SUITES))
def test_real_suite_can_grade_a_rehearsal(tmp_path, suite):
    a = Access(tmp_path / "personal")
    root = tmp_path / "demo"
    campaign.create(root, a, routes=["local-qwen"], suites=[suite], simulator="local-qwen", limit=1)
    if suite == "humaneval":
        with pytest.raises(Refused):
            campaign.exercise(root, a, 1, rehearsal=True)
    _, rows = campaign.exercise(root, a, 1, rehearsal=True, allow_code=True)
    assert rows[0]["status"] == "scored", rows[0].get("error")
    assert campaign.report(root, rehearsal=True)["rows"][0]["scored"] == 1
    assert not a.ledger.path.exists()


def test_freeze_generation_controls_and_record_estimate_limits(project):
    root, a = project
    plan = campaign.create(
        root,
        a,
        routes=["local-qwen", "claude-sonnet", "aieval-openai41"],
        suites=["gsm8k", "tau-airline"],
        trials=2,
        simulator="claude-sonnet",
        settings={"local-qwen": {"temperature": 0.2}},
        limit=2,
    )
    assert plan["cells"][1]["capacity"]["max_turns"] == 4
    assert plan["cells"][4]["capacity"]["max_turns"] == 4 * 61
    assert plan["cells"][5]["capacity"]["max_turns"] == 4 * 31
    assert plan["cells"][5]["capacity"]["max_paid_calls"] == 4 * 30
    assert plan["cells"][2]["capacity"]["fixed_micro_usd_at_max_calls"] == 4000
    _, rows = campaign.exercise(root, a, 1)
    call = rows[0]["answer"]["usage"]["model"][0]
    assert call["parameters"]["temperature"]["requested"] == 0.2
    assert call["parameters"]["temperature"]["applied"] == "unknown"
    assert campaign.report(root, rehearsal=True)["rows"][0]["max_request_bytes"] > 0


@pytest.mark.parametrize(
    "settings",
    [
        {"other": {}},
        {"local-qwen": {"max_tokens": 9}},
        {"local-qwen": {"identity": "observe"}},
        {"local-qwen": {"unsupported": 1}},
        {"local-qwen": {"temperature": 5}},
    ],
)
def test_invalid_controls_do_not_silently_fall_back(project, settings):
    root, a = project
    with pytest.raises(ValueError):
        campaign.create(root, a, routes=["local-qwen"], suites=["gsm8k"], settings=settings)
    assert not root.exists()


def test_live_comparisons_and_holm_family_include_missing_cells(project, monkeypatch):
    root, a = project
    a.ledger.open("test", "1", allow_settlement=True)
    from datetime import UTC, datetime

    date = datetime.now(UTC).date().isoformat()
    (a.folder / "access.toml").touch(mode=0o600)
    (a.folder / "access.toml").write_text(f"""
[desktop]
openrouter="aieval"
[rates."or-llama-4-maverick"]
per_mtok=[1, 1]
valid_from="{date}"
valid_until="{date}"
source="https://example.org"
""")
    a = Access()
    campaign.create(
        root,
        a,
        routes=["local-qwen", "or-llama-4-maverick", "aieval-groq20"],
        suites=["gsm8k"],
        baseline="local-qwen",
        independent_pairs=True,
        limit=3,
    )

    async def answer(self, route, plan, mark):
        mark()
        _, data = await simulation(a.registry, "ok" if route.id == "local-qwen" else "no")(plan)
        return httpx2.Response(200, json=data)

    monkeypatch.setattr(Connector, "_send", answer)
    for i in (1, 2):
        campaign.exercise(
            root, a, i, rehearsal=False, budget="test", confirm=lambda _: True, retain_answers=True
        )
    result = campaign.report(root)
    (contrast,) = result["comparisons"]
    assert contrast["difference"] == -1 and contrast["exact"]["p"] == 0.25
    assert contrast["exact"]["holm_p"] == 0.5
    assert result["completed"] == 2 and result["scheduled"] == 3
    assert campaign.verify_links(root, a) == 6
    before = campaign.verify_accounting(root, a)
    assert before["paid_calls"] == before["without_final_charge"] == 3
    assert before["final_subtotal_micro_usd"] is None
    item = a.ledger.history("test")[0]
    a.ledger.settle("test", item["operation"], "0.0001", item["fingerprint"], "b" * 64)
    after = campaign.verify_accounting(root, a)
    assert after["final_charges"] == 1 and after["without_final_charge"] == 2
    assert after["released_micro_usd"] == item["reserved"] - 100
    assert after["final_subtotal_micro_usd"] == 100
    assert after["committed_micro_usd"] == a.ledger.balances()[0]["committed_micro_usd"]
    assert campaign.report(root) == result
    with pytest.raises(ValueError, match="receipt"):
        campaign.verify_links(root, Access(root / "absent"))


def test_tau_role_only_sees_assigned_context_and_returns_one_known_tool():
    class Fake:
        async def send(self, role, prompt, fixture):
            assert role == "agent" and "hidden_goal" not in prompt
            return '{"tool":"search","arguments":{"q":"text"}}'

    agent = campaign._Role(Fake(), "agent")
    messages = [{"role": "user", "content": "find this"}]

    def tool(name):
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": "test",
                "parameters": {
                    "type": "object",
                    "required": ["q"],
                    "properties": {"q": {"type": "string"}},
                },
            },
        }

    data = agent.chat(messages, [tool("search")])
    assert catalog.tau.action(data) == ("search", {"q": "text"})
    with pytest.raises(ValueError):
        agent.chat(messages, [tool("other")])


@pytest.mark.integration
@pytest.mark.parametrize("domain", ["retail", "airline"])
def test_tool_dictionary_retains_every_field_and_fits_opening_request(domain):
    from aieval import tau

    env = tau.environment(domain)
    compact = campaign.tool_dictionary(env.tools_info)
    for name, info in compact["functions"].items():
        original = next(t["function"] for t in env.tools_info if t["function"]["name"] == name)
        assert original["description"] == info["description"]
        assert original["parameters"]["required"] == info["required"]
        assert original["parameters"]["properties"] == {
            k: compact["types"][i] for k, i in info["arguments"].items()
        }
    assert len(compact["functions"]) == len(env.tools_info)
    assert len((env.wiki + runner.encode(compact)).encode()) < 14500


@pytest.mark.integration
@pytest.mark.parametrize("domain", ["retail", "airline"])
def test_additive_state_check_preserves_original_reward(domain):
    from aieval import tau

    suite = catalog.load("tau-" + domain)
    record = suite.archive("gpt-4o")
    env = tau.environment(domain)
    for case in (suite.cases[0], suite.cases[2]):
        output = record[case.id, 0]["output"]
        original = suite.grade(case, output)
        assert "state_matches" not in original
        extra = tau.replay(env, case, output, check_state=True)
        assert extra["pass"] == original["pass"]
        assert extra["reward_rule"] == ("outputs" if case.key["outputs"] else "state")
        assert extra["joint_pass"] == (extra["pass"] and extra["state_matches"])


def test_unsealed_runs_and_tampered_cells_never_enter_comparisons(project):
    root, a = project
    campaign.create(root, a, routes=["local-qwen"], suites=["gsm8k"])
    campaign.exercise(root, a, 1)
    path = campaign.cell_path(root, 1, True)
    (path / "complete.json").rename(path / "paused")
    summary = campaign.report(root, rehearsal=True)
    assert summary["rows"][0]["status"] == "interrupted" and summary["completed"] == 0
    (path / "paused").rename(path / "complete.json")
    log = path / "records.jsonl"
    log.write_text(log.read_text().replace('"status":"scored"', '"status":"participant_error"'))
    with pytest.raises(ValueError, match="checksum"):
        campaign.report(root, rehearsal=True)


def test_synthetic_attempts_and_unmatched_protocols_cannot_be_compared(project):
    from aieval import stats

    root, a = project
    campaign.create(root, a, routes=["local-qwen"], suites=["gsm8k"], limit=2)
    p, rows = campaign.exercise(root, a, 1)
    with pytest.raises(ValueError, match="rehearsal"):
        stats.compare((p, rows), (p, rows))
    first = p | {"settings": p["settings"] | {"mode": "managed"}}
    second = first | {"settings": first["settings"] | {"campaign_sha256": "other"}}
    with pytest.raises(ValueError, match="campaign"):
        stats.compare((first, rows), (second, rows))


@pytest.mark.usefixtures("expected_snapshot_warning")
def test_oversize_warning_visible_even_when_an_offline_fixture_was_graded(project, monkeypatch):
    root, a = project
    monkeypatch.setattr(
        catalog,
        "load",
        lambda name: catalog.Suite(
            name, [catalog.Case("one", "x" * 18000, {})], lambda *_: {"pass": True}
        ),
    )
    campaign.create(root, a, routes=["aieval-openai41"], suites=["gsm8k"])
    campaign.exercise(root, a, 1)
    result = campaign.report(root, rehearsal=True)
    assert result["rows"][0]["oversize_calls"] == 1
    assert "over 16 KiB" in campaign.markdown(result)


def test_zero_or_changed_plan_identity_is_rejected(project):
    root, a = project
    campaign.create(root, a, routes=["local-qwen"], suites=["gsm8k"])
    with pytest.raises(ValueError, match="configuration"):
        campaign.exercise(root, Access(root / "alternate", local_port=50413), 1)
    assert not campaign.cell_path(root, 1, True).exists()


@pytest.mark.parametrize(
    "defect", ["empty", "unapproved", "wrong-slot", "wrong-amount", "simulated"]
)
def test_scored_slots_require_matching_receipts(project, monkeypatch, defect):
    root, a = project
    a.ledger.open("test")
    campaign.create(root, a, routes=["local-qwen"], suites=["gsm8k"], limit=2)

    async def answer(self, route, plan, mark):
        mark()
        _, data = await simulation(a.registry, "ok")(plan)
        return httpx2.Response(200, json=data)

    monkeypatch.setattr(Connector, "_send", answer)
    plan, rows = campaign.exercise(
        root, a, 1, rehearsal=False, budget="test", confirm=lambda _: True, retain_answers=True
    )
    assert campaign.verify_links(root, a) == 2
    usage = rows[0]["answer"]["usage"]
    call = usage["model"][0]
    if defect == "empty":
        usage.clear()
    elif defect == "unapproved":
        call.pop("approval")
    elif defect == "wrong-slot":
        other = rows[1]["answer"]["usage"]["model"]
        usage["model"], rows[1]["answer"]["usage"]["model"] = other, usage["model"]
    elif defect == "wrong-amount":
        call["reserved_micro_usd"] = 999
    else:
        call["origin"] = "simulated"
    monkeypatch.setattr(campaign, "_read_cell", lambda *args: (plan, rows))
    with pytest.raises(ValueError, match="receipt"):
        campaign.verify_links(root, a)


def test_length_stops_and_cost_coverage_are_visible(project, monkeypatch):
    root, a = project
    a.ledger.open("test")
    campaign.create(root, a, routes=["local-qwen"], suites=["gsm8k"], limit=3)

    async def answer(self, route, plan, mark):
        mark()
        _, data = await simulation(a.registry, "partial")(plan)
        data["choices"][0]["finish_reason"] = "length"
        return httpx2.Response(200, json=data)

    monkeypatch.setattr(Connector, "_send", answer)
    campaign.exercise(
        root, a, 1, rehearsal=False, budget="test", confirm=lambda _: True, retain_answers=True
    )
    (row,) = campaign.report(root)["rows"]
    assert row["accounting"]["finishes"] == {"length": 1}
    assert row["errors"] == {"Refused": 1, "not_attempted": 2}
    assert campaign.verify_links(root, a) == 1


@pytest.mark.usefixtures("expected_snapshot_warning")
def test_long_history_only_affects_explicit_interactive_cells(project, monkeypatch):
    root, a = project
    import aieval.access.status as status

    original = status.routes

    def priced(access):
        for row in original(access):
            yield row | dict(per_mtok=[1, 3])

    monkeypatch.setattr(campaign, "inspect_routes", priced)
    alias = "aieval-openai41"
    args = dict(routes=[alias], simulator=alias, limit=1, max_tokens=256)
    with pytest.raises(ValueError):
        campaign.create(root, a, **args, suites=["gsm8k"], long_history=True)
    p = campaign.create(root, a, **args, suites=["gsm8k", "tau-retail"], long_history=True)
    direct, agent = p["cells"]
    assert direct["paid_body_limit"] == 16384
    assert agent["paid_body_limit"] == 98304
    assert agent["capacity"]["reservation_upper_micro_usd"] == 61 * campaign.reservation_micro_usd(
        98304, 256, [1, 3]
    )
    turn = campaign._Turn(a, p, agent, 0, True, None, None, None)
    import asyncio

    asyncio.run(turn.send("user", "x" * 85000, "ok"))
    asyncio.run(turn.send("agent", "x" * 98000, "ok"))
    asyncio.run(turn.send("agent", "x" * 98304, "ok"))
    assert not turn.calls["user"][0]["exceeds_paid_size_limit"]
    assert [c["exceeds_paid_size_limit"] for c in turn.calls["agent"]] == [False, True]


def _paired_args():
    return dict(
        routes=["aieval-groq20", "groq-gpt-oss-120b"],
        suites=["gsm8k"],
        limit=None,
        baseline="aieval-groq20",
        independent_pairs=True,
        interleave=True,
        exclude=["1"],
    )


@pytest.mark.parametrize(
    "change",
    [
        {"routes": ["aieval-groq20"]},
        {"suites": ["bbh"]},
        {"suites": ["ifeval"]},
        {"trials": 2},
        {"exclude": ["3"]},
        {"exclude": ["1", "1"]},
        {"exclude": ["0", "1", "2"]},
        {"interleave": False},
        {"routes": ["aieval-groq20", "claude-sonnet"]},
        {"settings": {"aieval-groq20": {"temperature": 0.1}}},
    ],
)
def test_pair_rejects_unmatched_design(project, change):
    root, a = project
    with pytest.raises(ValueError):
        campaign.create(root, a, **(_paired_args() | change))
    assert not root.exists()


def test_interleaved_schedule_is_frozen_and_excludes_pilots(project, monkeypatch):
    root, a = project
    plan = campaign.create(root, a, **_paired_args())
    selection = plan["selections"]["gsm8k"]
    assert set(selection["ids"]) == {"0", "2"} and selection["total"] == 3
    assert sorted(plan["first_arm"]) == [1, 2]
    duplicate = campaign.create(root.parent / "other", a, **_paired_args())
    assert duplicate["first_arm"] == plan["first_arm"]
    with pytest.raises(Refused):
        campaign.exercise(root, a, 1)
    launched = []
    original = campaign._Turn.solve

    def observe(turn, case):
        launched.append((case.id, turn.cell["number"]))
        return original(turn, case)

    monkeypatch.setattr(campaign._Turn, "solve", observe)
    assert cli.main(["campaign", "rehearse", "demo", "--all"]) == 0
    assert launched == [
        (cid, arm)
        for cid, lead in zip(selection["ids"], plan["first_arm"], strict=True)
        for arm in (lead, 3 - lead)
    ]
    assert campaign.report(root, rehearsal=True)["completed"] == 2
    assert not a.ledger.path.exists()


def test_interleaved_refusal_halts_both_arms_without_losing_assignments(project, monkeypatch):
    root, a = project
    campaign.create(root, a, **_paired_args())
    calls = []

    async def prepare(self, request, **kw):
        calls.append(request.route_id)
        raise Refused("offline")

    monkeypatch.setattr(Access, "prepare", prepare)
    campaign.exercise_pair(
        root, a, rehearsal=False, budget="test", confirm=lambda _: True, retain_answers=True
    )
    assert len(calls) == 1
    report = campaign.report(root)
    assert report["comparisons"] == []
    assert sum(r["assigned"] for r in report["rows"]) == 4
    assert sum(r["errors"].get("not_attempted", 0) for r in report["rows"]) == 3
    assert not a.ledger.path.exists()


def test_offline_ifeval_pair_checks_alignment_before_loading_cases(monkeypatch, capsys):
    monkeypatch.setattr(catalog, "load", lambda name: pytest.fail("loaded a suite"))
    ids = ["synthetic-a", "synthetic-b"]
    settings = {"temperature": 0, "stop": ["private-marker"]}
    options = dict(baseline_settings=settings, candidate_settings=settings.copy())
    result = paired_schedule("ifeval", ids, ids.copy(), **options)
    assert result["first_arm"] == [1, 2]
    assert result["pairs"] == 2 and result["assignments"] == 4
    assert result["ab"] == result["ba"] == 1

    for other in (ids[::-1], ids[:1], [ids[0], "synthetic-c"]):
        with pytest.raises(ValueError, match="order"):
            paired_schedule("ifeval", ids, other, **options)
    with pytest.raises(ValueError, match="settings"):
        paired_schedule("ifeval", ids, ids, baseline_settings=settings, candidate_settings={})

    out, err = capsys.readouterr()
    assert not out and "offline paired schedule done" in err and "assignments=4" in err
    assert "failed" in err and "elapsed_s=" in err
    assert "synthetic-" not in err and "private-marker" not in err


def test_offline_pair_preserves_seeded_gsm8k_blocks_and_odd_tail():
    ids = ["a", "b", "c", "d", "e"]
    result = paired_schedule(
        "gsm8k", ids, ids, baseline_settings={}, candidate_settings={}, seed=42
    )
    assert result["first_arm"] == [2, 1, 1, 2, 1]
    assert result["ab"] == 3 and result["ba"] == 2


def test_offline_pair_compares_existing_case_digests(capsys):
    def selection(prompt="synthetic-prompt", key="synthetic-key"):
        cases = [catalog.Case("synthetic-id", prompt, {"target": key})]
        suite = catalog.Suite("ifeval", cases, lambda *_: pytest.fail("graded a case"))
        return campaign._selection(suite, limit=None, seed=2026)

    def preview(left, right):
        return paired_schedule(
            "ifeval",
            left["ids"],
            right["ids"],
            baseline_settings={},
            candidate_settings={},
            baseline_cases_sha256=left.get("cases"),
            candidate_cases_sha256=right.get("cases"),
        )

    original = selection()
    ids_only = {"ids": original["ids"]}
    expected = preview(ids_only, ids_only)
    assert preview(original, selection()) == expected
    assert preview(original, ids_only) == preview(ids_only, original) == expected
    for changed in (selection(prompt="revised"), selection(key="revised")):
        assert original["ids"] == changed["ids"]
        with pytest.raises(ValueError, match="case digests differ"):
            preview(original, changed)
    malformed = original | {"cases": "private-marker"}
    with pytest.raises(ValueError, match="SHA-256"):
        preview(malformed, malformed)

    out, err = capsys.readouterr()
    assert not out and "case digests match" in err
    assert err.count("warning") == 2 and "skipped" in err
    assert original["cases"] not in err and "private-marker" not in err and "synthetic-" not in err


@pytest.mark.parametrize("refuse", [False, True], ids=["complete", "first-refused"])
def test_ifeval_streams_in_memory(tmp_path, monkeypatch, refuse, capsys):
    cases = [catalog.Case(i, f"synthetic-{i}", {}) for i in ("one", "two")]
    suite = catalog.Suite("ifeval", cases, lambda c, out: {"pass": out == "ok"})
    selection = campaign._selection(suite, None, 2026, shuffle=True)
    ids = selection["ids"]
    preview = paired_schedule(
        "ifeval", ids, ids, baseline_settings={}, candidate_settings={}, seed=2026
    )
    plan = dict(
        selections={"ifeval": selection},
        first_arm=preview["first_arm"],
        trials=1,
        seed=2026,
        limit=None,
        versions={},
        generation={},
        simulator=None,
        cells=[
            dict(
                number=n,
                route=arm,
                suite="ifeval",
                adapter="direct-v1",
                assigned=2,
                reason=None,
                code_consent=False,
            )
            for n, arm in enumerate(("A", "B"), 1)
        ],
    )
    plan["sha256"] = runner.digest(plan)
    monkeypatch.setattr(campaign, "load", lambda root: plan)
    with pytest.raises(ValueError, match="frozen interleaved"):
        campaign.exercise_pair(tmp_path, None)

    events, attempts, outcomes = [], [], []
    runs = {}

    # Keep the runner's attempt and the campaign's shared stop callbacks.
    # Replace only the durable stream protocol with in-memory yields.
    def memory(path, suite, arm, fn, *, progress, limit, seed, shuffle, **options):
        ordered = runner.select(suite, limit, seed, shuffle=shuffle)
        rows = []
        runs[arm] = (
            runner.plan(suite, arm, ordered, options["trials"], seed, options["settings"]),
            rows,
        )
        events.append(("ready", arm))
        yield None
        for position, case in enumerate(ordered, 1):
            events.append((case.id, arm))
            row = runner.attempt(suite, fn, case, 0)
            rows.append(row)
            progress(position, len(ordered), row)
            outcomes.append(row.get("error", row["status"]))
            yield row
        events.append(("end", arm))

    async def synthetic_send(turn, role, prompt, fixture):
        attempts.append((prompt, turn.cell["route"]))
        if refuse:
            raise Refused("synthetic-refusal")
        return "ok"

    monkeypatch.setattr(catalog, "load", lambda name: suite)
    monkeypatch.setattr(campaign, "_versions", lambda access: {})
    monkeypatch.setattr(campaign._Turn, "send", synthetic_send)
    monkeypatch.setattr(runner, "stream_attempts", memory)
    failures = []
    streams = {n: campaign._steps(tmp_path, None, n, plan=plan, failures=failures) for n in (1, 2)}
    campaign._interleave(preview["first_arm"], streams)

    slots = [(ids[0], "A"), (ids[0], "B"), (ids[1], "B"), (ids[1], "A")]
    assert events == [("ready", "A"), ("ready", "B"), *slots, ("end", "A"), ("end", "B")]
    expected = [(f"synthetic-{i}", arm) for i, arm in slots]
    assert attempts == (expected[:1] if refuse else expected)
    assert outcomes == (["Refused"] + ["not_attempted"] * 3 if refuse else ["scored"] * 4)
    assert paired_coverage(runs["A"], runs["B"]) == dict(
        pairs=2,
        both_scored=0 if refuse else 2,
        one_scored=0,
        neither_scored=2 if refuse else 0,
        rehearsal=True,
    )
    assert not list(tmp_path.iterdir())
    out, err = capsys.readouterr()
    assert not out and "synthetic-" not in err


def test_interrupted_send_preserves_exact_paid_receipt(project, monkeypatch):
    from datetime import UTC, datetime

    from aieval.access import load_registry

    root, _ = project
    alias = "aieval-groq20"
    day = datetime.now(UTC).date().isoformat()
    window = dict(per_mtok=[1, 2], valid_from=day, valid_until=day, source="https://example.org")
    a = Access(registry=load_registry(desktop={"groq": "rosterbench"}, rates={alias: window}))
    a.ledger.open("test", "1")
    campaign.create(root, a, routes=[alias], suites=["gsm8k"], limit=1)

    async def interrupt(self, request):
        # Interrupt after reservation, before a response returns.
        raise TimeoutError

    monkeypatch.setattr(Connector, "run", interrupt)
    campaign.exercise(
        root, a, 1, rehearsal=False, budget="test", confirm=lambda q: True, retain_answers=True
    )
    (row,) = a.ledger.history("test")
    assert row["status"] == "uncertain"
    account = campaign.report(root)["rows"][0]["accounting"]
    assert account["reserved_micro_usd"] == row["reserved"] > 0
    assert account["settlement"] == {"uncertain": 1}
    # Never pass an incomplete capture off as a verified exchange.
    with pytest.raises(ValueError, match="HTTP audit"):
        campaign.verify_links(root, a)
