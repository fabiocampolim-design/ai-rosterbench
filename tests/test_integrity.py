"""Independent checks for scoring, provenance and interrupted runs. No datasets required."""

import json
from copy import deepcopy
from itertools import product
from math import comb

import pytest

from ai_rosterbench.reports import paired_coverage
from aieval import runner, stats
from aieval.catalog import Case, Suite


@pytest.fixture
def questions():
    return Suite(
        "sample",
        [Case(i, "test", {}) for i in ("a", "b")],
        lambda c, output: {"pass": output == "yes"},
    )


def participant(c, t):
    return {"output": "yes" if c.id == "a" else "no", "cost": 0.25}


@pytest.fixture
def sample(questions, tmp_path):
    return runner.run(tmp_path / "run", questions, "test", participant, trials=2)


@pytest.mark.parametrize(
    "wrong",
    [
        {"id": "unknown"},
        {"id": "b"},
        {"trial": True},
        {"trial": 0.0},
        {"trial": 2},
        {"trial": 1},
        {"grade": {"pass": 2}},
        {"status": "unknown"},
        {"elapsed_s": -1},
        {"elapsed_s": float("nan")},
        {"answer": {"cost": -1}},
    ],
)
def test_both_metric_paths_refuse_corrupt_trials(sample, wrong):
    p, rows = deepcopy(sample)
    rows[0].update(wrong)
    with pytest.raises(ValueError):
        stats.summarize(p, rows)
    with pytest.raises(ValueError):
        stats.compare(sample, (p, rows))


def test_paired_comparison_rejects_missing_repeat_even_when_all_cases_present(sample):
    p, rows = sample
    with pytest.raises(ValueError):
        stats.compare(sample, (p, rows[:-1]))


@pytest.mark.parametrize(
    "bad",
    [
        '"output":"yes","output":"no"',
        '"output":"yes","cost":-1',
        '"output":"yes","cost":true',
        '"output":"yes","cost":Infinity',
        '"output":"yes","usage":{"x":NaN}',
        '"output":"yes","usage":{"x":1,"x":2}',
        '"output":"yes","cost":1e999',
        '"output":"yes","usage":{"x":1e999}',
    ],
)
def test_reject_ambiguous_or_nonfinite_submission_before_recording(tmp_path, questions, bad):
    path = tmp_path / "in"
    path.write_text('{"id":"a","trial":0,' + bad + '}\n{"id":"b","trial":0,"output":"no"}\n')
    with pytest.raises(ValueError):
        runner.submissions(path, questions.cases, 1)


@pytest.mark.parametrize("change", ["missing", "unterminated", "duplicate_key"])
def test_preserve_incomplete_evidence_on_resume(tmp_path, questions, change):
    def interrupt(n, total, row):
        raise KeyboardInterrupt

    path = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        runner.run(path, questions, "demo", participant, progress=interrupt)
    log = path / "records.jsonl"
    if change == "missing":
        log.rename(path / "archived")
    elif change == "unterminated":
        log.write_bytes(log.read_bytes().rstrip())
    else:
        log.write_text(log.read_text().replace('"id":"a"', '"id":"wrong","id":"a"'))
    before = log.read_bytes() if log.exists() else None
    with pytest.raises(ValueError):
        runner.run(path, questions, "demo", participant, resume=True)
    assert (log.read_bytes() if log.exists() else None) == before
    assert not (path / "complete.json").exists()


@pytest.mark.parametrize("mode", ["agent", "model", "local"])
def test_no_unattended_redispatch_after_interruption(tmp_path, questions, mode):
    path = tmp_path / "run"
    calls = []

    def interrupt(c, t):
        calls.append((c.id, t))
        raise KeyboardInterrupt

    options = dict(settings={"mode": mode, "revision": "v1"})
    with pytest.raises(KeyboardInterrupt):
        runner.run(path, questions, "live", interrupt, **options)
    with pytest.raises(ValueError):
        runner.run(path, questions, "live", participant, resume=True, **options)
    assert not (path / "complete.json").exists()
    assert calls == [("a", 0)]


def test_progress_callback_cannot_change_future_assignments(tmp_path, questions):
    def progress(n, total, row):
        row["grade"]["pass"] = False
        row["answer"]["output"] = "tampered"

    result = runner.run(tmp_path / "run", questions, "test", participant, progress=progress)
    assert stats.summarize(*result)["passed"] == 1


@pytest.mark.parametrize("n", range(1, 6))
def test_reliability_for_every_binary_outcome_against_exhaustive_draws(n):
    from itertools import combinations

    p = dict(suite="sample", participant="demo", settings={}, trials=n, ids=["a"], total=1)
    for outcomes in product([False, True], repeat=n):
        rows = [
            dict(id="a", trial=t, status="scored", grade={"pass": y}, elapsed_s=1)
            for t, y in enumerate(outcomes)
        ]
        report = stats.summarize(p, rows)
        for k in range(1, n + 1):
            draws = list(combinations(outcomes, k))
            assert report[f"pass@{k}"] == pytest.approx(sum(map(any, draws)) / comb(n, k))
            assert report[f"pass^{k}"] == pytest.approx(sum(map(all, draws)) / comb(n, k))
        assert report["cost"] is None


def test_inflight_marker_tracks_only_unfinished_external_attempt(tmp_path, questions):
    folder = tmp_path / "session"
    markers = []

    def invoke(c, t):
        markers.append(json.loads((folder / "inflight.json").read_text()))
        if c.id == "b":
            raise KeyboardInterrupt
        return {"output": "yes"}

    with pytest.raises(KeyboardInterrupt):
        runner.run(folder, questions, "example", invoke, settings={"mode": "model"})
    assert [(x["id"], x["trial"]) for x in markers] == [("a", 0), ("b", 0)]
    assert json.loads((folder / "inflight.json").read_text()) == markers[-1]
    assert len((folder / "records.jsonl").read_text().splitlines()) == 1
    assert "output" not in markers[-1]


def test_metric_paths_accept_any_complete_order(sample):
    p, rows = sample
    assert stats.compare(sample, (p, rows[::-1]))["tied"] == 2
    assert stats.summarize(p, rows[::-1])["passed"] == 2


def test_paired_coverage_matches_trials_and_counts_failed_grades_as_scored(sample, capsys):
    plan, rows = sample

    def unattempted(row):
        return dict(
            id=row["id"],
            trial=row["trial"],
            elapsed_s=0,
            status="participant_error",
            error="not_attempted",
        )

    left = [unattempted(rows[0]), rows[1], unattempted(rows[2]), rows[3]]
    right = [unattempted(rows[0]), rows[2], unattempted(rows[1]), rows[3]]
    assert not rows[3]["grade"]["pass"]
    capsys.readouterr()
    assert paired_coverage((plan, left), (plan, right)) == dict(
        pairs=4, both_scored=1, one_scored=2, neither_scored=1, rehearsal=False
    )
    out, err = capsys.readouterr()
    assert not out and "offline paired coverage done" in err
    assert "both_scored=1 one_scored=2 neither_scored=1" in err and "elapsed_s=" in err
    with pytest.raises(ValueError, match="unresolved attempts"):
        stats.compare((plan, left), (plan, right))


def test_paired_coverage_rejects_missing_duplicate_or_unmatched_records(sample, capsys):
    plan, rows = sample
    for bad in (rows[:-1], rows[:-1] + [rows[0]]):
        with pytest.raises(ValueError):
            paired_coverage(sample, (plan, bad))
    for change in (
        dict(cases="private-digest"),
        dict(ids=plan["ids"][::-1]),
        dict(suite="private-suite"),
        dict(settings={"mode": "rehearsal"}),
    ):
        with pytest.raises(ValueError):
            paired_coverage(sample, (plan | change, rows))
    managed = dict(mode="managed", campaign_sha256="a" * 64)
    with pytest.raises(ValueError, match="campaign"):
        paired_coverage(
            (plan | dict(settings=managed), rows),
            (plan | dict(settings=managed | dict(campaign_sha256="b" * 64)), rows),
        )
    out, err = capsys.readouterr()
    assert not out and "offline paired coverage failed" in err and "private-" not in err


def test_interrupted_run_rejects_an_edited_scored_answer(tmp_path, questions):
    path = tmp_path / "run"

    def halt(*_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        runner.run(path, questions, "demo", participant, progress=halt)
    log = path / "records.jsonl"
    row = json.loads(log.read_text())
    row["answer"]["output"] = "edited"
    log.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="checksum"):
        runner.run(path, questions, "demo", participant, resume=True)
    assert not (path / "complete.json").exists()


def test_percentile_interval_uses_documented_draw_count_level_and_seed(questions):
    import random
    from statistics import fmean

    cases = [Case(str(i), "?", {}) for i in range(47)]
    p = runner.plan(questions, "sample", cases, 1, 0, {})

    def rows(offset):
        return [
            runner.attempt(
                questions,
                lambda c, t: {"output": "yes" if (int(c.id) + offset) % 5 < 2 else "no"},
                c,
                0,
            )
            for c in cases
        ]

    baseline, candidate = rows(0), rows(2)
    changes = [-1, -1, 0, 1, 1] * 9 + [-1, -1]
    rng = random.Random(2026)
    ordered = sorted(fmean(rng.choices(changes, k=47)) for _ in range(2000))
    delta = stats.compare((p, baseline), (p, candidate))
    assert delta["interval"] == [ordered[49], ordered[1949]]
