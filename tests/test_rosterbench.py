"""Offline public API examples, including negative controls on advisory output."""

import json
from itertools import combinations, product

import pytest

from ai_rosterbench import (
    capabilities,
    plan,
    recommend,
    routes,
    screen,
)
from ai_rosterbench.cli import main


def test_same_types_and_state_through_both_names():
    import ai_rosterbench.access.ledger as ledger

    import ai_rosterbench.access as access
    import ai_rosterbench.api as api
    import ai_rosterbench.campaign as campaign
    import ai_rosterbench.runner as runner
    import ai_rosterbench.stats as stats
    import aieval.access
    import aieval.api
    import aieval.campaign
    import aieval.runner
    import aieval.stats

    assert access is aieval.access
    assert access.Refused is aieval.access.Refused
    assert ledger is aieval.access.ledger
    assert api is aieval.api and campaign is aieval.campaign
    assert stats is aieval.stats and runner is aieval.runner
    assert (
        access.load_registry(desktop={"groq": "rosterbench"})
        .resolve("aieval-groq20")
        .account.credential.service
        == "rosterbench"
    )


def test_reports_have_four_safe_detail_levels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = [routes("local", verbosity=n) for n in range(4)]
    assert report[0] == {"count": 1, "availability": "unknown"}
    assert report[1]["routes"][0]["alias"] == "local-qwen"
    assert "protocol" in report[2]["routes"][0]
    assert "routing_sha256" in report[3]
    assert not list(tmp_path.iterdir())
    for n in (-1, 4, False):
        with pytest.raises(ValueError):
            capabilities(verbosity=n)


@pytest.mark.parametrize("strength", [2, 3])
def test_all_and_only_feasible_interactions(strength):
    factors = dict(
        size=["s", "m", "l"], style=["plain", "json"], tools=["on", "off"], run=["a", "b"]
    )
    excluded = [{"size": "l", "run": "b"}, {"style": "json", "tools": "off"}]
    # Enumerate the valid grid independently of the planner's scoring algorithm.
    valid = [
        v
        for v in product(*factors.values())
        if not ((v[0] == "l" and v[3] == "b") or (v[1] == "json" and v[2] == "off"))
    ]
    result = plan(factors, strength=strength, exclude=excluded, verbosity=3)
    selected = [tuple(r.values()) for r in result["rows"]]
    assert set(selected) <= set(valid)
    assert len(set(selected)) == len(selected)
    assert result["complete"] and result["missing"] == []
    for columns in combinations(range(len(factors)), strength):
        assert {tuple(r[i] for i in columns) for r in valid} == {
            tuple(r[i] for i in columns) for r in selected
        }
    assert result == plan(factors, strength=strength, exclude=excluded, verbosity=3)


def test_design_limit_keeps_uncovered_pairs_visible():
    factors = dict.fromkeys(list("abcde"), ["yes", "no"])
    full = plan(factors)
    assert full["selected"] <= 8 and full["covered"] == full["possible"] == 40
    part = plan(factors, limit=1, verbosity=3)
    assert part["covered"] == 10 and len(part["missing"]) == 30 and not part["complete"]
    for invalid in (
        dict(limit=True),
        dict(strength=4),
        dict(exclude=[{}]),
        dict(exclude=[{"a": "maybe"}]),
        dict(exclude=[{"a": "yes"}, {"a": "no"}]),
    ):
        with pytest.raises(ValueError):
            plan(factors, **invalid)
    with pytest.raises(ValueError):
        plan(dict.fromkeys(list("abcdefghijklmnop"), ["a", "b"]))


def test_sparse_design_and_explicit_eligibility():
    names = ["local-qwen", "aieval-groq20", "aieval-openai41"]
    suites = ["bbh", "ifeval", "tau-retail", "tau-airline"]
    result = screen(names, suites, anchor="bbh")
    assert result["selected"] == 6 and result["total"] == 12
    assert list(result["coverage"].values()) == [3, 1, 1, 1]
    eligible = dict(zip(names, [[], ["bbh"], ["bbh", "tau-retail"]], strict=True))
    sparse = screen(names, suites, anchor="bbh", eligible=eligible, verbosity=3)
    assert sparse["skipped"] == {"local-qwen": "anchor unavailable"}
    assert sparse["selected"] == 3 and sparse["uncovered_suites"] == ["ifeval", "tau-airline"]
    with pytest.raises(ValueError):
        screen(names, suites, anchor="bbh", eligible={})
    with pytest.raises(ValueError):
        screen(["unknown"], suites, anchor="bbh")


def test_cli_and_skill_export(tmp_path, capsys):
    from pathlib import Path

    assert main(["examples"]) == 0
    output = capsys.readouterr()
    examples = Path(output.out.strip())
    assert examples.is_absolute() and "offline" in output.err
    assert main(["plan", str(examples / "factors.toml"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["covered"] == 40
    assert main(["screen", str(examples / "panel.toml"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["selected"] == 8
    for command in ("access", "bench"):
        with pytest.raises(SystemExit) as help_exit:
            main([command, "--help"])
        assert help_exit.value.code == 0
        assert f"usage: rosterbench {command}" in capsys.readouterr().out
    assert main(["recommend", "state", "--json", "-q"]) == 0
    assert json.loads(capsys.readouterr().out) == recommend("state", verbosity=0)
    assert main(["skill", "--install", str(tmp_path)]) == 0
    skill = tmp_path / "ai-rosterbench"
    assert (skill / "SKILL.md").is_file()
    assert "Apache License" in (skill / "LICENSE").read_text()
    assert main(["skill", "--install", str(tmp_path)]) == 1
    design = tmp_path / "design.json"
    design.write_text('{"factors":{}, "factors":{}}')
    assert main(["plan", str(design)]) == 1
    design.write_text('{"allow_code":true}')
    assert main(["rehearse", str(design)]) == 1
