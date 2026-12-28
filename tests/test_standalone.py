"""The installed demonstration never selects a billable participant."""

import json
import tomllib
from pathlib import Path

import pytest

from ai_rosterbench import Preferences, capabilities, export_baseline, recommend, routes
from ai_rosterbench.demo import demo_bytes
from ai_rosterbench.reports import BASELINE


def test_quick_start_from_an_unrelated_directory(tmp_path, monkeypatch, capsys):
    """Run the documented offline commands in the ordinary standalone CI suite."""
    from ai_rosterbench.cli import main

    monkeypatch.chdir(tmp_path)
    assert main(["examples"]) == 0
    examples = Path(capsys.readouterr().out.strip())
    assert examples.is_absolute()
    assert main(["plan", str(examples / "factors.toml"), "-q"]) == 0
    assert main(["screen", str(examples / "panel.toml"), "-q"]) == 0
    assert main(["recommend", "state", "--config", str(examples / "rosterbench.toml"), "-q"]) == 0
    assert not list(tmp_path.iterdir())


def test_rebuild_and_check_example():
    assert BASELINE.read_bytes() == demo_bytes()
    data = capabilities(verbosity=3)
    assert data["status"] == "synthetic"
    assert not data["qualified"]
    catalog = {r["alias"] for r in routes()["routes"]}
    assert not catalog.intersection(data["configurations"])
    for activity in data["activities"]:
        for level in range(4):
            report = recommend(activity, verbosity=level)
            assert report["status"] == "synthetic"
            assert report["next_test"] is None and not report["automatic_fallback"]
        assert recommend(activity, Preferences(allowed=sorted(catalog)))["priority"] == []


def test_partial_success_format_and_action_recovery_are_distinct():
    assert capabilities("state")["activities"]["state"]["scores"]["demo-birch"] == {
        "passed": 2,
        "scored": 2,
    }
    assert "demo-birch" not in recommend("state")["priority"]
    assert recommend("reasoning")["scores"]["demo-cedar"]["passed"] == 3
    assert recommend("reasoning_correct")["scores"]["demo-cedar"]["passed"] == 5
    report = recommend("state", Preferences(providers=["demo-grove"]))
    assert report["upper_bounds"]["2"]["union"] == 5
    assert report["fallback_tests"] == [
        dict(candidate="demo-fern", additional_cases=1, after_invalid_action=1)
    ]
    assert recommend("state", Preferences(local_only=True))["priority"] == ["demo-reed"]
    assert not recommend("state", Preferences(allowed=[]))["priority"]


def test_export_keeps_the_demonstration_label(tmp_path):
    dest = tmp_path / "comparison"
    export_baseline(dest)
    assert json.loads((dest / "capabilities.json").read_bytes()) == capabilities(verbosity=3)
    assert tomllib.loads((dest / "baseline.toml").read_text())["status"] == "synthetic"
    assert not tomllib.loads((dest / "fallbacks.toml").read_text())["automatic_fallback"]
    assert "2/2†" in (dest / "report.md").read_text()
    with pytest.raises(FileExistsError):
        export_baseline(dest)


def test_mcp_discovery_uses_the_same_synthetic_boundary():
    import asyncio
    import sys

    mcp = pytest.importorskip("mcp")

    async def check():
        server = mcp.StdioServerParameters(
            command=sys.executable, args=["-B", "-m", "ai_rosterbench", "mcp"]
        )
        async with mcp.stdio_client(server) as (read, write):
            async with mcp.ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {t.name for t in tools.tools} == {
                    "routes",
                    "plan",
                    "screen",
                    "capabilities",
                    "recommend",
                }
                for filters in ({}, {"providers": ["openai"]}):
                    reply = await session.call_tool(
                        "recommend", {"activity": "state", "preferences": filters}
                    )
                    assert not reply.is_error
                    result = json.loads(reply.content[0].text)
                    assert result["status"] == "synthetic" and result["next_test"] is None
                    assert bool(result["priority"]) == (not filters)

    asyncio.run(asyncio.wait_for(check(), timeout=60))


def test_library_verification_keeps_stdout_empty(tmp_path, monkeypatch, capsys):
    from hashlib import sha256

    from aieval import assets

    monkeypatch.setattr(assets, "DATA", tmp_path)
    monkeypatch.setattr(assets, "SOURCES", {"fixture": {"sha256": sha256(b"").hexdigest()}})
    with pytest.raises(ValueError, match="rosterbench bench fetch"):
        assets.asset("fixture")
    (tmp_path / "fixture").touch()
    assets.fetch()
    out, err = capsys.readouterr()
    assert not out and "verified" in err
