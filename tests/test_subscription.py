"""Local subscription gate contract with synthetic status samples only."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from aieval.access import ClaudeUsage, Refused
from aieval.access.quota import check_plan, windows


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {"rateLimits": None},
        {"rateLimits": "unavailable"},
        {"rateLimits": {"primary": [10]}},
        {"rateLimits": {"primary": {"usedPercent": 1}, "secondary": "unknown"}},
        {"rateLimits": {"primary": {"usedPercent": 0}, "rateLimitReachedType": "weekly"}},
    ],
)
def test_unknown_or_exhausted_quota_is_a_controlled_refusal(data):
    with pytest.raises(ValueError):
        windows(data)


@pytest.mark.parametrize(
    "invalid",
    [
        (None, (1,)),
        (datetime(2026, 1, 1), (1,)),
        ("recent", (1,)),
        ("fresh", None),
        ("fresh", "3"),
        ("fresh", 4),
        ("fresh", (True,)),
        ("fresh", (0, float("nan"))),
        ("fresh", (0, 75)),
        ("future", (0,)),
    ],
)
def test_unusable_operator_reading_never_qualifies(invalid):
    when, percent = invalid
    if when == "fresh":
        when = datetime.now(UTC)
    elif when == "future":
        when = datetime.now(UTC) + timedelta(days=1)
    assert not ClaudeUsage("approval", when, percent, "disabled").valid_for("approval")


@pytest.mark.parametrize(
    "models",
    [
        None,
        [],
        [{"model": None}],
        ["bad row"],
        [{"model": "other"}],
        [{"model": "selected"}, {"model": "private value"}],
        [{"model": "selected"}, {"model": "selected"}],
    ],
)
def test_status_verification_refuses_malformed_or_unavailable_selector(monkeypatch, models):
    async def login(*args):
        return True

    async def status(rt):
        return {"rateLimits": {"primary": {"usedPercent": 12}}}, models

    monkeypatch.setattr("aieval.access.agents._login", login)
    monkeypatch.setattr("aieval.access.quota.codex_status", status)
    with pytest.raises(Refused) as exc:
        asyncio.run(check_plan(None, "codex", "selected"))
    assert "private" not in str(exc.value)


def test_codex_requires_both_windows_for_eligibility_when_supplied(monkeypatch):
    async def login(*args):
        return True

    async def status(rt):
        return {
            "rateLimits": {"primary": {"usedPercent": 0}, "secondary": {"usedPercent": 74.99}}
        }, [{"model": "selected"}]

    monkeypatch.setattr("aieval.access.agents._login", login)
    monkeypatch.setattr("aieval.access.quota.codex_status", status)
    decision = asyncio.run(check_plan(None, "codex", "selected"))
    assert decision["eligible"] and decision["usage_percent"] == [0, 74.99]


def test_unmanaged_client_never_uses_another_subscription(monkeypatch):
    async def login(*args):
        pytest.fail("unexpected subscription status call")

    monkeypatch.setattr("aieval.access.agents._login", login)
    with pytest.raises(Refused):
        asyncio.run(check_plan(None, "agy"))


def test_retain_numeric_quota_windows_without_raw_login_or_account(monkeypatch):
    async def login(*args):
        return True

    async def status(rt):
        return {
            "rateLimits": {
                "primary": {
                    "usedPercent": 0,
                    "windowDurationMins": 300,
                    "resetsAt": 999,
                    "unknown": "private-login",
                },
                "secondary": {"usedPercent": 3, "resetsAt": "private-login"},
                "credits": "private-login",
            }
        }, [{"model": "m"}]

    monkeypatch.setattr("aieval.access.agents._login", login)
    monkeypatch.setattr("aieval.access.quota.codex_status", status)
    result = asyncio.run(check_plan(None, "codex", "m"))
    assert result["windows"]["primary"] == dict(usedPercent=0, windowDurationMins=300, resetsAt=999)
    assert result["windows"]["secondary"] == dict(usedPercent=3)
    assert "private-login" not in str(result)
