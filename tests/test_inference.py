"""Scientific checks with enumerated small samples and dated planning examples."""

import math

import pytest

from aieval import inference


@pytest.mark.parametrize(
    "wins,losses,expected",
    [(0, 0, 1.0), (4, 4, 1.0), (6, 0, 0.03125), (1, 7, 18 / 256), (7, 1, 18 / 256)],
)
def test_exact_paired_tail(wins, losses, expected):
    assert inference.mcnemar(wins, losses) == pytest.approx(expected)


@pytest.mark.parametrize("pairs,expected", [(5, 0.0), (308, 0.457), (628, 0.780)])
def test_power_sums_over_possible_discordance_counts(pairs, expected):
    assert inference.power(pairs, 0.2, 0.05) == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize(
    "n,d,e",
    [
        (True, 0.1, 0.1),
        (0, 0.1, 0.1),
        (10, 0.1, 0.2),
        (10, math.nan, 0.2),
        (10, 1.2, 0.1),
        (10, 0.1, -1),
    ],
)
def test_invalid_design(n, d, e):
    with pytest.raises(ValueError):
        inference.power(n, d, e)


def test_extreme_design_and_type_one_error_control():
    assert inference.power(10, 1, 1) == pytest.approx(1)
    assert inference.power(10, 0, 0) == 0
    assert 0 < inference.power(80, 0.5, 0) <= 0.05


def test_holm_adjustment_restores_input_order_and_is_monotone():
    assert inference.holm([0.04, 0.01, 0.03, 0.5]) == pytest.approx([0.09, 0.04, 0.09, 0.5])
    assert inference.holm([0.9, 0.8]) == [1, 1]


def test_zero_events_does_not_imply_zero_risk():
    assert inference.zero_event_upper(20) == pytest.approx(1 - 0.05 ** (1 / 20))
    assert 0 < inference.zero_event_upper(10000) < 0.001
