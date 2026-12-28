"""Inference for predeclared independent, singly observed binary pairs only."""

import math

from .diagnostics import operation


def _probability(x):
    return type(x) in (float, int) and 0 <= x <= 1


def _binomial(n, p):
    """Normalized binomial mass via adjacent ratios from a mode, including endpoints."""
    weights = [0.0] * (n + 1)
    mode = min(n, int((n + 1) * p))
    weights[mode] = 1.0
    for j in range(mode, 0, -1):
        weights[j - 1] = weights[j] * (j / (n - j + 1)) * ((1 - p) / p)
    for j in range(mode, n):
        weights[j + 1] = weights[j] * ((n - j) / (j + 1)) * (p / (1 - p))
    total = math.fsum(weights)
    return [x / total for x in weights]


@operation("offline two-sided McNemar", summary=lambda value: dict(p=value))
def mcnemar(wins, losses):
    """Two-sided conditional binomial tail. Ties are excluded."""
    if any(type(i) is not int or i < 0 for i in (wins, losses)):
        raise ValueError("Expected two nonnegative counts")
    n = wins + losses
    return min(1.0, 2 * math.fsum(_binomial(n, 0.5)[: min(wins, losses) + 1]))


@operation("offline paired power", summary=lambda value: dict(power=value))
def power(pairs, discordance, effect):
    """Unconditional rejection probability of the exact two-sided 5% test."""
    if (
        type(pairs) is not int
        or not 1 <= pairs <= 5000
        or not all(map(_probability, (discordance, effect)))
        or effect > discordance
    ):
        raise ValueError("Use 1 to 5000 independent pairs and 0 <= effect <= discordance <= 1")
    if discordance == 0:
        return 0.0
    prob_win = 0.5 + 0.5 * effect / discordance
    terms = []
    for n, weight in enumerate(_binomial(pairs, discordance)):
        if not weight or n < 6:
            continue
        null = _binomial(n, 0.5)
        cutoff = 0
        tail = 0.0
        while tail + null[cutoff] <= 0.025:
            tail += null[cutoff]
            cutoff += 1
        if cutoff:
            actual = _binomial(n, prob_win)
            terms.append(weight * (math.fsum(actual[:cutoff]) + math.fsum(actual[-cutoff:])))
    return min(1.0, math.fsum(terms))


@operation("offline Holm adjustment", summary=lambda values: dict(tests=len(values)))
def holm(values):
    """Family-wise adjusted p values in the input order."""
    if not all(map(_probability, values)):
        raise ValueError("Invalid p value")
    n = len(values)
    adjusted = [0.0] * n
    last = 0.0
    for j, i in enumerate(sorted(range(n), key=values.__getitem__)):
        last = min(1.0, max(last, values[i] * (n - j)))
        adjusted[i] = last
    return adjusted


@operation("offline zero-event bound", summary=lambda value: dict(upper95=value))
def zero_event_upper(n):
    """Exact one-sided 95% upper probability given no events in n iid observations."""
    if type(n) is not int or n < 1:
        raise ValueError("Expected positive number of observations")
    return -math.expm1(math.log(0.05) / n)


@operation("offline paired inference", "discordance", "p")
def paired(delta):
    if delta["trials"] != [1, 1] or delta["suite"] == "bbh":
        raise ValueError("Independent binary pairs require a single trial and no BBH clustering")
    n = delta["tasks"]
    width = math.sqrt(2 * math.log(40) / n)
    d = delta["difference"]
    return dict(
        method="Exact two-sided McNemar test on declared independent pairs",
        p=mcnemar(delta["improved"], delta["regressed"]),
        discordance=(delta["improved"] + delta["regressed"]) / n,
        hoeffding_95=[max(-1.0, d - width), min(1.0, d + width)],
    )
