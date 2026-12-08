"""Monte Carlo cross-validation of the analytic miss probabilities.

Draws u uniformly from [0, 1/N), performs the full systematic round, and
estimates both the unconditional miss rate and the miss rate conditioned on
the observed prefix. Analytic values must land inside Monte Carlo confidence
bounds (generous 5-sigma to keep the suite deterministic).
"""

from __future__ import annotations

import random

from app.resampling import analyze


def _simulate(ids, corridors, logw_text, target, n, prefix, trials=200_000):
    import bisect
    import math

    logw = [float(x) for x in logw_text]
    ml = max(logw)
    ex = [math.exp(v - ml) for v in logw]
    tot = sum(ex)
    w = [v / tot for v in ex]
    cum = []
    s = 0.0
    for v in w:
        s += v
        cum.append(s)
    cum[-1] = 1.0
    id_index = {pid: i for i, pid in enumerate(ids)}
    wanted_prefix = [id_index[p] for p in prefix]

    rng = random.Random(20261208)
    miss_total = 0
    prefix_matches = 0
    miss_given_prefix = 0
    for _ in range(trials):
        u = rng.uniform(0.0, 1.0 / n)
        picks = [bisect.bisect_right(cum, (u + j) / n) for j in range(n)]
        hit = any(corridors[i] == target for i in picks)
        if not hit:
            miss_total += 1
        if picks[: len(prefix)] == wanted_prefix:
            prefix_matches += 1
            if not hit:
                miss_given_prefix += 1

    p_before = miss_total / trials
    p_given = miss_given_prefix / prefix_matches if prefix_matches else None
    return p_before, p_given, prefix_matches


def test_monte_carlo_matches_analysis():
    ids = [f"p{i}" for i in range(8)]
    corridors = [i % 2 for i in range(8)]
    logw = ["0"] * 8
    n = 2
    target = 1
    prefix = ["p0"]

    r = analyze(ids, corridors, logw, target, n, prefix)
    p_before, p_given, matches = _simulate(
        ids, corridors, logw, target, n, prefix
    )

    analytic_before = float(r.miss_probability_before_prefix)
    analytic_given = float(r.miss_probability_given_prefix)

    # standard error of a Bernoulli proportion; include a floor tolerance for
    # the degenerate proportions 0/1 whose standard error is zero.
    tol = 2e-3
    se_before = (p_before * (1 - p_before) / 200_000) ** 0.5
    assert abs(analytic_before - p_before) < max(tol, 5 * se_before)
    se_given = (p_given * (1 - p_given) / matches) ** 0.5
    assert abs(analytic_given - p_given) < max(tol, 5 * se_given)
    assert matches > 10_000  # enough conditioning samples


def test_monte_carlo_weighted_case():
    rng = random.Random(42)
    m = 10
    ids = [f"q{i}" for i in range(m)]
    corridors = [rng.randint(0, 2) for _ in range(m)]
    logw = [repr(rng.uniform(-8, 2)) for _ in range(m)]
    n = 2
    target = 2  # interior miss probability ~0.625 with N=2
    prefix = []

    r = analyze(ids, corridors, logw, target, n, prefix)
    p_before, _, _ = _simulate(ids, corridors, logw, target, n, prefix)
    assert 0.05 < p_before < 0.95  # confirm the case is genuinely non-degenerate
    se = (p_before * (1 - p_before) / 200_000) ** 0.5
    assert abs(float(r.miss_probability_before_prefix) - p_before) < max(
        2e-3, 5 * se
    )
