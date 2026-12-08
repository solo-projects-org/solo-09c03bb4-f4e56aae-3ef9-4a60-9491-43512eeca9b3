"""Independent reference implementation and property tests.

The reference recomputes everything with plain float64 math and a completely
different algorithm (exhaustive partition of the u-domain at every switching
boundary). Agreement between the two implementations to ~1e-12 validates the
Decimal implementation well inside the required 1e-9 tolerance.
"""

from __future__ import annotations

import bisect
import math
import random

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.resampling import analyze

client = TestClient(app)


# --------------------------------------------------------------------------- #
# Independent float reference
# --------------------------------------------------------------------------- #
def reference_analyze(ids, corridors, log_weights, target, n, prefix):
    m = len(ids)
    ml = max(log_weights)
    exps = [math.exp(v - ml) for v in log_weights]
    total = sum(exps)
    w = [v / total for v in exps]
    cum = []
    s = 0.0
    for v in w:
        s += v
        cum.append(s)
    cum[-1] = 1.0

    def particle_of_x(x):
        return bisect.bisect_right(cum, x)  # left-closed intervals -> right

    # All switching points of u in [0, 1): u = N*s_i - j.
    cuts = {0.0, 1.0, 1.0 / n}
    for si in cum[:-1]:
        for j in range(n):
            u = n * si - j
            if 0.0 < u < 1.0:
                cuts.add(u)
    cuts = sorted(cuts)

    def selections(u):
        return [particle_of_x((u + j) / n) for j in range(n)]

    def miss_measure(lo, hi):
        """Length of u in [lo, hi) for which no draw hits target corridor."""
        miss = 0.0
        for a, b in zip(cuts, cuts[1:]):
            seg_lo, seg_hi = max(a, lo), min(b, hi)
            if seg_hi <= seg_lo:
                continue
            mid = (seg_lo + seg_hi) / 2.0
            sel = selections(mid)
            if not any(corridors[i] == target for i in sel):
                miss += seg_hi - seg_lo
        return miss

    full_lo, full_hi = 0.0, 1.0 / n
    p_before = miss_measure(full_lo, full_hi) / (full_hi - full_lo)

    # Prefix replay via independent per-draw interval intersection.
    lo, hi = 0.0, 1.0 / n
    first_conflict = None
    id_index = {pid: i for i, pid in enumerate(ids)}
    for j, pid in enumerate(prefix):
        if pid not in id_index:
            first_conflict = j
            break
        wanted = id_index[pid]
        a = (cum[wanted - 1] if wanted > 0 else 0.0)
        b = cum[wanted]
        c_lo = max(lo, n * a - j)
        c_hi = min(hi, n * b - j)
        c_lo = max(c_lo, 0.0)
        c_hi = min(c_hi, 1.0)
        if c_lo >= c_hi:
            first_conflict = j
            break
        lo, hi = c_lo, c_hi

    target_weight = sum(wi for wi, c in zip(w, corridors) if c == target)

    if first_conflict is not None:
        return {
            "replayable": False,
            "first_conflict_draw": first_conflict,
            "target_weight": target_weight,
        }

    p_given = miss_measure(lo, hi) / (hi - lo)
    return {
        "replayable": True,
        "lo": lo,
        "hi": hi,
        "p_before": min(1.0, max(0.0, p_before)),
        "p_given": min(1.0, max(0.0, p_given)),
        "target_weight": target_weight,
    }


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def equal_weight_case(m=8, n=2):
    ids = [f"p{i}" for i in range(m)]
    corridors = [i % 2 for i in range(m)]  # interleaved corridors 0/1
    logw = [0.0] * m
    return ids, corridors, logw, n


def random_case(seed, n=None):
    rng = random.Random(seed)
    m = rng.randint(2, 12)
    ids = [f"r{seed}_{i}" for i in range(m)]
    corridors = [rng.randint(0, 3) for _ in range(m)]
    logw = [rng.uniform(-20, 5) for _ in range(m)]
    if rng.random() < 0.5:
        # small but comfortably above the float64 resolution at which particle
        # constraint intervals collapse (~1e-18); truly extreme e^-100000
        # weights are covered by dedicated Decimal-only tests below.
        logw[rng.randrange(m)] = rng.uniform(-40, -25)
    n = n or rng.randint(1, 9)
    return ids, corridors, logw, n


def call_api(ids, corridors, logw, target, n, prefix):
    resp = client.post(
        "/api/resampling/check",
        json={
            "particle_ids": ids,
            "corridors": corridors,
            "log_weights": [str(x) for x in logw],
            "target_corridor": target,
            "n": n,
            "observed_parent_prefix": prefix,
        },
    )
    return resp


# --------------------------------------------------------------------------- #
# Equal-weight interleaved corridor (the headline demo scenario)
# --------------------------------------------------------------------------- #
class TestEqualWeightInterleaved:
    """M=8 equal-weight particles, corridors alternating 0/1/0/1/..., N=2.

    With cum_i = (i+1)/8 and u in [0, 1/N) = [0, 0.5):

      draw 0 probes u/2      in [0,    0.25) -> p0 when u < 0.25, else p1
      draw 1 probes (u+1)/2  in [0.5,  0.75) -> p4 when u < 0.25, else p5

    Target corridor 1 holds particles {p1,p3,p5,p7} (half the mass) but can
    be missed entirely: the hit union over u is exactly [0.25, 0.5), hence a
    pre-prefix miss probability of 0.5.
    """

    def test_no_prefix_exact_values(self):
        ids, corridors, logw, n = equal_weight_case()
        r = analyze(ids, corridors, logw, 1, n, [])
        assert r.replayable
        assert r.feasible_lo == 0
        assert abs(float(r.feasible_hi) - 0.5) < 1e-12
        assert abs(float(r.miss_probability_before_prefix) - 0.5) < 1e-12
        # corridor 1 owns half the mass
        assert abs(float(r.target_corridor_weight) - 0.5) < 1e-12

    def test_prefix_p0_conditional_miss_is_one(self):
        ids, corridors, logw, n = equal_weight_case()
        r = analyze(ids, corridors, logw, 1, n, ["p0"])
        assert r.replayable
        assert r.feasible_lo == 0
        assert abs(float(r.feasible_hi) - 0.25) < 1e-12
        assert float(r.miss_probability_given_prefix) == pytest.approx(1.0)
        # before-prefix probability must stay 0.5 regardless of the prefix
        assert float(r.miss_probability_before_prefix) == pytest.approx(0.5)

    def test_prefix_p1_conditional_miss_is_zero(self):
        ids, corridors, logw, n = equal_weight_case()
        r = analyze(ids, corridors, logw, 1, n, ["p1"])
        assert r.replayable
        assert abs(float(r.feasible_lo) - 0.25) < 1e-12
        assert abs(float(r.feasible_hi) - 0.5) < 1e-12
        assert float(r.miss_probability_given_prefix) == pytest.approx(0.0)

    def test_two_draw_prefix_intersection(self):
        ids, corridors, logw, n = equal_weight_case()
        # p0 at draw 0 and p4 at draw 1 both pin u into [0, 0.25)
        r = analyze(ids, corridors, logw, 1, n, ["p0", "p4"])
        assert r.replayable
        assert r.feasible_lo == 0
        assert abs(float(r.feasible_hi) - 0.25) < 1e-12
        assert float(r.miss_probability_given_prefix) == pytest.approx(1.0)

    def test_first_conflict_draw_only(self):
        ids, corridors, logw, n = equal_weight_case()
        # draw 0 = p0 needs u < 0.25; draw 1 = p5 needs u >= 0.25 -> conflict
        r = analyze(ids, corridors, logw, 1, n, ["p0", "p5"])
        assert not r.replayable
        assert r.first_conflict_draw == 1
        assert r.feasible_lo is None and r.feasible_hi is None
        assert r.miss_probability_before_prefix is None

    def test_unknown_id_conflict_at_zero(self):
        ids, corridors, logw, n = equal_weight_case()
        r = analyze(ids, corridors, logw, 1, n, ["ghost"])
        assert not r.replayable
        assert r.first_conflict_draw == 0

    def test_api_shapes(self):
        ids, corridors, logw, n = equal_weight_case()
        resp = call_api(ids, corridors, logw, 1, n, ["p0"])
        assert resp.status_code == 200
        body = resp.json()
        assert body["replayable"] is True
        assert body["feasible_u_interval"]["notation"] == "[lower, upper)"
        assert "lower_inclusive_exact" in body["feasible_u_interval"]

        resp2 = call_api(ids, corridors, logw, 1, n, ["p0", "p5"])
        body2 = resp2.json()
        assert body2["replayable"] is False
        assert body2["first_conflict_draw"] == 1
        assert body2["feasible_u_interval"] is None
        assert body2["miss_probability_given_prefix"] is None


# --------------------------------------------------------------------------- #
# Randomized cross-check against the independent reference
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(40))
def test_matches_reference_random(seed):
    ids, corridors, logw, n = random_case(seed)
    rng = random.Random(seed + 999)
    k = rng.randint(0, n)
    prefix = [rng.choice(ids) for _ in range(k)]
    target = rng.randint(0, 4)  # include corridor 4 which never exists

    ref = reference_analyze(ids, corridors, logw, target, n, prefix)
    got = analyze(ids, corridors, [str(x) for x in logw], target, n, prefix)

    assert got.replayable == ref["replayable"]
    assert abs(float(got.target_corridor_weight) - ref["target_weight"]) < 1e-9
    if not ref["replayable"]:
        assert got.first_conflict_draw == ref["first_conflict_draw"]
        return

    assert abs(float(got.feasible_lo) - ref["lo"]) < 1e-9
    assert abs(float(got.feasible_hi) - ref["hi"]) < 1e-9
    assert abs(float(got.miss_probability_before_prefix) - ref["p_before"]) < 1e-9
    assert abs(float(got.miss_probability_given_prefix) - ref["p_given"]) < 1e-9


def test_absent_corridor_means_certain_miss():
    ids, corridors, logw, n = random_case(7)
    r = analyze(ids, corridors, [str(x) for x in logw], 404, n, [])
    assert r.replayable
    assert float(r.miss_probability_before_prefix) == pytest.approx(1.0)
    assert float(r.target_corridor_weight) == 0.0


def test_n_equals_one():
    ids, corridors, logw, _ = random_case(3, n=1)
    r = analyze(ids, corridors, [str(x) for x in logw], corridors[0], 1, [])
    assert r.replayable
    assert float(r.feasible_hi) == pytest.approx(1.0)
    # with one draw, miss probability = 1 - corridor mass
    assert float(r.miss_probability_before_prefix) == pytest.approx(
        1.0 - float(r.target_corridor_weight), abs=1e-12
    )


def test_full_length_prefix():
    ids, corridors, logw, n = equal_weight_case()
    # choose u = 0.1 -> draw 0 picks p0 (0.05 < 0.125), draw 1 picks p4
    u = 0.1
    cum = [(i + 1) / 8 for i in range(8)]
    import bisect as _b
    prefix = [ids[_b.bisect_right(cum, (u + j) / n)] for j in range(n)]
    assert prefix == ["p0", "p4"]
    r = analyze(ids, corridors, logw, 1, n, prefix)
    assert r.replayable
    assert float(r.feasible_lo) <= u < float(r.feasible_hi)
    # two draws jointly narrow u to a proper subset of the [0, 1/N) domain
    assert float(r.feasible_hi) - float(r.feasible_lo) < 1.0 / n
    # a different full-length prefix yields a disjoint feasible interval
    r2 = analyze(ids, corridors, logw, 1, n, ["p1", "p5"])
    assert float(r2.feasible_lo) >= float(r.feasible_hi)


# --------------------------------------------------------------------------- #
# Shift invariance: adding/subtracting 1000 (or any constant) to ALL log
# weights must leave every judgment, endpoint and probability unchanged.
# Shifts are applied to the decimal text so the shifted inputs are exactly the
# same finite decimals plus a constant -- no float arithmetic noise involved.
# --------------------------------------------------------------------------- #
def _decimal_shift(text: str, shift: str) -> str:
    from decimal import Decimal

    return str(Decimal(text) + Decimal(shift))


@pytest.mark.parametrize("shift", ["1000", "-1000", "3.7", "-0.123456789"])
@pytest.mark.parametrize("seed", range(8))
def test_shift_invariance(shift, seed):
    ids, corridors, logw, n = random_case(seed * 3 + 1)
    logw_text = [repr(x) for x in logw]
    rng = random.Random(seed + 5)
    prefix = [rng.choice(ids) for _ in range(rng.randint(0, n))]
    target = rng.randint(0, 3)

    base = analyze(ids, corridors, logw_text, target, n, prefix)
    shifted = analyze(
        ids,
        corridors,
        [_decimal_shift(x, shift) for x in logw_text],
        target,
        n,
        prefix,
    )
    assert shifted.replayable == base.replayable
    assert shifted.first_conflict_draw == base.first_conflict_draw
    if base.replayable:
        # exact decimal strings must be identical, not merely close
        assert shifted.feasible_lo_str == base.feasible_lo_str
        assert shifted.feasible_hi_str == base.feasible_hi_str
        assert (
            shifted.miss_probability_before_prefix
            == base.miss_probability_before_prefix
        )
        assert (
            shifted.miss_probability_given_prefix
            == base.miss_probability_given_prefix
        )
        assert shifted.target_corridor_weight == base.target_corridor_weight


def test_shift_by_plus_and_minus_1000_on_demo_case():
    """The headline acceptance check: +/-1000 shifts give identical verdicts."""
    ids = [f"p{i}" for i in range(8)]
    corridors = [i % 2 for i in range(8)]
    base_text = ["0"] * 8
    for shift in ("1000", "-1000"):
        for prefix in ([], ["p0"], ["p1"], ["p0", "p5"]):
            base = analyze(ids, corridors, base_text, 1, 2, prefix)
            moved = analyze(
                ids,
                corridors,
                [_decimal_shift(x, shift) for x in base_text],
                1,
                2,
                prefix,
            )
            assert moved.replayable == base.replayable
            assert moved.first_conflict_draw == base.first_conflict_draw
            if base.replayable:
                assert moved.feasible_lo_str == base.feasible_lo_str
                assert moved.feasible_hi_str == base.feasible_hi_str
                assert (
                    moved.miss_probability_before_prefix
                    == base.miss_probability_before_prefix
                )
                assert (
                    moved.miss_probability_given_prefix
                    == base.miss_probability_given_prefix
                )


def test_extreme_tiny_weight_survives_in_decimal():
    """e^-100000 underflows float64 but must survive in the Decimal engine."""
    ids = ["a", "b", "c"]
    corridors = [0, 1, 0]
    logw = ["0", "-100000", "0"]

    r = analyze(ids, corridors, logw, 1, 5, [])
    # strictly positive but so small that it cannot be represented by float64
    from decimal import Decimal as _D

    assert _D(0) < r.target_corridor_weight < _D("1e-100")
    assert float(r.target_corridor_weight) == 0.0  # float64 cannot show it

    # With N=5 the probe points are j/5 .. (j+1)/5; particle b's interval
    # [~0.5-eps, ~0.5+eps] never contains a k/5 boundary, and every probe is
    # deterministic: b is never selected, so the corridor-1 miss is certain.
    assert r.replayable
    assert float(r.miss_probability_before_prefix) == pytest.approx(1.0)
    assert float(r.miss_probability_given_prefix) == pytest.approx(1.0)

    # Shifting ALL log weights by +/-1000 keeps the exact same judgments and
    # endpoints (the shift cancels algebraically).
    r_plus = analyze(ids, corridors, ["1000", "-99000", "1000"], 1, 5, [])
    r_minus = analyze(ids, corridors, ["-1000", "-101000", "-1000"], 1, 5, [])
    for other in (r_plus, r_minus):
        assert other.replayable == r.replayable
        assert other.feasible_lo_str == r.feasible_lo_str
        assert other.feasible_hi_str == r.feasible_hi_str
        assert (
            other.miss_probability_before_prefix
            == r.miss_probability_before_prefix
        )
        assert other.miss_probability_given_prefix == r.miss_probability_given_prefix
        # the tiny weight itself is shifted-invariant to the last digit
        assert other.target_corridor_weight == r.target_corridor_weight


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
class TestValidation:
    def _base(self, **over):
        payload = {
            "particle_ids": ["a", "b"],
            "corridors": [0, 1],
            "log_weights": ["0", "0"],
            "target_corridor": 1,
            "n": 2,
            "observed_parent_prefix": [],
        }
        payload.update(over)
        return client.post("/api/resampling/check", json=payload)

    def test_nan_rejected(self):
        assert self._base(log_weights=["NaN", "0"]).status_code == 422

    def test_infinity_rejected(self):
        assert self._base(log_weights=["Infinity", "0"]).status_code == 422
        assert self._base(log_weights=["-inf", "0"]).status_code == 422

    def test_duplicate_ids(self):
        assert self._base(particle_ids=["a", "a"]).status_code == 422

    def test_length_mismatch(self):
        assert self._base(corridors=[0]).status_code == 422

    def test_prefix_too_long(self):
        assert self._base(
            observed_parent_prefix=["a", "b", "c"], n=2
        ).status_code == 422

    def test_n_must_be_positive(self):
        assert self._base(n=0).status_code == 422

    def test_unknown_prefix_id_is_conflict_not_422(self):
        resp = self._base(observed_parent_prefix=["nope"])
        assert resp.status_code == 200
        body = resp.json()
        assert body["replayable"] is False
        assert body["first_conflict_draw"] == 0

    def test_unknown_field_rejected(self):
        resp = client.post(
            "/api/resampling/check",
            json={
                "particle_ids": ["a", "b"],
                "corridors": [0, 1],
                "log_weights": ["0", "0"],
                "target_corridor": 1,
                "n": 2,
                "observed_parent_prefix": [],
                "extra": 1,
            },
        )
        assert resp.status_code == 422

    def test_bool_rejected_everywhere(self):
        assert self._base(n=True).status_code == 422
        assert self._base(target_corridor=True).status_code == 422
        assert self._base(corridors=[True, 1]).status_code == 422
        assert self._base(log_weights=[True, "0"]).status_code == 422

    def test_half_open_partition_has_no_gap_or_overlap(self):
        # draw 0: p0 owns [0, 0.25), p1 owns [0.25, 0.5) -- the boundary point
        # belongs to p1, exactly the left-closed/right-open convention.
        r0 = self._base(
            particle_ids=[f"p{i}" for i in range(8)],
            corridors=[i % 2 for i in range(8)],
            log_weights=["0"] * 8,
            n=2,
            observed_parent_prefix=["p0"],
        ).json()
        r1 = self._base(
            particle_ids=[f"p{i}" for i in range(8)],
            corridors=[i % 2 for i in range(8)],
            log_weights=["0"] * 8,
            n=2,
            observed_parent_prefix=["p1"],
        ).json()
        hi0 = r0["feasible_u_interval"]["upper_exclusive_exact"]
        lo1 = r1["feasible_u_interval"]["lower_inclusive_exact"]
        assert hi0 == lo1  # shared boundary, assigned to the right interval

    def test_huge_finite_decimal_accepted(self):
        # 1e999 overflows float64 but is a perfectly finite Decimal.
        resp = self._base(log_weights=["1e999", "0"])
        assert resp.status_code == 200
        assert resp.json()["replayable"] is True

    def test_health(self):
        assert client.get("/health").json() == {"status": "ok"}
