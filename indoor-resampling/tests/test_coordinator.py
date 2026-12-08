"""Tests for the shard-by-shard ESS coordination API.

Covers the report protocol (missing / higher / duplicate / stale / conflicting
revisions), exact ESS recovery from per-shard offsets, +/-1000 shift
invariance, consistency under concurrent submits, persistence across restart,
and the demo where the heaviest shard is lowered and the recommendation flips.
"""

from __future__ import annotations

import math
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.coordinator import Coordinator, ess
from app.main import create_app


def new_client(tmp_path=None):
    coordinator = Coordinator(db_path=str(tmp_path / "frames.json") if tmp_path else None)
    return TestClient(create_app(coordinator)), coordinator


@pytest.fixture
def client():
    return TestClient(create_app(Coordinator()))


def register(client, frame_id, shards):
    return client.put(f"/api/frames/{frame_id}/shards", json={"shards": shards})


def submit(client, frame_id, shard, revision, ids, weights, offset):
    return client.put(
        f"/api/frames/{frame_id}/shards/{shard}",
        json={
            "revision": revision,
            "particle_ids": ids,
            "log_weights": weights,
            "offset": offset,
        },
    )


def query(client, frame_id, **params):
    return client.get(f"/api/frames/{frame_id}/ess", params=params)


def central_ess(log_weights):
    """Independent float64 central ESS over the *restored* log weights."""
    values = [float(v) for v in log_weights]
    m = max(values)
    e = [math.exp(v - m) for v in values]
    total = sum(e)
    squares = sum(x * x for x in e)
    return total * total / squares


# --------------------------------------------------------------------------- #
# Registration / missing shards
# --------------------------------------------------------------------------- #
class TestRegistrationAndMissing:
    def test_missing_shards_listed_only(self, client):
        assert register(client, 1, ["s1", "s2", "s3"]).status_code == 200
        body = query(client, 1).json()
        assert body["complete"] is False
        assert body["missing_shards"] == ["s1", "s2", "s3"]
        assert "ess" not in body
        assert "revisions" not in body

    def test_missing_shrinks_as_shards_report(self, client):
        register(client, 1, ["s1", "s2", "s3"])
        submit(client, 1, "s1", 0, ["a"], ["0"], "0")
        body = query(client, 1).json()
        assert body["complete"] is False
        assert body["missing_shards"] == ["s2", "s3"]

    def test_unknown_frame_404(self, client):
        assert query(client, 99).status_code == 404

    def test_unknown_shard_submit_404(self, client):
        register(client, 1, ["s1"])
        assert submit(client, 1, "nope", 0, ["a"], ["0"], "0").status_code == 404

    def test_reregistration_is_idempotent_and_keeps_data(self, client):
        register(client, 1, ["s1", "s2"])
        submit(client, 1, "s1", 3, ["a", "b"], ["0", "0"], "0")
        assert register(client, 1, ["s1", "s2"]).status_code == 200
        assert query(client, 1).json()["missing_shards"] == ["s2"]
        assert register(client, 1, ["s1", "s3"]).status_code == 422

    def test_duplicate_shard_ids_rejected(self, client):
        assert register(client, 1, ["s1", "s1"]).status_code == 422

    def test_subset_query_still_uses_all_reported_shards(self, client):
        register(client, 1, ["s1", "s2"])
        submit(client, 1, "s1", 0, ["a", "b"], ["0", "0"], "0")
        submit(client, 1, "s2", 0, ["c", "d"], ["0", "0"], "0")
        full = query(client, 1).json()
        subset = query(client, 1, shards=["s1"]).json()
        assert subset["complete"] is True
        assert subset["reported_revisions"] == {"s1": 0}
        assert subset["ess_exact"] == full["ess_exact"]
        assert subset["particle_count"] == 4

    def test_subset_query_lists_missing_for_requested_shard(self, client):
        register(client, 1, ["s1", "s2"])
        submit(client, 1, "s1", 0, ["a"], ["0"], "0")
        body = query(client, 1, shards=["s2"]).json()
        assert body["complete"] is False
        assert body["missing_shards"] == ["s2"]


# --------------------------------------------------------------------------- #
# Revision protocol
# --------------------------------------------------------------------------- #
class TestRevisionProtocol:
    def setup_frame(self, client):
        register(client, 1, ["s1", "s2"])
        submit(client, 1, "s1", 0, ["a", "b"], ["0", "0"], "0")
        submit(client, 1, "s2", 0, ["c", "d"], ["0", "0"], "0")

    def test_higher_revision_replaces_whole_shard_and_receipt_reflects_it(self):
        client, _ = new_client()
        self.setup_frame(client)
        before = query(client, 1).json()
        assert float(before["ess"]) == pytest.approx(4.0, rel=1e-12)
        assert before["resample_suggested"] is False

        # Revision 1 lowers both shards: [1, ~0, ~0, ~0] -> ESS -> 1.
        resp = submit(client, 1, "s2", 1, ["c", "d"], ["-1000", "-1000"], "0")
        body = resp.json()
        assert resp.status_code == 200
        assert body["revision"] == 1
        assert body["accepted"] is True and body["duplicate"] is False
        submit(client, 1, "s1", 1, ["a", "b"], ["0", "-1000"], "0")
        after = query(client, 1).json()
        assert after["revisions"] == {"s1": 1, "s2": 1}
        assert float(after["ess"]) == pytest.approx(1.0, rel=1e-12)
        assert after["resample_suggested"] is True
        assert after["shards"]["s2"]["revision"] == 1
        assert after["shards"]["s2"]["log_weights"] == ["-1000", "-1000"]

    def test_same_revision_resend_is_acknowledged_and_counted_once(self):
        client, _ = new_client()
        self.setup_frame(client)
        first = submit(client, 1, "s1", 0, ["a", "b"], ["0", "0"], "0").json()
        again = submit(client, 1, "s1", 0, ["a", "b"], ["0", "0"], "0").json()
        assert again["accepted"] is True
        assert again["duplicate"] is True
        assert again["content_digest"] == first["content_digest"]
        # payload counted once: still 4 particles, not 6
        assert query(client, 1).json()["particle_count"] == 4

    def test_same_revision_equivalent_decimal_text_is_duplicate(self):
        client, _ = new_client()
        register(client, 1, ["s1"])
        submit(client, 1, "s1", 0, ["a"], ["1.0"], "0.500")
        body = submit(client, 1, "s1", 0, ["a"], ["1"], "0.5").json()
        assert body["duplicate"] is True

    def test_same_revision_different_content_rejected(self):
        client, _ = new_client()
        register(client, 1, ["s1"])
        submit(client, 1, "s1", 2, ["a"], ["0"], "0")
        assert submit(client, 1, "s1", 2, ["a"], ["1"], "0").status_code == 409
        assert submit(client, 1, "s1", 2, ["b"], ["0"], "0").status_code == 409

    def test_lower_revision_rejected(self):
        client, _ = new_client()
        register(client, 1, ["s1"])
        submit(client, 1, "s1", 5, ["a"], ["0"], "0")
        assert submit(client, 1, "s1", 4, ["a"], ["0"], "0").status_code == 409
        # current revision resend still works
        assert submit(client, 1, "s1", 5, ["a"], ["0"], "0").json()["duplicate"]

    def test_revision_must_be_non_negative_and_not_bool(self):
        client, _ = new_client()
        register(client, 1, ["s1"])
        assert submit(client, 1, "s1", -1, ["a"], ["0"], "0").status_code == 422
        assert submit(client, 1, "s1", True, ["a"], ["0"], "0").status_code == 422


# --------------------------------------------------------------------------- #
# ESS accuracy vs the central computation
# --------------------------------------------------------------------------- #
def test_ess_matches_central_computation():
    rng = random.Random(7)
    for _ in range(20):
        m = rng.randint(2, 30)
        shard_count = rng.randint(1, 5)
        logw = [rng.uniform(-30, 10) for _ in range(m)]
        offset = rng.uniform(-5, 5)
        base = [v - offset for v in logw]  # what shards would send

        coord = Coordinator()
        frame = rng.randint(0, 10_000)
        ids = [f"s{i}" for i in range(shard_count)]
        coord.register_frame(frame, ids)
        cuts = sorted(rng.sample(range(1, m), min(shard_count - 1, m - 1)))
        pieces = []
        start = 0
        for cut in cuts + [m]:
            pieces.append((start, cut))
            start = cut
        while len(pieces) < shard_count:
            pieces.append((m, m))

        for sid, (a, b) in zip(ids, pieces):
            coord.submit(
                frame, sid, 0,
                [f"p{k}" for k in range(a, b)],
                [repr(base[k]) for k in range(a, b)],
                repr(offset),
            )

        result = coord.query(frame)
        assert result.complete
        reference = central_ess(logw)
        assert result.ess is not None
        relative = abs(float(result.ess) - reference) / reference
        assert relative <= 1e-9

        # Particle count is the restored total, not a per-shard sum.
        assert result.particle_count == m
        assert result.resample_threshold == Decimal(m) / 2
        assert result.resample_suggested == (float(result.ess) < m / 2)


def test_ess_via_api_exposes_exact_and_float():
    client, _ = new_client()
    register(client, 1, ["s1", "s2"])
    submit(client, 1, "s1", 0, ["a", "b"], ["0", "0"], "-1000")
    submit(client, 1, "s2", 0, ["c", "d"], ["0", "-1"], "-1000")
    body = query(client, 1).json()
    restored = ["-1000", "-1000", "-1000", "-1001"]
    assert float(body["ess"]) == pytest.approx(central_ess(restored), rel=1e-12)
    assert body["ess_relative_error_bound"] == 0.0
    assert body["ess_exact"] == str(ess([Decimal(v) for v in restored]))


def test_extreme_tiny_weight_survives():
    """e^-100000 underflows float64 but must not corrupt the ESS ratio."""
    coord = Coordinator()
    coord.register_frame(1, ["s1", "s2"])
    coord.submit(1, "s1", 0, ["a", "b"], ["0", "-100000"], "0")
    coord.submit(1, "s2", 0, ["c"], ["0"], "0")
    result = coord.query(1)
    # two particles at e^0 and one at e^-100000: ESS -> 2.
    assert result.ess == Decimal(2)
    assert result.particle_count == 3
    # A tiny but non-negligible weight is counted (e^-100 > 1e-50).
    coord.register_frame(2, ["s1"])
    coord.submit(2, "s1", 0, ["a", "b"], ["0", "-90"], "0")
    exact = ess([Decimal(0), Decimal(-90)])
    assert Decimal(1) < exact < Decimal(2)


# --------------------------------------------------------------------------- #
# Uniform shift invariance (+/-1000 on every shard)
# --------------------------------------------------------------------------- #
def _shift_case(client, frame, delta):
    # Two shards, uneven weights; offset and every log weight shifted together.
    register(client, frame, ["s1", "s2"])
    shift = Decimal(delta)
    submit(
        client, frame, "s1", 0, ["a", "b", "c"],
        [str(Decimal(v) + shift) for v in ("0", "-1", "-2")],
        str(Decimal("100") + shift),
    )
    submit(
        client, frame, "s2", 0, ["d", "e"],
        [str(Decimal(v) + shift) for v in ("1", "-3")],
        str(Decimal("100") + shift),
    )
    return query(client, frame).json()


@pytest.mark.parametrize("delta", ["1000", "-1000"])
def test_uniform_shift_keeps_recommendation_and_ess(delta):
    client, _ = new_client()
    baseline = _shift_case(client, 1, "0")
    shifted = _shift_case(client, 2, delta)
    assert shifted["revisions"] == baseline["revisions"]
    assert shifted["ess_exact"] == baseline["ess_exact"]
    assert shifted["resample_suggested"] == baseline["resample_suggested"]
    assert shifted["resample_suggested"] is True
    assert shifted["particle_count"] == 5

    # Same second data set with no shift -> identical central ESS.
    unshifted = _shift_case(client, 3, "0")
    assert unshifted["ess_exact"] == baseline["ess_exact"]


def test_shift_invariance_of_ess_helper():
    base = [Decimal(v) for v in ("0", "-1", "-2", "-7.25", "-40")]
    for delta in ("1000", "-1000", "123456.789"):
        shifted = [v + Decimal(delta) for v in base]
        assert ess(shifted) == ess(base)


# --------------------------------------------------------------------------- #
# Recommendation threshold
# --------------------------------------------------------------------------- #
class TestRecommendation:
    def test_uniform_weights_do_not_resample(self, client):
        register(client, 1, ["s1", "s2"])
        submit(client, 1, "s1", 0, ["a", "b"], ["0", "0"], "0")
        submit(client, 1, "s2", 0, ["c", "d"], ["0", "0"], "0")
        body = query(client, 1).json()
        assert float(body["ess"]) == pytest.approx(4.0, rel=1e-12)
        assert body["resample_suggested"] is False

    def test_lowering_heaviest_shard_flips_recommendation(self, client):
        """Demo: lowering the shard that holds the largest weight flips it.

        Start with the heaviest shard dominant -> ESS well below N/2.
        Then revise *that shard* downward so all shards are comparable ->
        ESS above N/2 and resampling is no longer suggested.
        """
        register(client, 1, ["heaviest", "rest"])
        # Initial: [~1, ~0.05, -2, -3] -> ESS ~ 1.1
        submit(client, 1, "heaviest", 0, ["h0", "h1"], ["0", "-3"], "0")
        submit(client, 1, "rest", 0, ["r0", "r1"], ["-2", "-3"], "0")
        body = query(client, 1).json()
        assert float(body["ess"]) < 2.0
        assert body["resample_suggested"] is True

        # Lower the heaviest shard (revision 1): weights [1, 0.61, 0.14, 0.05]
        # -> ESS ~ 2.93 > 4/2 -> no longer resample.
        lower = submit(client, 1, "heaviest", 1, ["h0", "h1"], ["-1", "-1.5"], "0")
        assert lower.status_code == 200
        body2 = query(client, 1).json()
        assert body2["revisions"] == {"heaviest": 1, "rest": 0}
        expected = central_ess([-1, -1.5, -2, -3])
        assert float(body2["ess"]) == pytest.approx(expected, rel=1e-12)
        assert float(body2["ess"]) > 2.0
        assert body2["resample_suggested"] is False

    def test_raising_heaviest_shard_flips_the_other_way(self, client):
        register(client, 1, ["s1"])
        submit(client, 1, "s1", 0, ["a", "b", "c", "d"], ["0", "0", "0", "0"], "0")
        assert query(client, 1).json()["resample_suggested"] is False
        submit(client, 1, "s1", 1, ["a", "b", "c", "d"], ["0", "-10", "-10", "-10"], "0")
        body = query(client, 1).json()
        assert body["resample_suggested"] is True
        assert float(body["ess"]) == pytest.approx(
            central_ess(["0", "-10", "-10", "-10"]), rel=1e-12
        )


# --------------------------------------------------------------------------- #
# Concurrency consistency
# --------------------------------------------------------------------------- #
def test_concurrent_query_consistency(tmp_path):
    """Under concurrent submits, a query's revisions and ESS must agree.

    The two shards always carry weights that make any *mixed* version
    distinguishable: revision r sets s1 to [-r]*4 and s2 to [-2r]*4, so the
    whole-frame ESS depends on both reported revisions.  Every response's
    revisions, payloads and ESS must describe the same data version.
    """
    db = tmp_path / "frames.json"
    coordinator = Coordinator(db_path=str(db))
    coordinator.register_frame(1, ["s1", "s2"])
    client = TestClient(create_app(coordinator))

    def submit_pair(r):
        # Revision r has a shard-specific footprint, so a query can be checked
        # against the exact payload of each reported revision.
        client.put(
            "/api/frames/1/shards/s1",
            json={
                "revision": r,
                "particle_ids": ["a0", "a1", "a2", "a3"],
                "log_weights": [str(-r)] * 4,
                "offset": "0",
            },
        )
        client.put(
            "/api/frames/1/shards/s2",
            json={
                "revision": r,
                "particle_ids": ["b0", "b1", "b2", "b3"],
                "log_weights": [str(-2 * r)] * 4,
                "offset": "0",
            },
        )
        return r

    submit_pair(0)
    client.get("/api/frames/1/ess")

    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(lambda: [submit_pair(r) for r in range(1, 12)])
        responses = []
        for _ in range(40):
            resp = client.get("/api/frames/1/ess")
            assert resp.status_code == 200
            responses.append(resp.json())
        writer.result()

    for body in responses:
        assert body["complete"] is True
        r1 = body["revisions"]["s1"]
        r2 = body["revisions"]["s2"]
        # revisions and the payloads returned with them are one snapshot
        assert body["shards"]["s1"]["revision"] == r1
        assert body["shards"]["s2"]["revision"] == r2
        assert body["shards"]["s1"]["log_weights"] == [str(-r1)] * 4
        assert body["shards"]["s2"]["log_weights"] == [str(-2 * r2)] * 4
        # the ESS is exactly the central ESS of that snapshot
        restored = [str(-r1)] * 4 + [str(-2 * r2)] * 4
        expected = ess([Decimal(v) for v in restored])
        assert Decimal(body["ess_exact"]) == expected
        assert float(body["ess"]) == pytest.approx(central_ess(restored), rel=1e-12)


def test_same_revision_race_is_rejected_not_merged():
    """Parallel same-revision submits with different content: one wins."""
    coordinator = Coordinator()
    coordinator.register_frame(1, ["s1"])
    won = []

    def attempt(weight):
        try:
            coordinator.submit(1, "s1", 4, ["a"], [weight], "0")
            won.append(weight)
        except Exception as exc:  # noqa: BLE001 - assert the error type
            assert type(exc).__name__ == "RevisionConflict"

    threads = [threading.Thread(target=attempt, args=(w,)) for w in ("0", "1")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(won) == 1


# --------------------------------------------------------------------------- #
# Persistence across restart
# --------------------------------------------------------------------------- #
def test_state_and_correction_survive_restart(tmp_path):
    db = tmp_path / "frames.json"

    first = TestClient(create_app(Coordinator(db_path=str(db))))
    register(first, 1, ["s1", "s2"])
    submit(first, 1, "s1", 0, ["a", "b"], ["0", "0"], "0")
    submit(first, 1, "s2", 0, ["c", "d"], ["0", "0"], "0")
    assert query(first, 1).json()["ess_exact"] == "4"

    # Correction to a higher revision.
    submit(first, 1, "s2", 2, ["c", "d"], ["0", "-1000"], "0")
    corrected = query(first, 1).json()
    assert corrected["revisions"] == {"s1": 0, "s2": 2}
    assert corrected["ess_exact"] == "3"

    # "Restart": a fresh Coordinator and app over the same database file.
    second = TestClient(create_app(Coordinator(db_path=str(db))))
    assert query(second, 1).json() == corrected

    # The next revision after restart works and is applied to the reloaded data.
    submit(second, 1, "s2", 3, ["c", "d"], ["0", "0"], "0")
    after = query(second, 1).json()
    assert after["revisions"] == {"s1": 0, "s2": 3}
    assert float(after["ess"]) == pytest.approx(4.0, rel=1e-12)


def test_restart_multiple_frames_and_offsets(tmp_path):
    db = tmp_path / "frames.json"
    first = TestClient(create_app(Coordinator(db_path=str(db))))
    for frame in (10, 20):
        register(first, frame, ["s1"])
        submit(first, frame, "s1", 0, ["a"], [str(frame)], str(frame))
    second = TestClient(create_app(Coordinator(db_path=str(db))))
    for frame in (10, 20):
        body = query(second, frame).json()
        assert body["shards"]["s1"]["log_weights"] == [str(frame)]
        assert body["shards"]["s1"]["offset"] == str(frame)
        assert body["particle_count"] == 1


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
class TestValidation:
    def test_nan_and_infinity_rejected(self, client):
        register(client, 1, ["s1"])
        for bad in ("NaN", "Infinity", "-inf"):
            assert submit(client, 1, "s1", 0, ["a"], [bad], "0").status_code == 422
            assert submit(client, 1, "s1", 0, ["a"], ["0"], bad).status_code == 422

    def test_boolean_weights_and_offset_rejected(self, client):
        register(client, 1, ["s1"])
        assert submit(client, 1, "s1", 0, ["a"], [True], "0").status_code == 422
        assert submit(client, 1, "s1", 0, ["a"], ["0"], False).status_code == 422

    def test_length_mismatch_rejected(self, client):
        register(client, 1, ["s1"])
        assert submit(client, 1, "s1", 0, ["a"], ["0", "0"], "0").status_code == 422

    def test_empty_particles_rejected(self, client):
        register(client, 1, ["s1"])
        assert submit(client, 1, "s1", 0, [], [], "0").status_code == 422

    def test_duplicate_particle_ids_rejected(self, client):
        register(client, 1, ["s1"])
        assert submit(client, 1, "s1", 0, ["a", "a"], ["0", "0"], "0").status_code == 422

    def test_unknown_field_rejected(self, client):
        register(client, 1, ["s1"])
        resp = client.put(
            "/api/frames/1/shards/s1",
            json={
                "revision": 0,
                "particle_ids": ["a"],
                "log_weights": ["0"],
                "offset": "0",
                "extra": 1,
            },
        )
        assert resp.status_code == 422

    def test_demo_payload_accepted_via_api(self, client):
        register(client, 1, ["s1", "s2"])
        resp = submit(client, 1, "s1", 0, ["a"], [10], 10)
        assert resp.status_code == 200
        submit(client, 1, "s2", 0, ["b"], ["0"], "0")
        assert query(client, 1).json()["shards"]["s1"]["log_weights"] == ["10"]


def test_central_helpers_are_importable():
    assert callable(ess)
    assert Path(__file__).name == "test_coordinator.py"
