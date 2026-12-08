"""Piecewise (shard-by-shard) effective-sample-size coordination.

A frame's particles are distributed over shards (e.g. one per worker).  The
scheduler announces which shards must report for a frame, then every shard
submits a *revision* (its report generation), its particles' finite decimal
log weights and a single decimal offset that the shard subtracted from *all*
of those log weights before sending them.

Everything is accumulated in one Decimal engine: each shard's log weights are
restored with ``a_i = b_i + offset`` and the full set is normalised together,
so

* per-shard rounding cancels -- the requested ESS has relative error < 1e-9
  against the central computation over the restored log weights (in practice
  it is far more accurate than that);
* adding or subtracting a common constant to *every* shard's offset and log
  weights (e.g. all +1000 or all -1000) leaves ESS and the recommendation
  bit-for-bit unchanged;
* finite decimals that underflow float64 (``e^-100000``) are still counted.

Report protocol (per (frame, shard)):

* missing shards -> the query only lists ``missing_shards``;
* **higher** revision -> replaces the whole shard payload and the receipt is
  computed from the new data;
* **same** revision and canonically identical content -> a duplicate submit is
  acknowledged but counted once (payload unchanged);
* **same** revision with different content -> rejected (409, shard conflict);
* **lower** revision -> rejected (409, stale revision).

Query reads take a consistent snapshot of all shards, so the reported
revisions and ESS always describe the same data even while submits land
concurrently.  State lives in the process (``app.state.coordinator``).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from typing import Optional, Sequence

from .resampling import InvalidInput, parse_decimal

# The ESS only has to be accurate to 1e-9 relative, so 40 significant digits
# is ample.  Keeping the working precision below the module-wide 60 also makes
# the arithmetic independent of ambient Decimal context state (the tests and
# the default context may differ), so verdicts never depend on who called.
_WORK = 60

# exp(x) is only evaluated for x >= _EXP_FLOOR (e^-200 ~ 4e-87); anything
# smaller is treated as numerically zero at 60 digits.  This keeps Decimal
# exponent arithmetic finite even for absurd finite inputs like 1e99999.
_EXP_FLOOR = Decimal(-200)
# Any exp(x) <= 1e-55 is below the working precision of the largest term.
_NEGLIGIBLE = Decimal("1e-55")


class UnknownFrame(InvalidInput):
    """A submit/query referenced a frame that was never registered."""


class UnknownShard(InvalidInput):
    """A submit/query referenced a shard not registered for the frame."""


class StaleRevision(InvalidInput):
    """A submit carried a revision older than the shard's current revision."""


class RevisionConflict(InvalidInput):
    """A submit reused the current revision with different content."""


@dataclass(frozen=True)
class ShardPayload:
    """A shard's accepted submission (parsed and validated at submit time)."""

    revision: int
    shard_id: str
    particle_ids: tuple[str, ...]
    log_weights: tuple[str, ...]  # canonical decimal text (shifted base)
    offset: str  # canonical decimal text
    content_digest: str

    @property
    def canonical_log_weights(self) -> tuple[str, ...]:
        return tuple(str(Decimal(v)) for v in self.log_weights)

    @property
    def canonical_offset(self) -> str:
        return str(Decimal(self.offset))


@dataclass
class FrameState:
    expected_shards: tuple[str, ...]
    shards: dict[str, ShardPayload] = field(default_factory=dict)


@dataclass
class QueryResult:
    frame_id: int
    complete: bool = False
    missing_shards: list[str] = field(default_factory=list)
    # Revisions of *all* shards used in the ESS calculation.
    revisions: dict[str, int] = field(default_factory=dict)
    # Revisions of the shards this query declared it needed (subset filter).
    reported_revisions: dict[str, int] = field(default_factory=dict)
    particle_count: int = 0
    ess: Optional[Decimal] = None
    ess_relative_error_bound: Optional[Decimal] = None
    resample_suggested: Optional[bool] = None
    resample_threshold: Optional[Decimal] = None
    shards_used: list[str] = field(default_factory=list)
    # Diagnostics for the API layer.
    shard_log_weights: dict[str, tuple[str, ...]] = field(default_factory=dict)
    shard_offsets: dict[str, str] = field(default_factory=dict)


class Coordinator:
    """Thread-safe coordinator for piecewise ESS queries.

    State is kept in memory and, when ``db_path`` is given, mirrored to a
    JSON file with atomic replace on every mutation.  A new process (or a
    Docker container restart with a mounted volume) reloads the accepted
    payloads, so a query after restart sees exactly the corrected revision.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        self._frames: dict[int, FrameState] = {}
        self._db_path = db_path
        if db_path:
            self._load()

    # -- registration -------------------------------------------------------
    def register_frame(self, frame_id: int, shards: Sequence[str]) -> FrameState:
        """Announce the shards that must report for ``frame_id``.

        Idempotent: re-registering the identical shard list keeps submitted
        payloads.  A *different* list for an already-registered frame is
        refused -- silently dropping current data would hide a scheduler /
        worker disagreement.
        """
        shard_list = _validate_shard_ids(shards)
        with self._lock:
            existing = self._frames.get(frame_id)
            if existing is not None:
                if existing.expected_shards != shard_list:
                    raise InvalidInput(
                        f"frame {frame_id} is already registered with a "
                        "different shard list; use a new frame id"
                    )
                return existing
            state = FrameState(expected_shards=shard_list)
            self._frames[frame_id] = state
            self._persist_locked()
            return state

    def expected_shards(self, frame_id: int) -> tuple[str, ...]:
        with self._lock:
            state = self._frames.get(frame_id)
            if state is None:
                raise UnknownFrame(f"frame {frame_id} is not registered")
            return state.expected_shards

    def delete_frame(self, frame_id: int) -> bool:
        with self._lock:
            existed = self._frames.pop(frame_id, None) is not None
            if existed:
                self._persist_locked()
            return existed

    # -- submission ---------------------------------------------------------
    def submit(
        self,
        frame_id: int,
        shard_id: str,
        revision: int,
        particle_ids: Sequence[str],
        log_weights_raw: Sequence[object],
        offset_raw: object,
    ) -> tuple[ShardPayload, bool]:
        """Submit one shard for one frame.

        Returns ``(stored_payload, duplicate)``.  ``duplicate`` is True when
        this revision is already stored with identical content: the existing
        payload is returned unchanged (and still counted once), so a resend of
        the current revision gets a receipt rather than an error.
        """
        if isinstance(revision, bool) or not isinstance(revision, int):
            raise InvalidInput("revision: must be an integer")
        if revision < 0:
            raise InvalidInput("revision: must be non-negative")

        with self._lock:
            state = self._frames.get(frame_id)
            if state is None:
                raise UnknownFrame(f"frame {frame_id} is not registered")
            if shard_id not in state.expected_shards:
                raise UnknownShard(
                    f"shard {shard_id!r} is not registered for frame {frame_id}"
                )

            canonical = _canonical_submission(
                particle_ids, log_weights_raw, offset_raw
            )
            # Digest over numerically normalised values (1 == 1.0, 0.5 ==
            # 0.500) while the stored text keeps the client's exact spelling.
            digest_payload = {
                "particle_ids": canonical["particle_ids"],
                "log_weights": [
                    str(Decimal(v).normalize())
                    for v in canonical["log_weights"]
                ],
                "offset": str(Decimal(canonical["offset"]).normalize()),
            }
            digest = hashlib.sha256(
                json.dumps(
                    digest_payload, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()

            current = state.shards.get(shard_id)
            if current is not None:
                if revision < current.revision:
                    raise StaleRevision(
                        f"shard {shard_id!r} is at revision {current.revision}; "
                        f"revision {revision} is stale"
                    )
                if revision == current.revision:
                    if digest == current.content_digest:
                        return current, True
                    raise RevisionConflict(
                        f"shard {shard_id!r} already has revision {revision} "
                        "with different content"
                    )

            stored = ShardPayload(
                revision=revision,
                shard_id=shard_id,
                particle_ids=tuple(particle_ids),
                log_weights=tuple(canonical["log_weights"]),
                offset=canonical["offset"],
                content_digest=digest,
            )
            state.shards[shard_id] = stored
            self._persist_locked()
            return stored, False

    # -- query --------------------------------------------------------------
    def query(
        self, frame_id: int, shard_ids: Optional[Sequence[str]] = None
    ) -> QueryResult:
        """Consistent snapshot query for one frame.

        With ``shard_ids`` given, only those shards must have reported; the
        calculation still uses *every* stored shard of the frame, so a
        partial query never silently changes the denominator.
        """
        with self._lock:
            state = self._frames.get(frame_id)
            if state is None:
                raise UnknownFrame(f"frame {frame_id} is not registered")

            if shard_ids is None:
                required = state.expected_shards
            else:
                required = _validate_shard_ids(shard_ids)
                for sid in required:
                    if sid not in state.expected_shards:
                        raise UnknownShard(
                            f"shard {sid!r} is not registered for frame {frame_id}"
                        )

            missing = [sid for sid in required if sid not in state.shards]
            all_ids = list(state.expected_shards)
            if missing:
                return QueryResult(
                    frame_id=frame_id, missing_shards=missing, complete=False
                )
            # Snapshot under the lock: the heavy computation below runs
            # outside it and cannot observe later submits, so the returned
            # revisions and ESS always come from the same data version.
            present = dict(state.shards)

        revisions = {sid: present[sid].revision for sid in all_ids}
        reported_revisions = {sid: present[sid].revision for sid in required}

        log_values: list[Decimal] = []
        max_log: Optional[Decimal] = None
        for sid in all_ids:
            payload = present[sid]
            offset = Decimal(payload.offset)
            for text in payload.log_weights:
                value = Decimal(text) + offset
                log_values.append(value)
                if max_log is None or value > max_log:
                    max_log = value

        particle_count = len(log_values)
        if particle_count == 0:
            raise InvalidInput("frame has no particles to compute an ESS from")

        ess, error_bound = _ess(log_values, max_log)
        threshold = Decimal(particle_count) / 2
        # Suggest resampling strictly *below* half the particle count; an ESS
        # of exactly N/2 (e.g. N=4, ESS=2) does not trigger it.
        resample = ess < threshold

        return QueryResult(
            frame_id=frame_id,
            complete=True,
            revisions=revisions,
            reported_revisions=reported_revisions,
            particle_count=particle_count,
            ess=ess,
            ess_relative_error_bound=error_bound,
            resample_suggested=resample,
            resample_threshold=threshold,
            shards_used=all_ids,
            shard_log_weights={
                sid: present[sid].canonical_log_weights for sid in all_ids
            },
            shard_offsets={
                sid: present[sid].canonical_offset for sid in all_ids
            },
        )

    def reset(self) -> None:
        """Drop all frames (test helper)."""
        with self._lock:
            self._frames.clear()
            if self._db_path:
                self._persist_locked()

    # -- persistence --------------------------------------------------------
    def _serialize_locked(self) -> dict:
        frames = {}
        for frame_id, state in self._frames.items():
            frames[str(frame_id)] = {
                "expected_shards": list(state.expected_shards),
                "shards": {
                    sid: {
                        "revision": payload.revision,
                        "particle_ids": list(payload.particle_ids),
                        "log_weights": list(payload.log_weights),
                        "offset": payload.offset,
                        "content_digest": payload.content_digest,
                    }
                    for sid, payload in state.shards.items()
                },
            }
        return {"version": 1, "frames": frames}

    def _persist_locked(self) -> None:
        if not self._db_path:
            return
        directory = os.path.dirname(os.path.abspath(self._db_path))
        os.makedirs(directory, exist_ok=True)
        tmp = f"{self._db_path}.tmp.{os.getpid()}.{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self._serialize_locked(), handle, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self._db_path)

    def _load(self) -> None:
        if not self._db_path or not os.path.exists(self._db_path):
            return
        with open(self._db_path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        frames: dict[int, FrameState] = {}
        for frame_key, frame_data in raw.get("frames", {}).items():
            state = FrameState(
                expected_shards=tuple(frame_data["expected_shards"])
            )
            for sid, payload in frame_data["shards"].items():
                state.shards[sid] = ShardPayload(
                    revision=payload["revision"],
                    shard_id=sid,
                    particle_ids=tuple(payload["particle_ids"]),
                    log_weights=tuple(payload["log_weights"]),
                    offset=payload["offset"],
                    content_digest=payload["content_digest"],
                )
            frames[int(frame_key)] = state
        self._frames = frames


# --------------------------------------------------------------------------- #
# ESS computation
# --------------------------------------------------------------------------- #
def ess(log_weights: Sequence[Decimal]) -> Decimal:
    """ESS ``(sum w)^2 / sum w^2`` over the *restored* log weights.

    The value is not normalised by the total mass, so it equals N for uniform
    weights and is invariant under uniform log-weight shifts.
    """
    values = [Decimal(v) for v in log_weights]
    if not values:
        raise InvalidInput("ESS needs at least one log weight")
    if any(not v.is_finite() for v in values):
        raise InvalidInput("log weights must be finite")
    value, _bound = _ess(values, max(values))
    return value


def _ess(
    values: list[Decimal], max_log: Decimal
) -> tuple[Decimal, Decimal]:
    """ESS plus a conservative relative-error bound.

    Weights whose shifted exponent is below the 60-digit working precision are
    treated as exactly zero.  Each such weight is <= 1e-55 while the largest
    exponent is 1, so the dropped share of the total (and of the square sum)
    is <= M * 1e-55; the ESS ratio therefore moves by <= 3 * M * 1e-55, vastly
    inside the 1e-9 requirement.
    """
    with localcontext() as ctx:
        ctx.prec = _WORK
        exponents: list[Decimal] = []
        for value in values:
            delta = value - max_log
            if delta < _EXP_FLOOR:
                exponents.append(Decimal(0))
                continue
            x = delta.exp()
            exponents.append(x if x > _NEGLIGIBLE else Decimal(0))

        total = sum(exponents, Decimal(0))
        squares = sum((x * x for x in exponents), Decimal(0))
        if squares == 0:
            raise InvalidInput("total weight mass is not positive")

        dropped = sum(1 for x in exponents if x == 0)
        bound = Decimal(3 * dropped) * _NEGLIGIBLE
        return (total * total) / squares, bound


# --------------------------------------------------------------------------- #
# Validation / canonicalisation helpers
# --------------------------------------------------------------------------- #
def _canonical_submission(
    particle_ids: Sequence[str],
    log_weights_raw: Sequence[object],
    offset_raw: object,
) -> dict:
    """Validate one submission and return its canonical payload.

    The canonical payload is the official wire form: ``log_weights`` and
    ``offset`` as exact decimal strings.  A resend of the current revision is
    "identical" iff it parses to the same canonical payload -- so a request
    that sends JSON numbers and one that sends the equivalent Decimal strings
    are the same content.
    """
    if isinstance(particle_ids, (str, bytes)) or not isinstance(
        particle_ids, (list, tuple)
    ):
        raise InvalidInput("particle_ids: must be a list of particle ids")
    if not particle_ids:
        raise InvalidInput("particle_ids: at least one particle is required")
    seen: set[str] = set()
    for idx, pid in enumerate(particle_ids):
        if not isinstance(pid, str) or pid == "":
            raise InvalidInput(f"particle_ids[{idx}]: must be a non-empty string")
        if pid in seen:
            raise InvalidInput(f"particle_ids[{idx}]: duplicate id {pid!r}")
        seen.add(pid)

    if isinstance(log_weights_raw, (str, bytes)) or not isinstance(
        log_weights_raw, (list, tuple)
    ):
        raise InvalidInput("log_weights: must be a list")
    if len(log_weights_raw) != len(particle_ids):
        raise InvalidInput(
            "particle_ids and log_weights must have equal length"
        )
    weights = [
        str(parse_decimal(raw, "log_weights", idx))
        for idx, raw in enumerate(log_weights_raw)
    ]
    offset = str(parse_decimal(offset_raw, "offset"))
    return {
        "particle_ids": list(particle_ids),
        "log_weights": weights,
        "offset": offset,
    }


def _validate_shard_ids(shards: Sequence[str]) -> tuple[str, ...]:
    if isinstance(shards, (str, bytes)) or not isinstance(shards, (list, tuple)):
        raise InvalidInput("shards: must be a list of shard ids")
    if not shards:
        raise InvalidInput("shards: at least one shard is required")
    out: list[str] = []
    seen: set[str] = set()
    for idx, sid in enumerate(shards):
        if not isinstance(sid, str) or sid == "":
            raise InvalidInput(f"shards[{idx}]: must be a non-empty string")
        if sid in seen:
            raise InvalidInput(f"shards[{idx}]: duplicate shard id {sid!r}")
        seen.add(sid)
        out.append(sid)
    return tuple(out)
