"""Systematic resampling audit core.

The whole computation is carried out with :mod:`decimal` at high precision so
that:

* every finite decimal log-weight is parsed exactly;
* adding or subtracting a common constant (e.g. 1000) to *all* log weights is
  an exact algebraical identity -- normalised weights, interval endpoints and
  probabilities are unchanged up to a few ulps of the working precision;
* extremely small but non-zero weights never underflow to zero.

Conventions
-----------
Particles are given in cumulative order ``0 .. M-1``.  With normalised
weights ``w_i`` and cumulative sums ``s_i = sum(w_0..w_i)``, particle ``i``
owns the left-closed/right-open cumulative interval
``[s_{i-1}, s_i)`` (with ``s_{-1} = 0`` and ``s_{M-1} = 1``).

A systematic resampling round of ``N`` draws uses one uniform offset
``u ~ U[0, 1/N)`` and the j-th draw (numbered from 0) probes the cumulative
point ``x_j = (u + j) / N``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import (
    Decimal,
    InvalidOperation,
    getcontext,
    localcontext,
)
from typing import Optional

# 60 digits is far beyond the 1e-9 accuracy requirement and leaves ample
# headroom for the log-sum-exp / exponentiation of finite decimal inputs.
getcontext().prec = 60

_ZERO = Decimal(0)
_ONE = Decimal(1)


class InvalidInput(ValueError):
    """Raised when the request payload fails domain validation."""


@dataclass
class Particle:
    particle_id: str
    corridor: int
    log_weight: Decimal
    weight: Decimal = _ZERO
    cum_lo: Decimal = _ZERO  # s_{i-1}
    cum_hi: Decimal = _ONE  # s_i


@dataclass
class CheckResult:
    replayable: bool
    target_corridor: int
    n_draws: int
    # Feasible u interval (left-closed, right-open); both None on conflict.
    feasible_lo: Optional[Decimal] = None
    feasible_hi: Optional[Decimal] = None
    feasible_lo_str: Optional[str] = None
    feasible_hi_str: Optional[str] = None
    miss_probability_before_prefix: Optional[Decimal] = None
    miss_probability_given_prefix: Optional[Decimal] = None
    target_corridor_weight: Optional[Decimal] = None
    first_conflict_draw: Optional[int] = None
    prefix_length: int = 0
    total_weight_mass: Decimal = _ONE
    intervals_used: list = field(default_factory=list)


def _parse_decimal(raw: object, field_name: str, index: int) -> Decimal:
    """Parse a finite decimal log-weight.

    Strings are required to be finite decimals (``NaN``/``Infinity`` rejected);
    ints/floats are routed through ``str()`` so the actual decimal text the
    client sent is what gets parsed.
    """
    if isinstance(raw, bool):  # bool is an int subclass -- reject explicitly
        raise InvalidInput(
            f"{field_name}[{index}]: boolean is not a finite decimal log weight"
        )
    if isinstance(raw, int):
        text = str(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if text == "":
            raise InvalidInput(f"{field_name}[{index}]: empty log weight")
    elif isinstance(raw, float):
        text = repr(raw)
    else:
        raise InvalidInput(
            f"{field_name}[{index}]: unsupported log weight type {type(raw).__name__}"
        )
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise InvalidInput(
            f"{field_name}[{index}]: {text!r} is not a finite decimal"
        ) from exc
    if not value.is_finite():
        raise InvalidInput(
            f"{field_name}[{index}]: log weight must be finite, got {text!r}"
        )
    return value


def _shifted_exponents(log_values: list[Decimal]) -> list[Decimal]:
    """Return ``exp(a_i - max(a))`` for every log-weight.

    Subtracting the common maximum is purely for numerical range: any common
    constant -- including the test harness's +/-1000 shifts -- cancels
    identically, so the returned sequence is invariant under uniform shifts.
    """
    m = max(log_values)
    return [(a - m).exp() for a in log_values]


def build_particles(
    particle_ids: list[str],
    corridors: list[int],
    log_weights_raw: list[object],
) -> list[Particle]:
    m = len(particle_ids)
    if m == 0:
        raise InvalidInput("at least one particle is required")
    if not (len(corridors) == m and len(log_weights_raw) == m):
        raise InvalidInput(
            "particle_ids, corridors and log_weights must have equal length"
        )
    seen: set[str] = set()
    for idx, pid in enumerate(particle_ids):
        if not isinstance(pid, str) or pid == "":
            raise InvalidInput(f"particle_ids[{idx}]: must be a non-empty string")
        if pid in seen:
            raise InvalidInput(f"particle_ids[{idx}]: duplicate particle id {pid!r}")
        seen.add(pid)
    for idx, c in enumerate(corridors):
        if isinstance(c, bool) or not isinstance(c, int):
            raise InvalidInput(f"corridors[{idx}]: corridor must be an integer")

    log_weights = [
        _parse_decimal(raw, "log_weights", idx)
        for idx, raw in enumerate(log_weights_raw)
    ]

    # Normalise directly from the shifted exponents:
    # w_i = e^(a_i-m) / sum_k e^(a_k-m). Because (a_i - m) is invariant under
    # any uniform shift of all a_i, every weight, endpoint and probability
    # below are shift-invariant to the last digit.
    exponents = _shifted_exponents(log_weights)
    log_total = sum(exponents)
    if log_total <= _ZERO:
        raise InvalidInput("total weight mass is not positive")

    particles: list[Particle] = []
    cumulative = _ZERO
    for i in range(m):
        weight = exponents[i] / log_total
        lo = cumulative
        cumulative += weight
        particles.append(
            Particle(
                particle_id=particle_ids[i],
                corridor=corridors[i],
                log_weight=log_weights[i],
                weight=weight,
                cum_lo=lo,
                cum_hi=cumulative,
            )
        )

    # Force the last endpoint to exactly 1: residual rounding is folded into
    # the final particle (scale ~ 10^-60, negligible vs the 1e-9 tolerance).
    if particles:
        drift = cumulative - _ONE
        particles[-1].weight -= drift
        particles[-1].cum_hi = _ONE

    return particles


def _particle_constraint(
    particles: list[Particle], wanted: int, j: int, n: int
) -> Optional[tuple[Decimal, Decimal]]:
    """u-interval on which draw j selects particle ``wanted``.

    ``x_j = (u+j)/N`` falls in the particle's half-open cumulative interval
    ``[s_{wanted-1}, s_{wanted})`` iff
    ``u in [N*s_{wanted-1} - j, N*s_{wanted} - j)``; the result is intersected
    with the legal offset domain ``[0, 1/N)``. Returns ``None`` when the
    intersection is empty (this particle can never be the j-th draw).
    """
    p = particles[wanted]
    domain_hi = _ONE / n
    a = n * p.cum_lo - j
    b = n * p.cum_hi - j
    if a < _ZERO:
        a = _ZERO
    if b > domain_hi:
        b = domain_hi
    if a >= b:
        return None
    return a, b


def _replay_prefix(
    particles: list[Particle],
    n: int,
    prefix: list[str],
    id_to_index: dict[str, int],
) -> tuple[bool, Decimal, Decimal, Optional[int]]:
    """Intersect the per-draw prefix constraints.

    Returns ``(replayable, L, R, first_conflict_draw)`` where the feasible set
    for u is the half-open interval ``[L, R)``.
    """
    lo, hi = _ZERO, _ONE / n
    for j, pid in enumerate(prefix):
        if pid not in id_to_index:
            # Unknown id: no u can reproduce this draw.
            return False, lo, hi, j
        wanted = id_to_index[pid]
        constraint = _particle_constraint(particles, wanted, j, n)
        if constraint is None:
            return False, lo, hi, j
        a, b = constraint
        if a > lo:
            lo = a
        if b < hi:
            hi = b
        if lo >= hi:  # half-open intersection collapsed
            return False, lo, hi, j
    return True, lo, hi, None


def _target_hit_intervals(
    particles: list[Particle], n: int, target_corridor: int
) -> list[tuple[Decimal, Decimal]]:
    """All u-intervals (in [0,1)) on which *at least one* draw selects a
    particle belonging to the target corridor.

    A target particle with cumulative interval [lo, hi) contributes, for every
    draw bin j it intersects, the u-interval [N*lo-j, N*hi-j) clipped to
    [0,1). The merged union is returned.
    """
    raw: list[tuple[Decimal, Decimal]] = []
    for p in particles:
        if p.corridor != target_corridor:
            continue
        # j such that [lo, hi) intersects [(j+0)/N, (j+1)/N):
        # j/N < hi  and  (j+1)/N > lo
        j_first = int(p.cum_lo * n)  # floor; lo<1 so j in [0, n-1]
        j_last = _last_intersecting_bin(p.cum_hi, n)
        for j in range(j_first, j_last + 1):
            a = n * p.cum_lo - j
            b = n * p.cum_hi - j
            if b <= _ZERO or a >= _ONE:
                continue
            if a < _ZERO:
                a = _ZERO
            if b > _ONE:
                b = _ONE
            if b > a:
                raw.append((a, b))

    if not raw:
        return []
    raw.sort()
    merged: list[tuple[Decimal, Decimal]] = []
    cur_a, cur_b = raw[0]
    for a, b in raw[1:]:
        if a <= cur_b:  # overlapping or touching half-open intervals
            if b > cur_b:
                cur_b = b
        else:
            merged.append((cur_a, cur_b))
            cur_a, cur_b = a, b
    merged.append((cur_a, cur_b))
    return merged


def _measure_miss(
    hit_intervals: list[tuple[Decimal, Decimal]],
    domain_lo: Decimal,
    domain_hi: Decimal,
) -> Decimal:
    """Length of ``[domain_lo, domain_hi)`` not covered by the hit union."""
    if domain_hi <= domain_lo:
        return _ZERO
    total = domain_hi - domain_lo
    covered = _ZERO
    for a, b in hit_intervals:
        lo = a if a > domain_lo else domain_lo
        hi = b if b < domain_hi else domain_hi
        if hi > lo:
            covered += hi - lo
    miss = total - covered
    if miss < _ZERO and miss > -Decimal("1e-50"):
        miss = _ZERO
    return miss


def analyze(
    particle_ids: list[str],
    corridors: list[int],
    log_weights_raw: list[object],
    target_corridor: int,
    n: int,
    prefix: list[str],
) -> CheckResult:
    if isinstance(n, bool) or not isinstance(n, int):
        raise InvalidInput("n: planned draw count must be an integer")
    if n <= 0:
        raise InvalidInput("n: planned draw count must be positive")
    if isinstance(target_corridor, bool) or not isinstance(target_corridor, int):
        raise InvalidInput("target_corridor: corridor must be an integer")
    if not isinstance(prefix, list) or not all(isinstance(x, str) for x in prefix):
        raise InvalidInput("observed_parent_prefix: must be a list of particle id strings")
    if len(prefix) > n:
        raise InvalidInput(
            f"observed_parent_prefix has {len(prefix)} entries but n={n}"
        )

    particles = build_particles(particle_ids, corridors, log_weights_raw)
    id_to_index = {p.particle_id: i for i, p in enumerate(particles)}
    target_weight = sum(
        (p.weight for p in particles if p.corridor == target_corridor),
        _ZERO,
    )

    replayable, lo, hi, conflict = _replay_prefix(particles, n, prefix, id_to_index)

    result = CheckResult(
        replayable=replayable,
        target_corridor=target_corridor,
        n_draws=n,
        prefix_length=len(prefix),
        target_corridor_weight=target_weight,
        total_weight_mass=sum((p.weight for p in particles), _ZERO),
    )

    if not replayable:
        result.first_conflict_draw = conflict
        return result

    hit_intervals = _target_hit_intervals(particles, n, target_corridor)
    result.intervals_used = hit_intervals

    domain_lo = _ZERO
    domain_hi = _ONE / n
    miss_before = _measure_miss(hit_intervals, domain_lo, domain_hi) / (domain_hi - domain_lo)

    miss_given = _ZERO
    if hi > lo:
        miss_given = _measure_miss(hit_intervals, lo, hi) / (hi - lo)

    # Defensive clamping to [0, 1].
    miss_before = min(_ONE, max(_ZERO, miss_before))
    miss_given = min(_ONE, max(_ZERO, miss_given))

    result.feasible_lo = lo
    result.feasible_hi = hi
    result.feasible_lo_str = str(lo)
    result.feasible_hi_str = str(hi)
    result.miss_probability_before_prefix = miss_before
    result.miss_probability_given_prefix = miss_given
    return result


def _last_intersecting_bin(cum_hi: Decimal, n: int) -> int:
    """Largest draw index j whose bin [j/N, (j+1)/N) intersects an interval
    ending at ``cum_hi`` -- i.e. the smallest j with ``(j+1)/N > cum_hi``.

    When ``N*cum_hi - 1`` is an exact integer the strict inequality makes that
    integer itself the answer (e.g. ``cum_hi = 1`` -> j = N-1).
    """
    with localcontext() as ctx:
        ctx.prec = 80
        x = n * cum_hi - _ONE
        integral = x.to_integral_value()
        if x == integral:
            return int(x)
        return int(x.to_integral_value(rounding="ROUND_CEILING"))
