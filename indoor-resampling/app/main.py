"""FastAPI application exposing the systematic-resampling audit endpoint."""

from __future__ import annotations

from decimal import Decimal
from typing import Optional, Union

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .resampling import InvalidInput, analyze

app = FastAPI(
    title="Systematic Resampling Audit API",
    version="1.0.0",
    description=(
        "Audit one round of systematic resampling: replay an observed parent "
        "particle prefix, return the full feasible interval of the uniform "
        "offset u, and the probability that a queried corridor is never drawn."
    ),
)


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    particle_ids: list[str] = Field(
        ..., description="Particle IDs in cumulative (resampling) order."
    )
    corridors: list[int] = Field(
        ..., description="Corridor number of each particle, same order."
    )
    log_weights: list[Union[str, int, float]] = Field(
        ...,
        description=(
            "Finite decimal natural-log weights, same order. Strings are "
            "parsed exactly; NaN and Infinity are rejected."
        ),
    )
    target_corridor: int = Field(..., description="Corridor to investigate.")
    n: int = Field(..., gt=0, description="Planned number of draws N.")
    observed_parent_prefix: list[str] = Field(
        default_factory=list,
        description="Actually observed parent particle IDs for the first K draws.",
    )

    @field_validator("n", "target_corridor", "corridors", mode="before")
    @classmethod
    def _reject_bool_ints(cls, v):
        # Runs before Pydantic's int coercion, which would silently turn
        # True/False into 1/0; resampling indices must be genuine integers.
        if isinstance(v, bool):
            raise ValueError("boolean is not a valid integer")
        if isinstance(v, list) and any(isinstance(x, bool) for x in v):
            raise ValueError("boolean is not a valid corridor number")
        return v

    @field_validator("log_weights", mode="before")
    @classmethod
    def _reject_bool_weights(cls, v):
        for item in v:
            if isinstance(item, bool):
                raise ValueError("boolean is not a valid log weight")
        return v


class CheckResponse(BaseModel):
    replayable: bool
    target_corridor: int
    n_draws: int
    prefix_length: int
    first_conflict_draw: Optional[int] = None
    feasible_u_interval: Optional[dict] = None
    miss_probability_before_prefix: Optional[float] = None
    miss_probability_given_prefix: Optional[float] = None
    target_corridor_weight: Optional[float] = None
    target_corridor_weight_exact: Optional[str] = None


@app.exception_handler(InvalidInput)
async def _invalid_input_handler(_request, exc: InvalidInput):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/resampling/check", response_model=CheckResponse)
async def check(req: CheckRequest):
    result = analyze(
        particle_ids=req.particle_ids,
        corridors=req.corridors,
        log_weights_raw=list(req.log_weights),
        target_corridor=req.target_corridor,
        n=req.n,
        prefix=list(req.observed_parent_prefix),
    )

    payload: dict = {
        "replayable": result.replayable,
        "target_corridor": result.target_corridor,
        "n_draws": result.n_draws,
        "prefix_length": result.prefix_length,
    }

    if not result.replayable:
        payload["first_conflict_draw"] = result.first_conflict_draw
        payload["feasible_u_interval"] = None
        payload["miss_probability_before_prefix"] = None
        payload["miss_probability_given_prefix"] = None
        payload["target_corridor_weight"] = _as_float(result.target_corridor_weight)
        payload["target_corridor_weight_exact"] = (
            str(result.target_corridor_weight)
            if result.target_corridor_weight is not None
            else None
        )
        return payload

    payload["first_conflict_draw"] = None
    payload["feasible_u_interval"] = {
        "lower_inclusive": _as_float(result.feasible_lo),
        "upper_exclusive": _as_float(result.feasible_hi),
        "lower_inclusive_exact": result.feasible_lo_str,
        "upper_exclusive_exact": result.feasible_hi_str,
        "notation": "[lower, upper)",
        "u_domain": "[0, 1/N)",
    }
    payload["miss_probability_before_prefix"] = _as_float(
        result.miss_probability_before_prefix
    )
    payload["miss_probability_given_prefix"] = _as_float(
        result.miss_probability_given_prefix
    )
    payload["target_corridor_weight"] = _as_float(result.target_corridor_weight)
    payload["target_corridor_weight_exact"] = str(result.target_corridor_weight)
    return payload


def _as_float(value: Optional[Decimal]) -> Optional[float]:
    if value is None:
        return None
    return float(value)
