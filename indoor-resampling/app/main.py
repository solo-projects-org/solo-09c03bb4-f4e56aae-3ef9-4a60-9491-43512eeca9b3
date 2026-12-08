"""FastAPI application exposing resampling audit and shard-coordination APIs."""

from __future__ import annotations

import os
from decimal import Decimal
from typing import Optional, Union

from fastapi import FastAPI, Path, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .coordinator import (
    Coordinator,
    InvalidInput,
    RevisionConflict,
    StaleRevision,
    UnknownFrame,
    UnknownShard,
)
from .resampling import analyze

ESS_RELATIVE_TOLERANCE = 1e-9


def _as_float(value: Optional[Decimal]) -> Optional[float]:
    if value is None:
        return None
    return float(value)


# --------------------------------------------------------------------------- #
# Existing systematic-resampling audit API models
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Shard coordination API models
# --------------------------------------------------------------------------- #
DecimalInput = Union[str, int, float]


def _reject_bools(items) -> None:
    for item in items:
        if isinstance(item, bool):
            raise ValueError("boolean is not a finite decimal value")


class FrameRegistration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shards: list[str] = Field(
        ...,
        description="Shard IDs expected to report for this frame (unique, non-empty).",
    )


class ShardSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int = Field(
        ...,
        ge=0,
        description=(
            "Report revision. Higher revisions replace the shard payload; a "
            "resend of the current revision is acknowledged; lower revisions "
            "are rejected."
        ),
    )
    particle_ids: list[str] = Field(
        ..., description="Particle IDs held by this shard, in cumulative order."
    )
    log_weights: list[DecimalInput] = Field(
        ...,
        description=(
            "Finite decimal log weights after subtracting this shard's "
            "offset, same order as particle_ids."
        ),
    )
    offset: DecimalInput = Field(
        ...,
        description=(
            "Single finite decimal offset subtracted from every log weight in "
            "this shard before submission; restored centrally before the ESS."
        ),
    )

    @field_validator("revision", mode="before")
    @classmethod
    def _reject_bool_revision(cls, v):
        if isinstance(v, bool):
            raise ValueError("boolean is not a valid revision")
        return v

    @field_validator("log_weights", mode="before")
    @classmethod
    def _reject_bool_weights(cls, v):
        _reject_bools(v)
        return v

    @field_validator("offset", mode="before")
    @classmethod
    def _reject_bool_offset(cls, v):
        if isinstance(v, bool):
            raise ValueError("boolean is not a finite decimal value")
        return v


class ShardReceipt(BaseModel):
    frame_id: int
    shard_id: str
    revision: int
    accepted: bool
    duplicate: bool
    particle_count: int
    content_digest: str
    message: str


class ShardDetails(BaseModel):
    revision: int
    offset: str
    log_weights: list[str]


class EssResponse(BaseModel):
    frame_id: int
    complete: bool
    missing_shards: list[str] = Field(default_factory=list)
    revisions: Optional[dict[str, int]] = None
    reported_revisions: Optional[dict[str, int]] = None
    particle_count: Optional[int] = None
    ess: Optional[float] = None
    ess_exact: Optional[str] = None
    ess_relative_error_bound: Optional[float] = None
    ess_relative_tolerance: float = ESS_RELATIVE_TOLERANCE
    resample_threshold: Optional[float] = None
    resample_suggested: Optional[bool] = None
    shards_used: Optional[list[str]] = None
    shards: Optional[dict[str, ShardDetails]] = None


# --------------------------------------------------------------------------- #
# Application factory
# --------------------------------------------------------------------------- #
def create_app(coordinator: Optional[Coordinator] = None) -> FastAPI:
    app = FastAPI(
        title="Resampling Audit & Shard ESS API",
        version="2.0.0",
        description=(
            "Two APIs in one service. (1) Audit one round of systematic "
            "resampling: replay a parent-particle prefix and report miss "
            "probabilities. (2) Coordinate per-frame shard reports: register "
            "the shards a frame must receive, accept revisioned submissions "
            "with per-shard decimal offsets, and compute the full effective "
            "sample size (ESS) from the centrally restored log weights; "
            "suggest resampling when ESS is below half the particle count."
        ),
    )
    if coordinator is None:
        db_path = os.environ.get("COORDINATOR_DB") or None
        coordinator = Coordinator(db_path=db_path)
    app.state.coordinator = coordinator

    # -- exception -> HTTP status mapping ---------------------------------
    async def _invalid_input(_request, exc: InvalidInput):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    async def _not_found(_request, exc: InvalidInput):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    async def _conflict(_request, exc: InvalidInput):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    app.add_exception_handler(InvalidInput, _invalid_input)
    app.add_exception_handler(UnknownFrame, _not_found)
    app.add_exception_handler(UnknownShard, _not_found)
    app.add_exception_handler(StaleRevision, _conflict)
    app.add_exception_handler(RevisionConflict, _conflict)

    # -- existing audit endpoint ------------------------------------------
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
            payload["target_corridor_weight"] = _as_float(
                result.target_corridor_weight
            )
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
        payload["target_corridor_weight"] = _as_float(
            result.target_corridor_weight
        )
        payload["target_corridor_weight_exact"] = str(
            result.target_corridor_weight
        )
        return payload

    # -- shard coordination -----------------------------------------------
    @app.put(
        "/api/frames/{frame_id}/shards",
        response_model=dict,
        summary="Register the shards a frame must receive",
    )
    async def register_frame(
        req: FrameRegistration,
        frame_id: int = Path(..., ge=0),
    ):
        coordinator.register_frame(frame_id, req.shards)
        return {
            "frame_id": frame_id,
            "registered": True,
            "expected_shards": list(coordinator.expected_shards(frame_id)),
        }

    @app.put(
        "/api/frames/{frame_id}/shards/{shard_id}",
        response_model=ShardReceipt,
        responses={409: {"description": "Stale revision or revision conflict"}},
        summary="Submit one revision of one shard",
    )
    async def submit_shard(
        req: ShardSubmission,
        frame_id: int = Path(..., ge=0),
        shard_id: str = Path(...),
    ):
        stored, duplicate = coordinator.submit(
            frame_id=frame_id,
            shard_id=shard_id,
            revision=req.revision,
            particle_ids=req.particle_ids,
            log_weights_raw=req.log_weights,
            offset_raw=req.offset,
        )
        return ShardReceipt(
            frame_id=frame_id,
            shard_id=shard_id,
            revision=stored.revision,
            accepted=True,
            duplicate=duplicate,
            particle_count=len(stored.particle_ids),
            content_digest=stored.content_digest,
            message=(
                "duplicate of current revision; counted once"
                if duplicate
                else "stored"
            ),
        )

    @app.get(
        "/api/frames/{frame_id}/ess",
        response_model=EssResponse,
        response_model_exclude_none=True,
        summary="Compute the full-frame ESS from all reported shards",
    )
    async def query_ess(
        frame_id: int = Path(..., ge=0),
        shards: Optional[list[str]] = Query(
            default=None,
            description=(
                "Optional subset of shards that must have reported. Every "
                "stored shard still contributes to the ESS."
            ),
        ),
    ):
        result = coordinator.query(frame_id, shards)
        if not result.complete:
            return EssResponse(
                frame_id=frame_id,
                complete=False,
                missing_shards=result.missing_shards,
            )
        return EssResponse(
            frame_id=frame_id,
            complete=True,
            missing_shards=[],
            revisions=result.revisions,
            reported_revisions=result.reported_revisions,
            particle_count=result.particle_count,
            ess=_as_float(result.ess),
            ess_exact=str(result.ess),
            ess_relative_error_bound=_as_float(result.ess_relative_error_bound),
            resample_threshold=_as_float(result.resample_threshold),
            resample_suggested=result.resample_suggested,
            shards_used=result.shards_used,
            shards={
                sid: ShardDetails(
                    revision=result.revisions[sid],
                    offset=result.shard_offsets[sid],
                    log_weights=list(result.shard_log_weights[sid]),
                )
                for sid in result.shards_used
            },
        )

    @app.delete(
        "/api/frames/{frame_id}",
        summary="Drop a frame and all of its shard reports",
    )
    async def delete_frame(frame_id: int = Path(..., ge=0)):
        deleted = coordinator.delete_frame(frame_id)
        if not deleted:
            raise UnknownFrame(f"frame {frame_id} is not registered")
        return {"frame_id": frame_id, "deleted": True}

    return app


app = create_app()
