"""Helpers shared by stages (policy-level only: no pixels interpreted here)."""
from __future__ import annotations

import dataclasses

from emloop.core.interfaces import CameraRefused, StageContext
from emloop.core.types import AcquisitionRequest, Frame


def probe_request(ctx: StageContext, purpose: str = "dose probe") -> AcquisitionRequest:
    s = ctx.instrument.config.safety
    return AcquisitionRequest(str(s.get("probe_detector", "flucam")), int(s.get("probe_size_px", 512)),
                              float(s.get("probe_exposure_s", 0.05)), purpose=purpose)


def acquire_safe(ctx: StageContext, req: AcquisitionRequest) -> Frame:
    """Acquire through the guard. On ``dose_unverified`` take the suggested screen-camera probe and retry once; on
    ``over_exposure`` shorten the exposure to what the guard allows (x0.8) and retry once. Any other refusal raises
    ``CameraRefused`` for the stage to degrade."""
    inst = ctx.instrument
    req = with_rate_bound(ctx, req)
    try:
        return inst.acquire(req)
    except CameraRefused as ex:
        v = ex.verdict
        if v.rule == "dose_unverified" and (v.suggest or "").startswith("probe:"):
            inst.acquire(probe_request(ctx, "dose probe for: %s" % req.purpose))
            return acquire_safe_once(ctx, req)
        if v.rule == "over_exposure":
            return inst.acquire(_shorter(ctx, req, v))
        raise


def with_rate_bound(ctx: StageContext, req: AcquisitionRequest) -> AcquisitionRequest:
    """Attach S5's Bragg peak bound (belief note ``diff_bragg_bound``, set while a diffraction state is ready) to a
    logged-camera request. The guard uses it in diffraction when the specimen tilt / position changed since the dose
    record, instead of the brightest peak seen so far (breaker finding 1)."""
    notes = getattr(getattr(ctx, "belief", None), "notes", None) or {}
    cfg = getattr(ctx.instrument, "config", None)
    det = cfg.detectors.get(req.detector) if cfg is not None else None
    bound = notes.get("diff_bragg_bound")
    if req.peak_rate_bound is None and det is not None and det.logged and notes.get("diff_ready") and bound:
        return dataclasses.replace(req, peak_rate_bound=float(bound))
    return req


def acquire_safe_once(ctx: StageContext, req: AcquisitionRequest) -> Frame:
    try:
        return ctx.instrument.acquire(req)
    except CameraRefused as ex:
        if ex.verdict.rule == "over_exposure":
            return ctx.instrument.acquire(_shorter(ctx, req, ex.verdict))
        raise


def _shorter(ctx, req, v):
    det = ctx.instrument.config.detectors[req.detector]
    wm = float(ctx.instrument.config.safety.get("well_margin", 2.0))
    t = req.exposure_s * (det.full_well_e / wm) / max(v.predicted_peak_e_frame or 1e-30, 1e-30) * 0.8
    lo = (det.exposure_range_s or (1e-3, 10))[0]
    if t < lo:
        raise CameraRefused(v)
    return dataclasses.replace(req, exposure_s=t)


def scherzer_nm(cs_nm: float, wavelength_nm: float, factor: float = -1.2) -> float:
    return factor * (cs_nm * wavelength_nm) ** 0.5
