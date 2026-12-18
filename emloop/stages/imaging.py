"""Shared policy helpers for the image-loop stages (S1 height, S2 survey, S3 centre, S4 beam tilt, S7 focus).

Policy only: what to acquire and which control to move. Pixels are interpreted only by eyes, physics only by
solvers. Units at this boundary: deflectors in rad and stage in m (adapter), everything else in nm / mrad / um."""
from __future__ import annotations

import numpy as np

from emloop.core.interfaces import Cost
from emloop.core.types import AcquisitionRequest, Action
from emloop.core.types import PhysicalChange
from emloop.eyes.identity import IdentityEye
from emloop.eyes.image_shift import ImageShiftEye
from emloop.eyes.particles import ParticleEye
from emloop.solvers import beam_tilt as bts

from .common import acquire_safe

_SHIFT_EYE = ImageShiftEye()
_PARTICLE_EYE = ParticleEye()
_IDENTITY_EYE = IdentityEye()


def eyes(ctx):
    return ctx.eyes.get("image_shift", _SHIFT_EYE), ctx.eyes.get("particles", _PARTICLE_EYE)


def exposure_for(config, mag: float, default: float = 0.1) -> float:
    t = (config.sampling_tables or {}).get("imaging_exposure_s") or {}
    for top, e in t.get("bands", []):
        if mag <= float(top):
            return float(e)
    return default


def set_mag(ctx, mag: float, why: str):
    ctx.instrument.apply(Action("magnification", float(mag), reason=why))
    return float(ctx.instrument.read("magnification"))


def grab(ctx, cost: Cost, purpose: str, size_px: int = 512, exposure_s: float | None = None, detector: str = "ceta"):
    inst = ctx.instrument
    if exposure_s is None:
        exposure_s = exposure_for(inst.config, float(inst.read("magnification")))
    f = acquire_safe(ctx, AcquisitionRequest(detector, int(size_px), float(exposure_s), purpose=purpose))
    cost.add_frame(detector, f.t_acquire[1] - f.t_acquire[0])
    return f


def regrab_rungs(params) -> list:
    """Re-grab ladder of a stage (pipeline params ``regrab_ladder``): rungs (exposure factor, defocus-offset factor)
    tried in order when an eye returns no candidate. Rung 0 is always the nominal setting (1, 1)."""
    return [(1.0, 1.0)] + [(float(e), float(d)) for e, d in (params.get("regrab_ladder") or [])]


def rung_exposure_s(ctx, factor: float, detector: str = "ceta") -> float:
    """Nominal exposure at the current magnification x ``factor``, capped at the detector's declared exposure range.
    The dose bound stays with the camera guard: the request goes through ``acquire_safe`` like every other frame."""
    inst = ctx.instrument
    t = exposure_for(inst.config, float(inst.read("magnification"))) * float(factor)
    det = inst.config.detectors.get(detector)
    rng = getattr(det, "exposure_range_s", None)
    return float(min(t, rng[1])) if rng else float(t)


def defocus_nm(ctx) -> float:
    return float(ctx.instrument.read("defocus")) * 1e9


def set_defocus_nm(ctx, nm: float, why: str, from_above_nm: float | None = None):
    """Set the nominal defocus; with ``from_above_nm`` first overshoot by that amount (positive) so that the last
    step is negative (objective hysteresis rule, see solvers.focus)."""
    if from_above_nm:
        ctx.instrument.apply(Action("defocus", (nm + from_above_nm) * 1e-9, reason=why + " (approach from above)"))
    ctx.instrument.apply(Action("defocus", nm * 1e-9, reason=why))


def beam_tilt_mrad(ctx) -> np.ndarray:
    return np.asarray(ctx.instrument.read("beam_tilt"), float) * 1e3


def set_beam_tilt_mrad(ctx, t, why: str, approach_mrad: float = 0.0):
    """Set the deflector; with ``approach_mrad`` > 0 come from (t - approach) on both axes (one-sided approach
    against the measured ~0.25 mrad dead band)."""
    t = np.asarray(t, float)
    if approach_mrad:
        a = t - approach_mrad
        ctx.instrument.apply(Action("beam_tilt", (a[0] * 1e-3, a[1] * 1e-3), reason=why + " (one-sided approach)"))
    ctx.instrument.apply(Action("beam_tilt", (t[0] * 1e-3, t[1] * 1e-3), reason=why))


def M_expected(config):
    r = config.response("beam_tilt", "image_shift")
    M = (r.params or {}).get("M")
    return (np.asarray(M, float) if M is not None else None), r


def dead_band_mrad(config) -> float:
    r = config.response("beam_tilt", "image_shift")
    return float((r.params or {}).get("dead_band_mrad", 0.25))


def signed_D(A, M_exp):
    """Signed effective defocus (um) from a measured tilt response A = D * M_true: magnitude from sqrt|det A|
    (immune to the magnification-dependent image rotation), sign from the projection on the expected M."""
    A = np.asarray(A, float)
    mag = float(np.sqrt(abs(np.linalg.det(A))))
    if M_exp is None:
        return mag, None
    s = float(np.sign(np.sum(A * M_exp)) or 1.0)
    D = s * mag
    rot = None
    if mag > 0:
        Mm = A / D
        R = Mm @ np.linalg.inv(M_exp)
        rot = float(np.degrees(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])))
    return D, rot


def tilt_response(ctx, cost, t_mrad: float, purpose: str, symmetric: bool = False, size_px: int = 512):
    """Frames around the current beam tilt b0: (b0, b0+t x, b0+t y) or symmetric (+-t x, +-t y).
    Returns (A [nm/mrad], sigma_A, features, frames). The deflector is restored to b0."""
    shift_eye, _ = eyes(ctx)
    b0 = beam_tilt_mrad(ctx)
    pat = [(t_mrad, 0), (-t_mrad, 0), (0, t_mrad), (0, -t_mrad)] if symmetric else [(0, 0), (t_mrad, 0), (0, t_mrad)]
    frames = []
    for d in pat:
        set_beam_tilt_mrad(ctx, b0 + np.array(d), "%s: tilt %+.1f,%+.1f mrad" % (purpose, *d))
        frames.append(grab(ctx, cost, purpose, size_px))
    set_beam_tilt_mrad(ctx, b0, "%s: restore" % purpose)
    if symmetric:
        fx = shift_eye.observe([frames[1].view(), frames[0].view()])[0]
        fy = shift_eye.observe([frames[3].view(), frames[2].view()])[0]
        feats = [fx, fy]
        A = np.column_stack([fx.value, fy.value]) / (2.0 * t_mrad)
        sA = float(np.sqrt(max(fx.cov[0][0], fy.cov[0][0]))) / (2.0 * t_mrad)
    else:
        feats = shift_eye.observe([f.view() for f in frames])
        A, covA = bts.fit_A([f.value for f in feats], [[t_mrad, 0], [0, t_mrad]], [f.cov for f in feats])
        sA = float(np.sqrt(np.mean([f.cov[0][0] for f in feats]))) / t_mrad
    for f in feats:
        ctx.tracer.feature(f, purpose=purpose)
    return A, sA, feats, frames


def K_stage_to_image(config) -> np.ndarray:
    """Content displacement (detector nm) per nm of stage move, gain 1 (configuration, stage_xy->image_shift_detector)."""
    r = config.response("stage_xy", "image_shift_detector")
    p = r.params or {}
    a = np.radians(float(p.get("rot_deg", 263.5)))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    F = np.diag([-1.0, 1.0]) if p.get("mirror_x", True) else np.eye(2)
    return -R @ F


def gain_prior(config):
    r = config.response("stage_xy", "image_shift_detector")
    g = (r.params or {}).get("gain_per_move", [0.84, 0.12])
    return float(g[0]), float(g[1])


def move_stage_nm(ctx, m_nm, why: str):
    inst = ctx.instrument
    x, y = float(inst.read("stage_x")), float(inst.read("stage_y"))
    inst.apply(Action("stage_x", x + m_nm[0] * 1e-9, reason=why))
    inst.apply(Action("stage_y", y + m_nm[1] * 1e-9, reason=why))


def particles(ctx, frame, size_range_nm=None):
    """Particle-eye candidates as a list of dicts (detector nm from the frame centre)."""
    _, peye = eyes(ctx)
    hints = {"size_range_nm": size_range_nm} if size_range_nm else None
    feats = peye.observe([frame.view()], hints=hints)
    if not feats:
        return [], False
    f = feats[0]
    ctx.tracer.feature(f)
    from emloop.eyes.particles import COLUMNS as cols
    vals = np.atleast_2d(np.asarray(f.value, float)) if np.size(f.value) else np.zeros((0, len(cols)))
    return [dict(zip(cols, row)) for row in vals], bool(f.valid)


def identity(ctx, ref_view, ref_xy_nm, size_nm, frame, expected_shift_nm, expected_sigma_nm, comparable, cands,
             same_contrast=True, cross_size_nm=None, confirm_by_masked_scene=False):
    """Identity eye on (reference, current): Feature("particle_offset") with ``quality["status_code"]``.
    ``expected_shift_nm`` / ``expected_sigma_nm`` come from a solver; ``cands`` are the particle eye's dicts for
    the current frame (same eye settings as the reference size)."""
    from emloop.eyes.particles import COLUMNS as cols
    eye = ctx.eyes.get("identity", _IDENTITY_EYE)
    table = np.array([[c[k] for k in cols] for c in cands], float).reshape(-1, len(cols))
    s2 = float(expected_sigma_nm) ** 2
    change = PhysicalChange({"image_shift": np.asarray(expected_shift_nm, float)}, {"image_shift": np.array([s2, s2])})
    hints = {"particle_offset": np.asarray(ref_xy_nm, float), "size_nm": float(size_nm),
             "compare_morphology": bool(comparable), "particle_list": table,
             "same_contrast": bool(same_contrast),
             "confirm_by_masked_scene": bool(confirm_by_masked_scene)}
    if cross_size_nm is not None:
        hints["cross_size_nm"] = float(cross_size_nm)
    f = eye.observe([ref_view, frame.view()], change=change, hints=hints)[0]
    ctx.tracer.feature(f, purpose="identity")
    return f


def prior_size_range(ctx):
    """Physical size hint from the (switchable) specimen priors; None when priors are off."""
    pr = ctx.priors
    if not pr:
        return None
    s = pr.get("size_nm") if isinstance(pr, dict) else None
    if s is None and isinstance(pr, dict):
        s = (pr.get("specimen") or {}).get("size_nm")
    return (0.4 * float(s), 3.0 * float(s)) if s else None


def rotation_deg_at(config, mag: float) -> float:
    """Image rotation of the beam-tilt map vs the reference magnification (configured, nearest tabulated mag)."""
    r = config.response("beam_tilt", "image_shift")
    tab = (r.params or {}).get("rotation_vs_mag_deg") or {}
    if not tab:
        return 0.0
    k = min(tab, key=lambda m: abs(float(m) - float(mag)))
    return float(tab[k])
