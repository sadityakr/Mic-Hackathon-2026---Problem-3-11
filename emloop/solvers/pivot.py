"""Pivot-point solver: keep the illuminated disc on the same specimen area while the beam is tilted.

On a column whose pivot points are not set, a beam tilt also shifts the illuminated disc. The compensation is a
beam shift proportional to the tilt:  beam_shift = base + C @ tilt  (C in m per mrad). Both responses are MEASURED
ON THE SPOT from disc positions reported by the beam-disc eye (nm, detector frame, relative to the view centre):

  J   disc displacement per unit beam shift (nm per m)      -- two known beam-shift steps;
  W   disc displacement per unit beam tilt (nm per mrad)    -- disc positions at a few beam tilts, taken with the
                                                               current compensation C applied.
Then  C <- C - J^-1 W,  repeated at growing tilt amplitudes until the disc stays within a tolerance.

Pure functions: numbers in, numbers out. No pixels, no instrument, no stored constants.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emloop.core.config import Response


def shift_jacobian(disc0_nm, probes) -> np.ndarray:
    """J (2x2, nm of disc displacement per unit of beam shift) from two beam-shift steps.
    probes: [(beam-shift step vector, disc position nm), ...] with two linearly independent steps."""
    d0 = np.asarray(disc0_nm, float)
    S = np.array([np.asarray(s, float) for s, _ in probes]).T
    D = np.array([np.asarray(p, float) - d0 for _, p in probes]).T
    if abs(np.linalg.det(S)) < 1e-300:
        raise ValueError("beam-shift probe steps are not independent")
    return D @ np.linalg.inv(S)


def walk_per_tilt(tilts_mrad, discs_nm):
    """W (2x2, nm per mrad) and the offset from disc positions at >= 3 non-collinear tilts (or >= 2 symmetric pairs):
    least squares of  disc = d0 + W @ tilt.  Returns (W, d0, rms residual nm)."""
    T = np.asarray(tilts_mrad, float).reshape(-1, 2)
    D = np.asarray(discs_nm, float).reshape(-1, 2)
    A = np.c_[np.ones(len(T)), T]
    if len(T) < 3 or np.linalg.matrix_rank(A, tol=1e-9) < 3:
        raise ValueError("need disc positions at >= 3 non-collinear beam tilts")
    sol, *_ = np.linalg.lstsq(A, D, rcond=None)
    res = D - A @ sol
    return sol[1:].T, sol[0], float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))


@dataclass
class PivotResult:
    C: np.ndarray                    # compensating beam shift per mrad of beam tilt (control units per mrad), 2x2
    W: np.ndarray                    # residual disc walk measured WITH the previous C applied (nm per mrad)
    max_residual_nm: float           # largest disc displacement from the reference among the measured tilts
    fit_rms_nm: float
    cond_J: float
    ok: bool                         # max residual within the tolerance
    response: Response               # the measured response, status measured_on_spot


def update(C_prev, J, tilts_mrad, discs_nm, ref_nm, tol_nm: float, max_cond: float = 10.0) -> PivotResult:
    """One pivot iteration. ``discs_nm`` were measured at ``tilts_mrad`` with ``C_prev`` applied; ``ref_nm`` is the
    disc position at zero tilt (where it must stay). Returns the corrected C and whether the measured residuals
    already meet ``tol_nm`` (then C_prev was good and is returned unchanged)."""
    C_prev, J = np.asarray(C_prev, float), np.asarray(J, float)
    T = np.asarray(tilts_mrad, float).reshape(-1, 2)
    D = np.asarray(discs_nm, float).reshape(-1, 2)
    cond = float(np.linalg.cond(J))
    if not np.isfinite(D).all() or not np.isfinite(J).all() or cond > max_cond:
        raise ValueError("invalid pivot measurement (cond J %.1f)" % cond)
    resid = float(np.max(np.linalg.norm(D - np.asarray(ref_nm, float), axis=1)))
    W, _, rms = walk_per_tilt(np.r_[T, np.zeros((1, 2))], np.r_[D, np.asarray(ref_nm, float).reshape(1, 2)])
    ok = resid <= float(tol_nm)
    C = C_prev if ok else C_prev - np.linalg.solve(J, W)
    total = J @ C                                                 # uncompensated walk implied: -J C (nm per mrad)
    resp = Response("beam_tilt", "beam_disc_centre", "linear",
                    {"nm_per_mrad": (-total).tolist(), "compensating_beam_shift_per_mrad": C.tolist(),
                     "residual_nm": resid, "max_tilt_mrad": float(np.max(np.linalg.norm(T, axis=1)))},
                    "measured_on_spot", provenance="pivot solver: disc positions at known beam tilts, this run")
    return PivotResult(C, W, resid, rms, cond, ok, resp)


def compensation(C, tilt_mrad, base_shift) -> np.ndarray:
    """Beam shift to set together with ``tilt_mrad`` (relative to the tilt at which ``base_shift`` was valid)."""
    return np.asarray(base_shift, float) + np.asarray(C, float) @ np.asarray(tilt_mrad, float)
