"""Focus solver (pure functions; never sees pixels).

Measurement: symmetric beam-tilt pairs (+t, -t along two orthogonal deflector axes) at a deliberate nominal defocus
offset where the weak-phase specimen shows contrast.  A = d s / d t = D * M  -> D (signed effective defocus, um).
The hidden beam tilt cancels in the +/- difference.

Action: defocus setting += (target - D), target = Scherzer from declared optics (Cs, wavelength).

Hysteresis rule (objective lens): the true defocus carries a sign-dependent offset set by the direction of the last
change.  Approach the measuring defocus with a step in direction d, and make the final step to the target in the
same direction d; then the offset during the measurement equals the offset at the end and cancels.
``plan_measurement`` returns the setting sequence that satisfies this.
"""
from __future__ import annotations

import numpy as np

from .beam_tilt import defocus_from_A, scherzer_nm


def plan_measurement(current_setting_nm, offset_nm=400.0, overshoot_nm=1000.0):
    """Setting sequence before measuring: measure at current + offset (offset > 0, i.e. overfocus of a focused
    column, so the later step to Scherzer is negative), reached from above (current + offset + overshoot) so the
    last pre-measurement step is negative too.  Returns (settings, direction of the final step)."""
    meas = current_setting_nm + offset_nm
    return [meas + overshoot_nm, meas], -1.0


def defocus_from_pm_pairs(shift_x_nm, shift_y_nm, t_mrad, M, sigma_nm=None):
    """shift_x: displacement between (-t,0) and (+t,0) frames, likewise y.  Returns D (um), sigma, consistency."""
    A = np.column_stack([np.asarray(shift_x_nm, float), np.asarray(shift_y_nm, float)]) / (2.0 * t_mrad)
    sA = None if sigma_nm is None else float(sigma_nm) / (2.0 * t_mrad)
    return defocus_from_A(A, M, sA)


def correction_nm(D_um, cs_mm, wavelength_nm):
    """Defocus setting change (nm) that brings the effective defocus to Scherzer."""
    return float(scherzer_nm(cs_mm, wavelength_nm) - D_um * 1e3)


def defocus_drift_fit(positions_nm, tilts_mrad, times_s, valid, M, rot_deg=0.0, dead_band_mrad=0.0):
    """Drift-aware defocus from beam-tilted frames (offline study tmp/experiments/focus_drift.py, smoke1/3 stored frames).

    Model per frame i (detector nm, relative to a reference frame): p_i = c + D * R(rot) M t_i * 1e-3 + v * time_i.
    Specimen drift (0.15-0.5 nm/s measured) adds a constant shift between the +-t frames of a pair that biases
    a pairwise D by ~ drift_shift / (2 t); fitting v removes it without extrapolating over amplitudes.
    ``dead_band_mrad`` shortens each |t| (effective tilt), 0 by default. Invalid registrations are dropped.
    Returns (D_nm, sigma_nm, v_nm_per_s, n_used); D is None if fewer than 4 valid frames."""
    use = [i for i, ok in enumerate(valid) if ok]
    if len(use) < 4:
        return None, None, None, len(use)
    a = np.radians(rot_deg)
    MR = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.asarray(M, float)
    rows, y = [], []
    for i in use:
        t = np.asarray(tilts_mrad[i], float)
        n = np.linalg.norm(t)
        te = t * max(n - dead_band_mrad, 0.0) / n if n > 0 else t
        g = MR @ te * 1e-3
        for k in range(2):
            rows.append([1.0 * (k == 0), 1.0 * (k == 1), g[k], times_s[i] * (k == 0), times_s[i] * (k == 1)])
            y.append(float(positions_nm[i][k]))
    X, y = np.array(rows), np.array(y)
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(np.sum((y - X @ sol) ** 2)) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    return float(sol[2]), float(np.sqrt(max(cov[2, 2], 0.0))), sol[3:5].tolist(), len(use)


def defocus_drift_fit_closure(positions_nm, tilts_mrad, times_s, use_mask, M, rot_deg=0.0, dead_band_mrad=0.0,
                              min_frames=6, rms_max_nm=0.25, max_res_nm=0.45,
                              D_t1_nm=None, D_t2_nm=None, d_pair_rel_max=0.25):
    """OLS drift-fit with physical residual and two-amplitude sanity closure for S7 rescue path (ADR 0014).

    Pure math (never reads pixels). Runs standard OLS on ``use_mask`` (typically frames with PSR >= 7.0 when
    fewer than ``min_frames`` passed ImageShiftEye's single-pair peak_ratio gate) and accepts iff:
      1) ``n_used >= min_frames`` (default 6 of 8),
      2) 2D RMS frame residual ``<= rms_max_nm`` (default 0.25 nm) AND max single-frame 2D residual
         ``<= max_res_nm`` (default 0.45 nm),
      3) When pairwise ``D_t1_nm`` and ``D_t2_nm`` are provided,
         ``|D_t1 - D_t2| / max(|D_t1|, |D_t2|, 1.0) <= d_pair_rel_max`` (default 0.25).
    Returns dict(ok, D_nm, sigma_nm, vel, n_used, rms_2d_nm, max_res_2d_nm, d_pair_rel, reason).
    """
    use = [i for i, ok in enumerate(use_mask) if ok]
    if len(use) < int(min_frames):
        return dict(ok=False, D_nm=None, sigma_nm=None, vel=None, n_used=len(use),
                    rms_2d_nm=None, max_res_2d_nm=None, d_pair_rel=None,
                    reason="too few frames (%d < %d)" % (len(use), int(min_frames)))
    a = np.radians(rot_deg)
    MR = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.asarray(M, float)
    rows, y = [], []
    for i in use:
        t = np.asarray(tilts_mrad[i], float)
        n = np.linalg.norm(t)
        te = t * max(n - dead_band_mrad, 0.0) / n if n > 0 else t
        g = MR @ te * 1e-3
        for k in range(2):
            rows.append([1.0 * (k == 0), 1.0 * (k == 1), g[k], times_s[i] * (k == 0), times_s[i] * (k == 1)])
            y.append(float(positions_nm[i][k]))
    X, y = np.array(rows), np.array(y)
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ sol
    r2d = np.hypot(res[0::2], res[1::2])
    rms_2d = float(np.sqrt(np.mean(r2d ** 2)))
    max_res = float(np.max(r2d))
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(np.sum(res ** 2)) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    D_nm = float(sol[2])
    sig_nm = float(np.sqrt(max(cov[2, 2], 0.0)))
    vel = sol[3:5].tolist()

    d_pair_rel = None
    pair_ok = True
    if D_t1_nm is not None and D_t2_nm is not None and np.isfinite(D_t1_nm) and np.isfinite(D_t2_nm):
        d_pair_rel = abs(float(D_t1_nm) - float(D_t2_nm)) / max(abs(float(D_t1_nm)), abs(float(D_t2_nm)), 1.0)
        pair_ok = bool(d_pair_rel <= float(d_pair_rel_max))

    reasons = []
    if rms_2d > float(rms_max_nm):
        reasons.append("rms_2d %.3f > %.3f nm" % (rms_2d, float(rms_max_nm)))
    if max_res > float(max_res_nm):
        reasons.append("max_res_2d %.3f > %.3f nm" % (max_res, float(max_res_nm)))
    if not pair_ok:
        reasons.append("D(t1)/D(t2) rel diff %.3f > %.3f" % (d_pair_rel, float(d_pair_rel_max)))
    ok = len(reasons) == 0 and np.isfinite(D_nm)
    return dict(ok=ok, D_nm=D_nm, sigma_nm=sig_nm, vel=vel, n_used=len(use),
                rms_2d_nm=rms_2d, max_res_2d_nm=max_res, d_pair_rel=d_pair_rel,
                reason="; ".join(reasons) if reasons else "ok")
