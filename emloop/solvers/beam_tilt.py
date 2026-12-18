"""Beam-tilt solvers (pure functions; never see pixels).

Physics (Koster & de Ruijter 1992; linear in this twin, Cs*tau^3 term kept for real columns):
an incident-beam tilt t (deflector frame, mrad) at effective defocus D (um) displaces the image by
``s = D * M @ t  [+ Cs * |t|^2 * M @ t]``  (nm; um * mrad = nm), with M the deflector -> detector map
(rotation/handedness, unit gain if the deflector is calibrated).  M is an instrument response from the
configuration (``beam_tilt -> image_shift_per_defocus``), not something an eye knows.

Two uses:
- *tilt pair* (known tilt change dt at fixed defocus): A = d s / d t = D * M  -> D (signed).  Height and focus.
- *defocus pair* (known defocus change dD at fixed tilt): s = dD * M @ tau_eff -> tau_eff.  Hidden beam tilt.
"""
from __future__ import annotations

import numpy as np


def fit_A(shifts_nm, dtilts_mrad, covs_nm2=None):
    """Least-squares A (2x2, nm/mrad) from image shifts s_i = A @ dt_i.  Returns (A, cov of vec(A) row-major)."""
    S = np.asarray(shifts_nm, float).reshape(-1, 2)
    T = np.asarray(dtilts_mrad, float).reshape(-1, 2)
    if covs_nm2 is None:
        w = np.ones(len(S))
    else:
        w = 1.0 / np.array([max(np.trace(np.asarray(c)) / 2, 1e-6) for c in covs_nm2])
    W = np.sqrt(w)[:, None]
    # solve rows of A independently: s_x = A[0] . t ; s_y = A[1] . t
    TT = T * W
    G = np.linalg.pinv(TT.T @ TT)
    A = np.vstack([G @ (TT.T @ (S[:, 0] * W[:, 0])), G @ (TT.T @ (S[:, 1] * W[:, 0]))])
    cov = np.kron(np.eye(2), G)          # rows independent; with w = 1/sigma^2 this is the LS covariance
    return A, cov


def defocus_from_A(A, M, sigma_A_nm_per_mrad=None):
    """Signed effective defocus D (um) from A = D*M, projected on the configured M.  Also returns the
    consistency residual (how far A is from a multiple of M; large -> wrong M, astigmatism or a bad eye)."""
    A = np.asarray(A, float)
    M = np.asarray(M, float)
    nM = float(np.sum(M * M))
    D = float(np.sum(A * M) / nM)
    resid = float(np.linalg.norm(A - D * M) / np.sqrt(nM))
    sig = float(sigma_A_nm_per_mrad) / np.sqrt(nM) if sigma_A_nm_per_mrad is not None else float("nan")
    return D, sig, resid


def tau_from_defocus_pair(shift_nm, d_defocus_um, M, D_ref_um=None, A_ref=None, cov_nm2=None):
    """Effective beam tilt tau_eff (mrad, deflector frame) from the image shift caused by a defocus change.

    s = dD * M @ tau  ->  tau = M^-1 s / dD.  If a measured A_ref = D_ref * M is available (same session,
    same magnification) it is used instead of the configured M (absorbs any gain error)."""
    s = np.asarray(shift_nm, float)
    Mx = np.asarray(A_ref, float) / D_ref_um if (A_ref is not None and D_ref_um) else np.asarray(M, float)
    tau = np.linalg.solve(Mx, s) / d_defocus_um
    if cov_nm2 is not None:
        Mi = np.linalg.inv(Mx) / d_defocus_um
        cov = Mi @ np.asarray(cov_nm2) @ Mi.T
    else:
        cov = np.full((2, 2), np.nan)
    return tau, cov


def null_action(current_btilt_mrad, tau_eff_mrad, gain=1.0):
    """Deflector setting that zeroes tau_eff = btilt - tau_hidden: new = current - gain * tau_eff."""
    return np.asarray(current_btilt_mrad, float) - gain * np.asarray(tau_eff_mrad, float)


def rot90_for_M(vec_nm, M):
    """Rotate a 2D detector vector by +-90 deg according to ``M``'s handedness so ``rot90(M[:,0]) == M[:,1]``."""
    v = np.asarray(vec_nm, float)
    sign = 1.0 if float(np.linalg.det(np.asarray(M, float))) >= 0.0 else -1.0
    return np.array([-sign * v[1], sign * v[0]], dtype=float)


def map_closure_valid(ax_nm, ay_nm, psr_x, psr_y, t_mrad, db_nom_um, M_exp,
                      psr_min=7.0, abs_tol_nm=2.0, rel_tol=0.025, db_rel_tol=0.20):
    """Physical orthogonality + defocus-scale closure for an S4 tilt triple ``(a_x, a_y)`` (ADR 0014).

    Accepts ``PSR >= psr_min`` pairs (even if ``ImageShiftEye``'s single-pair ``peak_ratio`` vetoed them)
    iff ``|rot90_M(a_x) - a_y| <= abs_tol_nm + rel_tol * 0.5*(|a_x| + |a_y|)`` AND the implied ``D_b``
    matches the sign of ``db_nom_um`` within ``db_rel_tol`` (default 20%).
    Returns ``(ok, info_dict)``.
    """
    ax = np.asarray(ax_nm, float)
    ay = np.asarray(ay_nm, float)
    M = np.asarray(M_exp, float)
    psr_ok = bool(float(psr_x) >= float(psr_min) and float(psr_y) >= float(psr_min))
    pred_ay = rot90_for_M(ax, M)
    err_nm = float(np.hypot(*(pred_ay - ay)))
    mean_mag = 0.5 * (float(np.hypot(*ax)) + float(np.hypot(*ay)))
    tol_nm = float(abs_tol_nm) + float(rel_tol) * mean_mag
    A = np.column_stack([ax, ay]) / float(t_mrad)
    mag = float(np.sqrt(abs(np.linalg.det(A))))
    s = float(np.sign(np.sum(A * M)) or 1.0)
    Db = s * mag
    db_nom = float(db_nom_um)
    db_rel_err = abs(Db - db_nom) / max(abs(db_nom), 1e-6)
    db_ok = bool((Db * db_nom > 0.0) and (db_rel_err <= float(db_rel_tol)))
    ok = bool(psr_ok and np.isfinite(err_nm) and (err_nm <= tol_nm) and db_ok)
    return ok, dict(
        ok=ok, psr_ok=psr_ok, err_nm=err_nm, tol_nm=tol_nm,
        D_b_um=Db, db_nom_um=db_nom, db_rel_err=db_rel_err, db_ok=db_ok,
    )


def defocus_repeat_agrees(shift_1x_nm, psr_1x, shift_2x_nm, psr_2x, psr_min=7.0, max_diff_nm=1.0):
    """Provisional S4 defocus-pair closure: 1x and 2x-exposure repeats must both have PSR >= psr_min
    and agree within ``max_diff_nm`` (ADR 0014). Returns ``(ok, diff_nm)``."""
    s1 = np.asarray(shift_1x_nm, float)
    s2 = np.asarray(shift_2x_nm, float)
    diff = float(np.hypot(*(s1 - s2)))
    ok = bool(
        float(psr_1x) >= float(psr_min)
        and float(psr_2x) >= float(psr_min)
        and np.isfinite(diff)
        and diff <= float(max_diff_nm)
    )
    return ok, diff


def scherzer_nm(cs_mm, wavelength_nm, k=1.2):
    """Scherzer defocus (negative = underfocus) from declared optics."""
    return -k * np.sqrt(cs_mm * 1e6 * wavelength_nm)
