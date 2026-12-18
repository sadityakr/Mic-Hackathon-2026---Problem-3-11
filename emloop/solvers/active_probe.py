"""Active Optimal Experimental Design (OED) for beam-tilt probing & verification ring sizing.

Pure solver (zero image-processing imports, zero instrument/eye imports, zero specimen-name
branching). Operates directly on an ``OrientPosterior`` from ``emloop.solvers.bayes_orient``
and clips candidate beam tilts against the detector acceptance via ``emloop.solvers.tilt_series``.

Decision policy:
1. Multimodal posterior (>= 2 modes with weight > 0.05 disagreeing in zone tilt by > 2.0 mrad):
   Greedy submodular maximization of Expected Information Gain (Bhattacharyya/Jensen-Shannon
   mutual-information lower bound on the Gaussian mixture of predicted diffraction patterns).
2. Unimodal posterior with high tilt uncertainty (sigma_tilt_mrad > 1.0 mrad):
   Greedy D-optimal selection maximizing incremental log det(F_0 + F(delta)) of the 2x2
   beam-tilt Fisher information matrix using two-beam rocking-curve derivatives ds/du = -g.
3. Collinear / rank-1 tracks (unconstrained orthogonal tilt):
   Probes oriented along and perpendicular to the track vector, flagging ``needs_stereo=True``
   when only a single collinear reflection direction exists.
4. Already well-constrained (unimodal and sigma_tilt_mrad <= 1.0 mrad):
   Returns ``mode="none"`` with empty tilt list.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from emloop.solvers import tilt_series
from emloop.solvers.bayes_orient import (
    KAPPA,
    OrientMode,
    OrientPosterior,
    twobeam_intensity_np,
)
from emloop.solvers.scattering_lobato import sigma_rad_per_Vnm, wavelength_nm


@dataclass
class ProbePlan:
    """Active beam-tilt probe selection output."""

    mode: str                         # "eig_disambiguate", "d_optimal", "orthogonal_rocking", "none"
    tilts_mrad: np.ndarray            # (k, 2) selected beam tilts in beam frame (mrad)
    scores: np.ndarray                # (k,) incremental EIG (nats) or logdet gain per probe
    reason: str
    needs_stereo: bool = False


def verify_ring_radius_mrad(
    g_min_inv_nm: float,
    thickness_nm: float,
    lam_nm: float,
    r_min: float = 10.0,
    r_max: float = 22.0,
) -> float:
    """Thickness-adapted verification ring radius (mrad).

    Balances the Bragg angle ``theta_B = lam * g_min / 2`` with the relrod half-width
    ``1 / (2 * T * g_min)`` so both thick cubes (~10 mrad) and ultra-thin nanoprisms/particles
    (~15-19 mrad) cross the rocking-curve flank cleanly.
    """
    g = max(float(g_min_inv_nm), 0.5)
    t = max(float(thickness_nm), 2.0)
    lam = float(lam_nm)
    r = 1e3 * lam * g / 2.0 + 500.0 / (t * g)
    return float(np.clip(r, float(r_min), float(r_max)))


def _candidate_pool(
    existing_tilts: np.ndarray,
    origin_mrad: np.ndarray,
    motion: np.ndarray,
    acceptance_mrad: float,
    keep_radius_mrad: float,
    radii_mrad: Sequence[float] = (6.0, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0),
    n_az: int = 20,
    min_sep_mrad: float = 2.5,
    min_scale: float = 0.35,
    extra_centers: Sequence[np.ndarray] = (),
) -> np.ndarray:
    """Build a detector-clipped candidate pool of beam tilts avoiding ``existing_tilts``."""
    raw: list[np.ndarray] = []
    for idx, rad in enumerate(radii_mrad):
        phase = (idx % 2) * (math.pi / n_az)
        raw.append(tilt_series.ring(n_az, float(rad), centre_mrad=(0.0, 0.0), phase_rad=phase))
    for c in extra_centers:
        c_arr = np.asarray(c, dtype=float).reshape(2)
        if np.isfinite(c_arr).all() and float(np.linalg.norm(c_arr)) <= 28.0:
            raw.append(c_arr[None, :])
            raw.append(tilt_series.ring(8, 5.0, centre_mrad=c_arr))
            raw.append(tilt_series.ring(12, 10.0, centre_mrad=c_arr))
    pool = np.vstack(raw) if raw else np.zeros((0, 2), dtype=float)
    if len(pool) == 0:
        return pool

    try:
        clipped, _, kept = tilt_series.plan(
            pool, origin_mrad, motion, float(acceptance_mrad), float(keep_radius_mrad), min_scale=float(min_scale)
        )
        pool = clipped[kept]
    except ValueError:
        return np.zeros((0, 2), dtype=float)

    if len(pool) == 0:
        return pool

    # Remove near-duplicates inside pool and anything within min_sep_mrad of existing tilts
    exist = np.asarray(existing_tilts, dtype=float).reshape(-1, 2)
    if len(exist) > 0:
        d_ex = np.min(np.linalg.norm(pool[:, None, :] - exist[None, :, :], axis=2), axis=1)
        pool = pool[d_ex >= float(min_sep_mrad)]
    if len(pool) == 0:
        return pool

    # Deduplicate clipped rays that collapsed onto the acceptance boundary
    keep_idx: list[int] = []
    for i in range(len(pool)):
        if all(float(np.linalg.norm(pool[i] - pool[j])) >= 1.5 for j in keep_idx):
            keep_idx.append(i)
    return pool[keep_idx]


def _predict_mode_pattern_at_tilts(
    mode: OrientMode,
    tilts_mrad: np.ndarray,
    tau_mrad: np.ndarray,
    lam_nm: float,
    kv: float,
    r_min_mrad: float = 2.5,
    r_max_mrad: float = 26.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pos_mrad (N_ann, 2), I_pred (C, N_ann))`` for observable reflections of ``mode``."""
    ph = mode.phase_obj
    sig = float(sigma_rad_per_Vnm(kv))
    Gb = ph.G @ mode.R_b.T
    pos = Gb[:, :2] * (lam_nm * 1e3)
    rad = np.hypot(pos[:, 0], pos[:, 1])
    sel = (rad >= r_min_mrad) & (rad <= r_max_mrad)
    if not np.any(sel):
        return np.zeros((0, 2), dtype=float), np.zeros((len(tilts_mrad), 0), dtype=float)
    Gb_s = Gb[sel]
    g2_s = ph.g[sel] ** 2
    qr_s = sig * ph.absV[sel] / math.pi
    qi_s = KAPPA * qr_s
    d_eff = (tilts_mrad + tau_mrad[None, :]) * 1e-3
    s0 = -(Gb_s[:, 2] + 0.5 * lam_nm * g2_s)
    s = s0[None, :] - d_eff @ Gb_s[:, :2].T  # (C, N_ann)
    I_rel = twobeam_intensity_np(s, qr_s[None, :], qi_s[None, :], float(mode.thickness_nm))
    scale = mode.scale_a0 if (math.isfinite(mode.scale_a0) and mode.scale_a0 > 0.0) else 1.0
    return pos[sel], scale * I_rel


def _select_eig_disambiguate(
    active_modes: list[OrientMode],
    pool: np.ndarray,
    tau_mrad: np.ndarray,
    lam_nm: float,
    kv: float,
    n_probes: int,
    min_sep_mrad: float,
    rel_noise: float = 0.15,
    r_min_mrad: float = 2.5,
    r_max_mrad: float = 26.0,
) -> ProbePlan:
    """Greedy submodular EIG selection using the exact pairwise Bhattacharyya MI lower bound."""
    M = len(active_modes)
    C = len(pool)
    if C == 0 or M < 2:
        return ProbePlan("none", np.zeros((0, 2)), np.zeros(0), "no feasible candidate tilts")

    w = np.array([m.weight for m in active_modes], dtype=float)
    w /= max(float(w.sum()), 1e-12)

    # Predict per-mode spot positions and intensities across the candidate pool
    mode_pos: list[np.ndarray] = []
    mode_I: list[np.ndarray] = []
    for m in active_modes:
        p_m, I_m = _predict_mode_pattern_at_tilts(m, pool, tau_mrad, lam_nm, kv, r_min_mrad, r_max_mrad)
        mode_pos.append(p_m)
        mode_I.append(I_m)

    # Cluster spot positions across active modes into a shared detector-spot evaluation bank S_eval
    # Keep reflections that reach non-trivial intensity at least somewhere in the pool
    centers: list[np.ndarray] = []
    all_peaks = [float(np.max(Im)) for Im in mode_I if Im.size > 0]
    global_peak = max(all_peaks) if all_peaks else 1.0
    thresh_spot = 0.02 * global_peak
    merge_tol = 0.85  # mrad

    for p_m, I_m in zip(mode_pos, mode_I):
        if len(p_m) == 0:
            continue
        pmax = np.max(I_m, axis=0)
        for j in np.flatnonzero(pmax >= thresh_spot):
            pt = p_m[j]
            if not any(float(np.linalg.norm(pt - c)) <= merge_tol for c in centers):
                centers.append(pt.copy())

    if not centers:
        return ProbePlan("none", np.zeros((0, 2)), np.zeros(0), "no observable reflections across modes")

    S_pos = np.asarray(centers, dtype=float)  # (S, 2)
    S = len(S_pos)
    mu = np.zeros((M, C, S), dtype=float)
    for mi, (p_m, I_m) in enumerate(zip(mode_pos, mode_I)):
        if len(p_m) == 0:
            continue
        d2 = np.sum((p_m[:, None, :] - S_pos[None, :, :]) ** 2, axis=2)  # (N_m, S)
        nearest_s = np.argmin(d2, axis=1)
        min_d2 = d2[np.arange(len(p_m)), nearest_s]
        for j in np.flatnonzero(min_d2 <= (1.2 * merge_tol) ** 2):
            mu[mi, :, nearest_s[j]] += I_m[:, j]

    # Observation variance per (mode, candidate, spot)
    sigma_bg = 0.05 * global_peak + 1e-12
    var = sigma_bg * sigma_bg + (rel_noise * mu) ** 2  # (M, C, S)

    # Pairwise Bhattacharyya distance tensor B_cand (C, M, M)
    B_cand = np.zeros((C, M, M), dtype=float)
    for i in range(M):
        for j in range(i + 1, M):
            v_sum = var[i] + var[j]
            v_geo = np.sqrt(var[i] * var[j])
            term1 = ((mu[i] - mu[j]) ** 2) / (4.0 * v_sum)
            term2 = 0.5 * np.log(np.maximum(v_sum / (2.0 * np.maximum(v_geo, 1e-24)), 1.0))
            bij = np.sum(term1 + term2, axis=1)  # (C,)
            B_cand[:, i, j] = bij
            B_cand[:, j, i] = bij

    # Greedy submodular maximization of EIG(S) = -sum_i w_i log(sum_j w_j exp(-B_cum[i, j]))
    H_prior = float(-np.sum(w * np.log(np.maximum(w, 1e-30))))
    B_cum = np.zeros((M, M), dtype=float)
    avail = np.ones(C, dtype=bool)
    selected_idx: list[int] = []
    gains: list[float] = []

    def _mi_bound(B_mat: np.ndarray) -> float:
        # B_mat: (..., M, M)
        # sum_j w_j exp(-B_ij)
        inner = np.einsum("...ij,j->...i", np.exp(-np.minimum(B_mat, 60.0)), w)
        return -np.einsum("...i,i->...", np.log(np.maximum(inner, 1e-30)), w)

    cur_mi = float(_mi_bound(B_cum))
    for _ in range(int(n_probes)):
        cand_idx = np.flatnonzero(avail)
        if len(cand_idx) == 0:
            break
        B_try = B_cum[None, :, :] + B_cand[cand_idx]  # (Ca, M, M)
        mi_try = _mi_bound(B_try)
        inc = mi_try - cur_mi
        best_local = int(np.argmax(inc))
        best_gain = float(inc[best_local])
        if best_gain <= 1e-4:
            break
        pick = int(cand_idx[best_local])
        selected_idx.append(pick)
        gains.append(best_gain)
        B_cum = B_cum + B_cand[pick]
        cur_mi = float(mi_try[best_local])
        # Enforce minimum separation between selected probes
        d_sel = np.linalg.norm(pool - pool[pick][None, :], axis=1)
        avail &= d_sel >= float(min_sep_mrad)
        # Stop early once > 98% of prior entropy is resolved
        if H_prior > 1e-6 and cur_mi >= 0.98 * H_prior:
            break

    if not selected_idx:
        return ProbePlan("none", np.zeros((0, 2)), np.zeros(0), "modes indistinguishable in reachable tilt pool")

    return ProbePlan(
        mode="eig_disambiguate",
        tilts_mrad=pool[selected_idx].copy(),
        scores=np.asarray(gains, dtype=float),
        reason=f"disambiguate {M} posterior modes (H={H_prior:.2f} nats, EIG={cur_mi:.2f} nats)",
        needs_stereo=False,
    )


def _select_d_optimal(
    mode: OrientMode,
    pool: np.ndarray,
    tau_mrad: np.ndarray,
    lam_nm: float,
    kv: float,
    n_probes: int,
    min_sep_mrad: float,
    sigma_thresh_mrad: float,
    rel_noise: float = 0.12,
    r_min_mrad: float = 2.5,
    r_max_mrad: float = 26.0,
) -> ProbePlan:
    """Greedy D-optimal Fisher information probe selection maximizing log det(F_0 + F(delta))."""
    C = len(pool)
    if C == 0:
        return ProbePlan("none", np.zeros((0, 2)), np.zeros(0), "no feasible candidate tilts")

    ph = mode.phase_obj
    sig = float(sigma_rad_per_Vnm(kv))
    Gb = ph.G @ mode.R_b.T
    pos = Gb[:, :2] * (lam_nm * 1e3)
    rad = np.hypot(pos[:, 0], pos[:, 1])
    sel = (rad >= r_min_mrad) & (rad <= r_max_mrad)
    if not np.any(sel):
        return ProbePlan("none", np.zeros((0, 2)), np.zeros(0), "no observable reflections in annulus")

    Gb_s = Gb[sel]
    g_xy = Gb_s[:, :2]          # (N_ann, 2) 1/nm
    g2_s = ph.g[sel] ** 2
    qr_s = sig * ph.absV[sel] / math.pi
    qi_s = KAPPA * qr_s
    T_nm = float(mode.thickness_nm)
    scale = mode.scale_a0 if (math.isfinite(mode.scale_a0) and mode.scale_a0 > 0.0) else 1.0

    d_eff = (pool + tau_mrad[None, :]) * 1e-3  # (C, 2)
    s0 = -(Gb_s[:, 2] + 0.5 * lam_nm * g2_s)
    s = s0[None, :] - d_eff @ g_xy.T           # (C, N_ann)

    # Central finite difference for exact dI/ds
    ds = 1e-4
    I_mid = scale * twobeam_intensity_np(s, qr_s[None, :], qi_s[None, :], T_nm)
    I_hi = scale * twobeam_intensity_np(s + ds, qr_s[None, :], qi_s[None, :], T_nm)
    I_lo = scale * twobeam_intensity_np(s - ds, qr_s[None, :], qi_s[None, :], T_nm)
    dI_ds = (I_hi - I_lo) / (2.0 * ds)  # (C, N_ann)

    # ds / du = -g_xy * 1e-3 (u in mrad) -> dI / du = dI_ds * (-g_xy * 1e-3)
    # Fisher weight per reflection: w_h = 1 / (sigma_bg^2 + (rel_noise * I_mid)^2)
    peak_est = max(float(np.max(I_mid)), 1e-12)
    sigma_bg = 0.06 * peak_est
    inv_var = 1.0 / (sigma_bg * sigma_bg + (rel_noise * I_mid) ** 2)
    # Only count reflections that are actually detectable at this tilt (I_mid > 0.03 * peak_est)
    vis = I_mid >= 0.03 * peak_est
    w_eff = np.where(vis, inv_var * (dI_ds * dI_ds) * 1e-6, 0.0)  # (C, N_ann)

    # Per-candidate 2x2 Fisher matrix F_cand (C, 2, 2) in mrad^-2
    gg = g_xy[:, :, None] * g_xy[:, None, :]  # (N_ann, 2, 2)
    F_cand = np.einsum("cn,nij->cij", w_eff, gg)

    # Initial Fisher information from posterior 2x2 tilt covariance (mrad^2)
    cov_tilt = np.asarray(mode.cov_rad2[:2, :2], dtype=float) * 1e6
    if np.isfinite(cov_tilt).all():
        try:
            F_cur = np.linalg.inv(cov_tilt + 1e-4 * np.eye(2))
        except np.linalg.LinAlgError:
            F_cur = np.eye(2, dtype=float) * 0.05
    else:
        F_cur = np.eye(2, dtype=float) * 0.05

    avail = np.ones(C, dtype=bool)
    selected_idx: list[int] = []
    gains: list[float] = []

    def _logdet2(M2: np.ndarray) -> np.ndarray:
        det = M2[..., 0, 0] * M2[..., 1, 1] - M2[..., 0, 1] * M2[..., 1, 0]
        return np.log(np.maximum(det, 1e-24))

    cur_ld = float(_logdet2(F_cur))
    for _ in range(int(n_probes)):
        cand_idx = np.flatnonzero(avail)
        if len(cand_idx) == 0:
            break
        F_try = F_cur[None, :, :] + F_cand[cand_idx]
        ld_try = _logdet2(F_try)
        inc = ld_try - cur_ld
        best_local = int(np.argmax(inc))
        best_gain = float(inc[best_local])
        if best_gain <= 1e-4:
            break
        pick = int(cand_idx[best_local])
        selected_idx.append(pick)
        gains.append(best_gain)
        F_cur = F_cur + F_cand[pick]
        cur_ld = float(ld_try[best_local])
        d_sel = np.linalg.norm(pool - pool[pick][None, :], axis=1)
        avail &= d_sel >= float(min_sep_mrad)
        # Early stop if expected tilt sigma drops well below threshold
        try:
            sig_est = math.sqrt(max(0.5 * float(np.trace(np.linalg.inv(F_cur))), 0.0))
            if sig_est <= 0.45 * sigma_thresh_mrad:
                break
        except np.linalg.LinAlgError:
            pass

    if not selected_idx:
        return ProbePlan("none", np.zeros((0, 2)), np.zeros(0), "no informative tilts available")

    return ProbePlan(
        mode="d_optimal",
        tilts_mrad=pool[selected_idx].copy(),
        scores=np.asarray(gains, dtype=float),
        reason=f"D-optimal uncertainty reduction (sigma={mode.sigma_tilt_mrad:.2f} mrad > {sigma_thresh_mrad:.2f})",
        needs_stereo=False,
    )


def _select_orthogonal_rocking(
    posterior: OrientPosterior,
    existing_tilts: np.ndarray,
    origin_mrad: np.ndarray,
    motion: np.ndarray,
    acceptance_mrad: float,
    keep_radius_mrad: float,
    step_mrad: float = 12.0,
    min_scale: float = 0.3,
) -> ProbePlan:
    """Probes oriented along and perpendicular to a collinear track axis."""
    dirs = posterior.track_dirs
    if len(dirs) > 0:
        # Principal direction via SVD of track unit vectors
        _, _, Vt = np.linalg.svd(dirs, full_matrices=False)
        g_hat = Vt[0] / max(float(np.linalg.norm(Vt[0])), 1e-12)
    else:
        g_hat = np.array([1.0, 0.0], dtype=float)
    g_perp = np.array([-g_hat[1], g_hat[0]], dtype=float)

    raw = np.array(
        [
            step_mrad * g_perp,
            -step_mrad * g_perp,
            step_mrad * g_hat,
            -step_mrad * g_hat,
        ],
        dtype=float,
    )
    try:
        clipped, _, kept = tilt_series.plan(
            raw, origin_mrad, motion, float(acceptance_mrad), float(keep_radius_mrad), min_scale=float(min_scale)
        )
        tilts = clipped[kept]
    except ValueError:
        tilts = np.zeros((0, 2), dtype=float)

    exist = np.asarray(existing_tilts, dtype=float).reshape(-1, 2)
    if len(exist) > 0 and len(tilts) > 0:
        d_ex = np.min(np.linalg.norm(tilts[:, None, :] - exist[None, :, :], axis=2), axis=1)
        tilts = tilts[d_ex >= 2.0]

    needs_stereo = bool((posterior.track_cond > 10.0 or posterior.n_tracks <= 2) and not posterior.used_stereo_prior)
    return ProbePlan(
        mode="orthogonal_rocking",
        tilts_mrad=tilts,
        scores=np.ones(len(tilts), dtype=float),
        reason=f"collinear tracks (cond={posterior.track_cond:.1f}, n={posterior.n_tracks}); orthogonal rocking",
        needs_stereo=needs_stereo,
    )


def select_probes(
    posterior: OrientPosterior,
    existing_tilts: np.ndarray,
    origin_mrad: Sequence[float] = (0.0, 0.0),
    motion: np.ndarray | None = None,
    acceptance_mrad: float = 60.0,
    keep_radius_mrad: float = 23.0,
    *,
    tau_mrad: Sequence[float] = (0.0, 0.0),
    lam_nm: float | None = None,
    kv: float = 300.0,
    n_probes: int = 3,
    mode_weight_thresh: float = 0.05,
    mode_disagree_mrad: float = 2.0,
    sigma_thresh_mrad: float = 1.0,
    collinear_cond_thresh: float = 8.0,
    min_sep_mrad: float = 2.5,
) -> ProbePlan:
    """Select optimal follow-up beam-tilt probes given an ``OrientPosterior``.

    Parameters
    ----------
    posterior : OrientPosterior
        Current multi-phase orientation posterior.
    existing_tilts : (F, 2) array-like
        Already acquired beam tilts (mrad, beam frame).
    origin_mrad : (2,) array-like
        Pattern centre offset on the detector (mrad).
    motion : (2, 2) array-like, optional
        Detector pattern motion matrix ``B + G`` (defaults to ``I_2``).
    acceptance_mrad, keep_radius_mrad : float
        Detector clipping bounds passed directly to ``tilt_series.plan``.
    """
    if not posterior.ok or posterior.best is None:
        return ProbePlan("none", np.zeros((0, 2)), np.zeros(0), "posterior invalid", needs_stereo=False)

    lam = float(wavelength_nm(kv) if lam_nm is None else lam_nm)
    orig = np.asarray(origin_mrad, dtype=float).reshape(2)
    mot = np.eye(2, dtype=float) if motion is None else np.asarray(motion, dtype=float).reshape(2, 2)
    tau = np.asarray(tau_mrad, dtype=float).reshape(2)
    exist = np.asarray(existing_tilts, dtype=float).reshape(-1, 2)

    best = posterior.best

    # Identify active modes with weight > mode_weight_thresh that disagree in zone tilt > mode_disagree_mrad
    active = [m for m in posterior.modes if m.weight > float(mode_weight_thresh)]
    disagreeing = False
    if len(active) >= 2:
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                du = float(np.linalg.norm(active[i].nearest_u_mrad - active[j].nearest_u_mrad))
                if du > float(mode_disagree_mrad):
                    disagreeing = True
                    break
            if disagreeing:
                break

    # Case 3: Collinear / rank-1 tracks without stereo resolution
    is_collinear = (posterior.n_tracks < 2) or (not math.isfinite(posterior.track_cond)) or (posterior.track_cond > collinear_cond_thresh)
    if is_collinear and not posterior.used_stereo_prior:
        return _select_orthogonal_rocking(
            posterior, exist, orig, mot, acceptance_mrad, keep_radius_mrad
        )

    # Case 4: Already unimodal and well-constrained
    if not disagreeing and math.isfinite(best.sigma_tilt_mrad) and best.sigma_tilt_mrad <= float(sigma_thresh_mrad):
        return ProbePlan(
            mode="none",
            tilts_mrad=np.zeros((0, 2), dtype=float),
            scores=np.zeros(0, dtype=float),
            reason=f"posterior unimodal and well-constrained (sigma={best.sigma_tilt_mrad:.2f} mrad)",
            needs_stereo=False,
        )

    extra_centers = [m.nearest_u_mrad for m in active[:4]] if disagreeing else [best.nearest_u_mrad]
    pool = _candidate_pool(
        exist, orig, mot, acceptance_mrad, keep_radius_mrad,
        min_sep_mrad=min_sep_mrad, extra_centers=extra_centers,
    )

    # Case 1: Multimodal posterior -> EIG disambiguation
    if disagreeing:
        return _select_eig_disambiguate(
            active, pool, tau, lam, kv, n_probes=n_probes, min_sep_mrad=min_sep_mrad
        )

    # Case 2: Unimodal with high uncertainty -> D-optimal Fisher information
    return _select_d_optimal(
        best, pool, tau, lam, kv, n_probes=n_probes, min_sep_mrad=min_sep_mrad,
        sigma_thresh_mrad=sigma_thresh_mrad,
    )
