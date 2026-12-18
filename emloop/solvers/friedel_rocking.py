"""Model-free Friedel-pair beam-rocking fine solver and LOO jackknife verification (Tier 1).

Pure physics/math solver: takes numerical tracked-reflection features and beam-tilt
coordinates only (never sees pixels, crystal phase tables, or Fourier potentials |V_g|).

Physics
-------
For a crystal near a zone axis whose beam-frame offset is ``u = (u_x, u_y)`` (mrad,
x right, y up):

- Friedel pairs ``(+g, -g)`` sit symmetrically about the lattice origin ``o``:
  ``p_+ + p_- = 2 o``, ``g_mrad = (p_+ - p_-) / 2``.
- In reciprocal units ``g = g_mrad / (1000 * lam_nm)`` (1/nm), at beam tilt ``d_f``
  (plus residual beam tilt ``tau_mrad``), the excitation errors of ``+g`` and ``-g`` are:
      ``s_+(f) = -( g . (d_f + tau - u) * 1e-3 + 0.5 * lam_nm * |g|^2)``
      ``s_-(f) = -(-g . (d_f + tau - u) * 1e-3 + 0.5 * lam_nm * |g|^2)``
- Regardless of crystal phase or dynamical strength ``|V_g|``, Friedel mates ``+g`` and ``-g``
  share identical ``|V_g|`` and identical slab thickness ``t``. Under two-beam dynamical
  scattering,
      ``I_±(f) = A_p * |sin(pi * gamma_±(f) * t) / (pi * gamma_±(f) * t)|^2``,
      ``gamma_±(f) = sqrt(s_±(f)^2 + q_p^2 * (1 + i * kappa)^2)``,
  which reduces continuously to kinematical ``sinc(s_± * t)^2`` as ``q_p -> 0`` while
  capturing dynamical pendellösung broadening and extinction minima for strong scatterers
  without any phase or ``|V_g|`` lookup table. One shared amplitude ``A_p`` per Friedel
  pair is eliminated analytically via joint pair normalization, so Friedel symmetry
  ``I_+(u + delta) = I_-(u - delta)`` anchors ``u`` model-free.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from emloop.solvers.zone_planner import Kinematics

_DEFAULT_KIN = Kinematics()
_KAPPA = 0.08
_KAPPA_FAC2 = (1.0 + 1j * _KAPPA) ** 2
_Q_MAX_INV_NM = 0.06  # covers |V_g| up to ~29 V at 300 kV


@dataclass
class FriedelPair:
    """One matched Friedel pair (+g, -g) in the beam frame (mrad, y up)."""

    idx_pos: int
    idx_neg: int
    g_mrad: np.ndarray
    midpoint_mrad: np.ndarray
    support: int


@dataclass
class FriedelFit:
    """Result of model-free Friedel-pair rocking refinement and LOO verification."""

    ok: bool
    trusted: bool
    tilt_mrad: np.ndarray
    residual_ab_mrad: np.ndarray
    sigma_loo_mrad: float
    thickness_nm: float
    origin_mrad: np.ndarray
    n_pairs: int
    cond: float
    explained: float
    loss: float
    margin: float
    pairs: list[FriedelPair] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def _fail_fit(
    reason: str,
    *,
    origin_mrad=(0.0, 0.0),
    pairs: list[FriedelPair] | None = None,
    cond: float = float("inf"),
) -> FriedelFit:
    pair_list = list(pairs) if pairs is not None else []
    return FriedelFit(
        ok=False,
        trusted=False,
        tilt_mrad=np.full(2, np.nan, dtype=float),
        residual_ab_mrad=np.full(2, np.nan, dtype=float),
        sigma_loo_mrad=float("nan"),
        thickness_nm=float("nan"),
        origin_mrad=np.asarray(origin_mrad, dtype=float).reshape(2),
        n_pairs=len(pair_list),
        cond=float(cond),
        explained=0.0,
        loss=float("nan"),
        margin=float("nan"),
        pairs=pair_list,
        reasons=[reason],
    )


def _pair_cond(g_list: list[np.ndarray] | np.ndarray) -> float:
    """Condition number of the (P, 2) pair direction matrix G_xy (inf if < 2 pairs or rank < 2)."""
    if len(g_list) < 2:
        return float("inf")
    G = np.asarray(g_list, dtype=float).reshape(-1, 2)
    s = np.linalg.svd(G, compute_uv=False)
    if len(s) < 2 or s[1] <= 1e-12:
        return float("inf")
    return float(s[0] / s[1])


def _canonical_pair(
    idx_a: int,
    idx_b: int,
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    support: int,
) -> FriedelPair:
    g = 0.5 * (pos_a - pos_b)
    if g[0] < 0.0 or (abs(g[0]) < 1e-12 and g[1] < 0.0):
        idx_a, idx_b = idx_b, idx_a
        g = -g
    mid = 0.5 * (pos_a + pos_b)
    return FriedelPair(
        idx_pos=int(idx_a),
        idx_neg=int(idx_b),
        g_mrad=np.asarray(g, dtype=float),
        midpoint_mrad=np.asarray(mid, dtype=float),
        support=int(support),
    )


def _match_around_center(
    pos: np.ndarray,
    nd: np.ndarray,
    valid_idx: np.ndarray,
    center: np.ndarray,
    mid_tol_mrad: float,
    min_g_mrad: float,
    max_g_mrad: float,
) -> tuple[np.ndarray, list[FriedelPair], float]:
    """Unique 1-to-1 Friedel pairing around a fixed origin ``center``."""
    edges: list[tuple[float, int, int, int]] = []
    n_v = len(valid_idx)
    for a_i in range(n_v):
        i = int(valid_idx[a_i])
        for b_i in range(a_i + 1, n_v):
            j = int(valid_idx[b_i])
            mid = 0.5 * (pos[i] + pos[j])
            dist = float(math.hypot(mid[0] - center[0], mid[1] - center[1]))
            if dist > mid_tol_mrad:
                continue
            g_norm = 0.5 * float(math.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]))
            if not (min_g_mrad <= g_norm <= max_g_mrad):
                continue
            sup = int(min(nd[i], nd[j]))
            edges.append((dist, -sup, i, j))
    if not edges:
        return np.asarray(center, dtype=float).copy(), [], float("inf")
    edges.sort()
    used: set[int] = set()
    pairs: list[FriedelPair] = []
    for _, neg_sup, i, j in edges:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        pairs.append(_canonical_pair(i, j, pos[i], pos[j], -neg_sup))
    if not pairs:
        return np.asarray(center, dtype=float).copy(), [], float("inf")
    weights = np.array([max(p.support, 1) for p in pairs], dtype=float)
    mids = np.array([p.midpoint_mrad for p in pairs], dtype=float)
    refined_origin = (mids * weights[:, None]).sum(axis=0) / weights.sum()
    cond = _pair_cond([p.g_mrad for p in pairs])
    return refined_origin, pairs, cond


def find_friedel_pairs(
    pos_mrad,
    n_detected=None,
    origin_max_mrad: float = 6.0,
    mid_tol_mrad: float = 0.4,
    min_g_mrad: float = 5.0,
    max_g_mrad: float = 24.0,
    min_detected: int = 2,
) -> tuple[np.ndarray, list[FriedelPair], float]:
    """Find a unique, well-supported lattice origin and 1-to-1 Friedel pairs.

    Rejects competing inversion centres if another disjoint cluster (centered more than
    ``mid_tol_mrad`` away) achieves at least 85% of the best cluster's support.

    Returns ``(origin_mrad (2,), pairs, cond)``. When no unambiguous pairing is found,
    returns ``(zeros(2), [], inf)``.
    """
    pos = np.asarray(pos_mrad, dtype=float).reshape(-1, 2)
    K = len(pos)
    if K < 2:
        return np.zeros(2, dtype=float), [], float("inf")
    if n_detected is None:
        nd = np.full(K, max(int(min_detected), 2), dtype=int)
    else:
        nd = np.asarray(n_detected, dtype=int).reshape(-1)
        if len(nd) != K:
            raise ValueError(f"n_detected length ({len(nd)}) != pos_mrad length ({K})")

    valid_mask = np.isfinite(pos).all(axis=1) & (nd >= int(min_detected))
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) < 2:
        return np.zeros(2, dtype=float), [], float("inf")

    # Collect candidate edges whose midpoint lies within origin_max_mrad
    cand_edges: list[tuple[int, int, np.ndarray, float]] = []
    for a_i in range(len(valid_idx)):
        i = int(valid_idx[a_i])
        for b_i in range(a_i + 1, len(valid_idx)):
            j = int(valid_idx[b_i])
            mid = 0.5 * (pos[i] + pos[j])
            if math.hypot(mid[0], mid[1]) > origin_max_mrad:
                continue
            g_norm = 0.5 * math.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1])
            if min_g_mrad <= g_norm <= max_g_mrad:
                cand_edges.append((i, j, mid, g_norm))
    if not cand_edges:
        return np.zeros(2, dtype=float), [], float("inf")

    # Reflection sites away from the direct beam that should not sit directly on a fake inversion center
    site_pos = pos[valid_idx]
    nonzero_sites = site_pos[np.linalg.norm(site_pos, axis=1) >= max(1.0, 0.5 * min_g_mrad)]
    site_block_rad = max(2.0 * mid_tol_mrad, min(1.5, 0.35 * min_g_mrad))

    # Build deduplicated 1-to-1 clusters around every candidate midpoint
    clusters: dict[frozenset[tuple[int, int]], tuple[np.ndarray, list[FriedelPair], float, int]] = {}
    for _, _, center, _ in cand_edges:
        if len(nonzero_sites):
            min_d = float(np.min(np.linalg.norm(nonzero_sites - center[None, :], axis=1)))
            if min_d < site_block_rad:
                continue
        origin, pairs, cond = _match_around_center(
            pos, nd, valid_idx, center, mid_tol_mrad, min_g_mrad, max_g_mrad
        )
        if not pairs:
            continue
        if math.hypot(origin[0], origin[1]) > origin_max_mrad:
            continue
        if len(nonzero_sites):
            min_d = float(np.min(np.linalg.norm(nonzero_sites - origin[None, :], axis=1)))
            if min_d < site_block_rad:
                continue
        key = frozenset((min(p.idx_pos, p.idx_neg), max(p.idx_pos, p.idx_neg)) for p in pairs)
        support = int(sum(p.support for p in pairs))
        if key not in clusters or support > clusters[key][3]:
            clusters[key] = (origin, pairs, cond, support)

    if not clusters:
        return np.zeros(2, dtype=float), [], float("inf")

    # Prefer multi-pair clusters; keep 1-pair clusters only if no multi-pair cluster exists
    multi = {k: v for k, v in clusters.items() if len(k) >= 2}
    pool = multi if multi else clusters

    def _rank_key(item):
        key, (origin, pairs, cond, support) = item
        return (
            support,
            len(pairs),
            -min(cond, 1e6),
            -float(math.hypot(origin[0], origin[1])),
        )

    best_key, (best_origin, best_pairs, best_cond, best_support) = max(pool.items(), key=_rank_key)

    # Reject competing inversion centres with >= 85% support
    if len(best_key) >= 2:
        for key, (origin, pairs, cond, support) in multi.items():
            if key.issubset(best_key):
                continue
            origin_sep = math.hypot(origin[0] - best_origin[0], origin[1] - best_origin[1])
            if origin_sep > mid_tol_mrad and support >= 0.85 * best_support:
                return np.zeros(2, dtype=float), [], float("inf")

    best_pairs.sort(key=lambda p: (-p.support, float(np.linalg.norm(p.g_mrad))))
    return best_origin, best_pairs, best_cond


def zone_direction_specimen(
    tilt_mrad,
    alpha_deg: float,
    beta_deg: float,
    kin: Kinematics | None = None,
) -> np.ndarray:
    """Unit direction of the zone axis in the specimen frame from beam-frame tilt ``u`` (mrad)."""
    k = kin or _DEFAULT_KIN
    u = np.asarray(tilt_mrad, dtype=float).reshape(2)
    v = np.array([u[0] * 1e-3, u[1] * 1e-3, 1.0], dtype=float)
    v /= np.linalg.norm(v)
    return k.stage_rotation(float(alpha_deg), float(beta_deg)).T @ v


def stage_target(
    tilt_mrad,
    alpha_deg: float,
    beta_deg: float,
    kin: Kinematics | None = None,
) -> tuple[float, float] | None:
    """Absolute stage angles ``(alpha_deg, beta_deg)`` bringing the fitted zone onto the beam, or None."""
    k = kin or _DEFAULT_KIN
    return k.tilts_for(zone_direction_specimen(tilt_mrad, alpha_deg, beta_deg, k))


def _residual_ab(
    tilt_mrad: np.ndarray,
    alpha_deg: float,
    beta_deg: float,
    kin: Kinematics | None = None,
) -> np.ndarray:
    """Stage-angle delta ``(d_alpha, d_beta)`` in mrad to align the beam with the zone."""
    k = kin or _DEFAULT_KIN
    target = stage_target(tilt_mrad, alpha_deg, beta_deg, k)
    if target is not None:
        da = math.radians(target[0] - float(alpha_deg)) * 1e3
        db = math.radians(target[1] - float(beta_deg)) * 1e3
        return np.array([da, db], dtype=float)
    # Exact first-order tangent fallback near holder tilt limits
    cos_b = max(math.cos(math.radians(float(beta_deg))), 1e-6)
    return np.array([float(tilt_mrad[1]) / cos_b, -float(tilt_mrad[0])], dtype=float)


def _twobeam_profile(s: np.ndarray, t_nm: float, q2_p: np.ndarray) -> np.ndarray:
    """Unnormalized two-beam profile |sin(pi*gamma*t)/(pi*gamma*t)|^2 reducing to sinc(s*t)^2 at q2=0.

    ``s`` has shape ``(..., P, 2)`` and ``q2_p`` has shape ``(P,)`` (or broadcastable).
    """
    gam = np.sqrt(s * s + q2_p * _KAPPA_FAC2)
    z = math.pi * gam * t_nm
    small = np.abs(z) < 1e-7
    safe_z = np.where(small, 1.0, z)
    val = np.where(small, 1.0 - (z * z) / 6.0, np.sin(z) / safe_z)
    return np.abs(val) ** 2


def _normalize_pairs(arr: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Normalize weighted ``(F, P, 2)`` array to unit L2 norm per pair across (frames, +/-g)."""
    wa = w * arr
    denom = np.linalg.norm(wa, axis=(0, 2), keepdims=True)
    return wa / np.maximum(denom, 1e-12)


def _tilt_jacobian_min_sv(jac: np.ndarray) -> float:
    """Smallest singular value of the tilt Jacobian block projected orthogonal to nuisance columns."""
    J_u = jac[:, :2]
    if jac.shape[1] > 2:
        J_n = jac[:, 2:]
        # Project out nuisance directions (t, q2_p) via reduced SVD
        U_n, s_n, _ = np.linalg.svd(J_n, full_matrices=False)
        keep = s_n > 1e-10 * max(float(s_n[0]), 1.0)
        if np.any(keep):
            U_k = U_n[:, keep]
            J_eff = J_u - U_k @ (U_k.T @ J_u)
        else:
            J_eff = J_u
    else:
        J_eff = J_u
    sv = np.linalg.svd(J_eff, compute_uv=False)
    return float(sv[-1]) if len(sv) >= 2 else 0.0


def fit_friedel(
    pos_mrad,
    I,
    sigma_I,
    observable,
    tilt_mrad,
    lam_nm: float,
    tau_mrad=(0.0, 0.0),
    n_detected=None,
    origin_mrad=None,
    u_max_mrad: float = 15.0,
    t_bounds_nm=(3.0, 65.0),
    min_pairs: int = 2,
    max_cond: float = 3.0,
    max_sigma_loo_mrad: float = 1.0,
    max_loss: float = 0.08,
    min_explained: float = 0.70,
    alpha_deg: float = 0.0,
    beta_deg: float = 0.0,
    kin: Kinematics | None = None,
) -> FriedelFit:
    """Phase-independent, |V_g|-independent Friedel-pair rocking solver with LOO jackknife.

    Parameters
    ----------
    pos_mrad : array-like (K, 2)
        Reflection positions (mrad, beam frame, y up) at zero tilt.
    I : array-like (F, K)
        Observed reflection intensities per frame and reflection.
    sigma_I : array-like (F, K) or None
        1-sigma intensity uncertainties per frame and reflection (optional).
    observable : array-like (F, K) bool
        Mask of valid/observable entries.
    tilt_mrad : array-like (F, 2)
        Beam tilt of each frame in the beam frame (mrad, y up).
    lam_nm : float
        Electron wavelength in nm.
    tau_mrad : array-like (2,)
        Residual beam tilt offset (mrad).
    """
    lam = float(lam_nm)
    if not (math.isfinite(lam) and lam > 0.0):
        return _fail_fit("invalid electron wavelength lam_nm")

    pos = np.asarray(pos_mrad, dtype=float).reshape(-1, 2)
    K = len(pos)
    tilts = np.asarray(tilt_mrad, dtype=float).reshape(-1, 2)
    F = len(tilts)
    if F < 5:
        return _fail_fit(f"only {F} frames (need >= 5 for 2D tilt fit and LOO)")
    if not np.isfinite(tilts).all():
        return _fail_fit("non-finite beam tilts")
    tilt_sv = np.linalg.svd(tilts - tilts.mean(axis=0), compute_uv=False)
    if len(tilt_sv) < 2 or float(tilt_sv[1]) < 0.5:
        return _fail_fit("degenerate/1D beam-tilt scan (insufficient 2D tilt span)")

    I_arr = np.asarray(I, dtype=float).reshape(F, K)
    obs_arr = np.asarray(observable, dtype=bool).reshape(F, K) & np.isfinite(I_arr)
    if sigma_I is None:
        sig_arr = np.zeros((F, K), dtype=float)
    else:
        sig_raw = np.asarray(sigma_I, dtype=float)
        if sig_raw.ndim == 0:
            sig_arr = np.full((F, K), float(sig_raw), dtype=float)
        else:
            sig_arr = sig_raw.reshape(F, K)
        sig_arr = np.where(np.isfinite(sig_arr) & (sig_arr >= 0.0), sig_arr, 0.0)

    I_clean = np.where(obs_arr, np.maximum(I_arr, 0.0), 0.0)
    tau = np.asarray(tau_mrad, dtype=float).reshape(2)
    if not np.isfinite(tau).all():
        return _fail_fit("non-finite tau_mrad")

    if n_detected is None:
        nd = obs_arr.sum(axis=0).astype(int)
    else:
        nd = np.asarray(n_detected, dtype=int).reshape(-1)
        if len(nd) != K:
            return _fail_fit(f"n_detected length ({len(nd)}) != K ({K})")

    if origin_mrad is None:
        origin, pairs, cond = find_friedel_pairs(pos, n_detected=nd)
    else:
        origin_in = np.asarray(origin_mrad, dtype=float).reshape(2)
        if not np.isfinite(origin_in).all():
            return _fail_fit("non-finite origin_mrad")
        valid_idx = np.flatnonzero(np.isfinite(pos).all(axis=1) & (nd >= 2))
        origin, pairs, cond = _match_around_center(pos, nd, valid_idx, origin_in, 0.4, 5.0, 24.0)

    # Filter pairs to those with enough observable frames and nonzero signal on both mates
    usable_pairs: list[FriedelPair] = []
    for p in pairs:
        n_pos = int(obs_arr[:, p.idx_pos].sum())
        n_neg = int(obs_arr[:, p.idx_neg].sum())
        e_pair = float(np.sum(I_clean[:, p.idx_pos] ** 2) + np.sum(I_clean[:, p.idx_neg] ** 2))
        if n_pos >= 2 and n_neg >= 2 and (n_pos + n_neg) >= 5 and e_pair > 0.0:
            usable_pairs.append(p)
    pairs = usable_pairs
    cond = _pair_cond([p.g_mrad for p in pairs])

    if len(pairs) < int(min_pairs):
        return _fail_fit(
            f"only {len(pairs)} usable Friedel pairs (need >= {min_pairs})",
            origin_mrad=origin,
            pairs=pairs,
            cond=cond,
        )
    if not math.isfinite(cond):
        return _fail_fit(
            "Friedel pairs are collinear (rank < 2)",
            origin_mrad=origin,
            pairs=pairs,
            cond=cond,
        )

    P = len(pairs)
    g_p = np.array([p.g_mrad for p in pairs], dtype=float) / (1000.0 * lam)  # (P, 2) in 1/nm
    g2_p = np.sum(g_p * g_p, axis=1)  # (P,)
    curv = 0.5 * lam * g2_p[None, :]  # (1, P)

    # Assemble (F, P, 2) pair arrays
    obs_p = np.stack(
        [np.stack([I_clean[:, p.idx_pos], I_clean[:, p.idx_neg]], axis=-1) for p in pairs],
        axis=1,
    )
    mask_p = np.stack(
        [np.stack([obs_arr[:, p.idx_pos], obs_arr[:, p.idx_neg]], axis=-1) for p in pairs],
        axis=1,
    )
    sig_p = np.stack(
        [np.stack([sig_arr[:, p.idx_pos], sig_arr[:, p.idx_neg]], axis=-1) for p in pairs],
        axis=1,
    )

    # Per-pair noise-floored weights (uniform when sigma_I is uniform or zero)
    pair_peak = np.maximum(np.max(np.where(mask_p, obs_p, 0.0), axis=(0, 2), keepdims=True), 1e-12)
    floor_p = 0.05 * pair_peak
    w_p = np.where(mask_p, 1.0 / np.sqrt(sig_p * sig_p + floor_p * floor_p), 0.0)
    obs_norm = _normalize_pairs(obs_p, w_p)

    # Effective view tilts d_f + tau
    view = tilts + tau[None, :]  # (F, 2)
    gd0 = (view @ g_p.T) * 1e-3  # (F, P)

    t_lo, t_hi = float(t_bounds_nm[0]), float(t_bounds_nm[1])
    if not (0.0 < t_lo < t_hi):
        return _fail_fit("invalid t_bounds_nm", origin_mrad=origin, pairs=pairs, cond=cond)

    u_max = float(u_max_mrad)
    # ---- Vectorized coarse grid over (u_x, u_y) x t_starts with exact per-pair q2 profiling
    step = max(1.5, u_max / 7.5)
    lim_g = max(u_max - 1.0, 1.0)
    ax = np.arange(-lim_g, lim_g + 1e-9, step)
    if len(ax) == 0 or np.min(np.abs(ax)) > 0.5 * step:
        ax = np.sort(np.unique(np.append(ax, 0.0)))
    ux_g, uy_g = np.meshgrid(ax, ax, indexing="ij")
    pts = np.column_stack([ux_g.ravel(), uy_g.ravel()])
    pts = pts[np.linalg.norm(pts, axis=1) <= u_max + 1e-9]
    if len(pts) == 0:
        pts = np.zeros((1, 2), dtype=float)
    U = len(pts)

    t_starts = np.clip(np.array([6.0, 14.0, 28.0, 45.0], dtype=float), t_lo + 0.5, t_hi - 0.5)
    t_starts = np.unique(t_starts)
    q2_grid = np.array([0.0, 0.015 ** 2, 0.030 ** 2, 0.045 ** 2], dtype=float)

    gu = (pts @ g_p.T) * 1e-3  # (U, P)
    gd_grid = gd0[None, :, :] - gu[:, None, :]  # (U, F, P)
    s_grid = np.stack([-(gd_grid + curv[None, :, :]), -(-gd_grid + curv[None, :, :])], axis=-1)  # (U, F, P, 2)
    s2_grid = s_grid * s_grid

    best_cost_u = np.full(U, np.inf, dtype=float)
    best_t_u = np.full(U, float(t_starts[0]), dtype=float)
    best_q2_u = np.zeros((U, P), dtype=float)
    q2_by_tu = np.zeros((len(t_starts), U, P), dtype=float)
    q2_bcast = q2_grid[:, None, None, None, None] * _KAPPA_FAC2  # (Q, 1, 1, 1, 1)
    w_bcast = w_p[None, None, :, :, :]  # (1, 1, F, P, 2)
    obs_bcast = obs_norm[None, None, :, :, :]  # (1, 1, F, P, 2)

    for ti, t_val in enumerate(t_starts):
        gam = np.sqrt(s2_grid[None, ...] + q2_bcast)  # (Q, U, F, P, 2)
        z = math.pi * gam * float(t_val)
        small = np.abs(z) < 1e-7
        safe_z = np.where(small, 1.0, z)
        val = np.where(small, 1.0 - (z * z) / 6.0, np.sin(z) / safe_z)
        m = np.abs(val) ** 2
        wm = w_bcast * m
        denom = np.linalg.norm(wm, axis=(2, 4), keepdims=True)
        mn = wm / np.maximum(denom, 1e-12)
        err_qup = np.sum((mn - obs_bcast) ** 2, axis=(2, 4))  # (Q, U, P)
        qi = np.argmin(err_qup, axis=0)  # (U, P)
        q2_by_tu[ti] = q2_grid[qi]
        min_err_up = np.take_along_axis(err_qup, qi[None, :, :], axis=0)[0]  # (U, P)
        cost_u = np.sum(min_err_up, axis=1) / (2.0 * P)  # (U,)
        better = cost_u < best_cost_u
        best_cost_u = np.where(better, cost_u, best_cost_u)
        best_t_u = np.where(better, float(t_val), best_t_u)
        best_q2_u[better] = q2_by_tu[ti, better]

    # Choose top spatially distinct starts + thickness diversity at top candidate
    order = np.argsort(best_cost_u)
    starts: list[tuple[float, float, float, np.ndarray]] = []
    top_u_idx: int | None = None
    for idx in order:
        ux, uy = float(pts[idx, 0]), float(pts[idx, 1])
        if all(math.hypot(ux - s[0], uy - s[1]) > 2.5 for s in starts):
            if top_u_idx is None:
                top_u_idx = int(idx)
            starts.append((ux, uy, float(best_t_u[idx]), best_q2_u[idx].copy()))
        if len(starts) >= 6:
            break

    # Add alternative thickness starts at the best coarse spatial candidate using each t's own profiled q2
    if starts and top_u_idx is not None:
        top_ux, top_uy, top_t, top_q2 = starts[0]
        for ti, t_alt in enumerate(t_starts):
            if abs(float(t_alt) - top_t) > 1.0:
                starts.append((top_ux, top_uy, float(t_alt), q2_by_tu[ti, top_u_idx].copy()))
        # Also include a pure kinematical (q2 = 0) start at the best spatial candidate
        if np.any(top_q2 > 0.0):
            starts.append((top_ux, top_uy, top_t, np.zeros(P, dtype=float)))

    q2_max = _Q_MAX_INV_NM ** 2
    lo = np.r_[-u_max, -u_max, t_lo, np.zeros(P, dtype=float)]
    hi = np.r_[u_max, u_max, t_hi, np.full(P, q2_max, dtype=float)]
    x_scale = np.r_[1.0, 1.0, 5.0, np.full(P, 5e-4, dtype=float)]

    def _residual(x: np.ndarray, w_cur: np.ndarray, obs_n_cur: np.ndarray) -> np.ndarray:
        gd_r = gd0 - ((x[:2] @ g_p.T) * 1e-3)[None, :]
        s_r = np.stack([-(gd_r + curv), -(-gd_r + curv)], axis=-1)
        m_r = _twobeam_profile(s_r, float(x[2]), x[3:][None, :, None])
        mn_r = _normalize_pairs(m_r, w_cur)
        return (mn_r - obs_n_cur).ravel()

    sols = []
    for ux, uy, t0, q20 in starts:
        x0 = np.clip(np.r_[ux, uy, t0, q20], lo + 1e-9, hi - 1e-9)
        r = least_squares(
            _residual,
            x0,
            bounds=(lo, hi),
            args=(w_p, obs_norm),
            x_scale=x_scale,
            max_nfev=60,
        )
        sols.append(r)

    if not sols:
        return _fail_fit("optimization failed to produce any candidate", origin_mrad=origin, pairs=pairs, cond=cond)

    best = min(sols, key=lambda r: float(r.cost))
    # One-shot per-pair q2 re-profile at (u_hat, t_hat) to escape any single-pair pendellösung local minimum
    q2_fine = np.linspace(0.0, _Q_MAX_INV_NM, 25) ** 2
    gd_chk = gd0 - ((best.x[:2] @ g_p.T) * 1e-3)[None, :]
    s_chk = np.stack([-(gd_chk + curv), -(-gd_chk + curv)], axis=-1)  # (F, P, 2)
    gam_chk = np.sqrt((s_chk * s_chk)[None, ...] + q2_fine[:, None, None, None] * _KAPPA_FAC2)
    z_chk = math.pi * gam_chk * float(best.x[2])
    sm_chk = np.abs(z_chk) < 1e-7
    val_chk = np.where(sm_chk, 1.0 - (z_chk * z_chk) / 6.0, np.sin(z_chk) / np.where(sm_chk, 1.0, z_chk))
    wm_chk = w_p[None, ...] * (np.abs(val_chk) ** 2)
    mn_chk = wm_chk / np.maximum(np.linalg.norm(wm_chk, axis=(1, 3), keepdims=True), 1e-12)
    err_qp = np.sum((mn_chk - obs_norm[None, ...]) ** 2, axis=(1, 3))  # (Q, P)
    q2_reprof = q2_fine[np.argmin(err_qp, axis=0)]
    if float(np.sum(np.min(err_qp, axis=0))) * 0.5 < float(best.cost) - 1e-6:
        x_pol = np.clip(np.r_[best.x[:3], q2_reprof], lo + 1e-9, hi - 1e-9)
        r_pol = least_squares(
            _residual,
            x_pol,
            bounds=(lo, hi),
            args=(w_p, obs_norm),
            x_scale=x_scale,
            max_nfev=60,
        )
        if float(r_pol.cost) < float(best.cost):
            best = r_pol
            sols.append(r_pol)
    u_hat = best.x[:2].copy()
    t_hat = float(best.x[2])
    loss = float(best.cost) / float(P)

    # Compute explained fraction (weighted per-pair cosine squared)
    gd_b = gd0 - ((u_hat @ g_p.T) * 1e-3)[None, :]
    s_b = np.stack([-(gd_b + curv), -(-gd_b + curv)], axis=-1)
    m_b = _twobeam_profile(s_b, t_hat, best.x[3:][None, :, None])
    mn_b = _normalize_pairs(m_b, w_p)
    cos_p = np.sum(mn_b * obs_norm, axis=(0, 2))
    explained = float(np.mean(np.clip(cos_p, 0.0, 1.0) ** 2))

    # Rival local minimum margin (> 2.0 mrad away from best)
    rivals = [r for r in sols if float(np.linalg.norm(r.x[:2] - u_hat)) > 2.0]
    if rivals:
        rival_loss = min(float(r.cost) / float(P) for r in rivals)
        margin = float(rival_loss - loss)
    else:
        margin = float("inf")

    # Effective tilt Jacobian singular value (rejects flat or rank-deficient fits)
    min_jac_sv = _tilt_jacobian_min_sv(best.jac)

    # ---- Leave-one-frame-out (LOO) jackknife
    loo_u = []
    loo_failed = False
    max_loo_jump = 0.0
    x_best = np.clip(best.x, lo + 1e-9, hi - 1e-9)
    for f_out in range(F):
        w_loo = w_p.copy()
        w_loo[f_out] = 0.0
        # Ensure every pair retains positive weight after leaving frame f_out out
        pair_norm = np.linalg.norm(w_loo * obs_p, axis=(0, 2))
        if np.any(pair_norm <= 1e-12):
            loo_failed = True
            break
        obs_n_loo = _normalize_pairs(obs_p, w_loo)
        r_loo = least_squares(
            _residual,
            x_best,
            bounds=(lo, hi),
            args=(w_loo, obs_n_loo),
            x_scale=x_scale,
            max_nfev=45,
        )
        if not r_loo.success:
            loo_failed = True
            break
        jump = float(np.linalg.norm(r_loo.x[:2] - u_hat))
        if jump > max_loo_jump:
            max_loo_jump = jump
        loo_u.append(r_loo.x[:2].copy())

    if loo_failed or len(loo_u) != F:
        sigma_loo = float("inf")
    else:
        loo_arr = np.asarray(loo_u, dtype=float)
        sigma_loo = float(math.sqrt(0.15 ** 2 + (F - 1) * float(np.var(loo_arr, axis=0).sum())))

    # ---- Trust gates
    reasons: list[str] = []
    if not best.success:
        reasons.append("least-squares optimizer did not converge")
    if P < int(min_pairs):
        reasons.append(f"n_pairs {P} < {min_pairs}")
    if cond > float(max_cond):
        reasons.append(f"pair conditioning {cond:.2f} > {max_cond:.2f}")
    if float(np.linalg.norm(u_hat)) > u_max - 1.0:
        reasons.append(f"|u| {float(np.linalg.norm(u_hat)):.2f} mrad > {u_max - 1.0:.2f} mrad (near search boundary)")
    if not (t_lo + 0.2 < t_hat < t_hi - 0.2):
        reasons.append(f"thickness {t_hat:.2f} nm pinned to search bound ({t_lo:.1f}, {t_hi:.1f})")
    if loss > float(max_loss):
        reasons.append(f"loss {loss:.4f} > {max_loss:.4f}")
    if explained < float(min_explained):
        reasons.append(f"explained {explained:.3f} < {min_explained:.3f}")
    if math.isfinite(margin) and margin < 0.03:
        reasons.append(f"rival local minimum margin {margin:.4f} < 0.0300")
    if min_jac_sv < 0.005:
        reasons.append(f"flat or rank-deficient tilt Jacobian (min_sv={min_jac_sv:.5f})")
    if loo_failed:
        reasons.append("LOO jackknife refit failed")
    elif max_loo_jump > 1.5:
        reasons.append(f"LOO refit jumped {max_loo_jump:.2f} mrad > 1.50 mrad")
    if not math.isfinite(sigma_loo) or sigma_loo > float(max_sigma_loo_mrad):
        reasons.append(f"sigma_loo {sigma_loo:.3f} mrad > {max_sigma_loo_mrad:.3f} mrad")

    res_ab = _residual_ab(u_hat, alpha_deg, beta_deg, kin=kin)

    return FriedelFit(
        ok=bool(best.success),
        trusted=len(reasons) == 0,
        tilt_mrad=u_hat,
        residual_ab_mrad=res_ab,
        sigma_loo_mrad=sigma_loo,
        thickness_nm=t_hat,
        origin_mrad=origin,
        n_pairs=P,
        cond=cond,
        explained=explained,
        loss=loss,
        margin=margin,
        pairs=pairs,
        reasons=reasons,
    )


def cross_check(
    tier1: FriedelFit,
    tier2_tilt_mrad,
    tier2_trusted: bool,
    max_disagreement_mrad: float = 2.0,
) -> tuple[bool, str]:
    """Cross-check Tier 1 (model-free Friedel) against Tier 2 (phase-based) tilt estimate.

    When both Tier 1 and Tier 2 are trusted, requires ``|u_1 - u_2| <= max_disagreement_mrad``.
    """
    t1_ok = bool(tier1.trusted and np.isfinite(tier1.tilt_mrad).all())
    t2_ok = bool(tier2_trusted)
    if t2_ok:
        if tier2_tilt_mrad is None:
            return False, "Tier 2 marked trusted but tilt_mrad is None"
        u2 = np.asarray(tier2_tilt_mrad, dtype=float).reshape(-1)
        if len(u2) != 2 or not np.isfinite(u2).all():
            return False, "Tier 2 tilt_mrad is invalid or non-finite"
    else:
        u2 = None

    if t1_ok and t2_ok:
        diff = float(np.linalg.norm(np.asarray(tier1.tilt_mrad, dtype=float) - u2))
        if diff <= float(max_disagreement_mrad):
            return True, f"Tier 1 and Tier 2 agree ({diff:.2f} mrad <= {max_disagreement_mrad:.2f} mrad)"
        return False, f"Tier 1 vs Tier 2 disagreement {diff:.2f} mrad > {max_disagreement_mrad:.2f} mrad"
    if t1_ok:
        return True, "Tier 1 trusted (Tier 2 not trusted; no cross-conflict)"
    if t2_ok:
        return True, "Tier 2 trusted (Tier 1 not trusted; no cross-conflict)"
    return False, "neither Tier 1 nor Tier 2 is trusted"
