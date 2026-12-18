"""GPU-accelerated Bayesian multi-phase crystal orientation & cold-start verification solver.

Pure physics & statistical inference (zero image-processing imports, zero instrument/eye imports,
zero specimen-name branching). Supports PyTorch CUDA acceleration with a transparent vectorized
NumPy CPU fallback.

Forward physics (beam frame, x right, y up, positions in mrad relative to transmitted beam):
    G_beam   = G @ R_b.T                              (1/nm, R_b = R_stage(alpha, beta) @ R_c)
    pos_pred = G_beam[:, :2] * (lam_nm * 1e3)         (mrad)
    s_{f,h}  = -(G_beam[h, 2] + ((d_f + tau) . G_beam[h, :2]) * 1e-3 + 0.5 * lam_nm * |G_h|^2)
    q_h      = (sigma * |V_h| / pi) * (1 + i * kappa), kappa = 0.08
    gamma    = sqrt(s^2 + q^2)
    I(s, T)  = |q_h * sin(pi * gamma * T) / gamma|^2

Using the exact real-arithmetic identity for b = 2 q_r q_i >= 0:
    a   = s^2 + q_r^2 - q_i^2,   r = sqrt(a^2 + b^2)
    g_r = sqrt(0.5 * (r + a)),   g_i = sqrt(0.5 * max(r - a, 0))
    I   = ((q_r^2 + q_i^2) / r) * (sin^2(pi * g_r * T) + sinh^2(pi * g_i * T))
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from emloop.solvers.scattering_lobato import (
    CompositePhase,
    PhaseData,
    load_phase,
    sigma_rad_per_Vnm,
    wavelength_nm,
)
from emloop.solvers.zone_planner import Kinematics, reachable_zones, zone_list

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

KAPPA = 0.08
DEFAULT_THICKNESS_GRID_NM: tuple[float, ...] = (4.0, 7.5, 13.0, 22.0, 36.0, 56.0)


# ------------------------------------------------------------------ dataclasses
@dataclass
class OrientMode:
    """One distinct posterior mode in SO(3) x Phase x Thickness."""

    phase: str
    phase_obj: PhaseData | CompositePhase
    R_b: np.ndarray                          # (3, 3) crystal -> beam frame
    R_c: np.ndarray                          # (3, 3) crystal -> specimen frame
    thickness_nm: float
    log_post: float
    weight: float
    cov_rad2: np.ndarray                     # (3, 3) beam-frame tangent-space covariance (rad^2)
    sigma_tilt_mrad: float                   # sqrt(trace(cov_rad2[:2, :2]) / 2) * 1e3
    explained: float                         # weighted rocking explained fraction on matched tracks
    pos_rms_mrad: float                      # RMS 2D detector position residual on matched tracks
    n_matched: int
    scale_a0: float                          # typical fitted intensity scale of matched tracks
    nearest_uvw: tuple[int, int, int]
    nearest_offset_mrad: float
    nearest_u_mrad: np.ndarray               # (2,) beam-frame zone tilt offset (mrad)
    matched_tracks: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))


@dataclass
class OrientPosterior:
    """Multi-phase Bayesian orientation posterior."""

    ok: bool
    modes: list[OrientMode]
    phase_probs: dict[str, float]
    origin_mrad: np.ndarray
    n_tracks: int
    track_cond: float
    track_dirs: np.ndarray                   # (K_valid, 2) unit directions of valid tracks
    used_stereo_prior: bool
    device: str
    seconds: float
    reason: str = ""

    @property
    def best(self) -> OrientMode | None:
        return self.modes[0] if self.modes else None

    @property
    def phase(self) -> str:
        return self.modes[0].phase if self.modes else ""

    @property
    def R_b(self) -> np.ndarray | None:
        return self.modes[0].R_b if self.modes else None

    @property
    def R_c(self) -> np.ndarray | None:
        return self.modes[0].R_c if self.modes else None

    @property
    def thickness_nm(self) -> float:
        return self.modes[0].thickness_nm if self.modes else float("nan")

    @property
    def cov_rad2(self) -> np.ndarray:
        return self.modes[0].cov_rad2 if self.modes else np.full((3, 3), np.nan)

    @property
    def sigma_tilt_mrad(self) -> float:
        return self.modes[0].sigma_tilt_mrad if self.modes else float("nan")


@dataclass
class ZoneTarget:
    """Posterior-selected reachable stage tilt target."""

    uvw: tuple[int, int, int]
    alpha_deg: float
    beta_deg: float
    dist_mrad: float
    prob_within_tol: float
    phase: str
    R_c: np.ndarray
    index_sum: int


@dataclass
class VerifyResult:
    """Independent cold-start Tier-2 verification result."""

    trusted: bool
    offset_mrad: float
    residual_ab_mrad: np.ndarray             # (2,) stage (d_alpha, d_beta) in mrad
    sigma_loo_mrad: float
    explained: float
    pos_rms_mrad: float
    margin: float
    n_tracks: int
    phase: str
    thickness_nm: float
    R_b: np.ndarray | None
    uvw: tuple[int, int, int] | None
    reasons: list[str]


# ------------------------------------------------------------------ SO(3) & lattice utilities
def expm_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues rotation matrix for rotation vector ``w`` (rad)."""
    w = np.asarray(w, dtype=float)
    th = float(np.linalg.norm(w))
    if th < 1e-14:
        return np.eye(3, dtype=float)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=float)
    return np.eye(3, dtype=float) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _expm_so3_batch(W: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues rotation matrices for ``W (B, 3)`` (rad) -> ``(B, 3, 3)``."""
    B = W.shape[0]
    th = np.linalg.norm(W, axis=1)  # (B,)
    safe = np.where(th > 1e-12, th, 1.0)
    k = W / safe[:, None]
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    K = np.zeros((B, 3, 3), dtype=float)
    K[:, 0, 1] = -kz
    K[:, 0, 2] = ky
    K[:, 1, 0] = kz
    K[:, 1, 2] = -kx
    K[:, 2, 0] = -ky
    K[:, 2, 1] = kx
    s = np.where(th > 1e-12, np.sin(th), 0.0)[:, None, None]
    c = np.where(th > 1e-12, 1.0 - np.cos(th), 0.0)[:, None, None]
    eye = np.broadcast_to(np.eye(3, dtype=float), (B, 3, 3))
    return eye + s * K + c * (K @ K)


def laue_distance_rad(R1: np.ndarray, R2: np.ndarray, ops: np.ndarray) -> float:
    """Minimum rotation angle (rad) between ``R1`` and ``R2 @ Q`` over proper Laue ops ``Q``."""
    D = R1.T @ R2
    traces = np.einsum("ij,nji->n", D, ops)
    c = float(np.clip(0.5 * (np.max(traces) - 1.0), -1.0, 1.0))
    return math.acos(c)


def _primary_lattice_A(phase: PhaseData | CompositePhase) -> np.ndarray:
    comps = getattr(phase, "phases", None) or getattr(phase, "components", None)
    if comps:
        return np.asarray(comps[0].A, dtype=float)
    return np.asarray(phase.A, dtype=float)


def _unique_direct_axes(phase: PhaseData | CompositePhase) -> np.ndarray:
    """Unit direct lattice axes (rows of primary A)."""
    A = _primary_lattice_A(phase)
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    return A / np.maximum(norms, 1e-12)


_ZONE_CACHE: dict[tuple[bytes, int], tuple[np.ndarray, np.ndarray]] = {}


def _cached_zone_list(A: np.ndarray, max_index: int = 3) -> tuple[np.ndarray, np.ndarray]:
    A_arr = np.ascontiguousarray(A, dtype=float)
    key = (A_arr.tobytes(), int(max_index))
    cached = _ZONE_CACHE.get(key)
    if cached is None:
        cached = zone_list(A_arr, max_index=int(max_index))
        _ZONE_CACHE[key] = cached
    return cached


def _nearest_zone_beam(R_b: np.ndarray, A: np.ndarray, max_index: int = 3) -> tuple[tuple[int, int, int], float, np.ndarray]:
    """Nearest low-index zone axis to beam +z in beam frame -> (uvw, offset_mrad, u_2d_mrad)."""
    uvw, d = _cached_zone_list(A, max_index=max_index)
    zb = d @ R_b.T
    sgn = np.where(zb[:, 2] >= 0.0, 1.0, -1.0)
    zb_pos = zb * sgn[:, None]
    best_idx = int(np.argmax(zb_pos[:, 2]))
    z = zb_pos[best_idx]
    theta_rad = math.acos(max(-1.0, min(1.0, float(z[2]))))
    offset_mrad = theta_rad * 1e3
    xy_norm = math.hypot(float(z[0]), float(z[1]))
    if xy_norm > 1e-12:
        u_2d = np.array([z[0], z[1]], dtype=float) * (offset_mrad / xy_norm)
    else:
        u_2d = np.zeros(2, dtype=float)
    u_int = tuple(int(round(x)) for x in (sgn[best_idx] * uvw[best_idx]))
    return (u_int[0], u_int[1], u_int[2]), float(offset_mrad), u_2d


# ------------------------------------------------------------------ shared two-beam physics core
def twobeam_intensity_np(
    s: np.ndarray,
    q_r: np.ndarray,
    q_i: np.ndarray,
    T: np.ndarray | float,
) -> np.ndarray:
    """Exact real-arithmetic two-beam intensity ``|q * sin(pi * gamma * T) / gamma|^2`` (NumPy)."""
    a = s * s + q_r * q_r - q_i * q_i
    b = 2.0 * q_r * q_i
    r = np.maximum(np.hypot(a, b), 1e-24)
    g_r = np.sqrt(np.maximum(0.5 * (r + a), 0.0))
    g_i = np.sqrt(np.maximum(0.5 * (r - a), 0.0))
    pi_T = math.pi * T
    sin_term = np.sin(pi_T * g_r)
    sinh_term = np.sinh(np.minimum(pi_T * g_i, 15.0))
    q2 = q_r * q_r + q_i * q_i
    return (q2 / r) * (sin_term * sin_term + sinh_term * sinh_term)


def twobeam_intensity_torch(
    s: "torch.Tensor",
    q_r: "torch.Tensor",
    q_i: "torch.Tensor",
    T: "torch.Tensor",
) -> "torch.Tensor":
    """Exact real-arithmetic two-beam intensity ``|q * sin(pi * gamma * T) / gamma|^2`` (PyTorch)."""
    a = s * s + (q_r * q_r - q_i * q_i)
    b = 2.0 * q_r * q_i
    r = torch.sqrt(a * a + b * b).clamp_min(1e-24)
    g_r = torch.sqrt((0.5 * (r + a)).clamp_min(0.0))
    g_i = torch.sqrt((0.5 * (r - a)).clamp_min(0.0))
    pi_T = math.pi * T
    sin_term = torch.sin(pi_T * g_r)
    sinh_term = torch.sinh((pi_T * g_i).clamp_max(15.0))
    q2 = q_r * q_r + q_i * q_i
    return (q2 / r) * (sin_term * sin_term + sinh_term * sinh_term)


def predict_tracks(
    phase: PhaseData | CompositePhase,
    R_b: np.ndarray,
    tilt_mrad: np.ndarray,
    thickness_nm: float,
    lam_nm: float | None = None,
    tau_mrad: Sequence[float] = (0.0, 0.0),
    kv: float = 300.0,
    kappa: float = KAPPA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict all reflection positions ``(N, 2)``, intensities ``(F, N)``, and ``s (F, N)``."""
    lam = float(wavelength_nm(kv) if lam_nm is None else lam_nm)
    sig = float(sigma_rad_per_Vnm(kv))
    R_b = np.asarray(R_b, dtype=float)
    d_eff = np.asarray(tilt_mrad, dtype=float).reshape(-1, 2) + np.asarray(tau_mrad, dtype=float).reshape(1, 2)
    Gb = phase.G @ R_b.T
    pos = Gb[:, :2] * (lam * 1e3)
    s0 = -(Gb[:, 2] + 0.5 * lam * (phase.g ** 2))
    s = s0[None, :] - (d_eff @ Gb[:, :2].T) * 1e-3
    q_r = (sig * phase.absV / math.pi)[None, :]
    q_i = kappa * q_r
    I_pred = twobeam_intensity_np(s, q_r, q_i, float(thickness_nm))
    return pos, I_pred, s


# ------------------------------------------------------------------ fundamental domain & phase cache
def _fibonacci_sphere(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast 3D cross product along last axis without numpy.cross moveaxis overhead."""
    return np.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _basis_from_z(z: np.ndarray) -> np.ndarray:
    """Vectorized right-handed rotation matrices ``R0 (M, 3, 3)`` whose 3rd row is ``z (M, 3)``."""
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    ref = np.where(np.abs(z[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    x = _cross3(ref, z)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    y = _cross3(z, x)
    return np.stack([x, y, z], axis=1)


def _fundamental_domain_directions(ops: np.ndarray, n_sphere: int) -> np.ndarray:
    """Reduce a Fibonacci sphere to the Laue fundamental domain under proper rotations ``ops``."""
    pts = _fibonacci_sphere(n_sphere)
    if len(ops) <= 1:
        return pts
    key_vec = np.array([0.4137, 0.6291, 0.6582], dtype=float)
    key_vec /= np.linalg.norm(key_vec)
    q_keys = np.einsum("lij,j->li", ops, key_vec)
    id_idx = int(np.argmax(np.einsum("lii->l", ops)))
    scores = pts @ q_keys.T
    max_sc = np.max(scores, axis=1)
    keep = scores[:, id_idx] >= max_sc - 1e-6
    return pts[keep]


@dataclass
class _PhaseCache:
    G: np.ndarray               # (N, 3) float64
    G_f32: np.ndarray           # (N, 3) float32
    g: np.ndarray               # (N,) float64
    g2: np.ndarray              # (N,) float64
    absV: np.ndarray            # (N,) float64
    ops: np.ndarray             # (L, 3, 3) float64
    A_primary: np.ndarray       # (3, 3) float64
    direct_axes: np.ndarray     # (3, 3) float64
    phase_id: np.ndarray        # (N,) int
    n_components: int
    n_shells_accept: int
    b_fd: np.ndarray            # (M_fd, 3)
    R0_fd: np.ndarray           # (M_fd, 3, 3)
    b_dot_G: np.ndarray         # (M_fd, N)
    shell_g: np.ndarray         # unique |g| shells (1/nm)
    torch_cache: dict[str, dict[str, "torch.Tensor"]] = field(default_factory=dict)


_PHASE_CACHE: dict[tuple[str, int, bytes], _PhaseCache] = {}


def _get_phase_cache(phase: PhaseData | CompositePhase, max_g_mrad: float = 26.0, lam_nm: float = 0.00196875) -> _PhaseCache:
    G = np.ascontiguousarray(phase.G, dtype=float)
    absV = np.ascontiguousarray(phase.absV, dtype=float)
    key = (phase.name, len(G), G[:4].tobytes() + absV[:4].tobytes())
    cached = _PHASE_CACHE.get(key)
    if cached is not None:
        return cached

    g = np.linalg.norm(G, axis=1)
    g2 = g * g
    ops = np.ascontiguousarray(phase.ops, dtype=float)
    A_primary = _primary_lattice_A(phase)
    direct_axes = _unique_direct_axes(phase)
    if isinstance(phase, CompositePhase) or hasattr(phase, "phase_id"):
        phase_id = np.asarray(getattr(phase, "phase_id"), dtype=int)
        n_components = int(np.max(phase_id)) + 1 if len(phase_id) else 1
    else:
        phase_id = np.zeros(len(G), dtype=int)
        n_components = 1

    g_lo = 2.5 / (lam_nm * 1e3)
    g_hi = max_g_mrad / (lam_nm * 1e3)
    sig_mask = (g >= g_lo) & (g <= g_hi) & (absV >= 0.25)
    g_sorted = np.sort(g[sig_mask])
    shells: list[float] = []
    for val in g_sorted:
        if not shells or abs(val - shells[-1]) > 0.012 * max(shells[-1], 1.0):
            shells.append(float(val))
    n_shells_accept = max(len(shells), 1)

    if len(ops) >= 12:
        n_sph = 7200
    elif len(ops) >= 6:
        n_sph = 5400
    else:
        n_sph = 2600
    b_fd = _fundamental_domain_directions(ops, n_sph)
    R0_fd = _basis_from_z(b_fd)
    b_dot_G = b_fd @ G.T

    # Unique |g| shells (1/nm) for fast Friedel origin validation
    g_s = np.sort(g)
    sh_list: list[float] = []
    for val in g_s:
        if not sh_list or abs(val - sh_list[-1]) > 0.008 * max(sh_list[-1], 1.0):
            sh_list.append(float(val))

    pc = _PhaseCache(
        G=G,
        G_f32=G.astype(np.float32),
        g=g,
        g2=g2,
        absV=absV,
        ops=ops,
        A_primary=A_primary,
        direct_axes=direct_axes,
        phase_id=phase_id,
        n_components=n_components,
        n_shells_accept=n_shells_accept,
        b_fd=b_fd,
        R0_fd=R0_fd,
        b_dot_G=b_dot_G,
        shell_g=np.asarray(sh_list, dtype=float),
    )
    _PHASE_CACHE[key] = pc
    return pc


def _get_torch_phase_tensors(pc: _PhaseCache, device_str: str, kv: float) -> dict[str, "torch.Tensor"]:
    ckey = f"{device_str}:{kv:.2f}"
    cached = pc.torch_cache.get(ckey)
    if cached is not None:
        return cached
    dev = torch.device(device_str)
    sig = float(sigma_rad_per_Vnm(kv))
    q_r = (sig * pc.absV / math.pi).astype(np.float32)
    q_i = (KAPPA * q_r).astype(np.float32)
    tdict = {
        "G": torch.as_tensor(pc.G_f32, device=dev),
        "g": torch.as_tensor(pc.g.astype(np.float32), device=dev),
        "g2": torch.as_tensor(pc.g2.astype(np.float32), device=dev),
        "q_r": torch.as_tensor(q_r, device=dev),
        "q_i": torch.as_tensor(q_i, device=dev),
        "direct_axes": torch.as_tensor(pc.direct_axes.astype(np.float32), device=dev),
        "phase_id": torch.as_tensor(pc.phase_id, device=dev, dtype=torch.long),
        "R0_fd": torch.as_tensor(pc.R0_fd.astype(np.float32), device=dev),
        "b_dot_G": torch.as_tensor(pc.b_dot_G.astype(np.float32), device=dev),
    }
    pc.torch_cache[ckey] = tdict
    return tdict


# ------------------------------------------------------------------ origin estimation
def _friedel_origin_candidates(
    pos: np.ndarray,
    weights: np.ndarray,
    shell_r_mrad: np.ndarray | None = None,
    max_mrad: float = 5.0,
    tol_mrad: float = 0.40,
    shell_tol_rel: float = 0.055,
) -> tuple[list[np.ndarray], bool]:
    """Estimate lattice origin from Friedel pairs.

    Returns ``(candidates, strong_friedel_hit)``. When ``strong_friedel_hit`` is True, the
    Friedel cluster is placed first so an accurate fit can short-circuit evaluating ``(0, 0)``.
    """
    zero = np.zeros(2, dtype=float)
    K = len(pos)
    if K < 2:
        return [zero], False
    order = np.argsort(-weights)[:24]
    P = pos[order]
    W = weights[order]
    mids: list[np.ndarray] = []
    ws: list[float] = []
    for i, j in itertools.combinations(range(len(P)), 2):
        p, q = P[i], P[j]
        if float(p @ q) >= 0.0:
            continue
        m = 0.5 * (p + q)
        if math.hypot(float(m[0]), float(m[1])) > max_mrad:
            continue
        r_half = 0.5 * float(np.linalg.norm(p - q))
        if r_half < 2.2:
            continue
        # Validate that half-separation matches a reflection shell of at least one candidate phase
        if shell_r_mrad is not None and len(shell_r_mrad) > 0:
            min_rel = float(np.min(np.abs(shell_r_mrad - r_half) / np.maximum(shell_r_mrad, 1e-6)))
            if min_rel > shell_tol_rel:
                continue
        mids.append(m)
        ws.append(float(min(W[i], W[j])))
    if not mids:
        return [zero], False
    M = np.asarray(mids, dtype=float)
    Wm = np.asarray(ws, dtype=float)
    dists = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=2)
    # Score clusters by count + log-weight so multiple concordant pairs beat a single bright false pair
    within = dists < tol_mrad
    cnts = np.sum(within, axis=1)
    w_sc = within @ np.log1p(Wm)
    sc = cnts * 3.0 + w_sc / max(float(np.max(w_sc)), 1e-6)
    best_i = int(np.argmax(sc))
    sel = within[best_i]
    n_pairs = int(np.sum(sel))
    o_f = (M[sel] * Wm[sel, None]).sum(axis=0) / max(float(Wm[sel].sum()), 1e-12)
    r_of = float(np.linalg.norm(o_f))
    if r_of <= 0.22:
        return [zero], False
    if n_pairs >= 2:
        # Strong concordant Friedel cluster: try o_f FIRST, keep zero as fallback
        return [o_f, zero], True
    if K <= 6:
        # Sparse pattern (e.g., 1 Friedel pair CNT or sparse Au): test both zero and o_f
        return [zero, o_f], False
    return [zero], False


# ------------------------------------------------------------------ candidate seeding
def _stereo_seeds(
    pc: _PhaseCache,
    axis_beam: np.ndarray,
    g_xy: np.ndarray,
    weights: np.ndarray,
    tol_g: float = 0.07,
    roll_step_deg: float = 2.0,
) -> np.ndarray:
    """Seed rotations aligning each crystal direct axis with ``±axis_beam`` and rolling around it."""
    ax = np.asarray(axis_beam, dtype=float)
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm < 1e-12:
        return np.zeros((0, 3, 3), dtype=float)
    ax = ax / ax_norm

    R_ax = _basis_from_z(ax[None, :])[0]
    n_roll = int(round(360.0 / roll_step_deg))
    psis = np.linspace(0.0, 2.0 * math.pi, n_roll, endpoint=False)
    cp, sp = np.cos(psis), np.sin(psis)
    Rz = np.zeros((n_roll, 3, 3), dtype=float)
    Rz[:, 0, 0] = cp
    Rz[:, 0, 1] = -sp
    Rz[:, 1, 0] = sp
    Rz[:, 1, 1] = cp
    Rz[:, 2, 2] = 1.0
    R_around = np.einsum("ji,njk,kl->nil", R_ax, Rz, R_ax)

    seeds: list[np.ndarray] = []
    seen_axes: list[np.ndarray] = []
    for e_c in pc.direct_axes:
        if any(abs(float(e_c @ s)) > 0.999 for s in seen_axes):
            continue
        seen_axes.append(e_c)
        for sgn in (1.0, -1.0):
            ec_s = sgn * e_c
            R_ec = _basis_from_z(ec_s[None, :])[0]
            R_base = R_ax.T @ R_ec
            seeds.append(R_around @ R_base)

    if not seeds:
        return np.zeros((0, 3, 3), dtype=float)
    return np.concatenate(seeds, axis=0)


def _dedup_rotations_torch(R_t: "torch.Tensor", bin_size: float = 0.035) -> "torch.Tensor":
    """Fast GPU spatial deduplication of near-identical candidate rotations (keeps first per bin)."""
    M = R_t.shape[0]
    if M <= 1:
        return R_t
    # Quantize first two rows (6 floats uniquely determine R in SO(3)) into an integer hash
    q = torch.round(R_t[:, :2, :].reshape(M, 6) / bin_size).to(torch.int64) + 128
    # Pack 6 small ints (in [0, 255]) into one int64 key
    keys = (
        (q[:, 0] << 40)
        | (q[:, 1] << 32)
        | (q[:, 2] << 24)
        | (q[:, 3] << 16)
        | (q[:, 4] << 8)
        | q[:, 5]
    )
    # Sort keys and keep first occurrence of each unique key
    s_keys, perm = torch.sort(keys)
    keep = torch.ones(M, device=R_t.device, dtype=torch.bool)
    keep[1:] = s_keys[1:] != s_keys[:-1]
    return R_t[perm[keep]]


def _dedup_rotations_np(R: np.ndarray, bin_size: float = 0.035) -> np.ndarray:
    """Fast CPU spatial deduplication of near-identical candidate rotations."""
    M = len(R)
    if M <= 1:
        return R
    q = np.round(R[:, :2, :].reshape(M, 6) / bin_size).astype(np.int64) + 128
    keys = (
        (q[:, 0] << 40)
        | (q[:, 1] << 32)
        | (q[:, 2] << 24)
        | (q[:, 3] << 16)
        | (q[:, 4] << 8)
        | q[:, 5]
    )
    _, first_idx = np.unique(keys, return_index=True)
    return R[first_idx]


def _quick_prefilter_2d_torch(
    R_t: "torch.Tensor",
    G_t: "torch.Tensor",
    pos_t: "torch.Tensor",
    scale: float,
    max_keep: int,
    tol_mrad: float = 1.6,
) -> "torch.Tensor":
    """Zero-copy GPU 2D spot-position prefilter returning top ``max_keep`` rotation matrices on GPU."""
    M = R_t.shape[0]
    if M <= max_keep:
        return R_t
    tol2 = float(tol_mrad * tol_mrad)
    scores = torch.empty(M, device=R_t.device, dtype=torch.float32)
    chunk = 4096
    with torch.no_grad():
        for s0 in range(0, M, chunk):
            s1 = min(s0 + chunk, M)
            pred = torch.matmul(R_t[s0:s1, :2, :], G_t.T) * scale
            dx = pred[:, 0:1, :] - pos_t[None, :, 0:1]
            dy = pred[:, 1:2, :] - pos_t[None, :, 1:2]
            d2 = torch.min(dx * dx + dy * dy, dim=2).values
            scores[s0:s1] = torch.sum(torch.clamp(1.0 - d2 / tol2, min=0.0), dim=1)
        top_idx = torch.topk(scores, k=max_keep, largest=True).indices
    return R_t[top_idx]


def _seed_candidates_torch(
    pc: _PhaseCache,
    g_xy: np.ndarray,
    g_z_est: np.ndarray,
    weights: np.ndarray,
    tilt_max_rad: float,
    lam_nm: float,
    device_str: str,
    kv: float,
    tol_g: float = 0.045,
    tol_ang_deg: float = 7.0,
    stereo_axis_prior: dict | None = None,
    max_total: int = 850,
) -> "torch.Tensor":
    """GPU-native dual (+ stereo) SO(3) seeding with zero unnecessary CPU-GPU roundtrips."""
    dev = torch.device(device_str)
    pt = _get_torch_phase_tensors(pc, device_str, kv)
    G_t = pt["G"]
    R0_t = pt["R0_fd"]
    bdotG_t = pt["b_dot_G"]

    K = len(g_xy)
    gn = np.linalg.norm(g_xy, axis=1)
    V = np.column_stack([g_xy, g_z_est])
    vn = np.linalg.norm(V, axis=1)
    order = np.argsort(-weights)
    scale = float(lam_nm * 1e3)
    pos_t = torch.as_tensor((g_xy * scale).astype(np.float32), device=dev)

    t_props: list["torch.Tensor"] = []

    # ---- Seed Path 1: Fast Kabsch pairs (tiny CPU work, single H2D upload)
    if K >= 2:
        top_idx = order[: min(K, 5)]
        kabsch_list: list[np.ndarray] = []
        for idx_i in range(len(top_idx)):
            i = int(top_idx[idx_i])
            for idx_j in range(idx_i + 1, len(top_idx)):
                j = int(top_idx[idx_j])
                v1, v2 = V[i], V[j]
                n1, n2 = vn[i], vn[j]
                if n1 < 1e-6 or n2 < 1e-6:
                    continue
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(v1 @ v2) / (n1 * n2)))))
                if ang < 12.0 or ang > 168.0:
                    continue
                c1 = np.flatnonzero(np.abs(pc.g - n1) <= tol_g * n1)
                c2 = np.flatnonzero(np.abs(pc.g - n2) <= tol_g * n2)
                if len(c1) == 0 or len(c2) == 0:
                    continue
                if len(c1) > 36:
                    c1 = c1[np.argsort(np.abs(pc.g[c1] - n1))[:36]]
                if len(c2) > 36:
                    c2 = c2[np.argsort(np.abs(pc.g[c2] - n2))[:36]]
                G1 = pc.G[c1] / pc.g[c1, None]
                G2 = pc.G[c2] / pc.g[c2, None]
                cos_mat = np.clip(G1 @ G2.T, -1.0, 1.0)
                ang_mat = np.degrees(np.arccos(cos_mat))
                pairs = np.argwhere(np.abs(ang_mat - ang) <= tol_ang_deg)
                if len(pairs) == 0:
                    continue
                if len(pairs) > 32:
                    err = np.abs(ang_mat[pairs[:, 0], pairs[:, 1]] - ang)
                    pairs = pairs[np.argsort(err)[:32]]
                e1_v = v1 / n1
                e3_v = _cross3(v1, v2)
                e3_n = float(np.linalg.norm(e3_v))
                if e3_n < 1e-8:
                    continue
                e3_v /= e3_n
                e2_v = _cross3(e3_v, e1_v)
                B_v = np.column_stack([e1_v, e2_v, e3_v])
                g1_u = G1[pairs[:, 0]]
                g2_u = G2[pairs[:, 1]]
                e3_g = _cross3(g1_u, g2_u)
                e3_gn = np.linalg.norm(e3_g, axis=1, keepdims=True)
                valid_p = e3_gn[:, 0] > 1e-6
                if not np.any(valid_p):
                    continue
                g1_u = g1_u[valid_p]
                e3_g = e3_g[valid_p] / e3_gn[valid_p]
                e2_g = _cross3(e3_g, g1_u)
                B_g = np.stack([g1_u, e2_g, e3_g], axis=2)
                kabsch_list.append(np.einsum("ij,pkj->pik", B_v, B_g))
        if kabsch_list:
            R_kab_t = torch.as_tensor(np.concatenate(kabsch_list, axis=0).astype(np.float32), device=dev)
            if R_kab_t.shape[0] > 220:
                R_kab_t = _quick_prefilter_2d_torch(R_kab_t, G_t, pos_t, scale, 200)
            t_props.append(R_kab_t)

    # ---- Seed Path 2: 100% GPU fundamental-domain SO(3) bank
    n_seed_tracks = min(K, 3)
    with torch.no_grad():
        for t_rank in range(n_seed_tracks):
            k = int(order[t_rank])
            gk = float(gn[k])
            if gk < 1e-6:
                continue
            sh_idx = np.flatnonzero(np.abs(pc.g - gk) <= tol_g * gk)
            if len(sh_idx) == 0:
                continue
            if len(sh_idx) > 36:
                sh_idx = sh_idx[np.argsort(np.abs(pc.g[sh_idx] - gk))[:36]]
            sh_t = torch.as_tensor(sh_idx, device=dev, dtype=torch.long)
            s_tol = max(0.24, gk * (tilt_max_rad + 0.045))
            gz_k = float(g_z_est[k])
            vz_sub = bdotG_t[:, sh_t]
            hits = torch.nonzero(torch.abs(vz_sub - gz_k) <= s_tol, as_tuple=False)
            if hits.shape[0] == 0:
                continue
            hit_m = hits[:, 0]
            hit_s = sh_t[hits[:, 1]]
            R0_h = R0_t[hit_m]
            G_h = G_t[hit_s]
            vx = torch.sum(R0_h[:, 0, :] * G_h, dim=1)
            vy = torch.sum(R0_h[:, 1, :] * G_h, dim=1)
            valid = (vx * vx + vy * vy) > (0.25 * gk * gk)
            R0_h = R0_h[valid]
            vx, vy = vx[valid], vy[valid]
            alpha_k = math.atan2(float(g_xy[k, 1]), float(g_xy[k, 0]))
            phi = alpha_k - torch.atan2(vy, vx)
            cp = torch.cos(phi)[:, None]
            sp = torch.sin(phi)[:, None]
            row0 = cp * R0_h[:, 0, :] - sp * R0_h[:, 1, :]
            row1 = sp * R0_h[:, 0, :] + cp * R0_h[:, 1, :]
            t_props.append(torch.stack([row0, row1, R0_h[:, 2, :]], dim=1))

    # ---- Seed Path 3: Stereo-aligned seeds
    if stereo_axis_prior is not None and "axis_beam" in stereo_axis_prior:
        R_st = _stereo_seeds(pc, stereo_axis_prior["axis_beam"], g_xy, weights, tol_g=tol_g)
        if len(R_st) > 0:
            t_props.append(torch.as_tensor(R_st.astype(np.float32), device=dev))

    if not t_props:
        return torch.empty((0, 3, 3), device=dev, dtype=torch.float32)
    R_all_t = _dedup_rotations_torch(torch.cat(t_props, dim=0), bin_size=0.035)
    if R_all_t.shape[0] > max_total:
        R_all_t = _quick_prefilter_2d_torch(R_all_t, G_t, pos_t, scale, max_total)
    return R_all_t


def _quick_prefilter_2d(
    R_all: np.ndarray,
    pc: _PhaseCache,
    g_xy: np.ndarray,
    lam_nm: float,
    max_keep: int = 900,
    tol_mrad: float = 1.6,
    device_str: str = "cpu",
    kv: float = 300.0,
) -> np.ndarray:
    """Ultra-fast 2D spot-position prefilter (runs on CUDA when available, BLAS matmul on CPU)."""
    M = len(R_all)
    if M <= max_keep:
        return R_all
    scale = float(lam_nm * 1e3)
    pos_obs = (g_xy * scale).astype(np.float32)
    tol2 = float(tol_mrad * tol_mrad)

    if device_str == "cuda" and _HAS_TORCH:
        dev = torch.device("cuda")
        G_t = _get_torch_phase_tensors(pc, "cuda", kv)["G"]  # (N, 3)
        pos_t = torch.as_tensor(pos_obs, device=dev)         # (K, 2)
        scores = torch.empty(M, device=dev, dtype=torch.float32)
        chunk = 2048
        with torch.no_grad():
            for s0 in range(0, M, chunk):
                s1 = min(s0 + chunk, M)
                Rc = torch.as_tensor(R_all[s0:s1, :2, :].astype(np.float32), device=dev)  # (C, 2, 3)
                # (C, 2, 3) @ (3, N) -> (C, 2, N)
                pred = torch.matmul(Rc, G_t.T) * scale
                dx = pred[:, 0:1, :] - pos_t[None, :, 0:1]  # (C, K, N)
                dy = pred[:, 1:2, :] - pos_t[None, :, 1:2]
                d2 = torch.min(dx * dx + dy * dy, dim=2).values  # (C, K)
                scores[s0:s1] = torch.sum(torch.clamp(1.0 - d2 / tol2, min=0.0), dim=1)
            top_idx = torch.topk(scores, k=max_keep, largest=True).indices.cpu().numpy()
        return R_all[top_idx]

    # Fast BLAS matmul path on CPU
    GT = pc.G_f32.T  # (3, N)
    scores_np = np.empty(M, dtype=np.float32)
    chunk = 512
    for s0 in range(0, M, chunk):
        s1 = min(s0 + chunk, M)
        Rc = R_all[s0:s1, :2, :].astype(np.float32)  # (C, 2, 3)
        pred = np.matmul(Rc, GT) * np.float32(scale)  # (C, 2, N)
        dx = pred[:, 0:1, :] - pos_obs[None, :, 0:1]
        dy = pred[:, 1:2, :] - pos_obs[None, :, 1:2]
        d2 = np.min(dx * dx + dy * dy, axis=2)
        scores_np[s0:s1] = np.sum(np.maximum(0.0, 1.0 - d2 / np.float32(tol2)), axis=1)
    top = np.argpartition(-scores_np, max_keep - 1)[:max_keep]
    return R_all[top]


def _seed_candidates_for_phase(
    pc: _PhaseCache,
    g_xy: np.ndarray,
    g_z_est: np.ndarray,
    weights: np.ndarray,
    tilt_max_rad: float,
    lam_nm: float,
    device_str: str = "cpu",
    kv: float = 300.0,
    tol_g: float = 0.045,
    tol_ang_deg: float = 7.0,
    stereo_axis_prior: dict | None = None,
    max_total: int = 850,
) -> np.ndarray:
    """Dual (+ stereo) SO(3) candidate seeding covering 100% of the fundamental domain."""
    K = len(g_xy)
    gn = np.linalg.norm(g_xy, axis=1)
    V = np.column_stack([g_xy, g_z_est])
    vn = np.linalg.norm(V, axis=1)
    order = np.argsort(-weights)

    proposals: list[np.ndarray] = []

    # ---- Seed Path 1: Fast Gram/Kabsch pairs from top tracks
    if K >= 2:
        top_idx = order[: min(K, 5)]
        kabsch_list: list[np.ndarray] = []
        for idx_i in range(len(top_idx)):
            i = int(top_idx[idx_i])
            for idx_j in range(idx_i + 1, len(top_idx)):
                j = int(top_idx[idx_j])
                v1, v2 = V[i], V[j]
                n1, n2 = vn[i], vn[j]
                if n1 < 1e-6 or n2 < 1e-6:
                    continue
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(v1 @ v2) / (n1 * n2)))))
                if ang < 12.0 or ang > 168.0:
                    continue
                c1 = np.flatnonzero(np.abs(pc.g - n1) <= tol_g * n1)
                c2 = np.flatnonzero(np.abs(pc.g - n2) <= tol_g * n2)
                if len(c1) == 0 or len(c2) == 0:
                    continue
                # Sort by closeness in |g| FIRST so exact shells are never dropped for stronger neighboring shells!
                if len(c1) > 36:
                    c1 = c1[np.argsort(np.abs(pc.g[c1] - n1))[:36]]
                if len(c2) > 36:
                    c2 = c2[np.argsort(np.abs(pc.g[c2] - n2))[:36]]
                G1 = pc.G[c1] / pc.g[c1, None]
                G2 = pc.G[c2] / pc.g[c2, None]
                cos_mat = np.clip(G1 @ G2.T, -1.0, 1.0)
                ang_mat = np.degrees(np.arccos(cos_mat))
                pairs = np.argwhere(np.abs(ang_mat - ang) <= tol_ang_deg)
                if len(pairs) == 0:
                    continue
                if len(pairs) > 32:
                    err = np.abs(ang_mat[pairs[:, 0], pairs[:, 1]] - ang)
                    pairs = pairs[np.argsort(err)[:32]]
                e1_v = v1 / n1
                e3_v = _cross3(v1, v2)
                e3_n = float(np.linalg.norm(e3_v))
                if e3_n < 1e-8:
                    continue
                e3_v /= e3_n
                e2_v = _cross3(e3_v, e1_v)
                B_v = np.column_stack([e1_v, e2_v, e3_v])

                g1_u = G1[pairs[:, 0]]
                g2_u = G2[pairs[:, 1]]
                e3_g = _cross3(g1_u, g2_u)
                e3_gn = np.linalg.norm(e3_g, axis=1, keepdims=True)
                valid_p = e3_gn[:, 0] > 1e-6
                if not np.any(valid_p):
                    continue
                g1_u = g1_u[valid_p]
                e3_g = e3_g[valid_p] / e3_gn[valid_p]
                e2_g = _cross3(e3_g, g1_u)
                B_g = np.stack([g1_u, e2_g, e3_g], axis=2)
                R_p = np.einsum("ij,pkj->pik", B_v, B_g)
                kabsch_list.append(R_p)
        if kabsch_list:
            R_kab = np.concatenate(kabsch_list, axis=0)
            if len(R_kab) > 220:
                R_kab = _quick_prefilter_2d(R_kab, pc, g_xy, lam_nm, max_keep=200, device_str=device_str, kv=kv)
            proposals.append(R_kab)

    # ---- Seed Path 2: Symmetry-reduced fundamental-domain SO(3) bank
    n_seed_tracks = min(K, 3)
    fd_list: list[np.ndarray] = []
    for t_rank in range(n_seed_tracks):
        k = int(order[t_rank])
        gk = gn[k]
        if gk < 1e-6:
            continue
        sh_idx = np.flatnonzero(np.abs(pc.g - gk) <= tol_g * gk)
        if len(sh_idx) == 0:
            continue
        # Sort by closeness in |g| FIRST (never drop exact high-multiplicity shells like FCC {420}!)
        if len(sh_idx) > 36:
            sh_idx = sh_idx[np.argsort(np.abs(pc.g[sh_idx] - gk))[:36]]
        s_tol = max(0.22, gk * (tilt_max_rad + 0.04))
        gz_k = g_z_est[k]
        vz_sub = pc.b_dot_G[:, sh_idx]
        hit_m, hit_s = np.nonzero(np.abs(vz_sub - gz_k) <= s_tol)
        if len(hit_m) == 0:
            hit_m, hit_s = np.nonzero(np.abs(vz_sub - gz_k) <= 2.0 * s_tol)
        if len(hit_m) == 0:
            continue
        R0_h = pc.R0_fd[hit_m]
        G_h = pc.G[sh_idx[hit_s]]
        vx = np.sum(R0_h[:, 0, :] * G_h, axis=1)
        vy = np.sum(R0_h[:, 1, :] * G_h, axis=1)
        r_xy = np.hypot(vx, vy)
        valid = r_xy > 0.5 * gk
        if not np.any(valid):
            continue
        R0_h = R0_h[valid]
        vx, vy = vx[valid], vy[valid]
        alpha_k = math.atan2(float(g_xy[k, 1]), float(g_xy[k, 0]))
        phi = alpha_k - np.arctan2(vy, vx)
        cp, sp = np.cos(phi), np.sin(phi)
        R_fd = np.empty_like(R0_h)
        R_fd[:, 0, :] = cp[:, None] * R0_h[:, 0, :] - sp[:, None] * R0_h[:, 1, :]
        R_fd[:, 1, :] = sp[:, None] * R0_h[:, 0, :] + cp[:, None] * R0_h[:, 1, :]
        R_fd[:, 2, :] = R0_h[:, 2, :]
        fd_list.append(R_fd)

    if fd_list:
        proposals.append(np.concatenate(fd_list, axis=0))

    # ---- Seed Path 3: Stereo-aligned seeds (if stereo_axis_prior is provided)
    if stereo_axis_prior is not None and "axis_beam" in stereo_axis_prior:
        R_st = _stereo_seeds(pc, stereo_axis_prior["axis_beam"], g_xy, weights, tol_g=tol_g)
        if len(R_st) > 0:
            proposals.append(R_st)

    if not proposals:
        return np.zeros((0, 3, 3), dtype=float)
    R_all = _dedup_rotations_np(np.concatenate(proposals, axis=0), bin_size=0.035)
    if len(R_all) > max_total:
        R_all = _quick_prefilter_2d(R_all, pc, g_xy, lam_nm, max_keep=max_total, device_str=device_str, kv=kv)
    return R_all


# ------------------------------------------------------------------ vectorized scoring (CUDA + CPU)
def _score_candidates_torch(
    R_cands: "np.ndarray | torch.Tensor",
    pc: _PhaseCache,
    pos_obs: np.ndarray,
    I_obs: np.ndarray,
    w_obs: np.ndarray,
    d_eff: np.ndarray,
    lam_nm: float,
    kv: float,
    T_grid: np.ndarray,
    device_str: str,
    stereo_axis_prior: dict | None,
    *,
    obs_gpu: dict[str, "torch.Tensor"] | None = None,
    pos_tol_mrad: float = 1.35,
    sigma_pos_mrad: float = 0.28,
    W_track: float = 24.0,
    sigma_log_a: float = 0.75,
    dark_snr_thresh: float = 6.0,
    sigma_typ: float = 1.0,
    r_min_mrad: float = 3.0,
    r_max_mrad: float = 26.0,
    bic_weight: float = 2.0,
    compute_dark_top: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched PyTorch CUDA lit + smooth-envelope + dark + BIC + stereo scoring over ``R_cands (M, 3, 3)``."""
    M = int(R_cands.shape[0])
    if M == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    dev = torch.device(device_str)
    pt = _get_torch_phase_tensors(pc, device_str, kv)
    G_t = pt["G"]
    g_t = pt["g"]
    g2_t = pt["g2"]
    qr_t = pt["q_r"]
    qi_t = pt["q_i"]
    pid_t = pt["phase_id"] if pc.n_components > 1 else None
    N = G_t.shape[0]
    F, K = I_obs.shape
    NT = len(T_grid)
    NT_ext = NT + 1

    if obs_gpu is not None:
        pos_t = obs_gpu["pos_t"]
        I_t = obs_gpu["I_t"]
        w2_t = obs_gpu["w2_t"]
        d_t = obs_gpu["d_t"]
        T_t = obs_gpu["T_t"]
        E_tot_t = obs_gpu["E_tot_t"]
        track_scale_t = obs_gpu["track_scale_t"]
    else:
        pos_t = torch.as_tensor(pos_obs.astype(np.float32), device=dev)
        I_t = torch.as_tensor(I_obs.astype(np.float32), device=dev)
        w_t = torch.as_tensor(w_obs.astype(np.float32), device=dev)
        w2_t = w_t * w_t
        d_t = torch.as_tensor((d_eff * 1e-3).astype(np.float32), device=dev)
        T_t = torch.as_tensor(T_grid.astype(np.float32), device=dev)
        E_tot_t = torch.sum(w2_t * I_t * I_t, dim=0)
        track_scale_t = torch.clamp(E_tot_t / W_track, min=1.0)
    R_all_t = R_cands if isinstance(R_cands, torch.Tensor) else torch.as_tensor(R_cands.astype(np.float32), device=dev)
    scale_mrad = float(lam_nm * 1e3)
    top_k_match = min(3, N)
    pos_tol2 = float(pos_tol_mrad * pos_tol_mrad)
    inv_2sig_pos2 = 0.5 / (sigma_pos_mrad * sigma_pos_mrad)
    inv_2sig_loga2 = 0.5 / (sigma_log_a * sigma_log_a)
    bic_pen = -0.5 * bic_weight * math.log(max(pc.n_shells_accept, 1))

    has_stereo = stereo_axis_prior is not None and "axis_beam" in stereo_axis_prior
    if has_stereo:
        ax_vec = np.asarray(stereo_axis_prior["axis_beam"], dtype=np.float32)
        ax_vec = ax_vec / max(float(np.linalg.norm(ax_vec)), 1e-12)
        ax_t = torch.as_tensor(ax_vec, device=dev)
        sig_st = max(float(stereo_axis_prior.get("sigma_rad", 0.10)), 1e-3)
        inv_sig_st2 = 1.0 / (sig_st * sig_st)
        daxes_t = pt["direct_axes"]

    lit_scores_T = torch.empty((M, NT_ext), device=dev, dtype=torch.float32)
    log_a0_out = torch.empty((M, NT_ext), device=dev, dtype=torch.float32)

    chunk = max(64, min(768 if dev.type == "cuda" else 256, int(350_000 / max(F * K * top_k_match, 1))))
    with torch.no_grad():
        for s0 in range(0, M, chunk):
            s1 = min(s0 + chunk, M)
            Rc = R_all_t[s0:s1]
            C = s1 - s0
            Gb = torch.matmul(Rc, G_t.T).transpose(1, 2)
            pos_pred = Gb[..., :2] * scale_mrad

            dx = pos_pred[:, None, :, 0] - pos_t[None, :, None, 0]
            dy = pos_pred[:, None, :, 1] - pos_t[None, :, None, 1]
            d2 = dx * dx + dy * dy

            top_d2, top_h = torch.topk(d2, k=top_k_match, dim=2, largest=False)
            in_tol = top_d2 <= pos_tol2

            flat_h = top_h.reshape(C, K * top_k_match)
            Gb_sel = torch.gather(Gb, 1, flat_h.unsqueeze(-1).expand(-1, -1, 3)).reshape(C, K, top_k_match, 3)
            g_sel = g_t[top_h]
            g2_sel = g2_t[top_h]
            qr_sel = qr_t[top_h]
            qi_sel = qi_t[top_h]

            s0_sel = -(Gb_sel[..., 2] + 0.5 * float(lam_nm) * g2_sel)
            dg = (
                d_t[None, :, None, None, 0] * Gb_sel[:, None, :, :, 0]
                + d_t[None, :, None, None, 1] * Gb_sel[:, None, :, :, 1]
            )
            s_sel = s0_sel[:, None, :, :] - dg  # (C, F, K, B)

            M_tb = twobeam_intensity_torch(
                s_sel[:, None, :, :, :],
                qr_sel[:, None, None, :, :],
                qi_sel[:, None, None, :, :],
                T_t[None, :, None, None, None],
            )
            # Smooth grid-tolerant Lorentzian envelope: width scales with |g| * sigma_grid
            q2_sel = qr_sel * qr_sel + qi_sel * qi_sel
            s_blur2 = (0.013 * g_sel) ** 2 + 0.038 * 0.038
            M_env = (q2_sel[:, None, :, :] / (s_sel * s_sel + q2_sel[:, None, :, :] + s_blur2[:, None, :, :])).unsqueeze(1)
            M_sel = torch.cat([M_tb, M_env], dim=1)

            w2_b = w2_t[None, None, :, :, None]
            I_b = I_t[None, None, :, :, None]
            num = torch.sum(w2_b * M_sel * I_b, dim=2)
            den = torch.sum(w2_b * M_sel * M_sel, dim=2)
            a_fit = torch.where(den > 1e-20, torch.clamp(num / den.clamp_min(1e-20), min=0.0), torch.zeros_like(num))
            e_gain = torch.minimum(torch.clamp(a_fit * num, min=0.0), E_tot_t[None, None, :, None])
            d_rock = 0.5 * e_gain / track_scale_t[None, None, :, None]

            cand_sc = d_rock - inv_2sig_pos2 * top_d2[:, None, :, :]
            cand_sc = torch.where(in_tol[:, None, :, :], cand_sc, torch.full_like(cand_sc, -1e9))
            best_sc_b, best_b_idx = torch.max(cand_sc, dim=3)
            best_a = torch.gather(a_fit, 3, best_b_idx.unsqueeze(-1)).squeeze(-1)
            best_ok = torch.gather(in_tol[:, None, :, :].expand(-1, NT_ext, -1, -1), 3, best_b_idx.unsqueeze(-1)).squeeze(-1)
            best_ok = best_ok & (best_a > 1e-12)

            log_a = torch.log(best_a.clamp_min(1e-12))
            w_ma = torch.where(best_ok & (best_sc_b > 1.5), torch.clamp(best_sc_b, min=0.1), torch.zeros_like(best_sc_b))
            w_ma_sum = torch.sum(w_ma, dim=2, keepdim=True)
            log_a0 = torch.where(
                w_ma_sum > 1e-6,
                torch.sum(w_ma * log_a, dim=2, keepdim=True) / w_ma_sum.clamp_min(1e-6),
                torch.zeros_like(w_ma_sum),
            )
            if pid_t is not None:
                best_h_T = torch.gather(top_h[:, None, :, :].expand(-1, NT_ext, -1, -1), 3, best_b_idx.unsqueeze(-1)).squeeze(-1)
                comp_k = pid_t[best_h_T]
                log_a0_eff = log_a0.expand(-1, -1, K).clone()
                comp_pen = torch.zeros((C, NT_ext), device=dev, dtype=torch.float32)
                for cid in range(pc.n_components):
                    cmask = best_ok & (comp_k == cid) & (best_sc_b > 1.5)
                    wc = torch.where(cmask, w_ma, torch.zeros_like(w_ma))
                    wc_s = torch.sum(wc, dim=2, keepdim=True)
                    la_c = torch.where(
                        wc_s > 1e-6,
                        torch.sum(wc * log_a, dim=2, keepdim=True) / wc_s.clamp_min(1e-6),
                        log_a0,
                    )
                    la_c_reg = 0.75 * la_c + 0.25 * log_a0
                    log_a0_eff = torch.where(comp_k == cid, la_c_reg.expand(-1, -1, K), log_a0_eff)
                    has_comp = torch.any(cmask, dim=2)
                    comp_pen = comp_pen + torch.where(has_comp, torch.zeros_like(comp_pen), torch.full_like(comp_pen, -4.0))
                diff_la = log_a - log_a0_eff
            else:
                comp_pen = torch.zeros((C, NT_ext), device=dev, dtype=torch.float32)
                diff_la = log_a - log_a0

            pen_amp = torch.clamp(inv_2sig_loga2 * diff_la * diff_la, max=8.0)
            score_in = torch.where(best_ok, best_sc_b - pen_amp - 2.0, torch.full_like(best_sc_b, -1e9))
            track_ll = torch.nn.functional.softplus(score_in)
            tot_lit = torch.sum(track_ll, dim=2) + comp_pen + bic_pen

            if has_stereo:
                ax_c = torch.matmul(Rc, daxes_t.T)
                cos_m = torch.max(torch.abs(torch.matmul(ax_t, ax_c)), dim=1).values
                lp_st = -inv_sig_st2 * (1.0 - cos_m.clamp(0.0, 1.0))
                tot_lit = tot_lit + lp_st[:, None]

            lit_scores_T[s0:s1] = tot_lit
            log_a0_out[s0:s1] = log_a0.squeeze(-1)

        # Rank by max of exact two-beam marginal and smooth envelope channel (so 1.0 deg grid offsets survive!)
        lit_tb_marg = torch.logsumexp(lit_scores_T[:, :NT], dim=1) - math.log(NT)
        lit_rank = torch.maximum(lit_tb_marg, lit_scores_T[:, NT] - 0.5)

        n_dark = min(M, compute_dark_top)
        if n_dark > 0:
            _, top_m = torch.topk(lit_rank, k=n_dark, largest=True)
            Rc_d = R_all_t[top_m]
            Gb_d = torch.matmul(Rc_d, G_t.T).transpose(1, 2)
            pos_d = Gb_d[..., :2] * scale_mrad
            rad_d = torch.sqrt(pos_d[..., 0] ** 2 + pos_d[..., 1] ** 2)
            in_ann = (rad_d >= r_min_mrad) & (rad_d <= r_max_mrad)

            dx_d = pos_d[:, :, None, 0] - pos_t[None, None, :, 0]
            dy_d = pos_d[:, :, None, 1] - pos_t[None, None, :, 1]
            near_obs = torch.min(dx_d * dx_d + dy_d * dy_d, dim=2).values <= (pos_tol_mrad * 1.25) ** 2
            dark_mask = in_ann & (~near_obs)

            s0_d = -(Gb_d[..., 2] + 0.5 * float(lam_nm) * g2_t[None, :])
            s_d = s0_d[:, None, :] - (
                d_t[None, :, None, 0] * Gb_d[:, None, :, 0] + d_t[None, :, None, 1] * Gb_d[:, None, :, 1]
            )

            I_peaks = np.max(I_obs, axis=0) if K > 0 else np.ones(1)
            I_peak_med = float(np.median(I_peaks))
            I_peak_min = float(np.min(I_peaks))
            if K <= 5:
                I_thresh_floor = max(dark_snr_thresh * sigma_typ, 0.15 * I_peak_med, 0.85 * I_peak_min)
            else:
                I_thresh_floor = max(dark_snr_thresh * sigma_typ, 0.10 * I_peak_med)
            a0_d = torch.exp(log_a0_out[top_m, :NT])
            M_d = twobeam_intensity_torch(
                s_d[:, None, :, :],
                qr_t[None, None, None, :],
                qi_t[None, None, None, :],
                T_t[None, :, None, None],
            )
            I_max_rel = torch.max(M_d, dim=2).values
            I_pred_max = a0_d[:, :, None] * I_max_rel
            excess = torch.clamp(I_pred_max / max(I_thresh_floor, 1e-12) - 1.0, min=0.0)
            pen_h = 2.2 * (excess * excess) / (excess * excess + 1.5)
            pen_h = torch.where(dark_mask[:, None, :], pen_h, torch.zeros_like(pen_h))
            dark_pen = torch.sum(pen_h, dim=2)

            lit_scores_T[top_m, :NT] = lit_scores_T[top_m, :NT] - dark_pen
            lit_scores_T[top_m, NT] = lit_scores_T[top_m, NT] - torch.min(dark_pen, dim=1).values
            if n_dark < M:
                mask_top = torch.zeros(M, device=dev, dtype=torch.bool)
                mask_top[top_m] = True
                med_dark = torch.median(torch.min(dark_pen, dim=1).values)
                lit_scores_T[~mask_top] -= med_dark

        log_post_tb = torch.logsumexp(lit_scores_T[:, :NT], dim=1) - math.log(NT)
        log_post = torch.maximum(log_post_tb, lit_scores_T[:, NT] - 0.5)
        best_T_idx = torch.argmax(lit_scores_T[:, :NT], dim=1)
        return log_post.cpu().numpy().astype(float), T_grid[best_T_idx.cpu().numpy()].astype(float)


def _score_candidates_np(
    R_cands: np.ndarray,
    pc: _PhaseCache,
    pos_obs: np.ndarray,
    I_obs: np.ndarray,
    w_obs: np.ndarray,
    d_eff: np.ndarray,
    lam_nm: float,
    kv: float,
    T_grid: np.ndarray,
    stereo_axis_prior: dict | None,
    *,
    pos_tol_mrad: float = 1.35,
    sigma_pos_mrad: float = 0.28,
    W_track: float = 24.0,
    sigma_log_a: float = 0.75,
    dark_snr_thresh: float = 6.0,
    sigma_typ: float = 1.0,
    r_min_mrad: float = 3.0,
    r_max_mrad: float = 26.0,
    bic_weight: float = 2.0,
    compute_dark_top: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy CPU fallback mirroring ``_score_candidates_torch``."""
    M = len(R_cands)
    if M == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    sig = float(sigma_rad_per_Vnm(kv))
    qr_all = (sig * pc.absV / math.pi).astype(np.float32)
    qi_all = (KAPPA * qr_all).astype(np.float32)
    GT = pc.G_f32.T  # (3, N)
    g_f = pc.g.astype(np.float32)
    g2_f = pc.g2.astype(np.float32)
    N = GT.shape[1]
    F, K = I_obs.shape
    NT = len(T_grid)
    NT_ext = NT + 1

    pos_f = pos_obs.astype(np.float32)
    I_f = I_obs.astype(np.float32)
    w2_f = (w_obs * w_obs).astype(np.float32)
    d_f = (d_eff * 1e-3).astype(np.float32)
    T_f = T_grid.astype(np.float32)

    E_tot = np.sum(w2_f * I_f * I_f, axis=0)
    track_scale = np.maximum(E_tot / W_track, 1.0)
    scale_mrad = np.float32(lam_nm * 1e3)
    top_k_match = min(2, N)
    pos_tol2 = np.float32(pos_tol_mrad * pos_tol_mrad)
    inv_2sig_pos2 = np.float32(0.5 / (sigma_pos_mrad * sigma_pos_mrad))
    inv_2sig_loga2 = np.float32(0.5 / (sigma_log_a * sigma_log_a))
    bic_pen = np.float32(-0.5 * bic_weight * math.log(max(pc.n_shells_accept, 1)))

    has_stereo = stereo_axis_prior is not None and "axis_beam" in stereo_axis_prior
    if has_stereo:
        ax_vec = np.asarray(stereo_axis_prior["axis_beam"], dtype=np.float32)
        ax_vec = ax_vec / max(float(np.linalg.norm(ax_vec)), 1e-12)
        sig_st = max(float(stereo_axis_prior.get("sigma_rad", 0.10)), 1e-3)
        inv_sig_st2 = np.float32(1.0 / (sig_st * sig_st))
        daxes_T = pc.direct_axes.astype(np.float32).T

    lit_scores_T = np.empty((M, NT_ext), dtype=np.float32)
    log_a0_out = np.empty((M, NT_ext), dtype=np.float32)

    chunk = 256
    for s0 in range(0, M, chunk):
        s1 = min(s0 + chunk, M)
        Rc = R_cands[s0:s1].astype(np.float32)
        C = s1 - s0
        Gb = np.matmul(Rc, GT).transpose(0, 2, 1)
        pos_pred = Gb[..., :2] * scale_mrad

        dx = pos_pred[:, None, :, 0] - pos_f[None, :, None, 0]
        dy = pos_pred[:, None, :, 1] - pos_f[None, :, None, 1]
        d2 = dx * dx + dy * dy

        if top_k_match < N:
            top_h = np.argpartition(d2, top_k_match - 1, axis=2)[:, :, :top_k_match]
        else:
            top_h = np.broadcast_to(np.arange(N)[None, None, :], (C, K, N))
        top_d2 = np.take_along_axis(d2, top_h, axis=2)
        in_tol = top_d2 <= pos_tol2

        c_idx = np.arange(C)[:, None, None]
        Gb_sel = Gb[c_idx, top_h]
        g_sel = g_f[top_h]
        g2_sel = g2_f[top_h]
        qr_sel = qr_all[top_h]
        qi_sel = qi_all[top_h]

        s0_sel = -(Gb_sel[..., 2] + np.float32(0.5 * lam_nm) * g2_sel)
        dg = (
            d_f[None, :, None, None, 0] * Gb_sel[:, None, :, :, 0]
            + d_f[None, :, None, None, 1] * Gb_sel[:, None, :, :, 1]
        )
        s_sel = s0_sel[:, None, :, :] - dg

        M_tb = twobeam_intensity_np(
            s_sel[:, None, :, :, :],
            qr_sel[:, None, None, :, :],
            qi_sel[:, None, None, :, :],
            T_f[None, :, None, None, None],
        )
        q2_sel = qr_sel * qr_sel + qi_sel * qi_sel
        s_blur2 = (np.float32(0.013) * g_sel) ** 2 + np.float32(0.038 * 0.038)
        M_env = (q2_sel[:, None, :, :] / (s_sel * s_sel + q2_sel[:, None, :, :] + s_blur2[:, None, :, :]))[:, None, :, :, :]
        M_sel = np.concatenate([M_tb, M_env], axis=1)

        w2_b = w2_f[None, None, :, :, None]
        I_b = I_f[None, None, :, :, None]
        num = np.sum(w2_b * M_sel * I_b, axis=2)
        den = np.sum(w2_b * M_sel * M_sel, axis=2)
        a_fit = np.where(den > 1e-20, np.maximum(num / np.maximum(den, 1e-20), 0.0), 0.0)
        e_gain = np.minimum(np.maximum(a_fit * num, 0.0), E_tot[None, None, :, None])
        d_rock = np.float32(0.5) * e_gain / track_scale[None, None, :, None]

        cand_sc = d_rock - inv_2sig_pos2 * top_d2[:, None, :, :]
        cand_sc = np.where(in_tol[:, None, :, :], cand_sc, np.float32(-1e9))
        best_b = np.argmax(cand_sc, axis=3)
        best_sc_b = np.take_along_axis(cand_sc, best_b[..., None], axis=3)[..., 0]
        best_a = np.take_along_axis(a_fit, best_b[..., None], axis=3)[..., 0]
        in_tol_T = np.broadcast_to(in_tol[:, None, :, :], (C, NT_ext, K, top_k_match))
        best_ok = np.take_along_axis(in_tol_T, best_b[..., None], axis=3)[..., 0] & (best_a > 1e-12)

        log_a = np.log(np.maximum(best_a, 1e-12))
        w_ma = np.where(best_ok & (best_sc_b > 1.5), np.maximum(best_sc_b, 0.1), 0.0)
        w_ma_sum = np.sum(w_ma, axis=2, keepdims=True)
        log_a0 = np.where(w_ma_sum > 1e-6, np.sum(w_ma * log_a, axis=2, keepdims=True) / np.maximum(w_ma_sum, 1e-6), 0.0)

        if pc.n_components > 1:
            top_h_T = np.broadcast_to(top_h[:, None, :, :], (C, NT_ext, K, top_k_match))
            best_h_T = np.take_along_axis(top_h_T, best_b[..., None], axis=3)[..., 0]
            comp_k = pc.phase_id[best_h_T]
            log_a0_eff = np.broadcast_to(log_a0, (C, NT_ext, K)).copy()
            comp_pen = np.zeros((C, NT_ext), dtype=np.float32)
            for cid in range(pc.n_components):
                cmask = best_ok & (comp_k == cid) & (best_sc_b > 1.5)
                wc = np.where(cmask, w_ma, 0.0)
                wc_s = np.sum(wc, axis=2, keepdims=True)
                la_c = np.where(wc_s > 1e-6, np.sum(wc * log_a, axis=2, keepdims=True) / np.maximum(wc_s, 1e-6), log_a0)
                la_c_reg = 0.75 * la_c + 0.25 * log_a0
                log_a0_eff = np.where(comp_k == cid, np.broadcast_to(la_c_reg, (C, NT_ext, K)), log_a0_eff)
                has_comp = np.any(cmask, axis=2)
                comp_pen += np.where(has_comp, 0.0, -4.0)
            diff_la = log_a - log_a0_eff
        else:
            comp_pen = np.zeros((C, NT_ext), dtype=np.float32)
            diff_la = log_a - log_a0

        pen_amp = np.minimum(inv_2sig_loga2 * diff_la * diff_la, np.float32(8.0))
        score_in = np.where(best_ok, best_sc_b - pen_amp - np.float32(2.0), np.float32(-1e9))
        track_ll = np.logaddexp(score_in, np.float32(0.0))
        tot_lit = np.sum(track_ll, axis=2) + comp_pen + bic_pen

        if has_stereo:
            ax_c = np.matmul(Rc, daxes_T)
            cos_m = np.max(np.abs(np.matmul(ax_vec, ax_c)), axis=1)
            lp_st = -inv_sig_st2 * (1.0 - np.clip(cos_m, 0.0, 1.0))
            tot_lit = tot_lit + lp_st[:, None]

        lit_scores_T[s0:s1] = tot_lit
        log_a0_out[s0:s1] = log_a0[..., 0]

    mx = np.max(lit_scores_T[:, :NT], axis=1, keepdims=True)
    lit_tb_marg = mx[:, 0] + np.log(np.sum(np.exp(lit_scores_T[:, :NT] - mx), axis=1)) - math.log(NT)
    lit_rank = np.maximum(lit_tb_marg, lit_scores_T[:, NT] - np.float32(0.5))

    n_dark = min(M, compute_dark_top)
    if n_dark > 0:
        top_m = np.argpartition(-lit_rank, n_dark - 1)[:n_dark] if n_dark < M else np.arange(M)
        Rc_d = R_cands[top_m].astype(np.float32)
        Gb_d = np.matmul(Rc_d, GT).transpose(0, 2, 1)
        pos_d = Gb_d[..., :2] * scale_mrad
        rad_d = np.hypot(pos_d[..., 0], pos_d[..., 1])
        in_ann = (rad_d >= r_min_mrad) & (rad_d <= r_max_mrad)

        dx_d = pos_d[:, :, None, 0] - pos_f[None, None, :, 0]
        dy_d = pos_d[:, :, None, 1] - pos_f[None, None, :, 1]
        near_obs = np.min(dx_d * dx_d + dy_d * dy_d, axis=2) <= (pos_tol_mrad * 1.25) ** 2
        dark_mask = in_ann & (~near_obs)

        s0_d = -(Gb_d[..., 2] + np.float32(0.5 * lam_nm) * g2_f[None, :])
        s_d = s0_d[:, None, :] - (
            d_f[None, :, None, 0] * Gb_d[:, None, :, 0] + d_f[None, :, None, 1] * Gb_d[:, None, :, 1]
        )

        I_peaks = np.max(I_obs, axis=0) if K > 0 else np.ones(1)
        I_peak_med = float(np.median(I_peaks))
        I_peak_min = float(np.min(I_peaks))
        if K <= 5:
            I_thresh_floor = max(dark_snr_thresh * sigma_typ, 0.15 * I_peak_med, 0.85 * I_peak_min)
        else:
            I_thresh_floor = max(dark_snr_thresh * sigma_typ, 0.10 * I_peak_med)
        a0_d = np.exp(log_a0_out[top_m, :NT])
        M_d = twobeam_intensity_np(
            s_d[:, None, :, :],
            qr_all[None, None, None, :],
            qi_all[None, None, None, :],
            T_f[None, :, None, None],
        )
        I_max_rel = np.max(M_d, axis=2)
        I_pred_max = a0_d[:, :, None] * I_max_rel
        excess = np.maximum(I_pred_max / max(I_thresh_floor, 1e-12) - 1.0, 0.0)
        pen_h = 2.2 * (excess * excess) / (excess * excess + 1.5)
        pen_h = np.where(dark_mask[:, None, :], pen_h, 0.0)
        dark_pen = np.sum(pen_h, axis=2)

        lit_scores_T[top_m, :NT] -= dark_pen
        lit_scores_T[top_m, NT] -= np.min(dark_pen, axis=1)
        if n_dark < M:
            mask_top = np.zeros(M, dtype=bool)
            mask_top[top_m] = True
            med_dark = float(np.median(np.min(dark_pen, axis=1)))
            lit_scores_T[~mask_top] -= np.float32(med_dark)

    mx2 = np.max(lit_scores_T[:, :NT], axis=1, keepdims=True)
    log_post_tb = mx2[:, 0] + np.log(np.sum(np.exp(lit_scores_T[:, :NT] - mx2), axis=1)) - math.log(NT)
    log_post = np.maximum(log_post_tb, lit_scores_T[:, NT] - np.float32(0.5))
    best_T_idx = np.argmax(lit_scores_T[:, :NT], axis=1)
    return log_post.astype(float), T_grid[best_T_idx].astype(float)


# ------------------------------------------------------------------ single-mode evaluation & fast batched LM refinement
def _eval_mode_exact(
    R_b: np.ndarray,
    T_nm: float,
    pc: _PhaseCache,
    pos_obs: np.ndarray,
    I_obs: np.ndarray,
    w_obs: np.ndarray,
    d_eff: np.ndarray,
    lam_nm: float,
    kv: float,
    stereo_axis_prior: dict | None,
    *,
    pos_tol_mrad: float = 1.35,
    sigma_pos_mrad: float = 0.28,
    W_track: float = 24.0,
    sigma_log_a: float = 0.75,
    dark_snr_thresh: float = 6.0,
    sigma_typ: float = 1.0,
    r_min_mrad: float = 3.0,
    r_max_mrad: float = 26.0,
    bic_weight: float = 2.0,
) -> dict:
    """Exact float64 evaluation of one ``(R_b, T_nm)`` mode (lit + dark + BIC + stereo + diagnostics)."""
    sig = float(sigma_rad_per_Vnm(kv))
    qr_all = sig * pc.absV / math.pi
    qi_all = KAPPA * qr_all
    F, K = I_obs.shape
    scale_mrad = lam_nm * 1e3

    Gb = pc.G @ R_b.T
    pos_pred = Gb[:, :2] * scale_mrad
    s0 = -(Gb[:, 2] + 0.5 * lam_nm * pc.g2)
    s_all = s0[None, :] - (d_eff * 1e-3) @ Gb[:, :2].T

    w2 = w_obs * w_obs
    E_tot = np.sum(w2 * I_obs * I_obs, axis=0)
    track_scale = np.maximum(E_tot / W_track, 1.0)
    inv_2sig_pos2 = 0.5 / (sigma_pos_mrad * sigma_pos_mrad)
    inv_2sig_loga2 = 0.5 / (sigma_log_a * sigma_log_a)

    matched_h = np.full(K, -1, dtype=int)
    matched_a = np.zeros(K, dtype=float)
    matched_d2 = np.full(K, np.inf, dtype=float)
    matched_sc = np.full(K, -1e9, dtype=float)
    matched_e_res = np.zeros(K, dtype=float)

    for k in range(K):
        d2_k = (pos_pred[:, 0] - pos_obs[k, 0]) ** 2 + (pos_pred[:, 1] - pos_obs[k, 1]) ** 2
        cands_h = np.flatnonzero(d2_k <= pos_tol_mrad * pos_tol_mrad)
        if len(cands_h) == 0:
            continue
        if len(cands_h) > 5:
            cands_h = cands_h[np.argsort(d2_k[cands_h])[:5]]
        M_k = twobeam_intensity_np(s_all[:, cands_h], qr_all[None, cands_h], qi_all[None, cands_h], T_nm)
        num = np.sum(w2[:, k : k + 1] * M_k * I_obs[:, k : k + 1], axis=0)
        den = np.sum(w2[:, k : k + 1] * M_k * M_k, axis=0)
        a_k = np.where(den > 1e-20, np.maximum(num / np.maximum(den, 1e-20), 0.0), 0.0)
        e_gain = np.minimum(np.maximum(a_k * num, 0.0), E_tot[k])
        sc = 0.5 * e_gain / track_scale[k] - inv_2sig_pos2 * d2_k[cands_h]
        bi = int(np.argmax(sc))
        if a_k[bi] > 1e-12:
            matched_h[k] = int(cands_h[bi])
            matched_a[k] = float(a_k[bi])
            matched_d2[k] = float(d2_k[cands_h[bi]])
            matched_sc[k] = float(sc[bi])
            res_k = w_obs[:, k] * (I_obs[:, k] - a_k[bi] * M_k[:, bi])
            matched_e_res[k] = float(np.sum(res_k * res_k))

    ok = matched_h >= 0
    log_a = np.log(np.maximum(matched_a, 1e-12))
    w_ma = np.where(ok & (matched_sc > 1.5), np.maximum(matched_sc, 0.1), 0.0)
    w_sum = float(np.sum(w_ma))
    log_a0 = float(np.sum(w_ma * log_a) / w_sum) if w_sum > 1e-6 else 0.0

    comp_pen = 0.0
    if pc.n_components > 1:
        log_a0_eff = np.full(K, log_a0, dtype=float)
        for cid in range(pc.n_components):
            cmask = ok & (matched_sc > 1.5) & (pc.phase_id[np.maximum(matched_h, 0)] == cid)
            if np.any(cmask):
                wc = w_ma[cmask]
                la_c = float(np.sum(wc * log_a[cmask]) / max(float(np.sum(wc)), 1e-6))
                log_a0_eff[cmask] = 0.75 * la_c + 0.25 * log_a0
            else:
                comp_pen -= 4.0
        diff_la = log_a - log_a0_eff
    else:
        diff_la = log_a - log_a0

    pen_amp = np.minimum(inv_2sig_loga2 * diff_la * diff_la, 8.0)
    score_in = np.where(ok, matched_sc - pen_amp - 2.0, -1e9)
    inlier = score_in > 0.0
    lit_ll = float(np.sum(np.logaddexp(score_in, 0.0)))

    rad_all = np.hypot(pos_pred[:, 0], pos_pred[:, 1])
    in_ann = (rad_all >= r_min_mrad) & (rad_all <= r_max_mrad)
    if K > 0:
        d2_obs = np.sum((pos_pred[:, None, :] - pos_obs[None, :, :]) ** 2, axis=2)
        near_obs = np.min(d2_obs, axis=1) <= (pos_tol_mrad * 1.25) ** 2
    else:
        near_obs = np.zeros(len(pos_pred), dtype=bool)
    dark_idx = np.flatnonzero(in_ann & (~near_obs))
    dark_pen = 0.0
    a0 = math.exp(min(max(log_a0, -30.0), 30.0))
    if len(dark_idx) > 0 and w_sum > 1e-6:
        M_d = twobeam_intensity_np(s_all[:, dark_idx], qr_all[None, dark_idx], qi_all[None, dark_idx], T_nm)
        I_pred_max = a0 * np.max(M_d, axis=0)
        I_peaks = np.max(I_obs, axis=0) if K > 0 else np.ones(1)
        I_peak_med = float(np.median(I_peaks))
        I_peak_min = float(np.min(I_peaks))
        if K <= 5:
            I_thresh_floor = max(dark_snr_thresh * sigma_typ, 0.15 * I_peak_med, 0.85 * I_peak_min)
        else:
            I_thresh_floor = max(dark_snr_thresh * sigma_typ, 0.10 * I_peak_med)
        excess = np.maximum(I_pred_max / max(I_thresh_floor, 1e-12) - 1.0, 0.0)
        dark_pen = float(np.sum(2.2 * (excess * excess) / (excess * excess + 1.5)))

    bic_pen = -0.5 * bic_weight * math.log(max(pc.n_shells_accept, 1))
    stereo_lp = 0.0
    if stereo_axis_prior is not None and "axis_beam" in stereo_axis_prior:
        ax = np.asarray(stereo_axis_prior["axis_beam"], dtype=float)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        sig_st = max(float(stereo_axis_prior.get("sigma_rad", 0.10)), 1e-3)
        cos_m = float(np.max(np.abs((pc.direct_axes @ R_b.T) @ ax)))
        stereo_lp = -(1.0 - min(max(cos_m, 0.0), 1.0)) / (sig_st * sig_st)

    log_post = lit_ll + comp_pen + bic_pen - dark_pen + stereo_lp

    use_m = inlier if np.any(inlier) else ok
    n_matched = int(np.sum(use_m))
    if n_matched > 0:
        tot_e = float(np.sum(E_tot[use_m]))
        res_e = float(np.sum(matched_e_res[use_m]))
        explained = max(0.0, 1.0 - res_e / max(tot_e, 1e-12))
        pos_rms = math.sqrt(float(np.mean(matched_d2[use_m])))
        matched_energy_frac = tot_e / max(float(np.sum(E_tot)), 1e-12)
        amp_mad = float(np.median(np.abs(diff_la[use_m])))
    else:
        explained = 0.0
        pos_rms = float("inf")
        matched_energy_frac = 0.0
        amp_mad = float("inf")

    return {
        "log_post": float(log_post),
        "matched_h": np.where(use_m, matched_h, -1),
        "n_matched": n_matched,
        "explained": float(explained),
        "pos_rms_mrad": float(pos_rms),
        "matched_energy_frac": float(matched_energy_frac),
        "scale_a0": float(a0),
        "dark_pen": float(dark_pen),
        "amp_mad": float(amp_mad),
    }


def _refine_mode_lm(
    R_b0: np.ndarray,
    T0_nm: float,
    pc: _PhaseCache,
    pos_obs: np.ndarray,
    I_obs: np.ndarray,
    w_obs: np.ndarray,
    d_eff: np.ndarray,
    lam_nm: float,
    kv: float,
    stereo_axis_prior: dict | None,
    *,
    device_str: str = "cpu",
    pos_tol_mrad: float = 1.35,
    sigma_pos_mrad: float = 0.28,
    T_bounds: tuple[float, float] = (2.5, 80.0),
    max_iter: int = 6,
    locked_h: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fast batched Levenberg-Marquardt Variable-Projection refinement of ``(w_x, w_y, w_z, log_T)``."""
    sig = float(sigma_rad_per_Vnm(kv))
    qr_all = sig * pc.absV / math.pi
    qi_all = KAPPA * qr_all
    scale_mrad = lam_nm * 1e3
    d_rad = d_eff * 1e-3

    # Fast initial reflection matching (avoids full _eval_mode_exact dark pass before snapping)
    if locked_h is None:
        Gb0 = pc.G @ R_b0.T
        pos0 = Gb0[:, :2] * scale_mrad
        s0_0 = -(Gb0[:, 2] + 0.5 * lam_nm * pc.g2)
        s_min0 = np.min(np.abs(s0_0[None, :] - d_rad @ Gb0[:, :2].T), axis=0)
        matched_h = np.full(len(pos_obs), -1, dtype=int)
        for k in range(len(pos_obs)):
            d2 = (pos0[:, 0] - pos_obs[k, 0]) ** 2 + (pos0[:, 1] - pos_obs[k, 1]) ** 2
            c = np.flatnonzero(d2 <= pos_tol_mrad * pos_tol_mrad)
            if len(c) > 0:
                matched_h[k] = int(c[np.argmin(s_min0[c] + 0.35 * np.sqrt(d2[c]))])
    else:
        matched_h = np.asarray(locked_h, dtype=int)

    use_k = np.flatnonzero(matched_h >= 0)
    if len(use_k) == 0:
        return R_b0.copy(), float(T0_nm), np.eye(3, dtype=float) * (0.05 ** 2), matched_h

    st_ax_beam = None
    st_e_c = None
    st_sig = 0.10
    if stereo_axis_prior is not None and "axis_beam" in stereo_axis_prior:
        ax = np.asarray(stereo_axis_prior["axis_beam"], dtype=float)
        ax_n = float(np.linalg.norm(ax))
        if ax_n > 1e-12:
            st_ax_beam = ax / ax_n
            st_sig = max(float(stereo_axis_prior.get("sigma_rad", 0.10)), 1e-3)
            dots = (pc.direct_axes @ R_b0.T) @ st_ax_beam
            best_a = int(np.argmax(np.abs(dots)))
            st_e_c = pc.direct_axes[best_a] * (1.0 if dots[best_a] >= 0.0 else -1.0)

    lo = np.array([-120.0, -120.0, -120.0, math.log(T_bounds[0])], dtype=float)
    hi = np.array([120.0, 120.0, 120.0, math.log(T_bounds[1])], dtype=float)
    f_scale = 2.5
    f_scale2 = f_scale * f_scale
    h_step = np.array([2e-3, 2e-3, 2e-3, 2e-3], dtype=float)

    def _run_lm(
        R_start: np.ndarray,
        T_start: float,
        h_sel: np.ndarray,
        k_sel: np.ndarray,
        n_it: int,
        fix_T: bool = False,
    ):
        G_uT = pc.G[h_sel].T       # (3, Ku)
        g2_u = pc.g2[h_sel]
        qr_u = qr_all[h_sel]
        qi_u = qi_all[h_sel]
        I_u = I_obs[:, k_sel]
        w_u = w_obs[:, k_sel]
        w2_u = w_u * w_u
        pos_u = pos_obs[k_sel]
        pos_wt = 1.0 / max(sigma_pos_mrad, 0.05)
        n_dim = 3 if fix_T else 4
        half_lam_g2 = 0.5 * lam_nm * g2_u[None, :]
        d0 = d_rad[None, :, None, 0]
        d1 = d_rad[None, :, None, 1]
        qr_b = qr_u[None, None, :]
        qi_b = qi_u[None, None, :]
        w2_b = w2_u[None, :, :]
        I_b = I_u[None, :, :]
        w_b = w_u[None, :, :]
        use_amp_reg = (len(k_sel) >= 2 and pc.n_components == 1)
        use_st = (st_ax_beam is not None and st_e_c is not None)

        def eval_batch(X: np.ndarray) -> np.ndarray:
            B = X.shape[0]
            Rb = _expm_so3_batch(X[:, :3] * 1e-3) @ R_start
            T = np.full((B, 1, 1), float(T_start)) if fix_T else np.exp(X[:, 3])[:, None, None]
            Gb = np.matmul(Rb, G_uT).transpose(0, 2, 1)
            s0 = -(Gb[..., 2] + half_lam_g2)
            s = s0[:, None, :] - (d0 * Gb[:, None, :, 0] + d1 * Gb[:, None, :, 1])
            M = twobeam_intensity_np(s, qr_b, qi_b, T)
            num = np.sum(w2_b * M * I_b, axis=1)
            den = np.sum(w2_b * M * M, axis=1)
            a = np.where(den > 1e-20, np.maximum(num / np.maximum(den, 1e-20), 0.0), 0.0)
            r_rock = (w_b * (I_b - a[:, None, :] * M)).reshape(B, -1)
            r_pos = ((Gb[..., :2] * scale_mrad - pos_u[None, :, :]) * pos_wt).reshape(B, -1)
            if not use_amp_reg and not use_st:
                return np.concatenate((r_rock, r_pos), axis=1)
            parts = [r_rock, r_pos]
            if use_amp_reg:
                la = np.log(np.maximum(a, 1e-12))
                la_mean = np.mean(la, axis=1, keepdims=True)
                parts.append(np.clip((la - la_mean) / 0.75, -3.5, 3.5))
            if use_st:
                e_b = Rb @ st_e_c
                parts.append(_cross3(e_b, st_ax_beam[None, :]) / st_sig)
            return np.concatenate(parts, axis=1)

        def soft_l1_cost(r: np.ndarray) -> float:
            return float(np.sum(f_scale2 * (np.sqrt(1.0 + (r * r) / f_scale2) - 1.0)))

        x = (
            np.zeros(3, dtype=float)
            if fix_T
            else np.array([0.0, 0.0, 0.0, math.log(np.clip(T_start, T_bounds[0], T_bounds[1]))], dtype=float)
        )
        lo_d, hi_d, h_d = lo[:n_dim], hi[:n_dim], h_step[:n_dim]
        lam_lm = 1e-2
        H_last = np.eye(n_dim, dtype=float)
        r0 = eval_batch(x[None, :])[0]
        cost = soft_l1_cost(r0)

        for _ in range(n_it):
            X_p = np.repeat(x[None, :], n_dim, axis=0)
            for j in range(n_dim):
                X_p[j, j] += h_d[j]
            R_p = eval_batch(X_p)
            J = (R_p - r0[None, :]).T / h_d[None, :]

            wt = 1.0 / np.sqrt(1.0 + (r0 * r0) / f_scale2)
            Jw = J * wt[:, None]
            H = J.T @ Jw
            g = Jw.T @ r0
            H_last = H

            diag_H = np.maximum(np.diag(H), 1e-3)
            accepted = False
            for _sub in range(4):
                A_lm = H + lam_lm * np.diag(diag_H)
                try:
                    dx = np.linalg.solve(A_lm, -g)
                except np.linalg.LinAlgError:
                    lam_lm = min(lam_lm * 10.0, 1e6)
                    continue
                x_new = np.clip(x + dx, lo_d, hi_d)
                r_new = eval_batch(x_new[None, :])[0]
                c_new = soft_l1_cost(r_new)
                if c_new < cost:
                    step_mrad = float(np.linalg.norm(x_new[:3] - x[:3]))
                    step_T = 0.0 if fix_T else abs(float(x_new[3] - x[3]))
                    x, r0, cost = x_new, r_new, c_new
                    lam_lm = max(lam_lm * 0.35, 1e-6)
                    accepted = True
                    if step_mrad < 3e-3 and step_T < 3e-3:
                        T_ret = float(T_start) if fix_T else float(math.exp(x[3]))
                        return expm_so3(x[:3] * 1e-3) @ R_start, T_ret, H_last, cost
                    break
                lam_lm = min(lam_lm * 5.0, 1e6)
            if not accepted:
                break

        T_ret = float(T_start) if fix_T else float(math.exp(x[3]))
        return expm_so3(x[:3] * 1e-3) @ R_start, T_ret, H_last, cost

    # 2-stage exact tilt + thickness mini-grid snap (escapes Pendellösung side-lobe traps!)
    R_init = R_b0
    T_init = float(T0_nm)
    if locked_h is None and len(use_k) >= 2:
        # Quick check whether already well-explained at (R_b0, T0_nm)
        sh = matched_h[use_k]
        Gu_b = Gb0[sh]
        g2_u = pc.g2[sh]
        qr_u = qr_all[sh].astype(np.float32)
        qi_u = qi_all[sh].astype(np.float32)
        Iu = I_obs[:, use_k].astype(np.float32)
        w2u = (w_obs[:, use_k] ** 2).astype(np.float32)
        Et = np.sum(w2u * Iu * Iu, axis=0)
        s_init = (-(Gu_b[:, 2] + 0.5 * lam_nm * g2_u)[None, :] - d_rad @ Gu_b[:, :2].T).astype(np.float32)
        M_i = twobeam_intensity_np(s_init, qr_u[None, :], qi_u[None, :], np.float32(T0_nm))
        num_i = np.sum(w2u * M_i * Iu, axis=0)
        den_i = np.sum(w2u * M_i * M_i, axis=0)
        a_i = np.where(den_i > 1e-20, np.maximum(num_i / np.maximum(den_i, 1e-20), 0.0), 0.0)
        exp0 = float(np.sum(np.minimum(a_i * num_i, Et)) / max(float(np.sum(Et)), 1e-12))
        if exp0 < 0.90:
            ts = np.maximum(Et / 24.0, 1.0)
            # Pre-upload track tensors once for all grid steps on GPU
            if device_str == "cuda" and _HAS_TORCH:
                dev = torch.device("cuda")
                qrt_c = torch.as_tensor(qr_u, device=dev)
                qit_c = torch.as_tensor(qi_u, device=dev)
                Iut_c = torch.as_tensor(Iu, device=dev)
                w2ut_c = torch.as_tensor(w2u, device=dev)
                Ett_c = torch.as_tensor(Et, device=dev)
                tst_c = torch.as_tensor(ts, device=dev)
                gt_c = torch.as_tensor(pc.g[sh].astype(np.float32), device=dev)
            else:
                qrt_c = qit_c = Iut_c = w2ut_c = Ett_c = tst_c = gt_c = None

            def _grid_pick(R_base: np.ndarray, span_mrad: float, n_ax: int, T_vals: np.ndarray, envelope: bool = False):
                ax = np.linspace(-span_mrad, span_mrad, n_ax)
                wx, wy = np.meshgrid(ax, ax, indexing="ij")
                W = np.column_stack([wx.ravel(), wy.ravel(), np.zeros(wx.size)]) * 1e-3
                Gb_cur = pc.G[sh] @ R_base.T
                dg_c = d_rad @ Gb_cur[:, :2].T
                gz_m = Gb_cur[None, :, 2] + W[:, 0:1] * Gb_cur[None, :, 1] - W[:, 1:2] * Gb_cur[None, :, 0]
                s_m = (-(gz_m + 0.5 * lam_nm * g2_u[None, :])[:, None, :] - dg_c[None, :, :]).astype(np.float32)

                if device_str == "cuda" and _HAS_TORCH:
                    with torch.no_grad():
                        st = torch.as_tensor(s_m, device=dev)
                        if envelope:
                            q2t = qrt_c * qrt_c + qit_c * qit_c
                            s_blur2 = (0.015 * gt_c + 0.035) ** 2
                            M_v = (q2t[None, None, :] / (st * st + q2t[None, None, :] + s_blur2[None, None, :])).unsqueeze(1)
                        else:
                            Tt = torch.as_tensor(T_vals, device=dev)
                            M_v = twobeam_intensity_torch(
                                st[:, None, :, :], qrt_c[None, None, None, :], qit_c[None, None, None, :], Tt[None, :, None, None]
                            )
                        num = torch.sum(w2ut_c[None, None] * M_v * Iut_c[None, None], dim=2)
                        den = torch.sum(w2ut_c[None, None] * M_v * M_v, dim=2)
                        a = torch.where(den > 1e-20, torch.clamp(num / den.clamp_min(1e-20), min=0.0), torch.zeros_like(num))
                        eg = torch.minimum(torch.clamp(a * num, min=0.0), Ett_c[None, None, :])
                        sc_k = 0.5 * eg / tst_c[None, None, :]
                        ok_a = (a > 1e-12) & (sc_k > 1.5)
                        la = torch.log(a.clamp_min(1e-12))
                        wma = torch.where(ok_a, sc_k, torch.zeros_like(sc_k))
                        wsum = torch.sum(wma, dim=2, keepdim=True)
                        la0 = torch.where(wsum > 1e-6, torch.sum(wma * la, dim=2, keepdim=True) / wsum.clamp_min(1e-6), torch.zeros_like(wsum))
                        pen_a = torch.clamp(0.5 * ((la - la0) / 0.85) ** 2, max=6.0)
                        sc_tot = torch.sum(
                            torch.nn.functional.softplus(torch.where(a > 1e-12, sc_k - pen_a - 1.5, torch.full_like(sc_k, -1e9))),
                            dim=2,
                        ).cpu().numpy()
                else:
                    if envelope:
                        q2u = qr_u * qr_u + qi_u * qi_u
                        s_blur2 = (np.float32(0.015) * pc.g[sh].astype(np.float32) + np.float32(0.035)) ** 2
                        M_v = (q2u[None, None, :] / (s_m * s_m + q2u[None, None, :] + s_blur2[None, None, :]))[:, None, :, :]
                    else:
                        M_v = twobeam_intensity_np(
                            s_m[:, None, :, :], qr_u[None, None, None, :], qi_u[None, None, None, :], T_vals[None, :, None, None]
                        )
                    num = np.sum(w2u[None, None] * M_v * Iu[None, None], axis=2)
                    den = np.sum(w2u[None, None] * M_v * M_v, axis=2)
                    a = np.where(den > 1e-20, np.maximum(num / np.maximum(den, 1e-20), 0.0), 0.0)
                    eg = np.minimum(np.maximum(a * num, 0.0), Et[None, None, :])
                    sc_k = 0.5 * eg / ts[None, None, :]
                    ok_a = (a > 1e-12) & (sc_k > 1.5)
                    la = np.log(np.maximum(a, 1e-12))
                    wma = np.where(ok_a, sc_k, 0.0)
                    wsum = np.sum(wma, axis=2, keepdims=True)
                    la0 = np.where(wsum > 1e-6, np.sum(wma * la, axis=2, keepdims=True) / np.maximum(wsum, 1e-6), 0.0)
                    pen_a = np.minimum(0.5 * ((la - la0) / 0.85) ** 2, 6.0)
                    sc_tot = np.sum(np.logaddexp(np.where(a > 1e-12, sc_k - pen_a - 1.5, -1e9), 0.0), axis=2)

                if st_ax_beam is not None and st_e_c is not None:
                    e_b0 = R_base @ st_e_c
                    e_b = e_b0[None, :] + _cross3(W, np.broadcast_to(e_b0, W.shape))
                    e_b /= np.maximum(np.linalg.norm(e_b, axis=1, keepdims=True), 1e-12)
                    cm = np.abs(e_b @ st_ax_beam)
                    sc_tot = sc_tot - ((1.0 - np.clip(cm, 0.0, 1.0)) / (st_sig * st_sig))[:, None]
                best_flat = int(np.argmax(sc_tot))
                mi, ti = divmod(best_flat, sc_tot.shape[1])
                return expm_so3(W[mi]) @ R_base, (float(T_vals[ti]) if not envelope else T_init), float(sc_tot[mi, ti])

            # Stage 1 directly centered at R_b0 (so an already-close 0.1 deg seed is NEVER pulled away by envelope!)
            n_g1 = 13 if device_str == "cuda" else 9
            n_t1 = 12 if device_str == "cuda" else 10
            T1 = np.geomspace(3.5, 60.0, n_t1).astype(np.float32)
            R1, T_mid, sc1 = _grid_pick(R_b0, 22.0, n_g1, T1, envelope=False)
            # If R_b0 was > 1.1 deg away (low initial score), also probe envelope-guided center and keep better!
            if exp0 < 0.70:
                R0_env, _, _ = _grid_pick(R_b0, 32.0, 11, np.ones(1, dtype=np.float32), envelope=True)
                R1_e, T_mid_e, sc1_e = _grid_pick(R0_env, 12.0, 11 if device_str == "cuda" else 9, T1, envelope=False)
                if sc1_e > sc1:
                    R1, T_mid = R1_e, T_mid_e
            # Stage 2: fine zoom [-2.5, +2.5] mrad x 7 local thicknesses
            T2 = np.linspace(max(2.5, T_mid * 0.80), min(78.0, T_mid * 1.25), 7).astype(np.float32)
            R_init, T_init, _ = _grid_pick(R1, 2.5, 5, T2, envelope=False)

    R_ref, T_ref, H_final, cost_final = _run_lm(R_init, T_init, matched_h[use_k], use_k, max_iter, fix_T=False)

    # Re-match once if not locked
    if locked_h is None:
        Gb1 = pc.G @ R_ref.T
        pos1 = Gb1[:, :2] * scale_mrad
        s0_1 = -(Gb1[:, 2] + 0.5 * lam_nm * pc.g2)
        s_all1 = s0_1[None, :] - d_rad @ Gb1[:, :2].T
        new_h = np.full(len(pos_obs), -1, dtype=int)
        w2_all = w_obs * w_obs
        Et_all = np.sum(w2_all * I_obs * I_obs, axis=0)
        ts_all = np.maximum(Et_all / 24.0, 1.0)
        for k in range(len(pos_obs)):
            d2 = (pos1[:, 0] - pos_obs[k, 0]) ** 2 + (pos1[:, 1] - pos_obs[k, 1]) ** 2
            c = np.flatnonzero(d2 <= pos_tol_mrad * pos_tol_mrad)
            if len(c) == 0:
                continue
            if len(c) > 4:
                c = c[np.argsort(d2[c])[:4]]
            Mk = twobeam_intensity_np(s_all1[:, c], qr_all[None, c], qi_all[None, c], T_ref)
            nk = np.sum(w2_all[:, k : k + 1] * Mk * I_obs[:, k : k + 1], axis=0)
            dk = np.sum(w2_all[:, k : k + 1] * Mk * Mk, axis=0)
            ak = np.where(dk > 1e-20, np.maximum(nk / np.maximum(dk, 1e-20), 0.0), 0.0)
            sc = 0.5 * np.minimum(ak * nk, Et_all[k]) / ts_all[k] - 0.5 * d2[c] / (sigma_pos_mrad ** 2)
            bi = int(np.argmax(sc))
            if ak[bi] > 1e-12 and sc[bi] > 2.0:
                new_h[k] = int(c[bi])
        new_k = np.flatnonzero(new_h >= 0)
        if len(new_k) > 0 and not np.array_equal(new_h, matched_h):
            matched_h = new_h
            R_ref, T_ref, H_final, cost_final = _run_lm(R_ref, T_ref, matched_h[new_k], new_k, 5, fix_T=False)

    # Gauss-Newton covariance in beam-frame tangent space (rad^2)
    H3 = H_final[:3, :3]
    k_act = np.flatnonzero(matched_h >= 0)
    dof = max(int(np.count_nonzero(w_obs[:, k_act])) + len(k_act) - 4, 1)
    s2 = max(1.0, 2.0 * cost_final / dof)
    try:
        cov_mrad2 = np.linalg.inv(H3 + 1e-6 * np.eye(3)) * s2
        eigvals, eigvecs = np.linalg.eigh(cov_mrad2)
        eigvals = np.clip(eigvals, 1e-4, 2500.0)
        cov_mrad2 = (eigvecs * eigvals) @ eigvecs.T
    except np.linalg.LinAlgError:
        cov_mrad2 = np.eye(3, dtype=float) * 2500.0
    cov_rad2 = cov_mrad2 * 1e-6
    return R_ref, T_ref, cov_rad2, matched_h


# ------------------------------------------------------------------ main inference entry point
def _resolve_phases(phases: Sequence[str | PhaseData | CompositePhase], scattering_model: str) -> list[PhaseData | CompositePhase]:
    out: list[PhaseData | CompositePhase] = []
    for p in phases:
        if isinstance(p, (PhaseData, CompositePhase)):
            out.append(p)
        elif isinstance(p, str):
            out.append(load_phase(p, model=scattering_model))
        elif hasattr(p, "G") and hasattr(p, "absV") and hasattr(p, "A"):
            out.append(p)
        else:
            raise TypeError(f"Unsupported phase entry: {type(p).__name__}")
    return out


def _select_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        if not (_HAS_TORCH and torch.cuda.is_available()):
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return "cuda"
    if device == "auto":
        return "cuda" if (_HAS_TORCH and torch.cuda.is_available()) else "cpu"
    raise ValueError(f"Unknown device {device!r}; expected 'auto', 'cuda', or 'cpu'")


def _track_condition_number(dirs: np.ndarray) -> float:
    """Singular-value condition number of unit track direction vectors ``(K, 2)``."""
    if len(dirs) < 2:
        return float("inf")
    sv = np.linalg.svd(dirs, compute_uv=False)
    if len(sv) < 2 or sv[1] <= 1e-12:
        return float("inf")
    return float(sv[0] / sv[1])


def infer_orientation(
    pos_mrad: np.ndarray,
    I: np.ndarray,
    sigma_I: np.ndarray,
    observable: np.ndarray,
    tilt_mrad: np.ndarray,
    phases: Sequence[str | PhaseData | CompositePhase],
    lam_nm: float | None = None,
    tau_mrad: Sequence[float] = (0.0, 0.0),
    origin_mrad: Sequence[float] | None = None,
    alpha_deg: float = 0.0,
    beta_deg: float = 0.0,
    stereo_axis_prior: dict | None = None,
    device: str = "auto",
    scattering_model: str = "lobato",
    kv: float = 300.0,
    kin: Kinematics | None = None,
    *,
    max_g_mrad: float = 26.0,
    min_g_mrad: float = 2.5,
    min_obs_frames: int = 2,
    rel_noise_floor: float = 0.12,
    pos_tol_mrad: float = 1.35,
    thickness_grid_nm: Sequence[float] = DEFAULT_THICKNESS_GRID_NM,
    n_refine_per_phase: int = 5,
    dedup_deg: float = 3.0,
    max_index: int = 3,
) -> OrientPosterior:
    """Full GPU/CPU Bayesian multi-phase crystal orientation inference."""
    t0 = time.perf_counter()
    lam = float(wavelength_nm(kv) if lam_nm is None else lam_nm)
    dev_str = _select_device(device)
    use_torch = (dev_str == "cuda")
    phase_objs = _resolve_phases(phases, scattering_model)
    if not phase_objs:
        return OrientPosterior(
            False, [], {}, np.zeros(2), 0, float("inf"), np.zeros((0, 2)),
            stereo_axis_prior is not None, dev_str, time.perf_counter() - t0, "no phases provided",
        )

    pos_raw = np.asarray(pos_mrad, dtype=float).reshape(-1, 2)
    K0 = len(pos_raw)
    if K0 == 0:
        return OrientPosterior(
            False, [], {}, np.zeros(2), 0, float("inf"), np.zeros((0, 2)),
            stereo_axis_prior is not None, dev_str, time.perf_counter() - t0, "no tracks provided",
        )

    I_raw = np.asarray(I, dtype=float).reshape(-1, K0)
    F = I_raw.shape[0]
    obs_raw = np.asarray(observable, dtype=bool).reshape(F, K0) & np.isfinite(I_raw)
    sig_raw = np.asarray(sigma_I, dtype=float).reshape(F, K0)
    sig_raw = np.where(np.isfinite(sig_raw) & (sig_raw > 0.0), sig_raw, 0.0)
    I_clean = np.where(obs_raw, np.maximum(I_raw, 0.0), 0.0)
    tilt = np.asarray(tilt_mrad, dtype=float).reshape(F, 2)
    tau = np.asarray(tau_mrad, dtype=float).reshape(2)
    d_eff = tilt + tau[None, :]
    tilt_max_rad = float(np.max(np.linalg.norm(d_eff, axis=1))) * 1e-3 if F > 0 else 0.0

    peak0 = np.max(I_clean, axis=0)
    wsum0 = np.sum(I_clean, axis=0)
    # Build phase caches once up front (needed for both Friedel shell validation and seeding)
    phase_caches = [_get_phase_cache(ph, max_g_mrad=max_g_mrad, lam_nm=lam) for ph in phase_objs]
    strong_friedel = False
    if origin_mrad is not None:
        origin_cands = [np.asarray(origin_mrad, dtype=float).reshape(2)]
    else:
        valid0 = (obs_raw.sum(axis=0) >= min_obs_frames) & (peak0 > 0.0)
        union_shells_r = np.concatenate([pc.shell_g for pc in phase_caches]) * (lam * 1e3)
        origin_cands, strong_friedel = _friedel_origin_candidates(pos_raw[valid0], wsum0[valid0], union_shells_r)

    kin_use = kin or Kinematics()
    R_stage = kin_use.stage_rotation(float(alpha_deg), float(beta_deg))
    T_grid = np.asarray(thickness_grid_nm, dtype=float)
    dedup_rad = math.radians(dedup_deg)
    multi_phase = len(phase_objs) > 1
    seed_cap = 300 if (multi_phase and not use_torch) else (480 if multi_phase else 720)
    dark_cap = 18 if (multi_phase and not use_torch) else (28 if multi_phase else 40)

    best_origin_pack = None

    for orig_idx, orig in enumerate(origin_cands):
        pos_rel = pos_raw - orig[None, :]
        r_rel = np.linalg.norm(pos_rel, axis=1)
        valid = (obs_raw.sum(axis=0) >= min_obs_frames) & (peak0 > 0.0) & (r_rel >= min_g_mrad) & (r_rel <= max_g_mrad)
        use_idx = np.flatnonzero(valid)
        if len(use_idx) == 0:
            continue

        pos_v = pos_rel[use_idx]
        I_v = I_clean[:, use_idx]
        obs_v = obs_raw[:, use_idx]
        sig_v = sig_raw[:, use_idx]
        peak_v = np.max(I_v, axis=0)
        wsum_v = np.sum(I_v, axis=0)

        floor_v = rel_noise_floor * peak_v
        sig_eff = np.sqrt(sig_v * sig_v + floor_v[None, :] ** 2 + 1e-24)
        w_v = np.where(obs_v, 1.0 / sig_eff, 0.0)
        sig_pos_vals = sig_v[obs_v & (sig_v > 0.0)]
        sigma_typ = float(np.median(sig_pos_vals)) if len(sig_pos_vals) > 0 else float(0.05 * np.median(peak_v))

        g_xy = pos_v / (lam * 1e3)
        g2_xy = np.sum(g_xy * g_xy, axis=1)
        d_peak = np.zeros((len(use_idx), 2), dtype=float)
        for k in range(len(use_idx)):
            ik = I_v[:, k]
            top_m = obs_v[:, k] & (ik >= 0.70 * peak_v[k])
            if np.any(top_m):
                wk = ik[top_m]
                d_peak[k] = (wk[:, None] * d_eff[top_m]).sum(axis=0) / max(float(wk.sum()), 1e-12)
            else:
                d_peak[k] = d_eff[int(np.argmax(ik))]
        g_z_est = -0.5 * lam * g2_xy - np.sum(d_peak * g_xy, axis=1) * 1e-3

        dirs = pos_v / np.maximum(np.linalg.norm(pos_v, axis=1, keepdims=True), 1e-12)
        t_cond = _track_condition_number(dirs)

        # ---- Fast physics shell-compatibility pre-screen (skips clearly incompatible lattices in multi-phase)
        gn_obs = np.linalg.norm(g_xy, axis=1)
        if multi_phase and len(gn_obs) >= 4:
            sh_hits = [
                int(np.sum(np.min(np.abs(gn_obs[:, None] - pc.shell_g[None, :]) / np.maximum(pc.shell_g[None, :], 1e-6), axis=1) <= 0.042))
                for pc in phase_caches
            ]
            max_hits = max(sh_hits)
            min_req_hits = max(2, int(0.65 * max_hits)) if max_hits >= 4 else 1
        else:
            sh_hits = [len(gn_obs)] * len(phase_objs)
            min_req_hits = 0

        # Upload shared observation tensors ONCE per origin on GPU (avoids 9x redundant H2D copies!)
        if use_torch:
            dev_t = torch.device(dev_str)
            pos_t0 = torch.as_tensor(pos_v.astype(np.float32), device=dev_t)
            I_t0 = torch.as_tensor(I_v.astype(np.float32), device=dev_t)
            w_t0 = torch.as_tensor(w_v.astype(np.float32), device=dev_t)
            w2_t0 = w_t0 * w_t0
            E_tot_t0 = torch.sum(w2_t0 * I_t0 * I_t0, dim=0)
            obs_gpu = {
                "pos_t": pos_t0,
                "I_t": I_t0,
                "w2_t": w2_t0,
                "d_t": torch.as_tensor((d_eff * 1e-3).astype(np.float32), device=dev_t),
                "T_t": torch.as_tensor(T_grid.astype(np.float32), device=dev_t),
                "E_tot_t": E_tot_t0,
                "track_scale_t": torch.clamp(E_tot_t0 / 24.0, min=1.0),
            }
        else:
            obs_gpu = None

        # ---- Coarse seeding & vectorized scoring across all phases
        phase_coarse: list[tuple[PhaseData | CompositePhase, _PhaseCache, "np.ndarray | torch.Tensor", np.ndarray, np.ndarray]] = []
        global_best_coarse = -1e18

        for ph, pc, n_hit in zip(phase_objs, phase_caches, sh_hits):
            if n_hit < min_req_hits:
                continue
            if use_torch:
                R_cands_t = _seed_candidates_torch(
                    pc, g_xy, g_z_est, wsum_v, tilt_max_rad, lam,
                    device_str=dev_str, kv=kv, stereo_axis_prior=stereo_axis_prior, max_total=seed_cap,
                )
                if R_cands_t.shape[0] == 0:
                    continue
                lp, best_T = _score_candidates_torch(
                    R_cands_t, pc, pos_v, I_v, w_v, d_eff, lam, kv, T_grid, dev_str, stereo_axis_prior,
                    obs_gpu=obs_gpu, pos_tol_mrad=pos_tol_mrad, sigma_typ=sigma_typ,
                    r_min_mrad=min_g_mrad, r_max_mrad=max_g_mrad, compute_dark_top=dark_cap,
                )
                R_store = R_cands_t
            else:
                R_cands = _seed_candidates_for_phase(
                    pc, g_xy, g_z_est, wsum_v, tilt_max_rad, lam,
                    device_str=dev_str, kv=kv, stereo_axis_prior=stereo_axis_prior, max_total=seed_cap,
                )
                if len(R_cands) == 0:
                    continue
                lp, best_T = _score_candidates_np(
                    R_cands, pc, pos_v, I_v, w_v, d_eff, lam, kv, T_grid, stereo_axis_prior,
                    pos_tol_mrad=pos_tol_mrad, sigma_typ=sigma_typ, r_min_mrad=min_g_mrad, r_max_mrad=max_g_mrad,
                    compute_dark_top=dark_cap,
                )
                R_store = R_cands
            if len(lp) > 0:
                global_best_coarse = max(global_best_coarse, float(np.max(lp)))
                phase_coarse.append((ph, pc, R_store, lp, best_T))

        # ---- Deduplicate & refine top distinct modes (budgeted by phase competitiveness)
        refined_modes: list[OrientMode] = []
        for ph, pc, R_cands_store, lp, best_T in phase_coarse:
            order_c = np.argsort(-lp)
            ph_best = float(lp[order_c[0]])
            gap = global_best_coarse - ph_best
            if len(phase_coarse) == 1:
                n_ref = min(n_refine_per_phase, 3)
            elif gap <= 5.0:
                n_ref = min(n_refine_per_phase, 2)
            elif gap <= 10.0:
                n_ref = 1
            else:
                n_ref = 0
            if n_ref == 0:
                continue

            top_order = order_c[: min(len(order_c), 128)]
            if use_torch and isinstance(R_cands_store, torch.Tensor):
                top_R_np = R_cands_store[torch.as_tensor(top_order, device=R_cands_store.device, dtype=torch.long)].cpu().numpy().astype(float)
            else:
                top_R_np = R_cands_store[top_order]

            starts: list[tuple[np.ndarray, float]] = []
            start_lps: list[float] = []
            for local_i, idx in enumerate(top_order):
                Rc = top_R_np[local_i]
                if all(laue_distance_rad(Rc, sR, pc.ops) > dedup_rad for sR, _ in starts):
                    starts.append((Rc, float(best_T[idx])))
                    start_lps.append(float(lp[idx]))
                if len(starts) >= n_ref:
                    break
            # If the top distinct mode already leads the runner-up clearly, skip refining distant modes
            if len(starts) > 2 and (start_lps[0] - start_lps[1]) > 8.0:
                starts = starts[:2]

            ph_modes: list[OrientMode] = []
            for sR, sT in starts:
                R_ref, T_ref, cov_rad2, _ = _refine_mode_lm(
                    sR, sT, pc, pos_v, I_v, w_v, d_eff, lam, kv, stereo_axis_prior,
                    device_str=dev_str, pos_tol_mrad=pos_tol_mrad,
                )
                ev = _eval_mode_exact(
                    R_ref, T_ref, pc, pos_v, I_v, w_v, d_eff, lam, kv, stereo_axis_prior,
                    pos_tol_mrad=pos_tol_mrad, sigma_typ=sigma_typ, r_min_mrad=min_g_mrad, r_max_mrad=max_g_mrad,
                )
                dup = False
                for m_idx, ex in enumerate(ph_modes):
                    if laue_distance_rad(R_ref, ex.R_b, pc.ops) <= dedup_rad:
                        dup = True
                        if ev["log_post"] > ex.log_post:
                            uvw, off_mrad, u_2d = _nearest_zone_beam(R_ref, pc.A_primary, max_index=max_index)
                            sig_tilt = math.sqrt(max(0.5 * (cov_rad2[0, 0] + cov_rad2[1, 1]), 0.0)) * 1e3
                            ph_modes[m_idx] = OrientMode(
                                phase=ph.name,
                                phase_obj=ph,
                                R_b=R_ref,
                                R_c=R_stage.T @ R_ref,
                                thickness_nm=T_ref,
                                log_post=ev["log_post"],
                                weight=0.0,
                                cov_rad2=cov_rad2,
                                sigma_tilt_mrad=sig_tilt,
                                explained=ev["explained"],
                                pos_rms_mrad=ev["pos_rms_mrad"],
                                n_matched=ev["n_matched"],
                                scale_a0=ev["scale_a0"],
                                nearest_uvw=uvw,
                                nearest_offset_mrad=off_mrad,
                                nearest_u_mrad=u_2d,
                                matched_tracks=ev["matched_h"],
                            )
                        break
                if not dup:
                    uvw, off_mrad, u_2d = _nearest_zone_beam(R_ref, pc.A_primary, max_index=max_index)
                    sig_tilt = math.sqrt(max(0.5 * (cov_rad2[0, 0] + cov_rad2[1, 1]), 0.0)) * 1e3
                    ph_modes.append(
                        OrientMode(
                            phase=ph.name,
                            phase_obj=ph,
                            R_b=R_ref,
                            R_c=R_stage.T @ R_ref,
                            thickness_nm=T_ref,
                            log_post=ev["log_post"],
                            weight=0.0,
                            cov_rad2=cov_rad2,
                            sigma_tilt_mrad=sig_tilt,
                            explained=ev["explained"],
                            pos_rms_mrad=ev["pos_rms_mrad"],
                            n_matched=ev["n_matched"],
                            scale_a0=ev["scale_a0"],
                            nearest_uvw=uvw,
                            nearest_offset_mrad=off_mrad,
                            nearest_u_mrad=u_2d,
                            matched_tracks=ev["matched_h"],
                        )
                    )
            refined_modes.extend(ph_modes)

        if not refined_modes:
            continue
        refined_modes.sort(key=lambda m: -m.log_post)
        top_lp = refined_modes[0].log_post
        if best_origin_pack is None or top_lp > best_origin_pack[0]:
            best_origin_pack = (top_lp, orig.copy(), refined_modes, len(use_idx), t_cond, dirs)
        # If strong Friedel origin already achieved an unambiguous, tight fit, skip fallback origin
        if strong_friedel and orig_idx == 0:
            bm = refined_modes[0]
            if bm.n_matched >= max(2, int(0.65 * len(use_idx))) and bm.pos_rms_mrad <= 0.35 and bm.explained >= 0.80:
                break

    if best_origin_pack is None:
        return OrientPosterior(
            False, [], {}, np.zeros(2), 0, float("inf"), np.zeros((0, 2)),
            stereo_axis_prior is not None, dev_str, time.perf_counter() - t0, "no valid tracks or candidates",
        )

    _, best_orig, modes, n_valid, t_cond, dirs = best_origin_pack
    lps = np.array([m.log_post for m in modes], dtype=float)
    lps_shift = lps - np.max(lps)
    ws = np.exp(np.clip(lps_shift, -500.0, 0.0))
    ws /= max(float(np.sum(ws)), 1e-30)
    for m, w_val in zip(modes, ws):
        m.weight = float(w_val)

    phase_probs: dict[str, float] = {ph.name: 0.0 for ph in phase_objs}
    for m in modes:
        phase_probs[m.phase] = phase_probs.get(m.phase, 0.0) + m.weight

    return OrientPosterior(
        ok=True,
        modes=modes,
        phase_probs=phase_probs,
        origin_mrad=best_orig,
        n_tracks=n_valid,
        track_cond=t_cond,
        track_dirs=dirs,
        used_stereo_prior=stereo_axis_prior is not None,
        device=dev_str,
        seconds=time.perf_counter() - t0,
    )


# ------------------------------------------------------------------ zone target selection
def _prob_disc_2d_gaussian(offset_mrad: float, sigma_mrad: float, tol_mrad: float) -> float:
    """Probability ``P(||z|| <= tol_mrad)`` for ``z ~ N((offset, 0), sigma^2 I_2)``."""
    sig = max(float(sigma_mrad), 1e-4)
    tol = max(float(tol_mrad), 0.0)
    mu = abs(float(offset_mrad))
    if tol <= 0.0:
        return 0.0
    if mu < 1e-9:
        return float(1.0 - math.exp(-0.5 * (tol / sig) ** 2))
    r_grid = (np.arange(16, dtype=float) + 0.5) * (tol / 16.0)
    dr = tol / 16.0
    th = (np.arange(16, dtype=float) + 0.5) * (math.pi / 16.0)
    cos_th = np.cos(th)
    arg = -(r_grid[:, None] ** 2 + mu * mu - 2.0 * r_grid[:, None] * mu * cos_th[None, :]) / (2.0 * sig * sig)
    pdf_r = (r_grid / (sig * sig)) * np.mean(np.exp(np.clip(arg, -500.0, 0.0)), axis=1)
    return float(np.clip(np.sum(pdf_r) * dr, 0.0, 1.0))


def select_zone_target(
    posterior: OrientPosterior,
    alpha_deg: float,
    beta_deg: float,
    kin: Kinematics | None = None,
    max_index: int = 3,
    index_weight_mrad: float = 0.0,
    tol_mrad: float = 2.0,
) -> ZoneTarget | None:
    """Select the best reachable low-index zone target from ``OrientPosterior``."""
    if not posterior.ok or not posterior.modes:
        return None
    kin_use = kin or Kinematics()
    best_mode = posterior.modes[0]
    A_best = _primary_lattice_A(best_mode.phase_obj)
    zones = reachable_zones(
        best_mode.R_c,
        A_best,
        kin_use,
        a_now=float(alpha_deg),
        b_now=float(beta_deg),
        max_index=int(max_index),
        index_weight_mrad=float(index_weight_mrad),
    )
    if not zones:
        return None

    active = [m for m in posterior.modes if m.weight >= 0.01] or [best_mode]
    active_zones = [(m, _cached_zone_list(_primary_lattice_A(m.phase_obj), max_index=int(max_index))[1]) for m in active]

    candidates = zones[: min(len(zones), 16)]
    scored: list[tuple[float, ZoneTarget]] = []
    for z in candidates:
        a_t, b_t = float(z["alpha"]), float(z["beta"])
        Rt = kin_use.stage_rotation(a_t, b_t)
        bz_spec = Rt.T @ np.array([0.0, 0.0, 1.0])
        p_ok = 0.0
        for m, d_cryst in active_zones:
            b_cryst = m.R_c.T @ bz_spec
            cos_max = float(np.max(np.abs(d_cryst @ b_cryst)))
            off_m = math.acos(max(-1.0, min(1.0, cos_max))) * 1e3
            p_ok += m.weight * _prob_disc_2d_gaussian(off_m, m.sigma_tilt_mrad, tol_mrad)
        zt = ZoneTarget(
            uvw=(int(z["uvw"][0]), int(z["uvw"][1]), int(z["uvw"][2])),
            alpha_deg=a_t,
            beta_deg=b_t,
            dist_mrad=float(z["dist_mrad"]),
            prob_within_tol=float(p_ok),
            phase=best_mode.phase,
            R_c=best_mode.R_c.copy(),
            index_sum=int(z["index_sum"]),
        )
        utility = p_ok * 250.0 - float(z["cost"])
        scored.append((utility, zt))

    scored.sort(key=lambda pair: -pair[0])
    return scored[0][1]


# ------------------------------------------------------------------ independent cold-start Tier-2 verification
def verify_cold_start(
    pos_mrad: np.ndarray,
    I: np.ndarray,
    sigma_I: np.ndarray,
    observable: np.ndarray,
    tilt_mrad: np.ndarray,
    phases: Sequence[str | PhaseData | CompositePhase],
    lam_nm: float | None = None,
    tau_mrad: Sequence[float] = (0.0, 0.0),
    origin_mrad: Sequence[float] | None = None,
    alpha_deg: float = 0.0,
    beta_deg: float = 0.0,
    stereo_axis_prior: dict | None = None,
    device: str = "auto",
    scattering_model: str = "lobato",
    kv: float = 300.0,
    kin: Kinematics | None = None,
    *,
    verify_mrad: float = 2.0,
    min_explained: float = 0.70,
    max_pos_rms_mrad: float = 0.50,
    min_margin: float = 2.0,
    max_sigma_loo_mrad: float = 1.5,
    min_tracks: int = 3,
    max_cond: float = 5.0,
    min_matched_energy_frac: float = 0.45,
    rival_zone_sep_mrad: float = 3.0,
    max_g_mrad: float = 26.0,
    min_g_mrad: float = 2.5,
    max_index: int = 3,
) -> VerifyResult:
    """Independent cold-start Tier-2 verification (NO warm start from coarse ``R_c``)."""
    lam = float(wavelength_nm(kv) if lam_nm is None else lam_nm)
    kin_use = kin or Kinematics()

    post = infer_orientation(
        pos_mrad=pos_mrad,
        I=I,
        sigma_I=sigma_I,
        observable=observable,
        tilt_mrad=tilt_mrad,
        phases=phases,
        lam_nm=lam,
        tau_mrad=tau_mrad,
        origin_mrad=origin_mrad,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        stereo_axis_prior=stereo_axis_prior,
        device=device,
        scattering_model=scattering_model,
        kv=kv,
        kin=kin_use,
        max_g_mrad=max_g_mrad,
        min_g_mrad=min_g_mrad,
        max_index=max_index,
        n_refine_per_phase=4,
    )

    if not post.ok or post.best is None:
        return VerifyResult(
            trusted=False,
            offset_mrad=float("nan"),
            residual_ab_mrad=np.full(2, np.nan),
            sigma_loo_mrad=float("nan"),
            explained=0.0,
            pos_rms_mrad=float("inf"),
            margin=float("nan"),
            n_tracks=0,
            phase="",
            thickness_nm=float("nan"),
            R_b=None,
            uvw=None,
            reasons=[post.reason or "cold-start inference failed"],
        )

    best = post.best
    pc = _get_phase_cache(best.phase_obj, max_g_mrad=max_g_mrad, lam_nm=lam)
    uvw = best.nearest_uvw
    offset_mrad = float(best.nearest_offset_mrad)
    u_2d = best.nearest_u_mrad

    R_stage = kin_use.stage_rotation(float(alpha_deg), float(beta_deg))
    zone_dir_cryst = np.asarray(uvw, dtype=float) @ pc.A_primary
    zone_dir_cryst /= max(float(np.linalg.norm(zone_dir_cryst)), 1e-12)
    z_beam = best.R_b @ zone_dir_cryst
    if z_beam[2] < 0.0:
        z_beam = -z_beam
    z_spec = R_stage.T @ z_beam
    t_ab = kin_use.tilts_for(z_spec)
    if t_ab is not None:
        residual_ab_mrad = np.array(
            [math.radians(t_ab[0] - float(alpha_deg)) * 1e3, math.radians(t_ab[1] - float(beta_deg)) * 1e3],
            dtype=float,
        )
    else:
        residual_ab_mrad = np.array([u_2d[1], -u_2d[0]], dtype=float)

    rivals = []
    for m in post.modes[1:]:
        du = float(np.linalg.norm(m.nearest_u_mrad - u_2d))
        if du > rival_zone_sep_mrad or (m.phase != best.phase and m.nearest_offset_mrad > verify_mrad):
            rivals.append(m)
    margin = float(best.log_post - rivals[0].log_post) if rivals else float("inf")

    pos_raw = np.asarray(pos_mrad, dtype=float).reshape(-1, 2)
    K0 = len(pos_raw)
    I_raw = np.asarray(I, dtype=float).reshape(-1, K0)
    F = I_raw.shape[0]
    obs_raw = np.asarray(observable, dtype=bool).reshape(F, K0) & np.isfinite(I_raw)
    sig_raw = np.asarray(sigma_I, dtype=float).reshape(F, K0)
    sig_raw = np.where(np.isfinite(sig_raw) & (sig_raw > 0.0), sig_raw, 0.0)
    I_clean = np.where(obs_raw, np.maximum(I_raw, 0.0), 0.0)
    tilt = np.asarray(tilt_mrad, dtype=float).reshape(F, 2)
    tau = np.asarray(tau_mrad, dtype=float).reshape(2)
    d_eff = tilt + tau[None, :]

    pos_rel = pos_raw - post.origin_mrad[None, :]
    r_rel = np.linalg.norm(pos_rel, axis=1)
    peak0 = np.max(I_clean, axis=0)
    valid = (obs_raw.sum(axis=0) >= 2) & (peak0 > 0.0) & (r_rel >= min_g_mrad) & (r_rel <= max_g_mrad)
    use_idx = np.flatnonzero(valid)

    pos_v = pos_rel[use_idx]
    I_v = I_clean[:, use_idx]
    obs_v = obs_raw[:, use_idx]
    sig_v = sig_raw[:, use_idx]
    peak_v = np.max(I_v, axis=0)
    floor_v = 0.12 * peak_v
    w_v = np.where(obs_v, 1.0 / np.sqrt(sig_v * sig_v + floor_v[None, :] ** 2 + 1e-24), 0.0)

    mh = best.matched_tracks
    m_mask = mh >= 0
    n_matched = int(np.sum(m_mask))
    if n_matched >= 2:
        m_dirs = pos_v[m_mask] / np.maximum(np.linalg.norm(pos_v[m_mask], axis=1, keepdims=True), 1e-12)
        m_cond = _track_condition_number(m_dirs)
    else:
        m_cond = float("inf")

    E_tot_v = np.sum((w_v * I_v) ** 2, axis=0)
    matched_energy_frac = float(np.sum(E_tot_v[m_mask]) / max(float(np.sum(E_tot_v)), 1e-12)) if n_matched > 0 else 0.0

    # Exact physics diagnostics (dark consistency & amplitude scatter catch wrong-phase false positives!)
    sig_pos_vals = sig_v[obs_v & (sig_v > 0.0)]
    sigma_typ_v = float(np.median(sig_pos_vals)) if len(sig_pos_vals) > 0 else float(0.05 * np.median(peak_v))
    ev_ver = _eval_mode_exact(
        best.R_b, best.thickness_nm, pc, pos_v, I_v, w_v, d_eff, lam, kv, stereo_axis_prior,
        sigma_typ=sigma_typ_v, r_min_mrad=min_g_mrad, r_max_mrad=max_g_mrad,
    )
    dark_pen_ver = float(ev_ver["dark_pen"])
    amp_mad_ver = float(ev_ver["amp_mad"])

    # ---- Leave-one-frame-out (LOO) jackknife for sigma_loo_mrad
    if F >= 4 and n_matched >= 2:
        if F <= 12:
            folds = [[f] for f in range(F)]
        else:
            fold_bins = np.array_split(np.arange(F), 10)
            folds = [fb.tolist() for fb in fold_bins]
        n_folds = len(folds)
        u_loo = np.empty((n_folds, 2), dtype=float)
        for fi, drop in enumerate(folds):
            keep = np.ones(F, dtype=bool)
            keep[drop] = False
            R_f, _, _, _ = _refine_mode_lm(
                best.R_b,
                best.thickness_nm,
                pc,
                pos_v,
                I_v[keep],
                w_v[keep],
                d_eff[keep],
                lam,
                kv,
                stereo_axis_prior,
                max_iter=5,
                locked_h=mh,
            )
            zb_f = R_f @ zone_dir_cryst
            if zb_f[2] < 0.0:
                zb_f = -zb_f
            th_f = math.acos(max(-1.0, min(1.0, float(zb_f[2])))) * 1e3
            xyn = math.hypot(float(zb_f[0]), float(zb_f[1]))
            u_loo[fi] = (zb_f[:2] * (th_f / xyn)) if xyn > 1e-12 else 0.0
        u_mean = np.mean(u_loo, axis=0)
        var_loo = ((n_folds - 1.0) / n_folds) * float(np.sum((u_loo - u_mean[None, :]) ** 2))
        sigma_loo_mrad = math.sqrt(max(var_loo, 0.0))
    else:
        sigma_loo_mrad = float("inf")

    reasons: list[str] = []
    elongated = stereo_axis_prior is not None
    req_tracks = min(min_tracks, 2) if elongated else int(min_tracks)
    if offset_mrad > verify_mrad:
        reasons.append(f"offset {offset_mrad:.2f} mrad > {verify_mrad:.2f}")
    if n_matched < req_tracks:
        reasons.append(f"matched tracks {n_matched} < {req_tracks}")
    if not elongated and (not math.isfinite(m_cond) or m_cond > max_cond):
        reasons.append(f"track condition {m_cond:.2f} > {max_cond:.2f}")
    if best.explained < min_explained:
        reasons.append(f"explained {best.explained:.3f} < {min_explained:.2f}")
    if best.pos_rms_mrad > max_pos_rms_mrad:
        reasons.append(f"pos_rms {best.pos_rms_mrad:.3f} mrad > {max_pos_rms_mrad:.2f}")
    if matched_energy_frac < min_matched_energy_frac:
        reasons.append(f"matched energy {matched_energy_frac:.2f} < {min_matched_energy_frac:.2f}")
    if dark_pen_ver > 18.0:
        reasons.append(f"dark inconsistency {dark_pen_ver:.1f} > 18.0")
    if math.isfinite(amp_mad_ver) and amp_mad_ver > 1.35:
        reasons.append(f"amplitude scatter {amp_mad_ver:.2f} > 1.35")
    if math.isfinite(margin) and margin < min_margin:
        reasons.append(f"Bayes margin {margin:.2f} < {min_margin:.2f}")
    if not math.isfinite(sigma_loo_mrad) or sigma_loo_mrad > max_sigma_loo_mrad:
        reasons.append(f"sigma_loo {sigma_loo_mrad:.2f} mrad > {max_sigma_loo_mrad:.2f}")

    return VerifyResult(
        trusted=(len(reasons) == 0),
        offset_mrad=offset_mrad,
        residual_ab_mrad=residual_ab_mrad,
        sigma_loo_mrad=sigma_loo_mrad,
        explained=best.explained,
        pos_rms_mrad=best.pos_rms_mrad,
        margin=margin,
        n_tracks=n_matched,
        phase=best.phase,
        thickness_nm=best.thickness_nm,
        R_b=best.R_b.copy(),
        uvw=uvw,
        reasons=reasons,
    )
