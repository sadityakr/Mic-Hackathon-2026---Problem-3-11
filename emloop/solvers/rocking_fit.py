"""Beam-rocking solver: tracked reflections of a beam-tilt series + a declared phase -> crystal tilt relative to the
beam (2 dof, mrad, with covariance and quality), then the crystal orientation for the zone planner. No pixels.

Geometry (stage stationary). A frame is taken with the incident beam tilted by d (mrad, beam frame = detector frame,
x right, y up). The tracked reflections belong to the zero-order Laue zone of ONE zone axis whose direction, seen
from the specimen, is u (mrad; the beam tilt at which the beam runs along the zone). No assumption about WHICH zone.
A reflection with in-plane vector g (1/nm; from its position relative to the lattice origin) then has
    g_z = -g . u            (the zone plane tilted by u),
    s   = -(g_z + g . (d + tau) + lambda |g|^2 / 2)       (excitation error; tau = residual incident-beam tilt),
which is exactly ``diffraction_model.excitation`` with the frame's beam tilt in the place of tau. Intensities come
from the same forward model the orientation solver uses (``edmore_twobeam``: two-beam amplitudes with the phase's
Fourier potentials; LABELLED gray zone, see solvers/orientation.py). The extinction term of a track is taken from
the phase's reflection shell that matches |g|: no indexing is needed for the tilt.

Fit: u (2) and the thickness; one free non-negative amplitude per track (``amplitude="per_track"``, default: no
trust in the detector's linearity or in relative structure factors) or one common scale (``"common"``). Coarse grid
over u, then least squares from the best distinct minima. Quality: explained fraction, rocking correlation (after
removing each track's mean), margin to the best rival more than ``rival_mrad`` away, conditioning.

Orientation: at the fitted u every track is a full reciprocal vector in the beam frame, (g_x, g_y, -g.u); rotated to
the specimen frame with the stage readback it is what ``solvers/rocking.index_tracks`` indexes (any zone, any
declared phase) -> R_c for ``zone_planner.reachable_zones``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from . import orientation as osolve
from . import rocking as rk

DEFAULTS = {
    "u_max_mrad": 80.0,              # search half-width for the tilt
    "grid_step_mrad": 3.0,
    "thickness_grid_nm": (4.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0),
    "thickness_range_nm": (2.0, 80.0),
    "shell_tol_rel": 0.05,           # |g| of a track must match a reflection shell of the phase this closely
    "min_tracks": 3,
    "min_track_snr": 8.0,            # a track's brightest frame must exceed this many of its own sigma
    "max_g_mrad": 23.0,              # tracks farther than this from the lattice origin are not used (dense shells)
    "noise_floor_rel": 0.1,          # sigma floor per track: this fraction of its own maximum
    "amplitude": "per_track",
    "shape": "flat",
    "n_starts": 4,
    "rival_mrad": 10.0,
    "origin_max_mrad": 6.0,
    "kv": 300.0,
}


@dataclass
class RockingFit:
    ok: bool
    tilt_mrad: np.ndarray            # (2,) u: beam tilt (beam frame, y up) at which the beam is along the zone
    cov: np.ndarray                  # (2,2) mrad^2
    thickness_nm: float
    origin_mrad: np.ndarray          # lattice origin relative to the transmitted beam
    explained: float                 # 1 - weighted residual / weighted signal
    rocking_correlation: float
    margin: float                    # rival cost - best cost (explained-fraction units); nan if no rival found
    rival_mrad: np.ndarray | None
    n_tracks: int                    # tracks used (matched a shell, lit)
    n_given: int
    cond: float                      # conditioning of the 2x2 tilt information matrix
    phase: str = ""
    g_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))   # (K,2) 1/nm of the used tracks
    shell_g: np.ndarray = field(default_factory=lambda: np.zeros(0))
    used: np.ndarray = field(default_factory=lambda: np.zeros(0, int))    # indices into the given tracks
    weight: np.ndarray = field(default_factory=lambda: np.zeros(0))
    reason: str = ""

    @property
    def sigma_mrad(self) -> float:
        return float(np.sqrt(max(np.trace(self.cov) / 2.0, 0.0))) if np.isfinite(self.cov).all() else float("nan")

    @property
    def magnitude_mrad(self) -> float:
        return float(np.hypot(*self.tilt_mrad))


def _fail(reason, n_given=0, phase="", origin=(0.0, 0.0)) -> RockingFit:
    return RockingFit(False, np.full(2, np.nan), np.full((2, 2), np.nan), float("nan"), np.asarray(origin, float),
                      0.0, 0.0, float("nan"), None, 0, n_given, float("inf"), phase, reason=reason)


def shells(phase, tol=1e-3):
    """Unique |g| (1/nm) of the phase's reflections with the largest |V_g| of each shell."""
    g, v = np.asarray(phase.g, float), np.asarray(phase.absV, float)
    order = np.argsort(g)
    out_g, out_v = [], []
    for k in order:
        if out_g and abs(g[k] - out_g[-1]) < tol * max(out_g[-1], 1.0):
            out_v[-1] = max(out_v[-1], v[k])
        else:
            out_g.append(g[k]); out_v.append(v[k])
    return np.array(out_g), np.array(out_v)


def match_shells(pos_mrad, origin_mrad, shell_g, lam_nm, tol_rel):
    """(g_xy (K,2) 1/nm, shell index (K,) or -1)."""
    g = (np.asarray(pos_mrad, float).reshape(-1, 2) - np.asarray(origin_mrad, float)) / (lam_nm * 1e3)
    n = np.linalg.norm(g, axis=1)
    k = np.argmin(np.abs(n[:, None] - shell_g[None, :]), axis=1) if len(shell_g) else np.zeros(len(n), int)
    ok = np.abs(n - shell_g[k]) <= tol_rel * shell_g[k] if len(shell_g) else np.zeros(len(n), bool)
    return g, np.where(ok, k, -1)


def estimate_origin(pos_mrad, weight, n_seen, shell_g, lam_nm, tol_rel, max_mrad=6.0):
    """Lattice origin relative to the transmitted beam. Candidates: the transmitted beam itself (a real column) and
    the Friedel-midpoint cluster of the tracks (``rocking.estimate_origin``); the one under which more tracks fall on
    reflection shells of the phase wins (ties: the transmitted beam)."""
    P = np.asarray(pos_mrad, float).reshape(-1, 2)
    cands = [np.zeros(2)]
    tr = [rk.Track(p, np.zeros(3), float(w), int(n), []) for p, w, n in zip(P, weight, n_seen)]
    tr.sort(key=lambda t: -t.weight)
    o, npair = rk.estimate_origin(tr, max_mrad=max_mrad, min_n=1)
    if npair:
        cands.append(np.asarray(o, float))
    best, nbest = cands[0], -1
    for c in cands:
        _, k = match_shells(P, c, shell_g, lam_nm, tol_rel)
        if int((k >= 0).sum()) > nbest:
            best, nbest = c, int((k >= 0).sum())
    return best, nbest


class _Model:
    """Forward model of the series for tilt u and thickness t (reuses diffraction_model.excitation / amplitudes)."""

    def __init__(self, g_xy, absV, tilt_mrad, tau_mrad, lam_nm, kv, shape):
        self.dm, _ = osolve._za()
        self.g, self.lam, self.shape = np.asarray(g_xy, float), float(lam_nm), shape
        self.g2 = np.sum(self.g ** 2, axis=1)
        self.q = self.dm.sigma_rad_per_Vnm(kv) * np.asarray(absV, float) / math.pi * (1 + 1j * self.dm.KAPPA)
        self.d = np.asarray(tilt_mrad, float).reshape(-1, 2) + np.asarray(tau_mrad, float)

    def intensity(self, u_mrad, t_nm, fast=False):
        """(F, K) predicted intensities (fractions of the incident beam). ``fast``: all frames in one call of the
        forward model (its many-beam renormalisation then acts as one common factor: fine for the coarse grid)."""
        u = np.asarray(u_mrad, float)
        Gb = np.c_[self.g, -(self.g @ u) * 1e-3]
        tk, wk = self.dm.thickness_columns(float(t_nm), self.shape)
        if fast:
            s0 = self.dm.excitation(Gb, self.lam, self.g2)
            s = (s0[None, :] - (self.d @ self.g.T) * 1e-3).ravel()
            Ig, _ = self.dm.amplitudes(np.tile(self.q, len(self.d)), s, tk)
            return (wk @ Ig).reshape(len(self.d), len(self.g))
        out = np.empty((len(self.d), len(self.g)))
        for f, d in enumerate(self.d):
            s = self.dm.excitation(Gb, self.lam, self.g2, d)
            Ig, _ = self.dm.amplitudes(self.q, s, tk)
            out[f] = wk @ Ig
        return out


def _residual(M, I, w, mode):
    """Weighted residual (F,K) of I against the model M with the amplitudes profiled out; w = 0 where unobserved."""
    if mode == "common":
        den = float(np.sum(w * w * M * M))
        a = max(float(np.sum(w * w * M * I)) / den, 0.0) if den > 0 else 0.0
        return w * (I - a * M)
    den = np.sum(w * w * M * M, axis=0)
    a = np.where(den > 0, np.sum(w * w * M * I, axis=0) / np.where(den > 0, den, 1.0), 0.0)
    return w * (I - np.clip(a, 0.0, None)[None, :] * M)


def fit(pos_mrad, I, sigma_I, observable, tilt_mrad, phase, lam_nm, tau_mrad=(0.0, 0.0), origin_mrad=None,
        n_seen=None, **params) -> RockingFit:
    """pos_mrad (K,2): track positions relative to the transmitted beam at zero tilt. I, sigma_I, observable (F,K):
    intensity per frame and track. tilt_mrad (F,2): beam tilt of each frame IN THE BEAM FRAME (the stage converts
    nominal control values with the configuration's response). phase: object with ``g``, ``absV``, ``name``."""
    P = dict(DEFAULTS, **params)
    pos = np.asarray(pos_mrad, float).reshape(-1, 2)
    K0 = len(pos)
    name = getattr(phase, "name", "")
    if K0 < int(P["min_tracks"]):
        return _fail("only %d tracks (need %d)" % (K0, P["min_tracks"]), K0, name)
    I = np.asarray(I, float).reshape(-1, K0)
    obs = np.asarray(observable, bool).reshape(-1, K0) & np.isfinite(I)
    sig = np.where(np.isfinite(np.asarray(sigma_I, float).reshape(-1, K0)), np.asarray(sigma_I, float).reshape(-1, K0), 0.0)
    I = np.where(obs, I, 0.0)
    tilt = np.asarray(tilt_mrad, float).reshape(-1, 2)
    sg, sv = shells(phase)
    peak = I.max(axis=0)
    wsum = I.sum(axis=0)
    nseen = np.asarray(n_seen if n_seen is not None else obs.sum(axis=0), float)
    if origin_mrad is None:
        origin, _ = estimate_origin(pos, wsum, nseen, sg, lam_nm, float(P["shell_tol_rel"]), float(P["origin_max_mrad"]))
    else:
        origin = np.asarray(origin_mrad, float)
    g_all, k_all = match_shells(pos, origin, sg, lam_nm, float(P["shell_tol_rel"]))
    kmax = np.argmax(I, axis=0)
    snr = peak / np.maximum(sig[kmax, np.arange(K0)], 1e-30)
    lit = (snr >= float(P["min_track_snr"])) & (np.linalg.norm(pos - origin, axis=1) <= float(P["max_g_mrad"]))
    use = np.flatnonzero((k_all >= 0) & lit & (obs.sum(axis=0) >= 3))
    if len(use) < int(P["min_tracks"]):
        return _fail("%d of %d tracks fall on a reflection shell of %s with enough signal (need %d)"
                     % (len(use), K0, name, P["min_tracks"]), K0, name, origin)
    g = g_all[use]
    if np.linalg.matrix_rank(g / np.linalg.norm(g, axis=1, keepdims=True), tol=0.2) < 2:
        return _fail("tracked reflections are collinear: the tilt across them is not determined", K0, name, origin)
    Iu, ou = I[:, use], obs[:, use]
    floor = float(P["noise_floor_rel"]) * peak[use]
    w = np.where(ou, 1.0 / np.sqrt(sig[:, use] ** 2 + floor[None, :] ** 2), 0.0)
    model = _Model(g, sv[k_all[use]], tilt, tau_mrad, lam_nm, float(P["kv"]), P["shape"])
    mode = P["amplitude"]
    tot = float(np.sum((w * Iu) ** 2))
    if tot <= 0:
        return _fail("no signal", K0, name, origin)

    def cost(u, t):
        return float(np.sum(_residual(model.intensity(u, t, fast=True), Iu, w, mode) ** 2)) / tot

    # ---- coarse grid
    um, st = float(P["u_max_mrad"]), float(P["grid_step_mrad"])
    ax = np.arange(-um, um + 1e-9, st)
    tg = [float(t) for t in P["thickness_grid_nm"]]
    cand = []
    for ux in ax:
        for uy in ax:
            if math.hypot(ux, uy) > um:
                continue
            cs = [cost((ux, uy), t) for t in tg]
            k = int(np.argmin(cs))
            cand.append((cs[k], ux, uy, tg[k]))
    cand.sort()
    starts = []
    for c in cand:
        if all(math.hypot(c[1] - s[1], c[2] - s[2]) > 2.0 * st for s in starts):
            starts.append(c)
        if len(starts) >= int(P["n_starts"]):
            break
    # ---- refine
    lo_t, hi_t = P["thickness_range_nm"]
    sols = []
    for c in starts:
        x0 = np.array([c[1], c[2], math.log(c[3])])
        r = least_squares(lambda x: _residual(model.intensity(x[:2], math.exp(x[2])), Iu, w, mode).ravel() / math.sqrt(tot),
                          x0, bounds=([-um - st, -um - st, math.log(lo_t)], [um + st, um + st, math.log(hi_t)]),
                          x_scale=[1.0, 1.0, 0.2], diff_step=1e-3, max_nfev=60)
        sols.append(r)
    sols.sort(key=lambda r: r.cost)
    best = sols[0]
    u, t = best.x[:2], math.exp(best.x[2])
    c_best = 2.0 * best.cost
    rivals = [r for r in sols[1:] if math.hypot(*(r.x[:2] - u)) >= float(P["rival_mrad"])]
    margin = (2.0 * rivals[0].cost - c_best) if rivals else float("nan")
    rival = rivals[0].x[:2].copy() if rivals else None
    J = best.jac[:, :2]
    H = J.T @ J
    try:
        dof = max(int(np.count_nonzero(w)) - 3 - (len(use) if mode == "per_track" else 1), 1)
        cov = np.linalg.inv(H + 1e-12 * np.eye(2)) * c_best / dof
        cond = float(np.linalg.cond(H))
    except np.linalg.LinAlgError:
        cov, cond = np.full((2, 2), np.nan), float("inf")
    M = model.intensity(u, t)
    fitI = Iu - _residual(M, Iu, w, mode) / np.where(w > 0, w, 1.0)
    x = np.where(ou, Iu - (Iu * ou).sum(0) / np.maximum(ou.sum(0), 1), 0.0)
    y = np.where(ou, fitI - (fitI * ou).sum(0) / np.maximum(ou.sum(0), 1), 0.0)
    den = np.linalg.norm(x) * np.linalg.norm(y)
    rc = float(np.sum(x * y) / den) if den > 0 else 0.0
    return RockingFit(True, np.array(u, float), cov, float(t), origin, 1.0 - c_best, rc, float(margin), rival,
                      len(use), K0, cond, name, g, sg[k_all[use]], use, wsum[use])


def trusted(f: RockingFit, min_explained: float, min_rocking_correlation: float, min_margin: float,
            max_sigma_mrad: float, min_tracks: int) -> tuple[bool, list]:
    """Acceptance test with thresholds from configuration; returns (ok, reasons it is not)."""
    why = []
    if not f.ok:
        return False, [f.reason or "no fit"]
    if f.n_tracks < min_tracks:
        why.append("%d tracks < %d" % (f.n_tracks, min_tracks))
    if f.explained < min_explained:
        why.append("explained %.2f < %.2f" % (f.explained, min_explained))
    if f.rocking_correlation < min_rocking_correlation:
        why.append("rocking correlation %.2f < %.2f" % (f.rocking_correlation, min_rocking_correlation))
    if np.isfinite(f.margin) and f.margin < min_margin:
        why.append("margin to the rival %.3f < %.3f" % (f.margin, min_margin))
    if not np.isfinite(f.sigma_mrad) or f.sigma_mrad > max_sigma_mrad:
        why.append("sigma %.2f mrad > %.2f" % (f.sigma_mrad, max_sigma_mrad))
    return not why, why


# ------------------------------------------------------------------------------------------------ orientation
def zone_direction_specimen(tilt_mrad, alpha_deg, beta_deg, kin) -> np.ndarray:
    """Unit direction of the zone axis in the specimen frame: the beam direction (u_x, u_y, 1) in the beam frame at
    the current stage tilt, rotated back with the holder kinematics."""
    v = np.array([tilt_mrad[0] * 1e-3, tilt_mrad[1] * 1e-3, 1.0])
    return kin.stage_rotation(alpha_deg, beta_deg).T @ (v / np.linalg.norm(v))


def stage_target(tilt_mrad, alpha_deg, beta_deg, kin):
    """(alpha, beta) deg that bring the zone onto the beam, straight from the measured tilt (no indexing), or None."""
    return kin.tilts_for(zone_direction_specimen(tilt_mrad, alpha_deg, beta_deg, kin))


def specimen_tracks(f: RockingFit, alpha_deg, beta_deg, kin) -> list:
    """The used tracks as ``rocking.Track`` (specimen-frame reciprocal vectors) for ``rocking.index_tracks``."""
    Rt = kin.stage_rotation(alpha_deg, beta_deg).T
    out = []
    for g, wgt in zip(f.g_xy, f.weight):
        gb = np.array([g[0], g[1], -(g @ f.tilt_mrad) * 1e-3])
        out.append(rk.Track(g * 0.0, Rt @ gb, float(wgt), 1, []))
    return sorted(out, key=lambda t: -t.weight)


def orientation(f: RockingFit, phase, alpha_deg, beta_deg, kin, tol_g: float = 0.05, min_matched: int = 3):
    """R_c (crystal -> specimen) by indexing the tracks at the fitted tilt against the phase; None when fewer than
    ``min_matched`` tracks index. Returns (R_c or None, IndexResult)."""
    res = rk.index_tracks(specimen_tracks(f, alpha_deg, beta_deg, kin), phase, tol_g=tol_g, top=8)
    if res.R_c is None or res.n_matched < min_matched:
        return None, res
    return np.asarray(res.R_c), res
