"""Coarse orientation from a stage-tilt scan (rotation / rocking-curve method). Geometry only: lattice metric of the
candidate phases + holder kinematics + Bragg condition; no intensity model, no thickness.

A reflection shows on the detector only while its excitation error is small (|s| < ~1/t for a particle of thickness
t). At the tilt where it is excited, its beam-frame vector is known completely:
    g_beam = (p_x, p_y) / (lambda * 1e3)  [1/nm, p = position in mrad relative to the transmitted beam, y up],
    g_beam_z = -lambda |g|^2 / 2 - tau . g_xy                           (Bragg condition s = 0, Ewald sphere),
and the stage readback (alpha, beta) is the true tilt, so the vector in the SPECIMEN frame is
    v = R_s(alpha, beta)^T g_beam = R_c G_hkl          (R_s = rot_y(beta) @ rot_x(alpha), source_read).
Each tracked reflection therefore gives one specimen-frame reciprocal vector (the intensity-weighted mean over the
tilts where it was seen approximates the rocking-curve peak). Two non-collinear ones index against the phase
(|g| and the angle between them) and fix R_c (Kabsch); the rest vote.

Inputs are features (positions in mrad, intensities, tilts); pixels never enter.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np


def stage_rotation(alpha_deg: float, beta_deg: float) -> np.ndarray:
    a, b = math.radians(alpha_deg), math.radians(beta_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return ry @ rx


@dataclass
class Track:
    pos_mrad: np.ndarray      # mean detector position (mrad, y up, relative to the transmitted beam)
    v: np.ndarray             # specimen-frame reciprocal vector (1/nm)
    weight: float             # summed intensity
    n: int                    # number of frames it was seen in
    tilts: list               # (alpha, beta, I) where seen


def track_reflections(obs, lam_nm: float, tol_mrad: float = 0.8, tau_mrad=(0.0, 0.0), min_frames: int = 1,
                      min_g_mrad: float = 3.0, origin_mrad=(0.0, 0.0)) -> list[Track]:
    """obs: iterable of (alpha_deg, beta_deg, pos_mrad (n,2), I (n,)). Clusters detections by detector position
    (a reflection moves little on the detector over a few degrees) and returns one Track per cluster."""
    det = []
    for a, b, P, I in obs:
        for p, i in zip(np.asarray(P, float).reshape(-1, 2) - np.asarray(origin_mrad, float), np.asarray(I, float).ravel()):
            if np.hypot(*p) >= min_g_mrad and i > 0:
                det.append((float(a), float(b), p, float(i)))
    clusters: list[list] = []
    for d in sorted(det, key=lambda x: -x[3]):
        for c in clusters:
            if np.hypot(*(d[2] - c[0][2])) < tol_mrad:
                c.append(d)
                break
        else:
            clusters.append([d])
    tx, ty = tau_mrad[0] * 1e-3, tau_mrad[1] * 1e-3
    out = []
    for c in clusters:
        if len(c) < min_frames:
            continue
        w = np.array([d[3] for d in c])
        vs = []
        for a, b, p, i in c:
            gx, gy = p[0] / (lam_nm * 1e3), p[1] / (lam_nm * 1e3)
            g2 = gx * gx + gy * gy
            gz = -0.5 * lam_nm * g2 - tx * gx - ty * gy
            vs.append(stage_rotation(a, b).T @ np.array([gx, gy, gz]))
        v = (w[:, None] * np.array(vs)).sum(0) / w.sum()
        pm = (w[:, None] * np.array([d[2] for d in c])).sum(0) / w.sum()
        out.append(Track(pm, v, float(w.sum()), len(c), [(d[0], d[1], d[3]) for d in c]))
    return sorted(out, key=lambda t: -t.weight)


def _kabsch(X: np.ndarray, Y: np.ndarray, w=None) -> np.ndarray:
    """Rotation R minimising sum w |R x - y|^2 (rows of X, Y)."""
    w = np.ones(len(X)) if w is None else np.asarray(w, float)
    H = (X * w[:, None]).T @ Y
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


@dataclass
class IndexResult:
    R_c: np.ndarray | None
    phase: str
    n_matched: int
    n_tracks: int
    rms_deg: float
    score: float
    hkl: list


def index_tracks(tracks: list[Track], phase, tol_g: float = 0.04, tol_ang_deg: float = 3.0, top: int = 8,
                 match_deg: float = 2.5) -> IndexResult:
    """Index specimen-frame vectors against one phase. Returns the rotation with the most (weighted) matches."""
    T = tracks[:top]
    G = np.asarray(phase.G, float)
    g = np.linalg.norm(G, axis=1)
    if len(T) < 2:
        return IndexResult(None, phase.name, 0, len(tracks), float("nan"), 0.0, [])
    V = np.array([t.v for t in tracks])
    vn = np.linalg.norm(V, axis=1)
    W = np.array([t.weight for t in tracks])
    W = W / W.max()
    best = (0.0, None, 0, float("nan"), [])
    for i, j in itertools.combinations(range(len(T)), 2):
        v1, v2 = T[i].v, T[j].v
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        ang = math.degrees(math.acos(np.clip(v1 @ v2 / (n1 * n2), -1, 1)))
        if ang < 12 or ang > 168:
            continue
        c1 = np.where(np.abs(g - n1) < tol_g * n1)[0]
        c2 = np.where(np.abs(g - n2) < tol_g * n2)[0]
        for a in c1:
            for b in c2:
                ga = math.degrees(math.acos(np.clip(G[a] @ G[b] / (g[a] * g[b]), -1, 1)))
                if abs(ga - ang) > tol_ang_deg:
                    continue
                # orthonormal frames from the pairs -> rotation (crystal -> specimen)
                R = _kabsch(np.array([G[a] / g[a], G[b] / g[b], np.cross(G[a], G[b]) / (g[a] * g[b])]),
                            np.array([v1 / n1, v2 / n2, np.cross(v1, v2) / (n1 * n2)]))
                P = G @ R.T                                         # all reflections in the specimen frame
                cosang = (V @ P.T) / (vn[:, None] * g[None, :])
                k = np.argmax(cosang, axis=1)
                angd = np.degrees(np.arccos(np.clip(cosang[np.arange(len(V)), k], -1, 1)))
                okm = (angd < match_deg) & (np.abs(g[k] - vn) < tol_g * vn)
                sc = float((W * okm).sum())
                if sc > best[0] + 1e-9:
                    # refine on all matches
                    if okm.sum() >= 2:
                        R = _kabsch(G[k[okm]], V[okm], W[okm])
                        P = G @ R.T
                        cosang = (V @ P.T) / (vn[:, None] * g[None, :])
                        k = np.argmax(cosang, axis=1)
                        angd = np.degrees(np.arccos(np.clip(cosang[np.arange(len(V)), k], -1, 1)))
                        okm = (angd < match_deg) & (np.abs(g[k] - vn) < tol_g * vn)
                    rms = float(np.sqrt(np.mean(angd[okm] ** 2))) if okm.any() else float("nan")
                    best = (float((W * okm).sum()), R, int(okm.sum()), rms,
                            [tuple(phase.hkl[kk].astype(int).tolist()) if o else None for kk, o in zip(k, okm)])
    sc, R, nm, rms, hkl = best
    return IndexResult(R, phase.name, nm, len(tracks), rms, sc, hkl)


def informative_tilts(alpha0: float, beta0: float, span_deg: float = 5.0, step_deg: float = 0.5,
                      lim=((-70, 70), (-30, 30))) -> list[tuple[float, float]]:
    """Default tilt scan: a cross in alpha and beta, each arm traversed in ONE direction (increasing), clipped to the
    holder range. Two orthogonal rocking axes excite non-collinear reflections."""
    n = int(round(span_deg / step_deg))
    out = []
    for k in range(-n, n + 1):
        a = alpha0 + k * step_deg
        if lim[0][0] <= a <= lim[0][1]:
            out.append((a, beta0))
    for k in range(-n, n + 1):
        b = beta0 + k * step_deg
        if lim[1][0] <= b <= lim[1][1] and k != 0:
            out.append((alpha0, b))
    return out


def estimate_origin(tracks: list[Track], max_mrad: float = 6.0, tol_mrad: float = 0.4, top: int = 25,
                    min_n: int = 3, mag_tol_mrad: float = 0.6):
    """Lattice origin (2 dof, mrad, relative to the reference used for the positions) from the pooled reflections of
    a scan: Friedel partners +g/-g light up at different tilts but sit symmetrically about the lattice origin, so
    their midpoints cluster there. Only well-tracked reflections (seen in >= min_n frames) vote, weighted by the
    weaker partner. Returns (origin, n_pairs)."""
    T = [t for t in tracks if t.n >= min_n][:top]
    mids, ws = [], []
    for i, j in itertools.combinations(range(len(T)), 2):
        p, q = T[i].pos_mrad, T[j].pos_mrad
        m = 0.5 * (p + q)
        if np.linalg.norm(m) > max_mrad or p @ q > 0:
            continue
        if abs(np.linalg.norm(p - m) - np.linalg.norm(q - m)) > mag_tol_mrad:
            continue
        mids.append(m)
        ws.append(min(T[i].weight, T[j].weight))
    if not mids:
        return np.zeros(2), 0
    M, W = np.array(mids), np.array(ws)
    sc = np.array([W[np.linalg.norm(M - m, axis=1) < tol_mrad].sum() for m in M])
    k = int(np.argmax(sc))
    sel = np.linalg.norm(M - M[k], axis=1) < tol_mrad
    return (M[sel] * W[sel, None]).sum(0) / W[sel].sum(), int(sel.sum())


def solve_scan(obs, phases, lam_nm: float, tau_mrad=(0.0, 0.0), fit_origin: bool = True, tol_mrad: float = 0.8,
               min_frames: int = 2, top: int = 8, refine_grid=(-0.4, 0.0, 0.4), tol_g: float = 0.015,
               origin_prior=None):
    """Tracks -> lattice origin (fitted from the pattern, Friedel midpoints, then a local grid scored by indexing)
    -> best (phase, rotation). Returns (IndexResult, origin_mrad, tracks)."""
    tr0 = track_reflections(obs, lam_nm, tol_mrad, tau_mrad, min_frames)
    o0, npair = estimate_origin(tr0) if fit_origin else (np.zeros(2), 0)
    best = (None, o0, tr0)
    starts = [o0] + ([np.asarray(origin_prior, float)] if origin_prior is not None else [])
    cands = [st + np.array([dx, dy]) for st in starts for dx in refine_grid for dy in refine_grid] if fit_origin else [o0]
    if fit_origin and npair == 0 and origin_prior is None:
        cands = [np.array([dx, dy]) for dx in np.arange(-4, 4.01, 1.0) for dy in np.arange(-4, 4.01, 1.0)]
    for o in cands:
        trs = track_reflections(obs, lam_nm, tol_mrad, tau_mrad, min_frames, origin_mrad=o)
        for ph in phases:
            r = index_tracks(trs, ph, top=top, tol_g=tol_g)
            key = (r.score, -(r.rms_deg if np.isfinite(r.rms_deg) else 99))
            if r.R_c is not None and (best[0] is None or key > (best[0].score, -(best[0].rms_deg if np.isfinite(best[0].rms_deg) else 99))):
                best = (r, o, trs)
    return best
