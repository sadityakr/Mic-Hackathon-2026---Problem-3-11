"""Beam-tilt series planner (pure geometry): which beam tilts to acquire, and how far each can go before the part of
the pattern the solver needs leaves the detector. Reusable for rocking rings, precession-like series and grids.

Detector frame, mrad, x right, y up. A frame taken at nominal tilt d shows the transmitted beam at
    o + B @ d            (o: its position at zero tilt, B: measured response, 2x2),
and the reflections around   o + (B + G) @ d   (G: measured series walk as a 2x2 matrix; zero on a real column).
The disc of radius ``keep_radius`` around that point must stay inside the detector acceptance radius.
"""
from __future__ import annotations

import math

import numpy as np


def ring(n: int, radius_mrad: float, centre_mrad=(0.0, 0.0), phase_rad: float = 0.0) -> np.ndarray:
    """n tilts on a circle (n, 2)."""
    phi = phase_rad + np.arange(int(n)) * 2.0 * math.pi / max(int(n), 1)
    return np.asarray(centre_mrad, float) + float(radius_mrad) * np.c_[np.cos(phi), np.sin(phi)]


def gain_matrix(gain: complex | None) -> np.ndarray:
    """A complex gain (scale and rotation, y up) as a 2x2 matrix; None -> zero."""
    g = complex(gain or 0.0)
    return np.array([[g.real, -g.imag], [g.imag, g.real]])


def shorten(tilt_mrad, origin_mrad, motion, acceptance_mrad: float, keep_radius_mrad: float):
    """Scale factor in (0, 1] for one tilt so that |origin + motion @ (scale * tilt)| + keep_radius <= acceptance.
    ``motion`` = B + G. Returns (scale, limited). Raises ValueError when even zero tilt does not fit."""
    o = np.asarray(origin_mrad, float)
    step = np.asarray(motion, float) @ np.asarray(tilt_mrad, float)
    R = float(acceptance_mrad) - float(keep_radius_mrad)
    if R <= np.linalg.norm(o):
        raise ValueError("no detector margin: pattern centre %.1f mrad off axis, usable radius %.1f mrad"
                         % (np.linalg.norm(o), R))
    if np.linalg.norm(o + step) <= R:
        return 1.0, False
    dot, l2 = float(o @ step), float(step @ step)
    return float((math.sqrt(dot * dot + l2 * (R * R - float(o @ o))) - dot) / l2), True


def plan(tilts_mrad, origin_mrad, motion, acceptance_mrad: float, keep_radius_mrad: float, min_scale: float = 0.0):
    """Shorten every tilt of a series. Returns (tilts (n,2), scales (n,), kept mask): a tilt whose scale falls
    below ``min_scale`` is dropped (kept False)."""
    T = np.asarray(tilts_mrad, float).reshape(-1, 2)
    out, sc = T.copy(), np.ones(len(T))
    for i, t in enumerate(T):
        if np.linalg.norm(t) == 0:
            continue
        sc[i], _ = shorten(t, origin_mrad, motion, acceptance_mrad, keep_radius_mrad)
        out[i] = t * sc[i]
    return out, sc, sc >= float(min_scale)


def rocking_probes(positions_mrad, lit_tilts_mrad, steps_mrad, origin_mrad=(0.0, 0.0), max_tracks: int = 4,
                   min_angle_deg: float = 10.0, weights=None) -> np.ndarray:
    """Extra tilts that sample the rocking curves of reflections already seen ("probes on demand").

    A reflection at detector position p (relative to the lattice origin: direction g^ = p / |p|) is excited on a LINE
    of beam tilts perpendicular to g^; it was seen lit at tilt d0. Tilts d0 + s g^ for s in ``steps_mrad`` cross that
    line and sample the rocking curve where it is narrow. Reflections are taken strongest first, one per direction
    (+g and -g count as different: their Bragg lines are 2 theta_B apart), at most ``max_tracks``; directions closer
    than ``min_angle_deg`` to one already taken are skipped. Returns (n, 2) tilts."""
    P = np.asarray(positions_mrad, float).reshape(-1, 2) - np.asarray(origin_mrad, float)
    D = np.asarray(lit_tilts_mrad, float).reshape(-1, 2)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, float)
    taken, out = [], []
    for k in np.argsort(-w):
        n = float(np.linalg.norm(P[k]))
        if n <= 0 or not np.isfinite(D[k]).all():
            continue
        g = P[k] / n
        if any(math.degrees(math.acos(max(-1.0, min(1.0, float(g @ t))))) < min_angle_deg for t in taken):
            continue
        taken.append(g)
        out += [D[k] + float(st) * g for st in steps_mrad]
        if len(taken) >= int(max_tracks):
            break
    return np.array(out).reshape(-1, 2)
