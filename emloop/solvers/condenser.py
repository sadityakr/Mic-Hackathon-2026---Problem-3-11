"""Condenser solver: round beam (stigmator) and the illumination setting for a wanted disc radius, both from
quantities MEASURED on the spot by the beam-shape / beam-disc eyes.

Astigmatism: away from the line foci the ellipticity vector e of the beam is linear in the stigmator setting s:
e(s) = e0 + R (s - s0). Two probe steps give R; the Newton step s <- s - R^-1 e nulls it (``stigmator_step``).

Size: for a round beam the radius follows r^2 = w0^2 + k^2 (I - Ic)^2 around the crossover Ic (w0: blur / smallest
spot). ``fit_crossover`` fits it to a few (setting, radius) pairs; ``setting_for_radius`` inverts it.

The radius-versus-setting curve is steep, V-shaped around the crossover and different on every column, so nothing
is stored: the stage scans a few settings, the beam-disc eye reports the radius of each, and this picks the setting
(linear interpolation inside the gentlest bracket that contains the target; else the nearest measured point).
"""
from __future__ import annotations

import numpy as np


def pick_setting(settings, radii_nm, valid, target_nm: float):
    """Returns (setting, predicted radius nm, how) with how in {"interpolated", "nearest", "none"}."""
    s, r = np.asarray(settings, float), np.asarray(radii_nm, float)
    ok = np.asarray(valid, bool) & np.isfinite(r)
    if not ok.any():
        return None, float("nan"), "none"
    best = None
    for i in range(len(s) - 1):
        if not (ok[i] and ok[i + 1]) or r[i] == r[i + 1]:
            continue
        lo, hi = sorted((r[i], r[i + 1]))
        if lo <= target_nm <= hi:
            slope = abs((r[i + 1] - r[i]) / (s[i + 1] - s[i]))
            x = s[i] + (target_nm - r[i]) * (s[i + 1] - s[i]) / (r[i + 1] - r[i])
            if best is None or slope < best[0]:
                best = (slope, float(x))
    if best is not None:
        return best[1], float(target_nm), "interpolated"
    k = int(np.argmin(np.where(ok, np.abs(r - target_nm), np.inf)))
    return float(s[k]), float(r[k]), "nearest"


def stigmator_response(e0, probes) -> np.ndarray:
    """R (2x2): change of the ellipticity vector per unit stigmator. probes: [(stigmator step (2,), e (2,)), ...]."""
    S = np.array([np.asarray(st, float) for st, _ in probes]).T
    D = np.array([np.asarray(e, float) - np.asarray(e0, float) for _, e in probes]).T
    if abs(np.linalg.det(S)) < 1e-300:
        raise ValueError("stigmator probe steps are not independent")
    return D @ np.linalg.inv(S)


def stigmator_step(e, R, max_step: float | None = None, max_cond: float = 50.0) -> np.ndarray:
    """Stigmator change that nulls the ellipticity vector ``e`` under the measured response ``R``."""
    R = np.asarray(R, float)
    if not np.isfinite(R).all() or np.linalg.cond(R) > max_cond:
        raise ValueError("stigmator response is singular (cond %.1f)" % np.linalg.cond(R))
    d = -np.linalg.solve(R, np.asarray(e, float))
    n = float(np.linalg.norm(d))
    return d * (max_step / n) if (max_step and n > max_step) else d


def fit_crossover(settings, radii_nm, valid=None):
    """r^2 = w0^2 + k^2 (I - Ic)^2  ->  dict(Ic, k (nm per unit), w0 (nm), rms_nm, ok). Needs >= 4 valid points on
    both sides of the minimum; ok is False when the parabola in r^2 opens downwards or the minimum is outside."""
    s, r = np.asarray(settings, float), np.asarray(radii_nm, float)
    ok = np.isfinite(r) & (np.ones(len(r), bool) if valid is None else np.asarray(valid, bool))
    out = {"Ic": float("nan"), "k": float("nan"), "w0": float("nan"), "rms_nm": float("nan"), "ok": False}
    if ok.sum() < 4:
        return out
    s0 = float(s[ok].mean())
    a, b, c = np.polyfit(s[ok] - s0, r[ok] ** 2, 2)
    if a <= 0:
        return out
    Ic = s0 - b / (2 * a)
    w2 = c - b * b / (4 * a)
    k = float(np.sqrt(a))
    pred = np.sqrt(np.clip(max(w2, 0.0) + a * (s[ok] - Ic) ** 2, 0, None))
    out.update(Ic=float(Ic), k=k, w0=float(np.sqrt(max(w2, 0.0))), rms_nm=float(np.sqrt(np.mean((pred - r[ok]) ** 2))),
               ok=bool(s[ok].min() < Ic < s[ok].max()))
    return out


def setting_for_radius(fit: dict, target_nm: float, side: int = 1) -> float:
    """Setting on the chosen side of the crossover (+1: above) where the fitted radius equals the target (the
    crossover itself when the target is below the smallest spot w0)."""
    d = np.sqrt(max(float(target_nm) ** 2 - fit["w0"] ** 2, 0.0)) / fit["k"]
    return float(fit["Ic"] + (1 if side >= 0 else -1) * d)
