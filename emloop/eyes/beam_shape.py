"""Beam-shape eye: an IMAGE-mode frame of the condensed beam -> the ellipse of the illuminated area.

Second moments of the lit area (pixels above a fraction of the smoothed peak, largest component) give the semi-axes
a >= b (nm; 2 sqrt(eigenvalue): exact for a uniform ellipse), the orientation phi of the long axis (detector frame,
x right, y up) and the ellipticity vector
    e = (a - b) / (a + b) * (cos 2 phi, sin 2 phi),
which is linear in the condenser astigmatism away from the line foci (a solver nulls it with the stigmator). Also
the centre (nm, relative to the frame centre, y up) and the area-equivalent radius. Knows nothing of lenses or
stigmators.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter, label

EYE_ID = "beam_shape"
VERSION = "0.1"


def observe_shape(pixels: np.ndarray, nm_per_px: float, frac: float = 0.25, min_px: int = 12, min_contrast: float = 10.0):
    img = gaussian_filter(np.asarray(pixels, float), 1.0)
    bad = {"valid": False, "a_nm": math.nan, "b_nm": math.nan, "phi_rad": math.nan, "ellipticity": (math.nan, math.nan),
           "radius_nm": math.nan, "centre_nm": (math.nan, math.nan), "quality": {}}
    peak = float(img.max())
    if peak <= 0:
        return bad
    lab, n = label(img > frac * peak)
    if n == 0:
        return bad
    k = int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
    m = lab == k
    ys, xs = np.nonzero(m)
    w = img[m]
    cx, cy = float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())
    dx, dy = xs - cx, -(ys - cy)                                   # y up
    sxx, syy, sxy = (w * dx * dx).sum() / w.sum(), (w * dy * dy).sum() / w.sum(), (w * dx * dy).sum() / w.sum()
    ev, evec = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]) + np.eye(2) / 12.0)   # + pixel second moment
    a, b = 2.0 * math.sqrt(ev[1]) * nm_per_px, 2.0 * math.sqrt(ev[0]) * nm_per_px
    phi = math.atan2(evec[1, 1], evec[0, 1])
    e = (a - b) / (a + b)
    ny, nx = img.shape
    touches = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    contrast = peak / (float(np.median(img)) + 1.0)
    valid = (not touches) and m.sum() >= min_px and contrast >= min_contrast and m.sum() < 0.25 * img.size
    return {"valid": bool(valid), "a_nm": a, "b_nm": b, "phi_rad": phi,
            "ellipticity": (e * math.cos(2 * phi), e * math.sin(2 * phi)),
            "radius_nm": math.sqrt(m.sum() / math.pi) * nm_per_px, "radius_sigma_nm": nm_per_px,
            "centre_nm": ((cx - (nx - 1) / 2) * nm_per_px, -(cy - (ny - 1) / 2) * nm_per_px),
            "quality": {"peak": peak, "n_lit": float(m.sum()), "touches_edge": float(touches), "contrast": contrast}}
