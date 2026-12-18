"""Beam-disc eye: an IMAGE-mode frame of the condensed beam -> illuminated disc radius and centre (nm, detector
frame, relative to the frame centre), and the peak dose rate of a frame (e / native px / s) from counts.

The disc is the lit area above a fraction of the (smoothed) peak, as an operator judges it on the screen; radius from
the area (sqrt(A/pi)), centre from the intensity-weighted centroid of the lit area. A disc touching the frame edge is
flagged invalid (radius underestimated). Knows nothing of lenses, spot size or intensity settings.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter, label

EYE_ID = "beam_disc"
VERSION = "0.1"


def observe_disc(pixels: np.ndarray, nm_per_px: float, frac: float = 0.25):
    img = gaussian_filter(np.asarray(pixels, float), 1.0)
    peak = float(img.max())
    if peak <= 0:
        return {"valid": False, "radius_nm": math.nan, "centre_nm": (math.nan, math.nan), "quality": {"peak": peak}}
    lit = img > frac * peak
    lab, n = label(lit)
    if n == 0:
        return {"valid": False, "radius_nm": math.nan, "centre_nm": (math.nan, math.nan), "quality": {"peak": peak}}
    k = int(np.argmax(np.bincount(lab.ravel())[1:])) + 1                 # largest lit component
    m = lab == k
    ys, xs = np.nonzero(m)
    w = img[m]
    cx, cy = float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())
    ny, nx = img.shape
    r_px = math.sqrt(m.sum() / math.pi)
    touches = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    # radius uncertainty: one pixel of edge position
    bg = float(np.median(img))
    contrast = peak / (bg + 1.0)
    compact = m.sum() < 0.25 * img.size
    return {"valid": (not touches) and m.sum() >= 12 and contrast >= 10.0 and compact, "radius_nm": r_px * nm_per_px, "radius_sigma_nm": nm_per_px,
            "centre_nm": ((cx - (nx - 1) / 2) * nm_per_px, -(cy - (ny - 1) / 2) * nm_per_px),
            "quality": {"peak": peak, "n_lit": float(m.sum()), "touches_edge": float(touches), "contrast": contrast}}


def peak_dose_rate(pixels: np.ndarray, counts_per_e: float, exposure_s: float, native_px_per_px: float = 1.0):
    """Peak e / native px / s from the brightest pixel (counts -> electrons -> per native pixel -> per second)."""
    peak = float(np.max(pixels))
    return peak / max(counts_per_e, 1e-12) / max(native_px_per_px, 1e-12) / max(exposure_s, 1e-12)
