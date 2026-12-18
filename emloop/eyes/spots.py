"""Spot eye: a diffraction frame -> transmitted beam, Bragg spot list, lattice origin (detector frame, mrad).

Contract (ADR 0009): input = pixels + Sampling (mrad/px); output = physical features with uncertainty and a validity
flag. It knows nothing about controls, holder angles, the specimen or the phase.

Features produced (all detector frame, x right, y UP, mrad):
- ``direct_beam_position``: transmitted-beam centre relative to the frame centre (+ peak counts, saturation flag).
- ``spot_list``: Bragg spots relative to the LATTICE ORIGIN: positions (n,2), integrated counts I and sigma_I.
- ``lattice_origin_offset``: lattice origin minus transmitted beam. On a real column this is ~0; on the EDMORE twin
  it equals the hidden beam tilt tau (measured 2026-12-14: Au seed 402 offset (3.10,-0.08) vs tau (3.20,-0.12);
  after nulling tau (-0.11,0.08)). The eye only REPORTS the offset; interpreting it as tau is a solver/config
  decision (response status ``source_read``).

Spot detection and fitting wrap ``zone_axis/spots.py`` (pure image processing, no twin internals).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

_ZA = Path(__file__).resolve().parents[2] / "zone_axis"
if str(_ZA) not in sys.path:
    sys.path.insert(0, str(_ZA))
import spots as _za_spots  # noqa: E402  (zone_axis/spots.py)

EYE_ID = "spots"
VERSION = "0.1"


@dataclass
class SpotResult:
    valid: bool
    beam_px: tuple[float, float]
    beam_peak: float
    beam_saturated: bool
    beam_mrad: tuple[float, float]                 # relative to the frame centre
    origin_px: tuple[float, float] | None
    lattice_offset_mrad: tuple[float, float]       # origin - beam
    lattice_offset_sigma: float
    pos: np.ndarray                                # (n,2) mrad relative to the lattice origin, y up
    I: np.ndarray
    sigma_I: np.ndarray
    pairs: list = field(default_factory=list)      # Friedel pairs (i, j) indices into pos
    n_pairs: int = 0
    quality: dict = field(default_factory=dict)
    pos_px: np.ndarray | None = None               # raw spot positions (px), for re-referencing to an alternative origin
    origin_alternatives_mrad: list = field(default_factory=list)   # other origin hypotheses, offset from the beam


def find_direct_beam(img: np.ndarray, sat_level: float | None = None):
    """Brightest smoothed peak = transmitted beam when it is NOT under the stop. Returns ((x, y) px, peak, saturated)."""
    g = gaussian_filter(img.astype(float), 1.0)
    iy, ix = np.unravel_index(int(np.argmax(g)), g.shape)
    peak = float(img.max())
    sat = bool(sat_level is not None and peak >= sat_level)
    return (float(ix), float(iy)), peak, sat


def lattice_origin(P: np.ndarray, I: np.ndarray, beam_px, tol_px: float = 2.0, top: int = 30):
    """Origin of the Bragg lattice from Friedel symmetry: candidate = midpoint of two spots; score = number of spots
    whose mirror image is also a spot; ties broken by proximity to the transmitted beam (a half-lattice point scores
    the same on a sparse F-centred net). Refined as the intensity-weighted mean of the matched pair midpoints."""
    n = len(P)
    if n < 2:
        return None, [], float("nan")
    idx = np.argsort(-I)[:top]
    Q = P[idx]
    best = None
    cands = []
    for a in range(len(Q)):
        for b in range(a + 1, len(Q)):
            o = (Q[a] + Q[b]) / 2
            q = P - o
            d = np.linalg.norm(q[:, None, :] + q[None, :, :], axis=2)
            np.fill_diagonal(d, 1e9)
            key = (int((d.min(1) < tol_px).sum()), -float(np.linalg.norm(o - beam_px)))
            cands.append((key, o))
            if best is None or key > best[0]:
                best = (key, o)
    o = best[1]
    pairs = []
    for _ in range(3):
        q = P - o
        d = np.linalg.norm(q[:, None, :] + q[None, :, :], axis=2)
        np.fill_diagonal(d, 1e9)
        j = d.argmin(1)
        pairs = [(i, int(j[i])) for i in range(n) if i < j[i] and j[j[i]] == i and d[i, j[i]] < tol_px]
        if not pairs:
            break
        w = np.array([min(I[i], I[k]) for i, k in pairs])
        mids = np.array([(P[i] + P[k]) / 2 for i, k in pairs])
        o = (mids * w[:, None]).sum(0) / w.sum()
    if pairs:
        mids = np.array([(P[i] + P[k]) / 2 for i, k in pairs])
        sd = float(np.sqrt(((mids - o) ** 2).sum(1).mean() / max(len(pairs), 1))) if len(pairs) > 1 else tol_px / 2
    else:
        sd = float("nan")
    # distinct alternatives (a sparse net has half-lattice ambiguities): best-scoring first, >= 3 px apart
    cands.sort(key=lambda c: c[0], reverse=True)
    alts = []
    for key, c in cands:
        if key[0] < 2:
            break
        if all(np.linalg.norm(c - a) > 3.0 for a in alts):
            alts.append(c)
        if len(alts) >= 4:
            break
    lattice_origin.alternatives = alts
    return o, pairs, sd


def _in_stop_zone(P: np.ndarray, tip_px, half_widths, shape) -> np.ndarray:
    """True for detections on the beam-stop shadow (round tip of radius r_tip incl. its halo, rod of half-width w
    running to the bottom edge) or within 14 px of the frame edge. Geometry from the instrument description."""
    r_tip, w = half_widths
    nx, ny = shape
    x, y = P[:, 0], P[:, 1]
    return ((np.hypot(x - tip_px[0], y - tip_px[1]) < r_tip) | ((np.abs(x - tip_px[0]) < w) & (y > tip_px[1]))
            | (x < 14) | (y < 14) | (x > nx - 14) | (y > ny - 14))


def observe_pattern(pixels: np.ndarray, mrad_per_px: float, snr_min: float = 12.0, sat_level: float | None = None,
                    kernel_half: int = 7, beam_hint_px=None, spot_radius_px: float = 8.0, max_spots: int = 40,
                    stop_mask_px: tuple = (75.0, 32.0)) -> SpotResult:
    """beam_hint_px: expected transmitted-beam position (a physical hint, e.g. the stop tip it was centred under).
    With a hint the beam is taken as stopped: the spot kernel is a disc of ``spot_radius_px`` (not the beam image)."""
    img = np.nan_to_num(np.asarray(pixels, float), nan=0.0, posinf=np.finfo(np.float32).max)
    (bx, by), peak, sat = find_direct_beam(img, sat_level)
    if beam_hint_px is not None:
        bx, by = float(beam_hint_px[0]), float(beam_hint_px[1])
        k = _za_spots.disc_kernel(float(spot_radius_px), 1.5)
    else:
        try:
            k = _za_spots.estimate_kernel(img, (bx, by), half=kernel_half)
            if not np.isfinite(k).all() or k.sum() <= 0:
                raise ValueError
        except Exception:
            k = _za_spots.disc_kernel(3.0)
    r = _za_spots.extract_spots(img, k, mrad_per_px, centre_guess=(bx, by), beamstop=beam_hint_px is not None,
                                snr_min=snr_min, max_spots=max_spots,
                                beam_search_px=40.0 if beam_hint_px is not None else 12.0)
    P, I, sI = r["pos_px"], r["I"], r["sigma_I"]
    b = np.array(r["beam"]["centre_px"], float)
    ny, nx = img.shape
    if beam_hint_px is not None and len(P):         # drop detections on the stop shadow edges / tip halo / frame edge
        keep = ~_in_stop_zone(P, (bx, by), stop_mask_px, (nx, ny))
        P, I, sI = P[keep], I[keep], sI[keep]
    beam_mrad = ((b[0] - (nx - 1) / 2) * mrad_per_px, -(b[1] - (ny - 1) / 2) * mrad_per_px)
    o, pairs, sd = lattice_origin(P, I, b)
    if o is None:
        return SpotResult(False, tuple(b), peak, sat, beam_mrad, None, (math.nan, math.nan), math.nan,
                          np.zeros((0, 2)), np.zeros(0), np.zeros(0), [], 0, {"n_spots": float(len(I))})
    off = ((o[0] - b[0]) * mrad_per_px, -(o[1] - b[1]) * mrad_per_px)
    pos = np.stack([(P[:, 0] - o[0]) * mrad_per_px, -(P[:, 1] - o[1]) * mrad_per_px], 1) if len(P) else np.zeros((0, 2))
    valid = len(pairs) >= 2 and not sat
    q = {"n_spots": float(len(I)), "n_pairs": float(len(pairs)), "beam_peak": peak, "spot_counts": float(I.sum()),
         "origin_sigma_px": sd}
    alts = [((a[0] - b[0]) * mrad_per_px, -(a[1] - b[1]) * mrad_per_px) for a in getattr(lattice_origin, "alternatives", [])]
    return SpotResult(valid, tuple(b), peak, sat, beam_mrad, tuple(o), off, sd * mrad_per_px, pos, I, sI, pairs,
                      len(pairs), q, pos_px=P, origin_alternatives_mrad=alts)


def rereference(res: SpotResult, offset_mrad, mrad_per_px: float) -> np.ndarray:
    """Spot positions (mrad, y up) relative to another origin given as an offset from the transmitted beam."""
    b = np.array(res.beam_px)
    o = b + np.array([offset_mrad[0], -offset_mrad[1]]) / mrad_per_px
    return np.stack([(res.pos_px[:, 0] - o[0]) * mrad_per_px, -(res.pos_px[:, 1] - o[1]) * mrad_per_px], 1)


def to_features(res: SpotResult, frame_id: str = ""):
    """Features as plain dicts (converted to emloop.core.types.Feature by the Eye wrapper once core v0 lands)."""
    src = f"{EYE_ID}@{VERSION}"
    s_o = res.lattice_offset_sigma if np.isfinite(res.lattice_offset_sigma) else 1.0
    return [
        dict(quantity="direct_beam_position", value=np.array(res.beam_mrad), unit="mrad", cov=np.eye(2) * 0.05 ** 2,
             frame="detector", valid=not res.beam_saturated, source=src, inputs=(frame_id,),
             quality={"peak_counts": res.beam_peak}),
        dict(quantity="spot_list", value={"pos": res.pos, "I": res.I, "sigma_I": res.sigma_I,
                                          "pairs": res.pairs}, unit="mrad", cov=np.eye(2) * 0.05 ** 2,
             frame="detector", valid=res.valid, source=src, inputs=(frame_id,), quality=res.quality),
        dict(quantity="lattice_origin_offset", value=np.array(res.lattice_offset_mrad), unit="mrad",
             cov=np.eye(2) * max(s_o, 0.05) ** 2, frame="detector", valid=res.valid and res.n_pairs >= 3,
             source=src, inputs=(frame_id,), quality={"n_pairs": float(res.n_pairs)}),
    ]


def radial_median(img: np.ndarray, centre, width_px: float = 1.0) -> np.ndarray:
    """Azimuthal median of the image around ``centre`` as an image (rotationally symmetric background: halo of the
    stopped beam, amorphous rings). Bragg spots are compact in azimuth and survive its subtraction."""
    ny, nx = img.shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - centre[0], yy - centre[1]) / width_px
    ri = r.astype(int)
    order = np.argsort(ri.ravel())
    rs, vs = ri.ravel()[order], img.ravel()[order]
    edges = np.flatnonzero(np.diff(rs)) + 1
    med = np.zeros(rs.max() + 1)
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(rs)]):
        med[rs[a]] = np.median(vs[a:b])
    return med[ri]


def detect(pixels: np.ndarray, mrad_per_px: float, beam_px, snr_min: float = 8.0, spot_radius_px: float = 8.0,
           max_spots: int = 60, stop_mask_px: tuple = (75.0, 32.0), remove_rings: bool = False) -> dict:
    """Reflections of a pattern taken with the transmitted beam under the stop at ``beam_px`` (a physical position,
    e.g. where the stop tip is). No lattice-origin search: positions are relative to ``beam_px``.
    Returns pos_mrad (n,2; y up), I (n,; counts), pos_px (n,2), peak_px (n,; max pixel value in each spot)."""
    img = np.nan_to_num(np.asarray(pixels, float), nan=0.0, posinf=np.finfo(np.float32).max)
    ny, nx = img.shape
    if remove_rings:                                  # diffuse halo / amorphous rings: subtract the azimuthal median
        img = img - radial_median(img, beam_px)
    k = _za_spots.disc_kernel(float(spot_radius_px), 1.5)
    r = _za_spots.extract_spots(img, k, mrad_per_px, centre_guess=tuple(beam_px), beamstop=True, snr_min=snr_min,
                                max_spots=max_spots, beam_search_px=1.0)
    P, I = np.asarray(r["pos_px"], float).reshape(-1, 2), np.asarray(r["I"], float)
    if len(P):
        keep = ~_in_stop_zone(P, beam_px, stop_mask_px, (nx, ny))
        P, I = P[keep], I[keep]
    pos = np.stack([(P[:, 0] - beam_px[0]) * mrad_per_px, -(P[:, 1] - beam_px[1]) * mrad_per_px], 1) if len(P) \
        else np.zeros((0, 2))
    pk = np.array([img[max(0, int(y) - 3):int(y) + 4, max(0, int(x) - 3):int(x) + 4].max() for x, y in P]) \
        if len(P) else np.zeros(0)
    return {"pos_mrad": pos, "I": I, "pos_px": P, "peak_px": pk, "n": len(I)}
