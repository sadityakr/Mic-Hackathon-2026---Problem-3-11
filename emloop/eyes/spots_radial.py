"""Radial spot eye: a diffraction frame with a visible direct beam and a KNOWN pattern origin -> Bragg spot list.

Contract (ADR 0009): input = pixels + sampling (mrad/px) + the pattern origin as a physical feature in detector
coordinates (mrad from the frame centre, x right, y up; measured beforehand by an origin eye/solver). Output =
spot positions with uncertainty, integrated counts with uncertainty, a validity flag. The eye never receives stage
angles, instrument parameters, the specimen or a phase, and it does not search for the origin.

Method (written from the AutoZoneAxis method specification, section 2d, general extractor; not validated live):
1. Radial background: the frame is sampled on a polar grid about the origin; the MEDIAN over azimuth at each radius
   is the background profile (a compact Bragg spot cannot set the level of its ring); it is subtracted everywhere.
   This removes the direct-beam halo and diffuse / amorphous scattering.
2. Gaussian smoothing; local maxima over a window; a counts threshold.
3. Sub-pixel position from a quadratic fit to the 3x3 neighbourhood of the smoothed map (gradient and Hessian by
   central differences); a proper maximum and a bounded shift are required.
4. Integrated counts = interpolated peak value x 4 pi sigma^2 (sigma = smoothing width in px): the counts of a spot
   of about the smoothing width. Uncertainties from the residual noise of the background-subtracted map and from
   counting statistics.

Features produced (detector frame, x right, y UP):
- ``spot_list``: positions (n,2) in mrad relative to the lattice origin (= given origin + ``lattice_offset_mrad``),
  counts I, sigma_I, position sigma per spot. With ``wavelength_nm`` given the positions are also reported in 1/nm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

EYE_ID = "spots_radial"
VERSION = "0.1"


@dataclass
class RadialSpotResult:
    valid: bool
    pos: np.ndarray                    # (n,2) mrad relative to the lattice origin, x right, y up
    I: np.ndarray                      # (n,) integrated counts
    sigma_I: np.ndarray                # (n,)
    sigma_pos: np.ndarray              # (n,) mrad, 1 sigma per axis
    pos_px: np.ndarray                 # (n,2) (x, y) px, row 0 = top
    origin_px: tuple[float, float]     # the origin used (x, y) px
    noise_counts: float                # robust sigma of the smoothed, background-subtracted map
    quality: dict = field(default_factory=dict)
    pos_inv_nm: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(len(self.I))


def origin_to_px(origin_mrad, mrad_per_px: float, shape) -> tuple[float, float]:
    """Detector feature (mrad from the frame centre, y up) -> (x, y) pixel position (row 0 = top)."""
    ny, nx = shape
    return ((nx - 1) / 2.0 + float(origin_mrad[0]) / mrad_per_px, (ny - 1) / 2.0 - float(origin_mrad[1]) / mrad_per_px)


def radial_profile(img: np.ndarray, origin_px, r_max_px: float, n_angles: int = 384, step_px: float = 0.25):
    """(radii px, median over azimuth at each radius). Samples falling outside the frame are ignored."""
    r = np.arange(0.0, max(float(r_max_px), step_px) + step_px, step_px)
    th = np.arange(n_angles) * (2.0 * math.pi / n_angles)
    xs = origin_px[0] + r[:, None] * np.cos(th)[None, :]
    ys = origin_px[1] + r[:, None] * np.sin(th)[None, :]
    v = map_coordinates(img, [ys, xs], order=1, mode="constant", cval=np.nan)
    ok = np.isfinite(v)
    with np.errstate(all="ignore"):
        prof = np.nanmedian(np.where(ok, v, np.nan), axis=1)
    enough = ok.sum(1) >= max(8, n_angles // 8)
    if not enough.any():
        return r, np.zeros_like(r)
    prof = np.interp(r, r[enough], prof[enough])                 # rings mostly off the frame take the nearest value
    return r, prof


def radial_subtract(img: np.ndarray, origin_px, r_max_px: float, n_angles: int = 384, step_px: float = 0.25):
    """Image minus its azimuthal-median background about ``origin_px``. Returns (subtracted, radii, profile)."""
    r, prof = radial_profile(img, origin_px, r_max_px, n_angles, step_px)
    ny, nx = img.shape
    yy, xx = np.mgrid[:ny, :nx]
    rr = np.hypot(xx - origin_px[0], yy - origin_px[1])
    return img - np.interp(rr, r, prof), r, prof


def observe(pixels: np.ndarray, mrad_per_px: float, origin_mrad=(0.0, 0.0), lattice_offset_mrad=(0.0, 0.0), *,
            smooth_mrad: float = 0.49, window_mrad: float = 0.82, min_counts: float = 4.0,
            beam_exclusion_mrad: float = 3.75, edge_mrad: float = 1.6, q_range_mrad=(4.0, 24.0),
            max_shift_px: float = 0.85, background_max_mrad: float = 26.0, background_angles: int = 384,
            background_step_px: float = 0.25, pixel_centre_offset_px: float = 0.0,
            saturation_counts: float | None = None, max_spots: int = 400, wavelength_nm: float | None = None,
            counts_per_e: float | None = None) -> RadialSpotResult:
    """Spots of one pattern.

    origin_mrad: pattern origin (direct beam) as a detector feature, mrad from the frame centre, y up.
    lattice_offset_mrad: lattice origin minus direct beam (0 on an aligned column), subtracted from the positions.
    pixel_centre_offset_px: detector convention, added to (peak - origin) on both pixel axes before the conversion
    (0 = pixel centres at integer coordinates).
    counts_per_e: detector gain (sampling), for the counting-statistics part of the uncertainties; None = one count
    per detected quantum (conservative for a detector that gives less than one count per electron).
    """
    img = np.nan_to_num(np.asarray(pixels, float), nan=0.0, posinf=float(np.finfo(np.float32).max))
    ny, nx = img.shape
    px = float(mrad_per_px)
    o = origin_to_px(origin_mrad, px, img.shape)
    empty = np.zeros((0, 2))

    def _result(valid, P=empty, I=np.zeros(0), sI=np.zeros(0), sP=np.zeros(0), Ppx=empty, noise=math.nan, q=None):
        inv = P / (float(wavelength_nm) * 1e3) if wavelength_nm else None
        return RadialSpotResult(bool(valid), P, I, sI, sP, Ppx, o, float(noise), q or {}, inv)

    r_max = min(min(nx, ny) / 2.0, background_max_mrad / px)
    sub, _, prof = radial_subtract(img, o, r_max, background_angles, background_step_px)
    sig_px = smooth_mrad / px
    sm = gaussian_filter(sub, sig_px, mode="nearest")
    med = float(np.median(sm))
    noise = 1.4826 * float(np.median(np.abs(sm - med)))
    win = max(1, int(round(window_mrad / px)))
    is_max = (sm == maximum_filter(sm, size=2 * win + 1, mode="nearest")) & (sm > float(min_counts))
    ys, xs = np.nonzero(is_max)
    quality = {"n_candidates": float(len(xs)), "noise_counts": noise,
               "background_at_exclusion": float(np.interp(beam_exclusion_mrad / px, np.arange(len(prof)) *
                                                           background_step_px, prof)),
               "saturated_px": float((img >= saturation_counts).sum()) if saturation_counts else 0.0}
    if not len(xs):
        quality["n_spots"] = 0.0
        return _result(True, noise=noise, q=quality)
    r_o = np.hypot(xs - o[0], ys - o[1]) * px
    edge = np.minimum.reduce([xs, ys, nx - 1 - xs, ny - 1 - ys]) * px
    keep = (r_o >= beam_exclusion_mrad) & (edge >= edge_mrad) & (xs >= 1) & (ys >= 1) & (xs <= nx - 2) & (ys <= ny - 2)
    xs, ys = xs[keep], ys[keep]
    P, Ppx, I, sI, sP = [], [], [], [], []
    gain_area = 4.0 * math.pi * sig_px ** 2
    cpe = float(counts_per_e) if counts_per_e else 1.0
    for x, y in zip(xs, ys):
        c = sm[y, x]
        gx = 0.5 * (sm[y, x + 1] - sm[y, x - 1])
        gy = 0.5 * (sm[y + 1, x] - sm[y - 1, x])
        hxx = sm[y, x + 1] - 2 * c + sm[y, x - 1]
        hyy = sm[y + 1, x] - 2 * c + sm[y - 1, x]
        hxy = 0.25 * (sm[y + 1, x + 1] - sm[y + 1, x - 1] - sm[y - 1, x + 1] + sm[y - 1, x - 1])
        det = hxx * hyy - hxy * hxy
        if not (det > 0 and hxx < 0 and hyy < 0):
            continue
        dx = -(hyy * gx - hxy * gy) / det
        dy = -(hxx * gy - hxy * gx) / det
        if math.hypot(dx, dy) > max_shift_px:
            continue
        peak = c + 0.5 * (gx * dx + gy * dy)
        fx, fy = x + dx, y + dy
        qx = (fx - o[0] + pixel_centre_offset_px) * px - float(lattice_offset_mrad[0])
        qy = -(fy - o[1] + pixel_centre_offset_px) * px - float(lattice_offset_mrad[1])
        qn = math.hypot(qx, qy)
        if not (q_range_mrad[0] < qn < q_range_mrad[1]):
            continue
        flux = peak * gain_area
        n_e = max(flux, 0.0) / cpe                                # detected quanta in the spot
        # map noise integrated over the spot footprint + counting statistics
        s_flux = math.sqrt((noise * gain_area) ** 2 + n_e * cpe * cpe)
        # position sigma per axis: a blob of the smoothing width in map noise + counting statistics of the spot
        s_pos = math.hypot(math.sqrt(2.0) * sig_px * noise / max(peak, 1e-9),
                           math.sqrt(2.0) * sig_px / math.sqrt(max(n_e, 1.0)))
        P.append((qx, qy)); Ppx.append((fx, fy)); I.append(flux); sI.append(s_flux)
        sP.append(max(s_pos, 0.002) * px)                         # floor: bias of the quadratic peak fit
    if not P:
        quality["n_spots"] = 0.0
        return _result(True, noise=noise, q=quality)
    P, Ppx, I, sI, sP = np.array(P), np.array(Ppx), np.array(I), np.array(sI), np.array(sP)
    order = np.argsort(-I, kind="stable")[:max_spots]
    P, Ppx, I, sI, sP = P[order], Ppx[order], I[order], sI[order], sP[order]
    quality.update(n_spots=float(len(I)), spot_counts=float(I.sum()), strongest_counts=float(I[0]))
    return _result(True, P, I, sI, sP, Ppx, noise, quality)


def friedel_origin_offset(pos_mrad: np.ndarray, tol_mrad: float = 0.3):
    """Self-check of the origin from the pattern itself: +g and -g of a plane lie symmetrically about the lattice
    origin, so half the sum of a mutual-nearest Friedel pair is the offset of the true origin from the one used.
    Returns (offset (2,) mrad, sigma mrad, number of pairs); (nan, nan), nan, 0 without pairs. Only pairs seen in
    this pattern count, so the value is biased when the two spots of a pair are cut differently by the Ewald sphere:
    a check for gross errors (a wrong origin, a detector convention), not a refinement."""
    P = np.asarray(pos_mrad, float).reshape(-1, 2)
    half = []
    if len(P) >= 2:
        d = np.linalg.norm(P[:, None, :] + P[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        j = d.argmin(1)
        for i in range(len(P)):
            if i < j[i] and j[j[i]] == i and d[i, j[i]] < tol_mrad:
                half.append(0.5 * (P[i] + P[j[i]]))
    if not half:
        return np.array([math.nan, math.nan]), math.nan, 0
    half = np.array(half)
    off = np.median(half, axis=0)
    sig = 1.4826 * float(np.median(np.abs(half - off))) / math.sqrt(len(half)) if len(half) > 1 else math.nan
    return off, sig, len(half)


def to_features(res: RadialSpotResult, frame_id: str = ""):
    """Features as plain dicts (same shape as ``emloop.eyes.spots.to_features``)."""
    src = f"{EYE_ID}@{VERSION}"
    s = float(np.median(res.sigma_pos)) if res.n else 0.05
    value = {"pos": res.pos, "I": res.I, "sigma_I": res.sigma_I, "sigma_pos": res.sigma_pos, "pairs": []}
    if res.pos_inv_nm is not None:
        value["pos_inv_nm"] = res.pos_inv_nm
    off, sig, n_pairs = friedel_origin_offset(res.pos)
    s_o = sig if np.isfinite(sig) else 1.0
    return [dict(quantity="spot_list", value=value, unit="mrad", cov=np.eye(2) * s ** 2, frame="detector",
                 valid=res.valid, source=src, inputs=(frame_id,), quality=res.quality),
            # lattice origin minus the origin the positions refer to (0 when the given origin is right)
            dict(quantity="lattice_origin_offset", value=off, unit="mrad", cov=np.eye(2) * max(s_o, 0.005) ** 2,
                 frame="detector", valid=bool(res.valid and n_pairs >= 3), source=src, inputs=(frame_id,),
                 quality={"n_pairs": float(n_pairs)})]
