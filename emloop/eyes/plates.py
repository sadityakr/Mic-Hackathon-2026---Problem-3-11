"""Plate eye: flat faceted plates (prisms, platelets, flakes with straight edges) in ONE bright-field image.

Contract (ADR 0009): pixels + nm/px in, physical features out. Nothing about the instrument or the specimen; every
parameter is a physical quantity (nm) or a dimensionless significance.

A thin plate lying flat has no compact dark core: defocused, it is a closed Fresnel-fringed OUTLINE around an
interior that is as grey as the background, and a blob filter answers on its corners or not at all. Closer to
focus a strongly scattering plate is a uniformly darker polygon. Both are one thing to this eye: a connected
strong-contrast structure of bounded size that, with its holes filled, is a compact convex polygon and is bounded by
background on all sides. Long, branched or concave structures (support strands, hole edges) are never reported.

Per plate, in the detector frame (x right, y down, origin at the frame centre, nm): the centroid of the filled
outline, its size (diameter of the circle of equal area), the outline polygon (``PlateList.outlines``, vertices in
nm) with its number of vertices, each with a 1-sigma uncertainty, and a confidence. The fringe makes the apparent
outline larger than the plate by about one fringe width on every side: the centroid is unbiased, the size is not
(``sigma_size_nm`` says so).

``value`` columns of the "plate_list" feature: see ``COLUMNS``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi

from emloop.core.types import Feature

EYE_ID = "plates"
EYE_VERSION = "0.1"

COLUMNS = ("x_nm", "y_nm", "size_nm", "sigma_xy_nm", "sigma_size_nm", "n_vertices", "solidity", "aspect",
           "confidence", "contrast_z", "clipped", "on_support", "isolation_nm", "angle_rad")


@dataclass
class PlateList:
    """Plates sorted by confidence (descending). ``table`` has ``COLUMNS``; ``outlines[i]`` is (n_vertices, 2) nm."""
    table: np.ndarray
    outlines: list
    valid: bool
    quality: dict = field(default_factory=dict)
    pixel_nm: float = 1.0
    shape: tuple = (0, 0)

    def __len__(self):
        return len(self.table)

    def col(self, name):
        return self.table[:, COLUMNS.index(name)]


def _mad(a):
    a = np.asarray(a).ravel()
    return 1.4826 * np.median(np.abs(a - np.median(a))) + 1e-12


def _noise_sigma(x):
    d = np.concatenate([np.diff(x, axis=0).ravel(), np.diff(x, axis=1).ravel()])
    return _mad(d) / np.sqrt(2.0)


def detect_plates(pixels: np.ndarray, pixel_nm: float, size_range_nm=(20.0, 400.0), detail_nm: float = 5.0,
                  z_bold: float = 6.0, min_solidity: float = 0.8, min_aspect: float = 0.45,
                  isolation_nm: float = 20.0, polygon_tolerance: float = 0.06, max_objects: int = 50) -> PlateList:
    """Compact convex plates of ``size_range_nm`` (see the module docstring).

    ``detail_nm``: smoothing of the contrast mask (at least 2 px), so that the mask means the same thing at every
    sampling. ``z_bold``: significance of the contrast-energy mask (robust z of the local contrast energy). ``min_solidity``: filled area / area of the convex hull.
    ``min_aspect``: short / long side of the hull's bounding rectangle. ``isolation_nm``: clear background required
    around the outline. ``polygon_tolerance``: vertex tolerance of the outline polygon as a fraction of its perimeter."""
    x = np.asarray(pixels, np.float64)
    if x.ndim != 2:
        raise ValueError("pixels must be 2-D")
    H, W = x.shape
    px = float(pixel_nm)
    lo, hi = float(size_range_nm[0]), float(size_range_nm[1])
    sm = max(2.0, detail_nm / px)
    bg = float(np.clip(3.0 * hi / px, 10.0 * sm, 0.25 * min(H, W)))
    n = (x - ndi.gaussian_filter(x, bg, mode="reflect")) / _noise_sigma(x)
    # contrast ENERGY, not signed contrast: the dark and the bright fringe of an outline are a pixel or two apart and
    # cancel in a smoothed signed image; their squares add
    fine = ndi.gaussian_filter(n, 0.5 * sm)
    e = ndi.gaussian_filter(fine * fine, sm)
    z = (e - np.median(e)) / _mad(e)
    mask = ndi.binary_closing(z > z_bold, iterations=1)
    lab, nl = ndi.label(mask, structure=np.ones((3, 3)))
    quality = {"n_strong_components": float(nl), "smoothing_px": float(sm)}
    objs = []
    r_iso = int(max(2, round(isolation_nm / px)))
    fringe = 1.5 * sm                                              # the outline is wider than the plate by about this
    for i, sl in enumerate(ndi.find_objects(lab)):
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        ext = float(np.hypot(h, w))
        if max(h, w) * px > 1.6 * hi + 2 * fringe * px or ext * px < 0.7 * lo:
            continue
        y0, y1 = max(sl[0].start - r_iso - 1, 0), min(sl[0].stop + r_iso + 1, H)
        x0, x1 = max(sl[1].start - r_iso - 1, 0), min(sl[1].stop + r_iso + 1, W)
        own = lab[y0:y1, x0:x1] == i + 1
        # outline at a fraction of the structure's own peak energy: the mask threshold sits far out on the flank of
        # a strong fringe and would inflate the size
        zloc = z[y0:y1, x0:x1]
        core = own & (zloc > 0.3 * float(zloc[own].max()))
        filled = ndi.binary_fill_holes(own)
        yy, xx = np.nonzero(core)
        hull = cv2.convexHull(np.stack([xx, yy], 1).astype(np.int32).reshape(-1, 1, 2))
        ha = float(cv2.contourArea(hull))
        if ha < 9.0:
            continue
        hull_own = cv2.convexHull(np.stack(np.nonzero(own)[::-1], 1).astype(np.int32).reshape(-1, 1, 2))
        area = float(filled.sum()) * ha / max(float(cv2.contourArea(hull_own)), 1.0)   # solidity from the full mask
        d_eq = 2.0 * np.sqrt(ha / np.pi)
        size = (d_eq - fringe) * px
        if not (lo <= size <= hi):
            continue
        solidity = min(area / ha, 1.0)
        (rcx, rcy), (rw, rh), rang = cv2.minAreaRect(hull)
        aspect = min(rw, rh) / max(rw, rh, 1e-6)
        if solidity < min_solidity or aspect < min_aspect:
            continue
        ring = ndi.binary_dilation(filled, iterations=r_iso) & ~filled
        if ring.any() and np.mean(lab[y0:y1, x0:x1][ring] > 0) > 0.05:
            continue                                               # touches another structure: not free-standing
        m = cv2.moments(hull)
        cx, cy = m["m10"] / m["m00"] + x0, m["m01"] / m["m00"] + y0
        per = cv2.arcLength(hull, True)
        poly = cv2.approxPolyDP(hull, polygon_tolerance * per, True)[:, 0, :].astype(float)
        clipped = bool(sl[0].start < 2 or sl[1].start < 2 or sl[0].stop > H - 2 or sl[1].stop > W - 2)
        zc = float(np.percentile(np.abs(z[y0:y1, x0:x1][own]), 75))
        # an outline (or a filled polygon) of N mask pixels above z: significance of the whole structure
        snr = zc * np.sqrt(own.sum() / (np.pi * sm * sm))
        ang = np.radians(rang if rw >= rh else rang + 90.0)
        ang = (ang + np.pi / 2) % np.pi - np.pi / 2
        objs.append(dict(x=cx, y=cy, size=size, s_xy=max(0.5, sm / np.sqrt(max(per / (2 * sm), 1.0))) * px,
                         s_size=fringe * px, nv=len(poly), solidity=solidity, aspect=aspect, z=zc, snr=float(snr),
                         clipped=clipped, poly=(poly + [x0, y0] - [(W - 1) / 2, (H - 1) / 2]) * px, ang=float(ang),
                         label=i + 1, r=0.5 * d_eq))
    # ---- support = the large strong structures; isolation = edge-to-edge distance to anything strong ---------
    big = np.zeros(nl + 1, bool)
    sizes = ndi.sum(mask, lab, index=np.arange(1, nl + 1)) if nl else np.zeros(0)
    for i, sl in enumerate(ndi.find_objects(lab)):
        if sl is not None and (max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * px > 1.6 * hi
                               or sizes[i] * px * px > hi * hi):
            big[i + 1] = True
    support = big[lab]
    quality["support_fraction"] = float(support.mean())
    for o in objs:
        others = (lab > 0) & (lab != o["label"])
        iy, ix = int(np.clip(round(o["y"]), 0, H - 1)), int(np.clip(round(o["x"]), 0, W - 1))
        R = int(min(max(H, W), o["r"] + 600.0 / px))
        ya, yb, xa, xb = max(iy - R, 0), min(iy + R + 1, H), max(ix - R, 0), min(ix + R + 1, W)
        sub = others[ya:yb, xa:xb]
        if sub.any():
            yy, xx = np.nonzero(sub)
            d = float(np.min(np.hypot(yy + ya - o["y"], xx + xa - o["x"]))) - o["r"]
            near_support = bool(support[ya:yb, xa:xb][yy, xx][np.argmin(np.hypot(yy + ya - o["y"], xx + xa - o["x"]))])
        else:
            d, near_support = R - o["r"], False
        o["iso"] = max(d, 0.0) * px
        o["on_support"] = float(near_support and o["iso"] < 0.25 * o["size"])
        shape = 0.5 + 0.5 * min(1.0, (o["solidity"] - min_solidity) / max(1.0 - min_solidity, 1e-6) * 2.0)
        o["conf"] = float(shape / (1.0 + np.exp(-(o["snr"] - 8.0) / 2.0)))
    objs.sort(key=lambda o: -o["conf"])
    objs = objs[:max_objects]
    tab = np.zeros((len(objs), len(COLUMNS)))
    for i, o in enumerate(objs):
        tab[i] = [(o["x"] - (W - 1) / 2) * px, (o["y"] - (H - 1) / 2) * px, o["size"], o["s_xy"], o["s_size"],
                  o["nv"], o["solidity"], o["aspect"], o["conf"], o["z"], float(o["clipped"]), o["on_support"],
                  o["iso"], o["ang"]]
    n_conf = int((tab[:, COLUMNS.index("confidence")] > 0.5).sum()) if len(objs) else 0
    quality.update(n_objects=float(len(objs)), n_confident=float(n_conf))
    return PlateList(tab, [o["poly"] for o in objs], bool(n_conf >= 1), quality, px, (H, W))


class PlateEye:
    """Eye: image -> "plate_list" feature (detector frame, nm). ``hints``: any keyword of ``detect_plates``
    (``size_range_nm``, ``detail_nm``, ``z_bold``, ``min_solidity``, ``min_aspect``, ``isolation_nm``,
    ``polygon_tolerance``). ``cov``: per plate the variance of x and y, (N, 2). The outline polygons are attached as
    ``feature.quality["outlines"]`` is not possible (numbers only); use ``detect_plates`` for them."""
    id = EYE_ID
    version = EYE_VERSION
    accepts = frozenset({"image"})
    produces = frozenset({"plate_list"})
    requires = frozenset()
    PARAMS = ("size_range_nm", "detail_nm", "z_bold", "min_solidity", "min_aspect", "isolation_nm", "polygon_tolerance")

    def observe(self, frames, change=None, hints=None):
        kw = {k: v for k, v in (hints or {}).items() if k in self.PARAMS and v is not None}
        feats = []
        for fv in frames:
            pl = detect_plates(fv.pixels, fv.sampling.pixel, **kw)
            s2 = pl.col("sigma_xy_nm") ** 2 if len(pl) else np.zeros(0)
            feats.append(Feature("plate_list", pl.table.copy(), "nm", np.repeat(s2[:, None], 2, axis=1), "detector",
                                 pl.valid, "%s@%s" % (EYE_ID, EYE_VERSION), (fv.id,),
                                 {k: float(v) for k, v in pl.quality.items()}))
        return feats
