"""Facet eye: faceted crystals (closed, straight-edged Fresnel outlines) in ONE defocused bright-field image.

Contract (ADR 0009): pixels + nm/px in, physical features out. Nothing about the instrument or the specimen.

Why a second particle eye. The particle eye (``particles.py``) finds compact blobs. On a support film a piece of
strand texture is a compact blob too, so that eye cannot tell a crystal sitting on a strand from the strand. What
does tell them apart is geometry: out of focus every edge carries a Fresnel fringe pair of width about
``sqrt(wavelength x |defocus|)``. The edge of a support strand is a long OPEN line; the outline of a crystal is a
short CLOSED line, and of a faceted crystal a closed line made of a few straight segments. The eye therefore

1. band-passes the frame at the fringe width and expresses it in noise units, in three views: the dark line, the
   bright line, and both together (absolute contrast). A small crystal on a strand is closed in the polarity of
   its own edge line while the pair of lines together fills its inside; which polarity that is flips with the
   sign of the defocus, so all three are used;
2. thresholds each view at several levels, with hysteresis (an edge lying on the support is weaker than one over
   the vacuum), and collects the regions ENCLOSED by fringe lines: connected components of the fringe-free area
   that do not reach the frame border and are not larger than the largest crystal looked for. Gaps of up to about
   one fringe width in an outline are bridged;
3. joins enclosed regions that share a fringe line (a strand crossing a crystal cuts its inside into two or three
   pieces) into one object and takes the convex hull of the object as its outline, measured on the contrast
   interpolated 4 times (on the pixel grid a 10 px disc and a 10 px square differ by less than the staircase of
   their edges). The same outline is then seen
   in several views; views that agree are grouped and the group is described by its member of median confidence
   (never by its best one), ``n_views`` says how many agreed;
4. measures the outline: centroid, size, aspect, rectangularity (hull area / area of the minimum-area rectangle:
   1 for a rectangle, 0.79 for an ellipse, 0.75 for a regular hexagon, 0.5 for a triangle), the number of straight
   edges of the polygon that approximates the hull, the edge direction, the fringe contrast on the rim, the
   fraction of the rim that carries a fringe, and how many sides run on beyond their corners;
5. reports a confidence that the object is a faceted crystal and not support texture (a rounded hole of the film,
   a sliver between two fringes of one strand, a stretch of strand between two particles) from these shape
   measures and from whether the sides END at the corners (the edges of a strand run on) only.

The fringe width is an INPUT in nm (``fringe_nm``), because it depends on the defocus: a solver or stage computes
it with ``fringe_width_nm(wavelength, defocus)`` from what it set; the eye never sees the defocus. Without it the
eye uses the smallest width its sampling resolves (``min_fringe_px``) and says so in the quality
(``fringe_assumed``). Sizes are in nm; everything in pixels is derived from the sampling.

Limits, by construction: a crystal whose inside is not resolved (side below about ``fringe + 3 px``) has no
enclosed region and is not reported (the blob eye still sees it); an outline cut by the frame border is not
reported; two touching crystals are one object with a low rectangularity; the size carries a systematic error of up to one fringe line
(``sigma_size_nm``), because which side of the line the true edge lies on depends on the sign of the defocus.

Detector frame: x = column to the right, y = row down, origin at the frame centre, nm.

``value`` columns of the "facet_list" feature (see ``COLUMNS``)::

    0 x_nm  1 y_nm  2 size_nm (equivalent diameter of the outline, comparable with the particle eye's size)
    3 side_nm (mean side of the minimum-area rectangle)  4 aspect (long / short side, >= 1)
    5 rectangularity (0..1)  6 n_edges (straight edges of the outline polygon)
    7 edge_angle_rad (direction of the edges; for a rectangle modulo 90 deg, in [0, pi/2))
    8 rim_snr (median fringe contrast on the outline, noise units)  9 closure (fraction of the outline with a fringe)
    10 confidence (faceted crystal, 0..1)  11 sigma_xy_nm  12 sigma_size_nm  13 sigma_angle_rad
    14 n_parts (enclosed regions joined into this object)
    15 continued_sides (sides of the rectangle whose fringe line runs on beyond both corners; 2 = a stretch of
       support strand closed off by two things lying on it, not a crystal)
    16 n_views (of the polarity x level x gap views, how many closed this outline)

Combining with the particle eye: ``confirm_candidates`` (below) marks which blob candidates coincide with a facet
object, so that a ranking can prefer them. It works on arrays or on the list of dicts a stage builds from the
particle table, and needs nothing but positions and sizes in nm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi

from emloop.core.types import Feature

EYE_ID = "facets"
EYE_VERSION = "0.1"

COLUMNS = ("x_nm", "y_nm", "size_nm", "side_nm", "aspect", "rectangularity", "n_edges", "edge_angle_rad",
           "rim_snr", "closure", "confidence", "sigma_xy_nm", "sigma_size_nm", "sigma_angle_rad", "n_parts",
           "continued_sides", "n_views")


def fringe_width_nm(wavelength_nm: float, defocus_nm: float) -> float:
    """Width of the first Fresnel fringe at an edge: sqrt(wavelength x |defocus|). Pure optics; for the caller
    (solver / stage) that knows the defocus it set. 300 kV, 20 um -> 6.3 nm; 4 um -> 2.8 nm."""
    return float(math.sqrt(max(float(wavelength_nm) * abs(float(defocus_nm)), 0.0)))


@dataclass
class FacetList:
    """Objects sorted by confidence (descending). ``table`` has ``COLUMNS`` as columns; ``outlines`` the hull
    polygons in detector nm (for overlays and tests)."""
    table: np.ndarray
    valid: bool
    quality: dict = field(default_factory=dict)
    pixel_nm: float = 1.0
    shape: tuple = (0, 0)
    outlines: list = field(default_factory=list)

    def __len__(self):
        return len(self.table)

    def col(self, name):
        return self.table[:, COLUMNS.index(name)]


def _logistic(x, x0, w):
    return 1.0 / (1.0 + math.exp(-(x - x0) / w))


def _polygon(hull_pts, eps, min_len):
    """Straight-edge polygon of a convex hull within ``eps``: vertices, and the number of edges longer than
    ``min_len`` (the short cuts across rounded corners are not edges)."""
    poly = cv2.approxPolyDP(hull_pts.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    if len(poly) < 3:
        return poly, 0
    lens = np.linalg.norm(poly - np.roll(poly, -1, axis=0), axis=1)
    return poly, int((lens > min_len).sum())


def _rim_profile(mask, contrast, poly, reach):
    """Walk outwards across the outline polygon (hull of the enclosed pixels) at every ~1 px step along it.
    Returns per sample: hit (a fringe pixel within 2 px of the hull), the run length of fringe pixels (the local
    thickness of the line, px) and the largest contrast within ``reach`` px. Samples that leave the frame are
    dropped."""
    H, W = mask.shape
    cen = poly.mean(0)
    hits, runs, peaks = [], [], []
    n = len(poly)
    steps = np.arange(0.0, reach + 0.5, 1.0)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        L = float(np.linalg.norm(b - a))
        if L < 0.5:
            continue
        t = (b - a) / L
        nrm = np.array([t[1], -t[0]])
        if np.dot(nrm, 0.5 * (a + b) - cen) < 0:
            nrm = -nrm
        s = np.arange(0.5, max(L, 1.0), 1.0)
        base = a[None, :] + s[:, None] * t[None, :]
        q = base[:, None, :] + steps[None, :, None] * nrm[None, None, :]            # (samples, steps, 2)
        xi, yi = np.rint(q[..., 0]).astype(int), np.rint(q[..., 1]).astype(int)
        ok = ((xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)).all(1)
        if not ok.any():
            continue
        xi, yi = xi[ok], yi[ok]
        m = mask[yi, xi]                                                             # (samples, steps)
        first = np.argmax(m, axis=1)
        hit = m.any(1) & (first <= 2)
        run = np.zeros(len(m))
        for k in np.nonzero(hit)[0]:
            j = first[k]
            while j < m.shape[1] and m[k, j]:
                j += 1
            run[k] = j - first[k]
        hits.append(hit)
        runs.append(run)
        peaks.append(contrast[yi, xi].max(1))
    if not hits:
        return np.zeros(0, bool), np.zeros(0), np.zeros(0)
    return np.concatenate(hits), np.concatenate(runs), np.concatenate(peaks)


def _continued_sides(mask, box, line_px):
    """How many sides of the rectangle ``box`` (4 corners, px, at the middle of the fringe line) continue as a
    fringe line beyond BOTH of their corners. The edges of a crystal end at its corners; the edges of a support
    strand run on, so a stretch of strand closed off by two things lying on it has two such sides."""
    H, W = mask.shape
    n_cont = 0
    tol = int(round(1.0 + 0.5 * line_px))
    for i in range(4):
        a, b = box[i], box[(i + 1) % 4]
        L = float(np.linalg.norm(b - a))
        if L < 2.0:
            continue
        t = (b - a) / L
        nrm = np.array([-t[1], t[0]])
        ext = np.arange(1.5 * line_px + 1.0, 1.5 * line_px + 1.0 + max(0.6 * L, 3.0 * line_px, 4.0), 1.0)
        both = True
        for corner, direction in ((b, t), (a, -t)):
            q = corner[None, :] + ext[:, None] * direction[None, :]
            cov = np.zeros(len(ext), bool)
            inside = np.ones(len(ext), bool)
            for d in range(-tol, tol + 1):
                xi = np.rint(q[:, 0] + d * nrm[0]).astype(int)
                yi = np.rint(q[:, 1] + d * nrm[1]).astype(int)
                ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
                inside &= ok
                cov[ok] |= mask[yi[ok], xi[ok]]
            if inside.sum() < 3 or cov[inside].mean() < 0.8:
                both = False
                break
        n_cont += int(both)
    return n_cont


def _subpixel_hull(contrast, thr, ys, xs, pad, up=4):
    """Outline of an enclosed region to a fraction of a pixel: the contrast around the region is interpolated
    ``up`` times and thresholded again, the fringe-free area that belongs to the region (within one pixel of its
    pixels) is taken, and its convex hull is returned in frame pixels together with the hull area (px^2). On the
    pixel grid a 10 px disc and a 10 px square differ by less than the staircase of their edges; here they do not.
    Returns None when nothing is left."""
    H, W = contrast.shape
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, H)
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W)
    patch = np.ascontiguousarray(contrast[y0:y1, x0:x1], dtype=np.float32)
    inside = np.zeros(patch.shape, np.uint8)
    inside[ys - y0, xs - x0] = 1
    size = (patch.shape[1] * up, patch.shape[0] * up)
    big = cv2.resize(patch, size, interpolation=cv2.INTER_CUBIC)
    near = cv2.dilate(cv2.resize(inside, size, interpolation=cv2.INTER_NEAREST),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * up + 1, 2 * up + 1)))
    region = ((big < thr) & (near > 0)).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if len(c) >= 3]
    if not contours:
        return None
    hull = cv2.convexHull(np.concatenate(contours)).reshape(-1, 2).astype(np.float64)
    if len(hull) < 3:
        return None
    area = (float(cv2.contourArea(hull.astype(np.float32))) + 0.5 * float(cv2.arcLength(hull.astype(np.float32), True))
            + 1.0) / (up * up)
    hull = (hull + 0.5) / up - 0.5 + np.array([x0, y0], float)       # centres of the fine pixels -> frame pixels
    return hull, area


def _dilate_round(m, r):
    """Binary dilation by about ``r`` px with an octagon (alternating 4- and 8-neighbourhoods), so that growing a
    region back does not give it corners it does not have."""
    cross, full = ndi.generate_binary_structure(2, 1), np.ones((3, 3), bool)
    for i in range(int(r)):
        m = ndi.binary_dilation(m, structure=cross if i % 2 == 0 else full)
    return m


def detect_facets(pixels: np.ndarray, pixel_nm: float, fringe_nm: float | None = None, size_range_nm=None,
                  levels=(4.0, 5.5, 7.5), max_aspect: float = 1.6, min_rectangularity: float = 0.0,
                  min_inside_px: float = 3.0, min_fringe_px: float = 2.0, weak_fraction: float = 0.6,
                  gap_fractions=(0.0, 0.5, 1.0), upsample: int = 4, edge_tolerance: float = 0.05,
                  max_objects: int = 200) -> FacetList:
    """Closed faceted outlines in a defocused image.

    ``fringe_nm``: width of the Fresnel fringe at an edge (``fringe_width_nm``); None -> ``min_fringe_px`` pixels.
    ``size_range_nm``: (lo, hi) side of the crystals looked for; None -> from what the sampling resolves up to
    12 % of the field. ``levels``: thresholds of the fringe contrast in noise units (an outline is accepted at any).
    ``max_aspect``: objects longer than this are dropped (slivers along a strand); ``min_rectangularity``: hard
    floor (0 = none: the confidence carries it). ``min_inside_px``: smallest resolved inside of an outline.
    ``weak_fraction``: hysteresis, a fringe pixel above this fraction of the level counts where it touches a line
    above the level. ``gap_fractions``: gaps of an outline that are bridged, as half-widths in fringe widths.
    ``upsample``: interpolation factor of the shape measurement. ``edge_tolerance``: deviation from a straight
    edge, as a fraction of the short side, allowed when the edges of the outline polygon are counted."""
    x = np.asarray(pixels, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("pixels must be 2-D")
    H, W = x.shape
    px = float(pixel_nm)
    quality = {"fringe_assumed": float(fringe_nm is None)}
    if not (np.isfinite(px) and px > 0) or not np.isfinite(x).all() or min(H, W) < 32:
        return FacetList(np.zeros((0, len(COLUMNS))), False, quality, px, (H, W))
    f_px = max(float(fringe_nm) / px if fringe_nm else min_fringe_px, min_fringe_px)
    quality["fringe_px"] = float(f_px)
    field_nm = max(H, W) * px
    lo_nm = (f_px + min_inside_px) * px
    hi_nm = min(0.12 * field_nm, 0.25 * min(H, W) * px)
    if size_range_nm is not None:
        lo_nm, hi_nm = max(0.6 * float(size_range_nm[0]), lo_nm), min(1.8 * float(size_range_nm[1]), 0.25 * min(H, W) * px)
    quality.update(size_lo_nm=float(lo_nm), size_hi_nm=float(hi_nm))
    if hi_nm <= lo_nm:
        return FacetList(np.zeros((0, len(COLUMNS))), False, quality, px, (H, W))

    # ---- fringe contrast in noise units ------------------------------------------------------------------
    s_lo = max(0.35 * f_px, 0.7)
    s_hi = max(2.0 * f_px, 3.0 * s_lo)
    band = ndi.gaussian_filter(x, s_lo, mode="reflect") - ndi.gaussian_filter(x, s_hi, mode="reflect")
    noise = 1.4826 * float(np.median(np.abs(band - np.median(band))))
    if noise < 1e-12:
        return FacetList(np.zeros((0, len(COLUMNS))), False, quality, px, (H, W))
    quality["edge_fraction"] = float(np.mean(np.abs(band) > levels[0] * noise))

    join = int(math.ceil(0.5 * f_px)) + 1             # dilation that bridges one fringe line between two insides
    reach = int(math.ceil(2.0 * f_px)) + 2
    a_max = (hi_nm / px) ** 2
    a_min = 2.0
    cands = []
    # three views of the fringes: the dark line, the bright line, and both together. A small crystal on a strand
    # is closed in one polarity (its own edge line) while the pair of lines together fills its inside.
    views = (("dark", -band / noise), ("bright", band / noise), ("abs", np.abs(band) / noise))
    bridges = sorted({int(round(g * f_px)) for g in gap_fractions})
    for (polarity, contrast), level, bridge in ((v, l, g) for v in views for l in levels for g in bridges):
        # hysteresis: weaker fringe pixels count where they continue a strong line (an edge lying on the support
        # has less contrast than one over the vacuum; a plain threshold leaves the outline open there)
        wl, _ = ndi.label(contrast > weak_fraction * level, structure=np.ones((3, 3), bool))
        strong = np.zeros(wl.max() + 1, bool)
        strong[np.unique(wl[contrast > level])] = True
        strong[0] = False
        mask = strong[wl]
        if polarity == "abs":                              # close the zero crossing between the two lines of a pair
            mask = ndi.binary_closing(mask, structure=np.ones((3, 3), bool))
        # an outline with a gap of up to 2 x ``bridge`` px is closed by thickening the lines for the search of the
        # enclosed regions; the regions found are grown back afterwards
        lab, n = ndi.label(~(_dilate_round(mask, bridge) if bridge else mask))
        if n == 0:
            continue
        area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        sl = ndi.find_objects(lab)
        small = np.zeros(n + 1, bool)
        for i in np.nonzero((area >= a_min) & (area <= a_max))[0]:
            s = sl[i]
            if s[0].start == 0 or s[1].start == 0 or s[0].stop == H or s[1].stop == W:
                continue                                   # not enclosed inside the frame
            small[i + 1] = True
        inside = small[lab]
        if not inside.any():
            continue
        if bridge:
            inside = _dilate_round(inside, bridge) & ~mask
            lab, _ = ndi.label(inside)
        # join insides separated by one fringe line; the join stays within fringe pixels
        grown = _dilate_round(inside, join) & (mask | inside)
        glab, gn = ndi.label(grown, structure=np.ones((3, 3), bool))
        glab = np.where(inside, glab, 0)
        for g, s in enumerate(ndi.find_objects(glab), start=1):
            if s is None:
                continue
            ys, xs = np.nonzero(glab[s] == g)
            if len(ys) < a_min:
                continue
            ys = ys + s[0].start
            xs = xs + s[1].start
            n_parts = len(np.unique(lab[ys, xs]))
            pts = np.stack([xs, ys], 1).astype(np.float32)
            hull = cv2.convexHull(pts).reshape(-1, 2)
            if len(hull) < 3:
                continue
            (cx, cy), (sw, sh), ang = cv2.minAreaRect(hull)
            sw, sh = sw + 1.0, sh + 1.0                    # pixel centres -> pixel extents
            a_hull = float(cv2.contourArea(hull)) + 0.5 * float(cv2.arcLength(hull, True)) + 1.0
            if min(sw, sh) < min_inside_px or max(sw, sh) * px > hi_nm:
                continue
            hit, run, peak = _rim_profile(mask, contrast, hull.astype(float), reach)
            if len(hit) < 4 or not hit.any():
                continue
            closure = float(hit.mean())
            line_px = float(np.median(run[hit]))           # measured thickness of the fringe line around it
            rim_snr = float(np.median(peak))
            # the outline (middle of the fringe line) lies half a line outside the enclosed region
            side_w, side_h = sw + line_px, sh + line_px
            side = 0.5 * (side_w + side_h)
            if not (lo_nm <= side * px <= hi_nm):
                continue
            aspect = max(side_w, side_h) / min(side_w, side_h)
            if aspect > max_aspect:
                continue
            fill = len(ys) / a_hull                        # how much of the hull is fringe-free inside
            # shape on the interpolated contrast (the pixel hull above was the search, this is the measurement)
            sub = _subpixel_hull(contrast, weak_fraction * level, ys, xs, int(math.ceil(line_px)) + 2, upsample)
            if sub is not None:
                hull, a_hull = sub
                (cx, cy), (sw, sh), ang = cv2.minAreaRect(hull.astype(np.float32))
                sw, sh = sw + 1.0 / upsample, sh + 1.0 / upsample
                side_w, side_h = sw + line_px, sh + line_px
                side = 0.5 * (side_w + side_h)
                aspect = max(side_w, side_h) / min(side_w, side_h)
                if aspect > max_aspect or min(sw, sh) < min_inside_px:
                    continue
            rect = min(a_hull / (sw * sh), 1.0)
            if rect < min_rectangularity:
                continue
            eps = max(0.35, edge_tolerance * min(sw, sh))
            poly, n_edges = _polygon(hull, eps, 0.25 * min(sw, sh))
            theta = math.radians(ang) % (0.5 * math.pi)    # the rectangle's edges, modulo 90 deg (x right, y down)
            box = cv2.boxPoints(((cx, cy), (sw + line_px, sh + line_px), ang)).astype(float)
            n_cont = _continued_sides(mask, box, line_px)
            # ---- confidence: shape only ------------------------------------------------------------------
            # a crystal seen off a facet normal projects to a hexagon, not a rectangle (a cube near <111>: 0.75), so
            # the rectangularity only has to exclude what is clearly not a compact polygon (junction triangles 0.5-0.6)
            c_rect = _logistic(rect, 0.80, 0.025)          # 0.75 -> 0.12, 0.80 -> 0.5, 0.86 -> 0.92
            c_asp = _logistic(-aspect, -1.35, 0.08)
            c_rim = _logistic(rim_snr, levels[0] + 1.0, 1.0) * _logistic(closure, 0.75, 0.06)
            # resolved: the inside is wider than a few pixels AND wider than the fringe line around it
            c_res = _logistic(min(sw, sh), min_inside_px + 1.0, 0.7) * _logistic(min(sw, sh) / max(line_px, 1.0), 1.0, 0.15)
            c_fill = _logistic(fill, 0.45, 0.07)
            c_cont = (1.0, 0.7, 0.15, 0.05, 0.05)[n_cont]   # two sides that run on: a closed-off stretch of strand
            # few straight edges: 4 for a rectangle, up to 6 for the projection of a cube; a round outline has more
            c_edges = 1.0 if n_edges == 4 else (0.85 if n_edges in (3, 5, 6) else 0.5)
            conf = c_rect * c_asp * c_rim * c_res * c_fill * c_cont * c_edges
            # ---- uncertainties ---------------------------------------------------------------------------
            n_rim = max(len(hit) * closure, 1.0)
            s_edge = math.hypot(0.5, 0.3 * line_px)        # px: position of one edge point (sampling + fringe)
            s_xy = px * (s_edge * 2.0 / math.sqrt(n_rim) + (1.0 - closure) * 0.25 * side)
            s_xy = max(s_xy, 0.3 * px)
            s_size = px * math.hypot(line_px, 1.0)         # which side of the fringe line the true edge lies on
            s_ang = math.atan2(s_edge * math.sqrt(2.0), max(side, 1.0)) / max(math.sqrt(closure), 0.3)
            if rect < 0.87:
                s_ang = 0.25 * math.pi                     # not a rectangle: no edge direction
            cands.append(dict(x=cx, y=cy, side=side, aspect=aspect, rect=rect, n_edges=n_edges, theta=theta,
                              rim_snr=rim_snr, closure=closure, conf=conf, s_xy=s_xy, s_size=s_size, s_ang=s_ang,
                              n_parts=n_parts, n_cont=n_cont, bridge=bridge, d_eq=2.0 * math.sqrt(side_w * side_h * rect / math.pi),
                              hull=hull.astype(float), grow=0.5 * line_px, level=level))

    # ---- one object per place ---------------------------------------------------------------------------------
    # The same outline is found in several views (polarity, level, bridged gap). Taking the best of them would
    # pick the luckiest of up to 27 noisy shape measurements (a small round object passes as a square in one of
    # them), and one view may close only a piece of the outline or join it with what lies next to it. Views that
    # AGREE (centre within a quarter of the side, side within 12 %) are therefore grouped and the group is described
    # by its member of median confidence; where groups overlap, one seen in two or more views wins over a single
    # view, then the more confident one.
    cands.sort(key=lambda c: -c["conf"])
    groups = []
    for c in cands:
        for g in groups:
            k = g[0]
            if (math.hypot(c["x"] - k["x"], c["y"] - k["y"]) <= 0.25 * min(c["side"], k["side"])
                    and max(c["side"], k["side"]) <= 1.12 * min(c["side"], k["side"])):
                g.append(c)
                break
        else:
            groups.append([c])
    reps = []
    for g in groups:
        c = g[(len(g) - 1) // 2]                           # sorted by confidence: the (upper) median
        c["n_views"] = len(g)
        reps.append(c)
    reps.sort(key=lambda c: (c["n_views"] < 2, -c["conf"]))
    keep = []
    for c in reps:
        if all(math.hypot(c["x"] - k["x"], c["y"] - k["y"]) > 0.5 * max(c["side"], k["side"]) for k in keep):
            keep.append(c)
    keep.sort(key=lambda c: -c["conf"])
    keep = keep[:max_objects]
    tab = np.zeros((len(keep), len(COLUMNS)))
    outlines = []
    for i, c in enumerate(keep):
        tab[i] = [(c["x"] - (W - 1) / 2) * px, (c["y"] - (H - 1) / 2) * px, c["d_eq"] * px, c["side"] * px, c["aspect"],
                  c["rect"], c["n_edges"], c["theta"], c["rim_snr"], c["closure"], c["conf"], c["s_xy"], c["s_size"],
                  c["s_ang"], c["n_parts"], c["n_cont"], c["n_views"]]
        h = c["hull"]
        cen = h.mean(0)
        r = np.linalg.norm(h - cen, axis=1, keepdims=True)
        h = h + (h - cen) / np.maximum(r, 1e-9) * c["grow"]
        outlines.append((h - np.array([(W - 1) / 2, (H - 1) / 2])) * px)
    n_conf = int((tab[:, COLUMNS.index("confidence")] > 0.5).sum()) if len(keep) else 0
    quality.update(n_objects=len(keep), n_confident=n_conf, noise_counts=float(noise))
    return FacetList(tab, bool(n_conf >= 1), quality, px, (H, W), outlines)


class FacetEye:
    """Eye: image -> "facet_list" feature (detector frame, nm).
    ``hints``: {"fringe_nm": float (see ``fringe_width_nm``), "size_range_nm": (lo, hi), "max_aspect": float}."""
    id = EYE_ID
    version = EYE_VERSION
    accepts = frozenset({"image"})
    produces = frozenset({"facet_list"})
    requires = frozenset()

    def observe(self, frames, change=None, hints=None):
        hints = hints or {}
        feats = []
        for fv in frames:
            fl = detect_facets(fv.pixels, fv.sampling.pixel, hints.get("fringe_nm"), hints.get("size_range_nm"),
                               max_aspect=float(hints.get("max_aspect", 1.6)))
            cov = np.zeros((len(fl), 2))
            if len(fl):
                cov[:] = (fl.col("sigma_xy_nm") ** 2)[:, None]
            q = {k: float(v) for k, v in fl.quality.items() if isinstance(v, (int, float, np.floating))}
            feats.append(Feature("facet_list", fl.table.copy(), "nm", cov, "detector", fl.valid,
                                 "%s@%s" % (EYE_ID, EYE_VERSION), (fv.id,), q))
        return feats


# ---- combining with the particle eye ------------------------------------------------------------------------

def _facet_rows(facets):
    if isinstance(facets, FacetList):
        return facets.table
    if isinstance(facets, Feature):
        return np.asarray(facets.value, float).reshape(-1, len(COLUMNS))
    return np.asarray(facets, float).reshape(-1, len(COLUMNS))


def confirm_candidates(cands, facets, min_confidence: float = 0.5, gate_factor: float = 0.75,
                       gate_sigma: float = 3.0, size_ratio: float = 2.5, adopt_geometry: bool = True,
                       isolation_from_facets: bool = True, neighbour_min_confidence: float = 0.25,
                       no_neighbour_nm: float = 1.0e6):
    """Mark the blob candidates that coincide with a faceted crystal.

    ``cands``: list of dicts with at least ``x_nm``, ``y_nm``, ``size_nm`` (the structure a stage builds from the
    particle eye's table; ``pos_var_nm2`` is used when present). ``facets``: a ``FacetList``, the "facet_list"
    ``Feature`` or its table. A candidate is matched to the most confident facet object with confidence >=
    ``min_confidence`` whose centre lies within ``gate_factor`` x the object's side + ``gate_sigma`` x the combined
    position sigma, and whose size agrees within a factor ``size_ratio`` (a blob on one corner of a large crystal
    still matches: the corner lies inside the gate; a large patch of strand does not match a small crystal on it).
    Each facet object confirms ONE candidate, the nearest; further candidates inside the same outline are marked
    ``facet_duplicate`` (pieces of the same crystal).

    Returns new dicts, same order, with ``faceted`` (bool), ``facet_confidence``, ``facet_index`` (-1: none),
    ``facet_duplicate`` (bool), and for confirmed ones ``facet_side_nm``, ``facet_edge_angle_rad``,
    ``facet_rectangularity``, ``facet_distance_nm`` and ``facet_neighbour_nm``: the edge-to-edge distance to the
    nearest OTHER closed outline of confidence >= ``neighbour_min_confidence`` (``no_neighbour_nm`` if there is
    none in the frame).

    ``adopt_geometry``: the confirmed candidate takes the outline's centre and equivalent diameter (``x_nm``,
    ``y_nm``, ``size_nm``, ``pos_var_nm2``; the blob values stay under ``blob_x_nm``, ``blob_y_nm``,
    ``blob_size_nm``): the outline centre is the crystal's centre, the blob may be one of its corners.

    ``isolation_from_facets``: the confirmed candidate's ``isolation_nm`` and ``neighbour_nm`` become
    ``facet_neighbour_nm`` (the blob values stay under ``blob_isolation_nm`` / ``blob_neighbour_nm``). The blob
    eye counts every detection along the strand the crystal sits on as a neighbour, so its isolation of a crystal
    on a support is ~0 whatever is around; what matters for selecting a crystal (one crystal in the diffraction
    disc) is the distance to the next crystal. Caveat: an outline the facet eye misses is not counted."""
    T = _facet_rows(facets)
    ci = {n: i for i, n in enumerate(COLUMNS)}
    out = [dict(c, faceted=False, facet_confidence=0.0, facet_index=-1, facet_duplicate=False) for c in cands]
    if not len(T) or not out:
        return out
    order = np.argsort(-T[:, ci["confidence"]])
    nb = np.nonzero(T[:, ci["confidence"]] >= neighbour_min_confidence)[0]
    for j in order:
        f = T[j]
        if f[ci["confidence"]] < min_confidence:
            break
        best, best_d, inside = -1, np.inf, []
        for i, c in enumerate(out):
            if c["faceted"]:
                continue
            d = math.hypot(c["x_nm"] - f[ci["x_nm"]], c["y_nm"] - f[ci["y_nm"]])
            sig = math.hypot(f[ci["sigma_xy_nm"]], math.sqrt(max(float(c.get("pos_var_nm2", 0.0)), 0.0)))
            if d > gate_factor * f[ci["side_nm"]] + gate_sigma * sig:
                continue
            ratio = max(c["size_nm"], 1e-9) / max(f[ci["size_nm"]], 1e-9)
            if not (1.0 / size_ratio <= ratio <= size_ratio):
                continue
            inside.append(i)
            if d < best_d:
                best, best_d = i, d
        if best < 0:
            continue
        for i in inside:
            if i != best:
                out[i].update(facet_duplicate=True, facet_index=int(j))
        others = nb[nb != j]
        if len(others):
            dn = np.hypot(T[others, ci["x_nm"]] - f[ci["x_nm"]], T[others, ci["y_nm"]] - f[ci["y_nm"]]) \
                - 0.5 * (T[others, ci["size_nm"]] + f[ci["size_nm"]])
            neighbour = float(max(dn.min(), 0.0))
        else:
            neighbour = float(no_neighbour_nm)
        c = out[best]
        c.update(faceted=True, facet_duplicate=False, facet_confidence=float(f[ci["confidence"]]), facet_index=int(j),
                 facet_side_nm=float(f[ci["side_nm"]]), facet_edge_angle_rad=float(f[ci["edge_angle_rad"]]),
                 facet_rectangularity=float(f[ci["rectangularity"]]), facet_distance_nm=float(best_d),
                 facet_neighbour_nm=neighbour)
        if adopt_geometry:
            c.update(blob_x_nm=c["x_nm"], blob_y_nm=c["y_nm"], blob_size_nm=c["size_nm"], x_nm=float(f[ci["x_nm"]]),
                     y_nm=float(f[ci["y_nm"]]), size_nm=float(f[ci["size_nm"]]),
                     pos_var_nm2=float(f[ci["sigma_xy_nm"]] ** 2))
        if isolation_from_facets:
            c.update(blob_isolation_nm=c.get("isolation_nm"), blob_neighbour_nm=c.get("neighbour_nm"),
                     isolation_nm=neighbour, neighbour_nm=neighbour)
    return out


def prefer_faceted(ranked):
    """Stable re-order of a ranked candidate list: confirmed faceted crystals first, pieces of an already confirmed
    crystal (``facet_duplicate``) last, the given order kept inside each group. If nothing is confirmed the list
    comes back unchanged, so a specimen without faceted particles is ranked exactly as before."""
    if not any(c.get("faceted") for c in ranked):
        return list(ranked)
    key = lambda c: 0 if c.get("faceted") else (2 if c.get("facet_duplicate") else 1)
    return sorted(ranked, key=key)


def faceted_first(cands, rank_fn):
    """Rank with a caller's ranking function so that confirmed faceted crystals come first ACROSS its tiers.

    ``cands``: the output of ``confirm_candidates``. ``rank_fn(list of dicts) -> ranked list of dicts`` is the
    caller's own policy (isolation, distance, fallback tiers); it is applied to the confirmed candidates alone
    and then to all of them, and the second list follows the first without repeats (pieces of an already
    confirmed crystal last). A ranking that returns one tier only (free particles before particles on the support)
    would otherwise never reach a confirmed crystal on the support while any free blob qualifies. With nothing
    confirmed the result is ``rank_fn(cands)`` unchanged."""
    confirmed = [c for c in cands if c.get("faceted")]
    if not confirmed:
        return list(rank_fn(cands))
    first = list(rank_fn(confirmed))
    seen = {(float(c["x_nm"]), float(c["y_nm"])) for c in first}
    rest = [c for c in rank_fn(cands) if (float(c["x_nm"]), float(c["y_nm"])) not in seen]
    return first + prefer_faceted(rest)
