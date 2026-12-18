"""Particle eye: a list of particle candidates from ONE defocused bright-field image, in the detector frame.

Contract (ADR 0009): pixels + nm/px in, physical features out.  Nothing about the instrument or the specimen.

Why this is not a dark-blob thresholder: the specimens are weak-phase objects.  In focus a frame is pure shot
noise; the contrast of edges and particles appears only with defocus, as Fresnel fringes.  A defocused particle
is a dark compact core with a bright halo, a support strand is a long fringed band.  The eye therefore

1. flattens the frame (Gaussian background) and normalises it to noise units (robust pixel-noise from
   neighbour differences, robust per-scale normalisation of the filter responses);
2. finds dark compact cores with a scale-normalised Laplacian-of-Gaussian scale space (3-D non-maximum
   suppression, size from the scale, refined by the core moments) and measures the bright halo around them;
3. finds straight thin elongated objects (needles, rods, tubes) as thresholded components of the band-passed
   image with a high principal-axis ratio; long curved / branched components are SUPPORT (lacey/holey carbon
   strands, grid edges) and are used only for the isolation distance and to demote candidates sitting on them;
4. reports isolation (edge-to-edge nm to the nearest other object, incl. support), contrast (z), confidence,
   and a frame validity flag: no structure above the noise (the in-focus case) -> ``valid=False``.

Detector frame: x = column to the right, y = row down, origin at the frame centre, nm.

``value`` columns of the "particle_list" feature (see ``COLUMNS``)::

    0 x_nm  1 y_nm  2 size_nm (equivalent diameter)  3 elongation (>=1)  4 angle_rad (major axis, atan2(dy, dx),
    in (-pi/2, pi/2])  5 isolation_nm  6 contrast_z  7 confidence  8 length_nm  9 width_nm  10 kind (0 blob, 1 rod)
    11 on_support (0/1)  12 bright_core (1: bright core with dark halo, 0: dark core; flips with the sign of defocus)
    13 n_merged (raw blob detections merged into this candidate, 1 = single detection)
    14 neighbour_nm (edge-to-edge nm to the nearest other OBJECT, support excluded; ``isolation_nm`` is the minimum
       of this and the distance to the support, so it is ~0 for every particle that sits on a strand)

One faceted particle is one candidate: at a defocus where the Fresnel fringe is narrower than the particle, the
blob filter answers on the corners and edges of a cube (and on two neighbouring scales) rather than on the cube.
Blob detections closer than ``merge_factor`` x the smaller size are therefore merged (single linkage, the group
extent capped at the largest size the eye looks for): contrast-weighted centroid, size = the group's extent,
``n_merged`` and a position variance that includes the spread of the members. ``merge_factor=0`` switches it off.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from emloop.core.types import Feature

EYE_ID = "particles"
EYE_VERSION = "0.2"

COLUMNS = ("x_nm", "y_nm", "size_nm", "elongation", "angle_rad", "isolation_nm", "contrast_z", "confidence",
           "length_nm", "width_nm", "kind", "on_support", "bright_core", "n_merged", "neighbour_nm")


@dataclass
class ParticleList:
    """Candidates sorted by confidence (descending). ``table`` has ``COLUMNS`` as columns."""
    table: np.ndarray                                   # (N, len(COLUMNS))
    pos_var_nm2: np.ndarray                             # (N,) variance per coordinate
    valid: bool
    quality: dict = field(default_factory=dict)
    pixel_nm: float = 1.0
    shape: tuple = (0, 0)

    def __len__(self):
        return len(self.table)

    def col(self, name):
        return self.table[:, COLUMNS.index(name)]


def _mad_sigma(a):
    a = np.asarray(a).ravel()
    return 1.4826 * np.median(np.abs(a - np.median(a))) + 1e-12


def _empty(shape, px, valid, quality):
    return ParticleList(np.zeros((0, len(COLUMNS))), np.zeros(0), valid, quality, px, shape)


def _noise_sigma(x):
    d = np.concatenate([np.diff(x, axis=0).ravel(), np.diff(x, axis=1).ravel()])
    return _mad_sigma(d) / np.sqrt(2.0)


def _log_scales(d_lo_px, d_hi_px, step=1.25):
    n = max(2, int(np.ceil(np.log(d_hi_px / d_lo_px) / np.log(step))) + 1)
    return np.geomspace(d_lo_px, d_hi_px, n)


def _core_moments(patch, cy, cx, r):
    """Dark-core region of a smoothed noise-unit patch (dark = positive after sign flip): half-maximum region
    connected to the peak -> area-equivalent diameter, elongation, angle."""
    h, w = patch.shape
    iy, ix = int(round(cy)), int(round(cx))
    if not (0 <= iy < h and 0 <= ix < w):
        return None
    pk = patch[iy, ix]
    if pk <= 0:
        return None
    m = patch > 0.5 * pk
    lab, _ = ndi.label(m)
    l0 = lab[iy, ix]
    if l0 == 0:
        return None
    m = lab == l0
    ys, xs = np.nonzero(m)
    area = len(ys)
    if area < 3:
        return area, 1.0, 0.0
    wgt = patch[ys, xs]
    my, mx = np.average(ys, weights=wgt), np.average(xs, weights=wgt)
    cyy = np.average((ys - my) ** 2, weights=wgt)
    cxx = np.average((xs - mx) ** 2, weights=wgt)
    cxy = np.average((ys - my) * (xs - mx), weights=wgt)
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = np.sqrt(max(tr * tr / 4 - det, 0.0))
    l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-6)
    ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    return area, float(np.sqrt(l1 / l2)), float(ang)


def merge_close(cands, px, factor=1.5, max_extent_nm=np.inf):
    """Merge blob detections that belong to one object (cube corners, double-scale hits).

    ``cands``: dicts with x, y (px), d (nm), z. Two detections are linked when their centres are closer than
    ``factor`` x the smaller size (+ 2 px); links are taken nearest first and a link is refused when the merged
    group's centres would span more than ``max_extent_nm`` (so a dense field does not chain into one object).
    Returns new dicts (``el`` / ``ang``: elongation and axis of the group of >= 3 members; a chain of detections
    along a strand is elongated, the corners of a cube are not): z-weighted centroid (the strongest member's own position when it sits at the middle of the
    group: a core with halo satellites), d = max(largest member, group extent), z / halo / core / polarity of
    the strongest member, ``n_merged`` and ``spread`` (nm, rms distance of the members from the centroid)."""
    n = len(cands)
    if n < 2 or factor <= 0:
        return [dict(c, n_merged=c.get("n_merged", 1), spread=c.get("spread", 0.0)) for c in cands]
    from scipy.spatial import cKDTree
    P = np.array([[c["x"], c["y"]] for c in cands], float) * px
    D = np.array([c["d"] for c in cands], float)
    reach = min(factor * float(D.max()) + 2 * px, max_extent_nm)
    pairs = cKDTree(P).query_pairs(reach, output_type="ndarray")
    par = list(range(n))
    members = {i: [i] for i in range(n)}

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    if len(pairs):
        dist = np.hypot(*(P[pairs[:, 0]] - P[pairs[:, 1]]).T)
        for k in np.argsort(dist):
            i, j = int(pairs[k, 0]), int(pairs[k, 1])
            if dist[k] >= factor * min(D[i], D[j]) + 2 * px:
                continue
            a, b = find(i), find(j)
            if a == b:
                continue
            idx = members[a] + members[b]
            Q = P[idx]
            ext = float(np.max(np.hypot(Q[:, None, 0] - Q[None, :, 0], Q[:, None, 1] - Q[None, :, 1])))
            if ext > max_extent_nm:                               # centre-to-centre span of the merged object
                continue
            par[b] = a
            members[a] = idx
            del members[b]
    out = []
    for idx in members.values():
        m = [cands[i] for i in idx]
        if len(m) == 1:
            out.append(dict(m[0], n_merged=1, spread=0.0))
            continue
        w = np.array([max(c["z"], 1e-6) for c in m])
        Q = P[idx] / px
        cen = (Q * w[:, None]).sum(0) / w.sum()
        r = np.hypot(*(Q - cen).T) * px
        top = max(m, key=lambda c: c["z"])
        d = max(max(c["d"] for c in m), 2.0 * float(r.max()))
        if np.hypot(top["x"] - cen[0], top["y"] - cen[1]) * px < 0.35 * float(r.max()):
            cen = np.array([top["x"], top["y"]])                  # a core with satellites: the core is the centre
        # shape of the group: a chain of detections along a strand is elongated, the corners of a cube are not
        el, ang = 1.0, top.get("ang", 0.0)
        if len(m) >= 3:
            C = np.cov((Q - Q.mean(0)).T) * px * px + np.eye(2) * (0.25 * min(c["d"] for c in m)) ** 2
            ev, evec = np.linalg.eigh(C)
            el = float(np.sqrt(ev[1] / max(ev[0], 1e-9)))
            ang = float(np.arctan2(evec[1, 1], evec[0, 1]))
            ang = ang - np.pi if ang > np.pi / 2 else (ang + np.pi if ang <= -np.pi / 2 else ang)
        out.append(dict(top, x=float(cen[0]), y=float(cen[1]), d=float(d), L=float(d), w=float(d / max(el, 1.0)),
                        el=el, ang=ang, n_merged=len(m), spread=float(np.sqrt(np.mean(r ** 2)))))
    return out


def detect_particles(pixels: np.ndarray, pixel_nm: float, size_range_nm=None, kind: str = "auto",
                     z_min: float = 5.5, z_nb: float = 4.0, max_candidates: int = 400,
                     merge_factor: float = 1.5) -> ParticleList:
    """Detect particle candidates in a defocused image.  ``kind``: "auto" | "blob" | "rod"."""
    x = np.asarray(pixels, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("pixels must be 2-D")
    H, W = x.shape
    px = float(pixel_nm)
    field_nm = max(H, W) * px

    # ---- size range in px (hint is optional) -------------------------------------------------------------
    if size_range_nm is None:
        d_lo, d_hi = max(3.0 * px, 3.0), min(0.12 * field_nm, 160.0)
    else:
        d_lo, d_hi = 0.6 * size_range_nm[0], 1.8 * size_range_nm[1]
    d_lo_px = max(d_lo / px, 3.0)
    d_hi_px = max(d_hi / px, d_lo_px * 1.5)
    d_hi_px = min(d_hi_px, 0.25 * min(H, W))

    # ---- flatten + noise units ---------------------------------------------------------------------------
    sn = _noise_sigma(x)
    bg = ndi.gaussian_filter(x, min(max(3.0 * d_hi_px, 20.0), 0.25 * min(H, W)), mode="reflect")
    n = (x - bg) / sn
    # frame-level structure statistic: variance of the band-passed image beyond white-noise expectation
    g2 = ndi.gaussian_filter(n, 2.0)
    expected = 1.0 / (4 * np.pi * 4.0)                  # variance of white unit noise after sigma=2 smoothing
    excess = float(np.mean(g2 * g2) / expected - 1.0)
    z2 = g2 / _mad_sigma(g2)                            # for the support / rod mask
    quality = {"excess_var": excess, "noise_sigma_counts": float(sn), "d_lo_px": float(d_lo_px),
               "d_hi_px": float(d_hi_px)}

    # ---- blobs: scale-normalised LoG, dark cores ---------------------------------------------------------
    cands = []
    if kind in ("auto", "blob"):
        ds = _log_scales(d_lo_px, d_hi_px)
        sig = ds / (2 * np.sqrt(2.0))
        stack = np.empty((len(ds), H, W), np.float32)
        polmap = np.zeros((len(ds), H, W), bool)
        for i, s in enumerate(sig):
            # min eigenvalue of the Hessian (dark core: both curvatures positive): kills ridges (strands, rods)
            f = int(max(1, s // 3.0))                      # large scales on a decimated copy (speed)
            if f > 1:
                h2, w2 = (H // f) * f, (W // f) * f
                nn = n[:h2, :w2].reshape(h2 // f, f, w2 // f, f).mean((1, 3))
                ss = s / f
            else:
                nn, ss = n, s
            hyy = ndi.gaussian_filter(nn, ss, order=(2, 0), mode="reflect")
            hxx = ndi.gaussian_filter(nn, ss, order=(0, 2), mode="reflect")
            hxy = ndi.gaussian_filter(nn, ss, order=(1, 1), mode="reflect")
            half, rt = 0.5 * (hxx + hyy), np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy ** 2)
            r = (ss * ss) * (half - rt)                     # dark core
            rb = (ss * ss) * (-(half + rt))                 # bright core (defocus of the other sign inverts the contrast)
            if f > 1:
                r = ndi.zoom(r, f, order=1)
                r = np.pad(r, ((0, H - r.shape[0]), (0, W - r.shape[1])), mode="edge")
                rb = ndi.zoom(rb, f, order=1)
                rb = np.pad(rb, ((0, H - rb.shape[0]), (0, W - rb.shape[1])), mode="edge")
            rb = rb / _mad_sigma(rb[::2, ::2])
            r = r / _mad_sigma(r[::2, ::2])
            polmap[i] = rb > r
            stack[i] = np.maximum(r, rb)
        mx = ndi.maximum_filter(stack, size=(3, 5, 5), mode="constant", cval=-1e9)
        pk = (stack == mx) & (stack > z_nb)
        pk[:, :2, :] = pk[:, -2:, :] = False
        pk[:, :, :2] = pk[:, :, -2:] = False
        si, yi, xi = np.nonzero(pk)
        zs = stack[si, yi, xi]
        order = np.argsort(-zs)
        ns1 = ndi.gaussian_filter(n, 1.0)
        taken = []
        for k in order[: 4 * max_candidates]:
            s_i, cy, cx, z = si[k], yi[k], xi[k], float(zs[k])
            r_px = ds[s_i] / 2
            # suppress duplicates (a stronger peak within the radius of this one)
            dup = False
            for (ty, tx, tr) in taken:
                if (ty - cy) ** 2 + (tx - cx) ** 2 < (0.8 * max(tr, r_px)) ** 2:
                    dup = True
                    break
            if dup:
                continue
            taken.append((cy, cx, r_px))
            # sub-pixel position: parabolic on the scale-slice
            sl = stack[s_i]
            dy = dx = 0.0
            if 1 <= cy < H - 1 and 1 <= cx < W - 1:
                a, b, c = sl[cy - 1, cx], sl[cy, cx], sl[cy + 1, cx]
                den = a - 2 * b + c
                dy = 0.5 * (a - c) / den if den < -1e-9 else 0.0
                a, c = sl[cy, cx - 1], sl[cy, cx + 1]
                den = a - 2 * b + c
                dx = 0.5 * (a - c) / den if den < -1e-9 else 0.0
            ey, ex = cy + float(np.clip(dy, -1, 1)), cx + float(np.clip(dx, -1, 1))
            # core moments on the smoothed negated image
            R = int(np.ceil(2.5 * r_px)) + 2
            y0, y1, x0, x1 = max(cy - R, 0), min(cy + R + 1, H), max(cx - R, 0), min(cx + R + 1, W)
            bright = bool(polmap[s_i, cy, cx])
            patch = (ns1 if bright else -ns1)[y0:y1, x0:x1]
            cm = _core_moments(patch, cy - y0, cx - x0, r_px)
            if cm is None:
                area, elong, ang = np.pi * r_px ** 2, 1.0, 0.0
            else:
                area, elong, ang = cm
            d_core = 2 * np.sqrt(area / np.pi)
            d_core = float(np.clip(d_core, 0.5 * ds[s_i], 1.6 * ds[s_i]))
            # halo: bright annulus around the core, relative to the dark core
            yy, xx = np.ogrid[y0:y1, x0:x1]
            rr = np.hypot(yy - ey, xx - ex)
            ann = (rr > 0.8 * d_core / 2 + 1) & (rr < 1.8 * d_core / 2 + 2)
            core = rr < 0.5 * d_core / 2
            halo = float(np.mean(-patch[ann]) - 0) if ann.any() else 0.0
            cval = float(np.mean(patch[core])) if core.any() else 0.0
            cands.append(dict(bright=bright, x=ex, y=ey, d=d_core * px, el=elong, ang=ang, z=z, halo=halo, core=cval,
                              kind=0, L=d_core * px, w=d_core * px / max(elong, 1.0) if elong < 1.5 else d_core * px))
            if len(cands) >= max_candidates * 2:
                break

    n_raw = len(cands)
    cands = merge_close(cands, px, merge_factor, max_extent_nm=d_hi_px * px)

    # ---- structure mask: rods vs support ----------------------------------------------------------------
    rods, support = [], np.zeros((H, W), bool)
    sm = np.abs(z2) > 4.0
    # only meaningful if there is structure at all
    if excess > 0.02 and sm.any():
        sm = ndi.binary_closing(sm, iterations=1)
        lab, nl = ndi.label(sm)
        sizes = ndi.sum(sm, lab, index=np.arange(1, nl + 1))
        ext_min_px = max(60.0 / px, 8.0)
        ext_sup_px = max(2.5 * d_hi_px, 150.0 / px)
        objs = ndi.find_objects(lab)
        for i, sl in enumerate(objs):
            ext = np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
            if ext < ext_min_px or sizes[i] < 20:
                continue
            ys, xs = np.nonzero(lab[sl] == i + 1)
            ys = ys + sl[0].start
            xs = xs + sl[1].start
            cyy, cxx = ys.mean(), xs.mean()
            C = np.cov(np.vstack([xs - cxx, ys - cyy]))
            ev, evec = np.linalg.eigh(C)
            major, minor = np.sqrt(max(ev[1], 1e-9)), np.sqrt(max(ev[0], 1e-9))
            v = evec[:, 1]
            t = (xs - cxx) * v[0] + (ys - cyy) * v[1]
            u = -(xs - cxx) * v[1] + (ys - cyy) * v[0]
            Lpx = t.max() - t.min() + 1
            wpx = 2.0 * np.sqrt(3.0) * minor  # width of a uniform strip
            straight = np.abs(u).max() < 0.5 * Lpx * 0.1 + 3 * minor  # no large bend or branch
            fill = sizes[i] / max(Lpx * (u.max() - u.min() + 1), 1.0)
            is_rod = (kind in ("auto", "rod")) and major / minor > 6.0 and straight and fill > 0.5 \
                and Lpx * px < 0.8 * field_nm * 1.2 and Lpx * px < 1800.0 and wpx * px < 150.0
            if is_rod:
                # centre-line width: core of the dark band at the middle
                ang = float(np.arctan2(v[1], v[0]))
                if ang <= -np.pi / 2:
                    ang += np.pi
                elif ang > np.pi / 2:
                    ang -= np.pi
                mid = np.abs(t) < 0.25 * Lpx
                zline = float(np.percentile(np.abs(z2[ys[mid], xs[mid]]), 75)) if mid.any() else 0.0
                rods.append(dict(x=cxx + 0.0, y=cyy + 0.0, d=2 * np.sqrt(Lpx * wpx * px * px / np.pi), el=Lpx / wpx,
                                 ang=ang, z=zline * 2.0, halo=0.0, core=0.0, kind=1, L=Lpx * px, w=wpx * px,
                                 ends=(t.min(), t.max(), v, (cxx, cyy))))
            elif ext >= ext_sup_px:
                support[lab == i + 1] = True

    # ---- rod / blob arbitration ----------------------------------------------------------------------------
    rod_mask = np.zeros((H, W), bool)
    for r in rods:
        t0, t1, v, (cx0, cy0) = r["ends"]
        for tt in np.linspace(t0, t1, int(max(2, (t1 - t0))) + 1):
            yy, xx = int(round(cy0 + tt * v[1])), int(round(cx0 + tt * v[0]))
            if 0 <= yy < H and 0 <= xx < W:
                rod_mask[yy, xx] = True
    if rod_mask.any():
        rd = ndi.distance_transform_edt(~rod_mask)
        keep = []
        for c in cands:
            iy, ix = int(round(c["y"])), int(round(c["x"]))
            iy, ix = min(max(iy, 0), H - 1), min(max(ix, 0), W - 1)
            if rd[iy, ix] < 0.6 * max(c["L"] / px, 4.0) + 6:   # blob sits on a rod -> belongs to the rod
                continue
            keep.append(c)
        cands = keep
    allc = cands + rods

    # ---- support proximity / isolation -------------------------------------------------------------------
    if support.any():
        sd = ndi.distance_transform_edt(~support) * px
    else:
        sd = None
    for c in allc:
        iy, ix = min(max(int(round(c["y"])), 0), H - 1), min(max(int(round(c["x"])), 0), W - 1)
        c["sup_d"] = float(sd[iy, ix] - 0.5 * c["w"]) if sd is not None and c["kind"] == 0 else (
            float(sd[iy, ix]) if sd is not None else 1e9)
        c["on_support"] = 1.0 if c["sup_d"] < 0.5 * c["d"] else 0.0

    # ---- confidence ---------------------------------------------------------------------------------------
    for c in allc:
        z = c["z"]
        s_z = 1.0 / (1.0 + np.exp(-(z - (z_min + 2.0)) / 1.5))        # z ~ z_min -> ~0.2, z ~ z_min+4 -> ~0.9
        ring = 1.0
        if c["kind"] == 0:
            hh = c["halo"]
            ring = 0.6 + 0.4 / (1.0 + np.exp(-(hh / 0.6 - 0.5) * 3.0)) if c["core"] > 0 else 1.0
        sup = 1.0                                   # support sitting is reported (on_support, isolation), not penalised
        c["conf"] = float(np.clip(s_z * ring * sup, 0, 1))

    # ---- neighbours (weak ones count for isolation) -------------------------------------------------------
    if allc:
        P = np.array([[c["x"], c["y"]] for c in allc]) * px
        R = np.array([0.5 * c["d"] if c["kind"] == 0 else 0.5 * c["w"] for c in allc])
        from scipy.spatial import cKDTree
        tree = cKDTree(P)
        for i, c in enumerate(allc):
            if c["kind"] == 1:
                # rods: distance from the segment axis ends handled approximately by the half length
                rr = 0.5 * c["L"]
            else:
                rr = R[i]
            dist, idx = tree.query(P[i], k=min(len(allc), 12))
            best = 1e9
            for dj, j in zip(np.atleast_1d(dist), np.atleast_1d(idx)):
                if j == i:
                    continue
                rj = 0.5 * allc[j]["L"] if allc[j]["kind"] == 1 else R[j]
                best = min(best, dj - rr - rj)
            c["nb"] = float(best)
            c["iso"] = float(min(best, c["sup_d"]))
    # ---- assemble ----------------------------------------------------------------------------------------
    out = [c for c in allc if c["z"] >= z_min]
    out.sort(key=lambda c: -c["conf"])
    out = out[:max_candidates]
    tab = np.zeros((len(out), len(COLUMNS)))
    var = np.zeros(len(out))
    for i, c in enumerate(out):
        tab[i] = [(c["x"] - (W - 1) / 2) * px, (c["y"] - (H - 1) / 2) * px, c["d"], max(c["el"], 1.0), c["ang"],
                  max(c.get("iso", 1e9), 0.0) if c.get("iso", 1e9) < 1e8 else field_nm, c["z"], c["conf"], c["L"],
                  c["w"], c["kind"], c["on_support"], float(c.get("bright", False)), float(c.get("n_merged", 1)),
                  min(max(c.get("nb", 1e9), 0.0), field_nm)]
        # localisation: ~ size / (2 z) of the blob, floor of 0.3 px; a merged group adds the spread of its members
        sig = max(c["d"] / (2.0 * max(c["z"], 1.0)), 0.3 * px)
        if c.get("n_merged", 1) > 1:
            sig = float(np.hypot(sig, c["spread"] / np.sqrt(c["n_merged"])))
        var[i] = sig * sig
    n_conf = int((tab[:, COLUMNS.index("confidence")] > 0.5).sum()) if len(out) else 0
    quality.update(n_candidates=len(out), n_confident=n_conf, n_neighbours=len(allc), n_raw_blobs=n_raw,
                   n_merged_groups=int(sum(c.get("n_merged", 1) > 1 for c in out)),
                   support_fraction=float(support.mean()))
    valid = bool(n_conf >= 1 and excess > 0.01)
    return ParticleList(tab, var, valid, quality, px, (H, W))


class ParticleEye:
    """Eye: image -> "particle_list" feature (detector frame, nm).
    ``hints``: {"size_range_nm": (lo, hi), "kind": str, "merge_factor": float (0 = no corner merge)}."""
    id = EYE_ID
    version = EYE_VERSION
    accepts = frozenset({"image"})
    produces = frozenset({"particle_list"})
    requires = frozenset()

    def observe(self, frames, change=None, hints=None):
        hints = hints or {}
        feats = []
        for fv in frames:
            pl = detect_particles(fv.pixels, fv.sampling.pixel, hints.get("size_range_nm"), hints.get("kind", "auto"),
                                  merge_factor=float(hints.get("merge_factor", 1.5)))
            q = dict(pl.quality)
            q["columns"] = ",".join(COLUMNS)
            feats.append(Feature("particle_list", pl.table.copy(), "nm", np.repeat(pl.pos_var_nm2[:, None], 2, axis=1),
                                 "detector", pl.valid, "%s@%s" % (EYE_ID, EYE_VERSION), (fv.id,),
                                 {k: float(v) for k, v in q.items() if isinstance(v, (int, float, np.floating))}))
        return feats


def particle_offset(pixels, pixel_nm, guess_nm=(0.0, 0.0), radius_nm=40.0, band_nm=(1.5, 12.0), iters=3):
    """Offset (detector nm from the frame centre) of the isolated object near ``guess_nm``: centroid of the
    band-passed contrast energy inside a disc of ``radius_nm``, re-centred ``iters`` times.  Robust to the
    Fresnel-fringe splitting of a small defocused particle into several blobs.  Returns
    (offset_nm (2,), sigma_nm, valid, quality)."""
    from scipy import ndimage as ndi
    f = np.asarray(pixels, float)
    ny, nx = f.shape
    lo, hi = band_nm[0] / pixel_nm, band_nm[1] / pixel_nm
    g = ndi.gaussian_filter(f, max(lo, 0.5)) - ndi.gaussian_filter(f, hi)
    noise = 1.4826 * np.median(np.abs(g - np.median(g)))
    e = np.clip((g / max(noise, 1e-9)) ** 2 - 1.0, 0, None)          # excess energy over noise
    yy, xx = np.mgrid[:ny, :nx]
    cx, cy = nx / 2.0 + guess_nm[0] / pixel_nm, ny / 2.0 + guess_nm[1] / pixel_nm
    r = radius_nm / pixel_nm
    for _ in range(iters):
        w = e * (np.hypot(xx - cx, yy - cy) <= r)
        tot = w.sum()
        if tot <= 0:
            return np.array([np.nan, np.nan]), np.inf, False, dict(energy=0.0)
        cx, cy = (w * xx).sum() / tot, (w * yy).sum() / tot
    ring = e * ((np.hypot(xx - cx, yy - cy) > r) & (np.hypot(xx - cx, yy - cy) <= 2 * r))
    inside = float(tot / max(np.pi * r * r, 1))
    outside = float(ring.sum() / max(3 * np.pi * r * r, 1))
    contrast = inside / max(outside, 1e-9)
    n_eff = float(tot ** 2 / max((w ** 2).sum(), 1e-9))
    sig = float(r * pixel_nm / np.sqrt(max(n_eff, 1.0)))
    off = np.array([(cx - nx / 2.0) * pixel_nm, (cy - ny / 2.0) * pixel_nm])
    valid = bool(contrast > 3.0 and inside > 0.05)
    return off, max(sig, pixel_nm * 0.5), valid, dict(contrast=contrast, energy_density=inside, n_eff=n_eff)
