"""Ridge eye: straight elongated objects (needles, rods, wires, tubes, fibres) in ONE defocused bright-field image.

Contract (ADR 0009): pixels + nm/px in, physical features out. Nothing about the instrument or the specimen; every
parameter is a physical quantity (nm) or a dimensionless significance.

What it reports, per object, in the detector frame (x right, y down, origin at the frame centre, nm): the MIDPOINT
of the full extent (not the centroid of the contrast, not an end), the axis angle, length and width, each with a
1-sigma uncertainty, and a confidence. The uncertainty of the midpoint is anisotropic: ``sigma_across_nm`` is set
by the cross profile, ``sigma_along_nm`` by how well both ends are seen. ``clipped`` = 1 means an end leaves the
frame: the along-axis position of the midpoint is then unknown (``sigma_along_nm`` = half the visible length) and
only the cross-axis coordinate may be used.

Two regimes, one output:

- **resolved** (``resolved`` = 1): the object is wider than a few pixels and has strong contrast (two Fresnel-fringed
  sidewalls). It is a connected component of the strong-contrast mask whose pixels lie in a straight strip. The
  midpoint is the middle of the strip's extent along and across its principal axis. Curved or branched strong
  components (support film strands, hole edges) are *support*: never reported, masked for the faint search.
- **unresolved** (``resolved`` = 0): a line about one pixel wide with a per-pixel contrast near the noise (a
  nanotube at survey sampling). Found by straight-line integration: Hough votes of weakly significant pixels outside
  the support, then a cross-profile scan along each line (centre against flanks), with the ends placed by a
  change-point (CUSUM) criterion. Stretches hidden by the support are bridged; an end that lies at a hidden stretch
  inflates ``sigma_along_nm`` by the hidden length. ``width_nm`` is then an upper bound (about one pixel).

Known gap between the two regimes: a line narrower than three pixels but strong enough to enter the strong-contrast
mask in pieces (more than about 3 sigma of the pixel noise per pixel) is neither a resolved strip nor outside the
hidden area. Image it at a sampling where it is wider than three pixels, or with less dose.

``value`` columns of the "ridge_list" feature: see ``COLUMNS``. ``angle_rad`` = atan2(dy, dx) of the axis in
(-pi/2, pi/2].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi

from emloop.core.types import Feature

EYE_ID = "ridges"
EYE_VERSION = "0.1"

COLUMNS = ("x_nm", "y_nm", "angle_rad", "length_nm", "width_nm", "sigma_along_nm", "sigma_across_nm",
           "sigma_angle_rad", "sigma_length_nm", "sigma_width_nm", "confidence", "contrast_z", "clipped", "resolved",
           "on_support", "isolation_nm")


@dataclass
class RidgeList:
    """Objects sorted by confidence (descending). ``table`` has ``COLUMNS`` as columns."""
    table: np.ndarray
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


def _wrap(a):
    a = (a + np.pi / 2) % np.pi - np.pi / 2
    return a + np.pi if a <= -np.pi / 2 else a


def noise_units(pixels, bg_px):
    """Flattened frame in units of the pixel noise, and its sigma-2 px band-pass in robust z units."""
    x = np.asarray(pixels, np.float64)
    n = (x - ndi.gaussian_filter(x, bg_px, mode="reflect")) / _noise_sigma(x)
    g2 = ndi.gaussian_filter(n, 2.0)
    return n, g2 / _mad(g2)


def strong_components(z2, z_bold):
    """Labelled components of the strong-contrast mask (closed by one pixel)."""
    m = ndi.binary_closing(np.abs(z2) > z_bold, iterations=1)
    lab, nl = ndi.label(m, structure=np.ones((3, 3)))
    return lab, nl


def _strip(ys, xs):
    """Principal-axis description of a pixel set: centre, unit axis v, coordinates along (t) and across (u)."""
    cx, cy = xs.mean(), ys.mean()
    C = np.cov(np.vstack([xs - cx, ys - cy]))
    ev, evec = np.linalg.eigh(C)
    v = evec[:, 1]
    t = (xs - cx) * v[0] + (ys - cy) * v[1]
    u = -(xs - cx) * v[1] + (ys - cy) * v[0]
    return (cx, cy), v, t, u


def _resolved(z2, lab, nl, px, w_rng, l_rng, min_aspect, straightness, support_width_nm=100.0, z_bold=4.0,
              edge_px=2):
    """Straight strips among the strong components. Returns (objects, support mask)."""
    H, W = z2.shape
    objs, support = [], np.zeros((H, W), bool)
    slices = ndi.find_objects(lab)
    for i, sl in enumerate(slices):
        if sl is None:
            continue
        ext = float(np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start))
        if ext * px < 0.5 * l_rng[0]:
            continue
        sub = lab[sl] == i + 1
        ys, xs = np.nonzero(sub)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        (cx, cy), v, t, u = _strip(ys, xs)
        L = t.max() - t.min() + 1.0
        wpx = u.max() - u.min() + 1.0
        # straightness: the centre line (median u in bins along t) stays on the axis
        nb = int(np.clip(L // max(wpx, 4.0), 4, 24))
        edges = np.linspace(t.min(), t.max() + 1e-6, nb + 1)
        k = np.clip(np.digitize(t, edges) - 1, 0, nb - 1)
        mid = np.array([np.median(u[k == j]) if np.any(k == j) else 0.0 for j in range(nb)])
        wloc = np.array([np.ptp(u[k == j]) + 1.0 if np.any(k == j) else 0.0 for j in range(nb)])
        bend = float(np.max(np.abs(mid - np.median(mid))))
        straight = bend <= straightness * L + 1.0 and np.max(wloc) <= 1.6 * np.median(wloc) + 2.0
        fill = len(ys) / max(L * wpx, 1.0)
        ok = (straight and L / wpx >= min_aspect and fill >= 0.4 and w_rng[0] <= wpx * px <= w_rng[1]
              and L * px <= l_rng[1])
        if not ok:
            if ext * px >= l_rng[0] or len(ys) * px * px >= l_rng[0] * w_rng[1]:
                support[sl][sub] = True
            continue
        clipped = bool(xs.min() < edge_px or ys.min() < edge_px or xs.max() >= W - edge_px or ys.max() >= H - edge_px)
        if L * px < l_rng[0] and not clipped:
            continue
        # a free-standing object is bounded by background: no other strong structure within its own width (a piece
        # of fringe inside or beside a support strand is not)
        r = int(np.clip(round(max(wpx, 0.5 * support_width_nm / px)), 3, 40))
        y0, y1, x0, x1 = max(sl[0].start - r, 0), min(sl[0].stop + r, H), max(sl[1].start - r, 0), min(sl[1].stop + r, W)
        own = lab[y0:y1, x0:x1] == i + 1
        ring = ndi.binary_dilation(own, iterations=r) & ~own
        if np.mean(lab[y0:y1, x0:x1][ring] > 0) > 0.05:
            continue
        tm, um = 0.5 * (t.max() + t.min()), 0.5 * (u.max() + u.min())
        # ... and it ENDS: the contrast does not continue beyond either end along the axis (a fragment of the
        # fringe of a support strand does, more weakly than the mask threshold)
        ext = max(wpx, 30.0 / px, 6.0)
        tt, uu = np.meshgrid(np.arange(2.0, ext + 2.0), np.arange(-0.5 * wpx, 0.5 * wpx + 1.0))
        cont = 0.0
        for end, d in ((t.max(), 1.0), (t.min(), -1.0)):
            ex = cx + (end + d * tt) * v[0] - (um + uu) * v[1]
            ey = cy + (end + d * tt) * v[1] + (um + uu) * v[0]
            inside = (ex >= 0) & (ex <= W - 1) & (ey >= 0) & (ey <= H - 1)
            if inside.mean() < 0.5:
                continue                                           # the frame ends here (clipped)
            zz = np.abs(z2[np.int32(np.round(ey[inside])), np.int32(np.round(ex[inside]))])
            cont = max(cont, float(np.mean(zz > 0.5 * z_bold)))
        if cont > 0.25:
            continue
        x0, y0 = cx + tm * v[0] - um * v[1], cy + tm * v[1] + um * v[0]
        z = float(np.percentile(np.abs(z2[ys, xs]), 75))
        # ends and sidewalls are edges of a thresholded band-pass: about a pixel each, two ends / walls averaged for
        # the midpoint. Length and width include the outer fringe and the mask's smoothing on both sides (a few
        # pixels, the same at both ends: the midpoint is unbiased, the extent is not)
        s_end = 1.0
        objs.append(dict(x=x0, y=y0, ang=_wrap(float(np.arctan2(v[1], v[0]))), L=L * px, w=wpx * px,
                         s_along=(0.5 * L if clipped else s_end / np.sqrt(2.0)) * px, s_across=0.5 * px,
                         s_ang=float(np.sqrt(2.0) / max(L, 1.0)), s_L=(0.5 * L if clipped else 4.0) * px,
                         s_w=4.0 * px, z=z, snr=z * np.sqrt(len(ys)) / 4.0, clipped=clipped, resolved=True,
                         hidden=0.0, label=i + 1))
    return objs, support


def _line_profile(n, p0, v, half_len, cross=6):
    """Sample ``n`` on a strip around the line p0 + t v, t in [-half_len, half_len]: rows = cross offset s."""
    s = np.arange(-cross, cross + 1, dtype=np.float32)[:, None]
    t = np.arange(-half_len, half_len + 1, dtype=np.float32)[None, :]
    nrm = np.array([-v[1], v[0]], np.float32)
    x = (p0[0] + s * nrm[0] + t * v[0]).astype(np.float32)
    y = (p0[1] + s * nrm[1] + t * v[1]).astype(np.float32)
    inside = (x[cross] >= 0) & (x[cross] <= n.shape[1] - 1) & (y[cross] >= 0) & (y[cross] <= n.shape[0] - 1)
    return cv2.remap(n, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), x[cross], y[cross], inside, t[0]


def _runs(on):
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cut + 1]]
    stops = np.r_[idx[cut], idx[-1]]
    return list(zip(starts.tolist(), stops.tolist()))


def _cusum_end(score, level, lo, hi, direction):
    """Change point of ``score`` (on-level ``level`` -> 0) searched in [lo, hi]; ``direction`` +1: the object ends
    towards larger index."""
    lo, hi = int(max(lo, 0)), int(min(hi, len(score) - 1))
    if hi <= lo:
        return lo
    seg = score[lo:hi + 1] - 0.5 * level
    c = np.cumsum(seg) if direction > 0 else np.cumsum(seg[::-1])
    k = int(np.argmax(c))
    return lo + k if direction > 0 else hi - k


def _unresolved(n, block, px, l_rng, z_faint, snr_min, gap_nm, hidden_gap_nm, max_lines=40):
    """Faint one-pixel lines outside ``block`` (see module docstring)."""
    H, W = n.shape
    n32 = n.astype(np.float32)
    zs = ndi.gaussian_filter(n, 0.7)
    zs = zs / _mad(zs)
    blk32 = block.astype(np.float32)
    lmin = max(l_rng[0] / px, 20.0)
    win = int(np.clip(round(0.25 * lmin), 7, 21)) | 1
    gap = max(gap_nm / px, 3.0)
    hidden_gap = hidden_gap_nm / px                                 # longest stretch bridged under the support
    half = int(np.hypot(H, W) / 2) + 2
    centre = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    out = []
    for sign in (-1.0, 1.0):                                       # dark line (underfocus) / bright line
        bits = ((sign * zs > z_faint) & ~block).astype(np.uint8)
        lines = cv2.HoughLines(bits, 1.0, np.pi / 720.0, int(max(0.3 * lmin, 20)))
        if lines is None:
            continue
        seen = []                                                  # Hough peaks come in clusters: one per line
        for rho, theta in lines[:20 * max_lines, 0]:
            nrm = np.array([np.cos(theta), np.sin(theta)])
            v = np.array([-nrm[1], nrm[0]])
            rc = float(rho - centre @ nrm)
            if any(abs(_wrap(theta - t0)) < np.radians(3.0) and abs(rc - r0 * np.sign(np.cos(theta - t0))) < 10.0
                   for r0, t0 in seen):
                continue
            seen.append((rc, float(theta)))
            if len(seen) > max_lines:
                break
            p0 = centre + nrm * rc
            seg, scat = None, 1.0
            for ipass in range(3):                                 # two refinements of the line, then the final scan
                strip, xs, ys, inside, tt = _line_profile(n32, p0, v, half)
                bl = cv2.remap(blk32, xs[None, :], ys[None, :], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=1.0)[0] > 0.5
                bl |= ~inside
                c = 6
                score = sign * (strip[c - 1:c + 2].mean(0) - 0.5 * (strip[c - 5:c - 2].mean(0) + strip[c + 3:c + 6].mean(0)))
                score = np.where(bl, 0.0, score)
                free = ~bl
                cover = ndi.uniform_filter1d(free.astype(float), win)
                # mean over the visible samples of the window: a hidden stretch says nothing, it is not "off"
                sm = np.where(cover > 0.3, ndi.uniform_filter1d(score, win) / np.maximum(cover, 0.3), 0.0)
                if free.sum() < lmin:
                    break
                neg = sm[free & (sm < 0)]                         # background scatter from the signal-free side
                sig = float(np.sqrt(np.mean(neg * neg))) if len(neg) > 10 else 1.0 / np.sqrt(win)
                on = (sm > max(3.0 * sig, 0.3)) & free
                runs = _runs(on)
                if not runs:
                    break
                # bridge gaps that are short or hidden by the support
                merged = [list(runs[0])]
                for a, b in runs[1:]:
                    g0, g1 = merged[-1][1] + 1, a - 1
                    glen = g1 - g0 + 1
                    seen_off = int((~bl[g0:g1 + 1]).sum()) if glen > 0 else 0     # visible samples without the line
                    if glen <= gap or (seen_off <= gap + win and glen <= hidden_gap + win):
                        merged[-1][1] = b
                    else:
                        merged.append([a, b])
                a, b = max(merged, key=lambda r: on[r[0]:r[1] + 1].sum())
                n_on = int(on[a:b + 1].sum())
                if n_on < 0.5 * lmin:
                    break
                level = float(score[a:b + 1][on[a:b + 1]].mean())
                a2 = _cusum_end(score, level, a - win, a + win, -1)
                b2 = _cusum_end(score, level, b - win, b + win, +1)
                seg = (a2, b2, n_on, level, sig, bl, tt, xs, ys)
                if ipass == 2:
                    break
                # refine the line: cross position of the extremum in chunks along the segment
                nchunk = int(np.clip((b2 - a2) // 24, 3, 12))
                tc, uc = [], []
                for ch in np.array_split(np.arange(a2, b2 + 1), nchunk):
                    okc = ~bl[ch]
                    if okc.sum() < 6:
                        continue
                    prof = sign * strip[:, ch[okc]].mean(1)
                    prof = ndi.gaussian_filter1d(prof, 0.8)
                    j = int(np.argmax(prof[2:-2])) + 2             # ``prof`` is signed: the line is its maximum
                    den = prof[j - 1] - 2 * prof[j] + prof[j + 1]
                    d = 0.5 * (prof[j - 1] - prof[j + 1]) / den if den < -1e-9 else 0.0
                    tc.append(float(tt[ch].mean()))
                    uc.append(j - 6 + float(np.clip(d, -1, 1)))
                if len(tc) < 3:
                    break
                A = np.vstack([np.ones(len(tc)), tc]).T
                (u0, slope), res = np.linalg.lstsq(A, np.array(uc), rcond=None)[:2]
                if abs(slope) > 0.1 or abs(u0) > 5:
                    seg = None
                    break
                nrm0 = np.array([-v[1], v[0]])
                p0 = p0 + u0 * nrm0
                ang = np.arctan2(v[1], v[0]) + np.arctan(slope)
                v = np.array([np.cos(ang), np.sin(ang)])
                scat = float(np.std(np.array(uc) - A @ [u0, slope]))
                seg = None                                         # valid only for the line it was measured on
            if seg is None:
                continue
            a2, b2, n_on, level, sig, bl, tt, xs, ys = seg
            L = float(b2 - a2)
            if L < lmin or L * px > l_rng[1]:
                continue
            snr = level * np.sqrt(n_on) / max(sig * np.sqrt(win), 1e-6)   # sig is of a win-averaged score
            if snr < snr_min:
                continue
            tm = 0.5 * (tt[a2] + tt[b2])
            mid = p0 + tm * v
            margin = 3
            clipped = bool(min(xs[a2], ys[a2], W - 1 - xs[a2], H - 1 - ys[a2]) < margin or
                           min(xs[b2], ys[b2], W - 1 - xs[b2], H - 1 - ys[b2]) < margin)
            # hidden stretch touching an end: the end may lie anywhere under it
            hid = 0.0
            for e, d in ((a2, -1), (b2, 1)):
                j, cnt = e + d, 0
                while 0 <= j < len(bl) and bl[j] and cnt < half:
                    j += d
                    cnt += 1
                if cnt >= 2:
                    hid = max(hid, float(cnt))
            covered = float(bl[a2:b2 + 1].mean())
            s_end = max(1.5, 2.0 / max(level, 0.2))                 # change-point scatter, px
            s_al = 0.5 * L if clipped else float(np.hypot(s_end / np.sqrt(2.0), hid / np.sqrt(12.0)))
            out.append(dict(x=float(mid[0]), y=float(mid[1]), ang=_wrap(float(np.arctan2(v[1], v[0]))), L=L * px,
                            w=1.0 * px, s_along=s_al * px, s_across=max(0.3, scat / np.sqrt(3.0)) * px,
                            s_ang=float(max(scat, 0.3) * np.sqrt(12.0) / max(L, 1.0) / np.sqrt(3.0)),
                            s_L=(0.5 * L if clipped else float(np.hypot(np.sqrt(2.0) * s_end, hid / np.sqrt(3.0)))) * px,
                            s_w=1.0 * px, z=level, snr=float(snr), clipped=clipped, resolved=False, hidden=hid * px,
                            covered=covered, bright=sign > 0))
    # several Hough peaks describe the same line: keep the most significant
    out.sort(key=lambda o: -o["snr"])
    keep = []
    for o in out:
        v = np.array([np.cos(o["ang"]), np.sin(o["ang"])])
        dup = False
        for k in keep:
            if abs(_wrap(o["ang"] - k["ang"])) > np.radians(4.0):
                continue
            d = np.array([o["x"] - k["x"], o["y"] - k["y"]])
            if abs(d @ [-v[1], v[0]]) < 5.0 and abs(d @ v) * px < 0.5 * (o["L"] + k["L"]):
                dup = True
                break
        if not dup:
            keep.append(o)
    return keep


def detect_ridges(pixels: np.ndarray, pixel_nm: float, width_range_nm=(0.0, 80.0), length_range_nm=(150.0, 3000.0),
                  min_aspect: float = 6.0, straightness: float = 0.03, z_bold: float = 4.0, z_faint: float = 2.3,
                  snr_min: float = 8.0, gap_nm: float = 30.0, support_width_nm: float = 100.0, fringe_nm: float = 12.0,
                  max_objects: int = 50) -> RidgeList:
    """Straight elongated objects of ``width_range_nm`` x ``length_range_nm`` (see the module docstring).

    ``straightness``: allowed bend of the centre line as a fraction of the length. ``z_bold``: significance of the
    strong-contrast mask (resolved objects, support). ``z_faint`` / ``snr_min``: per-pixel significance of a Hough
    vote and integrated significance of an unresolved line. ``gap_nm``: breaks along a line bridged without support.
    ``support_width_nm``: widest support strand whose interior is hidden from the faint search; ``fringe_nm``: margin
    around strong structures (their outer Fresnel fringes). The apparent width of a resolved object includes its Fresnel fringes (``sigma_width_nm`` says so)."""
    x = np.asarray(pixels, np.float64)
    if x.ndim != 2:
        raise ValueError("pixels must be 2-D")
    H, W = x.shape
    px = float(pixel_nm)
    w_rng = (float(width_range_nm[0]), float(width_range_nm[1]))
    l_rng = (float(length_range_nm[0]), float(length_range_nm[1]))
    bg_px = float(np.clip(3.0 * w_rng[1] / px, 20.0, 0.25 * min(H, W)))
    n, z2 = noise_units(x, bg_px)
    g2 = ndi.gaussian_filter(n, 2.0)
    excess = float(np.mean(g2 * g2) * (4 * np.pi * 4.0) - 1.0)
    lab, nl = strong_components(z2, z_bold)
    objs, support = _resolved(z2, lab, nl, px, (max(w_rng[0], 3.0 * px), w_rng[1] + 4.0 * px), l_rng, min_aspect,
                              straightness, support_width_nm, z_bold)
    quality = {"excess_var": excess, "n_strong_components": float(nl), "support_fraction": float(support.mean()),
               "n_resolved": float(len(objs))}
    if w_rng[0] <= 3.0 * px:                                       # thin objects are admissible at this sampling
        # hidden area for the faint search: every strong structure, the film between the two fringes of a support
        # strand (closing over ``support_width_nm``) and a margin for the outer fringes
        rc = int(np.clip(round(0.5 * support_width_nm / px), 1, 0.05 * min(H, W)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rc + 1, 2 * rc + 1))
        block = cv2.morphologyEx((lab > 0).astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
        block = ndi.binary_dilation(block, iterations=int(max(3, round(fringe_nm / px))))
        faint = _unresolved(n, block, px, l_rng, z_faint, snr_min, gap_nm, 2.5 * (support_width_nm + 2.0 * fringe_nm))
        quality["n_unresolved"] = float(len(faint))
        objs += faint
    else:
        block = support
    # ---- support proximity and isolation ----------------------------------------------------------------
    sd = ndi.distance_transform_edt(~support) * px if support.any() else None
    for o in objs:
        iy, ix = int(np.clip(round(o["y"]), 0, H - 1)), int(np.clip(round(o["x"]), 0, W - 1))
        d_sup = float(sd[iy, ix]) if sd is not None else 1e9
        o["on_support"] = float(d_sup < max(0.5 * o["w"] + 2.0 * px, 4.0 * px) or o.get("covered", 0.0) > 0.25)
        iso = d_sup
        for k in objs:
            if k is o:
                continue
            vk = np.array([np.cos(k["ang"]), np.sin(k["ang"])])
            d = np.array([o["x"] - k["x"], o["y"] - k["y"]])
            al = np.clip(d @ vk, -0.5 * k["L"] / px, 0.5 * k["L"] / px)
            iso = min(iso, float(np.hypot(*(d - al * vk))) * px)
        o["iso"] = iso
        o["conf"] = float(1.0 / (1.0 + np.exp(-(o["snr"] - (snr_min + 4.0)) / 2.0)))
    objs.sort(key=lambda o: -o["conf"])
    objs = objs[:max_objects]
    tab = np.zeros((len(objs), len(COLUMNS)))
    for i, o in enumerate(objs):
        tab[i] = [(o["x"] - (W - 1) / 2) * px, (o["y"] - (H - 1) / 2) * px, o["ang"], o["L"], o["w"], o["s_along"],
                  o["s_across"], o["s_ang"], o["s_L"], o["s_w"], o["conf"], o["z"], float(o["clipped"]),
                  float(o["resolved"]), o["on_support"], min(o["iso"], max(H, W) * px)]
    n_conf = int((tab[:, COLUMNS.index("confidence")] > 0.5).sum()) if len(objs) else 0
    quality.update(n_objects=float(len(objs)), n_confident=float(n_conf))
    return RidgeList(tab, bool(n_conf >= 1), quality, px, (H, W))


def position_cov(row) -> np.ndarray:
    """2x2 covariance (nm^2, detector x/y) of the midpoint of one table row: anisotropic along / across the axis."""
    r = dict(zip(COLUMNS, row))
    c, s = np.cos(r["angle_rad"]), np.sin(r["angle_rad"])
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([r["sigma_along_nm"] ** 2, r["sigma_across_nm"] ** 2]) @ R.T


class RidgeEye:
    """Eye: image -> "ridge_list" feature (detector frame, nm). ``hints``: any keyword of ``detect_ridges``
    (``width_range_nm``, ``length_range_nm``, ``min_aspect``, ``straightness``, ``z_bold``, ``z_faint``, ``snr_min``,
    ``gap_nm``). ``cov`` of the feature: per object the 2x2 midpoint covariance, flattened (N, 4)."""
    id = EYE_ID
    version = EYE_VERSION
    accepts = frozenset({"image"})
    produces = frozenset({"ridge_list"})
    requires = frozenset()
    PARAMS = ("width_range_nm", "length_range_nm", "min_aspect", "straightness", "z_bold", "z_faint", "snr_min", "gap_nm",
              "support_width_nm", "fringe_nm")

    def observe(self, frames, change=None, hints=None):
        kw = {k: v for k, v in (hints or {}).items() if k in self.PARAMS and v is not None}
        feats = []
        for fv in frames:
            rl = detect_ridges(fv.pixels, fv.sampling.pixel, **kw)
            cov = np.array([position_cov(r).ravel() for r in rl.table]).reshape(-1, 4)
            q = {k: float(v) for k, v in rl.quality.items()}
            feats.append(Feature("ridge_list", rl.table.copy(), "nm", cov, "detector", rl.valid,
                                 "%s@%s" % (EYE_ID, EYE_VERSION), (fv.id,), q))
        return feats
