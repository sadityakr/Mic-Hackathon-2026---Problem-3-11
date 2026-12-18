"""Direct-beam eye: a DIFFRACTION frame with the transmitted beam visible (no beam stop, e.g. the screen camera) ->
position of the transmitted beam in mrad in the detector frame, with uncertainty.

Convention: position relative to the frame centre ((n - 1) / 2), x to the right, y UP, scaled by the frame's
angular pixel size. The eye knows nothing of camera length, deflectors or the specimen.

Method: brightest (lightly smoothed) pixel inside the usable field; weights max(I - background - f * peak, 0) inside
a circle around it; intensity-weighted centroid, the circle re-centred on the centroid twice (a saturated plateau
has no single brightest pixel). A clipped (saturated) top leaves the centroid of a symmetric spot unbiased; it is
counted and widens the uncertainty. With an expected position (hint) the search is confined to its neighbourhood
and the peak must stand out against an annulus around it: after the pattern has been centred a diffracted spot can
be brighter than the transmitted beam.

``beam_candidates`` lists the brightest separate discs of a frame for the consensus fit of the origin solver (used
only when the single brightest disc is not the same beam in every frame).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

EYE_ID = "direct_beam"
VERSION = "0.1"


def _grid(shape, mrad_per_px):
    ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]
    X = (xx - (nx - 1) / 2.0) * mrad_per_px
    Y = -(yy - (ny - 1) / 2.0) * mrad_per_px
    return X, Y


def _field(shape, mrad_per_px, acceptance_radius_frac):
    """Usable field (round screen in a square array) and its radius in mrad."""
    ny, nx = shape
    X, Y = _grid(shape, mrad_per_px)
    R = float(acceptance_radius_frac or 1.0) * 0.5 * min(ny, nx) * mrad_per_px
    return X, Y, np.hypot(X, Y) <= R, R


def observe_direct_beam(pixels, mrad_per_px, *, threshold_frac=0.15, window_mrad=1.7, min_weight=10.0,
                        min_peak_counts=20.0, saturation_counts=None, acceptance_radius_frac=None,
                        expected_mrad=None, search_radius_mrad=1.4, min_peak_frac=0.025, annulus_mrad=(1.9, 2.7),
                        min_contrast=4.0, counts_per_e=None, sigma_floor_px=0.02):
    """-> dict(valid, position_mrad (2,), cov (2, 2) mrad^2, quality).

    threshold_frac: weights are counts above this fraction of the net peak. window_mrad: radius of the weight circle.
    expected_mrad: expected beam position (detector mrad); then the peak is searched within search_radius_mrad of it
    and must reach max(min_peak_counts, min_peak_frac * frame maximum) and min_contrast x the median of the annulus
    annulus_mrad around the expected position."""
    img = np.asarray(pixels, float)
    px = float(mrad_per_px)
    bad = {"valid": False, "position_mrad": np.array([math.nan, math.nan]), "cov": np.full((2, 2), math.nan)}
    if img.ndim != 2 or not np.isfinite(px) or px <= 0:
        return dict(bad, quality={"reason_code": 1.0})
    X, Y, field, R = _field(img.shape, px, acceptance_radius_frac)
    bg = float(np.median(img[field]))
    noise = 1.4826 * float(np.median(np.abs(img[field] - bg)))
    net = np.where(field, img - bg, 0.0)
    sm = ndimage.uniform_filter(net, 3, mode="nearest")
    search = field
    near = expected_mrad is not None
    if near:
        e = np.asarray(expected_mrad, float).reshape(2)
        search = field & (np.hypot(X - e[0], Y - e[1]) <= float(search_radius_mrad))
    if not search.any():
        return dict(bad, quality={"reason_code": 2.0})
    k = int(np.argmax(np.where(search, sm, -np.inf)))
    iy, ix = np.unravel_index(k, img.shape)
    peak = float(net[iy, ix])
    frame_max = float(net.max())
    q = {"peak_counts": float(img[iy, ix]), "background": bg, "frame_max": float(img.max()), "near_axis": float(near),
         "field_radius_mrad": R, "pixel_mrad": px}
    ok = peak >= float(min_peak_counts)
    if near:
        ann = field & (np.hypot(X - e[0], Y - e[1]) >= annulus_mrad[0]) & (np.hypot(X - e[0], Y - e[1]) <= annulus_mrad[1])
        ring = float(np.median(net[ann])) if ann.any() else 0.0
        q["contrast"] = peak / max(ring, noise, 1e-9)
        ok = ok and peak >= float(min_peak_frac) * frame_max and peak >= float(min_contrast) * max(ring, 0.0)
    c = np.array([X[iy, ix], Y[iy, ix]])
    thr = float(threshold_frac) * peak
    W = 0.0
    w = m = None
    for _ in range(3):                                           # re-centre the circle on the centroid
        m = field & (np.hypot(X - c[0], Y - c[1]) <= float(window_mrad))
        w = np.where(m, np.clip(net - thr, 0.0, None), 0.0)
        W = float(w.sum())
        if W <= 0:
            break
        c = np.array([float((w * X).sum() / W), float((w * Y).sum() / W)])
    if W <= 0:
        return dict(bad, quality=dict(q, reason_code=3.0, weight_sum=0.0))
    lit = w > 0
    sat = int(np.count_nonzero(img[m] >= float(saturation_counts))) if saturation_counts else 0
    # centroid variance from independent pixel noise: shot noise (counts as electrons unless the gain is known) + floor
    gain = float(counts_per_e) if counts_per_e else 1.0
    var_i = np.where(lit, np.clip(net, 0.0, None) * gain + noise ** 2, 0.0)
    vx = float((var_i * (X - c[0]) ** 2).sum()) / W ** 2
    vy = float((var_i * (Y - c[1]) ** 2).sum()) / W ** 2
    floor = float(sigma_floor_px) * px * (3.0 if sat else 1.0)
    cov = np.diag([vx + floor ** 2, vy + floor ** 2])
    r2 = float((w * ((X - c[0]) ** 2 + (Y - c[1]) ** 2)).sum() / W)
    margin = R - float(np.hypot(*c)) - float(window_mrad)        # the whole weight circle lies on the screen if >= 0
    q.update(weight_sum=W, n_lit=float(lit.sum()), saturated_px=float(sat), rms_radius_mrad=math.sqrt(max(r2, 0.0)),
             edge_margin_mrad=margin, noise_counts=noise)
    valid = bool(ok and W >= float(min_weight) and margin >= 0.0 and np.isfinite(c).all())
    return {"valid": valid, "position_mrad": c, "cov": cov, "quality": q}


def beam_candidates(pixels, mrad_per_px, *, max_n=14, min_counts=12.0, min_frac=0.06, min_sep_mrad=1.0,
                    window_mrad=1.7, smooth_px=1.5, threshold_frac=0.15, acceptance_radius_frac=None):
    """Brightest separate discs of a frame: rows (x_mrad, y_mrad, brightness / brightest), brightest first. A disc
    counts when its smoothed maximum reaches max(min_counts, min_frac * frame maximum), its weight circle lies fully
    on the screen and it is at least min_sep_mrad from a brighter one."""
    img = np.asarray(pixels, float)
    px = float(mrad_per_px)
    X, Y, field, R = _field(img.shape, px, acceptance_radius_frac)
    bg = float(np.median(img[field]))
    net = np.where(field, img - bg, 0.0)
    sm = ndimage.gaussian_filter(net, float(smooth_px))
    top = float(sm.max())
    if top <= 0:
        return np.zeros((0, 3))
    size = int(min(max(3, 2 * round(min_sep_mrad / px / 2) + 1), min(img.shape)))
    peaks = (sm == ndimage.maximum_filter(sm, size=size)) & (sm >= max(float(min_counts), float(min_frac) * top)) & field
    iy, ix = np.nonzero(peaks)
    order = np.argsort(-sm[iy, ix])
    out = []
    for j in order:
        c = np.array([X[iy[j], ix[j]], Y[iy[j], ix[j]]])
        if R - float(np.hypot(*c)) - float(window_mrad) < 0:
            continue
        if any(np.hypot(*(c - o[:2])) < float(min_sep_mrad) for o in out):
            continue
        pk = float(net[iy[j], ix[j]])
        m = np.hypot(X - c[0], Y - c[1]) <= float(window_mrad)
        w = np.where(m & field, np.clip(net - float(threshold_frac) * pk, 0.0, None), 0.0)
        W = float(w.sum())
        if W > 0:
            c = np.array([float((w * X).sum() / W), float((w * Y).sum() / W)])
        out.append((c[0], c[1], float(sm[iy[j], ix[j]]) / top))
        if len(out) >= int(max_n):
            break
    return np.array(out, float).reshape(-1, 3)


class DirectBeamEye:
    """Eye protocol wrapper. observe(frames) -> one Feature('direct_beam_position') per frame (mrad, detector frame,
    y up). hints: ``direct_beam_position`` (expected position, Feature or (2,) array, mrad) with
    ``search_radius_mrad``; ``saturation_counts`` and ``acceptance_radius_frac`` (detector format and geometry);
    ``candidates`` = N appends one Feature('spot_list') per frame with the N brightest discs (x, y, brightness)."""
    id = EYE_ID
    version = VERSION
    accepts = frozenset({"diffraction"})
    produces = frozenset({"direct_beam_position", "spot_list"})
    requires = frozenset()

    def __init__(self, **params):
        self.params = params

    def observe(self, frames, change=None, hints=None):
        from emloop.core.types import Feature
        hints = dict(hints or {})
        exp = hints.get("direct_beam_position")
        if exp is not None:
            exp = np.asarray(exp.value if hasattr(exp, "value") else exp, float)[:2]
        kw = dict(self.params)
        for k in ("saturation_counts", "acceptance_radius_frac", "search_radius_mrad"):
            if hints.get(k) is not None:
                kw[k] = hints[k]
        src = "%s@%s" % (EYE_ID, VERSION)
        out, cands = [], []
        for f in frames:
            d = observe_direct_beam(f.pixels, f.sampling.pixel, expected_mrad=exp,
                                    counts_per_e=f.sampling.counts_per_e, **kw)
            out.append(Feature("direct_beam_position", d["position_mrad"], "mrad", d["cov"], "detector",
                               d["valid"], src, (f.id,), d["quality"]))
            if hints.get("candidates"):
                ck = {k: kw[k] for k in ("window_mrad", "threshold_frac", "acceptance_radius_frac") if k in kw}
                t = beam_candidates(f.pixels, f.sampling.pixel, max_n=int(hints["candidates"]), **ck)
                cands.append(Feature("spot_list", t, "mrad", np.zeros((0, 0)), "detector", bool(len(t)), src, (f.id,),
                                     {"n": float(len(t))}))
        return out + cands
