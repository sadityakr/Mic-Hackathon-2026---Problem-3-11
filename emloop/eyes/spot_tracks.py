"""Spot-track eye: a SERIES of diffraction frames taken while the incident beam is tilted -> tracked reflections.

Use: beam rocking with a stationary stage, precession-like series, 4D-STEM-style tilt series. Contract (ADR 0009):
input = pixels + Sampling (mrad/px) of every frame, plus the acquisition metadata of the series (the NOMINAL beam
tilt of each frame in mrad, optionally its exposure): a property of the measurement, like the sampling. The eye knows
nothing else about the instrument, the specimen or the phase, and reports detector/beam-frame quantities only.

What it does, per series:
1. transmitted beam of every frame (brightest compact peak), checked against a straight-line model of its position
   versus the nominal tilt (a frame whose beam is off the line by more than ``beam_outlier_mrad`` is predicted from
   the line; a frame without a beam is dropped);
2. peaks above ``snr_min`` robust sigma inside the detector acceptance and outside the transmitted disc;
3. static artifacts: a peak that does not rise above the temporal median of the series AT THE SAME DETECTOR PIXEL is
   a fixed feature of the detector or the diffuse background (a reflection moves on the detector with the beam);
4. series walk: on a real column a reflection keeps its position relative to the transmitted beam when the beam is
   tilted (walk 0); a column may add a displacement proportional to the tilt. The eye MEASURES it: every pair of
   peaks from two frames proposes a complex gain (scale and rotation), the proposal most pairs agree on wins, then
   least squares on its inliers. No prior value;
5. clustering of the walk-corrected positions (``cluster_mrad``) -> one track per reflection;
6. aperture photometry of every track in every frame at its predicted detector position -> intensity (counts per
   second above the local background) with sigma, an ``observable`` flag (inside the acceptance, clear of the
   transmitted disc, not saturated) and a ``detected`` flag.

All positions: mrad, x right, y UP, relative to the transmitted beam, as they would be at zero beam tilt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from emloop.core.types import Feature, PhysicalChange

EYE_ID = "spot_tracks"
VERSION = "0.1"

DEFAULTS = {
    "smooth_px": 2.0,                # gaussian smoothing before peak search
    "snr_min": 6.0,                  # peak height in robust sigma of the searched area
    "peak_window_px": 13,            # local-maximum window
    "beam_exclusion_mrad": 5.5,      # peaks nearer than this to the transmitted beam are its own disc / halo
    "search_radius_mrad": None,      # peaks farther than this from the transmitted beam are ignored (None: no limit)
    "acceptance_radius_frac": 1.0,   # usable detector radius as a fraction of the half frame (circular screen: < 1)
    "acceptance_margin_px": 7.0,     # keep this far inside the acceptance
    "static_factor": 0.5,            # a peak must exceed the temporal median by this fraction of its own height ...
    "static_min_frames": 5,          # ... applied only for series of at least this many frames ...
    "static_min_span_mrad": 12.0,    # ... spanning at least this much tilt
    "pair_min_tilt_mrad": 5.0,       # walk: only pairs of frames at least this far apart in tilt vote
    "pair_tol_mrad": 0.35,           # walk: agreement tolerance of a pair with a proposed gain
    "walk_gain_prior": None,         # walk: a gain measured earlier on this instrument state (complex), or None
    "walk_prior_tol": 0.15,          # walk: with a prior, only proposals this close to it are considered
    "walk_gain_max": 3.0,            # walk: proposals with a larger |gain| are ignored
    "walk_min_pairs": 3,             # walk: fewer agreeing pairs -> no walk measured (None), positions used as they are
    "cluster_mrad": 0.9,             # clustering radius of the walk-corrected positions
    "min_frames": 1,                 # a track needs detections in at least this many frames
    "max_tracks": 40,
    "aperture_mrad": 1.2,            # photometry aperture radius
    "annulus_mrad": (2.0, 3.2),      # local background annulus
    "saturation": None,              # counts; a track with a saturated pixel in its aperture is not observable there
    "beam_outlier_mrad": 1.5,
    "beam_candidates": 8,            # brightest peaks per frame considered as the transmitted beam
    "recover_weak": False,           # opt-in weak-peak & Friedel-mate local recovery
    "weak_snr_min": 3.5,             # lower SNR threshold when recover_weak is True
    "weak_min_frames": 2,            # distinct frames required to promote a weak walk-corrected cluster
    "weak_min_walk_pairs": 6,        # minimum walk pairs before trusting walk_gain for weak recovery
}


@dataclass
class TrackedReflection:
    pos_mrad: np.ndarray             # (2,) relative to the transmitted beam at zero tilt (walk removed), y up
    pos_sigma_mrad: float
    I: np.ndarray                    # (F,) counts per second above the local background (nan when not observable)
    sigma_I: np.ndarray              # (F,)
    observable: np.ndarray           # (F,) bool: the reflection could have been measured in that frame
    detected: np.ndarray             # (F,) bool: a peak was found there in that frame
    snr: float                       # strongest detection, in robust sigma
    static: bool = False             # fixed detector feature, not a reflection

    @property
    def n_detected(self) -> int:
        return int(np.count_nonzero(self.detected))


@dataclass
class TrackSeries:
    tracks: list                     # TrackedReflection, strongest first; static artifacts NOT included
    static: list                     # TrackedReflection flagged static (position = detector position rel. frame centre)
    tilt_mrad: np.ndarray            # (F,2) nominal beam tilt per frame, as given
    beam_mrad: np.ndarray            # (F,2) transmitted beam relative to the frame centre, y up (nan: not found)
    beam_response: np.ndarray | None  # 2x2: transmitted-beam displacement (mrad on the detector) per mrad nominal tilt
    walk_gain: complex | None        # measured extra displacement of reflections rel. the beam per unit tilt
    walk_pairs: int
    frame_valid: np.ndarray          # (F,) bool
    quality: dict = field(default_factory=dict)

    @property
    def n_tracks(self) -> int:
        return len(self.tracks)


# ------------------------------------------------------------------------------------------------ steps
def _beam_px(sm: np.ndarray):
    iy, ix = np.unravel_index(int(np.argmax(sm)), sm.shape)
    y0, y1, x0, x1 = max(0, iy - 4), iy + 5, max(0, ix - 4), ix + 5
    w = sm[y0:y1, x0:x1] - np.median(sm)
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        return float(ix), float(iy), float(sm[iy, ix])
    yy, xx = np.mgrid[y0:y0 + w.shape[0], x0:x0 + w.shape[1]]
    return float((xx * w).sum() / w.sum()), float((yy * w).sum() / w.sum()), float(sm[iy, ix])


def _top_peaks(sm: np.ndarray, inside: np.ndarray, k: int, win: int):
    """The k brightest local maxima inside the acceptance: [(x px, y px, height)], centroid-refined, brightest first."""
    med = float(np.median(sm[inside])) if inside.any() else 0.0
    m = np.where(inside, sm, med)
    ys, xs = np.nonzero((maximum_filter(m, size=win) == m) & inside & (m > med))
    order = np.argsort(-m[ys, xs])[:k]
    out = []
    for iy, ix in zip(ys[order], xs[order]):
        y0, x0 = max(0, iy - 4), max(0, ix - 4)
        w = np.clip(m[y0:iy + 5, x0:ix + 5] - med, 0, None)
        if w.sum() <= 0:
            out.append((float(ix), float(iy), float(m[iy, ix])))
            continue
        yy, xx = np.mgrid[y0:y0 + w.shape[0], x0:x0 + w.shape[1]]
        out.append((float((xx * w).sum() / w.sum()), float((yy * w).sum() / w.sum()), float(m[iy, ix])))
    return out


def fit_beam_line(tilt: np.ndarray, cands: list, outlier_mrad: float, trials: int = 800):
    """Transmitted beam of every frame from candidate peaks. cands[f]: (K_f, 2) positions (mrad), brightest first.

    The brightest peak is not always the transmitted beam: a strongly excited reflection outshines it. The beam is
    the one feature present in EVERY frame at c + B @ tilt; a reflection is lit in a few frames only. So: consensus
    over lines through one candidate of each of three frames, scored by the number of frames with a candidate on the
    line, then least squares on the inliers. Returns (c (2,), B (2,2) or None, pick (F,) candidate index or -1).
    Needs >= 3 frames with non-collinear tilts for B (otherwise the brightest candidate of each frame is the beam)."""
    F = len(cands)
    A = np.c_[np.ones(F), np.asarray(tilt, float).reshape(F, 2)]
    has = np.array([len(c) > 0 for c in cands])
    pick0 = np.where(has, 0, -1)
    first = np.array([c[0] if len(c) else (np.nan, np.nan) for c in cands], float).reshape(F, 2)
    c0 = np.nanmedian(first[has], axis=0) if has.any() else np.zeros(2)
    idx = np.flatnonzero(has)
    if len(idx) < 3 or np.linalg.matrix_rank(A[idx], tol=1e-6) < 3:
        return c0, None, pick0

    def assign(sol):
        pred = A @ sol
        pick, res = np.full(F, -1), np.full(F, np.inf)
        for f in idx:
            d = np.linalg.norm(np.asarray(cands[f], float) - pred[f], axis=1)
            k = int(np.argmin(d))
            if d[k] <= outlier_mrad:
                pick[f], res[f] = k, d[k]
        return pick, res

    rng = np.random.default_rng(0)
    best, best_score = None, (-1, 0.0)
    for _ in range(trials):
        t = rng.choice(idx, 3, replace=False)
        if abs(np.linalg.det(A[t])) < 1e-6:
            continue
        pts = np.array([cands[f][min(int(rng.geometric(0.6)) - 1, len(cands[f]) - 1)] for f in t], float)
        pick, res = assign(np.linalg.solve(A[t], pts))
        n = int((pick >= 0).sum())
        score = (n, -float(res[pick >= 0].sum()))
        if score > best_score:
            best, best_score = pick, score
    if best is None or best_score[0] < 3:
        return c0, None, pick0
    sol = None
    for _ in range(3):
        m = np.flatnonzero(best >= 0)
        if len(m) < 3 or np.linalg.matrix_rank(A[m], tol=1e-6) < 3:
            break
        sol, *_ = np.linalg.lstsq(A[m], np.array([cands[f][best[f]] for f in m], float), rcond=None)
        best, _ = assign(sol)
    if sol is None:
        return c0, None, pick0
    return sol[0], sol[1:].T, best


def measure_walk(z: np.ndarray, v: np.ndarray, frame: np.ndarray, min_tilt: float, tol: float, gain_max: float,
                 min_pairs: int, max_candidates: int = 1500, prior=None, prior_tol: float = 0.15):
    """Walk gain from peak pairs. z: peak positions rel. the beam (complex mrad), v: nominal tilt of the peak's frame
    (complex mrad). A reflection seen in frames i and j obeys z_i - z_j = gain (v_i - v_j). Consensus over all pairs
    (gain 0, the physical case, is always a candidate).

    A periodic pattern aliases: a pair of DIFFERENT reflections a lattice vector G apart votes for gain + G / dv.
    Aliases are rarest among pairs of frames close in tilt (a reflection persists over a small tilt change, and
    G / dv is then large), so proposals are taken from the pairs with the smallest |dv| first; every proposal is
    scored on all pairs. ``prior`` (a gain measured earlier on the same instrument state) restricts proposals to
    |c - prior| < prior_tol.
    Returns (gain or None, number of agreeing pairs)."""
    n = len(z)
    if n < 2:
        return None, 0
    i, j = np.triu_indices(n, 1)
    keep = (frame[i] != frame[j]) & (np.abs(v[i] - v[j]) >= min_tilt)
    i, j = i[keep], j[keep]
    if len(i) < min_pairs:
        return None, 0
    dz, dv = z[i] - z[j], v[i] - v[j]
    order = np.argsort(np.abs(dv), kind="stable")
    cand = (dz / dv)[order]
    cand = cand[np.abs(cand) <= gain_max]
    if prior is not None:
        cand = np.r_[complex(prior), cand[np.abs(cand - complex(prior)) < prior_tol][:max_candidates]]
    else:
        cand = np.r_[0.0 + 0.0j, cand[:max_candidates]]
    best, sbest = None, 0.0
    for k0 in range(0, len(cand), 64):
        c = cand[k0:k0 + 64]
        score = (np.abs(dz[None, :] - c[:, None] * dv[None, :]) < tol).sum(axis=1)
        k = int(np.argmax(score))
        if score[k] > sbest:
            best, sbest = c[k], float(score[k])
    if best is None or sbest < min_pairs:
        return None, int(sbest)
    for _ in range(8):                                            # least squares on the inliers
        inl = np.abs(dz - best * dv) < tol
        if inl.sum() < min_pairs:
            break
        best = np.vdot(dv[inl], dz[inl]) / np.vdot(dv[inl], dv[inl])
    inl = np.abs(dz - best * dv) < tol
    return complex(best), int(inl.sum())


def _photometry(img, x, y, r_ap, r_in, r_out, saturation):
    ny, nx = img.shape
    R = int(np.ceil(r_out)) + 1
    xi, yi = int(round(x)), int(round(y))
    if xi - R < 0 or yi - R < 0 or xi + R >= nx or yi + R >= ny:
        return np.nan, np.nan, False
    sub = img[yi - R:yi + R + 1, xi - R:xi + R + 1]
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    d = np.hypot(xx - (x - xi), yy - (y - yi))
    ap, an = d <= r_ap, (d >= r_in) & (d <= r_out)
    bg = float(np.median(sub[an]))
    mad = 1.4826 * float(np.median(np.abs(sub[an] - bg)))
    val = float(sub[ap].sum() - bg * ap.sum())
    sig = float(np.sqrt(max(val, 0.0) + (mad ** 2) * ap.sum() * (1.0 + ap.sum() / max(an.sum(), 1))))
    sat = bool(saturation is not None and sub[ap].max() >= saturation)
    return val, sig, not sat


# ------------------------------------------------------------------------------------------------ main
def track_series(images, mrad_per_px, tilt_mrad, exposure_s=None, **params) -> TrackSeries:
    """images: sequence of (ny, nx) arrays (row 0 = top); mrad_per_px: scalar or per frame; tilt_mrad: (F,2) nominal
    beam tilt per frame; exposure_s: scalar or per frame (default 1: intensities in counts)."""
    P = dict(DEFAULTS, **params)
    imgs = [np.nan_to_num(np.asarray(a, float)) for a in images]
    F = len(imgs)
    tilt = np.asarray(tilt_mrad, float).reshape(F, 2)
    px = np.broadcast_to(np.asarray(mrad_per_px, float), (F,)).astype(float)
    exp = np.broadcast_to(np.asarray(1.0 if exposure_s is None else exposure_s, float), (F,)).astype(float)
    ny, nx = imgs[0].shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    yy, xx = np.mgrid[:ny, :nx]
    r_acc = float(P["acceptance_radius_frac"]) * min(nx, ny) / 2.0 - float(P["acceptance_margin_px"])
    inside = np.hypot(xx - cx, yy - cy) < r_acc
    sm = [gaussian_filter(a, float(P["smooth_px"])) for a in imgs]

    # 1. transmitted beam: the candidate peak that follows c + B @ tilt through the whole series
    kc, win0 = int(P["beam_candidates"]), int(P["peak_window_px"])
    cand_px = [_top_peaks(sm[f], inside, kc, win0) for f in range(F)]
    cand = [np.array([((x - cx) * px[f], -(y - cy) * px[f]) for x, y, _ in c], float).reshape(-1, 2)
            for f, c in enumerate(cand_px)]
    c0, B, pick = fit_beam_line(tilt, cand, float(P["beam_outlier_mrad"]))
    beam = np.full((F, 2), np.nan)
    beam_px = np.full((F, 2), np.nan)
    for f in range(F):
        if pick[f] >= 0:
            beam[f] = cand[f][pick[f]]
        elif B is not None and len(cand[f]):                      # the beam is not among the candidates: use the line
            beam[f] = c0 + B @ tilt[f]
        if np.isfinite(beam[f]).all():
            beam_px[f] = (cx + beam[f, 0] / px[f], cy - beam[f, 1] / px[f])
    ok = np.isfinite(beam).all(axis=1)
    valid = ok.copy()

    # 2 + 3. peaks, static artifacts
    span = float(np.ptp(tilt, axis=0).max()) if F else 0.0
    use_static = F >= int(P["static_min_frames"]) and span >= float(P["static_min_span_mrad"])
    ref = np.median(np.stack(sm), axis=0) if use_static else None
    win = int(P["peak_window_px"])
    recover_weak = bool(P.get("recover_weak", False))
    snr_min = float(P["snr_min"])
    weak_snr_min = float(P.get("weak_snr_min", 3.5))
    det, det_static, det_weak = [], [], []                         # (frame, z complex mrad, snr, x px, y px)
    noise_f = np.zeros(F)
    bg_f = np.zeros(F)
    for f in range(F):
        if not valid[f]:
            continue
        a = sm[f]
        r_b = np.hypot(xx - beam_px[f, 0], yy - beam_px[f, 1]) * px[f]
        region = inside & (r_b > float(P["beam_exclusion_mrad"]))
        if P["search_radius_mrad"] is not None:
            region &= r_b < float(P["search_radius_mrad"])
        if region.sum() < 500:
            valid[f] = False
            continue
        bg = float(np.median(a[region]))
        noise = 1.4826 * float(np.median(np.abs(a[region] - bg)))
        bg_f[f] = bg
        noise_f[f] = noise
        if noise <= 0:
            valid[f] = False
            continue
        loc_max = region & (a == maximum_filter(a, win))
        peaks = loc_max & (a > bg + snr_min * noise)
        for y, x in zip(*np.nonzero(peaks)):
            z = complex((x - beam_px[f, 0]) * px[f], -(y - beam_px[f, 1]) * px[f])
            rec = (f, z, (a[y, x] - bg) / noise, float(x), float(y))
            if ref is not None and a[y, x] - ref[y, x] <= max(snr_min * noise,
                                                              float(P["static_factor"]) * (a[y, x] - bg)):
                det_static.append(rec)
            else:
                det.append(rec)
        if recover_weak and weak_snr_min < snr_min:
            w_peaks = loc_max & (a > bg + weak_snr_min * noise) & ~peaks
            for y, x in zip(*np.nonzero(w_peaks)):
                z = complex((x - beam_px[f, 0]) * px[f], -(y - beam_px[f, 1]) * px[f])
                rec = (f, z, (a[y, x] - bg) / noise, float(x), float(y))
                if ref is not None and a[y, x] - ref[y, x] <= max(weak_snr_min * noise,
                                                                  float(P["static_factor"]) * (a[y, x] - bg)):
                    continue
                det_weak.append(rec)

    # 4. series walk
    gain, npairs = None, 0
    walk_src = det if det else (det_weak if recover_weak else [])
    if walk_src:
        zf = np.array([d[1] for d in walk_src])
        vf = np.array([complex(*tilt[d[0]]) for d in walk_src])
        ff = np.array([d[0] for d in walk_src])
        gain, npairs = measure_walk(zf, vf, ff, float(P["pair_min_tilt_mrad"]), float(P["pair_tol_mrad"]),
                                    float(P["walk_gain_max"]), int(P["walk_min_pairs"]),
                                    prior=P.get("walk_gain_prior"), prior_tol=float(P["walk_prior_tol"]))
    if gain is not None:
        g = gain
    elif P.get("walk_gain_prior") is not None:
        g = complex(P["walk_gain_prior"])
    else:
        g = 0.0

    # 5. clusters of the walk-corrected positions
    groups: list[list] = []
    for d in sorted(det, key=lambda r: -r[2]):
        zc = d[1] - g * complex(*tilt[d[0]])
        for grp in groups:
            if abs(zc - grp[0][0]) < float(P["cluster_mrad"]):
                grp.append((zc, d))
                break
        else:
            groups.append([(zc, d)])
    groups = [grp for grp in groups if len({d[0] for _, d in grp}) >= int(P["min_frames"])]

    # 6. photometry
    r_ap, (r_in, r_out) = float(P["aperture_mrad"]), P["annulus_mrad"]

    def measure(pos_c: complex, detected_frames, snr, static=False, sigma_pos=0.0):
        I, sI = np.full(F, np.nan), np.full(F, np.nan)
        obs = np.zeros(F, bool)
        for f in range(F):
            if not valid[f]:
                continue
            if static:
                x, y = cx + pos_c.real / px[f], cy - pos_c.imag / px[f]
                zr = complex((x - beam_px[f, 0]) * px[f], -(y - beam_px[f, 1]) * px[f])
            else:
                zr = pos_c + g * complex(*tilt[f])
                x, y = beam_px[f, 0] + zr.real / px[f], beam_px[f, 1] - zr.imag / px[f]
            if np.hypot(x - cx, y - cy) > r_acc - r_out / px[f] or abs(zr) < float(P["beam_exclusion_mrad"]):
                continue
            val, sig, unsat = _photometry(imgs[f], x, y, r_ap / px[f], r_in / px[f], r_out / px[f], P["saturation"])
            if not np.isfinite(val) or not unsat:
                continue
            I[f], sI[f], obs[f] = val / exp[f], sig / exp[f], True
        dm = np.zeros(F, bool)
        dm[list(detected_frames)] = True
        return TrackedReflection(np.array([pos_c.real, pos_c.imag]), float(sigma_pos), I, sI, obs, dm,
                                 float(snr), static)

    tracks = []
    for grp in groups:
        zs = np.array([zc for zc, _ in grp])
        w = np.array([d[2] for _, d in grp])
        pos = complex((zs * w).sum() / w.sum())
        scat = float(np.sqrt((np.abs(zs - pos) ** 2 * w).sum() / w.sum())) if len(zs) > 1 else 0.0
        sigma = max(float(np.median(px)) / 2.0, scat) / np.sqrt(len(zs))
        tracks.append(measure(pos, {d[0] for _, d in grp}, w.max(), sigma_pos=sigma))

    n_weak_recovered = 0
    walk_trusted_for_weak = (
        (gain is not None and npairs >= int(P.get("weak_min_walk_pairs", 6)))
        or P.get("walk_gain_prior") is not None
        or F <= 6
    )
    if recover_weak and walk_trusted_for_weak:
        strong_tracks = list(tracks)
        cluster_r = float(P["cluster_mrad"])
        weak_min_f = int(P.get("weak_min_frames", 2))

        def _exists_near(pos_c: complex) -> bool:
            for trk in tracks:
                if abs(pos_c - complex(trk.pos_mrad[0], trk.pos_mrad[1])) < cluster_r:
                    return True
            return False

        # 6a. Weak multi-frame local maxima clusters (walk-corrected)
        wgroups: list[list] = []
        for d in sorted(det_weak, key=lambda r: -r[2]):
            zc = d[1] - g * complex(*tilt[d[0]])
            for grp in wgroups:
                if abs(zc - grp[0][0]) < cluster_r:
                    grp.append((zc, d))
                    break
            else:
                wgroups.append([(zc, d)])
        for grp in wgroups:
            frames_seen = {d[0] for _, d in grp}
            if len(frames_seen) < weak_min_f:
                continue
            zs = np.array([zc for zc, _ in grp])
            w = np.array([d[2] for _, d in grp])
            pos = complex((zs * w).sum() / w.sum())
            if _exists_near(pos):
                continue
            scat = float(np.sqrt((np.abs(zs - pos) ** 2 * w).sum() / w.sum())) if len(zs) > 1 else 0.0
            sigma = max(float(np.median(px)) / 2.0, scat) / np.sqrt(len(zs))
            tracks.append(measure(pos, frames_seen, float(w.max()), sigma_pos=sigma))
            n_weak_recovered += 1

        # 6b. Friedel-mate recovery for existing strong tracks
        origin_est = 0.0 + 0.0j
        if len(strong_tracks) >= 2:
            z_strong = [complex(t.pos_mrad[0], t.pos_mrad[1]) for t in strong_tracks]
            mids = []
            for i in range(len(z_strong)):
                for j in range(i + 1, len(z_strong)):
                    pi, pj = z_strong[i], z_strong[j]
                    if (pi.real * pj.real + pi.imag * pj.imag) >= 0.0:
                        continue
                    mid = 0.5 * (pi + pj)
                    if abs(mid) <= 5.0 and 0.5 * abs(pi - pj) >= max(2.5, 0.5 * float(P["beam_exclusion_mrad"])):
                        mids.append(mid)
            if len(mids) >= 2:
                m_arr = np.array(mids, dtype=complex)
                dmat = np.abs(m_arr[:, None] - m_arr[None, :]) < 0.5
                counts = dmat.sum(axis=1)
                best_i = int(np.argmax(counts))
                if int(counts[best_i]) >= 2:
                    origin_est = complex(np.mean(m_arr[dmat[best_i]]))

        excl_r = float(P["beam_exclusion_mrad"])
        srch_r = None if P["search_radius_mrad"] is None else float(P["search_radius_mrad"])
        med_px = float(np.median(px))
        for trk in strong_tracks:
            pos_c = complex(trk.pos_mrad[0], trk.pos_mrad[1])
            mate_c = 2.0 * origin_est - pos_c
            if abs(mate_c) < excl_r or (srch_r is not None and abs(mate_c) > srch_r):
                continue
            if _exists_near(mate_c):
                continue
            cand_trk = measure(mate_c, set(), 0.0, sigma_pos=max(trk.pos_sigma_mrad, med_px / 2.0))
            det_frames = set()
            best_snr = 0.0
            for f in range(F):
                if not cand_trk.observable[f]:
                    continue
                if not (np.isfinite(cand_trk.I[f]) and np.isfinite(cand_trk.sigma_I[f]) and cand_trk.sigma_I[f] > 0.0):
                    continue
                snr_f = float(cand_trk.I[f] / cand_trk.sigma_I[f])
                if snr_f < weak_snr_min:
                    continue
                if ref is not None:
                    zr = mate_c + g * complex(*tilt[f])
                    xi = int(round(beam_px[f, 0] + zr.real / px[f]))
                    yi = int(round(beam_px[f, 1] - zr.imag / px[f]))
                    if 0 <= yi < ny and 0 <= xi < nx:
                        h_cur = float(sm[f][yi, xi] - bg_f[f])
                        if h_cur <= 0.0 or float(sm[f][yi, xi] - ref[yi, xi]) <= float(P["static_factor"]) * h_cur:
                            continue
                det_frames.add(f)
                if snr_f > best_snr:
                    best_snr = snr_f
            if det_frames:
                cand_trk.detected[list(det_frames)] = True
                cand_trk.snr = float(best_snr)
                tracks.append(cand_trk)
                n_weak_recovered += 1

    tracks.sort(key=lambda t: -np.nansum(np.where(t.observable, t.I, 0.0)))
    tracks = tracks[:int(P["max_tracks"])]

    statics, sgroups = [], []
    for d in sorted(det_static, key=lambda r: -r[2]):
        for grp in sgroups:
            if np.hypot(d[3] - grp[0][3], d[4] - grp[0][4]) * px[d[0]] < float(P["cluster_mrad"]):
                grp.append(d)
                break
        else:
            sgroups.append([d])
    for grp in sgroups[:int(P["max_tracks"])]:
        x, y = np.mean([d[3] for d in grp]), np.mean([d[4] for d in grp])
        pm = np.median(px)
        statics.append(measure(complex((x - cx) * pm, -(y - cy) * pm), {d[0] for d in grp}, max(d[2] for d in grp),
                               static=True))
    return TrackSeries(tracks, statics, tilt, np.where(valid[:, None], beam, np.nan), B, gain, npairs, valid,
                       {"n_frames": float(F), "n_valid_frames": float(valid.sum()), "n_detections": float(len(det)),
                        "n_static_detections": float(len(det_static)), "n_weak_recovered": float(n_weak_recovered),
                        "beam_replaced": float((ok & (pick != 0)).sum()),
                        "static_rejection": float(use_static), "tilt_span_mrad": span,
                        "median_noise": float(np.median(noise_f[valid])) if valid.any() else float("nan")})


class SpotTrackEye:
    """Eye protocol wrapper. ``change.quantities["beam_tilt"]``: (F,2) nominal beam tilt per frame in mrad
    (required); ``change.quantities["exposure"]``: (F,) s (optional)."""
    id = EYE_ID
    version = VERSION
    accepts = frozenset({"diffraction"})
    produces = frozenset({"spot_tracks"})
    requires = frozenset()

    def __init__(self, **params):
        self.params = params

    def observe(self, frames, change: PhysicalChange | None = None, hints=None) -> list[Feature]:
        if change is None or "beam_tilt" not in change.quantities:
            raise ValueError("spot_tracks needs the nominal beam tilt of every frame (change.quantities['beam_tilt'])")
        ser = track_series([f.pixels for f in frames], [f.sampling.pixel for f in frames],
                           change.quantities["beam_tilt"], change.quantities.get("exposure"), **self.params)
        n = ser.n_tracks
        cov = np.diag(np.repeat([t.pos_sigma_mrad ** 2 for t in ser.tracks], 2)) if n else np.zeros((0, 0))
        return [Feature("spot_tracks", ser, "mrad", cov, "beam", n >= 1, "%s@%s" % (EYE_ID, VERSION),
                        tuple(f.id for f in frames),
                        dict(ser.quality, n_tracks=float(n), walk_pairs=float(ser.walk_pairs)))]
