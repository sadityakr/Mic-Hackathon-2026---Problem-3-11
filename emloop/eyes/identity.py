"""Identity eye: is the object at the expected place still the particle that was selected?

Contract (ADR 0009): pixels + nm/px in, a physical feature out. Input: a reference frame with the position and size
of the tracked particle in it, a new frame, and (optionally) the expected displacement of the image content between
the two with its uncertainty. That expectation is a physical quantity in the detector frame; a solver derives it
from what was done to the instrument (a stage move through the configured response, a predicted walk). The eye never
learns what was done. Output: the particle offset in the new frame (nm from the frame centre) with uncertainty, and
a status:

- ``confirmed``  one object agrees in position (inside the gate) and in morphology; no rival;
- ``ambiguous``  an object is there, but a second one of similar morphology is inside the gate too, or there is no
                 position prediction at all; the offset of the best match is reported, ``valid`` is False;
- ``lost``       nothing matching inside the gate. A look-alike elsewhere is reported in the quality as information
                 only (``elsewhere_x_nm`` / ``elsewhere_y_nm``): it is never returned as the offset.

The failure this guards against: a locator that takes "the nearest confident blob" silently adopts a neighbour or a
piece of a support strand once the selected particle has left its search window.

Three cues, as independent as one frame pair allows:

1. Scene registration (same sampling only): the displacement of the whole frame, measured twice, with and without
   the target masked out of the correlation. If the scene has structure besides the target the two must agree
   within ``agree_nm`` (default 5 nm), otherwise a vanished target could be "explained" by registering a neighbour
   onto its old place. If the target is the only structure, the registration is used only together with an
   expected displacement, and one that contradicts the expectation by more than 3 sigma is dropped.
2. Morphology: normalised cross-correlation of a small reference patch (about 3 particle sizes, which leaves the
   long context of a strand out) around each compact candidate, times a size-similarity factor. The patch is
   resampled when the two frames differ in pixel size. Switched off by ``compare_morphology=False`` when the caller
   knows the appearance is not comparable (another defocus); then only size similarity counts.
3. Position: a gate of ``gate_sigma`` x the prediction sigma (at least ``gate_min_nm``) around the predicted place.

Candidates are the compact objects of the particle eye (corner detections merged) plus, when morphology is
comparable, the best template-match peaks, so that a faint target the blob detector misses stays assessable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from emloop.core.types import Feature

from .image_shift import central_mask, measure_shift
from .particles import COLUMNS, detect_particles

EYE_ID = "identity"
EYE_VERSION = "0.1"

LOST, AMBIGUOUS, CONFIRMED = "lost", "ambiguous", "confirmed"
STATUS_CODES = {LOST: 0.0, AMBIGUOUS: 1.0, CONFIRMED: 2.0}
STATUS_NAMES = {int(v): k for k, v in STATUS_CODES.items()}


@dataclass
class Identity:
    status: str
    offset_nm: np.ndarray | None                 # (2,) from the frame centre; None when lost
    sigma_nm: float | None
    size_nm: float | None = None                 # size of the matched candidate
    quality: dict = field(default_factory=dict)  # numbers only (they go to the trace)
    reason: str = ""


def _bandpass(a, px):
    a = np.asarray(a, np.float64)
    return ndi.gaussian_filter(a, 1.0) - ndi.gaussian_filter(a, max(40.0 / px, 4.0))


def _ncc_valid(img, patch):
    """Normalised cross-correlation of ``patch`` at every position where it fits in ``img`` ('valid' output)."""
    p = patch - patch.mean()
    pn = math.sqrt(float((p * p).sum())) + 1e-12
    ones = np.ones_like(p)
    num = fftconvolve(img, p[::-1, ::-1], mode="valid")
    s1 = fftconvolve(img, ones, mode="valid")
    s2 = fftconvolve(img * img, ones, mode="valid")
    var = np.clip(s2 - s1 * s1 / p.size, 0.0, None)
    floor = 1e-6 * float(var.max()) if var.size else 0.0      # flat (signal-free) windows: no correlation defined
    return np.where(var > floor, num / (np.sqrt(var) * pn + 1e-12), 0.0)


def _crop(a, cx, cy, half):
    """(2 half + 1)^2 crop centred on pixel (cx, cy), reflected at the borders."""
    x0, y0 = int(round(cx)), int(round(cy))
    pad = half + 2
    ap = np.pad(a, pad, mode="reflect") if min(a.shape) > pad else np.pad(a, pad, mode="edge")
    x0 = min(max(x0, -1), a.shape[1])
    y0 = min(max(y0, -1), a.shape[0])
    return ap[y0 + pad - half:y0 + pad + half + 1, x0 + pad - half:x0 + pad + half + 1]


def _ncc_at(patch, img_bp, x, y, search_px):
    """Best NCC of ``patch`` centred within +-search_px of pixel (x, y). Returns (ncc, x, y)."""
    h = patch.shape[0] // 2
    r = int(math.ceil(search_px))
    roi = _crop(img_bp, x, y, h + r)
    resp = _ncc_valid(roi, patch)
    iy, ix = np.unravel_index(int(np.argmax(resp)), resp.shape)
    return float(resp[iy, ix]), int(round(x)) - r + ix, int(round(y)) - r + iy


def _local_patch_snr(img, cx, cy, size_nm, px):
    """Non-empty local bandpass contrast SNR at pixel ``(cx, cy)`` (ADR 0014 Guard 5).

    Returns ``(var_ratio, peak_z)`` comparing a capped disc ``r_in = clip(round(0.75 * size_nm / px), 5, 20)``
    in the bandpass-filtered frame against the frame's shot-noise floor.
    """
    H, W = img.shape
    r_in = int(np.clip(round(0.75 * float(size_nm) / max(float(px), 1e-9)), 5, 20))
    d = np.concatenate([np.diff(img, axis=0).ravel(), np.diff(img, axis=1).ravel()])
    med = float(np.median(d))
    noise_sig = 1.4826 * float(np.median(np.abs(d - med))) / math.sqrt(2.0) + 1e-12
    bp = ndi.gaussian_filter(img, 1.0) - ndi.gaussian_filter(img, max(20.0 / max(float(px), 1e-9), 6.0))
    bp_noise = noise_sig / math.sqrt(4.0 * math.pi)
    y0, y1 = max(int(round(cy)) - r_in, 0), min(int(round(cy)) + r_in + 1, H)
    x0, x1 = max(int(round(cx)) - r_in, 0), min(int(round(cx)) + r_in + 1, W)
    if y1 <= y0 + 2 or x1 <= x0 + 2:
        return 0.0, 0.0
    patch = bp[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r_in ** 2
    vals = patch[disc] if disc.any() else patch.ravel()
    var_ratio = float(np.var(vals)) / max(bp_noise ** 2, 1e-12)
    peak_z = float(np.percentile(np.abs(vals), 95)) / max(bp_noise, 1e-12)
    return var_ratio, peak_z


def assess_identity(ref_pixels, ref_pixel_nm, ref_xy_nm, size_nm, pixels, pixel_nm, expected_shift_nm=None,
                    expected_sigma_nm=None, compare_morphology=True, size_range_nm=None, min_ncc=0.3, min_ncc_template=0.5,
                    min_size_similarity=0.3, size_log_sigma=0.6, min_confidence=0.3, agree_nm=5.0, gate_sigma=3.0, gate_min_nm=12.0, rival_fraction=0.8,
                    candidates=None, same_contrast=True, cross_size_nm=None, confirm_by_masked_scene=False,
                    scene_psr_min=7.0, scene_ratio_min=1.25, scene_tight_ratio_min=1.5, scene_disagree_max_nm=2.0,
                    scene_var_ratio_min=2.2, scene_peak_z_min=3.0) -> Identity:
    """See the module docstring. ``ref_xy_nm``: the target in the reference frame (nm from its centre).
    ``expected_shift_nm`` / ``expected_sigma_nm``: content displacement reference -> new frame (detector nm), so the
    target is predicted at ``ref_xy_nm + expected_shift_nm``. ``candidates``: rows of the particle eye's table for the
    new frame, from the same eye settings that gave ``size_nm`` (sizes depend on the size hint); if absent the eye
    detects them itself with ``size_range_nm``."""
    cur = np.asarray(pixels, np.float64)
    ref = np.asarray(ref_pixels, np.float64)
    px, rpx = float(pixel_nm), float(ref_pixel_nm)
    H, W = cur.shape
    c0 = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    rc0 = np.array([(ref.shape[1] - 1) / 2.0, (ref.shape[0] - 1) / 2.0])
    rxy = np.asarray(ref_xy_nm, float)
    size_nm = float(size_nm)
    csz = float(cross_size_nm) if cross_size_nm is not None else size_nm
    same = abs(rpx / px - 1.0) < 1e-3 and ref.shape == cur.shape
    same_c = bool(same and same_contrast)
    q: dict = {"same_sampling": float(same), "same_contrast": float(same_c),
               "compare_morphology": float(bool(compare_morphology))}

    # ---- 1. where must the target be now -----------------------------------------------------------------
    exp = None if expected_shift_nm is None else np.asarray(expected_shift_nm, float)
    exp_sig = float(expected_sigma_nm) if expected_sigma_nm is not None else (30.0 if exp is not None else np.inf)
    if exp is not None:
        q.update(exp_dx_nm=float(exp[0]), exp_dy_nm=float(exp[1]),
                 exp_sigma_nm=float(exp_sig) if np.isfinite(exp_sig) else -1.0)
    reg_ok = False
    full = msk = None
    dis = np.inf
    # ADR 0014: decouple same-sampling scene registration from compare_morphology (gated on same_contrast instead)
    if same_c:
        full = measure_shift(ref, cur, px)
        rpix = rc0 + rxy / rpx
        mask = central_mask(ref.shape, max(2.0 * csz / px, 12.0), centre=(rpix[1], rpix[0]))
        msk = measure_shift(ref, cur, px, weights=mask)
        dis = float(np.hypot(*(full.shift_nm - msk.shift_nm)))
        q.update(reg_dx_nm=float(full.shift_nm[0]), reg_dy_nm=float(full.shift_nm[1]), reg_psr=float(full.quality["psr"]),
                 reg_masked_psr=float(msk.quality["psr"]), reg_masked_ratio=float(msk.quality["peak_ratio"]),
                 reg_masked_disagree_nm=dis, reg_target_only=float(not msk.valid))
        # trusted only when it does not depend on the target itself; a target-only scene needs the expectation
        reg_ok = bool(full.valid and (dis < agree_nm if msk.valid else exp is not None))
        if reg_ok and exp is not None and np.hypot(*(full.shift_nm - exp)) > 3.0 * exp_sig + 10.0:
            reg_ok = False                                      # contradicts what the solver says was done
            q["reg_contradicts_expectation"] = 1.0
        if reg_ok:
            pred = rxy + full.shift_nm
            sig_reg = max(3.0, float(np.sqrt(np.max(np.diag(full.cov_nm2)))))
            # When morphology/patch refinement is off (e.g. elongated rods), the candidate midpoint has
            # geometric/end-jitter scatter scaling with object length (~3%); include it in quadrature so
            # rigid-scene registration does not shrink the candidate gate below the detector's own jitter.
            sig_pred = sig_reg if compare_morphology else float(math.hypot(sig_reg, 0.03 * size_nm))
    if not reg_ok:
        if exp is not None:
            pred, sig_pred = rxy + exp, exp_sig
        else:
            pred, sig_pred = rxy.copy(), np.inf
    q.update(registration_ok=float(reg_ok), pred_x_nm=float(pred[0]), pred_y_nm=float(pred[1]),
             pred_sigma_nm=float(sig_pred) if np.isfinite(sig_pred) else -1.0)

    # ---- 2. candidates -----------------------------------------------------------------------------------
    if candidates is None:
        candidates = detect_particles(cur, px, size_range_nm).table
    cands = [dict(x=float(r[0]) / px + c0[0], y=float(r[1]) / px + c0[1], size_nm=float(r[COLUMNS.index("size_nm")]),
                  conf=float(r[COLUMNS.index("confidence")]), template=False)
             for r in np.asarray(candidates, float).reshape(-1, len(COLUMNS))]
    if not compare_morphology:                                  # no patch to tell a halo fragment from an object
        cands = [c for c in cands if c["conf"] >= min_confidence]
    patch = resp_full = None
    if compare_morphology:
        half_nm = 1.5 * max(size_nm, 10.0)
        cur_bp = _bandpass(cur, px)
        rpix = rc0 + rxy / rpx
        if same:
            half = max(int(round(half_nm / px)), 7)
            patch = _crop(_bandpass(ref, rpx), rpix[0], rpix[1], half)
        else:                                                  # other sampling: resample the reference crop
            hr = max(int(math.ceil(half_nm / rpx)) + 3, 7)
            big = ndi.zoom(_crop(ref, rpix[0], rpix[1], hr), rpx / px, order=1)
            half = max(min(int(round(half_nm / px)), (min(big.shape) - 1) // 2), 3)
            cb = (np.array(big.shape) - 1) / 2.0
            patch = _crop(_bandpass(big, px), cb[1], cb[0], half)
        half = patch.shape[0] // 2
        if H > 2 * half + 1 and W > 2 * half + 1:              # template peaks: a faint target stays assessable
            resp = _ncc_valid(np.pad(cur_bp, half, mode="reflect"), patch)
            resp_full = resp.copy()
            for _ in range(3):
                iy, ix = np.unravel_index(int(np.argmax(resp)), resp.shape)
                if resp[iy, ix] < min_ncc_template:              # no compact detection behind it: a higher bar
                    break
                if all(math.hypot(ix - c["x"], iy - c["y"]) > half for c in cands):
                    cands.append(dict(x=float(ix), y=float(iy), size_nm=size_nm, conf=0.0, template=True))
                resp[max(iy - 2 * half, 0):iy + 2 * half + 1, max(ix - 2 * half, 0):ix + 2 * half + 1] = -1.0
    scored = []
    for c in cands:
        # the particle eye's size scatters by up to ~1.8x frame to frame on the same object (recorded frames)
        size_sim = math.exp(-0.5 * (math.log(max(c["size_nm"], 1.0) / max(size_nm, 1.0)) / size_log_sigma) ** 2)
        if compare_morphology:
            ncc, nx, ny = _ncc_at(patch, cur_bp, c["x"], c["y"], max(3.0, 0.4 * size_nm / px))
            morph = max(ncc, 0.0) * (0.5 + 0.5 * size_sim)
        else:
            ncc, nx, ny, morph = float("nan"), c["x"], c["y"], size_sim
        xy = (np.array([nx, ny]) - c0) * px
        d = float(np.hypot(*(xy - pred)))
        pos = math.exp(-0.5 * (d / max(sig_pred, 1e-6)) ** 2) if np.isfinite(sig_pred) else 1.0
        if c["template"] and ncc < min_ncc_template:
            continue
        scored.append(dict(xy=xy, ncc=ncc, size_nm=c["size_nm"], size_sim=size_sim, morph=morph, d=d,
                           score=morph * pos, template=c["template"]))
    # the direct question: is the reference patch present at the predicted place? The blob detector's centre of a
    # large merged object can sit further from the correlation peak than the per-candidate search reaches (live:
    # a 60 nm object on a strand was 'lost' 3 nm from the centre while registration pinned its place).
    if resp_full is not None and np.isfinite(sig_pred):
        g_px = max(gate_sigma * sig_pred, gate_min_nm) / px
        pp = pred / px + c0
        x0, x1 = int(max(pp[0] - g_px, 0)), int(min(pp[0] + g_px + 1, W))
        y0, y1 = int(max(pp[1] - g_px, 0)), int(min(pp[1] + g_px + 1, H))
        if x1 > x0 and y1 > y0:
            sub = resp_full[y0:y1, x0:x1]
            iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
            xy = (np.array([x0 + ix, y0 + iy], float) - c0) * px
            d = float(np.hypot(*(xy - pred)))
            if sub[iy, ix] >= min_ncc_template and d <= g_px * px and \
                    all(np.hypot(*(t["xy"] - xy)) > 3.0 * px for t in scored):
                scored.append(dict(xy=xy, ncc=float(sub[iy, ix]), size_nm=size_nm, size_sim=1.0, morph=float(sub[iy, ix]),
                                   d=d, score=float(sub[iy, ix]) * math.exp(-0.5 * (d / max(sig_pred, 1e-6)) ** 2),
                                   template=True))
    scored.sort(key=lambda t: -t["score"])
    # Deduplicate fragments of the same object (core + halo fragments for compact; dark core + bright Fresnel
    # flank for elongated rods when compare_morphology=False) so they do not register as self-rivals.
    # For elongated rods (compare_morphology=False), merge parallel flank pairs to their midpoint (Gate 2 (d)).
    dedup_nm = max(0.5 * size_nm, 3.0 * px) if compare_morphology else max(0.5 * csz, 0.06 * size_nm, 3.0 * px)
    uniq = []
    if compare_morphology:
        for t in scored:
            if all(np.hypot(*(t["xy"] - u["xy"])) > dedup_nm for u in uniq):
                uniq.append(t)
    else:
        clusters = []
        for t in scored:
            placed = False
            for cl in clusters:
                if float(np.hypot(*(t["xy"] - cl[0]["xy"]))) <= dedup_nm:
                    cl.append(t)
                    placed = True
                    break
            if not placed:
                clusters.append([t])
        for cl in clusters:
            rep = dict(cl[0])
            if len(cl) > 1:
                mid = np.mean([c["xy"] for c in cl], axis=0)
                rep["xy"] = mid
                rep["d"] = float(np.hypot(*(mid - pred)))
                pos = math.exp(-0.5 * (rep["d"] / max(sig_pred, 1e-6)) ** 2) if np.isfinite(sig_pred) else 1.0
                rep["score"] = rep["morph"] * pos
            uniq.append(rep)
        uniq.sort(key=lambda t: -t["score"])
    scored = uniq
    morph_min = min_ncc if compare_morphology else min_size_similarity
    gate = max(gate_sigma * sig_pred, gate_min_nm) if np.isfinite(sig_pred) else np.inf
    q.update(n_candidates=float(len(scored)), gate_nm=float(gate) if np.isfinite(gate) else -1.0)

    def _try_masked_scene_confirm() -> Identity | None:
        """ADR 0014: masked-scene confirmation under all 6 guards (caller must NOT overwrite appearance ref)."""
        if not (confirm_by_masked_scene and same_c and full is not None and msk is not None):
            return None
        # Guard 2: masked PSR >= 7.0 & masked peak_ratio >= 1.25
        m_psr = float(msk.quality["psr"])
        m_rat = float(msk.quality["peak_ratio"])
        if not (msk.valid and m_psr >= float(scene_psr_min) and m_rat >= float(scene_ratio_min)):
            return None
        # Guard 3: |full.shift - msk.shift| <= 2.0 nm
        if dis > float(scene_disagree_max_nm):
            return None
        # Guard 4: |exp_shift - msk.shift| <= 3*exp_sig + 10 nm
        if exp is not None and float(np.hypot(*(msk.shift_nm - exp))) > 3.0 * exp_sig + 10.0:
            return None
        # Guard 5: pinned pixel inside frame margin & local contrast above shot-noise floor
        pin_nm = rxy + msk.shift_nm
        pin_px = c0 + pin_nm / px
        margin_px = max(8.0, min(0.5 * csz / px, 24.0))
        if not (margin_px <= pin_px[0] <= W - 1 - margin_px and margin_px <= pin_px[1] <= H - 1 - margin_px):
            return None
        var_ratio, peak_z = _local_patch_snr(cur, pin_px[0], pin_px[1], csz, px)
        q.update(scene_var_ratio=float(var_ratio), scene_peak_z=float(peak_z))
        if var_ratio < float(scene_var_ratio_min) or peak_z < float(scene_peak_z_min):
            return None
        # Guard 6: against confident neighbours (conf >= min_confidence), 3*sig_reg < 0.5*nn
        # AND when 3*exp_sig >= 0.5*nn require tighter masked peak_ratio >= 1.5
        sig_reg = max(3.0, float(np.sqrt(np.max(np.diag(msk.cov_nm2)))))
        conf_cands = [c for c in cands if (not c["template"]) and c["conf"] >= min_confidence]
        nn_nm = np.inf
        for c in conf_cands:
            cxy = (np.array([c["x"], c["y"]], float) - c0) * px
            dn = float(np.hypot(*(cxy - pin_nm)))
            if dn > max(0.6 * csz, 6.0 * px):
                nn_nm = min(nn_nm, dn)
        if np.isfinite(nn_nm):
            q["scene_nn_nm"] = float(nn_nm)
            if 3.0 * sig_reg >= 0.5 * nn_nm:
                return None
            if np.isfinite(exp_sig) and 3.0 * exp_sig >= 0.5 * nn_nm and m_rat < float(scene_tight_ratio_min):
                return None
        q["confirmed_by_scene"] = 1.0
        return Identity(CONFIRMED, np.asarray(pin_nm, float), sig_reg, size_nm, q,
                        "confirmed by masked scene registration (6 guards)")

    # ---- 3. decision -------------------------------------------------------------------------------------
    inside = [t for t in scored if t["morph"] >= morph_min and t["d"] <= gate]
    if not inside:
        elsewhere = max((t for t in scored if t["morph"] >= morph_min), key=lambda t: t["morph"], default=None)
        if elsewhere is not None:                               # information only: never adopted
            q.update(elsewhere_x_nm=float(elsewhere["xy"][0]), elsewhere_y_nm=float(elsewhere["xy"][1]),
                     elsewhere_d_nm=float(elsewhere["d"]), elsewhere_morph=float(elsewhere["morph"]))
        rescued = _try_masked_scene_confirm()
        if rescued is not None:
            return rescued
        return Identity(LOST, None, None, None, q, "no compact candidate of matching morphology inside the gate")
    best = inside[0]
    # a rival is judged on the patch correlation alone: the size factor is too noisy to tell two objects apart
    key = "ncc" if compare_morphology else "morph"
    rivals = [t for t in inside[1:] if t[key] >= rival_fraction * best[key]]
    q.update(morph=float(best["morph"]), size_similarity=float(best["size_sim"]), d_pred_nm=float(best["d"]),
             n_rivals=float(len(rivals)), template_only=float(best["template"]),
             runner_up_score=float(inside[1]["score"]) if len(inside) > 1 else 0.0)
    if compare_morphology:
        q["ncc"] = float(best["ncc"])
    if not np.isfinite(sig_pred):
        status, reason = AMBIGUOUS, "no position prediction (no registration, no expected displacement)"
    elif any(abs(best["d"] - t["d"]) < 2.0 * sig_pred for t in rivals):
        status, reason = AMBIGUOUS, "a rival of similar morphology lies inside the position uncertainty"
    else:
        status, reason = CONFIRMED, "position and morphology agree"
    if status != CONFIRMED:
        rescued = _try_masked_scene_confirm()
        if rescued is not None:
            return rescued
    cent = max(0.5 * px, 0.15 * best["size_nm"] / max(best["ncc"] if compare_morphology else 0.5, 0.2))
    sig = float(math.hypot(cent, 0.1 * min(sig_pred, 50.0))) if np.isfinite(sig_pred) else float(cent)
    return Identity(status, np.asarray(best["xy"], float), sig, float(best["size_nm"]), q, reason)


class IdentityEye:
    """Eye protocol wrapper. ``observe([reference, current], change, hints)`` -> [Feature("particle_offset")].

    ``hints``: ``particle_offset`` (the target in the reference frame, nm from its centre; required), ``size_nm``,
    optional ``compare_morphology`` (default True), ``size_range_nm`` and ``particle_list`` (the particle eye's
    feature for the current frame, so that candidate sizes come from the same eye settings). ``change``: optional
    ``PhysicalChange({"image_shift": expected content displacement, nm}, covariance={"image_shift": variance})``.
    The feature is ``valid`` only when confirmed; ``quality["status_code"]`` is 2 confirmed / 1 ambiguous / 0 lost
    (``STATUS_NAMES``). When lost the value is NaN."""
    id = EYE_ID
    version = EYE_VERSION
    accepts = frozenset({"image"})
    produces = frozenset({"particle_offset"})
    requires = frozenset()

    def __init__(self, **params):
        self.params = params

    def observe(self, frames, change=None, hints=None):
        hints = hints or {}
        ref, cur = frames[0], frames[1]
        po = hints["particle_offset"]
        rxy = np.asarray(po.value if hasattr(po, "value") else po, float)[:2]
        exp = sig = None
        if change is not None and "image_shift" in change.quantities:
            exp = np.asarray(change.quantities["image_shift"], float)[:2]
            cv = change.covariance.get("image_shift")
            if cv is not None:
                cv = np.asarray(cv, float)
                sig = float(np.sqrt(np.max(np.diag(cv) if cv.ndim == 2 else cv)))
        pl = hints.get("particle_list")
        cands = None if pl is None else np.atleast_2d(np.asarray(pl.value if hasattr(pl, "value") else pl, float))
        if cands is not None and cands.size == 0:
            cands = np.zeros((0, len(COLUMNS)))
        kw = dict(self.params)
        for k in ("same_contrast", "cross_size_nm", "confirm_by_masked_scene"):
            if k in hints and hints[k] is not None:
                kw[k] = hints[k]
        r = assess_identity(ref.pixels, ref.sampling.pixel, rxy, float(hints.get("size_nm", 15.0)), cur.pixels,
                            cur.sampling.pixel, exp, sig, bool(hints.get("compare_morphology", True)),
                            hints.get("size_range_nm"), candidates=cands, **kw)
        qual = {k: float(v) for k, v in r.quality.items()}
        qual["status_code"] = STATUS_CODES[r.status]
        if r.size_nm is not None:
            qual["size_nm"] = float(r.size_nm)
        val = np.array([np.nan, np.nan]) if r.offset_nm is None else r.offset_nm
        s2 = (r.sigma_nm or 0.0) ** 2
        return [Feature("particle_offset", val, "nm", np.diag([s2, s2]), "detector", r.status == CONFIRMED,
                        "%s@%s" % (EYE_ID, EYE_VERSION), (ref.id, cur.id), qual)]
