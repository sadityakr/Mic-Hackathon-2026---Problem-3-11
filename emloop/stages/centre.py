"""S3 centre: bring the selected particle to the optical axis in closed loop (stage x/y).

Policy: at each magnification of ``ladder`` (default 59 kx then 150 kx) with a deliberate nominal defocus offset
(weak-phase specimens have no contrast in focus), measure the particle offset with the particle-offset eye
(contrast-energy centroid around the expected position), move the stage by K^-1 (-offset) / g (configured
stage->image map K; g = running mean of the realised per-move fraction, prior 0.84 +- 0.12; the readback is never
trusted), repeat until |offset| + 2 sigma <= tol. The realised fraction of each move is traced (it is per-move
noise, not a gain to learn). Fails cleanly (status failed + reason) if the eye finds no valid particle.

Identity (``track``): the survey stores a reference of the selected particle (frame view, position, size) in the
belief notes; every later frame is first put to the identity eye together with the displacement the centring solver
expects (``solvers.centring.predicted_offset``: last offset + the stage move through the configured response, with
its uncertainty). ``confirmed`` -> the offset is refined by the contrast-energy centroid and the frame becomes the new
reference for its (magnification, defocus offset). Not confirmed:

- on a hand-over frame (the first frame of a ``centre_loop``: after the survey move, a magnification change, a
  tilt), where the prediction is loose, the old nearest-candidate locator may RE-SELECT; this is recorded
  (``identity: reselected``, belief note ``identity_reselected``) and the stage is ``degraded``, never ``ok``;
- after one of our own centring moves (tight prediction) nothing else is adopted: the stage fails with the reason
  (``identity lost`` / ``identity ambiguous``) and does not move to whatever else is in the field.

Re-grab ladder (``regrab_ladder``, pipeline params): when the eye finds no valid particle, the same field is grabbed
again with the next rung (exposure factor, defocus-offset factor) before the stage gives up; the rung reached is kept
for the rest of the loop. Every rung is an ordinary request through the camera guard.

``centre_loop`` is reused by S4 (after the beam-tilt null) and S7 (after the big tilt, before focus).
"""
from __future__ import annotations

import os
import time

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageResult
from emloop.eyes.identity import CONFIRMED, STATUS_NAMES
from emloop.eyes.particles import particle_offset
from emloop.solvers import centring

from . import imaging as im
from . import objects

DEFAULTS = dict(ladder=[[59000.0, -20000.0, 300.0, 25.0], [150000.0, -4000.0, 120.0, 8.0]],   # mag, defocus nm, search radius nm, tol nm
                size_px=512, max_iter=4, regrab_ladder=[[2.0, 1.0], [4.0, 2.0]], mag_change_sigma_nm=30.0,
                fixed_gain=True, drop_sigma_in_stop=True, min_move_nm=5.0, confirm_by_masked_scene=True,
                enforce_target_latch=True, cap_refine_pull=True, refine_pull_max_nm=10.0,
                max_candidate_fallback=2,
                # opt-in (EMLOOP_S3_KEEP_RUNG=on): a later magnification rung loses the object although the rung before
                # ended centred within its tolerance -> keep that rung's result (status degraded) instead of failing
                accept_previous_rung=False)
REF_KEY = "target_refs"                # belief note: {(target_id, mag, defocus offset nm): reference}


def _stage_tilt_deg(ctx):
    try:
        a = float(np.degrees(float(ctx.instrument.read("stage_alpha"))))
        b = float(np.degrees(float(ctx.instrument.read("stage_beta"))))
        return a, b
    except Exception:
        return 0.0, 0.0


def remember(ctx, frame, xy_nm, size_nm, mag, dfo_nm):
    """Store ``frame`` as the reference of the tracked particle for this target_id, mag, and defocus offset."""
    notes = ctx.belief.notes
    tid = int(notes.get("target_id", 0))
    refs = notes.setdefault(REF_KEY, {})
    key = (tid, int(round(float(mag))), int(round(float(dfo_nm))))
    refs.pop(key, None)                                           # re-insert: the newest reference is last
    a_deg, b_deg = _stage_tilt_deg(ctx)
    refs[key] = dict(view=frame.view(), xy=[float(xy_nm[0]), float(xy_nm[1])], size_nm=float(size_nm),
                     mag=float(mag), dfo_nm=float(dfo_nm), target_id=tid,
                     alpha_deg=a_deg, beta_deg=b_deg, t_s=time.time(),
                     latched=bool(notes.get("target_latched", False)))


def pick_reference(refs, mag, dfo_nm, target_id=None, alpha_deg=None, beta_deg=None):
    """(reference, comparable): prefer same target_id, same (mag, signed dfo), post-latch and closest in tilt;
    else same signed defocus ratio in [0.5, 2.0] closest in log-mag; else newest for same target_id."""
    all_refs = list(refs.values())
    if target_id is not None:
        same_tid = [r for r in all_refs if r.get("target_id", 0) == int(target_id)]
        if same_tid:
            all_refs = same_tid
        elif any("target_id" in r for r in all_refs):
            return None, False
    if not all_refs:
        return None, False

    def _tilt_key(r):
        latched_pen = 0 if r.get("latched", False) else 1
        if alpha_deg is not None and beta_deg is not None and "alpha_deg" in r:
            td = float(np.hypot(r["alpha_deg"] - alpha_deg, r["beta_deg"] - beta_deg))
        else:
            td = 0.0
        return (latched_pen, td, -float(r.get("t_s", 0.0)))

    im, idf = int(round(float(mag))), int(round(float(dfo_nm)))
    exact = [r for r in all_refs if int(round(float(r["mag"]))) == im and int(round(float(r["dfo_nm"]))) == idf]
    if exact:
        return min(exact, key=_tilt_key), True
    alike = [r for r in all_refs if r["dfo_nm"] * dfo_nm > 0 and 0.5 <= r["dfo_nm"] / dfo_nm <= 2.0]
    if alike:
        return min(alike, key=lambda r: (abs(np.log(r["mag"] / float(mag))),) + _tilt_key(r)), True
    return all_refs[-1], False


def refine(frame, xy_nm, size_nm):
    """Contrast-energy centroid around a chosen object (robust to fringe splitting). Falls back to ``xy_nm``."""
    px = frame.sampling.pixel
    win = max(2.0 * size_nm, 12.0 * px, 15.0)
    off, sig, valid, q = particle_offset(frame.pixels, px, (xy_nm[0], xy_nm[1]), win)
    if not valid or np.hypot(*(off - np.asarray(xy_nm, float))) > win:
        return np.asarray(xy_nm, float), max(size_nm / 4.0, px), q
    return off, sig, q


def track(ctx, frame, pred_nm, pred_sigma_nm, window_nm, mag, dfo_nm, reselect=False,
          confirm_by_masked_scene=True, enforce_target_latch=True,
          cap_refine_pull=True, refine_pull_max_nm=10.0):
    """Offset of THE tracked particle in ``frame``: (offset_nm, sigma_nm, valid, quality). ``quality["identity"]``
    is confirmed / reselected / ambiguous / lost / untracked (no reference yet: plain ``locate``).
    ``pred_nm`` +- ``pred_sigma_nm``: where the solver expects it. ``reselect``: hand-over frame (see module doc)."""
    notes = ctx.belief.notes
    tid = int(notes.get("target_id", 0))
    latched = bool(notes.get("target_latched", False))
    refs = notes.get(REF_KEY)
    if not refs:
        off, sig, valid, q = locate(ctx, frame, pred_nm, window_nm)
        if valid:
            remember(ctx, frame, off, q.get("cand_size") or notes.get("target_size_nm") or 15.0, mag, dfo_nm)
        return off, sig, valid, dict(q, identity="untracked", target_id=tid)
    a_deg, b_deg = _stage_tilt_deg(ctx)
    ref, comparable = pick_reference(refs, mag, dfo_nm, target_id=tid, alpha_deg=a_deg, beta_deg=b_deg)
    if ref is None:
        off, sig, valid, q = locate(ctx, frame, pred_nm, window_nm)
        if valid:
            remember(ctx, frame, off, q.get("cand_size") or notes.get("target_size_nm") or 15.0, mag, dfo_nm)
        return off, sig, valid, dict(q, identity="untracked", target_id=tid)
    oc = objects.selected(ctx)                                    # the eye that sees this class of object
    cands, _ = oc.candidates(ctx, frame, follow=True)
    comparable = comparable and oc.patch_comparable
    same_contrast = bool(
        ref.get("target_id", tid) == tid
        and ref["dfo_nm"] * dfo_nm > 0.0
        and abs(ref["dfo_nm"] - dfo_nm) <= 0.05 * max(abs(ref["dfo_nm"]), 1e-9)
    )
    # Gate 1 / ADR 0014: enable masked-scene confirmation on compact & plate only (patch_comparable=True)
    allow_scene = bool(confirm_by_masked_scene and oc.patch_comparable)
    cross_size = oc.cross_size(ref["size_nm"]) if hasattr(oc, "cross_size") else ref["size_nm"]
    pred = np.asarray(pred_nm, float)
    f = im.identity(ctx, ref["view"], ref["xy"], ref["size_nm"], frame, pred - np.asarray(ref["xy"]), pred_sigma_nm,
                    comparable, cands, same_contrast=same_contrast, cross_size_nm=cross_size,
                    confirm_by_masked_scene=allow_scene)
    status = STATUS_NAMES[int(f.quality["status_code"])]
    by_scene = float(f.quality.get("confirmed_by_scene", 0.0)) >= 0.5
    qi = {"identity": status, "identity_ncc": f.quality.get("ncc"), "identity_gate_nm": f.quality.get("gate_nm"),
          "identity_rivals": f.quality.get("n_rivals"), "identity_registration_ok": f.quality.get("registration_ok"),
          "identity_comparable": bool(comparable), "pred_sigma_nm": float(pred_sigma_nm),
          "confirmed_by_scene": float(by_scene), "target_id": tid, "target_latched": latched}
    if status == CONFIRMED:
        if by_scene:
            # ADR 0014 no-chaining rule: NEVER call remember() on scene-only confirmation!
            off = np.asarray(f.value, float)
            sig = max(float(f.sigma[0]), 3.0)
            notes["identity"] = status
            return off, sig, True, dict(qi, contrast=float(f.quality.get("scene_peak_z", 0.0)))
        raw_size = float(f.quality.get("size_nm", ref["size_nm"]))
        ref_size = float(notes.get("latched_size_nm") or ref["size_nm"]) if (latched and cap_refine_pull) else raw_size
        oc_ref = oc.refine(ctx, frame, f.value, ref_size, cands)
        if oc_ref is not None:
            off, sig, q = oc_ref
        else:
            off, sig, q = refine(frame, f.value, ref_size)
            if cap_refine_pull and latched:
                cap_nm = min(0.35 * max(ref_size, 5.0), float(refine_pull_max_nm))
                f_val = np.asarray(f.value, float)
                step_delta = np.asarray(off, float) - f_val
                cum = np.asarray(notes.get("post_latch_refine_delta_nm") or [0.0, 0.0], float)
                new_cum = cum + step_delta
                if float(np.hypot(*step_delta)) > cap_nm or float(np.hypot(*new_cum)) > cap_nm:
                    ctx.tracer.note("refine pull capped (ADR 0014 Gate 2); keeping identity offset",
                                    step_nm=float(np.hypot(*step_delta)), cum_nm=float(np.hypot(*new_cum)), cap_nm=cap_nm)
                    off = f_val
                    sig = max(float(f.sigma[0]), 2.0)
                    qi["refine_pull_capped"] = 1.0
                else:
                    notes["post_latch_refine_delta_nm"] = [float(new_cum[0]), float(new_cum[1])]
        save_size = ref_size if (latched and cap_refine_pull) else raw_size
        remember(ctx, frame, off, save_size, mag, dfo_nm)
        notes["identity"] = status
        return off, sig, True, dict(q, **qi)
    if reselect and not (latched and enforce_target_latch):
        off, sig, valid, q = locate(ctx, frame, pred, window_nm)
        if valid:
            # ADR 0014 / Gate 1 ref hygiene: if pre-latch reselect jumps at a new mag, invalidate older
            # references from other mags (prevents stale cross-crystal refs like reuse FeOx s201).
            diff_mag = abs(float(ref["mag"]) - float(mag)) > 1.0
            jumped = float(np.hypot(*(np.asarray(off, float) - pred))) > max(15.0, 0.5 * float(ref["size_nm"]))
            if diff_mag and jumped:
                notes["target_id"] = tid + 1
                ctx.tracer.note("pre-latch reselect at new mag invalidated older references",
                                old_target_id=tid, new_target_id=tid + 1, old_mag=ref["mag"], new_mag=mag)
            remember(ctx, frame, off, q.get("cand_size") or ref["size_nm"], mag, dfo_nm)
            notes["identity"] = "reselected"
            notes["identity_reselected"] = int(notes.get("identity_reselected", 0)) + 1
            return off, sig, True, dict(q, **dict(qi, identity="reselected", identity_eye=status,
                                                  target_id=int(notes.get("target_id", tid))))
    if reselect and latched and enforce_target_latch:
        ctx.tracer.note("post-latch reselect forbidden (ADR 0014); refusing crystal swap",
                        target_id=tid, mag=mag, identity_eye=status)
    notes["identity"] = status
    off = np.asarray(f.value, float)
    return off, float(f.sigma[0]) if np.all(np.isfinite(off)) else np.inf, False, dict(qi, contrast=0.0)


def locate(ctx, frame, guess_nm, search_nm):
    """Find the tracked particle: particle-eye candidates (size hint from priors if on) within ``search_nm`` of the
    expected position, nearest first; refine with the contrast-energy centroid around it (robust to fringe
    splitting). Valid if the centroid is valid, or the candidate itself is confident."""
    oc = objects.selected(ctx)
    by_class = oc.locate(ctx, frame, guess_nm, search_nm)
    if by_class is not None:                                      # a class with its own eye (elongated, plate)
        return by_class
    px = frame.sampling.pixel
    cands, _ = oc.blob_candidates(ctx, frame)                     # particle eye (+ facet confirmation, if switched on)
    g = np.asarray(guess_nm, float)
    near = [c for c in cands if c["confidence"] >= 0.3 and np.hypot(c["x_nm"] - g[0], c["y_nm"] - g[1]) <= search_nm]
    if not near:
        off, sig, valid, q = particle_offset(frame.pixels, px, g, min(search_nm, 40.0))
        return off, sig, valid, dict(q, n_candidates=0)
    c = oc.prefer(near, g)
    if c.get("faceted"):                                          # the outline centre, not the energy centroid
        return oc.outline_centre(c, len(near))
    win = max(2.0 * c["size_nm"], 12.0 * px, 15.0)
    off, sig, valid, q = particle_offset(frame.pixels, px, (c["x_nm"], c["y_nm"]), win)
    if not valid or np.hypot(*(off - [c["x_nm"], c["y_nm"]])) > win:
        off, sig = np.array([c["x_nm"], c["y_nm"]]), max(c["size_nm"] / 4.0, px)
        valid = c["confidence"] >= 0.5
    return off, sig, bool(valid), dict(q, n_candidates=len(near), cand_conf=c["confidence"], cand_size=c["size_nm"])


def centre_loop(ctx, cost, mag, defocus_offset_nm, window_nm, tol_nm, max_iter=4, guess_nm=(0.0, 0.0), size_px=512,
                tag="centre", regrab=None, expect_sigma_nm=None):
    """Returns dict(offset_nm, sigma_nm, ok, iters, realised, regrab_rung, identity). Leaves the nominal defocus
    restored. ``regrab``: the stage's re-grab ladder params ({"regrab_ladder": [[exposure x, defocus-offset x], ...]}).
    ``expect_sigma_nm``: 1-sigma of ``guess_nm`` for the first frame (default: a third of the window)."""
    inst, tr = ctx.instrument, ctx.tracer
    size_px = int(objects.centre_setting(ctx, "size_px", size_px))          # the class may need a larger field
    xf = float(objects.centre_setting(ctx, "exposure_factor", 1.0))
    K = im.K_stage_to_image(inst.config)
    g0, gs0 = im.gain_prior(inst.config)
    g, gs = g0, gs0
    cfg_p = regrab or {}
    fixed_gain = bool(cfg_p.get("fixed_gain", True))
    drop_sigma = bool(cfg_p.get("drop_sigma_in_stop", True))
    min_move_nm = float(cfg_p.get("min_move_nm", 5.0))
    confirm_scene = bool(cfg_p.get("confirm_by_masked_scene", True))
    enforce_latch = bool(cfg_p.get("enforce_target_latch", True))
    cap_pull = bool(cfg_p.get("cap_refine_pull", True))
    pull_max_nm = float(cfg_p.get("refine_pull_max_nm", 10.0))
    last_move_dir = np.zeros(2, dtype=float)
    d0 = im.defocus_nm(ctx)
    im.set_mag(ctx, mag, "%s: %g x" % (tag, mag))
    im.set_defocus_nm(ctx, d0 + defocus_offset_nm, "%s: contrast offset" % tag)
    guess = np.asarray(guess_nm, float)
    hist, out = [], dict(ok=False, offset_nm=None, sigma_nm=None, iters=0, realised=[], regrab_rung=0, identity=[])
    prev = None
    pred_sigma = float(expect_sigma_nm) if expect_sigma_nm else window_nm / 3.0
    floor = float((regrab or {}).get("track_sigma_floor_nm", 8.0))
    rungs, ri = im.regrab_rungs(regrab or {}), 0
    try:
        for it in range(max_iter + 1):
            while True:
                f = im.grab(ctx, cost, "%s %g x it %d%s" % (tag, mag, it, " (re-grab rung %d)" % ri if ri else ""),
                            size_px, im.rung_exposure_s(ctx, rungs[ri][0] * xf))
                off, sig, valid, q = track(ctx, f, guess, pred_sigma, window_nm, mag, defocus_offset_nm * rungs[ri][1],
                                           reselect=prev is None, confirm_by_masked_scene=confirm_scene,
                                           enforce_target_latch=enforce_latch,
                                           cap_refine_pull=cap_pull, refine_pull_max_nm=pull_max_nm)
                if valid or ri == len(rungs) - 1:
                    break
                ri += 1
                tr.note("%s: no valid particle, re-grab with the next rung" % tag, rung=ri, exposure_factor=rungs[ri][0],
                        defocus_offset_factor=rungs[ri][1])
                im.set_defocus_nm(ctx, d0 + defocus_offset_nm * rungs[ri][1], "%s: contrast offset (rung %d)" % (tag, ri))
            out["regrab_rung"] = ri
            out["identity"].append(q.get("identity", "untracked"))
            q = {k: v for k, v in dict(q, regrab_rung=ri).items() if v is not None}
            tr.estimate("particle_offset_nm", off.tolist(), sig, valid=valid, mag=mag, iteration=it, **q)
            if (not valid and prev is not None and bool(cfg_p.get("dead_reckon", False))
                    and float(np.hypot(*guess)) + float(pred_sigma) <= float(cfg_p.get("dead_reckon_max_nm", 30.0))):
                # opt-in: the object was measured in this loop and a corrective move followed; the eye then lost it
                # (weak objects: detection is not repeatable frame to frame). Carry on with the solver's prediction
                # of where the move put it instead of failing the stage.
                out["identity"][-1] = "predicted"
                out.update(offset_nm=[float(guess[0]), float(guess[1])], sigma_nm=float(pred_sigma), iters=it,
                           ok=bool(float(np.hypot(*guess)) <= tol_nm), dead_reckoned=True)
                tr.note("%s: object lost after a measured corrective move; using the predicted offset "
                        "(%.1f, %.1f nm, sigma %.1f nm)" % (tag, guess[0], guess[1], pred_sigma))
                break
            out.update(offset_nm=off.tolist(), sigma_nm=sig, iters=it)
            if not valid:
                out["reason"] = ("identity %s: the selected particle is not confirmed where the move should have put it"
                                 % q["identity"]) if q.get("identity") in ("lost", "ambiguous") else \
                    "particle-offset eye invalid (contrast %.2f)" % q.get("contrast", 0)
                break
            if prev is not None:
                g, gs, real = centring.update_gain(prev[0], off, prev[1], K, (g0, gs0), hist, fixed_gain=fixed_gain)
                hist.append(real)
                out["realised"].append(real)
            if centring.converged(off, [sig], tol_nm, include_sigma=not drop_sigma):
                out["ok"] = True
                break
            if it == max_iter:
                break
            m = centring.stage_move_for_offset(off, K, gain=g)
            if min_move_nm > 0.0:
                m, last_move_dir = centring.apply_reversal_deadband(m, last_move_dir, min_move_nm)
                if float(np.hypot(*m)) <= 1e-9:
                    tr.note("%s: reversal deadband suppressed tiny move (offset %.1f, %.1f nm)" % (tag, *off))
                    out["ok"] = bool(np.hypot(*off) <= max(tol_nm, min_move_nm * 1.5))
                    break
            im.move_stage_nm(ctx, m, "%s: centre (offset %.1f, %.1f nm)" % (tag, *off))
            prev = (off, m)
            # where the solver expects it after this move (identity gate); the gain is per-move noise
            guess, pred_sigma = centring.predicted_offset(off, sig, m, K, g, gs0, floor)
    finally:
        im.set_defocus_nm(ctx, d0, "%s: restore defocus" % tag)
    return out


def switch_to_candidate(ctx, nxt: dict, origin: dict, p: dict, label: str) -> float:
    """Leave the current target and drive to another candidate of S2's queue (ADR 0014 E4; also used by the
    supervisor's S6 recovery). Clears every per-target note, moves the stage from where it is to the candidate's
    position in the survey frame, seeds the identity reference, and returns the expected 1-sigma position (nm)."""
    b = ctx.belief
    new_tid = int(b.notes.get("target_id", 0)) + 1
    b.notes["target_id"] = new_tid
    b.notes.pop(REF_KEY, None)
    for k_clr in ("s6_confirmed_pose", "s6_verify_offset_mrad", "s6_verify_trusted",
                  "aligned_target_id", "latched_size_nm", "post_latch_refine_delta_nm"):
        b.notes.pop(k_clr, None)
    b.notes["target_latched"] = False
    b.mean.pop("crystal_R", None); b.cov.pop("crystal_R", None)
    K = im.K_stage_to_image(ctx.instrument.config)
    g, gs = im.gain_prior(ctx.instrument.config)
    off_n = np.array([nxt["x_nm"], nxt["y_nm"]], float)
    m_from_orig = centring.stage_move_for_offset(off_n, K, gain=g)
    target_stage = np.asarray(origin["stage_xy_nm"], float) + m_from_orig
    cur_stage = np.array([float(ctx.instrument.read("stage_x")) * 1e9,
                          float(ctx.instrument.read("stage_y")) * 1e9], float)
    im.move_stage_nm(ctx, target_stage - cur_stage, label)
    b.notes[objects.NOTE] = {"class": origin["object_class"],
                             "settings": origin["object_settings"],
                             "shape": nxt["shape"]}
    refs = b.notes.setdefault(REF_KEY, {})
    a_deg, b_deg = _stage_tilt_deg(ctx)
    refs[(new_tid, int(round(origin["mag"])), int(round(origin["dfo_nm"])))] = dict(
        view=origin["frame_view"], xy=[float(off_n[0]), float(off_n[1])],
        size_nm=float(nxt["size_nm"]), mag=float(origin["mag"]), dfo_nm=float(origin["dfo_nm"]),
        target_id=new_tid, alpha_deg=a_deg, beta_deg=b_deg, t_s=time.time(), latched=False,
    )
    b.notes["target_size_nm"] = float(nxt["size_nm"])
    b.notes["selected_residual_nm"] = (0.0, 0.0)
    _, exp_sig = centring.predicted_offset(off_n, np.sqrt(nxt.get("pos_var_nm2", 0.0)),
                                           m_from_orig, K, g, gs,
                                           float(p.get("track_sigma_floor_nm", 8.0)))
    sel = dict(b.notes.get("selected") or {})
    sel["pred_sigma_nm"] = float(exp_sig)
    b.notes["selected"] = sel
    return float(exp_sig)


class CentreStage:
    name = "S3_centre"
    requires = frozenset()
    provides = frozenset({"particle_centred"})

    def run(self, ctx) -> StageResult:
        p = dict(DEFAULTS, **(ctx.params or {}))
        cost, t0, b, tr = Cost(), time.time(), ctx.belief, ctx.tracer
        guess = np.asarray(b.notes.get("selected_residual_nm", (0.0, 0.0)), float)
        crit, last, ident = {}, None, []
        # 1-sigma of the particle position after the survey's move to it (centring solver, belief note from S2)
        exp_sig = (b.notes.get("selected") or {}).get("pred_sigma_nm")
        fallbacks_used = 0
        max_fb = int(p.get("max_candidate_fallback", 2))
        env_keep = os.environ.get("EMLOOP_S3_KEEP_RUNG", "").strip().lower()
        keep_rung = env_keep == "on" if env_keep in ("on", "off") else bool(p.get("accept_previous_rung", False))
        kept = None
        try:
            while True:
                failed_rung = None
                crit, last, ident = {}, None, []
                good = None                                       # the last rung that ended centred within tolerance
                for mag, dfo, win, tol in objects.centre_setting(ctx, "ladder", p["ladder"]):
                    last = centre_loop(ctx, cost, mag, dfo, win, tol, p["max_iter"], guess, p["size_px"], "S3", regrab=p,
                                       expect_sigma_nm=exp_sig)
                    ident += last["identity"]
                    crit["%gx" % mag] = (float(np.hypot(*last["offset_nm"])) if last["offset_nm"] and np.all(
                        np.isfinite(last["offset_nm"])) else -1.0, tol, last["ok"])
                    if not last["offset_nm"] or "reason" in last:
                        if keep_rung and good is not None:
                            kept = dict(lost_at_mag=float(mag), kept_mag=float(good[0]), reason=last.get("reason"))
                            tr.note("S3: object lost at %g x after it was centred at %g x; keeping that result "
                                    "(sigma %.1f nm)" % (mag, good[0], exp_sig), **kept)
                            last = dict(good[1], sigma_nm=float(exp_sig))
                            break
                        failed_rung = (mag, last.get("reason"))
                        break
                    good = (mag, last) if last["ok"] else None
                    guess = np.zeros(2)
                    # hand-over to the next magnification: residual + the walk of the image at a magnification change
                    # (recorded runs: 40-60 nm between 59 and 150 kx)
                    exp_sig = float(np.sqrt(tol ** 2 + (last["sigma_nm"] or 0.0) ** 2 + float(p["mag_change_sigma_nm"]) ** 2))
                if failed_rung is None:
                    break
                # ADR 0014 E4: pre-latch bounded S2->S3 next-candidate fallback (cap max_candidate_fallback)
                q_cands = b.notes.get("s2_candidate_queue") or []
                origin = b.notes.get("s2_survey_origin")
                if (not b.notes.get("target_latched", False)
                        and fallbacks_used < max_fb
                        and q_cands
                        and isinstance(origin, dict)):
                    nxt = q_cands.pop(0)
                    fallbacks_used += 1
                    exp_sig = switch_to_candidate(ctx, nxt, origin, p, "S3 fallback to queued candidate #%d" % fallbacks_used)
                    new_tid = int(b.notes.get("target_id", 0))
                    off_n = np.array([nxt["x_nm"], nxt["y_nm"]], float)
                    guess = np.zeros(2)
                    tr.note("S3 pre-latch fallback to next S2 candidate (ADR 0014)",
                            fallback_idx=fallbacks_used, target_id=new_tid, prev_reason=failed_rung[1],
                            x_nm=float(off_n[0]), y_nm=float(off_n[1]), size_nm=float(nxt["size_nm"]))
                    continue
                b.notes["particle_centred"] = False
                cost.wall_s = time.time() - t0
                return StageResult("failed", b, cost, crit, note="S3 at %g x: %s" % failed_rung)
        except CameraRefused as ex:
            cost.wall_s = time.time() - t0
            return StageResult("failed", b, cost, crit, note="camera refused: %s" % ex.verdict.rule)
        off = np.asarray(last["offset_nm"], float)
        b.set("particle_offset_nm", off, [last["sigma_nm"] ** 2] * 2, cause="S3")
        b.notes["particle_centred"] = bool(last["ok"])
        # honest status: `ok` only if every frame showed the selected particle (confirmed); a re-selection at a
        # hand-over frame is a different statement ("a particle is centred") and makes the stage degraded
        n_conf, n_resel = ident.count("confirmed"), ident.count("reselected")
        tracked = [i for i in ident if i != "untracked"]
        if tracked:
            crit["identity_confirmed"] = (n_conf, len(tracked), n_conf == len(tracked))
        cost.wall_s = time.time() - t0
        if kept:
            crit["kept_previous_rung"] = (kept["kept_mag"], kept["lost_at_mag"], False)
            return StageResult("degraded", b, cost, crit,
                               note="offset %.1f, %.1f nm from %g x; object lost at %g x (%s)" % (
                                   off[0], off[1], kept["kept_mag"], kept["lost_at_mag"], kept["reason"]))
        return StageResult("ok" if last["ok"] and n_conf == len(tracked) else "degraded", b, cost, crit,
                           note="offset %.1f, %.1f nm; identity: %d confirmed, %d re-selected of %d frames" % (
                               off[0], off[1], n_conf, n_resel, len(ident)))


STAGE_CLASS = CentreStage
