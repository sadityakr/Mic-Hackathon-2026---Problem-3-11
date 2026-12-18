"""S4 beam-tilt null (ADR 0009 S4: null, do not subtract).

At ``mag`` (150 kx), two nominal defocus values d_a, d_b (both underfocus, contrast), acquired as a time-interpolated
3-frame drift-cancelling bracket (d_a, d_b, d_a) with uniform one-sided ``from_above_nm`` defocus approach on every
step:
    delta_s_clean = s(d_a1 -> d_b) - alpha * s(d_a1 -> d_a2)
where alpha = (t_b - t_a1) / (t_a2 - t_a1) cancels linear specimen drift exactly.
The clean shift is (d_b - d_a) * M * tau_eff (tau_eff = deflector setting - hidden tilt). M is MEASURED on the spot
from a tilt triple at d_b (A = D_b M; D_b also re-checks the height); the configured M only fixes the sign and is a
sanity check. Null: deflector -= tau_eff, approached from one side (the ~0.25 mrad dead band). Verify with a new
(d_a, d_b, d_a) bracket; iterate. When the image-shift eye reports valid=False (PSR failure) on a tilt response or
defocus pair, re-grab once at 2x nominal exposure (capped at the detector max) before failing. The reported
uncertainty has a floor (``sigma_floor_mrad``): on one run the eye reported 0.02 mrad where truth said 0.165 (open
discrepancy, reports/ws_image_live_experiments.md). Then re-centre the particle (the view at the measuring defocus
moved by D * delta tau) and record the predicted illumination shift (beam_tilt -> beam_disc_centre response) for the
diffraction stage.
"""
from __future__ import annotations

import time

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageResult
from emloop.solvers import beam_tilt as bts

from . import imaging as im
from . import objects
from .centre import centre_loop

DEFAULTS = dict(mag=150000.0, size_px=512, da_nm=-1000.0, db_nm=-4000.0, t_mrad=2.0, iters=2, tol_mrad=0.1,
                approach_mrad=0.5, approach_defocus_nm=1000.0, sigma_floor_mrad=0.15,
                recentre=[150000.0, -4000.0, 120.0, 8.0],
                s4_map_closure=True, s4_defocus_closure=True,
                closure_psr_min=7.0, closure_repeat_max_nm=1.0, closure_verify_reduction=0.30)


def _frame_time(frame) -> float:
    t = getattr(frame, "t_acquire", None)
    if t is None:
        return 0.0
    if isinstance(t, (tuple, list)) and len(t) >= 2:
        return 0.5 * (float(t[0]) + float(t[1]))
    return float(t)


def _bracket_alpha(fa1, fb, fa2) -> float:
    ta1, tb, ta2 = _frame_time(fa1), _frame_time(fb), _frame_time(fa2)
    if ta2 > ta1 and np.isfinite([ta1, tb, ta2]).all():
        return float(np.clip((tb - ta1) / (ta2 - ta1), 0.0, 1.0))
    return 0.5


def _drift_cancelled_shift(shift_eye, fa1, fb, fa2, tr, tag: str, allow_psr_min: float | None = None):
    sab = shift_eye.observe([fa1.view(), fb.view()])[0]
    sa1a2 = shift_eye.observe([fa1.view(), fa2.view()])[0]
    tr.feature(sab, purpose=tag)
    tr.feature(sa1a2, purpose="%s drift" % tag)
    psr_ab = float((sab.quality or {}).get("psr", 0.0))
    psr_dr = float((sa1a2.quality or {}).get("psr", 0.0))
    use_ab = bool(sab.valid) or (allow_psr_min is not None and psr_ab >= float(allow_psr_min))
    if not use_ab:
        return None, sab, sa1a2, 0.5
    alpha = _bracket_alpha(fa1, fb, fa2)
    if sa1a2.valid:
        delta_s = np.asarray(sab.value, float) - alpha * np.asarray(sa1a2.value, float)
    else:
        tr.note("S4 bracket drift shift invalid (%s); falling back to 2-frame shift" % tag)
        delta_s = np.asarray(sab.value, float)
    return delta_s, sab, sa1a2, alpha


def _grab_bracket(ctx, cost: Cost, shift_eye, d0: float, da_nm: float, db_nm: float, ap_df: float, size_px: int,
                  tag: str, exposure_s: float | None = None, allow_psr_min: float | None = None):
    im.set_defocus_nm(ctx, d0 + da_nm, "%s d_a1" % tag, from_above_nm=ap_df)
    fa1 = im.grab(ctx, cost, "%s d_a1" % tag, size_px, exposure_s=exposure_s)
    im.set_defocus_nm(ctx, d0 + db_nm, "%s d_b" % tag, from_above_nm=ap_df)
    fb = im.grab(ctx, cost, "%s d_b" % tag, size_px, exposure_s=exposure_s)
    im.set_defocus_nm(ctx, d0 + da_nm, "%s d_a2" % tag, from_above_nm=ap_df)
    fa2 = im.grab(ctx, cost, "%s d_a2" % tag, size_px, exposure_s=exposure_s)
    return _drift_cancelled_shift(shift_eye, fa1, fb, fa2, ctx.tracer, tag, allow_psr_min=allow_psr_min)


def _tilt_response_at_exposure(ctx, cost: Cost, t_mrad: float, purpose: str, size_px: int, exposure_s: float):
    shift_eye, _ = im.eyes(ctx)
    b0 = im.beam_tilt_mrad(ctx)
    pat = [(0, 0), (t_mrad, 0), (0, t_mrad)]
    frames = []
    for d in pat:
        im.set_beam_tilt_mrad(ctx, b0 + np.array(d), "%s: tilt %+.1f,%+.1f mrad" % (purpose, *d))
        frames.append(im.grab(ctx, cost, purpose, size_px, exposure_s=exposure_s))
    im.set_beam_tilt_mrad(ctx, b0, "%s: restore" % purpose)
    feats = shift_eye.observe([f.view() for f in frames])
    A, _ = bts.fit_A([f.value for f in feats], [[t_mrad, 0], [0, t_mrad]], [f.cov for f in feats])
    sA = float(np.sqrt(np.mean([f.cov[0][0] for f in feats]))) / t_mrad
    for f in feats:
        ctx.tracer.feature(f, purpose=purpose)
    return A, sA, feats, frames


class BeamTiltStage:
    name = "S4_beam_tilt"
    requires = frozenset()
    provides = frozenset({"beam_tilt_residual_mrad"})

    def run(self, ctx) -> StageResult:
        p = dict(DEFAULTS, **(ctx.params or {}))
        # the selected object's class may need another field (stages/objects.py): the whole-frame shift between two
        # defoci is only two-dimensional when the frame holds more than a straight piece of a long object
        p.update(objects.centre_setting(ctx, "beam_tilt", {}))
        cost, t0, b, tr, inst = Cost(), time.time(), ctx.belief, ctx.tracer, ctx.instrument
        shift_eye, _ = im.eyes(ctx)
        M_exp, _ = im.M_expected(inst.config)
        d0 = im.defocus_nm(ctx)
        bt_start = im.beam_tilt_mrad(ctx)
        ap_df = float(p["approach_defocus_nm"])
        crit, note = {}, ""
        try:
            im.set_mag(ctx, p["mag"], "S4 beam tilt")
            dd = (p["db_nm"] - p["da_nm"]) / 1e3                       # um
            im.set_defocus_nm(ctx, d0 + p["da_nm"], "S4: d_a1", from_above_nm=ap_df)
            fa1 = im.grab(ctx, cost, "S4 d_a1", p["size_px"])
            im.set_defocus_nm(ctx, d0 + p["db_nm"], "S4: d_b", from_above_nm=ap_df)
            A, sA, feats, frames = im.tilt_response(ctx, cost, p["t_mrad"], "S4 deflector map at d_b",
                                                    size_px=p["size_px"])
            exp_used = None
            db_nom_um = float(p["db_nm"]) / 1e3
            psr_min = float(p.get("closure_psr_min", 7.0))
            map_ok = all(f.valid for f in feats)
            if not map_ok and p.get("s4_map_closure", True) and len(feats) == 2:
                c_ok, c_info = bts.map_closure_valid(
                    feats[0].value, feats[1].value,
                    float((feats[0].quality or {}).get("psr", 0.0)),
                    float((feats[1].quality or {}).get("psr", 0.0)),
                    float(p["t_mrad"]), db_nom_um, M_exp, psr_min=psr_min,
                )
                if c_ok:
                    map_ok = True
                    tr.note("S4 map accepted by physical closure (ADR 0014)", **c_info)
            if not map_ok:
                exp2 = im.rung_exposure_s(ctx, 2.0)
                tr.note("S4 tilt response invalid; re-grabbing once at 2x exposure (%.3g s)" % exp2)
                A, sA, feats, frames = _tilt_response_at_exposure(ctx, cost, p["t_mrad"],
                                                                  "S4 deflector map at d_b (2x)",
                                                                  p["size_px"], exp2)
                exp_used = exp2
                map_ok = all(f.valid for f in feats)
                if not map_ok and p.get("s4_map_closure", True) and len(feats) == 2:
                    c_ok, c_info = bts.map_closure_valid(
                        feats[0].value, feats[1].value,
                        float((feats[0].quality or {}).get("psr", 0.0)),
                        float((feats[1].quality or {}).get("psr", 0.0)),
                        float(p["t_mrad"]), db_nom_um, M_exp, psr_min=psr_min,
                    )
                    if c_ok:
                        map_ok = True
                        tr.note("S4 map (2x) accepted by physical closure (ADR 0014)", **c_info)
            Db, rot = im.signed_D(A, M_exp)
            if not map_ok or abs(Db) < 0.5:
                raise RuntimeError("deflector map invalid (D_b %.2f um, valid %s)" % (Db, [f.valid for f in feats]))
            Mm = A / Db
            zres = Db - p["db_nm"] / 1e3
            tr.estimate("height_residual_um", zres, 0.05 * abs(p["db_nm"]) / 1e3, D_b_um=Db, rotation_vs_config_deg=rot)
            im.set_defocus_nm(ctx, d0 + p["da_nm"], "S4: d_a2", from_above_nm=ap_df)
            fa2 = im.grab(ctx, cost, "S4 d_a2", p["size_px"], exposure_s=exp_used)
            use_def_clos = bool(p.get("s4_defocus_closure", True))
            rep_tol_nm = float(p.get("closure_repeat_max_nm", 1.0))
            delta_s, sab, sa1a2, alpha = _drift_cancelled_shift(
                shift_eye, fa1, frames[0], fa2, tr, "S4 init",
                allow_psr_min=psr_min if use_def_clos else None,
            )
            init_provisional = False
            if not sab.valid:
                exp2 = im.rung_exposure_s(ctx, 2.0)
                tr.note("S4 init defocus-pair invalid; re-grabbing once at 2x exposure (%.3g s)" % exp2)
                delta_s2, sab2, sa1a2_2, alpha2 = _grab_bracket(
                    ctx, cost, shift_eye, d0, p["da_nm"], p["db_nm"], ap_df, p["size_px"],
                    "S4 init (2x)", exposure_s=exp2, allow_psr_min=psr_min if use_def_clos else None,
                )
                if sab2.valid:
                    delta_s, sab, sa1a2, alpha = delta_s2, sab2, sa1a2_2, alpha2
                elif use_def_clos and delta_s is not None and delta_s2 is not None:
                    rep_ok, rep_diff = bts.defocus_repeat_agrees(
                        delta_s, float((sab.quality or {}).get("psr", 0.0)),
                        delta_s2, float((sab2.quality or {}).get("psr", 0.0)),
                        psr_min=psr_min, max_diff_nm=rep_tol_nm,
                    )
                    if rep_ok:
                        delta_s, sab, sa1a2, alpha = delta_s2, sab2, sa1a2_2, alpha2
                        init_provisional = True
                        tr.note("S4 init accepted provisionally via 2x repeat closure (diff %.3f nm <= %.2f nm)"
                                % (rep_diff, rep_tol_nm))
                    else:
                        delta_s = None
                else:
                    delta_s = None
            if delta_s is None:
                raise RuntimeError("defocus-pair shift invalid")
            tau = np.linalg.solve(Mm, delta_s) / dd
            tau_init_mag = float(np.hypot(*tau))
            bt = im.beam_tilt_mrad(ctx)
            hist = []
            for it in range(int(p["iters"])):
                bt = bt - tau
                im.set_beam_tilt_mrad(ctx, bt, "S4: null iteration %d" % it, approach_mrad=p["approach_mrad"])
                delta_s, s, sd, alpha = _grab_bracket(
                    ctx, cost, shift_eye, d0, p["da_nm"], p["db_nm"], ap_df, p["size_px"],
                    "S4 verify", allow_psr_min=psr_min if use_def_clos else None,
                )
                if not s.valid:
                    exp2 = im.rung_exposure_s(ctx, 2.0)
                    tr.note("S4 verify defocus-pair invalid at iteration %d; re-grabbing once at 2x exposure (%.3g s)"
                            % (it, exp2))
                    delta_s2, s2, sd2, alpha2 = _grab_bracket(
                        ctx, cost, shift_eye, d0, p["da_nm"], p["db_nm"], ap_df, p["size_px"],
                        "S4 verify (2x)", exposure_s=exp2, allow_psr_min=psr_min if use_def_clos else None,
                    )
                    if s2.valid:
                        delta_s, s, sd, alpha = delta_s2, s2, sd2, alpha2
                    elif use_def_clos and delta_s is not None and delta_s2 is not None:
                        rep_ok, rep_diff = bts.defocus_repeat_agrees(
                            delta_s, float((s.quality or {}).get("psr", 0.0)),
                            delta_s2, float((s2.quality or {}).get("psr", 0.0)),
                            psr_min=psr_min, max_diff_nm=rep_tol_nm,
                        )
                        if rep_ok:
                            delta_s, s, sd, alpha = delta_s2, s2, sd2, alpha2
                            tr.note("S4 verify accepted via 2x repeat closure (diff %.3f nm <= %.2f nm)"
                                    % (rep_diff, rep_tol_nm))
                        else:
                            delta_s = None
                    else:
                        delta_s = None
                if delta_s is None:
                    note = "verify pair invalid at iteration %d" % it
                    break
                tau = np.linalg.solve(Mm, delta_s) / dd
                hist.append(float(np.hypot(*tau)))
                tr.estimate("beam_tilt_residual_mrad", tau.tolist(), max(p["sigma_floor_mrad"], 0.0), iteration=it,
                            deflector_mrad=bt.tolist(), alpha=alpha, drift_cancelled=bool(sd.valid))
                if np.hypot(*tau) < p["tol_mrad"]:
                    break
            res = float(np.hypot(*tau))
            if init_provisional:
                red_lim = max(float(p.get("closure_verify_reduction", 0.30)) * tau_init_mag, float(p["tol_mrad"]) * 2.0)
                if not hist or res > red_lim:
                    raise RuntimeError(
                        "provisional S4 init did not verify reduction (|tau_init|=%.3f, |tau_verify|=%.3f > %.3f mrad)"
                        % (tau_init_mag, res, red_lim)
                    )
            sig = max(p["sigma_floor_mrad"], res)
            b.set("beam_tilt_residual_mrad", tau, [sig ** 2] * 2, cause="S4 null")
            b.notes["beam_tilt_null_mrad"] = bt.tolist()
            dr = inst.config.response("beam_tilt", "beam_disc_centre")
            k = np.asarray((dr.params or {}).get("nm_per_mrad", [90, 90]), float)
            b.notes["predicted_illumination_shift_nm"] = float(np.hypot(*((bt - bt_start) * k)))
            crit["residual_mrad"] = (res, p["tol_mrad"] * 2, res <= p["tol_mrad"] * 2)
            im.set_defocus_nm(ctx, d0, "S4: restore defocus", from_above_nm=ap_df)
            mag, dfo, win, tol = p["recentre"]
            r = centre_loop(ctx, cost, mag, dfo, win, tol, 3, (0.0, 0.0), p["size_px"], "S4 recentre")
            crit["recentre_nm"] = (float(np.hypot(*r["offset_nm"])) if r["offset_nm"] else -1.0, tol, r["ok"])
        except CameraRefused as ex:
            im.set_defocus_nm(ctx, d0, "S4: restore defocus", from_above_nm=ap_df)
            cost.wall_s = time.time() - t0
            return StageResult("failed", b, cost, crit, note="camera refused: %s" % ex.verdict.rule)
        except RuntimeError as ex:
            im.set_beam_tilt_mrad(ctx, bt_start, "S4: failed, restore deflector")
            im.set_defocus_nm(ctx, d0, "S4: restore defocus", from_above_nm=ap_df)
            cost.wall_s = time.time() - t0
            return StageResult("failed", b, cost, crit, note=str(ex))
        cost.wall_s = time.time() - t0
        ok = all(v[2] for v in crit.values())
        return StageResult("ok" if ok else "degraded", b, cost, crit,
                           note=("residual %.3f mrad (history %s) " % (res, [round(h, 3) for h in hist])) + note)


STAGE_CLASS = BeamTiltStage
