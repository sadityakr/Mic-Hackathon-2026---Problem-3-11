"""S7 re-centre and focus (ADR 0009 S7).

1. Re-acquire the particle after the big tilt (it walks by zE * d sin(tilt)): centre ladder at medium magnification
   (S3's ``centre_loop``, with the identity check against S3's references). If no particle is centred after this
   (identity lost, or the eye invalid on every rung of the re-grab ladder) the stage FAILS here and does not focus:
   a focus measured "on the field anyway" belongs to whatever happens to be there, and the run status would hide
   that. S8 (``always``) still writes the final image. In the pipeline S7 also ``requires`` a centred particle
   from S3, so it is skipped when S3 failed.
2. Focus at ``mag`` (320 kx, meso, 512 px): nominal defocus d_m = d0 + ``offset_nm`` (overfocus, contrast), reached
   from above. Symmetric beam-tilt pairs (+-t x, +-t y) at two amplitudes t1 < t2; signed D(t) from the tilt
   response. Default ``method: drift_fit``: all 8 tilted frames registered to one reference and fitted jointly with a
   linear specimen drift (solvers.focus.defocus_drift_fit). Offline on stored smoke frames, drift (0.15-0.5 nm/s) and not
   the deflector dead band explained the error x t ~ const signature; the old two-amplitude extrapolation
   D = (t2 D2 - t1 D1) / (t2 - t1) is the fallback if fewer than 4 registrations are valid. Belief ``defocus_offset_nm`` = D - d_m (true =
   setting + offset), which S8 uses to set Scherzer; S8's step from d_m to Scherzer is negative, the same direction as
   the approach before the measurement (objective-hysteresis rule).
3. Final centring at 320 kx on an untilted frame (particle-offset eye), up to ``max_moves`` stage corrections:
   E5 measured that centre and focus set at 320 kx carry over to 660 kx.
"""
from __future__ import annotations

import time

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageResult
from emloop.eyes.particles import particle_offset
from emloop.solvers import centring
from emloop.solvers import focus as focus_solver

from . import imaging as im
from . import objects
from .centre import centre_loop, track

DEFAULTS = dict(recentre_ladder=[[59000.0, -20000.0, 300.0, 25.0], [150000.0, -4000.0, 120.0, 8.0]],
                mag=320000.0, size_px=512, offset_nm=150.0, approach_nm=1000.0, tilts_mrad=[5.0, 10.0],
                final_tol_nm=5.0, final_window_nm=30.0, max_moves=0, sigma_floor_nm=3.0, max_iter=3,
                method="drift_fit", fit_dead_band_mrad=0.0, regrab_ladder=[[2.0, 1.0], [4.0, 2.0]],
                fixed_gain=True, drop_sigma_in_stop=True, min_move_nm=5.0, confirm_by_masked_scene=True,
                enforce_target_latch=True, skip_coarse_if_recentred=True, skip_coarse_fov_frac=0.35,
                allow_coarse_confirmed_fallback=True,
                s7_focus_closure=True, closure_psr_min=7.0, closure_min_frames=6,
                closure_rms_max_nm=0.25, closure_max_res_nm=0.45, closure_pair_rel_max=0.25,
                option_d_anchor=False, anchor_tol_nm=10.0, anchor_max_sigma_nm=5.0, anchor_aniso_ratio=2.5)


class FocusStage:
    name = "S7_focus"
    requires = frozenset()
    provides = frozenset({"defocus_offset_nm"})

    def run(self, ctx) -> StageResult:
        p = dict(DEFAULTS, **(ctx.params or {}))
        cost, t0, b, tr, inst = Cost(), time.time(), ctx.belief, ctx.tracer, ctx.instrument
        M_exp, _ = im.M_expected(inst.config)
        crit = {}
        try:
            # ---- 1. re-acquire / centre
            # a stage that moved the particle off the imaging view centre on purpose (S5 beam_on_target centres it
            # in the image at the diffraction image shift) leaves where to look; used once, for the first rung
            guess = tuple(float(v) for v in (b.notes.pop("recentre_guess_nm", None) or (0.0, 0.0)))
            guess_sig = b.notes.pop("recentre_guess_sigma_nm", None)      # with the guess: how well it is known (identity gate)
            full_ladder = list(objects.centre_setting(ctx, "ladder", p["recentre_ladder"]))
            ladder_to_run = full_ladder
            skipped_coarse = False
            # ADR 0014: skip redundant coarse rung (59 kx / 21.5 kx) when S6 confirmed the same target_id
            # at the fine rung and |pred| + 3*sigma < 0.35 * FOV.
            s6_pose = b.notes.get("s6_confirmed_pose")
            if (p.get("skip_coarse_if_recentred", True)
                    and len(full_ladder) > 1
                    and isinstance(s6_pose, dict)
                    and s6_pose.get("ok")
                    and int(s6_pose.get("target_id", -1)) == int(b.notes.get("target_id", 0))):
                fine_mag = float(full_ladder[-1][0])
                if float(s6_pose.get("mag", 0.0)) >= 0.9 * fine_mag:
                    dt_s = max(0.0, time.time() - float(s6_pose.get("t_s", time.time())))
                    try:
                        a_now = float(np.degrees(float(inst.read("stage_alpha"))))
                        b_now = float(np.degrees(float(inst.read("stage_beta"))))
                        dtilt_rad = float(np.radians(np.hypot(a_now - float(s6_pose.get("alpha_deg", a_now)),
                                                              b_now - float(s6_pose.get("beta_deg", b_now)))))
                    except Exception:
                        dtilt_rad = 0.0
                    # Conservative prediction uncertainty: S6 recentre sigma + drift (0.5 nm/s) + tilt walk (500 nm/rad)
                    s_pose = float(s6_pose.get("sigma_nm", 5.0))
                    pred_sig_skip = float(np.hypot(max(s_pose, 5.0), 0.5 * dt_s + 500.0 * dtilt_rad + 10.0))
                    if guess_sig is not None:
                        pred_sig_skip = max(pred_sig_skip, float(guess_sig))
                    off_s6 = np.asarray(s6_pose.get("offset_nm", [0.0, 0.0]), float)
                    pred_mag = float(np.hypot(*(np.asarray(guess, float) + off_s6)))
                    field_const = float(((inst.config.sampling_tables or {}).get("image_field_const", {})
                                         .get("value", {}) or {}).get("SA", 5.90e7))
                    field_nm = field_const / max(fine_mag, 1.0)
                    if pred_mag + 3.0 * pred_sig_skip < float(p.get("skip_coarse_fov_frac", 0.35)) * field_nm:
                        ladder_to_run = [full_ladder[-1]]
                        skipped_coarse = True
                        if guess == (0.0, 0.0):
                            guess = (float(off_s6[0]), float(off_s6[1]))
                        if guess_sig is None:
                            guess_sig = pred_sig_skip
                        tr.note("S7 skipping coarse recentre rung (S6 confirmed target_id=%d at %g x)"
                                % (int(s6_pose["target_id"]), fine_mag),
                                pred_mag_nm=pred_mag, pred_sigma_nm=pred_sig_skip, field_nm=field_nm)
            ident = []
            idx_rung = 0
            pos_0_nm = np.zeros(2, dtype=float)
            sigma_0_nm = 3.0
            dfo_0_nm = float(full_ladder[-1][1])
            coarse_confirmed_ok = False
            while idx_rung < len(ladder_to_run):
                mag, dfo, win, tol = ladder_to_run[idx_rung]
                r = centre_loop(ctx, cost, mag, dfo, win, tol, p["max_iter"], guess, p["size_px"], "S7 recentre",
                                regrab=p, expect_sigma_nm=guess_sig)
                guess, guess_sig = (0.0, 0.0), None
                ident += r["identity"]
                crit["recentre_%gx" % mag] = (float(np.hypot(*r["offset_nm"])) if r["offset_nm"] and np.all(
                    np.isfinite(r["offset_nm"])) else -1.0, tol, r["ok"])
                if "reason" in r:
                    if skipped_coarse:
                        # Safe fallback: try full ladder (still honoring target_latched -> NO reselect!)
                        tr.note("S7 fine-rung fast path failed (%s); falling back to full recentre ladder" % r["reason"])
                        skipped_coarse = False
                        ladder_to_run = full_ladder
                        idx_rung = 0
                        continue
                    if idx_rung > 0 and coarse_confirmed_ok and p.get("allow_coarse_confirmed_fallback", True):
                        # Gate 2 (d): coarse rung already confirmed & centred latched target; continue degraded to focus
                        tr.note("S7: finer rung %g x failed (%s) after coarse rung confirmed; proceeding degraded to focus"
                                % (mag, r["reason"]))
                        break
                    b.notes["particle_centred"] = False
                    tr.note("S7: re-centre failed at %g x: %s; no particle is centred, focus not attempted" % (mag, r["reason"]))
                    cost.wall_s = time.time() - t0
                    return StageResult("failed", b, cost, crit,
                                       note="no particle centred after the tilt (%g x: %s); focus not attempted" % (
                                           mag, r["reason"]))
                if r.get("offset_nm") is not None and np.all(np.isfinite(r["offset_nm"])):
                    pos_0_nm = np.asarray(r["offset_nm"], float)
                    sigma_0_nm = float(r.get("sigma_nm") or 3.0)
                    dfo_0_nm = float(dfo)
                    if r["ok"] and "confirmed" in (r.get("identity") or []):
                        coarse_confirmed_ok = True
                idx_rung += 1
            tracked = [i for i in ident if i != "untracked"]
            if tracked:
                crit["identity_confirmed"] = (ident.count("confirmed"), len(tracked), ident.count("confirmed") == len(tracked))
            # ---- 2. focus
            im.set_mag(ctx, p["mag"], "S7 focus")
            d0 = im.defocus_nm(ctx)
            dm = d0 + p["offset_nm"]
            im.set_defocus_nm(ctx, dm, "S7: measuring defocus", from_above_nm=p["approach_nm"])
            # Option D (ADR 0014): 1 untilted anchor frame at 320 kx +150 nm BEFORE the 8-frame tilt series
            f_anchor = None
            if p.get("option_d_anchor", True):
                f_anchor = im.grab(ctx, cost, "S7 anchor (320kx +150nm)", p["size_px"])
            Ds, base_frames, pair_psrs = [], [], []
            for t in p["tilts_mrad"]:
                A, sA, feats, frames = im.tilt_response(ctx, cost, t, "S7 focus t=%g" % t, symmetric=True, size_px=p["size_px"])
                D, rot = im.signed_D(A, M_exp)
                Ds.append((t, D * 1e3, all(f.valid for f in feats), rot))
                pair_psrs.append(min(float((f.quality or {}).get("psr", 0.0)) for f in feats))
                base_frames.append(frames)
                tr.estimate("defocus_nm_at_t", D * 1e3, None, t_mrad=t, valid=all(f.valid for f in feats), rotation_deg=rot)
            (t1, D1, v1, _), (t2, D2, v2, _) = Ds[0], Ds[-1]
            # drift-aware joint fit over all tilted frames (default): one reference frame, every other frame
            # registered to it, linear drift fitted (offline: median 3.0 / worst 5.1 nm on 7 stored runs vs
            # 6.5 / 26.5 nm for the two-amplitude extrapolation)
            fit = None
            if p.get("method", "drift_fit") == "drift_fit":
                allf = [f for fr in base_frames for f in fr]
                pat = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                tl = [np.array(pat[i % 4], float) * t for t, fr in zip(p["tilts_mrad"], base_frames) for i in range(len(fr))]
                shift_eye, _ = im.eyes(ctx)
                ref = 1
                fe = shift_eye.observe([allf[ref].view()] + [f.view() for j, f in enumerate(allf) if j != ref])
                psr_min = float(p.get("closure_psr_min", 7.0))
                pos, val, val_psr, k = [], [], [], 0
                for j in range(len(allf)):
                    if j == ref:
                        pos.append([0.0, 0.0]); val.append(True); val_psr.append(True)
                    else:
                        pos.append(list(fe[k].value))
                        val.append(bool(fe[k].valid))
                        val_psr.append(bool(float((fe[k].quality or {}).get("psr", 0.0)) >= psr_min))
                        k += 1
                tm = [0.5 * (f.t_acquire[0] + f.t_acquire[1]) - allf[0].t_acquire[0] for f in allf]
                rot = im.rotation_deg_at(inst.config, p["mag"])
                Df, sDf, vel, nu = focus_solver.defocus_drift_fit(pos, tl, tm, val, M_exp, rot,
                                                                  float(p.get("fit_dead_band_mrad", 0.0)))
                tr.estimate("defocus_nm_drift_fit", Df, sDf, drift_nm_s=vel, n_frames_used=nu, rotation_deg=rot)
                if Df is not None:
                    fit = (Df, sDf)
                    b.notes["drift_nm_per_s"] = vel   # detector frame at 320 kx; for the final re-centre (WS-A)
                # Rescue path only (ADR 0014): when fewer than closure_min_frames passed ratio_min=1.25,
                # evaluate OLS residual closure + D(t1)/D(t2) sanity check over PSR >= 7 frames.
                if (sum(val) < int(p.get("closure_min_frames", 6))
                        and p.get("s7_focus_closure", True)
                        and sum(val_psr) >= int(p.get("closure_min_frames", 6))):
                    d1_chk = D1 if pair_psrs[0] >= psr_min else None
                    d2_chk = D2 if pair_psrs[-1] >= psr_min else None
                    cres = focus_solver.defocus_drift_fit_closure(
                        pos, tl, tm, val_psr, M_exp, rot, float(p.get("fit_dead_band_mrad", 0.0)),
                        min_frames=int(p.get("closure_min_frames", 6)),
                        rms_max_nm=float(p.get("closure_rms_max_nm", 0.25)),
                        max_res_nm=float(p.get("closure_max_res_nm", 0.45)),
                        D_t1_nm=d1_chk, D_t2_nm=d2_chk,
                        d_pair_rel_max=float(p.get("closure_pair_rel_max", 0.25)),
                    )
                    tr.estimate("defocus_nm_drift_fit_closure", cres["D_nm"], cres["sigma_nm"],
                                valid=cres["ok"], n_frames_used=cres["n_used"],
                                rms_2d_nm=cres["rms_2d_nm"], max_res_2d_nm=cres["max_res_2d_nm"],
                                d_pair_rel=cres["d_pair_rel"], reason=cres["reason"])
                    if cres["ok"]:
                        fit = (cres["D_nm"], cres["sigma_nm"])
                        b.notes["drift_nm_per_s"] = cres["vel"]
            if fit is not None:
                Dx, sig = fit[0], max(p["sigma_floor_nm"], fit[1])
            elif not (v1 or v2):
                im.set_defocus_nm(ctx, d0, "S7: restore (invalid)")
                cost.wall_s = time.time() - t0
                return StageResult("failed", b, cost, crit, note="focus: image-shift eye invalid at 320 kx")
            elif v1 and v2 and t2 != t1:
                Dx = (t2 * D2 - t1 * D1) / (t2 - t1)
                sig = max(p["sigma_floor_nm"], 0.5 * abs(D2 - Dx))
            else:
                # one amplitude only: the dead band biases D low by ~ D * dead_band / t (T-sweep); correct and inflate
                tv, Dv = (t2, D2) if v2 else (t1, D1)
                db = im.dead_band_mrad(inst.config)
                Dx = Dv * tv / max(tv - db, 1e-3)
                sig = max(p["sigma_floor_nm"], abs(Dx - Dv))
                tr.note("S7: single-amplitude focus (t=%g valid only), dead-band corrected, sigma %.1f nm" % (tv, sig))
            off = Dx - dm
            b.set("defocus_offset_nm", [off], [sig ** 2], cause="S7 beam-tilt focus (%s)" % ("drift fit" if fit is not None else "pairwise"))
            tr.estimate("defocus_offset_nm", off, sig, D_t1=D1, D_t2=D2, D_extrapolated=Dx, measuring_setting_nm=dm)
            crit["defocus_sigma_nm"] = (sig, 5.0, sig <= 5.0)
            # ---- 3. final centring at 320 kx (untilted frame at the measuring defocus)
            K = im.K_stage_to_image(inst.config)
            g, gs = im.gain_prior(inst.config)
            if p.get("option_d_anchor", True) and f_anchor is not None:
                shift_eye, _ = im.eyes(ctx)
                f_post = im.grab(ctx, cost, "S7 final centring (Option D)", p["size_px"])
                feat_d = shift_eye.observe([f_anchor.view(), f_post.view()])[0]
                tr.feature(feat_d, purpose="S7 Option D anchor")
                oc = objects.selected(ctx)
                delta_dfo_um = abs(float(p["offset_nm"]) - dfo_0_nm) * 1e-3
                sigma_tau_mrad = float(np.max(b.sigma("beam_tilt_residual_mrad"))) if b.has("beam_tilt_residual_mrad") else 3.0
                wpx = (feat_d.quality or {}).get("width_px", [1.0, 1.0])
                dec = centring.option_d_decision(
                    pos_0_nm, feat_d.value, bool(feat_d.valid), wpx, sigma_0_nm,
                    delta_dfo_um, sigma_tau_mrad,
                    tol_nm=float(p.get("anchor_tol_nm", 10.0)),
                    max_sigma_nm=float(p.get("anchor_max_sigma_nm", 5.0)),
                    aniso_ratio=float(p.get("anchor_aniso_ratio", 2.5)),
                    is_elongated=(oc.name == "elongated"),
                    rod_angle_rad=oc.shape.get("angle_rad"),
                )
                tr.estimate(
                    "option_d_anchor",
                    dec["predicted_offset_nm"],
                    dec["sigma_anchor_nm"],
                    valid=bool(feat_d.valid),
                    action=dec["action"],
                    reason=dec["reason"],
                    shift_nm=list(np.asarray(feat_d.value, float)),
                    pos_0_nm=pos_0_nm.tolist(),
                    cmd_offset_nm=dec["cmd_offset_nm"],
                    rod_guarded=dec["rod_guarded"],
                    aniso_ratio=dec["aniso_ratio"],
                    delta_dfo_um=delta_dfo_um,
                    sigma_tau_mrad=sigma_tau_mrad,
                    psr=float((feat_d.quality or {}).get("psr", 0.0)),
                    peak_ratio=float((feat_d.quality or {}).get("peak_ratio", 0.0)),
                )
                offn = np.asarray(dec["predicted_offset_nm"], float)
                s_fin = float(dec["sigma_anchor_nm"])
                if dec["action"] == "move":
                    mv = centring.stage_move_for_offset(dec["cmd_offset_nm"], K, gain=g)
                    im.move_stage_nm(ctx, mv, "S7: Option D anchor centring (%.1f, %.1f nm)" % tuple(dec["cmd_offset_nm"]))
                    f_ver = im.grab(ctx, cost, "S7 Option D verify", p["size_px"])
                    feat_v = shift_eye.observe([f_anchor.view(), f_ver.view()])[0]
                    tr.feature(feat_v, purpose="S7 Option D verify")
                    if feat_v.valid:
                        offn = pos_0_nm + np.asarray(feat_v.value, float)
                    else:
                        offn = offn - np.asarray(dec["cmd_offset_nm"], float)
                    tr.estimate("option_d_verify", offn.tolist(), s_fin, valid=bool(feat_v.valid),
                                psr=float((feat_v.quality or {}).get("psr", 0.0)))
                b.set("particle_offset_nm", offn, [s_fin ** 2] * 2, cause="S7 Option D anchor")
                tol_d = float(p.get("anchor_tol_nm", 10.0))
                crit["final_offset_nm"] = (float(np.hypot(*offn)), tol_d, float(np.hypot(*offn)) <= tol_d)
            else:
                if int(p.get("max_moves", 0)) > 0:
                    offn, pred, psig = None, np.zeros(2), float(p["final_window_nm"])
                    for k in range(int(p["max_moves"]) + 1):
                        f = im.grab(ctx, cost, "S7 final centring", p["size_px"])
                        o, s, valid, q = track(ctx, f, pred, psig, p["final_window_nm"] * 2, p["mag"], p["offset_nm"],
                                               reselect=k == 0,
                                               confirm_by_masked_scene=bool(p.get("confirm_by_masked_scene", True)),
                                               enforce_target_latch=bool(p.get("enforce_target_latch", True)))
                        tr.estimate("particle_offset_nm", o.tolist() if np.all(np.isfinite(o)) else None, s if np.isfinite(s) else None,
                                    valid=valid, mag=p["mag"], **{kk: v for kk, v in q.items() if v is not None})
                        if not valid:
                            break
                        offn = o
                        if np.hypot(*o) <= p["final_tol_nm"] or k == p["max_moves"]:
                            break
                        mv = centring.stage_move_for_offset(o, K, gain=g)
                        pred, psig = centring.predicted_offset(o, s, mv, K, g, gs, float(p.get("track_sigma_floor_nm", 8.0)))
                        im.move_stage_nm(ctx, mv, "S7: final centring")
                    if offn is not None:
                        b.set("particle_offset_nm", offn, [s ** 2] * 2, cause="S7 final")
                        crit["final_offset_nm"] = (float(np.hypot(*offn)), p["final_tol_nm"], float(np.hypot(*offn)) <= p["final_tol_nm"])
                else:
                    # Gate 2: Option D off & max_moves=0 -> trust S7 150 kx re-centre directly (no extra 320 kx moves)
                    b.set("particle_offset_nm", pos_0_nm, [sigma_0_nm ** 2] * 2, cause="S7 150kx recentre")
            # leave the defocus at the measuring setting: S8 steps down to Scherzer (same direction as the approach)
        except CameraRefused as ex:
            cost.wall_s = time.time() - t0
            return StageResult("failed", b, cost, crit, note="camera refused: %s" % ex.verdict.rule)
        cost.wall_s = time.time() - t0
        ok = all(v[2] for v in crit.values())
        return StageResult("ok" if ok else "degraded", b, cost, crit,
                           note="defocus offset %.1f +- %.1f nm (D %.1f/%.1f at t %g/%g)" % (off, sig, D1, D2, t1, t2))


STAGE_CLASS = FocusStage
