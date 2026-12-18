"""Eucentric height from paired stage-tilt images (opt-in: EMLOOP_HEIGHT, see pipeline.yaml).

Physics: with the specimen a height zE off the tilt axis, a stage tilt moves the image by
zE * (d sin beta, d sin alpha) in the stage walk frame (solvers.height). Two frames at two tilts, registered by the
image-shift eye, give  zE = projected shift / (sin(tilt_2) - sin(tilt_1)),  with the tilts from the readback.
A +-5 deg pair turns 1 nm of height into 0.17 nm of shift, so a registration good to 0.05 px at 2.5 nm/px reads the
height to about 1 nm.

Policy (every frame through the camera guard; only stage tilt, stage z, defocus and magnification are touched):
  coarse   alpha: start -> start + step (small step: the full height error must stay inside the search range);
           the direction of the shift is compared with the configured walk direction and, if it differs, taken as
           measured on the spot. z -= zE.
  check    alpha pair after the coarse move. It also tests the SIGN of the walk: a move in the wrong direction
           doubles the error. While the configured sign is not verified the step is chosen so that a doubled error
           still stays inside the search range. Wrong sign -> the sign is flipped for the run and z corrected.
  fine     diagonal (-A, -A) -> (+A, +A): one height from the alpha component, one from the beta component; they
           must agree. z -= mean.
  verify   crossed diagonal (+A, -A) -> (-A, +A). A feature above the plane the holder moves shifts the two axis
           estimates in opposite directions; the two crossed diagonals separate the holder error from that relief
           (solvers.height.joint_height). The last correction is the joint remainder.
  repeat   fine + verify once more (on a field moved by ``relocate_field_frac``) when the verify pair reads above
           ``repeat_above_nm`` or the sign was wrong.
``coarse: auto`` skips coarse and check when the belief already bounds the height inside the fine pair's range
(after S1). A pair whose registration fails the eye's or the solver's gates is retried once on a moved field; then
the stage fails. ``failed``: stage z, tilt, defocus and magnification are as found and the belief is untouched.
ok / degraded: the stage tilt, defocus and magnification are as found; z is corrected.

Belief: ``z_error_um`` = 0 with the residual's variance (as S1 writes it), ``defocus_offset_nm`` moved by the z
change (stage_z -> defocus response); notes ``height_pairs``.
"""
from __future__ import annotations

import time
import traceback

import numpy as np

from emloop.core.config import VERIFIED
from emloop.core.interfaces import CameraRefused, Cost, StageResult
from emloop.core.types import Action
from emloop.eyes.image_shift import ImageShiftEye
from emloop.solvers import height as hs

from . import imaging as im

# Meaning, units and status of every number: emloop/configs/pipeline.yaml (opt_in.height). A test checks that the
# two key sets are the same.
DEFAULTS = dict(
    mag=46000.0, size_px=512, exposure_s=None, defocus_coarse_nm=0.0, defocus_fine_nm=-16000.0,
    coarse="auto", coarse_step_deg=0.48, coarse_scale_um=45.0, coarse_bound_um=50.0,
    check="auto", check_step_deg=1.3, check_bound_um=9.5,
    amplitude_deg=5.0, centre_deg=[0.0, 0.0], fine_bound_um=2.5,
    verify_tol_nm=5.0, repeat_above_nm=10.0, repeats=1, retries=1, relocate_field_frac=0.55,
    max_abs_z_um=60.0,
    eye={"up": 50, "psr_min": 7.0, "ratio_min": 1.25}, field_radius_frac=0.47, max_shift_frac=0.34,
    min_dsin=0.002, transverse_px=2.5, transverse_rel=0.04, agree_abs_nm=100.0, agree_rel=0.05,
    direction_min_shift_px=5.0, direction_tol_deg=10.0, direction_max_deg=30.0,
    joint=True, joint_max_cond=80.0, joint_max_remainder_nm=80.0, joint_max_relief_nm=90.0, verify_weight=2.0,
    min_correction_nm=0.1, final_check=False, sigma_floor_nm=2.0, eucentric_focus_sigma_nm=150.0,
)


class HeightError(RuntimeError):
    """The height could not be measured or the correction is outside its bounds."""


class HeightPairsStage:
    name = "S1b_height_pairs"
    requires: frozenset = frozenset()
    provides = frozenset({"z_error_um", "defocus_offset_nm"})

    # ------------------------------------------------------------------------------------------------ helpers
    def _tilt(self, ctx, ab, why):
        """Move the stage tilt; the tilt used by the solver is the READBACK returned by the move."""
        inst, out = ctx.instrument, list(self.tilt)
        for i, c in enumerate(("stage_alpha", "stage_beta")):
            if abs(self.tilt[i] - ab[i]) > 1e-7:
                rb = inst.apply(Action(c, float(ab[i]), reason=why))
                v = (rb or {}).get(c)
                out[i] = float(v if v is not None else inst.read(c))
        self.tilt = (out[0], out[1])
        return self.tilt

    def _tilt_ok(self, ctx, ab):
        for v, c in zip(ab, ("stage_alpha", "stage_beta")):
            rng = getattr(ctx.instrument.config.controls.get(c), "range", None)
            if rng and not rng[0] <= v <= rng[1]:
                return False
        return True

    def _correct(self, ctx, zE_um, max_step_um, why):
        """Stage z -= zE, bounded (solver); raises HeightError outside the bounds."""
        rng = getattr(ctx.instrument.config.controls.get("stage_z"), "range", None)
        z, reason = hs.bounded_z(self.z, zE_um, max_step_um=max_step_um, max_abs_um=float(self.P["max_abs_z_um"]),
                                 z_range_m=rng)
        if z is None:
            raise HeightError("%s: %s" % (why, reason))
        rb = ctx.instrument.apply(Action("stage_z", z, reason="%s: z -= zE (%.4f um)" % (why, zE_um)))
        v = (rb or {}).get("stage_z")
        self.z = float(v if v is not None else z)
        self.applied.append(float(zE_um))

    def _relocate(self, ctx, why):
        """Move the stage by a fraction of the last frame's field (new texture for the registration)."""
        frac, frame = float(self.P["relocate_field_frac"]), self.last_frame
        if frac > 0 and frame is not None:
            field = float(frame.sampling.pixel) * int(np.asarray(frame.pixels).shape[-1])
            im.move_stage_nm(ctx, (frac * field, 0.0), why)

    def _pair(self, ctx, label, before, after, bound_um, align=False):
        """One tilt pair -> record with the solver's PairHeight (``ph.valid`` False when the gates failed)."""
        P, tr = self.P, ctx.tracer
        if not (self._tilt_ok(ctx, before) and self._tilt_ok(ctx, after)):
            raise HeightError("%s pair: tilt outside the stage range" % label)
        rec = None
        for attempt in range(int(P["retries"]) + 1):
            if ctx.deadline is not None and time.time() > ctx.deadline:
                raise HeightError("stage deadline reached")
            t0 = self._tilt(ctx, before, "height %s pair: first tilt" % label)
            f0 = im.grab(ctx, self.cost, "height %s before" % label, int(P["size_px"]), P["exposure_s"])
            t1 = self._tilt(ctx, after, "height %s pair: second tilt" % label)
            f1 = im.grab(ctx, self.cost, "height %s after" % label, int(P["size_px"]), P["exposure_s"])
            self.last_frame = f1
            px, n = float(f0.sampling.pixel), int(np.asarray(f0.pixels).shape[-1])
            feat = self.eye.observe([f0.view(), f1.view()], hints={
                "field_radius_frac": P["field_radius_frac"], "max_shift_nm": float(P["max_shift_frac"]) * n * px})[0]
            tr.feature(feat, purpose="height %s pair" % label)
            K, rot, how = self.K, 0.0, "config"
            ph = hs.PairHeight(float("nan"), float("inf"), False, "registration invalid (psr %.1f, peak ratio %.2f)" % (
                feat.quality.get("psr", 0.0), feat.quality.get("peak_ratio", 0.0)))
            if feat.valid:
                if align and float(np.hypot(*feat.value)) >= float(P["direction_min_shift_px"]) * px:
                    K, rot, how = hs.align_walk(self.K, feat.value, t0, t1, float(P["direction_tol_deg"]),
                                                float(P["direction_max_deg"]))
                if how == "rejected":
                    ph = hs.PairHeight(float("nan"), float("inf"), False,
                                       "shift %.0f deg off the walk direction: not a height walk" % rot)
                else:
                    ph = hs.zE_from_pair(feat.value, t0, t1, K, feat.cov, min_dsin=float(P["min_dsin"]),
                                         transverse_abs_nm=float(P["transverse_px"]) * px,
                                         transverse_rel=float(P["transverse_rel"]),
                                         agree_abs_um=float(P["agree_abs_nm"]) * 1e-3, agree_rel=float(P["agree_rel"]),
                                         bound_um=bound_um, sign=self.sign)
            tr.estimate("height_pair_um", ph.zE_um, ph.sigma_um, pair=label, valid=ph.valid, reason=ph.reason,
                        kind=ph.kind, zE_alpha_um=ph.zE_alpha_um, zE_beta_um=ph.zE_beta_um, dsin=list(ph.dsin),
                        shift_px=(np.asarray(feat.value) / px).tolist(), psr=feat.quality.get("psr"),
                        tilt_before_deg=np.degrees(t0).tolist(), tilt_after_deg=np.degrees(t1).tolist(),
                        transverse_nm=ph.transverse_nm, walk_rotation_deg=rot, walk_direction=how, sign=self.sign,
                        bound_um=bound_um, attempt=attempt)
            rec = dict(ph=ph, shift_nm=np.asarray(feat.value, float), cov_nm2=np.asarray(feat.cov, float), before=t0,
                       after=t1, applied_at=float(sum(self.applied)), label=label)
            if ph.valid:
                if how == "measured":                             # walk direction measured on the spot, for the run
                    self.K, self.K_status = K, "measured_on_spot"
                    tr.note("height: walk direction %.1f deg off the configuration; using the measured one" % rot)
                return rec
            if attempt < int(P["retries"]):
                tr.note("height %s pair rejected (%s); retry on a moved field" % (label, ph.reason))
                self._tilt(ctx, before, "height %s pair: undo tilt" % label)
                self._relocate(ctx, "height: new field for the %s pair" % label)
        return rec

    def _need(self, rec):
        if not rec["ph"].valid:
            raise HeightError("%s pair: %s" % (rec["label"], rec["ph"].reason))
        return rec["ph"]

    # ------------------------------------------------------------------------------------------------ run
    def run(self, ctx) -> StageResult:
        self.P = P = dict(DEFAULTS, **(ctx.params or {}))
        P["eye"] = dict(DEFAULTS["eye"], **(P.get("eye") or {}))
        self.cost = cost = Cost()
        t_start, b, tr, inst = time.time(), ctx.belief, ctx.tracer, ctx.instrument
        self.eye = ctx.eyes.get("image_shift_pairs") or ImageShiftEye(**P["eye"])
        self.K = im.K_stage_to_image(inst.config)
        self.K_status = inst.config.response("stage_xy", "image_shift_detector").status
        self.sign, self.applied, self.last_frame = 1.0, [], None
        self.tilt = (float(inst.read("stage_alpha")), float(inst.read("stage_beta")))
        tilt0, z0 = self.tilt, float(inst.read("stage_z"))
        self.z = z0
        d0, mag0 = im.defocus_nm(ctx), float(inst.read("magnification"))
        status, note, crit, out = "failed", "", {}, {}
        try:
            status, note, crit, out = self._measure(ctx)
        except CameraRefused as ex:
            note = "camera refused: %s" % ex.verdict.rule
            tr.note("height_pairs camera refused", reason=str(ex))
        except HeightError as ex:
            note = str(ex)
        except Exception as ex:                                   # e.g. a control the instrument refuses: undo, report
            note = "error: %r" % ex
            tr.note("height_pairs aborted: %r" % ex, tb=traceback.format_exc()[-1500:])
        finally:
            try:
                if status == "failed" and self.applied:
                    inst.apply(Action("stage_z", z0, reason="height_pairs failed: z as found"))
                self._tilt(ctx, tilt0, "height_pairs: stage tilt as found")
                if abs(im.defocus_nm(ctx) - d0) > 1e-6:
                    im.set_defocus_nm(ctx, d0, "height_pairs: defocus as found")
                if abs(float(inst.read("magnification")) - mag0) / mag0 > 0.01:
                    im.set_mag(ctx, mag0, "height_pairs: magnification as found")
            except Exception as ex:
                tr.note("height_pairs restore failed: %r" % ex)
                if status == "ok":
                    status, note = "degraded", note + "; restore failed"
        back = float(np.degrees(max(abs(self.tilt[0] - tilt0[0]), abs(self.tilt[1] - tilt0[1]))))
        crit["tilt_returned_deg"] = (back, 0.1, back <= 0.1)
        if status == "ok" and back > 0.1:
            status = "degraded"
        if status in ("ok", "degraded"):
            sig_um, total = float(out["sigma_um"]), float(sum(self.applied))
            if b.has("defocus_offset_nm"):                        # true defocus followed the z change (response)
                gain = float((inst.config.response("stage_z", "defocus").params or {}).get("gain_nm_per_unit", 1e9))
                b.set("defocus_offset_nm", b.get("defocus_offset_nm") - total * 1e-6 * gain, b.cov["defocus_offset_nm"],
                      cause="height_pairs (z moved by %.4f um)" % -total)
            else:
                s = float(np.hypot(sig_um * 1e3, float(P["eucentric_focus_sigma_nm"])))
                b.set("defocus_offset_nm", [0.0], [s ** 2], cause="height_pairs (eucentric height taken as focus)")
            b.set("z_error_um", [0.0], [sig_um ** 2], cause="height_pairs")
            b.notes["height_pairs"] = dict(status=status, corrections_um=list(self.applied), z_m=self.z,
                                           sigma_um=sig_um, verify_nm=out.get("verify_nm"),
                                           relief_nm=out.get("relief_nm"), sign=self.sign,
                                           walk_direction=self.K_status, K=np.asarray(self.K).tolist(),
                                           pairs=out.get("pairs"), frames=cost.n_frames)
            tr.estimate("height_pairs_summary", b.notes["height_pairs"], sig_um)
        cost.wall_s = time.time() - t_start
        return StageResult(status, b, cost, criteria=crit, note=note,
                           outcome={"frames": cost.n_frames, "corrections_um": list(self.applied)})

    def _measure(self, ctx):
        P, b, tr = self.P, ctx.belief, ctx.tracer
        im.set_mag(ctx, float(P["mag"]), "height_pairs")
        A = float(np.radians(P["amplitude_deg"]))
        ca, cb = (float(np.radians(v)) for v in P["centre_deg"])
        fine_b = float(P["fine_bound_um"])
        known = b.has("z_error_um") and float(abs(b.get("z_error_um")[0]) + 3.0 * b.sigma("z_error_um")[0]) <= fine_b
        coarse = str(P["coarse"]) == "always" or (str(P["coarse"]) == "auto" and not known)
        names = []
        if coarse:
            names += self._coarse(ctx)
        im.set_defocus_nm(ctx, float(P["defocus_fine_nm"]), "height_pairs: contrast defocus")
        fine = ver = verdict = None
        tol_um = float(P["verify_tol_nm"]) * 1e-3
        for attempt in range(int(P["repeats"]) + 1):
            fine = self._pair(ctx, "fine", (ca - A, cb - A), (ca + A, cb + A), fine_b)
            self._correct(ctx, self._need(fine).zE_um, fine_b, "fine pair")
            ver = self._pair(ctx, "verify", (ca + A, cb - A), (ca - A, cb + A), fine_b)
            v = self._need(ver)
            verdict, gain = hs.assess_move(fine["ph"].zE_um, v.zE_um, v.sigma_um, tol_um=tol_um)
            tr.estimate("height_move_gain", gain, None, verdict=verdict, before_um=fine["ph"].zE_um,
                        after_um=v.zE_um, attempt=attempt)
            names += ["fine", "verify"]
            last = attempt == int(P["repeats"])
            if verdict == "wrong_sign":
                self.sign = -self.sign
                self.K_status = "measured_on_spot"
                tr.note("height: the z move doubled the error: sign of the walk flipped for this run")
                self._correct(ctx, -v.zE_um, 2.6 * fine_b, "wrong sign undone")
                if last:
                    raise HeightError("walk sign was wrong and no repeat is left to confirm the corrected height")
                continue
            if abs(v.zE_um) <= float(P["repeat_above_nm"]) * 1e-3 or last:
                break
            self._correct(ctx, v.zE_um, fine_b, "verify pair (repeat follows)")
            self._relocate(ctx, "height: new field for the repeated fine and verify pairs")
        v = ver["ph"]
        if verdict != "ok" and abs(v.zE_um) > float(P["repeat_above_nm"]) * 1e-3:
            raise HeightError("verify pair %.1f nm after a fine correction of %.1f nm: %s" % (
                v.zE_um * 1e3, fine["ph"].zE_um * 1e3, verdict))
        # last correction: joint holder error + relief from the last fine and verify pairs, else the verify reading
        sig_um, relief = v.sigma_um, None
        j = None
        if P["joint"]:
            total = float(sum(self.applied))
            j = hs.joint_height(
                [dict(shift_nm=r["shift_nm"], cov_nm2=r["cov_nm2"], before=r["before"], after=r["after"],
                      z_after_um=total - r["applied_at"], weight=w)
                 for r, w in ((fine, 1.0), (ver, float(P["verify_weight"])))],
                self.K, max_cond=float(P["joint_max_cond"]), max_remainder_um=float(P["joint_max_remainder_nm"]) * 1e-3,
                max_relief_um=float(P["joint_max_relief_nm"]) * 1e-3, sign=self.sign)
            tr.estimate("height_joint_um", {"z_um": j.z_um, "relief_um": j.relief_um}, j.sigma_um, valid=j.valid,
                        reason=j.reason, cond=j.cond)
        last_um = j.z_um if (j is not None and j.valid) else v.zE_um
        if j is not None and j.valid:
            sig_um, relief = j.sigma_um, j.relief_um * 1e3
        else:                                                      # no relief estimate: the axes' disagreement bounds it
            sig_um = max(sig_um, abs(v.zE_alpha_um - v.zE_beta_um) / 2.0)
        if abs(last_um) >= float(P["min_correction_nm"]) * 1e-3:
            self._correct(ctx, last_um, fine_b, "joint remainder" if (j is not None and j.valid) else "verify pair")
            # this last move is not re-measured: what it leaves is judged by how the previous move performed
            left = abs(v.zE_um / fine["ph"].zE_um) if fine["ph"].zE_um else 1.0
            sig_um = max(sig_um, abs(last_um) * min(max(left, 0.02), 1.0))
        crit = {"verify_pair_nm": (abs(v.zE_um) * 1e3, float(P["verify_tol_nm"]), abs(v.zE_um) <= tol_um),
                "move_consistent": (verdict, "ok", verdict == "ok")}
        out = dict(verify_nm=v.zE_um * 1e3, relief_nm=relief, pairs=names)
        if P["final_check"]:
            chk = self._pair(ctx, "final", (ca - A, cb - A), (ca + A, cb + A), fine_b)
            c = self._need(chk)
            crit["final_check_nm"] = (abs(c.zE_um) * 1e3, float(P["verify_tol_nm"]), abs(c.zE_um) <= tol_um)
            out["final_check_nm"] = c.zE_um * 1e3
            sig_um = max(sig_um, abs(c.zE_um))
            names.append("final")
        out["sigma_um"] = max(sig_um, float(P["sigma_floor_nm"]) * 1e-3)
        ok = all(c[2] for c in crit.values())
        note = "verify %.1f nm, corrections %s um" % (v.zE_um * 1e3, ["%.4f" % c for c in self.applied])
        return ("ok" if ok else "degraded"), note, crit, out

    def _coarse(self, ctx):
        """Coarse pair, z move, and the check pair that also tests the sign of the walk."""
        P, tr = self.P, ctx.tracer
        a0, b0 = self.tilt
        im.set_defocus_nm(ctx, float(P["defocus_coarse_nm"]), "height_pairs: coarse pair")
        step = float(np.radians(P["coarse_step_deg"])) * float(P["coarse_scale_um"]) / (
            float(P["coarse_scale_um"]) + abs(self.z) * 1e6)
        co = self._pair(ctx, "coarse", (a0, b0), (a0 + step, b0), float(P["coarse_bound_um"]), align=True)
        c = self._need(co)
        self._correct(ctx, c.zE_um, float(P["coarse_bound_um"]), "coarse pair")
        names = ["coarse"]
        unverified = self.K_status not in VERIFIED
        if str(P["check"]) == "never" or (str(P["check"]) == "auto" and not unverified and abs(c.zE_um) < float(
                P["check_bound_um"])):
            return names
        im.set_defocus_nm(ctx, float(P["defocus_fine_nm"]), "height_pairs: contrast defocus")
        cstep, bound = float(np.radians(P["check_step_deg"])), float(P["check_bound_um"])
        if unverified and abs(c.zE_um) > 0:
            # a wrong sign leaves 2 |zE|: keep its walk inside the search range, and allow it in the bound
            fr = ctx.instrument.config.sampling_tables.get("image_field_const") or {}
            field_nm = float((fr.get("value") or {}).get("SA", 5.9e7)) / float(P["mag"])
            dsin_max = 0.8 * float(P["max_shift_frac"]) * field_nm / (2.0 * abs(c.zE_um) * 1e3)
            cstep = min(cstep, float(np.arcsin(min(dsin_max, 0.5))))
            bound = max(bound, 2.6 * abs(c.zE_um))
        a1 = self.tilt[0]
        ck = self._pair(ctx, "check", (a1, b0), (a1 - cstep, b0), bound)
        k = self._need(ck)
        verdict, gain = hs.assess_move(c.zE_um, k.zE_um, k.sigma_um, tol_um=float(P["fine_bound_um"]) / 2.0)
        tr.estimate("height_move_gain", gain, None, verdict=verdict, before_um=c.zE_um, after_um=k.zE_um, pair="check")
        names.append("check")
        if verdict == "wrong_sign":
            self.sign = -self.sign
            self.K_status = "measured_on_spot"
            tr.note("height: the coarse z move doubled the error: sign of the walk flipped for this run")
            self._correct(ctx, -k.zE_um, 2.6 * float(P["coarse_bound_um"]), "wrong sign undone")
        elif verdict == "ok":
            self.K_status = "measured_on_spot" if unverified else self.K_status
            self._correct(ctx, k.zE_um, bound, "check pair")
        else:
            raise HeightError("check pair %.3f um after a coarse correction of %.3f um: inconsistent" % (
                k.zE_um, c.zE_um))
        return names


STAGE_CLASS = HeightPairsStage
