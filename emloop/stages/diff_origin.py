"""Diffraction origin and beam-tilt null on the screen camera (opt-in: EMLOOP_DIFF_ORIGIN, see pipeline.yaml).

Physics: in diffraction the transmitted beam sits at c(L) = p / L + tau on the detector (camera length L). tau is
the tilt of the illumination against the optical axis (an angle, independent of L); p is a fixed offset of the
pattern on the detector plane. The stage records the transmitted beam at several camera lengths on the screen
camera (not logged, no beam stop, no dose question), fits the line, sets  beam tilt -= tau  and
diffraction shift -= p / response,  and verifies with a second set of frames. The responses of the two deflectors
come from the configuration and are corrected from the realised effect of each correction step.

Policy:
1. Save the state. Set the measuring illumination (params ``illumination``; an entry of null keeps the control as
   found). A slightly convergent beam makes the transmitted beam a disc several pixels wide, which the centroid
   needs; a parallel beam gives a spot below one pixel.
2. Diffraction mode, beam stop out. For each camera length: set it, read it back, one screen-camera frame; the
   exposure is shortened when the disc is saturated and lengthened when it is faint.
3. Fit (solvers.diffraction_origin). Not clean -> the extra camera lengths; rejected -> consensus over candidate
   discs; still nothing -> ``failed``.
4. Up to ``max_rounds``: correct, measure again (the search is confined to the detector centre first: after
   centring a diffracted spot can be the brightest), update the two responses from the realised change.
5. Accept when |tau| < ``tau_tol_mrad`` and the beam is within ``centre_tol_px`` of the detector centre at the
   working camera length. |tau| met but the centre not: ``degraded`` (the origin is still known and stored).
6. Restore imaging: projector mode, illumination and the imaging image shift as found. On ok / degraded the beam
   tilt stays at the null (it holds in imaging and diffraction); the diffraction shift is stored for the stages that
   go to diffraction later. ``failed`` leaves every control as found.

Belief: ``beam_tilt_residual_mrad`` (mean, cov; the key S4 writes), ``pattern_origin_mrad`` (transmitted-beam
position at the working camera length, detector mrad from the frame centre (n - 1) / 2, y up), notes
``beam_tilt_null_mrad`` and ``diff_origin`` (p, tau, sigmas, settings, responses, frames).
"""
from __future__ import annotations

import math
import time
import traceback

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageResult
from emloop.core.types import AcquisitionRequest, Action, FrameView, Sampling
from emloop.eyes.direct_beam import DirectBeamEye
from emloop.solvers import diffraction_origin as dos

from .common import acquire_safe

# Meaning, units and status of every number: emloop/configs/pipeline.yaml (opt_in.diff_origin). A test checks that
# the two key sets are the same.
DEFAULTS = dict(
    camera_lengths_m=[0.235, 0.59, 0.295], extra_camera_lengths_m=[0.73, 0.38], working_camera_length_m=0.295,
    size_px=512, exposure_s=0.025, exposure_retakes=2, faint_peak_counts=60.0,
    illumination={"c2_aperture": 50, "spot": 5, "intensity": 0.486},
    eye={"threshold_frac": 0.15, "window_mrad": 1.7, "min_weight": 10.0, "min_peak_counts": 20.0},
    near_axis_search_mrad=1.4, candidates=14,
    residual_good_mrad=0.025, residual_max_mrad=0.18, tau_max_mrad=8.0, margin_min_mm=0.2, p_max_mm=10.0,
    tau_tol_mrad=0.1, centre_tol_px=1.0, max_rounds=3,
    max_tilt_step_mrad=10.0, max_shift_step_nm=4000.0,
    correct_projector=True, projector_response="config", probe_shift_nm=400.0,
    sigma_floor_mrad=0.02,
)
ILLUMINATION_ORDER = ("c2_aperture", "spot", "intensity")
SAVE = ("projector_mode", "beam_stop", "c2_aperture", "spot", "intensity", "beam_shift", "beam_tilt", "image_shift")


class OriginError(RuntimeError):
    """The origin could not be measured (no transmitted beam found, or no consistent line)."""


def _pair(v):
    return (float(v[0]), float(v[1]))


class DiffOriginStage:
    name = "S0b_diff_origin"
    requires: frozenset = frozenset()
    provides = frozenset({"beam_tilt_residual_mrad", "pattern_origin_mrad"})

    # ------------------------------------------------------------------------------------------------ helpers
    def _set(self, ctx, control, value, why):
        return ctx.instrument.apply(Action(control, value, reason=why))

    def _read(self, ctx, control):
        try:
            return ctx.instrument.read(control)
        except Exception:
            return None

    def _detector(self, ctx):
        raw = (getattr(ctx.instrument.config, "raw", None) or {}).get("detectors", {}).get("flucam", {}) or {}
        return float(raw.get("acceptance_radius_frac", 1.0)), raw.get("saturation_counts")

    def _responses(self, ctx):
        """(T, status), (S or None, status): beam direction per deflector unit, detector mm per nm of diffraction
        shift, both from the configuration."""
        cfg = ctx.instrument.config
        rt = cfg.response("beam_tilt", "beam_direction")
        T = np.asarray((rt.params or {}).get("matrix", np.eye(2)), float)
        rs = cfg.response("image_shift", "direct_beam_screen_position")
        S = (rs.params or {}).get("matrix_mm_per_nm")
        return (T, rt.status), (None if S is None else np.asarray(S, float), rs.status)

    def _view(self, ctx, frame, L):
        """The frame as the eye sees it. The angular pixel size comes with the frame; when it does not (no metadata),
        from the configured screen width (sampling_tables.flucam_diffraction, labelled)."""
        n = int(np.asarray(frame.pixels).shape[-1])
        tab = (ctx.instrument.config.sampling_tables or {}).get("flucam_diffraction") or {}
        rule = float(tab["screen_width_mm"]) / (L * n) if tab.get("screen_width_mm") else None
        px = float(frame.sampling.pixel)
        if not (math.isfinite(px) and px > 0):
            if rule is None:
                raise OriginError("frame without angular pixel size and no screen width in the configuration")
            ctx.tracer.note("diff_origin: no pixel size with the frame; using the configured screen width",
                            mrad_per_px=rule, status=tab.get("status"))
            return FrameView(frame.id, frame.pixels, Sampling("diffraction", rule, status=str(tab.get("status", "unknown")))), rule
        return frame.view(), rule

    def _observe(self, ctx, L, expected, tag):
        """One transmitted-beam observation at the current camera length (exposure adapted on saturation)."""
        P, tr = self.P, ctx.tracer
        acc, sat = self._detector(ctx)
        det = ctx.instrument.config.detectors.get("flucam")
        lo, hi = getattr(det, "exposure_range_s", None) or (1e-3, 10.0)
        hints = {"acceptance_radius_frac": acc, "saturation_counts": sat}
        feat = view = None
        for k in range(int(P["exposure_retakes"]) + 1):
            f = acquire_safe(ctx, AcquisitionRequest("flucam", int(P["size_px"]), float(self.exposure),
                                                     purpose="%s L=%.3f m" % (tag, L)))
            self.cost.add_frame("flucam", f.t_acquire[1] - f.t_acquire[0])
            view, rule = self._view(ctx, f, L)
            feat = None
            if expected is not None:                              # confined search first, whole field if it fails
                feat = self.eye.observe([view], hints=dict(hints, direct_beam_position=np.asarray(expected, float),
                                                           search_radius_mrad=float(P["near_axis_search_mrad"])))[0]
            if feat is None or not feat.valid:
                feat = self.eye.observe([view], hints=hints)[0]
            q = feat.quality
            tr.feature(feat, purpose=tag, camera_length_m=L, exposure_s=self.exposure, pixel_rule_mrad=rule)
            if q.get("saturated_px", 0) > 0 and self.exposure > lo * 1.01:
                self.exposure = max(lo, self.exposure * 0.25)
            elif q.get("peak_counts", 0.0) - q.get("background", 0.0) < float(P["faint_peak_counts"]) \
                    and self.exposure < hi * 0.99:
                self.exposure = min(hi, self.exposure * 4.0)
            else:
                break
        acc_r = float(feat.quality.get("field_radius_mrad", math.nan))
        return dict(L=L, feat=feat, view=view, px=float(view.sampling.pixel), field_radius_mrad=acc_r)

    def _measure(self, ctx, lengths, expected, tag, seen=None):
        obs = list(seen or [])
        have = {round(o["L"], 4) for o in obs}
        for want in lengths:
            if ctx.deadline is not None and time.time() > ctx.deadline:
                raise OriginError("stage deadline reached")
            rb = self._set(ctx, "camera_length", float(want), "%s: camera length" % tag)
            L = float((rb or {}).get("camera_length") or ctx.instrument.read("camera_length"))
            if round(L, 4) in have:                               # the column has no such length: nearest was taken
                continue
            have.add(round(L, 4))
            obs.append(self._observe(ctx, L, expected, tag))
        return obs

    def _fit(self, obs):
        good = [o for o in obs if o["feat"].valid]
        if len(good) < 2:
            raise OriginError("transmitted beam found in %d of %d frames" % (len(good), len(obs)))
        sig = [float(np.max(o["feat"].sigma)) for o in good]
        fit = dos.fit_origin([o["L"] for o in good], [o["feat"].value for o in good], sig,
                             sigma_floor_mrad=float(self.P["sigma_floor_mrad"]) / 4.0)
        return fit, good

    def _origin(self, ctx, expected, tag, extend=True):
        """Measure and fit: base lengths, then the extra ones (``extend``: also when the fit is usable but not clean;
        otherwise only when it is rejected), then the consensus over candidate discs."""
        P, tr = self.P, ctx.tracer
        kw = dict(window_mrad=float(P["eye"].get("window_mrad", 1.7)), residual_good_mrad=P["residual_good_mrad"],
                  residual_max_mrad=P["residual_max_mrad"], tau_max_mrad=P["tau_max_mrad"],
                  margin_min_mm=P["margin_min_mm"], p_max_mm=P["p_max_mm"])
        obs = self._measure(ctx, P["camera_lengths_m"], expected, tag)
        fit = verdict = None
        for extra in (None, list(P["extra_camera_lengths_m"] or [])):
            if extra is not None:
                if not extra or not (extend or verdict["decision"] == "reject"):
                    break
                tr.note("%s: fit not clean (%s); adding camera lengths %s" % (tag, verdict and verdict["reasons"], extra))
                obs = self._measure(ctx, extra, expected, tag, seen=obs)
                self._set(ctx, "camera_length", float(P["working_camera_length_m"]), "%s: working camera length" % tag)
            try:
                fit, good = self._fit(obs)
            except (OriginError, ValueError) as ex:
                fit, verdict = None, {"decision": "reject", "reasons": [str(ex)], "margin_mm": None}
                continue
            verdict = dos.assess(fit, [o["field_radius_mrad"] for o in good], **kw)
            if verdict["decision"] == "accept":
                break
        if verdict["decision"] == "reject":
            if len(obs) < 4:                                      # a consensus needs the beam in four frames
                raise OriginError("no consistent origin: %s" % "; ".join(verdict["reasons"]))
            acc, _ = self._detector(ctx)
            cands = [np.asarray(self.eye.observe([o["view"]], hints={"candidates": int(P["candidates"]),
                                                                    "acceptance_radius_frac": acc})[1].value)
                     for o in obs]
            fit, info = dos.consensus_fit([o["L"] for o in obs], cands, p_max_mm=P["p_max_mm"],
                                          tau_max_mrad=P["tau_max_mrad"])
            tr.note("%s: line fit rejected (%s); consensus over candidate discs: %s" % (
                tag, verdict["reasons"], "found" if fit is not None else info["reason"]), **info)
            if fit is None:
                raise OriginError("no consistent origin: %s; %s" % ("; ".join(verdict["reasons"]), info["reason"]))
            verdict = dict(dos.assess(fit, None, **kw), consensus=True)
        px_w = min(obs, key=lambda o: abs(o["L"] - float(P["working_camera_length_m"])))
        tr.estimate("diffraction_origin_fit", {"p_mm": fit.p_mm.tolist(), "tau_mrad": fit.tau_mrad.tolist()},
                    {"p_mm": fit.sigma_p_mm.tolist(), "tau_mrad": fit.sigma_tau_mrad.tolist()}, tag=tag,
                    lengths_m=fit.lengths_m.tolist(), residual_mrad=fit.residual_mrad.tolist(), method=fit.method,
                    decision=verdict["decision"], reasons=verdict["reasons"], margin_mm=verdict["margin_mm"],
                    exposure_s=self.exposure)
        return fit, verdict, px_w["px"] * px_w["L"] / float(P["working_camera_length_m"])

    def _probe_projector(self, ctx, fit, ds_nm):
        """Projector response measured with one diffraction-shift step (one frame at the working camera length)."""
        P = self.P
        Lw, d = float(P["working_camera_length_m"]), float(P["probe_shift_nm"])
        self._set(ctx, "camera_length", Lw, "diff_origin: projector response probe")
        step = np.array([d, 0.0])
        self._set(ctx, "image_shift", _pair((ds_nm + step) * 1e-9), "diff_origin: probe step of the diffraction shift")
        o = self._observe(ctx, Lw, None, "diff_origin response probe")
        self._set(ctx, "image_shift", _pair(ds_nm * 1e-9), "diff_origin: probe step back")
        if not o["feat"].valid:
            raise OriginError("transmitted beam lost on the projector response probe")
        dp = (np.asarray(o["feat"].value, float) - fit.origin_mrad(o["L"])) * o["L"]        # mm on the detector
        S, gain, rot = dos.realised_response(np.eye(2), step, dp, gain_range=(1e-5, 1.0))
        ctx.tracer.estimate("projector_response_mm_per_nm", None if S is None else S.tolist(), None,
                            status="measured_on_spot", mm_per_nm=gain, rotation_deg=rot, probe_nm=d)
        if S is None:
            raise OriginError("projector response probe: no usable response (%.3g mm per nm)" % gain)
        return S

    # ------------------------------------------------------------------------------------------------ run
    def run(self, ctx) -> StageResult:
        self.P = P = dict(DEFAULTS, **(ctx.params or {}))
        P["eye"] = dict(DEFAULTS["eye"], **(P.get("eye") or {}))
        self.cost = cost = Cost()
        self.eye = ctx.eyes.get("direct_beam") or DirectBeamEye(**P["eye"])
        self.exposure = float(P["exposure_s"])
        t0, b, tr = time.time(), ctx.belief, ctx.tracer
        saved = {c: self._read(ctx, c) for c in SAVE if c in ctx.instrument.config.controls}
        self.changed, self.ds_found = set(), None
        status, note, crit, out = "failed", "", {}, {}
        try:
            status, note, crit, out = self._align(ctx, saved)
        except CameraRefused as ex:
            note = "camera refused: %s" % ex.verdict.rule
            tr.note("diff_origin camera refused", reason=str(ex))
        except OriginError as ex:
            note = str(ex)
        except Exception as ex:                                   # e.g. a control the instrument refuses: undo, report
            note = "error: %r" % ex
            tr.note("diff_origin aborted: %r" % ex, tb=traceback.format_exc()[-1500:])
        finally:
            try:
                self._restore(ctx, saved, keep_null=status in ("ok", "degraded"))
            except Exception as ex:                               # the supervisor forces safe imaging afterwards
                tr.note("diff_origin restore failed: %r" % ex)
                if status != "failed":
                    status, note = "degraded", (note + "; restore failed").strip("; ")
        if status in ("ok", "degraded"):
            fit, Lw = out["fit"], float(P["working_camera_length_m"])
            floor = float(P["sigma_floor_mrad"])
            st = np.maximum(fit.sigma_tau_mrad, floor)
            b.set("beam_tilt_residual_mrad", fit.tau_mrad, st ** 2, cause="diff_origin null")
            b.set("pattern_origin_mrad", fit.origin_mrad(Lw), fit.origin_cov(Lw) + np.eye(2) * floor ** 2,
                  cause="diff_origin (transmitted beam at the working camera length)")
            b.notes["beam_tilt_null_mrad"] = out["beam_tilt_mrad"]
            b.notes["diff_origin"] = dict(
                status=status, camera_length_m=Lw, p_mm=fit.p_mm.tolist(), tau_mrad=fit.tau_mrad.tolist(),
                sigma_p_mm=fit.sigma_p_mm.tolist(), sigma_tau_mrad=st.tolist(), mrad_per_px=out["px_w"],
                origin_convention="detector mrad from the frame centre (n-1)/2, x right, y up; c(L) = p/L + tau",
                origin_valid_with="diffraction_shift_nm applied in diffraction mode (the imaging image shift is "
                                  "restored at the end of the stage); with the shift as found the offset is initial_p_mm",
                initial_tau_mrad=out["tau0"], initial_p_mm=out["p0"], beam_tilt_mrad=out["beam_tilt_mrad"],
                diffraction_shift_nm=out["diffraction_shift_nm"], rounds=out["rounds"],
                T=out["T"], S_mm_per_nm=out["S"], responses=out["responses"], flucam_frames=cost.n_frames)
            tr.estimate("beam_tilt_residual_mrad", fit.tau_mrad.tolist(), st.tolist(), source="diff_origin",
                        initial_tau_mrad=out["tau0"], initial_p_mm=out["p0"], centre_px=out["centre_px"],
                        beam_tilt_mrad=out["beam_tilt_mrad"], diffraction_shift_nm=out["diffraction_shift_nm"],
                        rounds=out["rounds"], frames=cost.n_frames)
        cost.wall_s = time.time() - t0
        return StageResult(status, b, cost, criteria=crit, note=note,
                           outcome={"rounds": out.get("rounds", 0), "frames": cost.n_frames})

    def _align(self, ctx, saved):
        P, tr, inst = self.P, ctx.tracer, ctx.instrument
        Lw = float(P["working_camera_length_m"])
        for c in ILLUMINATION_ORDER:                              # measuring illumination (null = as found)
            v = (P.get("illumination") or {}).get(c)
            if v is not None and c in inst.config.controls and saved.get(c) != v:
                self._set(ctx, c, v, "diff_origin: measuring illumination")
                self.changed.add(c)
        if saved.get("beam_stop") == "inserted":
            self._set(ctx, "beam_stop", "retracted", "diff_origin: transmitted beam must be visible")
            self.changed.add("beam_stop")
        if saved.get("projector_mode") != "diffraction":
            self._set(ctx, "projector_mode", "diffraction", "diff_origin: diffraction")
            self.changed.add("projector_mode")
        ds = np.asarray(inst.read("image_shift"), float) * 1e9   # diffraction shift as found in diffraction mode (nm)
        self.ds_found = ds.copy()
        bt = np.asarray(inst.read("beam_tilt"), float) * 1e3
        (T, T_status), (S, S_status) = self._responses(ctx)
        resp = {"beam_tilt": T_status, "diffraction_shift": S_status}

        fit, verdict, px_w = self._origin(ctx, None, "diff_origin measure")
        tau0, p0 = fit.tau_mrad.tolist(), fit.p_mm.tolist()
        if P["correct_projector"] and (S is None or str(P["projector_response"]) == "measure"):
            S = self._probe_projector(ctx, fit, ds)
            resp["diffraction_shift"] = "measured_on_spot"
        rounds = 0
        v = dos.verify(fit, Lw, px_w, tau_tol_mrad=P["tau_tol_mrad"], centre_tol_px=P["centre_tol_px"])
        while not v["ok"] and rounds < int(P["max_rounds"]):
            corr = dos.propose_correction(fit, bt, ds, T, S if P["correct_projector"] else None,
                                          max_tilt_step_mrad=P["max_tilt_step_mrad"],
                                          max_shift_step_nm=P["max_shift_step_nm"])
            rounds += 1
            tr.estimate("diff_origin_correction", {"d_beam_tilt_mrad": corr.d_tilt_mrad.tolist(),
                                                   "d_diffraction_shift_nm": corr.d_shift_nm.tolist()},
                        {"tau_mrad": corr.expected_tau_sigma_mrad, "p_mm": corr.expected_p_sigma_mm},
                        round=rounds, clipped=corr.clipped, note="sigma = residual expected after the step")
            self._set(ctx, "beam_tilt", _pair(corr.beam_tilt_mrad * 1e-3), "diff_origin: beam tilt -= tau (round %d)" % rounds)
            self.changed.add("beam_tilt")
            if np.hypot(*corr.d_shift_nm) > 0:
                self._set(ctx, "image_shift", _pair(corr.diffraction_shift_nm * 1e-9),
                          "diff_origin: diffraction shift -= p (round %d)" % rounds)
                self.changed.add("diffraction_shift")
            new, verdict, px_w = self._origin(ctx, np.zeros(2), "diff_origin verify %d" % rounds, extend=False)
            # responses from the realised change of this step (measured on the spot)
            Tn, g, rot = dos.realised_response(T, corr.d_tilt_mrad, new.tau_mrad - fit.tau_mrad, min_applied=0.3)
            if np.isfinite(g):
                tr.estimate("beam_tilt_response_realised", g, None, rotation_deg=rot, used=Tn is not None, round=rounds)
            if Tn is not None:
                T, resp["beam_tilt"] = Tn, "measured_on_spot"
            if S is not None:
                Sn, g, rot = dos.realised_response(S, corr.d_shift_nm, new.p_mm - fit.p_mm, min_applied=100.0)
                if np.isfinite(g):
                    tr.estimate("diffraction_shift_response_realised", g, None, rotation_deg=rot, used=Sn is not None,
                                round=rounds)
                if Sn is not None:
                    S, resp["diffraction_shift"] = Sn, "measured_on_spot"
            fit, bt, ds = new, corr.beam_tilt_mrad, corr.diffraction_shift_nm
            v = dos.verify(fit, Lw, px_w, tau_tol_mrad=P["tau_tol_mrad"], centre_tol_px=P["centre_tol_px"])
        crit = dict(v["criteria"])
        crit["fit_residual_mrad"] = (fit.max_residual_mrad, float(P["residual_max_mrad"]),
                                     fit.max_residual_mrad <= float(P["residual_max_mrad"]))
        out = dict(fit=fit, tau0=tau0, p0=p0, rounds=rounds, px_w=px_w, centre_px=v["centre_px"],
                   beam_tilt_mrad=bt.tolist(), diffraction_shift_nm=ds.tolist(), T=np.asarray(T).tolist(),
                   S=None if S is None else np.asarray(S).tolist(), responses=resp)
        note = "tau %.3f mrad (was %.2f), beam %.2f px from the centre, %d round(s)" % (
            v["tau_mrad"], float(np.hypot(*tau0)), v["centre_px"], rounds)
        if v["ok"]:
            status = "ok" if verdict["decision"] == "accept" else "degraded"
        elif crit["residual_tilt_mrad"][2]:
            status = "degraded"                                   # tilt nulled, pattern not centred: origin still known
        else:
            status = "failed"
        return status, note, crit, out

    def _restore(self, ctx, saved, keep_null: bool):
        """Imaging state as found. ``keep_null``: the beam-tilt null stays; otherwise every control goes back."""
        why = "diff_origin: restore"
        if not keep_null:
            if "diffraction_shift" in self.changed and self.ds_found is not None:
                self._set(ctx, "image_shift", _pair(self.ds_found * 1e-9), why + " diffraction shift as found")
            if "beam_tilt" in self.changed and saved.get("beam_tilt") is not None:
                self._set(ctx, "beam_tilt", _pair(saved["beam_tilt"]), why + " beam tilt as found")
        if "projector_mode" in self.changed:
            self._set(ctx, "projector_mode", saved.get("projector_mode") or "imaging", why)
        ish = saved.get("image_shift")
        if ish is not None and "diffraction_shift" in self.changed and "projector_mode" in self.changed:
            cur = self._read(ctx, "image_shift")
            if cur is None or _pair(cur) != _pair(ish):           # the imaging image shift is not the diffraction shift
                self._set(ctx, "image_shift", _pair(ish), why + " imaging image shift")
        for c in ("beam_stop",) + tuple(reversed(ILLUMINATION_ORDER)):
            if c in self.changed and saved.get(c) is not None:
                self._set(ctx, c, saved[c], why)
        ctx.belief.notes["diff_ready"] = False


STAGE_CLASS = DiffOriginStage
