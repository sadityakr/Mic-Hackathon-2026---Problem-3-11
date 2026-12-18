"""Orientation by a sparse stage-tilt diffraction survey (opt-in S6 route ``tilt_index``; EMLOOP_ORIENTATION).

Physics: a nano-probe diffraction pattern shows the reflections that are excited at the current specimen tilt. With
the stage readback each spot is a reciprocal vector in the specimen frame, so a handful of views far apart on a
circle of stage tilts place the reflections in 3D; the lattice is matched, every spot is fitted in its view and the
pole of the nearest low-index zone follows (``solvers.tilt_index``). The stage then tilts to that pole.

Policy (every frame through the camera guard; patterns on the unlogged screen camera, no beam stop):
1. The particle is where the centring stage left it (``recentre_before`` repeats S3's loop first; off: the stage
   before has just centred it, and the tracking of step 3 takes up a small error). Condensed probe on it, radius by the
   object size: from the configured radius law (``probe_setup: law``; disc found at a wide field, stigmated,
   radius set and corrected from the measured disc, placed by beam shift), else the scanned disc set-up of the
   beam-rocking route (``BayesRockStage``); never its pivot calibration (the beam is not tilted here).
2. Pattern axis (``pattern_axis: compensate``): the diffraction shift of the origin stage is applied on entering
   diffraction and the beam shift is changed by the configured response image_shift -> beam_position, so that the
   illuminated point stays on the particle. No disc image is taken at the diffraction shift: live, a disc placed in
   such an image sat about 23 nm from the point that diffracts. Without the response (``transition``) the view is
   moved to the diffraction shift in imaging, the displacement measured and the particle re-centred there.
   A short frame checks the transmitted beam against the pattern origin of the origin stage (belief
   ``pattern_origin_mrad``); without a stored origin, or when the two disagree, the measured position is the origin.
3. Survey: views of ``tilt_survey.SurveyPlan`` by stage tilt (READBACK recorded), one pattern per view, the radial
   spot eye with the origin as a feature, ``TiltIndexSolver.add_view`` / ``solve``; the set grows while the solver
   asks for more views and the view and time budgets allow. Probe tracking (``track``): every few views four
   patterns with the probe stepped to either side along x and y; the probe moves towards the peak of the summed
   spot counts, so a drifting object stays illuminated without leaving diffraction. Exposure step-up once when the
   first set shows (almost) nothing. Signal loss: several empty views in a row -> back to the view with the most
   spots; spots still there -> go on; gone -> re-centre and re-place the probe once and start the survey again;
   else stop. Optional (``drift_lead``, off): a second look at the particle after the probe set-up gives a drift
   velocity that the probe follows.
4. Move rule. ``verified`` (the solver's "projection verified") -> approach the pole. Not verified when the budgets
   are used up: move only if the position fit passed its acceptance rules, the result is not ambiguous and
   ``move_unverified`` allows it (reported ``degraded``). Otherwise the stage goes back to its entry tilt and ends
   ``failed`` with ``outcome.moves == 0`` (the supervisor's recovery rule may then take another particle).
5. Approach (``zone_planner.approach_plan`` / ``correction``), readback check, one pattern on the pole (how many
   spots the fitted lattice explains there), imaging state restored, particle re-centred for the later stages.

Belief: ``crystal_R``, ``zone_target_deg``; notes ``zone_uvw``, ``phase``, ``orientation_method``, the ``s6_*``
notes the later stages read, the target latch, ``tilt_index`` (report).
"""
from __future__ import annotations

import dataclasses
import math
import time
import traceback

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageContext, StageResult
from emloop.core.types import Action
from emloop.eyes import direct_beam as beam_eye
from emloop.eyes.image_shift import ImageShiftEye
from emloop.eyes import spots_radial
from emloop.solvers import scattering_lobato
from emloop.solvers import tilt_index as ti
from emloop.solvers import tilt_survey as ts
from emloop.solvers import zone_planner as zp

from . import bayes_rock as br
from . import imaging as im
from .centre import centre_loop

# Meaning, units and status of every number: emloop/configs/pipeline.yaml (orientation_routes.tilt_index). A test
# checks that the two key sets are the same. Numbers of the eye, the survey circle and the indexing:
# emloop/configs/tilt_index.yaml.
DEFAULTS = dict(
    phase_library=None,
    # probe (imaging, screen camera)
    spot=5, c2_aperture_um=50, probe_radius_nm=23.0, probe_radius_small_nm=17.0, small_object_below_nm=20.0,
    probe_radius_tol_nm=5.0, disc_radius_range_nm=(10.0, 40.0), disc_radius_min_nm=6.5,
    disc_mag=59000.0, place_mag=150000.0, min_place_mag=35000.0, pivot_calibrate=False, stig_correct=True,
    recentre_before=False, recentre_after=True, pattern_axis="compensate",
    drift_lead=False, drift_decay_s=120.0, drift_max_nm_s=0.8, drift_max_lead_nm=40.0, drift_min_baseline_s=6.0,
    drift_min_nm_s=0.05,
    track=True, track_step_nm=15.0, track_every_views=5, track_min_spots=2, track_max_nm=12.0, track_gain=0.5,
    probe_setup="law", law_search_mags=(9500.0, 4000.0, 2000.0), law_find_radius_nm=260.0, law_stig_offset=0.03,
    law_radius_tol_nm=2.0, law_radius_iters=2,
    axis_mag=21500.0, axis_defocus_nm=-20000.0, axis_size_px=512, axis_max_shift_frac=0.34,
    axis_field_radius_frac=0.47, axis_eye={"up": 20, "psr_min": 7.0, "ratio_min": 1.25},
    # patterns
    camera_length_m=0.295, pattern_size_px=512, exposure_s=2.0, exposure_step_up_s=6.0, step_up_below_spots=4,
    beam_check_exposure_s=0.025, beam_check_tol_px=1.0,
    # survey
    survey_radius_rad=None, max_views=32, solve_from_views=8, anchor_tol_mrad=0.25, anchor_min_spots=3,
    empty_limit_no_anchor=6, empty_limit=3, empty_limit_confirmed=8, max_recoveries=1, final_repeat=1,
    # budgets
    stage_max_s=200.0, view_reserve_s=25.0, min_left_for_setup_s=60.0,
    # move
    move_unverified=True, unverified_max_sigma_mrad=3.0, max_tilt_deg=24.0, pre_deg=0.3, approach_sign=(1, 1),
    approach_tol_mrad=0.2, pole_check=True, pole_match_mrad=0.15,
    restore=True,
)
REASONS = (("NO_DIFFRACTION", "no diffraction"), ("TARGET_LOST", "target lost"), ("NOT_SEEN", "not seen"),
           ("NOT_INDEXED", "not indexed"), ("DISC", "disc"), ("TIME", "time"), ("REFUSED", "refused"),
           ("AMBIGUOUS", "ambiguous"), ("READBACK", "readback"))


class TiltIndexStage(br.BayesRockStage):
    """Shares the imaging-side helpers of the beam-rocking route (re-centring, condensed disc, placement, restore);
    the measurement itself (stage-tilt survey + 3D indexing) is this module's own."""
    name = "S6_orientation"
    requires: frozenset = frozenset()
    provides = frozenset({"crystal_R", "zone_target"})

    # ------------------------------------------------------------------------------------------------ helpers
    def _tilt_now(self, ctx):
        return br._deg(ctx.instrument.read("stage_alpha")), br._deg(ctx.instrument.read("stage_beta"))

    def _goto(self, ctx, a_t, b_t, why, label=None):
        """Stage tilt to (a_t, b_t) deg in a straight line with bounded steps; the final command is repeated while
        the readback is outside the tolerance. Returns the READBACK (deg)."""
        a, b = self._tilt_now(ctx)
        tol = float(self.survey.readback_tol_mrad)
        for (ma, mb) in ts.move_path(a, b, a_t, b_t, float(self.survey.max_step_rad)):
            a, b = self._move(ctx, ma, mb, why)
        for _ in range(int(self.P["final_repeat"])):
            if math.hypot(math.radians(a - a_t), math.radians(b - b_t)) * 1e3 <= tol:
                break
            a, b = self._move(ctx, a_t, b_t, why + " (repeat)")
        if label:
            self.report["tilt_log"].append([str(label), float(a), float(b)])
        return a, b

    def _phases(self, ctx):
        """Candidate lattices: the priors' phases (in their listed order) when priors are on, else the library."""
        lib = list(self.P.get("phase_library") or ())
        pri = ctx.priors if isinstance(ctx.priors, dict) else None
        listed = [p for p in (pri.get("phases") or []) if p in lib] if pri else []
        dropped = [p for p in (pri.get("phases") or []) if p not in lib] if pri else []
        if dropped:
            ctx.tracer.note("tilt_index: prior phases without a lattice table dropped", phases=dropped)
        names = listed or lib
        tab = self.cfg.get("phase_table") or {}
        kw = {}
        if tab.get("v_min_volt") is not None:
            kw["v_min"] = float(tab["v_min_volt"])
        if tab.get("n_max") is not None:
            kw["n_max"] = int(tab["n_max"])
        return [scattering_lobato.build_phase_lobato(n, **kw) for n in names], bool(listed)

    def _probe_radius(self, ctx) -> float:
        P, notes = self.P, ctx.belief.notes
        size = notes.get("latched_size_nm") or notes.get("target_size_nm")
        small = size is not None and float(size) < float(P["small_object_below_nm"])
        return float(P["probe_radius_small_nm"] if small else P["probe_radius_nm"])

    def _shift_view(self, ctx, target_m, why):
        """Image-shift deflector to ``target_m`` in imaging. Returns the scene displacement it caused (detector nm,
        measured by registering a frame before against a frame after), zeros when nothing changes, None when the
        registration is not valid. From here on ``target_m`` is the image shift the stage restores."""
        P, inst, tr = self.P, ctx.instrument, ctx.tracer
        cur = np.asarray(inst.read("image_shift"), float)
        tgt = np.asarray(target_m, float)
        self.saved["image_shift"] = (float(tgt[0]), float(tgt[1]))
        if float(np.hypot(*(cur - tgt))) < 1e-10:
            return np.zeros(2)
        self._imaging_as_found(ctx, why)
        d0 = im.defocus_nm(ctx)
        im.set_mag(ctx, float(P["axis_mag"]), why)
        im.set_defocus_nm(ctx, d0 + float(P["axis_defocus_nm"]), "%s: contrast offset" % why)
        try:
            f0 = im.grab(ctx, self.cost, "%s: before" % why, int(P["axis_size_px"]))
            inst.apply(Action("image_shift", (float(tgt[0]), float(tgt[1])), reason=why))
            f1 = im.grab(ctx, self.cost, "%s: after" % why, int(P["axis_size_px"]))
        finally:
            im.set_defocus_nm(ctx, d0, "%s: restore defocus" % why)
        px, n = float(f0.sampling.pixel), int(np.asarray(f0.pixels).shape[-1])
        feat = ImageShiftEye(**dict(P["axis_eye"])).observe([f0.view(), f1.view()], hints={
            "field_radius_frac": float(P["axis_field_radius_frac"]), "max_shift_nm": float(P["axis_max_shift_frac"]) * n * px})[0]
        tr.feature(feat, purpose=why)
        d = np.asarray(feat.value, float) if feat.valid else None
        tr.estimate("tilt_index_axis_shift_nm", None if d is None else d.tolist(), None if d is None else feat.sigma.tolist(),
                    valid=bool(feat.valid), image_shift_from_nm=(cur * 1e9).tolist(), image_shift_to_nm=(tgt * 1e9).tolist(),
                    status="measured_on_spot", why=why)
        self.report.setdefault("axis", []).append({"why": why, "shift_nm": None if d is None else d.tolist(),
                                                   "to_nm": (tgt * 1e9).tolist()})
        return d

    def _leave_pattern_axis(self, ctx):
        """Back to the imaging image shift (measured scene displacement, or zeros when nothing was changed)."""
        if not self.on_pattern_axis:
            return np.zeros(2)
        self.on_pattern_axis = False
        return self._shift_view(ctx, self.is_imaging, "tilt_index: back to the imaging image shift")

    def _centre_after_shift(self, ctx, d, why):
        """Re-centre the particle after a view change of ``d`` nm (None: unknown, the whole ladder searches)."""
        if d is None:
            return self._recentre(ctx, why, allow_ladder=True, expect_sigma_nm=150.0)
        if float(np.hypot(*d)) < 1e-6:
            return self._recentre(ctx, why)
        return self._recentre(ctx, why, guess_nm=(float(d[0]), float(d[1])), expect_sigma_nm=15.0, allow_ladder=True)

    # ---------------------------------------------------------------------------- pattern axis by compensation
    def _axis_comp(self, ctx, ds_nm):
        """Beam shift (m) that keeps the illuminated point when the image-shift deflector goes from the imaging
        value to the diffraction shift ``ds_nm``: the configured response image_shift -> beam_position. None when
        the configuration does not hold one."""
        r = ctx.instrument.config.response("image_shift", "beam_position")
        par = r.params or {}
        if par.get("gain") is None or par.get("rot_deg") is None:
            return None
        th = math.radians(float(par["rot_deg"]))
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        d = np.asarray(ds_nm, float) - np.asarray(self.is_imaging, float) * 1e9
        return float(par["gain"]) * (R @ d) * 1e-9

    def _axis_off(self, ctx, why):
        if getattr(self, "axis_comp_on", False):
            self.axis_comp_on = False
            self._set(ctx, "image_shift", tuple(self.is_imaging), why + " (imaging image shift)")

    def _imaging_as_found(self, ctx, why):
        self._axis_off(ctx, why)
        super()._imaging_as_found(ctx, why)

    def _condensed(self, ctx, why):
        self._axis_off(ctx, why)
        super()._condensed(ctx, why)

    def _beam_shift_now(self):
        bs = self.bs0 + (self.comp if getattr(self, "axis_comp_on", False) else 0.0)
        return float(bs[0]), float(bs[1])

    def _diffraction(self, ctx):
        if self.comp is not None and not self.axis_comp_on:
            self.axis_comp_on = True
            self._set(ctx, "image_shift", tuple(float(v) * 1e-9 for v in self.ds_nm), "tilt_index: diffraction shift")
            self._set(ctx, "beam_shift", self._beam_shift_now(),
                      "tilt_index: beam shift keeps the illuminated point (configured response)")
        super()._diffraction(ctx)

    def _look(self, ctx, guess_nm, why):
        """Where the particle is now (detector nm, particle-eye frame): one frame at the last re-centring rung, no
        stage move. None when the eye does not confirm it."""
        ladder, size_px = self._recentre_ladder(ctx)
        mag, dfo, win, _ = ladder[-1]
        self._imaging_as_found(ctx, why)
        out = centre_loop(ctx, self.cost, mag, dfo, win, 1e9, 0, tuple(float(v) for v in guess_nm), size_px,
                          "tilt_index position check", expect_sigma_nm=10.0)
        if out.get("offset_nm") is None or "reason" in out:
            return None
        return np.asarray(out["offset_nm"], float)

    def _drift_from(self, ctx, off_a, t_a):
        """Second look at the particle after the probe set-up: its velocity (nm/s) from the two positions, and the
        new reference (position, time) for the lead. Returns the position now, or None (no lead)."""
        P, tr = self.P, ctx.tracer
        off_b = self._look(ctx, off_a, "tilt_index: drift measurement")
        t_b = time.time()
        if off_b is None:
            tr.note("tilt_index: particle not confirmed in the drift frame; no drift lead")
            return None
        dt = t_b - t_a
        v = (off_b - np.asarray(off_a, float)) / dt if dt >= float(P["drift_min_baseline_s"]) else np.zeros(2)
        speed, cap = float(np.hypot(*v)), float(P["drift_max_nm_s"])
        if speed > cap:
            v = v * cap / speed
        if speed < float(P["drift_min_nm_s"]):
            v = np.zeros(2)
        self.drift = {"v_nm_s": v, "t_ref": t_b, "pos_nm": off_b}
        tr.estimate("tilt_index_drift", {"v_nm_s": v.tolist(), "measured_nm_s": speed, "baseline_s": dt,
                                         "from_nm": np.asarray(off_a, float).tolist(), "to_nm": off_b.tolist()}, None)
        self.report["drift"] = {"v_nm_s": v.tolist(), "baseline_s": dt, "measured_nm_s": speed}
        ctx.belief.notes["drift_nm_s"] = {"v": v.tolist(), "t_s": t_b, "decay_s": P.get("drift_decay_s")}
        return off_b

    def _lead_nm(self, t=None):
        """Expected particle displacement since the drift reference (particle-eye frame, nm)."""
        dr = getattr(self, "drift", None)
        if not dr:
            return np.zeros(2)
        dt = max(0.0, (time.time() if t is None else t) - dr["t_ref"])
        tau = self.P.get("drift_decay_s")
        eff = dt if not tau else float(tau) * (1.0 - math.exp(-dt / float(tau)))
        lead = np.asarray(dr["v_nm_s"], float) * eff
        n, cap = float(np.hypot(*lead)), float(self.P["drift_max_lead_nm"])
        return lead * (cap / n) if n > cap else lead

    def _follow(self, ctx, why):
        """Beam shift so that the probe follows the expected drift of the particle (measured response of the
        placement; no frame)."""
        dr = getattr(self, "drift", None)
        if not dr or not float(np.hypot(*dr["v_nm_s"])):
            return
        lead = self._lead_nm()
        step = lead - self.lead_set
        if float(np.hypot(*step)) < 0.5:
            return
        self.bs0 = self.bs0 + np.linalg.solve(self.J, np.array([step[0], -step[1]]))   # disc eye: y up
        self._set(ctx, "beam_shift", self._beam_shift_now(), why)
        self.lead_set = lead

    def _radius_law(self, ctx):
        """(crossover intensity, nm of disc radius per unit) from the configuration when it holds for the
        illumination of this route, else None."""
        P = self.P
        if str(P.get("probe_setup", "law")) != "law":
            return None
        r = ctx.instrument.config.response("intensity", "beam_disc_radius")
        par, vf = r.params or {}, getattr(r, "valid_for", None) or {}
        if not par.get("crossover") or not par.get("nm_per_unit"):
            return None
        if int(vf.get("spot", P["spot"])) != int(P["spot"]) or float(vf.get("c2_aperture", P["c2_aperture_um"])) != float(
                P["c2_aperture_um"]):
            return None
        return float(par["crossover"]), float(par["nm_per_unit"]), r.status

    def _probe_law(self, ctx, target_nm, law):
        """Probe set-up from the configured radius law, each step checked on the screen camera: find the disc at a
        wide field, bring it to the particle, null the astigmatism (measured response), set the radius by the law,
        correct it from the measured radius, place. Any step that fails raises RouteError (the caller then runs the
        scanned set-up)."""
        P, tr = self.P, ctx.tracer
        Ic, k, status = law
        want = float(P["disc_radius_nm"])
        tr.note("tilt_index: probe set-up from the configured radius law", crossover=Ic, nm_per_unit=k, status=status)
        self.intensity = Ic + float(P["law_find_radius_nm"]) / k
        self._condensed(ctx, "tilt_index: condensed illumination")
        d = None
        for mag in P["law_search_mags"]:
            self._set(ctx, "magnification", float(mag), "tilt_index: disc search")
            d = self._disc(ctx, "tilt_index disc search")
            if d["valid"] and max(abs(d["centre_nm"][0]), abs(d["centre_nm"][1])) + d["radius_nm"] < 0.75 * d["half_field_nm"]:
                break
            d = None
        if d is None:
            raise br.RouteError("condensed disc not found at any search magnification")
        err = np.asarray(d["centre_nm"], float) - np.asarray(target_nm, float)
        self.bs0 = self.bs0 - np.linalg.solve(self.J, err)        # unit response first; _place closes the loop
        self._set(ctx, "beam_shift", (float(self.bs0[0]), float(self.bs0[1])), "tilt_index: disc towards the particle")
        if P["stig_correct"] and "condenser_stigmator" in getattr(ctx.instrument.config, "controls", {}):
            self._stigmate(ctx, Ic, min_offset=float(P["law_stig_offset"]))
        self.intensity = Ic + want / k
        self._set(ctx, "intensity", self.intensity, "tilt_index: disc radius %.0f nm (radius law)" % want)
        self._set(ctx, "magnification", float(P["disc_mag"]), "tilt_index: disc magnification")
        d = self._place(ctx, target_nm, "tilt_index coarse placement")
        if abs(float(self.place_mag) - float(P["disc_mag"])) > 1.0:
            self._set(ctx, "magnification", float(self.place_mag), "tilt_index: placement magnification")
            d = self._disc(ctx, "tilt_index disc at the placement magnification")
            if not d["valid"]:
                raise br.RouteError("disc not seen at the placement magnification %g x" % float(self.place_mag))
        for it in range(int(P["law_radius_iters"])):              # radius from the measurement, slope from the law
            dr = want - float(d["radius_nm"])
            if abs(dr) <= float(P["law_radius_tol_nm"]):
                break
            self.intensity = float(np.clip(self.intensity + np.clip(dr / k, -0.01, 0.01), 0.0, 1.0))
            self._set(ctx, "intensity", self.intensity, "tilt_index: disc radius correction (%d)" % it)
            d = self._disc(ctx, "tilt_index disc radius check")
            if not d["valid"]:
                raise br.RouteError("disc lost while correcting its radius")
        d = self._place(ctx, target_nm, "tilt_index placement")
        self._evaluate_disc(ctx, d, target_nm)
        self.report["pivot"] = {"residual_nm": 0.0, "ok": True, "amplitude_mrad": 0.0, "skipped": True}
        ctx.belief.notes["nbd_pivot_cache"] = {
            "key": (int(P["spot"]), float(P.get("c2_aperture_um") or 0.0), float(self.place_mag), float(P["disc_radius_nm"])),
            "intensity": float(self.intensity), "stig": self.stig.tolist(), "stig_changed": bool(self.stig_changed),
            "J": self.J.tolist(), "C": self.C.tolist(), "pivot_ok": True, "pivot_report": dict(self.report["pivot"]),
            "disc_radius_nm": float(d["radius_nm"]), "bs0": [float(self.bs0[0]), float(self.bs0[1])]}
        return d

    def _probe(self, ctx, target_nm):
        """Condensed disc of the wanted radius on the particle. First call: from the configured radius law
        (``probe_setup: law``), else / on failure the scanned set-up of the beam-rocking route; later calls reuse
        the cached illumination and only place the disc."""
        P = self.P
        # the particle eye reports y = row DOWN, the disc eye y UP: the placement works in the disc eye's frame
        target_nm = np.array([float(target_nm[0]), -float(target_nm[1])])
        key = (int(P["spot"]), float(P.get("c2_aperture_um") or 0.0), float(self.place_mag), float(P["disc_radius_nm"]))
        cache = ctx.belief.notes.get("nbd_pivot_cache")
        cached = isinstance(cache, dict) and cache.get("key") == key
        d, how = None, "cached" if cached else "scan"
        if cached:
            # a second entry of the stage (recovery on another candidate) starts with a fresh beam-shift origin: the
            # cached illumination is only valid together with the beam shift that had the disc on the axis
            if cache.get("bs0") is not None:
                self.bs0 = np.asarray(cache["bs0"], float)
            try:
                d, _ = self._setup_disc_and_pivot(ctx, target_nm)
            except br.RouteError as ex:
                ctx.tracer.note("tilt_index: cached probe set-up failed (%s); full set-up" % ex)
                ctx.belief.notes.pop("nbd_pivot_cache", None)
                d, how, cached = None, "scan (cache failed)", False
        law = None if cached else self._radius_law(ctx)
        if law is not None:
            bs0, stig, changed = self.bs0.copy(), self.stig.copy(), self.stig_changed
            try:
                d, how = self._probe_law(ctx, target_nm, law), "law"
            except br.RouteError as ex:
                ctx.tracer.note("tilt_index: law-based probe set-up failed (%s); scanned set-up" % ex)
                self.bs0, self.stig, self.stig_changed = bs0, stig, changed
                d, how = None, "scan (law failed)"
        if d is None:
            d, _ = self._setup_disc_and_pivot(ctx, target_nm)
        r, want, tol = float(d["radius_nm"]), float(self.P["disc_radius_nm"]), float(self.P["probe_radius_tol_nm"])
        off = float(np.hypot(*(np.asarray(d["centre_nm"], float) - np.asarray(target_nm, float))))
        self.report["probe"] = {"how": how, "radius_nm": r, "wanted_nm": want, "offset_nm": off, "intensity": float(self.intensity),
                                "in_range": bool(self.disc_ok), "place_mag": float(self.place_mag)}
        if not self.disc_ok:
            raise br.RouteError("disc radius %.1f nm outside the accepted range %s" % (
                r, tuple(self.P["disc_radius_range_nm"])))
        if abs(r - want) > tol:
            self.degraded.append("probe radius %.1f nm (wanted %.0f)" % (r, want))
        return d

    def _origin(self, ctx):
        """Pattern origin (detector mrad from the frame centre, y up) and how it was obtained. A short frame shows
        the transmitted beam; a stored origin is kept when the beam is within the tolerance of it."""
        P, b, tr = self.P, ctx.belief, ctx.tracer
        stored = b.get("pattern_origin_mrad")
        acc, sat = self._detector(ctx)
        exp = float(P["beam_check_exposure_s"])
        d = f = None
        for _ in range(3):
            f = self._flucam(ctx, "tilt_index transmitted-beam check", exp)
            kw = dict(saturation_counts=sat, acceptance_radius_frac=acc)
            d = None
            if stored is not None:
                d = beam_eye.observe_direct_beam(f.pixels, f.sampling.pixel, expected_mrad=np.asarray(stored, float), **kw)
            if d is None or not d["valid"]:
                d = beam_eye.observe_direct_beam(f.pixels, f.sampling.pixel, **kw)
            q = d.get("quality") or {}
            if q.get("saturated_px", 0) > 0 and exp > 0.002:
                exp *= 0.25
            elif not d["valid"] and exp < 0.4:
                exp *= 4.0
            else:
                break
        px = float(f.sampling.pixel)
        pos = np.asarray(d["position_mrad"], float) if d["valid"] else None
        if stored is not None and pos is not None:
            dev_px = float(np.hypot(*(pos - np.asarray(stored, float)))) / px
            use, how = (np.asarray(stored, float), "stored") if dev_px <= float(P["beam_check_tol_px"]) else (pos, "measured")
        elif pos is not None:
            dev_px, use, how = None, pos, "measured"
        elif stored is not None:
            dev_px, use, how = None, np.asarray(stored, float), "stored (beam not seen in the check frame)"
        else:
            raise br.RouteError("no diffraction origin: transmitted beam not seen and none stored")
        tr.estimate("tilt_index_origin_mrad", use.tolist(), None, how=how, measured=None if pos is None else pos.tolist(),
                    stored=None if stored is None else np.asarray(stored, float).tolist(), deviation_px=dev_px,
                    mrad_per_px=px, frame_id=f.id)
        self.report["origin"] = {"mrad": use.tolist(), "how": how, "deviation_px": dev_px, "mrad_per_px": px}
        if how == "measured" and stored is not None:
            self.degraded.append("transmitted beam %.1f px from the stored origin" % dev_px)
        return use

    def _pattern(self, ctx, purpose):
        """One pattern -> the radial spot eye's result (origin as a feature; never the stage angles)."""
        f = self._flucam(ctx, purpose, self.exposure)
        _, sat = self._detector(ctx)
        res = spots_radial.observe(f.pixels, float(f.sampling.pixel), self.origin, self.tau,
                                   saturation_counts=sat, **self.eye_kw)
        return f, res

    def _view(self, ctx, v):
        """Move to one survey view, take its pattern, hand the spots to the solver. Returns the spot count."""
        a, b = self._goto(ctx, v["alpha"], v["beta"], "tilt_index view %d" % v["index"])
        self._follow(ctx, "tilt_index view %d: probe follows the measured drift" % v["index"])
        f, res = self._pattern(ctx, "tilt_index view %d" % v["index"])
        self.solver.add_view(res.pos, res.I, a, b, index=v["index"], sigma_pos=res.sigma_pos)
        row = {"index": int(v["index"]), "alpha_deg": a, "beta_deg": b, "n_spots": int(res.n),
               "counts": float(res.I.sum()) if res.n else 0.0, "exposure_s": float(self.exposure), "frame_id": f.id}
        ctx.tracer.estimate("tilt_index_view", row, None, noise_counts=res.noise_counts,
                            strongest_counts=float(res.I[0]) if res.n else 0.0)
        self.views[int(v["index"])] = dict(row, pos=res.pos)
        self.report["tilt_log"].append(["view %d (%d spots)" % (v["index"], res.n), float(a), float(b)])
        return int(res.n)

    def _track(self, ctx, v):
        """Keep the probe on the object from the diffraction signal itself: at the tilt of the view just taken, the
        summed spot counts with the probe stepped to either side along x and along y. Per axis the three values
        (minus, centre, plus) give the peak of a parabola, ``step * (S+ - S-) / (2 * (2 S0 - S+ - S-))``; when the
        centre is not the best of the three the probe goes half a step towards the better side and the next view is
        tracked again. ``track_gain`` damps the parabola estimate (a line object lying diagonally is seen by both axes, and weak spots drop out of the count
        below the eye's threshold). An object larger than the probe gives three equal values and no move. Returns
        True when a side showed more signal than the centre."""
        P, tr = self.P, ctx.tracer
        step = float(P["track_step_nm"])
        s0 = float(self.views[int(v["index"])]["counts"])
        base, S = self.bs0.copy(), {}
        for key, d in (("x+", (step, 0.0)), ("x-", (-step, 0.0)), ("y+", (0.0, step)), ("y-", (0.0, -step))):
            self.bs0 = base + np.linalg.solve(self.J, np.asarray(d, float))
            self._set(ctx, "beam_shift", self._beam_shift_now(), "tilt_index probe tracking %s" % key)
            _, res = self._pattern(ctx, "tilt_index probe tracking %s (view %d)" % (key, v["index"]))
            S[key] = float(res.I.sum()) if res.n else 0.0
        o, outside = np.zeros(2), False
        for i, ax in enumerate("xy"):
            num, den = S[ax + "+"] - S[ax + "-"], 2.0 * s0 - S[ax + "+"] - S[ax + "-"]
            if num == 0.0:
                continue
            if den > 0 and abs(num) <= den:
                o[i] = float(P["track_gain"]) * step * num / (2.0 * den)
            else:                                                 # the centre is not the best: at least half a step
                o[i], outside = math.copysign(0.5 * step, num), True
        n, cap = float(np.hypot(*o)), float(P["track_max_nm"])
        if n > cap:
            o *= cap / n
        self.bs0 = base + np.linalg.solve(self.J, o)
        self._set(ctx, "beam_shift", self._beam_shift_now(), "tilt_index probe tracking: probe to the signal peak")
        row = {"view": int(v["index"]), "counts": dict(S, centre=s0), "move_nm": o.tolist(), "step_nm": step,
               "outside": outside,
               "t_s": time.time()}
        tr.estimate("tilt_index_track", row, None)
        self.report.setdefault("track", []).append(row)
        self.since_track = int(P["track_every_views"]) - 1 if outside else 0     # off the peak: look again soon
        return max(S.values()) > s0

    def _anchor_ok(self, ctx):
        """Back to the view with the most spots: do its spots reappear?"""
        P = self.P
        anchor = max(self.views.values(), key=lambda r: r["n_spots"])
        self._goto(ctx, anchor["alpha_deg"], anchor["beta_deg"], "tilt_index: anchor view %d" % anchor["index"])
        _, res = self._pattern(ctx, "tilt_index anchor check (view %d)" % anchor["index"])
        n = 0
        if res.n and anchor["n_spots"]:
            d = np.linalg.norm(np.asarray(anchor["pos"])[:, None, :] - res.pos[None, :, :], axis=2)
            used = set()
            for i in np.argsort(d.min(1)):                        # one-to-one, nearest first
                j = int(np.argmin(d[i]))
                if d[i, j] <= float(P["anchor_tol_mrad"]) and j not in used:
                    used.add(j)
                    n += 1
        need = min(int(P["anchor_min_spots"]), int(anchor["n_spots"]))
        ctx.tracer.estimate("tilt_index_anchor_check", {"view": anchor["index"], "matched": n, "needed": need,
                                                        "anchor_spots": anchor["n_spots"], "seen": int(res.n)}, None)
        return n >= need

    def _recover(self, ctx):
        """Target lost: back to imaging, re-centre, re-place the probe, back to diffraction; the survey restarts."""
        tr = ctx.tracer
        self.report["recoveries"] += 1
        tr.note("tilt_index: signal lost; re-centring and re-placing the probe (recovery %d)" % self.report["recoveries"])
        off = self._recentre(ctx, "tilt_index recovery", allow_ladder=True)
        if off is None:
            raise br.RouteError("target lost: particle not seen in the recovery image")
        if self.drift:                                            # new reference; the velocity has decayed meanwhile
            now, tau = time.time(), self.P.get("drift_decay_s")
            v = np.asarray(self.drift["v_nm_s"], float)
            if tau:
                v = v * math.exp(-(now - self.drift["t_ref"]) / float(tau))
            self.drift = {"v_nm_s": v, "t_ref": now, "pos_nm": np.asarray(off, float)}
            self.lead_set = np.zeros(2)
        self._probe(ctx, off)
        self._diffraction(ctx)
        self.solver.reset()
        self.views.clear()
        self.report.pop("track", None)

    def _survey(self, ctx, t0):
        """Grow the view set until the solver is content or a budget ends. Returns the last solver result."""
        P, tr = self.P, ctx.tracer
        plan = self.solver.plan
        sizes = list(self.survey.sizes)
        res, empty_run, limit_confirmed, stepped, searched = None, 0, False, False, False
        todo = plan.views_for(sizes[0])
        while True:
            restart = False
            for v in todo:
                if self._out_of_time(ctx, t0):
                    self.report["stop"] = "time"
                    return self._solve(ctx, res)
                n = self._view(ctx, v)
                self.since_track += 1
                if P["track"] and n >= int(P["track_min_spots"]) and (
                        not self.report.get("track") or self.since_track >= int(P["track_every_views"])):
                    self._track(ctx, v)
                empty_run = 0 if n else empty_run + 1
                have_anchor = any(r["n_spots"] for r in self.views.values())
                limit = int(P["empty_limit_confirmed"] if limit_confirmed else
                            (P["empty_limit"] if have_anchor else P["empty_limit_no_anchor"]))
                if empty_run >= limit:
                    if have_anchor and self._anchor_ok(ctx):
                        limit_confirmed, empty_run = True, 0
                        tr.note("tilt_index: %d empty views, the anchor view still shows its spots; going on" % limit)
                        continue
                    if self.report["recoveries"] >= int(P["max_recoveries"]):
                        raise br.RouteError("%s: %d views in a row without a spot" % (
                            "target lost" if have_anchor else "no diffraction", empty_run))
                    self._recover(ctx)
                    empty_run, limit_confirmed, restart = 0, False, True
                    break
            if restart:
                todo = plan.views_for(sizes[0])
                continue
            n_views = len(self.views)
            total = sum(r["n_spots"] for r in self.views.values())
            if P["track"] and not searched and n_views <= sizes[0] and total < int(P["step_up_below_spots"]):
                searched = True                                   # nothing yet: is the object beside the probe?
                if self._track(ctx, todo[-1]):
                    tr.note("tilt_index: %d spot(s) in the first %d views, more signal beside the probe; first set again"
                            % (total, n_views))
                    self.solver.reset()
                    self.views.clear()
                    todo = plan.views_for(sizes[0])
                    empty_run = 0
                    continue
            if not stepped and n_views <= sizes[0] and total < int(P["step_up_below_spots"]) \
                    and float(P["exposure_step_up_s"]) > self.exposure:
                stepped = True                                    # weak scatterer: longer exposure, same views again
                tr.note("tilt_index: %d spot(s) in the first %d views; exposure %.1f -> %.1f s" % (
                    total, n_views, self.exposure, float(P["exposure_step_up_s"])))
                self.exposure = float(P["exposure_step_up_s"])
                self.report["exposure_s"] = self.exposure
                self.solver.reset()
                self.views.clear()
                todo = plan.views_for(sizes[0])
                empty_run = 0
                continue
            if n_views >= int(P["solve_from_views"]) or n_views >= int(P["max_views"]):
                res = self._solve(ctx, res)
                if res.status != "need_more_views":
                    self.report["stop"] = res.status
                    return res
            if n_views >= int(P["max_views"]):
                self.report["stop"] = "view budget"
                return res
            nxt = plan.next_size()
            todo = plan.views_for(nxt) if nxt is not None else []
            todo = todo[:max(0, int(P["max_views"]) - n_views)]
            if not todo:
                self.report["stop"] = "no further views"
                return self._solve(ctx, res)

    def _solve(self, ctx, last=None):
        """Index the views held (again only when views were added since ``last``)."""
        if last is not None and last.n_views == len(self.solver.views):
            return last
        a, b = self._tilt_now(ctx)
        res = self.solver.solve(a, b)
        self._trace_solve(ctx, res)
        return res

    def _out_of_time(self, ctx, t0) -> bool:
        left = min(self._left(ctx), float(self.P["stage_max_s"]) - (time.time() - t0))
        return left < float(self.P["view_reserve_s"])

    def _trace_solve(self, ctx, res):
        row = {"status": res.status, "method": res.method, "verified": bool(res.verified), "accepted": bool(res.accepted),
               "supported": bool(res.supported), "ambiguous": bool(res.ambiguous), "phase": res.phase,
               "target": res.target, "n_views": res.n_views, "n_spots": res.n_spots, "n_matched": res.n_matched,
               "n_assigned": res.n_assigned, "residual_mrad": _num(res.residual_mrad), "wrms_mrad": _num(res.wrms_mrad),
               "leave_out_mrad": [_num(x) for x in res.leave_out_mrad], "sigma_pole_mrad": _num(res.sigma_pole_mrad),
               "scale": _num(res.scale), "reasons": list(res.reasons), "notes": list(res.notes),
               "solve_s": round(res.solve_s, 3)}
        ctx.tracer.estimate("tilt_index_solve", row, res.sigma_pole_mrad, evidence=res.evidence,
                            candidates=res.candidates[:4])
        self.report["solves"].append(row)

    def _pole_check(self, ctx, res, a, b):
        """One pattern on the pole: how many of its spots the fitted lattice explains there (no decision is taken
        from it; it is the starting frame of a later intensity refinement)."""
        _, pat = self._pattern(ctx, "tilt_index pattern on the pole")
        lat = next((l for l in self.solver.lattices if l.name == res.phase), None)
        out = {"n_spots": int(pat.n), "matched": 0, "counts_matched_fraction": None}
        if lat is not None and pat.n and res.R_c is not None:
            xy, _, _ = ti.predict_spots(res.R_c, lat, self.kin.stage_rotation(a, b), self.tau, scale=float(res.scale))
            if len(xy):
                d = np.linalg.norm(pat.pos[:, None, :] - xy[None, :, :], axis=2).min(1)
                hit = d <= float(self.P["pole_match_mrad"])
                out.update(matched=int(hit.sum()), counts_matched_fraction=float(pat.I[hit].sum() / pat.I.sum()))
            off, sig, n_pairs = spots_radial.friedel_origin_offset(pat.pos)
            out.update(friedel_pairs=int(n_pairs), friedel_origin_offset_mrad=[_num(off[0]), _num(off[1])])
        ctx.tracer.estimate("tilt_index_pole_check", out, None)
        return out

    # ------------------------------------------------------------------------------------------------ run
    def run(self, ctx: StageContext) -> StageResult:
        self.cfg = ti.load_params()
        base = dict(br.DEFAULTS)
        base.update(DEFAULTS)
        self.P = P = dict(base, **(ctx.params or {}))
        inst, tr, b = ctx.instrument, ctx.tracer, ctx.belief
        t0 = time.time()
        entry = self._begin(ctx)
        self.report = {"tilt_log": [], "solves": [], "moves": [], "recoveries": 0, "stop": None, "pivot": {}}
        self.degraded, self.views = [], {}
        self.drift, self.lead_set = None, np.zeros(2)
        self.comp, self.axis_comp_on, self.ds_nm = None, False, None
        self.since_track = 0
        self.on_pattern_axis, self.is_imaging = False, tuple(float(v) for v in (self.saved.get("image_shift") or (0.0, 0.0)))
        res = None
        try:
            res = self._run(ctx, t0)
        except CameraRefused as ex:
            tr.note("tilt_index: refused (%s)" % ex.verdict.rule)
            res = StageResult("failed", b, note="refused: %s" % ex.verdict.reason)
        except br.RouteError as ex:
            tr.note("tilt_index: %s" % ex)
            res = StageResult("failed", b, note=str(ex))
        except Exception as ex:
            tr.note("tilt_index error: %r" % ex, tb=traceback.format_exc()[-1500:])
            res = StageResult("failed", b, note="error: %r" % ex)
        finally:
            try:
                if (res is None or res.status == "failed") and not self.report["moves"] and entry is not None:
                    a, bb = self._tilt_now(ctx)                   # nothing aligned: the stage tilt as found
                    if max(abs(a - entry[0]), abs(bb - entry[1])) > 0.01:
                        self._goto(ctx, entry[0], entry[1], "tilt_index: no move, back to the entry tilt",
                                   label="back to entry")
            except Exception as ex:
                tr.note("tilt_index: return to the entry tilt failed: %r" % ex)
            try:
                if self.on_pattern_axis:                          # ended early: imaging image shift, particle centred
                    d = self._leave_pattern_axis(ctx)
                    self._centre_after_shift(ctx, d, "tilt_index ended early: particle at the imaging image shift")
            except Exception as ex:
                tr.note("tilt_index: return to the imaging image shift failed: %r" % ex)
                self.saved["image_shift"] = self.is_imaging
            if P.get("restore", True):
                try:
                    self._restore(ctx, "tilt_index end: restore imaging")
                except Exception as ex:
                    tr.note("tilt_index restore failed: %r" % ex)
        if res is None:
            res = StageResult("failed", b, note="aborted")
        res.cost = Cost(frames=dict(self.cost.frames, flucam=self.n_flucam), wall_s=time.time() - t0, acq_s=self.cost.acq_s)
        try:
            final = list(self._tilt_now(ctx))
        except Exception:
            final = None
        note = (res.note or "").lower()
        codes = [c for c, key in REASONS if key in note] if res.status == "failed" else []
        last = self.report["solves"][-1] if self.report["solves"] else {}
        res.outcome = {
            "moves": len(self.report["moves"]), "verified": bool(b.notes.get("s6_verify_trusted", False)) and res.status != "failed",
            "views": len(self.views), "solves": len(self.report["solves"]), "solver_status": last.get("status"),
            "phase": last.get("phase"), "sigma_pole_mrad": last.get("sigma_pole_mrad"), "stop": self.report.get("stop"),
            "recoveries": self.report["recoveries"], "exposure_s": self.report.get("exposure_s"),
            "flucam_frames": int(self.n_flucam), "entry_tilt_deg": entry,
            "tilt_log": ([["entry", float(entry[0]), float(entry[1])]] if entry else []) + list(self.report["tilt_log"]),
            "final_tilt_deg": final, "reason_codes": codes or (["OTHER_FAILURE"] if res.status == "failed" else []),
        }
        rep = {k: v for k, v in self.report.items() if k != "tilt_log"}
        b.notes["tilt_index"] = dict(rep, flucam_frames=self.n_flucam, status=res.status, views=len(self.views))
        tr.estimate("tilt_index_summary", b.notes["tilt_index"], None)
        return res

    def _run(self, ctx: StageContext, t0: float) -> StageResult:
        P, b, tr, inst = self.P, ctx.belief, ctx.tracer, ctx.instrument
        cfg = inst.config
        phases, listed = self._phases(ctx)
        if not phases:
            return StageResult("failed", b, note="no phase_library configured; nothing to index against")
        kv = float(getattr(cfg, "ht_kv", 300.0) or 300.0)
        lam = float(getattr(cfg, "wavelength_nm", 0.0) or scattering_lobato.wavelength_nm(kv))
        rt = b.get("beam_tilt_residual_mrad")
        self.tau = (0.0, 0.0) if rt is None else (float(rt[0]), float(rt[1]))
        self.kin = kin = zp.Kinematics()
        sp = self.cfg["survey"]
        pri = ctx.priors if isinstance(ctx.priors, dict) else {}
        radius = (pri.get("tilt_index") or {}).get("survey_radius_rad") or P.get("survey_radius_rad")
        if radius:                                                # prior knowledge or the route's own value
            sp = dataclasses.replace(sp, radius_rad=float(radius))
        self.survey = sp
        choice = self.cfg.get("phase_choice_with_priors" if listed else "phase_choice_without_priors")
        self.solver = ti.TiltIndexSolver(phases, kin=kin, lam_nm=lam, params=self.cfg["index"], survey=sp,
                                         tau_mrad=self.tau, phase_choice=choice)
        self.eye_kw = dict(self.cfg.get("eye") or {})
        self.eye_kw["q_range_mrad"] = tuple(self.eye_kw.get("q_range_mrad", (4.0, 24.0)))
        self.exposure = float(P["exposure_s"])
        self.report.update(phases=[p.name for p in phases], phase_choice=choice, exposure_s=self.exposure,
                           survey_radius_rad=float(sp.radius_rad))
        if self._left(ctx) < float(P["min_left_for_setup_s"]):
            return StageResult("failed", b, note="stage time ran out before the probe set-up")

        # ---- 1. particle, probe
        ladder, _ = self._recentre_ladder(ctx)
        self.place_mag = max(float(P["min_place_mag"]), min(float(P["place_mag"]), float(ladder[-1][0])))
        P["disc_radius_nm"] = self._probe_radius(ctx)
        P["disc_radius_ideal_nm"] = (P["disc_radius_nm"] - float(P["probe_radius_tol_nm"]),
                                     P["disc_radius_nm"] + float(P["probe_radius_tol_nm"]))
        target_nm = np.asarray(b.get("particle_offset_nm", np.zeros(2)), float)[:2]
        # pattern axis: the diffraction shift of the origin stage, set in imaging; the particle re-centred there
        ds = (b.notes.get("diff_origin") or {}).get("diffraction_shift_nm")
        self.is_imaging = tuple(float(v) for v in (self.saved.get("image_shift") or (0.0, 0.0)))
        d = np.zeros(2)
        if ds is not None and str(P["pattern_axis"]) == "compensate":
            self.comp = self._axis_comp(ctx, ds)
            if self.comp is None:
                tr.note("tilt_index: no response image_shift -> beam_position configured; measured view change instead")
        if ds is not None and self.comp is not None:
            self.ds_nm = [float(ds[0]), float(ds[1])]
            self.report["axis"] = [{"why": "compensated", "beam_shift_nm": (self.comp * 1e9).tolist(), "to_nm": self.ds_nm}]
        elif ds is not None:
            d = self._shift_view(ctx, np.asarray(ds, float) * 1e-9, "tilt_index: to the pattern axis")
            self.on_pattern_axis = True
        if P["recentre_before"] or d is None or float(np.hypot(*d)) > 0:
            off = self._centre_after_shift(ctx, d, "before the probe placement")
            if off is not None:
                target_nm = off
            elif d is not None and float(np.hypot(*d)) == 0.0:
                # the view did not change since the centring stage: its offset stands, the tracking takes up the rest
                tr.note("tilt_index: particle not confirmed in the re-centring image; using the centring stage's offset",
                        offset_nm=target_nm.tolist())
                self.degraded.append("particle not re-confirmed before the survey")
            else:
                return StageResult("failed", b, note="particle not seen in the re-centring image before the survey")
        t_seen = time.time()
        self._probe(ctx, target_nm)
        if P["drift_lead"]:                                       # the set-up took time: where is the particle now?
            now = self._drift_from(ctx, target_nm, t_seen)
            if now is not None:
                self.lead_set = self._lead_nm(time.time() + 6.0)   # placed ahead by the time to the first pattern
                self._probe(ctx, now + self.lead_set)

        # ---- 2. diffraction, origin
        self._diffraction(ctx)
        tid = int(b.notes.get("target_id", 0))                    # latch the target at the first pattern (ADR 0014)
        b.notes["target_latched"] = True
        b.notes["aligned_target_id"] = tid
        refs = b.notes.get("target_refs") or {}
        same = [r for r in refs.values() if r.get("target_id", 0) == tid]
        b.notes["latched_size_nm"] = float(same[-1]["size_nm"]) if same else float(b.notes.get("target_size_nm") or 25.0)
        b.notes["post_latch_refine_delta_nm"] = [0.0, 0.0]
        self.origin = self._origin(ctx)

        # ---- 3. survey
        res = self._survey(ctx, t0)
        if res is None:
            return StageResult("failed", b, note="not indexed: no solver result (%d views)" % len(self.views))
        n_spots = sum(r["n_spots"] for r in self.views.values())
        if n_spots == 0:
            return StageResult("failed", b, note="no diffraction: %d views without a spot" % len(self.views))

        # ---- 4. move rule
        verified = res.status == "verified"
        sig = res.sigma_pole_mrad
        fallback = (not verified and bool(P["move_unverified"]) and res.accepted and not res.ambiguous
                    and res.target is not None and sig is not None and sig <= float(P["unverified_max_sigma_mrad"]))
        why_not = "; ".join(res.reasons[-2:]) or res.status
        if not (verified or fallback):
            code = "ambiguous" if res.ambiguous else "not indexed"
            return StageResult("failed", b, criteria={"verified": (False, True, False)},
                               note="%s after %d views, %d spots (%s); stage not moved" % (
                                   code, len(self.views), n_spots, why_not))
        tgt = res.target
        max_t = float(P["max_tilt_deg"])
        if abs(tgt["alpha"]) > max_t or abs(tgt["beta"]) > max_t:
            return StageResult("failed", b, note="not indexed: target (%.1f, %.1f) deg beyond the tilt bound %.0f deg; "
                                                  "stage not moved" % (tgt["alpha"], tgt["beta"], max_t))
        if not verified:
            self.degraded.append("pole not verified (%s)" % why_not)

        # ---- 5. approach, readback, pattern on the pole
        self.report["tilt_log"].append(["target %s" % (tgt["uvw"],), float(tgt["alpha"]), float(tgt["beta"])])
        sa, sb = (int(x) for x in P["approach_sign"])
        pre = float(P["pre_deg"])
        self._goto(ctx, tgt["alpha"] - sa * pre, tgt["beta"] - sb * pre, "tilt_index: towards the pole (approach side)")
        a, bb = self._approach(ctx, tgt["alpha"], tgt["beta"], "tilt_index: to zone %s" % (tgt["uvw"],))
        self.report["moves"].append({"zone": tgt["uvw"], "target_deg": [tgt["alpha"], tgt["beta"]],
                                     "readback_deg": [a, bb], "verified": verified})
        miss = zp.beam_angle_mrad(kin, a, bb, tgt["alpha"], tgt["beta"])
        reached = miss <= float(P["approach_tol_mrad"])
        if not reached:
            self.degraded.append("readback %.2f mrad from the pole" % miss)
        pole = self._pole_check(ctx, res, a, bb) if P["pole_check"] else None
        self.report["pole_check"] = pole

        # ---- 6. imaging for the later stages: back to the imaging image shift, particle re-centred
        d = self._leave_pattern_axis(ctx)
        if P["recentre_after"] or d is None or float(np.hypot(*d)) > 0:
            off = self._centre_after_shift(ctx, d, "after the tilt to the pole")
            if off is None:
                self.degraded.append("particle not re-centred after the tilt")

        b.set("crystal_R", np.asarray(res.R_c, float).ravel(),
              np.eye(9) * (max(float(sig or 0.5), 0.1) * 1e-3) ** 2, cause="tilt_index")
        b.set("zone_target_deg", [a, bb], np.eye(2) * 1e-4, cause="tilt_index final tilt")
        b.notes.update({
            "zone_uvw": list(tgt["uvw"]) if tgt["uvw"] is not None else None, "phase": res.phase,
            "orientation_method": "tilt_index", "s6_approach_sign": [sa, sb],
            "s6_verify_offset_mrad": None if sig is None else float(math.hypot(sig, miss)),
            "s6_verify_residual_ab_mrad": [math.radians(tgt["alpha"] - a) * 1e3, math.radians(tgt["beta"] - bb) * 1e3],
            "s6_verify_trusted": bool(verified), "s6_verify_tier": "projection" if verified else "position_fit",
            "s6_verify_n_spots": int(res.n_assigned), "s6_target_attribution": "unique" if self.disc_ok else "ambiguous",
        })
        tr.estimate("s6_verify", {"offset_mrad": b.notes["s6_verify_offset_mrad"], "ok": verified, "trusted": verified,
                                  "tier": b.notes["s6_verify_tier"], "n_spots": int(res.n_assigned), "moves": 1,
                                  "method": "tilt_index", "readback_miss_mrad": miss}, None)
        status = "ok" if (verified and not self.degraded) else "degraded"
        return StageResult(
            status, b,
            criteria={"projection_verified": (bool(verified), True, bool(verified)),
                      "readback_from_pole_mrad": (miss, float(P["approach_tol_mrad"]), reached),
                      "sigma_pole_mrad": (_num(sig), float(P["unverified_max_sigma_mrad"]), sig is not None)},
            note="tilt_index: phase %s zone %s at (%.2f, %.2f) deg, %d views, %d spots (%d assigned), sigma %.2f mrad, "
                 "%s, %d screen frames%s" % (res.phase, tgt["uvw"], a, bb, len(self.views), n_spots, res.n_assigned,
                                             float(sig) if sig is not None else float("nan"),
                                             "verified" if verified else "NOT verified", self.n_flucam,
                                             ("; NOT ok: " + "; ".join(self.degraded)) if self.degraded else ""))


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


STAGE_CLASS = TiltIndexStage
