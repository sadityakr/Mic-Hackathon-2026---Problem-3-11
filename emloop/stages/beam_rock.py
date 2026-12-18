"""Orientation by BEAM ROCKING with a stationary stage (opt-in S6 route ``beam_rock``; EMLOOP_ORIENTATION=beam_rock).

The stage does not tilt while the orientation is measured: the incident beam is tilted (centre + rings of azimuths),
the patterns are recorded on the SCREEN camera only (unlogged, no beam stop), reflections are tracked through the
series and a two-beam rocking fit gives the crystal tilt relative to the beam. Then the existing zone planner and one
stage-tilt move, and a verification series at the new tilt.

Policy (every number is a parameter below or a value in the instrument configuration; nothing is keyed on a specimen):
1. re-centre the particle (S3's loop), condensed disc of ``disc_radius_nm`` placed on it with beam shift
   (responses measured on the spot: beam-disc eye -> solvers/condenser, solvers/pivot.shift_jacobian);
2. pivot calibration in imaging: compensating beam shift per mrad of beam tilt, measured at growing tilt amplitudes
   until the disc stays within ``pivot_tol_nm`` at the largest tilt of the series (solvers/pivot);
3. diffraction at ``camera_length_m``, screen camera, exposure ladder with a saturation check;
4. series: centre frame + a small probe ring (measures how the pattern moves on the detector) + the rocking rings,
   each ray shortened so that ``keep_radius_mrad`` around the pattern centre stays inside the detector acceptance
   (solvers/tilt_series); optional refinement rings around the first estimate;
5. eyes/spot_tracks -> solvers/rocking_fit -> zone planner -> stage move -> re-centre -> verification series;
6. the imaging state found at entry is restored (beam tilt and beam shift included).

Eyes: ``beam_disc``, ``spot_tracks``. Solvers: ``condenser``, ``pivot``, ``tilt_series``, ``rocking_fit``,
``rocking`` (indexing), ``zone_planner``. Forward model: ``edmore_twobeam`` (LABELLED gray zone, solvers/orientation).
Every frame goes through the camera guard (``ctx.instrument.acquire``).
"""
from __future__ import annotations

import math
import time

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageContext, StageResult
from emloop.core.types import AcquisitionRequest, Action
from emloop.eyes import beam_disc as disc_eye
from emloop.eyes import beam_shape as shape_eye
from emloop.eyes import spot_tracks as track_eye
from emloop.solvers import condenser, pivot, rocking_fit, tilt_series
from emloop.solvers import orientation as osolve
from emloop.solvers import zone_planner as zp

DEFAULTS = {
    # ---- illumination (imaging, screen camera)
    "spot": 9, "c2_aperture_um": 50,
    "intensity_start": 0.4975,                 # where the disc search starts (a visible disc of some tens of nm)
    "search_mags": (59000.0, 21500.0, 9500.0, 4000.0, 2000.0),
    "disc_mag": 59000.0,                       # where the beam shape and size are measured (whole beam in the field)
    "place_mag": 150000.0,                     # where the disc is placed and the pivot measured: the magnification at
                                               # which the particle was located (view centres differ between mags)
    "disc_exposure_s": 0.2,
    "disc_radius_nm": 15.0,                    # wanted illuminated radius
    "disc_radius_range_nm": (8.0, 30.0),       # accepted measured radius
    "disc_side": 1,                            # +1: above the crossover (larger intensity), -1: below
    # coarse scan: finds the least-confusion setting (smallest long axis) of a possibly astigmatic beam
    "size_scan_intensities": (0.4625, 0.4675, 0.4725, 0.4775, 0.4825, 0.4875, 0.4925, 0.4975),
    # condenser astigmatism, nulled with the stigmator on the beam-shape eye's ellipticity vector
    "stig_correct": True,
    "stig_intensity_offsets": (-0.02, 0.02, -0.03),   # relative to the least-confusion setting; first with a valid shape
    "stig_probe_step": 0.05,                   # stigmator units
    "stig_tol": 0.03,                          # |ellipticity vector| accepted
    "stig_iters": 3, "stig_max_step": 0.5,
    # fine scan around the crossover of the round beam -> r^2 = w0^2 + k^2 (I - Ic)^2 (solvers/condenser)
    "crossover_scan_offsets": (-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012),
    "place_tol_nm": 3.0, "place_iters": 4,
    "jacobian_step_nm": 100.0,
    # ---- pivot
    "pivot_ladder_mrad": (1.0, 6.0, 35.0),     # amplitudes at which the compensation is measured, growing
    "pivot_tol_nm": 5.0,                       # disc displacement accepted at the largest amplitude
    "pivot_degraded_nm": 10.0,                 # above the tolerance but below this: continue, status at best degraded
    "pivot_iters": 3,
    # ---- re-centring of the particle (S3's loop): mag, defocus offset nm, search window nm, tolerance nm
    "recentre": (150000.0, -4000.0, 80.0, 8.0),
    "recentre_max_iter": 3,
    "recentre_before": True,
    # ---- diffraction (screen camera)
    "camera_length_m": 0.115,
    "pattern_size_px": 512,
    "exposure_start_s": 0.05,                  # first pattern; then scaled so that the brightest pixel is at
    "pattern_peak_fraction": 0.5,              # this fraction of the detector's saturation_counts (configuration)
    "exposure_retakes": 2,
    "saturation_fraction": 0.98,               # a pixel above this fraction of saturation_counts counts as saturated
    # ---- series
    "probe_ring": {"n": 3, "tilt_mrad": 8.0},  # measures beam response and series walk before the wide rings
    "rings": ({"n": 16, "tilt_mrad": 35.0},),  # rocking rings around zero tilt
    # probes on demand: for up to max_tracks reflections seen in the rings, tilts across their Bragg line
    # (solvers/tilt_series.rocking_probes); {} or max_tracks 0 switches them off
    "walk_prior_min_pairs": 12,                # a measured series walk gain becomes the prior for later series of
    "walk_prior_min_frames": 12,               # this run once it rests on this many pairs and frames
    "demand_probes": {"max_tracks": 4, "steps_mrad": (-6.0, -3.0, 3.0, 6.0), "min_snr": 8.0, "max_g_mrad": 23.0},
    "refine_rings": (),                        # e.g. ({"n": 8, "tilt_mrad": 8.0},): around the first estimate
    "verify_rings": ({"n": 8, "tilt_mrad": 8.0}, {"n": 8, "tilt_mrad": 16.0, "phase_deg": 22.5}),
    "keep_radius_mrad": 23.0,                  # pattern radius that must stay on the detector
    "min_ray_scale": 0.3,                      # a ray shortened below this fraction is dropped
    "eye": {},                                 # overrides of eyes/spot_tracks.DEFAULTS
    "fit": {},                                 # overrides of solvers/rocking_fit.DEFAULTS
    # ---- acceptance of a fit
    "min_explained": 0.6, "min_rocking_correlation": 0.7, "min_margin": 0.02, "max_sigma_mrad": 2.0, "min_tracks": 3,
    # ---- move and verify
    "phase_library": None,
    "max_index": 3,
    "max_moves": 2,                            # stage corrections (each followed by a series)
    "converge_mrad": 1.0,                      # no further move below this measured tilt
    "verify_mrad": 2.0,                        # verification series must put the zone within this of the beam
    "max_move_mrad": 150.0,
    "pre_deg": 0.3, "approach_sign": (1, 1),
    "series_reserve_s": 25.0,                  # do not start a series with less stage time left than this
    "restore": True,
}
SAVE = ("projector_mode", "magnification", "spot", "intensity", "beam_shift", "beam_tilt", "image_shift", "beam_stop",
        "c2_aperture", "condenser_stigmator")


class RouteError(RuntimeError):
    """A step of the route could not be completed; the message is the measured account."""


def _deg(rad):
    return math.degrees(float(rad))


class BeamRockStage:
    name = "S6_orientation"
    requires: frozenset = frozenset()
    provides = frozenset({"crystal_R", "zone_target"})

    # ------------------------------------------------------------------------------------------------ small helpers
    def _flucam(self, ctx, purpose, exposure, size=None):
        f = ctx.instrument.acquire(AcquisitionRequest("flucam", int(size or self.P["pattern_size_px"]), float(exposure),
                                                      purpose=purpose))
        self.n_flucam += 1
        return f

    def _disc(self, ctx, purpose):
        f = self._flucam(ctx, purpose, self.P["disc_exposure_s"])
        d = disc_eye.observe_disc(f.pixels, f.sampling.pixel)
        ctx.tracer.estimate("beam_disc", {"radius_nm": d["radius_nm"], "centre_nm": d["centre_nm"]},
                            d.get("radius_sigma_nm"), valid=d["valid"], frame_id=f.id, eye="beam_disc@0.1",
                            quality=d["quality"])
        d["half_field_nm"] = 0.5 * f.sampling.pixel * min(np.asarray(f.pixels).shape)
        return d

    def _shape(self, ctx, purpose):
        f = self._flucam(ctx, purpose, self.P["disc_exposure_s"])
        d = shape_eye.observe_shape(f.pixels, f.sampling.pixel)
        ctx.tracer.estimate("beam_shape", {"a_nm": d["a_nm"], "b_nm": d["b_nm"], "ellipticity": list(d["ellipticity"]),
                                           "radius_nm": d["radius_nm"], "centre_nm": list(d["centre_nm"])}, None,
                            valid=d["valid"], frame_id=f.id, eye="beam_shape@%s" % shape_eye.VERSION)
        return d

    def _left(self, ctx):
        return math.inf if ctx.deadline is None else ctx.deadline - time.time()

    def _set(self, ctx, control, value, why):
        ctx.instrument.apply(Action(control, value, reason=why))

    def _tilt(self, ctx, delta_mrad, why):
        """Beam tilt ``delta`` (mrad, relative to the tilt found at entry) with the pivot compensation."""
        d = np.asarray(delta_mrad, float)
        bs = pivot.compensation(self.C, d, self.bs0)
        self._set(ctx, "beam_shift", (float(bs[0]), float(bs[1])), why)
        self._set(ctx, "beam_tilt", (float(self.t0[0] + d[0] * 1e-3), float(self.t0[1] + d[1] * 1e-3)), why)

    # ------------------------------------------------------------------------------------------------ run
    def run(self, ctx: StageContext) -> StageResult:
        self.P = P = dict(DEFAULTS, **(ctx.params or {}))
        inst, tr, b = ctx.instrument, ctx.tracer, ctx.belief
        self.n_flucam, self.cost = 0, Cost()
        self.walk_prior = None
        t0 = time.time()
        self.saved = {}
        for c in SAVE:
            try:
                self.saved[c] = inst.read(c)
            except Exception:
                self.saved[c] = None
        self.t0 = np.asarray(self.saved.get("beam_tilt") or (0.0, 0.0), float)
        self.bs0 = np.asarray(self.saved.get("beam_shift") or (0.0, 0.0), float)
        self.C = np.zeros((2, 2))
        self.stig = np.asarray(self.saved.get("condenser_stigmator") or (0.0, 0.0), float)
        self.stig_changed = False
        self.report = {"series": [], "moves": []}
        try:
            res = self._run(ctx, t0)
        except CameraRefused as ex:
            tr.note("beam_rock: refused (%s)" % ex.verdict.rule)
            res = StageResult("failed", b, note="refused: %s" % ex.verdict.reason)
        except RouteError as ex:
            tr.note("beam_rock: %s" % ex)
            res = StageResult("failed", b, note=str(ex))
        except Exception as ex:
            import traceback
            tr.note("beam_rock error: %r" % ex, tb=traceback.format_exc()[-1500:])
            res = StageResult("failed", b, note="error: %r" % ex)
        finally:
            if P.get("restore", True):
                try:
                    self._restore(ctx, "beam_rock end: restore imaging")
                except Exception as ex:
                    tr.note("beam_rock restore failed: %r" % ex)
        res.cost = Cost(wall_s=time.time() - t0)
        b.notes["beam_rock"] = dict(self.report, flucam_frames=self.n_flucam, status=res.status)
        tr.estimate("beam_rock_summary", b.notes["beam_rock"], None)
        return res

    def _restore(self, ctx, why):
        inst, s = ctx.instrument, self.saved
        if inst.read("beam_stop") != "retracted":
            self._set(ctx, "beam_stop", "retracted", why)
        if inst.read("projector_mode") != (s.get("projector_mode") or "imaging"):
            self._set(ctx, "projector_mode", s.get("projector_mode") or "imaging", why)
        for c in ("beam_tilt", "condenser_stigmator", "c2_aperture", "spot", "intensity", "beam_shift", "image_shift",
                  "magnification"):
            if s.get(c) is not None and (c != "condenser_stigmator" or self.stig_changed):
                self._set(ctx, c, s[c], why)
        ctx.belief.notes["diff_ready"] = False

    # ------------------------------------------------------------------------------------------------ 1. illumination
    def _imaging_as_found(self, ctx, why):
        inst, s = ctx.instrument, self.saved
        if inst.read("projector_mode") != "imaging":
            self._set(ctx, "projector_mode", "imaging", why)
        for c in ("beam_tilt", "condenser_stigmator", "c2_aperture", "spot", "intensity", "beam_shift"):
            if s.get(c) is not None and (c != "condenser_stigmator" or self.stig_changed):
                self._set(ctx, c, s[c], why)                       # logged frames only with the beam shape as found

    def _recentre(self, ctx, why):
        """S3's loop on the image (stage moves) with the imaging illumination as found. Returns the particle offset
        (nm, detector frame) or None when the particle was not seen."""
        from .centre import centre_loop
        P = self.P
        mag, dfo, win, tol = P["recentre"]
        self._imaging_as_found(ctx, why)
        out = centre_loop(ctx, self.cost, float(mag), float(dfo), float(win), float(tol), int(P["recentre_max_iter"]),
                          (0.0, 0.0), int(P["pattern_size_px"]), "beam_rock re-centre")
        ok = bool(out.get("ok")) or (out.get("offset_nm") is not None and "reason" not in out)
        ctx.tracer.estimate("beam_rock_recentre", {"ok": bool(out.get("ok")), "offset_nm": out.get("offset_nm"),
                                                   "iters": out.get("iters"), "reason": out.get("reason")}, None, why=why)
        return np.asarray(out["offset_nm"], float) if ok else None

    def _condensed(self, ctx, why):
        P = self.P
        if ctx.instrument.read("projector_mode") != "imaging":
            self._set(ctx, "projector_mode", "imaging", why)
        if P.get("c2_aperture_um"):
            self._set(ctx, "c2_aperture", float(P["c2_aperture_um"]), why)
        self._set(ctx, "spot", int(P["spot"]), why)
        self._set(ctx, "intensity", float(self.intensity), why)
        if self.stig_changed:
            self._set(ctx, "condenser_stigmator", (float(self.stig[0]), float(self.stig[1])), why)
        self._set(ctx, "beam_shift", (float(self.bs0[0]), float(self.bs0[1])), why)
        self._set(ctx, "beam_tilt", (float(self.t0[0]), float(self.t0[1])), why)

    def _place(self, ctx, target_nm, why):
        """Disc onto ``target_nm`` with the measured Jacobian; returns the last disc observation."""
        P = self.P
        d = self._disc(ctx, "%s: disc" % why)
        for it in range(int(P["place_iters"])):
            if not d["valid"]:
                raise RouteError("%s: the disc eye lost the disc" % why)
            err = np.asarray(d["centre_nm"], float) - np.asarray(target_nm, float)
            if np.hypot(*err) <= float(P["place_tol_nm"]):
                break
            self.bs0 = self.bs0 - np.linalg.solve(self.J, err)
            self._set(ctx, "beam_shift", (float(self.bs0[0]), float(self.bs0[1])), "%s (%d)" % (why, it))
            d = self._disc(ctx, "%s: placement check" % why)
        return d

    def _setup_disc(self, ctx, target_nm):
        P, tr = self.P, ctx.tracer
        self.intensity = float(P["intensity_start"])
        self._condensed(ctx, "beam_rock: condensed illumination")
        found = None
        for mag in P["search_mags"]:
            self._set(ctx, "magnification", float(mag), "beam_rock: disc search")
            d = self._disc(ctx, "beam_rock disc search")
            inside = d["valid"] and max(abs(d["centre_nm"][0]), abs(d["centre_nm"][1])) + d["radius_nm"] < 0.75 * d["half_field_nm"]
            if inside:
                found = (float(mag), d)
                break
        if found is None:
            raise RouteError("condensed disc not found in imaging at any search magnification")
        mag, d = found
        # coarse Jacobian at the search magnification, then bring the disc to the target and go to disc_mag
        self.J = self._jacobian(ctx, d, max(30.0, min(200.0, 1.2 * d["radius_nm"])))
        err = np.asarray(d["centre_nm"], float) - np.asarray(target_nm, float)
        self.bs0 = self.bs0 - np.linalg.solve(self.J, err)
        self._set(ctx, "beam_shift", (float(self.bs0[0]), float(self.bs0[1])), "beam_rock: disc towards the particle")
        self._set(ctx, "magnification", float(P["disc_mag"]), "beam_rock: disc magnification")
        d = self._place(ctx, target_nm, "beam_rock coarse placement")
        # ---- least-confusion setting of the beam as found (coarse scan, beam-shape eye)
        rows = []
        for I in P["size_scan_intensities"]:
            self._set(ctx, "intensity", float(I), "beam_rock: coarse condenser scan")
            sh = self._shape(ctx, "beam_rock coarse condenser scan")
            rows.append((float(I), float(sh["a_nm"]), float(sh["b_nm"]), bool(sh["valid"])))
        okr = [r for r in rows if r[3]]
        if not okr:
            raise RouteError("condenser scan: the beam-shape eye saw no valid beam at any scanned intensity")
        Ic0 = min(okr, key=lambda r: r[1])[0]
        tr.estimate("response.intensity->beam_axes", rows, None, status="measured_on_spot", least_confusion=Ic0,
                    columns="intensity, long semi-axis nm, short semi-axis nm, valid")
        # ---- condenser astigmatism
        if P["stig_correct"] and "condenser_stigmator" in getattr(ctx.instrument.config, "controls", {}):
            self._stigmate(ctx, Ic0)
        # ---- crossover of the (round) beam and the setting for the wanted radius
        scan = []
        for off in P["crossover_scan_offsets"]:
            self._set(ctx, "intensity", float(Ic0 + off), "beam_rock: crossover scan")
            sh = self._shape(ctx, "beam_rock crossover scan")
            scan.append((float(Ic0 + off), float(sh["radius_nm"]), bool(sh["valid"])))
        cf = condenser.fit_crossover([r[0] for r in scan], [r[1] for r in scan], [r[2] for r in scan])
        if cf["ok"]:
            I_sel, how = condenser.setting_for_radius(cf, float(P["disc_radius_nm"]), int(P["disc_side"])), "crossover fit"
        else:
            I_sel, _, how = condenser.pick_setting([r[0] for r in scan], [r[1] for r in scan], [r[2] for r in scan],
                                                   float(P["disc_radius_nm"]))
        tr.estimate("response.intensity->beam_disc_radius", scan, None, status="measured_on_spot", fit=cf, chosen=I_sel,
                    how=how)
        if I_sel is None:
            raise RouteError("crossover scan: no valid beam at any scanned intensity")
        self.intensity = float(I_sel)
        self._set(ctx, "intensity", self.intensity, "beam_rock: disc radius %.0f nm (%s)" % (float(P["disc_radius_nm"]), how))
        d = self._disc(ctx, "beam_rock disc at the chosen size")
        if not d["valid"]:
            raise RouteError("disc not seen at the chosen intensity %.4f" % self.intensity)
        d = self._place(ctx, target_nm, "beam_rock placement at the disc magnification")
        self._set(ctx, "magnification", float(P["place_mag"]), "beam_rock: placement at the particle's magnification")
        d = self._disc(ctx, "beam_rock disc at the placement magnification")
        if not d["valid"]:
            raise RouteError("disc not seen at the placement magnification %g x" % float(P["place_mag"]))
        tr.estimate("view_centre_shift_between_mags_nm", [float(d["centre_nm"][0] - target_nm[0]), float(d["centre_nm"][1] - target_nm[1])],
                    None, mags=[float(P["disc_mag"]), float(P["place_mag"])], status="measured_on_spot",
                    note="disc position at the placement magnification after it was placed at the disc magnification")
        self.J = self._jacobian(ctx, d, min(float(P["jacobian_step_nm"]), 0.25 * d["half_field_nm"]))   # fine Jacobian
        d = self._place(ctx, target_nm, "beam_rock placement")
        lo, hi = P["disc_radius_range_nm"]
        self.disc_ok = bool(lo <= d["radius_nm"] <= hi)
        self.disc = d
        tr.estimate("beam_rock_disc", {"radius_nm": d["radius_nm"], "centre_nm": list(d["centre_nm"]),
                                       "target_nm": [float(x) for x in target_nm], "intensity": self.intensity,
                                       "radius_in_range": self.disc_ok}, d.get("radius_sigma_nm"))
        return d

    def _stigmate(self, ctx, Ic0):
        """Null the ellipticity vector of the beam with the condenser stigmator (response measured on the spot)."""
        P, tr = self.P, ctx.tracer
        sh = None
        for off in P["stig_intensity_offsets"]:
            self._set(ctx, "intensity", float(Ic0 + off), "beam_rock: beam shape off the crossover")
            sh = self._shape(ctx, "beam_rock beam shape (astigmatism)")
            if sh["valid"]:
                break
        if sh is None or not sh["valid"]:
            tr.note("beam_rock: beam shape not measurable off the crossover; stigmator left as found")
            return
        e0 = np.asarray(sh["ellipticity"], float)
        before = float(np.hypot(*e0))
        if before <= float(P["stig_tol"]):
            self.report["stigmator"] = {"before": before, "after": before, "changed": False}
            return
        s0, step = self.stig.copy(), float(P["stig_probe_step"])
        self.stig_changed = True
        probes = []
        for k in range(2):
            dv = np.zeros(2); dv[k] = step
            self._set(ctx, "condenser_stigmator", tuple(map(float, s0 + dv)), "beam_rock: stigmator response probe")
            pk = self._shape(ctx, "beam_rock stigmator response")
            if not pk["valid"]:
                self._set(ctx, "condenser_stigmator", tuple(map(float, s0)), "beam_rock: stigmator back")
                tr.note("beam_rock: stigmator probe lost the beam; stigmator left as found")
                return
            probes.append((dv, pk["ellipticity"]))
        R = condenser.stigmator_response(e0, probes)
        tr.estimate("response.condenser_stigmator->beam_ellipticity", R.tolist(), None, status="measured_on_spot")
        e, cur = e0, s0
        for it in range(int(P["stig_iters"])):
            try:
                cur = cur + condenser.stigmator_step(e, R, float(P["stig_max_step"]))
            except ValueError as ex:
                tr.note("beam_rock: %s" % ex)
                break
            self._set(ctx, "condenser_stigmator", tuple(map(float, cur)), "beam_rock: null the astigmatism (%d)" % it)
            sh = self._shape(ctx, "beam_rock beam shape after the stigmator step")
            if not sh["valid"]:
                e = np.full(2, np.nan)                             # round beam larger than the field: not measured
                break
            e = np.asarray(sh["ellipticity"], float)
            if np.hypot(*e) <= float(P["stig_tol"]):
                break
        self.stig = cur
        self._set(ctx, "condenser_stigmator", tuple(map(float, cur)), "beam_rock: stigmator set")
        self.report["stigmator"] = {"before": before, "after": float(np.hypot(*e)), "changed": True,
                                    "value": [float(cur[0]), float(cur[1])]}
        tr.estimate("beam_ellipticity", float(np.hypot(*e)), None, before=before, tol=float(P["stig_tol"]))

    def _jacobian(self, ctx, d0, step_nm):
        """Disc displacement (nm) per unit beam shift (m), two steps towards the frame centre."""
        J_guess_step = float(step_nm) * 1e-9
        probes = []
        for k in range(2):
            e = np.zeros(2)
            e[k] = -J_guess_step if d0["centre_nm"][k] > 0 else J_guess_step
            self._set(ctx, "beam_shift", tuple(map(float, self.bs0 + e)), "beam_rock: beam-shift response probe")
            dk = self._disc(ctx, "beam_rock beam-shift response")
            if not dk["valid"]:
                raise RouteError("beam-shift response probe lost the disc")
            probes.append((e, dk["centre_nm"]))
        self._set(ctx, "beam_shift", tuple(map(float, self.bs0)), "beam_rock: beam-shift response probe back")
        J = pivot.shift_jacobian(d0["centre_nm"], probes)
        ctx.tracer.estimate("response.beam_shift->beam_disc_centre", (J * 1e-9).tolist(), None, status="measured_on_spot",
                            unit="nm per nm")
        return J

    # ------------------------------------------------------------------------------------------------ 2. pivot
    def _pivot(self, ctx):
        P, tr = self.P, ctx.tracer
        ref = np.asarray(self.disc["centre_nm"], float)
        ladder = [float(a) for a in P["pivot_ladder_mrad"]]
        last = None
        for li, amp in enumerate(ladder):
            final = li == len(ladder) - 1
            for it in range(int(P["pivot_iters"]) if final else 1):
                tilts = np.array([[amp, 0.0], [-amp, 0.0], [0.0, amp], [0.0, -amp]])
                discs = []
                for t in tilts:
                    self._tilt(ctx, t, "beam_rock pivot %.0f mrad" % amp)
                    d = self._disc(ctx, "beam_rock pivot %.0f mrad" % amp)
                    if not d["valid"]:
                        self._tilt(ctx, (0.0, 0.0), "beam_rock pivot: back")
                        raise RouteError("pivot calibration: disc lost at %.0f mrad (compensation %s m/mrad)"
                                         % (amp, np.round(self.C, 12).tolist()))
                    discs.append(d["centre_nm"])
                last = pivot.update(self.C, self.J, tilts, discs, ref, float(P["pivot_tol_nm"]))
                tr.estimate("response.beam_tilt->beam_disc_centre", last.response.params, None,
                            status="measured_on_spot", amplitude_mrad=amp, iteration=it, residual_nm=last.max_residual_nm,
                            walk_nm_per_mrad=last.W.tolist(), ok=last.ok)
                self.C = last.C
                if final and last.ok:
                    break
        self._tilt(ctx, (0.0, 0.0), "beam_rock pivot: back to zero tilt")
        self.report["pivot"] = {"residual_nm": last.max_residual_nm, "ok": bool(last.ok), "amplitude_mrad": ladder[-1],
                                "uncompensated_nm_per_mrad": last.response.params["nm_per_mrad"]}
        if not last.ok and last.max_residual_nm > float(P["pivot_degraded_nm"]):
            raise RouteError("pivot calibration: disc still moves %.1f nm at %.0f mrad after %d iterations (limit %.1f)"
                             % (last.max_residual_nm, ladder[-1], int(P["pivot_iters"]), float(P["pivot_degraded_nm"])))
        return bool(last.ok)

    # ------------------------------------------------------------------------------------------------ 3-4. series
    def _diffraction(self, ctx):
        P = self.P
        self._set(ctx, "magnification", float(P["place_mag"]), "beam_rock: enter diffraction from the placement magnification")
        if ctx.instrument.read("beam_stop") != "retracted":
            self._set(ctx, "beam_stop", "retracted", "beam_rock: no beam stop (screen camera)")
        self._set(ctx, "projector_mode", "diffraction", "beam_rock: diffraction")
        self._set(ctx, "camera_length", float(P["camera_length_m"]), "beam_rock: camera length")

    def _detector(self, ctx):
        raw = (getattr(ctx.instrument.config, "raw", None) or {}).get("detectors", {}).get("flucam", {}) or {}
        return float(raw.get("acceptance_radius_frac", 1.0)), raw.get("saturation_counts")

    def _series(self, ctx, label, rings, centre_mrad=(0.0, 0.0), with_probe=True, with_demand=True):
        """Acquire one series; returns dict(frames, tilts, exposure, track series)."""
        P, tr = self.P, ctx.tracer
        acc_frac, sat = self._detector(ctx)
        sat_level = None if sat is None else float(P["saturation_fraction"]) * float(sat)
        frames, tilts = [], []
        # centre frame; the first one sets the exposure (brightest pixel at a fraction of saturation)
        self._tilt(ctx, centre_mrad, "%s: centre" % label)
        if getattr(self, "exposure", None) is None:
            det = ctx.instrument.config.detectors.get("flucam")
            lo, hi = (getattr(det, "exposure_range_s", None) or (1e-3, 10.0))
            e = float(P["exposure_start_s"])
            for k in range(int(P["exposure_retakes"]) + 1):
                f = self._flucam(ctx, "%s centre (exposure %d)" % (label, k), e)
                self.exposure = e
                if sat is None:
                    break
                top = max(float(np.max(f.pixels)), 1.0)
                new = float(min(hi, max(lo, e * float(P["pattern_peak_fraction"]) * float(sat) / top)))
                if top < sat_level and abs(new / e - 1.0) < 0.3:
                    break
                if k == int(P["exposure_retakes"]):
                    if top >= sat_level:
                        tr.note("%s: screen camera still saturated at %.4f s" % (label, e))
                    break
                e = new
            tr.estimate("pattern_exposure_s", self.exposure, None, brightest_counts=float(np.max(f.pixels)),
                        target_fraction=float(P["pattern_peak_fraction"]), saturation_counts=sat)
        else:
            f = self._flucam(ctx, "%s centre" % label, self.exposure)
        frames.append(f); tilts.append(np.asarray(centre_mrad, float))
        px = float(f.sampling.pixel)
        n = min(np.asarray(f.pixels).shape)
        acceptance = (acc_frac * n / 2.0 - float(P["eye"].get("acceptance_margin_px", track_eye.DEFAULTS["acceptance_margin_px"]))) * px
        eye_params = dict(P["eye"], acceptance_radius_frac=acc_frac, saturation=sat_level)

        def take(tl, what):
            for t in tl:
                self._tilt(ctx, t, "%s: %s" % (label, what))
                frames.append(self._flucam(ctx, "%s %s (%.1f, %.1f) mrad" % (label, what, t[0], t[1]), self.exposure))
                tilts.append(np.asarray(t, float))

        def look():
            # a walk gain measured earlier in this run (same optical state) is a prior, never an assumed constant
            ser = track_eye.track_series([np.asarray(x.pixels, float) for x in frames], px, np.array(tilts),
                                         self.exposure, walk_gain_prior=getattr(self, "walk_prior", None), **eye_params)
            if getattr(self, "walk_prior", None) is None and ser.walk_gain is not None \
                    and ser.walk_pairs >= int(P["walk_prior_min_pairs"]) and len(frames) >= int(P["walk_prior_min_frames"]):
                self.walk_prior = complex(ser.walk_gain)
            return ser

        def planned(raw_tilts, ser):
            origin = ser.beam_mrad[0] if np.isfinite(ser.beam_mrad[0]).all() else np.zeros(2)
            B = ser.beam_response if ser.beam_response is not None else self.M
            motion = B + tilt_series.gain_matrix(ser.walk_gain)
            try:
                tl, sc, keep = tilt_series.plan(raw_tilts, origin, motion, acceptance, float(P["keep_radius_mrad"]),
                                                float(P["min_ray_scale"]))
            except ValueError as ex:
                raise RouteError("%s: %s" % (label, ex))
            tr.estimate("beam_rock_series_plan", {"n": int(keep.sum()), "dropped": int((~keep).sum()),
                                                  "min_scale": float(sc.min()) if len(sc) else 1.0,
                                                  "origin_mrad": origin.tolist(), "motion": motion.tolist(),
                                                  "acceptance_mrad": acceptance}, None, series=label)
            return tl[keep]

        pr = P.get("probe_ring") or {}
        if with_probe and pr.get("n"):
            take(tilt_series.ring(int(pr["n"]), float(pr["tilt_mrad"]), centre_mrad, math.radians(float(pr.get("phase_deg", 0.0)))),
                 "probe ring")
        ser = look()
        for rg in rings:
            raw = tilt_series.ring(int(rg["n"]), float(rg["tilt_mrad"]), centre_mrad, math.radians(float(rg.get("phase_deg", 0.0))))
            take(planned(raw, ser), "ring %.0f mrad" % float(rg["tilt_mrad"]))
            ser = look()
        dp = P.get("demand_probes") or {}
        if with_demand and int(dp.get("max_tracks", 0)) > 0 and ser.n_tracks:
            T = np.array(tilts)
            sel = [t for t in ser.tracks if t.snr >= float(dp.get("min_snr", 8.0))
                   and np.hypot(*t.pos_mrad) <= float(dp.get("max_g_mrad", 23.0)) and np.isfinite(t.I).any()]
            if sel:
                raw = tilt_series.rocking_probes([t.pos_mrad for t in sel], [T[int(np.nanargmax(t.I))] for t in sel],
                                                 dp.get("steps_mrad", (-6.0, -3.0, 3.0, 6.0)), max_tracks=int(dp["max_tracks"]),
                                                 weights=[float(np.nanmax(t.I)) for t in sel])
                if len(raw):
                    take(planned(raw, ser), "probe on demand")
                    ser = look()
        self._tilt(ctx, (0.0, 0.0), "%s: back to zero tilt" % label)
        tr.estimate("spot_tracks", {"n_tracks": ser.n_tracks, "n_static": len(ser.static), "n_frames": len(frames),
                                    "walk_gain": None if ser.walk_gain is None else [ser.walk_gain.real, ser.walk_gain.imag],
                                    "walk_pairs": ser.walk_pairs,
                                    "beam_response": None if ser.beam_response is None else ser.beam_response.tolist(),
                                    "beam_centre_mrad": ser.beam_mrad[0].tolist(),
                                    "tracks": [{"pos_mrad": t.pos_mrad.round(2).tolist(), "n": t.n_detected, "snr": round(t.snr, 1)}
                                               for t in ser.tracks[:16]], **ser.quality},
                    None, eye="spot_tracks@%s" % track_eye.VERSION, series=label, exposure_s=self.exposure)
        return {"frames": frames, "tilts": np.array(tilts), "series": ser}

    def _fit(self, ctx, label, tilts, ser, phases, lam, tau):
        """Best fit over the candidate phases. Returns (fit, phase object, trusted, reasons)."""
        P, tr = self.P, ctx.tracer
        dm, _ = osolve._za()
        if ser.n_tracks == 0:
            return None, None, False, ["no reflections tracked"]
        pos = np.array([t.pos_mrad for t in ser.tracks])
        I = np.array([t.I for t in ser.tracks]).T
        sI = np.array([t.sigma_I for t in ser.tracks]).T
        obs = np.array([t.observable for t in ser.tracks]).T
        nseen = [t.n_detected for t in ser.tracks]
        beam_tilts = np.asarray(tilts, float) @ self.M.T                 # nominal control values -> beam frame
        best = None
        for name in phases:
            ph = dm.load_phase(name)
            f = rocking_fit.fit(pos, I, sI, obs, beam_tilts, ph, lam, tau_mrad=tau, n_seen=nseen, **dict(P["fit"]))
            ok, why = rocking_fit.trusted(f, float(P["min_explained"]), float(P["min_rocking_correlation"]),
                                          float(P["min_margin"]), float(P["max_sigma_mrad"]), int(P["min_tracks"]))
            key = (ok, f.ok, f.explained)
            if best is None or key > best[0]:
                best = (key, f, ph, ok, why)
        _, f, ph, ok, why = best
        tr.estimate("crystal_tilt_mrad", None if not f.ok else f.tilt_mrad.tolist(), None if not f.ok else f.sigma_mrad,
                    series=label, phase=f.phase, ok=f.ok, trusted=ok, why=why, thickness_nm=f.thickness_nm,
                    explained=f.explained, rocking_correlation=f.rocking_correlation, margin=f.margin,
                    rival_mrad=None if f.rival_mrad is None else f.rival_mrad.tolist(), n_tracks=f.n_tracks,
                    n_given=f.n_given, lattice_origin_mrad=f.origin_mrad.tolist(), cond=f.cond, reason=f.reason,
                    solver="rocking_fit", model="edmore_twobeam (labelled gray zone)", frame="beam")
        return f, ph, ok, why

    # ------------------------------------------------------------------------------------------------ 5. move
    def _move(self, ctx, a_deg, b_deg, why):
        inst = ctx.instrument
        inst.apply(Action("stage_alpha", math.radians(a_deg), reason=why))
        inst.apply(Action("stage_beta", math.radians(b_deg), reason=why))
        return _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))

    def _approach(self, ctx, a_t, b_t, why):
        P = self.P
        a, b = _deg(ctx.instrument.read("stage_alpha")), _deg(ctx.instrument.read("stage_beta"))
        for (ma, mb) in zp.approach_plan(a, b, a_t, b_t, tuple(P["approach_sign"]), float(P["pre_deg"])):
            a, b = self._move(ctx, ma, mb, why)
        for _ in range(2):
            c = zp.correction(a, b, a_t, b_t, tuple(P["approach_sign"]), 0.15)
            if c is None:
                break
            if c == "reapproach":
                sa, sb = P["approach_sign"]
                self._move(ctx, a_t - sa * P["pre_deg"], b_t - sb * P["pre_deg"], why + " (re-approach)")
                a, b = self._move(ctx, a_t, b_t, why + " (re-approach)")
            else:
                a, b = self._move(ctx, c[0], c[1], why + " (forward correction)")
        return a, b

    def _target(self, ctx, f, ph, kin):
        """Stage target for the zone the fit points at: the zone planner on the indexed orientation when the tracks
        index and its nearest zone agrees with the measured tilt; else straight from the measured tilt."""
        P, tr = self.P, ctx.tracer
        a, b = _deg(ctx.instrument.read("stage_alpha")), _deg(ctx.instrument.read("stage_beta"))
        direct = rocking_fit.stage_target(f.tilt_mrad, a, b, kin)
        R, idx = rocking_fit.orientation(f, ph, a, b, kin)
        zone = None
        if R is not None:
            zs = zp.reachable_zones(R, ph.A, kin, a, b, max_index=int(P["max_index"]))
            if zs and abs(zs[0]["dist_mrad"] - f.magnitude_mrad) <= max(3.0 * f.sigma_mrad, 2.0) and direct is not None \
                    and math.hypot(zs[0]["alpha"] - direct[0], zs[0]["beta"] - direct[1]) * 17.45 <= max(3.0 * f.sigma_mrad, 2.0):
                zone = zs[0]
        tr.estimate("zone_target", {"uvw": None if zone is None else zone["uvw"], "phase": f.phase,
                                    "alpha_deg": None if direct is None else (zone or {"alpha": direct[0]})["alpha"],
                                    "beta_deg": None if direct is None else (zone or {"beta": direct[1]})["beta"],
                                    "dist_mrad": f.magnitude_mrad, "indexed": None if idx is None else idx.n_matched,
                                    "index_rms_deg": None if idx is None else idx.rms_deg,
                                    "source": "zone_planner" if zone is not None else "measured tilt (not indexed)"},
                    None, stage="beam_rock")
        if zone is not None:
            return (zone["alpha"], zone["beta"]), zone["uvw"], R
        return direct, None, R

    # ------------------------------------------------------------------------------------------------ the route
    def _run(self, ctx, t0):
        P, b, tr, inst = self.P, ctx.belief, ctx.tracer, ctx.instrument
        lib = list(P["phase_library"] or ())
        if not lib:
            return StageResult("failed", b, note="no phase_library configured (pipeline params); nothing to fit against")
        pri = ctx.priors or None
        phases = [p for p in (pri.get("phases", []) if pri else []) if p in lib] or lib
        cfg = inst.config
        lam = float(getattr(cfg, "wavelength_nm", 0.0019687) or 0.0019687)
        r = cfg.response("beam_tilt", "beam_direction") if hasattr(cfg, "response") else None
        self.M = np.asarray((r.params or {}).get("matrix", np.eye(2)), float) if r is not None else np.eye(2)
        m_status = getattr(r, "status", "unknown") if r is not None else "unknown"
        rt = b.get("beam_tilt_residual_mrad")
        tau = (0.0, 0.0) if rt is None else (float(rt[0]), float(rt[1]))
        kin = zp.Kinematics()
        self.exposure = None
        # ---- 1. particle and disc
        target = np.asarray(b.get("particle_offset_nm", np.zeros(2)), float)[:2]
        if P["recentre_before"]:
            off = self._recentre(ctx, "before the disc is placed")
            if off is None:
                return StageResult("failed", b, note="particle not seen in the re-centring image before the series")
            target = off
        d = self._setup_disc(ctx, target)
        # ---- 2. pivot
        pivot_ok = self._pivot(ctx)
        degraded = [] if pivot_ok else ["pivot residual %.1f nm" % self.report["pivot"]["residual_nm"]]
        if not self.disc_ok:
            degraded.append("disc radius %.0f nm outside %s" % (d["radius_nm"], tuple(P["disc_radius_range_nm"])))
        # ---- 3-5. series, fit, move, verify
        fit, ph, zone_uvw, R_c = None, None, None, None
        moves, verified, last_u = 0, False, float("nan")
        rings, label, with_probe = list(P["rings"]), "rocking series", True
        while True:
            if self._left(ctx) < float(P["series_reserve_s"]):
                degraded.append("stage time ran out before %s" % label)
                break
            self._diffraction(ctx)
            s = self._series(ctx, label, rings, with_probe=with_probe)
            tilts, ser = s["tilts"], s["series"]
            f, phx, ok, why = self._fit(ctx, label, tilts, ser, phases, lam, tau)
            if f is not None and f.ok and moves == 0 and P["refine_rings"] and self._left(ctx) > float(P["series_reserve_s"]):
                s2 = self._series(ctx, "refinement series", list(P["refine_rings"]), centre_mrad=tuple(f.tilt_mrad @ np.linalg.inv(self.M).T),
                                  with_probe=False)
                all_frames = s["frames"] + s2["frames"]
                tilts = np.r_[s["tilts"], s2["tilts"]]
                acc_frac, sat = self._detector(ctx)
                ser = track_eye.track_series([np.asarray(x.pixels, float) for x in all_frames], float(all_frames[0].sampling.pixel),
                                             tilts, self.exposure, **dict(P["eye"], acceptance_radius_frac=acc_frac,
                                                                          saturation=None if sat is None else float(P["saturation_fraction"]) * float(sat)))
                f, phx, ok, why = self._fit(ctx, "rocking + refinement series", tilts, ser, phases, lam, tau)
            row = {"label": label, "n_frames": int(len(tilts)), "n_tracks": int(ser.n_tracks),
                   "walk_gain": None if ser.walk_gain is None else [ser.walk_gain.real, ser.walk_gain.imag],
                   "beam_response": None if ser.beam_response is None else ser.beam_response.tolist(),
                   "tilt_mrad": None if (f is None or not f.ok) else f.tilt_mrad.tolist(),
                   "sigma_mrad": None if (f is None or not f.ok) else f.sigma_mrad, "trusted": bool(ok), "why": why,
                   "explained": None if f is None else f.explained,
                   "rocking_correlation": None if f is None else f.rocking_correlation,
                   "stage_deg": [_deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))]}
            self.report["series"].append(row)
            if not ok:
                if moves == 0:
                    return StageResult("failed", b, note="%s: no trusted rocking fit (%s); stage not moved; %d screen frames"
                                                         % (label, "; ".join(why), self.n_flucam))
                degraded.append("verification fit not trusted (%s)" % "; ".join(why))
                break
            fit, ph = f, phx
            last_u = fit.magnitude_mrad
            if moves > 0:
                verified = bool(last_u <= float(P["verify_mrad"]))
            if last_u <= float(P["converge_mrad"]) or moves >= int(P["max_moves"]):
                if moves == 0:
                    verified = True                                # measured on the zone without a move
                break
            if last_u > float(P["max_move_mrad"]):
                degraded.append("measured tilt %.0f mrad above max_move_mrad" % last_u)
                break
            tgt, uvw, R = self._target(ctx, fit, ph, kin)
            if tgt is None:
                degraded.append("zone outside the holder range")
                break
            zone_uvw, R_c = uvw or zone_uvw, (R if R is not None else R_c)
            a0, b0 = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
            a1, b1 = self._approach(ctx, tgt[0], tgt[1], "beam_rock: to the zone (%s)" % (uvw,))
            moves += 1
            self.report["moves"].append({"from_deg": [a0, b0], "to_deg": [a1, b1], "measured_tilt_mrad": fit.tilt_mrad.tolist(),
                                         "zone": uvw})
            # the particle may have moved in the image (tilt walk, drift): re-centre, disc back on it
            off = self._recentre(ctx, "after the stage tilt")
            if off is None:
                degraded.append("particle not seen after the stage tilt; no verification")
                break
            self._condensed(ctx, "beam_rock: condensed illumination after the re-centre")
            self._set(ctx, "magnification", float(P["place_mag"]), "beam_rock: placement magnification")
            self.disc = self._place(ctx, off, "beam_rock placement after the tilt")
            rings, label, with_probe = list(P["verify_rings"]), "verification series %d" % moves, False
        # ---- belief and status
        a, bb = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
        if fit is not None:
            if R_c is not None:
                b.set("crystal_R", np.asarray(R_c).ravel(), np.eye(9) * (max(fit.sigma_mrad, 0.1) * 1e-3) ** 2, cause="beam_rock fit")
            b.set("zone_target_deg", [a, bb], np.eye(2) * 1e-4, cause="beam_rock final tilt")
            b.notes.update({"zone_uvw": zone_uvw, "phase": fit.phase, "s6_verify_offset_mrad": last_u if moves else None,
                            "tau_source": "S4 residual" if rt is not None else "unknown(assumed 0)",
                            "orientation_method": "beam_rock"})
        if m_status not in ("known", "calibrated", "measured_on_spot"):
            degraded.append("beam_tilt -> beam_direction response is %s" % m_status)
        tr.estimate("s6_verify", {"offset_mrad": last_u, "ok": verified, "moves": moves, "method": "beam_rock"}, None,
                    note="crystal tilt from the last rocking series (taken after the last stage move when moves > 0)")
        status = "ok" if (verified and not degraded) else ("degraded" if (moves > 0 or verified) else "failed")
        return StageResult(status, b, criteria={"verify_offset_mrad": (last_u, float(P["verify_mrad"]), verified),
                                                "pivot_residual_nm": (self.report["pivot"]["residual_nm"], float(P["pivot_tol_nm"]), pivot_ok)},
                           note="beam rocking: phase %s zone %s, %d move(s), last measured tilt %.2f mrad, %d screen frames, "
                                "pivot residual %.1f nm%s" % (None if fit is None else fit.phase, zone_uvw, moves, last_u,
                                                              self.n_flucam, self.report["pivot"]["residual_nm"],
                                                              ("; NOT ok: " + "; ".join(degraded)) if degraded else ""))


STAGE_CLASS = BeamRockStage
