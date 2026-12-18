"""S5 diffraction setup (workstream C): a condensed disc on the particle, the direct beam under the beam stop, the dose
verified on the screen camera first, then on the logged camera. Leaves the column in diffraction, ready for S6, and
saves the imaging state in ``belief.notes["s5_saved"]`` so S6 (or ``restore_imaging``) puts imaging back exactly.

Measured basis (reports/diff_experiments_3_11.md):
- the transmitted beam lands 25-35 % of the half-field off the frame centre; the stop at the centre misses it, so
  every unstopped Ceta frame is 2e4-1e5 e/px/s; centred under the stop it is 2e2-6e2 (spot 9) / 1.4e3-4.1e3 (spot 6);
- image shift in diffraction moves the pattern linearly (0.1 Flucam px/nm, y mirrored); beam shift moves the disc
  1:1 in specimen nm; the imaging view returns to < 1 nm after a diffraction excursion with no stage move;
- any deflector change in diffraction can bring the direct beam out from under the stop -> re-probe.

Policy: the disc is placed with BEAM SHIFT (the stage, and therefore the imaging view, does not move). Responses
(beam shift -> disc position in the image; image shift -> pattern position) are measured on the spot with one known
step per axis on the screen camera (unlogged). The beam-tilt null (S4) must run BEFORE this stage: a beam-tilt change
moves the disc 36-275 nm/mrad. No deflector change after this stage except by ``restore_imaging``.
"""
from __future__ import annotations

import math
import time

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageContext, StageResult
from emloop.core.types import AcquisitionRequest, Action
from emloop.eyes import beam_disc as disc_eye
from emloop.eyes import spots as spot_eye
from emloop.solvers import bragg_bound as bragg
from emloop.solvers import placement
from emloop.stages.common import acquire_safe

DEFAULTS = {
    "spot": 9, "intensity": 0.4975,            # disc r ~50 nm on this column (library: 0.4975 -> 52 nm); measured each run
    "disc_r_range_nm": (20.0, 1000.0),         # imaging-apparent radius (Flucam blur): ~445 nm measured for a 52 nm disc
    "search_mags": (59000.0, 21500.0, 9500.0, 4000.0, 2000.0),
    "search_exposure_s": 0.2,
    "camera_length_m": 0.38,                   # half-field 26 mrad: all first-order shells of MgO/Au/ZnO
    "probe_size_px": 512, "probe_exposure_s": 0.05,
    "ceta_probe_exposure_s": 0.002,
    "stop_drop_min": 20.0,                     # peak must drop >= 20x once the direct beam is under the stop
    "allow_spot6": False,                      # rule A: never raise the current for diffraction
    "intensity_diffraction": 0.48,             # wide disc in diffraction: r 251-337 nm measured (covers ~190 nm offset)
    "c2_aperture_um": 50,                      # current x (50/150)^2; spot readback stays 9 for 10/11 (measured)
    "diffraction_states": ((9, 0.38), (9, 0.53)),  # CL 0.53 -> 0.59 on this column; 0.75/1.05 lost the stop (measured)
    "bragg_margin": 2.0,
    "screen_blur_factor": 3.5,                 # = guard flucam_blur_margin (config): compact peaks under-read on screen                       # worst-case Bragg bound x margin < damage limit
    "max_exposure_s": 10.0,                    # detector maximum; exposure costs no wall time on the twin (config fact)
    "first_exposure_s": 0.05, "direct_cal_exposure_s": 0.001,
    "stop_recentre_iters": 4,
    "size_k": 3.0, "placement_sigma_nm": 60.0,
    "search_levels": ((0.4975, 120.0, 1),),    # (intensity, step nm, half-width). Small level (0.49, 30 nm) missed live
                                               # (disc radius at 0.49 is seed-dependent 11-75 nm); off until sized
    # selection = beam (default) | sa | beam_on_target.
    # beam_on_target: the particle is centred, and the small disc placed on it, in an IMAGE TAKEN AT THE DIFFRACTION
    # IMAGE SHIFT (the mode switch + stop centring move the diffracting area 150-200 nm otherwise; phase 8). No signal
    # search, no aperture. Placement is re-checked for drift every bot_recheck_interval_s (S6 asks before patterns).
    "bot_ladder": ((59000.0, -20000.0, 80.0, 25.0), (150000.0, -4000.0, 80.0, 8.0)),   # mag, defocus nm, search nm, tol nm
    "bot_max_iter": 4,
    "bot_regrab_ladder": ((2.0, 1.0), (4.0, 2.0)),   # as S3: (exposure x, defocus-offset x) when the eye sees nothing
    "bot_mag_change_sigma_nm": 30.0,                 # hand-over between ladder rungs (identity gate), as S3
    "bot_guess_sigma_floor_nm": 15.0,                # S7's first look: prediction sigma, at least this (drift, tilt)
    "bot_probe_nm": 100.0,           # image-shift probe step for the particle-image response
    "bot_search_min_nm": 60.0,       # search window around the predicted position (>= 3 sigma of the prediction)
    "bot_disc_iters": 3,
    "bot_disc_tol_nm": 6.0,
    "bot_centre_fraction": 0.15,     # unique only if |disc - particle| + 2 sigma <= this x measured disc radius
    "bot_neighbour_margin_nm": 30.0, # ... and the nearest other candidate is outside radius + error + this
    "bot_recheck_interval_s": 20.0,  # drift 0.2-0.3 nm/s measured; <= 0 disables the re-checks
    "bot_recheck": (150000.0, -4000.0, 80.0, 15.0),     # re-check rung: mag, defocus nm, search nm, tol nm (|off| + 2 sigma)
    "bot_recheck_max_iter": 2,
    "bot_max_stop_shift_nm": 40.0,   # stop re-centring after the placement larger than this voids "unique"
    "selection": "beam",             # beam (default for the freeze) | sa: selected area at the diffraction image shift (opt-in; does NOT select: the lit disc, r 41-69 nm, is smaller than the 201 nm SA and sits 150-200 nm off the particle after the mode switch; tilt walk is <= 2 nm per 8 deg. reports/diff_experiments_3_11.md phase 8)
    "sa_mag": 9500,
    "sa_fine_mag": 59000,
    "sa_is_mag": 21500,              # SA centring at the diffraction image shift (field holds the displaced particle)
    "sa_is_probe_nm": 100.0,
    "sa_is_search_nm": 150.0,
    "sa_is_defocus_nm": -20000.0,    # S3's 59 kx contrast offset (particle eye needs it)        # particle search radius (image) for the image-shift response         # image-shift probe for the particle-image response            # fine centring where S3 centred the particle (same view centre)                  # magnification where the SA disc is seen whole
    "sa_exposure_s": 0.05,
    "sa_radius_nm_per_um": 21.3,     # selected radius per um of SA diameter at the specimen (calibrated: experiment E6, before the run)
    "sa_centre_tol_nm": 15.0,
    "sa_centre_iters": 3,
    "sa_probe_um": 1.0,              # mechanism probe step for the image response
    "sa_attr_margin_nm": 30.0,
    "sa_attr_drop_max": 0.1,
    "sa_max_image_shift_nm": 30.0,   # stop-centring image shift above this voids the SA attribution (unmeasured)
    "sa_wide": False,                # wide-beam SA route: opt-in (202: C2 150 bound 558 e/px/s but no Bragg signal seen)
    "sa_illum_intensity": 0.75,
    "sa_flucam_exposure_s": 0.2,     # screen frames on the faint SA-limited direct beam (0.05 s: max 10 counts)      # wide illumination (covers the selected area many times over)
    "sa_c2_steps_um": (70, 150),     # more current, each only after a measured safe bound
    "sa_signal_floor": 1.0e4,        # typical on-target Bragg signal (c/s) at the search state; 5 % of it = none         # displaced-SA signal / centred signal below this -> attribution verified
    "search_edge_extensions": 0,                               # grid walk off by default: it finds neighbours
    "disc_r_max_nm": 210.0,          # largest diffraction-mode disc radius measured at the search intensity
    "second_cell_max": 0.05,         # a second map cell above this fraction of the best = a second crystal
    "wobble_alpha_deg": (2.0, -2.0),
    "damage_rate": 1.0e5, "target_peak_e_frame": 1000.0,
    "disc_tol_nm": 4.0,
    "size_scan": False, "size_scan_mag": 59000.0, "size_scan_range": (0.455, 0.500), "size_scan_step": 0.0025,
    "disc_r_target_nm": 50.0, "disc_r_target_range_nm": (25.0, 100.0),
    "pattern_size_px": 512,
}
SAVE = ("projector_mode", "magnification", "spot", "intensity", "beam_shift", "image_shift", "beam_stop", "c2_aperture",
        "sa_aperture")


def _save_state(inst) -> dict:
    out = {}
    for c in SAVE:
        try:
            out[c] = inst.read(c)
        except Exception:                                  # e.g. a control readable only in one mode
            out[c] = None
    return out


def _try_read(inst, c):
    try:
        return inst.read(c)
    except Exception:
        return None


class SelectedArea:
    """Selected-area aperture through the adapter controls sa_aperture (insert/retract), sa_aperture_um (size) and
    sa_position_m (mechanism position; readable and settable only while inserted)."""

    def __init__(self, inst, tracer):
        self.inst, self.tr = inst, tracer
        ctl = inst.config.controls.get("sa_aperture_um") if hasattr(inst.config, "controls") else None
        if ctl is None or "sa_position_m" not in inst.config.controls:
            raise KeyError("instrument config has no sa_aperture_um / sa_position_m controls")
        self._sizes = sorted(float(v) for v in (ctl.values or ()))
        if not self._sizes:
            raise KeyError("sa_aperture_um has no values")

    def sizes_um(self):
        return list(self._sizes)

    def insert(self, reason):
        if _try_read(self.inst, "sa_aperture") != "inserted":
            self.inst.apply(Action("sa_aperture", "inserted", reason=reason))

    def retract(self, reason):
        if _try_read(self.inst, "sa_aperture") != "retracted":
            self.inst.apply(Action("sa_aperture", "retracted", reason=reason))

    def select(self, um, reason):
        self.inst.apply(Action("sa_aperture_um", float(um), reason=reason))

    def pos(self):
        q = self.inst.read("sa_position_m")
        return np.array([float(q[0]), float(q[1])])

    def move(self, xy, reason):
        self.inst.apply(Action("sa_position_m", (float(xy[0]), float(xy[1])), reason=reason))


def _stop_zone_mask(shape, tip_r=75.0, rod_w=32.0):
    ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]
    cx, cy = (nx - 1) / 2, (ny - 1) / 2
    return (np.hypot(xx - cx, yy - cy) < tip_r) | ((np.abs(xx - cx) < rod_w) & (yy > cy))


def summed_ceta(ctx, purpose, target_sum_e=200.0, max_frames=4):
    """adaptive_ceta, then -- only when the exposure is at its cap and the brightest pixel is below target_sum_e --
    more frames at the same state, SUMMED (each one a real, logged frame: N is reported as frames). N is set from
    the brightest-pixel target (a proxy for the weakest reflection's SNR), capped at max_frames.
    Returns (frame with summed pixels, total exposure, brightest e/frame of the first frame, N)."""
    import dataclasses
    from .common import acquire_safe
    b = ctx.belief
    f, exp, top_e = adaptive_ceta(ctx, purpose)
    cap = float(b.notes.get("diff_exposure_max_s", 10.0))
    n = 1
    if exp >= cap * 0.999 and top_e < target_sum_e:
        n = int(min(max_frames, math.ceil(target_sum_e / max(top_e, 1e-3))))
    if n <= 1:
        return f, exp, top_e, 1
    acc = np.asarray(f.pixels, float).copy()
    for i in range(n - 1):
        g = acquire_safe(ctx, AcquisitionRequest("ceta", int(b.notes.get("diff_size_px", 512)), exp,
                                                 purpose="%s (sum %d/%d)" % (purpose, i + 2, n)))
        acc += np.asarray(g.pixels, float)
    ctx.tracer.estimate("frames_summed", n, None, purpose=purpose, exposure_s=exp, brightest_e_first=top_e,
                        target_sum_e=target_sum_e)
    return dataclasses.replace(f, pixels=acc), exp * n, top_e, n


def adaptive_ceta(ctx, purpose, target_e=1500.0):
    """Logged pattern with adaptive exposure (rule 1): exposure is limited only by over-exposure, so scale it so
    the brightest pixel outside the stop shadow is <= target_e per frame, up to the detector maximum.
    The rate (damage) is bounded separately by S5. Returns (frame, exposure, brightest e/frame)."""
    from .common import acquire_safe
    b = ctx.belief
    exp = float(b.notes.get("diff_exposure_s", 0.05))
    f = acquire_safe(ctx, AcquisitionRequest("ceta", int(b.notes.get("diff_size_px", 512)), exp, purpose=purpose))
    img = np.asarray(f.pixels, float)
    cpe = f.sampling.counts_per_e or 1.0
    binning = float(f.meta.get("binning") or 1.0)
    out = img[~_stop_zone_mask(img.shape)]
    top_e = float(np.max(out)) / cpe / binning ** 2 if out.size else 0.0
    new = exp * target_e / max(top_e, 1e-3)
    b.notes["diff_exposure_s"] = float(min(float(b.notes.get("diff_exposure_max_s", 10.0)), max(0.002, new)))
    ctx.tracer.estimate("exposure_adapt", {"exposure_s": exp, "brightest_e_frame": top_e,
                                           "next_exposure_s": b.notes["diff_exposure_s"]}, None, frame_id=f.id)
    return f, exp, top_e


def signal_frame(ctx, purpose, snr_min=10.0):
    """Eye: integrated Bragg intensity outside the stop and the diffuse halo, per second, with its Poisson sigma."""
    f, exp, _ = adaptive_ceta(ctx, purpose)
    img = np.asarray(f.pixels, float)
    ny, nx = img.shape
    det = spot_eye.detect(img, f.sampling.pixel, ((nx - 1) / 2, (ny - 1) / 2), snr_min=snr_min)
    tot = float(det["I"].sum())
    return tot / exp, math.sqrt(max(tot, 1.0)) / exp, int(det["n"])


def restore_imaging(ctx: StageContext, reason: str = "restore imaging after diffraction") -> None:
    """Put back the imaging state saved by S5 (order: stop out, imaging, deflectors, illumination, mag)."""
    inst, saved = ctx.instrument, ctx.belief.notes.get("s5_saved")
    if not saved:
        return
    if saved.get("sa_aperture") is not None and _try_read(inst, "sa_aperture") != saved["sa_aperture"]:
        inst.apply(Action("sa_aperture", saved["sa_aperture"], reason=reason))
    for c, v in (("beam_stop", "retracted"), ("projector_mode", saved.get("projector_mode", "imaging"))):
        if inst.read(c) != v:
            inst.apply(Action(c, v, reason=reason))
    for c in ("c2_aperture", "image_shift", "beam_shift", "spot", "intensity", "magnification"):
        if c in saved and saved[c] is not None:
            inst.apply(Action(c, saved[c], reason=reason))
    ctx.belief.notes["diff_ready"] = False


class DiffSetupStage:
    name = "S5_diff_setup"
    requires: frozenset = frozenset()
    provides = frozenset({"beam_disc_radius_nm", "diff_ready"})

    def _flucam(self, ctx, purpose, exposure=None):
        P = self.P
        return ctx.instrument.acquire(AcquisitionRequest("flucam", int(P["probe_size_px"]),
                                                         float(exposure or P["probe_exposure_s"]), purpose=purpose))

    def _disc(self, ctx, purpose):
        f = self._flucam(ctx, purpose, self.P["search_exposure_s"])
        d = disc_eye.observe_disc(f.pixels, f.sampling.pixel)
        ctx.tracer.estimate("beam_disc", {"radius_nm": d["radius_nm"], "centre_nm": d["centre_nm"]},
                            d.get("radius_sigma_nm"), valid=d["valid"], frame_id=f.id, eye="beam_disc@0.1",
                            quality=d["quality"])
        return d, f

    def run(self, ctx: StageContext) -> StageResult:
        self.P = P = dict(DEFAULTS, **(ctx.params or {}))
        inst, tr, b = ctx.instrument, ctx.tracer, ctx.belief
        t0 = time.time()
        b.notes["diff_ready"] = False
        try:
            b.notes["s5_saved"] = _save_state(inst)
            return self._run(ctx, P, t0)
        except CameraRefused as ex:
            tr.note("S5: acquisition refused (%s); restoring imaging" % ex.verdict.rule)
            restore_imaging(ctx, "S5 failed: restore")
            return StageResult("failed", b, note="refused: %s" % ex.verdict.reason)
        except Exception as ex:                                     # a stage never raises
            tr.note("S5 error: %r" % ex)
            try:
                restore_imaging(ctx, "S5 error: restore")
            except Exception:
                pass
            return StageResult("failed", b, note="error: %r" % ex)

    def _sa_centre(self, ctx, P):
        """Imaging, wide beam as found: insert the SA, see its disc, centre it on the target (closed loop on the
        image), retract. Returns dict(sa, pos, radius_nm, residual_nm, R) or None (no usable SA)."""
        inst, tr, b = ctx.instrument, ctx.tracer, ctx.belief
        try:
            sa = SelectedArea(inst, tr)
            sizes = sa.sizes_um()
        except Exception as ex:
            tr.note("S5: no SA aperture (%r); beam route" % ex)
            return None
        size = float(b.notes.get("selected", {}).get("size_nm") or 20.0)
        need = size / 2 + 3 * float(P["sa_centre_tol_nm"])
        um = next((u for u in sizes if u * float(P["sa_radius_nm_per_um"]) > need), sizes[-1])
        target = np.asarray(b.get("particle_offset_nm", np.zeros(2)), float)[:2]
        mag0 = inst.read("magnification")
        inst.apply(Action("magnification", float(P["sa_mag"]), reason="S5 SA: see the selected area"))
        sa.insert("S5 SA: select the target area")
        sa.select(um, "smallest with radius > particle/2 + 3 tol")

        def look(tag):
            f = acquire_safe(ctx, AcquisitionRequest("ceta", int(P["probe_size_px"]), float(P["sa_exposure_s"]),
                                                     purpose="S5 SA %s" % tag))
            d = disc_eye.observe_disc(np.asarray(f.pixels, float), f.sampling.pixel)
            return d
        d0 = look("disc")
        if not d0["valid"]:
            tr.note("S5 SA: selected-area disc not seen in the image; beam route")
            sa.retract("S5 SA: not seen")
            inst.apply(Action("magnification", mag0, reason="S5 SA: back"))
            return None
        p0, c0 = sa.pos(), np.asarray(d0["centre_nm"], float)
        st = float(P["sa_probe_um"]) * 1e-6
        R = np.zeros((2, 2))
        for k in range(2):
            e = np.zeros(2); e[k] = st
            sa.move(p0 + e, "S5 SA: response probe")
            dk = look("response %s" % "xy"[k])
            R[:, k] = (np.asarray(dk["centre_nm"], float) - c0) / st
        tr.estimate("response.sa_position_nm_per_um", (R * 1e-6).tolist(), None, status="measured_on_spot")
        pos, c = p0.copy(), c0
        for it in range(int(P["sa_centre_iters"])):
            pos = pos + np.linalg.solve(R, target - c)
            sa.move(pos, "S5 SA: centre on the target (%d)" % it)
            d = look("centring %d" % it)
            c = np.asarray(d["centre_nm"], float)
            if np.hypot(*(c - target)) < float(P["sa_centre_tol_nm"]):
                break
        # Fine centring at the magnification where S3 centred the particle: the low-mag view centre is not the
        # same specimen point (201 truth diagnostic: an SA centred at 9.5 kx selected a neighbour 291 nm away).
        if P.get("sa_fine_mag"):
            inst.apply(Action("magnification", float(P["sa_fine_mag"]), reason="S5 SA: fine centring at S3's mag"))
            d = look("fine")
            if d["valid"]:
                c = np.asarray(d["centre_nm"], float)
                for it in range(int(P["sa_centre_iters"])):
                    if np.hypot(*(c - target)) < float(P["sa_centre_tol_nm"]):
                        break
                    pos = pos + np.linalg.solve(R, target - c)
                    sa.move(pos, "S5 SA: fine centring (%d)" % it)
                    d = look("fine centring %d" % it)
                    if not d["valid"]:
                        break
                    c = np.asarray(d["centre_nm"], float)
            if not d["valid"]:
                tr.note("S5 SA: disc not seen at the fine magnification; beam route")
                sa.retract("S5 SA: fine centring failed")
                inst.apply(Action("magnification", mag0, reason="S5 SA: back"))
                return None
        res_nm, r_nm = float(np.hypot(*(c - target))), float(d["radius_nm"])
        tr.estimate("sa_selected_area", {"diameter_um": um, "radius_nm": r_nm, "centre_residual_nm": res_nm,
                                         "target_nm": target.tolist()}, None, status="measured_on_spot")
        sa.retract("S5 SA: out until diffraction (the disc search needs the full image)")
        inst.apply(Action("magnification", mag0, reason="S5 SA: back"))
        return {"sa": sa, "pos": pos, "um": um, "radius_nm": r_nm, "residual_nm": res_nm, "R": R,
                "is_m": np.asarray(inst.read("image_shift"), float)}

    def _run(self, ctx, P, t0):
        inst, tr, b = ctx.instrument, ctx.tracer, ctx.belief
        self.sa = self._sa_centre(ctx, P) if P.get("selection") == "sa" else None
        wide = bool(self.sa) and bool(P.get("sa_wide", True))
        if wide:                # selected-area route: the aperture defines the area; a wide beam just covers it
            if inst.read("projector_mode") != "imaging":
                inst.apply(Action("projector_mode", "imaging", reason="S5 SA: imaging"))
            if P.get("c2_aperture_um"):
                inst.apply(Action("c2_aperture", float(P["c2_aperture_um"]), reason="S5: small C2 aperture first (bound)"))
            inst.apply(Action("spot", int(P["spot"]), reason="S5: small spot (dose)"))
            err, r_nm, placed = np.zeros(2), float("nan"), True
            P = dict(P, intensity_diffraction=float(P["sa_illum_intensity"]),
                     probe_exposure_s=float(P["sa_flucam_exposure_s"]))     # faint wide beam: longer screen frames
            self.P = P
        else:
            # ---- 1. condensed beam in imaging; find the disc
            if inst.read("projector_mode") != "imaging":
                inst.apply(Action("projector_mode", "imaging", reason="S5: locate the disc in imaging"))
            if P.get("c2_aperture_um"):                 # rule A: less current via the smallest C2 aperture (spot 9 is the max)
                inst.apply(Action("c2_aperture", float(P["c2_aperture_um"]), reason="S5: small C2 aperture (Bragg bound)"))
            inst.apply(Action("spot", int(P["spot"]), reason="S5: small spot (dose)"))
            inst.apply(Action("intensity", float(P["intensity"]), reason="S5: condense to r~50 nm"))
            target = np.asarray(b.get("particle_offset_nm", np.zeros(2)), float)[:2]   # particle w.r.t. view centre
            found = None
            for mag in P["search_mags"]:
                inst.apply(Action("magnification", float(mag), reason="S5: disc search"))
                d, f = self._disc(ctx, "S5 disc search")
                half = 0.5 * f.sampling.pixel * min(np.asarray(f.pixels).shape)
                inside = max(abs(d["centre_nm"][0]), abs(d["centre_nm"][1])) + d["radius_nm"] < 0.75 * half
                if d["valid"] and inside and P["disc_r_range_nm"][0] <= d["radius_nm"] <= P["disc_r_range_nm"][1]:
                    found = (mag, d)
                    break
            if found is None:
                restore_imaging(ctx, "S5: no disc found")
                return StageResult("failed", b, note="condensed disc not found in imaging at any search mag")
            mag, d = found
            self._disc_mag = float(mag)                     # where the disc eye sees the whole disc (beam_on_target)
            # ---- 2. beam-shift response (measured on the spot), then place the disc on the particle
            bs0 = np.asarray(inst.read("beam_shift"), float)
            step = max(30e-9, min(200e-9, 0.15 * d["radius_nm"] * 1e-9 * 8))
            R = np.zeros((2, 2))
            for k in range(2):
                e = np.zeros(2)
                e[k] = -step if d["centre_nm"][k] > 0 else step       # probe TOWARD the frame centre (disc near the edge)
                inst.apply(Action("beam_shift", tuple(bs0 + e), reason="S5: beam-shift response probe"))
                dk, _ = self._disc(ctx, "S5 beam-shift response")
                if not dk["valid"]:
                    restore_imaging(ctx, "S5: response probe lost the disc")
                    return StageResult("failed", b, note="beam-shift response probe lost the disc")
                R[:, k] = (np.array(dk["centre_nm"]) - np.array(d["centre_nm"])) / (e[k] * 1e9)
            tr.estimate("response.beam_shift->disc_centre", R.tolist(), None, status="measured_on_spot", mag=mag)
            self._bs_R = R.copy()
            bs = bs0.copy()
            cur = np.array(d["centre_nm"])
            err = cur - target
            for it in range(4):
                try:
                    dbs = np.linalg.solve(R, target - cur) * 1e-9
                except np.linalg.LinAlgError:
                    break
                bs = bs + dbs
                inst.apply(Action("beam_shift", tuple(bs), reason="S5: disc onto the particle (iter %d)" % it))
                if mag < 150000.0 and np.linalg.norm(target - cur) < 150:
                    mag = 150000.0
                    inst.apply(Action("magnification", mag, reason="S5: verify disc placement at 150 kx"))
                dn, _ = self._disc(ctx, "S5 disc placement check")
                if not dn["valid"]:
                    break
                cur = np.array(dn["centre_nm"]); err = cur - target; d = dn
                if np.linalg.norm(err) < P["disc_tol_nm"] and mag >= 150000.0:
                    break
            # ---- 2b. disc size: the intensity -> radius curve is steep, non-monotonic and column-dependent (recon 8a):
            # measure it here (screen camera, disc near the view centre) and take the radius nearest the target
            if P.get("size_scan", True):
                inst.apply(Action("magnification", float(P["size_scan_mag"]), reason="S5: disc size scan"))
                best = None
                for I in np.arange(P["size_scan_range"][0], P["size_scan_range"][1] + 1e-9, P["size_scan_step"]):
                    inst.apply(Action("intensity", float(I), reason="S5: disc size scan"))
                    di, _ = self._disc(ctx, "S5 disc size scan")
                    if di["valid"] and P["disc_r_target_range_nm"][0] <= di["radius_nm"] <= P["disc_r_target_range_nm"][1]:
                        key = abs(di["radius_nm"] - P["disc_r_target_nm"])
                        if best is None or key < best[0]:
                            best = (key, float(I), di)
                if best is None:
                    inst.apply(Action("intensity", float(P["intensity"]), reason="S5: no intensity gives the target size"))
                    tr.note("S5: disc size scan found no radius in %s nm" % (P["disc_r_target_range_nm"],))
                else:
                    inst.apply(Action("intensity", best[1], reason="S5: disc radius %.0f nm" % best[2]["radius_nm"]))
                    cur = np.array(best[2]["centre_nm"])
                    for it in range(3):                                  # re-place: the centre moves with intensity
                        bs = bs + np.linalg.solve(R, target - cur) * 1e-9
                        inst.apply(Action("beam_shift", tuple(bs), reason="S5: re-place disc after size change"))
                        if it == 1:
                            inst.apply(Action("magnification", 150000.0, reason="S5: verify at 150 kx"))
                        dn, _ = self._disc(ctx, "S5 disc re-placement")
                        if not dn["valid"]:
                            break
                        d = dn; cur = np.array(dn["centre_nm"]); err = cur - target
                        if np.linalg.norm(err) < P["disc_tol_nm"] and it >= 1:
                            break
            r_nm = float(d["radius_nm"])
            b.set("beam_disc_radius_nm", r_nm, (d.get("radius_sigma_nm") or 2.0) ** 2, cause="S5 disc eye")
            b.set("beam_disc_offset_nm", err, np.eye(2) * 4.0, cause="S5 disc eye")
            placed = bool(np.linalg.norm(err) < max(P["disc_tol_nm"] * 3, 0.3 * r_nm))
            tr.estimate("disc_on_particle_error_nm", float(np.linalg.norm(err)), None, placed=placed)
        # ---- 3+4. diffraction at the first state whose WORST-CASE Bragg peak is safe (workstream rule A):
        # a Bragg reflection is not under the stop and can carry up to the whole incident beam, so its peak rate is
        # bounded by the UNSTOPPED direct-beam peak (screen camera, stop out) x the on-the-spot screen->camera ratio.
        # Require bound x margin < damage limit; otherwise less current (spot) / longer CL; else fail cleanly.
        if P.get("intensity_diffraction") is not None:
            inst.apply(Action("intensity", float(P["intensity_diffraction"]),
                              reason="S5: wide disc in diffraction (covers the imaging->diffraction disc offset)"))
        inst.apply(Action("projector_mode", "diffraction", reason="S5: diffraction"))
        from .common import acquire_safe
        fexp = float(P["probe_exposure_s"])
        accepted = None
        for spot, cl in P["diffraction_states"]:
            inst.apply(Action("spot", int(spot), reason="S5: diffraction state candidate"))
            inst.apply(Action("camera_length", float(cl), reason="S5: diffraction state candidate"))
            if inst.read("beam_stop") != "retracted":
                inst.apply(Action("beam_stop", "retracted", reason="S5: unstopped screen probe (bound)"))
            f0 = self._flucam(ctx, "S5 unstopped direct beam (worst-case Bragg bound)")
            bpx0, pk0, sat0 = spot_eye.find_direct_beam(f0.pixels)
            pk0 = float(np.max(f0.pixels))
            if sat0:
                tr.note("S5: unstopped screen peak saturated at spot %d CL %.2f; next state" % (spot, cl))
                continue
            inst.apply(Action("beam_stop", "inserted", reason="S5: beam stop"))
            f0s = self._flucam(ctx, "S5 direct beam before centring")
            bpx0, _, _ = spot_eye.find_direct_beam(f0s.pixels)
            is0 = np.asarray(inst.read("image_shift"), float)
            Ri = np.zeros((2, 2)); dstep = 50e-9
            for k in range(2):
                e = np.zeros(2); e[k] = dstep
                inst.apply(Action("image_shift", tuple(is0 + e), reason="S5: diffraction-shift response probe"))
                fk = self._flucam(ctx, "S5 diffraction-shift response")
                bk, _, _ = spot_eye.find_direct_beam(fk.pixels)
                Ri[:, k] = (np.array(bk) - np.array(bpx0)) / (dstep * 1e9)
            tr.estimate("response.image_shift->pattern_px", Ri.tolist(), None, status="measured_on_spot")
            ny, nx = f0.pixels.shape
            ctr = np.array([(nx - 1) / 2, (ny - 1) / 2])          # stop tip at the screen centre (config: stop geometry)
            try:
                need = np.linalg.solve(Ri, ctr - np.array(bpx0)) * 1e-9
            except np.linalg.LinAlgError:
                inst.apply(Action("image_shift", tuple(is0), reason="S5: undo"))
                tr.note("S5: diffraction-shift response singular at spot %d CL %.2f" % (spot, cl))
                continue
            is1 = is0 + need
            inst.apply(Action("image_shift", tuple(is1), reason="S5: direct beam under the stop"))
            f1 = self._flucam(ctx, "S5 stop check")
            pk1 = float(np.max(f1.pixels))
            drop = pk0 / max(pk1, 1e-9)
            for it in range(int(P["stop_recentre_iters"])):         # beam near the stop edge: iterate (measured 3.6x)
                if drop >= P["stop_drop_min"]:
                    break
                bp1, _, _ = spot_eye.find_direct_beam(f1.pixels)
                try:
                    is1 = is1 + np.linalg.solve(Ri, ctr - np.array(bp1)) * 1e-9
                except np.linalg.LinAlgError:
                    break
                inst.apply(Action("image_shift", tuple(is1), reason="S5: re-centre under the stop (iter %d)" % it))
                f1 = self._flucam(ctx, "S5 stop re-check")
                pk1 = float(np.max(f1.pixels))
                drop = pk0 / max(pk1, 1e-9)
            tr.estimate("stop_peak_drop", drop, None, threshold=P["stop_drop_min"])
            if drop < P["stop_drop_min"]:
                inst.apply(Action("image_shift", tuple(is0), reason="S5: undo"))
                tr.note("S5: direct beam not stopped (drop %.1fx) at spot %d CL %.2f" % (drop, spot, cl))
                continue
            probe = AcquisitionRequest("ceta", int(P["pattern_size_px"]), float(P["ceta_probe_exposure_s"]),
                                       purpose="S5 Ceta dose probe (stopped beam)")
            fc = acquire_safe(ctx, probe)
            cpe = fc.sampling.counts_per_e or 1.0
            binning = float(fc.meta.get("binning") or 1.0)
            rate_stopped = float(np.max(fc.pixels)) / cpe / binning ** 2 / float(P["ceta_probe_exposure_s"])
            ratio = rate_stopped / max(pk1 / fexp, 1e-9)           # camera e/px/s per screen count/s, on the spot
            # the ratio is calibrated on the diffuse stopped residual; the screen camera's blur under-reads COMPACT
            # peaks (direct beam, Bragg spots) by up to flucam_blur_margin (config) -> apply it to the bound
            bound = pk0 / fexp * ratio * float(P["screen_blur_factor"])   # worst-case Bragg peak rate
            margin = float(P["damage_rate"]) / max(bound, 1e-9)
            tr.estimate("bragg_peak_bound", bound, None, unit="e/native_px/s", margin=margin,
                        required_margin=float(P["bragg_margin"]), spot=int(spot), camera_length_m=float(cl),
                        screen_blur_factor=float(P["screen_blur_factor"]), unstopped_screen_peak=pk0,
                        screen_to_camera_ratio=ratio, stopped_rate=rate_stopped)
            if margin >= float(P["bragg_margin"]):
                accepted = (spot, cl, bound, margin, ratio, drop, is1, Ri, pk0)
                break
            tr.note("S5: Bragg bound %.3g e/px/s, margin %.2f < %.1f at spot %d CL %.2f; next state"
                    % (bound, margin, P["bragg_margin"], spot, cl))
        if accepted is None:
            restore_imaging(ctx, "S5: no diffraction state with a safe Bragg bound")
            return StageResult("failed", b, cost=Cost(wall_s=time.time() - t0),
                               note="no diffraction state meets the worst-case Bragg margin")
        spot, cl, bound_scr, margin_scr, ratio, drop, is1, Ri, pk0 = accepted
        b.notes["diffraction_image_shift"] = tuple(map(float, is1))
        b.notes["diff_image_shift_response_px_per_nm"] = Ri.tolist()
        b.notes.update({"diff_ready": True, "diff_spot": int(spot), "diff_cl_m": float(cl), "diff_flucam_ratio": ratio,
                        "diff_size_px": int(P["pattern_size_px"]), "diff_exposure_s": float(P["first_exposure_s"]),
                        "diff_exposure_max_s": float(P["max_exposure_s"])})
        # ---- 5. compact screen->camera ratio, MEASURED: one short unstopped logged frame at this (safe) state
        compact_ratio = self._measure_direct(ctx, P, pk0, fexp, ratio)
        if self.sa and not self._sa_at_diffraction_is(ctx, P):
            tr.note("S5 SA@IS: SA not centred at the diffraction image shift; beam route")
            self.sa["sa"].retract("S5: SA route dropped")
            self.sa, wide = None, False
        if P.get("selection") == "beam_on_target":
            return self._finish_on_target(ctx, P, t0, spot, cl, drop, compact_ratio, fexp, bound_scr)
        # ---- 6. placement: maximise the diffracted signal over beam shift (coarse-to-fine, smaller disc)
        if wide:
            found = self._sa_wide_finish(ctx, P, pk0, fexp, compact_ratio)
            bnd = b.notes.get("diff_bragg_bound", bound_scr)
            return StageResult("ok" if found else "degraded", b, cost=Cost(wall_s=time.time() - t0),
                               criteria={"stop_drop": (drop, P["stop_drop_min"], True),
                                         "bragg_margin": (float(P["damage_rate"]) / max(bnd, 1e-9), P["bragg_margin"], True),
                                         "bragg_signal_found": (float(found), 1.0, bool(found))},
                               note="selected area r %.0f nm; spot %d CL %.2f C2 %s; bound %.3g e/px/s; attribution %s" %
                                    (self.sa["radius_nm"], spot, cl, inst.read("c2_aperture"), bnd,
                                     b.notes.get("diff_target_attribution")))
        if self.sa:
            self.sa["sa"].insert("S5 SA: diffraction from the selected area only")
            self.sa["sa"].move(self.sa["pos"], "S5 SA: centred position")
        found = self._place_by_signal(ctx, P, compact_ratio, fexp)
        if self.sa:
            self._sa_attribution(ctx, P, found)
        bnd = b.notes.get("diff_bragg_bound", bound_scr)
        cost = Cost(wall_s=time.time() - t0)
        return StageResult("ok" if (placed and found) else "degraded", b, cost=cost,
                           criteria={"stop_drop": (drop, P["stop_drop_min"], True),
                                     "bragg_margin": (float(P["damage_rate"]) / max(bnd, 1e-9), P["bragg_margin"], True),
                                     "bragg_signal_found": (float(found), 1.0, bool(found)),
                                     "disc_on_particle_nm": (float(np.linalg.norm(err)), 0.3 * r_nm, placed)},
                           note="spot %d CL %.2f; bound %.3g e/px/s; signal search %s; disc offset %s nm" %
                                (spot, cl, bnd, "found" if found else "NO SIGNAL",
                                 b.notes.get("diff_disc_offset_nm")))

    # ------------------------------------------------------------------------------------------------ helpers (5, 6)
    def _measure_direct(self, ctx, P, pk0, fexp, ratio_stopped):
        """Unstopped logged frame (short) -> true peak rate of the compact direct beam -> compact screen->camera ratio.
        Taken only at a state whose blur-inflated bound already passes; the guard decides. Fallback: the stopped
        ratio x blur factor (conservative)."""
        inst, tr = ctx.instrument, ctx.tracer
        from .common import acquire_safe
        fallback = ratio_stopped * float(P["screen_blur_factor"])
        inst.apply(Action("beam_stop", "retracted", reason="S5: direct-beam calibration (unstopped, short)"))
        try:
            fu = self._flucam(ctx, "S5 unstopped screen (calibration)")
            pks = float(np.max(fu.pixels))
            fc = acquire_safe(ctx, AcquisitionRequest("ceta", int(P["pattern_size_px"]), float(P["direct_cal_exposure_s"]),
                                                      purpose="S5 direct-beam peak calibration (unstopped)"))
            cpe = fc.sampling.counts_per_e or 1.0
            binning = float(fc.meta.get("binning") or 1.0)
            direct = float(np.max(fc.pixels)) / cpe / binning ** 2 / float(P["direct_cal_exposure_s"])
            cr = direct / max(pks / fexp, 1e-9)
            tr.estimate("direct_peak_rate", direct, None, unit="e/native_px/s", status="measured_on_spot",
                        compact_screen_to_camera_ratio=cr, stopped_ratio_x_blur=fallback)
            ratio = cr
        except CameraRefused as ex:
            tr.note("S5: direct-beam calibration refused by the guard (%s); using stopped ratio x blur %.1f"
                    % (ex.verdict.rule, P["screen_blur_factor"]))
            ratio = fallback
        finally:
            inst.apply(Action("beam_stop", "inserted", reason="S5: stop back in"))
        return ratio

    def _stop_check(self, ctx, P, fexp):
        """Unstopped and stopped screen frames at the current state; re-centre under the stop once if needed.
        Returns (unstopped screen peak, drop)."""
        inst, b = ctx.instrument, ctx.belief
        inst.apply(Action("beam_stop", "retracted", reason="S5: unstopped screen probe"))
        fu = self._flucam(ctx, "S5 unstopped screen probe")
        pku = float(np.max(fu.pixels))
        inst.apply(Action("beam_stop", "inserted", reason="S5: stop in"))
        for _ in range(2):
            fs = self._flucam(ctx, "S5 stop check")
            drop = pku / max(float(np.max(fs.pixels)), 1e-9)
            if drop >= P["stop_drop_min"]:
                return pku, drop
            bp, _, _ = spot_eye.find_direct_beam(fs.pixels)
            ny, nx = fs.pixels.shape
            Ri = np.array(b.notes["diff_image_shift_response_px_per_nm"])
            try:
                need = np.linalg.solve(Ri, np.array([(nx - 1) / 2, (ny - 1) / 2]) - np.array(bp)) * 1e-9
            except np.linalg.LinAlgError:
                break
            ish = np.asarray(inst.read("image_shift"), float) + need
            inst.apply(Action("image_shift", tuple(ish), reason="S5: re-centre under the stop"))
            b.notes["diffraction_image_shift"] = tuple(map(float, ish))
        return pku, drop

    def _sa_at_diffraction_is(self, ctx, P):
        """Image shift acts between the specimen and the SA plane: the selected area is where the aperture sits in
        an image taken WITH THE DIFFRACTION IMAGE SHIFT. Go to imaging keeping that image shift, measure how the
        particle image moves with image shift (response, on the spot), centre the SA on the particle's predicted
        position, retract it (re-inserted for diffraction at the stored position). Returns True when centred."""
        inst, b, tr, sa = ctx.instrument, ctx.belief, ctx.tracer, self.sa
        is_d = np.asarray(inst.read("image_shift"), float)
        if sa.get("is_m") is not None and np.hypot(*(is_d - sa["is_m"])) * 1e9 <= float(P["sa_max_image_shift_nm"]):
            return True
        keep = {c: _try_read(inst, c) for c in ("spot", "intensity", "magnification", "camera_length", "c2_aperture")}
        stop = inst.read("beam_stop")
        if stop != "retracted":
            inst.apply(Action("beam_stop", "retracted", reason="S5 SA@IS: stop out for imaging"))
        sa["sa"].retract("S5 SA@IS: out while measuring the image-shift response")
        inst.apply(Action("projector_mode", "imaging", reason="S5 SA@IS: imaging with the diffraction image shift"))
        saved = b.notes.get("s5_saved") or {}
        for cc in ("c2_aperture", "spot"):                 # imaging illumination as found (S5's low-current state is too dim)
            if saved.get(cc) is not None:
                inst.apply(Action(cc, saved[cc], reason="S5 SA@IS: imaging illumination as found"))
        inst.apply(Action("intensity", float(saved.get("intensity") or P["sa_illum_intensity"]), reason="S5 SA@IS: wide beam"))
        is_i = np.asarray(saved.get("image_shift") or (0.0, 0.0), float)
        target = np.asarray(b.get("particle_offset_nm", np.zeros(2)), float)[:2]
        # (a) response of the particle image to image shift, measured at the imaging image shift (particle in field)
        inst.apply(Action("magnification", float(P["sa_fine_mag"]), reason="S5 SA@IS: particle image response"))
        from . import imaging as im
        from .centre import locate
        st = float(P["sa_is_probe_nm"]) * 1e-9

        def where(isv, guess, tag):
            inst.apply(Action("image_shift", tuple(isv), reason="S5 SA@IS: %s" % tag))
            f = im.grab(ctx, Cost(), "S5 SA@IS %s" % tag, int(P["probe_size_px"]))
            off, sig, ok, q = locate(ctx, f, tuple(guess), float(P["sa_is_search_nm"]))
            return np.asarray(off, float), bool(ok)
        d0 = im.defocus_nm(ctx)                                     # S3's contrast: deliberate defocus at 59 kx
        im.set_defocus_nm(ctx, d0 + float(P["sa_is_defocus_nm"]), "S5 SA@IS: contrast offset")
        try:
            p0, ok = where(is_i, target, "particle at the imaging image shift")
            Rimg = np.full((2, 2), np.nan)
            if ok:
                for k in range(2):
                    e = np.zeros(2); e[k] = st
                    pk, okk = where(is_i + e, p0, "image-shift probe %s" % "xy"[k])
                    ok = ok and okk
                    if okk:
                        Rimg[:, k] = (pk - p0) / (st * 1e9)
        finally:
            im.set_defocus_nm(ctx, d0, "S5 SA@IS: restore defocus", from_above_nm=1000.0)
        tr.estimate("response.image_shift->selected_area_centre", Rimg.tolist(), None,
                    status="measured_on_spot" if ok else "not_measured", unit="nm image per nm image_shift")
        if not ok:
            tr.note("S5 SA@IS: particle-image response not measured; SA route dropped (beam route, attribution ambiguous)")
            inst.apply(Action("image_shift", tuple(is_d), reason="S5 SA@IS: diffraction image shift"))
            for cc in ("magnification", "c2_aperture", "spot", "intensity"):
                if keep[cc] is not None:
                    inst.apply(Action(cc, keep[cc], reason="S5 SA@IS: back"))
            inst.apply(Action("projector_mode", "diffraction", reason="S5 SA@IS: back to diffraction"))
            if keep.get("camera_length") is not None:
                inst.apply(Action("camera_length", keep["camera_length"], reason="S5 SA@IS: back"))
            if stop != "retracted":
                inst.apply(Action("beam_stop", stop, reason="S5 SA@IS: stop back"))
            return False
        tgt = p0 + Rimg @ ((is_d - is_i) * 1e9)
        # (b) back to the diffraction image shift; centre the SA on the predicted particle position
        inst.apply(Action("image_shift", tuple(is_d), reason="S5 SA@IS: diffraction image shift"))
        inst.apply(Action("magnification", float(P["sa_is_mag"]), reason="S5 SA@IS: field holds the displaced particle"))
        sa["sa"].insert("S5 SA@IS: centre at the diffraction image shift")
        sa["sa"].move(sa["pos"], "S5 SA@IS: start")
        c = None
        for it in range(int(P["sa_centre_iters"]) + 1):
            f = acquire_safe(ctx, AcquisitionRequest("ceta", int(P["probe_size_px"]), float(P["sa_exposure_s"]),
                                                     purpose="S5 SA@IS centring %d" % it))
            d = disc_eye.observe_disc(np.asarray(f.pixels, float), f.sampling.pixel)
            if not d["valid"]:
                break
            c = np.asarray(d["centre_nm"], float)
            if np.hypot(*(c - tgt)) < float(P["sa_centre_tol_nm"]):
                break
            sa["pos"] = sa["pos"] + np.linalg.solve(sa["R"], tgt - c)
            sa["sa"].move(sa["pos"], "S5 SA@IS: centring %d" % it)
        okc = c is not None and np.hypot(*(c - tgt)) < 3 * float(P["sa_centre_tol_nm"])
        if okc:
            sa["residual_nm"] = float(np.hypot(*(c - tgt)))
            sa["is_m"] = is_d.copy()
        tr.estimate("sa_selected_area_at_diffraction_is", {"target_nm": tgt.tolist(), "centre_nm": None if c is None else c.tolist(),
                                                            "ok": bool(okc), "image_shift_diff_nm": float(np.hypot(*(is_d - is_i)) * 1e9)},
                    None, status="measured_on_spot")
        sa["sa"].retract("S5 SA@IS: out until diffraction")
        for cc in ("magnification", "c2_aperture", "spot", "intensity"):
            if keep[cc] is not None:
                inst.apply(Action(cc, keep[cc], reason="S5 SA@IS: back to the diffraction illumination"))
        inst.apply(Action("projector_mode", "diffraction", reason="S5 SA@IS: back to diffraction"))
        if keep.get("camera_length") is not None:
            inst.apply(Action("camera_length", keep["camera_length"], reason="S5 SA@IS: back"))
        if stop != "retracted":
            inst.apply(Action("beam_stop", stop, reason="S5 SA@IS: stop back"))
        return bool(okc)

    def _sa_wide_finish(self, ctx, P, pk0, fexp, compact_ratio):
        """Wide beam + SA: worst-case Bragg bound for THIS state (measured direct peak x area fraction of the
        largest surveyed crystal inside the selected radius), then more current (C2) only while the bound allows,
        then the attribution test. No beam-shift search."""
        inst, b, tr, sa = ctx.instrument, ctx.belief, ctx.tracer, self.sa
        sel = b.notes.get("selected") or {}
        iso, size = sel.get("isolation_nm"), sel.get("size_nm")
        reach = sa["radius_nm"] + sa["residual_nm"] + float(P["sa_attr_margin_nm"])
        d_max = size if (iso is not None and size is not None and float(iso) > reach) else None

        def bound(pku, c2, tag):
            direct = pku / fexp * compact_ratio
            v = bragg.bragg_bound(direct, sa["radius_nm"], d_max, float(P["size_k"]), float(P["damage_rate"]),
                                  float(P["bragg_margin"]))
            tr.estimate("bragg_peak_bound", v["bound"], None, unit="e/native_px/s", route="selected_area", c2_um=c2,
                        step=tag, unstopped_screen_peak=pku, compact_ratio=compact_ratio, sa_radius_nm=sa["radius_nm"],
                        **{k: v[k] for k in ("direct_peak", "area_fraction", "k", "margin", "required_margin", "verdict",
                                             "disc_r_nm", "crystal_d_max_nm")})
            return v
        c2 = inst.read("c2_aperture")
        v = bound(pk0, c2, "start")
        if v["verdict"] != "ok":
            tr.note("S5 SA: bound not safe at the start state; no long frames")
            b.notes["diff_target_attribution"] = "not_found"
            return False
        for c2n in P["sa_c2_steps_um"]:
            if float(c2n) <= float(c2):
                continue
            inst.apply(Action("c2_aperture", float(c2n), reason="S5 SA: more current if the bound allows"))
            pku, drop = self._stop_check(ctx, P, fexp)
            vn = bound(pku, c2n, "c2 candidate")
            if vn["verdict"] != "ok" or drop < P["stop_drop_min"]:
                inst.apply(Action("c2_aperture", float(c2), reason="S5 SA: back to the last safe C2"))
                self._stop_check(ctx, P, fexp)
                break
            c2, v = c2n, vn
        # The bound above was measured WITHOUT the SA (all illuminated current in the direct beam): the SA only
        # removes current, so it stays a valid upper bound. Stop centring also needs the brighter unselected beam.
        self._sa_at_diffraction_is(ctx, P)                 # no-op unless the C2 steps re-centred the stop
        sa["sa"].insert("S5 SA: diffraction from the selected area only")
        sa["sa"].move(sa["pos"], "S5 SA: centred position")
        b.notes["diff_bragg_bound"] = b.notes["diff_bragg_bound_used"] = v["bound"]
        b.notes["diff_disc_offset_nm"] = [0.0, 0.0]
        b.notes["diff_intensity"] = float(inst.read("intensity"))
        self._sa_attribution(ctx, P, True)
        return b.notes.get("diff_target_attribution") != "not_found"

    def _sa_attribution(self, ctx, P, found):
        """Unique when no surveyed neighbour lies inside the selected radius (+ residual + margin) AND the signal
        vanishes when the SA is moved off the target by 2r + 100 nm (truth-free test)."""
        b, tr, sa = ctx.belief, ctx.tracer, self.sa
        if not found:
            b.notes["diff_target_attribution"] = "not_found"
            return
        reach = sa["radius_nm"] + sa["residual_nm"] + float(P["sa_attr_margin_nm"])
        iso = (b.notes.get("selected") or {}).get("isolation_nm")
        s_on, _, _ = signal_frame(ctx, "S5 SA attribution: centred")
        shift = np.array([2 * sa["radius_nm"] + 100.0, 0.0])
        sa["sa"].move(sa["pos"] + np.linalg.solve(sa["R"], shift), "S5 SA attribution: off the target")
        s_off, _, _ = signal_frame(ctx, "S5 SA attribution: displaced %.0f nm" % shift[0])
        sa["sa"].move(sa["pos"], "S5 SA attribution: back")
        drop = s_off / max(s_on, 1e-30)
        if s_on < 3.0 * max(s_off, 1.0) and s_on < 0.05 * float(P["sa_signal_floor"]):
            b.notes["diff_target_attribution"] = "not_found"           # nothing diffracts from the selected area
            tr.estimate("diff_target_attribution", "not_found", None, route="selected_area", signal_centred=s_on,
                        signal_displaced=s_off, note="no Bragg signal from the selected area (beam-route maximum was elsewhere)")
            return
        # The stop-centring image shift in diffraction may move the image at the SA plane (seed 201, truth
        # diagnostic: SA centred on the target in imaging, diffraction image shift (-785, +135) nm, S6 aligned a
        # neighbour 291 nm away). Until that displacement is measured, a large shift voids the attribution.
        is_d = np.asarray(ctx.instrument.read("image_shift"), float)
        is_i = np.asarray(sa.get("is_m") if sa.get("is_m") is not None else
                          ((b.notes.get("s5_saved") or {}).get("image_shift") or (0.0, 0.0)), float)
        is_off_nm = float(np.hypot(*(is_d - is_i))) * 1e9
        is_ok = is_off_nm <= float(P["sa_max_image_shift_nm"])
        unique = bool(iso is not None and float(iso) > reach and drop < float(P["sa_attr_drop_max"]) and is_ok)
        b.notes["diff_target_attribution"] = "unique" if unique else "ambiguous"
        b.notes["diff_selection"] = "sa"
        tr.estimate("diff_target_attribution", b.notes["diff_target_attribution"], None, route="selected_area",
                    isolation_nm=iso, reach_nm=reach, signal_centred=s_on, signal_displaced=s_off, displaced_ratio=drop,
                    diffraction_image_shift_nm=is_off_nm, image_shift_ok=is_ok)

    def _place_by_signal(self, ctx, P, compact_ratio, fexp):
        inst, b, tr = ctx.instrument, ctx.belief, ctx.tracer
        bs_img = np.asarray(inst.read("beam_shift"), float)
        bs_c = bs_img.copy()
        sel = b.notes.get("selected") or {}
        found_any, good_int = False, None
        for lev, (inten, step_nm, half) in enumerate(P["search_levels"]):
            inst.apply(Action("intensity", float(inten), reason="S5 search level %d: disc size" % lev))
            pku, drop = self._stop_check(ctx, P, fexp)
            direct = pku / fexp * compact_ratio
            d_max = bragg.largest_crystal_in_disc(sel.get("size_nm"), sel.get("isolation_nm"), None,
                                                  float(P["placement_sigma_nm"]))
            v = bragg.bragg_bound(direct, None, d_max, float(P["size_k"]), float(P["damage_rate"]), float(P["bragg_margin"]))
            tr.estimate("bragg_peak_bound", v["bound"], None, unit="e/native_px/s", level=lev, intensity=float(inten),
                        unstopped_screen_peak=pku, compact_ratio=compact_ratio, stop_drop=drop,
                        **{k: v[k] for k in ("direct_peak", "area_fraction", "k", "margin", "required_margin", "verdict",
                                             "disc_r_nm", "crystal_d_max_nm")})
            if v["verdict"] != "ok" or drop < P["stop_drop_min"]:
                tr.note("S5 search level %d skipped: bound %s, stop drop %.1f" % (lev, v["verdict"], drop))
                continue
            b.notes["diff_bragg_bound"] = v["bound"]
            b.notes["diff_intensity"] = float(inten)
            best, rows = None, []
            tilts = [0.0] + list(P["wobble_alpha_deg"]) if lev == 0 else [0.0]
            a0 = float(inst.read("stage_alpha"))
            seen = {}

            def measure(ix, iy, tag=""):
                nonlocal best
                bs = bs_c + np.array([ix, iy]) * step_nm * 1e-9
                inst.apply(Action("beam_shift", tuple(bs), reason="S5 signal search level %d%s" % (lev, tag)))
                sig, sd, n = signal_frame(ctx, "S5 signal search L%d (%d,%d)%s" % (lev, ix, iy, tag))
                rows.append((sig, sd, n, bs))
                seen[(ix, iy)] = sig
                if best is None or sig > best[0]:
                    best = (sig, sd, n, bs, (ix, iy))

            for da in tilts:
                if da:
                    inst.apply(Action("stage_alpha", a0 + math.radians(da), reason="S5 search: tilt wobble (flat map)"))
                    seen = {}
                for ix in range(-half, half + 1):
                    for iy in range(-half, half + 1):
                        measure(ix, iy)
                # A maximum on the grid border is a slope, not a peak: the crystal may lie outside the grid. Walk the
                # grid towards it (only the not-yet-measured neighbours) until the maximum is interior.
                for ext in range(int(P["search_edge_extensions"]) if not da else 0):   # flat-map wobble: no walk
                    cx, cy = best[4]
                    nb = [(cx + i, cy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
                    new = [q for q in nb if q not in seen]
                    if not new:
                        break
                    for q in new:
                        measure(q[0], q[1], " ext%d" % (ext + 1))
                    tr.note("S5 search level %d: maximum on the grid border, extended towards (%d,%d)" % (lev, cx, cy),
                            n_new=len(new))
                sigs = np.array([r[0] for r in rows])
                med = float(np.median(sigs))
                if best[0] > max(3.0 * best[1], 2.0 * med) and best[2] >= 2:
                    break
            if da:
                inst.apply(Action("stage_alpha", a0, reason="S5 search: tilt back"))
            sigs = np.array([r[0] for r in rows])
            ok = bool(best[0] > max(3.0 * best[1], 2.0 * float(np.median(sigs))) and best[2] >= 2)
            tr.estimate("bragg_signal_map", [[float(r[0]), float(r[1]), int(r[2]), [float(x * 1e9) for x in r[3] - bs_img]]
                                             for r in rows], None, level=lev, step_nm=step_nm, found=ok,
                        eye="integrated Bragg intensity outside stop/halo per second")
            if ok:
                bs_c = best[3]
                found_any = True
                good_int = float(inten)
                b.notes["diff_bragg_bound_used"] = v["bound"]
            inst.apply(Action("beam_shift", tuple(bs_c), reason="S5 search level %d: best" % lev))
        if found_any and float(inst.read("intensity")) != good_int:      # a finer level that found nothing: go back
            inst.apply(Action("intensity", good_int, reason="S5: back to the last disc size that found the signal"))
            self._stop_check(ctx, P, fexp)
            b.notes["diff_intensity"] = good_int
        off = (bs_c - bs_img) * 1e9
        b.notes["diff_disc_offset_nm"] = [round(float(x), 1) for x in off]
        # Attribution: is the crystal that gives the signal the SELECTED particle? Truth-free it is only guaranteed
        # when no surveyed neighbour can be inside the diffraction disc at the found offset, and the map has one
        # lit cell. Otherwise the aligned crystal may be a neighbour (S6 then cannot return ok).
        if found_any:
            sigs = sorted((r[0] for r in rows), reverse=True)
            second = sigs[1] / max(sigs[0], 1e-30) if len(sigs) > 1 else 0.0
            iso = sel.get("isolation_nm")
            reach = float(np.hypot(*off)) + float(P["disc_r_max_nm"]) + float(P["placement_sigma_nm"])
            unique = bool(iso is not None and float(iso) > reach and second < float(P["second_cell_max"]))
            b.notes["diff_target_attribution"] = "unique" if unique else "ambiguous"
            tr.estimate("diff_target_attribution", "unique" if unique else "ambiguous", None,
                        isolation_nm=iso, reach_nm=reach, second_cell_ratio=second,
                        note="neighbour inside isolation < |offset| + disc_r_max + placement sigma, or a 2nd lit cell")
        else:
            b.notes["diff_target_attribution"] = "not_found"
        tr.estimate("response.imaging_to_diffraction_disc_offset_nm", off.tolist(), None,
                    status="measured_on_spot" if found_any else "not_found")
        return found_any

    # ------------------------------------------------------------------------------------------------ beam_on_target
    def _level_bound(self, ctx, P, inten, compact_ratio, fexp):
        """Pattern illumination ``inten`` in diffraction: stop check + worst-case Bragg bound (as a search level)."""
        inst, b, tr = ctx.instrument, ctx.belief, ctx.tracer
        sel = b.notes.get("selected") or {}
        inst.apply(Action("intensity", float(inten), reason="S5 on-target: pattern illumination"))
        pku, drop = self._stop_check(ctx, P, fexp)
        d_max = bragg.largest_crystal_in_disc(sel.get("size_nm"), sel.get("isolation_nm"), None, float(P["placement_sigma_nm"]))
        v = bragg.bragg_bound(pku / fexp * compact_ratio, None, d_max, float(P["size_k"]), float(P["damage_rate"]),
                              float(P["bragg_margin"]))
        tr.estimate("bragg_peak_bound", v["bound"], None, unit="e/native_px/s", route="beam_on_target", intensity=float(inten),
                    unstopped_screen_peak=pku, compact_ratio=compact_ratio, stop_drop=drop,
                    **{k: v[k] for k in ("direct_peak", "area_fraction", "k", "margin", "required_margin", "verdict")})
        return v, drop

    def _finish_on_target(self, ctx, P, t0, spot, cl, drop0, compact_ratio, fexp, bound_scr):
        """Selection ``beam_on_target`` (see solvers/placement.py). In imaging, KEEPING the diffraction image shift:
        (a) particle-image response to image shift -> predicted particle position at the diffraction image shift;
        (b) S3's centring loop there (stage) -> the particle at the view centre of that image;
        (c) pattern illumination, disc eye, beam shift -> the disc on the particle;
        (d) back to diffraction, stop check, Bragg bound, one pattern; (e) attribution from the measured placement."""
        inst, b, tr = ctx.instrument, ctx.belief, ctx.tracer
        from . import imaging as im
        from .centre import centre_loop, locate
        saved = b.notes.get("s5_saved") or {}
        is_d = np.asarray(inst.read("image_shift"), float)
        is_i = np.asarray(saved.get("image_shift") or (0.0, 0.0), float)
        cam_len = _try_read(inst, "camera_length")
        inten = float(P["search_levels"][0][0])
        cost = Cost()

        def fail(note, attr="not_found"):
            b.notes["diff_target_attribution"] = attr
            restore_imaging(ctx, "S5 on-target failed: restore")
            return StageResult("failed", b, cost=Cost(wall_s=time.time() - t0), note=note)

        # ---- imaging with the diffraction image shift, illumination as found
        if inst.read("beam_stop") != "retracted":
            inst.apply(Action("beam_stop", "retracted", reason="S5 on-target: stop out for imaging"))
        inst.apply(Action("projector_mode", "imaging", reason="S5 on-target: imaging at the diffraction image shift"))
        for cc in ("c2_aperture", "spot", "intensity"):
            if saved.get(cc) is not None:
                inst.apply(Action(cc, saved[cc], reason="S5 on-target: imaging illumination as found"))
        mag0, dfo0, _, _ = P["bot_ladder"][0]
        target0 = np.asarray(b.get("particle_offset_nm", np.zeros(2)), float)[:2]
        st = float(P["bot_probe_nm"])
        inst.apply(Action("magnification", float(mag0), reason="S5 on-target: particle image response"))

        regrab = {"regrab_ladder": [list(r) for r in (P.get("bot_regrab_ladder") or ())]}
        rungs, rung = im.regrab_rungs(regrab), [0]
        d0 = im.defocus_nm(ctx)

        def where(isv, guess, radius, tag):
            """Particle position at image shift ``isv`` (plain locator near ``guess``; the three frames differ only by
            a known small image shift). Weak contrast: the same re-grab rungs as S3, the rung reached is kept."""
            inst.apply(Action("image_shift", tuple(isv), reason="S5 on-target: %s" % tag))
            while True:
                ef, dfac = rungs[rung[0]]
                f = im.grab(ctx, cost, "S5 on-target %s%s" % (tag, " (re-grab rung %d)" % rung[0] if rung[0] else ""),
                            int(P["probe_size_px"]), im.rung_exposure_s(ctx, ef))
                off, sig, ok, q = locate(ctx, f, tuple(guess), float(radius))
                if ok or rung[0] == len(rungs) - 1:
                    break
                rung[0] += 1
                im.set_defocus_nm(ctx, d0 + float(dfo0) * rungs[rung[0]][1], "S5 on-target: contrast offset (rung %d)" % rung[0])
            tr.estimate("particle_offset_nm", np.asarray(off, float).tolist(), sig, valid=bool(ok), mag=float(mag0), what=tag,
                        regrab_rung=rung[0])
            return np.asarray(off, float), float(sig), bool(ok)
        im.set_defocus_nm(ctx, d0 + float(dfo0), "S5 on-target: contrast offset")
        try:
            p0, s0, ok = where(is_i, target0, P["bot_search_min_nm"], "particle at the imaging image shift")
            probes = []
            for k in range(2):
                if not ok:
                    break
                e = np.zeros(2); e[k] = st
                pk, _, okk = where(is_i + e * 1e-9, p0, P["bot_search_min_nm"], "image-shift probe %s" % "xy"[k])
                ok = ok and okk
                probes.append((e, pk))
        finally:
            im.set_defocus_nm(ctx, d0, "S5 on-target: restore defocus", from_above_nm=1000.0)
        if not ok:
            inst.apply(Action("image_shift", tuple(is_d), reason="S5 on-target: diffraction image shift"))
            return fail("on-target: particle-image response to image shift not measured")
        Rimg = placement.response_from_probes(p0, probes)
        d_is = (is_d - is_i) * 1e9
        q_pred = placement.predict_at_shift(p0, Rimg, d_is)
        q_sig = placement.prediction_sigma_nm(s0, st, d_is)
        tr.estimate("response.image_shift->particle_image", Rimg.tolist(), None, status="measured_on_spot",
                    unit="nm image per nm image_shift")
        tr.estimate("particle_at_diffraction_image_shift_predicted_nm", q_pred.tolist(), q_sig,
                    image_shift_change_nm=d_is.tolist(), status="measured_on_spot")
        inst.apply(Action("image_shift", tuple(is_d), reason="S5 on-target: diffraction image shift"))
        # ---- (b) centre the particle in THIS image (S3's loop: closed on the image, stage moves)
        guess, last, ident, exp_sig, moved = q_pred, None, [], max(q_sig, 8.0), False
        g_floor = float(P["bot_guess_sigma_floor_nm"])
        for i, (mag, dfo, win, tol) in enumerate(P["bot_ladder"]):
            win = max(float(win), 3.0 * q_sig) if i == 0 else float(win)
            # S3's loop with S3's identity tracking: the prediction and its sigma gate which particle is accepted
            last = centre_loop(ctx, cost, float(mag), float(dfo), win, float(tol), int(P["bot_max_iter"]), guess,
                               int(P["probe_size_px"]), "S5 on-target", regrab=regrab, expect_sigma_nm=exp_sig)
            ident += list(last.get("identity") or [])
            moved = moved or bool(last.get("iters"))
            if not last["offset_nm"] or "reason" in last:
                if moved:                                 # the stage moved part of the way: tell S7 where to look, loosely
                    b.notes["recentre_guess_nm"] = [float(v) for v in placement.offset_after_restore(p0, q_pred)]
                    b.notes["recentre_guess_sigma_nm"] = float(max(60.0, 3.0 * q_sig))
                return fail("on-target: particle not found in the image at the diffraction image shift (%g x: %s)"
                            % (mag, last.get("reason")))
            guess = np.zeros(2)
            exp_sig = float(np.sqrt(float(tol) ** 2 + float(last["sigma_nm"] or 0.0) ** 2 + float(P["bot_mag_change_sigma_nm"]) ** 2))
        # identity: `unique` needs THE selected particle in every frame of the ladder; a re-selection at a hand-over
        # frame means "a particle is centred", which is not enough to vouch for the crystal
        ident_ok = all(i in ("confirmed", "untracked") for i in ident)
        part = np.asarray(last["offset_nm"], float)
        # where the next imaging stage finds the particle once the imaging image shift is back (the stage has moved)
        b.notes["recentre_guess_nm"] = [float(v) for v in placement.offset_after_restore(p0, q_pred - part)]
        b.notes["recentre_guess_sigma_nm"] = float(np.hypot(q_sig, g_floor))
        part_sig = float(last["sigma_nm"] or 0.0)
        enter_mag = float(P["bot_ladder"][-1][0])
        # ---- (c) pattern illumination; the disc onto the particle (same image, same image shift)
        if P.get("c2_aperture_um"):
            inst.apply(Action("c2_aperture", float(P["c2_aperture_um"]), reason="S5 on-target: pattern illumination"))
        inst.apply(Action("spot", int(spot), reason="S5 on-target: pattern illumination"))
        inst.apply(Action("intensity", inten, reason="S5 on-target: pattern illumination"))
        inst.apply(Action("magnification", float(self._disc_mag), reason="S5 on-target: disc eye"))
        bs = np.asarray(inst.read("beam_shift"), float)
        d, _ = self._disc(ctx, "S5 on-target disc")
        placed_ok = bool(d["valid"])
        for it in range(int(P["bot_disc_iters"])):
            if not placed_ok or np.hypot(*(np.asarray(d["centre_nm"]) - part)) <= float(P["bot_disc_tol_nm"]):
                break
            bs = bs + placement.beam_shift_step_nm(self._bs_R, part, d["centre_nm"]) * 1e-9
            inst.apply(Action("beam_shift", tuple(bs), reason="S5 on-target: disc onto the particle (%d)" % it))
            d, _ = self._disc(ctx, "S5 on-target disc placement")
            placed_ok = bool(d["valid"])
        err = float(np.hypot(*(np.asarray(d["centre_nm"]) - part))) if placed_ok else float("nan")
        err_sig = float(math.hypot(part_sig, float(d.get("radius_sigma_nm") or 0.0) / 2.0)) if placed_ok else None
        r_nm = float(d["radius_nm"]) if placed_ok else float("nan")
        tr.estimate("disc_on_particle_error_nm", err, err_sig, placed=placed_ok, route="beam_on_target",
                    at="image at the diffraction image shift", disc_radius_nm=r_nm, particle_nm=part.tolist())
        if placed_ok:
            b.set("beam_disc_radius_nm", r_nm, (d.get("radius_sigma_nm") or 2.0) ** 2, cause="S5 disc eye (on-target)")
        # ---- (d) back to diffraction from the centring magnification; stop check; bound; one pattern
        inst.apply(Action("magnification", enter_mag, reason="S5 on-target: enter diffraction from the centring mag"))
        inst.apply(Action("projector_mode", "diffraction", reason="S5 on-target: diffraction"))
        if cam_len is not None:
            inst.apply(Action("camera_length", cam_len, reason="S5 on-target: camera length"))
        inst.apply(Action("beam_stop", "inserted", reason="S5 on-target: beam stop"))
        v, drop = self._level_bound(ctx, P, inten, compact_ratio, fexp)
        if v["verdict"] != "ok" or drop < P["stop_drop_min"]:
            return fail("on-target: pattern illumination not safe (bound %s, stop drop %.1f)" % (v["verdict"], drop))
        is_after = np.asarray(inst.read("image_shift"), float)
        stop_shift = float(np.hypot(*(is_after - is_d))) * 1e9
        b.notes.update({"diff_bragg_bound": v["bound"], "diff_bragg_bound_used": v["bound"], "diff_intensity": inten,
                        "diff_disc_offset_nm": [0.0, 0.0], "diff_selection": "beam_on_target"})
        sig, sd, n = signal_frame(ctx, "S5 on-target: first pattern")
        # ---- (e) attribution from what was measured
        iso = (b.notes.get("selected") or {}).get("isolation_nm")
        stop_ok = stop_shift <= float(P["bot_max_stop_shift_nm"])
        attr, ev = placement.attribution(err if placed_ok else None, err_sig, r_nm if placed_ok else None, iso,
                                         float(P["bot_centre_fraction"]), float(P["bot_neighbour_margin_nm"]),
                                         placement_valid=placed_ok, checks_ok=stop_ok and ident_ok)
        if not ident_ok:
            ev["why"] = (ev.get("why") + "; " if ev.get("why") else "") + "identity not confirmed in the centring frames %s" % ident
        if attr == "not_placed":
            attr = "ambiguous"                                # diffraction is set up, but nothing vouches for the crystal
        b.notes["diff_target_attribution"] = attr
        b.notes["diff_on_target"] = {
            "interval_s": float(P["bot_recheck_interval_s"]), "t_last": time.time(), "rung": [float(x) for x in P["bot_recheck"]],
            "max_iter": int(P["bot_recheck_max_iter"]), "size_px": int(P["probe_size_px"]), "camera_length": cam_len,
            "enter_mag": enter_mag, "n_checks": 0, "n_failed": 0, "regrab": regrab, "identity": ident, "evidence": {k: ev[k] for k in ("on_target", "alone")},
            "illum_imaging": {cc: saved.get(cc) for cc in ("c2_aperture", "spot", "intensity")},
            "illum_pattern": {"c2_aperture": _try_read(inst, "c2_aperture"), "spot": int(spot), "intensity": inten}}
        tr.estimate("diff_target_attribution", attr, None, route="beam_on_target", signal=sig, n_spots=n,
                    stop_recentre_image_shift_nm=stop_shift, stop_shift_ok=stop_ok, identity=ident, identity_ok=ident_ok, **ev)
        ok = attr == "unique"
        return StageResult("ok" if ok else "degraded", b, cost=Cost(wall_s=time.time() - t0),
                           criteria={"stop_drop": (drop, P["stop_drop_min"], True),
                                     "bragg_margin": (float(P["damage_rate"]) / max(v["bound"], 1e-9), P["bragg_margin"], True),
                                     "disc_on_particle_nm": (err, float(P["bot_centre_fraction"]) * r_nm, bool(ev.get("on_target"))),
                                     "crystal_attribution_unique": (float(ok), 1.0, ok)},
                           note="beam on target at the diffraction image shift: disc %.1f nm off (r %.0f nm), isolation %s nm, "
                                "attribution %s%s; first pattern %.0f counts/s, %d spots; spot %d CL %.2f; bound %.3g e/px/s"
                                % (err, r_nm, "?" if iso is None else "%.0f" % iso, attr,
                                   "" if ok else " (%s)" % ev.get("why"), sig, n, spot, cl, v["bound"]))


def recheck_on_target(ctx: StageContext, why: str = "", force: bool = False):
    """Drift re-check for selection ``beam_on_target`` (no-op for the other routes and until the interval has passed).
    Imaging at the diffraction image shift, illumination as found; S3's centring loop brings the particle back to the
    view centre (the disc does not move); then the diffraction state exactly as before. A re-check that cannot see the
    particle turns the attribution to ``ambiguous``. Returns the loop result, or None when nothing was done."""
    inst, b, tr = ctx.instrument, ctx.belief, ctx.tracer
    st = b.notes.get("diff_on_target")
    if not st or not b.notes.get("diff_ready"):
        return None
    if not force and not placement.recheck_due(st.get("t_last"), time.time(), st.get("interval_s", 0.0)):
        return None
    from .centre import centre_loop
    mag, dfo, win, tol = st["rung"]
    out, age = None, time.time() - float(st.get("t_last") or time.time())
    try:
        inst.apply(Action("beam_stop", "retracted", reason="on-target re-check: stop out"))
        inst.apply(Action("projector_mode", "imaging", reason="on-target re-check: image at the diffraction image shift"))
        for cc, vv in st["illum_imaging"].items():
            if vv is not None:
                inst.apply(Action(cc, vv, reason="on-target re-check: imaging illumination"))
        out = centre_loop(ctx, Cost(), float(mag), float(dfo), float(win), float(tol), int(st["max_iter"]), (0.0, 0.0),
                          int(st["size_px"]), "on-target re-check", regrab=st.get("regrab"))
    except CameraRefused as ex:
        tr.note("on-target re-check refused (%s)" % ex.verdict.rule)
    finally:
        for cc, vv in st["illum_pattern"].items():
            if vv is not None:
                inst.apply(Action(cc, vv, reason="on-target re-check: pattern illumination"))
        inst.apply(Action("magnification", float(st["enter_mag"]), reason="on-target re-check: back"))
        inst.apply(Action("projector_mode", "diffraction", reason="on-target re-check: back to diffraction"))
        if st.get("camera_length") is not None:
            inst.apply(Action("camera_length", st["camera_length"], reason="on-target re-check: back"))
        inst.apply(Action("beam_stop", "inserted", reason="on-target re-check: stop back"))
        st["t_last"] = time.time()
    ident = list((out or {}).get("identity") or [])
    # the particle must be back under the disc AND be the tracked one (S3's identity eye; a re-selection is not)
    good = bool(out and out.get("ok")) and all(i in ("confirmed", "untracked") for i in ident)
    st["n_checks"] += 1
    if not good:
        st["n_failed"] += 1
        if b.notes.get("diff_target_attribution") == "unique":
            b.notes["diff_target_attribution"] = "ambiguous"
    tr.estimate("on_target_recheck", {"ok": good, "offset_nm": None if not out else out.get("offset_nm"),
                                      "iters": None if not out else out.get("iters"), "age_s": age,
                                      "identity": ident}, None, why=why,
                attribution=b.notes.get("diff_target_attribution"))
    return out


STAGE_CLASS = DiffSetupStage
