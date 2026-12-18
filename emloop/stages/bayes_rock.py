"""Bayesian beam-rocking orientation stage (opt-in S6 route ``bayes_rock``; EMLOOP_ORIENTATION=bayes_rock).

Stationary-stage beam rocking on the unlogged screen camera (FluCam only — ZERO Ceta diffraction frames),
combining:
1. Object-class-aware re-centring and cached 15 nm condensed-disc + pivot calibration;
2. Auto-exposed FluCam diffraction with adaptive weak-signal boost and a transverse ±20 nm micro-probe guard;
3. Coarse dual-ring capture + weak-peak/Friedel-mate local recovery (``eyes/spot_tracks``) + GPU/CPU Bayesian
   multi-phase inference (``solvers/bayes_orient``) with Lobato scattering factors and composite phases;
4. Active Optimal Experimental Design (``solvers/active_probe``), geometry-triggered 2-tilt stereo axis
   reconstruction for collinear elongated objects (``solvers/stereo_axis``), and a bounded ±6 deg starved fallback;
5. Zero-move already-on-zone detection, backlash-safe forward-approach stage move, and ``MotionFilter``
   post-tilt walk prediction for re-centring;
6. Independent 2-tier fine refinement & verification: model-free Friedel rocking (``solvers/friedel_rocking``)
   cross-checked against cold-start Bayesian verification (``bayes_orient.verify_cold_start``), plus at most one
   bounded fine correction followed by confirmation at the final stage tilt.

Every frame passes through the instrument camera guard (``ctx.instrument.acquire``).
Nothing is keyed on a specimen name.
"""
from __future__ import annotations

import math
import os
import time
import traceback

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageContext, StageResult
from emloop.core.types import AcquisitionRequest, Action
from emloop.eyes import beam_disc as disc_eye
from emloop.eyes import beam_shape as shape_eye
from emloop.eyes import spot_tracks as track_eye
from emloop.solvers import (
    active_probe,
    bayes_orient,
    condenser,
    friedel_rocking,
    pivot,
    scattering_lobato,
    stereo_axis,
    tilt_series,
)
from emloop.solvers import motion as motion_solver
from emloop.solvers import zone_planner as zp

from . import imaging as im
from . import objects
from .centre import centre_loop

DEFAULTS = {
    # ---- illumination (imaging, screen camera)
    "spot": 9,
    "c2_aperture_um": 50,
    "intensity_start": 0.4975,
    "search_mags": (59000.0, 21500.0, 9500.0, 4000.0, 2000.0),
    "disc_mag": 59000.0,
    "place_mag": 150000.0,                     # adapted down to the object class's centre mag when lower
    "min_place_mag": 35000.0,                  # floor so beam_disc reliably resolves a 15 nm disc
    "disc_exposure_s": 0.2,
    "disc_radius_nm": 15.0,                    # target illuminated radius
    "disc_radius_ideal_nm": (12.0, 18.0),      # ideal ok band
    "disc_radius_range_nm": (8.0, 30.0),       # accepted band (degraded outside ideal)
    "disc_radius_min_nm": 6.5,                 # hard floor: refuse < 6.5 nm wave-cache regime
    "disc_side": 1,
    "size_scan_intensities": (0.4625, 0.4675, 0.4725, 0.4775, 0.4825, 0.4875, 0.4925, 0.4975),
    "stig_correct": True,
    "stig_intensity_offsets": (-0.02, 0.02, -0.03),
    "stig_probe_step": 0.05,
    "stig_tol": 0.03,
    "stig_iters": 3,
    "stig_max_step": 0.5,
    "crossover_scan_offsets": (-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012),
    "place_tol_nm": 3.0,
    "place_iters": 4,
    "jacobian_step_nm": 100.0,
    # ---- pivot calibration
    "pivot_ladder_mrad": (1.0, 6.0, 35.0),
    "pivot_tol_nm": 5.0,
    "pivot_degraded_nm": 10.0,
    "pivot_iters": 3,
    # ---- object-class-aware re-centring (overridden by objects.centre_setting)
    "recentre_ladder": [[59000.0, -20000.0, 300.0, 25.0], [150000.0, -4000.0, 120.0, 8.0]],
    "recentre_size_px": 512,
    "recentre_max_iter": 3,
    "recentre_before": True,
    "regrab_ladder": [[2.0, 1.0], [4.0, 2.0]],
    "target_id_latch": True,
    "enforce_target_latch": True,
    "confirm_by_masked_scene": True,
    "cap_refine_pull": True,
    "refine_pull_max_nm": 10.0,
    "fixed_gain": True,
    "min_move_nm": 5.0,
    # ---- diffraction (FluCam only)
    "camera_length_m": 0.115,
    "pattern_size_px": 512,
    "exposure_start_s": 0.05,
    "pattern_peak_fraction": 0.55,
    "exposure_retakes": 2,
    "saturation_fraction": 0.98,
    "weak_boost_counts": 3000.0,
    "weak_boost_factor": 3.0,
    "weak_boost_max_s": 2.0,
    "weak_boost_trigger_max_s": 1.5,
    "micro_probe_shift_nm": 20.0,
    "micro_probe_tilt_mrad": 10.0,
    # ---- coarse dual-ring capture
    "probe_ring": {"n": 3, "tilt_mrad": 8.0, "phase_deg": 0.0},
    "coarse_rings": (
        {"n": 8, "tilt_mrad": 14.0, "phase_deg": 0.0},
        {"n": 12, "tilt_mrad": 30.0, "phase_deg": 22.5},
    ),
    "keep_radius_mrad": 23.0,
    "min_ray_scale": 0.3,
    "walk_prior_min_pairs": 12,
    "walk_prior_min_frames": 10,
    "eye": {
        "snr_min": 6.0,
        "cluster_mrad": 0.9,
        "beam_exclusion_mrad": 5.5,
        "recover_weak": True,
        "weak_snr_min": 3.5,
        "weak_min_frames": 2,
    },
    # ---- Bayesian multi-phase inference & active OED
    "phase_library": None,
    "composite_phases": (),
    "scattering_model": "lobato",
    "device": "auto",
    "max_index": 3,
    "oed_max_rounds": 2,
    "oed_max_probes": 4,
    "oed_sigma_thresh_mrad": 1.0,
    # ---- geometry-triggered stereo axis (elongated collinear objects)
    "stereo_tilt_deg": 10.0,
    "stereo_min_time_s": 45.0,
    "stereo_max_match_nm": 150.0,
    "stereo_max_angle_diff_deg": 15.0,
    # ---- bounded ±6 deg starved fallback
    "fallback_tilt_deg": 6.0,
    "fallback_min_tracks": 3,
    "fallback_min_walk_pairs": 6,
    "fallback_min_explained": 0.65,
    "fallback_max_poses": 4,
    "fallback_cross_mrad": 10.0,
    "fallback_probe_n": 8,
    "fallback_ring_n": 10,
    "fallback_ring_mrad": 24.0,
    # ---- move & 2-tier verification
    "already_on_zone_mrad": 2.0,
    "already_on_zone_min_explained": 0.55,
    "max_coarse_moves": 2,
    "max_move_mrad": 420.0,                    # ~24 deg
    "max_tilt_deg": 24.0,
    "pre_deg": 0.3,
    "approach_sign": (1, 1),
    "verify_ring_n": 10,
    "verify_r_min_mrad": 12.0,
    "verify_r_max_mrad": 22.0,
    "verify_mrad": 2.0,
    "friedel_u_max_mrad": 22.0,
    "cross_check_max_mrad": 2.0,
    "fine_min_mrad": 0.4,
    "fine_max_mrad": 25.0,
    "fine_recentre_thresh_mrad": 4.0,
    "confirm_max_r_mrad": 12.0,
    "series_reserve_s": 25.0,
    # second look after an untrusted first move (plan B1; opt-in, EMLOOP_S6_SECOND_LOOK=on|off overrides)
    # opt-in (EMLOOP_S6_DEAD_RECKON=on): a re-centring loop that measured the object, moved, and then lost it in
    # the next frame continues with the predicted offset (bounded by recentre_dead_reckon_max_nm) instead of failing
    "recentre_dead_reckon": False,
    "recentre_dead_reckon_max_nm": 30.0,
    "second_look": False,
    "second_look_min_left_s": 110.0,        # stage time needed: coarse series + inference + move + verify ring
    "second_look_agree_mrad": 5.0,          # nearest zone within this of the current pose: the looks agree, stay
    "second_look_min_explained": 0.65,      # the second inference must explain at least this fraction ...
    "second_look_explained_margin": 0.05,   # ... and not less than the first one minus this margin
    "restore": True,
}

SAVE = (
    "projector_mode",
    "magnification",
    "spot",
    "intensity",
    "beam_shift",
    "beam_tilt",
    "image_shift",
    "beam_stop",
    "c2_aperture",
    "condenser_stigmator",
)


class RouteError(RuntimeError):
    """A step of the bayes_rock route could not be completed."""


def _deg(rad) -> float:
    return math.degrees(float(rad))


def _wrap_pi(rad: float) -> float:
    """Wrap an undirected axis angle difference into (-pi/2, pi/2]."""
    return float((rad + 0.5 * math.pi) % math.pi - 0.5 * math.pi)


def _beam_zone_offset_from_verify(t2: bayes_orient.VerifyResult, phase_objs) -> np.ndarray | None:
    """Beam-frame 2D zone offset vector ``u2 (2,)`` (mrad) matching FriedelFit.tilt_mrad conventions."""
    if t2.R_b is None or t2.uvw is None:
        return None
    A_primary = None
    for ph in phase_objs:
        if ph.name == t2.phase:
            comps = getattr(ph, "phases", None) or getattr(ph, "components", None)
            A_primary = np.asarray(comps[0].A if comps else ph.A, dtype=float)
            break
    if A_primary is None:
        return None
    z_cryst = np.asarray(t2.uvw, dtype=float) @ A_primary
    z_norm = float(np.linalg.norm(z_cryst))
    if z_norm <= 1e-12:
        return None
    z_cryst /= z_norm
    zb = np.asarray(t2.R_b, dtype=float) @ z_cryst
    if zb[2] < 0.0:
        zb = -zb
    th_mrad = math.acos(max(-1.0, min(1.0, float(zb[2])))) * 1e3
    xyn = math.hypot(float(zb[0]), float(zb[1]))
    if xyn <= 1e-12:
        return np.zeros(2, dtype=float)
    return np.array([zb[0], zb[1]], dtype=float) * (th_mrad / xyn)


# (code, lower-case fragment of the stage's note): the reasons a run of this stage can end without a trusted zone
REASON_KEYS = (
    ("VERIFY_UNTRUSTED", "verification not trusted"),
    ("INSUFFICIENT_SIGNAL", "insufficient"),
    ("NO_POSTERIOR", "no posterior"),
    ("NO_REACHABLE_ZONE", "no reachable"),
    ("ZONE_TOO_FAR", "too far"),
    ("LOST_PARTICLE", "lost"),
    ("TIME_BUDGET", "time"),
    ("PIVOT_RESIDUAL", "pivot residual"),
    ("BEAM_RESPONSE", "beam response"),
    ("NO_PHASE_LIBRARY", "phase library"),
    ("CAMERA_REFUSED", "refused"),
    ("EXCEPTION", "error:"),
)


class BayesRockStage:
    name = "S6_orientation"
    requires: frozenset = frozenset()
    provides = frozenset({"crystal_R", "zone_target"})

    # ------------------------------------------------------------------------------------------------ small helpers
    def _flucam(self, ctx, purpose, exposure, size=None):
        f = ctx.instrument.acquire(
            AcquisitionRequest("flucam", int(size or self.P["pattern_size_px"]), float(exposure), purpose=purpose)
        )
        self.n_flucam += 1
        return f

    def _disc(self, ctx, purpose):
        f = self._flucam(ctx, purpose, self.P["disc_exposure_s"])
        d = disc_eye.observe_disc(f.pixels, f.sampling.pixel)
        ctx.tracer.estimate(
            "beam_disc",
            {"radius_nm": d["radius_nm"], "centre_nm": d["centre_nm"]},
            d.get("radius_sigma_nm"),
            valid=d["valid"],
            frame_id=f.id,
            eye="beam_disc@0.1",
            quality=d["quality"],
        )
        d["half_field_nm"] = 0.5 * f.sampling.pixel * min(np.asarray(f.pixels).shape)
        return d

    def _shape(self, ctx, purpose):
        f = self._flucam(ctx, purpose, self.P["disc_exposure_s"])
        d = shape_eye.observe_shape(f.pixels, f.sampling.pixel)
        ctx.tracer.estimate(
            "beam_shape",
            {
                "a_nm": d["a_nm"],
                "b_nm": d["b_nm"],
                "ellipticity": list(d["ellipticity"]),
                "radius_nm": d["radius_nm"],
                "centre_nm": list(d["centre_nm"]),
            },
            None,
            valid=d["valid"],
            frame_id=f.id,
            eye="beam_shape@%s" % shape_eye.VERSION,
        )
        return d

    def _left(self, ctx) -> float:
        return math.inf if ctx.deadline is None else ctx.deadline - time.time()

    def _set(self, ctx, control, value, why):
        ctx.instrument.apply(Action(control, value, reason=why))

    def _tilt(self, ctx, delta_mrad, why):
        """Beam tilt ``delta_mrad`` (nominal control mrad, rel. entry) with pivot compensation."""
        d = np.asarray(delta_mrad, float)
        bs = pivot.compensation(self.C, d, self.bs0)
        self._set(ctx, "beam_shift", (float(bs[0]), float(bs[1])), why)
        self._set(ctx, "beam_tilt", (float(self.t0[0] + d[0] * 1e-3), float(self.t0[1] + d[1] * 1e-3)), why)

    def _K_stage_to_image(self, ctx) -> np.ndarray:
        try:
            return im.K_stage_to_image(ctx.instrument.config)
        except Exception:
            return np.eye(2, dtype=float)

    def _recentre_ladder(self, ctx):
        raw = objects.centre_setting(ctx, "ladder", self.P["recentre_ladder"])
        size_px = int(objects.centre_setting(ctx, "size_px", self.P["recentre_size_px"]))
        ladder = [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in raw]
        return ladder, size_px

    def _eye_params(self, ctx) -> dict:
        acc_frac, sat = self._detector(ctx)
        sat_level = None if sat is None else float(self.P["saturation_fraction"]) * float(sat)
        base = dict(DEFAULTS["eye"])
        base.update(self.P.get("eye") or {})
        base.update(acceptance_radius_frac=acc_frac, saturation=sat_level)
        return base

    def _detector(self, ctx):
        raw = (getattr(ctx.instrument.config, "raw", None) or {}).get("detectors", {}).get("flucam", {}) or {}
        return float(raw.get("acceptance_radius_frac", 1.0)), raw.get("saturation_counts")

    def _load_phases(self, ctx):
        P = self.P
        lib = list(P.get("phase_library") or ())
        if not lib:
            return []
        model = str(P.get("scattering_model", "lobato"))
        pri = ctx.priors if isinstance(ctx.priors, dict) else None
        prior_names = [p for p in (pri.get("phases", []) if pri else []) if p in lib] if pri else []
        use_names = prior_names if prior_names else lib
        phases = [scattering_lobato.load_phase(name, model=model) for name in use_names]
        use_set = set(use_names)
        for comp in (P.get("composite_phases") or ()):
            comp_list = [str(c) for c in comp]
            if len(comp_list) >= 2 and all(c in use_set for c in comp_list):
                comp_objs = [scattering_lobato.load_phase(c, model=model) for c in comp_list]
                phases.append(scattering_lobato.CompositePhase(comp_objs, model=model))
        return phases

    # ------------------------------------------------------------------------------------------------ run / restore
    def _begin(self, ctx):
        """Run state of one stage call (saved controls, counters, report); returns the entry tilt in degrees."""
        P, inst = self.P, ctx.instrument
        self.n_flucam, self.cost = 0, Cost()
        self.walk_prior = None
        self.beam_response_prior = None
        self.exposure = None
        self.saved = {}
        for c in SAVE:
            try:
                self.saved[c] = inst.read(c)
            except Exception:
                self.saved[c] = None
        self.t0 = np.asarray(self.saved.get("beam_tilt") or (0.0, 0.0), float)
        self.bs0 = np.asarray(self.saved.get("beam_shift") or (0.0, 0.0), float)
        self.C = np.zeros((2, 2))
        self.J = np.eye(2) * 1e9
        self.stig = np.asarray(self.saved.get("condenser_stigmator") or (0.0, 0.0), float)
        self.stig_changed = False
        self.intensity = float(P["intensity_start"])
        self.disc = None
        self.disc_ok = False
        self.disc_ideal = False
        self.report = {"series": [], "moves": [], "oed_rounds": [], "stereo": None, "fallback": None}
        try:
            entry_tilt = [_deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))]
        except Exception:
            entry_tilt = None
        return entry_tilt

    def run(self, ctx: StageContext) -> StageResult:
        self.P = P = dict(DEFAULTS, **(ctx.params or {}))
        sl = os.environ.get("EMLOOP_S6_SECOND_LOOK", "").strip().lower()
        if sl in ("on", "off"):
            P["second_look"] = sl == "on"
        dr = os.environ.get("EMLOOP_S6_DEAD_RECKON", "").strip().lower()
        if dr in ("on", "off"):
            P["recentre_dead_reckon"] = dr == "on"
        inst, tr, b = ctx.instrument, ctx.tracer, ctx.belief
        t0 = time.time()
        entry_tilt = self._begin(ctx)
        try:
            res = self._run(ctx, t0)
        except CameraRefused as ex:
            tr.note("bayes_rock: refused (%s)" % ex.verdict.rule)
            res = StageResult("failed", b, note="refused: %s" % ex.verdict.reason)
        except RouteError as ex:
            tr.note("bayes_rock: %s" % ex)
            res = StageResult("failed", b, note=str(ex))
        except Exception as ex:
            tr.note("bayes_rock error: %r" % ex, tb=traceback.format_exc()[-1500:])
            res = StageResult("failed", b, note="error: %r" % ex)
        finally:
            if P.get("restore", True):
                try:
                    self._restore(ctx, "bayes_rock end: restore imaging")
                except Exception as ex:
                    tr.note("bayes_rock restore failed: %r" % ex)
        res.cost = Cost(
            frames=dict(self.cost.frames),
            wall_s=time.time() - t0,
            acq_s=self.cost.acq_s,
        )
        try:
            res.outcome = self._outcome(inst, b, res, entry_tilt)
        except Exception as ex:                                    # diagnostics never break the stage
            tr.note("bayes_rock outcome not built: %r" % ex)
        b.notes["bayes_rock"] = dict(self.report, flucam_frames=self.n_flucam, status=res.status)
        tr.estimate("bayes_rock_summary", b.notes["bayes_rock"], None)
        return res

    def _restore(self, ctx, why):
        inst, s = ctx.instrument, self.saved
        if inst.read("beam_stop") != "retracted":
            self._set(ctx, "beam_stop", "retracted", why)
        if inst.read("projector_mode") != (s.get("projector_mode") or "imaging"):
            self._set(ctx, "projector_mode", s.get("projector_mode") or "imaging", why)
        for c in (
            "beam_tilt",
            "condenser_stigmator",
            "c2_aperture",
            "spot",
            "intensity",
            "beam_shift",
            "image_shift",
            "magnification",
        ):
            if s.get(c) is not None and (c != "condenser_stigmator" or self.stig_changed):
                self._set(ctx, c, s[c], why)
        ctx.belief.notes["diff_ready"] = False

    # ------------------------------------------------------------------------------------------------ 1. illumination & recentre
    def _imaging_as_found(self, ctx, why):
        inst, s = ctx.instrument, self.saved
        if inst.read("projector_mode") != "imaging":
            self._set(ctx, "projector_mode", "imaging", why)
        for c in ("beam_tilt", "condenser_stigmator", "c2_aperture", "spot", "intensity", "beam_shift"):
            if s.get(c) is not None and (c != "condenser_stigmator" or self.stig_changed):
                self._set(ctx, c, s[c], why)

    def _recentre(self, ctx, why, guess_nm=(0.0, 0.0), expect_sigma_nm=None, allow_ladder=False):
        """Object-class-aware re-centring via S3's ``centre_loop`` (never hardcodes 59/150 kx)."""
        # Gate 2 (e): clear any prior confirmed pose so a failed post-tilt re-centre never leaves a stale pre-tilt pose
        ctx.belief.notes.pop("s6_confirmed_pose", None)
        P = self.P
        ladder, size_px = self._recentre_ladder(ctx)
        self._imaging_as_found(ctx, why)
        regrab = {
            "regrab_ladder": P.get("regrab_ladder") or [],
            "fixed_gain": bool(P.get("fixed_gain", True)),
            "min_move_nm": float(P.get("min_move_nm", 5.0)),
            "confirm_by_masked_scene": bool(P.get("confirm_by_masked_scene", True)),
            "enforce_target_latch": bool(P.get("enforce_target_latch", True)),
            "cap_refine_pull": bool(P.get("cap_refine_pull", True)),
            "refine_pull_max_nm": float(P.get("refine_pull_max_nm", 10.0)),
            "dead_reckon": bool(P.get("recentre_dead_reckon", False)),
            "dead_reckon_max_nm": float(P.get("recentre_dead_reckon_max_nm", 30.0)),
        }
        g_vec = np.asarray(guess_nm, float).reshape(2)
        last_rung = ladder[-1]
        use_full = (
            allow_ladder
            and len(ladder) > 1
            and (float(np.hypot(*g_vec)) + float(expect_sigma_nm or 0.0) > 0.7 * last_rung[2])
        )
        rungs_to_run = ladder if use_full else [last_rung]
        cur_guess, cur_sig = tuple(float(v) for v in g_vec), expect_sigma_nm
        out = None
        for idx, (mag, dfo, win, tol) in enumerate(rungs_to_run):
            out = centre_loop(
                ctx,
                self.cost,
                mag,
                dfo,
                win,
                tol,
                int(P["recentre_max_iter"]),
                cur_guess,
                size_px,
                "bayes_rock re-centre",
                regrab=regrab,
                expect_sigma_nm=cur_sig,
            )
            ok = bool(out.get("ok")) or (out.get("offset_nm") is not None and "reason" not in out)
            if not ok:
                # If single final rung failed after a big tilt and a wider rung exists, retry full ladder once
                if not use_full and allow_ladder and len(ladder) > 1:
                    return self._recentre_full_ladder(
                        ctx, why, ladder, size_px, g_vec, expect_sigma_nm, regrab
                    )
                break
            cur_guess = (0.0, 0.0)
            cur_sig = float(math.hypot(tol, float(out.get("sigma_nm") or 0.0), 30.0))
        ok = out is not None and (bool(out.get("ok")) or (out.get("offset_nm") is not None and "reason" not in out))
        ctx.tracer.estimate(
            "bayes_rock_recentre",
            {
                "ok": bool(out.get("ok")) if out else False,
                "offset_nm": out.get("offset_nm") if out else None,
                "mag": rungs_to_run[-1][0],
                "size_px": size_px,
                "iters": out.get("iters") if out else 0,
                "reason": out.get("reason") if out else "no rung run",
            },
            None,
            why=why,
        )
        if ok:
            a_rc, b_rc = _deg(ctx.instrument.read("stage_alpha")), _deg(ctx.instrument.read("stage_beta"))
            ctx.belief.notes["s6_confirmed_pose"] = {
                "ok": True,
                "offset_nm": [float(v) for v in out["offset_nm"]],
                "sigma_nm": float(out.get("sigma_nm") or 5.0),
                "mag": float(rungs_to_run[-1][0]),
                "size_px": int(size_px),
                "t_s": time.time(),
                "target_id": int(ctx.belief.notes.get("target_id", 0)),
                "alpha_deg": float(a_rc),
                "beta_deg": float(b_rc),
            }
        return np.asarray(out["offset_nm"], float) if ok else None

    def _recentre_full_ladder(self, ctx, why, ladder, size_px, g_vec, expect_sigma_nm, regrab):
        P = self.P
        cur_guess, cur_sig = tuple(float(v) for v in g_vec), expect_sigma_nm
        out = None
        for mag, dfo, win, tol in ladder:
            out = centre_loop(
                ctx,
                self.cost,
                mag,
                dfo,
                win,
                tol,
                int(P["recentre_max_iter"]),
                cur_guess,
                size_px,
                "bayes_rock re-centre (ladder)",
                regrab=regrab,
                expect_sigma_nm=cur_sig,
            )
            ok = bool(out.get("ok")) or (out.get("offset_nm") is not None and "reason" not in out)
            if not ok:
                return None
            cur_guess = (0.0, 0.0)
            cur_sig = float(math.hypot(tol, float(out.get("sigma_nm") or 0.0), 30.0))
        if out is not None:
            a_rc, b_rc = _deg(ctx.instrument.read("stage_alpha")), _deg(ctx.instrument.read("stage_beta"))
            ctx.belief.notes["s6_confirmed_pose"] = {
                "ok": True,
                "offset_nm": [float(v) for v in out["offset_nm"]],
                "sigma_nm": float(out.get("sigma_nm") or 5.0),
                "mag": float(ladder[-1][0]),
                "size_px": int(size_px),
                "t_s": time.time(),
                "target_id": int(ctx.belief.notes.get("target_id", 0)),
                "alpha_deg": float(a_rc),
                "beta_deg": float(b_rc),
            }
        return np.asarray(out["offset_nm"], float) if out is not None else None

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

    def _jacobian(self, ctx, d0, step_nm):
        step = float(step_nm) * 1e-9
        probes = []
        for k in range(2):
            e = np.zeros(2)
            e[k] = -step if d0["centre_nm"][k] > 0 else step
            self._set(ctx, "beam_shift", tuple(map(float, self.bs0 + e)), "bayes_rock: beam-shift response probe")
            dk = self._disc(ctx, "bayes_rock beam-shift response")
            if not dk["valid"]:
                raise RouteError("beam-shift response probe lost the disc")
            probes.append((e, dk["centre_nm"]))
        self._set(ctx, "beam_shift", tuple(map(float, self.bs0)), "bayes_rock: beam-shift response probe back")
        J = pivot.shift_jacobian(d0["centre_nm"], probes)
        ctx.tracer.estimate(
            "response.beam_shift->beam_disc_centre",
            (J * 1e-9).tolist(),
            None,
            status="measured_on_spot",
            unit="nm per nm",
        )
        return J

    def _stigmate(self, ctx, Ic0, min_offset=0.03):
        """Null condenser astigmatism strictly OUTSIDE the astigmatic interval (where |e| decreases with |s|).

        Inside the astigmatic interval (|I - Ic| < |s|), e = |I - Ic| / |s| has inverted derivative wrt |s|
        and Newton steps blow up the beam. Measure at a wide-field mag (21.5 kx when available) at
        |I - Ic0| >= min_offset, and immediately reject/revert any step that increases beam radius or |e|."""
        P, tr = self.P, ctx.tracer
        orig_mag = float(ctx.instrument.read("magnification"))
        use_mag = orig_mag
        # Wide FOV (21.5 kx) keeps 300-400 nm defocused beams strictly inside frame so beam_shape stays valid
        try:
            avail = ctx.instrument.magnifications() if hasattr(ctx.instrument, "magnifications") else []
            if any(abs(m - 21500.0) < 500.0 for m in avail) and orig_mag > 25000.0:
                use_mag = 21500.0
                self._set(ctx, "magnification", use_mag, "bayes_rock: wide FOV for condenser stigmation")
        except Exception:
            use_mag = orig_mag

        s0 = self.stig.copy()
        try:
            base_offs = [float(o) for o in P["stig_intensity_offsets"]]
            mo = max(float(min_offset), 0.03)
            # Prefer offsets strictly outside the astigmatic interval first, then configured fallbacks
            cand_offs = [-mo, mo, -(mo + 0.015), (mo + 0.015)] + [o for o in base_offs if abs(o) >= mo] + base_offs
            seen_offs = []
            for o in cand_offs:
                if all(abs(o - prev) > 1e-4 for prev in seen_offs):
                    seen_offs.append(o)

            for off in seen_offs:
                I_test = max(0.0, min(1.0, float(Ic0 + off)))
                self._set(ctx, "intensity", I_test, "bayes_rock: beam shape off the crossover")
                sh = self._shape(ctx, "bayes_rock beam shape (astigmatism)")
                if not sh["valid"]:
                    continue
                e0 = np.asarray(sh["ellipticity"], float)
                r0 = float(sh["radius_nm"])
                before = float(np.hypot(*e0))
                if before <= float(P["stig_tol"]):
                    self.report["stigmator"] = {"before": before, "after": before, "changed": False}
                    return
                step = float(P["stig_probe_step"])
                probes = []
                probe_ok = True
                for k in range(2):
                    dv = np.zeros(2)
                    dv[k] = step
                    self._set(ctx, "condenser_stigmator", tuple(map(float, s0 + dv)), "bayes_rock: stigmator response probe")
                    pk = self._shape(ctx, "bayes_rock stigmator response")
                    if not pk["valid"]:
                        self._set(ctx, "condenser_stigmator", tuple(map(float, s0)), "bayes_rock: stigmator back")
                        probe_ok = False
                        break
                    probes.append((dv, pk["ellipticity"]))
                if not probe_ok:
                    continue
                R = condenser.stigmator_response(e0, probes)
                tr.estimate("response.condenser_stigmator->beam_ellipticity", R.tolist(), None, status="measured_on_spot",
                            intensity=I_test, mag=use_mag)
                e, cur, accepted = e0, s0.copy(), False
                for it in range(int(P["stig_iters"])):
                    try:
                        cand_cur = cur + condenser.stigmator_step(e, R, float(P["stig_max_step"]))
                    except ValueError as ex:
                        tr.note("bayes_rock: %s" % ex)
                        break
                    self._set(ctx, "condenser_stigmator", tuple(map(float, cand_cur)), "bayes_rock: null astigmatism (%d)" % it)
                    sh_new = self._shape(ctx, "bayes_rock beam shape after stigmator step")
                    if not sh_new["valid"]:
                        tr.note("bayes_rock: stigmator step left valid frame; reverting")
                        self._set(ctx, "condenser_stigmator", tuple(map(float, cur)), "bayes_rock: revert stigmator")
                        break
                    e_new = np.asarray(sh_new["ellipticity"], float)
                    r_new = float(sh_new["radius_nm"])
                    # Guard against astigmatic-interval sign inversion (inside interval, r_mean blows up!)
                    if r_new > 1.35 * max(r0, 20.0) or float(np.hypot(*e_new)) > float(np.hypot(*e)) + 0.05:
                        tr.note(
                            "bayes_rock: stigmator step diverged (r %.1f->%.1f nm, |e| %.3f->%.3f at off=%+.3f); reverting"
                            % (r0, r_new, float(np.hypot(*e)), float(np.hypot(*e_new)), off)
                        )
                        self._set(ctx, "condenser_stigmator", tuple(map(float, cur)), "bayes_rock: revert divergent stigmator")
                        break
                    cur, e, accepted = cand_cur, e_new, True
                    if np.hypot(*e) <= float(P["stig_tol"]):
                        break
                if accepted and float(np.hypot(*e)) < before - 0.02:
                    self.stig = cur
                    self.stig_changed = True
                    self._set(ctx, "condenser_stigmator", tuple(map(float, cur)), "bayes_rock: stigmator set")
                    self.report["stigmator"] = {
                        "before": before,
                        "after": float(np.hypot(*e)),
                        "changed": True,
                        "value": [float(cur[0]), float(cur[1])],
                    }
                    tr.estimate("beam_ellipticity", float(np.hypot(*e)), None, before=before, tol=float(P["stig_tol"]))
                    return
                # Step did not improve at this offset (likely inside astigmatic interval): reset and try wider offset
                self._set(ctx, "condenser_stigmator", tuple(map(float, s0)), "bayes_rock: reset stigmator for wider offset")
            tr.note("bayes_rock: condenser stigmator could not safely converge; left as found")
        finally:
            if abs(use_mag - orig_mag) > 1.0:
                self._set(ctx, "magnification", orig_mag, "bayes_rock: restore disc mag after stigmation")

    def _setup_disc_and_pivot(self, ctx, target_nm):
        """Set up condensed 15 nm disc and pivot compensation, using/populating ``nbd_pivot_cache``."""
        P, b, tr = self.P, ctx.belief, ctx.tracer
        cache_key = (
            int(P["spot"]),
            float(P.get("c2_aperture_um") or 0.0),
            float(self.place_mag),
            float(P["disc_radius_nm"]),
        )
        cache = b.notes.get("nbd_pivot_cache")
        if isinstance(cache, dict) and cache.get("key") == cache_key:
            self.intensity = float(cache["intensity"])
            self.stig = np.asarray(cache["stig"], float)
            self.stig_changed = bool(cache["stig_changed"])
            self.J = np.asarray(cache["J"], float)
            self.C = np.asarray(cache["C"], float)
            self._condensed(ctx, "bayes_rock: cached condensed illumination")
            self._set(ctx, "magnification", float(self.place_mag), "bayes_rock: placement mag (cached)")
            d = self._place(ctx, target_nm, "bayes_rock cached placement")
            self._evaluate_disc(ctx, d, target_nm)
            pivot_ok = bool(cache["pivot_ok"])
            self.report["pivot"] = dict(cache["pivot_report"], cached=True)
            tr.note("bayes_rock: reused nbd_pivot_cache", place_mag=self.place_mag, radius_nm=d["radius_nm"])
            return d, pivot_ok

        # Fresh disc calibration
        self.intensity = float(P["intensity_start"])
        self._condensed(ctx, "bayes_rock: condensed illumination")
        found = None
        for mag in P["search_mags"]:
            self._set(ctx, "magnification", float(mag), "bayes_rock: disc search")
            d = self._disc(ctx, "bayes_rock disc search")
            inside = (
                d["valid"]
                and max(abs(d["centre_nm"][0]), abs(d["centre_nm"][1])) + d["radius_nm"] < 0.75 * d["half_field_nm"]
            )
            if inside:
                found = (float(mag), d)
                break
        if found is None:
            raise RouteError("condensed disc not found in imaging at any search magnification")
        _, d = found
        self.J = self._jacobian(ctx, d, max(30.0, min(200.0, 1.2 * d["radius_nm"])))
        err = np.asarray(d["centre_nm"], float) - np.asarray(target_nm, float)
        self.bs0 = self.bs0 - np.linalg.solve(self.J, err)
        self._set(ctx, "beam_shift", (float(self.bs0[0]), float(self.bs0[1])), "bayes_rock: disc towards particle")
        self._set(ctx, "magnification", float(P["disc_mag"]), "bayes_rock: disc magnification")
        d = self._place(ctx, target_nm, "bayes_rock coarse placement")

        # Least-confusion scan + condenser stigmator
        rows = []
        for I_val in P["size_scan_intensities"]:
            self._set(ctx, "intensity", float(I_val), "bayes_rock: coarse condenser scan")
            sh = self._shape(ctx, "bayes_rock coarse condenser scan")
            rows.append((float(I_val), float(sh["a_nm"]), float(sh["b_nm"]), bool(sh["valid"])))
        finite_r = [r for r in rows if math.isfinite(r[1]) and math.isfinite(r[2]) and r[1] > 0.0]
        okr = [r for r in rows if r[3]]
        if not finite_r and not okr:
            raise RouteError("condenser scan: beam-shape eye saw no valid beam at any scanned intensity")
        # Circle of least confusion minimizes the long axis a_nm (even when valid=False due to large round beam)
        best_pool = finite_r if finite_r else okr
        Ic0 = min(best_pool, key=lambda r: max(r[1], r[2]))[0]
        # Estimate half-width of astigmatic interval from line foci (min b_nm on each side of Ic0)
        lo_side = [r for r in best_pool if r[0] <= Ic0]
        hi_side = [r for r in best_pool if r[0] >= Ic0]
        half_astig = 0.02
        if lo_side and hi_side:
            I_lo = min(lo_side, key=lambda r: r[2])[0]
            I_hi = min(hi_side, key=lambda r: r[2])[0]
            half_astig = max(0.015, 0.5 * (I_hi - I_lo))
        tr.estimate(
            "response.intensity->beam_axes",
            rows,
            None,
            status="measured_on_spot",
            least_confusion=Ic0,
            half_astig_est=half_astig,
            columns="intensity, long semi-axis nm, short semi-axis nm, valid",
        )
        if P["stig_correct"] and "condenser_stigmator" in getattr(ctx.instrument.config, "controls", {}):
            self._stigmate(ctx, Ic0, min_offset=max(0.03, 1.8 * half_astig))

        # Crossover fit for target disc radius (with 21.5 kx fallback if beam exceeds 59 kx frame)
        scan = []
        for off in P["crossover_scan_offsets"]:
            self._set(ctx, "intensity", float(Ic0 + off), "bayes_rock: crossover scan")
            sh = self._shape(ctx, "bayes_rock crossover scan")
            scan.append((float(Ic0 + off), float(sh["radius_nm"]), bool(sh["valid"])))
        if sum(1 for r in scan if r[2]) < 2:
            try:
                avail = ctx.instrument.magnifications() if hasattr(ctx.instrument, "magnifications") else []
                if any(abs(m - 21500.0) < 500.0 for m in avail):
                    self._set(ctx, "magnification", 21500.0, "bayes_rock: wide FOV crossover fallback")
                    scan = []
                    for off in P["crossover_scan_offsets"]:
                        self._set(ctx, "intensity", float(Ic0 + off), "bayes_rock: crossover scan (wide)")
                        sh = self._shape(ctx, "bayes_rock crossover scan (wide)")
                        scan.append((float(Ic0 + off), float(sh["radius_nm"]), bool(sh["valid"])))
                    self._set(ctx, "magnification", float(P["disc_mag"]), "bayes_rock: restore disc mag")
            except Exception:
                pass
        cf = condenser.fit_crossover([r[0] for r in scan], [r[1] for r in scan], [r[2] for r in scan])
        if cf["ok"]:
            I_sel, how = condenser.setting_for_radius(cf, float(P["disc_radius_nm"]), int(P["disc_side"])), "crossover fit"
        else:
            I_sel, _, how = condenser.pick_setting(
                [r[0] for r in scan], [r[1] for r in scan], [r[2] for r in scan], float(P["disc_radius_nm"])
            )
        tr.estimate(
            "response.intensity->beam_disc_radius",
            scan,
            None,
            status="measured_on_spot",
            fit=cf,
            chosen=I_sel,
            how=how,
        )
        if I_sel is None:
            raise RouteError("crossover scan: no valid beam at any scanned intensity")
        # 59 kx beam_shape includes phosphor blur (~10-11 nm in w0), so setting_for_radius(15 nm) can land
        # right on Ic (true r ~7.5 nm). The asymptotic slope k is blur-free, so enforce |I - Ic| >= 0.9 * r / k.
        if isinstance(cf, dict) and cf.get("ok") and float(cf.get("k", 0.0) or 0.0) > 100.0:
            k_c = float(cf["k"])
            ic_c = float(cf["Ic"])
            min_di = 0.9 * float(P["disc_radius_nm"]) / k_c
            if abs(float(I_sel) - ic_c) < min_di:
                I_sel = max(0.0, min(1.0, ic_c + float(int(P["disc_side"])) * min_di))
                how = how + " (slope-floored)"
        self.intensity = float(I_sel)
        self._set(
            ctx,
            "intensity",
            self.intensity,
            "bayes_rock: disc radius %.0f nm (%s)" % (float(P["disc_radius_nm"]), how),
        )
        d = self._disc(ctx, "bayes_rock disc at chosen size")
        if not d["valid"]:
            raise RouteError("disc not seen at chosen intensity %.4f" % self.intensity)
        d = self._place(ctx, target_nm, "bayes_rock placement at disc magnification")

        if abs(float(self.place_mag) - float(P["disc_mag"])) > 1.0:
            self._set(ctx, "magnification", float(self.place_mag), "bayes_rock: placement magnification")
            d = self._disc(ctx, "bayes_rock disc at placement magnification")
            if not d["valid"]:
                raise RouteError("disc not seen at placement magnification %g x" % float(self.place_mag))
            tr.estimate(
                "view_centre_shift_between_mags_nm",
                [float(d["centre_nm"][0] - target_nm[0]), float(d["centre_nm"][1] - target_nm[1])],
                None,
                mags=[float(P["disc_mag"]), float(self.place_mag)],
                status="measured_on_spot",
            )
        # Closed-loop true disc-radius check at place_mag (never exceeds place_mag, so elongated stays <= 59 kx)
        id_lo, id_hi = P["disc_radius_ideal_nm"]
        k_slope = float(cf.get("k", 0.0) or 0.0) if isinstance(cf, dict) and cf.get("ok") else 0.0
        if d["valid"] and k_slope > 100.0 and float(d["radius_nm"]) < float(id_lo):
            for adj_i in range(2):
                r_cur = float(d["radius_nm"])
                if float(id_lo) <= r_cur <= float(id_hi):
                    break
                step_i = float(int(P["disc_side"])) * (float(P["disc_radius_nm"]) - r_cur) / k_slope
                step_i = max(-0.015, min(0.015, step_i))
                new_i = max(0.0, min(1.0, self.intensity + step_i))
                if abs(new_i - self.intensity) < 1e-6:
                    break
                self.intensity = new_i
                self._set(ctx, "intensity", self.intensity, "bayes_rock: adjust disc radius at place_mag (%d)" % adj_i)
                d_try = self._disc(ctx, "bayes_rock disc radius check")
                if not d_try["valid"]:
                    break
                d = d_try
        self.J = self._jacobian(ctx, d, min(float(P["jacobian_step_nm"]), 0.25 * d["half_field_nm"]))
        d = self._place(ctx, target_nm, "bayes_rock placement")
        self._evaluate_disc(ctx, d, target_nm)

        # Pivot calibration (a route that never tilts the beam switches it off: pivot_calibrate false)
        if P.get("pivot_calibrate", True):
            pivot_ok = self._pivot(ctx)
        else:
            pivot_ok = True
            self.report["pivot"] = {"residual_nm": 0.0, "ok": True, "amplitude_mrad": 0.0, "skipped": True}
        b.notes["nbd_pivot_cache"] = {
            "key": cache_key,
            "intensity": float(self.intensity),
            "stig": self.stig.tolist(),
            "stig_changed": bool(self.stig_changed),
            "J": self.J.tolist(),
            "C": self.C.tolist(),
            "pivot_ok": bool(pivot_ok),
            "pivot_report": dict(self.report["pivot"]),
            "disc_radius_nm": float(d["radius_nm"]),
        }
        return d, pivot_ok

    def _evaluate_disc(self, ctx, d, target_nm):
        P, tr = self.P, ctx.tracer
        r_nm = float(d["radius_nm"])
        if not math.isfinite(r_nm) or r_nm < float(P["disc_radius_min_nm"]):
            raise RouteError(
                "disc radius %.1f nm below hard floor %.1f nm (wave-cache regime)" % (r_nm, float(P["disc_radius_min_nm"]))
            )
        id_lo, id_hi = P["disc_radius_ideal_nm"]
        rg_lo, rg_hi = P["disc_radius_range_nm"]
        self.disc_ideal = bool(id_lo <= r_nm <= id_hi)
        self.disc_ok = bool(rg_lo <= r_nm <= rg_hi)
        self.disc = d
        tr.estimate(
            "bayes_rock_disc",
            {
                "radius_nm": r_nm,
                "centre_nm": list(d["centre_nm"]),
                "target_nm": [float(x) for x in target_nm],
                "intensity": self.intensity,
                "place_mag": float(self.place_mag),
                "radius_ideal": self.disc_ideal,
                "radius_in_range": self.disc_ok,
            },
            d.get("radius_sigma_nm"),
        )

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
                    self._tilt(ctx, t, "bayes_rock pivot %.0f mrad" % amp)
                    d = self._disc(ctx, "bayes_rock pivot %.0f mrad" % amp)
                    if not d["valid"]:
                        self._tilt(ctx, (0.0, 0.0), "bayes_rock pivot: back")
                        raise RouteError(
                            "pivot calibration: disc lost at %.0f mrad (compensation %s m/mrad)"
                            % (amp, np.round(self.C, 12).tolist())
                        )
                    discs.append(d["centre_nm"])
                last = pivot.update(self.C, self.J, tilts, discs, ref, float(P["pivot_tol_nm"]))
                tr.estimate(
                    "response.beam_tilt->beam_disc_centre",
                    last.response.params,
                    None,
                    status="measured_on_spot",
                    amplitude_mrad=amp,
                    iteration=it,
                    residual_nm=last.max_residual_nm,
                    walk_nm_per_mrad=last.W.tolist(),
                    ok=last.ok,
                )
                self.C = last.C
                if final and last.ok:
                    break
        self._tilt(ctx, (0.0, 0.0), "bayes_rock pivot: back to zero tilt")
        self.report["pivot"] = {
            "residual_nm": last.max_residual_nm,
            "ok": bool(last.ok),
            "amplitude_mrad": ladder[-1],
            "uncompensated_nm_per_mrad": last.response.params["nm_per_mrad"],
        }
        if not last.ok and last.max_residual_nm > float(P["pivot_degraded_nm"]):
            raise RouteError(
                "pivot calibration: disc still moves %.1f nm at %.0f mrad after %d iterations (limit %.1f)"
                % (last.max_residual_nm, ladder[-1], int(P["pivot_iters"]), float(P["pivot_degraded_nm"]))
            )
        return bool(last.ok)

    # ------------------------------------------------------------------------------------------------ 2-3. diffraction & series
    def _diffraction(self, ctx):
        P = self.P
        if ctx.instrument.read("projector_mode") != "diffraction":
            self._set(
                ctx,
                "magnification",
                float(self.place_mag),
                "bayes_rock: enter diffraction from placement magnification",
            )
        if ctx.instrument.read("beam_stop") != "retracted":
            self._set(ctx, "beam_stop", "retracted", "bayes_rock: no beam stop (screen camera)")
        if ctx.instrument.read("projector_mode") != "diffraction":
            self._set(ctx, "projector_mode", "diffraction", "bayes_rock: diffraction")
        self._set(ctx, "camera_length", float(P["camera_length_m"]), "bayes_rock: camera length")

    def _auto_exposure(self, ctx, label):
        """Acquire centre diffraction frame and tune exposure to ``pattern_peak_fraction`` of saturation."""
        P, tr = self.P, ctx.tracer
        _, sat = self._detector(ctx)
        sat_level = None if sat is None else float(P["saturation_fraction"]) * float(sat)
        det = ctx.instrument.config.detectors.get("flucam")
        lo, hi = getattr(det, "exposure_range_s", None) or (1e-3, 10.0)
        self._tilt(ctx, (0.0, 0.0), "%s: centre" % label)
        if self.exposure is None:
            e = float(P["exposure_start_s"])
            f = None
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
            tr.estimate(
                "pattern_exposure_s",
                self.exposure,
                None,
                brightest_counts=float(np.max(f.pixels)),
                target_fraction=float(P["pattern_peak_fraction"]),
                saturation_counts=sat,
            )
            return f
        return self._flucam(ctx, "%s centre" % label, self.exposure)

    def _track(self, ctx, frames, tilts):
        P = self.P
        px = float(frames[0].sampling.pixel)
        eye_params = self._eye_params(ctx)
        ser = track_eye.track_series(
            [np.asarray(x.pixels, float) for x in frames],
            px,
            np.asarray(tilts, float),
            self.exposure,
            walk_gain_prior=self.walk_prior,
            **eye_params,
        )
        if (
            self.walk_prior is None
            and ser.walk_gain is not None
            and ser.walk_pairs >= int(P["walk_prior_min_pairs"])
            and len(frames) >= int(P["walk_prior_min_frames"])
        ):
            self.walk_prior = complex(ser.walk_gain)
        if ser.beam_response is not None and len(frames) >= 4:
            self.beam_response_prior = np.asarray(ser.beam_response, float)
        return ser

    def _plan_tilts(self, ctx, label, raw_tilts, ser, px, n_px):
        P, tr = self.P, ctx.tracer
        acc_frac, _ = self._detector(ctx)
        margin_px = float((P.get("eye") or {}).get("acceptance_margin_px", track_eye.DEFAULTS["acceptance_margin_px"]))
        acceptance = (acc_frac * n_px / 2.0 - margin_px) * px
        origin = ser.beam_mrad[0] if (len(ser.beam_mrad) and np.isfinite(ser.beam_mrad[0]).all()) else np.zeros(2)
        if ser.beam_response is not None:
            B = ser.beam_response
        elif self.beam_response_prior is not None:
            B = self.beam_response_prior
        else:
            B = self.M
        wg = ser.walk_gain if ser.walk_gain is not None else self.walk_prior
        motion = B + tilt_series.gain_matrix(wg)
        try:
            tl, sc, keep = tilt_series.plan(
                raw_tilts, origin, motion, acceptance, float(P["keep_radius_mrad"]), float(P["min_ray_scale"])
            )
        except ValueError as ex:
            tr.note("%s: tilt_series.plan skipped (%s)" % (label, ex))
            return np.zeros((0, 2), dtype=float), acceptance, origin, motion
        tr.estimate(
            "bayes_rock_series_plan",
            {
                "n": int(keep.sum()),
                "dropped": int((~keep).sum()),
                "min_scale": float(sc.min()) if len(sc) else 1.0,
                "origin_mrad": origin.tolist(),
                "motion": motion.tolist(),
                "acceptance_mrad": acceptance,
            },
            None,
            series=label,
        )
        return tl[keep], acceptance, origin, motion

    def _non_beam_peak(self, ctx, frames, ser, px):
        """Brightest pixel outside ``beam_exclusion_mrad`` and inside detector acceptance."""
        excl = float((self.P.get("eye") or {}).get("beam_exclusion_mrad", track_eye.DEFAULTS["beam_exclusion_mrad"]))
        acc_frac, _ = self._detector(ctx)
        best = 0.0
        for idx, fr in enumerate(frames):
            img = np.asarray(fr.pixels, float)
            ny, nx = img.shape
            cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
            yy, xx = np.mgrid[:ny, :nx]
            if idx < len(ser.beam_mrad) and np.isfinite(ser.beam_mrad[idx]).all():
                bx = cx + ser.beam_mrad[idx, 0] / px
                by = cy - ser.beam_mrad[idx, 1] / px
            else:
                bx, by = cx, cy
            inside = np.hypot(xx - cx, yy - cy) < acc_frac * min(nx, ny) / 2.0 - 7.0
            r_b = np.hypot(xx - bx, yy - by) * px
            mask = inside & (r_b > excl)
            if mask.any():
                best = max(best, float(np.max(img[mask])))
        return best

    def _take_tilts(self, ctx, label, what, tl, frames, tilts):
        for t in tl:
            self._tilt(ctx, t, "%s: %s" % (label, what))
            frames.append(self._flucam(ctx, "%s %s (%.1f, %.1f) mrad" % (label, what, t[0], t[1]), self.exposure))
            tilts.append(np.asarray(t, float))

    def _acquire_probe_ring(self, ctx, label, auto_exp=False):
        P = self.P
        if auto_exp or self.exposure is None:
            f0 = self._auto_exposure(ctx, label)
        else:
            self._tilt(ctx, (0.0, 0.0), "%s: centre" % label)
            f0 = self._flucam(ctx, "%s centre" % label, self.exposure)
        frames = [f0]
        tilts = [np.zeros(2, dtype=float)]
        pr = P.get("probe_ring") or {}
        if pr.get("n"):
            raw = tilt_series.ring(
                int(pr["n"]),
                float(pr["tilt_mrad"]),
                (0.0, 0.0),
                math.radians(float(pr.get("phase_deg", 0.0))),
            )
            self._take_tilts(ctx, label, "probe ring", raw, frames, tilts)
        ser = self._track(ctx, frames, tilts)
        return frames, tilts, ser

    def _acquire_coarse_series(self, ctx, label="coarse dual-ring"):
        """Probe ring + weak-signal exposure boost + transverse ±20 nm guard + dual coarse rings."""
        P, tr = self.P, ctx.tracer
        frames, tilts, ser = self._acquire_probe_ring(ctx, label, auto_exp=True)
        px = float(frames[0].sampling.pixel)
        n_px = min(np.asarray(frames[0].pixels).shape)

        # ---- Adaptive weak-signal exposure boost (FluCam only)
        if ser.n_tracks < 2 and self.exposure < float(P["weak_boost_trigger_max_s"]):
            nb_peak = self._non_beam_peak(ctx, frames, ser, px)
            if nb_peak < float(P["weak_boost_counts"]):
                det = ctx.instrument.config.detectors.get("flucam")
                _, hi = getattr(det, "exposure_range_s", None) or (1e-3, 10.0)
                new_e = min(float(P["weak_boost_max_s"]), float(hi), self.exposure * float(P["weak_boost_factor"]))
                if new_e > self.exposure * 1.05:
                    tr.note(
                        "bayes_rock: weak-signal exposure boost %.3f -> %.3f s (non-beam peak %.0f counts)"
                        % (self.exposure, new_e, nb_peak)
                    )
                    self.exposure = float(new_e)
                    frames, tilts, ser = self._acquire_probe_ring(ctx, label + " (boosted)", auto_exp=False)

        # ---- Transverse ±20 nm micro-probe guard when < 2 REAL moving tracks found (ignore n=1 low-SNR speckles)
        def _real_probe_tracks(s_obj) -> int:
            return sum(1 for t in s_obj.tracks if t.n_detected >= 2 or t.snr >= 12.0)

        shift_nm = float(P.get("micro_probe_shift_nm", 20.0))
        if _real_probe_tracks(ser) < 2 and shift_nm > 0.0 and self._left(ctx) > float(P["series_reserve_s"]):
            bs0_orig = self.bs0.copy()
            best_n, best_bs0 = _real_probe_tracks(ser), bs0_orig.copy()
            t_mp = float(P.get("micro_probe_tilt_mrad", 10.0))
            cardinals = ((shift_nm, 0.0), (-shift_nm, 0.0), (0.0, shift_nm), (0.0, -shift_nm))
            for dv in cardinals:
                try:
                    dbs = np.linalg.solve(self.J, np.asarray(dv, float))
                except np.linalg.LinAlgError:
                    break
                self.bs0 = bs0_orig + dbs
                mp_frames, mp_tilts = [], []
                self._take_tilts(
                    ctx,
                    "micro-probe",
                    "shift (%.0f,%.0f)nm" % dv,
                    np.array([[0.0, 0.0], [t_mp, 0.0]]),
                    mp_frames,
                    mp_tilts,
                )
                mp_ser = self._track(ctx, mp_frames, mp_tilts)
                mp_real = _real_probe_tracks(mp_ser)
                if mp_real > best_n:
                    best_n = mp_real
                    best_bs0 = self.bs0.copy()
                if best_n >= 2:
                    break
            self.bs0 = best_bs0
            if not np.allclose(self.bs0, bs0_orig):
                tr.note("bayes_rock: micro-probe guard adopted transverse shift (real_tracks=%d)" % best_n)
                frames, tilts, ser = self._acquire_probe_ring(ctx, label + " (shifted)", auto_exp=False)

        # ---- Complete dual coarse rings on stationary stage
        acceptance, origin, motion = 60.0, np.zeros(2), self.M.copy()
        for rg in P.get("coarse_rings") or ():
            raw = tilt_series.ring(
                int(rg["n"]),
                float(rg["tilt_mrad"]),
                (0.0, 0.0),
                math.radians(float(rg.get("phase_deg", 0.0))),
            )
            tl, acceptance, origin, motion = self._plan_tilts(ctx, label, raw, ser, px, n_px)
            if len(tl):
                self._take_tilts(ctx, label, "ring %.0f mrad" % float(rg["tilt_mrad"]), tl, frames, tilts)
                ser = self._track(ctx, frames, tilts)
        self._tilt(ctx, (0.0, 0.0), "%s: back to zero tilt" % label)
        self._trace_tracks(ctx, label, ser, len(frames))
        return {
            "frames": frames,
            "tilts": np.asarray(tilts, float),
            "series": ser,
            "px": px,
            "n_px": n_px,
            "acceptance": acceptance,
            "origin": origin,
            "motion": motion,
        }

    def _acquire_simple_series(self, ctx, label, tilt_list):
        """Acquire a custom list of nominal tilts (clipped via tilt_series.plan when > 0), returning dict."""
        self._tilt(ctx, (0.0, 0.0), "%s: centre" % label)
        f0 = self._flucam(ctx, "%s centre" % label, self.exposure) if self.exposure is not None else self._auto_exposure(ctx, label)
        frames = [f0]
        tilts = [np.zeros(2, dtype=float)]
        px = float(f0.sampling.pixel)
        n_px = min(np.asarray(f0.pixels).shape)
        ser0 = self._track(ctx, frames, tilts)
        raw = np.asarray(tilt_list, float).reshape(-1, 2)
        if len(raw):
            tl, acceptance, origin, motion = self._plan_tilts(ctx, label, raw, ser0, px, n_px)
            if len(tl):
                self._take_tilts(ctx, label, "tilts", tl, frames, tilts)
        else:
            acceptance, origin, motion = 60.0, np.zeros(2), self.M.copy()
        ser = self._track(ctx, frames, tilts)
        self._tilt(ctx, (0.0, 0.0), "%s: back to zero tilt" % label)
        self._trace_tracks(ctx, label, ser, len(frames))
        return {
            "frames": frames,
            "tilts": np.asarray(tilts, float),
            "series": ser,
            "px": px,
            "n_px": n_px,
            "acceptance": acceptance,
            "origin": origin,
            "motion": motion,
        }

    def _trace_tracks(self, ctx, label, ser, n_frames):
        ctx.tracer.estimate(
            "spot_tracks",
            {
                "n_tracks": ser.n_tracks,
                "n_static": len(ser.static),
                "n_frames": int(n_frames),
                "walk_gain": None if ser.walk_gain is None else [ser.walk_gain.real, ser.walk_gain.imag],
                "walk_pairs": ser.walk_pairs,
                "beam_response": None if ser.beam_response is None else ser.beam_response.tolist(),
                "beam_centre_mrad": ser.beam_mrad[0].tolist() if len(ser.beam_mrad) else [0.0, 0.0],
                "tracks": [
                    {"pos_mrad": t.pos_mrad.round(2).tolist(), "n": t.n_detected, "snr": round(t.snr, 1)}
                    for t in ser.tracks[:16]
                ],
                **ser.quality,
            },
            None,
            eye="spot_tracks@%s" % track_eye.VERSION,
            series=label,
            exposure_s=self.exposure,
        )

    # ------------------------------------------------------------------------------------------------ 4. inference, stereo, OED, fallback
    def _quality_tracks(self, ser, n_frames: int):
        """Filter single-frame low-SNR background speckles on multi-frame series."""
        if n_frames >= 10:
            q = [t for t in ser.tracks if (t.n_detected >= 2 and t.snr >= 6.0) or t.snr >= 15.0]
            return q
        return list(ser.tracks)

    def _strong_tracks_collinear(self, ser, n_frames: int) -> bool:
        """True when strong moving tracks only span 1D (a single systematic row: roll unconstrained)."""
        strong = [t for t in ser.tracks if (t.n_detected >= 2 and t.snr >= 10.0) or t.snr >= 20.0]
        if len(strong) < 3:
            return True
        pts = np.array([t.pos_mrad for t in strong], dtype=float)
        norms = np.linalg.norm(pts, axis=1, keepdims=True)
        good = norms[:, 0] > 1.0
        if int(good.sum()) < 3:
            return True
        u = pts[good] / norms[good]
        s = np.linalg.svd(u, compute_uv=False)
        return bool(len(s) < 2 or s[1] < 0.12 * max(s[0], 1e-12))

    def _extract_track_arrays(self, tilts, ser, filter_speckles: bool = False):
        F = len(tilts)
        tracks = self._quality_tracks(ser, F) if filter_speckles else list(ser.tracks)
        if filter_speckles and len(tracks) < 2 and ser.n_tracks > 0:
            tracks = list(ser.tracks)
        if len(tracks) == 0:
            return (
                np.zeros((0, 2), dtype=float),
                np.zeros((F, 0), dtype=float),
                np.zeros((F, 0), dtype=float),
                np.zeros((F, 0), dtype=bool),
                np.zeros(0, dtype=int),
                np.asarray(tilts, float).reshape(F, 2) @ self.M.T,
            )
        pos = np.array([t.pos_mrad for t in tracks], dtype=float)
        I = np.array([t.I for t in tracks], dtype=float).T
        sI = np.array([t.sigma_I for t in tracks], dtype=float).T
        obs = np.array([t.observable for t in tracks], dtype=bool).T
        nd = np.array([t.n_detected for t in tracks], dtype=int)
        beam_tilts = np.asarray(tilts, float).reshape(F, 2) @ self.M.T
        return pos, I, sI, obs, nd, beam_tilts

    def _infer(self, ctx, label, tilts, ser, phase_objs, lam, kv, tau, a_deg, b_deg, kin, stereo_prior=None):
        pos, I, sI, obs, _, beam_tilts = self._extract_track_arrays(tilts, ser, filter_speckles=True)
        post = bayes_orient.infer_orientation(
            pos_mrad=pos,
            I=I,
            sigma_I=sI,
            observable=obs,
            tilt_mrad=beam_tilts,
            phases=phase_objs,
            lam_nm=lam,
            tau_mrad=tau,
            alpha_deg=a_deg,
            beta_deg=b_deg,
            stereo_axis_prior=stereo_prior,
            device=str(self.P.get("device", "auto")),
            scattering_model=str(self.P.get("scattering_model", "lobato")),
            kv=kv,
            kin=kin,
            max_index=int(self.P["max_index"]),
        )
        bm = post.best
        ctx.tracer.estimate(
            "bayes_orient_posterior",
            {
                "ok": bool(post.ok),
                "phase": post.phase if bm else None,
                "phase_probs": post.phase_probs,
                "thickness_nm": None if bm is None else float(bm.thickness_nm),
                "sigma_tilt_mrad": None if bm is None else float(bm.sigma_tilt_mrad),
                "explained": None if bm is None else float(bm.explained),
                "pos_rms_mrad": None if bm is None else float(bm.pos_rms_mrad),
                "n_matched": 0 if bm is None else int(bm.n_matched),
                "n_modes": len(post.modes),
                "track_cond": float(post.track_cond),
                "used_stereo_prior": bool(post.used_stereo_prior),
                "device": post.device,
                "seconds": round(float(post.seconds), 3),
                "reason": post.reason,
            },
            None,
            series=label,
            solver="bayes_orient",
            scattering_model=str(self.P.get("scattering_model", "lobato")),
        )
        return post

    def _try_stereo_axis(self, ctx, a0, b0, kin, K):
        """Geometry-triggered 2-tilt stereo axis reconstruction for collinear elongated objects."""
        P, tr = self.P, ctx.tracer
        oc = objects.selected(ctx)
        if oc.name != "elongated" or oc.shape.get("angle_rad") is None:
            return None
        if self._left(ctx) <= float(P["stereo_min_time_s"]):
            return None
        angle0 = float(oc.shape["angle_rad"])
        deltas = stereo_axis.choose_stereo_tilt_axis(
            angle0, K, tilt_deg=float(P["stereo_tilt_deg"]), current_pose_deg=(a0, b0), kin=kin
        )
        ladder, size_px = self._recentre_ladder(ctx)
        mag, dfo, _, _ = ladder[-1]
        self._imaging_as_found(ctx, "bayes_rock: stereo imaging")
        d0_nm = im.defocus_nm(ctx)
        im.set_mag(ctx, mag, "bayes_rock stereo: %g x" % mag)
        im.set_defocus_nm(ctx, d0_nm + dfo, "bayes_rock stereo: contrast offset")
        poses = [(a0, b0)]
        angles = [angle0]
        max_match_nm = float(P["stereo_max_match_nm"])
        max_ang_rad = math.radians(float(P["stereo_max_angle_diff_deg"]))
        try:
            for da, db in deltas:
                a_t, b_t = a0 + da, b0 + db
                a_cur, b_cur = self._move(ctx, a_t, b_t, "bayes_rock stereo tilt")
                frame = im.grab(ctx, self.cost, "bayes_rock stereo (%.1f, %.1f)" % (a_cur, b_cur), size_px)
                cands, _ = oc.candidates(ctx, frame, follow=True)
                if not cands:
                    cands, _ = oc.candidates(ctx, frame, follow=False)
                good = [
                    c
                    for c in cands
                    if c.get("angle_rad") is not None
                    and math.hypot(float(c["x_nm"]), float(c["y_nm"])) <= max_match_nm
                    and abs(_wrap_pi(float(c["angle_rad"]) - angle0)) <= max_ang_rad
                ]
                if good:
                    best_c = min(good, key=lambda c: math.hypot(float(c["x_nm"]), float(c["y_nm"])))
                    poses.append((a_cur, b_cur))
                    angles.append(float(best_c["angle_rad"]))
        finally:
            im.set_defocus_nm(ctx, d0_nm, "bayes_rock stereo: restore defocus")
            self._move(ctx, a0, b0, "bayes_rock stereo: restore stage tilt")
        if len(poses) < 2:
            tr.note("bayes_rock stereo: insufficient ridge observations (%d)" % len(poses))
            return None
        res = stereo_axis.solve_stereo_axis(poses, angles, K_stage_to_image=K, kin=kin, ref_pose_deg=(a0, b0))
        self.report["stereo"] = {
            "ok": bool(res.ok),
            "n_poses": len(poses),
            "azimuth_deg": None if not res.ok else float(res.azimuth_deg),
            "elevation_mrad": None if not res.ok else float(res.elevation_mrad),
            "sigma_rad": None if not res.ok else float(res.sigma_rad),
            "reason": res.reason,
        }
        tr.estimate("bayes_rock_stereo_axis", self.report["stereo"], None)
        if not res.ok:
            return None
        return {"axis_beam": res.axis_beam, "sigma_rad": res.sigma_rad}

    # ------------------------------------------------------------------------------------------------ 5. stage move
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
        self.report.setdefault("tilt_log", []).append([str(why), float(a), float(b)])
        return a, b

    # ------------------------------------------------------------------------------------------------ 6. 2-tier verify
    def _verify_two_tier(self, ctx, label, tilts, ser, phase_objs, lam, kv, tau, a_deg, b_deg, kin, stereo_prior=None):
        """Independent Tier-1 (model-free Friedel) + Tier-2 (cold-start Bayesian) verification."""
        P, tr = self.P, ctx.tracer
        pos, I, sI, obs, nd, beam_tilts = self._extract_track_arrays(tilts, ser)
        t1 = friedel_rocking.fit_friedel(
            pos,
            I,
            sI,
            obs,
            beam_tilts,
            lam,
            tau_mrad=tau,
            n_detected=nd,
            u_max_mrad=float(P.get("friedel_u_max_mrad", 22.0)),
            alpha_deg=a_deg,
            beta_deg=b_deg,
            kin=kin,
        )
        t2 = bayes_orient.verify_cold_start(
            pos_mrad=pos,
            I=I,
            sigma_I=sI,
            observable=obs,
            tilt_mrad=beam_tilts,
            phases=phase_objs,
            lam_nm=lam,
            tau_mrad=tau,
            alpha_deg=a_deg,
            beta_deg=b_deg,
            stereo_axis_prior=stereo_prior,
            device=str(P.get("device", "auto")),
            scattering_model=str(P.get("scattering_model", "lobato")),
            kv=kv,
            kin=kin,
            verify_mrad=float(P["verify_mrad"]),
            max_index=int(P["max_index"]),
        )
        u2_mrad = _beam_zone_offset_from_verify(t2, phase_objs)
        t2_non_offset_reasons = [r for r in t2.reasons if not r.startswith("offset ")]
        t2_fit_trusted = bool(t2.R_b is not None and len(t2_non_offset_reasons) == 0 and u2_mrad is not None)
        cc_ok, cc_msg = friedel_rocking.cross_check(
            t1, u2_mrad, t2_fit_trusted, max_disagreement_mrad=float(P["cross_check_max_mrad"])
        )

        R_stage = kin.stage_rotation(float(a_deg), float(b_deg))
        t2_Rc = (R_stage.T @ t2.R_b) if t2.R_b is not None else None

        tier = "none"
        fit_trusted = False
        u_mrad = None
        offset_mrad = float("nan")
        res_ab = np.full(2, np.nan, dtype=float)
        phase_v, uvw_v, R_c_v = None, None, None
        reasons = []

        if t1.trusted and t2_fit_trusted:
            if cc_ok:
                tier = "tier1_friedel"
                fit_trusted = True
                u_mrad = t1.tilt_mrad.copy()
                offset_mrad = float(np.hypot(*u_mrad))
                res_ab = t1.residual_ab_mrad.copy()
                phase_v, uvw_v, R_c_v = t2.phase, t2.uvw, t2_Rc
            else:
                tier = "none"
                fit_trusted = False
                u_mrad = t1.tilt_mrad.copy()
                offset_mrad = float(np.hypot(*u_mrad))
                res_ab = t1.residual_ab_mrad.copy()
                reasons.append(cc_msg)
        elif t1.trusted:
            tier = "tier1_friedel"
            fit_trusted = True
            u_mrad = t1.tilt_mrad.copy()
            offset_mrad = float(np.hypot(*u_mrad))
            res_ab = t1.residual_ab_mrad.copy()
            if t2.R_b is not None:
                phase_v, uvw_v, R_c_v = t2.phase, t2.uvw, t2_Rc
        elif t2_fit_trusted:
            tier = "tier2_bayes"
            fit_trusted = True
            u_mrad = u2_mrad.copy()
            offset_mrad = float(t2.offset_mrad)
            res_ab = t2.residual_ab_mrad.copy()
            phase_v, uvw_v, R_c_v = t2.phase, t2.uvw, t2_Rc
        else:
            reasons.extend(["tier1: " + "; ".join(t1.reasons)] if t1.reasons else [])
            reasons.extend(["tier2: " + "; ".join(t2.reasons)] if t2.reasons else [])
            if t2.R_b is not None and math.isfinite(t2.offset_mrad):
                offset_mrad = float(t2.offset_mrad)
                res_ab = t2.residual_ab_mrad.copy()
                u_mrad = u2_mrad
            elif t1.ok and np.isfinite(t1.tilt_mrad).all():
                offset_mrad = float(np.hypot(*t1.tilt_mrad))
                res_ab = t1.residual_ab_mrad.copy()
                u_mrad = t1.tilt_mrad.copy()

        on_zone = bool(fit_trusted and math.isfinite(offset_mrad) and offset_mrad <= float(P["verify_mrad"]))
        tr.estimate(
            "bayes_rock_verify",
            {
                "label": label,
                "tier": tier,
                "fit_trusted": fit_trusted,
                "on_zone": on_zone,
                "offset_mrad": None if not math.isfinite(offset_mrad) else float(offset_mrad),
                "residual_ab_mrad": None if not np.isfinite(res_ab).all() else [float(res_ab[0]), float(res_ab[1])],
                "n_spots": int(ser.n_tracks),
                "tier1_trusted": bool(t1.trusted),
                "tier1_n_pairs": int(t1.n_pairs),
                "tier1_offset_mrad": None if not np.isfinite(t1.tilt_mrad).all() else float(np.hypot(*t1.tilt_mrad)),
                "tier1_sigma_loo_mrad": None if not math.isfinite(t1.sigma_loo_mrad) else float(t1.sigma_loo_mrad),
                "tier2_trusted": bool(t2.trusted),
                "tier2_fit_trusted": bool(t2_fit_trusted),
                "tier2_offset_mrad": None if not math.isfinite(t2.offset_mrad) else float(t2.offset_mrad),
                "tier2_sigma_loo_mrad": None if not math.isfinite(t2.sigma_loo_mrad) else float(t2.sigma_loo_mrad),
                "tier2_phase": t2.phase,
                "cross_check_ok": bool(cc_ok),
                "cross_check_msg": cc_msg,
                "reasons": reasons,
            },
            None,
        )
        return {
            "tier": tier,
            "fit_trusted": fit_trusted,
            "on_zone": on_zone,
            "u_mrad": u_mrad,
            "offset_mrad": offset_mrad,
            "residual_ab_mrad": res_ab,
            "n_spots": int(ser.n_tracks),
            "phase": phase_v,
            "uvw": uvw_v,
            "R_c": R_c_v,
            "t1": t1,
            "t2": t2,
            "reasons": reasons,
            "cross_check_msg": cc_msg,
        }

    # ------------------------------------------------------------------------------------------------ main route
    def _run(self, ctx: StageContext, t0: float) -> StageResult:
        P, b, tr, inst = self.P, ctx.belief, ctx.tracer, ctx.instrument
        phase_objs = self._load_phases(ctx)
        if not phase_objs:
            return StageResult("failed", b, note="no phase_library configured; nothing to infer against")

        cfg = inst.config
        kv = float(getattr(cfg, "ht_kv", 300.0) or 300.0)
        lam = float(getattr(cfg, "wavelength_nm", 0.0) or scattering_lobato.wavelength_nm(kv))
        r_bt = cfg.response("beam_tilt", "beam_direction") if hasattr(cfg, "response") else None
        self.M = np.asarray((r_bt.params or {}).get("matrix", np.eye(2)), float) if r_bt is not None else np.eye(2)
        self.M_inv = np.linalg.inv(self.M)
        m_status = getattr(r_bt, "status", "unknown") if r_bt is not None else "unknown"
        rt = b.get("beam_tilt_residual_mrad")
        tau = (0.0, 0.0) if rt is None else (float(rt[0]), float(rt[1]))
        kin = zp.Kinematics()
        max_t = float(P["max_tilt_deg"])
        kin_target = zp.Kinematics(
            alpha_lim=(-min(abs(kin.alpha_lim[0]) - kin.margin_deg, max_t), min(abs(kin.alpha_lim[1]) - kin.margin_deg, max_t)),
            beta_lim=(-min(abs(kin.beta_lim[0]) - kin.margin_deg, max_t), min(abs(kin.beta_lim[1]) - kin.margin_deg, max_t)),
            margin_deg=0.0,
        )
        K_stage = self._K_stage_to_image(ctx)

        # MotionFilter initialized from belief height / drift
        z_err_um = float(b.get("z_error_um", 0.0) or 0.0)
        z_cov = b.cov.get("z_error_um") if hasattr(b, "cov") else None
        z_sig_um = math.sqrt(float(np.asarray(z_cov).ravel()[0])) if (z_cov is not None and np.size(z_cov)) else 0.5
        z_sig_um = max(0.1, min(z_sig_um, 5.0))
        mf = motion_solver.MotionFilter(height_um=z_err_um, sigma_um=z_sig_um, kin=kin)
        drift_note = b.notes.get("drift_nm_per_s")
        if drift_note is not None and len(drift_note) == 2 and np.isfinite(drift_note).all():
            mf.prior[1:] = np.asarray(drift_note, float)
            mf.mean[1:] = np.asarray(drift_note, float)

        # ---- 1. Object-class-aware re-centring & disc placement
        ladder, _ = self._recentre_ladder(ctx)
        centre_mag = float(ladder[-1][0])
        self.place_mag = max(float(P["min_place_mag"]), min(float(P["place_mag"]), centre_mag))

        target_nm = np.asarray(b.get("particle_offset_nm", np.zeros(2)), float)[:2]
        if P["recentre_before"]:
            off = self._recentre(ctx, "before condensed disc placement")
            if off is None:
                return StageResult("failed", b, note="particle not seen in re-centring image before series")
            target_nm = off
        d, pivot_ok = self._setup_disc_and_pivot(ctx, target_nm)
        degraded = []
        if not pivot_ok:
            degraded.append("pivot residual %.1f nm" % self.report["pivot"]["residual_nm"])
        if not self.disc_ideal:
            degraded.append(
                "disc radius %.1f nm outside ideal %s" % (d["radius_nm"], tuple(P["disc_radius_ideal_nm"]))
            )

        # ---- 2-3. Coarse dual-ring diffraction series + Bayesian inference
        if self._left(ctx) < float(P["series_reserve_s"]):
            return StageResult("failed", b, note="stage time ran out before coarse diffraction series")
        self._diffraction(ctx)
        # ADR 0014: latch target_id at the first diffraction pattern (before any stage tilt)
        if P.get("target_id_latch", True):
            tid = int(b.notes.get("target_id", 0))
            b.notes["target_latched"] = True
            b.notes["aligned_target_id"] = tid
            refs_cur = b.notes.get("target_refs") or {}
            same_t = [r for r in refs_cur.values() if r.get("target_id", 0) == tid]
            latched_sz = float(same_t[-1]["size_nm"]) if same_t else float(b.notes.get("target_size_nm") or 25.0)
            b.notes["latched_size_nm"] = latched_sz
            b.notes["post_latch_refine_delta_nm"] = [0.0, 0.0]
            tr.note("S6 target_id latched at first diffraction pattern", target_id=tid, latched_size_nm=latched_sz)
        coarse = self._acquire_coarse_series(ctx, "coarse dual-ring")
        frames, tilts, ser = coarse["frames"], coarse["tilts"], coarse["series"]
        a_now, b_now = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
        stereo_prior = None
        stereo_tried = False

        post = self._infer(ctx, "coarse dual-ring", tilts, ser, phase_objs, lam, kv, tau, a_now, b_now, kin, stereo_prior)
        self.report["series"].append(
            {
                "label": "coarse dual-ring",
                "n_frames": int(len(tilts)),
                "n_tracks": int(ser.n_tracks),
                "phase": post.phase if post.best else None,
                "explained": None if post.best is None else float(post.best.explained),
                "sigma_tilt_mrad": None if post.best is None else float(post.best.sigma_tilt_mrad),
                "stage_deg": [a_now, b_now],
            }
        )

        # ---- 4a. Geometry-triggered 2-tilt stereo (elongated + collinear or multimodal/uncertain)
        oc = objects.selected(ctx)
        is_collinear = (not post.ok) or (not math.isfinite(post.track_cond)) or (post.track_cond > 8.0) or (ser.n_tracks <= 2)
        is_ambig_elong = (
            (len(post.modes) >= 2 and float(post.modes[1].weight) > 0.10)
            or (post.best is not None and float(post.best.sigma_tilt_mrad) > 1.5)
        )
        if (is_collinear or is_ambig_elong) and oc.name == "elongated" and oc.shape.get("angle_rad") is not None:
            stereo_tried = True
            stereo_prior = self._try_stereo_axis(ctx, a_now, b_now, kin, K_stage)
            self._condensed(ctx, "bayes_rock: return after stereo")
            self._set(ctx, "magnification", float(self.place_mag), "bayes_rock: placement mag after stereo")
            self.disc = self._place(ctx, target_nm, "bayes_rock placement after stereo")
            self._diffraction(ctx)
            if stereo_prior is not None:
                post = self._infer(
                    ctx, "coarse + stereo", tilts, ser, phase_objs, lam, kv, tau, a_now, b_now, kin, stereo_prior
                )

        # ---- 4b. Active OED (up to oed_max_rounds)
        for oed_i in range(int(P["oed_max_rounds"])):
            if not post.ok or self._left(ctx) < float(P["series_reserve_s"]):
                break
            beam_tilts = tilts @ self.M.T
            origin = ser.beam_mrad[0] if (len(ser.beam_mrad) and np.isfinite(ser.beam_mrad[0]).all()) else np.zeros(2)
            B_resp = ser.beam_response if ser.beam_response is not None else self.M
            motion_nom = B_resp + tilt_series.gain_matrix(ser.walk_gain)
            motion_beam = motion_nom @ self.M_inv
            plan = active_probe.select_probes(
                post,
                beam_tilts,
                origin_mrad=origin,
                motion=motion_beam,
                acceptance_mrad=coarse["acceptance"],
                keep_radius_mrad=float(P["keep_radius_mrad"]),
                tau_mrad=tau,
                lam_nm=lam,
                kv=kv,
                n_probes=int(P["oed_max_probes"]),
                sigma_thresh_mrad=float(P["oed_sigma_thresh_mrad"]),
            )
            self.report["oed_rounds"].append(
                {
                    "round": oed_i + 1,
                    "mode": plan.mode,
                    "n_probes": int(len(plan.tilts_mrad)),
                    "needs_stereo": bool(plan.needs_stereo),
                    "reason": plan.reason,
                }
            )
            tr.estimate("bayes_rock_oed", self.report["oed_rounds"][-1], None)
            if plan.needs_stereo and not stereo_tried and oc.name == "elongated" and oc.shape.get("angle_rad") is not None:
                stereo_tried = True
                stereo_prior = self._try_stereo_axis(ctx, a_now, b_now, kin, K_stage)
                self._condensed(ctx, "bayes_rock: return after OED stereo")
                self._set(ctx, "magnification", float(self.place_mag), "bayes_rock: placement mag after stereo")
                self.disc = self._place(ctx, target_nm, "bayes_rock placement after stereo")
                self._diffraction(ctx)
                if stereo_prior is not None:
                    post = self._infer(
                        ctx, "oed + stereo", tilts, ser, phase_objs, lam, kv, tau, a_now, b_now, kin, stereo_prior
                    )
                    continue
            if plan.mode not in ("eig_disambiguate", "d_optimal", "orthogonal_rocking") or len(plan.tilts_mrad) == 0:
                break
            nom_probes = np.asarray(plan.tilts_mrad, float) @ self.M_inv.T
            t_list = list(tilts)
            self._take_tilts(ctx, "OED %d" % (oed_i + 1), plan.mode, nom_probes, frames, t_list)
            self._tilt(ctx, (0.0, 0.0), "OED %d: back to zero tilt" % (oed_i + 1))
            tilts = np.asarray(t_list, float)
            ser = self._track(ctx, frames, tilts)
            post = self._infer(
                ctx, "coarse + OED %d" % (oed_i + 1), tilts, ser, phase_objs, lam, kv, tau, a_now, b_now, kin, stereo_prior
            )

        # ---- 4c. Bounded ±6 deg stage fallback when starved (low quality tracks, collinear strong row, poor walk lock, or low explained)
        n_qual = len(self._quality_tracks(ser, len(tilts)))
        walk_bad = len(tilts) >= 10 and int(ser.walk_pairs) < int(P.get("fallback_min_walk_pairs", 6))
        row_collinear = (oc.name != "elongated") and self._strong_tracks_collinear(ser, len(tilts))
        starved = (
            n_qual < int(P["fallback_min_tracks"])
            or row_collinear
            or walk_bad
            or not post.ok
            or post.best is None
            or post.best.explained < float(P["fallback_min_explained"])
        )
        if starved and self._left(ctx) > float(P["series_reserve_s"]):
            a_orig, b_orig = a_now, b_now
            fb_d = float(P["fallback_tilt_deg"])
            lo_a, hi_a = kin.alpha_lim[0] + kin.margin_deg, kin.alpha_lim[1] - kin.margin_deg
            lo_b, hi_b = kin.beta_lim[0] + kin.margin_deg, kin.beta_lim[1] - kin.margin_deg
            # Order poses moving toward holder centre first (keeps tilts well inside limits)
            sa0 = -1.0 if a_orig > 0.5 else 1.0
            sb0 = -1.0 if b_orig > 0.5 else 1.0
            raw_poses = []
            if math.hypot(a_orig, b_orig) > 3.0:
                raw_poses.append((a_orig + sa0 * fb_d, b_orig + sb0 * fb_d))
            raw_poses += [
                (a_orig + sa0 * fb_d, b_orig),
                (a_orig, b_orig + sb0 * fb_d),
                (a_orig - sa0 * fb_d, b_orig),
                (a_orig, b_orig - sb0 * fb_d),
            ]
            fb_poses = [
                (max(lo_a, min(hi_a, pa)), max(lo_b, min(hi_b, pb)))
                for pa, pb in raw_poses
                if math.hypot(pa - a_orig, pb - b_orig) >= 1.0
            ][: int(P["fallback_max_poses"])]
            fb_hit = False
            a_cur, b_cur = a_orig, b_orig
            for pi, (pa, pb) in enumerate(fb_poses):
                if self._left(ctx) < float(P["series_reserve_s"]):
                    break
                pred_nm, pred_cov = mf.predict_post_tilt_nm(
                    a_cur, b_cur, pa, pb, 5.0, K_stage_to_image=K_stage, z_fallback_um=z_err_um
                )
                a_cur, b_cur = self._move(ctx, pa, pb, "bayes_rock fallback pose %d" % (pi + 1))
                walk_est = max(float(np.hypot(*pred_nm)), abs(z_err_um) * math.sin(math.radians(fb_d)) * 1000.0)
                if walk_est > 10.0:
                    off_fb = self._recentre(
                        ctx,
                        "fallback pose %d re-centre" % (pi + 1),
                        guess_nm=pred_nm,
                        expect_sigma_nm=max(30.0, math.sqrt(max(0.5 * float(np.trace(pred_cov)), 0.0))),
                        allow_ladder=True,
                    )
                    if off_fb is None:
                        continue
                    target_nm = off_fb
                    self._condensed(ctx, "bayes_rock fallback condensed")
                    self._set(ctx, "magnification", float(self.place_mag), "bayes_rock fallback place mag")
                    self.disc = self._place(ctx, target_nm, "bayes_rock fallback placement")
                self._diffraction(ctx)
                rc = float(P["fallback_cross_mrad"])
                probe_t = tilt_series.ring(int(P.get("fallback_probe_n", 6)), rc)
                s_fb = self._acquire_simple_series(ctx, "fallback ring %d" % (pi + 1), probe_t)
                fb_q = len(self._quality_tracks(s_fb["series"], len(s_fb["tilts"])))
                if fb_q >= int(P["fallback_min_tracks"]) and int(s_fb["series"].walk_pairs) >= int(P.get("fallback_min_walk_pairs", 6)):
                    ring_t = tilt_series.ring(int(P["fallback_ring_n"]), float(P["fallback_ring_mrad"]), phase_rad=math.radians(15.0))
                    tl, _, _, _ = self._plan_tilts(ctx, "fallback outer", ring_t, s_fb["series"], s_fb["px"], s_fb["n_px"])
                    fb_frames = list(s_fb["frames"])
                    fb_tilts = list(s_fb["tilts"])
                    if len(tl):
                        self._take_tilts(ctx, "fallback outer", "ring", tl, fb_frames, fb_tilts)
                        self._tilt(ctx, (0.0, 0.0), "fallback outer: back to zero")
                    fb_tilts_arr = np.asarray(fb_tilts, float)
                    fb_ser = self._track(ctx, fb_frames, fb_tilts_arr)
                    fb_post = self._infer(
                        ctx, "fallback %d" % (pi + 1), fb_tilts_arr, fb_ser, phase_objs, lam, kv, tau, a_cur, b_cur, kin, stereo_prior
                    )
                    if fb_post.ok and fb_post.best is not None and (
                        post.best is None or fb_post.best.explained > post.best.explained + 0.05
                    ):
                        frames, tilts, ser, post = fb_frames, fb_tilts_arr, fb_ser, fb_post
                        a_now, b_now = a_cur, b_cur
                        fb_hit = True
                        if fb_post.best.explained >= float(P["fallback_min_explained"]):
                            break
            self.report["fallback"] = {"triggered": True, "hit": fb_hit, "final_pose_deg": [a_cur, b_cur]}
            if not fb_hit and (abs(a_cur - a_orig) > 1e-3 or abs(b_cur - b_orig) > 1e-3):
                self._move(ctx, a_orig, b_orig, "bayes_rock fallback: restore original tilt")
                a_now, b_now = a_orig, b_orig
                off_rst = self._recentre(ctx, "after failed fallback restore", allow_ladder=True)
                if off_rst is not None:
                    target_nm = off_rst

        if not post.ok or post.best is None:
            return StageResult("failed", b, note="Bayesian orientation failed: %s; stage not moved" % (post.reason or "no posterior mode"))
        # Refuse blind stage tilt on unindexed noise (prevents losing target on un-illuminated needles/powder)
        n_qual_final = len(self._quality_tracks(ser, len(tilts)))
        if (post.best.n_matched < 3 and not post.used_stereo_prior) or (n_qual_final < 2 and int(ser.walk_pairs) < 4):
            return StageResult(
                "failed",
                b,
                note="insufficient crystal signal (n_matched=%d, n_qual=%d, walk_pairs=%d); stage not moved"
                % (int(post.best.n_matched), n_qual_final, int(ser.walk_pairs)),
            )

        # ---- 5. Zero-move check, coarse backlash-safe stage move & MotionFilter handoff
        a_now, b_now = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
        target = bayes_orient.select_zone_target(
            post,
            a_now,
            b_now,
            kin=kin_target,
            max_index=int(P["max_index"]),
            tol_mrad=float(P["verify_mrad"]),
        )
        if target is None:
            return StageResult("failed", b, note="no reachable low-index zone within holder limits; stage not moved")
        if target.dist_mrad > float(P["max_move_mrad"]):
            return StageResult(
                "failed",
                b,
                note="nearest zone %s is %.0f mrad away (> max_move_mrad %.0f); stage not moved"
                % (target.uvw, target.dist_mrad, float(P["max_move_mrad"])),
            )

        zone_uvw = target.uvw
        phase_name = target.phase
        R_c = target.R_c.copy()
        moves = 0

        already_on_zone = (
            target.dist_mrad <= float(P["already_on_zone_mrad"])
            and post.best.explained >= float(P["already_on_zone_min_explained"])
        )
        self.report["already_on_zone"] = bool(already_on_zone)
        tr.estimate(
            "zone_target",
            {
                "uvw": list(zone_uvw),
                "phase": phase_name,
                "alpha_deg": float(target.alpha_deg),
                "beta_deg": float(target.beta_deg),
                "dist_mrad": float(target.dist_mrad),
                "prob_within_tol": float(target.prob_within_tol),
                "already_on_zone": bool(already_on_zone),
                "source": "bayes_orient",
            },
            None,
            stage="bayes_rock",
        )

        if not already_on_zone:
            t_move_start = time.time()
            a1, b1 = self._approach(ctx, target.alpha_deg, target.beta_deg, "bayes_rock: to zone %s" % (zone_uvw,))
            moves += 1
            b.notes["s6_approach_sign"] = [int(x) for x in P["approach_sign"]]
            self.report["moves"].append(
                {
                    "kind": "coarse",
                    "from_deg": [a_now, b_now],
                    "to_deg": [a1, b1],
                    "dist_mrad": float(target.dist_mrad),
                    "zone": list(zone_uvw),
                }
            )
            dt_s = max(time.time() - t_move_start, 1.0)
            pred_nm, pred_cov = mf.predict_post_tilt_nm(
                a_now, b_now, a1, b1, dt_s, K_stage_to_image=K_stage, z_fallback_um=z_err_um
            )
            expect_sig = max(30.0, math.sqrt(max(0.5 * float(np.trace(pred_cov)), 0.0)))
            tr.estimate(
                "bayes_rock_motion_pred",
                {"pred_nm": pred_nm.tolist(), "expect_sigma_nm": expect_sig, "dt_s": dt_s},
                None,
            )
            try:
                sx0, sy0 = float(inst.read("stage_x")), float(inst.read("stage_y"))
            except Exception:
                sx0, sy0 = None, None
            off_after = self._recentre(
                ctx,
                "after coarse stage tilt",
                guess_nm=pred_nm,
                expect_sigma_nm=expect_sig,
                allow_ladder=True,
            )
            if off_after is None:
                degraded.append("particle not seen after coarse stage tilt; no verification")
                return self._finalize(
                    ctx,
                    b,
                    inst,
                    tr,
                    R_c=R_c,
                    zone_uvw=zone_uvw,
                    phase_name=phase_name,
                    moves=moves,
                    ver=None,
                    pivot_ok=pivot_ok,
                    m_status=m_status,
                    degraded=degraded,
                )
            # Observe actual walk into MotionFilter when stage_x/stage_y readback is available
            if sx0 is not None and sy0 is not None:
                try:
                    ds_nm = np.array([float(inst.read("stage_x")) - sx0, float(inst.read("stage_y")) - sy0]) * 1e9
                    walk_obs_nm = -K_stage @ ds_nm + (off_after - target_nm)
                    h_stage = motion_solver.walk_jacobian((a_now, b_now), (a1, b1), kin=kin)
                    h_img = K_stage @ h_stage
                    mf.observe(h_img, dt_s, walk_obs_nm, sigma_nm=10.0)
                except Exception:
                    pass
            target_nm = off_after
            self._condensed(ctx, "bayes_rock: condensed illumination after re-centre")
            self._set(ctx, "magnification", float(self.place_mag), "bayes_rock: placement mag after tilt")
            self.disc = self._place(ctx, target_nm, "bayes_rock placement after tilt")
            a_now, b_now = a1, b1
        else:
            b.notes["s6_approach_sign"] = [int(x) for x in P["approach_sign"]]

        # ---- 6. Thickness-adapted verify ring + 2-tier independent verification + at most 1 fine move
        g_vals = [float(np.hypot(*t.pos_mrad)) / (lam * 1e3) for t in ser.tracks if float(np.hypot(*t.pos_mrad)) >= 2.5]
        g_min = float(np.clip(min(g_vals), 2.0, 10.0)) if g_vals else 4.5
        t_hat = float(post.thickness_nm) if math.isfinite(post.thickness_nm) else 15.0
        r_ver = active_probe.verify_ring_radius_mrad(
            g_min, t_hat, lam, r_min=float(P["verify_r_min_mrad"]), r_max=float(P["verify_r_max_mrad"])
        )

        ver = None
        if self._left(ctx) >= float(P["series_reserve_s"]):
            self._diffraction(ctx)
            ring_ver = tilt_series.ring(int(P["verify_ring_n"]), r_ver)
            s_ver = self._acquire_simple_series(ctx, "verification ring", ring_ver)
            a_now, b_now = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
            ver = self._verify_two_tier(
                ctx,
                "verification ring",
                s_ver["tilts"],
                s_ver["series"],
                phase_objs,
                lam,
                kv,
                tau,
                a_now,
                b_now,
                kin,
                stereo_prior=stereo_prior,
            )
            if ver["phase"]:
                phase_name = ver["phase"]
            if ver["uvw"] is not None:
                zone_uvw = ver["uvw"]
            if ver["R_c"] is not None:
                R_c = ver["R_c"]
            self.report["series"].append(
                {
                    "label": "verification ring",
                    "n_frames": int(len(s_ver["tilts"])),
                    "n_tracks": int(s_ver["series"].n_tracks),
                    "r_ver_mrad": float(r_ver),
                    "tier": ver["tier"],
                    "fit_trusted": bool(ver["fit_trusted"]),
                    "offset_mrad": None if not math.isfinite(ver["offset_mrad"]) else float(ver["offset_mrad"]),
                    "stage_deg": [a_now, b_now],
                }
            )

            # Second look (opt-in, `second_look`): the first move was made on one inference and its verification
            # fit is not trusted. Measure again from THIS pose with a full coarse series and a cold-start inference.
            # If that independent inference puts the nearest zone further than `second_look_agree_mrad` away and is
            # at least as well explained as the first one, move there and verify again; otherwise stay.
            if (
                bool(P.get("second_look", False))
                and not ver["fit_trusted"]
                and moves == 1
                and self._left(ctx) >= float(P["second_look_min_left_s"])
            ):
                look = {"triggered": True, "moved": False, "reason": ""}
                self.report["second_look"] = look
                try:
                    self._diffraction(ctx)
                    c2 = self._acquire_coarse_series(ctx, "second look")
                    a_now, b_now = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
                    post2 = self._infer(
                        ctx, "second look", c2["tilts"], c2["series"], phase_objs, lam, kv, tau, a_now, b_now, kin, stereo_prior
                    )
                    ex1 = float(post.best.explained) if post.best is not None else 0.0
                    ex2 = None if (not post2.ok or post2.best is None) else float(post2.best.explained)
                    look.update(explained_first=ex1, explained=ex2, n_tracks=int(c2["series"].n_tracks),
                                walk_pairs=int(c2["series"].walk_pairs), stage_deg=[a_now, b_now])
                    self.report["series"].append(
                        {"label": "second look", "n_frames": int(len(c2["tilts"])), "n_tracks": int(c2["series"].n_tracks),
                         "phase": post2.phase if post2.best else None, "explained": ex2, "stage_deg": [a_now, b_now]}
                    )
                    n_q2 = len(self._quality_tracks(c2["series"], len(c2["tilts"])))
                    tgt2 = None
                    if ex2 is None:
                        look["reason"] = "no posterior"
                    elif post2.best.n_matched < 3 or (n_q2 < 2 and int(c2["series"].walk_pairs) < 4):
                        look["reason"] = "insufficient signal"
                    elif ex2 < max(float(P["second_look_min_explained"]), ex1 - float(P["second_look_explained_margin"])):
                        look["reason"] = "not better explained than the first inference"
                    else:
                        tgt2 = bayes_orient.select_zone_target(
                            post2, a_now, b_now, kin=kin_target, max_index=int(P["max_index"]), tol_mrad=float(P["verify_mrad"])
                        )
                        if tgt2 is None:
                            look["reason"] = "no reachable zone"
                        else:
                            look.update(zone=list(tgt2.uvw), phase=tgt2.phase, dist_mrad=float(tgt2.dist_mrad),
                                        prob_within_tol=float(tgt2.prob_within_tol))
                            if tgt2.dist_mrad <= float(P["second_look_agree_mrad"]):
                                look["reason"] = "agrees with the current pose"
                                tgt2 = None
                            elif tgt2.dist_mrad > float(P["max_move_mrad"]):
                                look["reason"] = "zone too far"
                                tgt2 = None
                    tr.estimate("bayes_rock_second_look", dict(look), None)
                    if tgt2 is not None:
                        t_m2 = time.time()
                        a2, b2 = self._approach(ctx, tgt2.alpha_deg, tgt2.beta_deg, "bayes_rock: second-look move %s" % (tgt2.uvw,))
                        moves += 1
                        look["moved"] = True
                        zone_uvw, phase_name, R_c = tgt2.uvw, tgt2.phase, tgt2.R_c.copy()
                        post = post2
                        self.report["moves"].append(
                            {"kind": "second_look", "from_deg": [a_now, b_now], "to_deg": [a2, b2],
                             "dist_mrad": float(tgt2.dist_mrad), "zone": list(zone_uvw)}
                        )
                        dt2 = max(time.time() - t_m2, 1.0)
                        pred2, cov2 = mf.predict_post_tilt_nm(
                            a_now, b_now, a2, b2, dt2, K_stage_to_image=K_stage, z_fallback_um=z_err_um
                        )
                        off2 = self._recentre(
                            ctx,
                            "after second-look move",
                            guess_nm=pred2,
                            expect_sigma_nm=max(30.0, math.sqrt(max(0.5 * float(np.trace(cov2)), 0.0))),
                            allow_ladder=True,
                        )
                        a_now, b_now = a2, b2
                        if off2 is None:
                            degraded.append("particle not seen after second-look move; no verification")
                            return self._finalize(
                                ctx, b, inst, tr, R_c=R_c, zone_uvw=zone_uvw, phase_name=phase_name, moves=moves,
                                ver=None, pivot_ok=pivot_ok, m_status=m_status, degraded=degraded,
                            )
                        target_nm = off2
                        self._condensed(ctx, "bayes_rock: condensed after second-look move")
                        self._set(ctx, "magnification", float(self.place_mag), "bayes_rock: place mag after second look")
                        self.disc = self._place(ctx, target_nm, "bayes_rock placement after second-look move")
                        self._diffraction(ctx)
                        s_ver = self._acquire_simple_series(
                            ctx, "verification ring (second look)", tilt_series.ring(int(P["verify_ring_n"]), r_ver)
                        )
                        ver = self._verify_two_tier(
                            ctx, "verification ring (second look)", s_ver["tilts"], s_ver["series"], phase_objs, lam, kv,
                            tau, a_now, b_now, kin, stereo_prior=stereo_prior,
                        )
                        if ver["phase"]:
                            phase_name = ver["phase"]
                        if ver["uvw"] is not None:
                            zone_uvw = ver["uvw"]
                        if ver["R_c"] is not None:
                            R_c = ver["R_c"]
                        self.report["series"].append(
                            {"label": "verification ring (second look)", "n_frames": int(len(s_ver["tilts"])),
                             "n_tracks": int(s_ver["series"].n_tracks), "r_ver_mrad": float(r_ver), "tier": ver["tier"],
                             "fit_trusted": bool(ver["fit_trusted"]),
                             "offset_mrad": None if not math.isfinite(ver["offset_mrad"]) else float(ver["offset_mrad"]),
                             "stage_deg": [a_now, b_now]}
                        )
                except (CameraRefused, RouteError):
                    raise
                except Exception as ex:                            # the second look must never cost the first result
                    look["reason"] = "error: %r" % ex
                    tr.note("bayes_rock second look failed: %r" % ex)

            # Verified 2nd coarse move: if cold-start Verify returned a trusted 3D orientation
            # pointing to a zone > fine_max_mrad away (e.g. phase refined on brighter ring or mirror resolved),
            # execute that verified move, re-centre, and re-verify at thickness-adapted radius!
            if (
                ver["fit_trusted"]
                and not ver["on_zone"]
                and ver["R_c"] is not None
                and ver["phase"]
                and float(P["fine_max_mrad"]) < ver["offset_mrad"] <= float(P["max_move_mrad"])
                and moves < int(P.get("max_coarse_moves", 2))
                and self._left(ctx) >= float(P["series_reserve_s"])
            ):
                ph_ver = next((ph for ph in phase_objs if ph.name == ver["phase"]), None)
                if ph_ver is not None:
                    comps_v = getattr(ph_ver, "phases", None) or getattr(ph_ver, "components", None)
                    A_ver = np.asarray(comps_v[0].A if comps_v else ph_ver.A, float)
                    zs_v = zp.reachable_zones(ver["R_c"], A_ver, kin_target, a_now, b_now, max_index=int(P["max_index"]))
                    if zs_v and zs_v[0]["dist_mrad"] <= float(P["max_move_mrad"]):
                        z2 = zs_v[0]
                        t_m2 = time.time()
                        a2, b2 = self._approach(ctx, z2["alpha"], z2["beta"], "bayes_rock: verified 2nd coarse move %s" % (z2["uvw"],))
                        moves += 1
                        zone_uvw = tuple(z2["uvw"])
                        self.report["moves"].append(
                            {
                                "kind": "coarse_verified",
                                "from_deg": [a_now, b_now],
                                "to_deg": [a2, b2],
                                "dist_mrad": float(z2["dist_mrad"]),
                                "zone": list(zone_uvw),
                            }
                        )
                        dt2 = max(time.time() - t_m2, 1.0)
                        pred2, cov2 = mf.predict_post_tilt_nm(
                            a_now, b_now, a2, b2, dt2, K_stage_to_image=K_stage, z_fallback_um=z_err_um
                        )
                        off2 = self._recentre(
                            ctx,
                            "after verified 2nd coarse move",
                            guess_nm=pred2,
                            expect_sigma_nm=max(30.0, math.sqrt(max(0.5 * float(np.trace(cov2)), 0.0))),
                            allow_ladder=True,
                        )
                        if off2 is not None:
                            target_nm = off2
                            self._condensed(ctx, "bayes_rock: condensed after 2nd coarse move")
                            self._set(ctx, "magnification", float(self.place_mag), "bayes_rock: place mag after 2nd move")
                            self.disc = self._place(ctx, target_nm, "bayes_rock placement after 2nd move")
                            a_now, b_now = a2, b2
                            t_ver2 = float(ver["t2"].thickness_nm) if (ver["t2"] is not None and math.isfinite(ver["t2"].thickness_nm)) else t_hat
                            r_ver = active_probe.verify_ring_radius_mrad(
                                g_min, t_ver2, lam, r_min=float(P["verify_r_min_mrad"]), r_max=float(P["verify_r_max_mrad"])
                            )
                            self._diffraction(ctx)
                            ring_ver2 = tilt_series.ring(int(P["verify_ring_n"]), r_ver)
                            s_ver = self._acquire_simple_series(ctx, "verification ring 2", ring_ver2)
                            ver = self._verify_two_tier(
                                ctx,
                                "verification ring 2",
                                s_ver["tilts"],
                                s_ver["series"],
                                phase_objs,
                                lam,
                                kv,
                                tau,
                                a_now,
                                b_now,
                                kin,
                                stereo_prior=stereo_prior,
                            )
                            if ver["phase"]:
                                phase_name = ver["phase"]
                            if ver["uvw"] is not None:
                                zone_uvw = ver["uvw"]
                            if ver["R_c"] is not None:
                                R_c = ver["R_c"]
                            self.report["series"].append(
                                {
                                    "label": "verification ring 2",
                                    "n_frames": int(len(s_ver["tilts"])),
                                    "n_tracks": int(s_ver["series"].n_tracks),
                                    "r_ver_mrad": float(r_ver),
                                    "tier": ver["tier"],
                                    "fit_trusted": bool(ver["fit_trusted"]),
                                    "offset_mrad": None if not math.isfinite(ver["offset_mrad"]) else float(ver["offset_mrad"]),
                                    "stage_deg": [a_now, b_now],
                                }
                            )

            # Fine stage correction (at most 1 move)
            if (
                ver["fit_trusted"]
                and ver["u_mrad"] is not None
                and float(P["fine_min_mrad"]) <= ver["offset_mrad"] <= float(P["fine_max_mrad"])
                and self._left(ctx) >= float(P["series_reserve_s"])
            ):
                fine_tgt = friedel_rocking.stage_target(ver["u_mrad"], a_now, b_now, kin=kin)
                if fine_tgt is not None:
                    a_f, b_f = self._approach(ctx, fine_tgt[0], fine_tgt[1], "bayes_rock: fine zone refinement")
                    moves += 1
                    self.report["moves"].append(
                        {
                            "kind": "fine",
                            "from_deg": [a_now, b_now],
                            "to_deg": [a_f, b_f],
                            "measured_offset_mrad": float(ver["offset_mrad"]),
                            "tier": ver["tier"],
                        }
                    )
                    if ver["offset_mrad"] > float(P["fine_recentre_thresh_mrad"]):
                        pred_f, cov_f = mf.predict_post_tilt_nm(
                            a_now, b_now, a_f, b_f, 3.0, K_stage_to_image=K_stage, z_fallback_um=z_err_um
                        )
                        off_f = self._recentre(
                            ctx,
                            "after fine stage move",
                            guess_nm=pred_f,
                            expect_sigma_nm=max(30.0, math.sqrt(max(0.5 * float(np.trace(cov_f)), 0.0))),
                            allow_ladder=False,
                        )
                        if off_f is not None:
                            target_nm = off_f
                            self._condensed(ctx, "bayes_rock: condensed after fine move")
                            self._set(ctx, "magnification", float(self.place_mag), "bayes_rock: place mag after fine")
                            self.disc = self._place(ctx, target_nm, "bayes_rock placement after fine move")
                    a_now, b_now = a_f, b_f

                    # 5-frame cross confirmation at the final stage tilt
                    self._diffraction(ctx)
                    r_chk = min(r_ver, float(P["confirm_max_r_mrad"]))
                    cross_chk = np.array([[r_chk, 0.0], [-r_chk, 0.0], [0.0, r_chk], [0.0, -r_chk]])
                    s_chk = self._acquire_simple_series(ctx, "fine confirmation cross", cross_chk)
                    ver_chk = self._verify_two_tier(
                        ctx,
                        "fine confirmation cross",
                        s_chk["tilts"],
                        s_chk["series"],
                        phase_objs,
                        lam,
                        kv,
                        tau,
                        a_now,
                        b_now,
                        kin,
                        stereo_prior=stereo_prior,
                    )
                    # If 5-frame cross had spots but failed LOO stability, add 4 diagonals to stabilize
                    if (
                        not ver_chk["fit_trusted"]
                        and s_chk["series"].n_tracks >= 2
                        and self._left(ctx) >= float(P["series_reserve_s"])
                    ):
                        rd = r_chk / math.sqrt(2.0)
                        diag = np.array([[rd, rd], [-rd, rd], [rd, -rd], [-rd, -rd]])
                        tl_d, _, _, _ = self._plan_tilts(ctx, "fine confirm diag", diag, s_chk["series"], s_chk["px"], s_chk["n_px"])
                        if len(tl_d):
                            cf_frames = list(s_chk["frames"])
                            cf_tilts = list(s_chk["tilts"])
                            self._take_tilts(ctx, "fine confirm diag", "diag", tl_d, cf_frames, cf_tilts)
                            self._tilt(ctx, (0.0, 0.0), "fine confirm diag: zero")
                            cf_tilts_arr = np.asarray(cf_tilts, float)
                            cf_ser = self._track(ctx, cf_frames, cf_tilts_arr)
                            ver_chk = self._verify_two_tier(
                                ctx,
                                "fine confirmation 9-pt",
                                cf_tilts_arr,
                                cf_ser,
                                phase_objs,
                                lam,
                                kv,
                                tau,
                                a_now,
                                b_now,
                                kin,
                                stereo_prior=stereo_prior,
                            )
                            s_chk["tilts"], s_chk["series"] = cf_tilts_arr, cf_ser
                    ver = ver_chk
                    if ver["phase"]:
                        phase_name = ver["phase"]
                    if ver["uvw"] is not None:
                        zone_uvw = ver["uvw"]
                    if ver["R_c"] is not None:
                        R_c = ver["R_c"]
                    self.report["series"].append(
                        {
                            "label": "fine confirmation",
                            "n_frames": int(len(s_chk["tilts"])),
                            "n_tracks": int(s_chk["series"].n_tracks),
                            "tier": ver["tier"],
                            "fit_trusted": bool(ver["fit_trusted"]),
                            "offset_mrad": None if not math.isfinite(ver["offset_mrad"]) else float(ver["offset_mrad"]),
                            "stage_deg": [a_now, b_now],
                        }
                    )
        else:
            degraded.append("stage time ran out before verification ring")

        return self._finalize(
            ctx,
            b,
            inst,
            tr,
            R_c=R_c,
            zone_uvw=zone_uvw,
            phase_name=phase_name,
            moves=moves,
            ver=ver,
            pivot_ok=pivot_ok,
            m_status=m_status,
            degraded=degraded,
        )

    def _outcome(self, inst, b, res, entry_tilt) -> dict:
        """Typed summary of how the stage ended, from the report this run filled (no new measurement)."""
        rep = self.report
        ver = [x for x in rep.get("series") or [] if "fit_trusted" in x]
        try:
            final_tilt = [_deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))]
        except Exception:
            final_tilt = None
        note = (res.note or "").lower()
        codes = [code for code, key in REASON_KEYS if key in note]
        if res.status == "failed" and not codes:
            codes.append("OTHER_FAILURE")
        fb = rep.get("fallback") or {}
        return {
            "moves": len(rep.get("moves") or []),
            "verify_series": len(ver),
            "fit_trusted_ever": any(bool(x.get("fit_trusted")) for x in ver),
            "fit_trusted_last": bool(ver[-1].get("fit_trusted")) if ver else False,
            "verified": bool(b.notes.get("s6_verify_trusted", False)),
            "tier": b.notes.get("s6_verify_tier"),
            "verify_offset_mrad": b.notes.get("s6_verify_offset_mrad"),
            "already_on_zone": rep.get("already_on_zone"),
            "fallback_triggered": bool(fb.get("triggered", False)),
            "fallback_hit": fb.get("hit"),
            "second_look": rep.get("second_look"),
            "flucam_frames": int(self.n_flucam),
            "entry_tilt_deg": entry_tilt,
            "tilt_log": ([["entry", float(entry_tilt[0]), float(entry_tilt[1])]] if entry_tilt else [])
            + list(rep.get("tilt_log") or []),
            "final_tilt_deg": final_tilt,
            "reason_codes": codes,
        }

    def _finalize(self, ctx, b, inst, tr, *, R_c, zone_uvw, phase_name, moves, ver, pivot_ok, m_status, degraded):
        P = self.P
        a_fin, b_fin = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
        verified = bool(ver is not None and ver["on_zone"])
        last_u = float(ver["offset_mrad"]) if (ver is not None and math.isfinite(ver["offset_mrad"])) else float("nan")
        res_ab = (
            [float(ver["residual_ab_mrad"][0]), float(ver["residual_ab_mrad"][1])]
            if (ver is not None and np.isfinite(ver["residual_ab_mrad"]).all())
            else None
        )
        tier = ver["tier"] if ver is not None else "none"
        n_spots = int(ver["n_spots"]) if ver is not None else 0
        attribution = "unique" if (pivot_ok and self.disc_ok) else "ambiguous"

        if R_c is not None:
            sig_rad = max(float(ver["t1"].sigma_loo_mrad) if (ver and math.isfinite(ver["t1"].sigma_loo_mrad)) else 0.5, 0.1) * 1e-3
            b.set("crystal_R", np.asarray(R_c, float).ravel(), np.eye(9) * (sig_rad ** 2), cause="bayes_rock")
        b.set("zone_target_deg", [a_fin, b_fin], np.eye(2) * 1e-4, cause="bayes_rock final tilt")
        b.notes.update(
            {
                "zone_uvw": list(zone_uvw) if zone_uvw is not None else None,
                "phase": phase_name,
                "orientation_method": "bayes_rock",
                "scattering_model": str(P.get("scattering_model", "lobato")),
                "s6_approach_sign": [int(x) for x in P["approach_sign"]],
                "s6_verify_offset_mrad": None if not math.isfinite(last_u) else float(last_u),
                "s6_verify_residual_ab_mrad": res_ab,
                "s6_verify_trusted": bool(verified),
                "s6_verify_tier": tier,
                "s6_verify_n_spots": n_spots,
                "s6_target_attribution": attribution,
            }
        )
        if m_status not in ("known", "calibrated", "measured_on_spot"):
            degraded.append("beam_tilt -> beam_direction response is %s" % m_status)
        if ver is not None and not verified:
            why_v = "; ".join(ver["reasons"]) if ver["reasons"] else ("offset %.2f mrad > %.2f" % (last_u, float(P["verify_mrad"])))
            degraded.append("verification not trusted (%s)" % why_v)
        tr.estimate(
            "s6_verify",
            {
                "offset_mrad": None if not math.isfinite(last_u) else float(last_u),
                "residual_ab_mrad": res_ab,
                "ok": verified,
                "trusted": verified,
                "tier": tier,
                "n_spots": n_spots,
                "moves": moves,
                "method": "bayes_rock",
                "attribution": attribution,
            },
            None,
        )
        status = "ok" if (verified and not degraded) else ("degraded" if (moves > 0 or verified) else "failed")
        return StageResult(
            status,
            b,
            criteria={
                "verify_offset_mrad": (last_u, float(P["verify_mrad"]), verified),
                "pivot_residual_nm": (self.report["pivot"]["residual_nm"], float(P["pivot_tol_nm"]), pivot_ok),
            },
            note="bayes_rock: phase %s zone %s, %d move(s), tier=%s, verify=%.2f mrad, %d FluCam frames, pivot=%.1f nm%s"
            % (
                phase_name,
                zone_uvw,
                moves,
                tier,
                last_u,
                self.n_flucam,
                self.report["pivot"]["residual_nm"],
                ("; NOT ok: " + "; ".join(degraded)) if degraded else "",
            ),
        )


STAGE_CLASS = BayesRockStage
