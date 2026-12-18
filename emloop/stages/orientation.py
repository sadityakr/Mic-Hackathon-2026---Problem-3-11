"""S6 orientation (workstream C): coarse joint fit over a few stage tilts -> nearest reachable zone (zone planner) ->
one-direction approach -> near-zone forward-fit iterations -> verify. Ends by restoring the imaging state S5 saved.

Eyes: ``spots`` (spot list relative to the LATTICE origin fitted from the pattern, with origin alternatives; the
transmitted beam is never used as the origin). Solvers: ``orientation`` (forward model ``edmore_twobeam``: the twin's
own diffraction code, LABELLED gray zone) and ``zone_planner`` (holder kinematics ``source_read``).

Hidden beam tilt tau (incident beam vs optic axis, enters the excitation errors; the score uses the optic axis):
- default source: the belief ``beam_tilt_residual_mrad`` written by S4 after nulling (mean, cov);
- else "tau unknown": tau = 0, and the result is off by |tau| (2-4.5 mrad on this twin) -- reported, not hidden;
- ``twin_artifacts.lattice_offset_reads_beam_tilt`` (param ``lattice_offset_reads_tau``, default False): on the EDMORE
  twin the Bragg lattice is displaced from the transmitted beam by exactly tau (measured), so the offset can be read
  as tau (status ``source_read``). Off by default; it is always LOGGED as a consistency check.

Priors (``ctx.priors``, None when off): phases and the orientation prior (facet001 for MgO cubes). Without priors
the coarse fit runs over the phase library and keeps the lowest cost.
"""
from __future__ import annotations

import math
import time

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageContext, StageResult
from emloop.core.types import AcquisitionRequest, Action
from emloop.eyes import spots as spot_eye
from emloop.solvers import orientation as osolve
from emloop.solvers import rocking as rk
from emloop.solvers import zone_planner as zp


def osolve_angle_deg(R1, R2) -> float:
    D = np.asarray(R1) @ np.asarray(R2).T
    return math.degrees(math.acos(float(np.clip((np.trace(D) - 1) / 2, -1, 1))))

from .common import acquire_safe
from .diff_setup import adaptive_ceta, recheck_on_target, restore_imaging, summed_ceta

DEFAULTS = {
    "coarse_offsets_deg": ((0.0, 0.0), (1.5, 0.0), (0.0, 1.5)),
    "phase_library": None,            # from the pipeline config (params.phase_library); no built-in specimen list
    "max_index": 3,
    "pre_deg": 0.3,
    "approach_sign": (1, 1),
    "near_iters": 3,
    "converge_mrad": 0.15,
    "snr_min": 12.0,
    "min_spots": 3,
    "verify_mrad": 0.5,
    "verify_min_spots": 6,
    "near_sum_target_e": 200.0,      # near-zone / verify patterns: sum frames at the 10 s cap up to this brightest e
    "near_max_sum": 4,
    "s4_sigma_ok_mrad": 0.5,         # S4 residual sigma above this = S4 degraded behind S6           # a 4-spot verify fit read 0.03 mrad where the truth was 3.9 mrad (202)              # VERIFY: forward-fit zone offset at the final tilt
    "max_index_rms_deg": 1.0,        # tilt-scan indexing residual accepted for an ok
    "lattice_offset_reads_tau": False,
    "max_coarse_s": 120.0,
    "restore": True,
    "scan_span_deg": 5.0, "scan_step_deg": 1.0,      # 21 patterns (frame budget 120/run); 1 deg solved offline     # relrod of a ~20 nm particle: |s| < 1/t ~ 0.05/nm ~ 0.6 deg at g 5/nm
    "track_tol_mrad": 0.8, "track_min_frames": 2, "index_top": 8, "min_indexed": 3,
    "T0_nm": 20.0, "max_refine_jump_deg": 1.5,
    "detect_snr": 8.0, "target_peak_e_frame": 1000.0,
}
SHAPE = {"cube": "flat", "prism": "flat", "sphere": "sphere", "needle": "flat"}
PRIOR = {"facet001": "facet001", "flat111": "flat111", "c_in_plane": "needle_c_inplane"}


def _deg(rad):
    return math.degrees(float(rad))


class OrientationStage:
    name = "S6_orientation"
    requires: frozenset = frozenset()
    provides = frozenset({"crystal_R", "zone_target"})

    def __init__(self):
        self.n_patterns = 0

    # ------------------------------------------------------------------------------------------------ helpers
    def _detect(self, ctx, purpose):
        """One pattern (adaptive exposure, S5 rule); reflections relative to the stop centre."""
        f, exp, top_e = adaptive_ceta(ctx, purpose)
        self.n_patterns += 1
        img = np.asarray(f.pixels, float)
        ny, nx = img.shape
        det = spot_eye.detect(img, f.sampling.pixel, ((nx - 1) / 2, (ny - 1) / 2), snr_min=float(self.P["detect_snr"]))
        det["I"] = det["I"] / exp                                   # per second: comparable across exposures
        ctx.tracer.estimate("spot_list", {"n_spots": det["n"], "brightest_e_frame": top_e, "exposure_s": exp}, None,
                            frame_id=f.id, eye="spots.detect@0.2")
        return det, f

    def _pattern(self, ctx, purpose):
        b = ctx.belief
        recheck_on_target(ctx, purpose)                             # after the tilt, before the pattern group
        f, _, _, n = summed_ceta(ctx, purpose, float(self.P["near_sum_target_e"]), int(self.P["near_max_sum"]))
        self.n_patterns += n
        ny, nx = np.asarray(f.pixels).shape
        hint = ((nx - 1) / 2, (ny - 1) / 2) if ctx.instrument.read("beam_stop") == "inserted" else None   # S5 put it there
        res = spot_eye.observe_pattern(f.pixels, f.sampling.pixel, snr_min=float(self.P["snr_min"]), beam_hint_px=hint)
        a, bb = _deg(ctx.instrument.read("stage_alpha")), _deg(ctx.instrument.read("stage_beta"))
        ctx.tracer.estimate("spot_list", {"n_spots": len(res.I), "n_pairs": res.n_pairs, "spot_counts": float(res.I.sum())},
                            None, frame_id=f.id, valid=res.valid, eye="spots@0.1")
        ctx.tracer.estimate("lattice_origin_offset", list(res.lattice_offset_mrad), res.lattice_offset_sigma,
                            frame_id=f.id, unit="mrad", note="equals tau on the EDMORE twin (source_read)")
        return res, a, bb, f

    def _move(self, ctx, a_deg, b_deg, why):
        inst = ctx.instrument
        inst.apply(Action("stage_alpha", math.radians(a_deg), reason=why))
        inst.apply(Action("stage_beta", math.radians(b_deg), reason=why))
        return _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))

    def _approach(self, ctx, a_t, b_t, why):
        a, b = _deg(ctx.instrument.read("stage_alpha")), _deg(ctx.instrument.read("stage_beta"))
        for (ma, mb) in zp.approach_plan(a, b, a_t, b_t, tuple(self.P["approach_sign"]), float(self.P["pre_deg"])):
            a, b = self._move(ctx, ma, mb, why)
        for _ in range(2):                                   # read back; forward-only correction
            c = zp.correction(a, b, a_t, b_t, tuple(self.P["approach_sign"]), 0.15)
            if c is None:
                break
            if c == "reapproach":
                sa, sb = self.P["approach_sign"]
                self._move(ctx, a_t - sa * self.P["pre_deg"], b_t - sb * self.P["pre_deg"], why + " (re-approach)")
                a, b = self._move(ctx, a_t, b_t, why + " (re-approach)")
            else:
                a, b = self._move(ctx, c[0], c[1], why + " (forward correction)")
        return a, b

    def _tau(self, ctx, offsets):
        b = ctx.belief
        lat = np.median(np.array(offsets), axis=0) if len(offsets) else np.array([np.nan, np.nan])
        if self.P["lattice_offset_reads_tau"]:
            if np.all(np.isfinite(lat)):
                return tuple(lat), "lattice_offset(source_read)", True
            r = b.get("beam_tilt_residual_mrad")                 # scan: S4/0; near-zone: per-pattern lattice offset
            base = (0.0, 0.0) if r is None else (float(r[0]), float(r[1]))
            return base, "lattice_offset(source_read, per near-zone pattern)", True
        r = b.get("beam_tilt_residual_mrad")
        if r is not None:
            return (float(r[0]), float(r[1])), "S4 residual", False
        return (0.0, 0.0), "unknown(assumed 0)", False

    # ------------------------------------------------------------------------------------------------ run
    def run(self, ctx: StageContext) -> StageResult:
        self.P = dict(DEFAULTS, **(ctx.params or {}))
        if "lattice_offset_reads_tau" not in (ctx.params or {}):           # instrument config twin_artifacts section
            try:
                self.P["lattice_offset_reads_tau"] = bool(ctx.twin_artifact("lattice_offset_reads_beam_tilt", False))
            except Exception:
                pass
        self.n_patterns = 0
        t0 = time.time()
        b = ctx.belief
        try:
            if not b.notes.get("diff_ready"):
                return StageResult("failed", b, note="S5 did not leave a verified diffraction state")
            return self._run(ctx, t0)
        except CameraRefused as ex:
            ctx.tracer.note("S6: refused (%s)" % ex.verdict.rule)
            return StageResult("failed", b, note="refused: %s" % ex.verdict.reason)
        except Exception as ex:
            import traceback
            ctx.tracer.note("S6 error: %r" % ex, tb=traceback.format_exc()[-1500:])
            return StageResult("failed", b, note="error: %r" % ex)
        finally:
            if self.P.get("restore", True):
                try:
                    restore_imaging(ctx, "S6 end: restore imaging")
                except Exception as ex:
                    ctx.tracer.note("S6 restore failed: %r" % ex)

    def _near_step(self, ctx, R, z, ph, phase, shape, kin, tau, tau_from_lat, fit, purpose):
        """One near-zone pattern at the current tilt -> refined orientation and the remaining offset to zone z."""
        P, tr = self.P, ctx.tracer
        res, a, bb, _ = self._pattern(ctx, purpose)
        if len(res.I) < P["min_spots"] or res.origin_px is None:
            tr.note("%s unusable (%d spots)" % (purpose, len(res.I)))
            return None
        lo = res.lattice_offset_mrad
        alts = [(x[0] - lo[0], x[1] - lo[1]) for x in res.origin_alternatives_mrad]
        tau_it = tuple(lo) if tau_from_lat else tau
        po = osolve.PatternObs(res.pos, res.I * 1e5 / max(res.I.sum(), 1e-9), a, bb, tau_it, tuple(alts))
        est = osolve.refine_near_zone(ph, [po], R, T0=float(fit["T"]) if fit["T"] else 12.0,
                                      shape=shape, tau_follows_origin=tau_from_lat)
        jump = osolve_angle_deg(est.R_c, R)
        if jump > float(P["max_refine_jump_deg"]):
            tr.note("%s: refine jumped %.2f deg; kept the scan orientation" % (purpose, jump))
            return None
        zs = [q for q in zp.reachable_zones(est.R_c, phase.A, kin, a, bb, max_index=int(P["max_index"]))
              if q["uvw"] == z["uvw"]]
        if not zs:
            return None
        zn = zs[0]
        step = math.hypot(math.radians(zn["alpha"] - a), math.radians(zn["beta"] - bb)) * 1e3
        return {"R": est.R_c, "a": a, "b": bb, "zn": zn, "step": step, "sigma": est.sigma_mrad, "T": est.T_nm,
                "cost": est.cost, "origin_shift": list(est.origin_shift_mrad), "n_spots": len(res.I)}

    def _run(self, ctx, t0):
        P, b, tr, inst = self.P, ctx.belief, ctx.tracer, ctx.instrument
        pri = ctx.priors or None
        lib = list(P["phase_library"] or ())
        if not lib:
            return StageResult("failed", b, cost=Cost(wall_s=time.time() - t0),
                               note="no phase_library configured (pipeline S6 params); nothing to index against")
        if pri:
            phases = [p for p in pri.get("phases", []) if p in lib]
            dropped = [p for p in pri.get("phases", []) if p not in lib]
            if dropped:
                tr.note("S6: prior phases %s have no lattice table in the configured phase_library %s; %s" % (
                    dropped, lib, "indexing with the prior phases %s only" % phases if phases else
                    "indexing against the whole library instead (a wrong lattice is possible)"))
            phases = phases or lib
            shape = SHAPE.get(pri.get("shape"), "sphere")
            prior = PRIOR.get(pri.get("orientation"))
        else:
            phases, shape, prior = lib, "sphere", None
        if b.notes.get("diff_target_attribution") == "not_found":       # no Bragg signal: keep the frames for S7
            return StageResult("failed", b, cost=Cost(wall_s=time.time() - t0),
                               note="S5 found no Bragg signal on the target; tilt scan skipped (frames kept for S7)")
        # S4 quality: the belief sigma is max(floor, residual); a degraded S4 leaves a large tau uncertainty
        s4_sig = float(np.max(b.sigma("beam_tilt_residual_mrad"))) if b.has("beam_tilt_residual_mrad") else float("nan")
        s4_ok = bool(np.isfinite(s4_sig) and s4_sig <= float(P["s4_sigma_ok_mrad"]))
        tr.estimate("s6_s4_tau_sigma_mrad", s4_sig, None, ok=s4_ok,
                    note="S4 beam-tilt residual sigma behind S6; not ok -> origin fitted freely, status at best degraded")
        kin = zp.Kinematics()
        a0, b0 = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
        # ---- coarse: tilt scan (rotation / rocking-curve method, geometry only; solvers/rocking.py)
        tau, tau_src, tau_from_lat = self._tau(ctx, [])
        tr.estimate("beam_tilt_used_mrad", list(tau), None, source=tau_src)
        lam = float(getattr(inst.config, "wavelength_nm", 0.0019687) or 0.0019687)
        tilts = rk.informative_tilts(a0, b0, float(P["scan_span_deg"]), float(P["scan_step_deg"]),
                                     lim=(kin.alpha_lim, kin.beta_lim))
        # drift re-check (beam_on_target only; no-op otherwise) BEFORE the scan, never inside it: the scan is one
        # pattern group (about 20 s), and a round trip through imaging in the middle degraded its indexing live
        # (first near-zone offsets 9-10 mrad against 1-4 without)
        recheck_on_target(ctx, "S6 before the tilt scan")
        obs, ts = [], time.time()
        for (ta, tb) in tilts:
            a, bb = self._move(ctx, ta, tb, "S6 tilt scan")
            det, f = self._detect(ctx, "S6 tilt-scan pattern")
            obs.append((a, bb, det["pos_mrad"], det["I"]))
        dm, of = osolve._za()
        best, origin, tracks = rk.solve_scan(obs, [dm.load_phase(ph) for ph in phases], lam, tau_mrad=tau,
                                             tol_mrad=float(P["track_tol_mrad"]), min_frames=int(P["track_min_frames"]),
                                             top=int(P["index_top"]),
                                             origin_prior=(0.0, 0.0) if (b.get("beam_tilt_residual_mrad") is not None and s4_ok) else None)
        tr.estimate("tilt_scan", {"n_patterns": len(obs), "n_tracks": len(tracks), "seconds": time.time() - ts,
                                  "detections": int(sum(len(o[3]) for o in obs))}, None,
                    tracks=[{"pos_mrad": t.pos_mrad.round(2).tolist(), "n": t.n, "g_nm": float(np.linalg.norm(t.v))}
                            for t in tracks[:12]])
        tr.estimate("lattice_origin_offset", [float(x) for x in origin], None, unit="mrad",
                    note="fitted from the scan (Friedel midpoints + indexing); equals tau on the EDMORE twin")
        r4 = b.get("beam_tilt_residual_mrad")
        tr.estimate("check.lattice_offset_vs_tau", [float(x) for x in origin], None,
                    s4_residual=(None if r4 is None else list(map(float, r4))), tau_used=list(tau))
        if best is not None:
            tr.estimate("rocking_index", {"phase": best.phase, "n_matched": best.n_matched, "n_tracks": best.n_tracks,
                                          "rms_deg": best.rms_deg, "score": best.score,
                                          "inlier_fraction": best.n_matched / max(1, min(len(tracks), 25))},
                        None, model="geometry only (consensus over reflection pairs; other crystals = outliers)",
                        hkl=[h for h in best.hkl[:12]])
        if best is None or best.n_matched < int(P["min_indexed"]):
            self._move(ctx, a0, b0, "S6: not indexed, back to the start tilt")
            return StageResult("failed", b, cost=Cost(wall_s=time.time() - t0),
                               note="tilt scan: orientation not indexed (%d tracks, best %s matched)"
                                    % (len(tracks), None if best is None else best.n_matched))
        ph, R = best.phase, np.asarray(best.R_c)
        phase = dm.load_phase(ph)
        fit = {"T": float(P["T0_nm"]), "sigma_mrad": best.rms_deg * 17.45}
        a, bb = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
        zones = zp.reachable_zones(R, phase.A, kin, a, bb, max_index=int(P["max_index"]))
        # Target = the NEAREST reachable low-index zone (the scorer accepts any |u|,|v|,|w| <= 3): smallest tilt, least
        # walk, least time. The orientation prior only informs indexing; it never overrides the target. Its would-be
        # choice is logged for the A/B record.
        if prior == "facet001":
            z001 = [q for q in zones if sorted(abs(int(x)) for x in q["uvw"]) == [0, 0, 1]]
            if z001:
                tr.note("S6 target: nearest zone %s at %.1f mrad; facet prior would pick %s at %.1f mrad (not used)"
                        % (zones[0]["uvw"], zones[0]["dist_mrad"], z001[0]["uvw"], z001[0]["dist_mrad"]))
        if not zones:
            return StageResult("failed", b, note="no reachable zone")
        z = zones[0]
        tr.estimate("zone_target", {"uvw": z["uvw"], "alpha_deg": z["alpha"], "beta_deg": z["beta"],
                                    "dist_mrad": z["dist_mrad"], "phase": ph}, None, stage="coarse(tilt scan)")
        # ---- move near the zone (one direction), then near-zone iterations
        a, bb = self._approach(ctx, z["alpha"], z["beta"], "S6 approach zone %s" % z["uvw"])
        hist, moved, last = [], True, None
        for it in range(int(P["near_iters"])):
            r = self._near_step(ctx, R, z, ph, phase, shape, kin, tau, tau_from_lat, fit, "S6 near-zone pattern %d" % it)
            if r is None:
                break
            R, a, bb, zn, step = r["R"], r["a"], r["b"], r["zn"], r["step"]
            hist.append(step)
            tr.estimate("near_zone_offset_mrad", step, r["sigma"], iteration=it, T_nm=r["T"], cost=r["cost"],
                        origin_shift=r["origin_shift"])
            moved, last = False, r
            if step < P["converge_mrad"]:
                break
            a, bb = self._approach(ctx, zn["alpha"], zn["beta"], "S6 near-zone correction %d" % it)
            moved = True
        # ---- VERIFY at the final tilt: one more pattern, the forward fit must put the zone within verify_mrad of the
        # beam and the refined orientation must agree with the one that chose the target (no walk-away).
        ver = last
        if moved and hist:
            ver = self._near_step(ctx, R, z, ph, phase, shape, kin, tau, tau_from_lat, fit, "S6 VERIFY pattern")
        v_off = float(ver["step"]) if ver else float("nan")
        v_n = int(ver["n_spots"]) if ver else 0
        v_ok = bool(ver is not None and v_off < float(P["verify_mrad"]) and v_n >= int(P["verify_min_spots"]))
        idx_ok = bool(best.n_matched >= int(P["min_indexed"]) and best.rms_deg <= float(P["max_index_rms_deg"]))
        tr.estimate("s6_verify", {"offset_mrad": v_off, "n_spots": v_n, "ok": v_ok,
                                  "index_inlier_fraction": best.n_matched / max(1, min(len(tracks), 25)),
                                  "index_rms_deg": best.rms_deg, "index_n_matched": best.n_matched}, None,
                    note="forward-fit zone offset from a pattern taken at the final tilt")
        b.set("crystal_R", R.ravel(), np.eye(9) * (fit.get("sigma_mrad") or 5.0) ** 2 * 1e-6, cause="S6 fit")
        b.notes.update({"zone_uvw": z["uvw"], "phase": ph, "s6_patterns": self.n_patterns, "tau_source": tau_src})
        b.notes["s6_approach_sign"] = [int(x) for x in P["approach_sign"]]     # later tilts continue forward (backlash)
        b.set("zone_target_deg", [a, bb], np.eye(2) * 1e-4, cause="S6 final tilt")
        inl = best.n_matched / max(1, min(len(tracks), 25))
        b.notes.update({"s6_index_inlier_fraction": inl, "s6_index_rms_deg": best.rms_deg,
                        "s6_verify_offset_mrad": v_off, "s6_target_attribution": b.notes.get("diff_target_attribution")})
        # measured evidence for later stages (S6b gates on it, not on the status word): spots in the verify pattern
        # and the fitted residual as a vector, current tilt minus zone tilt (beam mrad along alpha and beta)
        b.notes["s6_verify_n_spots"] = v_n
        b.notes["s6_verify_residual_ab_mrad"] = None if not ver else [
            float(math.radians(ver["a"] - ver["zn"]["alpha"]) * 1e3 * math.cos(math.radians(ver["b"]))),
            float(math.radians(ver["b"] - ver["zn"]["beta"]) * 1e3)]
        attr = b.notes.get("diff_target_attribution", "unknown")
        attr_ok = attr == "unique"
        status = "ok" if (v_ok and idx_ok and attr_ok and s4_ok) else ("degraded" if (v_ok and idx_ok) else "failed")
        why = [] if status == "ok" else ["verify offset %.2f mrad (%d spots)" % (v_off, v_n)] * (not v_ok) + \
            ["index rms %.2f deg" % best.rms_deg] * (not idx_ok) + ["crystal attribution: %s" % attr] * (not attr_ok) + \
            ["S4 tau sigma %.2f mrad" % s4_sig] * (not s4_ok)
        return StageResult(status, b, cost=Cost(wall_s=time.time() - t0),
                           criteria={"verify_offset_mrad": (v_off, float(P["verify_mrad"]), v_ok),
                                     "index_rms_deg": (best.rms_deg, float(P["max_index_rms_deg"]), idx_ok),
                                     "index_inlier_fraction": (inl, 0.0, True),
                                     "crystal_attribution_unique": (float(attr_ok), 1.0, attr_ok)},
                           note="phase %s zone %s, %d patterns, steps %s, verify %.2f mrad, tau %s%s" %
                                (ph, z["uvw"], self.n_patterns, [round(h, 2) for h in hist], v_off, tau_src,
                                 ("; NOT ok: " + "; ".join(why)) if why else ""))


STAGE_CLASS = OrientationStage
