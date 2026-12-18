"""S7b objective stigmation (opt-in; the showcase pipeline, ADR 0015): null the objective's twofold astigmatism
before the final HRTEM image.

Sequence: at 320 kx (below the atomic regime), defocus by ``probe_defocus_nm`` from the current setting (dense Thon rings on
the amorphous support), measure the astigmatism (eye ``thon``), measure the stigmator response with one probe step
per axis, step the stigmator to null it (solver ``stigmation``), keep the best setting, restore the defocus. Every
frame goes through the camera guard. The particle is not moved; S8 sets its own Scherzer defocus afterwards.

Cost on the EDMORE twin: 5-9 measurements of 3 frames at 320 kx, ~1-3 min. Not in the scored pipeline: the official score does not see astigmatism."""
from __future__ import annotations

import time

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageContext, StageResult
from emloop.core.types import AcquisitionRequest, Action
from emloop.eyes import thon
from emloop.solvers import stigmation

from .common import acquire_safe

DEFAULTS = {
    # below the atomic regime (the guard reserves >= 660 kx for the one final frame; there a frame costs ~60 s on the
    # twin, here ~5 s). Twin 2026-12-16, MgO s201, 255 nm true: 320 kx / -1600 nm / 3 x 10 s fitted 261 nm (tiled
    # spectrum); at -900 nm the rings were too weak at 320 kx.
    "mag": 320000.0,
    "probe_defocus_nm": -1800.0,  # relative to the current setting (live: -1600 from +150 nm fitted at quality 0.26)
    "exposure_s": 10.0,           # camera limit 10 s per frame
    "frames": 3,
    "size_px": 512,
    "detector": "ceta",
    # vendor units per axis for the response; adapted: halved when a probe loses the rings (live twin 2026-12-16:
    # 1 unit gave hyperbolic rings, i.e. > 1.6 um of astigmatism), doubled when the response is below min_response_nm
    "probe_step": 0.05,
    "probe_tries": 4,
    "min_response_nm": 40.0,
    "max_step": 0.5,              # cap of one correction (vendor units)
    "max_iters": 2,
    "tol_nm": 20.0,               # residual below which the stage is ok
    "min_quality": 0.20,          # 320 kx live rings fitted at 0.26 (268 nm vs 255 true); pure noise <= 0.12
}


class ObjStigStage:
    name = "S7b_obj_stig"
    requires: frozenset = frozenset()
    provides: frozenset = frozenset()

    def run(self, ctx: StageContext) -> StageResult:
        P = dict(DEFAULTS, **(ctx.params or {}))
        t0, b, tr, inst = time.time(), ctx.belief, ctx.tracer, ctx.instrument
        cost = Cost()
        if inst.read("projector_mode") != "imaging":
            inst.apply(Action("projector_mode", "imaging", reason="S7b: imaging"))
        if abs(inst.read("magnification") - float(P["mag"])) > 1.0:
            inst.apply(Action("magnification", float(P["mag"]), reason="S7b: Thon-ring magnification"))
        lam = float(inst.config.wavelength_nm)
        cs = inst.config.optics.get("cs_mm", {})
        cs_nm = b.notes.get("cs_nm") or float(cs.get("value", 1.2) if isinstance(cs, dict) else cs) * 1e6
        f0 = float(inst.read("defocus"))
        s0 = np.asarray(inst.read("objective_stigmator"), float)

        def measure(label):
            ims, px = [], None
            for _ in range(int(P["frames"])):
                f = acquire_safe(ctx, AcquisitionRequest(P["detector"], int(P["size_px"]), float(P["exposure_s"]),
                                                         purpose="S7b Thon " + label))
                cost.frames[P["detector"]] += 1
                ims.append(np.asarray(f.pixels, float))
                px = float(f.sampling.pixel)
            r = thon.measure(ims, px, lam, cs_nm, min_quality=float(P["min_quality"]))
            tr.estimate("objective_astigmatism_nm", None if r is None else list(r["astig_nm"]), None, label=label,
                        stigmator=[float(v) for v in inst.read("objective_stigmator")],
                        fit=None if r is None else {k: r[k] for k in ("defocus_nm", "astig_amp_nm", "quality")})
            return r

        def set_stig(v, why):
            inst.apply(Action("objective_stigmator", (float(v[0]), float(v[1])), reason="S7b: " + why))

        best = None
        status, note = "degraded", ""
        try:
            inst.apply(Action("defocus", f0 + float(P["probe_defocus_nm"]) * 1e-9, reason="S7b: Thon-ring defocus"))
            r0 = measure("start")
            if r0 is None:
                return StageResult("degraded", b, cost=self._cost(cost, t0), note="no Thon rings fitted; stigmator unchanged")
            best = (r0["astig_amp_nm"], s0.copy())
            if r0["astig_amp_nm"] < float(P["tol_nm"]):
                status, note = "ok", "astigmatism %.0f nm already below %.0f nm" % (r0["astig_amp_nm"], P["tol_nm"])
            else:
                st, probes = float(P["probe_step"]), [None, None]
                for _ in range(int(P["probe_tries"])):
                    probes = []
                    for e in (np.array([st, 0.0]), np.array([0.0, st])):
                        set_stig(s0 + e, "response probe")
                        probes.append(measure("probe %s" % e.tolist()))
                    set_stig(s0, "back after probes")
                    if any(p is None for p in probes):
                        st *= 0.5                                  # rings lost: the step was too large
                        continue
                    moved = min(float(np.hypot(*np.subtract(p["astig_nm"], r0["astig_nm"]))) for p in probes)
                    if moved < float(P["min_response_nm"]):
                        st *= 2.0                                  # too small to measure against the fit noise
                        continue
                    break
                tr.note("S7b probe step", step=st)
                if any(p is None for p in probes):
                    note = "stigmator response not measured (no rings at a probe step); stigmator unchanged"
                else:
                    M = stigmation.response(r0["astig_nm"], probes[0]["astig_nm"], probes[1]["astig_nm"], st)
                    tr.estimate("objective_stigmator_response_nm_per_unit", M.tolist(), None)
                    if not stigmation.usable(M):
                        note = "stigmator response unusable (det %.0f, cond %.1f)" % (np.linalg.det(M), np.linalg.cond(M))
                    else:
                        cur, rc = s0.copy(), r0
                        for it in range(int(P["max_iters"])):
                            cur = cur + stigmation.null_step(M, rc["astig_nm"], float(P["max_step"]))
                            set_stig(cur, "null astigmatism (iteration %d)" % it)
                            rc = measure("iteration %d" % it)
                            if rc is None:
                                break
                            if rc["astig_amp_nm"] < best[0]:
                                best = (rc["astig_amp_nm"], cur.copy())
                            if rc["astig_amp_nm"] < float(P["tol_nm"]):
                                break
                        status = "ok" if best[0] < float(P["tol_nm"]) else "degraded"
                        note = "astigmatism %.0f -> %.0f nm" % (r0["astig_amp_nm"], best[0])
        except CameraRefused as ex:
            note = "camera refused: %s" % ex.verdict.reason
        finally:
            if best is not None:
                set_stig(best[1], "best setting")
            inst.apply(Action("defocus", f0, reason="S7b: defocus restored"))
        b.notes["objective_astigmatism_residual_nm"] = None if best is None else float(best[0])
        return StageResult(status, b, cost=self._cost(cost, t0), note=note,
                           criteria={"residual_nm": (None if best is None else float(best[0]), float(P["tol_nm"]),
                                                     best is not None and best[0] < float(P["tol_nm"]))})

    @staticmethod
    def _cost(cost, t0):
        cost.wall_s = time.time() - t0
        return cost


STAGE_CLASS = ObjStigStage
