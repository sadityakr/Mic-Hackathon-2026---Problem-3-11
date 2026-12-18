"""S1 height (coarse): beam-tilt triple -> image-shift eye -> height solver -> stage z.

Evidence (reports/ws_image_live_experiments.md, E4): at 21.5 kx, 512 px, t = 5 mrad the triple gives |D| within
0.1-0.5 % of the 15-45 um start error (PSR 44-131) and one z move leaves |zE| 0.02-0.15 um. 8.3 kx fails (the
illumination edge is in the field). A near-focus refine can land on a featureless hole, so there is none by default:
S4 and S7 re-measure the defocus at higher magnification.

Policy: nominal defocus 0, magnification ``mag``; triple (b0, b0 + t x, b0 + t y); the eye must be valid on both
pairs, else relocate the stage by ``relocate_um`` and retry (featureless field). Signed D from the measured A
(magnitude sqrt|det A|, sign from the configured M); zE = D (stage_z -> defocus response, 1:1); z -= zE.
The deflector map A/D measured here is stored in the belief notes for later stages (measured on the spot).
"""
from __future__ import annotations

import time

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageResult
from emloop.core.types import Action

from . import imaging as im

DEFAULTS = dict(mag=21500.0, size_px=512, tilt_mrad=5.0, relocate_um=3.0, max_relocate=2, sigma_floor_um=0.15,
                sigma_rel=0.005, max_valid_um=80.0)


class HeightStage:
    name = "S1_height"
    requires = frozenset()
    provides = frozenset({"z_error_um", "defocus_offset_nm"})

    def run(self, ctx) -> StageResult:
        p = dict(DEFAULTS, **(ctx.params or {}))
        cost, t0, b, inst, tr = Cost(), time.time(), ctx.belief, ctx.instrument, ctx.tracer
        M_exp, resp = im.M_expected(inst.config)
        try:
            im.set_defocus_nm(ctx, 0.0, "S1: nominal focus")
            im.set_mag(ctx, p["mag"], "S1 coarse height")
            for k in range(int(p["max_relocate"]) + 1):
                A, sA, feats, _ = im.tilt_response(ctx, cost, p["tilt_mrad"], "S1 height triple", size_px=p["size_px"])
                if all(f.valid for f in feats):
                    break
                tr.note("S1: image-shift eye invalid (featureless field?), relocating",
                        psr=[f.quality.get("psr") for f in feats])
                im.move_stage_nm(ctx, (p["relocate_um"] * 1e3, 0.0), "S1: find texture")
            else:
                cost.wall_s = time.time() - t0
                return StageResult("failed", b, cost, note="no valid beam-tilt pair after %d relocations" % p["max_relocate"])
            D, rot = im.signed_D(A, M_exp)
            zE = D                                        # stage_z -> defocus response: 1 um of z error = 1 um defocus
            sz = max(abs(D) * p["sigma_rel"], p["sigma_floor_um"])
            tr.estimate("z_error_um", zE, sz, D_um=D, rotation_vs_config_deg=rot, M_status=resp.status,
                        psr=[f.quality.get("psr") for f in feats])
            if abs(zE) > p["max_valid_um"]:
                cost.wall_s = time.time() - t0
                return StageResult("failed", b, cost, note="implausible height %.1f um" % zE)
            z = float(inst.read("stage_z"))
            inst.apply(Action("stage_z", z - zE * 1e-6, reason="S1: z -= zE (%.3f um)" % zE))
            b.set("z_error_um", [0.0], [sz ** 2], cause="S1")
            b.set("defocus_offset_nm", [0.0], [(sz * 1e3) ** 2], cause="S1 (true - nominal defocus)")
            if abs(D) > 1.0:
                b.notes["M_measured"] = (np.asarray(A) / D).tolist()
                b.notes["M_measured_mag"] = p["mag"]
            r = abs(rot or 0.0)
            crit = {"valid_pairs": (1, 1, True), "rotation_vs_config_deg": (r, 5.0, r < 5.0)}
            status = "ok" if r < 5.0 else "degraded"
        except CameraRefused as ex:
            tr.note("S1 camera refused", reason=str(ex))
            cost.wall_s = time.time() - t0
            return StageResult("failed", b, cost, note="camera refused: %s" % ex.verdict.rule)
        cost.wall_s = time.time() - t0
        return StageResult(status, b, cost, criteria=crit, note="zE %.3f um" % zE)


STAGE_CLASS = HeightStage
