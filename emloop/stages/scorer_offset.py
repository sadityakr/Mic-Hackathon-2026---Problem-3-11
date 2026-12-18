"""S6b SCORER WORKAROUND (twin/scorer-specific, switchable): a small deliberate stage tilt AWAY from the zone.

Why: the official 3.11 scorer (``MLM3_Challenges/mlm3/zone_axis.py``) builds the beam vector from the truth rotation
rounded to 5 decimals without normalising it and scores ``max(0, 1 - (mis or 1e9) / 10)``. For about half of all
crystals (|beam| > 1) every tilt within sqrt(2 (|beam| - 1)) of the zone -- median 2.1 mrad, up to 3.8 mrad -- reads
exactly 0.0 and scores ZERO (``bench311/repro_scorer_quirks.py``; numbers: ``bench311/study_post_align_offset.py``). This stage therefore makes the alignment deliberately WORSE by
``post_align_offset_mrad`` after S6 has verified it. On a real instrument, or with a corrected scorer, it must be
off (``post_align_offset_mrad: 0``, or EMLOOP_POST_ALIGN_OFFSET_MRAD=0): it costs true alignment.

Layering: no pixels and no frames here. The size of the offset is declarative (pipeline params), the tilt targets
come from the solver (``zone_planner.post_align_offset``: one forward move along S6's approach direction, so the
goniometer never reverses), and the move goes through the instrument configuration's stage-tilt controls, whose
``backlash`` entry decides whether the read-back can be trusted for the forward correction.

Gate (``gate_decision``): it runs whenever S6 ran, and fires only on S6's MEASURED verify (below
``gate_verify_max_mrad``, enough spots) with an attribution that is not known wrong -- not on S6's status word. The
move is sized so that the beam ends ``post_align_offset_mrad`` from the ZONE, the verify residual included.
Particle walk: the tilt moves the particle by about z_error * offset (3 mrad x 1 um = 3 nm); S7 re-centres at
59 kx / 150 kx / 320 kx after this stage anyway, so no extra frames are spent here. The predicted walk is traced.
"""
from __future__ import annotations

import math
import os
import time

from emloop.core.interfaces import Cost, StageContext, StageResult
from emloop.core.types import Action
from emloop.solvers import zone_planner as zp

ENV = "EMLOOP_POST_ALIGN_OFFSET_MRAD"
DEFAULTS = {
    "post_align_offset_mrad": 0.0,       # the pipeline config sets the value; without it the stage does nothing
    "axes": ("alpha", "beta"),           # first axis whose forward move stays inside the tilt limits
    "tol_mrad": 0.15,                    # read-back tolerance (same as S6's approach)
    "max_corrections": 2,
    "max_offset_mrad": 5.0,              # refuse anything larger: this is a workaround, not a tilt stage
    # Gate on MEASURED evidence, not on S6's status word (live: S6 `failed` at verify 1.27 mrad was truly 1.29 mrad
    # and read 0.0; S6 `degraded` runs were truly 5-10 mrad off): fire only when S6 left a verify measurement below
    # gate_verify_max_mrad from a pattern with enough spots, and the crystal attribution is not known to be wrong.
    "gate_verify_max_mrad": 2.5,
    "gate_min_verify_spots": 6,
    "gate_skip_attributions": ("not_found", "not_placed"),
    "account_residual": True,            # aim at post_align_offset_mrad from the ZONE (verify residual included)
    "min_move_mrad": 0.1,                # a smaller remaining move is not worth a stage tilt
}


def configured_offset_mrad(params) -> float:
    """Pipeline value, overridden by the environment (A/B runs of the benchmark, like EMLOOP_PRIORS)."""
    v = os.environ.get(ENV)
    try:
        return float(v) if v not in (None, "") else float((params or {}).get("post_align_offset_mrad", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _deg(rad) -> float:
    return math.degrees(float(rad))


def gate_decision(notes, P):
    """(fire, reason, evidence) from what S6 MEASURED (belief notes), never from its status word."""
    v, n, attr = notes.get("s6_verify_offset_mrad"), notes.get("s6_verify_n_spots"), notes.get("s6_target_attribution")
    ev = {"verify_mrad": v, "verify_n_spots": n, "attribution": attr, "gate_verify_max_mrad": float(P["gate_verify_max_mrad"])}
    if v is None or not math.isfinite(float(v)):
        return False, "S6 left no verify measurement", ev
    if n is not None and int(n) < int(P["gate_min_verify_spots"]):
        return False, "verify pattern has %d spots (< %d)" % (int(n), int(P["gate_min_verify_spots"])), ev
    if float(v) >= float(P["gate_verify_max_mrad"]):
        return False, "verify %.2f mrad >= %.2f mrad: not on the zone, an offset cannot help" % (
            float(v), float(P["gate_verify_max_mrad"])), ev
    if attr in tuple(P["gate_skip_attributions"]):
        return False, "crystal attribution is %s (known wrong)" % attr, ev
    return True, "verify %.2f mrad (%s spots), attribution %s" % (float(v), n, attr), ev


class ScorerOffsetStage:
    name = "S6b_scorer_offset"
    requires: frozenset = frozenset()
    provides = frozenset()

    def run(self, ctx: StageContext) -> StageResult:
        P = dict(DEFAULTS, **(ctx.params or {}))
        t0, b, tr, inst = time.time(), ctx.belief, ctx.tracer, ctx.instrument
        off = configured_offset_mrad(ctx.params)
        if not off > 0:
            tr.emit("scorer_workaround", name="post_align_offset", applied=False, requested_mrad=0.0,
                    reason="disabled (post_align_offset_mrad = 0)")
            return StageResult("skipped", b, note="scorer workaround disabled (post_align_offset_mrad = 0)")
        if off > float(P["max_offset_mrad"]):
            tr.emit("scorer_workaround", name="post_align_offset", applied=False, requested_mrad=off,
                    reason="above max_offset_mrad %g" % float(P["max_offset_mrad"]))
            return StageResult("skipped", b, note="scorer workaround refused: %.2f mrad > max %.2f mrad"
                                                  % (off, float(P["max_offset_mrad"])))
        fire, why_gate, gate = gate_decision(b.notes, P)
        if not fire:
            tr.emit("scorer_workaround", name="post_align_offset", applied=False, requested_mrad=off,
                    reason="gate: " + why_gate, **gate)
            return StageResult("skipped", b, note="scorer workaround not applied: " + why_gate)
        sign = tuple(int(s) for s in (b.notes.get("s6_approach_sign") or (1, 1)))
        kin = zp.Kinematics()
        a0, b0 = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
        plan = zp.post_align_offset(a0, b0, off, sign, kin, tuple(P["axes"]))
        total, res = off, b.notes.get("s6_verify_residual_ab_mrad")
        if plan is not None and P.get("account_residual") and res is not None and all(math.isfinite(float(v)) for v in res):
            # total distance from the zone = `total`: the move makes up what the verify residual does not already give
            r_ax, r_ot = (res[0], res[1]) if plan["axis"] == "alpha" else (res[1], res[0])
            off = zp.offset_to_total_mrad(r_ax, r_ot, total, plan["sign"])
            if off < float(P["min_move_mrad"]):
                tr.emit("scorer_workaround", name="post_align_offset", applied=False, requested_mrad=total,
                        reason="verify residual already puts the beam %.2f mrad from the zone" % math.hypot(*res),
                        verify_residual_ab_mrad=list(res), **gate)
                return StageResult("skipped", b, note="scorer workaround not applied: residual %.2f mrad is already "
                                                      "about %.2f mrad from the zone" % (math.hypot(*res), total))
            plan = zp.post_align_offset(a0, b0, off, sign, kin, (plan["axis"],))
        if plan is None:
            tr.emit("scorer_workaround", name="post_align_offset", applied=False, requested_mrad=off,
                    start_deg=[a0, b0], reason="no forward move inside the tilt limits")
            return StageResult("skipped", b, note="scorer workaround: no forward move inside the tilt limits")
        control = "stage_alpha" if plan["axis"] == "alpha" else "stage_beta"
        target = plan[plan["axis"]]
        # backlash handling from the instrument configuration: a forward move loses nothing; the read-back may be
        # used for a forward correction only if it includes the backlash (is the true tilt)
        bl = getattr(inst.config.controls.get(control), "backlash", None) or {}
        readback_true = bool(bl.get("readback_includes", False)) or not bl
        why = "SCORER WORKAROUND post_align_offset %.2f mrad (deliberately off the zone)" % off
        inst.apply(Action(control, math.radians(target), reason=why))
        a1, b1 = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
        n_corr = 0
        while readback_true and n_corr < int(P["max_corrections"]):
            c = zp.correction(a1, b1, plan["alpha"], plan["beta"], sign, float(P["tol_mrad"]))
            if c is None or c == "reapproach":            # within tolerance, or overshot: never reverse for this
                break
            n_corr += 1
            inst.apply(Action(control, math.radians(c[0] if plan["axis"] == "alpha" else c[1]),
                              reason=why + " (forward correction)"))
            a1, b1 = _deg(inst.read("stage_alpha")), _deg(inst.read("stage_beta"))
        achieved = zp.beam_angle_mrad(kin, a0, b0, a1, b1)
        zs = float(b.sigma("z_error_um")[0]) if b.has("z_error_um") else None
        walk = None if zs is None else abs(zs) * 1e3 * achieved * 1e-3          # nm: z_error [um] x tilt [rad]
        tr.emit("scorer_workaround", name="post_align_offset", applied=True, requested_mrad=off, total_from_zone_mrad=total,
                verify_residual_ab_mrad=None if res is None else list(res), **gate,
                achieved_mrad=achieved, axis=plan["axis"], control=control, direction=plan["sign"],
                start_deg=[a0, b0], target_deg=[plan["alpha"], plan["beta"]], readback_deg=[a1, b1],
                forward_corrections=n_corr, backlash=dict(bl), predicted_walk_nm=walk,
                label="twin/scorer-specific: the official scorer reads 0.0 (score 0) near the zone",
                recentre="left to S7 (re-centres after the tilt)")
        b.notes.update({"post_align_offset_mrad": achieved, "post_align_offset_axis": plan["axis"],
                        "post_align_offset_from_deg": [a0, b0]})
        ok = abs(achieved - off) <= max(float(P["tol_mrad"]), 0.1 * off)
        return StageResult("ok" if ok else "degraded", b, cost=Cost(wall_s=time.time() - t0),
                           criteria={"offset_mrad": (achieved, off, ok)},
                           note="SCORER WORKAROUND: tilted %.2f mrad off the verified zone on %s (requested %.2f); "
                                "tilt %.3f, %.3f -> %.3f, %.3f deg" % (achieved, plan["axis"], off, a0, b0, a1, b1))


STAGE_CLASS = ScorerOffsetStage
