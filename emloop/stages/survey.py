"""S2 survey and select: find candidate particles at low magnification, rank them, keep a queue, move to the best.

Policy: magnification ``mag`` (21.5 kx: field ~5.6 um at 1024 px) at a deliberate nominal defocus offset (weak-phase
specimens have no contrast in focus; the particle eye was benchmarked on 15-45 um defocus); particle eye with the
(optional, priors-switchable) size range. Rank: blob-like, confidence >= c_min, isolation >= iso_min (the diffraction
disc must hold one particle), not on a support strand, close to the field centre (short stage moves, less per-move
noise). Isolation is ranked against ``isolation_radius_nm`` (pipeline params; default 550 nm = diffraction disc radius
<= ~337 nm + mode-switch walk <= ~190 nm, workstream C): candidates meeting it come first (by score); if none does, the
most isolated one is taken and ``isolation_met: false`` with the actual distance goes to the trace and the belief
notes (never a failure). The eye's isolation only sees neighbours inside the frame, so the effective isolation is
min(eye isolation, distance to the frame edge). ``iso_min_nm`` stays as a hard floor against double detections.
Keep the top ``queue`` candidates in the belief notes (detector nm, relative to this frame's centre) and move
the stage to the best with the configured stage->image map. If nothing qualifies, relocate (stage step) and retry;
fail cleanly with the reason (e.g. objects invisible at this magnification).

Two fallbacks before a relocation or a failure, both recorded in the trace and the belief notes:

- **Re-grab ladder** (``regrab_ladder``, pipeline params): when the eye returns NO confident candidate (empty
  detection: too little contrast or signal), the same field is grabbed again with the next rung (exposure factor,
  defocus-offset factor). Every rung is an ordinary request through the camera guard. Not used when the eye does see
  candidates and none qualifies: more signal does not change that.
- **Far candidates** (``max_dist_frac_far``): if no free candidate qualifies in the central area, free ones further
  out (up to 0.47 of the field from the centre line, i.e. a 3 % margin to the frame edge) are ranked the same way; the move is longer, nothing else changes.
- **Particles on the support** (``allow_on_support``): on a lacey film every particle sits on a strand, so
  "not on a support strand" rejects all of them (recorded lacey runs: 150-350 detections, 0 ranked). If no free
  candidate qualifies, candidates on the support are ranked by confidence x isolation from other OBJECTS (the eye's
  ``neighbour_nm``); ``selected.on_support`` says so.

**Size ranking** (``size_rank``, pipeline params; opt-in, ``EMLOOP_S2_SIZE_RANK=on|off`` overrides ``enabled``).
The default ranking does not look at the size: in a dense field of small crystals no candidate meets the survey
isolation radius, the most isolated one is taken, and that is as often as not one of the smallest (a crystal of half
the diameter diffracts with an eighth of the volume). With ``size_rank`` the score of a free candidate is
confidence x size term x isolation term x central term:

- size term ``min(1, size / saturation_nm) ** exponent`` (diffracted signal ~ crystal volume; no credit beyond
  ``saturation_nm``, a crystal that diffracts well enough);
- the isolation term is unchanged, ``min(1, isolation / isolation_radius_nm)``, but the hard floor is
  ``iso_floor_nm`` in place of ``iso_min_nm``: what must be free of neighbours is the illuminated disc of the
  diffraction stage (radius + placement), and in a dense field ``iso_min_nm`` leaves only the small crystals;
- the list is ordered by this score alone (``isolation_met`` is still recorded): without a candidate that meets the
  survey radius the default order is by isolation only;
- a size is only believed for a single compact detection (``n_merged <= max_n_merged`` and elongation <=
  ``max_elongation``) or a confirmed faceted crystal. A merged group of detections can be one faceted crystal seen
  as its corners, but in a dense field it is as a rule two or three small particles, or a particle and its fringe
  satellite: its extent is then not a crystal size and it gives a multi-crystal pattern. The score of such a
  candidate is multiplied by ``unbelieved_factor``;
- ``queue`` candidates are kept (the selected one and ``queue - 1`` for the supervisor's recovery, ADR 0015) when
  that is more than S2's own ``queue``.

The support tier and the object classes with their own ranking (plates, elongated objects) are not changed.
"""
from __future__ import annotations

import os
import time

import numpy as np

from emloop.core.interfaces import CameraRefused, Cost, StageResult
from emloop.solvers import centring

from . import imaging as im
from . import objects
from .centre import remember

DEFAULTS = dict(mag=21500.0, size_px=1024, defocus_offset_nm=-20000.0, c_min=0.5, iso_min_nm=100.0, queue=5,
                relocate_um=4.0, max_relocate=2, max_dist_frac=0.4, isolation_radius_nm=550.0,
                regrab_ladder=[[4.0, 1.0], [8.0, 2.0]], allow_on_support=True, max_dist_frac_far=0.47,
                support_max_elongation=2.0)
# size ranking (module docstring); the values in use are those of pipeline.yaml (S2 params, ``size_rank``)
SIZE_RANK_DEFAULTS = dict(enabled=False, saturation_nm=15.0, exponent=3.0, iso_floor_nm=45.0, max_n_merged=1,
                          max_elongation=1.3, unbelieved_factor=0.3, queue=8)


def size_rank_settings(p, env=None):
    """The ``size_rank`` block with its defaults, or None when it is off. ``EMLOOP_S2_SIZE_RANK=on|off`` (A/B switch
    of the benchmark, like EMLOOP_FACETS) overrides ``enabled``."""
    s = dict(SIZE_RANK_DEFAULTS, **(p.get("size_rank") or {}))
    env = os.environ.get("EMLOOP_S2_SIZE_RANK", "") if env is None else env
    env = str(env).strip().lower()
    if env in ("on", "off"):
        s["enabled"] = env == "on"
    return s if s.get("enabled") else None


def size_believed(c, sr):
    """Is the candidate's size the size of ONE crystal: a confirmed faceted outline, or a single compact detection."""
    return bool(c.get("faceted", False)) or (float(c.get("n_merged", 1.0)) <= float(sr["max_n_merged"])
                                              and float(c.get("elongation", 1.0)) <= float(sr["max_elongation"]))


def size_term(size_nm, sr):
    return float(min(1.0, max(float(size_nm), 0.0) / float(sr["saturation_nm"])) ** float(sr["exponent"]))


def rank(cands, field_nm, p):
    """Qualifying candidates, those meeting ``isolation_radius_nm`` first (by score), then the rest by isolation.
    Fallback tiers, each used only if the one before is empty (``tier`` in the result):
    ``far``: free candidates beyond ``max_dist_frac`` up to ``max_dist_frac_far`` of the field (a longer stage move;
    the effective isolation already counts the unseen area beyond the frame edge);
    ``support`` (``allow_on_support``): candidates sitting on the support, by score; chains of detections along a
    strand (group elongation > ``support_max_elongation``) are left out.
    With ``size_rank`` enabled in ``p`` (see the module docstring; resolved by ``size_rank_settings``, the stage
    passes the environment switch in as ``size_rank.enabled``) the free tiers are ordered by the size-aware score."""
    R = float(p.get("isolation_radius_nm", 550.0))
    sr = size_rank_settings(p, env="")
    far_frac = max(float(p.get("max_dist_frac_far", p["max_dist_frac"])), p["max_dist_frac"])
    good, far, sup = [], [], []
    for c in cands:
        if c["confidence"] < p["c_min"] or c.get("kind", 0) != 0:
            continue
        d = float(np.hypot(c["x_nm"], c["y_nm"]))
        edge = 0.5 * field_nm - max(abs(c["x_nm"]), abs(c["y_nm"]))
        if edge < (0.5 - far_frac) * field_nm:                    # the far limit is a margin to the frame edge
            continue
        is_far = d > p["max_dist_frac"] * field_nm
        central = 1.0 - 0.5 * min(d / (p["max_dist_frac"] * field_nm), 1.5)
        if c.get("on_support", 0) > 0.5:
            if is_far or c.get("elongation", 1.0) > float(p.get("support_max_elongation", 2.0)):
                continue
            # isolation from other objects only (the strand it sits on is not a neighbour); weak detections along the
            # strand count as neighbours, so this is a soft factor against the hard floor, never a cut
            iso = min(float(c.get("neighbour_nm", c["isolation_nm"])), edge)
            score = c["confidence"] * min(1.0, max(iso, 0.0) / p["iso_min_nm"]) * central
            sup.append(dict(c, score=score, iso_eff_nm=iso, isolation_met=iso >= R, on_support_tier=True, tier="support"))
            continue
        iso = min(float(c["isolation_nm"]), edge)
        if sr:
            if c["isolation_nm"] < float(sr["iso_floor_nm"]):
                continue
            ok = size_believed(c, sr)
            score = c["confidence"] * size_term(c["size_nm"], sr) * min(1.0, max(iso, 0.0) / R) * central * (
                1.0 if ok else float(sr["unbelieved_factor"]))
            (far if is_far else good).append(dict(c, score=score, iso_eff_nm=iso, isolation_met=iso >= R,
                                                  on_support_tier=False, tier="far" if is_far else "central",
                                                  size_believed=ok))
            continue
        if c["isolation_nm"] < p["iso_min_nm"]:
            continue
        score = c["confidence"] * min(1.0, iso / R) * central
        (far if is_far else good).append(dict(c, score=score, iso_eff_nm=iso, isolation_met=iso >= R,
                                              on_support_tier=False, tier="far" if is_far else "central"))
    by_iso = lambda c: (not c["isolation_met"], -c["score"] if c["isolation_met"] else -c["iso_eff_nm"])
    if sr:
        by_iso = lambda c: -c["score"]
    if good:
        return sorted(good, key=by_iso)
    if far:
        return sorted(far, key=by_iso)
    return sorted(sup, key=lambda c: -c["score"]) if p.get("allow_on_support", True) else []


class SurveyStage:
    name = "S2_survey"
    requires = frozenset()
    provides = frozenset({"candidates"})

    def run(self, ctx) -> StageResult:
        p = dict(DEFAULTS, **(ctx.params or {}))
        cost, t0, b, tr, inst = Cost(), time.time(), ctx.belief, ctx.tracer, ctx.instrument
        # object classes (stages/objects.py): which eye(s) look at the survey frame, and the class's survey settings
        classes = objects.survey_classes(ctx, p)
        p = objects.survey_params(p, classes)
        sr = size_rank_settings(p)                                 # pipeline value, overridden by the environment
        p = dict(p, size_rank=dict(sr or {}, enabled=bool(sr)))
        if sr:
            p["queue"] = max(int(p["queue"]), int(sr.get("queue", p["queue"])))   # depth for the supervisor's recovery
            tr.note("S2 size ranking on", **{k: v for k, v in sr.items() if k != "enabled"})
        xf = float(p.get("exposure_factor", 1.0))
        d0 = im.defocus_nm(ctx)
        ranked, n_all = [], 0
        try:
            im.set_mag(ctx, p["mag"], "S2 survey")
            im.set_defocus_nm(ctx, d0 + p["defocus_offset_nm"], "S2: contrast offset")
            rungs = im.regrab_rungs(p)
            for k in range(int(p["max_relocate"]) + 1):
                for ri, (ef, dfac) in enumerate(rungs):
                    if ri or k:
                        im.set_defocus_nm(ctx, d0 + p["defocus_offset_nm"] * dfac, "S2: contrast offset (rung %d)" % ri)
                    f = im.grab(ctx, cost, "S2 survey" + (" (re-grab rung %d)" % ri if ri else ""), p["size_px"],
                                im.rung_exposure_s(ctx, ef * xf))
                    oc, cands, ranked, valid = objects.detect(ctx, f, classes, p)
                    n_all = len(cands)
                    n_conf = sum(c["confidence"] >= p["c_min"] for c in cands)
                    if ranked or n_conf or ri == len(rungs) - 1:
                        break                                    # the ladder is for an EMPTY detection only
                    tr.note("S2: empty detection, re-grab with the next rung", rung=ri + 1, exposure_factor=rungs[ri + 1][0],
                            defocus_offset_factor=rungs[ri + 1][1])
                regrab_rung = ri
                tr.note("S2 candidates", n_detected=n_all, n_ranked=len(ranked), valid=valid, regrab_rung=ri,
                        object_class=oc.name,
                        tier=ranked[0].get("tier") if ranked else None,
                        isolation_radius_nm=p["isolation_radius_nm"], n_isolation_met=sum(c["isolation_met"] for c in ranked),
                        top=[{k2: round(float(v), 3 if k2 == "score" else 1) for k2, v in c.items() if k2 in ("x_nm", "y_nm", "size_nm", "isolation_nm", "iso_eff_nm", "confidence", "score", "n_merged", "elongation")} for c in ranked[:p["queue"]]])
                if ranked:
                    # ADR 0014 E4 (PRIORS=off support guard): if trying multiple classes and the only winner is an
                    # un-faceted zero-isolation support-strand blob, relocate before settling (still kept as fallback).
                    top0 = ranked[0]
                    weak_support_blob = (
                        len(classes) > 1
                        and bool(p.get("priors_off_support_guard", True))
                        and top0.get("tier") == "support"
                        and float(top0.get("iso_eff_nm", 0.0)) <= 0.0
                        and not bool(top0.get("faceted", False))
                    )
                    if not weak_support_blob or k == int(p["max_relocate"]):
                        break
                    tr.note("S2 PRIORS=off support guard: skipping un-faceted iso=0 support blob; relocating",
                            relocate_iter=k, object_class=oc.name, conf=float(top0.get("confidence", 0.0)))
                im.move_stage_nm(ctx, (0.0, p["relocate_um"] * 1e3), "S2: relocate (no qualifying candidate)")
        except CameraRefused as ex:
            im.set_defocus_nm(ctx, d0, "S2: restore defocus")
            cost.wall_s = time.time() - t0
            return StageResult("failed", b, cost, note="camera refused: %s" % ex.verdict.rule)
        im.set_defocus_nm(ctx, d0, "S2: restore defocus")
        if not ranked:
            cost.wall_s = time.time() - t0
            return StageResult("failed", b, cost, {"candidates": (0, 1, False)},
                               note="no isolated particle found (%d detections, none qualifying)" % n_all)
        best = ranked[0]
        b.notes["candidates"] = [[float(c["x_nm"]), float(c["y_nm"]), float(c["size_nm"]), float(c["iso_eff_nm"])]
                                 for c in ranked[:p["queue"]]]
        K = im.K_stage_to_image(inst.config)
        g, gs = im.gain_prior(inst.config)
        sx0_nm = float(inst.read("stage_x")) * 1e9
        sy0_nm = float(inst.read("stage_y")) * 1e9
        b.notes["s2_survey_origin"] = {
            "stage_xy_nm": [sx0_nm, sy0_nm],
            "frame_view": f.view(),
            "mag": float(p["mag"]),
            "dfo_nm": float(p["defocus_offset_nm"] * rungs[regrab_rung][1]),
            "object_class": oc.name,
            "object_settings": dict(oc.settings),
        }
        b.notes["s2_candidate_queue"] = [
            {
                "x_nm": float(c["x_nm"]),
                "y_nm": float(c["y_nm"]),
                "size_nm": float(c["size_nm"]),
                "iso_eff_nm": float(c["iso_eff_nm"]),
                "isolation_met": bool(c["isolation_met"]),
                "on_support_tier": bool(c.get("on_support_tier")),
                "tier": str(c.get("tier")),
                "pos_var_nm2": float(c.get("pos_var_nm2", 0.0)),
                "size_believed": bool(c.get("size_believed", True)),
                "shape": oc.describe(c),
            }
            for c in ranked[1:p["queue"]]
        ]
        off = np.array([best["x_nm"], best["y_nm"]])
        m = centring.stage_move_for_offset(off, K, gain=g)
        # reference of the selected particle for the identity eye, and where the solver expects it after the move
        objects.select(ctx, oc, best)
        remember(ctx, f, off, best["size_nm"], p["mag"], p["defocus_offset_nm"] * rungs[regrab_rung][1])
        b.notes["target_size_nm"] = float(best["size_nm"])
        _, pred_sigma = centring.predicted_offset(off, np.sqrt(best.get("pos_var_nm2", 0.0)), m, K, g, gs,
                                                  float(p.get("track_sigma_floor_nm", 8.0)))
        im.move_stage_nm(ctx, m, "S2: move to the best candidate")
        b.notes["selected"] = {"x_nm": float(off[0]), "y_nm": float(off[1]), "size_nm": float(best["size_nm"]),
                               "isolation_nm": float(best["iso_eff_nm"]), "isolation_met": bool(best["isolation_met"]),
                               "isolation_radius_nm": float(p["isolation_radius_nm"]),
                               "on_support": bool(best.get("on_support_tier")), "tier": str(best.get("tier")),
                               "object_class": oc.name,
                               "regrab_rung": int(regrab_rung),
                               "pred_sigma_nm": float(pred_sigma)}
        b.notes["isolation_met"] = bool(best["isolation_met"])
        tr.note("S2 isolation", isolation_met=bool(best["isolation_met"]), isolation_nm=float(best["iso_eff_nm"]),
                isolation_radius_nm=float(p["isolation_radius_nm"]))
        b.notes["selected_residual_nm"] = (0.0, 0.0)
        b.set("particle_size_nm", [best["size_nm"]], [(0.5 * best["size_nm"]) ** 2], cause="S2 (eye size is biased)")
        cost.wall_s = time.time() - t0
        return StageResult("ok", b, cost, {"candidates": (len(ranked), 1, True)},
                           note="%d ranked of %d; best at %.0f, %.0f nm, iso %.0f nm (radius %.0f met: %s)%s%s" % (
                               len(ranked), n_all, off[0], off[1], best["iso_eff_nm"], p["isolation_radius_nm"],
                               best["isolation_met"], "; on the support" if best.get("on_support_tier") else "",
                               "; re-grab rung %d" % regrab_rung if regrab_rung else ""))


STAGE_CLASS = SurveyStage
