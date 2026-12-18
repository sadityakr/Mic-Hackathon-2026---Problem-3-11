"""One bench311 run in its own process: prepare(sample, seed) -> solution.run -> official score + diagnostics.

usage: python -m bench311.worker <solution.py> <sample> <seed> <out_dir> <result.json> [--neutralise]

Scoring is done by the OFFICIAL functions, imported unmodified from MLM3_Challenges/mlm3/zone_axis.py
(prepare, load_solution, score_sample, object_at_centre, camera_safety).  This process reads ground truth only
AFTER the solution's run() returned (and in the optional stage-end observer, whose time is excluded from the
solution's wall time); nothing from ground truth is passed to the solution."""
from __future__ import annotations

import functools
import itertools
import json
import math
import sys
import time
import traceback
from pathlib import Path

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT / "MLM3_Challenges"))
sys.path.insert(0, str(WT))

import numpy as np  # noqa: E402

from mlm3 import zone_axis as za  # noqa: E402  (official scorer, unmodified)
from tem_twin3 import multiscale as ms  # noqa: E402
from tem_twin3.multiscale import fields as fl  # noqa: E402

from bench311 import trace as btrace  # noqa: E402
from bench311 import twin as btwin  # noqa: E402

EVENTS = []                 # client-side record of acquisitions and stage moves (harness only)
RECORDING = [False]          # only while the solution runs (not the scorer's own frames)
OBS = {"seconds": 0.0, "snapshots": []}


# ------------------------------------------------------------------------------------------------ independent residual
def _orthonormal(R):
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    return U @ Vt


def independent_misorientation(R, structure, alpha_deg, beta_deg, max_index=za.MAX_INDEX):
    """Angle (mrad) between the beam and the nearest zone axis |u|,|v|,|w| <= max_index, with the orientation
    matrix re-orthonormalised (the twin's truth rounds it to 1e-5) and both vectors normalised; atan2 form, exact
    near zero.  Also returns whether that zone is reachable (|alpha| <= 70, |beta| <= 30 at exact alignment is NOT
    checked here: the official scorer does not check reachability either; we report the zone)."""
    Rt = _orthonormal(R)
    A = np.asarray(structure.A, float)
    beam = (fl.stage_rotation(alpha_deg, beta_deg) @ Rt).T @ np.array([0.0, 0.0, 1.0])
    beam /= np.linalg.norm(beam)
    best = (math.pi, None)
    for uvw in itertools.product(range(-max_index, max_index + 1), repeat=3):
        if not any(uvw) or math.gcd(*[abs(v) for v in uvw]) != 1:
            continue
        d = A.T @ np.array(uvw, float)
        d /= np.linalg.norm(d)
        ang = math.atan2(float(np.linalg.norm(np.cross(d, beam))), abs(float(d @ beam)))
        if ang < best[0]:
            best = (ang, list(uvw))
    beam_raw = (fl.stage_rotation(alpha_deg, beta_deg) @ np.asarray(R, float)).T @ np.array([0.0, 0.0, 1.0])
    return best[0] * 1e3, best[1], float(np.linalg.norm(beam_raw) - 1.0)


# ------------------------------------------------------------------------------------------------ client-side recorder
def _wrap(cls, name, kind, describe):
    orig = getattr(cls, name)

    @functools.wraps(orig)
    def w(self, *a, **k):
        t0 = time.time()
        ok = True
        try:
            return orig(self, *a, **k)
        except Exception:
            ok = False
            raise
        finally:
            if RECORDING[0]:
                _record(kind, name, t0, ok, describe, a, k)

    setattr(cls, name, w)


def _record(kind, name, t0, ok, describe, a, k):
    ev = {"kind": kind, "call": name, "t0": t0, "t1": time.time(), "ok": ok}
    try:
        ev.update(describe(a, k))
    except Exception:
        pass
    EVENTS.append(ev)


def _cam_desc(a, k):
    det = a[0] if a else k.get("camera_type", k.get("camera"))
    det = getattr(det, "value", det)
    det = str(det)
    det = "Flucam" if "flu" in det.lower() else ("BM-Ceta" if "ceta" in det.lower() else det)
    size = a[1] if len(a) > 1 else k.get("size")
    exp = a[2] if len(a) > 2 else k.get("exposure_time", k.get("exposure"))
    return {"detector": det, "size": size, "exposure_s": exp}


def _move_desc(a, k):
    p = a[0] if a else k.get("position")
    return {"axes": {ax: getattr(p, ax) for ax in ("x", "y", "z", "a", "b") if getattr(p, ax, None) is not None}}


def install_recorder(m):
    acq = type(m.acquisition)
    for n in ("acquire_camera_image", "acquire_camera_image_advanced", "acquire_camera_series",
              "acquire_camera_series_advanced", "acquire_camera_dose_fractions", "acquire_stem_image",
              "acquire_stem_images", "acquire_stem_data"):
        if hasattr(acq, n):
            _wrap(acq, n, "frame", _cam_desc)
    stg = type(m.specimen.stage)
    for n in ("absolute_move", "relative_move", "absolute_move_safe", "relative_move_safe"):
        if hasattr(stg, n):
            _wrap(stg, n, "move", _move_desc)


# ------------------------------------------------------------------------------------------------ stage-end observer
def make_observer(m, sample, sp):
    cfg = m.service.autoscript.server.configuration
    t_start = [None]
    target = [None]            # the crystal nearest the centre of the last IMAGE frame (harness-side truth only)

    def snapshot(ev):
        if ev.get("event") != "stage_end":
            return
        t0 = time.time()
        try:
            met = json.loads(cfg.get_value("twin.metrics"))
            last = (json.loads(cfg.get_value("twin.mtruth")) or {}).get("last") or {}
            pos = m.specimen.stage.position
            a, b = math.degrees(pos.a), math.degrees(pos.b)
            snap = {"stage": ev.get("stage"), "t": ev.get("t"),
                    "eucentric_um": met.get("eucentricZ_um"),
                    "defocus_err_nm": float(met.get("defocus_nm", 0)) - float(met.get("scherzer_nm", 0)),
                    "rotation_centre_mrad": met.get("rotationCentre_mrad"), "alpha_deg": a, "beta_deg": b,
                    "last_frame_kind": last.get("kind")}
            if last.get("kind") == "image":
                cx, cy = last["centre_nm"]
                f = last["field_nm"]
                t = sp.truth(cx - f, cy - f, cx + f, cy + f)
                cands = [p for p in t.get("particles") or [] if ms.material(p["material"]).kind == "crystal"]
                if cands:
                    p = min(cands, key=lambda p: math.hypot(p["x_nm"] - cx, p["y_nm"] - cy))
                    th, uvw, _ = independent_misorientation(p["orientation_matrix"],
                                                            ms.material(p["material"]).structure, a, b)
                    snap.update(nearest_particle_id=p["id"], nearest_material=p["material"],
                                centre_offset_frac=math.hypot(p["x_nm"] - cx, p["y_nm"] - cy) / f,
                                centre_offset_nm=[p["x_nm"] - cx, p["y_nm"] - cy], field_nm=f,
                                theta_ind_mrad=th, zone=uvw)
                    target[0] = p
            if target[0] is not None:
                # the angle of the last imaged crystal at the current tilts, whatever the last frame was (a stage
                # that ends in diffraction has no image-based truth otherwise: S6)
                q = target[0]
                th, uvw, _ = independent_misorientation(q["orientation_matrix"], ms.material(q["material"]).structure,
                                                        a, b)
                snap.update(target_particle_id=q["id"], theta_target_mrad=th, zone_target=uvw)
                OBS.setdefault("targets", {})[ev.get("stage")] = q
            OBS["snapshots"].append(snap)
        except Exception as ex:
            OBS["snapshots"].append({"stage": ev.get("stage"), "error": repr(ex)})
        finally:
            OBS["seconds"] += time.time() - t0
    return snapshot


# ------------------------------------------------------------------------------------------------ main
def neutralise(m):
    """Reset the user settings that prepare() does not reset (stage z, defocus, beam tilt, image shift)."""
    from autoscript_tem_microscope_client.structures import Point, StagePosition
    m.specimen.stage.absolute_move(StagePosition(z=0.0))
    m.optics.focusing.tem.defocus = 0.0
    m.optics.deflectors.beam_tilt = Point(0.0, 0.0)
    m.optics.deflectors.image_shift = Point(0.0, 0.0)


def _json_default(o):
    try:
        return float(o)
    except Exception:
        return str(o)


def main(argv):
    sol, sample, seed, out_dir, res_path = argv[:5]
    seed = int(seed)
    prepare_seed = int(argv[argv.index("--prepare-seed") + 1]) if "--prepare-seed" in argv else seed
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    row = {"sample": sample, "seed": seed, "solution": str(sol), "out_dir": str(out)}
    m = za.connect(host=btwin.HOST, port=btwin.PORT)        # official connect(); port from BENCH311_PORT
    row["port"] = btwin.PORT
    cfg = m.service.autoscript.server.configuration
    if "--neutralise" in argv:
        neutralise(m)
    t = time.time()
    truth0 = za.prepare(m, sample, prepare_seed)             # official preparation, seed passed directly
    row["prepare_seed"] = prepare_seed
    row["prepare_s"] = round(time.time() - t, 2)
    row["truth_start"] = {k: truth0.get(k) for k in ("eucentricZ_um", "defocus_nm", "scherzer_nm",
                                                       "rotationCentre_mrad", "stageTilt_deg", "seed")}
    sp = ms.build(sample)                                    # harness-side truth, built before the clock starts
    mod = za.load_solution(sol)
    install_recorder(m)
    btrace.set_observer(make_observer(m, sample, sp))
    RECORDING[0] = True
    t0 = time.time()
    try:
        res = mod.run(m, sample, str(out))
        err = None
    except Exception as ex:                                   # as the official evaluate(): a failing run scores 0
        res, err = {}, repr(ex)
        row["traceback"] = traceback.format_exc()[-4000:]
    t1 = time.time()
    RECORDING[0] = False
    seconds = t1 - t0 - OBS["seconds"]
    btrace.set_observer(None)
    row.update(t_run_start=t0, t_run_end=t1, error=err, observer_s=round(OBS["seconds"], 3))
    # camera log BEFORE the scorer's own frame (score_sample reads it first too)
    camlog = json.loads(cfg.get_value("twin.camlog"))["frames"]
    try:
        sc = za.score_sample(m, sample, res if isinstance(res, dict) else {}, seconds)
        row["scorer_error"] = None
    except Exception as ex:                                   # known: found but no image -> float([]) TypeError
        sc = {"sample": sample, "score": 0.0}
        row["scorer_error"] = repr(ex)
    row["official"] = sc
    row["score"] = float(sc.get("score", 0.0))
    # independent residual on the same object (object_at_centre takes one more frame, after scoring)
    try:
        obj, dist = za.object_at_centre(m, sample)
        if obj is not None:
            pos = m.specimen.stage.position
            th, uvw, dn = independent_misorientation(obj["R"], obj["structure"], math.degrees(pos.a), math.degrees(pos.b))
            row["independent"] = {"theta_mrad": th, "zone": uvw, "beam_norm_minus_1": dn,
                                  "official_minus_independent_mrad": (sc.get("misorientation_mrad") - th)
                                  if sc.get("misorientation_mrad") is not None else None,
                                  "official_exact_zero": sc.get("misorientation_mrad") == 0.0,
                                  "particle": {k: obj["info"].get(k) for k in ("id", "material", "equivalent_diameter_nm")}
                                  if isinstance(obj.get("info"), dict) else None}
    except Exception as ex:
        row["independent"] = {"error": repr(ex)}
    met = json.loads(cfg.get_value("twin.metrics"))
    row["truth_end"] = {"eucentricZ_um": met.get("eucentricZ_um"), "defocus_nm": met.get("defocus_nm"),
                        "scherzer_nm": met.get("scherzer_nm"), "rotationCentre_mrad": met.get("rotationCentre_mrad")}
    row["camlog"] = {"n_frames": len(camlog),
                     "n_imaging": sum(1 for f in camlog if f.get("mode") == "imaging"),
                     "n_diffraction": sum(1 for f in camlog if f.get("mode") == "diffraction"),
                     "max_full_well_fraction": max([f.get("full_well_fraction", 0) for f in camlog] or [0]),
                     "max_rate_e_px_s": max([f.get("peak_rate_e_per_native_px_s", 0) for f in camlog] or [0]),
                     "overexposed": sum(1 for f in camlog if f.get("overexposed")),
                     "damage_risk": sum(1 for f in camlog if f.get("damage_risk"))}
    row["events"] = EVENTS
    row["trace"] = btrace.read(out / "trace.jsonl")
    row["stage_truth"] = OBS["snapshots"]
    row["returned"] = {k: v for k, v in (res or {}).items() if k != "images"} if isinstance(res, dict) else None
    # harness-side truth for every stage tilt a stage reports in its outcome (`tilt_log`: [label, alpha, beta] in
    # degrees): the angle of that stage's target crystal to its nearest zone at each of them
    try:
        for st in (row["returned"] or {}).get("stages") or []:
            q = (OBS.get("targets") or {}).get(st.get("stage"))
            log = (st.get("outcome") or {}).get("tilt_log")
            if q is None or not log:
                continue
            stru = ms.material(q["material"]).structure
            st["tilt_truth"] = [[lab, independent_misorientation(q["orientation_matrix"], stru, a, b)[0]]
                                for lab, a, b in log]
    except Exception as ex:
        row["tilt_truth_error"] = repr(ex)
    Path(res_path).write_text(json.dumps(row, indent=1, default=_json_default))


if __name__ == "__main__":
    main(sys.argv[1:])
