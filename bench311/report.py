"""Aggregate bench311 rows into results.json (with summary) and a markdown table (results.md)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _f(v, fmt="%.3g"):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "Y" if v else "n"
    if isinstance(v, (int, float)):
        return fmt % v
    return str(v)


def stage_breakdown(row):
    """Per stage: wall time, frames by detector, acquisition / motion / other (compute + overhead) time, the
    solution's own estimates and the harness's ground-truth snapshot at the stage end.  Without a trace the whole
    run is one stage 'run'."""
    ev = row.get("events") or []
    tr = row.get("trace") or []
    t0, t1 = row.get("t_run_start"), row.get("t_run_end")
    if t0 is None:
        return []
    spans, open_ = [], None
    for e in tr:
        if e.get("event") == "stage_start":
            if open_:
                spans.append(dict(open_, t1=e["t"], closed=False))
            open_ = {"stage": e.get("stage"), "t0": e["t"]}
        elif e.get("event") == "stage_end" and open_ is not None:
            spans.append(dict(open_, t1=e["t"], closed=True, end=e))
            open_ = None
    if open_:
        spans.append(dict(open_, t1=t1, closed=False))
    if not spans:
        spans = [{"stage": "run", "t0": t0, "t1": t1, "closed": True}]
    covered = sum(s["t1"] - s["t0"] for s in spans)
    if spans[0]["stage"] != "run" and (t1 - t0) - covered > 0.5:
        spans.append({"stage": "(outside stages)", "t0": None, "t1": None, "untraced_s": (t1 - t0) - covered})
    snaps = {s.get("stage"): s for s in row.get("stage_truth") or []}
    out = []
    for s in spans:
        if s.get("t0") is None:
            out.append({"stage": s["stage"], "wall_s": s["untraced_s"]})
            continue
        inside = [e for e in ev if s["t0"] <= e["t0"] < s["t1"]]
        frames = defaultdict(int)
        acq = mot = 0.0
        for e in inside:
            if e["kind"] == "frame":
                frames[e.get("detector", "?")] += 1
                acq += e["t1"] - e["t0"]
            elif e["kind"] == "move":
                mot += e["t1"] - e["t0"]
        comp = sum(e.get("seconds", 0) for e in tr if e.get("event") == "compute" and e.get("stage") == s["stage"])
        wall = s["t1"] - s["t0"]
        end = s.get("end") or {}
        out.append({"stage": s["stage"], "wall_s": wall, "frames": dict(frames), "n_frames": sum(frames.values()),
                    "acquisition_s": acq, "motion_s": mot, "other_s": wall - acq - mot,
                    "compute_s_reported": comp or None, "ok": end.get("ok"),
                    "estimate": end.get("estimate"), "truth_at_end": snaps.get(s["stage"])})
    return out


def write_report(out, meta, rows, all_specimens):
    out = Path(out)
    by_seed = defaultdict(dict)
    for r in rows:
        by_seed[r["seed"]][r["sample"]] = r["score"]
    total_by_seed = {s: float(np.sum([d.get(x, 0.0) for x in all_specimens]) / len(all_specimens))
                     for s, d in by_seed.items()}
    mean_run = {s: float(np.mean(list(d.values()))) for s, d in by_seed.items()}
    for r in rows:
        r["stages"] = stage_breakdown(r)
    summary = {"total_by_seed": total_by_seed, "mean_over_run_specimens_by_seed": mean_run,
               "total_mean": float(np.mean(list(total_by_seed.values()))) if total_by_seed else 0.0,
               "mean_over_runs": float(np.mean([r["score"] for r in rows])) if rows else 0.0}
    (out / "results.json").write_text(json.dumps({"meta": meta, "summary": summary, "runs": rows}, indent=1, default=str))

    L = ["# bench311 results", "", "- solution: `%s`" % meta["solution"], "- label: %s" % (meta.get("label") or "-"),
         "- set: %s; specimens: %s; seeds: %s; twin mode: %s" % (meta.get("set"), ", ".join(meta["specimens"]),
                                                                   meta["seeds"], meta["twin_mode"]),
         "- started %s, finished %s" % (meta.get("started"), meta.get("finished")), "",
         "**Total (official definition: sum over the 8 specimens / 8, missing = 0), per seed:** " +
         ", ".join("%d: %.4f" % (s, v) for s, v in total_by_seed.items()) + "  ",
         "**Mean over the runs actually made:** %.4f" % summary["mean_over_runs"], "",
         "## Per run (official factors, plus our normalised residual θ_ind)", "",
         "| specimen | seed | score | found | img | θ_off mrad | θ_ind mrad | zone | |b|-1 | focus | Δf nm | camera (over/dmg) | t s | Ceta | Flucam | moves | peak twin RSS GiB | min avail GiB | status |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        o = r.get("official") or {}
        ind = r.get("independent") or {}
        ev = r.get("events") or []
        nce = sum(1 for e in ev if e["kind"] == "frame" and e.get("detector") == "BM-Ceta")
        nfl = sum(1 for e in ev if e["kind"] == "frame" and e.get("detector") == "Flucam")
        nmv = sum(1 for e in ev if e["kind"] == "move")
        mem = r.get("memory") or {}
        L.append("| %s | %d | %.4f | %s | %s | %s | %s | %s | %s | %s | %s | %s (%s/%s) | %s | %d | %d | %d | %s | %s | %s |" % (
            r["sample"], r["seed"], r["score"], _f(o.get("found")), _f(o.get("n_images")),
            _f(o.get("misorientation_mrad")), _f(ind.get("theta_mrad")), _f(ind.get("zone")),
            _f(ind.get("beam_norm_minus_1"), "%.1e"), _f(o.get("focus")), _f(o.get("defocus_error_nm"), "%.0f"),
            _f(o.get("camera")), _f(o.get("overexposed_frames")), _f(o.get("damage_risk_frames")),
            _f(o.get("seconds"), "%.0f"), nce, nfl, nmv, _f(mem.get("twin_tree_peak_rss_gib")),
            _f(mem.get("min_mem_available_gib")), r.get("status") + ("" if not r.get("error") else " / " + str(r["error"])[:60])))
    L += ["", "## Per stage", "",
          "| specimen | seed | stage | wall s | frames (by detector) | acq s | motion s | other (compute) s | ok | truth at end |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for s in r["stages"]:
            te = s.get("truth_at_end") or {}
            tes = ", ".join("%s=%s" % (k, _f(te.get(k))) for k in ("theta_ind_mrad", "defocus_err_nm", "eucentric_um",
                                                                     "centre_offset_frac") if te.get(k) is not None)
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["sample"], r["seed"], s["stage"], _f(s.get("wall_s"), "%.1f"),
                ", ".join("%s %d" % kv for kv in (s.get("frames") or {}).items()) or "-",
                _f(s.get("acquisition_s"), "%.1f"), _f(s.get("motion_s"), "%.1f"), _f(s.get("other_s"), "%.1f"),
                _f(s.get("ok")), tes or "-"))
    L += ["", "θ_off: official `zone_misorientation` (rounded matrix, beam not normalised, `mis or 1e9`). θ_ind: same "
          "zone set, matrix re-orthonormalised, vectors normalised, atan2. |b|-1: norm of the official beam vector "
          "minus 1; if > 0 the official θ reads 0 within sqrt(2(|b|-1)) of the zone and the score is then 0.", ""]
    (out / "results.md").write_text("\n".join(L))
    return summary
