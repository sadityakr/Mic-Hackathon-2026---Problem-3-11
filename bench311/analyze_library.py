"""Summaries of the offline library (DIAGNOSTIC: reads truth).

    <python> -m bench311.analyze_library counts      # records per set and specimen, disk
    <python> -m bench311.analyze_library walk        # set B: image walk vs the formula
    <python> -m bench311.analyze_library dose        # sets D/E: camera-log dose per specimen
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench311 import library as lib  # noqa: E402


def counts():
    root = lib.DEFAULT_ROOT
    tot = 0
    for s in sorted(p.name for p in root.iterdir() if p.is_dir()):
        per = defaultdict(int)
        size = 0
        for f in (root / s).rglob("*"):
            if f.is_file():
                size += f.stat().st_size
                if f.suffix == ".npz" and not f.name.endswith(".truth.npz"):
                    per[f.parent.name] += 1
        tot += size
        print("%s: %d records, %.1f MB  %s" % (s, sum(per.values()), size / 1e6, dict(per)))
    print("total %.2f GB" % (tot / 1e9))


def phase_shift(a, b):
    """Shift (dy, dx) in pixels that moves image a onto image b (phase correlation, integer + parabolic)."""
    a = a - a.mean()
    b = b - b.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.fft.fft2(a * w).conj() * np.fft.fft2(b * w)
    r = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    i, j = np.unravel_index(np.argmax(r), r.shape)
    def sub(v, k, n):
        y0, y1, y2 = v[(k - 1) % n], v[k], v[(k + 1) % n]
        d = (y0 - 2 * y1 + y2)
        return k + (0.5 * (y0 - y2) / d if d else 0.0)
    di, dj = sub(r[:, j], i, r.shape[0]), sub(r[i, :], j, r.shape[1])
    n0, n1 = r.shape
    return (di - n0 if di > n0 / 2 else di), (dj - n1 if dj > n1 / 2 else dj)


def walk():
    """For every step of set B: truth view-centre change vs the formula dx = zE (sin b1 - sin b0),
    dy = zE (sin a1 - sin a0) (world nm), and the image shift measured by phase correlation."""
    rows = []
    for spec in sorted({r.settings["specimen"] for r in lib.records("B")}):
        recs = list(lib.records("B", specimen=spec, with_truth=True))
        base = None
        for r in recs:
            e = r.settings["extra"]
            if e.get("step") in ("base", "return"):
                base = r
                continue
            if base is None:
                continue
            t0, t1 = base.truth_dict, r.truth_dict
            c0, c1 = t0.get("view_centre_nm"), t1.get("view_centre_nm")
            if not c0 or not c1:
                continue
            zE = 0.5 * (t0["eucentricZ_um"] + t1["eucentricZ_um"]) * 1e3
            a0, b0 = (math.radians(base.settings["stage"][k]) for k in ("a_deg", "b_deg"))
            a1, b1 = (math.radians(r.settings["stage"][k]) for k in ("a_deg", "b_deg"))
            px = r.settings["pixel_size"] * 1e9
            sy, sx = phase_shift(base.frame.astype(float), r.frame.astype(float))
            rows.append(dict(specimen=spec, zE_nm=zE, axis=e.get("axis"), step_deg=e.get("cmd_step_deg"),
                             true_dx=c1[0] - c0[0], true_dy=c1[1] - c0[1],
                             pred_dx=zE * (math.sin(b1) - math.sin(b0)), pred_dy=zE * (math.sin(a1) - math.sin(a0)),
                             img_shift_nm=math.hypot(sx, sy) * px, img_sx_px=sx, img_sy_px=sy, px_nm=px))
    if not rows:
        print("no set B records")
        return rows
    tdx = np.array([r["true_dx"] for r in rows]); tdy = np.array([r["true_dy"] for r in rows])
    pdx = np.array([r["pred_dx"] for r in rows]); pdy = np.array([r["pred_dy"] for r in rows])
    tm = np.hypot(tdx, tdy); im = np.array([r["img_shift_nm"] for r in rows])
    print("n=%d steps" % len(rows))
    print("true vs formula: rms residual dx %.2f nm, dy %.2f nm; true walk magnitude median %.1f nm (max %.1f)" % (
        np.sqrt(np.mean((tdx - pdx) ** 2)), np.sqrt(np.mean((tdy - pdy) ** 2)), np.median(tm), tm.max()))
    for ax in ("a", "b"):
        sel = [i for i, r in enumerate(rows) if r["axis"] == ax]
        if sel:
            A = np.c_[pdx[sel], pdy[sel]]
            k_x = np.linalg.lstsq(np.c_[pdx[sel]], tdx[sel], rcond=None)[0] if np.any(pdx[sel]) else [np.nan]
            k_y = np.linalg.lstsq(np.c_[pdy[sel]], tdy[sel], rcond=None)[0] if np.any(pdy[sel]) else [np.nan]
            print(" axis %s: slope true/pred dx %.3f, dy %.3f; cross-axis true motion rms dx %.2f dy %.2f nm" % (
                ax, k_x[0], k_y[0], np.sqrt(np.mean(tdx[sel] ** 2)) if ax == "a" else np.nan,
                np.sqrt(np.mean(tdy[sel] ** 2)) if ax == "b" else np.nan))
    ok = tm > 5
    if ok.any():
        print("image phase-correlation shift / true view shift: median %.3f (n=%d with |true| > 5 nm)" % (
            np.median(im[ok] / tm[ok]), ok.sum()))
    out = lib.DEFAULT_ROOT / "B" / "walk_analysis.json"
    out.write_text(json.dumps(rows, indent=1, default=float))
    print("wrote", out)
    return rows


def dose():
    for s in ("D", "E"):
        per = defaultdict(list)
        for r in lib.records(s, with_truth=True):
            c = r.truth_dict.get("camlog_last")
            if c and r.settings["detector"] == "BM-Ceta":
                per[r.settings["specimen"]].append((r.settings["spot_size_index"], r.settings["camera_length_m"],
                                                    r.settings["exposure_s"], c["peak_rate_e_per_native_px_s"],
                                                    c["full_well_fraction"], c["overexposed"], c["damage_risk"]))
        for spec, v in per.items():
            v = np.array(v, dtype=object)
            print("%s %s: n=%d spot %s CL %s m exp %.4f s; peak rate max %.3g e/px/s; full-well max %.3f; over %d, damage %d" % (
                s, spec, len(v), sorted(set(v[:, 0])), sorted(set(v[:, 1])), float(np.median(v[:, 2].astype(float))),
                float(v[:, 3].astype(float).max()), float(v[:, 4].astype(float).max()), int(v[:, 5].astype(bool).sum()),
                int(v[:, 6].astype(bool).sum())))


if __name__ == "__main__":
    {"counts": counts, "walk": walk, "dose": dose}[sys.argv[1] if len(sys.argv) > 1 else "counts"]()
