"""Record the 3.11 offline frame library (phase 0 part B).  DIAGNOSTIC TOOL: it uses twin ground truth to *place*
the instrument (centre a particle, fix the eucentric height, find a zone axis, compensate the hidden beam tilt), so
that the recorded states are known.  Every frame itself is acquired through the vendor API, with every setting
read back through the vendor API, so the frames are what a solution could have acquired in that state.

    cd <WT> && <python> -m bench311.record_library --sets D A B C F E --minutes 110

Seeds 401-499 only.  Output: output/library311 (see bench311/library.py and docs/library311.md)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT / "MLM3_Challenges"))
sys.path.insert(0, str(WT))

import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from mlm3 import zone_axis as za  # noqa: E402
from tem_twin3 import multiscale as ms  # noqa: E402
from tem_twin3.multiscale import fields as fl  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode  # noqa: E402
from autoscript_tem_microscope_client.structures import Point, StagePosition  # noqa: E402

from bench311.library import Recorder, DEFAULT_ROOT  # noqa: E402
from bench311 import twin as btwin  # noqa: E402

SPECIMENS = za.SAMPLES
LOG = WT / "output" / "library311" / "recording_log.jsonl"
DEADLINE = [None]


class OutOfTime(Exception):
    pass


def log(**kw):
    kw["t"] = time.time()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(kw, default=float) + "\n")
    print(json.dumps(kw, default=float)[:400], flush=True)


def check_budget():
    if DEADLINE[0] and time.time() > DEADLINE[0]:
        raise OutOfTime()
    if shutil.disk_usage("/data").free / 1e9 < 15:
        raise OutOfTime("disk")
    used = sum(f.stat().st_size for f in DEFAULT_ROOT.rglob("*") if f.is_file()) / 1e9 if DEFAULT_ROOT.exists() else 0
    if used > 2.9:
        raise OutOfTime("library budget")


# ------------------------------------------------------------------------------------------------ helpers
class Ctx:
    def __init__(self, m, specimen, seed):
        self.m, self.specimen, self.seed = m, specimen, seed
        self.cfg = m.service.autoscript.server.configuration
        self.sp = ms.build(specimen)
        self.particle = None
        self.target = None

    def J(self, k):
        return json.loads(self.cfg.get_value(k))

    def last(self):
        return (self.J("twin.mtruth") or {}).get("last") or {}


def set_mag(m, nominal):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / nominal)))


def set_cl(m, metres):
    cls = list(m.optics.camera_length.available_values)
    m.optics.camera_length.value = min(cls, key=lambda c: abs(math.log(c.nominal / metres)))


def prepare(c):
    za.prepare(c.m, c.specimen, c.seed)
    m = c.m
    m.specimen.stage.absolute_move(StagePosition(z=0.0))
    m.optics.focusing.tem.defocus = 0.0
    m.optics.deflectors.beam_tilt = Point(0.0, 0.0)
    m.optics.deflectors.image_shift = Point(0.0, 0.0)


def imaging(m):
    m.optics.projector_mode = ProjectorMode.IMAGING
    m.optics.beam_stopper.retract()
    m.optics.spot_size_index = 3
    m.optics.intensity = 0.75


def crystalline(p):
    return ms.material(p["material"]).kind == "crystal"


def centre_particle(c, material=None, exclude=(), min_d=5.0, mag=150000, search_nm=2000):
    """Truth-assisted: choose an isolated crystalline particle near the view and centre it (stage moves)."""
    m = c.m
    imaging(m)
    set_mag(m, mag)
    p = None
    for it in range(6):
        m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.05)
        L = c.last()
        cx, cy = L["centre_nm"]
        if p is None:
            t = c.sp.truth(cx - search_nm, cy - search_nm, cx + search_nm, cy + search_nm)
            allp = t.get("particles") or []
            cand = [q for q in allp if crystalline(q) and q["id"] not in exclude
                    and (material is None or q["material"] == material)
                    and (q.get("equivalent_diameter_nm") or 99) >= min_d]
            if not cand:
                return None
            near = sorted(cand, key=lambda q: math.hypot(q["x_nm"] - cx, q["y_nm"] - cy))[:12]

            def iso(q):
                return min([math.hypot(q["x_nm"] - o["x_nm"], q["y_nm"] - o["y_nm"]) for o in allp if o["id"] != q["id"]] or [1e9])
            p = max(near, key=iso)
        dx, dy = p["x_nm"] - cx, p["y_nm"] - cy
        if math.hypot(dx, dy) < 2.0:
            break
        m.specimen.stage.relative_move(StagePosition(x=dx * 1e-9 / 0.84, y=dy * 1e-9 / 0.84))
    c.particle = p
    return p


def fix_eucentric(c, offset_um=0.0):
    ez = c.J("twin.metrics")["eucentricZ_um"]
    c.m.specimen.stage.relative_move(StagePosition(z=(-ez + offset_um) * 1e-6))
    return c.J("twin.metrics")["eucentricZ_um"]


def orthonormal(R):
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    return U @ Vt


def zone_list(material, maxi=3):
    A = np.asarray(ms.material(material).structure.A, float)
    out = []
    for uvw in itertools.product(range(-maxi, maxi + 1), repeat=3):
        if any(uvw) and math.gcd(*[abs(v) for v in uvw]) == 1:
            d = A.T @ np.array(uvw, float)
            out.append((uvw, d / np.linalg.norm(d)))
    return out


def theta_to(R, dhat, a, b):
    beam = (fl.stage_rotation(a, b) @ orthonormal(R)).T @ np.array([0, 0, 1.0])
    return 1e3 * math.atan2(float(np.linalg.norm(np.cross(beam, dhat))), abs(float(beam @ dhat)))


def nearest_zone(R, material, a, b, maxi=3):
    best = (1e9, None)
    for uvw, d in zone_list(material, maxi):
        th = theta_to(R, d, a, b)
        if th < best[0]:
            best = (th, list(uvw))
    return best


def zone_tilt(R, material, a0, b0, maxi=2, amax=55.0, bmax=27.0):
    """Reachable zone axes (|index| <= maxi) and the stage tilts that put each exactly on the beam, nearest first."""
    Rt = orthonormal(R)
    out = []
    for uvw, d in zone_list(material, maxi):
        # R_s(a, b) = rot_y(b) rot_x(a) and R_s v = z  <=>  v = (-sin b, sin a cos b, cos a cos b)
        v = Rt @ d
        v = v / np.linalg.norm(v)
        b = -math.degrees(math.asin(max(-1.0, min(1.0, v[0]))))
        a = math.degrees(math.atan2(v[1], v[2]))
        if abs(a) <= amax and abs(b) <= bmax:
            assert np.linalg.norm(fl.stage_rotation(a, b) @ v - np.array([0, 0, 1.0])) < 1e-9
            out.append((math.hypot(a - a0, b - b0), list(uvw), a, b))
    out.sort(key=lambda r: r[0])
    return out


def tilt_to(m, a_deg, b_deg, pre=0.3):
    """Go below the target, take one positive step (it absorbs any reversal loss), then a second positive step
    onto the target (no reversal, so it lands where asked).  The readback is recorded anyway."""
    m.specimen.stage.absolute_move(StagePosition(a=math.radians(a_deg - pre), b=math.radians(b_deg - pre)))
    m.specimen.stage.absolute_move(StagePosition(a=math.radians(a_deg - 0.1), b=math.radians(b_deg - 0.1)))
    m.specimen.stage.absolute_move(StagePosition(a=math.radians(a_deg), b=math.radians(b_deg)))


def centre_disc(c, p, tol=2.0):
    """Truth-assisted: in diffraction, move the stage until the particle sits at the illuminated disc's centre."""
    m = c.m
    for _ in range(6):
        m.detectors.screen.insert()
        m.acquisition.acquire_camera_image("Flucam", 256, 0.05)
        m.detectors.screen.retract()
        L = c.last()
        dx, dy = p["x_nm"] - L["centre_nm"][0], p["y_nm"] - L["centre_nm"][1]
        if math.hypot(dx, dy) < tol:
            break
        m.specimen.stage.relative_move(StagePosition(x=dx * 1e-9 / 0.84, y=dy * 1e-9 / 0.84))
    return math.hypot(dx, dy)


def compensate_tau(c):
    """Truth-assisted: set the user beam tilt so that the hidden beam tilt (rotation centre) is cancelled."""
    m = c.m
    m.optics.deflectors.beam_tilt = Point(0.0, 0.0)
    base = c.J("twin.metrics")
    tx, ty = (base.get("fullsim") or {}).get("tilt_mrad") or (0, 0)
    best = (base["rotationCentre_mrad"], (0.0, 0.0))
    for sx, sy, swap in itertools.product((1, -1), (1, -1), (False, True)):
        vx, vy = (ty, tx) if swap else (tx, ty)
        bt = (sx * vx * 1e-3, sy * vy * 1e-3)
        m.optics.deflectors.beam_tilt = Point(*bt)
        rc = c.J("twin.metrics")["rotationCentre_mrad"]
        if rc < best[0]:
            best = (rc, bt)
    # one refinement step from the best
    m.optics.deflectors.beam_tilt = Point(*best[1])
    return best


# ------------------------------------------------------------------------------------------------ truth extras
def particles_in_field(c, meta):
    L = c.last()
    if L.get("kind") != "image":
        return {}
    cx, cy = L["centre_nm"]
    f = L["field_nm"]
    t = c.sp.truth(cx - 0.75 * f, cy - 0.75 * f, cx + 0.75 * f, cy + 0.75 * f)
    keep = ("id", "material", "shape", "x_nm", "y_nm", "size_nm", "equivalent_diameter_nm", "orientation_matrix",
            "euler_bunge_deg", "beam_direction_uvw")
    ps = [{k: p.get(k) for k in keep} for p in t.get("particles") or []]
    return {"view_centre_nm": [cx, cy], "field_nm": f, "particles": ps, "n_particles": len(ps)}


def diffraction_truth(c, meta):
    L = c.last()
    out = {"disc_radius_nm": L.get("radius_nm"), "disc_centre_nm": L.get("centre_nm"), "pattern_model": L.get("model"),
           "dynamical_pending": L.get("dynamical_pending"), "n_spots": L.get("spots")}
    a, b = meta["stage"]["a_deg"], meta["stage"]["b_deg"]
    if L.get("centre_nm"):
        cx, cy = L["centre_nm"]
        r = L.get("radius_nm") or 50
        t = c.sp.truth(cx - r - 60, cy - r - 60, cx + r + 60, cy + r + 60)
        inside = []
        for p in t.get("particles") or []:
            if crystalline(p) and math.hypot(p["x_nm"] - cx, p["y_nm"] - cy) <= r + 0.5 * (p.get("equivalent_diameter_nm") or 0):
                th, uvw = nearest_zone(p["orientation_matrix"], p["material"], a, b)
                inside.append({"id": p["id"], "material": p["material"], "x_nm": p["x_nm"], "y_nm": p["y_nm"],
                               "d_nm": p.get("equivalent_diameter_nm"), "orientation_matrix": p["orientation_matrix"],
                               "offset_from_disc_centre_nm": math.hypot(p["x_nm"] - cx, p["y_nm"] - cy),
                               "nearest_zone": uvw, "theta_nearest_mrad": th})
        out["particles_in_disc"] = inside
    if c.particle is not None and c.target is not None:
        p = c.particle
        d = dict(zone_list(p["material"], 3))[tuple(c.target["uvw"])]
        out["target"] = dict(c.target, particle_id=p["id"], material=p["material"],
                             theta_to_target_mrad=theta_to(p["orientation_matrix"], d, a, b),
                             offset_alpha_mrad=math.radians(a - c.target["a_deg"]) * 1e3,
                             offset_beta_mrad=math.radians(b - c.target["b_deg"]) * 1e3)
    return out


def walk_truth(c, meta):
    L = c.last()
    return {"view_centre_nm": L.get("centre_nm"), "field_nm": L.get("field_nm"),
            "particle": c.particle and {k: c.particle.get(k) for k in ("id", "material", "x_nm", "y_nm", "equivalent_diameter_nm")}}


# ------------------------------------------------------------------------------------------------ set D
D_PLAN = [("MgO_small_cubes", "MgO", 3), ("Au_on_holey_carbon", "Au", 3), ("MgO_cubes_on_lacey", "MgO", 2),
          ("Ag_nanoprisms", "Ag", 2), ("needles_on_holey", "ZnO", 2), ("FeOx_core_shell", "Fe2O3_hematite", 2),
          ("MgO_Au_ZnO_powder", "Au", 1), ("MgO_Au_ZnO_powder", "ZnO", 1), ("MgO_Au_ZnO_powder", "MgO", 1),
          ("nanotubes_on_lacey", "graphite", 1)]
FINE = [-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0]         # mrad
FINE_COMP = [-3.0, -1.5, 0.0, 1.5, 3.0]
COARSE = [-2.0, -1.0, 0.0, 1.0, 2.0]                   # deg


def find_intensity(c, r_target=50.0, rmin=25.0):
    """Truth-assisted: intensity whose illuminated disc radius is nearest r_target (>= rmin), via Flucam frames."""
    m = c.m
    best = None
    for I in np.arange(0.455, 0.5001, 0.0025):
        m.optics.intensity = float(I)
        m.detectors.screen.insert()
        m.acquisition.acquire_camera_image("Flucam", 256, 0.05)
        m.detectors.screen.retract()
        r = c.last().get("radius_nm") or 1e9
        if r >= rmin and (best is None or abs(r - r_target) < abs(best[1] - r_target)):
            best = (float(I), r)
    if best:
        m.optics.intensity = best[0]
    return best


def dose_setup(c, rec, spots=(9, 11), cls=(0.295, 0.38, 0.46)):
    """Find the first (spot, CL) whose BM-Ceta check frame is neither over-exposed nor a damage risk; returns
    (spot, cl, exposure, check)."""
    m = c.m
    for spot in spots:
        try:
            m.optics.spot_size_index = spot
        except Exception:
            continue
        for cl in cls:
            set_cl(m, cl)
            m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.002)     # minimal-dose probe frame
            f = c.J("twin.camlog")["frames"][-1]
            log(event="dose_probe", specimen=c.specimen, spot=spot, cl=cl, rate=f["peak_rate_e_per_native_px_s"],
                damage=f["damage_risk"])
            if not f["damage_risk"] and f["peak_rate_e_per_native_px_s"] < 0.7e5:
                rate = f["peak_rate_e_per_native_px_s"]
                exp = float(min(0.1, max(0.002, 1000.0 / max(rate, 1.0))))   # peak <= 1000 e per frame (40 % well)
                return spot, cl, exp, f
    return None


def record_D(m, seed0=401):
    seed = seed0
    for specimen, material, npart in D_PLAN:
        c = Ctx(m, specimen, seed)
        prepare(c)
        done = []
        for k in range(npart):
            check_budget()
            p = centre_particle(c, material=material, exclude=done, min_d=6.0 if material != "graphite" else 1.0)
            if p is None:
                log(event="D_no_particle", specimen=specimen, material=material)
                break
            done.append(p["id"])
            fix_eucentric(c)
            pos = m.specimen.stage.position
            a0, b0 = math.degrees(pos.a), math.degrees(pos.b)
            zt = zone_tilt(p["orientation_matrix"], material, a0, b0)
            if not zt:
                log(event="D_no_zone", specimen=specimen, particle=p["id"])
                continue
            dist, uvw, az, bz = zt[0]
            c.target = {"uvw": uvw, "a_deg": az, "b_deg": bz}
            # tilt near the zone in imaging, re-centre (the particle walks a little), then diffraction
            tilt_to(m, az, bz)
            m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.05)
            L = c.last()
            dx, dy = p["x_nm"] - L["centre_nm"][0], p["y_nm"] - L["centre_nm"][1]
            if math.hypot(dx, dy) > 3:
                m.specimen.stage.relative_move(StagePosition(x=dx * 1e-9 / 0.84, y=dy * 1e-9 / 0.84))
            m.optics.projector_mode = ProjectorMode.DIFFRACTION
            set_cl(m, 0.295)
            m.optics.spot_size_index = 9
            fi = find_intensity(c)
            off = centre_disc(c, p)
            m.optics.beam_stopper.insert()
            rec = Recorder(m, "D", specimen, seed, truth_fn=lambda r, meta, c=c: diffraction_truth(c, meta))
            ds = dose_setup(c, rec)
            log(event="D_particle", specimen=specimen, seed=seed, particle=p["id"], material=material,
                d=p.get("equivalent_diameter_nm"), zone=uvw, a=az, b=bz, tilt_dist=dist, intensity=fi, disc_offset_nm=off, dose=ds and ds[:3])
            if ds is None:
                log(event="D_no_safe_dose", specimen=specimen)
                imaging(m)
                continue
            spot, cl, exp, _ = ds
            pid = p["id"]
            rec.grab("Flucam", 256, 0.05, "p%d_dosecheck" % k, extra={"series": "dosecheck", "particle_index": k})
            series = [("fine_raw", FINE, False), ("fine_taucomp", FINE_COMP, True)]
            for sname, offs, comp in series:
                if comp:
                    rc, bt = compensate_tau(c)
                    log(event="tau_comp", specimen=specimen, residual_mrad=rc, beam_tilt_rad=bt)
                for db in offs:
                    for da in offs:
                        check_budget()
                        tilt_to(m, az + math.degrees(da * 1e-3), bz + math.degrees(db * 1e-3))
                        rec.grab("BM-Ceta", 512, exp, "p%d_%s_a%+.1f_b%+.1f" % (k, sname, da, db),
                                 extra={"series": sname, "particle_index": k, "particle_id": pid,
                                        "cmd_offset_alpha_mrad": da, "cmd_offset_beta_mrad": db, "tau_compensated": comp})
                        if da == 0 and db == 0:
                            rec.grab("BM-Ceta", 1024, exp, "p%d_%s_onzone_1024" % (k, sname),
                                     extra={"series": sname + "_1024", "particle_index": k, "particle_id": pid,
                                            "cmd_offset_alpha_mrad": 0, "cmd_offset_beta_mrad": 0, "tau_compensated": comp})
                m.optics.deflectors.beam_tilt = Point(0.0, 0.0)
            for db in COARSE:
                for da in COARSE:
                    check_budget()
                    tilt_to(m, az + da, bz + db)
                    rec.grab("BM-Ceta", 512, exp, "p%d_coarse_a%+.0f_b%+.0f" % (k, da, db),
                             extra={"series": "coarse", "particle_index": k, "particle_id": pid,
                                    "cmd_offset_alpha_deg": da, "cmd_offset_beta_deg": db, "tau_compensated": False})
            m.optics.beam_stopper.retract()
            imaging(m)
            tilt_to(m, a0, b0)
            c.target = None
        seed += 1


# ------------------------------------------------------------------------------------------------ set A
A_MAGS = [(8300, 1024, 0.05), (21500, 1024, 0.1), (59000, 1024, 0.1), (150000, 512, 0.1)]


A_SEEDS = (411, 412, 413)


def record_A(m, seeds=None):
    seeds = seeds or A_SEEDS
    for seed in seeds:
        for specimen in SPECIMENS:
            check_budget()
            c = Ctx(m, specimen, seed)
            prepare(c)
            rec = Recorder(m, "A", specimen, seed, truth_fn=lambda r, meta, c=c: particles_in_field(c, meta))
            for variant in ("as_prepared", "eucentric"):
                if variant == "eucentric":
                    fix_eucentric(c)
                for mag, size, exp in A_MAGS:
                    set_mag(m, mag)
                    rec.grab("BM-Ceta", size, exp, "%s_%dk" % (variant, mag // 1000), classmap=256,
                             extra={"series": variant, "height_corrected": variant == "eucentric"})


# ------------------------------------------------------------------------------------------------ set B
B_ZE = [-2.0, -0.5, 0.5, 2.0]
B_SPECIMENS = None   # None: all 8
B_STEPS = [0.25, 0.5, 1.0]


def record_B(m, seed=421):
    for specimen in (B_SPECIMENS or SPECIMENS):
        check_budget()
        c = Ctx(m, specimen, seed)
        prepare(c)
        if centre_particle(c, min_d=1.0) is None:
            log(event="B_no_particle", specimen=specimen)
            continue
        fix_eucentric(c)
        pos = m.specimen.stage.position
        a0, b0 = math.degrees(pos.a), math.degrees(pos.b)
        rec = Recorder(m, "B", specimen, seed, truth_fn=lambda r, meta, c=c: walk_truth(c, meta))
        set_mag(m, 150000)
        for ze in B_ZE:
            fix_eucentric(c, ze)
            tilt_to(m, a0, b0)
            rec.grab("BM-Ceta", 512, 0.1, "z%+.1f_base" % ze, extra={"series": "walk", "zE_um_set": ze, "step": "base"})
            for ax in ("a", "b"):
                for s in B_STEPS:
                    check_budget()
                    m.specimen.stage.absolute_move(StagePosition(**{ax: math.radians((a0 if ax == "a" else b0) + s)}))
                    rec.grab("BM-Ceta", 512, 0.1, "z%+.1f_%s%+.2f" % (ze, ax, s),
                             extra={"series": "walk", "zE_um_set": ze, "axis": ax, "cmd_step_deg": s})
                tilt_to(m, a0, b0)
                rec.grab("BM-Ceta", 512, 0.1, "z%+.1f_%s_return" % (ze, ax),
                         extra={"series": "walk", "zE_um_set": ze, "axis": ax, "step": "return"})


# ------------------------------------------------------------------------------------------------ set C
C_DF = [-3000, -1500, -700, -300, -150, -60, 0, 60, 150, 300, 700, 1500]
C_MAGS = [(150000, 1024, 0.1), (320000, 1024, 0.2)]
C_SPECIMENS = None


def set_true_defocus(c, target_nm):
    met = c.J("twin.metrics")
    cur = c.m.optics.focusing.tem.defocus
    c.m.optics.focusing.tem.defocus = cur + (target_nm - met["defocus_nm"]) * 1e-9
    return c.J("twin.metrics")["defocus_nm"]


def record_C(m, seed=431):
    for specimen in (C_SPECIMENS or SPECIMENS):
        c = Ctx(m, specimen, seed)
        prepare(c)
        if centre_particle(c, min_d=1.0) is None:
            log(event="C_no_particle", specimen=specimen)
            continue
        fix_eucentric(c)
        rec = Recorder(m, "C", specimen, seed, truth_fn=lambda r, meta, c=c: particles_in_field(c, meta))
        for mag, size, exp in C_MAGS:
            set_mag(m, mag)
            for df in C_DF:
                check_budget()
                got = set_true_defocus(c, df)
                rec.grab("BM-Ceta", size, exp, "%dk_df%+d" % (mag // 1000, df),
                         extra={"series": "focus", "target_true_defocus_nm": df, "set_true_defocus_nm": got})
        m.optics.focusing.tem.defocus = 0.0


# ------------------------------------------------------------------------------------------------ set F
def record_F(m, seed=441):
    for i, specimen in enumerate(SPECIMENS):
        check_budget()
        c = Ctx(m, specimen, seed)
        prepare(c)
        p = centre_particle(c, min_d=5.0)
        if p is None:
            log(event="F_no_particle", specimen=specimen)
            continue
        fix_eucentric(c)
        pos = m.specimen.stage.position
        a0, b0 = math.degrees(pos.a), math.degrees(pos.b)
        zt = zone_tilt(p["orientation_matrix"], p["material"], a0, b0)
        rec = Recorder(m, "F", specimen, seed, truth_fn=lambda r, meta, c=c: particles_in_field(c, meta))
        variants = [("onzone", 0.0)] + ([("off5mrad", 5.0)] if i % 2 == 0 else [])
        for name, off in variants:
            check_budget()
            if zt:
                _, uvw, az, bz = zt[0]
                tilt_to(m, az + math.degrees(off * 1e-3), bz)
            # re-centre at 150 kx (walk is small at the eucentric height), then 660 kx at Scherzer
            set_mag(m, 150000)
            m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.05)
            L = c.last()
            dx, dy = p["x_nm"] - L["centre_nm"][0], p["y_nm"] - L["centre_nm"][1]
            m.specimen.stage.relative_move(StagePosition(x=dx * 1e-9 / 0.84, y=dy * 1e-9 / 0.84))
            set_mag(m, 660000)
            sch = c.J("twin.metrics")["scherzer_nm"]
            set_true_defocus(c, sch)
            rec.grab("BM-Ceta", 512, 0.2, "%s_scherzer" % name,
                     extra={"series": "hrtem", "zone": zt[0][1] if zt else None, "cmd_offset_alpha_mrad": off,
                            "target_true_defocus_nm": sch})
        m.optics.focusing.tem.defocus = 0.0


# ------------------------------------------------------------------------------------------------ set E
def record_E(m, seed=451):
    specimen = "MgO_small_cubes"
    c = Ctx(m, specimen, seed)
    prepare(c)
    p = centre_particle(c, material="MgO", min_d=10)
    fix_eucentric(c)
    pos = m.specimen.stage.position
    a0, b0 = math.degrees(pos.a), math.degrees(pos.b)
    zt = zone_tilt(p["orientation_matrix"], "MgO", a0, b0)
    _, uvw, az, bz = zt[0]
    c.target = {"uvw": uvw, "a_deg": az, "b_deg": bz}
    tilt_to(m, az, bz)
    m.optics.projector_mode = ProjectorMode.DIFFRACTION
    set_cl(m, 0.38)
    m.optics.spot_size_index = 9
    fi = find_intensity(c, r_target=14.0, rmin=0.0)
    centre_disc(c, p)
    m.optics.beam_stopper.insert()
    rec = Recorder(m, "E", specimen, seed, truth_fn=lambda r, meta, c=c: diffraction_truth(c, meta))
    log(event="E_setup", intensity=fi)
    for da in (-3.0, 0.0, 3.0):
        for db in (-3.0, 0.0, 3.0):
            check_budget()
            tilt_to(m, az + math.degrees(da * 1e-3), bz + math.degrees(db * 1e-3))
            rec.grab("BM-Ceta", 512, 0.01, "a%+.0f_b%+.0f_first" % (da, db), extra={"series": "pair", "kind": "first",
                     "cmd_offset_alpha_mrad": da, "cmd_offset_beta_mrad": db})
            t0 = time.time()
            while time.time() - t0 < 60:
                st = c.J("twin.diffraction")
                if not st["busy"] and not st["queued"]:
                    break
                time.sleep(0.2)
            rec.grab("BM-Ceta", 512, 0.01, "a%+.0f_b%+.0f_repeat" % (da, db), extra={"series": "pair", "kind": "repeat",
                     "cmd_offset_alpha_mrad": da, "cmd_offset_beta_mrad": db})
    m.optics.beam_stopper.retract()
    imaging(m)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["D", "A", "B", "C", "F", "E"])
    ap.add_argument("--minutes", type=float, default=110)
    ap.add_argument("--quick", action="store_true", help="shortened A/B/C (2 seeds; 4 specimens, fewer steps)")
    a = ap.parse_args(argv)
    if a.quick:
        global A_SEEDS, B_ZE, B_SPECIMENS, C_DF, C_MAGS, C_SPECIMENS
        A_SEEDS = (411, 412)
        B_ZE = [-2.0, 1.0]
        B_SPECIMENS = ["MgO_small_cubes", "Au_on_holey_carbon", "needles_on_holey", "Ag_nanoprisms"]
        C_DF = [-2000, -700, -300, -150, -60, 0, 150, 500]
        C_MAGS = [(150000, 1024, 0.1), (320000, 1024, 0.2)]
        C_SPECIMENS = ["MgO_small_cubes", "Au_on_holey_carbon", "FeOx_core_shell", "MgO_Au_ZnO_powder"]
    DEADLINE[0] = time.time() + 60 * a.minutes
    m = za.connect(host=btwin.HOST, port=btwin.PORT)        # port from BENCH311_PORT (default 7524)
    fns = {"D": record_D, "A": record_A, "B": record_B, "C": record_C, "F": record_F, "E": record_E}
    for s in a.sets:
        t0 = time.time()
        log(event="set_start", set=s)
        try:
            fns[s](m)
            log(event="set_end", set=s, seconds=time.time() - t0)
        except OutOfTime as ex:
            log(event="out_of_budget", set=s, why=str(ex), seconds=time.time() - t0)
            break
        except Exception as ex:
            log(event="set_failed", set=s, error=repr(ex), tb=traceback.format_exc()[-2000:], seconds=time.time() - t0)
            try:
                imaging(m)
            except Exception:
                pass


if __name__ == "__main__":
    main()
