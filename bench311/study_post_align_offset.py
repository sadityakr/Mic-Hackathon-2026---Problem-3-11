"""Offline study for the SCORER WORKAROUND ``post_align_offset_mrad`` (no live twin; twin code imported offline only).

    cd MLM3_Challenges && EDMORE=/data/aditya/Projects/other/EDMORE-upstream \
        <python> ../bench311/study_post_align_offset.py [--n 4000] [--specimens]

Question: the official scorer reads ``acos(min(1, |d . beam| / |d|))`` with a beam vector built from the truth
rotation rounded to 5 decimals and NOT normalised, and scores ``max(0, 1 - (mis or 1e9) / 10)``. How does the official
reading behave when the stage is a TRUE offset of 0..5 mrad away from the zone, and does the direction of the offset
(alpha, beta, both, sign) matter?

Method: random crystal orientations (uniform on SO(3)), a random start tilt as the scorer's ``prepare`` draws it, the
nearest reachable zone with |u|,|v|,|w| <= 3 put EXACTLY on the beam with the true (unrounded) matrix, then a stage
offset. The official angle is computed with a vectorised replica of ``zone_misorientation`` that is checked against
the scorer's own function on a subsample. ``--specimens`` repeats it on the particles of the twin's own specimens.
"""
import argparse
import itertools
import math
import sys

import numpy as np

sys.path.insert(0, ".")
from mlm3 import zone_axis as za  # noqa: E402
from tem_twin3 import multiscale as ms  # noqa: E402
from tem_twin3.multiscale import fields as fl  # noqa: E402

Z = np.array([0.0, 0.0, 1.0])
UVW = np.array([u for u in itertools.product(range(-3, 4), repeat=3)
                if any(u) and math.gcd(*[abs(v) for v in u]) == 1], float)


def official(Rc_round, D, a, b):
    """Vectorised replica of mlm3.zone_axis.zone_misorientation -> mrad (D: zone directions, rows, not normalised)."""
    beam = (fl.stage_rotation(a, b) @ Rc_round).T @ Z
    c = np.minimum(1.0, np.abs(D @ beam) / np.linalg.norm(D, axis=1))
    return float(np.arccos(c).min() * 1e3)


def true_angle(Rc, Dn, a, b):
    beam = (fl.stage_rotation(a, b) @ Rc).T @ Z
    return float(np.arccos(np.minimum(1.0, np.abs(Dn @ beam))).min() * 1e3)


def tilts_for(v):
    """(alpha, beta) deg that put specimen-frame unit direction v on +z for R = rot_y(beta) @ rot_x(alpha)."""
    return math.degrees(math.atan2(v[1], v[2])), -math.degrees(math.asin(max(-1.0, min(1.0, v[0]))))


def nearest_zone_tilts(Rc, Dn, a0, b0):
    """Tilts of the reachable zone nearest (in tilt space) to the start tilt, or None."""
    best = None
    for d in Dn:
        a, b = tilts_for(Rc @ d)
        if abs(a) <= 69 and abs(b) <= 29:
            q = math.hypot(a - a0, b - b0)
            if best is None or q < best[0]:
                best = (q, a, b)
    return None if best is None else best[1:]


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


DIRS = {"alpha+": (1, 0), "alpha-": (-1, 0), "beta+": (0, 1), "beta-": (0, -1),
        "both++": (1, 1), "both+-": (1, -1)}
OFFS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)


def factor(mis):
    return max(0.0, 1 - (mis or 1e9) / 10.0)           # the scorer's orientation factor, verbatim


def study(cases, D, Dn, structure, label, residual_mrad=0.0, seed=1, check=40):
    """cases: list of (Rc_true, a_zone, b_zone). Prints one table: rows = offset, columns = direction."""
    rng = np.random.default_rng(seed)
    res = {(o, k): [] for o in OFFS for k in DIRS}
    eps, n_check = [], 0
    for i, (Rc, az, bz) in enumerate(cases):
        Rr = Rc.round(5)
        ra, rb = (rng.normal(size=2) * residual_mrad / math.sqrt(2)) if residual_mrad else (0.0, 0.0)
        az, bz = az + math.degrees(ra * 1e-3), bz + math.degrees(rb * 1e-3)
        eps.append(np.linalg.norm((fl.stage_rotation(az, bz) @ Rr).T @ Z) - 1)
        for o in OFFS:
            for k, (sa, sb) in DIRS.items():
                n = math.hypot(sa, sb)
                a = az + math.degrees(o * 1e-3) * sa / n
                b = bz + math.degrees(o * 1e-3) * sb / n
                m = official(Rr, D, a, b)
                if i < check and k == "alpha+":                 # the replica must equal the scorer's own function
                    m0, _ = za.zone_misorientation(Rr, structure, a, b)
                    assert abs(m0 - m) < 1e-6, (m0, m)
                    n_check += 1
                res[(o, k)].append((m, true_angle(Rc, Dn, a, b)))
    eps = np.array(eps)
    print("\n== %s: %d crystals, alignment residual %.2f mrad rms; replica == scorer on %d checks" % (
        label, len(cases), residual_mrad, n_check))
    print("|beam|-1: %.0f %% positive (zero-reading zone), median radius sqrt(2 eps) %.2f mrad, p90 %.2f, max %.2f"
          % (100 * np.mean(eps > 0), np.median(np.sqrt(2 * eps[eps > 0])) * 1e3 if np.any(eps > 0) else 0,
             np.percentile(np.sqrt(2 * eps[eps > 0]), 90) * 1e3 if np.any(eps > 0) else 0,
             np.sqrt(2 * max(eps.max(), 0)) * 1e3))
    print("offset   " + "".join("%-22s" % k for k in DIRS))
    print("mrad     " + "".join("%-22s" % "P(0) mean-f med-mrad" for _ in DIRS))
    for o in OFFS:
        row = "%-8.2f " % o
        for k in DIRS:
            m = np.array([x[0] for x in res[(o, k)]])
            row += "%-22s" % ("%4.2f %5.3f %5.2f" % (np.mean(m == 0.0), np.mean([factor(x) for x in m]), np.median(m)))
        print(row)
    o_all = {o: np.mean([factor(x[0]) for k in DIRS for x in res[(o, k)]]) for o in OFFS}
    t_all = {o: np.mean([max(0.0, 1 - x[1] / 10) for k in DIRS for x in res[(o, k)]]) for o in OFFS}
    print("all directions: official mean factor  " + "  ".join("%g:%.3f" % (o, v) for o, v in o_all.items()))
    print("all directions: TRUE-angle factor     " + "  ".join("%g:%.3f" % (o, v) for o, v in t_all.items()))
    return o_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--specimens", action="store_true", help="also the particles of the twin's own specimens")
    a = ap.parse_args()
    st = ms.material("MgO").structure
    D = UVW @ np.asarray(st.A, float)                     # rows: A.T @ uvw
    Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    cases = []
    while len(cases) < a.n:
        Rc = random_rotation(rng)
        a0 = rng.uniform(2, 6) * rng.choice([-1, 1])
        b0 = rng.uniform(1, 4) * rng.choice([-1, 1])
        t = nearest_zone_tilts(Rc, Dn, a0, b0)
        if t is not None:
            cases.append((Rc, t[0], t[1]))
    for resid in (0.0, 0.3, 1.0):
        study(cases, D, Dn, st, "random orientations (MgO lattice)", resid)
    if a.specimens:
        for sample in za.SAMPLES:
            try:
                sp = ms.build(sample)
                t = sp.truth(-3000, -3000, 3000, 3000)
                cs = []
                for p in (t.get("particles") or [])[:4000]:
                    mat = ms.material(p["material"])
                    if mat.kind != "crystal":
                        continue
                    # only the rounded matrix is published; re-orthonormalise it as the "true" orientation
                    U, _, Vt = np.linalg.svd(np.asarray(p["orientation_matrix"], float))
                    Rc = U @ Vt
                    Ds = UVW @ np.asarray(mat.structure.A, float)
                    Dsn = Ds / np.linalg.norm(Ds, axis=1, keepdims=True)
                    tt = nearest_zone_tilts(Rc, Dsn, 0.0, 0.0)
                    if tt is not None:
                        cs.append((np.asarray(p["orientation_matrix"], float), Rc, tt, Ds, mat.structure))
                if not cs:
                    print("\n== %s: no crystalline particles" % sample)
                    continue
                # per specimen: official factor against offset, the PUBLISHED rounded matrix used as is
                out = {}
                for o in OFFS:
                    f, z = [], []
                    for Rr, Rc, (az, bz), Ds, _ in cs[:600]:
                        for sa, sb in DIRS.values():
                            n = math.hypot(sa, sb)
                            m = official(Rr, Ds, az + math.degrees(o * 1e-3) * sa / n, bz + math.degrees(o * 1e-3) * sb / n)
                            f.append(factor(m)); z.append(m == 0.0)
                    out[o] = (np.mean(f), np.mean(z))
                print("\n== specimen %s: %d crystals; offset: mean official factor (P zero)" % (sample, min(len(cs), 600)))
                print("  " + "  ".join("%g: %.3f (%.2f)" % (o, v[0], v[1]) for o, v in out.items()))
            except Exception as ex:
                print("\n== %s: skipped (%r)" % (sample, ex))


if __name__ == "__main__":
    main()
