"""Orientation (R_c) and thickness estimation from extracted nano-beam diffraction spots, and the stage tilt to the
nearest low-index zone axis (challenge 3.11).  Offline; uses diffraction_model.py.

Input pattern = dict(alpha=deg, beta=deg, pos=(n,2) mrad relative to the transmitted beam (x right, y up),
                     I=(n,) counts (or any scale), tau=(0,0) beam tilt mrad optional).

Method
 (a) coarse: grid over beam direction in the crystal (Fibonacci sphere, reduced by the Laue-group proper rotations) x
     in-plane angle; score = sum_j sqrt(I_j) * max_g [ gauss(position) * gauss(excitation error) ], then the best K
     candidates go to (b).
 (b) refine: least squares (LM/TRF) on rotation vector (3) + log thickness; residuals = Hellinger/Poisson
     2(sqrt(o_j) - k sqrt(P_j)) per observed spot (P_j = model intensity assigned to it), 2 k sqrt(p) for model spots with
     no observed counterpart, plus a position term; scale k per pattern analytic.  Several patterns share R_c and T.
 (c) zone_tilts(): closed-form (alpha, beta) bringing each [uvw] (|u|,|v|,|w| <= 3) onto the beam, filtered to
     alpha +-70, beta +-30 deg, sorted by tilt angle.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
from scipy.optimize import least_squares

try:
    from . import diffraction_model as dm
except ImportError:                                   # run as a script / from the tests dir
    import diffraction_model as dm

ALPHA_LIM, BETA_LIM, MAX_INDEX = 70.0, 30.0, 3


# ------------------------------------------------------------------ helpers
def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = math.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def align_to_z(b):
    """Rotation matrices (n,3,3) taking unit vectors b (n,3) to z."""
    b = np.atleast_2d(b)
    out = np.empty((len(b), 3, 3))
    for k, v in enumerate(b):
        a = np.cross(v, [0, 0, 1.0])
        sn = np.linalg.norm(a)
        if sn < 1e-12:
            out[k] = np.eye(3) if v[2] > 0 else np.diag([1.0, -1, -1])
            continue
        a /= sn
        out[k] = dm.expm_so3(a * math.atan2(sn, v[2]))
    return out


def symmetry_reduce(pts, ops):
    """Keep one point of each orbit of the proper-rotation group ops."""
    w = np.array([0.5772, 0.3141, 0.7071])
    h = pts @ w
    best = h.copy()
    for Q in ops:
        best = np.maximum(best, (pts @ Q.T) @ w)
    return pts[h >= best - 1e-9]


def orientation_distance(Ra, Rb, ops=None):
    """Smallest rotation angle (mrad) between two crystal->specimen orientations modulo crystal symmetry ops."""
    ops = np.eye(3)[None] if ops is None else ops
    return min(dm.rotation_angle(Rb.T @ Ra @ Q) for Q in ops) * 1e3


def beam_error(Ra, Rb, ops, alpha=0.0, beta=0.0):
    """Angle (mrad) between the beam directions (in the crystal frame) of two orientations, modulo symmetry."""
    Rs = dm.stage_rotation(alpha, beta)
    ba = (Rs @ Ra).T @ np.array([0, 0, 1.0])
    bb = (Rs @ Rb).T @ np.array([0, 0, 1.0])
    return min(math.acos(min(1.0, float(ba @ (Q @ bb)))) for Q in ops) * 1e3


def _norm_patterns(patterns, counts=None):
    out = []
    for p in patterns:
        pos = np.asarray(p["pos"], float).reshape(-1, 2)
        I = np.asarray(p["I"], float).ravel()
        if counts is not None and I.sum() > 0:
            I = I * (counts / I.sum())
        out.append({"alpha": float(p.get("alpha", 0.0)), "beta": float(p.get("beta", 0.0)), "pos": pos, "I": I,
                    "tau": tuple(p.get("tau", (0.0, 0.0))), "beam_origin": p.get("beam_origin")})
    return out


# ------------------------------------------------------------------ (a) coarse search
def coarse_candidates(phase, pat, kv=300.0, sphere_step_deg=2.5, psi_step_deg=3.0, sigma_mrad=1.0, s0=0.12, top=40,
                      chunk=4000, others=(), lam_un=0.5, T_ref=10.0, dedupe_mrad=None, cand_override=None):
    """Candidate beam-frame rotations (crystal -> beam) of the reference pattern `pat`, best first: list of (score, R).
    others = [(pattern, Rrel)] further patterns with Rrel = Rs_p Rs_ref^T (reference beam frame -> pattern beam frame), scored
    jointly (a candidate is one crystal orientation, so all patterns must agree).  Per pattern the score is
    sum_j sqrt(I_j) max_g[position x excitation match]  -  lam_un * (fraction of the predicted two-beam strength of reflections
    inside the field of view that have no observed spot nearby)."""
    lam = dm.wavelength_nm(kv)
    sig = dm.sigma_rad_per_Vnm(kv)
    plist = [(pat, np.eye(3))] + [(p, np.asarray(R)) for p, R in others]
    cand_n = int(4 * math.pi / math.radians(sphere_step_deg) ** 2)
    pts = symmetry_reduce(fibonacci_sphere(cand_n), phase.ops)
    Ral = align_to_z(pts)
    psis = np.radians(np.arange(0, 360, psi_step_deg))
    Rz = np.array([dm.rot_z(p) for p in psis])
    cand = np.einsum("psij,pjk->psik", np.broadcast_to(Rz[None], (len(Ral),) + Rz.shape), Ral).reshape(-1, 3, 3)
    if cand_override is not None:                       # crystal -> (reference) beam rotations given by a prior
        cand = np.asarray(cand_override)
    scores = np.zeros(len(cand))
    c2 = 2 * sigma_mrad ** 2
    q_all = sig * phase.absV / math.pi
    for p, Rrel in plist:
        pos, I = p["pos"], p["I"]
        if len(I) == 0:
            continue
        o = np.sqrt(np.clip(I, 0, None))
        o = o / (o.sum() + 1e-30)
        rmax = np.linalg.norm(pos, axis=1).max() / (lam * 1e3) * 1.15 + 1.0
        sel = np.nonzero(phase.g <= rmax)[0]
        G32 = phase.G[sel].astype(np.float32)
        g2 = (phase.g[sel] ** 2).astype(np.float32)
        q = q_all[sel].astype(np.float32)
        pos32, o32 = pos.astype(np.float32), o.astype(np.float32)
        Rr = Rrel.astype(np.float32)
        for a in range(0, len(cand), chunk):
            Rc = np.einsum("ij,njk->nik", Rr, cand[a:a + chunk].astype(np.float32))
            Gb = np.einsum("gk,nik->ngi", G32, Rc)
            tau = np.asarray(p.get("tau",(0.,0.)),np.float32)*.001
            s = -(Gb[:, :, 2] + np.float32(0.5 * lam) * g2[None]
                  + Gb[:,:,0]*tau[0] + Gb[:,:,1]*tau[1])
            w = np.exp(-s * s / np.float32(2 * s0 * s0))
            ni, gi = np.nonzero(w > 2e-3)
            pp = Gb[ni, gi, :2] * np.float32(lam * 1e3)
            d2 = ((pp[:, None, :] - pos32[None]) ** 2).sum(-1)
            pm = np.exp(-d2 / np.float32(c2))
            v = w[ni, gi][:, None] * pm
            m = np.zeros((len(Rc), len(o32)), np.float32)
            np.maximum.at(m, ni, v)
            sc = m @ o32
            if lam_un > 0:
                sg = s[ni, gi]
                qq = q[gi]
                A = np.minimum(qq * qq / (sg * sg + qq * qq), (math.pi * qq * T_ref) ** 2)
                A = np.where(np.abs(pp).max(1) < rmax * lam * 1e3, A, 0.0)
                un = np.zeros(len(Rc), np.float32)
                tot = np.zeros(len(Rc), np.float32)
                np.add.at(tot, ni, A)
                np.add.at(un, ni, A * (1 - pm.max(1)))
                sc = sc - lam_un * un / (tot + 0.05)
            scores[a:a + chunk] += sc
    k = np.argsort(-scores)[:top]
    return [(float(scores[i]), cand[i]) for i in k]



# ------------------------------------------------------------------ morphology priors
PRIORS = {"facet001": ((0, 0, 1), "z"), "flat111": ((1, 1, 1), "z"), "needle_c_inplane": ((0, 0, 1), "x")}


def _align(a, t):
    a = np.asarray(a, float) / np.linalg.norm(a)
    t = np.asarray(t, float)
    ax = np.cross(a, t)
    sn = np.linalg.norm(ax)
    if sn < 1e-12:
        return np.eye(3) if a @ t > 0 else dm.rot_x(math.pi)
    return dm.expm_so3(ax / sn * math.atan2(sn, a @ t))


def prior_candidates(phase, prior, tilt_max_deg=8.0, tilt_step_deg=2.5, phi_step_deg=3.0):
    """Crystal -> specimen rotations allowed by a morphology prior (the specimen z is the beam at zero stage tilt):
    facet001: crystal <001> along z (cube on its face), flat111: <111> along z, needle_c_inplane: the c axis (third lattice
    vector) lies in the specimen plane (free in-plane direction phi and spin chi about c), each with a small tilt
    (|w| <= tilt_max_deg) of that axis.  R_c = Rtilt @ Rz(phi) @ [Rx(chi)] @ B with B taking the axis to z (or x)."""
    uvw, kind = PRIORS[prior]
    a = np.asarray(uvw, float) @ phase.A
    B = _align(a, (0, 0, 1) if kind == "z" else (1, 0, 0))
    ts = np.arange(-tilt_max_deg, tilt_max_deg + 1e-9, tilt_step_deg)
    tilts = [(x, y) for x in ts for y in ts if x * x + y * y <= tilt_max_deg ** 2]
    Rt = np.array([dm.expm_so3(np.radians([x, y, 0.0])) for x, y in tilts])
    phis = np.radians(np.arange(0, 360, phi_step_deg))
    Rzs = np.array([dm.rot_z(p) for p in phis])
    if kind == "z":
        base = Rzs @ B
    else:
        chis = np.radians(np.arange(0, 360, phi_step_deg))
        base = np.array([Rz @ dm.rot_x(c) @ B for Rz in Rzs for c in chis])
    return np.einsum("tij,bjk->tbik", Rt, base).reshape(-1, 3, 3)


def geometric_refine_joint(phase, pats, Rc0, kv=300.0, tol=2.5, anneal=(0.3, 0.15, 0.08), sigma_pos=0.3, nfev=25):
    """Position + soft excitation-error refinement of R_c on ALL patterns jointly (wide basin ~ s_w / g).  Each observed spot
    is assigned to the model reflection with the best position x excitation score; the residuals are position/sigma_pos and
    s/s_w weighted by sqrt(relative intensity).  s_w is annealed.  Returns (R_c, cost, n_unmatched_weight)."""
    lam = dm.wavelength_nm(kv)
    G, g2 = phase.G, phase.g ** 2
    Rc = np.asarray(Rc0).copy()
    Rs = [dm.stage_rotation(p["alpha"], p["beta"]) for p in pats]
    W = [np.sqrt(p["I"] / (p["I"].max() + 1e-30)) if len(p["I"]) else p["I"] for p in pats]
    cost = 0.0
    for sw in anneal:
        asg = []
        for p, R in zip(pats, Rs):
            if len(p["I"]) == 0:
                asg.append(np.zeros(0, int))
                continue
            Gb = G @ (R @ Rc).T
            tau = p["tau"]
            s = -(Gb[:, 2] + tau[0] * 1e-3 * Gb[:, 0] + tau[1] * 1e-3 * Gb[:, 1] + 0.5 * lam * g2)
            d2 = ((Gb[:, None, :2] * lam * 1e3 - p["pos"][None]) ** 2).sum(-1)
            sc = np.exp(-s[:, None] ** 2 / (2 * (2 * sw) ** 2)) * np.exp(-d2 / (2 * tol ** 2))
            asg.append(sc.argmax(0))

        def fun(x, Rc=Rc):
            Rn = dm.expm_so3(x * 1e-3) @ Rc
            out = []
            for p, R, a_, w in zip(pats, Rs, asg, W):
                if len(a_) == 0:
                    continue
                Gn = G[a_] @ (R @ Rn).T
                tau = p["tau"]
                sn = -(Gn[:, 2] + tau[0] * 1e-3 * Gn[:, 0] + tau[1] * 1e-3 * Gn[:, 1] + 0.5 * lam * g2[a_])
                out += [((Gn[:, :2] * lam * 1e3 - p["pos"]) / sigma_pos * w[:, None]).ravel(), sn / sw * w]
            return np.concatenate(out)
        sol = least_squares(fun, np.zeros(3), method="lm", max_nfev=nfev)
        Rc = dm.expm_so3(sol.x * 1e-3) @ Rc
        cost = float(sol.cost)
    return Rc, cost


# ------------------------------------------------------------------ (b) refinement
class _Problem:
    def __init__(self, phase, pats, kv, shape, tol, sigma_pos, tau_fit=False, n_cols=8):
        self.ph, self.pats, self.kv, self.shape, self.tol, self.sp, self.n_cols = phase, pats, kv, shape, tol, sigma_pos, n_cols
        self.nG = len(phase)

    def unpack(self, x, Rc0):
        return dm.expm_so3(np.asarray(x[:3]) * 1e-3) @ Rc0, math.exp(x[3])

    def residual(self, x, Rc0, detail=False):
        Rc, T = self.unpack(x, Rc0)
        cols = dm.thickness_columns(T, self.shape, self.n_cols)
        res = []
        scales = []
        for p in self.pats:
            sp = dm.predict_spots(self.ph, Rc, p["alpha"], p["beta"], p["tau"], columns=cols, kv=self.kv,
                                  all_reflections=True)
            I, pos = sp["I"], sp["pos"]
            if p.get("beam_origin") is not None:
                # Match the raw screen masks after subtracting the beam walk.
                visible = ((np.linalg.norm(pos+p["beam_origin"],axis=1)<23) &
                           (np.linalg.norm(pos+p["tau"],axis=1)>5.5))
                I = np.where(visible,I,0.)
            M = len(p["I"])
            on = I > 1e-6 * max(I.max(), 1e-30)
            if M == 0:                                                # no spot seen: every model spot is "unassigned"
                j = np.zeros(self.nG, int)
                asg = np.zeros(self.nG, bool)
            else:
                d2 = ((pos[:, None, :] - p["pos"][None]) ** 2).sum(-1)    # (G,M)
                j = d2.argmin(1)
                asg = on & (d2[np.arange(self.nG), j] <= self.tol ** 2)
            P = np.bincount(j[asg], weights=I[asg], minlength=M)
            px = np.bincount(j[asg], weights=I[asg] * pos[asg, 0], minlength=M)
            py = np.bincount(j[asg], weights=I[asg] * pos[asg, 1], minlength=M)
            o = p["I"]
            sP = np.sqrt(P)
            k = float(np.sum(np.sqrt(o) * sP) / max(I[on].sum(), 1e-30))
            un = np.where(on & ~asg, I, 0.0)
            r_int = 2 * (np.sqrt(o) - k * sP)
            r_un = 2 * k * np.sqrt(un)
            has = P > 0
            r_px = np.where(has, (px / np.where(has, P, 1) - p["pos"][:, 0]) / self.sp, 0.0)
            r_py = np.where(has, (py / np.where(has, P, 1) - p["pos"][:, 1]) / self.sp, 0.0)
            res += [r_int, r_un, r_px, r_py]
            scales.append(k * k)
        r = np.concatenate(res)
        return (r, scales) if detail else r

    def jac(self, x, Rc0):
        r0 = self.residual(x, Rc0)
        steps = np.array([0.15, 0.15, 0.15, 0.02])
        J = np.empty((len(r0), 4))
        for i in range(4):
            xx = np.array(x, float)
            xx[i] += steps[i]
            J[:, i] = (self.residual(xx, Rc0) - r0) / steps[i]
        return J


def refine(phase, pats, Rc0, T0, kv=300.0, shape="sphere", tol=1.5, sigma_pos=0.3, max_nfev=40, n_cols=8, fit_T=True):
    """LSQ on rotation vector (mrad, applied in the specimen frame) and log T. fit_T=False keeps T fixed (annealing)."""
    pr = _Problem(phase, pats, kv, shape, tol, sigma_pos, n_cols=n_cols)
    x0 = np.array([0, 0, 0, math.log(T0)], float)
    lo = np.array([-300, -300, -300, math.log(1.0) if fit_T else x0[3] - 1e-6])
    hi = np.array([300, 300, 300, math.log(120.0) if fit_T else x0[3] + 1e-6])
    sol = least_squares(pr.residual, x0, jac=pr.jac, args=(Rc0,), bounds=(lo, hi), x_scale=np.array([1, 1, 1, 0.2]),
                        max_nfev=max_nfev, method="trf")
    Rc, T = pr.unpack(sol.x, Rc0)
    return {"R_c": Rc, "T": T, "cost": float(sol.cost), "nres": len(sol.fun), "J": sol.jac, "nfev": sol.nfev}


def fit_orientation(phase, patterns, kv=300.0, shape="sphere", counts=None, n_geo=40, n_int=5, anneal_T=(2.0, 4.0, 8.0),
                    sphere_step_deg=3.0, psi_step_deg=4.0, tol=1.5, sigma_pos=0.3, top=150, n_cols=8, n_cols_final=32, joint_coarse=True, lam_un=0.5, dedupe_mrad=40.0, prior=None, prior_tilt_deg=8.0, starts_T=(), de_cands=5, de_box=150.0, de_iter=80, ladder=tuple(2 * 1.3 ** k for k in range(11)), nfev_start=8, ladder_fitT=True, n_shake=0, shake_mrad=24.0, shake_step=6.0, n_shake_refine=3, rotation_seeds=None):
    """Estimate R_c (crystal -> specimen) and max thickness T (nm) from spots of one or several patterns.
    Returns dict(R_c, T, cost, sigma_mrad (rough 1-sigma rotation uncertainty), seconds)."""
    t0 = time.time()
    pats = _norm_patterns(patterns, counts)
    ip = int(np.argmax([np.sum(p["I"]) for p in patterns]))                  # coarse stage on the strongest pattern
    main = pats[ip]
    Rs_ref = dm.stage_rotation(main["alpha"], main["beta"])
    others = [(p, dm.stage_rotation(p["alpha"], p["beta"]) @ Rs_ref.T) for k, p in enumerate(pats) if k != ip] if joint_coarse else []
    cov = None
    if prior:
        cov = np.einsum("ij,njk->nik", Rs_ref, prior_candidates(phase, prior, prior_tilt_deg, 2.5 if prior != "needle_c_inplane" else 4.0,
                                                                 3.0 if prior != "needle_c_inplane" else 4.0))
        dedupe_mrad = min(dedupe_mrad, 25.0)
        if not starts_T:
            starts_T = (10.0, 14.0, 18.0, 22.0, 26.0) if shape == "flat" else (8.0, 16.0)
    if rotation_seeds is not None:
        # Crystal-to-specimen hypotheses from measured pairs.
        cov = Rs_ref @ np.asarray(rotation_seeds)
    cands = coarse_candidates(phase, main, kv, sphere_step_deg, psi_step_deg, top=top, others=others, lam_un=lam_un,
                              cand_override=cov)
    tc = time.time() - t0
    Rs0 = dm.stage_rotation(main["alpha"], main["beta"])
    one = pats                                                        # all patterns share R_c
    # stage 1 (multi-start): the top coarse candidates, deduplicated (one per ~dedupe_mrad basin), are each refined with free T
    # started thin (wide basin in the excitation error); ranked by cost.  A grid candidate must land within a few mrad of the
    # truth for a thick-sample cost to converge, hence thin-start + several distinct starts instead of one best candidate.
    distinct = []
    for sc, Rb in cands:
        Rc = Rs0.T @ Rb
        if not any(orientation_distance(Rc, g, phase.ops) < dedupe_mrad for g in distinct):
            distinct.append(Rc)
        if len(distinct) >= n_geo:
            break
    live = []
    for Rc in distinct:
        Rc_start = Rc
        for T_s in starts_T:                                  # independent multi-T starts (complementary to the continuation)
            r = refine(phase, pats, Rc_start, T_s, kv, shape, tol, sigma_pos, max_nfev=15, fit_T=True, n_cols=n_cols)
            live.append((r["cost"], r["R_c"], r["T"]))
        for T_a in ladder:                                  # thickness continuation: rotation-only LSQ at each rung,
            r = refine(phase, pats, Rc, T_a, kv, shape, tol, sigma_pos, max_nfev=nfev_start, fit_T=ladder_fitT, n_cols=n_cols)
            Rc = r["R_c"]                                   # the solution tracks the minimum as the basin narrows
            live.append((r["cost"], Rc, r["T"] if ladder_fitT else T_a))               # every rung is a polishing candidate (the minimum-cost rung
                                                            # can be a different local minimum than the closest one)
    live.sort(key=lambda z: z[0])
    uniq = []
    for c, Rc, T in live:
        if not any(orientation_distance(Rc, g[1], phase.ops) < 4.0 for g in uniq):
            uniq.append((c, Rc, T))
    live = uniq
    if prior and de_cands:                                 # global search in the small prior box (cheap, 4 parameters)
        from scipy.optimize import differential_evolution
        pr0 = _Problem(phase, pats, kv, shape, tol, sigma_pos, n_cols=n_cols)
        for Rc in distinct[:de_cands]:
            f = lambda x, Rc=Rc: (lambda r: 0.5 * float(r @ r))(pr0.residual(np.array([x[0], x[1], x[2], math.log(x[3])]), Rc))
            de = differential_evolution(f, [(-de_box, de_box)] * 3 + [(8.0, 32.0)], popsize=12, maxiter=de_iter, tol=1e-3, seed=0, polish=False)
            live.append((de.fun, dm.expm_so3(de.x[:3] * 1e-3) @ Rc, de.x[3]))
        live.sort(key=lambda z: z[0])
    tg = time.time() - t0
    # stage 2: full refinement (T free, all patterns) of the best few, each followed by a random-perturbation restart round:
    # the thick-sample cost has a basin of only a few mrad, so candidates that stopped 5-30 mrad away are shaken and re-refined.
    out = None
    pr = _Problem(phase, pats, kv, shape, tol, sigma_pos, n_cols=n_cols)
    for c, Rc, Tl in live[:n_int]:
        starts = [(Rc, Tl)]
        if n_shake:
            lnT = math.log(Tl)
            samples = []
            ax = np.arange(-shake_mrad, shake_mrad + 1e-9, shake_step)
            for w in itertools.product(ax, ax, ax):
                if sum(v * v for v in w) > shake_mrad ** 2 or not any(w):
                    continue
                Rk = dm.expm_so3(np.array(w) * 1e-3) @ Rc
                r = pr.residual(np.array([0, 0, 0, lnT]), Rk)
                samples.append((0.5 * float(r @ r), Rk))
            samples.sort(key=lambda z: z[0])
            starts += [(Rk, Tl) for _, Rk in samples[:n_shake_refine]]
        for R0, T0 in starts:
            for Tz in (T0, 6.0 if T0 > 9 else 14.0):
                r2 = refine(phase, pats, R0, Tz, kv, shape, tol, sigma_pos, max_nfev=40, n_cols=n_cols_final)
                if out is None or r2["cost"] < out["cost"]:
                    out = r2
    J = out["J"]
    try:
        cov = np.linalg.inv(J.T @ J + 1e-9 * np.eye(4))
        sig = float(np.sqrt(np.trace(cov[:3, :3]) / 3 * 2 * out["cost"] / max(out["nres"] - 4, 1)))
    except np.linalg.LinAlgError:
        sig = float("nan")
    out.update({"sigma_mrad": sig, "seconds": time.time() - t0, "coarse_seconds": tc, "geo_seconds": tg - tc,
                "coarse_best": cands[0][0], "n_distinct": len(live)})
    return out


# ------------------------------------------------------------------ (c) zone-axis tilts
def zone_tilts(phase, R_c, max_index=MAX_INDEX, alpha_lim=ALPHA_LIM, beta_lim=BETA_LIM, max_results=10):
    """Stage tilts (alpha, beta) deg putting each zone axis [uvw] along the beam, reachable ones only, sorted by tilt angle
    (angle between z and the tilted z = acos(cos a cos b)).  Same direct-lattice [uvw] convention as
    mlm3.zone_axis.zone_misorientation (uvw in the basis of the rows of structure.A)."""
    r = range(-max_index, max_index + 1)
    uvw = np.array([u for u in itertools.product(r, repeat=3) if any(u) and math.gcd(*[abs(v) for v in u]) == 1], float)
    d = uvw @ phase.A                                   # Cartesian crystal
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    out = []
    for sgn in (1.0, -1.0):
        v = sgn * (d @ np.asarray(R_c).T)                # specimen frame; want Rs v = +z
        al = np.degrees(np.arctan2(v[:, 1], v[:, 2]))
        be = -np.degrees(np.arcsin(np.clip(v[:, 0], -1, 1)))
        ok = (np.abs(al) <= alpha_lim) & (np.abs(be) <= beta_lim)
        for k in np.nonzero(ok)[0]:
            tilt = math.degrees(math.acos(min(1.0, math.cos(math.radians(al[k])) * math.cos(math.radians(be[k])))))
            out.append({"uvw": [int(c) for c in uvw[k]], "alpha": float(al[k]), "beta": float(be[k]), "tilt_deg": tilt,
                        "index_norm": float(np.abs(uvw[k]).sum())})
    out.sort(key=lambda z: z["tilt_deg"])
    return out[:max_results]


def best_zone(phase, R_c, **kw):
    """Smallest-tilt reachable zone: dict(uvw, alpha, beta, tilt_deg) or None."""
    z = zone_tilts(phase, R_c, **kw)
    return z[0] if z else None


def zone_misorientation(phase, Rc, alpha_deg, beta_deg, max_index=MAX_INDEX):
    """Own copy of mlm3.zone_axis.zone_misorientation (mrad, uvw) for testing the aim."""
    beam = (dm.stage_rotation(alpha_deg, beta_deg) @ np.asarray(Rc)).T @ np.array([0.0, 0.0, 1.0])
    best = (math.pi, None)
    for u in itertools.product(range(-max_index, max_index + 1), repeat=3):
        if not any(u) or math.gcd(*[abs(v) for v in u]) != 1:
            continue
        d = phase.A.T @ np.array(u, float)
        ang = math.acos(min(1.0, abs(float(d @ beam)) / np.linalg.norm(d)))
        if ang < best[0]:
            best = (ang, list(u))
    return best[0] * 1e3, best[1]
