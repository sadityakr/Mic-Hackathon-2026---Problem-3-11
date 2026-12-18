"""Crystal orientation from a sparse stage-tilt diffraction survey (solver): 3D indexing with the stage readback.

Written from the AutoZoneAxis method specification (sections 2e.4, 2f; thresholds from there, not yet validated
live) and from the diffraction geometry. Inputs are features (spot positions in mrad, counts), stage readbacks, the
holder kinematics and candidate lattices; pixels never enter.

Geometry (the same convention as ``zone_planner.Kinematics`` and ``rocking.py``): ``R_s(alpha, beta) =
rot_y(beta) @ rot_x(alpha)`` takes the specimen frame to the beam frame. A spot q = (qx, qy) mrad (detector x
right, y up, relative to the lattice origin) seen at the readback (alpha, beta) is a reciprocal vector
    g_beam = (qx, qy, gz),  gz = -(q . tau + |q|^2 / 2) / 1000  [mrad]   (on the Ewald sphere, incident tilt tau)
    g_spec = R_s^T g_beam = R_c G_hkl                                   (R_c: crystal Cartesian -> specimen)
so widely separated views place reflections in 3D. Steps:
1. ``project`` + Friedel folding; ``merge_reflections``: the same plane seen in two views (or +g and -g in one).
2. ``match_lattice``: pair-seeded search for R_c per candidate lattice with absolute tolerances.
3. ``fit_positions``: every single spot, only its measured (x, y), against the predicted lattice in its view;
   coverage evidence (distinct planes, 3D span, explained share of spots and counts).
4. ``geometric_refine``: rotation + common detector offset, with a leave-views-out check of the pole.
5. Verdict: "projection verified" or not, with reasons; the zone target from ``zone_planner.reachable_zones``; a
   request for more views (``tilt_survey.SurveyPlan``) when the support is insufficient.

Stage-facing use::

    solver = TiltIndexSolver(phases, kin=kin, lam_nm=lam, params=load_params())
    for v in solver.plan.next_views():                 # dict(index, alpha, beta) deg
        ...move, read back, take a frame, eye -> pos_mrad, I...
        solver.add_view(pos_mrad, I, alpha_read, beta_read, index=v["index"])
    res = solver.solve()                               # res.status: verified | need_more_views | failed
    # verified -> res.target (alpha, beta deg); need_more_views -> res.next_views

Deterministic: no random numbers anywhere.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .rocking import _kabsch
from .tilt_survey import SurveyParams, SurveyPlan
from .zone_planner import Kinematics, reachable_zones

CONFIG_FILE = Path(__file__).resolve().parents[1] / "configs" / "tilt_index.yaml"


# ------------------------------------------------------------------------------------------------ parameters
@dataclass(frozen=True)
class IndexParams:
    """Numbers of the indexing (emloop/configs/tilt_index.yaml, block ``index``; units in the names)."""
    # lattice table
    g_min_mrad: float = 4.0
    g_max_mrad: float = 23.65
    # reflection merging
    merge_xy_mrad: float = 0.14
    merge_z_mrad: float = 0.8
    merge_min_rel_intensity: float = 0.23
    merge_min_members: int = 2
    rock_min_members: int = 4
    rock_min_span_mrad: float = 0.015
    rock_vertex_range: float = 0.8
    # lattice match
    max_reflections: int = 80
    d_tol_mrad: float = 0.035
    n_seeds: int = 12
    seed_max_abs_cos: float = 0.96
    cos_tol: float = 0.005
    score_cut_mrad: float = 0.10
    score_width_mrad: float = 0.03
    weight_exponent: float = 0.35
    refine_radii_mrad: tuple = (0.09, 0.05, 0.035, 0.025)
    candidates_kept: int = 3
    candidates_examined: int = 60
    same_orientation_mrad: float = 0.05
    # position fit
    assign_s_weight: float = 0.045
    assign_cutoffs_mrad: tuple = (0.19, 0.13, 0.09)
    fit_min_spots: int = 12
    fit_min_views: int = 4
    fit_loss_scale_mrad: float = 0.007
    fit_max_nfev: int = 25
    fit_max_cond: float = 35.0
    evidence_min_rel_intensity: float = 0.25
    fit_weighted: bool = True            # position fit with the weights below (spec: unweighted)
    weights: str = "counts"              # counts | sigma | none (see _weights)
    sigma_floor_mrad: float = 0.001
    fit_scale: bool = True               # common scale (camera length x lattice constant) as a fit parameter
    max_scale_dev: float = 0.004
    scale_search_step: float = 0.0002
    scale_search_width_mrad: float = 0.01
    scale_keep_ratio: float = 0.9
    rod_axis: str = "beam"                 # comparison plane of a spot with its lattice point (see _rod_bases)
    # acceptance of the position fit
    coplanar_span_mrad: float = 0.5
    coplanar_fraction: float = 0.90
    coplanar_flux_fraction: float = 0.95
    supported_distinct: int = 6
    supported_fraction: float = 0.65
    supported_flux_fraction: float = 0.90
    supported_assigned: int = 24
    supported_residual_mrad: float = 0.008
    min_matched: int = 3
    min_matched_supported: int = 2
    min_assigned_per_view: float = 2.0
    max_residual_mrad: float = 0.024
    max_pole_shift_mrad: float = 8.0
    max_pole_shift_supported_mrad: float = 60.0
    max_pole_rad: float = 0.34
    max_pole_supported_rad: float = 0.50
    pole_supported_matched: int = 6
    # geometric refinement and leave-views-out check
    geo_s_weight: float = 0.025
    geo_cutoff_mrad: float = 0.05
    geo_min_spots: int = 16
    geo_min_views: int = 6
    geo_weight_counts: float = 30000.0
    geo_weight_min: float = 0.005
    geo_loss_scale_mrad: float = 0.003
    geo_max_nfev: int = 30
    geo_max_cond: float = 120.0
    geo_max_rotation_mrad: float = 3.0
    geo_max_offset_mrad: float = 0.025
    geo_max_wrms_mrad: float = 0.014
    leave_out_groups: int = 3
    leave_out_reject_mrad: float = 0.85
    # "projection verified"
    verified_min_matched: int = 3
    verified_min_assigned: int = 22
    verified_max_wrms_mrad: float = 0.005
    verified_max_leave_out_mrad: float = 0.32
    # stricter rule while the survey is still small
    early_max_views: int = 8
    early_min_distinct: int = 8
    early_min_span_mrad: float = 0.5
    early_min_flux_fraction: float = 0.90
    early_min_assigned: int = 32
    early_max_wrms_mrad: float = 0.002
    early_max_leave_out_mrad: float = 0.12
    # zone target
    max_index: int = 3
    hex_uv_bound: int | None = 3
    zone_reference: str = "zero"
    # ambiguity between candidate orientations (own rule)
    ambiguity_pole_mrad: float = 1.0
    ambiguity_support_ratio: float = 0.8
    listed_order_support_ratio: float = 0.4   # phase_choice listed_order: an earlier phase wins from this share on
    phase_choice: str = "support"
    # phase-free plane intersection
    plane_min_nz: float = 0.24
    plane_max_tilt_rad: float = 0.34
    plane_tol: float = 0.007
    plane_weight_exponent: float = 0.55
    plane_tilt_scale_rad: float = 0.18
    plane_min_vectors: int = 3
    plane_min_views: int = 20
    # survey bookkeeping
    min_views: int = 4
    max_views: int = 88
    no_diffraction_views: int = 28

    @classmethod
    def from_mapping(cls, d=None):
        d = dict(d or {})
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise KeyError("unknown tilt_index parameters: %s" % unknown)
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})


def load_params(path=None) -> dict:
    """The configuration file as a dict with typed blocks: ``index`` (IndexParams), ``survey`` (SurveyParams) and
    the raw ``eye`` / ``acquisition`` / ``phase_table`` mappings (for the stage; the solver does not use them)."""
    import yaml
    raw = yaml.safe_load(Path(path or CONFIG_FILE).read_text())
    return {"index": IndexParams.from_mapping(raw.get("index")), "survey": SurveyParams.from_mapping(raw.get("survey")),
            "eye": dict(raw.get("eye") or {}), "acquisition": dict(raw.get("acquisition") or {}),
            "phase_table": dict(raw.get("phase_table") or {}), "status": raw.get("status", ""),
            "phase_choice_with_priors": raw.get("phase_choice_with_priors", "listed_order"),
            "phase_choice_without_priors": raw.get("phase_choice_without_priors", "support")}


# ------------------------------------------------------------------------------------------------ lattices
@dataclass
class Lattice:
    """Reciprocal lattice of one candidate phase in mrad (crystal Cartesian frame)."""
    name: str
    A: np.ndarray                      # direct cell rows, Angstrom
    hkl: np.ndarray                    # (N,3) int
    G: np.ndarray                      # (N,3) mrad
    gnorm: np.ndarray = field(init=False)
    g2: np.ndarray = field(init=False)
    tree: cKDTree = field(init=False, repr=False)

    def __post_init__(self):
        self.gnorm = np.linalg.norm(self.G, axis=1)
        self.g2 = self.gnorm ** 2
        self.tree = cKDTree(self.G)


def lattice_from_phase(phase, lam_nm: float, g_min_mrad: float = 4.0, g_max_mrad: float = 23.65) -> Lattice:
    """Lattice table from one of our phase objects (``scattering_lobato.PhaseData`` or anything with ``name``,
    ``A`` [Angstrom], ``hkl``, ``G`` [1/nm]). Which reflections exist (centring, glide and screw extinctions) is
    decided by the phase table (structure factors), not by rules per phase name."""
    G = np.asarray(phase.G, float) * float(lam_nm) * 1e3
    n = np.linalg.norm(G, axis=1)
    keep = (n >= g_min_mrad) & (n < g_max_mrad)
    hkl = np.rint(np.asarray(phase.hkl, float)[keep]).astype(int)
    G = G[keep]
    order = np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0], np.round(np.linalg.norm(G, axis=1), 6)))
    return Lattice(str(phase.name), np.asarray(phase.A, float), hkl[order], G[order])


# ------------------------------------------------------------------------------------------------ small helpers
def rotvec_matrix(w) -> np.ndarray:
    """Rotation matrix exp([w]x) of a rotation vector in rad."""
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + math.sin(th) / th * K + (1 - math.cos(th)) / th ** 2 * (K @ K)


def _angle_mrad(u, v) -> float:
    u, v = np.asarray(u, float), np.asarray(v, float)
    return math.atan2(float(np.linalg.norm(np.cross(u, v))), float(u @ v)) * 1e3


def _friedel_key(hkl_row) -> tuple:
    t = tuple(int(x) for x in hkl_row)
    for x in t:
        if x:
            return t if x > 0 else tuple(-y for y in t)
    return t


# ------------------------------------------------------------------------------------------------ data
@dataclass
class View:
    index: int                         # circle index of the survey plan, or a running number
    alpha_deg: float
    beta_deg: float
    pos: np.ndarray                    # (n,2) mrad, detector x right / y up, relative to the lattice origin
    I: np.ndarray                      # (n,) counts
    R: np.ndarray                      # stage rotation specimen -> beam at the readback
    sigma: np.ndarray | None = None    # (n,) position sigma per axis, mrad (from the eye), or None


def project(view: View, tau_mrad=(0.0, 0.0)) -> np.ndarray:
    """Spots of one view as reciprocal vectors in the specimen frame, (n,3) mrad (not folded)."""
    q = view.pos
    gz = -1e-3 * (q @ np.asarray(tau_mrad, float) + 0.5 * (q * q).sum(1))
    return np.column_stack([q, gz]) @ view.R                      # rows: R^T g_beam


def fold(g: np.ndarray) -> np.ndarray:
    """Friedel folding: +g and -g of one plane fall on the same point (x component made non-negative)."""
    g = np.asarray(g, float)
    return np.where(g[:, :1] < 0, -g, g)


@dataclass
class Reflections:
    vec: np.ndarray                    # (m,3) mrad specimen frame, strongest first
    I: np.ndarray                      # (m,) seed counts
    members: list                      # row indices per reflection


def merge_reflections(g_folded: np.ndarray, I: np.ndarray, P: IndexParams) -> Reflections:
    """Greedy clustering of single observations into reflections, strongest first."""
    g, I = np.asarray(g_folded, float).reshape(-1, 3), np.asarray(I, float).ravel()
    used = np.zeros(len(I), bool)
    vec, inten, members = [], [], []
    for s in np.argsort(-I, kind="stable"):
        if used[s]:
            continue
        near = (~used) & (np.hypot(g[:, 0] - g[s, 0], g[:, 1] - g[s, 1]) < P.merge_xy_mrad) \
            & (np.abs(g[:, 2] - g[s, 2]) < P.merge_z_mrad)
        used |= near
        m = np.nonzero(near & (I >= P.merge_min_rel_intensity * I[s]))[0]
        if len(m) < P.merge_min_members:
            continue
        w = I[m]
        v = (w[:, None] * g[m]).sum(0) / w.sum()
        z = g[m, 2]
        if len(m) >= P.rock_min_members and np.ptp(z) > P.rock_min_span_mrad:
            # middle of the rocking curve: vertex of a parabola through log(counts) against z
            c = np.polyfit(z - z.mean(), np.log(np.maximum(w, 1e-9)), 2, w=np.sqrt(w))
            if c[0] < 0:
                zv = -c[1] / (2 * c[0])
                if abs(zv) <= P.rock_vertex_range * np.ptp(z):
                    v[2] = z.mean() + zv
        vec.append(v); inten.append(I[s]); members.append(m)
    if not vec:
        return Reflections(np.zeros((0, 3)), np.zeros(0), [])
    return Reflections(np.array(vec), np.array(inten), members)


# ------------------------------------------------------------------------------------------------ lattice match
def estimate_scale(g_norm: np.ndarray, I: np.ndarray, lat: Lattice, P: IndexParams) -> float:
    """Common scale (observed / tabulated reciprocal length) from the lengths of all single spots against the
    shells of the lattice. The length of a spot's reciprocal vector does not depend on its excitation error, so
    every spot counts. A one-dimensional search within +-max_scale_dev; 1 is kept unless another scale explains the
    lengths clearly better (a camera length or lattice constant off by a fraction of a percent)."""
    if not P.fit_scale or not len(g_norm) or not len(lat.gnorm):
        return 1.0
    shells = np.unique(np.round(lat.gnorm, 4))
    w = (np.asarray(I, float) / float(np.max(I))) ** P.weight_exponent
    n = int(round(P.max_scale_dev / P.scale_search_step))
    grid = 1.0 + P.scale_search_step * np.arange(-n, n + 1)

    def score(sc):
        x = np.asarray(g_norm, float) / sc
        k = np.clip(np.searchsorted(shells, x), 1, len(shells) - 1) if len(shells) > 1 else np.zeros(len(x), int)
        d = np.minimum(np.abs(x - shells[k]), np.abs(x - shells[k - 1])) if len(shells) > 1 else np.abs(x - shells[0])
        return float((w / (1.0 + (d / P.scale_search_width_mrad) ** 2)).sum())

    sc = np.array([score(g) for g in grid])
    best = int(np.argmax(sc))
    return 1.0 if sc[n] >= P.scale_keep_ratio * sc[best] else float(grid[best])


@dataclass
class LatticeMatch:
    R_c: np.ndarray
    matched: np.ndarray                # bool per reflection (first max_reflections)
    lattice_index: np.ndarray          # nearest lattice point per reflection
    n_matched: int
    score: float                       # raw vote score of the seed rotation
    support: float                     # sum of counts^exponent over the matched reflections
    n_trials: int = 0


def match_lattice(refl: Reflections, lat: Lattice, P: IndexParams, scale: float = 1.0) -> list[LatticeMatch]:
    """Pair-seeded search for R_c (g_spec = scale R_c G). Returns up to ``candidates_kept`` distinct orientations,
    best first (symmetry-equivalent rotations are one orientation); empty when no admissible pair exists."""
    V = refl.vec[:P.max_reflections] / float(scale)
    I = refl.I[:P.max_reflections]
    if len(V) < 2 or not len(lat.G):
        return []
    vn = np.linalg.norm(V, axis=1)
    cand = [np.nonzero(np.abs(lat.gnorm - vn[i]) < P.d_tol_mrad)[0] for i in range(len(V))]
    seeds = [i for i in range(len(V)) if len(cand[i])][:P.n_seeds]
    w = (I / I.max()) ** P.weight_exponent
    Rs = []
    for i, j in itertools.combinations(seeds, 2):
        c = float(V[i] @ V[j]) / (vn[i] * vn[j])
        if abs(c) > P.seed_max_abs_cos:
            continue
        Ci, Cj = cand[i], cand[j]
        ok = np.abs(lat.G[Ci] @ lat.G[Cj].T - c * np.outer(lat.gnorm[Ci], lat.gnorm[Cj])) < P.cos_tol * vn[i] * vn[j]
        a, b = np.nonzero(ok)
        if not len(a):
            continue
        # orthonormal triads (first vector, normal of the pair, their cross product), observed and lattice
        o1 = V[i] / vn[i]
        on = np.cross(V[i], V[j]); on /= np.linalg.norm(on)
        To = np.stack([o1, on, np.cross(o1, on)], 1)                               # columns
        l1 = lat.G[Ci[a]] / lat.gnorm[Ci[a], None]
        ln = np.cross(lat.G[Ci[a]], lat.G[Cj[b]])
        nn = np.linalg.norm(ln, axis=1)
        good = nn > 1e-9
        l1, ln = l1[good], ln[good] / nn[good, None]
        Tl = np.stack([l1, ln, np.cross(l1, ln)], 2)                               # (K,3,3) columns
        Rs.append(np.einsum("ij,kmj->kim", To, Tl))                                # To @ Tl^T
    if not Rs:
        return []
    Rs = np.concatenate(Rs)
    # vote: every reflection rotated into the crystal frame, distance to the nearest lattice point
    pts = np.einsum("kji,mj->kmi", Rs, V)                                          # R^T v
    e, _ = lat.tree.query(pts.reshape(-1, 3))
    e = e.reshape(len(Rs), len(V))
    sc = (w[None, :] / (1.0 + (e / P.score_width_mrad) ** 2) * (e <= P.score_cut_mrad)).sum(1)
    order = np.argsort(-sc, kind="stable")
    out: list[LatticeMatch] = []
    probe = lat.G[np.argsort(lat.gnorm, kind="stable")[:60]]                      # short vectors decide equivalence
    for k in order[:P.candidates_examined]:
        if sc[k] <= 0 or len(out) >= P.candidates_kept:
            break
        R = Rs[k]
        idx = np.zeros(len(V), int)
        m = np.zeros(len(V), bool)
        for rad in P.refine_radii_mrad:
            d, idx = lat.tree.query(V @ R)                                          # rows: R^T v
            m = d < rad
            if m.sum() < 2:
                break
            R = _kabsch(lat.G[idx[m]], V[m], w[m])
        d, idx = lat.tree.query(V @ R)
        m = d < P.refine_radii_mrad[-1]
        # the same orientation up to a symmetry operation of the lattice (R1^T R2 maps the lattice onto itself)?
        if any(lat.tree.query(probe @ (o.R_c.T @ R).T)[0].max() < P.same_orientation_mrad for o in out):
            continue
        out.append(LatticeMatch(R, m, idx, int(m.sum()), float(sc[k]),
                                float((I[m] ** P.weight_exponent).sum()), len(Rs)))
    return out


# ------------------------------------------------------------------------------------------------ phase-free
def plane_intersections(refl: Reflections, kin: Kinematics, P: IndexParams):
    """Phase-free fallback (spec 2f.4): a zone axis is the common normal of several measured reciprocal vectors.
    Every pair of reflections proposes a normal; reflections perpendicular to it join; the axis is refitted as the
    direction most perpendicular to all of them. Strong, two-dimensionally spread zones near zero tilt win.
    Returns dict(alpha, beta [deg], n, score, direction) or None."""
    V, I = refl.vec, refl.I
    if len(V) < 2:
        return None
    U = V / np.linalg.norm(V, axis=1, keepdims=True)
    w = I ** P.plane_weight_exponent

    def angles(d):
        d = d if d[2] > 0 else -d
        a, b = math.atan2(d[1], d[2]), -math.asin(max(-1.0, min(1.0, d[0])))
        return d, a, b

    best = None
    for i, j in itertools.combinations(range(min(len(V), P.max_reflections)), 2):
        n = np.cross(U[i], U[j])
        if abs(n[2]) < P.plane_min_nz:
            continue
        n, a, b = angles(n / np.linalg.norm(n))
        if math.hypot(a, b) > P.plane_max_tilt_rad:
            continue
        m = np.abs(U @ n) < P.plane_tol
        if m.sum() < 2:
            continue
        _, _, vt = np.linalg.svd(U[m] * w[m, None], full_matrices=False)
        if vt.shape[0] < 3:
            ax = n
        else:
            ax = vt[-1]
        ax, a, b = angles(ax / np.linalg.norm(ax))
        if math.hypot(a, b) > P.plane_max_tilt_rad:
            continue
        gxy = V[m, :2]
        M = (w[m, None, None] * gxy[:, :, None] * gxy[:, None, :]).sum(0)
        score = math.sqrt(max(float(np.linalg.det(M)), 0.0)) / (1.0 + (math.hypot(a, b) / P.plane_tilt_scale_rad) ** 2)
        if best is None or score > best["score"] + 1e-12:
            best = {"alpha": math.degrees(a), "beta": math.degrees(b), "n": int(m.sum()), "score": float(score),
                    "direction": ax}
    if best is None:
        return None
    lo_a, hi_a = kin.alpha_lim[0] + kin.margin_deg, kin.alpha_lim[1] - kin.margin_deg
    lo_b, hi_b = kin.beta_lim[0] + kin.margin_deg, kin.beta_lim[1] - kin.margin_deg
    return best if (lo_a <= best["alpha"] <= hi_a and lo_b <= best["beta"] <= hi_b) else None


def predict_spots(R_c, lat: Lattice, R_view, tau=(0.0, 0.0), max_excitation_mrad: float = 0.15, scale: float = 1.0):
    """Reflections expected in one view: lattice vectors within ``max_excitation_mrad`` of the Ewald sphere.
    Returns (xy (n,2) mrad, excitation error (n,) mrad, lattice index (n,)). With R_view at the pole and a small
    window this is the zero-order zone (spec 2e.4, step 4.2)."""
    Gb = scale * (lat.G @ (np.asarray(R_view, float) @ np.asarray(R_c, float)).T)
    s = Gb[:, 2] + 0.0005 * scale * scale * lat.g2 + 0.001 * (Gb[:, :2] @ np.asarray(tau, float))
    k = np.nonzero(np.abs(s) < max_excitation_mrad)[0]
    return Gb[k, :2], s[k], k


# ------------------------------------------------------------------------------------------------ assignment
def _assign(views, R_c, lat: Lattice, tau, s_weight, cutoff, offset=(0.0, 0.0), skip=None, scale=1.0):
    """Each spot -> the lattice vector minimising |dxy|^2 + (s_weight * s)^2 (s: excitation error, mrad; it only
    helps the assignment). Returns arrays (view number, spot number, lattice index) of the assigned spots."""
    tau = np.asarray(tau, float)
    off = np.asarray(offset, float)
    vi, si, li = [], [], []
    for n, v in enumerate(views):
        if not len(v.I) or (skip is not None and n in skip):
            continue
        Gb = scale * (lat.G @ (v.R @ R_c).T)
        s = Gb[:, 2] + 0.0005 * scale * scale * lat.g2 + 0.001 * (Gb[:, :2] @ tau)
        near = np.nonzero(np.abs(s) * s_weight < cutoff)[0]
        if not len(near):
            continue
        d = v.pos[:, None, :] - off[None, None, :] - Gb[near, :2][None, :, :]
        cost = (d * d).sum(2) + (s_weight * s[near])[None, :] ** 2
        j = cost.argmin(1)
        ok = cost[np.arange(len(j)), j] < cutoff ** 2
        k = np.nonzero(ok)[0]
        vi.append(np.full(len(k), n)); si.append(k); li.append(near[j[k]])
    if not vi:
        z = np.zeros(0, int)
        return z, z, z
    return np.concatenate(vi), np.concatenate(si), np.concatenate(li)


def _rod_bases(views, vi, si, rod_axis: str, tau):
    """Per assigned spot: the observed reciprocal vector in the beam frame (on the Ewald sphere) and a 2x3 basis of
    the plane in which it is compared with the prediction. A reflection of a finite crystal is a rod / blob in
    reciprocal space; the spot is where the Ewald sphere cuts it, so the measurement constrains the lattice point
    only perpendicular to the rod direction:
      "beam"        rod along the beam: the detector (x, y) are compared (spec 2f.5);
      "specimen_z"  rod along the specimen normal (plates and facets lying flat on the support);
      "ewald"       isotropic blob: the brightest point of the sphere is the one nearest to the lattice point."""
    tau = np.asarray(tau, float)
    obs3, B = [], []
    ex, ey = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    for n, s in zip(vi, si):
        q = views[n].pos[s]
        o = np.array([q[0], q[1], -1e-3 * (q @ tau + 0.5 * (q @ q))])
        if rod_axis == "beam":
            b = np.stack([ex, ey])
        else:
            if rod_axis == "specimen_z":
                r = views[n].R[:, 2]                              # specimen z in the beam frame
            elif rod_axis == "ewald":
                r = np.array([(q[0] + tau[0]) * 1e-3, (q[1] + tau[1]) * 1e-3, 1.0])
            else:
                raise ValueError("rod_axis %r" % (rod_axis,))
            r = r / np.linalg.norm(r)
            b1 = ex - (ex @ r) * r; b1 /= np.linalg.norm(b1)
            b = np.stack([b1, np.cross(r, b1)])
        obs3.append(o); B.append(b)
    return np.array(obs3).reshape(-1, 3), np.array(B).reshape(-1, 2, 3)


def _residual_and_jac(x, Rv, Gs, obs3, B, sw, with_offset, with_scale):
    """Residuals (predicted - observed, mrad, in the comparison plane B of each spot) and Jacobian. Parameters:
    x[:3] small rotation (mrad, specimen frame) applied on the left of R_c; then, if fitted, a common detector
    offset (2, mrad) and a common scale deviation (1, in 1e-3: predicted = (1 + x/1000) lattice). Gs = scale0 R_c G
    (specimen frame)."""
    Rw = rotvec_matrix(np.asarray(x[:3]) * 1e-3)
    g = Gs @ Rw.T                                                # rotated lattice vectors, specimen frame
    k = 3
    gb = np.einsum("nij,nj->ni", Rv, g)
    n_par = 3 + (2 if with_offset else 0) + (1 if with_scale else 0)
    J = np.zeros((len(obs3), 2, n_par))
    sc = 1.0 + (x[-1] * 1e-3 if with_scale else 0.0)
    d = sc * gb - obs3
    for a in range(3):
        ea = np.zeros(3); ea[a] = 1e-3
        J[:, :, a] = sc * np.einsum("nkj,nj->nk", B, np.einsum("nij,nj->ni", Rv, np.cross(ea[None, :], g)))
    if with_offset:
        d[:, 0] += x[3]
        d[:, 1] += x[4]
        J[:, :, 3] = B[:, :, 0]
        J[:, :, 4] = B[:, :, 1]
        k = 5
    if with_scale:
        J[:, :, k] = 1e-3 * np.einsum("nkj,nj->nk", B, gb)
    r = np.einsum("nkj,nj->nk", B, d)
    return (r * sw[:, None]).ravel(), (J * sw[:, None, None]).reshape(-1, n_par)


def _weights(views, vi, si, P: IndexParams) -> np.ndarray:
    """Residual weights in (0, 1] of the assigned spots. "counts": w = clip(I / weight_counts, weight_min, 1)
    (spec 2f.6); "sigma": from the position uncertainty the eye reports, w = s0 / sqrt(s0^2 + sigma^2) (falls back
    to counts when a view carries no sigma); "none": 1."""
    if P.weights == "none" or not len(vi):
        return np.ones(len(vi))
    if P.weights == "sigma" and all(views[n].sigma is not None for n in set(vi.tolist())):
        sg = np.array([views[n].sigma[s] for n, s in zip(vi, si)])
        return P.sigma_floor_mrad / np.sqrt(P.sigma_floor_mrad ** 2 + sg ** 2)
    I = np.array([views[n].I[s] for n, s in zip(vi, si)])
    return np.clip(I / P.geo_weight_counts, P.geo_weight_min, 1.0)


def _lsq(views, R_c, lat, vi, si, li, loss_scale, max_nfev, weights=None, with_offset=False, with_scale=False,
         scale0=1.0, rod_axis="beam", tau=(0.0, 0.0)):
    """Robust fit; the weights multiply the residuals (the loss scale applies to weighted residuals). Returns
    (rotation vector mrad, offset (2) mrad, scale, unweighted residuals (n,2), Jacobian of rotation [+ offset])."""
    Rv = np.stack([views[n].R for n in vi])
    obs3, B = _rod_bases(views, vi, si, rod_axis, tau)
    Gs = float(scale0) * (lat.G[li] @ np.asarray(R_c).T)
    sw = np.ones(len(vi)) if weights is None else np.asarray(weights, float)
    n_geo = 5 if with_offset else 3
    x0 = np.zeros(n_geo + (1 if with_scale else 0))
    res = least_squares(lambda x: _residual_and_jac(x, Rv, Gs, obs3, B, sw, with_offset, with_scale)[0], x0,
                        jac=lambda x: _residual_and_jac(x, Rv, Gs, obs3, B, sw, with_offset, with_scale)[1],
                        loss="soft_l1", f_scale=float(loss_scale), max_nfev=int(max_nfev), method="trf")
    r = res.fun.reshape(-1, 2) / sw[:, None]                    # unweighted residuals, mrad
    off = (float(res.x[3]), float(res.x[4])) if with_offset else (0.0, 0.0)
    scale = float(scale0) * (1.0 + (res.x[-1] * 1e-3 if with_scale else 0.0))
    return res.x[:3], off, scale, r, res.jac


# ------------------------------------------------------------------------------------------------ position fit
@dataclass
class PositionFit:
    ok: bool
    reason: str
    R_c: np.ndarray
    n_assigned: int = 0
    n_views_assigned: int = 0
    residual_mrad: float = math.nan        # median |residual| of the assigned spots
    cond: float = math.inf
    evidence: dict = field(default_factory=dict)
    support: float = 0.0                   # sum (I / I_max)^exponent over assigned spots
    cov_mrad2: np.ndarray | None = None    # covariance of the small rotation (specimen frame, mrad^2)
    assigned: tuple = ()
    scale: float = 1.0                     # observed / tabulated reciprocal length (camera length x lattice constant)


def _evidence(views, lat, vi, si, li, P: IndexParams) -> dict:
    n_all = sum(len(v.I) for v in views)
    flux_all = float(sum(v.I.sum() for v in views))
    if not len(vi):
        return {"distinct": 0, "span_mrad": 0.0, "fraction": 0.0, "flux_fraction": 0.0}
    I = np.array([views[n].I[s] for n, s in zip(vi, si)])
    strong = I > P.evidence_min_rel_intensity * float(np.median(I))
    keys = {}
    for j in li[strong]:
        keys.setdefault(_friedel_key(lat.hkl[j]), j)
    planes = lat.G[list(keys.values())] if keys else np.zeros((0, 3))
    span = float(np.linalg.svd(planes, compute_uv=False)[-1]) if len(planes) >= 3 else 0.0
    return {"distinct": int(len(keys)), "span_mrad": span, "fraction": float(len(vi)) / max(n_all, 1),
            "flux_fraction": float(I.sum()) / max(flux_all, 1e-12)}


def fit_positions(views, R_c, lat: Lattice, P: IndexParams, tau=(0.0, 0.0), scale: float = 1.0) -> PositionFit:
    """Robust fit of a small rotation of R_c to the (x, y) of every assignable spot in every view."""
    R = np.asarray(R_c, float)
    i_max = max([float(v.I.max()) for v in views if len(v.I)] or [1.0])
    vi = si = li = np.zeros(0, int)
    r = np.zeros((0, 2))
    jac = None
    scale = float(scale)
    for cut in P.assign_cutoffs_mrad:
        vi, si, li = _assign(views, R, lat, tau, P.assign_s_weight, cut, scale=scale)
        nv = len(set(vi.tolist()))
        if len(vi) < P.fit_min_spots or nv < P.fit_min_views:
            return PositionFit(False, "too few assignable spots (%d from %d views at %.2f mrad)" % (len(vi), nv, cut),
                               R, len(vi), nv, evidence=_evidence(views, lat, vi, si, li, P))
        w = _weights(views, vi, si, P) if P.fit_weighted else None
        x, _, scale, r, jac = _lsq(views, R, lat, vi, si, li, P.fit_loss_scale_mrad, P.fit_max_nfev, weights=w,
                                   with_scale=P.fit_scale, scale0=scale, rod_axis=P.rod_axis, tau=tau)
        R = rotvec_matrix(x * 1e-3) @ R
    jac = jac[:, :3]                                             # conditioning of the rotation alone
    sv = np.linalg.svd(jac, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    med = float(np.median(np.hypot(r[:, 0], r[:, 1])))
    ev = _evidence(views, lat, vi, si, li, P)
    I = np.array([views[n].I[s] for n, s in zip(vi, si)])
    support = float(((I / i_max) ** P.weight_exponent).sum())
    # covariance of the rotation from the robust residual scale (per coordinate) and the Jacobian
    wr = r if w is None else r * w[:, None]
    s_r = 1.4826 * float(np.median(np.abs(wr))) if len(r) else math.nan
    try:
        cov = np.linalg.inv(jac.T @ jac) * max(s_r, 1e-6) ** 2
    except np.linalg.LinAlgError:
        cov = None
    ok = bool(np.isfinite(cond) and cond <= P.fit_max_cond and np.linalg.matrix_rank(jac) == 3)
    why = "" if ok else "position fit ill-conditioned (condition number %.0f)" % cond
    if ok and abs(scale - 1.0) > P.max_scale_dev:
        ok, why = False, "lattice scale off by %.2f %%" % (100 * (scale - 1.0))
    return PositionFit(ok, why, R, len(vi), len(set(vi.tolist())), med, cond, ev, support, cov, (vi, si, li), scale)


# ------------------------------------------------------------------------------------------------ geometric fit
@dataclass
class GeometricFit:
    ok: bool
    reason: str
    R_c: np.ndarray
    n_assigned: int = 0
    n_views_assigned: int = 0
    rotation_mrad: float = math.nan
    offset_mrad: tuple = (math.nan, math.nan)
    wrms_mrad: float = math.nan
    cond: float = math.inf
    leave_out_mrad: tuple = ()
    cov_mrad2: np.ndarray | None = None
    scale: float = 1.0


def _geo_once(views, R_c, lat, P: IndexParams, tau, skip=None, scale=1.0):
    vi, si, li = _assign(views, R_c, lat, tau, P.geo_s_weight, P.geo_cutoff_mrad, skip=skip, scale=scale)
    nv = len(set(vi.tolist()))
    need_spots, need_views = (P.geo_min_spots, P.geo_min_views) if skip is None else (P.geo_min_spots // 2, 3)
    if len(vi) < need_spots or nv < need_views:
        return None, "too few spots for the geometric fit (%d from %d views)" % (len(vi), nv), len(vi), nv
    w = _weights(views, vi, si, P)
    x, off, scale, r, jac = _lsq(views, R_c, lat, vi, si, li, P.geo_loss_scale_mrad, P.geo_max_nfev, weights=w,
                                 with_offset=True, with_scale=P.fit_scale, scale0=scale, rod_axis=P.rod_axis, tau=tau)
    jac = jac[:, :5]
    wrms = float(math.sqrt(((w[:, None] * r) ** 2).mean()))        # rms of the weighted residuals, per coordinate
    jr = jac.copy()
    jr[:, :3] *= 1e3                                             # rotation columns per rad, offset columns per mrad
    sv = np.linalg.svd(jr, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    try:
        cov = np.linalg.inv(jac.T @ jac)[:3, :3] * max(wrms ** 2 * 2 * len(w) / max(2 * len(w) - 5, 1), 1e-12)
    except np.linalg.LinAlgError:
        cov = None
    return (np.r_[x, off], wrms, cond, cov, scale), "", len(vi), nv


def geometric_refine(views, R_c, lat: Lattice, P: IndexParams, zone_dir_crystal, tau=(0.0, 0.0),
                     scale: float = 1.0) -> GeometricFit:
    """Rotation + common detector offset with tight assignment, then the pole's dependence on particular views:
    the fit is repeated ``leave_out_groups`` times without the views number k modulo that (whole views, because +g
    and -g of one view are not independent). ``zone_dir_crystal``: unit crystal direction of the target zone."""
    R0 = np.asarray(R_c, float)
    fit, why, n, nv = _geo_once(views, R0, lat, P, tau, scale=scale)
    if fit is None:
        return GeometricFit(False, why, R0, n, nv)
    x, wrms, cond, cov, sc = fit
    R = rotvec_matrix(x[:3] * 1e-3) @ R0
    rot = float(np.linalg.norm(x[:3]))
    off = (float(x[3]), float(x[4]))
    out = GeometricFit(True, "", R, n, nv, rot, off, wrms, cond, (), cov, sc)
    if cond > P.geo_max_cond:
        out.ok, out.reason = False, "geometric fit ill-conditioned (condition number %.0f)" % cond
    elif rot > P.geo_max_rotation_mrad:
        out.ok, out.reason = False, "geometric fit moved the lattice by %.2f mrad" % rot
    elif math.hypot(*off) > P.geo_max_offset_mrad:
        out.ok, out.reason = False, "geometric fit needs a detector offset of %.3f mrad" % math.hypot(*off)
    elif wrms > P.geo_max_wrms_mrad:
        out.ok, out.reason = False, "geometric fit weighted rms %.4f mrad" % wrms
    if not out.ok:
        out.R_c = R0
        return out
    pole = R @ np.asarray(zone_dir_crystal, float)
    changes = []
    for k in range(P.leave_out_groups):
        skip = {n for n in range(len(views)) if n % P.leave_out_groups == k}
        sub, why, _, _ = _geo_once(views, R0, lat, P, tau, skip=skip, scale=scale)
        if sub is None:
            changes.append(math.inf)
            continue
        changes.append(_angle_mrad(pole, rotvec_matrix(sub[0][:3] * 1e-3) @ R0 @ np.asarray(zone_dir_crystal, float)))
    out.leave_out_mrad = tuple(float(c) for c in changes)
    if max(changes) > P.leave_out_reject_mrad:
        out.ok, out.reason = False, "the pole depends on particular views (leave-out change %.2f mrad)" % max(changes)
    return out


# ------------------------------------------------------------------------------------------------ result
@dataclass
class TiltIndexResult:
    status: str                              # "verified" | "need_more_views" | "failed"
    method: str = ""                         # projection | position_fit | lattice_match | plane_intersection
    verified: bool = False                   # "projection verified": the geometric pole may be used as it is
    reasons: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    phase: str | None = None
    R_c: np.ndarray | None = None            # crystal Cartesian -> specimen frame
    R_c_cov_mrad2: np.ndarray | None = None  # covariance of a small rotation of R_c (specimen frame axes)
    sigma_pole_mrad: float | None = None     # 1 sigma of the target pole (larger of the formal and leave-out value)
    target: dict | None = None               # dict(uvw, alpha, beta [deg], dist_mrad): zone to tilt to
    zones: list = field(default_factory=list)
    n_views: int = 0
    n_spots: int = 0
    n_reflections: int = 0
    n_matched: int = 0
    n_assigned: int = 0
    residual_mrad: float = math.nan
    wrms_mrad: float = math.nan
    leave_out_mrad: tuple = ()
    origin_offset_mrad: tuple = (math.nan, math.nan)
    scale: float = 1.0                       # observed / tabulated reciprocal length (1 = calibration and cell agree)
    pole_shift_mrad: float = math.nan        # lattice match -> position fit
    evidence: dict = field(default_factory=dict)
    supported: bool = False
    accepted: bool = False                   # position fit passed its acceptance rules
    ambiguous: bool = False
    candidates: list = field(default_factory=list)
    next_views: list = field(default_factory=list)
    solve_s: float = 0.0

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        for k in ("R_c", "R_c_cov_mrad2"):
            d[k] = None if d[k] is None else np.asarray(d[k]).tolist()
        d["zones"] = d["zones"][:6]
        return d


# ------------------------------------------------------------------------------------------------ solver
class TiltIndexSolver:
    """Collects the views of one survey and indexes them. See the module docstring for the calling sequence."""

    def __init__(self, phases, kin: Kinematics | None = None, lam_nm: float = 1.9687e-3,
                 params: IndexParams | dict | None = None,
                 survey: SurveyParams | SurveyPlan | None = None, tau_mrad=(0.0, 0.0), phase_choice: str | None = None):
        """phases: candidate lattices (our phase objects or ``Lattice``). ``phase_choice``: "support" (the phase
        that explains most wins; a different pole from another well-supported candidate is an ambiguity) or
        "listed_order" (the list is ordered by priority, e.g. the priors' phase list with the host lattice first);
        default from the parameters."""
        if isinstance(params, dict):                              # the dict of ``load_params``
            survey = survey if survey is not None else params.get("survey")
            params = params.get("index")
        self.P = params or IndexParams()
        self.phase_choice = phase_choice or self.P.phase_choice
        if self.phase_choice not in ("support", "listed_order"):
            raise ValueError("phase_choice %r" % (self.phase_choice,))
        self.kin = kin or Kinematics()
        self.lam_nm = float(lam_nm)
        self.tau = (float(tau_mrad[0]), float(tau_mrad[1]))
        self.plan = survey if isinstance(survey, SurveyPlan) else SurveyPlan(survey or SurveyParams(), self.kin)
        self.lattices = [p if isinstance(p, Lattice) else lattice_from_phase(p, self.lam_nm, self.P.g_min_mrad,
                                                                             self.P.g_max_mrad) for p in phases]
        self.views: list[View] = []

    # -- views
    def add_view(self, pos_mrad, I, alpha_deg: float, beta_deg: float, index: int | None = None,
                 sigma_pos=None) -> int:
        """One pattern: spot positions (n,2) mrad relative to the lattice origin (x right, y up), counts (n,), and
        the stage READBACK in degrees. ``index``: circle index of the survey plan (recorded as taken). An empty
        spot list is a valid view (it counts for the survey bookkeeping). Returns the number of views held."""
        pos = np.asarray(pos_mrad, float).reshape(-1, 2)
        inten = np.asarray(I, float).ravel()
        if len(pos) != len(inten):
            raise ValueError("positions and intensities differ in length")
        ok = np.isfinite(pos).all(1) & np.isfinite(inten) & (inten > 0)
        idx = len(self.views) if index is None else int(index)
        sg = None if sigma_pos is None else np.broadcast_to(np.asarray(sigma_pos, float), inten.shape)[ok]
        v = View(idx, float(alpha_deg), float(beta_deg), pos[ok], inten[ok],
                 self.kin.stage_rotation(float(alpha_deg), float(beta_deg)), sg)
        self.views = [u for u in self.views if u.index != idx] + [v]
        self.views.sort(key=lambda u: u.index)
        if index is not None:
            self.plan.record(idx, alpha_deg, beta_deg)
        return len(self.views)

    def reset(self) -> None:
        """Discard all views (after a recovery of the target: stale views are never mixed with new ones)."""
        self.views = []
        self.plan.reset()

    # -- pieces, exposed for tests and traces
    def rows(self):
        """All spots: folded specimen-frame vectors (n,3), counts (n,), view number (n,)."""
        g = [fold(project(v, self.tau)) for v in self.views]
        if not g or not sum(len(x) for x in g):
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
        return (np.concatenate(g), np.concatenate([v.I for v in self.views]),
                np.concatenate([np.full(len(v.I), n) for n, v in enumerate(self.views)]))

    def zones(self, R_c, lat: Lattice, a_now=0.0, b_now=0.0):
        return reachable_zones(R_c, lat.A, self.kin, a_now, b_now, max_index=self.P.max_index,
                               reference=self.P.zone_reference, hex_uv_bound=self.P.hex_uv_bound)

    def _more(self, res: TiltIndexResult, why: str) -> TiltIndexResult:
        res.reasons.append(why)
        nxt = self.plan.next_views() if len(self.views) < self.P.max_views else []
        res.next_views = nxt
        res.status = "need_more_views" if nxt else "failed"
        if not nxt:
            res.reasons.append("no further views available")
        return res

    # -- the solve
    def solve(self, a_now: float = 0.0, b_now: float = 0.0) -> TiltIndexResult:
        """Index the views held. ``a_now``, ``b_now`` (deg): current stage tilt, used only when the zone reference
        is "current"."""
        t0 = time.perf_counter()
        res = self._solve(a_now, b_now)
        res.solve_s = time.perf_counter() - t0
        return res

    def _solve(self, a_now, b_now) -> TiltIndexResult:
        P = self.P
        res = TiltIndexResult("failed", n_views=len(self.views), n_spots=int(sum(len(v.I) for v in self.views)))
        if not self.lattices:
            res.reasons.append("no candidate lattice")
            return res
        if len(self.views) < P.min_views:
            return self._more(res, "%d views, at least %d needed" % (len(self.views), P.min_views))
        g, I, _ = self.rows()
        if not len(I):
            if len(self.views) >= P.no_diffraction_views:
                res.reasons.append("no diffraction: %d views without a spot" % len(self.views))
                return res
            return self._more(res, "no spot in %d views" % len(self.views))
        refl = merge_reflections(g, I, P)
        res.n_reflections = len(refl.I)
        # every candidate lattice, every distinct orientation it offers -> position fit
        cands = []
        g_norm = np.linalg.norm(g, axis=1)
        for lat in self.lattices:
            sc0 = estimate_scale(g_norm, I, lat, P)
            for m in match_lattice(refl, lat, P, sc0):
                pf = fit_positions(self.views, m.R_c, lat, P, self.tau, sc0)
                zs = self.zones(pf.R_c, lat, a_now, b_now)
                pole = None
                if zs:
                    dz = np.asarray(zs[0]["uvw"], float) @ lat.A
                    pole = pf.R_c @ (dz / np.linalg.norm(dz))
                cands.append({"lat": lat, "match": m, "fit": pf, "zones": zs, "pole": pole})
        if not cands:
            if len(self.views) >= P.plane_min_views:
                pl = plane_intersections(refl, self.kin, P)
                if pl is not None and pl["n"] >= P.plane_min_vectors:
                    res.method = "plane_intersection"
                    res.target = {"uvw": None, "alpha": pl["alpha"], "beta": pl["beta"],
                                  "dist_mrad": math.hypot(math.radians(pl["alpha"]), math.radians(pl["beta"])) * 1e3}
                    res.notes.append("phase-free zone from %d coplanar reflections (never verified)" % pl["n"])
            return self._more(res, "no lattice matches (%d reflections from %d spots)" % (len(refl.I), len(I)))
        cands.sort(key=lambda c: (-int(c["fit"].ok), -c["fit"].support, -c["match"].support))
        if self.phase_choice == "listed_order" and cands[0]["fit"].ok:
            # the candidate list is ordered by priority (host / primary lattice first): an earlier phase that is
            # explained nearly as well as the best one is the crystal to align; the other is reported
            order = {l.name: n for n, l in enumerate(self.lattices)}
            floor = P.listed_order_support_ratio * cands[0]["fit"].support
            near = [c for c in cands if c["fit"].ok and c["fit"].support >= floor]
            first = min(near, key=lambda c: order[c["lat"].name])
            if first["lat"].name != cands[0]["lat"].name:
                res.notes.append("%s explains more (support %.1f) but %s is listed first (support %.1f)" % (
                    cands[0]["lat"].name, cands[0]["fit"].support, first["lat"].name, first["fit"].support))
                cands = [first] + [c for c in cands if c is not first]
        elif cands[0]["fit"].ok and cands[0]["pole"] is not None:
            # lattices that explain the spots equally well with the SAME pole (e.g. two cells differing by a
            # fraction of a percent): the one whose scale is closest to the calibration is reported
            same = [c for c in cands if c["fit"].ok and c["pole"] is not None
                    and c["fit"].support >= P.ambiguity_support_ratio * cands[0]["fit"].support
                    and _angle_mrad(c["pole"], cands[0]["pole"]) <= P.ambiguity_pole_mrad]
            pick = min(same, key=lambda c: abs(c["fit"].scale - 1.0))
            others = sorted({c["lat"].name for c in same} - {pick["lat"].name})
            if others:
                res.notes.append("%s fit(s) the same pole; %s has the scale closest to 1 (%.5f)" % (
                    ", ".join(others), pick["lat"].name, pick["fit"].scale))
            cands = [pick] + [c for c in cands if c is not pick]
        best = cands[0]
        res.candidates = [{"phase": c["lat"].name, "fit_ok": c["fit"].ok, "support": round(c["fit"].support, 3),
                           "n_assigned": c["fit"].n_assigned, "n_matched": c["match"].n_matched,
                           "scale": round(c["fit"].scale, 5),
                           "residual_mrad": c["fit"].residual_mrad,
                           "target": None if not c["zones"] else
                           {k: c["zones"][0][k] for k in ("uvw", "alpha", "beta")}} for c in cands[:8]]
        lat, m, pf, zs = best["lat"], best["match"], best["fit"], best["zones"]
        res.phase, res.R_c, res.n_matched, res.n_assigned = lat.name, pf.R_c, m.n_matched, pf.n_assigned
        res.residual_mrad, res.evidence, res.R_c_cov_mrad2 = pf.residual_mrad, pf.evidence, pf.cov_mrad2
        res.scale = pf.scale
        res.zones = zs
        res.method = "position_fit" if pf.ok else "lattice_match"
        if not zs:
            res.reasons.append("no reachable zone with indices up to %d" % P.max_index)
            return res if not pf.ok else self._more(res, "orientation found but no zone is reachable")
        z = zs[0]
        res.target = {k: z[k] for k in ("uvw", "alpha", "beta", "dist_mrad")}
        if not pf.ok:
            return self._more(res, pf.reason)
        d_c = np.asarray(z["uvw"], float) @ lat.A
        d_c /= np.linalg.norm(d_c)
        res.pole_shift_mrad = _angle_mrad(m.R_c @ d_c, pf.R_c @ d_c)
        # another orientation with comparable support and a different pole?
        pole = pf.R_c @ d_c
        for c in cands[1:]:
            if self.phase_choice == "listed_order" and c["lat"].name != lat.name:
                continue                                          # another phase: a second crystal, not an ambiguity
            if c["fit"].ok and c["fit"].support >= P.ambiguity_support_ratio * pf.support and c["pole"] is not None:
                zc = c["zones"][0]
                if _angle_mrad(pole, c["pole"]) > P.ambiguity_pole_mrad:
                    res.ambiguous = True
                    return self._more(res, "ambiguous: %s gives a different pole (%.2f, %.2f) deg with %.0f %% of the "
                                           "support" % (c["lat"].name, zc["alpha"], zc["beta"],
                                                        100 * c["fit"].support / max(pf.support, 1e-9)))
        # acceptance of the position fit
        ev = pf.evidence
        supported = (ev["distinct"] >= P.supported_distinct and ev["fraction"] > P.supported_fraction
                     and ev["flux_fraction"] > P.supported_flux_fraction and pf.n_assigned >= P.supported_assigned
                     and pf.residual_mrad < P.supported_residual_mrad)
        res.supported = bool(supported)
        pole_rad = math.hypot(math.radians(z["alpha"]), math.radians(z["beta"]))
        why = None
        if ev["span_mrad"] < P.coplanar_span_mrad and not (ev["fraction"] > P.coplanar_fraction
                                                         and ev["flux_fraction"] > P.coplanar_flux_fraction):
            why = "ambiguous coplanar lattice (span %.3f mrad)" % ev["span_mrad"]
        elif m.n_matched < (P.min_matched_supported if supported else P.min_matched):
            why = "only %d matched reflections" % m.n_matched
        elif pf.n_assigned < P.min_assigned_per_view * len(self.views):
            why = "only %d assigned spots in %d views" % (pf.n_assigned, len(self.views))
        elif not np.isfinite(pf.residual_mrad) or pf.residual_mrad > P.max_residual_mrad:
            why = "median residual %.4f mrad" % pf.residual_mrad
        elif res.pole_shift_mrad > (P.max_pole_shift_supported_mrad if supported else P.max_pole_shift_mrad):
            why = "the pole moved by %.1f mrad between lattice match and position fit" % res.pole_shift_mrad
        elif pole_rad > (P.max_pole_supported_rad if (supported or m.n_matched >= P.pole_supported_matched)
                         else P.max_pole_rad):
            why = "pole %.2f rad from zero tilt" % pole_rad
        if why:
            return self._more(res, why)
        res.accepted = True
        # geometric refinement and leave-views-out check
        geo = geometric_refine(self.views, pf.R_c, lat, P, d_c, self.tau, pf.scale)
        res.wrms_mrad, res.leave_out_mrad, res.origin_offset_mrad = geo.wrms_mrad, geo.leave_out_mrad, geo.offset_mrad
        if geo.ok:
            res.method = "projection"
            res.scale = geo.scale
            res.R_c = geo.R_c
            res.n_assigned = geo.n_assigned
            res.zones = self.zones(geo.R_c, lat, a_now, b_now)
            same = [q for q in res.zones if q["uvw"] == z["uvw"]]
            zf = same[0] if same else res.zones[0]
            res.target = {k: zf[k] for k in ("uvw", "alpha", "beta", "dist_mrad")}
            if geo.cov_mrad2 is not None:
                res.R_c_cov_mrad2 = geo.cov_mrad2
        formal = math.nan
        if res.R_c_cov_mrad2 is not None:
            # pole uncertainty: rotations about the two axes perpendicular to the pole
            dz = res.R_c @ d_c
            Pm = np.eye(3) - np.outer(dz, dz)
            formal = float(math.sqrt(max(np.linalg.eigvalsh(Pm @ res.R_c_cov_mrad2 @ Pm)[-1], 0.0)))
        lo = max(geo.leave_out_mrad) if geo.leave_out_mrad else math.nan
        vals = [v for v in (formal, lo) if np.isfinite(v)]
        res.sigma_pole_mrad = max(vals) if vals else None
        if not geo.ok:
            return self._more(res, geo.reason)
        checks = []
        if not (m.n_matched >= P.verified_min_matched or supported):
            checks.append("%d matched reflections and not supported" % m.n_matched)
        if geo.n_assigned < P.verified_min_assigned:
            checks.append("%d spots in the geometric fit (< %d)" % (geo.n_assigned, P.verified_min_assigned))
        if not geo.wrms_mrad < P.verified_max_wrms_mrad:
            checks.append("weighted rms %.4f mrad" % geo.wrms_mrad)
        if not lo < P.verified_max_leave_out_mrad:
            checks.append("leave-out change %.2f mrad" % lo)
        if len(self.views) <= P.early_max_views:
            if not (ev["distinct"] >= P.early_min_distinct and ev["span_mrad"] >= P.early_min_span_mrad
                    and ev["flux_fraction"] >= P.early_min_flux_fraction and pf.n_assigned >= P.early_min_assigned
                    and geo.wrms_mrad < P.early_max_wrms_mrad and lo <= P.early_max_leave_out_mrad):
                checks.append("%d views: early acceptance needs more evidence" % len(self.views))
        if checks:
            return self._more(res, "not projection verified: " + "; ".join(checks))
        res.verified, res.status = True, "verified"
        return res
