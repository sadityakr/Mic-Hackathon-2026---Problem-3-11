"""Height (eucentric) solver (pure functions; never sees pixels).

Two observation models, fused as independent scalar Gaussian measurements of the height error zE (um):

1. Beam-tilt pair (primary, S1): A = D * M  (see ``beam_tilt``), D = zE * k_z + defocus_setting_offset, where k_z is
   the configured response ``stage_z -> defocus`` (1 um of z error = 1 um of defocus; status from configuration).
   -> zE = (D - delta_nominal) / k_z.
2. Stage-tilt walk (free check during any tilt the run makes anyway): the view moves by
   zE * R_tilt @ (d sin(beta), d sin(alpha))   (um * rad = um), R_tilt = configured map from the stage tilt-walk
   frame to the detector (rotation/handedness).  -> zE by least squares on the observed image shift.
   Uses differences only (the constant z-coupling offsets cancel); fit against the TILT READBACK.

3. Stage-tilt PAIRS (stages/height_pairs.py; second half of this module): one height per pair from the shift
   projected on the walk direction, gates on the registration, sign check of a z move, and the joint solve of the
   holder height error and the relief of the tracked features from crossed diagonal pairs.

The solver returns zE with sigma and the z action (stage z -= zE); it never trusts a single route when both are
available: the innovation (disagreement in sigmas) is reported so the stage can request one more frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .beam_tilt import defocus_from_A


def zE_from_tilt_pair(A, M, delta_nominal_um=0.0, k_z=1.0, sigma_A=None):
    D, sD, resid = defocus_from_A(A, M, sigma_A)
    return (D - delta_nominal_um) / k_z, sD / abs(k_z), dict(D_um=D, consistency_resid=resid)


def zE_from_walk(shifts_nm, dsin_ab, R_walk, cov_nm2=None):
    """shifts_nm: list of observed image displacements (detector nm) for stage-tilt changes with
    dsin_ab = list of (d sin alpha, d sin beta).  Model: s = zE[um]*1e3 * R_walk @ (d sin beta, d sin alpha)."""
    S = np.asarray(shifts_nm, float).reshape(-1, 2)
    G = np.asarray(dsin_ab, float).reshape(-1, 2)
    R = np.asarray(R_walk, float)
    u = np.array([R @ np.array([g[1], g[0]]) for g in G]) * 1e3     # nm per um of zE
    uu = float(np.sum(u * u))
    zE = float(np.sum(u * S) / uu)
    res = S - zE * u
    dof = max(S.size - 1, 1)
    s2 = float(np.sum(res ** 2) / dof)
    if cov_nm2 is not None:
        s2 = max(s2, float(np.mean([np.trace(np.asarray(c)) / 2 for c in cov_nm2])))
    return zE, float(np.sqrt(s2 / uu)), dict(resid_nm=float(np.sqrt(s2)))


def fuse(estimates):
    """Inverse-variance fusion of [(value, sigma), ...]; returns (mean, sigma, chi2 of the inputs)."""
    v = np.array([e[0] for e in estimates], float)
    s = np.array([max(e[1], 1e-9) for e in estimates], float)
    w = 1 / s ** 2
    m = float(np.sum(w * v) / np.sum(w))
    chi2 = float(np.sum(w * (v - m) ** 2))
    return m, float(np.sqrt(1 / np.sum(w))), chi2


# ----------------------------------------------------------------------------------------------- stage-tilt pairs
# Eucentric height from the image displacement between two frames taken at two stage tilts (no other change).
# Model of the walk (same as ``zE_from_walk`` and ``solvers.motion.walk_jacobian`` with independent axes):
#     displacement [nm] = zE [um] * 1e3 * K @ (d sin beta, d sin alpha)
# K (2x2): detector displacement per unit of the stage walk frame, from the configuration; its second column is the
# direction a positive height error moves the image under alpha, its first column the same for beta.
# Sign convention: the correction is  stage z -= zE.


@dataclass(frozen=True)
class PairHeight:
    zE_um: float
    sigma_um: float
    valid: bool
    reason: str = ""
    kind: str = ""                     # "alpha", "beta" or "diagonal"
    zE_alpha_um: float = float("nan")  # height read from each axis of a diagonal pair
    zE_beta_um: float = float("nan")
    transverse_nm: float = 0.0         # displacement not explained by the walk (single-axis pair)
    dsin: tuple = (0.0, 0.0)           # (d sin alpha, d sin beta), from the tilt readback
    info: dict = field(default_factory=dict)


def tilt_dsin(before_rad, after_rad) -> tuple:
    """(d sin alpha, d sin beta) between two tilt readbacks (alpha, beta) in rad."""
    return (float(np.sin(after_rad[0]) - np.sin(before_rad[0])), float(np.sin(after_rad[1]) - np.sin(before_rad[1])))


def zE_from_pair(shift_nm, before_rad, after_rad, K_walk, cov_nm2=None, *, min_dsin=0.002, transverse_abs_nm=6.0,
                 transverse_rel=0.04, agree_abs_um=0.1, agree_rel=0.05, bound_um=None, sign=1.0) -> PairHeight:
    """Height error from one tilt pair. An axis is used when |d sin| >= min_dsin.

    Single-axis pair: zE = (component of the shift along that axis' walk direction) / (1e3 * d sin); the component
    along the other direction must stay below transverse_abs + transverse_rel * |along| (else the registration found
    something that is not a height walk). Diagonal pair: one estimate per axis; they must agree within
    agree_abs + agree_rel * |mean|, and the result is their mean. ``bound_um``: largest plausible |zE| for this pair.
    ``sign``: run-local sign of the walk (-1 after a wrong sign was detected on the spot)."""
    s = np.asarray(shift_nm, float).reshape(2)
    da, db = tilt_dsin(before_rad, after_rad)
    comp = np.linalg.solve(np.asarray(K_walk, float), s) * float(sign)      # (along beta, along alpha) in nm
    C = np.eye(2) * 1.0 if cov_nm2 is None else np.asarray(cov_nm2, float).reshape(2, 2)
    Ki = np.linalg.inv(np.asarray(K_walk, float))
    sc = np.sqrt(np.clip(np.diag(Ki @ C @ Ki.T), 0, None))                  # sigma of (along beta, along alpha)
    use_a, use_b = abs(da) >= min_dsin, abs(db) >= min_dsin
    za = comp[1] / (1e3 * da) if use_a else float("nan")
    zb = comp[0] / (1e3 * db) if use_b else float("nan")
    sa = sc[1] / (1e3 * abs(da)) if use_a else float("inf")
    sb = sc[0] / (1e3 * abs(db)) if use_b else float("inf")
    base = dict(zE_alpha_um=float(za), zE_beta_um=float(zb), dsin=(da, db))
    if not (use_a or use_b):
        return PairHeight(float("nan"), float("inf"), False, "tilt change too small (|d sin| < %g)" % min_dsin, **base)
    if use_a and use_b:
        z, sig, kind, trans = 0.5 * (za + zb), 0.5 * float(np.hypot(sa, sb)), "diagonal", 0.0
        if abs(za - zb) > agree_abs_um + agree_rel * abs(z):
            return PairHeight(float(z), max(sig, abs(za - zb) / 2), False,
                              "axes disagree: alpha %.4f um, beta %.4f um" % (za, zb), kind, **base)
    else:
        z, sig, kind = (za, sa, "alpha") if use_a else (zb, sb, "beta")
        along, trans = (comp[1], comp[0]) if use_a else (comp[0], comp[1])
        if abs(trans) > transverse_abs_nm + transverse_rel * abs(along):
            return PairHeight(float(z), float(sig), False, "transverse shift %.1f nm (along %.1f nm)" % (trans, along),
                              kind, transverse_nm=float(trans), **base)
    if bound_um is not None and abs(z) > bound_um:
        return PairHeight(float(z), float(sig), False, "|zE| %.3f um above the bound %.3f um" % (abs(z), bound_um),
                          kind, transverse_nm=float(trans), **base)
    return PairHeight(float(z), float(sig), True, "", kind, transverse_nm=float(trans), **base)


def align_walk(K_walk, shift_nm, before_rad, after_rad, tol_deg=10.0, max_deg=30.0):
    """Walk direction measured on the spot. The displacement of a pair should lie along K @ (d sin b, d sin a); the
    angle between the two (modulo 180 deg: the sign is the height's) is the rotation of the image against the
    configuration. -> (K to use, rotation_deg, status) with status ``config`` (within tol: K unchanged),
    ``measured`` (K rotated onto the observed direction) or ``rejected`` (beyond max_deg: not a height walk)."""
    K = np.asarray(K_walk, float)
    da, db = tilt_dsin(before_rad, after_rad)
    pred = K @ np.array([db, da])
    s = np.asarray(shift_nm, float).reshape(2)
    if np.hypot(*pred) <= 0 or np.hypot(*s) <= 0:
        return K, 0.0, "config"
    d = float(np.degrees(np.arctan2(pred[0] * s[1] - pred[1] * s[0], pred @ s)))
    d = (d + 90.0) % 180.0 - 90.0                                 # direction only, sign-agnostic
    if abs(d) <= tol_deg:
        return K, d, "config"
    if abs(d) > max_deg:
        return K, d, "rejected"
    r = np.radians(d)
    return np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]) @ K, d, "measured"


def assess_move(zE_before_um, zE_after_um, sigma_after_um=0.0, *, k_sigma=3.0, tol_um=0.005, max_ratio=0.5,
                wrong_sign_ratio=(1.5, 2.6)):
    """Did the z move made on ``zE_before`` reduce the error? -> (verdict, realised gain) with gain = 1 - after/before
    (1 = the move removed the error, -1 = it doubled it). ``ok``: |after| <= max(k sigma, tol, max_ratio |before|);
    ``wrong_sign``: after / before within wrong_sign_ratio (about 2: the move went the wrong way) and the error
    before the move was itself significant (above the same noise level); else ``inconsistent``."""
    b, a = float(zE_before_um), float(zE_after_um)
    gain = 1.0 - a / b if b != 0 else float("nan")
    floor = max(k_sigma * sigma_after_um, tol_um)
    if abs(a) <= max(floor, max_ratio * abs(b)):
        return "ok", gain
    if abs(b) > floor and wrong_sign_ratio[0] <= a / b <= wrong_sign_ratio[1]:
        return "wrong_sign", gain
    return "inconsistent", gain


def bounded_z(z_now_m, zE_um, *, max_step_um, max_abs_um, z_range_m=None):
    """Stage z after ``z -= zE``, or (None, reason) when the step or the result leaves the allowed range."""
    if not np.isfinite(zE_um) or abs(zE_um) > max_step_um:
        return None, "z step %.3f um above the bound %.3f um" % (abs(zE_um), max_step_um)
    z = float(z_now_m) - float(zE_um) * 1e-6
    if abs(z) > max_abs_um * 1e-6 or (z_range_m is not None and not z_range_m[0] <= z <= z_range_m[1]):
        return None, "stage z %.2f um outside the allowed range" % (z * 1e6)
    return z, ""


def _walk_frame(alpha, beta):
    """Position, in the stage walk frame, of image content per unit of [holder height error, relief] at tilt
    (alpha, beta) in rad. With R = Ry(beta) Rx(alpha) (specimen -> column, as ``zone_planner.Kinematics``):
    a holder height error displaces the specimen plane by (sin beta, sin alpha, 0) and that displacement is seen
    projected by R; a feature at height h above the plane sits at R (0, 0, h) and is seen with the opposite sign.
    To first order: holder (beta, alpha), relief (-beta, alpha)."""
    ca, sa, cb, sb = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta)
    return np.array([[sb * (cb + sa * sa), -sb * ca],
                     [ca * sa, sa]])


@dataclass(frozen=True)
class JointHeight:
    z_um: float                        # remaining holder height error after all moves made so far
    relief_um: float                   # height of the tracked features above the plane the holder moves
    cov: np.ndarray                    # (2, 2) um^2
    cond: float
    valid: bool
    reason: str = ""

    @property
    def sigma_um(self) -> float:
        return float(np.sqrt(max(self.cov[0, 0], 0.0)))


def joint_height(pairs, K_walk, *, max_cond=80.0, max_remainder_um=0.08, max_relief_um=0.09, sign=1.0) -> JointHeight:
    """Holder height error and relief from two or more tilt pairs, least squares.

    pairs: dicts with ``shift_nm`` (2,), ``cov_nm2`` (2, 2), ``before`` / ``after`` (alpha, beta) rad, ``z_after_um``
    = total z correction applied AFTER the pair was measured (so its holder error was z + z_after_um), and an optional
    ``weight``. Two unknowns: the remaining holder error z and the relief. A feature above the plane moves the alpha
    and the beta estimate of a diagonal pair in opposite directions; two crossed diagonals separate the two."""
    K = np.asarray(K_walk, float) * float(sign)
    N, rhs = np.zeros((2, 2)), np.zeros(2)
    for p in pairs:
        J = 1e3 * K @ (_walk_frame(*p["after"]) - _walk_frame(*p["before"]))     # nm per um of (z, relief)
        W = float(p.get("weight", 1.0)) * np.linalg.inv(np.asarray(p["cov_nm2"], float).reshape(2, 2))
        y = np.asarray(p["shift_nm"], float).reshape(2) - J[:, 0] * float(p.get("z_after_um", 0.0))
        N += J.T @ W @ J
        rhs += J.T @ W @ y
    cond = float(np.linalg.cond(N)) if np.all(np.isfinite(N)) else float("inf")
    if not np.isfinite(cond) or cond > max_cond ** 2:              # cond(N) = cond(design)^2
        return JointHeight(float("nan"), float("nan"), np.full((2, 2), np.inf), float(np.sqrt(cond)), False,
                           "ill-conditioned (%.0f > %.0f)" % (np.sqrt(cond), max_cond))
    cov = np.linalg.inv(N)
    z, r = cov @ rhs
    reason = ""
    if abs(z) > max_remainder_um:
        reason = "remainder %.4f um above %.3f" % (abs(z), max_remainder_um)
    elif abs(r) > max_relief_um:
        reason = "relief %.4f um above %.3f" % (abs(r), max_relief_um)
    return JointHeight(float(z), float(r), cov, float(np.sqrt(cond)), not reason, reason)
