"""Zone planner (solver): crystal orientation -> stage tilt targets for every reachable low-index zone, and a
backlash-safe approach plan. Never sees pixels.

Holder kinematics come from the configuration (``kinematics``): the specimen->beam rotation for stage tilts and the
tilt limits. The default kinematics ``rot_y(beta) @ rot_x(alpha)`` is the EDMORE twin's convention (status
``source_read``, twin ``multiscale/fields.py: stage_rotation``); a real holder supplies its own.

Backlash rule: tilt readback is the true tilt, and a reversal loses 0.02-0.08 deg (measured). So every final approach
runs in ONE direction per axis (``approach_sign``): pre-position short of the target on the approach side, then step
forward; after the move read back and, if still short, step forward again; never reverse to correct an overshoot
smaller than the tolerance.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(b):
    c, s = math.cos(b), math.sin(b)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


@dataclass(frozen=True)
class Kinematics:
    """Holder kinematics (configuration). Angles in degrees."""
    alpha_lim: tuple[float, float] = (-70.0, 70.0)
    beta_lim: tuple[float, float] = (-30.0, 30.0)
    convention: str = "rot_y(beta)@rot_x(alpha)"     # status: source_read (EDMORE twin)
    margin_deg: float = 1.0                            # keep this far inside the limits

    def stage_rotation(self, a_deg, b_deg):
        if self.convention != "rot_y(beta)@rot_x(alpha)":
            raise NotImplementedError(self.convention)
        return rot_y(math.radians(b_deg)) @ rot_x(math.radians(a_deg))

    def tilts_for(self, v):
        """(alpha, beta) deg that bring unit specimen-frame direction v onto +z, or None if unreachable."""
        v = np.asarray(v, float) / np.linalg.norm(v)
        a = math.degrees(math.atan2(v[1], v[2]))
        b = -math.degrees(math.asin(max(-1.0, min(1.0, v[0]))))
        lo_a, hi_a = self.alpha_lim[0] + self.margin_deg, self.alpha_lim[1] - self.margin_deg
        lo_b, hi_b = self.beta_lim[0] + self.margin_deg, self.beta_lim[1] - self.margin_deg
        if lo_a <= a <= hi_a and lo_b <= b <= hi_b:
            return a, b
        return None


def is_hexagonal(A: np.ndarray, tol: float = 1e-3) -> bool:
    """True for a hexagonal / trigonal cell in the standard setting (|a1| = |a2|, gamma = 120 deg, c normal)."""
    A = np.asarray(A, float)
    n = np.linalg.norm(A, axis=1)
    cg = float(A[0] @ A[1]) / (n[0] * n[1])
    return bool(abs(n[0] - n[1]) < tol * n[0] and abs(cg + 0.5) < tol
                and abs(float(A[2] @ A[0])) < tol * n[2] * n[0] and abs(float(A[2] @ A[1])) < tol * n[2] * n[1])


def zone_list(A: np.ndarray, max_index: int = 3, hex_uv_bound: int | None = None):
    """Primitive [uvw] with |u|,|v|,|w| <= max_index; returns (uvw int array, unit Cartesian crystal directions).
    ``hex_uv_bound``: for a hexagonal cell additionally require |u - v| <= bound (three-index [uvw] with a larger
    difference are high-index directions in the four-index notation); ignored for other cells and when None."""
    r = range(-max_index, max_index + 1)
    uvw = np.array([u for u in itertools.product(r, repeat=3) if any(u) and math.gcd(*[abs(x) for x in u]) == 1], int)
    if hex_uv_bound is not None and is_hexagonal(A):
        uvw = uvw[np.abs(uvw[:, 0] - uvw[:, 1]) <= int(hex_uv_bound)]
    d = uvw @ np.asarray(A, float)
    return uvw, d / np.linalg.norm(d, axis=1, keepdims=True)


def reachable_zones(R_c, A, kin: Kinematics, a_now=0.0, b_now=0.0, max_index=3, index_weight_mrad=0.0,
                    reference: str = "current", hex_uv_bound: int | None = None):
    """All reachable zones sorted by tilt distance from the reference stage tilt (mrad, angle between beam
    directions), plus an optional penalty per unit index sum (prefers low-index zones). Each: dict(uvw, alpha, beta,
    dist_mrad). ``reference``: "current" = distance from (a_now, b_now) (default); "zero" = distance from zero stage
    tilt whatever the current tilt is. ``hex_uv_bound``: see ``zone_list``."""
    if reference not in ("current", "zero"):
        raise ValueError("reference must be 'current' or 'zero', not %r" % (reference,))
    if reference == "zero":
        a_now, b_now = 0.0, 0.0
    uvw, d = zone_list(A, max_index, hex_uv_bound)
    v = d @ np.asarray(R_c, float).T                              # specimen frame
    Rn = kin.stage_rotation(a_now, b_now)
    out = []
    for k in range(len(uvw)):
        for sgn in (1.0, -1.0):
            t = kin.tilts_for(sgn * v[k])
            if t is None:
                continue
            Rt = kin.stage_rotation(*t)
            # angle between the beam directions in the specimen frame at the two tilts
            bz_now = Rn.T @ np.array([0, 0, 1.0])
            bz_t = Rt.T @ np.array([0, 0, 1.0])
            dist = math.acos(max(-1.0, min(1.0, float(bz_now @ bz_t)))) * 1e3
            out.append({"uvw": [int(x) for x in sgn * uvw[k]], "alpha": t[0], "beta": t[1], "dist_mrad": dist,
                        "index_sum": int(np.abs(uvw[k]).sum()),
                        "cost": dist + index_weight_mrad * int(np.abs(uvw[k]).sum())})
    out.sort(key=lambda z: z["cost"])
    return out


def approach_plan(a_now, b_now, a_t, b_t, approach_sign=(+1, +1), pre_deg=0.3, short_mrad=0.0):
    """Moves (alpha, beta) deg: pre-position on the approach side, then onto the target (minus `short_mrad` along the
    approach direction, for a near-zone refinement pattern taken before the last forward step)."""
    sa, sb = approach_sign
    short = math.degrees(short_mrad * 1e-3)
    a_f, b_f = a_t - sa * short, b_t - sb * short
    moves = []
    if (a_f - a_now) * sa < pre_deg * 0.5 or (b_f - b_now) * sb < pre_deg * 0.5:
        moves.append((a_f - sa * pre_deg, b_f - sb * pre_deg))     # go below the target on the approach side
    moves.append((a_f, b_f))
    return moves


def correction(a_read, b_read, a_t, b_t, approach_sign=(+1, +1), tol_mrad=0.15):
    """After a move, read back and decide: forward step (no reversal) if short by > tol, None if within tol or
    overshot (an overshoot below the tolerance is accepted; above it -> re-approach from the pre-position)."""
    sa, sb = approach_sign
    da = math.radians(a_t - a_read) * 1e3 * sa
    db = math.radians(b_t - b_read) * 1e3 * sb
    if abs(da) <= tol_mrad and abs(db) <= tol_mrad:
        return None
    if da < -tol_mrad or db < -tol_mrad:
        return "reapproach"
    return (a_t if da > tol_mrad else a_read, b_t if db > tol_mrad else b_read)


def beam_angle_mrad(kin: Kinematics, a0, b0, a1, b1) -> float:
    """Angle (mrad) between the beam directions in the specimen frame at two stage tilts (deg)."""
    z = np.array([0.0, 0.0, 1.0])
    v0, v1 = kin.stage_rotation(a0, b0).T @ z, kin.stage_rotation(a1, b1).T @ z
    return math.atan2(float(np.linalg.norm(np.cross(v0, v1))), float(v0 @ v1)) * 1e3


def offset_to_total_mrad(residual_axis_mrad: float, residual_other_mrad: float, total_mrad: float, sign: int) -> float:
    """Forward move d >= 0 (mrad, along one tilt axis, direction ``sign``) that puts the beam ``total_mrad`` from the
    zone, given where it is now: residual (current - zone) along that axis and along the other one. Solves
    (r_axis + sign d)^2 + r_other^2 = total^2 for the forward root. Already at or beyond ``total_mrad``: 0."""
    ra, ro, T, s = float(residual_axis_mrad), float(residual_other_mrad), float(total_mrad), (1 if sign >= 0 else -1)
    if math.hypot(ra, ro) >= T:
        return 0.0
    root = math.sqrt(T * T - ro * ro)
    return float(max(0.0, s * (s * root - ra)))


def post_align_offset(a_deg, b_deg, offset_mrad, approach_sign=(+1, +1), kin: Kinematics | None = None,
                      axes=("alpha", "beta")):
    """A deliberate tilt of ``offset_mrad`` (beam direction, specimen frame) away from the current tilt, as ONE
    single-axis move that continues in the approach direction of that axis (no reversal, so no backlash loss; the
    usual read-back + forward-correction rule of ``correction`` applies afterwards).

    Alpha moves the beam by d_alpha * cos(beta) under ``rot_y(beta) @ rot_x(alpha)``, beta by d_beta, so the alpha
    step is offset / cos(beta). The first axis of ``axes`` whose forward target stays inside the tilt limits (with
    the kinematics margin) is used. Returns dict(axis, alpha, beta, sign) in degrees, or None (offset <= 0, or no
    forward move fits inside the limits: a reversing move is never planned)."""
    if not (offset_mrad and offset_mrad > 0):
        return None
    kin = kin or Kinematics()
    sa, sb = approach_sign
    step = math.degrees(offset_mrad * 1e-3)
    for ax in axes:
        if ax == "alpha":
            a, b, s = a_deg + sa * step / max(math.cos(math.radians(b_deg)), 1e-6), b_deg, sa
            ok = kin.alpha_lim[0] + kin.margin_deg <= a <= kin.alpha_lim[1] - kin.margin_deg
        else:
            a, b, s = a_deg, b_deg + sb * step, sb
            ok = kin.beta_lim[0] + kin.margin_deg <= b <= kin.beta_lim[1] - kin.margin_deg
        if ok:
            return {"axis": ax, "alpha": a, "beta": b, "sign": int(s)}
    return None
