"""2-tilt stereo 3D axis solver for elongated objects (pure geometry, never sees pixels).

Reconstructs the 3D unit axis of a straight elongated object (rod, wire, needle, nanotube)
from 2+ projected 2D axis angles observed at distinct stage tilts (e.g. from ``RidgeEye``).

Coordinate Conventions
----------------------
- Detector frame (``RidgeEye``): ``x`` right, ``y`` down, ``angle_rad = atan2(dy, dx)``
  in ``(-pi/2, pi/2]``.
- ``K_stage_to_image`` (2x2 invertible matrix, from instrument config
  ``stage_xy -> image_shift_detector``): maps a 2D stage/beam displacement ``(dx, dy)``
  to detector displacement ``d_det = K @ v_beam``. Thus a detector direction
  ``d_det = (cos(angle_rad), sin(angle_rad))`` maps into the beam/stage ``(x, y)`` plane
  via ``v_beam = K^{-1} @ d_det`` (normalized). Because an undirected axis is invariant
  under sign flip ``v -> -v``, overall sign cancels while rotation, scaling, and reflection
  (``det(K) = -1``) are handled exactly.
- Stage kinematics (``Kinematics.stage_rotation``): ``R_s(alpha, beta) = rot_y(beta) @ rot_x(alpha)``
  maps specimen-frame 3D vectors to beam/column-frame 3D vectors.

Why Rotating About the Stage Axis PARALLEL to the Rod Maximizes Sensitivity
---------------------------------------------------------------------------
Let a unit 3D rod in the specimen frame have azimuth ``phi`` and elevation ``e``:
    ``a = (cos(e) cos(phi), cos(e) sin(phi), sin(e))``.
At stage tilt ``(alpha, beta)``, its projected 2D angle ``theta`` in the beam ``(x, y)``
plane satisfies:

1. **Alpha tilt** (rotation about the stage x-axis, ``R_x(alpha)``):
       ``a_b = (a_x, a_y cos(alpha) - a_z sin(alpha), a_y sin(alpha) + a_z cos(alpha))``
       ``tan(theta) = (a_y cos(alpha) - a_z sin(alpha)) / a_x``
       ``|d(theta)/d(alpha)|_{0} = |tan(e)| * |cos(phi)| = |tan(e)| * |v_x|``.
   Equivalently, the rotated plane normal ``n(alpha) = R_x(alpha)^T (-sin phi, cos phi, 0)^T``
   acquires z-component ``cos(phi) sin(alpha)``, giving singular value
   ``s_1 ≈ sqrt(2) * |v_x| * |sin(Delta alpha)|`` for symmetric ``±Delta alpha`` tilts.

2. **Beta tilt** (rotation about the stage y-axis, ``R_y(beta)``):
       ``a_b = (a_x cos(beta) + a_z sin(beta), a_y, -a_x sin(beta) + a_z cos(beta))``
       ``cot(theta) = (a_x cos(beta) + a_z sin(beta)) / a_y``
       ``|d(theta)/d(beta)|_{0} = |tan(e)| * |sin(phi)| = |tan(e)| * |v_y|``.
   Equivalently, ``n(beta) = R_y(beta)^T (-sin phi, cos phi, 0)^T`` acquires z-component
   ``-sin(phi) sin(beta)``, giving ``s_1 ≈ sqrt(2) * |v_y| * |sin(Delta beta)|``.

Thus rotating about the stage axis **parallel** to the projected rod (alpha when
``|v_x| >= |v_y|``, beta when ``|v_y| > |v_x|``) guarantees ``max(|v_x|, |v_y|) >= 1/sqrt(2)``
and maximizes out-of-plane elevation sensitivity (whereas rotating about the perpendicular
axis leaves a rod aligned with the tilt plane's normal completely invariant in projected
angle, ``s_1 = 0``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from emloop.solvers.zone_planner import Kinematics

_DEFAULT_KIN = Kinematics()


@dataclass
class StereoAxisResult:
    """Reconstructed 3D axis from multi-tilt 2D projected ridge orientations."""

    ok: bool
    axis_specimen: np.ndarray
    axis_beam: np.ndarray
    azimuth_deg: float
    elevation_mrad: float
    sigma_rad: float
    singular_values: list[float] = field(default_factory=list)
    reason: str = ""


def _fail_stereo(reason: str, singular_values: list[float] | None = None) -> StereoAxisResult:
    return StereoAxisResult(
        ok=False,
        axis_specimen=np.full(3, np.nan, dtype=float),
        axis_beam=np.full(3, np.nan, dtype=float),
        azimuth_deg=float("nan"),
        elevation_mrad=float("nan"),
        sigma_rad=float("nan"),
        singular_values=list(singular_values) if singular_values is not None else [],
        reason=reason,
    )


def detector_angle_to_beam_vec(
    angle_rad: float,
    K_stage_to_image: np.ndarray | None = None,
) -> np.ndarray:
    """Map a 2D ridge angle (rad, detector frame: x right, y down) to a unit 2D vector in the beam/stage xy-plane.

    When ``K_stage_to_image`` is ``None``, assumes identity (``angle_rad`` already expressed
    in the beam/stage xy-plane).
    """
    ang = float(angle_rad)
    if not math.isfinite(ang):
        raise ValueError(f"angle_rad must be finite, got {angle_rad!r}")
    d_det = np.array([math.cos(ang), math.sin(ang)], dtype=float)
    if K_stage_to_image is None:
        return d_det
    K = np.asarray(K_stage_to_image, dtype=float)
    if K.shape != (2, 2) or not np.isfinite(K).all():
        raise ValueError(f"K_stage_to_image must be a finite (2, 2) matrix, got shape {K.shape}")
    if abs(float(np.linalg.det(K))) < 1e-12:
        raise ValueError("K_stage_to_image is singular")
    v = np.linalg.solve(K, d_det)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        raise ValueError("mapped beam vector has zero norm")
    return v / norm


def _clipped_deltas_for_axis(
    center_deg: float,
    tilt_deg: float,
    lim: tuple[float, float],
    margin_deg: float,
) -> tuple[float, float]:
    """Return two distinct relative tilt offsets ``(d_neg, d_pos)`` keeping ``center + d`` inside limits."""
    lo = float(lim[0]) + float(margin_deg)
    hi = float(lim[1]) - float(margin_deg)
    if lo >= hi:
        return 0.0, 0.0
    c = float(center_deg)
    t = abs(float(tilt_deg))
    d_neg = max(lo, min(hi, c - t)) - c
    d_pos = max(lo, min(hi, c + t)) - c
    # If one side is completely pinned against a holder limit, place the second pose on the free side
    if abs(d_pos) < 1e-6 and abs(d_neg) > 1e-6:
        d_pos = 0.5 * d_neg
    elif abs(d_neg) < 1e-6 and abs(d_pos) > 1e-6:
        d_neg = 0.5 * d_pos
    return float(d_neg), float(d_pos)


def choose_stereo_tilt_axis(
    angle_rad: float,
    K_stage_to_image: np.ndarray | None = None,
    tilt_deg: float = 10.0,
    current_pose_deg: tuple[float, float] = (0.0, 0.0),
    kin: Kinematics | None = None,
) -> list[tuple[float, float]]:
    """Choose the stage tilt axis parallel to the projected rod to maximize stereo elevation sensitivity.

    Returns two relative stage-tilt deltas ``[(da_1, db_1), (da_2, db_2)]`` (deg) relative to
    ``current_pose_deg = (alpha0, beta0)``, clipped strictly inside ``Kinematics`` tilt limits
    (with ``margin_deg``). At ``(0, 0)`` with default limits this is ``[(-tilt_deg, 0.0), (+tilt_deg, 0.0)]``
    when ``|v_x| >= |v_y|`` (alpha tilt) and ``[(0.0, -tilt_deg), (0.0, +tilt_deg)]`` when
    ``|v_y| > |v_x|`` (beta tilt).
    """
    k = kin or _DEFAULT_KIN
    v = detector_angle_to_beam_vec(angle_rad, K_stage_to_image)
    a0, b0 = float(current_pose_deg[0]), float(current_pose_deg[1])
    t = abs(float(tilt_deg))

    da_neg, da_pos = _clipped_deltas_for_axis(a0, t, k.alpha_lim, k.margin_deg)
    db_neg, db_pos = _clipped_deltas_for_axis(b0, t, k.beta_lim, k.margin_deg)

    # Effective stereo conditioning proxy: |v_axis| * sin(effective_span / 2)
    span_a = abs(da_pos - da_neg)
    span_b = abs(db_pos - db_neg)
    score_a = abs(float(v[0])) * math.sin(math.radians(0.5 * span_a))
    score_b = abs(float(v[1])) * math.sin(math.radians(0.5 * span_b))

    if score_a >= score_b:
        return [(da_neg, 0.0), (da_pos, 0.0)]
    return [(0.0, db_neg), (0.0, db_pos)]


def solve_stereo_axis(
    poses_deg,
    detector_angles_rad,
    K_stage_to_image: np.ndarray | None = None,
    kin: Kinematics | None = None,
    ref_pose_deg: tuple[float, float] | None = None,
    min_s1: float = 0.10,
    max_s2: float = 0.02,
    max_abs_z: float = 0.35,
    angle_sigma_rad: float = math.radians(0.15),
) -> StereoAxisResult:
    """Reconstruct the 3D unit axis of an elongated object from 2+ tilted 2D projections.

    Each pose ``(alpha_i, beta_i)`` and measured 2D direction ``v_i = (v_x, v_y)`` in the
    beam xy-plane constrains the 3D specimen-frame axis ``a`` to lie perpendicular to
    ``n_i = R_s(alpha_i, beta_i)^T @ (-v_y, v_x, 0)^T``. Stacking ``n_i^T`` into ``N`` (M x 3)
    and taking the right singular vector corresponding to the smallest singular value yields
    the least-squares 3D unit axis ``a = V[-1]``.

    The returned ``StereoAxisResult`` can be fed directly into orientation priors as
    ``stereo_axis_prior={"axis_beam": res.axis_beam, "sigma_rad": res.sigma_rad}``.
    """
    k = kin or _DEFAULT_KIN
    poses = np.asarray(poses_deg, dtype=float)
    angles = np.asarray(detector_angles_rad, dtype=float).reshape(-1)
    if poses.ndim != 2 or poses.shape[1] != 2:
        return _fail_stereo(f"poses_deg must have shape (M, 2), got {poses.shape}")
    M = len(poses)
    if M < 2:
        return _fail_stereo(f"need at least 2 poses for stereo axis, got {M}")
    if len(angles) != M:
        return _fail_stereo(f"poses_deg length ({M}) != detector_angles_rad length ({len(angles)})")
    if not (np.isfinite(poses).all() and np.isfinite(angles).all()):
        return _fail_stereo("non-finite poses or angles")

    normals = np.empty((M, 3), dtype=float)
    try:
        for i in range(M):
            vx, vy = detector_angle_to_beam_vec(float(angles[i]), K_stage_to_image)
            R_s = k.stage_rotation(float(poses[i, 0]), float(poses[i, 1]))
            # Specimen-frame plane normal: R_s^T @ (-vy, vx, 0)^T = (-vy, vx, 0) @ R_s
            n = np.array([-vy, vx, 0.0], dtype=float) @ R_s
            n_norm = float(np.linalg.norm(n))
            if n_norm <= 1e-12:
                return _fail_stereo("degenerate projection normal")
            normals[i] = n / n_norm
    except ValueError as exc:
        return _fail_stereo(str(exc))

    _, s, Vt = np.linalg.svd(normals, full_matrices=True)
    sv_list = [float(x) for x in s]

    if len(s) < 2 or float(s[1]) < float(min_s1):
        return _fail_stereo(
            f"ill-conditioned stereo baseline (s1={float(s[1]) if len(s) >= 2 else 0.0:.4f} < {min_s1:.4f})",
            singular_values=sv_list,
        )
    if len(s) >= 3 and float(s[2]) > float(max_s2):
        return _fail_stereo(
            f"inconsistent 3D plane intersection (s2={float(s[2]):.4f} > {max_s2:.4f})",
            singular_values=sv_list,
        )

    axis_spec = Vt[-1].copy()
    axis_spec /= float(np.linalg.norm(axis_spec))

    # Canonical hemisphere for undirected axis: y >= 0 (or x >= 0 if y == 0)
    if axis_spec[1] < -1e-12 or (abs(axis_spec[1]) <= 1e-12 and axis_spec[0] < 0.0):
        axis_spec = -axis_spec

    if abs(float(axis_spec[2])) > float(max_abs_z):
        return _fail_stereo(
            f"elevation |a_z|={abs(float(axis_spec[2])):.4f} exceeds max_abs_z={max_abs_z:.4f}",
            singular_values=sv_list,
        )

    ref = (float(poses[0, 0]), float(poses[0, 1])) if ref_pose_deg is None else (float(ref_pose_deg[0]), float(ref_pose_deg[1]))
    if not (math.isfinite(ref[0]) and math.isfinite(ref[1])):
        return _fail_stereo("non-finite ref_pose_deg", singular_values=sv_list)
    axis_beam = k.stage_rotation(ref[0], ref[1]) @ axis_spec
    axis_beam /= float(np.linalg.norm(axis_beam))

    azimuth_deg = float(math.degrees(math.atan2(float(axis_spec[1]), float(axis_spec[0]))))
    elevation_mrad = float(1000.0 * math.asin(max(-1.0, min(1.0, float(axis_spec[2])))))

    # First-order angular uncertainty propagation through SVD tangent-plane information
    s2_rms = float(s[2]) / math.sqrt(max(M - 2, 1)) if len(s) >= 3 else 0.0
    sigma_obs = math.hypot(max(float(angle_sigma_rad), 0.0), s2_rms)
    sigma_rad = float(math.hypot(sigma_obs / max(float(s[0]), 1e-12), sigma_obs / max(float(s[1]), 1e-12)))

    return StereoAxisResult(
        ok=True,
        axis_specimen=axis_spec,
        axis_beam=axis_beam,
        azimuth_deg=azimuth_deg,
        elevation_mrad=elevation_mrad,
        sigma_rad=sigma_rad,
        singular_values=sv_list,
        reason="",
    )
