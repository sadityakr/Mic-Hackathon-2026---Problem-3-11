"""Robust specimen motion solver (pure physics/math; never sees pixels or instrument adapters).

State vector: ``[height_um, drift_x_nm_s, drift_y_nm_s]``.
Units: degrees (stage tilts), seconds (dt), micrometres (eucentric height z), nanometres (image walk).

Ports the SE(3) tilt-walk Jacobian and Huber-IRLS height/drift graph to the emloop solver contract using
``emloop.solvers.zone_planner.Kinematics``.
"""
from __future__ import annotations

import numpy as np

from emloop.solvers.zone_planner import Kinematics

_DEFAULT_KIN = Kinematics()


def stage_rotation(alpha_deg: float, beta_deg: float, kin: Kinematics | None = None) -> np.ndarray:
    """Specimen -> column rotation matrix for stage tilts (alpha_deg, beta_deg)."""
    return (kin or _DEFAULT_KIN).stage_rotation(alpha_deg, beta_deg)


def transform(angles, translation_nm=(0.0, 0.0, 0.0), kin: Kinematics | None = None) -> np.ndarray:
    """Specimen to column SE(3) pose (4x4), with translation expressed in column axes (nm)."""
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = stage_rotation(float(angles[0]), float(angles[1]), kin=kin)
    pose[:3, 3] = np.asarray(translation_nm, float)
    return pose


def walk_jacobian(start, end, *, independent_axes: bool = True, kin: Kinematics | None = None) -> np.ndarray:
    """Image walk per um height (nm/um) in stage axes, before camera rotation.

    The calibrated independent-axis response differs from rigid-body projection in the beta component by cos(alpha).
    The detector y axis points down.
    """
    def project(ab):
        x, y = transform(ab, kin=kin)[:2, 2]
        if independent_axes:
            x = np.sin(np.deg2rad(float(ab[1])))
        return np.array([x, -y], dtype=float)
    return 1000.0 * (project(end) - project(start))


class MotionFilter:
    """Linear Gaussian height/drift prior plus Huber-IRLS robust 2D walk factors.

    State: ``[height_um, drift_x_nm_s, drift_y_nm_s]``.
    """

    def __init__(
        self,
        height_um: float = 0.0,
        sigma_um: float = 2.0,
        drift_sigma: float = 0.5,
        *,
        max_factors: int = 12,
        irls_iters: int = 6,
        huber_k: float = 2.5,
        rank_tol: float = 0.03,
        kin: Kinematics | None = None,
    ):
        self.prior = np.array([float(height_um), 0.0, 0.0], dtype=float)
        sigmas = np.array([max(float(sigma_um), 1e-6), max(float(drift_sigma), 1e-6), max(float(drift_sigma), 1e-6)])
        self.precision = np.diag(1.0 / np.square(sigmas))
        self.mean = self.prior.copy()
        self.cov = np.linalg.inv(self.precision)
        self.factors: list[tuple[np.ndarray, np.ndarray]] = []
        self._rank = 0
        self._max_factors = int(max_factors)
        self._irls_iters = int(irls_iters)
        self._huber_k = float(huber_k)
        self._rank_tol = float(rank_tol)
        self.kin = kin or _DEFAULT_KIN

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def height_um(self) -> float:
        return float(self.mean[0])

    @property
    def drift_nm_s(self) -> np.ndarray:
        return self.mean[1:].copy()

    @staticmethod
    def design(h_walk_nm_per_um, dt_s: float) -> np.ndarray:
        h = np.asarray(h_walk_nm_per_um, float).reshape(2)
        return np.column_stack((h, np.eye(2, dtype=float) * float(dt_s)))

    def observe(self, h_walk_nm_per_um, dt_s: float, measured_walk_nm, sigma_nm: float) -> None:
        h = np.asarray(h_walk_nm_per_um, float).reshape(2)
        walk = np.asarray(measured_walk_nm, float).reshape(2)
        dt = float(dt_s)
        sigma = float(sigma_nm)
        if not (dt > 0.0 and sigma > 0.0 and np.isfinite([*h, dt, *walk, sigma]).all()):
            return
        self.factors.append((self.design(h, dt) / sigma, walk / sigma))
        self.factors = self.factors[-self._max_factors:]
        A = np.vstack([f[0] for f in self.factors])
        b = np.vstack([f[1] for f in self.factors])
        weights = np.ones(len(b), dtype=float)
        J = A
        for _ in range(self._irls_iters):
            J = A * np.repeat(np.sqrt(weights), 2)[:, None]
            fisher = J.T @ J
            self.cov = np.linalg.inv(self.precision + fisher)
            self.mean = self.cov @ (self.precision @ self.prior + A.T @ (weights[:, None] * b).ravel())
            residual = (A @ self.mean - b.ravel()).reshape(-1, 2)
            weights = np.minimum(1.0, self._huber_k / np.maximum(np.linalg.norm(residual, axis=1), 1e-9))
        # Test scaled data information without treating the prior as observations.
        s = np.linalg.svd(J / np.maximum(np.linalg.norm(J, axis=0), 1e-9), compute_uv=False)
        self._rank = int(sum(s > self._rank_tol))

    def predict(self, h_walk_nm_per_um, dt_s: float, max_dt_s: float = 60.0) -> tuple[np.ndarray, np.ndarray] | None:
        dt = float(dt_s)
        if self._rank < 3 or not (0.0 < dt <= float(max_dt_s)):
            return None
        A = self.design(h_walk_nm_per_um, dt)
        return A @ self.mean, A @ self.cov @ A.T

    def predict_post_tilt_nm(
        self,
        a0_deg: float,
        b0_deg: float,
        a1_deg: float,
        b1_deg: float,
        dt_s: float,
        K_stage_to_image=None,
        z_fallback_um: float = 0.0,
        *,
        independent_axes: bool = True,
        max_dt_s: float = 60.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict post-tilt particle walk (nm) and 2x2 covariance (nm^2) for S6 -> S7 handoff.

        Uses the fitted posterior when ``rank == 3`` and ``0 < dt_s <= max_dt_s``; otherwise falls back gracefully to
        the height prior (or ``z_fallback_um`` when non-zero and ``rank < 3``) plus the current drift estimate/prior.
        """
        h_stage = walk_jacobian((a0_deg, b0_deg), (a1_deg, b1_deg), independent_axes=independent_axes, kin=self.kin)
        h = np.asarray(K_stage_to_image, float) @ h_stage if K_stage_to_image is not None else h_stage
        dt = float(dt_s)
        if not np.isfinite(dt) or dt < 0.0:
            dt = 0.0
        pred = self.predict(h, dt, max_dt_s=max_dt_s)
        if pred is not None:
            return pred
        mean = self.mean.copy()
        if self._rank < 3 and z_fallback_um:
            mean[0] = float(z_fallback_um)
        A = self.design(h, dt)
        return A @ mean, A @ self.cov @ A.T


Motion = MotionFilter
