"""Diffraction-origin solver (pure functions; never sees pixels).

Observation: the transmitted beam on the diffraction detector at several camera lengths L (detector mrad, y up):

    c(L) = p / L + tau

``tau`` [mrad] is the tilt of the illumination against the optical axis: an angle, so it does not scale with L.
``p`` [mrad * m = mm on the detector plane] is a fixed lateral offset of the pattern on the detector (projector /
detector offset), whose angular size shrinks as 1/L. A straight-line fit of c against 1/L separates the two.

Actions: beam-tilt deflector -= T^-1 tau, diffraction shift -= S^-1 p, with T (beam direction per deflector unit)
and S (detector mm per nm of diffraction shift) from the configuration. Both responses are re-estimated from the
realised change of a correction step (``realised_response``), so a wrong scale or rotation in the configuration
costs one more round, and a wrong sign is seen in the verification.

Units: mrad, m (camera length), mm (p), nm (diffraction shift).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class OriginFit:
    p_mm: np.ndarray                   # (2,) pattern offset on the detector plane
    tau_mrad: np.ndarray               # (2,) illumination tilt
    cov: np.ndarray                    # (4, 4), order (p_x, p_y, tau_x, tau_y)
    residual_mrad: np.ndarray          # (n,) |c_obs - c_fit| per frame
    lengths_m: np.ndarray              # (n,)
    method: str = "line"
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(len(self.lengths_m))

    @property
    def max_residual_mrad(self) -> float:
        return float(np.max(self.residual_mrad)) if self.n else float("nan")

    @property
    def sigma_tau_mrad(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov)[2:], 0, None))

    @property
    def sigma_p_mm(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov)[:2], 0, None))

    def origin_mrad(self, length_m: float) -> np.ndarray:
        """Predicted transmitted-beam position at camera length L (detector mrad)."""
        return self.p_mm / float(length_m) + self.tau_mrad

    def origin_cov(self, length_m: float) -> np.ndarray:
        J = np.hstack([np.eye(2) / float(length_m), np.eye(2)])
        return J @ self.cov @ J.T


def fit_origin(lengths_m, centres_mrad, sigmas_mrad=None, sigma_floor_mrad=0.005, method="line") -> OriginFit:
    """Weighted straight-line fit of the beam position against 1/L, both axes. Needs >= 2 different lengths.
    The covariance is scaled by the reduced chi-square when the residuals exceed the stated uncertainties."""
    L = np.asarray(lengths_m, float).ravel()
    C = np.asarray(centres_mrad, float).reshape(-1, 2)
    if len(L) != len(C) or len(L) < 2 or np.ptp(1.0 / L) < 1e-6:
        raise ValueError("origin fit needs the beam position at two or more different camera lengths")
    s = np.full(len(L), float(sigma_floor_mrad)) if sigmas_mrad is None else np.maximum(
        np.asarray(sigmas_mrad, float).ravel(), float(sigma_floor_mrad))
    A = np.column_stack([1.0 / L, np.ones(len(L))])
    Wm = np.diag(1.0 / s ** 2)
    N = np.linalg.inv(A.T @ Wm @ A)                              # (2, 2), the same for x and y
    sol = N @ A.T @ Wm @ C                                       # rows: p, tau; columns: x, y
    res = C - A @ sol
    dof = 2 * (len(L) - 2)
    chi2 = float(np.sum((res / s[:, None]) ** 2))
    scale = max(1.0, chi2 / dof) if dof > 0 else 1.0
    cov = np.zeros((4, 4))
    for ax in range(2):                                          # order (p_x, p_y, tau_x, tau_y)
        idx = [ax, 2 + ax]
        cov[np.ix_(idx, idx)] = N * scale
    return OriginFit(sol[0].copy(), sol[1].copy(), cov, np.hypot(res[:, 0], res[:, 1]), L.copy(), method,
                     {"chi2": chi2, "dof": dof})


def assess(fit: OriginFit, field_radius_mrad=None, *, window_mrad=1.7, residual_good_mrad=0.025,
           residual_max_mrad=0.18, tau_max_mrad=8.0, margin_min_mm=0.2, p_max_mm=None) -> dict:
    """-> dict(decision, reasons, margin_mm). ``accept``: every residual below residual_good, the beam's weight circle
    at least margin_min inside the field at every length, |tau| plausible. ``reject``: a residual above residual_max
    or an implausible tilt / offset (the brightest disc was not the same beam in every frame). Otherwise ``extend``:
    usable, but more camera lengths are wanted. ``field_radius_mrad``: usable detector radius per frame (or one)."""
    reasons = []
    tau = float(np.hypot(*fit.tau_mrad))
    margin = None
    if field_radius_mrad is not None:
        Rf = np.broadcast_to(np.asarray(field_radius_mrad, float), fit.lengths_m.shape)
        pos = np.array([np.hypot(*fit.origin_mrad(L)) for L in fit.lengths_m])
        margin = float(np.min((Rf - pos - float(window_mrad)) * fit.lengths_m))
    if fit.max_residual_mrad > residual_max_mrad:
        reasons.append("residual %.3f mrad > %.3f" % (fit.max_residual_mrad, residual_max_mrad))
    if tau > tau_max_mrad:
        reasons.append("|tau| %.2f mrad > %.1f" % (tau, tau_max_mrad))
    if p_max_mm is not None and float(np.hypot(*fit.p_mm)) > p_max_mm:
        reasons.append("|p| %.2f mm > %.1f" % (float(np.hypot(*fit.p_mm)), p_max_mm))
    if reasons:
        return {"decision": "reject", "reasons": reasons, "margin_mm": margin}
    if fit.max_residual_mrad > residual_good_mrad:
        reasons.append("residual %.3f mrad > %.3f" % (fit.max_residual_mrad, residual_good_mrad))
    if margin is not None and margin < margin_min_mm:
        reasons.append("beam %.2f mm from the field edge (< %.2f)" % (margin, margin_min_mm))
    return {"decision": "extend" if reasons else "accept", "reasons": reasons, "margin_mm": margin}


def consensus_fit(lengths_m, candidates, *, min_dinv_per_m=0.15, tol_mrad=0.11, min_frames=4, refit_max_mrad=0.055,
                  min_brightness=0.30, p_max_mm=10.0, tau_max_mrad=8.0, rival_brightness=0.75,
                  rival_tau_mrad=0.18):
    """Origin from candidate discs when the brightest disc is not the same beam in every frame.

    candidates: per frame an array of rows (x_mrad, y_mrad, relative brightness). Every pair of candidates from two
    frames with 1/L at least min_dinv apart defines a line; it is kept when candidates of >= min_frames frames lie
    within tol of it, the refit residual is small, the supporting discs are bright (median) and (p, tau) plausible.
    The line with the largest summed brightness wins unless a rival of comparable brightness has another tau.
    -> (OriginFit | None, info)."""
    L = np.asarray(lengths_m, float).ravel()
    cand = [np.asarray(c, float).reshape(-1, 3) for c in candidates]
    inv = 1.0 / L
    lines = []
    for i in range(len(L)):
        for j in range(i + 1, len(L)):
            if abs(inv[i] - inv[j]) < min_dinv_per_m:
                continue
            for a in cand[i]:
                for b in cand[j]:
                    p = (a[:2] - b[:2]) / (inv[i] - inv[j])
                    tau = a[:2] - p * inv[i]
                    if np.hypot(*p) > p_max_mm or np.hypot(*tau) > tau_max_mrad:
                        continue
                    used, pts, bright = [], [], []
                    for k in range(len(L)):
                        if not len(cand[k]):
                            continue
                        d = np.hypot(*(cand[k][:, :2] - (p * inv[k] + tau)).T)
                        m = int(np.argmin(d))
                        if d[m] <= tol_mrad:
                            used.append(k)
                            pts.append(cand[k][m, :2])
                            bright.append(cand[k][m, 2])
                    if len(used) < min_frames:
                        continue
                    f = fit_origin(L[used], pts, method="consensus")
                    if f.max_residual_mrad > refit_max_mrad or float(np.median(bright)) < min_brightness:
                        continue
                    if np.hypot(*f.p_mm) > p_max_mm or np.hypot(*f.tau_mrad) > tau_max_mrad:
                        continue
                    lines.append((float(np.sum(bright)), f))
    if not lines:
        return None, {"reason": "no line through the candidates of %d frames" % min_frames, "n_lines": 0}
    lines.sort(key=lambda t: -t[0])
    best_s, best = lines[0]
    for s, f in lines[1:]:
        if s > rival_brightness * best_s and np.hypot(*(f.tau_mrad - best.tau_mrad)) > rival_tau_mrad:
            return None, {"reason": "ambiguous: two lines of comparable brightness", "n_lines": len(lines)}
    return best, {"reason": "", "n_lines": len(lines), "brightness": best_s}


@dataclass(frozen=True)
class Correction:
    beam_tilt_mrad: np.ndarray         # new deflector setting
    diffraction_shift_nm: np.ndarray   # new diffraction-shift setting
    d_tilt_mrad: np.ndarray
    d_shift_nm: np.ndarray
    expected_tau_sigma_mrad: float     # residual expected after the step (fit + response uncertainty)
    expected_p_sigma_mm: float
    clipped: bool


def propose_correction(fit: OriginFit, beam_tilt_mrad, diffraction_shift_nm, T=None, S_mm_per_nm=None, *,
                       max_tilt_step_mrad=10.0, max_shift_step_nm=4000.0, response_rel_sigma=(0.03, 0.10)) -> Correction:
    """Settings that null tau and p. T: beam direction on the detector per unit deflector (mrad per mrad, 2x2);
    S_mm_per_nm: pattern offset on the detector per nm of diffraction shift (2x2). Steps are bounded; a bounded step
    is flagged ``clipped``. The expected residual combines the fit covariance with the relative uncertainty of the
    two responses (scale and rotation), which leaves a residual proportional to the step."""
    T = np.eye(2) if T is None else np.asarray(T, float)
    dt = -np.linalg.solve(T, fit.tau_mrad)
    clipped = False
    if np.hypot(*dt) > max_tilt_step_mrad:
        dt, clipped = dt * max_tilt_step_mrad / np.hypot(*dt), True
    if S_mm_per_nm is None:
        ds = np.zeros(2)
    else:
        ds = -np.linalg.solve(np.asarray(S_mm_per_nm, float), fit.p_mm)
        if np.hypot(*ds) > max_shift_step_nm:
            ds, clipped = ds * max_shift_step_nm / np.hypot(*ds), True
    st = float(np.hypot(np.max(fit.sigma_tau_mrad), response_rel_sigma[0] * np.hypot(*fit.tau_mrad)))
    sp = float(np.hypot(np.max(fit.sigma_p_mm), response_rel_sigma[1] * np.hypot(*fit.p_mm)))
    return Correction(np.asarray(beam_tilt_mrad, float) + dt, np.asarray(diffraction_shift_nm, float) + ds, dt, ds,
                      st, sp, clipped)


def realised_response(M_assumed, applied, change, min_applied=0.0, gain_range=(0.3, 3.0)):
    """Response matrix corrected by one realised step: ``change`` (observed) against ``M_assumed @ applied``
    (predicted). One vector pair fixes a rotation and a scale (not a mirror: the handedness of M_assumed is kept).
    -> (M_new, gain, rotation_deg), or (None, gain, rotation_deg) when the step was too small to judge or the gain
    lies outside gain_range (then the two frames did not see the same beam, or the response has the wrong hand)."""
    M = np.asarray(M_assumed, float)
    applied = np.asarray(applied, float)
    pred = M @ applied
    if np.hypot(*applied) <= min_applied or np.hypot(*pred) <= 0:
        return None, float("nan"), float("nan")
    g = complex(*np.asarray(change, float)) / complex(*pred)
    gain, rot = abs(g), float(np.degrees(np.angle(g)))
    if not gain_range[0] <= gain <= gain_range[1]:
        return None, gain, rot
    Sg = np.array([[g.real, -g.imag], [g.imag, g.real]])
    return Sg @ M, gain, rot


def verify(fit: OriginFit, length_m: float, mrad_per_px: float, *, tau_tol_mrad=0.1, centre_tol_px=1.0) -> dict:
    """Acceptance of a nulled state: residual tilt and distance of the transmitted beam from the detector centre at
    the working camera length. -> dict(ok, tau_mrad, centre_px, criteria)."""
    tau = float(np.hypot(*fit.tau_mrad))
    cpx = float(np.hypot(*fit.origin_mrad(length_m)) / float(mrad_per_px))
    crit = {"residual_tilt_mrad": (tau, tau_tol_mrad, tau < tau_tol_mrad),
            "beam_from_centre_px": (cpx, centre_tol_px, cpx <= centre_tol_px)}
    return {"ok": all(c[2] for c in crit.values()), "tau_mrad": tau, "centre_px": cpx, "criteria": crit}
