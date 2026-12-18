"""Centring solver (pure functions; never sees pixels).

Input: the particle offset from the frame centre (detector frame, nm) from the particle eye, and the configured
response ``stage_xy -> image_shift`` (a 2x2 map from a stage move in nm to an image-content displacement in nm,
detector frame; rotation/handedness + nominal gain).  Output: the stage move that brings the particle to the centre.

Design rule (measured: per-move realised fraction 0.70-1.00 of the request, hidden from the readback): the gain is
per-move noise, not a persistent Jacobian to learn.  So the solver closes the loop on the image every move and
never trusts the readback; it only keeps a running estimate of the mean gain to size the next request.
"""
from __future__ import annotations

import numpy as np


def stage_move_for_offset(offset_nm, R_stage_to_image, gain=1.0):
    """Stage move (stage frame, nm) that moves the content at ``offset_nm`` (detector, from centre) to the centre.

    Content displacement from a stage move m is  d = gain * R @ m   (R from configuration).
    We want d = -offset  ->  m = -R^-1 offset / gain."""
    R = np.asarray(R_stage_to_image, float)
    return -np.linalg.solve(R, np.asarray(offset_nm, float)) / gain


def update_gain(prev_offset_nm, new_offset_nm, move_nm, R_stage_to_image, gain_prior=(0.84, 0.12), history=(),
                fixed_gain=False):
    """Realised fraction of the last move (scalar, along the move).

    When ``fixed_gain=True`` (ADR 0014), ``realised`` is computed for telemetry only and the configured
    prior ``gain_prior`` is returned unchanged (preventing noisy/negative moves from inverting gain).
    When ``fixed_gain=False``, fuses ``realised`` with the prior and history (legacy behaviour).
    Returns (gain_mean, gain_sigma, realised_this_move)."""
    R = np.asarray(R_stage_to_image, float)
    expected = R @ np.asarray(move_nm, float)                    # displacement for gain 1
    got = np.asarray(new_offset_nm, float) - np.asarray(prev_offset_nm, float)
    n2 = float(expected @ expected)
    realised = float(got @ expected / n2) if n2 > 0 else np.nan
    m0, s0 = gain_prior
    if fixed_gain:
        return float(m0), float(s0), realised
    vals = [v for v in list(history) + [realised] if np.isfinite(v)]
    # Gaussian fusion: prior + per-move observations each with the per-move scatter s0
    prec = 1 / s0 ** 2 + len(vals) / s0 ** 2
    mean = (m0 / s0 ** 2 + sum(vals) / s0 ** 2) / prec
    return float(mean), float(np.sqrt(1 / prec)), realised


def expected_shift_after_move(move_nm, R_stage_to_image, gain=0.84, gain_sigma=0.12, floor_nm=8.0):
    """Image-content displacement (detector nm) expected from a stage move, with its 1-sigma uncertainty.

    d = gain * R @ m; the per-move realised fraction scatters by ``gain_sigma`` (configured prior), so the
    uncertainty grows with the length of the move; ``floor_nm`` covers drift and stage noise on short moves.
    This is what the identity eye is given as the expected displacement: the eye never sees the move itself."""
    d = float(gain) * (np.asarray(R_stage_to_image, float) @ np.asarray(move_nm, float))
    full = np.linalg.norm(d) / max(float(gain), 1e-9)
    return d, float(np.hypot(float(gain_sigma) * full, float(floor_nm)))


def predicted_offset(prev_offset_nm, prev_sigma_nm, move_nm, R_stage_to_image, gain=0.84, gain_sigma=0.12,
                     floor_nm=8.0):
    """Where the particle is expected after a stage move: previous offset + expected displacement; the sigma adds
    the previous measurement's in quadrature. Returns (offset_nm (2,), sigma_nm)."""
    d, s = expected_shift_after_move(move_nm, R_stage_to_image, gain, gain_sigma, floor_nm)
    return np.asarray(prev_offset_nm, float) + d, float(np.hypot(s, float(prev_sigma_nm)))


def apply_reversal_deadband(move_nm, last_move_dir, min_move_nm=5.0):
    """Suppress small per-axis reversals (< ``min_move_nm``) that would trigger 7-17 nm stage backlash (ADR 0014).

    ``last_move_dir`` is a 2-element array of signs (-1, 0, +1) of the previous nonzero move per stage axis.
    Returns ``(clipped_move_nm, new_move_dir)``."""
    m = np.asarray(move_nm, float).copy()
    d_prev = np.asarray(last_move_dir, float).copy()
    d_new = d_prev.copy()
    thr = float(min_move_nm)
    for ax in range(2):
        if thr > 0.0 and d_prev[ax] != 0.0 and m[ax] * d_prev[ax] < 0.0 and abs(m[ax]) < thr:
            m[ax] = 0.0
        elif abs(m[ax]) > 1e-9:
            d_new[ax] = 1.0 if m[ax] > 0.0 else -1.0
    return m, d_new


def converged(offset_nm, offset_sigma_nm, tol_nm, include_sigma=False):
    """Convergence test: ``|off| <= tol_nm`` by default (ADR 0014; drops ``+ 2*sigma`` which forced backlash chatter)."""
    r = float(np.hypot(*offset_nm))
    if include_sigma:
        return bool(r + 2.0 * float(np.max(offset_sigma_nm)) <= tol_nm)
    return bool(r <= tol_nm)


def option_d_decision(pos_0_nm, shift_nm, shift_valid, width_px, sigma_recentre_nm, delta_dfo_um, sigma_tau_mrad,
                      tol_nm=10.0, max_sigma_nm=5.0, aniso_ratio=2.5, is_elongated=False, rod_angle_rad=None):
    """Pure decision logic for S7 Option D 320 kx +150 nm anchor registration (ADR 0014).

    Enforces all three Round 3 safety limits:
      1. ``sigma_anchor = hypot(sigma_recentre, |delta_dfo_um| * sigma_tau_mrad)``; hold if ``> max_sigma_nm``.
      2. Anisotropic rod guard: if peak width ratio ``> aniso_ratio`` (or ``is_elongated`` with 1D peak),
         zero the along-axis move component so an unconstrained 1D correlation peak never pushes along the rod.
      3. Hold when ``not shift_valid`` or ``|cmd_offset| <= tol_nm`` (avoids reversal backlash); else ``move``.
    Returns dict(action, reason, predicted_offset_nm, cmd_offset_nm, sigma_anchor_nm, aniso_ratio, rod_guarded).
    """
    pos0 = np.asarray(pos_0_nm, float).reshape(2)
    sh = np.asarray(shift_nm, float).reshape(2) if shift_valid and np.all(np.isfinite(shift_nm)) else np.zeros(2)
    off_pred = pos0 + sh if shift_valid else pos0.copy()
    sig_rc = max(float(sigma_recentre_nm), 1.0)
    sigma_anchor = float(np.hypot(sig_rc, abs(float(delta_dfo_um)) * float(sigma_tau_mrad)))
    wx = float(width_px[0]) if width_px is not None and len(width_px) >= 2 else 1.0
    wy = float(width_px[1]) if width_px is not None and len(width_px) >= 2 else 1.0
    aniso = max(wx, wy) / max(min(wx, wy), 1e-6)
    rod_guarded = False
    off_cmd = off_pred.copy()
    if aniso > float(aniso_ratio) or (is_elongated and aniso > 1.8):
        rod_guarded = True
        if rod_angle_rad is not None and np.isfinite(rod_angle_rad):
            v = np.array([np.cos(float(rod_angle_rad)), np.sin(float(rod_angle_rad))], dtype=float)
            off_cmd = off_pred - float(off_pred @ v) * v
        else:
            if wx >= wy:
                off_cmd[0] = 0.0
            else:
                off_cmd[1] = 0.0
    cmd_norm = float(np.hypot(*off_cmd))
    if not shift_valid:
        action, reason = "hold", "anchor registration invalid"
    elif sigma_anchor > float(max_sigma_nm):
        action, reason = "hold", "sigma_anchor %.2f > %.2f nm" % (sigma_anchor, float(max_sigma_nm))
    elif cmd_norm <= float(tol_nm):
        action, reason = "hold", "|off| %.2f <= %.2f nm" % (cmd_norm, float(tol_nm))
    else:
        action, reason = "move", "|off| %.2f > %.2f nm" % (cmd_norm, float(tol_nm))
    return dict(
        action=action,
        reason=reason,
        predicted_offset_nm=off_pred.tolist(),
        cmd_offset_nm=off_cmd.tolist(),
        sigma_anchor_nm=sigma_anchor,
        aniso_ratio=aniso,
        rod_guarded=rod_guarded,
    )
