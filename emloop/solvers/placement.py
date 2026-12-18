"""Beam-on-target placement solver (pure functions; never sees pixels, knows no instrument).

Problem (measured, reports/diff_experiments_3_11.md phase 8): after the switch to diffraction and the stop-centring
image shift, the area that diffracts is no longer the one the beam was placed on in imaging. What stays true is that
the beam and the specimen keep their relation IN AN IMAGE TAKEN AT THE DIFFRACTION IMAGE SHIFT. So the particle is
brought to the view centre of that image and the illuminated disc is placed on it there.

Inputs are features from the eyes (particle offset, disc centre and radius, all nm in the detector frame, relative to
the view centre) and responses measured on the spot. Outputs are a predicted position, a beam-shift step, the
attribution verdict and the re-check schedule.
"""
from __future__ import annotations

import numpy as np


def response_from_probes(p0_nm, probes) -> np.ndarray:
    """2x2 response (nm of feature displacement per nm of control) from two probe steps.
    probes: [(control step vector nm, feature position nm), ...], two linearly independent steps."""
    p0 = np.asarray(p0_nm, float)
    S = np.array([np.asarray(s, float) for s, _ in probes]).T            # columns = control steps
    D = np.array([np.asarray(p, float) - p0 for _, p in probes]).T       # columns = feature displacements
    return D @ np.linalg.inv(S)


def predict_at_shift(p0_nm, response, d_control_nm) -> np.ndarray:
    """Where the feature is expected after the control changes by ``d_control_nm`` (linear extrapolation)."""
    return np.asarray(p0_nm, float) + np.asarray(response, float) @ np.asarray(d_control_nm, float)


def prediction_sigma_nm(probe_sigma_nm: float, probe_step_nm: float, d_control_nm) -> float:
    """1-sigma error of ``predict_at_shift``: two position errors per response column, scaled by the extrapolation
    ratio. Sizes the search window around the prediction."""
    ratio = float(np.linalg.norm(np.asarray(d_control_nm, float))) / max(float(probe_step_nm), 1e-9)
    return float(probe_sigma_nm) * float(np.sqrt(1.0 + 2.0 * ratio ** 2))


def beam_shift_step_nm(response_beam_shift, target_nm, disc_centre_nm) -> np.ndarray:
    """Beam-shift change (nm) that moves the disc centre onto the target; response = disc nm per beam-shift nm."""
    return np.linalg.solve(np.asarray(response_beam_shift, float),
                           np.asarray(target_nm, float) - np.asarray(disc_centre_nm, float))


def offset_after_restore(p0_nm, moved_from_nm) -> np.ndarray:
    """The particle was at ``p0_nm`` in the ordinary image and at ``moved_from_nm`` in the image at the diffraction
    image shift; it was then brought to the centre of the latter by stage moves. Back in the ordinary image it is
    expected at p0 - moved_from (where the next imaging stage should look for it)."""
    return np.asarray(p0_nm, float) - np.asarray(moved_from_nm, float)


def attribution(disc_error_nm: float | None, error_sigma_nm: float | None, disc_radius_nm: float | None,
                isolation_nm: float | None, centre_fraction: float, neighbour_margin_nm: float,
                placement_valid: bool = True, checks_ok: bool = True) -> tuple[str, dict]:
    """Is the crystal under the disc THE target? -> ("unique" | "ambiguous" | "not_placed", evidence).

    unique needs all of:
      - the placement was measured (disc and particle both seen in the image at the diffraction image shift);
      - on target: |disc centre - particle| + 2 sigma <= centre_fraction x disc radius;
      - alone: the nearest other candidate (isolation, centre to centre) lies outside
        disc radius + |error| + 2 sigma + neighbour_margin;
      - every later re-check held (``checks_ok``).
    The radius is the one the disc eye measured (on the screen camera it is blur-inflated, i.e. an upper bound: safe
    for the neighbour test). An unknown isolation is never unique."""
    ev = {"disc_error_nm": disc_error_nm, "error_sigma_nm": error_sigma_nm, "disc_radius_nm": disc_radius_nm,
          "isolation_nm": isolation_nm, "centre_fraction": centre_fraction, "neighbour_margin_nm": neighbour_margin_nm}
    if not placement_valid or disc_error_nm is None or disc_radius_nm is None or not np.isfinite(disc_error_nm) \
            or not np.isfinite(disc_radius_nm) or disc_radius_nm <= 0:
        ev.update(on_target=False, alone=False, why="placement not measured")
        return "not_placed", ev
    e = float(disc_error_nm) + 2.0 * float(error_sigma_nm or 0.0)
    on_target = bool(e <= float(centre_fraction) * float(disc_radius_nm))
    reach = float(disc_radius_nm) + e + float(neighbour_margin_nm)
    alone = bool(isolation_nm is not None and np.isfinite(isolation_nm) and float(isolation_nm) > reach)
    why = [] if on_target else ["disc %.0f nm (+2 sigma) off the particle > %.2f x radius %.0f nm"
                                % (e, centre_fraction, disc_radius_nm)]
    if not alone:
        why.append("nearest other candidate at %s nm is inside the reach %.0f nm"
                   % ("unknown" if isolation_nm is None else "%.0f" % isolation_nm, reach))
    if not checks_ok:
        why.append("a placement re-check failed")
    ev.update(on_target=on_target, alone=alone, reach_nm=reach, why="; ".join(why))
    return ("unique" if (on_target and alone and checks_ok) else "ambiguous"), ev


def recheck_due(t_last_s: float | None, now_s: float, interval_s: float) -> bool:
    """Drift moves the particle under a fixed disc: re-check once ``interval_s`` has passed (<= 0 disables)."""
    if interval_s is None or float(interval_s) <= 0:
        return False
    return bool(t_last_s is None or (float(now_s) - float(t_last_s)) >= float(interval_s))
