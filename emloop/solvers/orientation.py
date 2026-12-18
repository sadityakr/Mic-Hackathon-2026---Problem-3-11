"""Orientation solver: spot features (+ stage tilt readback from the configuration side, + priors) -> crystal
orientation R_c (crystal -> specimen) with uncertainty, and the stage target for the nearest reachable zone.
Never sees pixels.

Forward model: a SWITCHABLE component. The only one today is ``edmore_twobeam``: ``zone_axis/diffraction_model.py``
+ ``zone_axis/vg_cache`` + ``zone_axis/orientation_fit.py``. It reproduces the EDMORE twin's own two-beam diffraction
code and structure factors (rules gray zone, ADR 0009 rule 3.3): it is LABELLED here, selected explicitly, and must be
reported as such. An independent model (Lobato/Kirkland V_g) behind the same interface is still to be built.

Inputs per pattern (all physical): spot positions (mrad, relative to the lattice origin, detector frame, y up),
integrated intensities, the incident-beam tilt relative to the optic axis tau (mrad, beam frame; from the beam-tilt
solver, or the lattice-origin offset under a ``source_read`` response), and the stage tilt readback (deg) at
acquisition. The diffraction-detector -> beam-frame rotation is assumed identity here (true on the twin: pattern
x/y = beam x/y, status ``source_read``); a real column needs it from the configuration.

Near-zone refinement ("finisher"): LSQ on rotation (3), log thickness and the lattice origin (2, +-0.5 mrad), over every
origin hypothesis the spot eye reports (sparse nets have half-lattice ambiguities); the lowest cost wins.
Measured on library D (2026-12-14, offline, single pattern, start error ~3.5 mrad): MgO_small_cubes median 0.32 mrad,
76 % < 1 mrad; Au_on_holey_carbon median 0.55, 64 % < 1 mrad; heavy tail when the start is > ~5 mrad -> iterate.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

FORWARD_MODELS = ("edmore_twobeam",)


def _za():
    p = Path(__file__).resolve().parents[2] / "zone_axis"
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    import diffraction_model as dm  # noqa: E402
    import orientation_fit as of  # noqa: E402
    return dm, of


@dataclass
class PatternObs:
    pos: np.ndarray                       # (n,2) mrad, relative to the lattice origin
    I: np.ndarray                         # (n,)
    alpha_deg: float                      # stage readback at acquisition
    beta_deg: float
    tau_mrad: tuple[float, float] = (0.0, 0.0)
    origin_alternatives: tuple = ()       # [(dx, dy) mrad] origin hypotheses relative to the CURRENT origin


@dataclass
class OrientationEstimate:
    R_c: np.ndarray
    T_nm: float
    cost: float
    sigma_mrad: float
    origin_shift_mrad: tuple[float, float]
    seconds: float
    model: str
    phase: str


def refine_near_zone(phase_name: str, pats: list[PatternObs], R0: np.ndarray, T0: float = 12.0, shape: str = "flat",
                     model: str = "edmore_twobeam", n_cols: int = 16, nfev: int = 60,
                     tau_follows_origin: bool = False) -> OrientationEstimate:
    """tau_follows_origin: tau was read from the lattice-origin offset (source_read twin response), so an origin
    hypothesis shifted by h also shifts tau by h."""
    if model not in FORWARD_MODELS:
        raise ValueError(model)
    dm, of = _za()
    phase = dm.load_phase(phase_name)
    t0 = time.time()
    hyps = [(0.0, 0.0)] + [tuple(h) for h in (pats[0].origin_alternatives or ())]
    best = None
    for h in hyps:
        def _tau(p):
            return (p.tau_mrad[0] + h[0], p.tau_mrad[1] + h[1]) if tau_follows_origin else p.tau_mrad
        raw = [{"pos": p.pos - np.asarray(h), "I": p.I, "alpha": p.alpha_deg, "beta": p.beta_deg, "tau": _tau(p)}
               for p in pats]
        npats = of._norm_patterns(raw)
        pr = of._Problem(phase, npats, 300.0, shape, 1.5, 0.3, n_cols=n_cols)
        base = [q["pos"].copy() for q in npats]

        def res(x):
            for q, b in zip(npats, base):
                q["pos"] = b - x[4:6]
            return pr.residual(x[:4], R0)

        x0 = np.array([0, 0, 0, math.log(T0), 0, 0], float)
        lo = [-300, -300, -300, math.log(2.0), -0.5, -0.5]
        hi = [300, 300, 300, math.log(80.0), 0.5, 0.5]
        s = least_squares(res, x0, bounds=(lo, hi), x_scale=[1, 1, 1, 0.2, 0.1, 0.1], max_nfev=nfev, diff_step=1e-3)
        if best is None or s.cost < best[0].cost:
            best = (s, h)
    s, h = best
    Rc, T = of._Problem(phase, [], 300.0, shape, 1.5, 0.3).unpack(s.x[:4], R0)
    try:
        J = s.jac[:, :3]
        cov = np.linalg.inv(J.T @ J + 1e-9 * np.eye(3)) * 2 * s.cost / max(len(s.fun) - 6, 1)
        sig = float(np.sqrt(np.trace(cov) / 3))
    except np.linalg.LinAlgError:
        sig = float("nan")
    return OrientationEstimate(Rc, T, float(s.cost), sig, (h[0] + s.x[4], h[1] + s.x[5]), time.time() - t0, model,
                               phase_name)
