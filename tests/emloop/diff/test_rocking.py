"""Rocking-scan coarse orientation on synthetic data from the forward model (geometry only is used by the solver)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "zone_axis"))
dm = pytest.importorskip("diffraction_model")

from emloop.solvers import rocking as rk  # noqa: E402


def _sym_angle_deg(phase, R1, R2):
    best = 180.0
    for S in phase.ops:
        D = R1 @ S @ R2.T
        best = min(best, math.degrees(math.acos(np.clip((np.trace(D) - 1) / 2, -1, 1))))
    return best


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rocking_scan_recovers_orientation(seed):
    rng = np.random.default_rng(seed)
    ph = dm.load_phase("MgO")
    w = rng.normal(size=3); w = w / np.linalg.norm(w) * math.radians(rng.uniform(3, 6))
    R_true = dm.expm_so3(w)                                     # ~4 deg off [001]
    lam = dm.wavelength_nm(300.0)
    obs = []
    for a, b in rk.informative_tilts(0.0, 0.0, 6.0, 0.5):
        sp = dm.predict_spots(ph, R_true, a, b, t=20.0, shape="flat")
        P, I = sp["pos"], sp["I"]
        keep = (I > 2e-3) & (np.hypot(P[:, 0], P[:, 1]) < 25)
        obs.append((a, b, P[keep] + rng.normal(0, 0.05, P[keep].shape), I[keep]))
    tr = rk.track_reflections(obs, lam)
    res = rk.index_tracks(tr, ph)
    assert res.R_c is not None and res.n_matched >= 3
    assert _sym_angle_deg(ph, res.R_c, R_true) < 1.0
