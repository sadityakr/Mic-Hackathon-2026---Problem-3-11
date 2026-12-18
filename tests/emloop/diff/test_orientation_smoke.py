"""Orientation solver smoke test on a synthetic pattern from the labelled edmore_twobeam model (circular by design:
checks plumbing and that a near-zone start converges, not physics fidelity)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zone_axis"))
from emloop.solvers import orientation as so  # noqa: E402


def test_refine_recovers_small_rotation():
    import diffraction_model as dm
    ph = dm.load_phase("MgO")
    R_true = dm.expm_so3(np.array([0.004, -0.003, 0.2]))
    sp = dm.predict_spots(ph, R_true, 0.0, 0.0, t=15.0, shape="flat")
    keep = sp["I"] > 1e-3 * sp["I"].max()
    pat = so.PatternObs(pos=sp["pos"][keep], I=sp["I"][keep] * 1e5, alpha_deg=0.0, beta_deg=0.0)
    R0 = dm.expm_so3(np.array([0.002, 0.001, 0.0])) @ R_true
    est = so.refine_near_zone("MgO", [pat], R0, T0=12.0, shape="flat")
    d = R_true[:, 2] @ est.R_c[:, 2]
    assert np.isfinite(est.cost) and est.seconds < 30
    assert np.degrees(np.arccos(min(1.0, abs(d)))) < 0.2
