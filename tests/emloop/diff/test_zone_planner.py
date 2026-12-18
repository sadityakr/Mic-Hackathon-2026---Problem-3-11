"""Zone planner: closed-form tilts put the zone exactly on the beam; backlash-safe approach never reverses."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from emloop.solvers import zone_planner as zp  # noqa: E402


def _rand_R(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def test_zone_on_beam():
    kin = zp.Kinematics()
    A = np.eye(3) * 0.4211                                  # cubic cell (MgO-like), nm
    for seed in range(20):
        R = _rand_R(seed)
        zs = zp.reachable_zones(R, A, kin, max_index=2)
        assert zs, "a random orientation always has a reachable zone with |index| <= 2"
        for z in zs[:5]:
            d = np.array(z["uvw"], float) @ A
            d /= np.linalg.norm(d)
            beam = (kin.stage_rotation(z["alpha"], z["beta"]) @ R).T @ np.array([0, 0, 1.0])
            assert math.acos(min(1.0, abs(float(d @ beam)))) < 1e-6
            assert -69 <= z["alpha"] <= 69 and -29 <= z["beta"] <= 29


def test_sorted_by_distance():
    kin = zp.Kinematics()
    zs = zp.reachable_zones(_rand_R(3), np.eye(3), kin, a_now=5.0, b_now=-3.0)
    dist = [z["dist_mrad"] for z in zs]
    assert dist == sorted(dist)


def test_approach_never_reverses():
    for a0, b0, at, bt in [(5, 5, 2, 3), (-1, 0, 2, 1), (1.9, 0.9, 2, 1)]:
        moves = zp.approach_plan(a0, b0, at, bt, approach_sign=(+1, +1), pre_deg=0.3)
        last = moves[-1]
        assert abs(last[0] - at) < 1e-12 and abs(last[1] - bt) < 1e-12
        if len(moves) == 2:
            pa, pb = moves[0]
            assert pa < at and pb < bt                       # final step is positive on both axes


def test_correction_rules():
    assert zp.correction(2.0, 1.0, 2.0, 1.0) is None
    assert zp.correction(1.99, 1.0, 2.0, 1.0) == (2.0, 1.0)              # short by 0.17 mrad -> forward
    assert zp.correction(2.02, 1.0, 2.0, 1.0) == "reapproach"            # overshoot 0.35 mrad
