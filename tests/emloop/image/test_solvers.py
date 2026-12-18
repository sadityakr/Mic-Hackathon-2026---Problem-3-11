"""Image-loop solvers on synthetic features (no pixels): sign conventions and round trips."""
import numpy as np

from emloop.solvers import beam_tilt as bt
from emloop.solvers import centring, focus, height


def _rot(deg, mirror=False):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([1, -1]) if mirror else R


M = _rot(-96, mirror=True)


def test_tilt_pair_gives_signed_defocus():
    for D in (-38.0, 12.5, -0.4):
        A = D * M
        shifts = [A @ [5, 0], A @ [0, 5]]
        Afit, _ = bt.fit_A(shifts, [[5, 0], [0, 5]])
        z, _, info = height.zE_from_tilt_pair(Afit, M, delta_nominal_um=0.0)
        assert abs(z - D) < 1e-9 and info["consistency_resid"] < 1e-9


def test_defocus_pair_tau_and_null():
    tau_hidden = np.array([2.1, -3.0])
    btilt = np.zeros(2)
    tau_eff = btilt - tau_hidden
    dD = -3.0
    s = dD * M @ tau_eff
    est, _ = bt.tau_from_defocus_pair(s, dD, M)
    assert np.allclose(est, tau_eff)
    new = bt.null_action(btilt, est)
    assert np.allclose(new - tau_hidden, 0)


def test_focus_pm_pairs():
    D = 0.4
    t = 7.0
    sx = D * M @ [2 * t, 0]
    sy = D * M @ [0, 2 * t]
    Dm, _, _ = focus.defocus_from_pm_pairs(sx, sy, t, M)
    assert abs(Dm - D) < 1e-12
    corr = focus.correction_nm(Dm, 1.3, 1.9687e-3)
    assert abs((Dm * 1e3 + corr) - bt.scherzer_nm(1.3, 1.9687e-3)) < 1e-9


def test_walk_height():
    R = _rot(-96, mirror=True)
    zE = -12.0
    g = [(np.sin(np.radians(1)), 0.0), (0.0, np.sin(np.radians(1)))]
    shifts = [zE * 1e3 * R @ np.array([b, a]) for a, b in g]
    z, s, _ = height.zE_from_walk(shifts, g, R)
    assert abs(z - zE) < 1e-9


def test_centring_move():
    R = _rot(-96, mirror=True)
    off = np.array([120.0, -40.0])
    m = centring.stage_move_for_offset(off, R, gain=1.0)
    assert np.allclose(R @ m + off, 0)
    g, sg, real = centring.update_gain(off, off + 0.8 * (R @ m), m, R)
    assert abs(real - 0.8) < 1e-9 and 0.8 < g < 0.84


def test_defocus_drift_fit_recovers_D_under_drift():
    from emloop.solvers.focus import defocus_drift_fit
    M = np.array([[-0.1083548, -0.9941123], [-0.9941123, 0.1083548]])
    a = np.radians(7.6); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pat = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    tilts = [np.array(pat[i % 4], float) * t for t in (5.0, 10.0) for i in range(4)]
    times = [3.0 * i for i in range(8)]
    D, v, c = 190.0, np.array([0.3, -0.2]), np.array([1.0, 2.0])
    rng = np.random.default_rng(1)
    pos = [c + D * (R @ M @ t) * 1e-3 + v * tm + rng.normal(0, 0.02, 2) for t, tm in zip(tilts, times)]
    pos = [p - pos[1] for p in pos]
    Df, s, vf, n = defocus_drift_fit(pos, tilts, times, [True] * 8, M, 7.6)
    assert abs(Df - D) < 2.0 and n == 8 and np.allclose(vf, v, atol=0.02)
    assert defocus_drift_fit(pos, tilts, times, [True, True, True] + [False] * 5, M)[0] is None
