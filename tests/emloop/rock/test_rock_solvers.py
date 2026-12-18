"""Solvers of the beam-rocking route offline: pivot, tilt-series planner, condenser, rocking fit, orientation."""
import math

import numpy as np
import pytest

from emloop.eyes import spot_tracks as st
from emloop.solvers import condenser, pivot, rocking_fit as rf, tilt_series, zone_planner as zp

from . import synth

PX = 0.33


# ---------------------------------------------------------------------------------------------- pivot
def _column(J, W, C, bs_noise=0.0, seed=0):
    rng = np.random.default_rng(seed)

    def disc(tilt, C):
        return J @ (C @ np.asarray(tilt, float)) + W @ np.asarray(tilt, float) + rng.normal(0, bs_noise, 2)
    return disc


def test_shift_jacobian_from_two_probes():
    J = np.array([[0.9e9, 0.2e9], [-0.1e9, 1.1e9]])
    d0 = np.array([12.0, -7.0])
    probes = [(e, d0 + J @ e) for e in (np.array([1e-7, 0.0]), np.array([0.0, -1e-7]))]
    assert np.allclose(pivot.shift_jacobian(d0, probes), J)
    with pytest.raises(ValueError):
        pivot.shift_jacobian(d0, [(np.array([1e-7, 0]), d0), (np.array([2e-7, 0]), d0)])


def test_pivot_converges_over_the_ladder_and_reports_measured_on_spot():
    J = np.array([[1.0e9, 0.1e9], [0.05e9, 0.95e9]])
    W = np.array([[90.0, -40.0], [25.0, 120.0]])                      # nm per mrad, uncompensated
    C = np.zeros((2, 2))
    disc = _column(J, W, C, bs_noise=0.3)
    res = None
    for amp in (1.0, 6.0, 35.0, 35.0):
        tilts = amp * np.array([[1, 0], [-1, 0], [0, 1], [0, -1.0]])
        res = pivot.update(C, J, tilts, [disc(t, C) for t in tilts], np.zeros(2), tol_nm=5.0)
        C = res.C
    assert res.ok and res.max_residual_nm < 5.0
    assert np.allclose(J @ C, -W, atol=0.05)
    assert res.response.status == "measured_on_spot" and res.response.control == "beam_tilt"
    assert np.allclose(res.response.params["nm_per_mrad"], W, atol=0.05)
    assert np.allclose(pivot.compensation(C, (35.0, 0.0), (1e-6, 2e-6)), np.array([1e-6, 2e-6]) + C @ [35.0, 0.0])


def test_pivot_rejects_bad_measurements():
    with pytest.raises(ValueError):
        pivot.update(np.zeros((2, 2)), np.array([[1e9, 1e9], [1e9, 1.0001e9]]), np.eye(2), np.eye(2), np.zeros(2), 5.0)
    with pytest.raises(ValueError):
        pivot.update(np.zeros((2, 2)), np.eye(2) * 1e9, np.eye(2), [[np.nan, 0], [0, 1]], np.zeros(2), 5.0)


# ---------------------------------------------------------------------------------------------- planner, condenser
def test_ring_and_shortening_keep_the_pattern_on_the_detector():
    T = tilt_series.ring(16, 35.0)
    assert T.shape == (16, 2) and np.allclose(np.linalg.norm(T, axis=1), 35.0)
    origin, motion = np.array([6.0, -4.0]), np.eye(2) + tilt_series.gain_matrix(1.0)     # pattern walks 2 mrad per mrad
    out, sc, keep = tilt_series.plan(T, origin, motion, acceptance_mrad=83.0, keep_radius_mrad=23.0)
    assert (sc < 1.0).all() and keep.all()
    assert np.all(np.linalg.norm(origin + out @ motion.T, axis=1) <= 60.0 + 1e-6)
    out2, sc2, _ = tilt_series.plan(T, origin, np.eye(2), 83.0, 23.0)                    # no walk: 35 mrad fits
    assert np.allclose(sc2, 1.0) and np.allclose(out2, T)
    with pytest.raises(ValueError):
        tilt_series.shorten((10.0, 0.0), (70.0, 0.0), np.eye(2), 83.0, 23.0)


def test_condenser_picks_the_gentlest_bracket_or_the_nearest_point():
    I = np.array([0.46, 0.465, 0.47, 0.475, 0.48, 0.485])
    r = np.array([70.0, 40.0, 9.0, 12.0, 21.0, 30.0])                  # steep before the crossover, gentle after
    s, pred, how = condenser.pick_setting(I, r, np.ones(6, bool), 15.0)
    assert how == "interpolated" and 0.475 < s < 0.48 and pred == 15.0
    s, pred, how = condenser.pick_setting(I, r, np.ones(6, bool), 5.0)
    assert how == "nearest" and s == 0.47
    assert condenser.pick_setting(I, r, np.zeros(6, bool), 15.0)[2] == "none"


# ---------------------------------------------------------------------------------------------- rocking fit
def _tracks(u, tilts, walk=1.0, t_nm=12.0, lattice_offset=(0.0, 0.0), seed=0, noise=3.0):
    R = synth.crystal(u)
    ser = st.track_series(synth.render(R, tilts, walk=walk, t_nm=t_nm, lattice_offset=lattice_offset, seed=seed,
                                       noise=noise), PX, tilts)
    pos = np.array([t.pos_mrad for t in ser.tracks])
    I = np.array([t.I for t in ser.tracks]).T
    s = np.array([t.sigma_I for t in ser.tracks]).T
    o = np.array([t.observable for t in ser.tracks]).T
    return R, pos, I, s, o


WIDE = np.r_[np.zeros((1, 2)), synth.ring(8.0, 3), synth.ring(35.0, 16)]


@pytest.mark.parametrize("u", [(12.0, -20.0), (-30.0, 8.0), (3.0, 2.0), (40.0, 25.0)])
def test_fit_recovers_the_tilt_from_eye_output(u):
    ph = synth.dm.load_phase("MgO")
    _, pos, I, s, o = _tracks(u, WIDE)
    f = rf.fit(pos, I, s, o, WIDE, ph, synth.LAM)
    assert f.ok and np.hypot(*(f.tilt_mrad - u)) < 0.6
    assert f.explained > 0.9 and f.rocking_correlation > 0.9 and f.sigma_mrad < 1.0
    ok, why = rf.trusted(f, 0.6, 0.7, 0.02, 2.0, 3)
    assert ok, why


def test_fit_handles_a_lattice_displaced_from_the_transmitted_beam():
    ph = synth.dm.load_phase("MgO")
    _, pos, I, s, o = _tracks((10.0, 15.0), WIDE, lattice_offset=(2.5, -1.5))
    f = rf.fit(pos, I, s, o, WIDE, ph, synth.LAM)
    assert f.ok and np.hypot(*(f.origin_mrad - (2.5, -1.5))) < 0.5
    assert np.hypot(*(f.tilt_mrad - (10.0, 15.0))) < 1.0


def test_small_verification_rings_near_the_zone():
    ph = synth.dm.load_phase("MgO")
    tilts = np.r_[np.zeros((1, 2)), synth.ring(8.0, 8), synth.ring(16.0, 8, phase0=math.radians(22.5))]
    _, pos, I, s, o = _tracks((0.8, -0.5), tilts)
    f = rf.fit(pos, I, s, o, tilts, ph, synth.LAM)
    assert f.ok and np.hypot(*(f.tilt_mrad - (0.8, -0.5))) < 0.5


def test_fit_fails_cleanly():
    ph = synth.dm.load_phase("MgO")
    f = rf.fit(np.zeros((2, 2)), np.ones((5, 2)), np.ones((5, 2)), np.ones((5, 2), bool), np.zeros((5, 2)), ph, synth.LAM)
    assert not f.ok and "tracks" in f.reason
    assert rf.trusted(f, 0.6, 0.7, 0.02, 2.0, 3)[0] is False
    # positions that match no reflection shell of the phase
    pos = np.array([[3.0, 0.0], [0.0, 3.1], [-2.9, 0.3], [1.0, -3.0]])
    f = rf.fit(pos, np.ones((6, 4)), np.ones((6, 4)), np.ones((6, 4), bool), synth.ring(20.0, 6), ph, synth.LAM,
               origin_mrad=(0.0, 0.0))
    assert not f.ok and "shell" in f.reason
    # collinear reflections: tilt across them undetermined
    g = 4.749 * synth.LAM * 1e3
    pos = np.array([[g, 0.0], [-g, 0.0], [2 * g, 0.0]])
    f = rf.fit(pos, np.ones((6, 3)), 0.01 * np.ones((6, 3)), np.ones((6, 3), bool), synth.ring(20.0, 6), ph, synth.LAM,
               origin_mrad=(0.0, 0.0))
    assert not f.ok and "collinear" in f.reason


def test_fit_into_zone_planner_gives_the_stage_target():
    """Fit -> indexed orientation -> existing zone planner; and the direct target from the measured tilt agrees."""
    ph = synth.dm.load_phase("MgO")
    u = (18.0, -11.0)
    R, pos, I, s, o = _tracks(u, WIDE)
    f = rf.fit(pos, I, s, o, WIDE, ph, synth.LAM)
    kin = zp.Kinematics()
    Rc, idx = rf.orientation(f, ph, 0.0, 0.0, kin)
    assert Rc is not None and idx.n_matched >= 4
    z = zp.reachable_zones(Rc, ph.A, kin, 0.0, 0.0)[0]
    assert sorted(abs(x) for x in z["uvw"]) == [0, 0, 1] and abs(z["dist_mrad"] - math.hypot(*u)) < 1.0
    a, b = rf.stage_target(f.tilt_mrad, 0.0, 0.0, kin)
    assert math.hypot(z["alpha"] - a, z["beta"] - b) * 17.45 < 1.0
    # at the target the true zone is along the beam
    v = kin.stage_rotation(a, b) @ R @ np.array([0.0, 0.0, 1.0])
    assert math.degrees(math.acos(min(1.0, abs(v[2])))) * 17.45 < 1.0


# ---------------------------------------------------------------------------------------------- condenser: stigmator, crossover
def test_stigmator_newton_step_nulls_a_linear_ellipticity():
    R = np.array([[2.0, 0.5], [-0.4, 1.8]])
    s_true = np.array([0.07, -0.11])                                    # stigmator value with a round beam

    def e(s):
        return R @ (np.asarray(s) - s_true)
    s0 = np.zeros(2)
    probes = [(dv, e(s0 + dv)) for dv in (np.array([0.05, 0.0]), np.array([0.0, 0.05]))]
    Rm = condenser.stigmator_response(e(s0), probes)
    assert np.allclose(Rm, R)
    assert np.allclose(s0 + condenser.stigmator_step(e(s0), Rm), s_true)
    assert np.linalg.norm(condenser.stigmator_step(e(s0), Rm, max_step=0.05)) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        condenser.stigmator_step(e(s0), np.array([[1.0, 1.0], [1.0, 1.0]]))


def test_crossover_fit_and_setting_for_a_radius():
    I = 0.478 + np.array([-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012])
    r = np.sqrt(7.0 ** 2 + (8600.0 * (I - 0.4795)) ** 2)
    cf = condenser.fit_crossover(I, r)
    assert cf["ok"] and abs(cf["Ic"] - 0.4795) < 1e-5 and abs(cf["k"] - 8600.0) < 5 and abs(cf["w0"] - 7.0) < 0.1
    up, dn = condenser.setting_for_radius(cf, 15.0, 1), condenser.setting_for_radius(cf, 15.0, -1)
    assert up > cf["Ic"] > dn and abs((up - cf["Ic"]) * 8600.0 - math.sqrt(15 ** 2 - 7 ** 2)) < 0.05
    assert condenser.setting_for_radius(cf, 3.0, 1) == pytest.approx(cf["Ic"])           # below the smallest spot
    assert not condenser.fit_crossover(I[:3], r[:3])["ok"]
    assert not condenser.fit_crossover(I, 100.0 - 4000.0 * (I - I[0]))["ok"]              # no minimum inside


def test_rocking_probes_cross_the_bragg_line_of_each_direction():
    pos = np.array([[13.0, 0.0], [13.1, 0.3], [-13.0, 0.0], [0.0, 9.4]])       # two near-collinear, one opposite, one across
    lit = np.array([[5.0, 20.0], [5.0, 20.0], [-9.0, 3.0], [1.0, -12.0]])
    out = tilt_series.rocking_probes(pos, lit, (-3.0, 3.0), max_tracks=4, weights=[4, 3, 2, 1])
    assert out.shape == (6, 2)                                                 # the near-duplicate direction is skipped
    assert np.allclose(out[:2], [[2.0, 20.0], [8.0, 20.0]])
    assert np.allclose(out[2:4], [[-6.0, 3.0], [-12.0, 3.0]])
    assert np.allclose(out[4:], [[1.0, -15.0], [1.0, -9.0]])
    assert tilt_series.rocking_probes(pos, lit, (-3.0, 3.0), max_tracks=1, weights=[4, 3, 2, 1]).shape == (2, 2)
