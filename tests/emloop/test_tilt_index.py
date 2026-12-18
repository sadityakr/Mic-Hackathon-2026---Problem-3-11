"""Offline tests of the stage-tilt survey planner and the 3D indexing solver (emloop.solvers.tilt_survey,
tilt_index): synthetic surveys from a known orientation, and the recorded surveys of the reference solution when
they are on this machine (skipped otherwise)."""
from __future__ import annotations

import inspect
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from emloop.solvers import rocking, tilt_index as ti, tilt_survey as ts
from emloop.solvers.scattering_lobato import build_phase_lobato, wavelength_nm
from emloop.solvers.zone_planner import Kinematics, is_hexagonal, reachable_zones, zone_list

LAM = wavelength_nm(300.0)
KIN = Kinematics()
ROOT = Path(__file__).resolve().parents[2]
REF = Path(os.environ.get("EMLOOP_AUTOZONE_REFDATA", "/home/user/refdata/ext-autozone_r0"))


# ------------------------------------------------------------------------------------------------ helpers
def _lat(name):
    return ti.lattice_from_phase(build_phase_lobato(name), LAM)


def _random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _pattern(R_c, lat, a_deg, b_deg, rng, noise=0.0004, n_outliers=1, s_width=0.3, i0=2e5, i_min=600.0, scale=1.0):
    """One synthetic view: reflections near the Ewald sphere with a rocking-curve weight, position noise growing
    for weak spots, and a few spots that belong to nothing."""
    Rv = KIN.stage_rotation(a_deg, b_deg)
    xy, s, k = ti.predict_spots(R_c, lat, Rv, max_excitation_mrad=6 * s_width)
    I = i0 * np.exp(-lat.gnorm[k] / 12.0) / (1.0 + (s / s_width) ** 2) ** 2
    r = np.linalg.norm(xy, axis=1)
    keep = (I > i_min) & (r > 4.2) & (r < 23.5)
    xy, I = xy[keep] * scale, I[keep]
    xy = xy + rng.normal(size=xy.shape) * np.minimum(noise * np.sqrt(1e5 / I), 0.03)[:, None]
    if n_outliers:
        ang, rad = rng.uniform(0, 2 * math.pi, n_outliers), rng.uniform(5.0, 22.0, n_outliers)
        xy = np.vstack([xy, np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)])
        I = np.r_[I, rng.uniform(800.0, 5000.0, n_outliers)]
    return xy, I


def _survey(solver, R_c, lat, rng, n_views, **kw):
    for v in solver.plan.views_for(n_views):
        xy, I = _pattern(R_c, lat, v["alpha"], v["beta"], rng, **kw)
        solver.add_view(xy, I, v["alpha"], v["beta"], index=v["index"])


def _tilt_error_mrad(target, R_true, lat, n=4):
    """Distance of the predicted target from the nearest true zone (the nearest-to-zero choice may flip between two
    zones at almost the same distance)."""
    zs = reachable_zones(R_true, lat.A, KIN, max_index=3, reference="zero", hex_uv_bound=3)[:n]
    return min(ti._angle_mrad(KIN.stage_rotation(z["alpha"], z["beta"]).T[:, 2],
                              KIN.stage_rotation(target["alpha"], target["beta"]).T[:, 2]) for z in zs)


def _same_orientation(R_a, R_b, lat, tol=0.02):
    probe = lat.G[np.argsort(lat.gnorm)[:60]]
    return lat.tree.query(probe @ (R_a.T @ R_b).T)[0].max() < tol


# ------------------------------------------------------------------------------------------------ planner
def test_subsets_match_the_specification():
    assert ts.subset_indices(4) == [0, 22, 44, 66]
    assert ts.subset_indices(8) == [0, 7, 22, 29, 44, 51, 66, 73]
    assert ts.subset_indices(12) == [0, 7, 15, 22, 29, 37, 44, 51, 59, 66, 73, 81]
    assert ts.subset_indices(20) == [0, 4, 9, 13, 18, 22, 26, 31, 35, 40, 44, 48, 53, 57, 62, 66, 70, 75, 79, 84]
    assert len(ts.subset_indices(32)) == 32 and ts.subset_indices(88) == list(range(88))
    assert set(ts.subset_indices(4)) < set(ts.subset_indices(8)) < set(ts.subset_indices(12))


def test_circle_and_growth():
    plan = ts.SurveyPlan(ts.SurveyParams(radius_rad=0.106), KIN)
    pos = plan.positions()
    assert pos.shape == (88, 2)
    assert np.allclose(np.hypot(pos[:, 0], pos[:, 1]), math.degrees(0.106))
    assert np.allclose(pos[0], [math.degrees(0.106), 0.0])
    assert np.allclose(pos[22], [0.0, math.degrees(0.106)], atol=1e-12)
    # neighbouring positions 7.6 mrad apart (spec 2e.1)
    assert abs(math.hypot(*np.radians(pos[1] - pos[0])) * 1e3 - 7.57) < 0.05
    assert [v["index"] for v in plan.next_views()] == [0, 22, 44, 66] and plan.current_size() == 0
    for v in plan.next_views():
        assert plan.readback_ok(v["index"], v["alpha"] + 0.005, v["beta"])
        assert not plan.readback_ok(v["index"], v["alpha"] + 0.05, v["beta"])
        plan.record(v["index"], v["alpha"], v["beta"])
    assert plan.current_size() == 4 and plan.next_size() == 8
    assert [v["index"] for v in plan.next_views()] == [7, 29, 51, 73]          # never a view twice, ascending
    for n in (8, 12):
        for v in plan.views_for(n):
            plan.record(v["index"], v["alpha"], v["beta"])
    assert plan.current_size() == 12 and len(plan.next_views()) == 16          # the 20-set shares 4 with the 12-set
    plan.reset()
    assert plan.current_size() == 0


def test_views_outside_the_tilt_limits_are_not_planned():
    plan = ts.SurveyPlan(ts.SurveyParams(radius_rad=0.1643, centre_deg=(0.0, 25.0)), KIN)
    idx = [v["index"] for v in plan.views_for(88)]
    assert 0 < len(idx) < 88 and 22 not in idx and 66 in idx                   # beta = 25 + 9.4 deg is beyond 29 deg


def test_move_path_steps():
    path = ts.move_path(0.0, 0.0, math.degrees(0.1643), 0.0, max_step_rad=0.03)
    assert len(path) == 6 and path[-1] == (math.degrees(0.1643), 0.0)
    assert max(math.radians(b[0] - a[0]) for a, b in zip([(0.0, 0.0)] + path, path)) <= 0.03 + 1e-12


def test_bragg_sensitive_views():
    plan = ts.SurveyPlan(ts.SurveyParams(), KIN)
    # a plane exactly at the Bragg condition at view 10 is "sensitive" there and not on the far side of the circle
    a, b = plan.positions()[10]
    q = np.array([9.0, 3.0])
    g = KIN.stage_rotation(a, b).T @ np.array([q[0], q[1], -0.0005 * (q @ q)])
    near = ts.bragg_sensitive_views(plan, g[None, :], 0.09)
    assert 10 in near and 54 not in near
    for v in plan.views_for(12):
        plan.record(v["index"], v["alpha"], v["beta"])
    inner, outer, usable = ts.bragg_window_views(plan, g[None, :])
    assert set(plan.taken) <= set(inner) <= set(outer) and isinstance(usable, bool)


# ------------------------------------------------------------------------------------------------ geometry
def test_projection_matches_the_rocking_solver_convention():
    """Same specimen-frame vector as emloop.solvers.rocking (the reference for signs in this code base)."""
    q = np.array([[8.0, -5.0], [-3.0, 12.5]])
    a, b = 6.0, -9.4
    v = ti.View(0, a, b, q, np.ones(2), KIN.stage_rotation(a, b))
    g = ti.project(v, tau_mrad=(0.3, -0.2))
    tracks = rocking.track_reflections([(a, b, q[:1], [1.0])], LAM, tau_mrad=(0.3, -0.2))
    assert np.allclose(g[0], tracks[0].v * LAM * 1e3, atol=1e-9)
    assert np.allclose(rocking.stage_rotation(a, b), KIN.stage_rotation(a, b))
    # folding: +g and -g of one plane coincide
    f = ti.fold(np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]]))
    assert np.allclose(f[0], f[1])


def test_first_order_motion_of_a_zone_on_the_detector():
    """Spec 2f.1: raising alpha by d moves a zone direction by -cos(beta) d along detector y, beta by +d along x."""
    a, b, d = 4.0, 12.0, 1e-3
    zone = KIN.stage_rotation(a, b).T @ np.array([0.0, 0.0, 1.0])
    va = KIN.stage_rotation(a + math.degrees(d), b) @ zone
    vb = KIN.stage_rotation(a, b + math.degrees(d)) @ zone
    assert np.allclose(va[:2] / d, [0.0, -math.cos(math.radians(b))], atol=2e-3)
    assert np.allclose(vb[:2] / d, [1.0, 0.0], atol=2e-3)
    assert np.allclose(KIN.tilts_for(zone), (a, b))


def test_zone_planner_reference_and_hexagonal_bound():
    zno, au = build_phase_lobato("ZnO"), build_phase_lobato("Au")
    assert is_hexagonal(zno.A) and not is_hexagonal(au.A)
    full, _ = zone_list(zno.A, 3)
    bound, _ = zone_list(zno.A, 3, hex_uv_bound=3)
    assert len(bound) < len(full) and np.abs(bound[:, 0] - bound[:, 1]).max() == 3
    assert len(zone_list(au.A, 3, hex_uv_bound=3)[0]) == len(zone_list(au.A, 3)[0])      # cubic: no effect
    R = _random_rotation(np.random.default_rng(5))
    z0 = reachable_zones(R, au.A, KIN, a_now=20.0, b_now=-10.0, reference="zero")[0]
    zc = reachable_zones(R, au.A, KIN, a_now=20.0, b_now=-10.0)[0]
    assert z0 == reachable_zones(R, au.A, KIN)[0]
    assert math.hypot(zc["alpha"] - 20.0, zc["beta"] + 10.0) < math.hypot(z0["alpha"] - 20.0, z0["beta"] + 10.0)
    with pytest.raises(ValueError):
        reachable_zones(R, au.A, KIN, reference="nearest")


# ------------------------------------------------------------------------------------------------ configuration
def test_config_file_matches_the_code_defaults():
    cfg = ti.load_params()
    assert cfg["index"] == ti.IndexParams() and cfg["survey"] == ts.SurveyParams()
    assert "not yet validated live" in cfg["status"]
    from emloop.eyes import spots_radial
    sig = inspect.signature(spots_radial.observe).parameters
    assert set(cfg["eye"]) <= set(sig)
    with pytest.raises(KeyError):
        ti.IndexParams.from_mapping({"no_such_number": 1})
    assert asdict(ti.IndexParams.from_mapping({"refine_radii_mrad": [0.1, 0.05]}))["refine_radii_mrad"] == (0.1, 0.05)


def test_lattice_table_from_phase_objects():
    lat = _lat("MgO")
    d200 = 4.2117 / 2.0
    assert np.isclose(lat.gnorm.min(), LAM * 1e4 / (4.2117 / math.sqrt(3.0)), rtol=1e-6)       # 111
    assert np.any(np.isclose(lat.gnorm, LAM * 1e4 / d200, rtol=1e-6))
    odd_even = (np.abs(lat.hkl) % 2).sum(1)
    assert set(odd_even.tolist()) <= {0, 3}                                                    # fcc extinctions
    assert lat.gnorm.min() >= 4.0 and lat.gnorm.max() < 23.65


# ------------------------------------------------------------------------------------------------ synthetic surveys
@pytest.mark.parametrize("phase,seed", [("Au", 1), ("MgO", 2), ("ZnO", 3), ("Fe2O3_hematite", 4), ("graphite", 6)])
def test_recovers_pose_and_target_from_twelve_views(phase, seed):
    rng = np.random.default_rng(seed)
    lat = _lat(phase)
    R_true = _random_rotation(rng)
    s = ti.TiltIndexSolver([build_phase_lobato(phase)], kin=KIN, lam_nm=LAM)
    _survey(s, R_true, lat, rng, 12)
    res = s.solve()
    assert res.status == "verified" and res.verified and res.method == "projection", res.reasons
    assert res.phase == phase and _same_orientation(R_true, res.R_c, lat)
    assert _tilt_error_mrad(res.target, R_true, lat) < 0.3
    assert res.sigma_pole_mrad is not None and res.sigma_pole_mrad < 0.5
    assert abs(res.scale - 1.0) < 2e-4 and math.hypot(*res.origin_offset_mrad) < 0.01
    assert res.next_views == [] and res.n_views == 12
    assert res.R_c_cov_mrad2.shape == (3, 3)
    json.dumps(res.to_dict(), default=float)                                   # traceable


def test_grows_the_survey_until_verified():
    rng = np.random.default_rng(11)
    lat = _lat("Au")
    R_true = _random_rotation(rng)
    s = ti.TiltIndexSolver([build_phase_lobato("Au")], kin=KIN, lam_nm=LAM)
    res = s.solve()
    assert res.status == "need_more_views" and [v["index"] for v in res.next_views] == [0, 22, 44, 66]
    sizes = []
    for _ in range(4):
        for v in res.next_views:
            xy, I = _pattern(R_true, lat, v["alpha"], v["beta"], rng)
            s.add_view(xy, I, v["alpha"], v["beta"], index=v["index"])
        res = s.solve()
        sizes.append(res.n_views)
        if res.status == "verified":
            break
        assert res.status == "need_more_views" and res.reasons and res.next_views
    assert res.status == "verified" and sizes[0] == 4 and sizes[-1] in (8, 12)
    assert _tilt_error_mrad(res.target, R_true, lat) < 0.3
    # four views already give the pose, but never a verified one (the leave-views-out check needs six)
    s4 = ti.TiltIndexSolver([build_phase_lobato("Au")], kin=KIN, lam_nm=LAM)
    _survey(s4, R_true, lat, np.random.default_rng(12), 4)
    r4 = s4.solve()
    assert r4.status == "need_more_views" and not r4.verified
    assert [v["index"] for v in r4.next_views] == [7, 29, 51, 73]
    if r4.target is not None and r4.method == "position_fit":
        assert _tilt_error_mrad(r4.target, R_true, lat) < 2.0


def test_phase_from_a_candidate_list_and_outliers():
    rng = np.random.default_rng(21)
    lat = _lat("ZnO")
    R_true = _random_rotation(rng)
    s = ti.TiltIndexSolver([build_phase_lobato(n) for n in ("MgO", "Au", "ZnO")], kin=KIN, lam_nm=LAM)
    _survey(s, R_true, lat, rng, 12, n_outliers=4, noise=0.0008)
    res = s.solve()
    assert res.phase == "ZnO" and res.status == "verified", (res.phase, res.reasons)
    assert _tilt_error_mrad(res.target, R_true, lat) < 0.3
    assert res.evidence["fraction"] < 1.0                                      # the outliers stay unassigned


def test_close_cells_same_pole_resolved_by_scale():
    """Au and Ag cells differ by 0.17 %: both explain the spots with the same pole; the scale decides the name and
    the pole does not depend on it."""
    rng = np.random.default_rng(31)
    lat = _lat("Ag")
    R_true = _random_rotation(rng)
    s = ti.TiltIndexSolver([build_phase_lobato(n) for n in ("Au", "Ag")], kin=KIN, lam_nm=LAM)
    _survey(s, R_true, lat, rng, 12)
    res = s.solve()
    assert res.phase == "Ag" and not res.ambiguous and abs(res.scale - 1.0) < 3e-4
    assert _tilt_error_mrad(res.target, R_true, lat) < 0.3
    only_au = ti.TiltIndexSolver([build_phase_lobato("Au")], kin=KIN, lam_nm=LAM)
    _survey(only_au, R_true, lat, np.random.default_rng(31), 12)
    r2 = only_au.solve()
    assert abs(r2.scale - 4.0782 / 4.0853) < 3e-4                              # observed / tabulated reciprocal length
    assert r2.target is not None and _tilt_error_mrad(r2.target, R_true, lat) < 0.3


def test_miscalibrated_camera_length_is_absorbed_by_the_scale():
    rng = np.random.default_rng(41)
    lat = _lat("MgO")
    R_true = _random_rotation(rng)
    s = ti.TiltIndexSolver([build_phase_lobato("MgO")], kin=KIN, lam_nm=LAM)
    _survey(s, R_true, lat, rng, 12, scale=1.0015)
    res = s.solve()
    assert res.target is not None and abs(res.scale - 1.0015) < 3e-4
    assert _tilt_error_mrad(res.target, R_true, lat) < 0.3
    far = ti.TiltIndexSolver([build_phase_lobato("MgO")], kin=KIN, lam_nm=LAM)
    _survey(far, R_true, lat, np.random.default_rng(41), 12, scale=1.02)        # 2 %: not this lattice
    assert far.solve().status != "verified"


def test_two_crystals_ambiguity_and_listed_order():
    """Spots of two crystals of different phases in one probe: without an order of the candidates the result is an
    ambiguity (more views asked); with a priority order the first listed phase is aligned and the other noted."""
    rng = np.random.default_rng(51)
    la, lb = _lat("MgO"), _lat("Au")
    Ra, Rb = _random_rotation(rng), _random_rotation(rng)
    phases = [build_phase_lobato("MgO"), build_phase_lobato("Au")]
    results = {}
    for choice in ("support", "listed_order"):
        r2 = np.random.default_rng(52)
        s = ti.TiltIndexSolver(phases, kin=KIN, lam_nm=LAM, phase_choice=choice)
        for v in s.plan.views_for(12):
            xa, Ia = _pattern(Ra, la, v["alpha"], v["beta"], r2, n_outliers=0)
            xb, Ib = _pattern(Rb, lb, v["alpha"], v["beta"], r2, n_outliers=0)
            s.add_view(np.vstack([xa, xb]), np.r_[Ia, Ib * 1.2], v["alpha"], v["beta"], index=v["index"])
        results[choice] = s.solve()
    amb, first = results["support"], results["listed_order"]
    assert amb.ambiguous and amb.status == "need_more_views" and "ambiguous" in amb.reasons[0]
    assert first.phase == "MgO" and not first.ambiguous
    assert _tilt_error_mrad(first.target, Ra, la) < 0.3
    with pytest.raises(ValueError):
        ti.TiltIndexSolver(phases, phase_choice="alphabetical")


def test_insufficient_support_asks_for_more_views():
    rng = np.random.default_rng(61)
    lat = _lat("Au")
    R_true = _random_rotation(rng)
    s = ti.TiltIndexSolver([build_phase_lobato("Au")], kin=KIN, lam_nm=LAM)
    for v in s.plan.views_for(8):                                              # one spot per view: nothing to index
        xy, I = _pattern(R_true, lat, v["alpha"], v["beta"], rng, n_outliers=0)
        s.add_view(xy[:1], I[:1], v["alpha"], v["beta"], index=v["index"])
    res = s.solve()
    assert res.status == "need_more_views" and not res.verified and res.reasons
    assert [v["index"] for v in res.next_views] == [15, 37, 59, 81]
    # the wrong lattice: spots of Au against hexagonal candidates only
    wrong = ti.TiltIndexSolver([build_phase_lobato("ZnO")], kin=KIN, lam_nm=LAM)
    _survey(wrong, R_true, lat, np.random.default_rng(62), 12)
    assert wrong.solve().status == "need_more_views" and not wrong.solve().verified


def test_empty_views_and_no_diffraction():
    s = ti.TiltIndexSolver([build_phase_lobato("Au")], kin=KIN, lam_nm=LAM)
    for v in s.plan.views_for(4):
        s.add_view(np.zeros((0, 2)), np.zeros(0), v["alpha"], v["beta"], index=v["index"])
    res = s.solve()
    assert res.status == "need_more_views" and "no spot" in res.reasons[0] and len(res.next_views) == 4
    for n in (8, 12, 20):
        for v in s.plan.views_for(n):
            s.add_view(np.zeros((0, 2)), np.zeros(0), v["alpha"], v["beta"], index=v["index"])
    res = s.solve()
    assert res.n_views == 28 and res.status == "failed" and "no diffraction" in res.reasons[0]
    s.reset()
    assert s.views == [] and s.plan.taken == {}
    with pytest.raises(ValueError):
        s.add_view(np.zeros((2, 2)), np.zeros(3), 0.0, 0.0)
    assert ti.TiltIndexSolver([], kin=KIN).solve().status == "failed"


def test_retaking_a_view_replaces_it_and_nonfinite_spots_are_dropped():
    s = ti.TiltIndexSolver([build_phase_lobato("Au")], kin=KIN, lam_nm=LAM)
    s.add_view([[5.0, 0.0], [np.nan, 1.0], [0.0, 7.0]], [10.0, 5.0, -1.0], 1.0, 2.0, index=7)
    assert s.add_view([[6.0, 0.0]], [3.0], 1.0, 2.0, index=7, sigma_pos=0.002) == 1
    assert len(s.views[0].I) == 1 and s.views[0].pos[0, 0] == 6.0 and s.views[0].sigma[0] == 0.002


def test_deterministic():
    out = []
    for _ in range(2):
        rng = np.random.default_rng(71)
        lat = _lat("Fe2O3_hematite")
        R_true = _random_rotation(rng)
        s = ti.TiltIndexSolver([build_phase_lobato(n) for n in ("Fe2O3_hematite", "FeO")], kin=KIN, lam_nm=LAM)
        _survey(s, R_true, lat, rng, 12)
        out.append(s.solve())
    assert np.array_equal(out[0].R_c, out[1].R_c) and out[0].target == out[1].target
    assert out[0].status == out[1].status and out[0].reasons == out[1].reasons


def test_merge_needs_two_observations_and_folds_friedel_mates():
    P = ti.IndexParams()
    g = np.array([[9.0, 1.0, 0.05], [9.0, 1.0, -0.05], [3.0, 8.0, 0.4], [3.05, 8.0, 0.1], [12.0, -4.0, 0.0],
                  [3.0, 8.0, 0.2]])
    I = np.array([100.0, 90.0, 50.0, 40.0, 30.0, 5.0])
    r = ti.merge_reflections(g, I, P)
    assert len(r.I) == 2 and np.allclose(r.I, [100.0, 50.0])                  # the single spot and the weak member drop
    assert np.allclose(r.vec[0], [9.0, 1.0, (100 * 0.05 - 90 * 0.05) / 190])
    assert sorted(r.members[1].tolist()) == [2, 3]


def test_plane_intersection_finds_a_zone_without_a_phase():
    rng = np.random.default_rng(81)
    lat = _lat("Au")
    # crystal with [110] at (3, -2) deg
    d = KIN.stage_rotation(3.0, -2.0).T @ np.array([0.0, 0.0, 1.0])
    c = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    v = np.cross(c, d)
    sn, cs = np.linalg.norm(v), float(c @ d)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K * ((1 - cs) / sn ** 2)
    in_zone = np.abs(lat.G @ c) < 1e-9
    V = ti.fold((lat.G[in_zone] @ R.T)[:14])
    refl = ti.Reflections(V, np.linspace(100.0, 20.0, len(V)), [])
    pl = ti.plane_intersections(refl, KIN, ti.IndexParams())
    assert pl is not None and abs(pl["alpha"] - 3.0) < 0.02 and abs(pl["beta"] + 2.0) < 0.02 and pl["n"] >= 3


# ------------------------------------------------------------------------------------------------ recorded surveys
# (specimen, phases as in the priors file, verified expected, views used)
RECORDED = [("Au_on_holey_carbon", True, 12), ("MgO_cubes_on_lacey", False, 4), ("MgO_small_cubes", False, 4),
            ("FeOx_core_shell", True, 12), ("nanotubes_on_lacey", False, 12), ("needles_on_holey", True, 8),
            ("Ag_nanoprisms", True, 12), ("MgO_Au_ZnO_powder", False, 4)]


def _recorded(specimen):
    """Survey views (not the refinement frames) of one recorded run of the reference solution: spots from OUR eye,
    stage angles from the recorded readbacks; truth = the scorer's final tilt (misorientation < 0.05 mrad)."""
    import yaml
    from emloop.eyes import spots_radial
    d = REF / (specimen + "_s201")
    cfg = ti.load_params()
    acq = cfg["acquisition"]
    zones = json.loads((d / "zones.json").read_text())
    ab = json.loads((d / "series" / "ab.json").read_text())
    p, tau = np.load(d / "cal.npy")                               # projector term (mrad m) and residual tilt (mrad)
    L = acq["camera_length_m"]
    assert set(zones["lengths_m"]) == {L}
    px = acq["screen_width_mm"] / (L * acq["size_px"])
    by_frame = {v: int(k) for k, v in zones["scan_frames"].items()}
    views = []
    for i, kind in enumerate(zones["stages"]):
        if kind != "survey":
            continue
        r = spots_radial.observe(np.load(d / "series" / ("%d.npy" % i)), px, origin_mrad=p / L + tau,
                                 lattice_offset_mrad=tau, **cfg["eye"])
        views.append((by_frame[i], r, math.degrees(ab[i][0]), math.degrees(ab[i][1])))
    truth = next(r["official"] for r in json.loads((REF / "results.json").read_text())["runs"]
                 if r["sample"] == specimen)
    pri = yaml.safe_load((ROOT / "emloop/configs/specimens/mlm3_3_11.yaml").read_text())["specimens"][specimen]
    return cfg, views, tau, truth, pri["phases"]


@pytest.mark.skipif(not (REF / "results.json").is_file(), reason="recorded reference surveys not on this machine")
@pytest.mark.parametrize("specimen,verified,n_views", RECORDED)
def test_recorded_survey(specimen, verified, n_views):
    cfg, views, tau, truth, phases = _recorded(specimen)
    assert len(views) == n_views and truth["misorientation_mrad"] < 0.06
    radius = math.hypot(math.radians(views[0][2]), math.radians(views[0][3]))
    s = ti.TiltIndexSolver([build_phase_lobato(n, v_min=cfg["phase_table"]["v_min_volt"],
                                               n_max=cfg["phase_table"]["n_max"]) for n in phases],
                           kin=KIN, lam_nm=LAM, params=cfg["index"], tau_mrad=tau, phase_choice="listed_order",
                           survey=ts.SurveyParams(radius_rad=radius))
    for idx, r, a, b in views:
        assert r.valid and r.n >= 2
        s.add_view(r.pos, r.I, a, b, index=idx, sigma_pos=r.sigma_pos)
    res = s.solve()
    assert res.phase == phases[0] and res.target is not None
    da = math.radians(res.target["alpha"] - truth["alpha_deg"]) * math.cos(math.radians(truth["beta_deg"]))
    err = 1e3 * math.hypot(da, math.radians(res.target["beta"] - truth["beta_deg"]))
    assert err < 0.35, "target %.3f mrad from the true on-zone tilt" % err
    assert res.verified == verified, res.reasons
    assert abs(res.scale - 1.0) < 1e-4                           # the nominal screen-camera sampling holds
    if not verified:
        assert res.status == "need_more_views" and res.next_views and res.reasons
    assert res.solve_s < 2.0
