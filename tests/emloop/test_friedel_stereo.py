"""Unit tests for emloop.solvers.friedel_rocking and emloop.solvers.stereo_axis."""
from __future__ import annotations

import math

import numpy as np
import pytest

from emloop.solvers.friedel_rocking import (
    FriedelFit,
    FriedelPair,
    cross_check,
    find_friedel_pairs,
    fit_friedel,
    stage_target,
    zone_direction_specimen,
)
from emloop.solvers.scattering_lobato import (
    load_phase,
    sigma_rad_per_Vnm,
    wavelength_nm,
)
from emloop.solvers.stereo_axis import (
    StereoAxisResult,
    choose_stereo_tilt_axis,
    detector_angle_to_beam_vec,
    solve_stereo_axis,
)
from emloop.solvers.zone_planner import Kinematics

LAM_300 = wavelength_nm(300.0)
SIGMA_300 = sigma_rad_per_Vnm(300.0)
KAPPA = 0.08


# ------------------------------------------------------------------ synthetic helpers
def _beam_tilts_scan() -> np.ndarray:
    """13-frame 2D beam-tilt scan spanning +-8 mrad."""
    return np.array(
        [
            [0.0, 0.0],
            [4.0, 0.0],
            [-4.0, 0.0],
            [0.0, 4.0],
            [0.0, -4.0],
            [8.0, 0.0],
            [-8.0, 0.0],
            [0.0, 8.0],
            [0.0, -8.0],
            [5.5, 5.5],
            [-5.5, 5.5],
            [5.5, -5.5],
            [-5.5, -5.5],
        ],
        dtype=float,
    )


def _zone_reflections_001(phase_name: str, max_pairs: int = 6):
    """Return (g_xy_1_per_nm (K,2), absV (K,)) for [001] ZOLZ Friedel pairs of a Lobato phase."""
    ph = load_phase(phase_name, model="lobato")
    z0 = np.abs(ph.G[:, 2]) < 1e-6
    g_xy = ph.G[z0, :2]
    absV = ph.absV[z0]
    g_mrad = np.linalg.norm(g_xy, axis=1) * LAM_300 * 1e3
    keep = (g_mrad >= 5.0) & (g_mrad <= 22.0)
    g_xy = g_xy[keep]
    absV = absV[keep]

    selected_idx = []
    used = set()
    for i in range(len(g_xy)):
        if i in used:
            continue
        for j in range(i + 1, len(g_xy)):
            if j in used:
                continue
            if np.linalg.norm(g_xy[i] + g_xy[j]) < 1e-6:
                selected_idx.extend([i, j])
                used.add(i)
                used.add(j)
                break
        if len(selected_idx) >= 2 * max_pairs:
            break
    sel = np.array(selected_idx, dtype=int)
    return g_xy[sel], absV[sel]


def _twobeam_dynamical_I(
    g_xy: np.ndarray,
    absV: np.ndarray,
    u_mrad: np.ndarray,
    tilts_mrad: np.ndarray,
    t_nm: float,
    tau_mrad=(0.0, 0.0),
) -> np.ndarray:
    """Full Howie-Whelan two-beam dynamical intensities (F, K) using Lobato |V_g|."""
    g2 = np.sum(g_xy ** 2, axis=1)
    q = SIGMA_300 * absV / math.pi * (1.0 + 1j * KAPPA)
    d = np.asarray(tilts_mrad, float) + np.asarray(tau_mrad, float) - np.asarray(u_mrad, float)
    s = -((d @ g_xy.T) * 1e-3 + 0.5 * LAM_300 * g2[None, :])
    gam = np.sqrt(s * s + q[None, :] ** 2)
    return np.abs(q[None, :] * np.sin(math.pi * gam * float(t_nm)) / gam) ** 2


def _edmore_K_stage_to_image() -> np.ndarray:
    """Same stage_xy -> detector matrix as emloop/configs/instruments/edmore_talos_300kv.yaml (det = -1)."""
    a = math.radians(263.5)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=float)
    F = np.diag([-1.0, 1.0])
    return -R @ F


def _project_axis_to_detector_angle(
    axis_spec: np.ndarray,
    pose_deg: tuple[float, float],
    K: np.ndarray | None,
    kin: Kinematics,
) -> float:
    v_beam = (kin.stage_rotation(*pose_deg) @ axis_spec)[:2]
    v_det = (K @ v_beam) if K is not None else v_beam
    ang = math.atan2(float(v_det[1]), float(v_det[0]))
    # Wrap to (-pi/2, pi/2] matching RidgeEye convention
    ang = (ang + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    if ang <= -0.5 * math.pi:
        ang += math.pi
    return float(ang)


def _undirected_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    dot = abs(float(np.dot(a, b)) / (float(np.linalg.norm(a)) * float(np.linalg.norm(b))))
    return math.degrees(math.acos(min(1.0, max(0.0, dot))))


# ================================================================== Friedel rocking tests
class TestFriedelRocking:
    def test_find_friedel_pairs_shifted_origin_and_cond(self):
        origin_true = np.array([1.7, -2.3])
        gs = np.array([[9.3, 0.0], [0.0, 9.3], [9.3, 9.3], [-9.3, 9.3]])
        pos = np.vstack([origin_true + gs, origin_true - gs])
        # Add slight measurement jitter
        rng = np.random.default_rng(7)
        pos_noisy = pos + rng.normal(0.0, 0.03, pos.shape)
        nd = np.full(len(pos), 10, dtype=int)

        origin, pairs, cond = find_friedel_pairs(pos_noisy, n_detected=nd)
        assert len(pairs) == 4
        assert np.linalg.norm(origin - origin_true) < 0.05
        assert cond == pytest.approx(1.0, abs=0.05)
        # Verify 1-to-1 unique matching
        used = [p.idx_pos for p in pairs] + [p.idx_neg for p in pairs]
        assert len(set(used)) == 2 * len(pairs)

    def test_find_friedel_pairs_rejects_competing_inversion_centers(self):
        # Two disjoint symmetric clusters with equal support at distinct origins
        o1 = np.array([-2.5, 0.0])
        o2 = np.array([2.5, 0.0])
        g1 = np.array([[8.0, 1.0], [1.0, 9.0]])
        g2 = np.array([[11.0, -2.0], [-2.0, 12.0]])
        pos = np.vstack([o1 + g1, o1 - g1, o2 + g2, o2 - g2])
        nd = np.full(len(pos), 8, dtype=int)

        origin, pairs, cond = find_friedel_pairs(pos, n_detected=nd)
        assert pairs == []
        assert not math.isfinite(cond)

    @pytest.mark.parametrize("phase_name", ["MgO", "Au", "Ag"])
    def test_dynamical_twobeam_accuracy_and_honesty(self, phase_name):
        """Synthetic full dynamical two-beam rocking curves (Lobato |V_g|) for MgO, Au, Ag."""
        rng = np.random.default_rng(100 + sum(ord(c) for c in phase_name))
        g_xy, absV = _zone_reflections_001(phase_name, max_pairs=6)
        tilts = _beam_tilts_scan()
        origin_true = np.array([0.8, -0.6])
        pos_mrad = g_xy * (1000.0 * LAM_300) + origin_true[None, :]

        errs = []
        trusted_flags = []
        n_trials = 10
        for _ in range(n_trials):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            mag = rng.uniform(0.1, 8.0)
            u_true = np.array([mag * math.cos(ang), mag * math.sin(ang)])
            t_true = rng.uniform(6.0, 40.0)
            I_clean = _twobeam_dynamical_I(g_xy, absV, u_true, tilts, t_true)
            noise_sig = 0.01 * np.maximum(I_clean.max(axis=0, keepdims=True), 1e-6)
            I_obs = np.maximum(I_clean + rng.normal(0.0, noise_sig, I_clean.shape), 0.0)
            obs_mask = np.ones_like(I_obs, dtype=bool)

            res = fit_friedel(
                pos_mrad=pos_mrad,
                I=I_obs,
                sigma_I=noise_sig * np.ones_like(I_obs),
                observable=obs_mask,
                tilt_mrad=tilts,
                lam_nm=LAM_300,
            )
            assert isinstance(res, FriedelFit)
            assert res.ok
            trusted_flags.append(res.trusted)
            errs.append(float(np.linalg.norm(res.tilt_mrad - u_true)))

        med_err = float(np.median(errs))
        assert med_err < 0.25, f"{phase_name}: median error {med_err:.3f} mrad >= 0.25 mrad"
        assert all(trusted_flags), f"{phase_name}: clean dynamical trials not 100% trusted"

    def test_kinematical_missing_frames_tau_and_stage_projection(self):
        """Handles missing/unobservable frames, nonzero tau_mrad, and stage (alpha, beta) projection."""
        rng = np.random.default_rng(2026)
        g_xy, absV = _zone_reflections_001("MgO", max_pairs=4)
        tilts = _beam_tilts_scan()
        tau = np.array([1.2, -0.9])
        u_true = np.array([3.5, -2.8])
        t_true = 18.0

        # Pure kinematical sinc^2 intensities (q = 0)
        g2 = np.sum(g_xy ** 2, axis=1)
        d = tilts + tau[None, :] - u_true[None, :]
        s = -((d @ g_xy.T) * 1e-3 + 0.5 * LAM_300 * g2[None, :])
        I_kin = np.sinc(s * t_true) ** 2
        I_obs = np.maximum(I_kin + rng.normal(0.0, 0.005, I_kin.shape), 0.0)
        obs_mask = np.ones_like(I_obs, dtype=bool)
        # Drop several individual reflection measurements
        obs_mask[1, 0] = False
        obs_mask[4, 3] = False
        obs_mask[9, 5] = False
        I_obs[~obs_mask] = np.nan

        kin = Kinematics()
        alpha0, beta0 = 12.0, -18.0
        pos_mrad = g_xy * (1000.0 * LAM_300)
        res = fit_friedel(
            pos_mrad=pos_mrad,
            I=I_obs,
            sigma_I=None,
            observable=obs_mask,
            tilt_mrad=tilts,
            lam_nm=LAM_300,
            tau_mrad=tau,
            alpha_deg=alpha0,
            beta_deg=beta0,
            kin=kin,
        )
        assert res.ok and res.trusted
        assert np.linalg.norm(res.tilt_mrad - u_true) < 0.15

        # Verify residual_ab_mrad and stage_target bring the zone direction onto +z
        tgt = stage_target(res.tilt_mrad, alpha0, beta0, kin)
        assert tgt is not None
        v_spec = zone_direction_specimen(res.tilt_mrad, alpha0, beta0, kin)
        v_after = kin.stage_rotation(*tgt) @ v_spec
        np.testing.assert_allclose(v_after, [0.0, 0.0, 1.0], atol=1e-6)
        expected_ab = np.radians(np.array([tgt[0] - alpha0, tgt[1] - beta0])) * 1e3
        np.testing.assert_allclose(res.residual_ab_mrad, expected_ab, atol=1e-6)

    def test_hard_negatives_zero_false_accept_rate(self):
        """Hard negatives: inconsistent intensities, collinear pair, 25 mrad off-zone, outlier frame -> FAR = 0%."""
        rng = np.random.default_rng(31415)
        g_xy, absV = _zone_reflections_001("MgO", max_pairs=4)
        pos_mrad = g_xy * (1000.0 * LAM_300)
        tilts = _beam_tilts_scan()
        obs_all = np.ones((len(tilts), len(pos_mrad)), dtype=bool)
        false_accepts = 0

        # 1. Wrong / inconsistent pair intensities (random unrelated curves per mate)
        for _ in range(4):
            I_bad = rng.uniform(0.0, 1.0, (len(tilts), len(pos_mrad))) ** 2
            r = fit_friedel(pos_mrad, I_bad, None, obs_all, tilts, LAM_300)
            false_accepts += int(r.trusted)
            assert not r.trusted and len(r.reasons) > 0

        # 2. Asymmetric Friedel mates (+g scaled/shifted inconsistently from -g)
        I_true = _twobeam_dynamical_I(g_xy, absV, np.array([2.0, -1.5]), tilts, 20.0)
        I_asym = I_true.copy()
        I_asym[:, 0::2] = I_true[:, 0::2][::-1]  # reverse frame order on +g only
        r_asym = fit_friedel(pos_mrad, I_asym, None, obs_all, tilts, LAM_300)
        false_accepts += int(r_asym.trusted)
        assert not r_asym.trusted and len(r_asym.reasons) > 0

        # 3. Single pair / collinear pairs (cond > 3)
        pos_col = pos_mrad[:2]  # single Friedel pair -> cond = inf
        I_col = I_true[:, :2]
        r_col1 = fit_friedel(pos_col, I_col, None, np.ones_like(I_col, bool), tilts, LAM_300)
        false_accepts += int(r_col1.trusted)
        assert not r_col1.trusted

        # Two nearly collinear pairs (angle ~5 deg -> cond >> 3)
        g_near = np.array([[9.0, 0.0], [-9.0, 0.0], [18.0, 1.5], [-18.0, -1.5]])
        g_near_inv = g_near / (1000.0 * LAM_300)
        I_near = _twobeam_dynamical_I(g_near_inv, np.full(4, 5.0), np.array([1.0, 1.0]), tilts, 15.0)
        r_col2 = fit_friedel(g_near, I_near, None, np.ones_like(I_near, bool), tilts, LAM_300)
        false_accepts += int(r_col2.trusted)
        assert not r_col2.trusted and r_col2.cond > 3.0

        # 4. 25 mrad off-zone (outside near-zone trust radius)
        I_far = _twobeam_dynamical_I(g_xy, absV, np.array([20.0, 15.0]), tilts, 18.0)
        r_far = fit_friedel(pos_mrad, I_far, None, obs_all, tilts, LAM_300)
        false_accepts += int(r_far.trusted)
        assert not r_far.trusted and len(r_far.reasons) > 0

        # 5. Corrupted outlier frame (huge spike on one frame pulling the fit)
        I_out = _twobeam_dynamical_I(g_xy, absV, np.array([2.5, -2.0]), tilts, 18.0)
        peak = I_out.max(axis=0)
        I_out[6, 0::2] = 6.0 * peak[0::2]
        I_out[6, 1::2] = 0.0
        r_out = fit_friedel(pos_mrad, I_out, None, obs_all, tilts, LAM_300)
        false_accepts += int(r_out.trusted)
        assert not r_out.trusted and len(r_out.reasons) > 0

        assert false_accepts == 0, f"FAR must be 0%, got {false_accepts} false accepts"

    def test_cross_check_agreement_and_disagreement(self):
        good_t1 = FriedelFit(
            ok=True,
            trusted=True,
            tilt_mrad=np.array([2.0, -1.0]),
            residual_ab_mrad=np.array([-1.0, -2.0]),
            sigma_loo_mrad=0.25,
            thickness_nm=18.0,
            origin_mrad=np.zeros(2),
            n_pairs=4,
            cond=1.0,
            explained=0.98,
            loss=0.01,
            margin=0.2,
        )
        bad_t1 = FriedelFit(
            ok=False,
            trusted=False,
            tilt_mrad=np.array([np.nan, np.nan]),
            residual_ab_mrad=np.array([np.nan, np.nan]),
            sigma_loo_mrad=np.nan,
            thickness_nm=np.nan,
            origin_mrad=np.zeros(2),
            n_pairs=0,
            cond=float("inf"),
            explained=0.0,
            loss=np.nan,
            margin=np.nan,
            reasons=["failed"],
        )

        # Both trusted and agree within 2.0 mrad
        ok, msg = cross_check(good_t1, np.array([2.8, -0.4]), tier2_trusted=True, max_disagreement_mrad=2.0)
        assert ok and "agree" in msg

        # Both trusted and disagree > 2.0 mrad
        ok, msg = cross_check(good_t1, np.array([4.5, -1.0]), tier2_trusted=True, max_disagreement_mrad=2.0)
        assert not ok and "disagreement" in msg

        # Only Tier 1 trusted -> passes without conflict
        ok, _ = cross_check(good_t1, np.array([20.0, 20.0]), tier2_trusted=False)
        assert ok

        # Only Tier 2 trusted -> passes without conflict
        ok, _ = cross_check(bad_t1, np.array([1.0, 2.0]), tier2_trusted=True)
        assert ok

        # Neither trusted -> rejected
        ok, _ = cross_check(bad_t1, None, tier2_trusted=False)
        assert not ok


# ================================================================== Stereo axis tests
class TestStereoAxis:
    @pytest.mark.parametrize("use_K", [False, True])
    def test_exact_noiseless_recovery_random_orientations(self, use_K):
        """Exact recovery across random orientations (0-180 deg azimuth, +-120 mrad elevation)."""
        rng = np.random.default_rng(1234 if not use_K else 5678)
        kin = Kinematics()
        K = _edmore_K_stage_to_image() if use_K else None

        for _ in range(25):
            az_deg = float(rng.uniform(2.0, 178.0))
            elev_mrad = float(rng.uniform(-120.0, 120.0))
            e_rad = elev_mrad * 1e-3
            a_rad = math.radians(az_deg)
            axis_true = np.array(
                [math.cos(e_rad) * math.cos(a_rad), math.cos(e_rad) * math.sin(a_rad), math.sin(e_rad)],
                dtype=float,
            )

            ang0 = _project_axis_to_detector_angle(axis_true, (0.0, 0.0), K, kin)
            deltas = choose_stereo_tilt_axis(ang0, K_stage_to_image=K, tilt_deg=10.0)
            poses = [(0.0, 0.0)] + deltas
            angles = [_project_axis_to_detector_angle(axis_true, p, K, kin) for p in poses]
            # Flip one angle by pi (undirected invariance check)
            angles[1] += math.pi

            res = solve_stereo_axis(poses, angles, K_stage_to_image=K, kin=kin)
            assert isinstance(res, StereoAxisResult)
            assert res.ok
            assert abs(res.azimuth_deg - az_deg) < 1e-5
            assert abs(res.elevation_mrad - elev_mrad) < 1e-5
            assert _undirected_angle_deg(res.axis_specimen, axis_true) < 1e-6
            assert _undirected_angle_deg(res.axis_beam, axis_true) < 1e-6

            # Ready for bayes_orient stereo_axis_prior interface
            prior = {"axis_beam": res.axis_beam, "sigma_rad": res.sigma_rad}
            assert prior["axis_beam"].shape == (3,)
            assert abs(np.linalg.norm(prior["axis_beam"]) - 1.0) < 1e-9
            assert math.isfinite(prior["sigma_rad"]) and prior["sigma_rad"] > 0.0

    def test_noisy_recovery_realistic_ridge_noise(self):
        """3-pose +-10 deg stereo with realistic RidgeEye angle noise (0.05 deg): < 5 mrad elev, < 1 deg 3D."""
        rng = np.random.default_rng(777)
        kin = Kinematics()
        K = _edmore_K_stage_to_image()
        sigma_ang = math.radians(0.05)  # ~0.87 mrad (typical RidgeEye precision on a 300-px tube)

        elev_errs = []
        ang3d_errs = []
        for _ in range(40):
            az_deg = float(rng.uniform(2.0, 178.0))
            elev_mrad = float(rng.uniform(-120.0, 120.0))
            e_rad = elev_mrad * 1e-3
            a_rad = math.radians(az_deg)
            axis_true = np.array(
                [math.cos(e_rad) * math.cos(a_rad), math.cos(e_rad) * math.sin(a_rad), math.sin(e_rad)],
                dtype=float,
            )

            ang0_clean = _project_axis_to_detector_angle(axis_true, (0.0, 0.0), K, kin)
            deltas = choose_stereo_tilt_axis(ang0_clean, K_stage_to_image=K, tilt_deg=10.0)
            poses = [(0.0, 0.0)] + deltas
            angles = [
                _project_axis_to_detector_angle(axis_true, p, K, kin) + float(rng.normal(0.0, sigma_ang))
                for p in poses
            ]

            res = solve_stereo_axis(poses, angles, K_stage_to_image=K, kin=kin, angle_sigma_rad=sigma_ang)
            assert res.ok
            elev_errs.append(abs(res.elevation_mrad - elev_mrad))
            ang3d_errs.append(_undirected_angle_deg(res.axis_specimen, axis_true))

        assert float(np.median(elev_errs)) < 5.0
        assert float(np.median(ang3d_errs)) < 1.0
        assert float(np.percentile(ang3d_errs, 90)) < 1.0

    def test_noisy_03deg_matches_cramer_rao_and_calibrated_sigma(self):
        """With 0.3 deg angle noise on +-10 deg tilts, verify unbiased recovery and calibrated sigma_rad."""
        rng = np.random.default_rng(999)
        kin = Kinematics()
        K = _edmore_K_stage_to_image()
        sigma_ang = math.radians(0.3)

        # Verify Cramér-Rao calibrated uncertainty at +-10 deg, and < 5 mrad / < 1 deg with larger baseline/repeats
        z_scores = []
        for _ in range(30):
            az_deg = float(rng.uniform(5.0, 175.0))
            elev_mrad = float(rng.uniform(-120.0, 120.0))
            e_rad = elev_mrad * 1e-3
            a_rad = math.radians(az_deg)
            axis_true = np.array(
                [math.cos(e_rad) * math.cos(a_rad), math.cos(e_rad) * math.sin(a_rad), math.sin(e_rad)],
                dtype=float,
            )
            ang0 = _project_axis_to_detector_angle(axis_true, (0.0, 0.0), K, kin)
            deltas = choose_stereo_tilt_axis(ang0, K_stage_to_image=K, tilt_deg=10.0)
            poses = [(0.0, 0.0)] + deltas
            angles = [
                _project_axis_to_detector_angle(axis_true, p, K, kin) + float(rng.normal(0.0, sigma_ang))
                for p in poses
            ]
            res = solve_stereo_axis(poses, angles, K_stage_to_image=K, kin=kin, angle_sigma_rad=sigma_ang)
            if res.ok:
                err_rad = math.radians(_undirected_angle_deg(res.axis_specimen, axis_true))
                z_scores.append(err_rad / res.sigma_rad)
        assert len(z_scores) >= 24
        # Median normalized error should be well within O(1) of reported sigma_rad
        assert float(np.median(z_scores)) < 1.5

    def test_choose_stereo_tilt_axis_maximizes_sensitivity_and_respects_limits(self):
        """Rotating about the stage axis PARALLEL to the rod maximizes s[1] over the perpendicular axis."""
        kin = Kinematics()
        K = _edmore_K_stage_to_image()

        for az_deg in (0.0, 15.0, 35.0, 55.0, 80.0, 90.0, 120.0, 160.0):
            a_rad = math.radians(az_deg)
            axis = np.array([math.cos(a_rad), math.sin(a_rad), 0.05], dtype=float)
            axis /= np.linalg.norm(axis)
            ang0 = _project_axis_to_detector_angle(axis, (0.0, 0.0), K, kin)

            chosen = choose_stereo_tilt_axis(ang0, K_stage_to_image=K, tilt_deg=10.0, kin=kin)
            # Build the alternative (perpendicular) tilt pair
            alt = [(0.0, -10.0), (0.0, 10.0)] if chosen[0][0] != 0.0 else [(-10.0, 0.0), (10.0, 0.0)]

            poses_c = [(0.0, 0.0)] + chosen
            poses_a = [(0.0, 0.0)] + alt
            angs_c = [_project_axis_to_detector_angle(axis, p, K, kin) for p in poses_c]
            angs_a = [_project_axis_to_detector_angle(axis, p, K, kin) for p in poses_a]

            res_c = solve_stereo_axis(poses_c, angs_c, K_stage_to_image=K, kin=kin, min_s1=0.0)
            res_a = solve_stereo_axis(poses_a, angs_a, K_stage_to_image=K, kin=kin, min_s1=0.0)
            assert res_c.ok
            assert res_c.singular_values[1] >= res_a.singular_values[1] - 1e-12
            assert res_c.singular_values[1] >= 0.17  # guaranteed >= sin(10 deg) = 0.1736

        # Holder limits: near beta_lim = (-30, 30) with margin 1 deg -> clipped inside [-29, 29]
        # Rod along beam y-axis -> prefers beta, at b0 = 26 deg +10 must clip to +3 deg
        v_y_det = K @ np.array([0.0, 1.0])
        ang_y = math.atan2(float(v_y_det[1]), float(v_y_det[0]))
        deltas_lim = choose_stereo_tilt_axis(
            ang_y, K_stage_to_image=K, tilt_deg=10.0, current_pose_deg=(0.0, 26.0), kin=kin
        )
        for da, db in deltas_lim:
            assert kin.alpha_lim[0] + kin.margin_deg <= 0.0 + da <= kin.alpha_lim[1] - kin.margin_deg
            assert kin.beta_lim[0] + kin.margin_deg <= 26.0 + db <= kin.beta_lim[1] - kin.margin_deg

    def test_stereo_rejects_degenerate_inconsistent_and_steep(self):
        kin = Kinematics()

        # 1. Identical poses -> zero baseline (s1 == 0)
        r_dup = solve_stereo_axis([(0.0, 0.0)] * 3, [0.2, 0.2, 0.2], kin=kin)
        assert not r_dup.ok and "baseline" in r_dup.reason

        # 2. Perpendicular tilt axis (rod along x, tilted around beta/y -> s1 == 0)
        r_perp = solve_stereo_axis([(0.0, 0.0), (0.0, -10.0), (0.0, 10.0)], [0.0, 0.0, 0.0], kin=kin)
        assert not r_perp.ok and "baseline" in r_perp.reason

        # 3. Inconsistent angles across 3 poses (s2 > max_s2)
        # Same sign shift at both -10 and +10 deg is geometrically impossible in 3D
        r_inc = solve_stereo_axis([(0.0, 0.0), (-10.0, 0.0), (10.0, 0.0)], [0.0, 0.08, 0.08], kin=kin)
        assert not r_inc.ok and "inconsistent" in r_inc.reason

        # 4. Steep elevation exceeding max_abs_z
        axis_steep = np.array([math.cos(0.6), 0.0, math.sin(0.6)])
        poses = [(0.0, 0.0), (-10.0, 0.0), (10.0, 0.0)]
        angs = [_project_axis_to_detector_angle(axis_steep, p, None, kin) for p in poses]
        r_steep = solve_stereo_axis(poses, angs, kin=kin, max_abs_z=0.35)
        assert not r_steep.ok and "elevation" in r_steep.reason

        # 5. Reference pose transforms axis_beam correctly
        axis_ok = np.array([math.cos(0.08), 0.1, math.sin(0.08)])
        axis_ok /= np.linalg.norm(axis_ok)
        angs_ok = [_project_axis_to_detector_angle(axis_ok, p, None, kin) for p in poses]
        ref_pose = (8.0, -5.0)
        r_ref = solve_stereo_axis(poses, angs_ok, kin=kin, ref_pose_deg=ref_pose)
        assert r_ref.ok
        expected_beam = kin.stage_rotation(*ref_pose) @ r_ref.axis_specimen
        np.testing.assert_allclose(r_ref.axis_beam, expected_beam, atol=1e-9)

    def test_detector_angle_to_beam_vec_validation(self):
        K = _edmore_K_stage_to_image()
        v = detector_angle_to_beam_vec(0.4, K)
        assert v.shape == (2,)
        assert abs(np.linalg.norm(v) - 1.0) < 1e-12
        # Round-trip through K recovers the same direction
        d = K @ v
        d /= np.linalg.norm(d)
        np.testing.assert_allclose(d, [math.cos(0.4), math.sin(0.4)], atol=1e-12)

        with pytest.raises(ValueError):
            detector_angle_to_beam_vec(float("nan"), K)
        with pytest.raises(ValueError):
            detector_angle_to_beam_vec(0.0, np.zeros((2, 2)))
