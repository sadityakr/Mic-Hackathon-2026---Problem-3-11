"""Unit tests for emloop.solvers.bayes_orient and emloop.solvers.active_probe."""
from __future__ import annotations

import math

import numpy as np
import pytest

from emloop.solvers import tilt_series
from emloop.solvers.active_probe import select_probes, verify_ring_radius_mrad
from emloop.solvers.bayes_orient import (
    KAPPA,
    OrientMode,
    OrientPosterior,
    expm_so3,
    infer_orientation,
    laue_distance_rad,
    predict_tracks,
    select_zone_target,
    twobeam_intensity_np,
    verify_cold_start,
)
from emloop.solvers.scattering_lobato import (
    PHASES,
    CompositePhase,
    load_phase,
    sigma_rad_per_Vnm,
    wavelength_nm,
)
from emloop.solvers.zone_planner import Kinematics, zone_list


# ------------------------------------------------------------------ helpers
def _rot_align(v_cryst: np.ndarray, v_beam: np.ndarray, roll_rad: float = 0.0) -> np.ndarray:
    vc = np.asarray(v_cryst, dtype=float)
    vc /= np.linalg.norm(vc)
    vb = np.asarray(v_beam, dtype=float)
    vb /= np.linalg.norm(vb)
    c = float(np.clip(vc @ vb, -1.0, 1.0))
    if c > 1.0 - 1e-10:
        R0 = np.eye(3)
    elif c < -1.0 + 1e-10:
        ref = np.array([1.0, 0.0, 0.0]) if abs(vc[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(vc, ref)
        ax /= np.linalg.norm(ax)
        R0 = expm_so3(math.pi * ax)
    else:
        ax = np.cross(vc, vb)
        ax /= np.linalg.norm(ax)
        R0 = expm_so3(math.acos(c) * ax)
    return expm_so3(roll_rad * vb) @ R0


def _rocking_tilts(radii=(14.0, 32.0), counts=(8, 16)) -> np.ndarray:
    pts = [np.zeros((1, 2), dtype=float)]
    for idx, (r, n) in enumerate(zip(radii, counts)):
        pts.append(tilt_series.ring(n, r, phase_rad=(idx % 2) * math.pi / n))
    return np.vstack(pts)


def _synth_obs(
    phase,
    R_b: np.ndarray,
    T_nm: float,
    tilts: np.ndarray,
    lam_nm: float,
    rng: np.random.Generator,
    *,
    tau_mrad=(0.0, 0.0),
    origin_shift=(0.0, 0.0),
    vg_jitter: float = 0.10,
    pos_sigma: float = 0.10,
    I_scale: float = 1.5e5,
    bg_noise: float = 12.0,
    max_g: float = 25.0,
    min_g: float = 2.8,
    only_friedel_pair: bool = False,
):
    sig = sigma_rad_per_Vnm(300.0)
    tau = np.asarray(tau_mrad, dtype=float)
    d_eff = tilts + tau[None, :]
    Gb = phase.G @ R_b.T
    pos_true = Gb[:, :2] * (lam_nm * 1e3)
    rad = np.hypot(pos_true[:, 0], pos_true[:, 1])
    jit = np.clip(1.0 + rng.normal(0.0, vg_jitter * 0.6, size=len(phase.absV)), 0.6, 1.4)
    qr = sig * (phase.absV * jit) / math.pi
    qi = KAPPA * qr
    s0 = -(Gb[:, 2] + 0.5 * lam_nm * (phase.g ** 2))
    s = s0[None, :] - (d_eff * 1e-3) @ Gb[:, :2].T
    I_clean = twobeam_intensity_np(s, qr[None, :], qi[None, :], T_nm) * I_scale
    peak = np.max(I_clean, axis=0)
    vis = np.flatnonzero((rad >= min_g) & (rad <= max_g) & (peak >= 6.0 * bg_noise))
    vis = vis[np.argsort(-peak[vis])]
    if only_friedel_pair and len(vis) >= 2:
        h0 = vis[0]
        p0 = pos_true[h0]
        partners = [h for h in vis[1:] if np.linalg.norm(pos_true[h] + p0) < 0.4]
        vis = np.array([h0, partners[0]], dtype=int) if partners else vis[:2]
    pos_out = pos_true[vis] + rng.normal(0.0, pos_sigma, size=(len(vis), 2)) + np.asarray(origin_shift, float)[None, :]
    I_sel = I_clean[:, vis]
    sig_out = np.sqrt(np.maximum(I_sel, 0.0) * 0.6 + bg_noise * bg_noise)
    I_out = np.maximum(I_sel + rng.normal(0.0, sig_out), 0.0)
    obs_out = np.ones_like(I_out, dtype=bool)
    return pos_out, I_out, sig_out, obs_out


def _zone_or_so3_err_deg(post: OrientPosterior, R_true: np.ndarray, phase) -> float:
    assert post.ok and post.R_b is not None and post.best is not None
    es = math.degrees(laue_distance_rad(post.R_b, R_true, phase.ops))
    _, d_t = zone_list(phase.A, max_index=3)
    zb_t = d_t @ R_true.T
    zb_t *= np.where(zb_t[:, 2] >= 0.0, 1.0, -1.0)[:, None]
    zc = np.asarray(post.best.nearest_uvw, dtype=float) @ post.best.phase_obj.A
    zc /= np.linalg.norm(zc)
    zp = post.R_b @ zc
    if zp[2] < 0.0:
        zp = -zp
    ez = math.degrees(math.acos(max(-1.0, min(1.0, float(np.max(zb_t @ zp))))))
    return min(es, ez)


# ------------------------------------------------------------------ 1. All 8 phases + CompositePhase
@pytest.mark.parametrize("phase_name", list(PHASES) + ["Fe2O3_hematite+FeO"])
def test_all_phases_and_composite_lobato(phase_name: str):
    rng = np.random.default_rng(100 + abs(hash(phase_name)) % 1000)
    lam = wavelength_nm(300.0)
    tilts = _rocking_tilts()
    if phase_name == "Fe2O3_hematite+FeO":
        ph = CompositePhase(["Fe2O3_hematite", "FeO"], model="lobato")
    else:
        ph = load_phase(phase_name, model="lobato")
    # Pick a low-index zone tilted off by ~8 deg so multiple non-collinear spots are excited
    uvw_all, d_all = zone_list(ph.A, max_index=1)
    R0 = _rot_align(d_all[0], np.array([0.0, 0.0, 1.0]), roll_rad=0.73)
    R_true = expm_so3(np.array([0.11, -0.08, 0.0])) @ R0
    T_true = 16.0
    p, I, s, o = _synth_obs(ph, R_true, T_true, tilts, lam, rng, tau_mrad=(0.8, -0.5))
    post = infer_orientation(p, I, s, o, tilts, [ph], lam_nm=lam, tau_mrad=(0.8, -0.5), device="auto")
    assert post.ok
    err = _zone_or_so3_err_deg(post, R_true, ph)
    assert err < 1.5, f"{phase_name}: err={err:.2f} deg"
    assert abs(post.thickness_nm - T_true) / T_true < 0.35

    # Zone target selection (uses primary lattice A for CompositePhase)
    zt = select_zone_target(post, alpha_deg=0.0, beta_deg=0.0, kin=Kinematics())
    assert zt is not None
    assert zt.phase == ph.name
    assert 0.0 <= zt.prob_within_tol <= 1.0


# ------------------------------------------------------------------ 2. PRIORS=off multi-phase identification
def test_priors_off_multiphase_identification():
    rng = np.random.default_rng(2026)
    lam = wavelength_nm(300.0)
    tilts = _rocking_tilts()
    all_phases = [load_phase(n, model="lobato") for n in PHASES] + [CompositePhase(["Fe2O3_hematite", "FeO"], model="lobato")]

    for target_name in ("MgO", "ZnO", "Fe2O3_hematite+FeO"):
        ph = next(x for x in all_phases if x.name == target_name)
        _, d_all = zone_list(ph.A, max_index=1)
        R_true = expm_so3(np.array([-0.09, 0.12, 0.0])) @ _rot_align(d_all[0], np.array([0.0, 0.0, 1.0]), 1.1)
        p, I, s, o = _synth_obs(ph, R_true, 18.0, tilts, lam, rng)
        post = infer_orientation(p, I, s, o, tilts, all_phases, lam_nm=lam, device="auto")
        assert post.ok
        assert post.phase == target_name, f"Expected {target_name}, got {post.phase} (probs={post.phase_probs})"
        err = _zone_or_so3_err_deg(post, R_true, ph)
        assert err < 1.5


# ------------------------------------------------------------------ 3. GPU vs CPU parity & CPU latency < 1.0 s
def test_gpu_cpu_parity_and_cpu_latency():
    rng = np.random.default_rng(303)
    lam = wavelength_nm(300.0)
    tilts = _rocking_tilts()
    ph = load_phase("MgO", model="lobato")
    _, d_all = zone_list(ph.A, max_index=1)
    R_true = expm_so3(np.array([0.07, 0.09, 0.0])) @ _rot_align(d_all[0], np.array([0.0, 0.0, 1.0]), 0.4)
    p, I, s, o = _synth_obs(ph, R_true, 22.0, tilts, lam, rng, vg_jitter=0.05)

    post_cpu = infer_orientation(p, I, s, o, tilts, [ph], lam_nm=lam, device="cpu")
    assert post_cpu.ok and post_cpu.device == "cpu"
    assert post_cpu.seconds < 1.0, f"CPU latency {post_cpu.seconds:.3f} s >= 1.0 s"
    assert _zone_or_so3_err_deg(post_cpu, R_true, ph) < 1.0

    post_auto = infer_orientation(p, I, s, o, tilts, [ph], lam_nm=lam, device="auto")
    assert post_auto.ok
    # Parity between auto (CUDA if available) and CPU within < 0.5 deg
    diff_deg = math.degrees(laue_distance_rad(post_auto.R_b, post_cpu.R_b, ph.ops))
    # Also allow 180-deg ZOLZ twin parity on the zone vector
    du_deg = math.degrees(np.linalg.norm(post_auto.best.nearest_u_mrad - post_cpu.best.nearest_u_mrad) * 1e-3)
    assert min(diff_deg, du_deg) < 0.5, f"GPU/CPU mismatch: so3={diff_deg:.3f} deg, zone={du_deg:.3f} deg"


# ------------------------------------------------------------------ 4. Stereo axis prior on collinear 1-pair graphite CNT
def test_stereo_axis_prior_disambiguates_collinear_cnt():
    rng = np.random.default_rng(404)
    lam = wavelength_nm(300.0)
    tilts = _rocking_tilts((16.0, 34.0), (8, 16))
    ph = load_phase("graphite", model="lobato")

    # Tube axis roughly in xy plane, graphite a-axis along tube, 4.5 nm wall, ONLY 1 basal (0002) Friedel pair!
    tube_axis = np.array([0.82, 0.55, 0.16], dtype=float)
    tube_axis /= np.linalg.norm(tube_axis)
    R_true = _rot_align(np.array([1.0, 0.0, 0.0]), tube_axis, roll_rad=0.15)
    p, I, s, o = _synth_obs(ph, R_true, 4.5, tilts, lam, rng, vg_jitter=0.05, only_friedel_pair=True)
    assert len(p) == 2  # strictly 1 collinear Friedel pair

    # Without stereo prior: active_probe detects collinear tracks and flags needs_stereo=True
    post_no_st = infer_orientation(p, I, s, o, tilts, [ph], lam_nm=lam, device="auto")
    plan_col = select_probes(post_no_st, tilts, acceptance_mrad=60.0, keep_radius_mrad=23.0, lam_nm=lam)
    assert plan_col.mode == "orthogonal_rocking" and plan_col.needs_stereo is True

    # With stereo_axis_prior (zero specimen-name branching): recovers full 3D orientation < 2 deg!
    ax_noisy = tube_axis + rng.normal(0.0, 0.01, size=3)
    ax_noisy /= np.linalg.norm(ax_noisy)
    post_st = infer_orientation(
        p, I, s, o, tilts, [ph], lam_nm=lam,
        stereo_axis_prior={"axis_beam": ax_noisy, "sigma_rad": 0.04},
        device="auto",
    )
    assert post_st.ok and post_st.used_stereo_prior
    err = _zone_or_so3_err_deg(post_st, R_true, ph)
    assert err < 2.0, f"Collinear CNT with stereo err={err:.2f} deg"


# ------------------------------------------------------------------ 5. Active OED (EIG, D-optimal, verify_ring_radius)
def test_active_probe_verify_ring_radius_formula():
    lam = wavelength_nm(300.0)
    # 25 nm MgO [001]: g_200 = 2 / 0.42117 = 4.749 nm^-1 -> ~10.0 mrad
    r_mgo = verify_ring_radius_mrad(2.0 / 0.42117, 25.0, lam)
    assert abs(r_mgo - 10.0) < 0.2
    # 8 nm Ag [111]: g_220 = sqrt(8) / 0.40853 = 6.923 nm^-1 -> ~15.8 mrad
    r_ag = verify_ring_radius_mrad(math.sqrt(8.0) / 0.40853, 8.0, lam)
    assert abs(r_ag - 15.84) < 0.25
    # 8 nm Au [110]: g_111 = sqrt(3) / 0.40782 = 4.247 nm^-1 -> ~18.9 mrad
    r_au = verify_ring_radius_mrad(math.sqrt(3.0) / 0.40782, 8.0, lam)
    assert abs(r_au - 18.90) < 0.25


def test_active_probe_eig_doptimal_and_well_constrained():
    lam = wavelength_nm(300.0)
    ph = load_phase("MgO", model="lobato")
    R1 = expm_so3(np.array([0.005, 0.0, 0.0]))
    R2 = expm_so3(np.array([-0.015, 0.012, 0.0]))
    cov_tight = np.eye(3) * (0.3e-3 ** 2)
    cov_wide = np.eye(3) * (3.5e-3 ** 2)
    dirs_2d = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])

    m1 = OrientMode(
        phase="MgO", phase_obj=ph, R_b=R1, R_c=R1, thickness_nm=18.0, log_post=20.0, weight=0.55,
        cov_rad2=cov_tight, sigma_tilt_mrad=0.3, explained=0.9, pos_rms_mrad=0.1, n_matched=6,
        scale_a0=1e4, nearest_uvw=(0, 0, 1), nearest_offset_mrad=5.0, nearest_u_mrad=np.array([5.0, 0.0]),
    )
    m2 = OrientMode(
        phase="MgO", phase_obj=ph, R_b=R2, R_c=R2, thickness_nm=18.0, log_post=19.8, weight=0.45,
        cov_rad2=cov_tight, sigma_tilt_mrad=0.3, explained=0.88, pos_rms_mrad=0.12, n_matched=6,
        scale_a0=1e4, nearest_uvw=(0, 0, 1), nearest_offset_mrad=19.2, nearest_u_mrad=np.array([-15.0, 12.0]),
    )

    existing = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])

    # Case 1: Multimodal -> EIG disambiguation
    post_bi = OrientPosterior(True, [m1, m2], {"MgO": 1.0}, np.zeros(2), 6, 1.0, dirs_2d, False, "cpu", 0.01)
    plan_eig = select_probes(post_bi, existing, acceptance_mrad=60.0, keep_radius_mrad=23.0, lam_nm=lam, n_probes=3)
    assert plan_eig.mode == "eig_disambiguate"
    assert 1 <= len(plan_eig.tilts_mrad) <= 3
    assert np.all(plan_eig.scores > 0.0)
    # Verify selected tilts really separate mode 1 and mode 2 predictions!
    _, I1, _ = predict_tracks(ph, R1, plan_eig.tilts_mrad, 18.0, lam_nm=lam)
    _, I2, _ = predict_tracks(ph, R2, plan_eig.tilts_mrad, 18.0, lam_nm=lam)
    assert float(np.linalg.norm(I1 - I2)) > 0.1

    # Case 2: Unimodal with high uncertainty -> D-optimal Fisher information
    m_unc = OrientMode(
        phase="MgO", phase_obj=ph, R_b=R1, R_c=R1, thickness_nm=10.0, log_post=20.0, weight=1.0,
        cov_rad2=cov_wide, sigma_tilt_mrad=3.5, explained=0.9, pos_rms_mrad=0.1, n_matched=6,
        scale_a0=1e4, nearest_uvw=(0, 0, 1), nearest_offset_mrad=5.0, nearest_u_mrad=np.array([5.0, 0.0]),
    )
    post_unc = OrientPosterior(True, [m_unc], {"MgO": 1.0}, np.zeros(2), 6, 1.0, dirs_2d, False, "cpu", 0.01)
    plan_d = select_probes(post_unc, existing, acceptance_mrad=60.0, keep_radius_mrad=23.0, lam_nm=lam, n_probes=3)
    assert plan_d.mode == "d_optimal"
    assert 1 <= len(plan_d.tilts_mrad) <= 3
    assert np.all(plan_d.scores > 0.0)

    # Case 4: Unimodal and well-constrained -> none
    m_ok = OrientMode(
        phase="MgO", phase_obj=ph, R_b=R1, R_c=R1, thickness_nm=18.0, log_post=20.0, weight=1.0,
        cov_rad2=cov_tight, sigma_tilt_mrad=0.3, explained=0.95, pos_rms_mrad=0.1, n_matched=6,
        scale_a0=1e4, nearest_uvw=(0, 0, 1), nearest_offset_mrad=5.0, nearest_u_mrad=np.array([5.0, 0.0]),
    )
    post_ok = OrientPosterior(True, [m_ok], {"MgO": 1.0}, np.zeros(2), 6, 1.0, dirs_2d, False, "cpu", 0.01)
    plan_none = select_probes(post_ok, existing, acceptance_mrad=60.0, keep_radius_mrad=23.0, lam_nm=lam)
    assert plan_none.mode == "none" and len(plan_none.tilts_mrad) == 0


# ------------------------------------------------------------------ 6. Cold-start Tier-2 verification (FAR & FRR)
def test_verify_cold_start_accepts_on_zone_and_rejects_hard_negatives():
    rng = np.random.default_rng(505)
    lam = wavelength_nm(300.0)
    kin = Kinematics()
    ph_mgo = load_phase("MgO", model="lobato")
    ph_zno = load_phase("ZnO", model="lobato")
    ph_au = load_phase("Au", model="lobato")
    ph_pool = [ph_mgo, ph_au, ph_zno]

    # 12 true on-zone positives (< 1.5 mrad): expect >= 11/12 accepted
    n_pos_ok = 0
    for i in range(12):
        ph = ph_pool[i % len(ph_pool)]
        _, d_all = zone_list(ph.A, max_index=1)
        R_z = _rot_align(d_all[i % len(d_all)], np.array([0.0, 0.0, 1.0]), roll_rad=0.3 * i)
        off = rng.uniform(0.1, 1.3)
        az = rng.uniform(0.0, 2.0 * math.pi)
        R_true = expm_so3(np.array([off * math.cos(az), off * math.sin(az), 0.0]) * 1e-3) @ R_z
        T_t = float(rng.uniform(10.0, 28.0))
        rv = verify_ring_radius_mrad(float(np.min(ph.g)), T_t, lam)
        tilts = _rocking_tilts((0.55 * rv, rv), (6, 10))
        p, I, s, o = _synth_obs(ph, R_true, T_t, tilts, lam, rng)
        vr = verify_cold_start(p, I, s, o, tilts, [ph], lam_nm=lam, device="auto", kin=kin)
        if vr.trusted:
            n_pos_ok += 1
            assert vr.offset_mrad <= 2.0
            assert vr.sigma_loo_mrad <= 1.5
            assert vr.explained >= 0.70
            assert vr.pos_rms_mrad <= 0.50
    assert n_pos_ok >= 11, f"FRR too high: accepted {n_pos_ok}/12"

    # 12 hard negatives (15-120 mrad off-zone, wrong phase, neighbor contamination): expect 0/12 false accepts
    n_far = 0
    for i in range(12):
        kind = i % 3
        ph = ph_pool[i % len(ph_pool)]
        _, d_all = zone_list(ph.A, max_index=1)
        R_z = _rot_align(d_all[0], np.array([0.0, 0.0, 1.0]), roll_rad=0.5 * i)
        T_t = 18.0
        rv = verify_ring_radius_mrad(float(np.min(ph.g)), T_t, lam)
        tilts = _rocking_tilts((0.55 * rv, rv), (6, 10))
        if kind == 0:
            # 25-90 mrad off-zone
            off = float(rng.uniform(25.0, 90.0))
            R_t = expm_so3(np.array([off, 0.0, 0.0]) * 1e-3) @ R_z
            p, I, s, o = _synth_obs(ph, R_t, T_t, tilts, lam, rng)
            vr = verify_cold_start(p, I, s, o, tilts, [ph], lam_nm=lam, device="auto", kin=kin)
        elif kind == 1:
            # Wrong phase (MgO verified as ZnO, Au as ZnO, ZnO as MgO)
            ph_wrong = ph_zno if ph.name != "ZnO" else ph_mgo
            R_t = expm_so3(np.array([0.5e-3, 0.0, 0.0])) @ R_z
            p, I, s, o = _synth_obs(ph, R_t, T_t, tilts, lam, rng)
            vr = verify_cold_start(p, I, s, o, tilts, [ph_wrong], lam_nm=lam, device="auto", kin=kin)
        else:
            # 35 mrad off-zone + 5 bright neighbor spots
            R_t = expm_so3(np.array([35.0e-3, -15.0e-3, 0.0])) @ R_z
            p1, I1, s1, o1 = _synth_obs(ph, R_t, T_t, tilts, lam, rng)
            nb = ph_zno if ph.name != "ZnO" else ph_mgo
            p2, I2, s2, o2 = _synth_obs(nb, expm_so3(np.array([0.4, 0.7, 0.2])), 16.0, tilts, lam, rng)
            take = min(5, len(p2))
            p = np.vstack([p1, p2[:take]])
            I = np.hstack([I1, I2[:, :take]])
            s = np.hstack([s1, s2[:, :take]])
            o = np.hstack([o1, o2[:, :take]])
            vr = verify_cold_start(p, I, s, o, tilts, [ph], lam_nm=lam, device="auto", kin=kin)
        if vr.trusted:
            n_far += 1
    assert n_far == 0, f"FAR too high: {n_far}/12 false accepts"
