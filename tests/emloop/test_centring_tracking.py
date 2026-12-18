"""Unit tests for ADR 0014 centring, S4/S7 physical closure, masked-scene confirmation, target latch, and Option D."""
from __future__ import annotations

import numpy as np
import pytest

from emloop.solvers import beam_tilt as bts
from emloop.solvers import centring
from emloop.solvers import focus as focus_solver


def _rot(deg, mirror=True):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return -R @ (np.diag([-1.0, 1.0]) if mirror else np.eye(2))


def test_fixed_gain_immune_to_negative_and_stuck_moves():
    K = _rot(263.5, mirror=True)
    off = np.array([2.0, 0.0])
    m = centring.stage_move_for_offset(off, K, gain=0.84)
    # Adversarial move: realised = -1.45 (as on MgO_small_cubes s202)
    off_bad = off + (-1.45) * (K @ m)
    g, sg, real = centring.update_gain(off, off_bad, m, K, (0.84, 0.12), history=[], fixed_gain=True)
    assert abs(real - (-1.45)) < 1e-6
    assert g == pytest.approx(0.84)
    assert sg == pytest.approx(0.12)
    # Adversarial stuck axis: realised = 0.0
    g2, sg2, real2 = centring.update_gain(off, off.copy(), m, K, (0.84, 0.12), history=[real], fixed_gain=True)
    assert abs(real2) < 1e-9
    assert g2 == pytest.approx(0.84)


def test_converged_drops_sigma_and_reversal_deadband_prevents_chatter():
    # |off| = 6.0 nm <= 8.0 nm converges even with 2*sigma = 6.0 nm when include_sigma=False
    assert centring.converged(np.array([6.0, 0.0]), [3.0], 8.0, include_sigma=False)
    assert not centring.converged(np.array([6.0, 0.0]), [3.0], 8.0, include_sigma=True)

    # Reversal deadband suppresses tiny < 5 nm reversal on an axis without blocking larger or same-direction moves
    m1, d1 = centring.apply_reversal_deadband(np.array([20.0, -15.0]), np.array([0.0, 0.0]), min_move_nm=5.0)
    assert np.allclose(m1, [20.0, -15.0]) and np.allclose(d1, [1.0, -1.0])
    # Tiny reversal on x (-3 nm) suppressed; same-direction on y (-3 nm) allowed
    m2, d2 = centring.apply_reversal_deadband(np.array([-3.0, -3.0]), d1, min_move_nm=5.0)
    assert m2[0] == 0.0 and m2[1] == pytest.approx(-3.0)
    assert d2[0] == 1.0 and d2[1] == -1.0
    # Larger reversal (-8 nm >= 5 nm) is allowed and updates direction
    m3, d3 = centring.apply_reversal_deadband(np.array([-8.0, 2.0]), d2, min_move_nm=5.0)
    assert m3[0] == pytest.approx(-8.0) and m3[1] == 0.0
    assert d3[0] == -1.0 and d3[1] == -1.0


def test_fixed_gain_loop_simulation_with_backlash_and_noise():
    rng = np.random.default_rng(7)
    K = _rot(263.5, mirror=True)
    final_offs = []
    for _ in range(50):
        off = rng.uniform(-60.0, 60.0, size=2)
        last_dir = np.zeros(2)
        stage_dir = np.zeros(2)
        for _it in range(4):
            if centring.converged(off, [3.0], 8.0, include_sigma=False):
                break
            m = centring.stage_move_for_offset(off, K, gain=0.84)
            m, last_dir = centring.apply_reversal_deadband(m, last_dir, min_move_nm=5.0)
            if np.hypot(*m) < 1e-9:
                break
            real_m = np.zeros(2)
            for ax in range(2):
                if m[ax] == 0.0:
                    continue
                g_ax = float(np.clip(rng.normal(0.84, 0.12), 0.55, 1.05))
                if stage_dir[ax] != 0.0 and m[ax] * stage_dir[ax] < 0.0:
                    bl = float(rng.uniform(7.0, 17.0))
                    # Reversal loses backlash up to |m|
                    eff = max(0.0, abs(m[ax]) - bl) * np.sign(m[ax])
                else:
                    eff = m[ax]
                real_m[ax] = g_ax * eff
                stage_dir[ax] = np.sign(m[ax])
            off = off + K @ real_m
        final_offs.append(float(np.hypot(*off)))
    assert np.median(final_offs) < 8.0
    assert np.max(final_offs) < 20.0


def test_s4_map_closure_accepts_valid_and_rejects_corrupted():
    M = np.array([[-0.1083548, -0.9941123], [-0.9941123, 0.1083548]])
    D_true = -20.0
    t_mrad = 2.0
    ax = D_true * t_mrad * M[:, 0]
    ay = D_true * t_mrad * M[:, 1]
    # Valid pair with slight 0.8 nm perturbation (below 2.0 + 0.025*40 = 3.0 nm)
    ok, info = bts.map_closure_valid(ax, ay + np.array([0.6, -0.5]), 24.0, 25.0, t_mrad, -20.0, M)
    assert ok and info["err_nm"] < info["tol_nm"] and info["db_ok"]
    # Swapped axes -> rejected
    ok_sw, _ = bts.map_closure_valid(ay, ax, 24.0, 25.0, t_mrad, -20.0, M)
    assert not ok_sw
    # Wrong handedness M (det +1 vs -1) -> rejected
    ok_h, _ = bts.map_closure_valid(ax, ay, 24.0, 25.0, t_mrad, -20.0, np.eye(2))
    assert not ok_h
    # Wrong D_b magnitude (> 20% off nominal -20 um) -> rejected
    ok_db, _ = bts.map_closure_valid(ax * 0.7, ay * 0.7, 24.0, 25.0, t_mrad, -20.0, M)
    assert not ok_db
    # Low PSR (< 7) -> rejected
    ok_psr, _ = bts.map_closure_valid(ax, ay, 6.5, 25.0, t_mrad, -20.0, M)
    assert not ok_psr


def test_s4_defocus_repeat_agrees():
    ok, diff = bts.defocus_repeat_agrees([6.58, 3.19], 22.4, [6.93, 3.47], 22.0)
    assert ok and diff < 0.5
    ok_far, diff_far = bts.defocus_repeat_agrees([6.58, 3.19], 22.4, [8.0, 3.47], 22.0)
    assert not ok_far and diff_far > 1.0
    ok_psr, _ = bts.defocus_repeat_agrees([6.58, 3.19], 6.0, [6.60, 3.20], 22.0)
    assert not ok_psr


def test_s7_ols_residual_closure():
    M = np.array([[-0.1083548, -0.9941123], [-0.9941123, 0.1083548]])
    a = np.radians(7.6)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pat = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    tilts = [np.array(pat[i % 4], float) * t for t in (5.0, 10.0) for i in range(4)]
    times = [3.0 * i for i in range(8)]
    D, v = 190.0, np.array([0.25, -0.15])
    rng = np.random.default_rng(11)
    pos = [D * (R @ M @ t) * 1e-3 + v * tm + rng.normal(0, 0.04, 2) for t, tm in zip(tilts, times)]
    pos = [p - pos[1] for p in pos]
    res = focus_solver.defocus_drift_fit_closure(pos, tilts, times, [True] * 8, M, 7.6, D_t1_nm=188.0, D_t2_nm=191.0)
    assert res["ok"] and abs(res["D_nm"] - D) < 2.0 and res["rms_2d_nm"] <= 0.25 and res["max_res_2d_nm"] <= 0.45
    # Single corrupted frame (+2 nm) -> rejected by rms/max residual
    pos_bad = [p.copy() for p in pos]
    pos_bad[5][0] += 2.0
    res_bad = focus_solver.defocus_drift_fit_closure(pos_bad, tilts, times, [True] * 8, M, 7.6, D_t1_nm=188.0, D_t2_nm=191.0)
    assert not res_bad["ok"]
    # Pairwise D(5)/D(10) disagreement > 25% -> rejected
    res_pair = focus_solver.defocus_drift_fit_closure(pos, tilts, times, [True] * 8, M, 7.6, D_t1_nm=120.0, D_t2_nm=190.0)
    assert not res_pair["ok"]
    # Fewer than 6 frames -> rejected
    res_few = focus_solver.defocus_drift_fit_closure(pos, tilts, times, [True] * 5 + [False] * 3, M, 7.6)
    assert not res_few["ok"]


def _synth_scene(objs, seed=0, n=256, shift=(0.0, 0.0), bg_seed=99, amp_tex=18.0, contrast_scale=1.0):
    from scipy import ndimage as ndi
    t = ndi.gaussian_filter(np.random.default_rng(bg_seed).normal(0, 1.0, (2 * n, 2 * n)), 1.5)
    t = t / t.std()
    o = n // 2
    tex = amp_tex * t[o - int(shift[1]):o - int(shift[1]) + n, o - int(shift[0]):o - int(shift[0]) + n]
    yy, xx = np.mgrid[0:n, 0:n]
    img = 400.0 + np.random.default_rng(seed).normal(0, 8.0, (n, n)) + tex
    for (x, y, r, sign) in objs:
        rr = np.hypot(xx - ((n - 1) / 2 + x), yy - ((n - 1) / 2 + y))
        img += contrast_scale * sign * (
            -70.0 * np.exp(-0.5 * (rr / (0.7 * r)) ** 2)
            + 35.0 * np.exp(-0.5 * ((rr - 1.7 * r) / (0.5 * r)) ** 2)
        )
    return img


def test_masked_scene_confirmation_all_six_guards():
    from emloop.eyes.identity import CONFIRMED, LOST, assess_identity
    from emloop.eyes.particles import COLUMNS

    # Target contrast inverts after tilt (sign=-1 -> morph NCC fails), while scene background shifts by (10, -6)
    ref = _synth_scene([(0.0, 0.0, 6.0, +1.0)], seed=1, shift=(0, 0))
    cur = _synth_scene([(10.0, -6.0, 6.0, -1.0)], seed=2, shift=(10, -6))
    empty_cands = np.zeros((0, len(COLUMNS)))

    # Without masked_scene_confirm -> LOST
    r_off = assess_identity(ref, 1.0, (0.0, 0.0), 12.0, cur, 1.0, expected_shift_nm=(8.0, -5.0),
                            expected_sigma_nm=10.0, candidates=empty_cands, confirm_by_masked_scene=False)
    assert r_off.status == LOST

    # With masked_scene_confirm=True & all 6 guards met -> CONFIRMED with confirmed_by_scene=1.0
    r_on = assess_identity(ref, 1.0, (0.0, 0.0), 12.0, cur, 1.0, expected_shift_nm=(8.0, -5.0),
                           expected_sigma_nm=10.0, candidates=empty_cands, same_contrast=True,
                           confirm_by_masked_scene=True)
    assert r_on.status == CONFIRMED and r_on.quality.get("confirmed_by_scene") == 1.0
    assert np.hypot(*(r_on.offset_nm - np.array([10.0, -6.0]))) < 1.5
    assert r_on.quality.get("exp_dx_nm") == pytest.approx(8.0)

    # Guard 1: same_contrast=False -> rejected
    r_g1 = assess_identity(ref, 1.0, (0.0, 0.0), 12.0, cur, 1.0, expected_shift_nm=(8.0, -5.0),
                           expected_sigma_nm=10.0, candidates=empty_cands, same_contrast=False,
                           confirm_by_masked_scene=True)
    assert r_g1.status == LOST

    # Guard 4: expectation contradicts shift -> rejected
    r_g4 = assess_identity(ref, 1.0, (0.0, 0.0), 12.0, cur, 1.0, expected_shift_nm=(-50.0, 50.0),
                           expected_sigma_nm=5.0, candidates=empty_cands, same_contrast=True,
                           confirm_by_masked_scene=True)
    assert r_g4.status == LOST

    # Guard 5: target completely blanked at pinned spot -> rejected (empty noise patch)
    cur_blank = cur.copy()
    yy, xx = np.ogrid[:256, :256]
    disc = np.hypot(xx - (127.5 + 10.0), yy - (127.5 - 6.0)) <= 16.0
    cur_blank[disc] = 400.0 + np.random.default_rng(77).normal(0, 8.0, int(disc.sum()))
    r_g5 = assess_identity(ref, 1.0, (0.0, 0.0), 12.0, cur_blank, 1.0, expected_shift_nm=(8.0, -5.0),
                           expected_sigma_nm=10.0, candidates=empty_cands, same_contrast=True,
                           confirm_by_masked_scene=True)
    assert r_g5.status == LOST

    # Guard 6: confident rival 16 nm away (different size so morph rejects it, inside 6 * sig_reg = 18 nm) -> rejected
    rival = np.zeros((1, len(COLUMNS)))
    rival[0, COLUMNS.index("x_nm")] = 10.0 + 16.0
    rival[0, COLUMNS.index("y_nm")] = -6.0
    rival[0, COLUMNS.index("size_nm")] = 50.0
    rival[0, COLUMNS.index("confidence")] = 0.9
    r_g6 = assess_identity(ref, 1.0, (0.0, 0.0), 12.0, cur, 1.0, expected_shift_nm=(8.0, -5.0),
                           expected_sigma_nm=10.0, candidates=rival, same_contrast=True,
                           confirm_by_masked_scene=True)
    assert r_g6.status == LOST and r_g6.quality.get("scene_nn_nm", 99.0) < 18.0

    # Decoupled measure_shift: compare_morphology=False still computes scene registration when same_contrast=True,
    # and scales pred_sigma with 0.03 * size_nm so long rods' midpoint jitter (~15-20 nm on 1000 nm) stays in gate
    r_dec = assess_identity(ref, 1.0, (0.0, 0.0), 1000.0, cur, 1.0, expected_shift_nm=(8.0, -5.0),
                            expected_sigma_nm=50.0, compare_morphology=False, candidates=empty_cands,
                            same_contrast=True, confirm_by_masked_scene=False)
    assert r_dec.quality.get("registration_ok") == 1.0
    assert abs(r_dec.quality["reg_dx_nm"] - 10.0) < 1.5
    assert r_dec.quality["pred_sigma_nm"] >= 30.0 and r_dec.quality["gate_nm"] >= 90.0

    # Elongated dark-core + bright-flank duplicate detections (~33 nm apart on a 1100 nm needle) deduplicate cleanly
    dup_rods = np.zeros((2, len(COLUMNS)))
    dup_rods[0, COLUMNS.index("x_nm")] = 17.0
    dup_rods[0, COLUMNS.index("y_nm")] = 28.0
    dup_rods[0, COLUMNS.index("size_nm")] = 1136.0
    dup_rods[0, COLUMNS.index("confidence")] = 0.99
    dup_rods[1, COLUMNS.index("x_nm")] = 49.0
    dup_rods[1, COLUMNS.index("y_nm")] = 20.0
    dup_rods[1, COLUMNS.index("size_nm")] = 1108.0
    dup_rods[1, COLUMNS.index("confidence")] = 0.98
    r_rod = assess_identity(ref, 1.0, (0.0, 0.0), 1100.0, cur, 1.0, expected_shift_nm=(10.0, 20.0),
                            expected_sigma_nm=50.0, compare_morphology=False, candidates=dup_rods,
                            same_contrast=True, cross_size_nm=20.0, confirm_by_masked_scene=False)
    assert r_rod.status == CONFIRMED and r_rod.quality["n_rivals"] == 0.0
    # Gate 2 (d): parallel dark/bright flanks merge to their exact midpoint (33.0, 24.0)
    assert np.allclose(r_rod.offset_nm, [33.0, 24.0], atol=1e-6)


def test_target_id_latch_and_no_chaining_in_centre_track():
    from types import SimpleNamespace
    from emloop.core.belief import Belief
    from emloop.core.types import Frame, Sampling
    from emloop.stages import centre as centre_stage

    class _DummyTracer:
        def __init__(self):
            self.notes = []
        def feature(self, *a, **k):
            pass
        def note(self, text, **k):
            self.notes.append((text, k))

    class _DummyInst:
        def read(self, key):
            return 0.0

    # Build ref & cur: target inverts contrast after tilt, scene shifts by (10, -6)
    ref_px = _synth_scene([(0.0, 0.0, 6.0, +1.0)], seed=1, shift=(0, 0))
    cur_px = _synth_scene([(10.0, -6.0, 6.0, -1.0)], seed=2, shift=(10, -6))
    other_px = _synth_scene([(60.0, 40.0, 6.0, +1.0)], seed=3, shift=(0, 0), bg_seed=555)
    sm = Sampling("image", 1.0)
    f_ref = Frame("f_ref", ref_px, sm, "ceta", (0.0, 1.0), {})
    f_cur = Frame("f_cur", cur_px, sm, "ceta", (1.0, 2.0), {})
    f_other = Frame("f_other", other_px, sm, "ceta", (2.0, 3.0), {})

    belief = Belief()
    belief.notes["target_id"] = 0
    ctx = SimpleNamespace(belief=belief, instrument=_DummyInst(), tracer=_DummyTracer(), eyes={}, priors=None)
    centre_stage.remember(ctx, f_ref, (0.0, 0.0), 12.0, 150000.0, -4000.0)
    ref_before = dict(belief.notes[centre_stage.REF_KEY])

    # 1. Masked-scene confirmation rescues f_cur AND MUST NOT overwrite target_refs (no chaining!)
    off, sig, valid, q = centre_stage.track(ctx, f_cur, (8.0, -5.0), 10.0, 120.0, 150000.0, -4000.0,
                                            reselect=True, confirm_by_masked_scene=True, enforce_target_latch=True)
    assert valid and q.get("confirmed_by_scene") == 1.0
    assert np.hypot(*(off - np.array([10.0, -6.0]))) < 2.0
    assert list(belief.notes[centre_stage.REF_KEY].values())[0]["view"].id == "f_ref"
    assert belief.notes[centre_stage.REF_KEY] == ref_before

    # 2. Once latched, reselect=True MUST be forbidden on an unrelated field (refuses crystal swap!)
    belief.notes["target_latched"] = True
    off2, sig2, valid2, q2 = centre_stage.track(ctx, f_other, (0.0, 0.0), 10.0, 120.0, 150000.0, -4000.0,
                                                reselect=True, confirm_by_masked_scene=True, enforce_target_latch=True)
    assert not valid2 and q2["identity"] != "reselected"
    assert any("post-latch reselect forbidden" in t for t, _ in ctx.tracer.notes)

    # 3. pick_reference prefers same target_id and post-latch ref
    refs = {
        (0, 59000, -20000): dict(view="old", xy=[0, 0], size_nm=20.0, mag=59000.0, dfo_nm=-20000.0, target_id=0, alpha_deg=0.0, beta_deg=0.0, t_s=1.0, latched=False),
        (1, 150000, -4000): dict(view="new", xy=[0, 0], size_nm=20.0, mag=150000.0, dfo_nm=-4000.0, target_id=1, alpha_deg=5.0, beta_deg=2.0, t_s=2.0, latched=True),
    }
    picked, comp = centre_stage.pick_reference(refs, 59000.0, -20000.0, target_id=1, alpha_deg=5.0, beta_deg=2.0)
    assert picked["view"] == "new" and not comp
    picked0, comp0 = centre_stage.pick_reference(refs, 59000.0, -20000.0, target_id=0)
    assert picked0["view"] == "old" and comp0


def test_option_d_anchor_decision_limits_and_rod_guard():
    # 1. Holds when |off| <= 10 nm
    d_hold = centring.option_d_decision([2.0, -1.0], [4.0, 3.0], True, [1.8, 1.9], 2.0, 4.15, 0.15)
    assert d_hold["action"] == "hold" and d_hold["sigma_anchor_nm"] < 5.0
    assert np.allclose(d_hold["predicted_offset_nm"], [6.0, 2.0])

    # 2. Moves when |off| > 10 nm and sigma_anchor <= 5 nm
    d_move = centring.option_d_decision([3.0, 2.0], [10.0, -6.0], True, [1.8, 1.9], 2.0, 4.15, 0.15)
    assert d_move["action"] == "move" and not d_move["rod_guarded"]
    assert np.allclose(d_move["cmd_offset_nm"], [13.0, -4.0])

    # 3. Holds when S4 failed (sigma_tau=3.0 mrad -> sigma_anchor = hypot(2, 4.15*3) > 5 nm)
    d_sig = centring.option_d_decision([3.0, 2.0], [12.0, -6.0], True, [1.8, 1.9], 2.0, 4.15, 3.0)
    assert d_sig["action"] == "hold" and d_sig["sigma_anchor_nm"] > 5.0

    # 4. Holds when anchor registration invalid
    d_inv = centring.option_d_decision([15.0, 0.0], [0.0, 0.0], False, [1.8, 1.9], 2.0, 4.15, 0.15)
    assert d_inv["action"] == "hold"

    # 5. Anisotropic 1D rod peak (wx/wy > 2.5): zeroes along-axis component (angle=0 -> x zeroed)
    d_rod = centring.option_d_decision([0.0, 0.0], [20.0, 4.0], True, [6.0, 1.5], 2.0, 4.15, 0.15,
                                       is_elongated=True, rod_angle_rad=0.0)
    assert d_rod["rod_guarded"]
    assert abs(d_rod["cmd_offset_nm"][0]) < 1e-6 and abs(d_rod["cmd_offset_nm"][1] - 4.0) < 1e-6
    assert d_rod["action"] == "hold"  # across-axis component is 4 nm <= 10 nm


def test_post_latch_cumulative_refine_pull_cap(monkeypatch):
    from types import SimpleNamespace
    from emloop.core.belief import Belief
    from emloop.core.types import Feature, Frame, Sampling
    from emloop.stages import centre as centre_stage
    from emloop.stages import imaging as im_stage

    class _DummyTracer:
        def __init__(self):
            self.notes = []
        def feature(self, *a, **k):
            pass
        def note(self, text, **k):
            self.notes.append((text, k))

    class _DummyInst:
        def read(self, key):
            return 0.0

    px_img = _synth_scene([(0.0, 0.0, 6.0, +1.0)], seed=1, shift=(0, 0))
    sm = Sampling("image", 1.0)
    f0 = Frame("f0", px_img, sm, "ceta", (0.0, 1.0), {})
    f1 = Frame("f1", px_img, sm, "ceta", (1.0, 2.0), {})
    belief = Belief()
    belief.notes["target_id"] = 0
    belief.notes["target_latched"] = True
    belief.notes["latched_size_nm"] = 48.0
    belief.notes["post_latch_refine_delta_nm"] = [0.0, 0.0]
    ctx = SimpleNamespace(belief=belief, instrument=_DummyInst(), tracer=_DummyTracer(), eyes={}, priors=None)
    centre_stage.remember(ctx, f0, (0.0, 0.0), 48.0, 150000.0, -4000.0)

    # Mock identity returning CONFIRMED at (0, 0) with bloated size 89 nm, and refine pulling by (-6, 0) each call
    monkeypatch.setattr(im_stage, "identity", lambda *a, **k: Feature(
        "particle_offset", np.array([0.0, 0.0]), "nm", np.eye(2), "detector", True, "id", ("f0", "f1"),
        {"status_code": 2.0, "size_nm": 89.0, "ncc": 0.6},
    ))
    monkeypatch.setattr(centre_stage, "refine", lambda frame, xy, sz: (np.asarray(xy) + np.array([-6.0, 0.0]), 1.0, {}))

    # 1st call: -6 nm <= 10 nm -> accepted; cumulative becomes [-6, 0]; latched size 48 nm preserved (not 89!)
    off1, _, ok1, q1 = centre_stage.track(ctx, f1, (0.0, 0.0), 10.0, 120.0, 150000.0, -4000.0, cap_refine_pull=True)
    assert ok1 and off1[0] == pytest.approx(-6.0) and q1.get("refine_pull_capped") is None
    assert list(belief.notes[centre_stage.REF_KEY].values())[-1]["size_nm"] == pytest.approx(48.0)

    # 2nd call: another -6 nm -> cumulative -12 nm > 10 nm -> CAPPED! Returns identity f.value (0, 0)
    off2, _, ok2, q2 = centre_stage.track(ctx, f1, (0.0, 0.0), 10.0, 120.0, 150000.0, -4000.0, cap_refine_pull=True)
    assert ok2 and off2[0] == pytest.approx(0.0) and q2.get("refine_pull_capped") == 1.0

    # Faceted oc.refine() outline centre must NOT be capped even if 17 nm from blob centroid
    monkeypatch.setattr(centre_stage.objects.ObjectClass, "refine",
                        lambda self, ctx, frame, xy, sz, cands: (np.array([-17.0, 0.0]), 0.5, {"faceted": True}))
    off3, _, ok3, q3 = centre_stage.track(ctx, f1, (0.0, 0.0), 10.0, 120.0, 150000.0, -4000.0, cap_refine_pull=True)
    assert ok3 and off3[0] == pytest.approx(-17.0) and q3.get("refine_pull_capped") is None


def test_priors_off_support_tier_arbitration():
    from types import SimpleNamespace
    from emloop.core.types import Frame, Sampling
    from emloop.stages import objects as obj_stage

    class _DummyTracer:
        def note(self, *a, **k):
            pass

    class _FakeCls:
        def __init__(self, name, ranked):
            self.name = name
            self._ranked = ranked
        def candidates(self, ctx, frame):
            return self._ranked, bool(self._ranked)
        def rank(self, cands, field, p):
            return self._ranked

    ctx = SimpleNamespace(tracer=_DummyTracer())
    f = Frame("f", np.zeros((64, 64)), Sampling("image", 1.0), "ceta", (0.0, 1.0), {})
    c_sup = _FakeCls("compact", [{"confidence": 0.70, "tier": "support"}])
    c_free = _FakeCls("elongated", [{"confidence": 0.55, "tier": "central"}])
    oc, _, ranked, _ = obj_stage.detect(ctx, f, [c_sup, c_free], {"priors_off_support_guard": True})
    assert oc.name == "elongated" and ranked[0]["tier"] == "central"






