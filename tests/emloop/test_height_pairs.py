"""Eucentric height from paired stage-tilt images (opt-in stage height_pairs): solver and stage, offline.

The stage runs against a simulated column: a textured specimen whose image moves with the stage tilt by the height
walk (holder height error and relief of the features), with tilt backlash in the readback and shot noise. Recorded
frames of the reference solution check the registration + solver chain, and are skipped when absent."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from emloop.core.belief import Belief
from emloop.core.config import load_config
from emloop.core.interfaces import Budget, StageContext
from emloop.core.types import Frame, FrameView, Sampling
from emloop.eyes.image_shift import ImageShiftEye
from emloop.solvers import height as hs
from emloop.stages import height_pairs
from emloop.stages import imaging as im
from emloop.supervisor import CONFIGS, load_pipeline

CFG = load_config(CONFIGS / "instruments" / "edmore_talos_300kv.yaml")
K = im.K_stage_to_image(CFG)
REF = Path(os.environ.get("EMLOOP_REFDATA", "/home/user/refdata/ext-autozone_r0"))
D5 = np.radians(5.0)


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def walk(alpha, beta, z_um, relief_um=0.0, Kt=K):
    """Image position (nm, detector) of content for a holder height error and a relief at tilt (alpha, beta).
    Written out independently of the solver: holder displacement (sin b, sin a, 0) seen through Ry(b) Rx(a);
    a feature at height h above the plane seen with the opposite sign."""
    ca, sa, cb, sb = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta)
    holder = np.array([sb * cb + sa * sa * sb, ca * sa])
    relief = np.array([-sb * ca, sa])
    return 1e3 * Kt @ (z_um * holder + relief_um * relief)


def pair_shift(t0, t1, z_um, relief_um=0.0, Kt=K):
    return walk(*t1, z_um, relief_um, Kt) - walk(*t0, z_um, relief_um, Kt)


def sine_shift(t0, t1, z_um, Kt=K):
    """Plain independent-axis walk zE * (d sin beta, d sin alpha): the model of the single-pair formula. It differs
    from walk() in second order of the tilt (0.3 % at 2 deg), which the fine pairs remove."""
    return 1e3 * z_um * Kt @ np.array([np.sin(t1[1]) - np.sin(t0[1]), np.sin(t1[0]) - np.sin(t0[0])])


# ---------------------------------------------------------------------------------------------------------- solver
def test_walk_direction_of_the_configuration():
    """Second column of K: the direction a positive height error moves the image under alpha (x right, y down)."""
    assert np.allclose(K[:, 1], (-0.994, 0.113), atol=0.005)
    assert np.allclose(K[:, 0], (-K[1, 1], K[0, 1]), atol=1e-9)    # beta direction = alpha direction turned by 90 deg


@pytest.mark.parametrize("z_um", [37.4, -15.2, 0.12, -0.004])
def test_alpha_pair_recovers_height_with_noise(z_um):
    t0, t1 = (-0.041, -0.035), (-0.041 + np.radians(0.48), -0.035)
    rng = np.random.default_rng(1)
    got = []
    for _ in range(50):
        s = sine_shift(t0, t1, z_um) + rng.normal(0, 0.15, 2)      # 0.06 px at 2.5 nm/px
        ph = hs.zE_from_pair(s, t0, t1, K, np.eye(2) * 0.15 ** 2, bound_um=50.0)
        assert ph.valid and ph.kind == "alpha", ph.reason
        got.append((ph.zE_um - z_um) / ph.sigma_um)
    got = np.array(got)
    assert abs(got.mean()) < 0.6 and got.std() < 1.6             # unbiased, sigma honest
    assert ph.sigma_um == pytest.approx(0.15 / (1e3 * abs(ph.dsin[0])), rel=0.05)


def test_diagonal_pair_and_formula():
    """zE = projected shift / (sin(tilt_2) - sin(tilt_1)), per axis; the diagonal result is the mean."""
    t0, t1 = (-D5, -D5), (D5, D5)
    z = 0.0165
    ph = hs.zE_from_pair(pair_shift(t0, t1, z), t0, t1, K)
    assert ph.valid and ph.kind == "diagonal"
    assert ph.zE_um == pytest.approx(z, rel=0.01)
    assert ph.dsin == pytest.approx((2 * np.sin(D5), 2 * np.sin(D5)))
    # a relief moves the two axis estimates in opposite directions; the mean still reads the holder error
    ph = hs.zE_from_pair(pair_shift(t0, t1, z, relief_um=0.010), t0, t1, K)
    assert ph.valid and ph.zE_alpha_um - ph.zE_beta_um == pytest.approx(0.020, rel=0.03)
    assert ph.zE_um == pytest.approx(z, abs=0.0005)


def test_pair_gates_reject_bad_registrations():
    t0, t1 = (0.0, 0.0), (np.radians(0.48), 0.0)
    good = pair_shift(t0, t1, 30.0)
    across = good + 40.0 * K[:, 0]                                 # 40 nm across the walk direction
    ph = hs.zE_from_pair(across, t0, t1, K, transverse_abs_nm=6.0)
    assert not ph.valid and "transverse" in ph.reason
    ph = hs.zE_from_pair(pair_shift(t0, t1, 80.0), t0, t1, K, bound_um=50.0)
    assert not ph.valid and "bound" in ph.reason
    ph = hs.zE_from_pair(good, t0, (1e-4, 0.0), K)
    assert not ph.valid and "too small" in ph.reason
    d0, d1 = (-D5, -D5), (D5, D5)                                  # diagonal: the two axes must agree
    s = pair_shift(d0, d1, 1.0) + 1e3 * K[:, 1] * 0.5 * 2 * np.sin(D5)
    ph = hs.zE_from_pair(s, d0, d1, K)
    assert not ph.valid and "disagree" in ph.reason


def test_wrong_sign_detection():
    assert hs.assess_move(30.0, 0.1, 0.05)[0] == "ok"
    v, gain = hs.assess_move(30.0, 60.2, 0.05)                    # the move doubled the error
    assert v == "wrong_sign" and gain == pytest.approx(-1.0, abs=0.02)
    assert hs.assess_move(-0.12, -0.235, 0.002)[0] == "wrong_sign"
    assert hs.assess_move(0.12, -0.4, 0.002)[0] == "inconsistent"
    assert hs.assess_move(0.003, 0.004, 0.0005, tol_um=0.005)[0] == "ok"       # both inside the tolerance
    assert hs.assess_move(0.003, 0.0065, 0.0005, tol_um=0.005)[0] == "inconsistent"   # noise level: no sign verdict
    # with the flipped sign the same shifts read the true height
    t0, t1 = (-D5, -D5), (D5, D5)
    s = pair_shift(t0, t1, 0.2, Kt=-K)
    assert hs.zE_from_pair(s, t0, t1, K).zE_um == pytest.approx(-0.2, rel=0.01)
    assert hs.zE_from_pair(s, t0, t1, K, sign=-1.0).zE_um == pytest.approx(0.2, rel=0.01)


def test_align_walk_measures_direction_on_the_spot():
    t0, t1 = (0.0, 0.0), (np.radians(0.48), 0.0)
    Kn, d, how = hs.align_walk(K, pair_shift(t0, t1, -30.0, Kt=rot(3.0) @ K), t0, t1)
    assert how == "config" and d == pytest.approx(3.0, abs=0.01) and Kn is K
    Kn, d, how = hs.align_walk(K, pair_shift(t0, t1, -30.0, Kt=rot(18.0) @ K), t0, t1)
    assert how == "measured" and d == pytest.approx(18.0, abs=0.01) and np.allclose(Kn, rot(18.0) @ K)
    assert hs.align_walk(K, pair_shift(t0, t1, 30.0, Kt=rot(70.0) @ K), t0, t1)[2] == "rejected"


def test_joint_height_separates_holder_error_and_relief():
    rng = np.random.default_rng(2)
    z, r, c1 = 0.0412, -0.0153, 0.0300                             # um: error at the fine pair, relief, correction
    f0, f1, v0, v1 = (-D5, -D5), (D5, D5), (D5, -D5), (-D5, D5)
    cov = np.eye(2) * 0.1 ** 2
    pairs = [dict(shift_nm=pair_shift(f0, f1, z, r) + rng.normal(0, 0.1, 2), cov_nm2=cov, before=f0, after=f1,
                  z_after_um=c1),
             dict(shift_nm=pair_shift(v0, v1, z - c1, r) + rng.normal(0, 0.1, 2), cov_nm2=cov, before=v0, after=v1,
                  z_after_um=0.0, weight=2.0)]
    j = hs.joint_height(pairs, K)
    assert j.valid and j.cond < 2.0
    assert j.z_um == pytest.approx(z - c1, abs=0.0015) and j.relief_um == pytest.approx(r, abs=0.0015)
    assert 0.0002 < j.sigma_um < 0.002
    far = hs.joint_height([dict(pairs[0], shift_nm=pair_shift(f0, f1, 0.5, r), z_after_um=0.0)], K)
    assert not far.valid and "remainder" in far.reason
    one_axis = [dict(shift_nm=pair_shift((0, 0), (D5, 0), z, r), cov_nm2=cov, before=(0, 0), after=(D5, 0))]
    assert not hs.joint_height(one_axis, K).valid                 # an alpha pair alone cannot separate the two


def test_bounded_z():
    assert hs.bounded_z(0.0, -37.4, max_step_um=50, max_abs_um=60)[0] == pytest.approx(37.4e-6)
    assert hs.bounded_z(0.0, 55.0, max_step_um=50, max_abs_um=60)[0] is None
    assert hs.bounded_z(40e-6, -30.0, max_step_um=50, max_abs_um=60)[0] is None
    assert hs.bounded_z(0.0, float("nan"), max_step_um=50, max_abs_um=60)[0] is None
    assert hs.bounded_z(0.0, -1.0, max_step_um=50, max_abs_um=60, z_range_m=(-1e-7, 1e-7))[0] is None


@pytest.mark.skipif(not REF.is_dir(), reason="recorded reference frames not present")
def test_recorded_pairs_give_the_recorded_heights():
    """Recorded tilt pairs of the reference solution (frames + tilt readback): our registration, our configured
    walk direction and our solver must give its heights: coarse within 0.5 %, the others within 4 nm (check pairs,
    with their small tilt step, within 15 nm). Same sign convention (z -= zE)."""
    eye, n = ImageShiftEye(up=50), 0
    for d in sorted(REF.glob("*_s201")):
        if not (d / "height.json").is_file():
            continue
        for s in json.loads((d / "height.json").read_text()):
            fa, fb = d / (s["before"]["name"] + ".npy"), d / (s["after"]["name"] + ".npy")
            if not (fa.is_file() and fb.is_file()):
                continue
            px = s["before"]["px_nm"]
            f = eye.observe([FrameView("a", np.load(fa), Sampling("image", px)),
                             FrameView("b", np.load(fb), Sampling("image", px))],
                            hints={"field_radius_frac": 0.47, "max_shift_nm": 0.34 * 512 * px})[0]
            t0 = (s["before"]["alpha_rad"], s["before"]["beta_rad"])
            t1 = (s["after"]["alpha_rad"], s["after"]["beta_rad"])
            ph = hs.zE_from_pair(f.value, t0, t1, K, f.cov, transverse_abs_nm=2.5 * px, bound_um=50.0)
            assert f.valid and ph.valid, (d.name, s["step"], ph.reason)
            tol = {"coarse": 0.005 * abs(s["height_nm"]), "check": 15.0}.get(s["step"], 4.0)
            assert abs(ph.zE_um * 1e3 - s["height_nm"]) < tol, (d.name, s["step"], ph.zE_um * 1e3, s["height_nm"])
            n += 1
    assert n >= 3


# ---------------------------------------------------------------------------------------------------------- stage
class Tracer:
    def __init__(self):
        self.est, self.notes = {}, []

    def estimate(self, name, value, sigma=None, **k):
        self.est.setdefault(name, []).append((value, sigma, k))

    def note(self, msg, **k):
        self.notes.append(msg)

    def __getattr__(self, name):
        return lambda *a, **k: None


def texture(n=1024, seed=5):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, n))
    t = ndimage.gaussian_filter(w, 1.3, mode="wrap") * 2.6 + ndimage.gaussian_filter(w, 4.0, mode="wrap") * 8
    return t / t.std()


class FakeTiltColumn:
    """Textured specimen at eucentric z ``z_eu_um``; features ``relief_um`` above the plane. The image content moves
    by the height walk (walk()), realised with the true map ``Kt``. Tilt moves have backlash that the readback
    includes; stage z is exact."""
    FIELD_CONST = 5.9e7

    def __init__(self, z_eu_um=37.4, relief_um=0.008, Kt=K, tilt0=(-0.0410, -0.0347), counts=8000.0, contrast=0.12,
                 featureless=False, seed=0):
        self.config = CFG
        self.z_eu, self.relief, self.Kt = z_eu_um, relief_um, np.array(Kt, float)
        self.counts, self.contrast, self.featureless = counts, contrast, featureless
        self.rng = np.random.default_rng(seed)
        self.tex = texture()
        self.F = np.fft.fft2(self.tex)
        self.s = {"projector_mode": "imaging", "magnification": 21500.0, "defocus": 0.0, "stage_z": 0.0,
                  "stage_alpha": tilt0[0], "stage_beta": tilt0[1], "stage_x": 0.0, "stage_y": 0.0,
                  "spot": 3, "intensity": 0.75, "c2_aperture": 150}
        self.start = dict(self.s)
        self.frames, self.moves = [], []

    def zE_um(self):
        return self.s["stage_z"] * 1e6 - self.z_eu               # the correction is z -= zE

    def read(self, c):
        return self.s[c]

    def apply(self, a):
        v = a.target
        if a.control in ("stage_alpha", "stage_beta"):
            v = float(v) + np.radians(self.rng.uniform(-0.03, 0.03))      # backlash, included in the readback
        self.s[a.control] = v
        self.moves.append((a.control, v))
        return {a.control: v}

    def acquire(self, req):
        assert req.detector == "ceta" and self.s["projector_mode"] == "imaging"
        n = req.size_px
        px = self.FIELD_CONST / self.s["magnification"] / n
        pos = walk(self.s["stage_alpha"], self.s["stage_beta"], self.zE_um(), self.relief, self.Kt)
        pos = pos + np.array([self.s["stage_x"], self.s["stage_y"]]) * 1e9      # a stage move brings a new field
        N = self.tex.shape[0]
        ky = np.fft.fftfreq(N)[:, None]
        kx = np.fft.fftfreq(N)[None, :]
        t = np.fft.ifft2(self.F * np.exp(-2j * np.pi * (kx * pos[0] / px + ky * pos[1] / px))).real
        o = (N - n) // 2
        img = self.counts * (1.0 + (0.0 if self.featureless else self.contrast) * t[o:o + n, o:o + n])
        img = self.rng.poisson(np.clip(img, 1, None)).astype(float)
        self.frames.append((self.s["stage_alpha"], self.s["stage_beta"], self.s["stage_z"]))
        return Frame(Frame.make_id(img, float(len(self.frames))), img, Sampling("image", px), (0.0, 0.0),
                     req.detector, req.purpose, {})


def run_stage(col, tmp_path, belief=None, **params):
    tr = Tracer()
    ctx = StageContext(col, belief or Belief(), {}, {}, tr, None, Budget(), str(tmp_path), params=params)
    return height_pairs.HeightPairsStage().run(ctx), ctx.belief, tr


def after_s1(z_sigma_um=0.15):
    b = Belief()
    b.set("z_error_um", [0.0], [z_sigma_um ** 2], cause="S1")
    b.set("defocus_offset_nm", [0.0], [(z_sigma_um * 1e3) ** 2], cause="S1")
    return b


def assert_restored(col, tol_deg=0.1):
    assert abs(col.s["stage_alpha"] - col.start["stage_alpha"]) < np.radians(tol_deg)
    assert abs(col.s["stage_beta"] - col.start["stage_beta"]) < np.radians(tol_deg)
    assert col.s["defocus"] == col.start["defocus"] and col.s["magnification"] == col.start["magnification"]


def test_stage_after_s1_reaches_nm_with_four_frames(tmp_path):
    col = FakeTiltColumn(z_eu_um=37.4)
    col.s["stage_z"] = 37.4e-6 + 0.12e-6                           # S1 left 120 nm
    col.start = dict(col.s)
    res, b, tr = run_stage(col, tmp_path, belief=after_s1())
    assert res.status == "ok", res.note
    assert res.cost.frames["ceta"] == 4 and b.notes["height_pairs"]["pairs"] == ["fine", "verify"]
    assert abs(col.zE_um()) * 1e3 < 3.0                            # true residual height, nm
    assert res.criteria["verify_pair_nm"][0] < 5.0 and res.criteria["tilt_returned_deg"][2]
    assert_restored(col)
    # belief as S1 writes it: residual 0 with covariance; the defocus offset follows the z change (-120 nm)
    assert b.get("z_error_um")[0] == 0.0 and 0.002 <= b.sigma("z_error_um")[0] <= 0.01
    assert b.get("defocus_offset_nm")[0] == pytest.approx(-120.0, abs=4.0)
    assert b.sigma("defocus_offset_nm")[0] == pytest.approx(150.0)
    assert b.notes["height_pairs"]["relief_nm"] == pytest.approx(8.0, abs=3.0)
    # fine pair at (-5,-5)->(+5,+5), verify crossed, every tilt from the readback
    tilts = np.degrees(np.array([f[:2] for f in col.frames]))
    assert np.allclose(tilts, [[-5, -5], [5, 5], [5, -5], [-5, 5]], atol=0.05)


def test_stage_alone_from_the_full_height_error(tmp_path):
    col = FakeTiltColumn(z_eu_um=-37.4, relief_um=-0.012)
    res, b, tr = run_stage(col, tmp_path, coarse="always")
    assert res.status == "ok", res.note
    assert b.notes["height_pairs"]["pairs"] == ["coarse", "check", "fine", "verify"] and res.cost.frames["ceta"] == 8
    assert abs(col.zE_um()) * 1e3 < 3.0
    corr = b.notes["height_pairs"]["corrections_um"]
    assert corr[0] == pytest.approx(37.4, rel=0.02) and abs(corr[1]) < 2.5 and abs(sum(corr) - 37.4) < 0.003
    assert b.sigma("defocus_offset_nm")[0] == pytest.approx(150.0, rel=0.01)       # no earlier defocus measurement
    assert_restored(col)
    assert np.degrees(col.frames[1][0] - col.frames[0][0]) == pytest.approx(0.48, abs=0.07)   # coarse step


def test_stage_detects_wrong_walk_sign_after_s1(tmp_path):
    """True walk opposite to the configuration: the fine move doubles the error, the verify pair shows it, the sign
    is flipped for the run and fine + verify are repeated."""
    col = FakeTiltColumn(z_eu_um=20.0, Kt=-K)
    col.s["stage_z"] = 20.0e-6 - 0.09e-6
    col.start = dict(col.s)
    res, b, tr = run_stage(col, tmp_path, belief=after_s1())
    assert res.status == "ok", res.note
    assert b.notes["height_pairs"]["sign"] == -1.0 and b.notes["height_pairs"]["walk_direction"] == "measured_on_spot"
    assert any("sign of the walk flipped" in m for m in tr.notes)
    assert [k["verdict"] for _, _, k in tr.est["height_move_gain"]] == ["wrong_sign", "ok"]
    assert res.cost.frames["ceta"] == 8 and abs(col.zE_um()) * 1e3 < 3.0
    assert_restored(col)


def test_stage_detects_wrong_walk_sign_on_the_coarse_move(tmp_path):
    col = FakeTiltColumn(z_eu_um=30.0, Kt=-K)
    res, b, tr = run_stage(col, tmp_path, coarse="always")
    assert res.status == "ok", res.note
    assert b.notes["height_pairs"]["sign"] == -1.0
    gains = tr.est["height_move_gain"]
    assert gains[0][2]["verdict"] == "wrong_sign" and gains[0][0] == pytest.approx(-1.0, abs=0.1)
    assert abs(col.zE_um()) * 1e3 < 3.0 and abs(col.s["stage_z"]) < 60e-6
    assert_restored(col)


def test_stage_measures_rotated_walk_direction_on_the_spot(tmp_path):
    col = FakeTiltColumn(z_eu_um=25.0, Kt=rot(17.0) @ K)
    res, b, tr = run_stage(col, tmp_path, coarse="always")
    assert res.status == "ok", res.note
    assert np.allclose(b.notes["height_pairs"]["K"], rot(17.0) @ K, atol=0.02)
    assert any("walk direction" in m for m in tr.notes) and abs(col.zE_um()) * 1e3 < 3.0


def test_stage_rejects_featureless_field_and_leaves_everything_as_found(tmp_path):
    col = FakeTiltColumn(featureless=True)
    col.s["stage_z"] = 37.4e-6 + 0.1e-6
    col.start = dict(col.s)
    b0 = after_s1()
    res, b, tr = run_stage(col, tmp_path, belief=b0)
    assert res.status == "failed" and "registration invalid" in res.note
    assert col.s["stage_z"] == col.start["stage_z"]
    assert_restored(col)
    assert b.sigma("z_error_um")[0] == pytest.approx(0.15) and "height_pairs" not in b.notes
    assert res.cost.frames["ceta"] == 4                            # one retry on a moved field, then stop
    assert col.s["stage_x"] != col.start["stage_x"]


def test_stage_failure_after_a_z_move_restores_z(tmp_path):
    """Registration lost after the coarse move (texture gone): the coarse correction is undone."""
    col = FakeTiltColumn(z_eu_um=30.0)
    orig = col.acquire

    def acquire(req):
        col.featureless = len(col.frames) >= 2
        return orig(req)
    col.acquire = acquire
    res, b, tr = run_stage(col, tmp_path, coarse="always")
    assert res.status == "failed"
    assert col.s["stage_z"] == 0.0 and ("stage_z", 0.0) in col.moves
    assert_restored(col)
    assert not b.has("z_error_um")


def test_stage_bounds_the_z_move(tmp_path):
    col = FakeTiltColumn(z_eu_um=30.0)
    res, b, tr = run_stage(col, tmp_path, coarse="always", max_abs_z_um=20.0)
    assert res.status == "failed" and "outside the allowed range" in res.note
    assert col.s["stage_z"] == 0.0 and not any(c == "stage_z" for c, _ in col.moves)
    assert_restored(col)


def test_stage_final_check_pair(tmp_path):
    col = FakeTiltColumn(z_eu_um=10.0)
    col.s["stage_z"] = 10.0e-6 - 0.06e-6
    col.start = dict(col.s)
    res, b, tr = run_stage(col, tmp_path, belief=after_s1(), final_check=True)
    assert res.status == "ok", res.note
    assert res.cost.frames["ceta"] == 6 and res.criteria["final_check_nm"][0] < 5.0
    assert b.notes["height_pairs"]["pairs"] == ["fine", "verify", "final"]


# ---------------------------------------------------------------------------------------------------------- config
def test_config_block_matches_stage_defaults():
    block = load_pipeline()["opt_in"]["height"]["params"]
    assert set(block) == set(height_pairs.DEFAULTS)
    assert all(block[k] == height_pairs.DEFAULTS[k] for k in block)


def test_height_switches(monkeypatch):
    monkeypatch.setenv("EMLOOP_ORIENTATION", "bayes_rock")   # the switches alone (the default route sets them)
    for v in ("EMLOOP_DIFF_ORIGIN", "EMLOOP_HEIGHT"):
        monkeypatch.delenv(v, raising=False)
    base = [(s["name"], s["stage"]) for s in load_pipeline()["stages"]]
    monkeypatch.setenv("EMLOOP_HEIGHT", "default")
    assert [(s["name"], s["stage"]) for s in load_pipeline()["stages"]] == base
    monkeypatch.setenv("EMLOOP_HEIGHT", "pairs")
    st = load_pipeline()["stages"]
    assert [s["name"] for s in st][:3] == ["S0_reset", "S1_height", "S1b_height_pairs"]
    spec = st[2]
    assert spec["stage"] == "height_pairs" and spec["mode"] == "imaging" and spec["params"]["final_check"] is False
    monkeypatch.setenv("EMLOOP_HEIGHT", "pairs_check")
    assert load_pipeline()["stages"][2]["params"]["final_check"] is True
    monkeypatch.setenv("EMLOOP_HEIGHT", "pairs_only")
    st = load_pipeline()["stages"]
    assert [(s["name"], s["stage"]) for s in st][:3] == [("S0_reset", "reset"), ("S1_height", "height_pairs"),
                                                         ("S2_survey", "survey")]
    assert st[1]["params"]["coarse"] == "always" and len(st) == len(base)
    monkeypatch.setenv("EMLOOP_DIFF_ORIGIN", "on")
    both = load_pipeline()
    assert [s["name"] for s in both["stages"]][:3] == ["S0_reset", "S0b_diff_origin", "S1_height"]
    assert both["opt_in_applied"] == {"diff_origin": "on", "height": "pairs_only"}


def test_both_stages_run_under_the_supervisor_and_never_break_the_run(tmp_path, monkeypatch):
    """Full pipeline plumbing through the real adapter with the repo's fake vendor client (featureless frames, one
    camera length): both opt-in stages run, end without raising, and the run still writes its final image with the
    column back in imaging and the beam tilt as found."""
    pytest.importorskip("autoscript_tem_microscope_client")
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_supervisor import TEST_PIPE, make, richer_fake
    from emloop.supervisor import run_pipeline
    import yaml
    block = yaml.safe_load((CONFIGS / "pipeline.yaml").read_text())["opt_in"]
    block["diff_origin"]["params"]["illumination"]["c2_aperture"] = None     # the fake client has one C2 aperture
    opt = yaml.safe_dump({"opt_in": block})
    p = tmp_path / "pipeline_test.yaml"
    p.write_text(TEST_PIPE.replace("S1_placeholder", "S1_height") + opt)
    monkeypatch.setenv("EMLOOP_DIFF_ORIGIN", "on")
    monkeypatch.setenv("EMLOOP_HEIGHT", "pairs")
    m = richer_fake()
    res = run_pipeline(make(m), "MgO_small_cubes", str(tmp_path / "run"), str(p))
    st = {s["stage"]: s for s in res["stages"]}
    assert list(st)[:4] == ["S0_reset", "S0b_diff_origin", "S1_height", "S1b_height_pairs"]
    assert st["S0b_diff_origin"]["status"] == "failed" and "transmitted beam" in st["S0b_diff_origin"]["note"]
    assert st["S1b_height_pairs"]["status"] in ("ok", "degraded", "failed")
    assert not any("raised" in (s["note"] or "") for s in st.values())
    assert res["final_image"] and st["S8_hrtem"]["status"] == "ok"
    assert "IMAGING" in str(m.optics.projector_mode).upper()
    assert (m.optics.deflectors.beam_tilt.x, m.optics.deflectors.beam_tilt.y) == (0.0, 0.0)
    assert (m.specimen.stage.position.a, m.specimen.stage.position.b) == (0.0, 0.0)
