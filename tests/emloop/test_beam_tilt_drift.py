"""Tests for M1 prerequisites:
- S4 beam-tilt 3-frame (d_a, d_b, d_a) drift cancellation, uniform from_above_nm defocus approach, and 2x-exposure re-grab;
- S0 reset hardening for --twin reuse controls (beam_shift, condenser_stigmator, spot, intensity, c2_aperture);
- emloop.solvers.motion (SE(3)/walk_jacobian, rank-deficiency guard, Huber IRLS outlier rejection, post-tilt prediction).
"""
from __future__ import annotations

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from emloop.core.belief import Belief
from emloop.core.config import load_config
from emloop.core.interfaces import Budget, StageContext
from emloop.core.types import Feature, Frame, Sampling
from emloop.solvers import motion as motion_solver
from emloop.solvers.motion import Motion, MotionFilter, stage_rotation, transform, walk_jacobian
from emloop.solvers.zone_planner import Kinematics
from emloop.stages import beam_tilt
from emloop.stages import imaging as im
from emloop.stages.beam_tilt import BeamTiltStage
from emloop.stages.reset import ResetStage
from emloop.supervisor import CONFIGS

CFG = load_config(CONFIGS / "instruments" / "edmore_talos_300kv.yaml")
M_CFG = np.asarray(CFG.response("beam_tilt", "image_shift").params["M"], float)


class _Tracer:
    def __init__(self):
        self.estimates: list[tuple[str, object, object, dict]] = []
        self.notes: list[str] = []
        self.features: list[tuple[object, dict]] = []
        self.readbacks: list[tuple[dict, dict]] = []

    def estimate(self, name, value, sigma=None, **kw):
        self.estimates.append((name, value, sigma, kw))

    def note(self, text, **kw):
        self.notes.append(str(text))

    def feature(self, feat, **kw):
        self.features.append((feat, kw))

    def readback(self, values, **kw):
        self.readbacks.append((dict(values), kw))

    def action(self, *a, **kw):
        pass

    def guard(self, *a, **kw):
        pass

    def frame(self, *a, **kw):
        pass


def _make_base_image(n: int = 128, seed: int = 7) -> np.ndarray:
    """Smooth multi-scale speckle pattern for realistic ImageShiftEye sub-pixel cross-correlation."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 1.0, (n, n))
    F = np.fft.fft2(raw)
    ky = np.fft.fftfreq(n)[:, None]
    kx = np.fft.fftfreq(n)[None, :]
    k = np.hypot(kx, ky)
    band = np.exp(-0.5 * ((k - 0.12) / 0.06) ** 2) * (k > 0.02)
    tex = np.fft.ifft2(F * band).real
    tex = tex / (tex.std() + 1e-12)
    return 1000.0 + 180.0 * tex


def _shift_image(img: np.ndarray, dx_px: float, dy_px: float) -> np.ndarray:
    """Fourier shift: content moves by (dx_px, dy_px) -> out(x) = img(x - s)."""
    ny, nx = img.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    F = np.fft.fft2(img)
    phase = np.exp(-2j * np.pi * (kx * dx_px + ky * dy_px))
    return np.fft.ifft2(F * phase).real


class FakeDriftingColumn:
    """Synthetic imaging column with linear specimen drift, hidden beam tilt, and action recording."""

    def __init__(
        self,
        tau_hidden_mrad=(2.6, -1.8),
        drift_nm_s=(0.4, -0.3),
        frame_dt_s=2.0,
        pixel_nm=0.75,
        size_px=128,
        height_err_um=0.35,
    ):
        self.config = CFG
        self.tau_hidden = np.asarray(tau_hidden_mrad, float)
        self.drift = np.asarray(drift_nm_s, float)
        self.frame_dt_s = float(frame_dt_s)
        self.pixel_nm = float(pixel_nm)
        self.height_err_um = float(height_err_um)
        self.base_img = _make_base_image(size_px)
        self.t_now = 100.0
        self.s = {
            "projector_mode": "imaging",
            "magnification": 150000.0,
            "defocus": 0.0,
            "beam_tilt": (0.0, 0.0),
            "beam_shift": (0.0, 0.0),
            "image_shift": (0.0, 0.0),
            "stage_x": 0.0,
            "stage_y": 0.0,
            "stage_z": 0.0,
            "spot": 3,
            "intensity": 0.75,
            "c2_aperture": 150,
            "beam_stop": "retracted",
            "screen": "retracted",
        }
        self.defocus_history: list[tuple[float, str]] = []
        self.exposures: list[float] = []
        self.acquisitions: list[tuple[str, float, float]] = []

    def read(self, c):
        return self.s[c]

    def apply(self, a):
        tgt = a.target
        if a.control == "defocus":
            self.defocus_history.append((float(tgt) * 1e9, a.reason))
        self.s[a.control] = tgt
        return {a.control: tgt}

    def acquire(self, req):
        t0 = self.t_now
        t1 = t0 + 0.4
        t_mid = 0.5 * (t0 + t1)
        self.t_now += self.frame_dt_s
        self.exposures.append(float(req.exposure_s))
        self.acquisitions.append((req.purpose, float(req.exposure_s), t_mid))
        df_um = float(self.s["defocus"]) * 1e6 + self.height_err_um
        bt_mrad = np.asarray(self.s["beam_tilt"], float) * 1e3
        tau_eff = bt_mrad - self.tau_hidden
        pos_nm = df_um * (M_CFG @ tau_eff) + self.drift * (t_mid - 100.0)
        px = _shift_image(self.base_img, pos_nm[0] / self.pixel_nm, pos_nm[1] / self.pixel_nm)
        samp = Sampling(kind="image", pixel=self.pixel_nm, wavelength_nm=CFG.wavelength_nm, status="known")
        return Frame(
            Frame.make_id(px, t0),
            px,
            samp,
            (t0, t1),
            req.detector,
            req.purpose,
            {"exposure_s": float(req.exposure_s), "pos_nm": pos_nm.tolist()},
        )


def _stub_recentre(monkeypatch):
    monkeypatch.setattr(
        beam_tilt,
        "centre_loop",
        lambda *a, **kw: {"offset_nm": [0.0, 0.0], "ok": True, "moves": 0, "identity": []},
    )


def _stub_acquire_safe(monkeypatch):
    monkeypatch.setattr(im, "acquire_safe", lambda ctx, req: ctx.instrument.acquire(req))


# --------------------------------------------------------------------------------------------- S4 drift cancellation
def test_s4_3frame_bracket_cancels_linear_drift(monkeypatch):
    """Under 0.5 nm/s linear drift, 3-frame (d_a, d_b, d_a) bracket reaches < 0.05 mrad residual,
    whereas an uncorrected 2-frame (d_a, d_b) pair is biased by > 0.25 mrad."""
    _stub_recentre(monkeypatch)
    _stub_acquire_safe(monkeypatch)
    drift = np.array([0.4, -0.3])                                 # |v| = 0.5 nm/s
    col = FakeDriftingColumn(tau_hidden_mrad=(2.6, -1.8), drift_nm_s=drift, frame_dt_s=2.0, size_px=128)
    tr = _Tracer()
    ctx = StageContext(
        instrument=col,
        belief=Belief(),
        eyes={},
        solvers={},
        tracer=tr,
        priors=None,
        budget=Budget(),
        params={"size_px": 128, "iters": 2, "tol_mrad": 0.05, "approach_mrad": 0.5},
    )
    res = BeamTiltStage().run(ctx)
    assert res.status == "ok", res.note
    bt_null = np.asarray(ctx.belief.notes["beam_tilt_null_mrad"], float)
    true_residual_mrad = float(np.hypot(*(bt_null - col.tau_hidden)))
    reported_residual_mrad = float(np.hypot(*ctx.belief.get("beam_tilt_residual_mrad")))
    assert true_residual_mrad < 0.05, f"expected < 0.05 mrad, got {true_residual_mrad:.4f}"
    assert reported_residual_mrad < 0.05
    # Verify required belief notes and trace events are intact
    assert "predicted_illumination_shift_nm" in ctx.belief.notes
    est_names = {name for name, _, _, _ in tr.estimates}
    assert {"height_residual_um", "beam_tilt_residual_mrad"} <= est_names
    # Contrast with what a 2-frame (d_a, d_b) pair suffers under the same 0.5 nm/s drift and 2 s cadence:
    dd_um = (-4000.0 - (-1000.0)) / 1e3
    two_frame_bias_mrad = float(np.hypot(*(np.linalg.solve(M_CFG, drift * 2.0) / dd_um)))
    assert two_frame_bias_mrad > 0.25                             # ~0.333 mrad bias without 3-frame bracket


def test_s4_bracket_falls_back_cleanly_when_drift_frame_invalid(monkeypatch):
    """If the drift pair (fa1, fa2) is invalid while (fa1, fb) is valid, S4 falls back to s_ab and traces a note."""
    _stub_recentre(monkeypatch)
    _stub_acquire_safe(monkeypatch)
    col = FakeDriftingColumn(tau_hidden_mrad=(1.5, -1.0), drift_nm_s=(0.0, 0.0), frame_dt_s=1.0, size_px=128)
    real_eye = im._SHIFT_EYE

    purpose_by_id: dict[str, str] = {}
    orig_acq = col.acquire

    def wrapped_acq(req):
        f = orig_acq(req)
        purpose_by_id[f.id] = req.purpose
        return f

    col.acquire = wrapped_acq

    class _DriftInvalidEye:
        def observe(self, frames, **kw):
            out = real_eye.observe(frames, **kw)
            # Mark any pair where the second frame is d_a2 (drift check) invalid
            if len(frames) == 2 and "d_a2" in purpose_by_id.get(frames[1].id, ""):
                f = out[0]
                return [Feature(f.quantity, f.value, f.unit, f.cov, f.frame, False, f.source, f.inputs, f.quality)]
            return out

    tr = _Tracer()
    ctx = StageContext(
        instrument=col,
        belief=Belief(),
        eyes={"image_shift": _DriftInvalidEye()},
        solvers={},
        tracer=tr,
        priors=None,
        budget=Budget(),
        params={"size_px": 128, "iters": 2, "tol_mrad": 0.1},
    )
    res = BeamTiltStage().run(ctx)
    assert res.status == "ok", res.note
    assert any("falling back to 2-frame shift" in n for n in tr.notes)


# --------------------------------------------------------------------------------------------- S4 one-sided from_above
def test_s4_every_defocus_step_approaches_from_above(monkeypatch):
    """Every defocus setting in S4 (d_a1, d_b, d_a2, verify brackets, restore) must be approached from above."""
    _stub_recentre(monkeypatch)
    _stub_acquire_safe(monkeypatch)
    col = FakeDriftingColumn(tau_hidden_mrad=(2.0, 1.0), drift_nm_s=(0.2, 0.1), size_px=128)
    ap_nm = 1000.0
    ctx = StageContext(
        instrument=col,
        belief=Belief(),
        eyes={},
        solvers={},
        tracer=_Tracer(),
        priors=None,
        budget=Budget(),
        params={"size_px": 128, "iters": 2, "approach_defocus_nm": ap_nm},
    )
    res = BeamTiltStage().run(ctx)
    assert res.status == "ok", res.note
    hist = col.defocus_history
    assert len(hist) >= 12 and len(hist) % 2 == 0                 # every target has a preceding approach pair
    for i in range(0, len(hist), 2):
        val_above, why_above = hist[i]
        val_tgt, why_tgt = hist[i + 1]
        assert "approach from above" in why_above, f"missing approach before {why_tgt}"
        assert val_above - val_tgt == pytest.approx(ap_nm, abs=1e-6)


# --------------------------------------------------------------------------------------------- S4 2x exposure re-grab
def test_s4_regrab_at_2x_exposure_recovers_from_psr_failure(monkeypatch):
    """When ImageShiftEye returns valid=False at nominal exposure (PSR failure), S4 re-grabs once at 2x exposure."""
    _stub_recentre(monkeypatch)
    _stub_acquire_safe(monkeypatch)
    col = FakeDriftingColumn(tau_hidden_mrad=(2.2, -1.4), drift_nm_s=(0.3, 0.2), size_px=128)
    real_eye = im._SHIFT_EYE
    nom_exp = im.exposure_for(CFG, 150000.0)                      # 2.0 s at 150 kx
    exp_by_id: dict[str, float] = {}
    orig_acq = col.acquire

    def wrapped_acq(req):
        f = orig_acq(req)
        exp_by_id[f.id] = float(req.exposure_s)
        return f

    col.acquire = wrapped_acq

    class _PsrFailAtNominalEye:
        def __init__(self):
            self.failed_once = False

        def observe(self, frames, **kw):
            out = real_eye.observe(frames, **kw)
            # Fail PSR on tilt response and verify brackets whenever exposure <= nominal
            if any(exp_by_id.get(fr.id, nom_exp) <= nom_exp + 1e-9 for fr in frames):
                self.failed_once = True
                return [
                    Feature(f.quantity, f.value, f.unit, f.cov, f.frame, False, f.source, f.inputs, f.quality)
                    for f in out
                ]
            return out

    eye = _PsrFailAtNominalEye()
    tr = _Tracer()
    ctx = StageContext(
        instrument=col,
        belief=Belief(),
        eyes={"image_shift": eye},
        solvers={},
        tracer=tr,
        priors=None,
        budget=Budget(),
        params={"size_px": 128, "iters": 2, "tol_mrad": 0.1},
    )
    res = BeamTiltStage().run(ctx)
    assert res.status == "ok", res.note
    assert eye.failed_once
    assert any(e == pytest.approx(2.0 * nom_exp) for e in col.exposures)
    assert any("2x exposure" in n for n in tr.notes)
    bt_null = np.asarray(ctx.belief.notes["beam_tilt_null_mrad"], float)
    assert float(np.hypot(*(bt_null - col.tau_hidden))) < 0.05


def test_s4_regrab_tries_only_once_then_fails(monkeypatch):
    """Persistent PSR failure triggers at most one 2x-exposure re-grab before failing cleanly."""
    _stub_recentre(monkeypatch)
    _stub_acquire_safe(monkeypatch)
    col = FakeDriftingColumn(size_px=128)
    real_eye = im._SHIFT_EYE

    class _AlwaysInvalidEye:
        def observe(self, frames, **kw):
            return [
                Feature(f.quantity, f.value, f.unit, f.cov, f.frame, False, f.source, f.inputs, f.quality)
                for f in real_eye.observe(frames, **kw)
            ]

    ctx = StageContext(
        instrument=col,
        belief=Belief(),
        eyes={"image_shift": _AlwaysInvalidEye()},
        solvers={},
        tracer=_Tracer(),
        priors=None,
        budget=Budget(),
        params={"size_px": 128},
    )
    res = BeamTiltStage().run(ctx)
    assert res.status == "failed"
    # 1 frame for d_a1 + 3 frames nominal tilt_response + 3 frames 2x tilt_response = 7 total
    assert len(col.exposures) == 7
    # Restore defocus on failure also approaches from above
    assert "approach from above" in col.defocus_history[-2][1]


# --------------------------------------------------------------------------------------------- S0 reset reuse controls
def test_s0_reset_resets_all_reuse_controls_when_present(tmp_path):
    """S0_reset restores beam_shift, condenser_stigmator, spot, intensity, and c2_aperture on --twin reuse."""
    pytest.importorskip("autoscript_tem_microscope_client")
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_supervisor import richer_fake
    from emloop.core.trace import Trace
    from emloop.instrument.autoscript_tem import AutoScriptInstrument

    m = richer_fake()
    # Add full reuse controls as present on EDMORE Talos
    m.optics.stigmators = NS(condenser_stigmator=NS(x=0.04, y=-0.03))
    m.optics.deflectors.beam_shift = NS(x=150e-9, y=-90e-9)
    m.optics.deflectors.beam_tilt = NS(x=2e-3, y=-1e-3)
    m.optics.deflectors.image_shift = NS(x=80e-9, y=40e-9)
    m.optics.spot_size_index = 9
    m.optics.intensity = 0.48
    aps = [NS(diameter=d) for d in (50.0, 70.0, 150.0)]
    m.optics.aperture_mechanisms.C2 = NS(apertures=aps, aperture=aps[0])

    tr = Trace(tmp_path)
    inst = AutoScriptInstrument(m, CFG, tr)
    res = ResetStage().run(StageContext(inst, Belief(), {}, {}, tr, None, Budget(), str(tmp_path)))
    tr.close()

    assert res.status == "ok", res.note
    assert inst.read("beam_shift") == (0.0, 0.0)
    assert inst.read("condenser_stigmator") == (0.0, 0.0)
    assert inst.read("spot") == 3
    assert inst.read("intensity") == pytest.approx(0.75)
    assert inst.read("c2_aperture") == 150
    assert inst.read("stage_z") == 0.0
    assert inst.read("defocus") == 0.0
    assert inst.read("beam_tilt") == (0.0, 0.0)
    assert inst.read("image_shift") == (0.0, 0.0)


def test_s0_reset_handles_minimal_fake_missing_stigmator(tmp_path):
    """Minimal fakes lacking vendor stigmator attributes are skipped cleanly without marking S0 degraded."""
    pytest.importorskip("autoscript_tem_microscope_client")
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_supervisor import richer_fake
    from emloop.core.trace import Trace
    from emloop.instrument.autoscript_tem import AutoScriptInstrument

    m = richer_fake()                                             # has no m.optics.stigmators
    assert not hasattr(m.optics, "stigmators")
    tr = Trace(tmp_path)
    inst = AutoScriptInstrument(m, CFG, tr)
    res = ResetStage().run(StageContext(inst, Belief(), {}, {}, tr, None, Budget(), str(tmp_path)))
    tr.close()
    assert res.status == "ok", res.note


# --------------------------------------------------------------------------------------------- solvers/motion.py
def test_motion_se3_and_walk_jacobian():
    kin = Kinematics()
    R = stage_rotation(12.0, -7.0)
    assert np.allclose(R, kin.stage_rotation(12.0, -7.0))
    T = transform((12.0, -7.0), translation_nm=(5.0, -3.0, 2.0))
    assert T.shape == (4, 4)
    assert np.allclose(T[:3, :3], R)
    assert np.allclose(T[:3, 3], [5.0, -3.0, 2.0])
    assert np.allclose(T[3], [0.0, 0.0, 0.0, 1.0])

    # Independent axes: 1000 * [sin(b1)-sin(b0), sin(a1)-sin(a0)]
    h_ind = walk_jacobian((0.0, 0.0), (10.0, 5.0), independent_axes=True)
    assert np.allclose(h_ind, 1000.0 * np.array([math.sin(math.radians(5.0)), math.sin(math.radians(10.0))]))
    # Rigid body: beta component scales by cos(alpha)
    h_rig = walk_jacobian((0.0, 0.0), (30.0, 10.0), independent_axes=False)
    assert h_rig[0] == pytest.approx(1000.0 * math.sin(math.radians(10.0)) * math.cos(math.radians(30.0)))
    assert h_rig[1] == pytest.approx(1000.0 * math.sin(math.radians(30.0)))


def test_motion_rank_deficiency_guard_and_window():
    assert Motion is MotionFilter
    mf = MotionFilter(height_um=0.0, sigma_um=2.0, drift_sigma=0.5)
    assert mf.rank == 0
    assert mf.predict([10.0, 0.0], 2.0) is None

    # Pure drift observations (h = [0, 0]) -> height unobserved -> rank == 2 -> predict returns None
    for _ in range(4):
        mf.observe([0.0, 0.0], 2.0, [0.8, -0.6], 0.5)
    assert mf.rank == 2
    assert mf.predict([10.0, 0.0], 2.0) is None

    # Add an independent tilt walk -> rank becomes 3
    z_true = 1.8
    drift_true = np.array([0.4, -0.3])
    h1 = np.array([40.0, -15.0])
    mf.observe(h1, 2.0, h1 * z_true + drift_true * 2.0, 0.5)
    assert mf.rank == 3
    pred = mf.predict(np.array([20.0, 10.0]), 3.0)
    assert pred is not None
    pos, cov = pred
    assert pos.shape == (2,) and cov.shape == (2, 2)
    assert np.allclose(pos, np.array([20.0, 10.0]) * z_true + drift_true * 3.0, atol=1.5)
    # Out-of-range dt returns None
    assert mf.predict(h1, 0.0) is None
    assert mf.predict(h1, 61.0, max_dt_s=60.0) is None

    # Window keeps at most last 12 factors
    for k in range(20):
        hk = np.array([20.0 if k % 2 == 0 else -15.0, 10.0 if k % 3 == 0 else -5.0])
        mf.observe(hk, 1.5, hk * z_true + drift_true * 1.5, 0.5)
    assert len(mf.factors) == 12


def test_motion_huber_outlier_rejection():
    z_true = 2.4
    drift_true = np.array([0.35, -0.25])
    mf = MotionFilter(height_um=0.0, sigma_um=5.0, drift_sigma=1.0)
    hs = [
        [0.0, 0.0],
        [50.0, 0.0],
        [0.0, 50.0],
        [-40.0, 20.0],
        [30.0, -35.0],
        [15.0, 25.0],
        [-25.0, -30.0],
    ]
    for h in hs:
        h_arr = np.asarray(h, float)
        mf.observe(h_arr, 2.0, h_arr * z_true + drift_true * 2.0, 0.5)
    # Inject a huge 500 nm outlier (1000 sigma)
    h_bad = np.array([35.0, 15.0])
    mf.observe(h_bad, 2.0, h_bad * z_true + drift_true * 2.0 + np.array([500.0, -400.0]), 0.5)
    assert mf.rank == 3
    assert abs(mf.height_um - z_true) < 0.15
    assert np.linalg.norm(mf.drift_nm_s - drift_true) < 0.15


def test_motion_predict_post_tilt_nm_full_and_fallback():
    K = im.K_stage_to_image(CFG)
    # 1. Rank < 3 fallback uses z_fallback_um + prior drift and returns valid (pos, cov)
    mf_empty = MotionFilter(height_um=0.0, sigma_um=2.0, drift_sigma=0.5)
    pos_fb, cov_fb = mf_empty.predict_post_tilt_nm(0.0, 0.0, 5.0, -3.0, dt_s=10.0, K_stage_to_image=K, z_fallback_um=1.5)
    h_det = K @ walk_jacobian((0.0, 0.0), (5.0, -3.0))
    assert np.allclose(pos_fb, h_det * 1.5)
    assert cov_fb.shape == (2, 2) and np.all(np.linalg.eigvalsh(cov_fb) > 0.0)

    # 2. Rank == 2 (drift estimated, height unknown): combines observed drift + z_fallback_um
    mf_drift = MotionFilter(height_um=0.0, sigma_um=2.0, drift_sigma=1.0)
    for _ in range(5):
        mf_drift.observe([0.0, 0.0], 2.0, [0.8, -0.4], 0.2)
    assert mf_drift.rank == 2
    pos_d, cov_d = mf_drift.predict_post_tilt_nm(0.0, 0.0, 4.0, 0.0, dt_s=5.0, K_stage_to_image=K, z_fallback_um=1.0)
    h_det2 = K @ walk_jacobian((0.0, 0.0), (4.0, 0.0))
    assert np.allclose(pos_d, h_det2 * 1.0 + np.array([0.4, -0.2]) * 5.0, atol=0.3)
    assert cov_d.shape == (2, 2)

    # 3. Rank == 3: uses fitted posterior (ignores z_fallback_um)
    mf_full = MotionFilter(height_um=0.0, sigma_um=5.0, drift_sigma=1.0)
    z_true = -1.7
    drift_true = np.array([-0.2, 0.35])
    for h in ([0.0, 0.0], [60.0, 0.0], [0.0, 60.0], [-40.0, 30.0]):
        h_arr = np.asarray(h, float)
        mf_full.observe(h_arr, 2.0, h_arr * z_true + drift_true * 2.0, 0.3)
    assert mf_full.rank == 3
    pos_f, cov_f = mf_full.predict_post_tilt_nm(1.0, -1.0, 6.0, 2.0, dt_s=8.0, K_stage_to_image=K, z_fallback_um=99.0)
    h_det3 = K @ walk_jacobian((1.0, -1.0), (6.0, 2.0))
    assert np.allclose(pos_f, h_det3 * z_true + drift_true * 8.0, atol=1.5)
    assert np.all(np.linalg.eigvalsh(cov_f) > 0.0)
