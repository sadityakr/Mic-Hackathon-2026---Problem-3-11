"""Calibration tool (emloop/calibrate, solvers/calibration): fits on synthetic numbers, frame conventions of the two
eyes, and every procedure against a simulated column with known responses (no twin, no vendor client)."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from emloop.calibrate import procedures as pr
from emloop.calibrate import runner
from emloop.core.belief import Belief
from emloop.core.config import load_config
from emloop.core.interfaces import Budget, StageContext
from emloop.core.trace import Trace
from emloop.core.types import Frame, FrameView, Sampling
from emloop.eyes import beam_disc
from emloop.eyes.image_shift import ImageShiftEye
from emloop.solvers import calibration as cal

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "emloop" / "configs" / "instruments" / "edmore_talos_300kv.yaml")


def rot(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


# ------------------------------------------------------------------------------------------------ solver
def test_linear_response_recovers_matrix_offset_and_uncertainty():
    rng = np.random.default_rng(1)
    M = 0.7 * rot(25.0)
    S = np.array(pr.cross_steps([100.0, 300.0]) * 2)
    D = S @ M.T + np.array([5.0, -3.0]) + rng.normal(0, 0.5, S.shape)
    f = cal.fit_linear_response(S, D)
    assert f["ok"] and f["n"] == 16
    assert np.allclose(f["M"], M, atol=0.004) and np.allclose(f["c"], [5.0, -3.0], atol=0.5)
    assert 0.3 < f["rms"] < 0.8
    sig = np.sqrt(np.diag(f["cov_M"]))
    assert np.all(np.abs(f["M"].ravel() - M.ravel()) < 5 * sig)
    s = cal.similarity(f["M"])
    assert s["gain"] == pytest.approx(0.7, abs=0.004) and s["rot_deg"] == pytest.approx(25.0, abs=0.4)
    assert s["nonconformity"] < 0.01 and s["det_sign"] == 1.0


def test_linear_response_needs_two_independent_steps():
    assert not cal.fit_linear_response([[1, 0], [2, 0], [3, 0], [-1, 0]], [[1, 0], [2, 0], [3, 0], [-1, 0]])["ok"]
    assert not cal.fit_linear_response([[1, 0]], [[1, 0]])["ok"]


def test_similarity_flags_a_mirror():
    s = cal.similarity(np.diag([1.0, -1.0]))
    assert s["det_sign"] == -1.0 and s["nonconformity"] > 0.9


def test_compensation_cancels_the_probe_displacement():
    J, C = 0.9 * rot(10.0), -1.0 * rot(5.0)
    Pspec = 0.2 * rot(30.0)
    B = C + Pspec
    fit = lambda M: {"M": M, "cov_M": np.eye(4) * 1e-8}
    c = cal.compose_compensation(fit(J), fit(B), fit(C), n_draw=200)
    d = np.array([300.0, -200.0])
    assert np.allclose(J @ (c["K"] @ d) + (B - C) @ d, 0.0, atol=1e-9)      # probe stays on the object
    assert c["gain"] == pytest.approx(0.2 / 0.9, rel=1e-6) and c["rot_deg"] == pytest.approx(30.0 - 10.0 - 180.0, abs=1e-6)
    assert c["sigma_gain"] < 1e-3 and c["nonconformity"] < 1e-9


def test_radius_law_fit_with_uncertainties():
    rng = np.random.default_rng(2)
    Ic, k, w0 = 0.4791, 9100.0, 12.0
    s = Ic + np.array([-0.025, -0.02, -0.016, -0.012, -0.008, -0.005, -0.003, 0.003, 0.005, 0.008, 0.012, 0.016, 0.02, 0.025])
    r = np.sqrt(w0 ** 2 + (k * (s - Ic)) ** 2) + rng.normal(0, 1.0, len(s))
    f = cal.fit_radius_law(s, r)
    assert f["ok"] and f["n"] == 14 and f["n_below"] == 7 and f["n_above"] == 7
    assert abs(f["Ic"] - Ic) < 5 * f["sigma_Ic"] < 5e-4
    assert abs(f["k"] - k) < 5 * f["sigma_k"] < 400
    assert f["rms_nm"] < 3.0
    r_lin = 3.5 + k * np.abs(s - Ic) + rng.normal(0, 0.1, len(s))          # constant edge broadening instead
    g = cal.fit_radius_law_linear(s, r_lin)
    assert g["ok"] and abs(g["k"] - k) < 5 * g["sigma_k"] < 60 and g["offset"] == pytest.approx(3.5, abs=0.3)
    assert abs(g["Ic"] - Ic) < 3e-5 and g["rms_nm"] < 0.2 < cal.fit_radius_law(s, r_lin)["rms_nm"]
    assert not cal.fit_radius_law(s[:4], r[:4])["ok"]
    assert not cal.fit_radius_law(s[8:], r[8:])["ok"]                      # one side only: minimum outside the scan


def test_drift_decay_is_constrained_only_when_the_data_show_it():
    rng = np.random.default_rng(3)
    t = np.linspace(2.0, 110.0, 36)
    a = np.array([-30.0, 18.0])
    decay = a[None, :] * np.exp(-t[:, None] / 35.0) + rng.normal(0, 0.3, (len(t), 2))
    f = cal.fit_drift_decay(t, decay)
    assert f["verdict"] == "decay" and f["constrained"]
    half = 0.5 * (f["tau_hi_s"] - f["tau_lo_s"])
    assert f["tau_s"] == pytest.approx(35.0, rel=0.1) and abs(f["tau_s"] - 35.0) < 4 * half < 20.0
    assert f["speed0_nm_s"] == pytest.approx(float(np.hypot(*a)) / 35.0, rel=0.2)
    line = np.outer(t, [0.2, -0.1]) + rng.normal(0, 0.3, (len(t), 2))
    f = cal.fit_drift_decay(t, line)
    assert f["verdict"] == "constant_velocity" and not f["constrained"]
    still = rng.normal(0, 0.3, (len(t), 2))
    f = cal.fit_drift_decay(t, still)
    assert f["verdict"] == "no_drift" and not f["constrained"]
    assert cal.fit_drift_decay(t[:4], decay[:4])["verdict"] == "too_few_points"


def test_response_with_drift_separates_the_drift():
    rng = np.random.default_rng(4)
    K, v = 0.209 * rot(-36.0), np.array([0.15, -0.08])
    seq = [(0, 0), (150, 0), (400, 0), (800, 0), (0, 0), (0, 150), (0, 400), (0, 800), (0, 0)]
    S, t = np.array(seq, float), np.arange(len(seq)) * 28.0
    D = S @ K.T + np.outer(t, v) + np.array([40.0, -15.0]) + rng.normal(0, 1.5, S.shape)
    f = cal.fit_response_with_drift(S, t, D)
    assert f["ok"] and f["n"] == 9
    assert np.allclose(f["M"], K, atol=0.01) and np.allclose(f["v"], v, atol=0.03)
    s = cal.similarity(f["M"])
    assert s["gain"] == pytest.approx(0.209, abs=0.01) and s["rot_deg"] == pytest.approx(-36.0, abs=2.5)
    naive = cal.fit_linear_response(S, D)                                   # without the drift term: biased
    assert np.abs(naive["M"] - K).max() > np.abs(f["M"] - K).max()
    assert not cal.fit_response_with_drift(S[:4], t[:4], D[:4])["ok"]      # one direction only


def test_signal_peak_is_found_from_cross_scans():
    """Overlap of a 17 nm probe with a 10 nm object, 34 nm away from the start."""
    centre = np.array([25.0, -23.0])

    def signal(p):
        d = float(np.hypot(*(np.asarray(p) - centre)))
        return 1e5 * float(np.clip((27.0 - d) / 20.0, 0.0, 1.0))
    pk = pr.find_signal_peak(signal, (0.0, 0.0), 15.0, tol_nm=4.0, iters=4)
    assert pk["converged"] and np.allclose(pk["position_nm"], centre, atol=4.0)
    assert pr.find_signal_peak(lambda p: 0.0, (0.0, 0.0), 15.0)["position_nm"] is None
    assert cal.centroid_step([-1, 0, 1], [0, 0, 0]) is None and cal.centroid_step([-1, 0, 1], [0, 1, 3]) == pytest.approx(0.75)


# ------------------------------------------------------------------------------------------------ eye conventions
def _blob(n, cx, cy, sigma=6.0):
    y, x = np.mgrid[:n, :n]
    return 1000.0 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))


def test_disc_eye_is_y_up_and_scene_eye_is_y_down():
    """An object that moves 12 px to the right and 7 px UP on the screen (towards row 0)."""
    n, px = 256, 2.0
    a, b = _blob(n, 120.0, 130.0), _blob(n, 132.0, 123.0)
    da, db = beam_disc.observe_disc(a, px), beam_disc.observe_disc(b, px)
    moved = np.subtract(db["centre_nm"], da["centre_nm"])
    assert np.allclose(moved, [24.0, 14.0], atol=0.3)                       # disc eye: y up
    rng = np.random.default_rng(0)
    tex = gaussian_filter(rng.normal(0, 1, (n + 64, n + 64)), 3.0) * 500 + 1000
    fa = FrameView("a", tex[32:32 + n, 32:32 + n], Sampling("image", px))
    fb = FrameView("b", tex[32 + 7:32 + 7 + n, 32 - 12:32 - 12 + n], Sampling("image", px))   # content: +12 px x, 7 px up
    ft = ImageShiftEye().observe([fa, fb])[0]
    assert ft.valid and np.allclose(ft.value, [24.0, -14.0], atol=0.5)      # scene eye: y down the rows
    assert np.allclose(pr.scene_to_y_up(ft.value), [24.0, 14.0], atol=0.5)


# ------------------------------------------------------------------------------------------------ simulated column
class FakeColumn:
    """Imaging: condensed disc (radius law, moved by beam shift and image shift) on the screen camera, a scene of
    blobs on the logged camera (moved by the image shift and by a decaying drift after a tilt). Diffraction: the
    transmitted beam at p/L + G bt + S ds / L, drawn with the TRUE screen width while the frames carry the nominal
    pixel size."""
    IC, K, W0 = 0.4803, 9050.0, 12.0
    J = 0.9 * rot(10.0)                       # disc nm per nm of beam shift
    C = -1.0 * rot(5.0)                       # scene nm per nm of image shift
    PSPEC = 0.2 * rot(30.0)                   # probe on the specimen, nm per nm of image shift
    W_NOMINAL, W_TRUE = 20.0, 21.0            # mm
    S = 0.0037 * rot(-12.0)                   # mm per nm of diffraction shift
    P0 = np.array([0.5, -0.8])                # mm
    TAU = 0.35                                # s
    DRIFT_A = np.array([-40.0, 25.0])         # nm

    def __init__(self):
        self.config = CFG
        self.st = {"projector_mode": "imaging", "magnification": 59000.0, "spot": 3, "intensity": 0.75,
                   "beam_shift": (0.0, 0.0), "beam_tilt": (0.0, 0.0), "image_shift": (0.0, 0.0), "beam_stop": "retracted",
                   "c2_aperture": 150, "condenser_stigmator": (0.0, 0.0), "defocus": 0.0, "stage_alpha": 0.05,
                   "stage_beta": 0.0, "camera_length": 0.295, "screen": "retracted"}
        self.entry = dict(self.st)
        self.t_tilt = None
        self.n_frames = {}
        self.k = 0
        rng = np.random.default_rng(5)
        self.blobs = rng.uniform(-3000.0, 3000.0, (1500, 2))            # specimen positions, nm (y up)
        self.deadline = self.max_frames = self.call_deadline = None

    def magnifications(self):
        return [2000.0, 4000.0, 9500.0, 21500.0, 59000.0, 150000.0]

    def read(self, c, fresh=False):
        return self.st[c]

    def apply(self, a):
        v = a.target
        if a.control == "camera_length":
            v = min((0.235, 0.295, 0.38, 0.59, 0.73), key=lambda L: abs(L - float(v)))
        if a.control == "stage_alpha" and abs(float(v) - self.st["stage_alpha"]) > 1e-6:
            self.t_tilt = time.time()
        self.st[a.control] = tuple(float(x) for x in v) if isinstance(v, (tuple, list)) else v
        return {a.control: self.st[a.control]}

    def _frame(self, px_arr, kind, pixel, req):
        self.k += 1
        self.n_frames[req.detector] = self.n_frames.get(req.detector, 0) + 1
        t = time.time()
        return Frame("f%04d" % self.k, px_arr, Sampling(kind, pixel), (t, t), req.detector, req.purpose, {})

    def acquire(self, req):
        n, s = int(req.size_px), self.st
        y, x = np.mgrid[:n, :n]
        c = (n - 1) / 2.0
        bs, ish = np.array(s["beam_shift"]) * 1e9, np.array(s["image_shift"]) * 1e9
        if s["projector_mode"] == "diffraction":
            L = s["camera_length"]
            pos = self.P0 / L + np.array(s["beam_tilt"]) * 1e3 + self.S @ ish / L            # mrad
            px_true = self.W_TRUE / (L * n)
            cx, cy = c + pos[0] / px_true, c - pos[1] / px_true
            img = 3000.0 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 4.0 ** 2))
            return self._frame(img, "diffraction", self.W_NOMINAL / (L * n), req)
        px = 5.9e7 / s["magnification"] / n
        if req.detector == "flucam":
            r = math.hypot(self.W0, self.K * (s["intensity"] - self.IC)) if s["spot"] == 5 else 1e6
            p = self.J @ bs + (self.C + self.PSPEC) @ ish
            cx, cy = c + p[0] / px, c - p[1] / px
            d = np.hypot(x - cx, y - cy)
            return self._frame(2000.0 * np.clip((r / px - d) / 1.0 + 0.5, 0.0, 1.0), "image", px, req)
        assert s["spot"] != 5, "logged camera under the condensed beam"
        drift = np.zeros(2)
        if self.t_tilt is not None:
            drift = self.DRIFT_A * math.exp(-(time.time() - self.t_tilt) / self.TAU)
        p = self.blobs + self.C @ ish + drift
        col, row = np.rint(c + p[:, 0] / px * 1.0), np.rint(c - p[:, 1] / px)
        fx, fy = (c + p[:, 0] / px), (c - p[:, 1] / px)
        img = np.zeros((n, n))
        ok = (fx > 1) & (fx < n - 2) & (fy > 1) & (fy < n - 2)
        x0, y0 = np.floor(fx[ok]).astype(int), np.floor(fy[ok]).astype(int)
        wx, wy = fx[ok] - x0, fy[ok] - y0
        for dx, dy, w in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)), (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
            np.add.at(img, (y0 + dy, x0 + dx), w)                       # bilinear: sub-pixel positions
        return self._frame(gaussian_filter(img, 2.5) * 5000.0 + 100.0, "image", px, req)


def _ctx(col, tmp_path):
    tr = Trace(tmp_path, save_frames=False)
    return StageContext(col, Belief(), {}, {}, tr, None, Budget(), str(tmp_path)), tr


FAST = {"radius_law": {"coarse_intensities": [0.42, 0.54, 0.01], "far_offsets": [0.03, -0.03]},
        "image_shift_beam": {"repeats": 1},
        "diffraction_scale": {"camera_lengths_m": [0.235, 0.59]},
        "diffraction_shift": {"camera_lengths_m": [0.295, 0.59]},
        "drift": {"duration_s": 1.4, "interval_s": 0.03, "steps": 2, "baseline_s": 0.3}}


def _params(name):
    return dict(yaml_params()[name], **FAST.get(name, {}))


def test_radius_law_and_image_shift_compensation_on_the_simulated_column(tmp_path):
    col = FakeColumn()
    ctx, tr = _ctx(col, tmp_path)
    shared = {"route_params": {"spot": 5, "c2_aperture_um": 50}}
    r = pr.measure_radius_law(ctx, _params("radius_law"), shared)
    assert r["ok"], r["note"]
    assert r["value"]["crossover"] == pytest.approx(col.IC, abs=3e-4)
    assert r["value"]["nm_per_unit"] == pytest.approx(col.K, rel=0.03)
    assert r["n"] >= 10 and all(abs(v) < 0.05 for v in r["data"]["far_relative_error"])
    r = pr.measure_image_shift_beam(ctx, _params("image_shift_beam"), shared)
    assert r["ok"], r["note"]
    K_true = -np.linalg.solve(col.J, col.PSPEC)
    assert np.allclose(r["value"]["matrix"], K_true, atol=0.012)
    assert r["value"]["gain"] == pytest.approx(0.2 / 0.9, rel=0.05)
    assert r["value"]["rot_deg"] == pytest.approx(-160.0, abs=3.0)
    assert r["settings"]["radius_law_from"] == "this run"
    assert all(c["probe_off_object_nm"] < 6.0 < c["uncompensated_nm"] for c in r["data"]["closure"])
    shared["probe_rig"].restore(ctx, "test")
    tr.close()
    for c in ("spot", "intensity", "c2_aperture", "beam_shift", "image_shift", "magnification", "projector_mode"):
        assert col.st[c] == col.entry[c], c


def test_diffraction_scale_and_shift_on_the_simulated_column(tmp_path):
    col = FakeColumn()
    ctx, tr = _ctx(col, tmp_path)
    r = pr.measure_diffraction_scale(ctx, _params("diffraction_scale"), {})
    assert r["ok"] and r["n"] == 2
    assert r["value"] == pytest.approx(col.W_TRUE, rel=0.01)                 # not the nominal 20 mm of the frames
    assert r["data"]["ratio_to_metadata_mean"] == pytest.approx(col.W_TRUE / col.W_NOMINAL, rel=0.01)
    r = pr.measure_diffraction_shift(ctx, _params("diffraction_shift"), {})
    assert r["ok"] and r["n"] == 2
    # the tool reads displacements with the pixel size the frames carry (nominal), as the stages do
    expect = col.S * col.W_NOMINAL / col.W_TRUE
    assert np.allclose(r["value"]["matrix_mm_per_nm"], expect, atol=6e-5)
    assert r["data"]["mm_per_nm_spread_rel"] < 0.03 < r["data"]["mrad_per_nm_spread_rel"]
    tr.close()
    for c in ("projector_mode", "spot", "intensity", "c2_aperture", "beam_tilt", "image_shift", "beam_stop"):
        assert col.st[c] == col.entry[c], c


def test_drift_decay_on_the_simulated_column(tmp_path):
    col = FakeColumn()
    ctx, tr = _ctx(col, tmp_path)
    r = pr.measure_drift(ctx, _params("drift"), {})
    tr.close()
    assert r["ok"] and len(r["data"]["series"]) == 2
    assert r["n"] >= 1 and r["value"] == pytest.approx(col.TAU, rel=0.5), r["note"]
    assert col.st["stage_alpha"] == pytest.approx(col.entry["stage_alpha"]) and col.st["magnification"] == col.entry["magnification"]
    assert col.st["defocus"] == pytest.approx(0.0)


def test_runner_writes_results_and_survives_a_failing_procedure(tmp_path, monkeypatch):
    col = FakeColumn()
    monkeypatch.setitem(pr.PROCEDURES, "drift", lambda ctx, P, shared: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(runner, "PROCEDURES", pr.PROCEDURES)
    fast = {k: dict(v, **FAST.get(k, {})) if k in pr.PROCEDURES else v for k, v in yaml_params().items()}
    monkeypatch.setattr(runner, "load_params", lambda path=None: fast)
    res = runner.run_calibration(lambda cfg, tr: col, tmp_path, which=["drift", "diffraction_scale"], prelude=False)
    assert res["results"]["drift"]["ok"] is False and "boom" in res["results"]["drift"]["note"]
    assert res["results"]["diffraction_scale"]["ok"] is True
    assert (tmp_path / "calibration.json").is_file() and "screen_width_mm" in (tmp_path / "calibration.md").read_text()
    assert col.st["projector_mode"] == "imaging"


def yaml_params():
    import yaml
    return yaml.safe_load((ROOT / "emloop" / "configs" / "calibrate.yaml").read_text())


def test_procedures_and_settings_agree():
    P = yaml_params()
    assert set(P["order"]) == set(pr.PROCEDURES)
    assert all(isinstance(P[n], dict) for n in pr.PROCEDURES)
