"""Diffraction origin and beam-tilt null (opt-in stage diff_origin): eye, solver and stage, offline.

The stage runs against a simulated column that implements the physics the method relies on: the transmitted beam
sits at (p0 + S ishift) / L + tau0 + T beam_tilt on the screen camera. Recorded frames of the reference solution are
used for the eye only, and skipped when the directory is absent."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from emloop.core.belief import Belief
from emloop.core.config import load_config
from emloop.core.interfaces import Budget, StageContext
from emloop.core.types import Frame, FrameView, Sampling
from emloop.eyes import direct_beam as dbe
from emloop.solvers import diffraction_origin as dos
from emloop.stages import diff_origin
from emloop.supervisor import CONFIGS, load_pipeline

CFG = load_config(CONFIGS / "instruments" / "edmore_talos_300kv.yaml")
REF = Path(os.environ.get("EMLOOP_REFDATA", "/home/user/refdata/ext-autozone_r0"))


class Tracer:
    def __init__(self):
        self.est, self.notes = {}, []

    def estimate(self, name, value, sigma=None, **k):
        self.est.setdefault(name, []).append((value, sigma, k))

    def note(self, msg, **k):
        self.notes.append(msg)

    def __getattr__(self, name):
        return lambda *a, **k: None


def disc(n, px, pos_mrad, peak=3000.0, sigma_mrad=0.45, bg=8.0, noise=2.0, seed=0, extra=()):
    """Screen-camera frame: Gaussian disc at pos_mrad (detector mrad, y up) on a round screen."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2.0
    X, Y = (xx - c) * px, -(yy - c) * px
    img = np.full((n, n), bg)
    for p, a in [(pos_mrad, peak)] + list(extra):
        img += a * np.exp(-((X - p[0]) ** 2 + (Y - p[1]) ** 2) / (2 * sigma_mrad ** 2))
    img = np.where(np.hypot(X, Y) <= c * px, img, bg) + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 65535)


# ---------------------------------------------------------------------------------------------------------- eye
@pytest.mark.parametrize("pos", [(0.0, 0.0), (0.031, -0.047), (2.47, -15.45), (-9.3, 6.1)])
def test_eye_centroid_subpixel(pos):
    px = 20.0 / (0.295 * 512)
    d = dbe.observe_direct_beam(disc(512, px, pos), px, saturation_counts=65535)
    assert d["valid"]
    err = np.hypot(*(d["position_mrad"] - np.array(pos))) / px
    sig = np.sqrt(np.diag(d["cov"])) / px
    assert err < 0.05 and np.all(sig < 0.1) and np.all(sig > 0.0)
    assert d["quality"]["saturated_px"] == 0


def test_eye_saturated_disc_still_centred_and_flagged():
    px = 20.0 / (0.295 * 512)
    pos = (1.234, -0.777)
    d = dbe.observe_direct_beam(disc(512, px, pos, peak=4e5), px, saturation_counts=65535)
    assert d["valid"] and d["quality"]["saturated_px"] > 20
    assert np.hypot(*(d["position_mrad"] - np.array(pos))) / px < 0.1
    clean = dbe.observe_direct_beam(disc(512, px, pos), px, saturation_counts=65535)
    assert d["cov"][0, 0] > clean["cov"][0, 0]                    # saturation widens the stated uncertainty


def test_eye_expected_position_ignores_a_brighter_spot_elsewhere():
    px = 20.0 / (0.295 * 512)
    img = disc(512, px, (0.2, -0.1), peak=800.0, extra=[((6.0, 3.0), 5000.0)])
    free = dbe.observe_direct_beam(img, px)
    near = dbe.observe_direct_beam(img, px, expected_mrad=(0.0, 0.0), search_radius_mrad=1.4)
    assert np.hypot(*(free["position_mrad"] - np.array([6.0, 3.0]))) < 0.05        # brightest disc
    assert near["valid"] and np.hypot(*(near["position_mrad"] - np.array([0.2, -0.1]))) < 0.02
    cand = dbe.beam_candidates(img, px)
    assert len(cand) == 2 and cand[0, 2] == pytest.approx(1.0) and 0.1 < cand[1, 2] < 0.3


def test_eye_invalid_without_beam_or_at_the_edge():
    px = 20.0 / (0.295 * 512)
    empty = np.random.default_rng(1).normal(8, 2, (512, 512)).clip(0)
    assert not dbe.observe_direct_beam(empty, px)["valid"]
    assert not dbe.observe_direct_beam(empty, px, expected_mrad=(0, 0))["valid"]
    edge = dbe.observe_direct_beam(disc(512, px, (33.0, 0.0)), px)            # weight circle cut by the screen edge
    assert not edge["valid"] and edge["quality"]["edge_margin_mrad"] < 0
    assert not dbe.observe_direct_beam(disc(64, float("nan"), (0, 0)), float("nan"))["valid"]


def test_eye_protocol_wrapper_and_candidates():
    px = 0.13
    v = FrameView("f", disc(256, px, (1.0, 2.0)), Sampling("diffraction", px))
    out = dbe.DirectBeamEye().observe([v], hints={"candidates": 5, "saturation_counts": 65535})
    assert out[0].quantity == "direct_beam_position" and out[0].unit == "mrad" and out[0].frame == "detector"
    assert out[0].valid and np.allclose(out[0].value, (1.0, 2.0), atol=0.01)
    assert out[1].quantity == "spot_list" and np.asarray(out[1].value).shape == (1, 3)


@pytest.mark.skipif(not REF.is_dir(), reason="recorded reference frames not present")
def test_eye_on_recorded_frames():
    """Recorded after the reference solution centred the beam: it must sit on the frame centre ((n-1)/2), in the
    0.025 s check frame and in the saturated 2 s pattern alike."""
    px = 20.0 / (0.295 * 512)
    n = 0
    for d in sorted(REF.glob("*_s201")):
        for name, kw in (("probe/direct-1-0.npy", {"expected_mrad": (0.0, 0.0)}), ("series/0.npy", {})):
            f = d / name
            if not f.is_file():
                continue
            o = dbe.observe_direct_beam(np.load(f), px, saturation_counts=65535, **kw)
            assert o["valid"], (d.name, name)
            assert np.hypot(*o["position_mrad"]) / px < 0.03, (d.name, name, o["position_mrad"] / px)
            n += 1
    assert n >= 2


# ---------------------------------------------------------------------------------------------------------- solver
LENGTHS = [0.235, 0.59, 0.295]


def centres(p, tau, lengths=LENGTHS, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([np.asarray(p) / L + np.asarray(tau) for L in lengths]) + rng.normal(0, noise, (len(lengths), 2))


def test_fit_recovers_tilt_and_offset():
    p, tau = (1.09, -4.54), (-2.16, 3.86)
    fit = dos.fit_origin(LENGTHS, centres(p, tau))
    assert np.allclose(fit.p_mm, p, atol=1e-9) and np.allclose(fit.tau_mrad, tau, atol=1e-9)
    assert fit.max_residual_mrad < 1e-9
    assert np.allclose(fit.origin_mrad(0.295), np.array(p) / 0.295 + tau)
    errs = []
    for s in range(40):                                           # noise: unbiased, and the stated sigma covers it
        f = dos.fit_origin(LENGTHS, centres(p, tau, noise=0.005, seed=s), [0.005] * 3)
        errs.append((f.tau_mrad - tau) / f.sigma_tau_mrad)
    errs = np.array(errs)
    assert abs(errs.mean()) < 0.5 and 0.5 < errs.std() < 1.6


def test_fit_needs_two_lengths():
    with pytest.raises(ValueError):
        dos.fit_origin([0.295, 0.295], [[1, 1], [1, 1]])


@pytest.mark.skipif(not REF.is_dir(), reason="recorded reference data not present")
def test_fit_on_recorded_centres():
    """Beam positions the reference solution recorded at three camera lengths: the line fit must reproduce the
    beam-tilt setting it then applied (-tau), with residuals far below the 0.025 mrad gate."""
    n = 0
    for f in sorted(REF.glob("*_s201/prealignment.json")):
        p = json.loads(f.read_text())
        fit = dos.fit_origin(p["lengths_m"], p["centres_mrad"])
        assert np.allclose(-fit.tau_mrad, p["tilt_setting_mrad"], atol=2e-3), f
        assert fit.max_residual_mrad < 0.005
        assert dos.assess(fit, 10.0 / np.array(p["lengths_m"]))["decision"] == "accept"
        n += 1
    assert n >= 1


def test_assess_decisions():
    R = 10.0 / np.array(LENGTHS)                                   # 20 mm screen
    ok = dos.fit_origin(LENGTHS, centres((1.0, -2.0), (2.0, -3.0)))
    assert dos.assess(ok, R)["decision"] == "accept"
    c = centres((1.0, -2.0), (2.0, -3.0))
    c[2] += (0.1, 0.0)                                             # (three lengths, two unknowns: a residual shows
    assert dos.assess(dos.fit_origin(LENGTHS, c), R)["decision"] == "extend"    # only part of a frame's error)
    c[2] += (0.9, 0.0)                                             # one frame saw another disc
    a = dos.assess(dos.fit_origin(LENGTHS, c), R)
    assert a["decision"] == "reject" and "residual" in a["reasons"][0]
    assert dos.assess(dos.fit_origin(LENGTHS, centres((0.5, 0.5), (9.0, 0.0))), R)["decision"] == "reject"
    near_edge = dos.fit_origin(LENGTHS, centres((9.3, 0.0), (0.5, 0.0)))
    a = dos.assess(near_edge, R)
    assert a["decision"] == "extend" and a["margin_mm"] < 0.2


def test_consensus_finds_the_beam_among_brighter_spots():
    L = [0.235, 0.59, 0.295, 0.73, 0.38]
    p, tau = np.array([1.5, -3.0]), np.array([2.0, 1.0])
    cand = []
    for k, Lk in enumerate(L):
        beam = p / Lk + tau
        rows = [[beam[0], beam[1], 1.0 if k not in (1, 3) else 0.6]]
        if k in (1, 3):                                            # a diffracted spot outshines the beam in two frames
            rows.insert(0, [beam[0] + 6.8, beam[1] - 1.0, 1.0])
        rows.append([beam[0] - 3.0 * k, beam[1] + 4.0, 0.2])       # unrelated weak disc
        cand.append(np.array(rows))
    brightest = [c[0, :2] for c in cand]
    assert dos.assess(dos.fit_origin(L, brightest))["decision"] == "reject"
    fit, info = dos.consensus_fit(L, cand)
    assert fit is not None and fit.method == "consensus"
    assert np.allclose(fit.p_mm, p, atol=1e-6) and np.allclose(fit.tau_mrad, tau, atol=1e-6)
    none, info = dos.consensus_fit(L[:3], cand[:3])               # three frames cannot carry a consensus
    assert none is None and info["n_lines"] == 0


def test_correction_nulls_the_forward_model_and_reports_expected_residual():
    p, tau = np.array([1.09, -4.54]), np.array([-2.16, 3.86])
    T = np.array([[1.0, 0.0], [0.0, 1.0]])
    S = np.array([[0.004, 0.0], [0.0, 0.004]])
    fit = dos.fit_origin(LENGTHS, centres(p, tau, noise=0.003, seed=3), [0.003] * 3)
    bt0, ds0 = np.array([0.4, -0.2]), np.array([30.0, -10.0])
    c = dos.propose_correction(fit, bt0, ds0, T, S)
    assert np.allclose(tau + T @ c.d_tilt_mrad, 0.0, atol=0.03)
    assert np.allclose(p + S @ c.d_shift_nm, 0.0, atol=0.03)
    assert np.allclose(c.beam_tilt_mrad, bt0 - tau, atol=0.03)      # beam tilt -= tau
    assert np.allclose(c.diffraction_shift_nm, ds0 - 250.0 * p, atol=8.0)   # 250 nm per mm
    assert 0.0 < c.expected_tau_sigma_mrad < 0.2 and 0.0 < c.expected_p_sigma_mm < 0.6 and not c.clipped
    big = dos.propose_correction(fit, bt0, ds0, T, S, max_tilt_step_mrad=1.0, max_shift_step_nm=100.0)
    assert big.clipped and np.hypot(*big.d_tilt_mrad) == pytest.approx(1.0)
    assert np.hypot(*big.d_shift_nm) == pytest.approx(100.0)
    tilt_only = dos.propose_correction(fit, bt0, ds0, T, None)
    assert np.allclose(tilt_only.d_shift_nm, 0.0)


def test_realised_response_scale_rotation_and_wrong_sign():
    M = np.eye(2) * 0.004
    a = np.radians(12.0)
    true = 0.8 * 0.004 * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    step = np.array([300.0, -900.0])
    Mn, gain, rot = dos.realised_response(M, step, true @ step, min_applied=100.0)
    assert np.allclose(Mn, true) and gain == pytest.approx(0.8) and rot == pytest.approx(12.0)
    Mn, gain, rot = dos.realised_response(M, step, -M @ step)      # wrong sign in the configuration
    assert np.allclose(Mn, -M) and abs(abs(rot) - 180.0) < 1e-6
    assert dos.realised_response(M, [10.0, 0.0], [0.04, 0.0], min_applied=100.0)[0] is None     # step too small
    assert dos.realised_response(M, step, 10.0 * M @ step)[0] is None                           # not the same beam


def test_verify_criteria():
    fit = dos.fit_origin(LENGTHS, centres((0.01, 0.0), (0.02, 0.0)))
    v = dos.verify(fit, 0.295, 20.0 / (0.295 * 512))
    assert v["ok"] and v["tau_mrad"] == pytest.approx(0.02) and v["centre_px"] < 1.0
    bad = dos.verify(dos.fit_origin(LENGTHS, centres((0.2, 0.0), (0.02, 0.0))), 0.295, 20.0 / (0.295 * 512))
    assert not bad["ok"] and bad["criteria"]["residual_tilt_mrad"][2] and not bad["criteria"]["beam_from_centre_px"][2]


# ---------------------------------------------------------------------------------------------------------- stage
class FakeDiffColumn:
    """Simulated column. Truth: tau0 [mrad], p0 [mm], T (beam direction per deflector mrad), S (mm per nm of
    diffraction shift). One image-shift register for imaging and diffraction."""
    AVAILABLE_CL = (0.115, 0.235, 0.295, 0.38, 0.59, 0.73, 1.15)

    def __init__(self, tau0=(-2.16, 3.86), p0=(1.09, -4.54), T=None, S=None, peak_per_s=1.2e5, beam=True,
                 pixel_known=True, decoy=None):
        self.config = CFG
        self.tau0, self.p0 = np.array(tau0, float), np.array(p0, float)
        self.T = np.eye(2) if T is None else np.array(T, float)
        self.S = np.eye(2) * 0.004 if S is None else np.array(S, float)
        self.peak_per_s, self.beam, self.pixel_known, self.decoy = peak_per_s, beam, pixel_known, decoy
        self.s = {"projector_mode": "imaging", "magnification": 9500.0, "spot": 3, "intensity": 0.75,
                  "c2_aperture": 150, "beam_shift": (0.0, 0.0), "beam_tilt": (0.0, 0.0), "image_shift": (0.0, 0.0),
                  "beam_stop": "retracted", "camera_length": 0.33}
        self.start = dict(self.s)
        self.frames, self.log = [], []

    def read(self, c):
        return self.s[c]

    def apply(self, a):
        v = a.target
        if a.control == "camera_length":
            assert self.s["projector_mode"] == "diffraction", "camera length is set in diffraction mode only"
            v = min(self.AVAILABLE_CL, key=lambda x: abs(x - float(v)))
        self.s[a.control] = v
        self.log.append((a.control, v))
        return {a.control: v}

    def beam_mrad(self):
        L = self.s["camera_length"]
        return (self.p0 + self.S @ (np.array(self.s["image_shift"]) * 1e9)) / L + self.tau0 \
            + self.T @ (np.array(self.s["beam_tilt"]) * 1e3)

    def acquire(self, req):
        assert req.detector == "flucam", "diffraction frames go to the screen camera only"
        assert self.s["projector_mode"] == "diffraction" and self.s["beam_stop"] == "retracted"
        n, L = req.size_px, self.s["camera_length"]
        px = 20.0 / (L * n)
        c = self.beam_mrad()
        extra = []
        if self.decoy and len(self.frames) in self.decoy["frames"]:
            extra = [(c + np.array(self.decoy["g"]), self.decoy["rel"] * self.peak_per_s * req.exposure_s)]
        img = disc(n, px, c, peak=self.peak_per_s * req.exposure_s if self.beam else 0.0, seed=len(self.frames),
                   extra=extra)
        self.frames.append((L, req.exposure_s, c))
        samp = Sampling("diffraction", px if self.pixel_known else float("nan"))
        return Frame(Frame.make_id(img, float(len(self.frames))), img, samp, (0.0, 0.0), req.detector, req.purpose, {})


def run_stage(col, tmp_path, **params):
    tr = Tracer()
    ctx = StageContext(col, Belief(), {}, {}, tr, None, Budget(), str(tmp_path), params=params)
    return diff_origin.DiffOriginStage().run(ctx), ctx.belief, tr


def assert_imaging_restored(col, beam_tilt_kept: bool):
    for c in ("projector_mode", "spot", "intensity", "c2_aperture", "beam_shift", "image_shift", "beam_stop"):
        assert col.s[c] == col.start[c], c
    assert (col.s["beam_tilt"] != col.start["beam_tilt"]) == beam_tilt_kept


def test_stage_nulls_tilt_and_centres_pattern(tmp_path):
    col = FakeDiffColumn()
    res, b, tr = run_stage(col, tmp_path)
    assert res.status == "ok", res.note
    assert res.cost.frames["flucam"] == 6 and res.outcome["rounds"] == 1          # 3 measure + 3 verify
    assert np.allclose(np.array(col.s["beam_tilt"]) * 1e3, -col.tau0, atol=0.02)   # deflector = -tau
    assert_imaging_restored(col, beam_tilt_kept=True)
    assert res.criteria["residual_tilt_mrad"][0] < 0.1 and res.criteria["beam_from_centre_px"][0] < 1.0
    # belief: residual tilt with sigma (the key S4 writes), pattern origin, settings for later diffraction stages
    assert np.all(np.abs(b.get("beam_tilt_residual_mrad")) < 0.05) and np.all(b.sigma("beam_tilt_residual_mrad") >= 0.02)
    assert np.all(np.abs(b.get("pattern_origin_mrad")) < 0.1)
    n = b.notes["diff_origin"]
    assert np.allclose(n["diffraction_shift_nm"], -250.0 * col.p0, atol=15.0)
    assert np.allclose(n["initial_tau_mrad"], col.tau0, atol=0.02) and np.allclose(n["initial_p_mm"], col.p0, atol=0.02)
    assert np.allclose(b.notes["beam_tilt_null_mrad"], -col.tau0, atol=0.02)
    # with the stored diffraction shift applied, the true beam is on the centre at the working camera length
    col.s.update(projector_mode="diffraction", camera_length=0.295,
                 image_shift=tuple(np.array(n["diffraction_shift_nm"]) * 1e-9))
    assert np.hypot(*col.beam_mrad()) / n["mrad_per_px"] < 1.0
    assert "diffraction_origin_fit" in tr.est and "beam_tilt_residual_mrad" in tr.est


def test_stage_learns_wrong_responses_on_the_spot(tmp_path):
    a, r = np.radians(10.0), np.radians(3.0)
    S = 0.8 * 0.004 * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    T = 1.05 * np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    col = FakeDiffColumn(S=S, T=T)
    res, b, tr = run_stage(col, tmp_path)
    assert res.status == "ok", res.note
    assert res.outcome["rounds"] == 2 and res.cost.frames["flucam"] == 9
    n = b.notes["diff_origin"]
    assert n["responses"] == {"beam_tilt": "measured_on_spot", "diffraction_shift": "measured_on_spot"}
    assert np.allclose(n["S_mm_per_nm"], S, atol=2e-4) and np.allclose(n["T"], T, atol=0.02)
    assert np.hypot(*(col.tau0 + col.T @ (np.array(col.s["beam_tilt"]) * 1e3))) < 0.1      # true residual tilt
    assert_imaging_restored(col, beam_tilt_kept=True)


def test_stage_recovers_from_wrong_sign_of_the_projector_response(tmp_path):
    col = FakeDiffColumn(S=-np.eye(2) * 0.004, p0=(0.6, -1.2))
    res, b, tr = run_stage(col, tmp_path)
    assert res.status == "ok", res.note
    assert res.outcome["rounds"] == 2
    assert np.allclose(b.notes["diff_origin"]["S_mm_per_nm"], col.S, atol=2e-4)
    used = [k for v, s, k in tr.est["diffraction_shift_response_realised"]]
    assert abs(abs(used[0]["rotation_deg"]) - 180.0) < 3.0 and used[0]["used"]


def test_stage_fails_without_beam_and_leaves_instrument_as_found(tmp_path):
    col = FakeDiffColumn(beam=False)
    res, b, tr = run_stage(col, tmp_path)
    assert res.status == "failed" and "transmitted beam" in res.note
    assert_imaging_restored(col, beam_tilt_kept=False)
    assert col.s == dict(col.start, camera_length=col.s["camera_length"])
    assert not b.has("beam_tilt_residual_mrad") and "diff_origin" not in b.notes


def test_stage_failed_null_is_undone(tmp_path):
    """A deflector that does not act: the null cannot be reached; beam tilt and diffraction shift go back."""
    col = FakeDiffColumn(T=np.zeros((2, 2)))
    res, b, tr = run_stage(col, tmp_path, max_rounds=2)
    assert res.status == "failed" and not res.criteria["residual_tilt_mrad"][2]
    assert_imaging_restored(col, beam_tilt_kept=False)
    assert not b.has("beam_tilt_residual_mrad")


def test_stage_shortens_exposure_when_saturated(tmp_path):
    col = FakeDiffColumn(peak_per_s=8e6)                           # 2e5 counts at 0.025 s: saturated
    res, b, tr = run_stage(col, tmp_path)
    assert res.status == "ok", res.note
    assert min(e for _, e, _ in col.frames) < 0.025 and res.cost.frames["flucam"] <= 8
    assert np.allclose(np.array(col.s["beam_tilt"]) * 1e3, -col.tau0, atol=0.03)


def test_stage_measures_projector_response_with_a_probe_step(tmp_path):
    a = np.radians(-20.0)
    S = 0.0025 * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    col = FakeDiffColumn(S=S)
    res, b, tr = run_stage(col, tmp_path, projector_response="measure")
    assert res.status == "ok", res.note
    assert res.outcome["rounds"] == 1 and res.cost.frames["flucam"] == 7           # one probe frame
    assert np.allclose(b.notes["diff_origin"]["S_mm_per_nm"], S, atol=2e-4)
    assert_imaging_restored(col, beam_tilt_kept=True)


def test_stage_uses_configured_screen_width_when_frames_carry_no_pixel_size(tmp_path):
    col = FakeDiffColumn(pixel_known=False)
    res, b, tr = run_stage(col, tmp_path)
    assert res.status == "ok", res.note
    assert any("configured screen width" in m for m in tr.notes)
    assert np.allclose(np.array(col.s["beam_tilt"]) * 1e3, -col.tau0, atol=0.02)


def test_stage_consensus_when_a_reflection_outshines_the_beam(tmp_path):
    """A diffracted spot brighter than the transmitted beam in two of the first frames: the line through the
    brightest discs is rejected, the extra camera lengths are taken and the consensus finds the beam."""
    col = FakeDiffColumn(tau0=(1.0, -0.8), p0=(0.5, -0.9), decoy={"frames": (0, 2), "g": (6.8, -1.0), "rel": 2.5})
    res, b, tr = run_stage(col, tmp_path)
    assert res.status in ("ok", "degraded"), res.note
    assert any("consensus" in m for m in tr.notes)
    assert np.allclose(np.array(col.s["beam_tilt"]) * 1e3, -col.tau0, atol=0.03)
    assert np.allclose(b.notes["diff_origin"]["initial_tau_mrad"], col.tau0, atol=0.03)


def test_stage_tilt_only_reports_the_pattern_offset(tmp_path):
    col = FakeDiffColumn(p0=(1.0, -2.0))
    res, b, tr = run_stage(col, tmp_path, correct_projector=False, max_rounds=1)
    assert res.status == "degraded"                               # tilt nulled, pattern not centred
    assert res.criteria["residual_tilt_mrad"][2] and not res.criteria["beam_from_centre_px"][2]
    assert np.allclose(b.get("pattern_origin_mrad"), np.array(col.p0) / 0.295, atol=0.05)
    assert col.s["image_shift"] == (0.0, 0.0)


# ---------------------------------------------------------------------------------------------------------- config
def test_config_block_matches_stage_defaults_and_is_labelled():
    pipe = load_pipeline()
    block = pipe["opt_in"]["diff_origin"]["params"]
    assert set(block) == set(diff_origin.DEFAULTS)
    assert all(block[k] == diff_origin.DEFAULTS[k] for k in block)
    r = CFG.response("image_shift", "direct_beam_screen_position")
    assert r.status == "calibrated" and "measured through the API" in r.provenance and "external" not in r.provenance
    fd = CFG.sampling_tables["flucam_diffraction"]
    assert fd["status"] == "calibrated" and "measured through the API" in fd["provenance"]


def test_switch_inserts_stage_and_default_pipeline_is_unchanged(monkeypatch):
    monkeypatch.setenv("EMLOOP_ORIENTATION", "bayes_rock")   # the switches alone (the default route sets them)
    for v in ("EMLOOP_DIFF_ORIGIN", "EMLOOP_HEIGHT"):
        monkeypatch.delenv(v, raising=False)
    base = [(s["name"], s["stage"]) for s in load_pipeline()["stages"]]
    assert [n for n, _ in base] == ["S0_reset", "S1_height", "S2_survey", "S3_centre", "S4_beam_tilt",
                                    "S5_diff_setup", "S6_orientation", "S6b_scorer_offset", "S7_focus", "S8_hrtem"]
    monkeypatch.setenv("EMLOOP_DIFF_ORIGIN", "off")
    assert [(s["name"], s["stage"]) for s in load_pipeline()["stages"]] == base
    monkeypatch.setenv("EMLOOP_DIFF_ORIGIN", "on")
    on = load_pipeline()
    names = [s["name"] for s in on["stages"]]
    assert names[:3] == ["S0_reset", "S0b_diff_origin", "S1_height"] and len(names) == len(base) + 1
    assert dict(base)["S4_beam_tilt"] == next(s["stage"] for s in on["stages"] if s["name"] == "S4_beam_tilt")
    assert on["opt_in_applied"] == {"diff_origin": "on"}
    monkeypatch.setenv("EMLOOP_DIFF_ORIGIN", "only")
    only = {s["name"]: s["stage"] for s in load_pipeline()["stages"]}
    assert only["S0b_diff_origin"] == "diff_origin" and only["S4_beam_tilt"] == "skip"
    monkeypatch.setenv("EMLOOP_DIFF_ORIGIN", "nonsense")
    with pytest.raises(ValueError):
        load_pipeline()
