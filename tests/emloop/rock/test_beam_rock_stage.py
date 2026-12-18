"""Beam-rocking route offline: the opt-in pipeline hook, and the stage end to end on a physical fake column
(disc that walks with beam tilt and changes size with the condenser; patterns from the forward model; a stage that
really rotates the crystal)."""
import math

import numpy as np
import pytest

from emloop.core.belief import Belief
from emloop.core.config import load_config
from emloop.core.interfaces import Budget, StageContext
from emloop.core.types import Frame, Sampling
from emloop.stages import beam_rock
from emloop.supervisor import CONFIGS, load_pipeline

from . import synth

CFG = load_config(CONFIGS / "instruments" / "edmore_talos_300kv.yaml")


class Tracer:
    def __init__(self):
        self.est = {}

    def estimate(self, name, value, sigma=None, **k):
        self.est.setdefault(name, []).append((value, k))

    def __getattr__(self, name):
        return lambda *a, **k: None


class FakeRockColumn:
    """Imaging: an astigmatic beam: semi-axes sqrt(w0^2 + k^2 (I - Ic -+ |A|)^2) along / across the direction arg(A)/2,
    A = A0 + 0.04 * stigmator (line foci at Ic +- |A|); centre = offset0 + J beam_shift + W tilt.
    Diffraction: forward-model pattern of the crystal at the stage tilt and beam tilt; reflections only while the
    beam is on the particle (at the view centre); pattern walk ``walk`` per unit tilt; circular screen."""

    def __init__(self, u=(14.0, -9.0), W=((85.0, -30.0), (20.0, 110.0)), walk=1.0, offset0=(140.0, -90.0),
                 astig=(0.008, -0.006), t_nm=12.0):
        self.config = CFG
        self.t_nm = t_nm
        self.s = {"projector_mode": "imaging", "magnification": 150000.0, "spot": 3, "intensity": 0.6,
                  "beam_shift": (0.0, 0.0), "beam_tilt": (1.2e-3, -0.7e-3), "image_shift": (0.0, 0.0),
                  "beam_stop": "retracted", "stage_alpha": 0.0, "stage_beta": 0.0, "c2_aperture": 150,
                  "camera_length": 0.38, "condenser_stigmator": (0.01, -0.02)}
        self.t_entry = np.array(self.s["beam_tilt"])
        self.R = synth.crystal(u)
        self.W, self.walk, self.offset0 = np.array(W), walk, np.array(offset0)
        self.A0 = np.array(astig) - 0.04 * np.array(self.s["condenser_stigmator"])
        self.J = np.array([[1.0e9, 0.08e9], [-0.05e9, 0.97e9]])
        self.detectors, self.max_off_particle, self.radii = [], 0.0, []

    def read(self, c):
        return self.s[c]

    def apply(self, a):
        self.s[a.control] = a.target

    def _beam(self):
        d = (np.array(self.s["beam_tilt"]) - self.t_entry) * 1e3
        c = self.offset0 + self.J @ np.array(self.s["beam_shift"]) + self.W @ d
        A = self.A0 + 0.04 * np.array(self.s["condenser_stigmator"])
        dI, k, w0 = float(self.s["intensity"]) - 0.4712, 9000.0, 6.0
        a1 = math.sqrt(w0 ** 2 + (k * (dI - np.hypot(*A))) ** 2)
        a2 = math.sqrt(w0 ** 2 + (k * (dI + np.hypot(*A))) ** 2)
        return c, a1, a2, 0.5 * math.atan2(A[1], A[0])

    def acquire(self, req):
        self.detectors.append(req.detector)
        n = req.size_px
        yy, xx = np.mgrid[:n, :n]
        c, a1, a2, phi = self._beam()
        r = math.sqrt(a1 * a2)
        if self.s["projector_mode"] == "imaging":
            nmpp = 1000.0 * 59000.0 / float(self.s["magnification"]) / n
            X, Y = (xx - (n - 1) / 2) * nmpp - c[0], -(yy - (n - 1) / 2) * nmpp - c[1]
            U, V = X * math.cos(phi) + Y * math.sin(phi), -X * math.sin(phi) + Y * math.cos(phi)
            img = 3000.0 * ((U / a1) ** 2 + (V / a2) ** 2 < 1.0) + 1.0
            return Frame(Frame.make_id(img, (0.0, 0.0)), img, Sampling("image", nmpp, wavelength_nm=synth.LAM),
                         (0.0, 0.0), req.detector, req.purpose, {})
        self.radii.append((a1, a2))
        d = (np.array(self.s["beam_tilt"]) - self.t_entry) * 1e3
        on = np.hypot(*c) < r                                           # particle at the view centre
        self.max_off_particle = max(self.max_off_particle, float(np.hypot(*c)))
        a, b = math.degrees(self.s["stage_alpha"]), math.degrees(self.s["stage_beta"])
        Rb = synth.dm.stage_rotation(a, b) @ self.R
        img = synth.render(Rb, [d], n=n, px=0.3255, walk=self.walk, t_nm=self.t_nm, total=4e6 if on else 0.0, static=(), seed=len(self.detectors),
                           beam_peak=5e4 * req.exposure_s / 0.05)[0]
        return Frame(Frame.make_id(img, (0.0, 0.0)), np.clip(img, 0, 65535), Sampling("diffraction", 0.3255, wavelength_nm=synth.LAM),
                     (0.0, 0.0), req.detector, req.purpose, {})

    def zone_angle_mrad(self):
        a, b = math.degrees(self.s["stage_alpha"]), math.degrees(self.s["stage_beta"])
        v = synth.dm.stage_rotation(a, b) @ self.R @ np.array([0.0, 0.0, 1.0])
        return math.acos(min(1.0, abs(v[2]))) * 1e3


def run_stage(col, **params):
    st = beam_rock.BeamRockStage()
    st._recentre = lambda ctx, why: np.zeros(2)                         # S3's loop is tested elsewhere
    tr = Tracer()
    P = dict({"phase_library": ["MgO"], "recentre_before": False}, **params)
    ctx = StageContext(instrument=col, belief=Belief(), eyes={}, solvers={}, tracer=tr, priors=None, budget=Budget(),
                       out_dir="/nonexistent", params=P)
    return st.run(ctx), ctx, tr


def test_route_is_opt_in_and_leaves_the_default_untouched(monkeypatch):
    monkeypatch.setenv("EMLOOP_ORIENTATION", "default")
    base = {s["name"]: s for s in load_pipeline()["stages"]}
    assert base["S6_orientation"]["stage"] == "orientation" and base["S5_diff_setup"]["stage"] == "diff_setup"
    monkeypatch.setenv("EMLOOP_ORIENTATION", "beam_rock")
    pipe = load_pipeline()
    st = {s["name"]: s for s in pipe["stages"]}
    assert st["S6_orientation"]["stage"] == "beam_rock" and st["S5_diff_setup"]["stage"] == "skip"
    assert st["S6_orientation"]["params"]["phase_library"] == base["S6_orientation"]["params"]["phase_library"]
    assert st["S6_orientation"]["params"]["rings"][0] == {"n": 16, "tilt_mrad": 30.0}
    assert all(r.get("stage") != "S5_diff_setup" for r in st["S6_orientation"]["requires"])
    for name in base:
        if name not in ("S5_diff_setup", "S6_orientation"):
            assert st[name] == base[name]
    monkeypatch.setenv("EMLOOP_ORIENTATION", "nonsense")
    with pytest.raises(ValueError):
        load_pipeline()


def test_refine_route_keeps_the_default_capture_and_raises_the_frame_budget(monkeypatch):
    monkeypatch.setenv("EMLOOP_ORIENTATION", "default")
    base = load_pipeline()
    monkeypatch.setenv("EMLOOP_ORIENTATION", "beam_rock_refine")
    pipe = load_pipeline()
    st = {s["name"]: s for s in pipe["stages"]}
    assert st["S6_orientation"]["stage"] == "orientation" and st["S5_diff_setup"]["stage"] == "diff_setup"
    assert st["S6b_scorer_offset"]["stage"] == "beam_rock" and st["S6b_scorer_offset"]["params"]["phase_library"]
    assert pipe["run_budget"]["max_frames"] > base["run_budget"]["max_frames"]
    assert pipe["run_budget"]["max_wall_s"] == base["run_budget"]["max_wall_s"]


def test_stage_parameters_cover_the_pipeline_route():
    over = load_pipeline()["orientation_routes"]["beam_rock"]["S6_orientation"]["params"]
    assert set(over) <= set(beam_rock.DEFAULTS), set(over) - set(beam_rock.DEFAULTS)


def test_full_route_reaches_the_zone_and_restores_the_state():
    col = FakeRockColumn()
    entry = dict(col.s)
    assert col.zone_angle_mrad() > 15.0
    res, ctx, tr = run_stage(col)
    assert res.status == "ok", res.note
    assert col.zone_angle_mrad() < 1.0
    assert set(col.detectors) == {"flucam"}                             # screen camera only
    rep = ctx.belief.notes["beam_rock"]
    assert rep["pivot"]["ok"] and rep["pivot"]["residual_nm"] <= 5.0
    assert np.allclose(rep["pivot"]["uncompensated_nm_per_mrad"], col.W, atol=0.5)       # response measured on the spot
    assert col.max_off_particle < 6.0                                    # the disc stayed on the particle while rocking
    assert abs(rep["series"][0]["walk_gain"][0] - 1.0) < 0.05           # series walk measured, not assumed
    assert 1 <= len(rep["moves"]) <= 2 and rep["series"][-1]["label"].startswith("verification")
    assert ctx.belief.notes["zone_uvw"] is not None and ctx.belief.notes["phase"] == "MgO"
    for c in ("projector_mode", "magnification", "spot", "intensity", "beam_shift", "beam_tilt", "image_shift",
              "beam_stop", "c2_aperture", "condenser_stigmator"):
        assert col.s[c] == entry[c] or np.allclose(col.s[c], entry[c]), c
    disc = tr.est["beam_rock_disc"][-1][0]
    assert 8.0 <= disc["radius_nm"] <= 30.0
    a1, a2 = col.radii[-1]                                               # true beam during the patterns: round, ~15 nm
    assert abs(a1 - a2) / (a1 + a2) < 0.1 and 10.0 < math.sqrt(a1 * a2) < 22.0
    assert rep["stigmator"]["changed"] and rep["stigmator"]["after"] <= 0.03 < rep["stigmator"]["before"]


def test_no_walk_column_also_works():
    """A column without the series walk and without disc walk (pivot points set): same code, same result."""
    col = FakeRockColumn(u=(-8.0, 12.0), W=((0.0, 0.0), (0.0, 0.0)), walk=0.0)
    res, ctx, _ = run_stage(col, max_moves=1)
    assert res.status in ("ok", "degraded"), res.note
    assert col.zone_angle_mrad() < 1.5
    assert abs(ctx.belief.notes["beam_rock"]["series"][0]["walk_gain"][0]) < 0.05


def test_no_reflections_fails_without_moving_the_stage():
    col = FakeRockColumn()
    col.offset0 = np.array([140.0, -90.0])
    col.R = synth.crystal((400.0, 300.0))                               # far from any low-index zone: nothing lit
    res, ctx, _ = run_stage(col, rings=({"n": 6, "tilt_mrad": 10.0},))
    assert res.status == "failed" and "stage not moved" in res.note
    assert col.s["stage_alpha"] == 0.0 and col.s["stage_beta"] == 0.0
    assert col.s["projector_mode"] == "imaging" and np.allclose(col.s["beam_tilt"], col.t_entry)


def test_lost_disc_in_the_pivot_is_a_clean_failure():
    col = FakeRockColumn(W=((9000.0, 0.0), (0.0, 9000.0)))              # disc leaves the field at the first probe
    res, _, _ = run_stage(col)
    assert res.status == "failed" and "pivot" in res.note
    assert col.s["projector_mode"] == "imaging" and np.allclose(col.s["beam_tilt"], col.t_entry)


def test_far_from_the_zone_thick_crystal_converges_in_two_moves():
    """Live seed 201 shape: about 70 mrad from the zone, 27 nm thick (Bragg lines ~5 mrad wide): the first series
    sees only the systematic rows across the tilt direction; move, then the verification rings finish."""
    col = FakeRockColumn(u=(60.0, -38.0), t_nm=27.0)
    res, ctx, _ = run_stage(col, rings=({"n": 16, "tilt_mrad": 30.0}, {"n": 12, "tilt_mrad": 16.0, "phase_deg": 15.0}))
    rep = ctx.belief.notes["beam_rock"]
    assert res.status in ("ok", "degraded"), (res.note, rep["series"])
    assert col.zone_angle_mrad() < 2.0, (col.zone_angle_mrad(), rep["series"])
