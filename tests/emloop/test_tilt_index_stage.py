"""Stage test of the orientation route ``tilt_index`` against a simulated instrument: a condensed disc that follows
the configured radius law, an image-shift deflector that moves the illuminated point (the configured response),
and diffraction patterns of a crystal of known orientation at the commanded stage tilt. No twin, no recorded data."""
from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
import yaml

from emloop.core.belief import Belief
from emloop.core.config import load_config
from emloop.core.interfaces import Budget, StageContext
from emloop.core.types import Frame, Sampling
from emloop.solvers import tilt_index as ti
from emloop.solvers import zone_planner as zp
from emloop.solvers.scattering_lobato import build_phase_lobato, wavelength_nm
from emloop.stages import bayes_rock, resolve, tilt_index as stage_mod
from emloop.supervisor import CONFIGS, load_pipeline

CFG = load_config(CONFIGS / "instruments" / "edmore_talos_300kv.yaml")
LAM = wavelength_nm(300.0)
PIX_OFF = float(ti.load_params()["eye"].get("pixel_centre_offset_px", 0.0))   # detector convention of the spot eye
DS_NM = (-272.0, 1134.0)                                         # diffraction shift left by the origin stage


class Tracer:
    def __init__(self):
        self.est, self.notes = {}, []

    def estimate(self, name, value, sigma=None, **k):
        self.est.setdefault(name, []).append((value, k))

    def note(self, msg, **k):
        self.notes.append((msg, k))

    def __getattr__(self, name):
        return lambda *a, **k: None


def _crystal(u_mrad, lat, zone=(0, 0, 1), roll_deg=20.0):
    """R_c (crystal -> specimen at stage 0, 0) whose ``zone`` points along (u_x, u_y, 1) in the beam frame."""
    z = np.asarray(zone, float) @ lat.A
    z /= np.linalg.norm(z)
    a = np.cross(z, [1.0, 0.3, 0.1])
    a /= np.linalg.norm(a)
    C = np.stack([a, np.cross(z, a), z], axis=1)
    r = math.radians(roll_deg)
    Rz = np.array([[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]])
    v = np.array([u_mrad[0] * 1e-3, u_mrad[1] * 1e-3, 1.0])
    v /= np.linalg.norm(v)
    x = np.cross([0.0, 1.0, 0.0], v)
    x /= np.linalg.norm(x)
    T = np.stack([x, np.cross(v, x), v], axis=1)
    return T @ Rz @ C.T


class FakeTiltColumn:
    """Column model: disc radius by the configured law; image shift moves the illuminated point by the configured
    response (plus ``comp_error_nm``, which the stage does not know); the particle is a 14 nm object at the field
    centre; diffraction spots only while the disc covers it."""

    def __init__(self, u=(48.0, -36.0), phase="MgO", diffracts=True, comp_error_nm=(0.0, 0.0), entry_tilt_deg=(1.5, -2.0)):
        self.config = CFG
        self.kin = zp.Kinematics()
        self.lat = ti.lattice_from_phase(build_phase_lobato(phase), LAM)
        self.R_c = _crystal(u, self.lat)
        self.diffracts = diffracts
        self.comp_error = np.asarray(comp_error_nm, float)
        r = CFG.response("intensity", "beam_disc_radius").params
        self.Ic, self.k = float(r["crossover"]), float(r["nm_per_unit"])
        g = CFG.response("image_shift", "beam_position").params
        th = math.radians(float(g["rot_deg"]))
        self.G = float(g["gain"]) * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        self.s = {
            "projector_mode": "imaging", "magnification": 150000.0, "spot": 3, "intensity": 0.75,
            "beam_shift": (0.0, 0.0), "beam_tilt": (1.2e-3, -0.7e-3), "image_shift": (0.0, 0.0),
            "beam_stop": "retracted", "stage_alpha": math.radians(entry_tilt_deg[0]),
            "stage_beta": math.radians(entry_tilt_deg[1]), "stage_x": 0.0, "stage_y": 0.0, "defocus": 0.0,
            "c2_aperture": 150, "camera_length": 0.38, "condenser_stigmator": (0.0, 0.0),
        }
        self.offset0 = np.array([140.0, -90.0])                  # disc position at beam shift 0, nm (y up)
        self.imaging_with_shift = 0
        self.probe_offsets, self.patterns, self.detectors = [], [], []

    def read(self, c):
        return self.s[c]

    def apply(self, a):
        self.s[a.control] = a.target

    # ---- geometry
    def _disc(self):
        """(centre in the image, nm, y up; radius nm) of the condensed disc as an image shows it."""
        c = self.offset0 + 1e9 * np.asarray(self.s["beam_shift"], float)
        r = math.hypot(6.0, self.k * (float(self.s["intensity"]) - self.Ic))
        return c, r

    def probe_offset_nm(self):
        """Illuminated point minus the particle (nm): the image shift moves the point, the beam shift moves it back."""
        c, _ = self._disc()
        return c - self.G @ (1e9 * np.asarray(self.s["image_shift"], float)) - self.comp_error * bool(
            np.any(np.asarray(self.s["image_shift"], float)))

    def zone_angle_mrad(self):
        z = np.array([0.0, 0.0, 1.0]) @ self.lat.A
        z /= np.linalg.norm(z)
        v = self.kin.stage_rotation(math.degrees(self.s["stage_alpha"]), math.degrees(self.s["stage_beta"])) @ self.R_c @ z
        return math.acos(min(1.0, abs(float(v[2])))) * 1e3

    # ---- frames
    def acquire(self, req):
        self.detectors.append(req.detector)
        n = int(req.size_px)
        yy, xx = np.mgrid[:n, :n]
        if self.s["projector_mode"] == "imaging":
            if np.any(np.asarray(self.s["image_shift"], float)):
                self.imaging_with_shift += 1
            nmpp = 1000.0 * 59000.0 / float(self.s["magnification"]) / n
            c, r = self._disc()
            X = (xx - (n - 1) / 2.0) * nmpp - c[0]
            Y = -(yy - (n - 1) / 2.0) * nmpp - c[1]
            img = 3000.0 * (X ** 2 + Y ** 2 < r ** 2) + 1.0
            return Frame(Frame.make_id(img, (0.0, 0.0)), img, Sampling("image", nmpp, wavelength_nm=LAM), (0.0, 0.0),
                         req.detector, req.purpose, {})
        px = 20.0 / (float(self.s["camera_length"]) * n)         # 20 mm screen
        c0 = (n - 1) / 2.0
        scale = float(req.exposure_s) / 2.0
        rng = np.random.default_rng(len(self.detectors))
        img = np.full((n, n), 20.0 * scale) + 4e7 * scale * np.exp(-((xx - c0) ** 2 + (yy - c0) ** 2) / (2 * 2.2 ** 2))
        dist = float(np.hypot(*self.probe_offset_nm()))
        cover = float(np.clip((26.0 - dist) / 18.0, 0.0, 1.0)) if self.diffracts else 0.0
        self.probe_offsets.append(dist)
        a, b = math.degrees(self.s["stage_alpha"]), math.degrees(self.s["stage_beta"])
        self.patterns.append((round(a, 4), round(b, 4), float(req.exposure_s)))
        if cover > 0:
            xy, s, k = ti.predict_spots(self.R_c, self.lat, self.kin.stage_rotation(a, b), max_excitation_mrad=1.5)
            I = 6e5 * scale * cover * np.exp(-self.lat.gnorm[k] / 12.0) / (1.0 + (s / 0.3) ** 2) ** 2
            for (x, y), inten in zip(xy, I):
                if inten < 40.0 or not 3.0 < math.hypot(x, y) < 0.47 * n * px:
                    continue
                px_x, px_y = c0 + x / px - PIX_OFF, c0 - y / px - PIX_OFF
                img += inten / (2 * math.pi * 2.2 ** 2) * np.exp(-((xx - px_x) ** 2 + (yy - px_y) ** 2) / (2 * 2.2 ** 2))
        img = np.clip(img + rng.normal(0.0, 1.5, img.shape), 0, 65535)
        return Frame(Frame.make_id(img, (0.0, 0.0)), img, Sampling("diffraction", px, wavelength_nm=LAM), (0.0, 0.0),
                     req.detector, req.purpose, {})


def _run(col, params=None, priors=None, patch=None):
    st = stage_mod.TiltIndexStage()
    st._recentre = lambda ctx, why, **kw: np.zeros(2)            # the particle eye is not under test here
    if patch:
        patch(st)
    b = Belief()
    b.notes["diff_origin"] = {"diffraction_shift_nm": list(DS_NM)}
    P = dict({"phase_library": ["MgO", "Au", "Ag", "ZnO", "Fe2O3_hematite", "FeO", "graphite", "hBN"],
              "stig_correct": False}, **(params or {}))
    ctx = StageContext(instrument=col, belief=b, eyes={}, solvers={}, tracer=Tracer(),
                       priors=priors if priors is not None else {"phases": ["MgO"]}, budget=Budget(),
                       out_dir="/nonexistent", params=P)
    return st.run(ctx), ctx, st


RESTORED = ("projector_mode", "magnification", "spot", "intensity", "beam_shift", "beam_tilt", "image_shift",
            "beam_stop", "c2_aperture", "condenser_stigmator")


def _assert_restored(col, entry):
    for c in RESTORED:
        assert col.s[c] == entry[c] or np.allclose(col.s[c], entry[c]), c


# ------------------------------------------------------------------------------------------------ configuration
def test_route_parameters_match_the_stage_defaults():
    raw = yaml.safe_load((CONFIGS / "pipeline.yaml").read_text())
    params = raw["orientation_routes"]["tilt_index"]["S6_orientation"]["params"]
    assert set(params) == set(stage_mod.DEFAULTS) - {"phase_library"} | ({"phase_library"} & set(params))
    for k, v in params.items():
        d = stage_mod.DEFAULTS[k]
        if k == "phase_library" or isinstance(v, dict):
            continue
        assert (list(v) == list(d)) if isinstance(v, (list, tuple)) else (v == d), (k, v, d)


def test_route_is_default_and_brings_its_stages(monkeypatch):
    for k in ("EMLOOP_ORIENTATION", "EMLOOP_DIFF_ORIGIN", "EMLOOP_HEIGHT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("EMLOOP_ORIENTATION", "bayes_rock")               # the previous default stays selectable
    base = load_pipeline()
    names = [s["name"] for s in base["stages"]]
    assert base["orientation_route"] == "bayes_rock" and "S0b_diff_origin" not in names
    assert {s["name"]: s for s in base["stages"]}["S6_orientation"]["stage"] == "bayes_rock"

    monkeypatch.delenv("EMLOOP_ORIENTATION")                             # default since 2026-12-17
    pipe = load_pipeline()
    assert pipe["orientation_route"] == "tilt_index"
    st = {s["name"]: s for s in pipe["stages"]}
    assert st["S6_orientation"]["stage"] == "tilt_index" and st["S5_diff_setup"]["stage"] == "skip"
    assert "S0b_diff_origin" in st and "S1b_height_pairs" in st          # the route's own opt-in defaults
    assert st["S6_orientation"]["params"]["phase_library"]
    obj, reason = resolve("tilt_index", "S6_orientation")
    assert isinstance(obj, stage_mod.TiltIndexStage), reason

    monkeypatch.setenv("EMLOOP_DIFF_ORIGIN", "off")                      # the environment still decides
    assert "S0b_diff_origin" not in [s["name"] for s in load_pipeline()["stages"]]


# ------------------------------------------------------------------------------------------------ stage
def test_verified_pose_moves_to_the_zone_and_restores_imaging():
    col = FakeTiltColumn(comp_error_nm=(4.0, -7.0))
    entry = dict(col.s)
    assert col.zone_angle_mrad() > 30.0
    res, ctx, st = _run(col)
    assert res.status in ("ok", "degraded"), res.note
    oc = res.outcome
    assert oc["verified"] is True and oc["moves"] == 1 and oc["solver_status"] == "verified"
    assert col.zone_angle_mrad() < 1.0, (col.zone_angle_mrad(), res.note)
    assert oc["entry_tilt_deg"] != oc["final_tilt_deg"] and oc["reason_codes"] == []
    assert oc["tilt_log"][0][0] == "entry" and any(str(r[0]).startswith("target") for r in oc["tilt_log"])
    json.dumps(oc)                                                 # plain JSON values only
    n = ctx.belief.notes
    assert n["orientation_method"] == "tilt_index" and n["phase"] == "MgO" and n["s6_verify_trusted"] is True
    assert ctx.belief.get("crystal_R") is not None
    # every pattern on the screen camera, none of the disc images at the diffraction shift
    assert set(col.detectors) == {"flucam"} and col.imaging_with_shift == 0
    # the probe stayed on the object although the stage did not know the 8 nm error of the compensation
    assert max(col.probe_offsets) < 26.0
    tracks = ctx.belief.notes["tilt_index"]["track"]
    assert tracks and np.hypot(*tracks[0]["move_nm"]) > 2.0
    assert col.probe_offsets[-1] < 6.0, col.probe_offsets[-5:]
    _assert_restored(col, entry)


def test_more_views_are_requested_until_the_solver_is_content(monkeypatch):
    calls = []
    real = ti.TiltIndexSolver.solve

    def solve(self, *a, **k):
        res = real(self, *a, **k)
        calls.append(res.n_views)
        if len(calls) == 1:                                        # first answer: not yet
            res = dataclasses.replace(res, status="need_more_views", verified=False,
                                      reasons=list(res.reasons) + ["test: more views"])
        return res

    monkeypatch.setattr(ti.TiltIndexSolver, "solve", solve)
    col = FakeTiltColumn()
    res, ctx, st = _run(col, params={"track": False})
    assert res.status in ("ok", "degraded"), res.note
    assert calls[0] == 8 and calls[1] == 12                        # sets 4 -> 8 (first solve) -> 12
    assert res.outcome["views"] == 12 and res.outcome["solves"] == 2
    taken = [p[:2] for p in col.patterns if p[2] == 2.0]
    assert len(set(taken[:12])) == 12                              # no view repeated when the set grows
    assert col.zone_angle_mrad() < 1.0


def test_no_diffraction_fails_without_a_move_and_restores_the_state():
    col = FakeTiltColumn(diffracts=False)
    entry = dict(col.s)
    res, ctx, st = _run(col)
    assert res.status == "failed" and "no diffraction" in res.note
    oc = res.outcome
    assert oc["moves"] == 0 and oc["verified"] is False and "NO_DIFFRACTION" in oc["reason_codes"]
    assert oc["recoveries"] == 1                                   # one re-centre + re-placement, then it gives up
    assert np.allclose(oc["final_tilt_deg"], oc["entry_tilt_deg"], atol=1e-6)
    assert col.s["stage_alpha"] == pytest.approx(entry["stage_alpha"]) and col.s["stage_beta"] == pytest.approx(entry["stage_beta"])
    assert "crystal_R" not in ctx.belief.mean
    _assert_restored(col, entry)


def test_without_the_configured_response_the_view_is_moved_instead(monkeypatch):
    """pattern_axis falls back to the measured view transition when the configuration has no response."""
    col = FakeTiltColumn()
    st = stage_mod.TiltIndexStage()
    st.is_imaging = (0.0, 0.0)

    class Ctx:
        instrument = col
    assert st._axis_comp(Ctx, DS_NM) is not None
    cfg = dataclasses.replace(CFG, responses=[r for r in CFG.responses if r.quantity != "beam_position"])
    col.config = cfg
    assert st._axis_comp(Ctx, DS_NM) is None


def test_object_beside_the_probe_is_found_from_the_signal_without_leaving_diffraction():
    """The compensation is 26 nm off (unknown to the stage): the first views are empty, the tracking cross finds
    signal beside the probe, the survey starts again there; no re-centring in imaging is needed."""
    col = FakeTiltColumn(comp_error_nm=(20.0, -17.0))
    res, ctx, st = _run(col)
    assert res.status in ("ok", "degraded"), res.note
    assert res.outcome["recoveries"] == 0 and res.outcome["verified"] is True
    assert ctx.belief.notes["tilt_index"]["track"][0]["outside"] is True
    assert col.probe_offsets[-1] < 10.0 and col.zone_angle_mrad() < 1.0
