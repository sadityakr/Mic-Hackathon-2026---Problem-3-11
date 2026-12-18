"""Tests for weak-peak spot_tracks recovery, opt-in bayes_rock pipeline route, and BayesRockStage end-to-end."""
from __future__ import annotations

import math

import numpy as np
import pytest

from emloop.core.belief import Belief
from emloop.core.config import load_config
from emloop.core.interfaces import Budget, StageContext
from emloop.core.types import Frame, Sampling
from emloop.eyes import spot_tracks as st
from emloop.solvers import bayes_orient, scattering_lobato
from emloop.solvers import zone_planner as zp
from emloop.stages import bayes_rock, resolve
from emloop.supervisor import CONFIGS, load_pipeline

CFG = load_config(CONFIGS / "instruments" / "edmore_talos_300kv.yaml")
LAM = scattering_lobato.wavelength_nm(300.0)
ALL_PHASES = ["MgO", "Au", "Ag", "ZnO", "Fe2O3_hematite", "FeO", "graphite", "hBN"]


class Tracer:
    def __init__(self):
        self.est = {}
        self.notes = []

    def estimate(self, name, value, sigma=None, **k):
        self.est.setdefault(name, []).append((value, k))

    def note(self, msg, **k):
        self.notes.append((msg, k))

    def __getattr__(self, name):
        return lambda *a, **k: None


def _crystal_lobato(u_mrad, roll_deg=20.0, phase="MgO", zone=(0, 0, 1)):
    """R_c (crystal -> specimen at stage 0, 0) whose ``zone`` points along (u_x, u_y, 1) in beam frame."""
    ph = scattering_lobato.load_phase(phase, model="lobato")
    z = np.asarray(zone, float) @ ph.A
    z = z / np.linalg.norm(z)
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


def _render_lobato(
    R_b,
    tilts,
    *,
    phase="MgO",
    n=512,
    px=0.3255,
    t_nm=15.0,
    walk=1.0 + 0.0j,
    beam_gain=1.0,
    beam0=(4.0, -3.0),
    total=4e6,
    noise=3.0,
    sigma_px=2.2,
    seed=0,
    beam_peak=5e4,
):
    """Render diffraction frames using Lobato scattering + two-beam physics (zero twin dependency)."""
    rng = np.random.default_rng(seed)
    ph = scattering_lobato.load_phase(phase, model="lobato")
    tilts_arr = np.asarray(tilts, float).reshape(-1, 2)
    pos, I_pred, _ = bayes_orient.predict_tracks(ph, R_b, tilts_arr, t_nm, lam_nm=LAM)
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2.0
    out = []
    for fi, d in enumerate(tilts_arr):
        img = np.full((n, n), 20.0)
        b = np.asarray(beam0) + beam_gain * d
        bx, by = c + b[0] / px, c - b[1] / px
        img += beam_peak * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2.0 * sigma_px ** 2))
        w = complex(walk) * complex(*d)
        if total > 0.0:
            for p, inten in zip(pos, I_pred[fi]):
                if inten < 1e-5:
                    continue
                x = bx + (p[0] + w.real) / px
                y = by - (p[1] + w.imag) / px
                if not (4 < x < n - 5 and 4 < y < n - 5):
                    continue
                img += (
                    total
                    * inten
                    / (2.0 * np.pi * sigma_px ** 2)
                    * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma_px ** 2))
                )
        img = np.where(np.hypot(xx - c, yy - c) < n / 2.0 - 2.0, img, 0.0)
        out.append(img + rng.normal(0.0, noise, img.shape))
    return np.array(out)


class FakeBayesRockColumn:
    """Physical fake column using Lobato diffraction + astigmatic walking condensed beam + real stage tilts."""

    def __init__(
        self,
        u=(64.0, -48.0),
        *,
        phase="MgO",
        zone=(0, 0, 1),
        roll_deg=20.0,
        t_nm=15.0,
        W=((85.0, -30.0), (20.0, 110.0)),
        walk=1.0,
        offset0=(140.0, -90.0),
        astig=(0.008, -0.006),
        init_mag=150000.0,
    ):
        self.config = CFG
        self.phase = phase
        self.zone = zone
        self.t_nm = t_nm
        self.kin = zp.Kinematics()
        self.s = {
            "projector_mode": "imaging",
            "magnification": float(init_mag),
            "spot": 3,
            "intensity": 0.6,
            "beam_shift": (0.0, 0.0),
            "beam_tilt": (1.2e-3, -0.7e-3),
            "image_shift": (0.0, 0.0),
            "beam_stop": "retracted",
            "stage_alpha": 0.0,
            "stage_beta": 0.0,
            "stage_x": 0.0,
            "stage_y": 0.0,
            "defocus": 0.0,
            "c2_aperture": 150,
            "camera_length": 0.38,
            "condenser_stigmator": (0.01, -0.02),
        }
        self.t_entry = np.array(self.s["beam_tilt"])
        self.R = _crystal_lobato(u, roll_deg=roll_deg, phase=phase, zone=zone)
        self.W = np.array(W, float)
        self.walk = walk
        self.offset0 = np.array(offset0, float)
        self.A0 = np.array(astig, float) - 0.04 * np.array(self.s["condenser_stigmator"])
        self.J = np.array([[1.0e9, 0.08e9], [-0.05e9, 0.97e9]])
        self.detectors = []
        self.diff_detectors = []
        self.mags_seen = []
        self.max_off_particle = 0.0
        self.radii = []

    def read(self, c):
        return self.s[c]

    def apply(self, a):
        self.s[a.control] = a.target
        if a.control == "magnification":
            self.mags_seen.append(float(a.target))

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
            X = (xx - (n - 1) / 2.0) * nmpp - c[0]
            Y = -(yy - (n - 1) / 2.0) * nmpp - c[1]
            U = X * math.cos(phi) + Y * math.sin(phi)
            V = -X * math.sin(phi) + Y * math.cos(phi)
            img = 3000.0 * ((U / a1) ** 2 + (V / a2) ** 2 < 1.0) + 1.0
            return Frame(
                Frame.make_id(img, (0.0, 0.0)),
                img,
                Sampling("image", nmpp, wavelength_nm=LAM),
                (0.0, 0.0),
                req.detector,
                req.purpose,
                {},
            )
        self.diff_detectors.append(req.detector)
        self.radii.append((a1, a2))
        d = (np.array(self.s["beam_tilt"]) - self.t_entry) * 1e3
        on = np.hypot(*c) < r
        self.max_off_particle = max(self.max_off_particle, float(np.hypot(*c)))
        a_deg = math.degrees(self.s["stage_alpha"])
        b_deg = math.degrees(self.s["stage_beta"])
        Rb = self.kin.stage_rotation(a_deg, b_deg) @ self.R
        img = _render_lobato(
            Rb,
            [d],
            phase=self.phase,
            n=n,
            px=0.3255,
            walk=self.walk,
            t_nm=self.t_nm,
            total=(1.0e6 * req.exposure_s / 0.05) if on else 0.0,
            seed=len(self.detectors),
            beam_peak=5e4 * req.exposure_s / 0.05,
        )[0]
        return Frame(
            Frame.make_id(img, (0.0, 0.0)),
            np.clip(img, 0, 65535),
            Sampling("diffraction", 0.3255, wavelength_nm=LAM),
            (0.0, 0.0),
            req.detector,
            req.purpose,
            {},
        )

    def zone_angle_mrad(self):
        a_deg = math.degrees(self.s["stage_alpha"])
        b_deg = math.degrees(self.s["stage_beta"])
        ph = scattering_lobato.load_phase(self.phase, model="lobato")
        z_cryst = np.asarray(self.zone, float) @ ph.A
        z_cryst /= np.linalg.norm(z_cryst)
        v = self.kin.stage_rotation(a_deg, b_deg) @ self.R @ z_cryst
        return math.acos(min(1.0, abs(float(v[2])))) * 1e3


# ==============================================================================
# 1. spot_tracks.py weak-peak & Friedel-mate recovery
# ==============================================================================
def test_spot_tracks_weak_recovery_and_static_rejection():
    """recover_weak=True recovers SNR ~4.2 moving tracks & Friedel mates while rejecting static artifacts;
    recover_weak=False preserves exact legacy behavior."""
    n, px = 256, 0.5
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n]
    sigma_px = 2.0
    rng = np.random.default_rng(42)

    # 9-frame series spanning > 12 mrad with walk = 0.5
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    tilts = np.r_[np.zeros((1, 2)), 14.0 * np.c_[np.cos(angles), np.sin(angles)]]
    walk = 0.5 + 0.0j
    beam0 = np.array([2.0, -1.0])

    # Positions relative to beam at zero tilt (mrad)
    p_strong = np.array([12.0, 4.0])       # strong moving track (all frames)
    p_mate = -p_strong                      # weak Friedel mate of p_strong (lit in 1 frame with SNR ~4.5)
    p_weak_cluster = np.array([-6.0, 13.0]) # weak moving track lit in 3 frames (SNR ~4.4 in smoothed image)
    static_weak_px = (65.0, 185.0)          # static weak artifact at fixed detector pixel (all frames)
    static_strong_px = (180.0, 60.0)        # static strong artifact at fixed detector pixel (all frames)

    noise_std = 3.0
    # After Gaussian smooth sigma=2.0, noise drops by ~1/(2*sqrt(pi)*2) ~= 0.141 -> ~0.42 counts.
    # Peak amplitude A on raw sigma=2.0 spot smooths to 0.5 * A, so smoothed SNR ~= 0.5 * A / 0.42 ~= 1.18 * A.
    # Thus A=3.7 gives smoothed SNR ~4.4 (between weak_snr_min=3.5 and snr_min=6.0)!
    frames = []
    for fi, d in enumerate(tilts):
        img = np.full((n, n), 20.0)
        b = beam0 + d
        bx, by = c + b[0] / px, c - b[1] / px
        img += 40000.0 * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2.0 * sigma_px ** 2))
        w = walk * complex(*d)

        # Strong moving reflection
        sx = bx + (p_strong[0] + w.real) / px
        sy = by - (p_strong[1] + w.imag) / px
        img += 80.0 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * sigma_px ** 2))

        # Second strong moving pair to anchor walk gain cleanly
        p2 = np.array([5.0, -14.0])
        sx2 = bx + (p2[0] + w.real) / px
        sy2 = by - (p2[1] + w.imag) / px
        img += 70.0 * np.exp(-((xx - sx2) ** 2 + (yy - sy2) ** 2) / (2.0 * sigma_px ** 2))

        # Weak moving cluster: SNR ~4.4 in 3 frames (below snr_min=6.0, above weak_snr_min=3.5)
        if fi in (1, 2, 3):
            wx = bx + (p_weak_cluster[0] + w.real) / px
            wy = by - (p_weak_cluster[1] + w.imag) / px
            img += 3.7 * np.exp(-((xx - wx) ** 2 + (yy - wy) ** 2) / (2.0 * sigma_px ** 2))

        # Weak Friedel mate of p_strong: lit in ONLY 1 frame (fi=5), below snr_min=6.0
        # but reaching aperture photometry I/sigma_I >= 3.5
        if fi == 5:
            mx = bx + (p_mate[0] + w.real) / px
            my = by - (p_mate[1] + w.imag) / px
            img += 5.0 * np.exp(-((xx - mx) ** 2 + (yy - my) ** 2) / (2.0 * sigma_px ** 2))

        # Static weak artifact (present in every frame at fixed detector pixel -> must be rejected)
        img += 3.8 * np.exp(-((xx - static_weak_px[0]) ** 2 + (yy - static_weak_px[1]) ** 2) / (2.0 * sigma_px ** 2))
        # Static strong artifact (present in every frame -> flagged static, not tracked)
        img += 40.0 * np.exp(-((xx - static_strong_px[0]) ** 2 + (yy - static_strong_px[1]) ** 2) / (2.0 * sigma_px ** 2))

        img = np.where(np.hypot(xx - c, yy - c) < n / 2.0 - 2.0, img, 0.0)
        frames.append(img + rng.normal(0.0, noise_std, img.shape))

    ser_legacy = st.track_series(frames, px, tilts, recover_weak=False)
    ser_rec = st.track_series(frames, px, tilts, recover_weak=True, weak_snr_min=3.5, weak_min_frames=2)

    def _has_near(tracks, target_mrad, tol=1.2):
        return any(float(np.hypot(*(t.pos_mrad - target_mrad))) < tol for t in tracks)

    # Legacy mode does not recover weak peaks or Friedel mate
    assert ser_legacy.quality["n_weak_recovered"] == 0.0
    assert not _has_near(ser_legacy.tracks, p_weak_cluster)
    assert not _has_near(ser_legacy.tracks, p_mate)

    # Weak recovery finds BOTH the weak multi-frame moving cluster AND the weak Friedel mate
    assert ser_rec.quality["n_weak_recovered"] >= 2.0
    assert _has_near(ser_rec.tracks, p_weak_cluster)
    assert _has_near(ser_rec.tracks, p_mate)

    # Static weak artifact is NOT promoted to a moving track
    static_weak_mrad = np.array([(static_weak_px[0] - c) * px - beam0[0], -(static_weak_px[1] - c) * px - beam0[1]])
    assert not _has_near(ser_rec.tracks, static_weak_mrad, tol=1.5)
    assert len(ser_rec.static) >= 1


# ==============================================================================
# 2. Pipeline route registration (default orientation_route: bayes_rock; legacy via EMLOOP_ORIENTATION=default)
# ==============================================================================
def test_pipeline_bayes_rock_route(monkeypatch):
    """bayes_rock was the default route until 2026-12-17 (now tilt_index, ADR 0017); it stays selectable."""
    monkeypatch.setenv("EMLOOP_ORIENTATION", "default")
    base = load_pipeline()
    base_st = {s["name"]: s for s in base["stages"]}
    assert base_st["S6_orientation"]["stage"] == "orientation"
    assert base_st["S5_diff_setup"]["stage"] == "diff_setup"

    monkeypatch.delenv("EMLOOP_ORIENTATION", raising=False)
    assert load_pipeline()["orientation_route"] == "tilt_index"
    monkeypatch.setenv("EMLOOP_ORIENTATION", "bayes_rock")
    pipe = load_pipeline()
    st_map = {s["name"]: s for s in pipe["stages"]}
    assert pipe["orientation_route"] == "bayes_rock"
    assert pipe["run_budget"]["max_frames"] >= 160
    assert st_map["S5_diff_setup"]["stage"] == "skip"
    assert st_map["S6_orientation"]["stage"] == "bayes_rock"
    assert st_map["S6b_scorer_offset"]["params"]["post_align_offset_mrad"] == 0.0
    assert st_map["S6_orientation"]["params"]["scattering_model"] == "lobato"
    assert st_map["S6_orientation"]["params"]["phase_library"] == base_st["S6_orientation"]["params"]["phase_library"]
    assert st_map["S6_orientation"]["params"]["composite_phases"] == base_st["S6_orientation"]["params"]["composite_phases"]

    # Every param key in the route is valid in bayes_rock.DEFAULTS
    route_params = pipe["orientation_routes"]["bayes_rock"]["S6_orientation"]["params"]
    assert set(route_params) <= set(bayes_rock.DEFAULTS), set(route_params) - set(bayes_rock.DEFAULTS)

    # Stage resolver resolves BayesRockStage
    stage_obj, reason = resolve("bayes_rock", "S6_orientation")
    assert isinstance(stage_obj, bayes_rock.BayesRockStage), reason


# ==============================================================================
# 3. End-to-end BayesRockStage tests
# ==============================================================================
def _run_bayes_stage(col, *, priors=None, belief=None, params=None, mock_recentre=True):
    st_obj = bayes_rock.BayesRockStage()
    if mock_recentre:
        st_obj._recentre = lambda ctx, why, **kw: np.zeros(2)
    tr = Tracer()
    b = belief if belief is not None else Belief()
    P = dict(
        {
            "phase_library": ALL_PHASES,
            "composite_phases": [["Fe2O3_hematite", "FeO"]],
            "recentre_before": False,
            "scattering_model": "lobato",
            "device": "cpu",
        },
        **(params or {}),
    )
    ctx = StageContext(
        instrument=col,
        belief=b,
        eyes={},
        solvers={},
        tracer=tr,
        priors=priors,
        budget=Budget(),
        out_dir="/nonexistent",
        params=P,
    )
    return st_obj.run(ctx), ctx, tr


def test_off_zone_mgo_80mrad_converges_and_restores_state():
    """Off-zone MgO crystal (~80 mrad from [001]) tilts to < 1.0 mrad, status == 'ok',
    s6_verify_trusted is True, 0 Ceta diffraction frames, and imaging state restored."""
    col = FakeBayesRockColumn(u=(64.0, -48.0), phase="MgO", t_nm=15.0)
    entry = dict(col.s)
    assert col.zone_angle_mrad() == pytest.approx(80.0, abs=1.0)

    res, ctx, tr = _run_bayes_stage(col, priors={"phases": ["MgO"]})
    assert res.status == "ok", res.note
    assert col.zone_angle_mrad() < 1.0, (col.zone_angle_mrad(), res.note)
    assert ctx.belief.notes["s6_verify_trusted"] is True
    assert ctx.belief.notes["s6_verify_offset_mrad"] < 1.0
    assert ctx.belief.notes["phase"] == "MgO"
    assert ctx.belief.notes["orientation_method"] == "bayes_rock"
    assert ctx.belief.notes["s6_target_attribution"] == "unique"
    assert "nbd_pivot_cache" in ctx.belief.notes
    # typed outcome (for the supervisor's rules and the published stage row)
    oc = res.outcome
    assert oc["moves"] >= 1 and oc["fit_trusted_ever"] is True and oc["verified"] is True
    assert oc["tier"] == ctx.belief.notes["s6_verify_tier"]
    assert len(oc["entry_tilt_deg"]) == 2 and len(oc["final_tilt_deg"]) == 2
    assert oc["entry_tilt_deg"] != oc["final_tilt_deg"]
    assert "VERIFY_UNTRUSTED" not in oc["reason_codes"]
    import json as _json
    _json.dumps(oc)                                                # plain JSON values only
    # ZERO Ceta diffraction frames
    assert set(col.diff_detectors) == {"flucam"}
    assert set(col.detectors) == {"flucam"}
    # Full imaging state restored
    for c in (
        "projector_mode",
        "magnification",
        "spot",
        "intensity",
        "beam_shift",
        "beam_tilt",
        "image_shift",
        "beam_stop",
        "c2_aperture",
        "condenser_stigmator",
    ):
        assert col.s[c] == entry[c] or np.allclose(col.s[c], entry[c]), c


def test_already_on_zone_ag_skips_coarse_move_and_emits_verify():
    """Zero-move already-on-zone crystal (~1.2 mrad off-zone Ag): skips coarse move,
    runs 2-tier verification, and emits finite s6_verify_offset_mrad."""
    col = FakeBayesRockColumn(u=(0.9, -0.8), phase="Ag", t_nm=14.0)
    assert 1.0 <= col.zone_angle_mrad() <= 1.5

    res, ctx, tr = _run_bayes_stage(col, priors={"phases": ["Ag"]}, params={"fine_min_mrad": 1.5})
    assert res.status == "ok", res.note
    rep = ctx.belief.notes["bayes_rock"]
    assert rep["already_on_zone"] is True
    assert len(rep["moves"]) == 0
    assert ctx.belief.notes["s6_verify_trusted"] is True
    assert ctx.belief.notes["s6_verify_offset_mrad"] is not None
    assert math.isfinite(ctx.belief.notes["s6_verify_offset_mrad"])
    assert ctx.belief.notes["s6_verify_offset_mrad"] < 2.0
    assert ctx.belief.notes["s6_verify_tier"] in ("tier1_friedel", "tier2_bayes")
    assert set(col.diff_detectors) == {"flucam"}


def test_priors_off_all_phases_and_composite_solves_cleanly():
    """PRIORS=off (all 8 phases + Fe2O3_hematite+FeO composite) solves MgO cleanly."""
    col = FakeBayesRockColumn(u=(-24.0, 18.0), phase="MgO", t_nm=15.0)
    assert col.zone_angle_mrad() == pytest.approx(30.0, abs=0.5)

    res, ctx, _ = _run_bayes_stage(col, priors=None)
    assert res.status == "ok", res.note
    assert col.zone_angle_mrad() < 1.0, (col.zone_angle_mrad(), res.note)
    assert ctx.belief.notes["phase"] == "MgO"
    assert ctx.belief.notes["s6_verify_trusted"] is True
    assert set(col.diff_detectors) == {"flucam"}


def test_elongated_object_uses_35kx_1024px_and_never_calls_150kx(monkeypatch):
    """Elongated object respects objects.centre_setting (35 kx, 1024 px) for re-centring and
    disc placement, and NEVER calls 150 kx."""
    col = FakeBayesRockColumn(u=(16.0, -12.0), phase="MgO", t_nm=14.0, init_mag=35000.0)
    b = Belief()
    b.notes["object"] = {
        "class": "elongated",
        "settings": {
            "centre": {
                "ladder": [[21500.0, -20000.0, 500.0, 40.0], [35000.0, -20000.0, 300.0, 12.0]],
                "size_px": 1024,
            }
        },
        "shape": {"size_nm": 600.0, "length_nm": 600.0, "width_nm": 18.0, "angle_rad": 0.25},
    }

    centre_calls = []

    def fake_centre_loop(ctx, cost, mag, defocus_offset_nm, window_nm, tol_nm, max_iter=4,
                         guess_nm=(0.0, 0.0), size_px=512, tag="centre", regrab=None, expect_sigma_nm=None):
        centre_calls.append({"mag": float(mag), "dfo": float(defocus_offset_nm), "size_px": int(size_px), "tag": tag})
        ctx.instrument.apply(bayes_rock.Action("magnification", float(mag), reason="fake centre_loop"))
        return {"ok": True, "offset_nm": [0.0, 0.0], "sigma_nm": 2.0, "iters": 1, "realised": [], "regrab_rung": 0, "identity": ["confirmed"]}

    monkeypatch.setattr(bayes_rock, "centre_loop", fake_centre_loop)

    res, ctx, _ = _run_bayes_stage(
        col,
        priors={"phases": ["MgO"]},
        belief=b,
        params={"recentre_before": True},
        mock_recentre=False,
    )
    assert res.status == "ok", res.note
    assert len(centre_calls) >= 2  # before disc placement + after coarse tilt
    assert all(c["mag"] == 35000.0 and c["size_px"] == 1024 for c in centre_calls), centre_calls
    assert all(m < 100000.0 for m in col.mags_seen), f"150 kx must never be called for elongated: {col.mags_seen}"
    assert col.zone_angle_mrad() < 1.0


# ------------------------------------------------------------------ second look after an untrusted first move (plan B1)
def _untrust_first_verify(monkeypatch):
    """The first verification fit is reported untrusted (what a noisy or sparse verify ring gives live)."""
    real = bayes_rock.BayesRockStage._verify_two_tier
    calls = {"n": 0}

    def fake(self, *a, **k):
        v = real(self, *a, **k)
        calls["n"] += 1
        if calls["n"] == 1:
            v = dict(v, fit_trusted=False, on_zone=False)
        return v

    monkeypatch.setattr(bayes_rock.BayesRockStage, "_verify_two_tier", fake)
    return calls


def test_second_look_rescues_a_wrong_first_move(monkeypatch):
    """First move lands ~70 mrad from the zone and its verification is untrusted: the second look measures again
    from that pose, moves to the zone and the run ends verified."""
    monkeypatch.delenv("EMLOOP_S6_SECOND_LOOK", raising=False)
    real = bayes_rock.BayesRockStage._approach
    n = {"k": 0}

    def wrong_first(self, ctx, a_t, b_t, why):
        n["k"] += 1
        if n["k"] == 1:
            return real(self, ctx, a_t + 3.3, b_t - 2.3, why)      # a wrong zone estimate
        return real(self, ctx, a_t, b_t, why)

    monkeypatch.setattr(bayes_rock.BayesRockStage, "_approach", wrong_first)
    _untrust_first_verify(monkeypatch)
    col = FakeBayesRockColumn(u=(64.0, -48.0), phase="MgO", t_nm=15.0)
    res, ctx, tr = _run_bayes_stage(col, priors={"phases": ["MgO"]}, params={"second_look": True})
    look = res.outcome["second_look"]
    assert look and look["triggered"] and look["moved"], (look, res.note)
    assert col.zone_angle_mrad() < 2.0, (col.zone_angle_mrad(), res.note)
    assert any(m["kind"] == "second_look" for m in ctx.belief.notes["bayes_rock"]["moves"])
    assert set(col.diff_detectors) == {"flucam"}


def test_second_look_stays_when_it_agrees_with_the_first_move(monkeypatch):
    """First move is right but its verification is untrusted: the second look finds the zone at the current pose
    and does not move the stage."""
    monkeypatch.delenv("EMLOOP_S6_SECOND_LOOK", raising=False)
    _untrust_first_verify(monkeypatch)
    col = FakeBayesRockColumn(u=(64.0, -48.0), phase="MgO", t_nm=15.0)
    res, ctx, tr = _run_bayes_stage(col, priors={"phases": ["MgO"]}, params={"second_look": True})
    look = res.outcome["second_look"]
    assert look and look["triggered"] and not look["moved"], (look, res.note)
    assert look["reason"] == "agrees with the current pose", look
    assert col.zone_angle_mrad() < 2.0, (col.zone_angle_mrad(), res.note)


def test_second_look_is_off_by_default(monkeypatch):
    monkeypatch.delenv("EMLOOP_S6_SECOND_LOOK", raising=False)
    _untrust_first_verify(monkeypatch)
    col = FakeBayesRockColumn(u=(64.0, -48.0), phase="MgO", t_nm=15.0)
    res, ctx, tr = _run_bayes_stage(col, priors={"phases": ["MgO"]})
    assert res.outcome["second_look"] is None
