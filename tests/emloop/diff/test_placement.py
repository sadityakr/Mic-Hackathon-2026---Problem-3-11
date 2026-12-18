"""Beam-on-target route: placement solver (pure), drift re-check (state restored, attribution honest), route switch."""
import time

import numpy as np

from emloop.core.belief import Belief
from emloop.core.interfaces import Budget, StageContext
from emloop.solvers import placement as pl
from emloop.stages import centre, diff_setup
from emloop.supervisor import load_pipeline


class Tracer:
    def __getattr__(self, name):
        return lambda *a, **k: None


class Column:
    def __init__(self, **s):
        self.s, self.log = dict(s), []

    def read(self, c):
        return self.s[c]

    def apply(self, a):
        self.s[a.control] = a.target
        self.log.append((a.control, a.target))


def test_response_and_prediction_recover_a_rotated_gain():
    R = np.array([[-0.10, 0.19], [0.18, 0.10]])                      # the measured kind: |R| ~ 0.2, rotated
    p0 = np.array([3.0, -2.0])
    probes = [(np.array([100.0, 0.0]), p0 + R @ [100.0, 0.0]), (np.array([0.0, 100.0]), p0 + R @ [0.0, 100.0])]
    Rm = pl.response_from_probes(p0, probes)
    assert np.allclose(Rm, R)
    d = np.array([-812.0, 120.0])
    assert np.allclose(pl.predict_at_shift(p0, Rm, d), p0 + R @ d)
    assert pl.prediction_sigma_nm(2.0, 100.0, d) > 2.0 * 8             # extrapolation 8x: the window must grow


def test_beam_shift_step_puts_the_disc_on_the_target():
    R = np.array([[0.999, -0.0003], [0.0036, 0.9998]])
    disc, target = np.array([40.0, -25.0]), np.array([1.5, 0.5])
    step = pl.beam_shift_step_nm(R, target, disc)
    assert np.allclose(disc + R @ step, target, atol=1e-9)


def test_offset_after_restore():
    assert np.allclose(pl.offset_after_restore([2.0, 1.0], [107.0, -131.0]), [-105.0, 132.0])


def test_attribution_unique_needs_on_target_and_alone():
    a, ev = pl.attribution(5.0, 2.0, 168.0, 267.0, 0.15, 30.0)
    assert a == "unique" and ev["on_target"] and ev["alone"]
    # disc off the particle by more than the fraction of its radius
    a, ev = pl.attribution(30.0, 2.0, 168.0, 267.0, 0.15, 30.0)
    assert a == "ambiguous" and not ev["on_target"]
    # a neighbour within radius + error + margin
    a, ev = pl.attribution(5.0, 2.0, 168.0, 200.0, 0.15, 30.0)
    assert a == "ambiguous" and ev["on_target"] and not ev["alone"] and "nearest other candidate" in ev["why"]
    # unknown isolation is never unique; a failed re-check is never unique
    assert pl.attribution(5.0, 2.0, 168.0, None, 0.15, 30.0)[0] == "ambiguous"
    assert pl.attribution(5.0, 2.0, 168.0, 267.0, 0.15, 30.0, checks_ok=False)[0] == "ambiguous"


def test_attribution_not_placed_when_nothing_was_measured():
    assert pl.attribution(None, None, 168.0, 267.0, 0.15, 30.0)[0] == "not_placed"
    assert pl.attribution(float("nan"), 1.0, 168.0, 267.0, 0.15, 30.0)[0] == "not_placed"
    assert pl.attribution(5.0, 1.0, 168.0, 267.0, 0.15, 30.0, placement_valid=False)[0] == "not_placed"


def test_recheck_due():
    assert pl.recheck_due(100.0, 121.0, 20.0) and not pl.recheck_due(100.0, 110.0, 20.0)
    assert pl.recheck_due(None, 0.0, 20.0)
    assert not pl.recheck_due(0.0, 1e9, 0.0)                           # interval <= 0 disables


def _on_target_state(interval=20.0, t_last=None):
    return {"interval_s": interval, "t_last": time.time() if t_last is None else t_last,
            "rung": [150000.0, -4000.0, 80.0, 15.0], "max_iter": 2, "size_px": 512, "camera_length": 0.38,
            "enter_mag": 150000.0, "n_checks": 0, "n_failed": 0, "regrab": {"regrab_ladder": [[2.0, 1.0], [4.0, 2.0]]},
            "illum_imaging": {"c2_aperture": 150, "spot": 3, "intensity": 0.75},
            "illum_pattern": {"c2_aperture": 50, "spot": 9, "intensity": 0.4975}}


def _diffraction_column():
    return Column(projector_mode="diffraction", beam_stop="inserted", c2_aperture=50, spot=9, intensity=0.4975,
                  magnification=150000.0, camera_length=0.38, image_shift=(-8.1e-7, 1.2e-7), beam_shift=(1e-7, 2e-7))


def _ctx(col, notes):
    b = Belief()
    b.notes.update(notes)
    return StageContext(instrument=col, belief=b, eyes={}, solvers={}, tracer=Tracer(), priors=None, budget=Budget(),
                        out_dir="/nonexistent", params={})


def test_recheck_is_a_noop_for_other_routes_and_before_the_interval(monkeypatch):
    monkeypatch.setattr(centre, "centre_loop", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))
    col = _diffraction_column()
    assert diff_setup.recheck_on_target(_ctx(col, {"diff_ready": True})) is None            # beam / sa route
    ctx = _ctx(col, {"diff_ready": True, "diff_on_target": _on_target_state()})
    assert diff_setup.recheck_on_target(ctx) is None and col.log == []                      # checked just now


def test_recheck_restores_the_diffraction_state_and_keeps_deflectors(monkeypatch):
    seen = {}

    def loop(ctx, cost, mag, dfo, win, tol, max_iter, guess, size_px, tag, **kw):
        seen.update(kw=kw)
        seen.update(mode=ctx.instrument.read("projector_mode"), stop=ctx.instrument.read("beam_stop"),
                    intensity=ctx.instrument.read("intensity"), image_shift=ctx.instrument.read("image_shift"))
        return {"ok": True, "offset_nm": [1.0, -2.0], "sigma_nm": 1.0, "iters": 1, "identity": ["confirmed", "confirmed"]}
    monkeypatch.setattr(centre, "centre_loop", loop)
    col = _diffraction_column()
    before = dict(col.s)
    ctx = _ctx(col, {"diff_ready": True, "diff_target_attribution": "unique",
                     "diff_on_target": _on_target_state(t_last=time.time() - 60)})
    out = diff_setup.recheck_on_target(ctx)
    assert seen["kw"]["regrab"] == {"regrab_ladder": [[2.0, 1.0], [4.0, 2.0]]}       # weak contrast: S3's re-grab rungs
    assert out["ok"] and seen["mode"] == "imaging" and seen["stop"] == "retracted" and seen["intensity"] == 0.75
    assert seen["image_shift"] == before["image_shift"]                # the image is taken AT the diffraction image shift
    assert col.s == before                                             # diffraction state exactly as it was
    assert not any(c in ("image_shift", "beam_shift") for c, _ in col.log)
    st = ctx.belief.notes["diff_on_target"]
    assert st["n_checks"] == 1 and st["n_failed"] == 0 and time.time() - st["t_last"] < 5
    assert ctx.belief.notes["diff_target_attribution"] == "unique"


def test_failed_recheck_makes_the_attribution_ambiguous(monkeypatch):
    monkeypatch.setattr(centre, "centre_loop", lambda *a, **k: {"ok": False, "offset_nm": None, "reason": "eye invalid"})
    col = _diffraction_column()
    ctx = _ctx(col, {"diff_ready": True, "diff_target_attribution": "unique",
                     "diff_on_target": _on_target_state(t_last=time.time() - 60)})
    diff_setup.recheck_on_target(ctx)
    assert ctx.belief.notes["diff_target_attribution"] == "ambiguous"
    assert col.s["projector_mode"] == "diffraction" and col.s["beam_stop"] == "inserted"


def test_selection_switch_by_environment(monkeypatch):
    s5 = lambda pipe: next(s for s in pipe["stages"] if s.get("stage") == "diff_setup")
    monkeypatch.delenv("EMLOOP_SELECTION", raising=False)
    assert s5(load_pipeline())["params"]["selection"] == "beam_on_target"      # pipeline default since 2026-12-15
    monkeypatch.setenv("EMLOOP_SELECTION", "beam")
    assert s5(load_pipeline())["params"]["selection"] == "beam"


def test_recheck_that_reselected_a_particle_is_not_a_confirmation(monkeypatch):
    """Finder's identity eye: centred but RE-SELECTED at the hand-over frame means "a particle", not "the particle"."""
    monkeypatch.setattr(centre, "centre_loop", lambda *a, **k: {"ok": True, "offset_nm": [2.0, 1.0], "sigma_nm": 1.0,
                                                                "iters": 0, "identity": ["reselected"]})
    col = _diffraction_column()
    ctx = _ctx(col, {"diff_ready": True, "diff_target_attribution": "unique",
                     "diff_on_target": _on_target_state(t_last=time.time() - 60)})
    diff_setup.recheck_on_target(ctx)
    assert ctx.belief.notes["diff_target_attribution"] == "ambiguous"
    assert ctx.belief.notes["diff_on_target"]["n_failed"] == 1


def test_s7_looks_where_s5_left_the_particle_first_rung_only(tmp_path, monkeypatch):
    from emloop.stages import focus
    from tests.emloop.image.test_finder_stages import make_ctx, noise
    ctx, m, t = make_ctx(tmp_path, lambda size, exposure, m: noise(size), mag=150000.0)
    ctx.belief.notes.update(recentre_guess_nm=[-109.0, 121.0], recentre_guess_sigma_nm=18.0)
    calls = []

    def loop(ctx_, cost, mag, dfo, win, tol, max_iter, guess, size_px, tag, **kw):
        calls.append((mag, tuple(guess), kw.get("expect_sigma_nm"), "regrab" in kw))
        if len(calls) == 2:
            return dict(ok=False, offset_nm=None, sigma_nm=None, identity=["lost"], reason="stop here: test")
        return dict(ok=True, offset_nm=[1.0, 1.0], sigma_nm=1.0, identity=["confirmed"], iters=1)
    monkeypatch.setattr(focus, "centre_loop", loop)
    focus.FocusStage().run(ctx)
    t.close()
    assert calls[0][1:] == ((-109.0, 121.0), 18.0, True)             # guess + its sigma + finder's re-grab ladder
    assert calls[1][1:] == ((0.0, 0.0), None, True)                   # then the view centre, default gate
    assert "recentre_guess_nm" not in ctx.belief.notes and "recentre_guess_sigma_nm" not in ctx.belief.notes
