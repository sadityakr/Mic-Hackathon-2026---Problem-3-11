"""Offline stage tests of the finder (S2 survey, S3 centre, S7 focus) on the real adapter + camera guard with a fake
vendor client whose camera returns synthetic frames. Nothing here needs the twin."""
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("autoscript_tem_microscope_client")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from test_supervisor import richer_fake  # noqa: E402

from emloop.core import Belief, Budget, StageContext, Trace, load_config  # noqa: E402
from emloop.core import trace as trmod  # noqa: E402
from emloop.core.interfaces import Cost  # noqa: E402
from emloop.stages import centre, survey  # noqa: E402
from emloop.supervisor import CONFIGS  # noqa: E402

MAGS = (9500.0, 21500.0, 59000.0, 150000.0, 320000.0, 660000.0)


def noise(size, seed=0, base=400.0, sd=15.0):
    return base + np.random.default_rng(seed).normal(0, sd, (size, size))


def blob(size, x=0.0, y=0.0, r=6.0, amp=60.0, seed=0, extra=()):
    """Defocused particle (dark core, bright halo) at (x, y) px from the centre; ``extra``: more (x, y, r)."""
    yy, xx = np.mgrid[0:size, 0:size]
    img = noise(size, seed)
    for (px_, py_, rr_) in [(x, y, r)] + list(extra):
        rr = np.hypot(xx - ((size - 1) / 2 + px_), yy - ((size - 1) / 2 + py_))
        img += -amp * np.exp(-0.5 * (rr / (0.7 * rr_)) ** 2) + 0.5 * amp * np.exp(-0.5 * ((rr - 1.7 * rr_) / (0.5 * rr_)) ** 2)
    return img


def make_ctx(tmp_path, render, params=None, mag=21500.0, beam=1e-4):
    """Context on the real AutoScriptInstrument (so every frame passes the camera guard). ``render(size, exposure,
    m)`` returns the pixels of each logged-camera frame. ``beam`` scales the screen current the guard derives
    the dose rate from (1 = the bright beam of the guard tests, where long exposures are over the well margin)."""
    from emloop.instrument.autoscript_tem import AutoScriptInstrument
    m = richer_fake()
    m.optics.magnification.available_values = [NS(nominal=v, magnification_sub_mode="SA", objective_lens_mode="HM")
                                               for v in MAGS]
    m.optics.magnification.value = m.optics.magnification.available_values[MAGS.index(mag)]
    m.optics.focusing.tem.defocus = 0.0
    orig = m.acquisition.acquire_camera_image

    def acquire(cam, size, exposure):
        res = orig(cam, size, exposure)
        if "ceta" in str(cam).lower():
            res.data = np.clip(render(size, exposure, m), 0, 65535).astype(np.uint16)
        res.metadata.optics.screen_current = 4.4e-9 * beam
        return res
    m.acquisition.acquire_camera_image = acquire
    m.detectors.screen.measure_current = lambda: 4.4e-9 * beam
    t = Trace(tmp_path)
    inst = AutoScriptInstrument(m, load_config(CONFIGS / "instruments/edmore_talos_300kv.yaml"), t)
    ctx = StageContext(inst, Belief(), {}, {}, t, None, Budget(), str(tmp_path), params=params or {})
    return ctx, m, t


def ceta_calls(m):
    return [c for c in m.acquisition.calls if "ceta" in c[0].lower()]


def guard_events(tmp_path):
    return [e for e in trmod.read(tmp_path / "trace.jsonl") if e.get("event") == "guard"]


# ---------------------------------------------------------------------------------------------- S2 re-grab ladder
def test_survey_regrabs_with_next_rung_on_empty_detection(tmp_path):
    # the particle only shows at >= 1 s (rung 1 = 4 x the nominal 0.3 s at 21.5 kx)
    render = lambda size, exposure, m: blob(size, 30.0, 20.0, r=3.0) if exposure >= 1.0 else noise(size)
    ctx, m, t = make_ctx(tmp_path, render, dict(size_px=512, isolation_radius_nm=550.0, max_relocate=1))
    x0, y0 = m.specimen.stage.position.x, m.specimen.stage.position.y
    res = survey.SurveyStage().run(ctx)
    t.close()
    calls = ceta_calls(m)
    assert res.status == "ok", res.note
    assert [c[2] for c in calls] == pytest.approx([0.3, 1.2])            # rung 0 empty -> rung 1, no third frame
    sel = ctx.belief.notes["selected"]
    assert sel["regrab_rung"] == 1 and not sel["on_support"]
    assert abs(sel["x_nm"] - 300.0) < 20 and abs(sel["y_nm"] - 200.0) < 20     # fake pixel size: 10 nm
    assert (m.specimen.stage.position.x, m.specimen.stage.position.y) != (x0, y0)   # moved to it, once
    assert m.optics.focusing.tem.defocus == pytest.approx(0.0)           # nominal defocus restored
    # every logged frame was authorised by the camera guard (one allowed verdict per vendor call)
    ok = [e for e in guard_events(tmp_path) if e["detector"] == "ceta" and e["allowed"]]
    assert len(ok) == len(calls)


def test_survey_ladder_exhausted_then_relocates_and_fails_cleanly(tmp_path):
    ctx, m, t = make_ctx(tmp_path, lambda size, exposure, m: noise(size),
                         dict(size_px=512, max_relocate=1, regrab_ladder=[[4.0, 1.0], [8.0, 2.0]]))
    defocus = []
    orig = m.acquisition.acquire_camera_image
    m.acquisition.acquire_camera_image = lambda cam, size, e: (defocus.append(m.optics.focusing.tem.defocus), orig(cam, size, e))[1]
    res = survey.SurveyStage().run(ctx)
    t.close()
    assert res.status == "failed" and "selected" not in ctx.belief.notes
    assert [c[2] for c in ceta_calls(m)] == pytest.approx([0.3, 1.2, 2.4] * 2)   # 3 rungs at 2 positions
    d = [x for x, c in zip(defocus, m.acquisition.calls) if "ceta" in c[0].lower()]
    assert d == pytest.approx([-20e-6, -20e-6, -40e-6] * 2)             # rung 2 doubles the contrast offset
    assert m.optics.focusing.tem.defocus == pytest.approx(0.0)


def test_survey_does_not_regrab_when_candidates_exist_but_none_qualifies(tmp_path):
    # a clear particle far outside the central area (max_dist_frac): more exposure would not change the verdict
    ctx, m, t = make_ctx(tmp_path, lambda size, exposure, m: blob(size, 110.0, 0.0),
                         dict(size_px=512, max_relocate=1, max_dist_frac=0.2))
    res = survey.SurveyStage().run(ctx)
    t.close()
    assert res.status == "failed"
    assert [c[2] for c in ceta_calls(m)] == pytest.approx([0.3, 0.3])    # one nominal frame per position


def test_rank_falls_back_to_particles_on_the_support():
    base = dict(size_nm=25, kind=0, isolation_nm=0.0, on_support=1.0)
    on = [dict(base, x_nm=-240, y_nm=80, confidence=0.99, neighbour_nm=72.0),
          dict(base, x_nm=380, y_nm=520, confidence=0.59, neighbour_nm=160.0),
          dict(base, x_nm=100, y_nm=0, confidence=0.3, neighbour_nm=500.0)]       # below c_min
    r = survey.rank(on, 2800.0, dict(survey.DEFAULTS))
    assert [round(c["x_nm"]) for c in r] == [-240, 380] and all(c["on_support_tier"] for c in r)
    assert survey.rank(on, 2800.0, dict(survey.DEFAULTS, allow_on_support=False)) == []
    free = dict(size_nm=25, kind=0, isolation_nm=150.0, on_support=0.0, x_nm=600, y_nm=0, confidence=0.6)
    r = survey.rank(on + [free], 2800.0, dict(survey.DEFAULTS))               # a free particle always wins
    assert len(r) == 1 and r[0]["x_nm"] == 600 and not r[0]["on_support_tier"] and r[0]["tier"] == "central"
    # ... also one beyond the central area (0.4 of the field) but inside max_dist_frac_far, before any on the support
    far = dict(free, x_nm=900, y_nm=900)                                       # 1273 nm from the centre of a 2800 nm field
    r = survey.rank(on + [far], 2800.0, dict(survey.DEFAULTS))
    assert len(r) == 1 and r[0]["tier"] == "far" and r[0]["iso_eff_nm"] == 150.0
    assert [c["tier"] for c in survey.rank(on + [far, free], 2800.0, dict(survey.DEFAULTS))] == ["central"]
    assert survey.rank([dict(free, x_nm=1390, y_nm=0)], 2800.0, dict(survey.DEFAULTS)) == []      # too close to the edge
    # a chain of detections along a strand (elongated group) is not a particle on the support
    chain = dict(base, x_nm=0, y_nm=50, confidence=0.99, neighbour_nm=300.0, elongation=3.3)
    r = survey.rank(on + [chain], 2800.0, dict(survey.DEFAULTS))
    assert [round(c["x_nm"]) for c in r] == [-240, 380]


# ---------------------------------------------------------------------------------------------- S3 re-grab ladder
def test_centre_loop_regrabs_then_keeps_the_rung(tmp_path, monkeypatch):
    ctx, m, t = make_ctx(tmp_path, lambda size, exposure, m: noise(size), mag=150000.0)
    seen = []

    def locate(ctx_, f, guess, win):
        seen.append(m.optics.focusing.tem.defocus)
        valid = len(seen) >= 3                                    # invalid at rungs 0 and 1, valid at rung 2
        return np.array([2.0, 1.0]), 1.0, valid, {"contrast": 9.0 if valid else 0.0}
    monkeypatch.setattr(centre, "locate", locate)
    out = centre.centre_loop(ctx, Cost(), 150000.0, -4000.0, 120.0, 8.0, 4, (0.0, 0.0), 512, "S3",
                             regrab={"regrab_ladder": [[2.0, 1.0], [4.0, 2.0]]})
    t.close()
    assert out["ok"] and out["regrab_rung"] == 2 and "reason" not in out
    assert [c[2] for c in ceta_calls(m)] == pytest.approx([2.0, 4.0, 8.0])   # 150 kx nominal 2 s -> 4 s -> 8 s
    assert seen == pytest.approx([-4e-6, -4e-6, -8e-6])
    assert m.optics.focusing.tem.defocus == pytest.approx(0.0)


def test_centre_loop_fails_with_reason_when_the_ladder_is_exhausted(tmp_path, monkeypatch):
    ctx, m, t = make_ctx(tmp_path, lambda size, exposure, m: noise(size), mag=150000.0)
    monkeypatch.setattr(centre, "locate", lambda c, f, g, w: (np.array([np.nan, np.nan]), np.inf, False, {"contrast": 0.0}))
    out = centre.centre_loop(ctx, Cost(), 150000.0, -4000.0, 120.0, 8.0, 4, (0.0, 0.0), 512, "S3",
                             regrab={"regrab_ladder": [[2.0, 1.0], [4.0, 2.0]]})
    t.close()
    assert not out["ok"] and "reason" in out and len(ceta_calls(m)) == 3
    # exposure is capped at the detector's declared range (10 s), whatever the ladder asks for
    ctx2, m2, t2 = make_ctx(tmp_path / "b", lambda size, exposure, m: noise(size), mag=320000.0)
    monkeypatch.setattr(centre, "locate", lambda c, f, g, w: (np.array([np.nan, np.nan]), np.inf, False, {"contrast": 0.0}))
    centre.centre_loop(ctx2, Cost(), 320000.0, 150.0, 60.0, 5.0, 1, (0.0, 0.0), 512, "x", regrab={"regrab_ladder": [[4.0, 1.0]]})
    t2.close()
    assert max(c[2] for c in ceta_calls(m2)) <= 10.0


def test_ladder_exposures_stay_under_the_guard_dose_bound(tmp_path, monkeypatch):
    # bright beam: the guard allows ~0.08 s per frame here; the ladder asks for 2, 4 and 8 s and must not get them
    ctx, m, t = make_ctx(tmp_path, lambda size, exposure, m: noise(size), mag=150000.0, beam=1.0)
    monkeypatch.setattr(centre, "locate", lambda c, f, g, w: (np.array([np.nan, np.nan]), np.inf, False, {"contrast": 0.0}))
    centre.centre_loop(ctx, Cost(), 150000.0, -4000.0, 120.0, 8.0, 4, (0.0, 0.0), 512, "S3",
                       regrab={"regrab_ladder": [[2.0, 1.0], [4.0, 2.0]]})
    t.close()
    ev = [e for e in guard_events(tmp_path) if e["detector"] == "ceta"]
    assert [e["rule"] for e in ev if not e["allowed"]].count("over_exposure") == 3     # each rung asked, each refused
    calls = ceta_calls(m)
    assert len(calls) == 3 and max(c[2] for c in calls) < 0.2                          # ... and was shortened


# ---------------------------------------------------------------------------------------------- identity in S3 / S7
FAKE_PX = 10.0                       # nm/px of the fake camera
GAIN = 0.84                          # realised fraction of a stage move in the simulated world (= the configured prior)


def world(objs_nm, gone_after_move=(), appear_after_move=()):
    """render() of a world whose content moves with the fake stage through the configured stage->image map.
    ``objs_nm``: (x, y) image offsets at the start. After the first stage move, ``gone_after_move`` (indices)
    vanish and ``appear_after_move`` (x, y at the start) appear."""
    from emloop.stages import imaging as im
    st = {}

    def render(size, exposure, m):
        K = im.K_stage_to_image(load_config(CONFIGS / "instruments/edmore_talos_300kv.yaml"))
        pos = np.array([m.specimen.stage.position.x, m.specimen.stage.position.y]) * 1e9
        st.setdefault("p0", pos)
        d = GAIN * (K @ (pos - st["p0"]))
        moved = np.hypot(*d) > 1e-6
        objs = [o for i, o in enumerate(objs_nm) if not (moved and i in gone_after_move)]
        objs += list(appear_after_move) if moved else []
        pts = [((o[0] + d[0]) / FAKE_PX, (o[1] + d[1]) / FAKE_PX, 3.0) for o in objs]
        seed = int(abs(pos[0]) + abs(pos[1])) % 1000 + len(st)
        return blob(size, *pts[0], seed=seed, extra=pts[1:]) if pts else noise(size, seed)
    return render


def start_tracking(ctx, xy_nm, mag=150000.0, dfo=-4000.0):
    """What S2 does: store the reference of the selected particle (frame at the centring conditions)."""
    from emloop.stages import imaging as im
    im.set_mag(ctx, mag, "test")
    f = im.grab(ctx, Cost(), "reference", 512)
    cands, _ = im.particles(ctx, f)
    c = min(cands, key=lambda c: np.hypot(c["x_nm"] - xy_nm[0], c["y_nm"] - xy_nm[1]))
    assert np.hypot(c["x_nm"] - xy_nm[0], c["y_nm"] - xy_nm[1]) < 2 * FAKE_PX
    centre.remember(ctx, f, (c["x_nm"], c["y_nm"]), c["size_nm"], mag, dfo)
    return c


def test_centre_loop_confirms_the_selected_particle_through_its_moves(tmp_path):
    # the target 400 nm off-centre and a look-alike neighbour 600 nm from it
    ctx, m, t = make_ctx(tmp_path, world([(400.0, -300.0), (-200.0, -300.0)]), mag=150000.0)
    start_tracking(ctx, (400.0, -300.0))
    out = centre.centre_loop(ctx, Cost(), 150000.0, -4000.0, 1200.0, 30.0, 4, (400.0, -300.0), 512, "S3",
                             expect_sigma_nm=20.0)
    t.close()
    assert out["ok"] and "reason" not in out, out
    assert set(out["identity"]) == {"confirmed"} and len(out["identity"]) >= 2
    assert np.hypot(*out["offset_nm"]) < 30.0
    assert ctx.belief.notes["identity"] == "confirmed" and "identity_reselected" not in ctx.belief.notes
    est = [e for e in trmod.read(tmp_path / "trace.jsonl") if e.get("event") == "estimate" and e.get("identity")]
    assert est and all(e["identity"] == "confirmed" and e["identity_ncc"] >= 0.3 for e in est)


def test_centre_loop_does_not_adopt_a_neighbour_after_its_own_move(tmp_path):
    # after the first centring move the target is gone; a look-alike that was never in the first frame sits 250 nm
    # from where the target should be. The old locator (nearest confident blob in the window) would centre on it.
    ctx, m, t = make_ctx(tmp_path, world([(400.0, -300.0)], gone_after_move=(0,), appear_after_move=[(650.0, -300.0)]),
                         mag=150000.0)
    start_tracking(ctx, (400.0, -300.0))
    moves = []
    orig = centre.im.move_stage_nm
    centre.im.move_stage_nm = lambda c, mv, why: (moves.append(np.array(mv)), orig(c, mv, why))[1]
    try:
        out = centre.centre_loop(ctx, Cost(), 150000.0, -4000.0, 1200.0, 30.0, 4, (400.0, -300.0), 512, "S3",
                                 expect_sigma_nm=20.0)
    finally:
        centre.im.move_stage_nm = orig
    t.close()
    assert not out["ok"] and "identity lost" in out["reason"], out
    assert out["identity"][0] == "confirmed" and out["identity"][-1] == "lost"
    assert len(moves) == 1                                     # the first (legitimate) move only: no move to the neighbour
    assert ctx.belief.notes["identity"] == "lost"


def test_handover_frame_may_reselect_and_says_so(tmp_path):
    # hand-over (first frame of a loop): the selected particle is not where the solver expects it (gate 3 x 20 nm),
    # another particle is 300 nm away inside the search window -> re-selected, recorded, never "confirmed"
    ctx, m, t = make_ctx(tmp_path, world([(300.0, 0.0)]), mag=150000.0)
    start_tracking(ctx, (300.0, 0.0))
    out = centre.centre_loop(ctx, Cost(), 150000.0, -4000.0, 1200.0, 30.0, 4, (0.0, 0.0), 512, "S3", expect_sigma_nm=20.0)
    t.close()
    assert out["ok"] and out["identity"][0] == "reselected" and set(out["identity"][1:]) == {"confirmed"}
    assert ctx.belief.notes["identity_reselected"] == 1


def test_s3_status_is_degraded_when_the_particle_was_reselected(tmp_path, monkeypatch):
    seq = iter([dict(ok=True, offset_nm=[1.0, 1.0], sigma_nm=1.0, identity=["reselected", "confirmed"]),
                dict(ok=True, offset_nm=[0.5, 0.5], sigma_nm=1.0, identity=["confirmed", "confirmed"])])
    monkeypatch.setattr(centre, "centre_loop", lambda *a, **k: next(seq))
    ctx, m, t = make_ctx(tmp_path, lambda size, exposure, m: noise(size))
    res = centre.CentreStage().run(ctx)
    assert res.status == "degraded" and res.criteria["identity_confirmed"] == (3, 4, False)
    assert "1 re-selected" in res.note
    seq = iter([dict(ok=True, offset_nm=[1.0, 1.0], sigma_nm=1.0, identity=["confirmed"])] * 2)
    res = centre.CentreStage().run(ctx)
    t.close()
    assert res.status == "ok" and res.criteria["identity_confirmed"][2]


def test_expected_shift_comes_from_the_centring_solver():
    from emloop.solvers import centring
    K = np.array([[0.0, 1.0], [-1.0, 0.0]])
    d, s = centring.expected_shift_after_move([100.0, 0.0], K, gain=0.84, gain_sigma=0.12, floor_nm=8.0)
    assert d == pytest.approx([0.0, -84.0]) and s == pytest.approx(np.hypot(12.0, 8.0))
    mv = centring.stage_move_for_offset([30.0, -40.0], K, gain=0.84)
    pred, sig = centring.predicted_offset([30.0, -40.0], 2.0, mv, K, 0.84, 0.12, 8.0)
    assert pred == pytest.approx([0.0, 0.0], abs=1e-9)
    assert sig == pytest.approx(np.sqrt((0.12 * 50.0 / 0.84) ** 2 + 8.0 ** 2 + 2.0 ** 2))   # a 50 nm displacement


# ---------------------------------------------------------------------------------------------- S7 without a particle
def test_s7_does_not_focus_when_no_particle_is_centred(tmp_path, monkeypatch):
    from emloop.stages import focus
    ctx, m, t = make_ctx(tmp_path, lambda size, exposure, m: noise(size), mag=150000.0)
    monkeypatch.setattr(focus, "centre_loop", lambda *a, **k: dict(ok=False, offset_nm=None, sigma_nm=None, identity=["lost"],
                                                                   reason="identity lost: test"))
    res = focus.FocusStage().run(ctx)
    t.close()
    assert res.status == "failed" and "focus not attempted" in res.note
    assert m.acquisition.calls == []                            # no focus frame "on the field anyway"
    assert ctx.belief.notes["particle_centred"] is False and not ctx.belief.has("defocus_offset_nm")


def test_pipeline_s7_requires_a_centred_particle_and_final_image_is_still_written(tmp_path, monkeypatch):
    import yaml
    import emloop.stages as reg
    from emloop.core.interfaces import StageResult
    from emloop.instrument.autoscript_tem import AutoScriptInstrument
    from emloop.supervisor import run_pipeline
    pipe = yaml.safe_load((CONFIGS / "pipeline.yaml").read_text())
    s7 = next(s for s in pipe["stages"] if s["name"] == "S7_focus")
    assert {"stage": "S3_centre", "status": ["ok", "degraded"]} in s7["requires"]
    s8 = next(s for s in pipe["stages"] if s["name"] == "S8_hrtem")
    assert s8.get("always") and not s8.get("requires")
    # the real pipeline with S1-S6 replaced by stubs: S2 finds nothing, S3 fails -> S7 skipped, S8 writes the image
    ran = []

    class Stub:
        requires = frozenset()

        def __init__(self, name):
            self.name = name

        def run(self, ctx):
            ran.append(self.name)
            return StageResult("failed", ctx.belief, note="stub")
    keep = ("reset", "hrtem", "skip")
    orig = reg.resolve
    monkeypatch.setattr("emloop.supervisor.resolve",
                        lambda mod, name: orig(mod, name) if mod in keep else (Stub(name), None))
    for s in pipe["stages"]:
        if s["name"] == "S3_centre":
            s["requires"] = []                                    # let S3 run (and fail) although S2 selected nothing
    p = tmp_path / "pipe.yaml"
    p.write_text(yaml.safe_dump(pipe))
    m = richer_fake()
    res = run_pipeline(lambda cfg, tr: AutoScriptInstrument(m, cfg, tr), "MgO_small_cubes", str(tmp_path / "run"), str(p))
    st = {s["stage"]: (s["status"], s["note"]) for s in res["stages"]}
    assert st["S3_centre"][0] == "failed" and "S7_focus" not in ran
    assert st["S7_focus"][0] == "skipped" and "S3_centre failed" in st["S7_focus"][1]
    assert st["S8_hrtem"][0] in ("ok", "degraded") and res["final_image"] and os.path.isfile(res["final_image"])
    assert res["images"] and all(os.path.isfile(i) for i in res["images"])
