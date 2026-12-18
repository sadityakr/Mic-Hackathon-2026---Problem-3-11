"""Supervisor guarantees offline, with a fake AutoScript client: never raises, >= 1 image, ends imaging at HRTEM mag."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("autoscript_tem_microscope_client")

from emloop.core import trace as tr  # noqa: E402
from emloop.supervisor import run_pipeline  # noqa: E402
sys_path_fix = __import__("sys").path.insert(0, __import__("os").path.dirname(__file__))
from test_guard import fake_client  # noqa: E402


def richer_fake():
    m = fake_client()
    m.optics.magnification.available_values = [NS(nominal=v, magnification_sub_mode="SA", objective_lens_mode="HM")
                                               for v in (9500.0, 150000.0, 660000.0)]
    m.optics.magnification.value = m.optics.magnification.available_values[2]     # carried over: 660 kx
    st = {"stop": "Retracted"}
    m.optics.beam_stopper = NS(insert=lambda: st.update(stop="Inserted"), retract=lambda: st.update(stop="Retracted"))
    m.optics.beam_stopper.insertion_state = "Retracted"
    obj = NS(insertion_state="Inserted")
    obj.retract = lambda: setattr(obj, "insertion_state", "Retracted")
    obj.insert = lambda: setattr(obj, "insertion_state", "Inserted")
    m.optics.aperture_mechanisms.objective = obj
    sa = NS(insertion_state="Retracted", retract=lambda: None, insert=lambda: None)
    m.optics.aperture_mechanisms.get_mechanism = lambda n: sa
    m.specimen.stage.position.z = 5e-6
    m.optics.focusing.tem.defocus = -1e-5
    return m


TEST_PIPE = """
instrument: instruments/edmore_talos_300kv.yaml
specimen_priors: specimens/mlm3_3_11.yaml
priors: on
run_budget: {max_wall_s: 900, reserve_s: 120, max_frames: 120}
stages:
  - {name: S0_reset, stage: reset}
  - {name: S1_placeholder, stage: skip}
  - {name: S5_absent, stage: no_such_stage_module}
  - {name: S6_absent, stage: no_such_stage_module_either}
  - {name: S8_hrtem, stage: hrtem, always: true, params: {mag: 660000.0, size_px: 512, exposure_s: 0.5, probe_mag: 150000.0}}
"""


def pipe(tmp_path):
    p = tmp_path / "pipeline_test.yaml"
    p.write_text(TEST_PIPE)
    return str(p)


def make(m):
    from emloop.instrument.autoscript_tem import AutoScriptInstrument
    return lambda cfg, t: AutoScriptInstrument(m, cfg, t)


def test_skeleton_runs_resets_and_writes_final(tmp_path):
    m = richer_fake()
    res = run_pipeline(make(m), "MgO_small_cubes", str(tmp_path / "run"), pipe(tmp_path))
    assert res["images"] and all((tmp_path / p).exists() or __import__("os").path.exists(p) for p in res["images"])
    assert res["final_image"] is not None
    assert m.specimen.stage.position.z == 0.0 and m.optics.aperture_mechanisms.objective.insertion_state == "Retracted"
    assert m.optics.magnification.value.nominal == 660000.0
    st = {s["stage"]: s["status"] for s in res["stages"]}
    assert st["S0_reset"] == "ok" and st["S8_hrtem"] == "ok" and st["S1_placeholder"] == "skipped"
    # S5/S6 absent (diffraction stages missing or failed): the run still ends with focus set and the final image
    assert st["S5_absent"] == "skipped" and st["S6_absent"] == "skipped"
    ev = tr.read(tmp_path / "run" / "trace.jsonl")
    assert sum(1 for e in ev if e["event"] == "stage_start") == len(res["stages"])
    assert any(e["event"] == "guard" and e["allowed"] for e in ev)
    # S8 defocus: Scherzer with Cs 1.3 mm from metadata
    assert m.optics.focusing.tem.defocus == pytest.approx(-60.7e-9, abs=0.3e-9)


def test_never_raises_when_instrument_breaks(tmp_path):
    def boom(cfg, t):
        raise RuntimeError("no microscope")
    res = run_pipeline(boom, "x", str(tmp_path))
    assert res["images"] and res["rule_compliant_image"] is False


def test_stage_exception_still_images(tmp_path):
    m = richer_fake()
    def bad(*a, **k):
        raise RuntimeError("camera dead")
    m.acquisition.acquire_camera_image = bad
    res = run_pipeline(make(m), None, str(tmp_path / "run"), pipe(tmp_path))
    assert res["images"] and res["final_image"] is None
    assert "placeholder" in res["images"][0]


def test_priors_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("EMLOOP_PRIORS", "off")
    res = run_pipeline(make(richer_fake()), "MgO_small_cubes", str(tmp_path / "a"), pipe(tmp_path))
    assert res["priors"] == "off"
    monkeypatch.setenv("EMLOOP_PRIORS", "on")
    res = run_pipeline(make(richer_fake()), "MgO_small_cubes", str(tmp_path / "b"), pipe(tmp_path))
    assert res["priors"] == "on"


class _Raises:
    name = "x"
    requires = frozenset()
    provides = frozenset()

    def run(self, ctx):
        raise RuntimeError("diffraction stage crashed")


def test_failed_diffraction_stage_still_focus_and_final(tmp_path, monkeypatch):
    import emloop.stages as reg
    orig = reg.resolve
    monkeypatch.setattr("emloop.supervisor.resolve",
                        lambda mod, name: (_Raises(), None) if mod == "no_such_stage_module" else orig(mod, name))
    m = richer_fake()
    res = run_pipeline(make(m), "MgO_small_cubes", str(tmp_path / "run"), pipe(tmp_path))
    st = {s["stage"]: s["status"] for s in res["stages"]}
    assert st["S5_absent"] == "failed" and st["S8_hrtem"] == "ok" and res["final_image"]
    assert m.optics.focusing.tem.defocus == pytest.approx(-60.7e-9, abs=0.3e-9)


def test_s8_recentre_uses_b_locator_and_moves_once(tmp_path, monkeypatch):
    from emloop.core import Belief, Budget, StageContext, Trace, load_config
    from emloop.instrument.autoscript_tem import AutoScriptInstrument
    from emloop.stages import centre, hrtem
    from emloop.supervisor import CONFIGS
    m = richer_fake()
    m.optics.magnification.available_values.append(NS(nominal=320000.0, magnification_sub_mode="SA",
                                                      objective_lens_mode="HM"))
    m.optics.magnification.value = m.optics.magnification.available_values[-1]
    cfg = load_config(CONFIGS / "instruments/edmore_talos_300kv.yaml")
    t = Trace(tmp_path)
    inst = AutoScriptInstrument(m, cfg, t)
    b = Belief()
    b.set("particle_offset_nm", [0.0, 0.0], [1.0, 1.0])
    offs = iter([np.array([12.0, 0.0]), np.array([1.0, 0.5])])
    monkeypatch.setattr(centre, "locate", lambda ctx, f, g, w: (next(offs), 1.0, True, {}))
    ctx = StageContext(inst, b, {}, {}, t, None, Budget(), str(tmp_path))
    x0 = m.specimen.stage.position.x
    out = hrtem.recentre(ctx, dict(hrtem.DEFAULTS))
    assert out["moves"] == 1 and out["ok"] and m.specimen.stage.position.x != x0


def test_s0_reset_ok_in_imaging_skips_camera_length(tmp_path):
    from emloop.core import Belief, Budget, StageContext, Trace, load_config
    from emloop.instrument.autoscript_tem import AutoScriptInstrument
    from emloop.stages.reset import ResetStage
    from emloop.supervisor import CONFIGS
    m = richer_fake()
    calls = []

    class CL:                                                # vendor: camera length only in diffraction mode
        @property
        def value(self):
            raise RuntimeError("Camera length is only available in diffraction mode.")

        @value.setter
        def value(self, v):
            calls.append(v)
            raise RuntimeError("Camera length is only available in diffraction mode.")
        available_values = [NS(nominal=0.33)]
    m.optics.camera_length = CL()
    cfg = load_config(CONFIGS / "instruments/edmore_talos_300kv.yaml")
    t = Trace(tmp_path)
    inst = AutoScriptInstrument(m, cfg, t)
    res = ResetStage().run(StageContext(inst, Belief(), {}, {}, t, None, Budget(), str(tmp_path)))
    assert res.status == "ok" and calls == []
    assert m.specimen.stage.position.z == 0.0


REQ_PIPE = """
instrument: instruments/edmore_talos_300kv.yaml
specimen_priors: specimens/mlm3_3_11.yaml
priors: on
run_budget: {max_wall_s: 900, reserve_s: 120, max_frames: 120}
stages:
  - {name: S0_reset, stage: reset}
  - {name: S3_centre, stage: centre_fake}
  - {name: S4_beam_tilt, stage: tilt_fake, requires: [{stage: S3_centre, status: [ok, degraded]}]}
  - {name: S6_orientation, stage: tilt_fake, requires: [{note: selected}, {belief: particle_offset_nm}]}
  - {name: S7_focus, stage: focus_fake}
  - {name: S8_hrtem, stage: hrtem, always: true, params: {mag: 660000.0, size_px: 512, exposure_s: 0.5, probe_mag: 150000.0}}
"""


class _Status:
    requires = frozenset()

    def __init__(self, status, ran):
        self.status, self.ran = status, ran

    def run(self, ctx):
        from emloop.core.interfaces import StageResult
        self.ran.append(self.status)
        return StageResult(self.status, ctx.belief, note="fake")


def test_requires_skips_stages_after_failed_centring(tmp_path, monkeypatch):
    """Breaker finding 2: S3 failed -> S4/S6 skipped with a reason, focus and the final image still run."""
    import emloop.stages as reg
    orig, ran = reg.resolve, []
    fakes = {"centre_fake": "failed", "tilt_fake": "ok", "focus_fake": "ok"}
    monkeypatch.setattr("emloop.supervisor.resolve",
                        lambda mod, name: (_Status(fakes[mod], ran), None) if mod in fakes else orig(mod, name))
    p = tmp_path / "req.yaml"
    p.write_text(REQ_PIPE)
    res = run_pipeline(make(richer_fake()), "MgO_small_cubes", str(tmp_path / "run"), str(p))
    st = {s["stage"]: (s["status"], s["note"]) for s in res["stages"]}
    assert st["S4_beam_tilt"][0] == "skipped" and "S3_centre failed" in st["S4_beam_tilt"][1]
    assert st["S6_orientation"][0] == "skipped" and "note selected" in st["S6_orientation"][1] \
        and "belief particle_offset_nm" in st["S6_orientation"][1]
    assert st["S7_focus"][0] == "ok" and st["S8_hrtem"][0] == "ok" and res["final_image"]
    assert ran == ["failed", "ok"]                                    # S3 and S7 ran; S4 and S6 did not


def test_requires_entries():
    from emloop.supervisor import Supervisor
    sup = Supervisor.__new__(Supervisor)
    from emloop.core.belief import Belief
    sup.belief, sup.status = Belief(), {"S3_centre": "degraded"}
    assert sup.unmet({"stage": "S3_centre", "status": ["ok", "degraded"]}) is None
    assert sup.unmet({"stage": "S5_diff_setup"}) == "S5_diff_setup not run (needs ok/degraded)"
    sup.belief.notes["particle_centred"] = False
    assert sup.unmet({"note": "particle_centred", "equals": True}) is not None
    sup.belief.set("particle_offset_nm", [0.0, 0.0], [100.0, 100.0], cause="t")
    assert sup.unmet({"belief": "particle_offset_nm", "max_sigma": 20}) is None
    assert sup.unmet({"belief": "particle_offset_nm", "max_sigma": 5}) is not None


def test_trace_never_appends_to_a_previous_run(tmp_path):
    from emloop.core.trace import Trace, read
    t = Trace(tmp_path); t.note("run 1"); t.close()
    t2 = Trace(tmp_path); t2.note("run 2"); t2.close()
    assert t2.rotated and (tmp_path / t2.rotated).is_file()
    assert [e["text"] for e in read(tmp_path / "trace.jsonl") if e["event"] == "note"] == ["run 2"]


def test_vendor_call_deadline_and_timeout():
    import time as _t
    from emloop.core.types import Action
    from emloop.instrument.autoscript_tem import AutoScriptInstrument, VendorDeadline, VendorTimeout
    from test_guard import CFG
    inst = AutoScriptInstrument(fake_client(), CFG)
    inst.call_deadline = _t.time() - 1
    with pytest.raises(VendorDeadline):
        inst.apply(Action("defocus", 1e-7))
    inst.call_deadline = None
    inst.call_timeout = 0.2
    with pytest.raises(VendorTimeout):
        inst._vcall(lambda: _t.sleep(2))
    assert inst._vcall(lambda: 7) == 7


class _LeavesDiffraction:
    requires = frozenset()

    def run(self, ctx):
        from emloop.core.interfaces import StageResult
        from emloop.core.types import Action
        inst = ctx.instrument
        ctx.belief.notes["s5_saved"] = {"spot": inst.read("spot"), "intensity": inst.read("intensity")}
        inst.apply(Action("spot", 9)); inst.apply(Action("intensity", 0.48))
        inst.apply(Action("projector_mode", "diffraction")); inst.apply(Action("beam_stop", "inserted"))
        ctx.belief.notes["diff_ready"] = True
        raise RuntimeError("restore_imaging raised")


def test_supervisor_forces_safe_imaging_after_failed_restore(tmp_path, monkeypatch):
    import emloop.stages as reg
    orig, seen = reg.resolve, {}

    class _Probe:
        requires = frozenset()

        def run(self, ctx):
            from emloop.core.interfaces import StageResult
            i = ctx.instrument
            seen.update(mode=i.read("projector_mode"), stop=i.read("beam_stop"), spot=i.read("spot"),
                        intensity=i.read("intensity"))
            return StageResult("ok", ctx.belief)
    fakes = {"diff_fake": _LeavesDiffraction, "focus_fake": _Probe}
    monkeypatch.setattr("emloop.supervisor.resolve",
                        lambda mod, name: (fakes[mod](), None) if mod in fakes else orig(mod, name))
    p = tmp_path / "p.yaml"
    p.write_text(TEST_PIPE.replace("  - {name: S5_absent, stage: no_such_stage_module}\n",
                                   "  - {name: S6_x, stage: diff_fake}\n  - {name: S7_x, stage: focus_fake, mode: imaging}\n"))
    m = richer_fake()
    spot0, int0 = m.optics.spot_size_index, m.optics.intensity
    res = run_pipeline(make(m), "MgO_small_cubes", str(tmp_path / "run"), str(p))
    assert seen == {"mode": "imaging", "stop": "retracted", "spot": spot0, "intensity": int0}
    assert res["final_image"]


RECOVER_PIPE = """
instrument: instruments/edmore_talos_300kv.yaml
specimen_priors: specimens/mlm3_3_11.yaml
priors: on
run_budget: {max_wall_s: 900, reserve_s: 120, max_frames: 100}
recovery:
  s6_no_move: {enabled: %s, max: 1, max_elapsed_s: 300, prefer: largest, rerun: [S3_centre, S6_orientation],
               extra_frames: 50}
stages:
  - {name: S0_reset, stage: reset}
  - {name: S2_survey, stage: survey_fake}
  - {name: S3_centre, stage: centre_fake}
  - {name: S6_orientation, stage: orient_fake, requires: [{stage: S3_centre, status: [ok, degraded]}]}
  - {name: S8_hrtem, stage: hrtem, always: true, params: {mag: 660000.0, size_px: 512, exposure_s: 0.5, probe_mag: 150000.0}}
"""


class _Scripted:
    """Fake stage: plays a list of (status, outcome) and can set belief notes."""
    requires = frozenset()

    def __init__(self, name, script, ran, notes=None):
        self.name, self.script, self.ran, self.notes = name, script, ran, notes or {}

    def run(self, ctx):
        from emloop.core.interfaces import StageResult
        ctx.belief.notes.update(self.notes)
        status, outcome = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        self.ran.append((self.name, status))
        return StageResult(status, ctx.belief, note="fake %s" % status, outcome=dict(outcome))


def _recover_run(tmp_path, monkeypatch, enabled, orient_script, queue=None):
    import emloop.stages as reg
    from emloop.stages import centre
    orig, ran, switched = reg.resolve, [], []
    queue = queue or [{"x_nm": 10.0, "y_nm": 0.0, "size_nm": 8.0, "shape": {}},
                      {"x_nm": -40.0, "y_nm": 5.0, "size_nm": 30.0, "shape": {}}]
    fakes = {"survey_fake": _Scripted("S2", [("ok", {})], ran,
                                      {"s2_candidate_queue": queue, "s2_survey_origin": {"stage_xy_nm": [0.0, 0.0]}}),
             "centre_fake": _Scripted("S3", [("ok", {})], ran),
             "orient_fake": _Scripted("S6", orient_script, ran)}
    monkeypatch.setattr("emloop.supervisor.resolve",
                        lambda mod, name: (fakes[mod], None) if mod in fakes else orig(mod, name))
    monkeypatch.setattr(centre, "switch_to_candidate",
                        lambda ctx, nxt, origin, p, label: switched.append(nxt["size_nm"]) or 5.0)
    p = tmp_path / "rec.yaml"
    p.write_text(RECOVER_PIPE % enabled)
    res = run_pipeline(make(richer_fake()), "MgO_small_cubes", str(tmp_path / "run"), str(p))
    return res, [r for r in ran if r[0] != "S2"], switched


NO_MOVE = ("failed", {"moves": 0, "entry_tilt_deg": [0.0, 0.0], "final_tilt_deg": [0.0, 0.0]})


def test_recovery_goes_to_the_largest_queued_candidate_once(tmp_path, monkeypatch):
    """ADR 0015: S6 failed without a stage tilt -> largest queued candidate, S3 + S6 again, only once."""
    res, ran, switched = _recover_run(tmp_path, monkeypatch, "true", [NO_MOVE, NO_MOVE, NO_MOVE])
    assert switched == [30.0]
    assert ran == [("S3", "ok"), ("S6", "failed"), ("S3", "ok"), ("S6", "failed")]
    assert [s.get("attempt") for s in res["stages"] if s["stage"] == "S6_orientation"] == [None, 2]
    assert res["final_image"]


def test_recovery_ignores_a_size_the_survey_does_not_believe(tmp_path, monkeypatch):
    """S2 size ranking marks merged groups of detections: their extent is not a crystal size."""
    queue = [{"x_nm": 10.0, "y_nm": 0.0, "size_nm": 12.0, "size_believed": True, "shape": {}},
             {"x_nm": -40.0, "y_nm": 5.0, "size_nm": 30.0, "size_believed": False, "shape": {}}]
    res, ran, switched = _recover_run(tmp_path, monkeypatch, "true", [NO_MOVE, ("ok", {"moves": 2})], queue)
    assert switched == [12.0]


def test_recovery_result_replaces_the_failed_attempt(tmp_path, monkeypatch):
    res, ran, switched = _recover_run(tmp_path, monkeypatch, "true", [NO_MOVE, ("ok", {"moves": 2})])
    assert switched == [30.0] and ran[-1] == ("S6", "ok")


def test_no_recovery_when_off_or_after_a_stage_move(tmp_path, monkeypatch):
    res, ran, switched = _recover_run(tmp_path, monkeypatch, "false", [NO_MOVE])
    assert switched == [] and ran == [("S3", "ok"), ("S6", "failed")]
    moved = ("failed", {"moves": 1, "entry_tilt_deg": [0.0, 0.0], "final_tilt_deg": [3.0, 1.0]})
    res, ran, switched = _recover_run(tmp_path, monkeypatch, "true", [moved])
    assert switched == [] and ran == [("S3", "ok"), ("S6", "failed")]


def test_recovery_env_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("EMLOOP_S6_RECOVER", "on")
    res, ran, switched = _recover_run(tmp_path, monkeypatch, "false", [NO_MOVE, ("ok", {"moves": 1})])
    assert switched == [30.0]
