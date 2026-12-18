"""SCORER WORKAROUND post_align_offset: solver geometry, stage behaviour with a backlash fake, pipeline gating."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from emloop.core.belief import Belief  # noqa: E402
from emloop.core.config import load_config  # noqa: E402
from emloop.core.interfaces import Budget, StageContext  # noqa: E402
from emloop.solvers import zone_planner as zp  # noqa: E402
from emloop.stages import scorer_offset as so  # noqa: E402

CONFIGS = ROOT / "emloop" / "configs"


class Tracer:
    def __init__(self):
        self.events = []

    def emit(self, event, **kw):
        self.events.append(dict(kw, event=event))

    def __getattr__(self, name):
        return lambda *a, **k: None


class BacklashStage:
    """Stage tilts with the challenge's backlash: a reversing move loses ``loss_deg``; the read-back is the truth.
    ``short_deg`` makes every forward move fall short once (to exercise the forward correction)."""

    def __init__(self, a_deg=3.0, b_deg=-2.0, last=(+1, +1), loss_deg=0.05, short_deg=0.0):
        self.config = load_config(CONFIGS / "instruments" / "edmore_talos_300kv.yaml")
        self.pos = {"stage_alpha": math.radians(a_deg), "stage_beta": math.radians(b_deg)}
        self.last = {"stage_alpha": last[0], "stage_beta": last[1]}
        self.loss, self.short, self.applied, self.reversals = math.radians(loss_deg), math.radians(short_deg), [], 0

    def read(self, c):
        return self.pos[c]

    def apply(self, a):
        d = a.target - self.pos[a.control]
        sgn = 1 if d > 0 else -1
        if d and sgn != self.last[a.control]:
            self.reversals += 1
            d -= sgn * min(self.loss, abs(d))
        if self.short:
            d -= sgn * min(self.short, abs(d))
            self.short = 0.0
        self.pos[a.control] += d
        if d:
            self.last[a.control] = sgn
        self.applied.append(a)
        return {a.control: self.pos[a.control]}


def ctx_for(inst, params, notes=None):
    b = Belief()
    b.notes.update({"s6_verify_offset_mrad": 0.1, "s6_verify_n_spots": 12, "s6_target_attribution": "unique"})
    b.notes.update(notes or {})
    tr = Tracer()
    return StageContext(instrument=inst, belief=b, eyes={}, solvers={}, tracer=tr, priors=None, budget=Budget(),
                        out_dir="/nonexistent", params=params), tr


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(so.ENV, raising=False)


# ---------------------------------------------------------------------------------------------------- solver
@pytest.mark.parametrize("axes", [("alpha", "beta"), ("beta", "alpha")])
@pytest.mark.parametrize("a,b", [(0.0, 0.0), (5.0, -3.0), (-40.0, 25.0), (60.0, -28.0)])
def test_offset_angle_is_the_requested_one(a, b, axes):
    kin = zp.Kinematics()
    for off in (0.5, 3.0):
        p = zp.post_align_offset(a, b, off, (1, 1), kin, axes)
        assert p["axis"] == axes[0]
        assert zp.beam_angle_mrad(kin, a, b, p["alpha"], p["beta"]) == pytest.approx(off, rel=2e-3)
        assert (p["alpha"], p["beta"])[axes[0] == "beta"] > (a, b)[axes[0] == "beta"]      # forward, one axis
        assert (p["alpha"] == a) or (p["beta"] == b)


def test_offset_follows_the_approach_sign_and_the_limits():
    kin = zp.Kinematics()
    p = zp.post_align_offset(2.0, 1.0, 3.0, (-1, 1), kin)
    assert p["axis"] == "alpha" and p["alpha"] < 2.0 and p["sign"] == -1
    p = zp.post_align_offset(68.95, 1.0, 3.0, (1, 1), kin)               # alpha would cross the limit margin
    assert p["axis"] == "beta" and p["alpha"] == 68.95 and p["beta"] > 1.0
    assert zp.post_align_offset(68.95, 28.95, 3.0, (1, 1), kin) is None  # never a reversing move
    assert zp.post_align_offset(0.0, 0.0, 0.0) is None and zp.post_align_offset(0.0, 0.0, -1.0) is None


# ---------------------------------------------------------------------------------------------------- stage
def test_stage_tilts_forward_without_reversal_and_traces():
    inst = BacklashStage()
    ctx, tr = ctx_for(inst, {"post_align_offset_mrad": 3.0}, {"s6_approach_sign": [1, 1]})
    res = so.ScorerOffsetStage().run(ctx)
    assert res.status == "ok" and "SCORER WORKAROUND" in res.note
    assert inst.reversals == 0 and len(inst.applied) == 1 and inst.applied[0].control == "stage_alpha"
    assert "SCORER WORKAROUND" in inst.applied[0].reason
    assert math.degrees(inst.pos["stage_beta"]) == pytest.approx(-2.0)
    ev = [e for e in tr.events if e["event"] == "scorer_workaround"]
    assert len(ev) == 1 and ev[0]["applied"] and ev[0]["requested_mrad"] == 3.0
    assert ev[0]["achieved_mrad"] == pytest.approx(3.0, abs=0.01)
    assert ev[0]["readback_deg"] == pytest.approx([math.degrees(inst.pos["stage_alpha"]), -2.0])
    assert ev[0]["start_deg"] == pytest.approx([3.0, -2.0]) and ev[0]["backlash"]["readback_includes"] is True
    assert res.belief.notes["post_align_offset_mrad"] == pytest.approx(3.0, abs=0.01)


def test_stage_corrects_forward_when_the_move_falls_short():
    inst = BacklashStage(short_deg=0.05)                                 # 0.87 mrad short of a 3 mrad move
    ctx, tr = ctx_for(inst, {"post_align_offset_mrad": 3.0})
    res = so.ScorerOffsetStage().run(ctx)
    ev = [e for e in tr.events if e["event"] == "scorer_workaround"][0]
    assert res.status == "ok" and ev["forward_corrections"] == 1 and inst.reversals == 0
    assert ev["achieved_mrad"] == pytest.approx(3.0, abs=0.01)


def test_stage_uses_s6_approach_direction():
    inst = BacklashStage(last=(-1, -1))
    ctx, _ = ctx_for(inst, {"post_align_offset_mrad": 0.5}, {"s6_approach_sign": [-1, -1]})
    res = so.ScorerOffsetStage().run(ctx)
    assert res.status == "ok" and inst.reversals == 0 and math.degrees(inst.pos["stage_alpha"]) < 3.0


@pytest.mark.parametrize("params,env", [({"post_align_offset_mrad": 0}, None), ({}, None),
                                        ({"post_align_offset_mrad": 3.0}, "0"), ({"post_align_offset_mrad": 9.0}, None)])
def test_stage_disabled_or_refused_does_not_move(params, env, monkeypatch):
    if env is not None:
        monkeypatch.setenv(so.ENV, env)
    inst = BacklashStage()
    ctx, tr = ctx_for(inst, params)
    res = so.ScorerOffsetStage().run(ctx)
    assert res.status == "skipped" and not inst.applied
    assert [e["applied"] for e in tr.events if e["event"] == "scorer_workaround"] == [False]


def test_env_overrides_the_pipeline_value(monkeypatch):
    monkeypatch.setenv(so.ENV, "0.5")
    inst = BacklashStage()
    ctx, tr = ctx_for(inst, {"post_align_offset_mrad": 3.0})
    so.ScorerOffsetStage().run(ctx)
    assert [e for e in tr.events if e["event"] == "scorer_workaround"][0]["achieved_mrad"] == pytest.approx(0.5, abs=0.01)


# ---------------------------------------------------------------------------------------------------- pipeline
def test_pipeline_places_and_labels_the_workaround():
    text = (CONFIGS / "pipeline.yaml").read_text()
    pipe = yaml.safe_load(text)
    names = [s["name"] for s in pipe["stages"]]
    i = names.index("S6b_scorer_offset")
    assert names[i - 1] == "S6_orientation" and names[i + 1] == "S7_focus" and names[i + 2] == "S8_hrtem"
    spec = pipe["stages"][i]
    assert spec["stage"] == "scorer_offset" and not spec.get("always")
    assert 0 <= spec["params"]["post_align_offset_mrad"] <= so.DEFAULTS["max_offset_mrad"]
    assert spec["requires"] == [{"stage": "S6_orientation", "status": ["ok", "degraded", "failed"]}]   # S6 ran
    assert spec["params"]["gate_verify_max_mrad"] > 0      # gate opened 2026-12-15: verify is not a reliable gate input
    assert "SCORER WORKAROUND" in text


@pytest.mark.parametrize("s6,expect", [("ok", "run"), ("degraded", "run"), ("failed", "run"), ("skipped", "skip"),
                                       (None, "skip")])
def test_supervisor_runs_the_stage_whenever_s6_ran(s6, expect):
    from emloop.supervisor import Supervisor
    pipe = yaml.safe_load((CONFIGS / "pipeline.yaml").read_text())
    spec = next(s for s in pipe["stages"] if s["name"] == "S6b_scorer_offset")
    sup = Supervisor.__new__(Supervisor)
    sup.belief, sup.status = Belief(), ({} if s6 is None else {"S6_orientation": s6})
    unmet = [d for d in (sup.unmet(r) for r in spec["requires"]) if d]
    assert bool(unmet) == (expect == "skip")


def test_stage_resolves_from_the_registry():
    from emloop.stages import resolve
    st, why = resolve("scorer_offset", "S6b_scorer_offset")
    assert why is None and isinstance(st, so.ScorerOffsetStage) and st.name == "S6b_scorer_offset"


# ---------------------------------------------------------------------------------------------------- evidence gate
@pytest.mark.parametrize("notes,fires,why", [
    # S6 `failed` by its own 0.5 mrad criterion, but measured 1.27 mrad from the zone (live: truly 1.29, read 0.0)
    ({"s6_verify_offset_mrad": 1.27, "s6_verify_n_spots": 19, "s6_target_attribution": "unique"}, True, ""),
    ({"s6_verify_offset_mrad": 0.04, "s6_verify_n_spots": 12, "s6_target_attribution": "ambiguous"}, True, ""),
    ({"s6_verify_offset_mrad": 3.4, "s6_verify_n_spots": 19, "s6_target_attribution": "unique"}, False, "not on the zone"),
    ({"s6_verify_offset_mrad": float("nan"), "s6_verify_n_spots": 0}, False, "no verify measurement"),
    ({"s6_verify_offset_mrad": None}, False, "no verify measurement"),
    ({"s6_verify_offset_mrad": 0.03, "s6_verify_n_spots": 4, "s6_target_attribution": "unique"}, False, "spots"),
    ({"s6_verify_offset_mrad": 0.1, "s6_verify_n_spots": 12, "s6_target_attribution": "not_found"}, False, "known wrong"),
])
def test_gate_uses_measured_evidence_not_the_status_word(notes, fires, why):
    inst = BacklashStage()
    ctx, tr = ctx_for(inst, {"post_align_offset_mrad": 3.0}, notes)
    res = so.ScorerOffsetStage().run(ctx)
    assert (res.status != "skipped") == fires and (len(inst.applied) > 0) == fires
    if not fires:
        assert why in res.note


def test_offset_to_total_solves_for_the_distance_from_the_zone():
    assert zp.offset_to_total_mrad(0.0, 0.0, 3.0, +1) == pytest.approx(3.0)
    # residual 1.27 mrad along the move, same direction: only the rest is added; opposite direction: more
    assert zp.offset_to_total_mrad(1.27, 0.0, 3.0, +1) == pytest.approx(1.73)
    assert zp.offset_to_total_mrad(-1.27, 0.0, 3.0, +1) == pytest.approx(4.27)
    assert zp.offset_to_total_mrad(1.27, 0.0, 3.0, -1) == pytest.approx(4.27)
    d = zp.offset_to_total_mrad(0.5, 1.2, 3.0, +1)                     # residual mostly across the move
    assert math.hypot(0.5 + d, 1.2) == pytest.approx(3.0)
    assert zp.offset_to_total_mrad(2.0, 2.5, 3.0, +1) == 0.0            # already beyond the total


def test_stage_sizes_the_move_with_the_verify_residual():
    inst = BacklashStage()
    ctx, tr = ctx_for(inst, {"post_align_offset_mrad": 3.0},
                      {"s6_verify_offset_mrad": 1.27, "s6_verify_n_spots": 19, "s6_verify_residual_ab_mrad": [1.27, 0.0]})
    res = so.ScorerOffsetStage().run(ctx)
    assert res.status in ("ok", "degraded")
    assert ctx.belief.notes["post_align_offset_mrad"] == pytest.approx(1.73, abs=0.2)    # 3.0 from the zone in total
