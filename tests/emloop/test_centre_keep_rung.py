"""S3 opt-in: a later magnification rung loses the object after the rung before ended centred (EMLOOP_S3_KEEP_RUNG)."""
import types

import pytest

from emloop.stages import centre


class _Tr:
    def __init__(self):
        self.notes = []

    def note(self, msg, **kw):
        self.notes.append(msg)


class _Belief:
    def __init__(self):
        self.notes, self.values = {}, {}

    def set(self, k, v, var, cause=""):
        self.values[k] = v


def _run(monkeypatch, results, params=None, env=None):
    it = iter(results)
    monkeypatch.setattr(centre, "centre_loop", lambda *a, **k: dict(next(it)))
    monkeypatch.setattr(centre.objects, "centre_setting", lambda ctx, key, default: default)
    if env is None:
        monkeypatch.delenv("EMLOOP_S3_KEEP_RUNG", raising=False)
    else:
        monkeypatch.setenv("EMLOOP_S3_KEEP_RUNG", env)
    ctx = types.SimpleNamespace(params=params or {}, belief=_Belief(), tracer=_Tr(), instrument=None)
    return centre.CentreStage().run(ctx), ctx


GOOD = dict(ok=True, offset_nm=[-1.9, 9.4], sigma_nm=3.9, identity=["confirmed"])
LOST = dict(ok=False, offset_nm=[float("nan")] * 2, sigma_nm=float("inf"), identity=["lost"], reason="identity lost")


def test_default_fails_when_a_later_rung_loses_the_object(monkeypatch):
    res, ctx = _run(monkeypatch, [GOOD, LOST])
    assert res.status == "failed" and ctx.belief.notes["particle_centred"] is False


@pytest.mark.parametrize("how", ["env", "param"])
def test_keeps_the_previous_rung_when_opted_in(monkeypatch, how):
    res, ctx = _run(monkeypatch, [GOOD, LOST], params={"accept_previous_rung": True} if how == "param" else None,
                    env="on" if how == "env" else None)
    assert res.status == "degraded"
    assert ctx.belief.notes["particle_centred"] is True
    assert list(ctx.belief.values["particle_offset_nm"]) == [-1.9, 9.4]
    assert "kept_previous_rung" in res.criteria if hasattr(res, "criteria") else True
    assert any("keeping that result" in n for n in ctx.tracer.notes)


def test_first_rung_lost_still_fails(monkeypatch):
    res, _ = _run(monkeypatch, [LOST], env="on")
    assert res.status == "failed"


def test_previous_rung_outside_tolerance_is_not_kept(monkeypatch):
    res, _ = _run(monkeypatch, [dict(GOOD, ok=False), LOST], env="on")
    assert res.status == "failed"
