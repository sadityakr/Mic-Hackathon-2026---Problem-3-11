"""S2 size ranking (opt-in, ``size_rank`` / EMLOOP_S2_SIZE_RANK): prefer crystals large enough to diffract.

The numbers of the dense-field cases are those of a recorded survey frame of 3-17 nm crystals at ~57 per um^2
(2.8 um field): no candidate meets the 550 nm survey radius, the most isolated one is a 7 nm crystal, and the large
single crystals have 85-125 nm to their nearest neighbour (below the default hard floor of 100 nm for some)."""
from pathlib import Path

import pytest
import yaml

from emloop.stages import survey
from emloop.stages.survey import DEFAULTS, SIZE_RANK_DEFAULTS, rank, size_rank_settings

FIELD = 2797.0
ON = dict(DEFAULTS, size_rank=dict(SIZE_RANK_DEFAULTS, enabled=True))


def cand(x, y, size, iso, conf=0.95, n_merged=1, el=1.05, **kw):
    return dict(x_nm=x, y_nm=y, size_nm=size, isolation_nm=iso, neighbour_nm=iso, confidence=conf, kind=0, on_support=0,
                n_merged=n_merged, elongation=el, **kw)


DENSE = [cand(-426, -1028, 7.5, 183, 0.78, el=1.47),      # most isolated: a small crystal (the default pick)
         cand(519, -756, 8.2, 163, 0.97),
         cand(734, -352, 17.4, 94),                       # large single crystal, 94 nm to its neighbour
         cand(-757, -288, 14.5, 86),
         cand(548, -580, 11.5, 123),
         cand(-417, 328, 21.3, 81, n_merged=2),           # merged group: a 10 nm crystal and a satellite
         cand(53, -876, 37.1, 18, n_merged=3, el=1.66),   # unresolved neighbours inside the disc
         cand(-1143, -509, 17.4, 8)]                      # large, but a neighbour touches it


def xs(r):
    return [round(c["x_nm"]) for c in r]


def test_default_is_off_and_unchanged(monkeypatch):
    assert size_rank_settings(DEFAULTS, env="") is None and size_rank_settings({}, env="") is None
    r = rank(DENSE, FIELD, dict(DEFAULTS))
    assert xs(r) == [-426, 519, 548]                      # iso >= 100 nm only, most isolated first
    monkeypatch.setenv("EMLOOP_S2_SIZE_RANK", "on")       # rank() itself never reads the environment
    assert xs(rank(DENSE, FIELD, dict(DEFAULTS))) == [-426, 519, 548]
    assert xs(rank(DENSE, FIELD, dict(DEFAULTS, size_rank={"enabled": False}))) == [-426, 519, 548]


def test_environment_switch_overrides_the_config(monkeypatch):
    monkeypatch.delenv("EMLOOP_S2_SIZE_RANK", raising=False)
    assert size_rank_settings({"size_rank": {"enabled": False}}) is None
    assert size_rank_settings({"size_rank": {"enabled": True, "saturation_nm": 20.0}})["saturation_nm"] == 20.0
    monkeypatch.setenv("EMLOOP_S2_SIZE_RANK", "on")
    s = size_rank_settings({"size_rank": {"enabled": False}})
    assert s["enabled"] and s["saturation_nm"] == SIZE_RANK_DEFAULTS["saturation_nm"]
    monkeypatch.setenv("EMLOOP_S2_SIZE_RANK", "off")
    assert size_rank_settings({"size_rank": {"enabled": True}}) is None


def test_dense_field_takes_the_large_single_crystal():
    r = rank(DENSE, FIELD, ON)
    assert xs(r)[:3] == [734, -757, 548]                  # by size, isolation and centrality; all single crystals
    assert r[0]["size_believed"] and not r[0]["isolation_met"] and r[0]["tier"] == "central"
    assert r[0]["iso_eff_nm"] == pytest.approx(94.0)
    got = xs(r)
    assert -1143 not in got and 53 not in got             # below the floor: a neighbour inside the illuminated disc
    assert got.index(-417) > got.index(548)               # the merged group is behind the believed large crystals
    assert not next(c for c in r if round(c["x_nm"]) == -417)["size_believed"]
    assert got.index(-426) > got.index(548)               # the small isolated crystal is no longer first


def test_size_term_saturates_and_isolation_still_counts():
    a, b = cand(0, 100, 16.0, 300), cand(0, -100, 40.0, 150)
    r = rank([a, b], FIELD, ON)                           # both above saturation: the more isolated one wins
    assert xs(r) == [0, 0] and r[0]["y_nm"] == 100
    small, big = cand(0, 100, 7.5, 400), cand(0, -100, 15.0, 200)
    assert rank([small, big], FIELD, ON)[0]["size_nm"] == 15.0          # 8 x the volume beats 2 x the isolation
    assert survey.size_term(7.5, ON["size_rank"]) == pytest.approx(0.125)
    assert survey.size_term(30.0, ON["size_rank"]) == 1.0


def test_unbelieved_sizes_are_demoted_not_dropped():
    group = cand(0, 100, 16.0, 337, 0.77, n_merged=3, el=1.74)          # one faceted crystal seen as its corners
    r = rank([group], FIELD, ON)
    assert len(r) == 1 and not r[0]["size_believed"]
    single = cand(0, -100, 15.1, 85, 0.75)
    assert rank([group, single], FIELD, ON)[0]["n_merged"] == 3          # far more isolated: still first
    faceted = dict(group, faceted=True)
    assert rank([faceted], FIELD, ON)[0]["size_believed"]                # a confirmed outline is a crystal size
    elong = cand(0, 100, 28.9, 270, 0.53, el=1.9)
    assert not rank([elong], FIELD, ON)[0]["size_believed"]


def test_support_tier_and_filters_are_unchanged():
    on = [dict(cand(0, 100, 40.0, 0.0), on_support=1, neighbour_nm=300.0)]
    a, b = rank(on, FIELD, dict(DEFAULTS)), rank(on, FIELD, ON)
    assert a[0]["tier"] == b[0]["tier"] == "support" and a[0]["score"] == pytest.approx(b[0]["score"])
    assert rank([cand(0, 0, 15.0, 200, conf=0.3)], FIELD, ON) == []     # confidence floor
    assert rank([dict(cand(0, 0, 15.0, 200), kind=1)], FIELD, ON) == []  # not a blob


def test_pipeline_declares_the_block_off_with_all_keys():
    pipe = yaml.safe_load((Path(survey.__file__).parents[1] / "configs" / "pipeline.yaml").read_text())
    sr = next(s for s in pipe["stages"] if s["stage"] == "survey")["params"]["size_rank"]
    assert sr["enabled"] is False
    assert set(sr) == set(SIZE_RANK_DEFAULTS)
    assert {k: v for k, v in sr.items()} == SIZE_RANK_DEFAULTS


def test_stage_passes_the_switch_and_keeps_a_deeper_queue(tmp_path, monkeypatch):
    """The stage resolves the environment switch once, tells the trace, and keeps ``queue`` candidates."""
    import numpy as np
    from tests.emloop.image.test_finder_stages import make_ctx, noise
    from emloop.stages import objects

    seen = {}

    def detect(ctx, frame, classes, p):
        seen["size_rank"] = dict(p["size_rank"])
        c = [dict(cand(60.0 * i, 40.0 * (i % 3), 16.0 - 0.5 * i, 300.0), pos_var_nm2=1.0) for i in range(10)]
        return classes[0], c, rank(c, frame.sampling.pixel * frame.pixels.shape[0], p), True
    monkeypatch.setattr(objects, "detect", detect)
    for env, n_queue in (("on", SIZE_RANK_DEFAULTS["queue"] - 1), ("off", DEFAULTS["queue"] - 1)):
        monkeypatch.setenv("EMLOOP_S2_SIZE_RANK", env)
        d = tmp_path / env
        d.mkdir()
        ctx, m, t = make_ctx(d, lambda size, exposure, m: noise(size), dict(size_px=512, max_relocate=0))
        res = survey.SurveyStage().run(ctx)
        t.close()
        assert res.status == "ok", res.note
        assert seen["size_rank"]["enabled"] is (env == "on")
        q = ctx.belief.notes["s2_candidate_queue"]
        assert len(q) == n_queue and all("size_believed" in c for c in q)
        assert np.isfinite(ctx.belief.notes["selected"]["size_nm"])
