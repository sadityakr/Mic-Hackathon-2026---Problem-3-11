"""Object classes (stages/objects.py): the registry, class selection with and without priors, and S2 / S3 working on
the MIDPOINT of an elongated object and the centroid of a plate. Fake vendor client, synthetic frames, no twin."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("autoscript_tem_microscope_client")

sys.path.insert(0, os.path.dirname(__file__))
import shapes_synth as syn  # noqa: E402
from test_finder_stages import FAKE_PX, GAIN, blob, make_ctx  # noqa: E402

from emloop.core import load_config  # noqa: E402
from emloop.core import trace as trmod  # noqa: E402
from emloop.core.interfaces import Cost  # noqa: E402
from emloop.stages import centre, objects, survey  # noqa: E402
from emloop.supervisor import CONFIGS, load_pipeline, load_priors  # noqa: E402

# the fake camera has 10 nm pixels: a 9 px wide, 200 px long rod is 90 nm x 2000 nm
CLASSES = {"order": ["compact", "plate", "elongated"],
           "elongated": {"eye": {"width_range_nm": [20.0, 200.0], "length_range_nm": [800.0, 4000.0]},
                         "survey": {"regrab_ladder": []},
                         "centre": {"ladder": [[21500.0, -20000.0, 1500.0, 60.0]], "size_px": 512}},
           "plate": {"eye": {"size_range_nm": [100.0, 600.0]}, "survey": {"regrab_ladder": []}}}


def moving(draw, objs_nm):
    """render() of a world whose content moves with the fake stage (configured stage->image map, gain 0.84).
    ``draw(img, x_px, y_px)`` draws one object at an offset from the frame centre."""
    from emloop.stages import imaging as im
    st = {}

    def render(size, exposure, m):
        K = im.K_stage_to_image(load_config(CONFIGS / "instruments/edmore_talos_300kv.yaml"))
        pos = np.array([m.specimen.stage.position.x, m.specimen.stage.position.y]) * 1e9
        st.setdefault("p0", pos)
        d = GAIN * (K @ (pos - st["p0"]))
        img = syn.noise(size, int(abs(pos[0]) + abs(pos[1])) % 1000)
        for o in objs_nm:
            draw(img, (o[0] + d[0]) / FAKE_PX, (o[1] + d[1]) / FAKE_PX)
        return img
    return render


def rod(angle=25.0, length=200.0):
    return lambda img, x, y: syn.needle(img, x, y, angle, length, 9.0)


def test_registry_and_default_class(tmp_path):
    assert {"compact", "elongated", "plate"} <= set(objects.REGISTRY)
    ctx, m, t = make_ctx(tmp_path, lambda s, e, m: syn.noise(s))
    assert objects.selected(ctx).name == "compact"               # nothing recorded: the behaviour before classes
    assert objects.centre_setting(ctx, "ladder", "stage default") == "stage default"
    t.close()


def test_priors_name_the_class_and_priors_off_uses_the_configured_order(tmp_path):
    ctx, m, t = make_ctx(tmp_path, lambda s, e, m: syn.noise(s))
    p = {"object_classes": CLASSES}
    assert [c.name for c in objects.survey_classes(ctx, p)] == ["compact", "plate", "elongated"]     # priors off
    ctx.priors = {"object_class": "elongated", "eye": {"width_range_nm": [50.0, 200.0]}}
    (oc,) = objects.survey_classes(ctx, p)
    assert oc.name == "elongated"
    assert oc.eye_params == {"width_range_nm": [50.0, 200.0], "length_range_nm": [800.0, 4000.0]}    # prior over pipeline
    assert objects.survey_params({"regrab_ladder": [[4, 1]], "mag": 1.0}, [oc]) == {"regrab_ladder": [], "mag": 1.0}
    ctx.priors = {"size_nm": 14}                                  # a known specimen that names no class is compact
    assert [c.name for c in objects.survey_classes(ctx, p)] == ["compact"]
    t.close()


def test_shipped_configuration_is_consistent():
    pipe = load_pipeline()
    oc = next(s for s in pipe["stages"] if s["stage"] == "survey")["params"]["object_classes"]
    assert all(n in objects.REGISTRY for n in oc["order"])
    assert all(n in objects.REGISTRY for n in oc if n != "order")
    import yaml
    spec = yaml.safe_load((CONFIGS / pipe["specimen_priors"]).read_text())["specimens"]
    named = {k: v["object_class"] for k, v in spec.items() if "object_class" in v}
    assert named and all(v in objects.REGISTRY for v in named.values())
    os.environ.pop("EMLOOP_PRIORS", None)
    assert load_priors(pipe, next(iter(named)))["object_class"] in objects.REGISTRY


def test_no_specimen_name_in_the_object_code():
    import inspect
    import yaml
    names = yaml.safe_load((CONFIGS / "specimens/mlm3_3_11.yaml").read_text())["specimens"]
    from emloop.eyes import plates, ridges
    for mod in (objects, survey, centre, plates, ridges):
        src = inspect.getsource(mod)
        assert not [n for n in names if n in src], mod.__name__


def test_survey_selects_the_midpoint_of_a_rod_and_records_the_class(tmp_path):
    ctx, m, t = make_ctx(tmp_path, moving(rod(), [(600.0, -400.0)]),
                         dict(size_px=512, max_relocate=0, object_classes=CLASSES))
    ctx.priors = {"object_class": "elongated"}
    res = survey.SurveyStage().run(ctx)
    t.close()
    assert res.status == "ok", res.note
    sel, obj = ctx.belief.notes["selected"], ctx.belief.notes["object"]
    assert sel["object_class"] == "elongated" and obj["class"] == "elongated"
    assert np.hypot(sel["x_nm"] - 600.0, sel["y_nm"] + 400.0) < 2 * FAKE_PX          # the midpoint, not an end
    assert abs(np.degrees(obj["shape"]["angle_rad"]) - 25.0) < 1.0
    assert abs(obj["shape"]["length_nm"] - 2000.0) < 150.0
    assert objects.selected(ctx).name == "elongated"
    assert objects.centre_setting(ctx, "ladder", None) == CLASSES["elongated"]["centre"]["ladder"]
    ev = [e for e in trmod.read(tmp_path / "trace.jsonl") if e.get("event") == "feature"]
    assert any(e.get("quantity") == "ridge_list" for e in ev)


def test_priors_off_takes_the_most_confident_class(tmp_path):
    for render, want in ((moving(rod(), [(300.0, 200.0)]), "elongated"),
                         (lambda s, e, m: blob(s, 30.0, 20.0, r=3.0), "compact")):
        d = tmp_path / want
        d.mkdir()
        ctx, m, t = make_ctx(d, render, dict(size_px=512, max_relocate=0, regrab_ladder=[], object_classes=CLASSES))
        res = survey.SurveyStage().run(ctx)
        t.close()
        assert res.status == "ok", (want, res.note)
        assert ctx.belief.notes["object"]["class"] == want
        tried = [e for e in trmod.read(d / "trace.jsonl") if e.get("text") == "S2 object class tried"]
        assert [e["object_class"] for e in tried] == CLASSES["order"]


def test_centre_loop_follows_the_midpoint_with_the_identity_eye(tmp_path):
    # the selected rod and a second rod of another direction 900 nm away
    def draw(img, x, y, k=[0]):
        return img
    objs = [(700.0, -500.0)]
    render = moving(lambda img, x, y: syn.needle(syn.needle(img, x, y, 25.0, 200.0, 9.0), x - 150.0, y + 120.0, -60.0,
                                                 160.0, 9.0), objs)
    ctx, m, t = make_ctx(tmp_path, render, dict(size_px=512, max_relocate=0, object_classes=CLASSES))
    ctx.priors = {"object_class": "elongated"}
    assert survey.SurveyStage().run(ctx).status == "ok"
    ctx.params = {}
    res = centre.CentreStage().run(ctx)
    t.close()
    assert res.status == "ok", res.note
    off = ctx.belief.get("particle_offset_nm")
    assert np.hypot(*off) < 60.0
    est = [e for e in trmod.read(tmp_path / "trace.jsonl") if e.get("event") == "estimate" and e.get("identity")]
    assert est and all(e["identity"] == "confirmed" for e in est)
    assert all(e["identity_comparable"] is False for e in est)   # no patch comparison along a uniform rod


def test_an_object_larger_than_the_field_has_no_midpoint(tmp_path):
    ctx, m, t = make_ctx(tmp_path, lambda s, e, m: syn.needle(syn.noise(s), 0.0, 0.0, 0.0, 800.0, 9.0), mag=150000.0)
    ctx.belief.notes["object"] = {"class": "elongated", "settings": CLASSES["elongated"],
                                  "shape": {"length_nm": 8000.0, "width_nm": 90.0, "angle_rad": 0.0, "size_nm": 8000.0}}
    from emloop.stages import imaging as im
    f = im.grab(ctx, Cost(), "strip across the frame", 512)
    cands, valid = objects.selected(ctx).candidates(ctx, f, follow=True)
    off, sig, ok, q = centre.locate(ctx, f, (0.0, 0.0), 60.0)
    t.close()
    assert cands == [] and not valid
    assert not ok                                                # S8's re-centre then leaves the stage alone


def test_plate_class_centres_on_the_outline_centroid(tmp_path):
    render = moving(lambda img, x, y: syn.polygon(img, x, y, 16.0, n=3), [(500.0, 300.0)])
    ctx, m, t = make_ctx(tmp_path, render, dict(size_px=512, max_relocate=0, object_classes=CLASSES))
    ctx.priors = {"object_class": "plate"}
    res = survey.SurveyStage().run(ctx)
    assert res.status == "ok", res.note
    sel = ctx.belief.notes["selected"]
    assert sel["object_class"] == "plate" and np.hypot(sel["x_nm"] - 500.0, sel["y_nm"] - 300.0) < 2 * FAKE_PX
    out = centre.centre_loop(ctx, Cost(), 21500.0, -20000.0, 800.0, 40.0, 4, (0.0, 0.0), 512, "S3",
                             expect_sigma_nm=sel["pred_sigma_nm"])
    t.close()
    assert out["ok"] and "reason" not in out, out
    assert "confirmed" in out["identity"] and np.hypot(*out["offset_nm"]) < 40.0


# ---- facet confirmation inside the compact class ----------------------------------------------------------------
def square(img, x, y, side=16.0):
    """A square crystal out of focus (the facet eye's own synthetic: a Fresnel line pair along the outline)."""
    from test_facets import square as sq
    return img + sq(img.shape, x, y, side, 0.3, w=2.5, amp=120.0)


def test_facet_switch_follows_the_declared_support(tmp_path, monkeypatch):
    monkeypatch.delenv("EMLOOP_FACETS", raising=False)
    ctx, m, t = make_ctx(tmp_path, lambda s, e, m: syn.noise(s))
    p = {"object_classes": {"order": ["compact"], "compact": {"facets": True, "facet_supports": ["lacey"]}}}
    on = lambda: objects.survey_classes(ctx, p)[0].settings.get("facets")
    assert on() is True                                           # priors off: support unknown, default on
    p["object_classes"]["compact"]["facets_when_unknown"] = False
    assert on() is False
    for prior, want in (({"shape": "cube", "support": "lacey"}, True), ({"shape": "cube"}, False),
                        ({"shape": "cube", "support": "holey"}, False)):
        ctx.priors = prior
        assert on() is want
    monkeypatch.setenv("EMLOOP_FACETS", "on")                     # A/B override
    assert on() is True
    monkeypatch.setenv("EMLOOP_FACETS", "off")
    ctx.priors = {"support": "lacey"}
    assert on() is False
    monkeypatch.delenv("EMLOOP_FACETS")
    assert not objects.survey_classes(ctx, {"object_classes": {"compact": {}}})[0].settings.get("facets")   # switch off
    t.close()


def test_facet_confirmation_ranks_the_crystal_first_and_centres_on_its_outline(tmp_path):
    # a square crystal 500 nm from the centre: the blob eye alone picks a piece of its outline, with the facet
    # confirmation the pick is the centre of the outline
    picks = {}
    for facets in (False, True):
        d = tmp_path / str(facets)
        d.mkdir()
        cls = {"order": ["compact"], "compact": {"facets": facets, "eye": {"size_range_nm": [60.0, 600.0]}}}
        render = lambda s, e, m: square(blob(s, -12.0, 8.0, r=4.0), 40.0, -30.0)
        ctx, m, t = make_ctx(d, render, dict(size_px=512, max_relocate=0, regrab_ladder=[], object_classes=cls,
                                              support_max_elongation=99.0))   # the blob eye sees the outline as a chain
        res = survey.SurveyStage().run(ctx)
        assert res.status == "ok", res.note
        picks[facets] = dict(ctx.belief.notes["selected"])
        if facets:
            from emloop.stages import imaging as im
            f = im.grab(ctx, Cost(), "again", 512)
            off, sig, ok, q = centre.locate(ctx, f, (400.0, -300.0), 150.0)
            assert ok and q.get("faceted") and np.hypot(off[0] - 400.0, off[1] + 300.0) < 1.5 * FAKE_PX
            ev = [e for e in trmod.read(d / "trace.jsonl") if e.get("event") == "feature"]
            assert any(e.get("quantity") == "facet_list" for e in ev)
        t.close()
    assert np.hypot(picks[True]["x_nm"] - 400.0, picks[True]["y_nm"] + 300.0) < 1.5 * FAKE_PX
    assert np.hypot(picks[False]["x_nm"] - 400.0, picks[False]["y_nm"] + 300.0) > 3 * FAKE_PX   # a piece of it
