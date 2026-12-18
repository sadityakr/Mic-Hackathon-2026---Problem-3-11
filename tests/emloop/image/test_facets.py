"""Synthetic-only tests of the facet eye and of its combination with the particle eye.

The frames are drawn from signed distances: every edge carries a Fresnel-like pair of lines (dark inside, bright
outside) of a given width, on a noisy background. No recorded frame is used."""
import math

import numpy as np
import pytest

from emloop.core.types import QUANTITIES, FrameView, Sampling
from emloop.eyes.facets import (COLUMNS, FacetEye, confirm_candidates, detect_facets, faceted_first,
                                fringe_width_nm, prefer_faceted)
from emloop.eyes.particles import COLUMNS as PCOLS
from emloop.eyes.particles import detect_particles

C = {n: i for i, n in enumerate(COLUMNS)}


def _fringe(d, w, amp):
    """Line pair at an edge: ``d`` = signed distance (px, negative inside), ``w`` = fringe width (px)."""
    return amp * (np.exp(-0.5 * ((d - 0.6 * w) / (0.4 * w)) ** 2) - np.exp(-0.5 * ((d + 0.6 * w) / (0.4 * w)) ** 2))


def _grid(shape):
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    return xx - (W - 1) / 2, yy - (H - 1) / 2


def square(shape, cx, cy, side, angle, w=2.5, amp=120.0):
    x, y = _grid(shape)
    u = (x - cx) * math.cos(angle) + (y - cy) * math.sin(angle)
    v = -(x - cx) * math.sin(angle) + (y - cy) * math.cos(angle)
    return _fringe(np.maximum(np.abs(u), np.abs(v)) - side / 2, w, amp)


def disc(shape, cx, cy, diameter, w=2.5, amp=120.0):
    x, y = _grid(shape)
    return _fringe(np.hypot(x - cx, y - cy) - diameter / 2, w, amp)


def strand(shape, offset, angle, width, w=2.5, amp=120.0):
    """A straight support strand through the frame: distance ``offset`` from the centre, direction ``angle``."""
    x, y = _grid(shape)
    v = -x * math.sin(angle) + y * math.cos(angle) - offset
    return _fringe(np.abs(v) - width / 2, w, amp)


def frame(*parts, shape=(256, 256), base=600.0, noise=15.0, seed=0):
    rng = np.random.default_rng(seed)
    return base + sum(parts) + rng.normal(0, noise, shape)


def confident(fl):
    return fl.table[fl.col("confidence") > 0.5]


def test_fringe_width_is_sqrt_lambda_defocus():
    assert fringe_width_nm(0.00197, -20000.0) == pytest.approx(6.28, abs=0.02)
    assert fringe_width_nm(0.00197, 4000.0) == pytest.approx(2.81, abs=0.02)
    assert fringe_width_nm(0.00197, 0.0) == 0.0


def test_free_square_position_size_angle():
    sh = (256, 256)
    img = frame(square(sh, 30.0, -20.0, 24.0, math.radians(25.0)), shape=sh)
    fl = detect_facets(img, 1.0, fringe_nm=2.5)
    assert fl.valid
    t = confident(fl)
    assert len(t) == 1
    r = t[0]
    assert abs(r[C["x_nm"]] - 30.0) < 1.5 and abs(r[C["y_nm"]] + 20.0) < 1.5          # x = column, y = row down
    assert abs(r[C["side_nm"]] - 24.0) < 3.0 * r[C["sigma_size_nm"]]
    assert r[C["rectangularity"]] > 0.88 and r[C["aspect"]] < 1.2 and r[C["n_edges"]] == 4
    d = abs(r[C["edge_angle_rad"]] - math.radians(25.0)) % (math.pi / 2)
    assert min(d, math.pi / 2 - d) < max(3.0 * r[C["sigma_angle_rad"]], math.radians(6.0))
    assert 0 < r[C["sigma_xy_nm"]] < 2.0


def test_sizes_are_physical_not_pixels():
    sh = (256, 256)
    img = frame(square(sh, 10.0, 15.0, 24.0, 0.3), shape=sh)
    a = confident(detect_facets(img, 1.0, fringe_nm=2.5))[0]
    b = confident(detect_facets(img, 2.0, fringe_nm=5.0))[0]                         # same pixels, coarser sampling
    assert b[C["side_nm"]] == pytest.approx(2.0 * a[C["side_nm"]], rel=1e-6)
    assert b[C["x_nm"]] == pytest.approx(2.0 * a[C["x_nm"]], rel=1e-6)
    assert b[C["confidence"]] == pytest.approx(a[C["confidence"]], rel=1e-6)


def test_contrast_sign_does_not_matter():
    sh = (256, 256)
    part = square(sh, 0.0, 0.0, 26.0, 0.5)
    for sign in (1.0, -1.0):                                                           # the other sign of defocus
        t = confident(detect_facets(frame(sign * part, shape=sh), 1.0, fringe_nm=2.5))
        assert len(t) == 1 and abs(t[0, C["x_nm"]]) < 1.5 and abs(t[0, C["y_nm"]]) < 1.5


def test_nothing_on_noise():
    rng = np.random.default_rng(5)
    fl = detect_facets(600.0 + rng.normal(0, 20.0, (384, 384)), 1.0, fringe_nm=2.5)
    assert not fl.valid and len(confident(fl)) == 0


def test_strand_alone_is_not_a_crystal():
    sh = (256, 256)
    for width, ang in ((10.0, 0.4), (22.0, -1.0), (40.0, 0.1)):
        fl = detect_facets(frame(strand(sh, 5.0, ang, width), shape=sh, seed=2), 1.0, fringe_nm=2.5)
        assert len(confident(fl)) == 0, (width, ang)


def test_round_object_has_low_confidence():
    # down to a few pixels across: the shape is measured on the interpolated contrast, not on the pixel staircase
    sh = (256, 256)
    for diameter, seed in ((9.0, 0), (12.0, 1), (16.0, 0), (16.0, 1), (22.0, 0), (30.0, 1), (40.0, 0)):
        fl = detect_facets(frame(disc(sh, 0.0, 0.0, diameter), shape=sh, seed=seed), 1.0, fringe_nm=2.5,
                           size_range_nm=(10.0, 40.0))
        assert len(fl) >= 1                                                            # it is seen ...
        r = fl.table[np.argmin(np.hypot(fl.col("x_nm"), fl.col("y_nm")))]
        assert r[C["confidence"]] < 0.5, (diameter, seed)                              # ... and is not faceted
        assert r[C["rectangularity"]] < 0.85 and r[C["n_edges"]] >= 7, (diameter, seed)
        assert r[C["sigma_angle_rad"]] > 0.5                                           # no edge direction either


def test_small_square_is_told_from_a_small_disc():
    sh = (256, 256)
    for side, ang in ((10.0, 0.2), (14.0, 0.7), (20.0, 0.4)):
        r = confident(detect_facets(frame(square(sh, 0.0, 0.0, side, ang), shape=sh), 1.0, fringe_nm=2.5))
        assert len(r) == 1 and r[0, C["rectangularity"]] > 0.9 and r[0, C["n_edges"]] <= 5, (side, ang)


@pytest.mark.parametrize("strand_width,strand_angle", [(10.0, 0.45), (18.0, -0.9)])
def test_square_on_a_strand_is_found_and_the_strand_is_not(strand_width, strand_angle):
    sh = (320, 320)
    img = frame(strand(sh, 0.0, strand_angle, strand_width), square(sh, 0.0, 0.0, 30.0, 0.2), shape=sh, seed=4)
    t = confident(detect_facets(img, 1.0, fringe_nm=2.5))
    assert len(t) == 1
    assert math.hypot(t[0, C["x_nm"]], t[0, C["y_nm"]]) < 4.0
    assert 22.0 < t[0, C["side_nm"]] < 38.0


def test_outline_with_a_gap_is_still_closed():
    sh = (256, 256)
    part = square(sh, 0.0, 0.0, 30.0, 0.0)
    part[124:131, 105:122] = 0.0                                                       # 7 px of the left edge missing
    t = confident(detect_facets(frame(part, shape=sh), 1.0, fringe_nm=2.5))
    assert len(t) == 1 and math.hypot(t[0, C["x_nm"]], t[0, C["y_nm"]]) < 3.0


def test_size_range_and_border():
    sh = (320, 320)
    img = frame(square(sh, -60.0, 0.0, 14.0, 0.0), square(sh, 50.0, 0.0, 28.0, 0.3), shape=sh)
    assert len(confident(detect_facets(img, 1.0, fringe_nm=2.5))) == 2
    t = confident(detect_facets(img, 1.0, fringe_nm=2.5, size_range_nm=(8.0, 12.0)))   # accepts up to 21.6 nm
    assert len(t) == 1 and t[0, C["x_nm"]] < 0
    cut = frame(square(sh, 154.0, 0.0, 28.0, 0.0), shape=sh)                           # outline leaves the frame
    assert len(confident(detect_facets(cut, 1.0, fringe_nm=2.5))) == 0


def test_eye_wraps_a_feature():
    assert "facet_list" in QUANTITIES
    sh = (256, 256)
    img = frame(square(sh, 12.0, -8.0, 24.0, 0.2), shape=sh)
    fv = FrameView("f0", img, Sampling("image", 1.5))
    f = FacetEye().observe([fv], hints={"fringe_nm": 3.75})[0]
    assert f.quantity == "facet_list" and f.frame == "detector" and f.unit == "nm" and f.valid
    assert f.value.shape[1] == len(COLUMNS) and f.cov.shape == (len(f.value), 2)
    assert f.quality["fringe_assumed"] == 0.0
    assert abs(f.value[0, 0] - 18.0) < 2.5 and abs(f.value[0, 1] + 12.0) < 2.5
    g = FacetEye().observe([fv])[0]                                                    # no fringe width given
    assert g.quality["fringe_assumed"] == 1.0


# ---- combination with the particle eye -------------------------------------------------------------------------

def _survey_candidates(img, px, size_range_nm=None):
    """The structure ``emloop.stages.imaging.particles`` hands to the survey: one dict per row of the table."""
    pl = detect_particles(img, px, size_range_nm)
    return [dict(zip(PCOLS, row)) for row in pl.table]


def test_confirm_marks_the_blob_on_the_crystal_and_keeps_the_structure():
    sh = (384, 384)
    px = 2.0
    img = frame(strand(sh, 0.0, 0.35, 12.0), square(sh, 40.0, 40.0 * math.tan(0.35), 22.0, 0.9), shape=sh, seed=7)
    cands = _survey_candidates(img, px)
    assert cands, "the particle eye must see something on this frame"
    fl = detect_facets(img, px, fringe_nm=5.0)
    out = confirm_candidates(cands, fl)
    assert len(out) == len(cands)
    for c, o in zip(cands, out):                                                       # same order, keys kept
        assert set(c) <= set(o) and {"faceted", "facet_confidence", "facet_index", "facet_duplicate"} <= set(o)
    fac = [o for o in out if o["faceted"]]
    assert len(fac) == 1
    assert math.hypot(fac[0]["x_nm"] - 80.0, fac[0]["y_nm"] - 80.0 * math.tan(0.35)) < 8.0   # the outline's centre
    assert "blob_x_nm" in fac[0] and fac[0]["facet_confidence"] > 0.5
    for o in out:                                                                      # strand texture is not
        if not o["faceted"] and not o["facet_duplicate"]:
            assert o["facet_index"] == -1


def test_ranking_prefers_the_confirmed_crystal():
    """The survey's own candidate structure and its own ``rank``: the eye output goes through ``FacetEye`` as a
    Feature, exactly as a stage would use it."""
    survey = pytest.importorskip("emloop.stages.survey")
    sh = (384, 384)
    px = 2.0
    # a cube on a strand right of the centre, and nearer to the centre a free round blob that the blob eye likes
    cube = (40.0, 40.0 * math.tan(0.35))
    blob = disc(sh, -20.0, -60.0, 9.0, amp=160.0)
    img = frame(strand(sh, 0.0, 0.35, 12.0), square(sh, cube[0], cube[1], 22.0, 0.9), blob, shape=sh, seed=7)
    cands = _survey_candidates(img, px)
    feat = FacetEye().observe([FrameView("s", img, Sampling("image", px))], hints={"fringe_nm": 5.0})[0]
    p = dict(survey.DEFAULTS, iso_min_nm=20.0)
    field = px * sh[0]
    plain = survey.rank(cands, field, p)
    assert plain, "the scene must give the plain ranking something to pick"
    marked = confirm_candidates(cands, feat)
    ranked = faceted_first(marked, lambda cs: survey.rank(cs, field, p))
    assert ranked and ranked[0]["faceted"]
    assert math.hypot(ranked[0]["x_nm"] - px * cube[0], ranked[0]["y_nm"] - px * cube[1]) < 8.0
    assert all(k in ranked[0] for k in ("score", "iso_eff_nm", "isolation_met", "tier"))    # rank's own keys
    assert len(ranked) >= len(plain)                                                   # nothing is lost
    keys = [(c["x_nm"], c["y_nm"]) for c in ranked]
    assert len(keys) == len(set(keys))                                                 # and nothing repeated
    assert prefer_faceted(survey.rank(marked, field, p))[0]["faceted"] or plain[0]["tier"] != "support"


def test_faceted_first_is_the_plain_ranking_when_nothing_is_confirmed():
    cands = confirm_candidates([dict(x_nm=1.0, y_nm=2.0, size_nm=10.0, confidence=0.9),
                                dict(x_nm=50.0, y_nm=0.0, size_nm=12.0, confidence=0.8)], np.zeros((0, len(COLUMNS))))
    rank_fn = lambda cs: sorted(cs, key=lambda c: -c["x_nm"])
    assert faceted_first(cands, rank_fn) == rank_fn(cands)


def test_one_outline_confirms_one_candidate():
    f = np.zeros((1, len(COLUMNS)))
    f[0, [C["x_nm"], C["y_nm"], C["size_nm"], C["side_nm"], C["confidence"], C["sigma_xy_nm"]]] = [100.0, 0.0, 34.0, 30.0,
                                                                                                0.9, 1.0]
    cands = [dict(x_nm=112.0, y_nm=10.0, size_nm=20.0, confidence=0.9),                # a corner of the cube
             dict(x_nm=101.0, y_nm=1.0, size_nm=30.0, confidence=0.6),                 # the cube
             dict(x_nm=100.0, y_nm=0.0, size_nm=200.0, confidence=0.9),                # a big patch at the place
             dict(x_nm=300.0, y_nm=0.0, size_nm=30.0, confidence=0.9)]                 # something else
    out = confirm_candidates(cands, f)
    assert [o["faceted"] for o in out] == [False, True, False, False]
    assert [o["facet_duplicate"] for o in out] == [True, False, False, False]
    assert out[1]["x_nm"] == 100.0 and out[1]["blob_x_nm"] == 101.0 and out[1]["size_nm"] == 34.0
    keep = confirm_candidates(cands, f, adopt_geometry=False)
    assert keep[1]["x_nm"] == 101.0 and keep[1]["faceted"]
    assert out[1]["facet_neighbour_nm"] == 1.0e6 and out[1]["isolation_nm"] == 1.0e6   # the only outline in the frame
    ranked = prefer_faceted(out)
    assert ranked[0] is out[1] and ranked[-1] is out[0]                                # confirmed first, piece last


def test_isolation_of_a_confirmed_crystal_is_the_distance_to_the_next_outline():
    f = np.zeros((3, len(COLUMNS)))
    cols = [C["x_nm"], C["y_nm"], C["size_nm"], C["side_nm"], C["confidence"], C["sigma_xy_nm"]]
    f[0, cols] = [0.0, 0.0, 34.0, 30.0, 0.9, 1.0]
    f[1, cols] = [200.0, 0.0, 34.0, 30.0, 0.3, 1.0]            # another outline, not confident enough to confirm
    f[2, cols] = [0.0, 80.0, 34.0, 30.0, 0.1, 1.0]             # below neighbour_min_confidence: not a neighbour
    # the blob eye: the cube on a strand, "isolation 0" because of detections along the strand
    cands = [dict(x_nm=2.0, y_nm=1.0, size_nm=30.0, confidence=0.8, isolation_nm=0.0, neighbour_nm=3.0, on_support=1.0),
             dict(x_nm=198.0, y_nm=0.0, size_nm=30.0, confidence=0.8, isolation_nm=0.0, neighbour_nm=0.0, on_support=1.0)]
    out = confirm_candidates(cands, f)
    assert out[0]["faceted"] and not out[1]["faceted"]
    assert out[0]["facet_neighbour_nm"] == pytest.approx(200.0 - 34.0)
    assert out[0]["isolation_nm"] == out[0]["neighbour_nm"] == pytest.approx(166.0)
    assert out[0]["blob_isolation_nm"] == 0.0 and out[0]["blob_neighbour_nm"] == 3.0
    assert out[1]["isolation_nm"] == 0.0                                               # unconfirmed: untouched
    keep = confirm_candidates(cands, f, isolation_from_facets=False)
    assert keep[0]["isolation_nm"] == 0.0 and keep[0]["facet_neighbour_nm"] == pytest.approx(166.0)


def test_no_facets_changes_nothing():
    cands = [dict(x_nm=1.0, y_nm=2.0, size_nm=10.0, confidence=0.9), dict(x_nm=50.0, y_nm=0.0, size_nm=12.0, confidence=0.8)]
    out = confirm_candidates(cands, np.zeros((0, len(COLUMNS))))
    assert [o["faceted"] for o in out] == [False, False] and [o["x_nm"] for o in out] == [1.0, 50.0]
    assert prefer_faceted(out) == out
    low = np.zeros((1, len(COLUMNS)))
    low[0, [C["x_nm"], C["y_nm"], C["size_nm"], C["side_nm"], C["confidence"]]] = [1.0, 2.0, 10.0, 9.0, 0.3]
    assert not any(o["faceted"] for o in confirm_candidates(cands, low))               # below min_confidence
