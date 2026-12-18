"""Ridge eye on synthetic frames: midpoint (not an end, not a contrast centroid), axis, length, uncertainty."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import shapes_synth as syn  # noqa: E402

from emloop.core.types import FrameView, Sampling  # noqa: E402
from emloop.eyes.ridges import COLUMNS, RidgeEye, detect_ridges, position_cov  # noqa: E402

PX = 2.7                                                           # nm/px


def rows(rl):
    return [dict(zip(COLUMNS, r)) for r in rl.table]


def test_resolved_needle_reports_the_midpoint_axis_and_length():
    img = syn.needle(syn.noise(512, 1), 60.0, -40.0, 30.0, 220.0, 9.0)
    rl = detect_ridges(img, PX, width_range_nm=(8, 80), length_range_nm=(200, 3000))
    assert rl.valid and len(rl) == 1
    r = rows(rl)[0]
    assert abs(r["x_nm"] - 60.0 * PX) < 2 * PX and abs(r["y_nm"] + 40.0 * PX) < 2 * PX
    assert abs(np.degrees(r["angle_rad"]) - 30.0) < 1.0
    assert 0 < r["length_nm"] - 220.0 * PX < 3 * r["sigma_length_nm"]          # fringe + mask: biased long, as declared
    assert r["resolved"] == 1 and r["clipped"] == 0 and r["confidence"] > 0.9
    assert r["sigma_along_nm"] < 2 * PX and r["sigma_across_nm"] < 2 * PX


def test_needle_leaving_the_frame_is_clipped_with_an_unknown_along_axis_position():
    img = syn.needle(syn.noise(512, 2), 200.0, 0.0, 0.0, 220.0, 9.0)          # right end outside the frame
    r = rows(detect_ridges(img, PX, width_range_nm=(8, 80), length_range_nm=(200, 3000)))[0]
    assert r["clipped"] == 1
    assert r["sigma_along_nm"] > 50.0 and r["sigma_across_nm"] < 2 * PX       # only the cross-axis coordinate is known
    cov = position_cov([r[k] for k in COLUMNS])
    assert cov[0, 0] > 100 * cov[1, 1]                                        # the needle lies along x


def test_curved_support_strand_and_noise_are_not_objects():
    assert len(detect_ridges(syn.noise(512, 3), PX)) == 0
    rl = detect_ridges(syn.strand(syn.noise(512, 4), 256.0), PX, width_range_nm=(0, 80), length_range_nm=(200, 3000))
    assert not [r for r in rows(rl) if r["confidence"] > 0.5]
    assert rl.quality["support_fraction"] > 0.0


def test_faint_line_is_found_by_integration_and_bridged_across_the_support():
    # per-pixel contrast under 2 sigma of the noise; the line crosses a support strand that hides part of it
    img = syn.thin_line(syn.strand(syn.noise(512, 5), 256.0, curvature=0.0), 10.0, 20.0, 20.0, 300.0)
    rl = detect_ridges(img, PX, width_range_nm=(0, 15), length_range_nm=(200, 3000))
    good = [r for r in rows(rl) if r["confidence"] > 0.5]
    assert len(good) == 1, rows(rl)
    r = good[0]
    assert r["resolved"] == 0
    assert np.hypot(r["x_nm"] - 10.0 * PX, r["y_nm"] - 20.0 * PX) < 4 * PX
    assert abs(np.degrees(r["angle_rad"]) - 20.0) < 1.0
    assert abs(r["length_nm"] - 300.0 * PX) < 12 * PX


def test_width_range_is_physical_not_pixels():
    img = syn.needle(syn.noise(512, 6), 0.0, 0.0, -20.0, 200.0, 9.0)
    assert len(detect_ridges(img, PX, width_range_nm=(8, 80), length_range_nm=(200, 3000))) == 1
    # the same pixels at a 10 x finer sampling are a 20 nm long object: outside the length range
    assert len(detect_ridges(img, PX / 10, width_range_nm=(8, 80), length_range_nm=(200, 3000))) == 0


def test_eye_protocol_feature():
    img = syn.needle(syn.noise(512, 7), -30.0, 10.0, 60.0, 200.0, 9.0)
    fv = FrameView("f", img, Sampling("image", PX))
    f = RidgeEye().observe([fv], hints={"width_range_nm": (8, 80), "length_range_nm": (200, 3000)})[0]
    assert f.quantity == "ridge_list" and f.frame == "detector" and f.valid and f.inputs == ("f",)
    assert f.value.shape == (1, len(COLUMNS)) and f.cov.shape == (1, 4)
