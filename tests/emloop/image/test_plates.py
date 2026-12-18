"""Plate eye on synthetic frames: centroid and size of a fringed outline; strands and noise are not plates."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import shapes_synth as syn  # noqa: E402

from emloop.core.types import FrameView, Sampling  # noqa: E402
from emloop.eyes.plates import COLUMNS, PlateEye, detect_plates  # noqa: E402

PX = 2.7


def rows(pl):
    return [dict(zip(COLUMNS, r)) for r in pl.table]


def test_triangle_outline_reports_the_centroid_and_size():
    img = syn.polygon(syn.noise(512, 1), 70.0, -50.0, 16.0, n=3)
    pl = detect_plates(img, PX, size_range_nm=(20, 300))
    assert pl.valid and len(pl) == 1
    r = rows(pl)[0]
    assert np.hypot(r["x_nm"] - 70.0 * PX, r["y_nm"] + 50.0 * PX) < 2 * PX
    # equal-area diameter of a triangle of circumradius 16 px is 20.6 px
    assert abs(r["size_nm"] - 20.6 * PX) < r["sigma_size_nm"] + 3 * PX
    assert r["solidity"] > 0.9 and r["clipped"] == 0 and r["confidence"] > 0.9
    assert pl.outlines[0].shape[1] == 2 and 3 <= len(pl.outlines[0]) <= 6


def test_hexagon_and_two_plates_are_separate_objects():
    img = syn.polygon(syn.polygon(syn.noise(512, 2), -90.0, 30.0, 18.0, n=6), 80.0, 60.0, 14.0, n=3)
    pl = detect_plates(img, PX, size_range_nm=(20, 300))
    xs = sorted(r["x_nm"] / PX for r in rows(pl) if r["confidence"] > 0.5)
    assert len(xs) == 2 and abs(xs[0] + 90.0) < 2 and abs(xs[1] - 80.0) < 2


def test_strand_noise_and_a_rod_are_not_plates():
    assert len(detect_plates(syn.noise(512, 3), PX)) == 0
    assert len(detect_plates(syn.strand(syn.noise(512, 4), 256.0), PX, size_range_nm=(20, 300))) == 0
    rod = syn.needle(syn.noise(512, 5), 0.0, 0.0, 20.0, 120.0, 9.0)
    assert len(detect_plates(rod, PX, size_range_nm=(20, 300))) == 0          # elongated: aspect below the limit


def test_size_range_is_physical():
    img = syn.polygon(syn.noise(512, 6), 0.0, 0.0, 16.0, n=3)
    assert len(detect_plates(img, PX, size_range_nm=(20, 300))) == 1
    assert len(detect_plates(img, PX, size_range_nm=(150, 300))) == 0


def test_eye_protocol_feature():
    img = syn.polygon(syn.noise(512, 7), 20.0, 20.0, 16.0, n=3)
    f = PlateEye().observe([FrameView("f", img, Sampling("image", PX))], hints={"size_range_nm": (20, 300)})[0]
    assert f.quantity == "plate_list" and f.frame == "detector" and f.valid
    assert f.value.shape == (1, len(COLUMNS)) and f.cov.shape == (1, 2)
