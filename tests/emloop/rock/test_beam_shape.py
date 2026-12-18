"""Beam-shape eye offline: ellipses of known axes and orientation."""
import math

import numpy as np
import pytest

from emloop.eyes import beam_shape


def ellipse(a_nm, b_nm, phi_deg, centre_nm=(30.0, -20.0), n=512, nmpp=2.0):
    yy, xx = np.mgrid[:n, :n]
    X, Y = (xx - (n - 1) / 2) * nmpp - centre_nm[0], -(yy - (n - 1) / 2) * nmpp - centre_nm[1]
    p = math.radians(phi_deg)
    U, V = X * math.cos(p) + Y * math.sin(p), -X * math.sin(p) + Y * math.cos(p)
    return 2000.0 * ((U / a_nm) ** 2 + (V / b_nm) ** 2 < 1.0) + 1.0


@pytest.mark.parametrize("a,b,phi", [(120.0, 40.0, 30.0), (200.0, 60.0, 151.0), (80.0, 80.0, 0.0), (60.0, 20.0, 90.0)])
def test_axes_orientation_and_ellipticity_vector(a, b, phi):
    d = beam_shape.observe_shape(ellipse(a, b, phi), 2.0)
    assert d["valid"]
    assert abs(d["a_nm"] - a) < 0.06 * a + 3 and abs(d["b_nm"] - b) < 0.06 * b + 3
    e = (a - b) / (a + b)
    want = (e * math.cos(2 * math.radians(phi)), e * math.sin(2 * math.radians(phi)))
    assert np.hypot(d["ellipticity"][0] - want[0], d["ellipticity"][1] - want[1]) < 0.04
    assert np.hypot(d["centre_nm"][0] - 30.0, d["centre_nm"][1] + 20.0) < 2.0
    assert abs(d["radius_nm"] - math.sqrt(a * b)) < 0.06 * math.sqrt(a * b) + 2


def test_invalid_when_clipped_or_empty():
    assert not beam_shape.observe_shape(ellipse(300.0, 300.0, 0.0, centre_nm=(400.0, 0.0)), 2.0)["valid"]
    assert not beam_shape.observe_shape(np.zeros((64, 64)), 2.0)["valid"]
