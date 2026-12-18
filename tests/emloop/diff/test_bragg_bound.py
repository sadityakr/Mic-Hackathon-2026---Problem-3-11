from emloop.solvers.bragg_bound import area_fraction, bragg_bound, largest_crystal_in_disc


def test_fraction_is_one_when_size_or_radius_unknown():
    assert area_fraction(None, 14.0, 3.0) == 1.0
    assert area_fraction(35.0, None, 3.0) == 1.0
    assert largest_crystal_in_disc(14.0, 200.0, None, 5.0) is None


def test_small_crystal_in_small_disc_gets_credit_capped_at_one():
    f = area_fraction(35.0, 14.0, 3.0)
    assert abs(f - 3.0 * 49.0 / 1225.0) < 1e-12
    assert area_fraction(10.0, 40.0, 3.0) == 1.0


def test_neighbour_inside_disc_gives_no_credit():
    assert largest_crystal_in_disc(14.0, 150.0, 170.0, 10.0) is None
    assert largest_crystal_in_disc(14.0, 300.0, 35.0, 10.0) == 14.0


def test_refusal_when_over():
    v = bragg_bound(8e4, None, None, 3.0, 1e5, 2.0)
    assert v["verdict"] == "refuse" and v["area_fraction"] == 1.0
    v = bragg_bound(8e4, 35.0, 14.0, 3.0, 1e5, 2.0)
    assert v["verdict"] == "ok" and v["bound"] < 1e4


def test_radial_median_removes_ring_keeps_spot():
    import numpy as np
    from emloop.eyes.spots import radial_median
    yy, xx = np.mgrid[:128, :128]
    r = np.hypot(xx - 64, yy - 64)
    img = 50 * np.exp(-((r - 30) / 3) ** 2)           # amorphous ring
    img[64 + 20, 64 - 3:64 + 3] += 400                 # compact Bragg spot
    res = img - radial_median(img, (64, 64))
    assert abs(res[64, 94]) < 5 and res[84, 64] > 300
