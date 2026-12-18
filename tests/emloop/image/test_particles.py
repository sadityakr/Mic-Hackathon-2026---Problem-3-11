"""Synthetic-only tests of the particle eye: position convention, invalid on noise, rod orientation, Feature wrap."""
import numpy as np
import pytest

from emloop.core.types import FrameView, Sampling
from emloop.eyes.particles import COLUMNS, ParticleEye, detect_particles

PX = 1.0


def _ring_image(shape=(256, 256), cx=0.0, cy=0.0, r=6.0, amp=60.0, base=400.0, seed=0, noise=15.0):
    """Defocused particle: dark disc core with a bright halo, offset (cx, cy) px from the frame centre."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(xx - ((W - 1) / 2 + cx), yy - ((H - 1) / 2 + cy))
    prof = -amp * np.exp(-0.5 * (rr / (0.7 * r)) ** 2) + 0.5 * amp * np.exp(-0.5 * ((rr - 1.7 * r) / (0.5 * r)) ** 2)
    rng = np.random.default_rng(seed)
    return base + prof + rng.normal(0, noise, shape)


def test_position_convention():
    # particle 30 px right of and 20 px below the centre: x = +30 nm (column), y = +20 nm (row down)
    img = _ring_image(cx=30.0, cy=20.0)
    pl = detect_particles(img, PX)
    assert pl.valid and len(pl) >= 1
    x, y = pl.table[0, 0], pl.table[0, 1]
    assert abs(x - 30.0) < 1.5 and abs(y - 20.0) < 1.5
    # nm scaling
    pl2 = detect_particles(img, 2.5)
    assert abs(pl2.table[0, 0] - 75.0) < 4 and abs(pl2.table[0, 1] - 50.0) < 4


def test_invalid_on_noise():
    rng = np.random.default_rng(3)
    for base, sd in ((400.0, 20.0), (50.0, 17.0)):
        img = base + rng.normal(0, sd, (512, 512))
        pl = detect_particles(img, PX)
        assert not pl.valid
        assert (pl.col("confidence") > 0.5).sum() == 0


def _rod_image(angle_deg, shape=(256, 256), L=120.0, w=6.0, amp=70.0, seed=1):
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    a = np.radians(angle_deg)
    u = (xx - (W - 1) / 2) * np.cos(a) + (yy - (H - 1) / 2) * np.sin(a)
    v = -(xx - (W - 1) / 2) * np.sin(a) + (yy - (H - 1) / 2) * np.cos(a)
    body = np.exp(-0.5 * (v / (0.5 * w)) ** 8 * 1.0) * (np.abs(u) < L / 2)
    from scipy import ndimage as ndi
    prof = -amp * ndi.gaussian_filter(body, 1.2)
    rng = np.random.default_rng(seed)
    return 400.0 + prof + rng.normal(0, 15.0, shape)


@pytest.mark.parametrize("angle", [0.0, 30.0, -50.0, 80.0])
def test_rod_orientation(angle):
    pl = detect_particles(_rod_image(angle), PX)
    assert pl.valid
    rods = pl.table[pl.col("kind") == 1]
    assert len(rods) == 1
    r = rods[0]
    d = np.degrees(r[COLUMNS.index("angle_rad")])
    diff = (d - angle + 90) % 180 - 90                  # axis angle is modulo 180 deg
    assert abs(diff) < 4.0
    assert r[COLUMNS.index("elongation")] > 5
    assert abs(r[COLUMNS.index("length_nm")] - 120) < 25
    assert abs(r[0]) < 2 and abs(r[1]) < 2


def test_eye_wrapper():
    img = _ring_image(cx=-20.0, cy=10.0)
    fv = FrameView("f0", img, Sampling("image", PX))
    eye = ParticleEye()
    assert eye.accepts == {"image"} and eye.produces == {"particle_list"} and eye.requires == frozenset()
    (f,) = eye.observe([fv])
    assert f.quantity == "particle_list" and f.frame == "detector" and f.unit == "nm" and f.valid
    assert f.value.shape[1] == len(COLUMNS) and f.cov.shape == (len(f.value), 2)
    assert abs(f.value[0, 0] + 20.0) < 1.5 and abs(f.value[0, 1] - 10.0) < 1.5


def test_bright_core_polarity():
    img = 800.0 - (_ring_image(cx=10.0, cy=-15.0) - 400.0)          # defocus of the other sign: contrast inverted
    pl = detect_particles(img, PX)
    assert pl.valid
    assert abs(pl.table[0, 0] - 10.0) < 1.5 and abs(pl.table[0, 1] + 15.0) < 1.5
    assert pl.table[0, COLUMNS.index("bright_core")] == 1.0


# ---- one faceted particle = one candidate (corner merge) ----------------------------------------------------------
def _cube_corners_image(sep=12.0, cx=20.0, cy=-15.0, far=(-70.0, 60.0), seed=4):
    """A 'cube' seen as four dark corner blobs ``sep`` px apart (Fresnel fringe narrower than the particle), plus one
    single blob far away."""
    H = W = 256
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.full((H, W), 400.0)
    pts = [(cx + sx * sep / 2, cy + sy * sep / 2) for sx in (-1, 1) for sy in (-1, 1)] + [far]
    for (px_, py_) in pts:
        rr = np.hypot(xx - ((W - 1) / 2 + px_), yy - ((H - 1) / 2 + py_))
        img += -70.0 * np.exp(-0.5 * (rr / 2.2) ** 2)
    return img + np.random.default_rng(seed).normal(0, 12.0, (H, W))


def test_cube_corners_merge_into_one_candidate():
    img = _cube_corners_image()
    near = lambda pl: [r for r in pl.table if np.hypot(r[0] - 20.0, r[1] + 15.0) < 14.0]
    SR = (5.0, 14.0)                                       # size hint: the eye looks for 3-25 px objects
    raw, merged = near(detect_particles(img, PX, SR, merge_factor=0.0)), near(detect_particles(img, PX, SR))
    assert len(raw) >= 3                                   # without the merge: the corners are separate candidates
    assert len(merged) == 1
    c = dict(zip(COLUMNS, merged[0]))
    assert c["n_merged"] >= 3 and abs(c["x_nm"] - 20.0) < 2.0 and abs(c["y_nm"] + 15.0) < 2.0
    assert 10.0 <= c["size_nm"] <= 30.0                    # size = the extent of the group, not of one corner
    # the single blob far away stays single, and it is the cube's only neighbour
    pl = detect_particles(img, PX, SR)
    far = [dict(zip(COLUMNS, r)) for r in pl.table if np.hypot(r[0] + 70.0, r[1] - 60.0) < 4.0]
    assert len(far) == 1 and far[0]["n_merged"] == 1
    assert c["neighbour_nm"] > 80.0 and c["isolation_nm"] > 80.0


def test_merge_close_refuses_chains_beyond_the_extent():
    from emloop.eyes.particles import merge_close
    row = [dict(x=10.0 * i, y=0.0, d=8.0, z=10.0, L=8.0, w=8.0, el=1.0) for i in range(8)]   # a strand of blobs
    one = merge_close(row, 1.0, 1.5, max_extent_nm=np.inf)
    assert len(one) == 1 and one[0]["n_merged"] == 8
    capped = merge_close(row, 1.0, 1.5, max_extent_nm=30.0)
    assert len(capped) >= 2 and all(c["d"] <= 38.0 for c in capped)
    assert sum(c["n_merged"] for c in capped) == 8
    assert [c["n_merged"] for c in merge_close(row, 1.0, 0.0)] == [1] * 8                     # switched off
    # z-weighted centroid of a group without a central member
    mk = lambda x, y, z: dict(x=x, y=y, d=8.0, z=z, L=8, w=8, el=1)
    three = merge_close([mk(0.0, 0.0, 30.0), mk(8.0, 0.0, 10.0), mk(4.0, 7.0, 10.0)], 1.0)
    assert len(three) == 1 and abs(three[0]["x"] - 2.4) < 1e-9 and abs(three[0]["y"] - 1.4) < 1e-9
    assert three[0]["spread"] > 0 and three[0]["n_merged"] == 3
    # a core with a weak satellite keeps the core's own (sub-pixel) position
    core = merge_close([mk(0.0, 0.0, 30.0), mk(9.0, 0.0, 6.0), mk(-9.0, 0.5, 6.0)], 1.0)
    assert len(core) == 1 and core[0]["x"] == 0.0 and core[0]["y"] == 0.0
