"""Offline tests of the radial spot eye (emloop.eyes.spots_radial): synthetic patterns with a known origin, and one
recorded screen-camera pattern when the reference data are on this machine (skipped otherwise)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from emloop.eyes import spots_radial as sr

PX = 20.0 / (0.295 * 512)                # mrad per px of the reference patterns
SIG = 0.49 / PX                          # spot width equal to the eye's smoothing width (px)
REF = Path(os.environ.get("EMLOOP_AUTOZONE_REFDATA", "/home/user/refdata/ext-autozone_r0"))


CPE = 0.05                               # counts per electron of the simulated detector


def _frame(spots, origin_px=(255.5, 255.5), n=512, seed=0, halo=4000.0, ring=30.0, noise=True, beam=60000.0):
    """Direct beam + smooth halo + an amorphous ring + Gaussian spots [(x_px, y_px, counts)]; Poisson noise of the
    electrons behind the counts."""
    yy, xx = np.mgrid[:n, :n].astype(float)
    r = np.hypot(xx - origin_px[0], yy - origin_px[1])
    img = beam * np.exp(-0.5 * (r / 3.0) ** 2) + halo / (1.0 + (r / 6.0) ** 2) \
        + ring * np.exp(-0.5 * ((r - 70.0) / 8.0) ** 2) + 2.0
    for x, y, c in spots:
        img += c / (2 * math.pi * SIG ** 2) * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / SIG ** 2)
    if noise:
        img = np.random.default_rng(seed).poisson(img / CPE).astype(float) * CPE
    return np.clip(img, 0, 65535)


def _match(found_px, x, y):
    d = np.hypot(found_px[:, 0] - x, found_px[:, 1] - y)
    return int(d.argmin()), float(d.min())


SPOTS = [(330.3, 255.5, 60000.0), (180.7, 255.5, 30000.0), (255.5, 150.25, 20000.0), (300.6, 345.8, 8000.0),
         (150.4, 140.9, 4000.0), (395.2, 330.1, 2500.0)]


def test_positions_and_counts_of_known_spots():
    res = sr.observe(_frame(SPOTS), PX, counts_per_e=CPE)
    assert res.valid and res.n == len(SPOTS)
    for x, y, c in SPOTS:
        k, d = _match(res.pos_px, x, y)
        assert d < (0.02 if c >= 8000 else 0.1), (x, y, c, d)
        assert d * PX < 4 * res.sigma_pos[k] * math.sqrt(2), (c, d, res.sigma_pos[k] / PX)   # stated sigma holds
        assert abs(res.I[k] / c - 1.0) < (0.03 if c >= 8000 else 0.1)
        assert abs(res.I[k] - c) < 5 * res.sigma_I[k] + 0.02 * c
        # mrad, x right, y UP, relative to the origin
        assert np.allclose(res.pos[k], [(x - 255.5) * PX, -(y - 255.5) * PX], atol=0.1 * PX)
    assert np.all(np.diff(res.I) <= 0)                                         # strongest first
    assert np.all(res.sigma_pos > 0) and res.sigma_pos[0] < res.sigma_pos[-1]  # weak spots are less certain
    # without noise the quadratic peak fit is good to a few thousandths of a pixel
    clean = sr.observe(_frame(SPOTS, noise=False), PX)
    assert max(_match(clean.pos_px, x, y)[1] for x, y, _ in SPOTS) < 0.004
    # an unknown gain is taken as one count per quantum: larger stated uncertainties, same positions
    unit = sr.observe(_frame(SPOTS), PX)
    assert np.allclose(unit.pos, res.pos) and np.all(unit.sigma_pos >= res.sigma_pos)


def test_halo_ring_and_noise_give_no_spots():
    res = sr.observe(_frame([]), PX)
    assert res.valid and res.n == 0 and res.pos.shape == (0, 2)
    assert res.quality["n_spots"] == 0.0 and np.isfinite(res.noise_counts)
    flat = sr.observe(np.zeros((512, 512)), PX)
    assert flat.valid and flat.n == 0


def test_radial_background_removes_the_halo_but_not_a_spot():
    img = _frame([(330.0, 255.0, 60000.0)], noise=False)
    sub, r, prof = sr.radial_subtract(img, (255.5, 255.5), 256.0)
    # away from the spot the halo and the ring are gone (they are rotationally symmetric about the origin)
    assert abs(sub[255, 180]) < 0.5 and abs(sub[185, 255]) < 0.5
    assert sub[255, 330] > 0.9 * 60000.0 / (2 * math.pi * SIG ** 2)
    assert prof[int(70 / 0.25)] > prof[int(110 / 0.25)]                        # the ring is in the profile


def test_given_origin_is_used_not_searched():
    """An origin away from the frame centre: positions refer to it; the eye does not look for the beam."""
    o = (268.0, 243.5)
    spots = [(o[0] + 80.25, o[1] - 10.5, 40000.0), (o[0] - 60.5, o[1] + 45.25, 30000.0)]
    img = _frame(spots, origin_px=o)
    om = ((o[0] - 255.5) * PX, -(o[1] - 255.5) * PX)
    res = sr.observe(img, PX, origin_mrad=om)
    assert np.allclose(sr.origin_to_px(om, PX, img.shape), o) and res.n == 2
    k, _ = _match(res.pos_px, *spots[0][:2])
    assert np.allclose(res.pos[k], [80.25 * PX, 10.5 * PX], atol=0.02 * PX)
    # lattice offset and the detector convention shift every position by a constant
    r2 = sr.observe(img, PX, origin_mrad=om, lattice_offset_mrad=(0.2, -0.1), pixel_centre_offset_px=0.5)
    assert np.allclose(r2.pos - res.pos, [0.5 * PX - 0.2, -0.5 * PX + 0.1], atol=1e-9)
    inv = sr.observe(img, PX, origin_mrad=om, wavelength_nm=1.9687e-3)
    assert np.allclose(inv.pos_inv_nm, inv.pos / 1.9687)


def test_exclusions_near_the_beam_the_edge_and_outside_the_q_range():
    near_beam = (255.5 + 3.0 / PX, 255.5, 50000.0)                             # 3 mrad < 3.75 mrad
    at_edge = (505.0, 255.5, 50000.0)                                          # 1 mrad from the edge, |q| > 24 mrad
    low_q = (255.5, 255.5 + 3.9 / PX, 50000.0)                                 # below 4 mrad
    good = (255.5 - 12.0 / PX, 255.5, 50000.0)
    res = sr.observe(_frame([near_beam, at_edge, low_q, good]), PX)
    assert res.n == 1 and _match(res.pos_px, *good[:2])[1] < 0.05
    assert abs(np.linalg.norm(res.pos[0]) - 12.0) < 0.01
    wide = sr.observe(_frame([near_beam, good]), PX, beam_exclusion_mrad=2.0, q_range_mrad=(2.0, 24.0))
    assert wide.n == 2


def test_friedel_pairs_reveal_a_wrong_origin():
    o = (255.5, 255.5)
    vec = [(60.0, 20.0), (-25.0, 70.0), (45.0, -55.0), (90.0, 5.0)]
    spots = [(o[0] + sx * x, o[1] + sx * y, 30000.0) for x, y in vec for sx in (1, -1)]
    img = _frame(spots)
    good = sr.observe(img, PX)
    off, sig, n = sr.friedel_origin_offset(good.pos)
    assert n == 4 and np.all(np.abs(off) < 0.01)
    bad = sr.observe(img, PX, origin_mrad=(0.5 * PX, -0.5 * PX))               # origin half a pixel off on both axes
    off, sig, n = sr.friedel_origin_offset(bad.pos)
    assert n == 4 and np.allclose(off, [-0.5 * PX, 0.5 * PX], atol=0.01)
    assert sr.friedel_origin_offset(np.zeros((0, 2)))[2] == 0
    assert sr.friedel_origin_offset(np.array([[5.0, 0.0], [0.0, 6.0]]))[2] == 0


def test_features_follow_the_eye_conventions():
    res = sr.observe(_frame(SPOTS), PX)
    feats = sr.to_features(res, frame_id="f1")
    by = {f["quantity"]: f for f in feats}
    sl = by["spot_list"]
    assert sl["unit"] == "mrad" and sl["frame"] == "detector" and sl["valid"] and sl["inputs"] == ("f1",)
    assert sl["source"].startswith("spots_radial@") and sl["cov"].shape == (2, 2)
    assert set(sl["value"]) >= {"pos", "I", "sigma_I", "sigma_pos"} and len(sl["value"]["I"]) == res.n
    assert not by["lattice_origin_offset"]["valid"]                            # no Friedel pairs in this pattern
    from emloop.core.types import QUANTITIES
    assert set(by) <= set(QUANTITIES)


def test_eye_takes_no_stage_or_instrument_input():
    import inspect
    names = set(inspect.signature(sr.observe).parameters)
    assert not names & {"alpha", "beta", "alpha_deg", "beta_deg", "camera_length", "camera_length_m", "specimen",
                        "phase", "stage"}


@pytest.mark.skipif(not (REF / "results.json").is_file(), reason="recorded reference patterns not on this machine")
def test_recorded_pattern_scale_and_origin():
    """An on-zone MgO [001] pattern of the reference run: the 200 ring sits at lambda / d = 9.349 mrad with the
    nominal sampling, and with the configured detector convention the Friedel pairs are centred on the origin."""
    from emloop.solvers.tilt_index import load_params                           # test only: read the configuration
    cfg = load_params()
    d = REF / "MgO_small_cubes_s201"
    stages = json.loads((d / "zones.json").read_text())["stages"]
    img = np.load(d / "series" / ("%d.npy" % stages.index("initial")))
    p, tau = np.load(d / "cal.npy")
    L = cfg["acquisition"]["camera_length_m"]
    px = cfg["acquisition"]["screen_width_mm"] / (L * img.shape[0])
    res = sr.observe(img, px, origin_mrad=p / L + tau, lattice_offset_mrad=tau, **cfg["eye"])
    assert res.valid and res.n >= 12
    q = np.linalg.norm(res.pos, axis=1)
    g200 = 1.9687e-3 * 1e3 / 0.210585
    inner = q[np.abs(q - g200) < 0.2]
    assert len(inner) == 4 and abs(inner.mean() - g200) < 0.005 and np.ptp(inner) < 0.02
    off, sig, n = sr.friedel_origin_offset(res.pos)
    assert n >= 6 and np.all(np.abs(off) < 0.005)
    raw = sr.observe(img, px, origin_mrad=p / L + tau, lattice_offset_mrad=tau,
                     **{**cfg["eye"], "pixel_centre_offset_px": 0.0})
    off0, _, _ = sr.friedel_origin_offset(raw.pos)
    assert np.allclose(off0, [-0.5 * px, 0.5 * px], atol=0.005)                 # the convention is needed on this twin
