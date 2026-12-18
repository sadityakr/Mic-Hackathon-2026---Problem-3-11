"""Spot-track eye offline: synthetic beam-rocking series (tests/emloop/rock/synth.py)."""
import numpy as np
import pytest

from emloop.core.types import FrameView, PhysicalChange, Sampling
from emloop.eyes import spot_tracks as st

from . import synth

PX = 0.33
TILTS = np.r_[np.zeros((1, 2)), synth.ring(35.0, 16)]


@pytest.fixture(scope="module")
def crystal():
    return synth.crystal((12.0, -20.0))


@pytest.mark.parametrize("walk", [0.0, 1.0, 0.6 + 0.2j])
def test_walk_gain_is_measured_not_assumed(crystal, walk):
    ser = st.track_series(synth.render(crystal, TILTS, walk=walk), PX, TILTS)
    assert ser.walk_gain is not None and abs(ser.walk_gain - walk) < 0.02
    assert ser.walk_pairs >= 20 and ser.n_tracks >= 8
    assert np.allclose(ser.beam_response, np.eye(2), atol=0.02)


def test_positions_and_intensities_follow_the_forward_model(crystal):
    ser = st.track_series(synth.render(crystal, TILTS, walk=1.0), PX, TILTS)
    checked = 0
    for f in (3, 9, 14):
        pos, I = synth.spots(crystal, TILTS[f])
        k = int(np.argmax(I))                                        # brightest reflection of that frame
        d = [np.hypot(*(t.pos_mrad - pos[k])) for t in ser.tracks]
        j = int(np.argmin(d))
        assert d[j] < 0.5                                            # tracked, at its zero-tilt position
        t = ser.tracks[j]
        assert t.observable[f] and t.detected[f]
        model = []                                                   # the same reflection through the whole series
        for tl in TILTS:
            p2, I2 = synth.spots(crystal, tl)
            dd = np.hypot(*(p2 - pos[k]).T)
            model.append(I2[int(np.argmin(dd))] if dd.min() < 0.3 else 0.0)
        m = t.observable
        assert np.corrcoef(np.asarray(model)[m], t.I[m])[0, 1] > 0.98
        checked += 1
    assert checked == 3


def test_static_artifact_is_flagged_and_not_tracked(crystal):
    ser = st.track_series(synth.render(crystal, TILTS, static=((120.0, 300.0, 900.0),)), PX, TILTS)
    assert len(ser.static) >= 1 and all(t.static for t in ser.static)
    c = (512 - 1) / 2
    art = np.array([(120.0 - c) * PX, -(300.0 - c) * PX])
    assert min(np.hypot(*(t.pos_mrad - art)) for t in ser.static) < 1.0
    # no reflection track sits on the artifact in every frame it was detected
    assert all(t.n_detected < 12 or np.hypot(*(t.pos_mrad - art)) > 2.0 for t in ser.tracks)


def test_acceptance_and_beam_disc_make_frames_unobservable(crystal):
    ser = st.track_series(synth.render(crystal, TILTS, walk=1.0), PX, TILTS, acceptance_radius_frac=1.0)
    assert any((~t.observable).any() for t in ser.tracks)           # some reflections leave the screen at 35 mrad
    assert all(np.isnan(t.I[~t.observable]).all() for t in ser.tracks)


def test_no_crystal_gives_no_tracks_and_no_gain():
    rng = np.random.default_rng(1)
    frames = synth.render(synth.crystal((0.0, 0.0)), TILTS[:5], total=0.0, static=())
    ser = st.track_series(frames + rng.normal(0, 1, frames.shape), PX, TILTS[:5])
    assert ser.n_tracks == 0 and ser.walk_gain is None and ser.frame_valid.all()


def test_eye_protocol_needs_the_tilt_metadata(crystal):
    frames = synth.render(crystal, TILTS[:6])
    views = [FrameView("f%d" % i, a, Sampling("diffraction", PX)) for i, a in enumerate(frames)]
    eye = st.SpotTrackEye()
    with pytest.raises(ValueError):
        eye.observe(views)
    feats = eye.observe(views, PhysicalChange({"beam_tilt": TILTS[:6]}))
    assert feats[0].quantity == "spot_tracks" and feats[0].frame == "beam" and feats[0].inputs == tuple(v.id for v in views)
