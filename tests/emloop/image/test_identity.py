"""Identity eye, synthetic frames only: confirmed / ambiguous / lost, and 'a candidate elsewhere is never adopted'."""
import numpy as np
import pytest

from emloop.core.types import FrameView, PhysicalChange, Sampling
from emloop.eyes.identity import AMBIGUOUS, CONFIRMED, LOST, STATUS_NAMES, IdentityEye, assess_identity

PX = 1.0
N = 256


_TEX = None


def texture(d=(0.0, 0.0), n=N, amp=10.0):
    """Fine fixed texture (like a support film) displaced by the integer shift ``d``: scene context that is not
    a particle."""
    global _TEX
    if _TEX is None:
        from scipy import ndimage as ndi
        t = ndi.gaussian_filter(np.random.default_rng(99).normal(0, 1.0, (2 * N, 2 * N)), 1.5)
        _TEX = t / t.std()
    o = N // 2
    return amp * _TEX[o - int(d[1]):o - int(d[1]) + n, o - int(d[0]):o - int(d[0]) + n]


def scene(objs, seed=0, n=N, context=None):
    """Defocused particles (dark core, bright halo) at (x, y, r) px from the centre; ``context``: displacement of
    the film texture (None = no texture, the particles are the only structure)."""
    yy, xx = np.mgrid[0:n, 0:n]
    img = 400.0 + np.random.default_rng(seed).normal(0, 12.0, (n, n))
    for (x, y, r) in objs:
        rr = np.hypot(xx - ((n - 1) / 2 + x), yy - ((n - 1) / 2 + y))
        img += -70.0 * np.exp(-0.5 * (rr / (0.7 * r)) ** 2) + 35.0 * np.exp(-0.5 * ((rr - 1.7 * r) / (0.5 * r)) ** 2)
    return img + (texture(context, n) if context is not None else 0.0)


def eye_size(img, px, xy):
    """Size of the object at ``xy`` as the particle eye reports it (what the pipeline stores with a reference)."""
    t = cands(img, px)
    i = int(np.argmin(np.hypot(t[:, 0] - xy[0], t[:, 1] - xy[1])))
    assert np.hypot(t[i, 0] - xy[0], t[i, 1] - xy[1]) < 5 * px
    return float(t[i, 2])


def cands(img, px):
    from emloop.eyes.particles import detect_particles
    return detect_particles(img, px).table


def assess(ref, rpx, xy, cur, px, **kw):
    """The pipeline's call: reference size and current candidates from the same particle eye."""
    return assess_identity(ref, rpx, xy, eye_size(ref, rpx, xy), cur, px, candidates=cands(cur, px), **kw)


def shifted(objs, d):
    return [(x + d[0], y + d[1], r) for x, y, r in objs]


def test_confirmed_after_a_known_move_with_scene_context():
    target, d = (10.0, -5.0, 6.0), (-12.0, 7.0)
    ref = scene([target], 1, context=(0, 0))
    cur = scene(shifted([target], d), 2, context=d)
    r = assess(ref, PX, target[:2], cur, PX, expected_shift_nm=d, expected_sigma_nm=6.0)
    assert r.status == CONFIRMED, (r.reason, r.quality)
    assert np.hypot(*(r.offset_nm - np.array([-2.0, 2.0]))) < 2.0 and r.sigma_nm < 6.0
    assert r.quality["registration_ok"] == 1.0 and r.quality["reg_masked_disagree_nm"] < 5.0
    assert r.quality["reg_target_only"] == 0.0 and r.quality["ncc"] >= 0.3 and r.quality["n_rivals"] == 0


def test_confirmed_without_expectation_needs_scene_registration():
    target, d = (10.0, -5.0, 6.0), (15.0, 9.0)
    ref = scene([target], 1, context=(0, 0))
    cur = scene(shifted([target], d), 2, context=d)
    r = assess(ref, PX, target[:2], cur, PX)
    assert r.status == CONFIRMED and np.hypot(*(r.offset_nm - np.array([25.0, 4.0]))) < 2.0
    # a target-only scene and no expectation: nothing predicts the position -> never confirmed
    r2 = assess(scene([target], 1), PX, target[:2], scene(shifted([target], d), 2), PX)
    assert r2.status == AMBIGUOUS and r2.quality["registration_ok"] == 0.0


def test_lost_when_the_target_left_and_the_neighbour_is_never_adopted():
    # the scene did not move (the film texture agrees), the target is gone, a look-alike sits 60 px away
    target, other = (0.0, 0.0, 6.0), (60.0, 10.0, 6.0)
    ref = scene([target, other], 1, context=(0, 0))
    cur = scene([other], 2, context=(0, 0))
    r = assess(ref, PX, target[:2], cur, PX, expected_shift_nm=(0.0, 0.0), expected_sigma_nm=5.0)
    assert r.status == LOST and r.offset_nm is None, r.quality
    assert abs(r.quality["elsewhere_x_nm"] - 60.0) < 3 and abs(r.quality["elsewhere_y_nm"] - 10.0) < 3
    # ... also with a vague expectation whose gate reaches the neighbour? no: registration pins the scene
    r = assess(ref, PX, target[:2], cur, PX, expected_shift_nm=(0.0, 0.0), expected_sigma_nm=40.0)
    assert r.status == LOST and r.quality["registration_ok"] == 1.0
    # the eye wrapper: invalid feature, NaN value, status code lost
    sm = Sampling("image", PX)
    f = IdentityEye().observe([FrameView("a", ref, sm), FrameView("b", cur, sm)],
                              change=PhysicalChange({"image_shift": np.zeros(2)}, {"image_shift": np.array([25.0, 25.0])}),
                              hints={"particle_offset": target[:2], "size_nm": eye_size(ref, PX, target[:2]),
                                     "particle_list": cands(cur, PX)})[0]
    assert f.quantity == "particle_offset" and not f.valid and np.all(np.isnan(f.value))
    assert STATUS_NAMES[int(f.quality["status_code"])] == LOST


def test_look_alike_registered_onto_the_old_place_is_not_confirmed():
    # target-only scenes: the target vanished and a twin of it appears 40 px away. Whole-frame registration alone
    # would 'explain' this as a 40 px move; the solver says nothing moved (sigma 4 nm) -> lost, not adopted
    target = (0.0, 0.0, 6.0)
    r = assess(scene([target], 1), PX, target[:2], scene([(40.0, 0.0, 6.0)], 2), PX,
               expected_shift_nm=(0.0, 0.0), expected_sigma_nm=4.0)
    assert r.status == LOST and r.quality.get("reg_contradicts_expectation") == 1.0
    assert abs(r.quality["elsewhere_x_nm"] - 40.0) < 3


def test_ambiguous_when_a_rival_is_inside_the_gate():
    # two look-alikes 60 px apart and a prediction no better than 25 nm: either could be the target
    target = (0.0, 0.0, 6.0)
    ref = scene([target], 1)
    cur = scene([(30.0, 0.0, 6.0), (-30.0, 0.0, 6.0)], 2)
    r = assess(ref, PX, target[:2], cur, PX, expected_shift_nm=(0.0, 0.0), expected_sigma_nm=25.0)
    assert r.status == AMBIGUOUS and r.quality["n_rivals"] >= 1 and r.offset_nm is not None, r.quality
    # the same pair with a tight prediction on one of them: confirmed
    r = assess(ref, PX, target[:2], cur, PX, expected_shift_nm=(30.0, 0.0), expected_sigma_nm=3.0)
    assert r.status == CONFIRMED and abs(r.offset_nm[0] - 30.0) < 2.0


def test_other_sampling_and_other_defocus():
    # reference at 2 nm/px, new frame at 1 nm/px (the target is twice as large in pixels): patch resampled
    ref = scene([(20.0, 10.0, 5.0)], 1)                         # px at 2 nm/px -> (40, 20) nm, r 10 nm
    cur = scene([(3.0, -2.0, 10.0)], 2)
    kw = dict(expected_shift_nm=(-40.0, -20.0), expected_sigma_nm=10.0)
    r = assess(ref, 2.0, (40.0, 20.0), cur, 1.0, **kw)
    assert r.status == CONFIRMED and np.hypot(*(r.offset_nm - np.array([3.0, -2.0]))) < 2.5, r.quality
    assert r.quality["same_sampling"] == 0.0 and r.quality["ncc"] >= 0.3
    # appearance not comparable (another defocus): size and position only; a far smaller object is not the target
    r = assess(ref, 2.0, (40.0, 20.0), cur, 1.0, compare_morphology=False, **kw)
    assert r.status == CONFIRMED and "ncc" not in r.quality
    r = assess(ref, 2.0, (40.0, 20.0), scene([(3.0, -2.0, 2.5)], 3), 1.0, compare_morphology=False, **kw)
    assert r.status == LOST, r.quality


def test_patch_at_the_predicted_place_counts_even_if_the_detector_centre_is_off():
    # the particle eye reports the object 14 px from its true centre (a large merged group on a strand); the
    # reference patch is at the registered place all the same -> confirmed there, not lost
    target = (0.0, 0.0, 6.0)
    ref = scene([target], 1, context=(0, 0))
    cur = scene([(4.0, 3.0, 6.0)], 2, context=(4, 3))
    t = cands(cur, PX).copy()
    i = int(np.argmin(np.hypot(t[:, 0] - 4.0, t[:, 1] - 3.0)))
    t[i, 0] += 14.0
    r = assess_identity(ref, PX, target[:2], eye_size(ref, PX, target[:2]), cur, PX, expected_shift_nm=(4.0, 3.0),
                        expected_sigma_nm=8.0, candidates=t[[i]])
    assert r.status == CONFIRMED and np.hypot(*(r.offset_nm - np.array([4.0, 3.0]))) < 2.0, (r.status, r.quality)
