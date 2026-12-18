"""Pure helpers of the image-loop stages (no instrument)."""
import numpy as np

from emloop.stages import imaging as im
from emloop.stages.survey import rank, DEFAULTS


def _rot(d):
    a = np.radians(d)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


M = np.array([[-0.1083548, -0.9941123], [-0.9941123, 0.1083548]])


def test_signed_D_sign_and_rotation():
    for D in (-41.6, 0.15, 31.7):
        A = D * (_rot(7.6) @ M)                 # image rotation at another magnification
        Dm, rot = im.signed_D(A, M)
        assert abs(Dm - D) < 1e-5 * abs(D) + 1e-9
        assert abs(abs(rot) - 7.6) < 1e-3


def test_rank_prefers_isolated_central_blobs():
    c = lambda x, y, iso, conf=0.9, kind=0, sup=0: dict(x_nm=x, y_nm=y, size_nm=12, isolation_nm=iso, confidence=conf,
                                                         kind=kind, on_support=sup)
    cands = [c(0, 50, 80), c(100, 0, 300), c(2000, 0, 400), c(10, 10, 300, kind=1), c(20, 0, 300, sup=1), c(-50, 0, 250, 0.3)]
    r = rank(cands, 5600.0, DEFAULTS)
    # filters: low isolation (<100), rod, on support, low confidence; none meets 550 nm -> most isolated first
    assert [round(x["x_nm"]) for x in r] == [2000, 100]
    assert not r[0]["isolation_met"]


def test_K_maps_walk_directions():
    from types import SimpleNamespace
    from emloop.core.config import load_config
    cfg = load_config("emloop/configs/instruments/edmore_talos_300kv.yaml")
    K = im.K_stage_to_image(cfg)
    # a +y view move (alpha walk for zE > 0) moves content towards ~174 deg (measured E4)
    d = K @ np.array([0.0, 1.0])
    assert abs(np.degrees(np.arctan2(d[1], d[0])) - 173.5) < 3


def test_survey_rank_prefers_isolation_radius_and_falls_back():
    from emloop.stages.survey import rank, DEFAULTS
    base = dict(size_nm=10, elongation=1, angle_rad=0, contrast_z=10, length_nm=10, width_nm=10, kind=0,
                on_support=0, bright_core=0)
    c = [dict(base, x_nm=0, y_nm=0, isolation_nm=200, confidence=0.99),
         dict(base, x_nm=300, y_nm=0, isolation_nm=700, confidence=0.6),
         dict(base, x_nm=-200, y_nm=0, isolation_nm=400, confidence=0.9)]
    r = rank(c, 5600.0, dict(DEFAULTS))
    assert r[0]["isolation_nm"] == 700 and r[0]["isolation_met"]
    r = rank(c[::2], 5600.0, dict(DEFAULTS))          # none meets 550: most isolated first, flagged
    assert r[0]["isolation_nm"] == 400 and not r[0]["isolation_met"]
    near_edge = dict(base, x_nm=2500, y_nm=0, isolation_nm=900, confidence=0.9)
    r = rank([near_edge], 5600.0, dict(DEFAULTS, max_dist_frac=0.5))
    assert r[0]["iso_eff_nm"] == 300 and not r[0]["isolation_met"]   # unseen neighbours beyond the frame edge
