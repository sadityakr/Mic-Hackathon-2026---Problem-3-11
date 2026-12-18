"""Breaker finding 1 (reports/breaker_3_11.md), from tmp/breaker/repro_tilt_overexposure.py: the real S5/S6 exposure
loop (diff_setup.adaptive_ceta -> stages.common.acquire_safe -> CameraGuard) over a tilt series whose brightest Bragg
reflection gets stronger from one pattern to the next. The fake camera clips at the full well like the twin and a
frame is over-exposed when the true peak exceeds 2500 e/native px/frame. Each pattern is at a new specimen tilt.
On f13191c (tilt not seen by the guard, prediction = brightest peak so far) case b over-exposes one frame."""
import types
from pathlib import Path

import numpy as np
import pytest

from emloop.core import CameraRefused, load_config
from emloop.core.belief import Belief
from emloop.core.types import Frame, Sampling
from emloop.instrument.guard import CameraGuard, DoseRecord, dose_key

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "emloop/configs/instruments/edmore_talos_300kv.yaml")
CPE, BIN, WELL = 3.2, 8.0, 2500.0
BOUND = 4.7e3                       # S5 Bragg peak bound, top of the measured live range (2.6e3-4.7e3 e/px/s)
BASE = {"mode": "diffraction", "spot": 9, "intensity": 0.48, "c2_um": 50, "beam_stop": "inserted", "cl_m": 0.38,
        "mag": None, "image_shift": (-7.75e-7, 1.25e-7), "beam_tilt": (0.0, 0.0), "beam_shift": (0.0, 0.0),
        "sa_aperture": "retracted", "stage_xy_m": (0.0, 0.0)}


def state(k):
    return dict(BASE, tilt_rad=(0.0035 * k, 0.0))                   # S6 tilt scan: 0.2 deg per pattern


class FakeInst:
    def __init__(self, rates):
        self.config, self.guard = CFG, CameraGuard(CFG)
        self.rates, self.i, self.log = list(rates), 0, []

    def acquire(self, req):
        s = state(self.i)
        v = self.guard.authorize(req, s)
        if not v.allowed:
            raise CameraRefused(v)
        R = self.rates[self.i]                                        # true brightest Bragg peak, e/native px/s
        e_true = R * req.exposure_s
        px = np.full((512, 512), 0.5 * BIN ** 2 * CPE)
        px[100:103, 100:103] = min(e_true, WELL) * BIN ** 2 * CPE     # clipped at the full well, outside the stop
        self.guard.record_measured(s, px, req.exposure_s, BIN, CPE, "ceta")
        self.log.append((self.i, e_true))
        return Frame("f%d" % self.i, px, Sampling(kind="diffraction", pixel=0.1, wavelength_nm=0.00197,
                                                  counts_per_e=CPE), (0, 0), "ceta", req.purpose,
                     {"binning": BIN, "counts_per_e": CPE})


def run(rates):
    from emloop.stages.diff_setup import adaptive_ceta
    inst = FakeInst(rates)
    inst.guard.records[dose_key(state(0))] = DoseRecord(state(0), 3.5, "probe:flucam(worst_case)", raw_rate=0.175)
    tracer = types.SimpleNamespace(estimate=lambda *a, **k: None, note=lambda *a, **k: None)
    ctx = types.SimpleNamespace(instrument=inst, belief=Belief(), tracer=tracer)
    ctx.belief.notes.update({"diff_size_px": 512, "diff_exposure_s": 0.05, "diff_exposure_max_s": 10.0,
                             "diff_ready": True, "diff_bragg_bound": BOUND})          # as S5 leaves them
    for k in range(len(rates)):
        inst.i = k
        try:
            adaptive_ceta(ctx, "tilt pattern %d" % k)
        except CameraRefused:
            pass
    return [e for _, e in inst.log]


@pytest.mark.parametrize("rates", [[3, 3, 30, 35, 60, 40],                       # a) MgO-like, weak
                                   [60, 60, 60, 180, 600, 600, 600, 200],         # b) crossing a Bragg condition
                                   [300, 300, 300, 650, 650],                     # c) adaptive, then 2.2x brighter
                                   [10, 10, BOUND, BOUND]])                       # d) a reflection at the bound
def test_no_overexposure_across_tilts(rates):
    e = run(rates)
    assert len(e) == len(rates)                                       # every pattern was still taken
    assert max(e) <= WELL / 2 + 1e-6, e                               # within the well margin, never over


def test_moved_specimen_without_bound_needs_a_probe():
    g = CameraGuard(CFG)
    from emloop.core.types import AcquisitionRequest
    req = AcquisitionRequest("ceta", 512, 1.0)
    g.records[dose_key(state(0))] = DoseRecord(state(0), 3.5, "measured:ceta")
    assert g.authorize(req, state(0)).allowed
    v = g.authorize(req, state(3))
    assert v.rule == "dose_unverified" and (v.suggest or "").startswith("probe:")
    import dataclasses
    v = g.authorize(dataclasses.replace(req, peak_rate_bound=BOUND), state(3))
    assert v.rule == "over_exposure" and v.predicted_peak_rate == BOUND


def test_measured_never_lowers_probe_and_uses_brightest_pixel():
    g = CameraGuard(CFG)
    s = state(0)
    g.records[dose_key(s)] = DoseRecord(s, 50.0, "probe:flucam(worst_case)", raw_rate=2.5)
    px = np.zeros((64, 64)); px[5, 5] = 10 * CPE                       # one bright pixel, 10 e in 1 s
    g.record_measured(s, px, 1.0, 1.0, CPE, "ceta")
    assert g.records[dose_key(s)].peak_rate == 50.0                   # the cautious probe stays
    px[5, 5] = 80 * CPE
    g.record_measured(s, px, 1.0, 1.0, CPE, "ceta")
    assert g.records[dose_key(s)].peak_rate == pytest.approx(80.0)    # single pixel, not a top-4 mean (20)


def test_frames_per_acquisition_assumed_one_unless_verified():
    from dataclasses import replace
    from emloop.core.types import AcquisitionRequest
    det = CFG.detectors["ceta"]
    assert det.frames_per_acquisition == 1 and det.frames_status == "unknown"
    req = AcquisitionRequest("ceta", 512, 1.0)
    assert CameraGuard.frames_per_acquisition(replace(det, frames_per_acquisition=4), req) == 1
    assert CameraGuard.frames_per_acquisition(replace(det, frames_per_acquisition=4, frames_status="known"), req) == 4
    assert CameraGuard.frames_per_acquisition(det, replace(req, frames_combined=3)) == 3
