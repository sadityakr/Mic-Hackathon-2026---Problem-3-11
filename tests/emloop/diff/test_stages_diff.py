"""S5/S6 stage behaviour offline with a small physical fake (no AutoScript): disc placement through a measured
beam-shift response, direct beam centred under the stop, exact restore of the imaging state, clean failures."""
import numpy as np

from emloop.core.belief import Belief
from emloop.core.interfaces import Budget, StageContext
from emloop.core.types import Frame, Sampling
from emloop.stages import diff_setup, orientation


class Tracer:
    def __getattr__(self, name):
        return lambda *a, **k: None


class FakeColumn:
    """Imaging: a disc (screen radius 300 nm) at offset0 + beam_shift (1:1, nm). Diffraction: the direct beam at
    pix0 + 0.1 px/nm x image shift (y mirrored); the stop at the frame centre transmits 1 %."""

    def __init__(self, offset0=(2200.0, -1000.0), pix0=(330.0, 190.0)):
        self.s = {"projector_mode": "imaging", "magnification": 660000.0, "spot": 3, "intensity": 0.6,
                  "beam_shift": (0.0, 0.0), "image_shift": (1e-9, -2e-9), "beam_stop": "retracted",
                  "stage_alpha": 0.0, "stage_beta": 0.0, "c2_aperture": 150}
        self.offset0, self.pix0 = np.array(offset0), np.array(pix0)
        self.n = 0

    def read(self, c):
        return self.s[c]

    def apply(self, a):
        self.s[a.control] = a.target

    def acquire(self, req):
        self.n += 1
        n = req.size_px
        yy, xx = np.mgrid[:n, :n]
        if self.s["projector_mode"] == "imaging":
            fov = 4500.0 * 59000.0 / self.s["magnification"]             # nm: 1.8 um at 150 kx
            nmpp = fov / n
            c = self.offset0 + np.array(self.s["beam_shift"]) * 1e9
            cx, cy = n / 2 + c[0] / nmpp, n / 2 - c[1] / nmpp
            img = 2000.0 * (np.hypot(xx - cx, yy - cy) < 300.0 / nmpp) + 1.0
            samp = Sampling(kind="image", pixel=nmpp, wavelength_nm=0.00197, counts_per_e=1.0, status="known")
        else:
            ish = np.array(self.s["image_shift"]) * 1e9
            bx, by = self.pix0[0] + 0.1 * ish[0], self.pix0[1] - 0.1 * ish[1]
            amp = 5e4 * (float(self.s.get("c2_aperture", 150)) / 150.0) ** 2 * (0.38 / float(self.s.get("camera_length", 0.38))) ** 2
            img = amp * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / 8.0) + 1.0
            if self.s["beam_stop"] == "inserted":
                img = np.where(np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) < 12, img * 0.01, img)
            samp = Sampling(kind="diffraction", pixel=0.1028, wavelength_nm=0.00197, counts_per_e=13.0, status="known")
        return Frame(Frame.make_id(img, (0.0, 0.0)), img, samp, (0.0, 0.0), req.detector, req.purpose,
                     {"binning": 8.0 if req.detector == "ceta" else 1.0})


def ctx_for(inst, params=None, belief=None):
    return StageContext(instrument=inst, belief=belief or Belief(), eyes={}, solvers={}, tracer=Tracer(),
                        priors=None, budget=Budget(), out_dir="/nonexistent", params=params or {})


def test_s5_places_disc_and_stops_beam():
    col = FakeColumn()
    ctx = ctx_for(col, {"size_scan": False, "allow_spot6": False})
    res = diff_setup.DiffSetupStage().run(ctx)
    assert res.status in ("ok", "degraded"), res.note
    assert col.s["projector_mode"] == "diffraction" and col.s["beam_stop"] == "inserted"
    assert np.allclose(np.array(col.s["beam_shift"]) * 1e9, -col.offset0, atol=6.0)     # disc moved onto the target
    assert res.criteria["stop_drop"][0] >= 20
    assert ctx.belief.notes["diff_ready"] is True and ctx.belief.notes["diff_exposure_s"] > 0
    assert res.criteria["bragg_margin"][0] >= 2.0 and col.s["c2_aperture"] == 50          # less current via C2


def test_restore_imaging_is_exact():
    col = FakeColumn()
    before = dict(col.s)
    ctx = ctx_for(col, {"size_scan": False, "allow_spot6": False})
    diff_setup.DiffSetupStage().run(ctx)
    diff_setup.restore_imaging(ctx)
    for k in ("projector_mode", "magnification", "spot", "intensity", "beam_shift", "image_shift", "beam_stop", "c2_aperture"):
        assert col.s[k] == before[k], k


def test_s6_fails_cleanly_without_s5():
    col = FakeColumn()
    res = orientation.OrientationStage().run(ctx_for(col))
    assert res.status == "failed" and "S5" in res.note and col.n == 0
