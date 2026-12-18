"""S7b objective stigmation on a fake column: an amorphous film whose twofold astigmatism follows the objective
stigmator through a rotated, scaled response (as the twin's calibration), imaged at the commanded defocus."""
import numpy as np

from emloop.core.belief import Belief
from emloop.core.config import load_config
from emloop.core.interfaces import Budget, StageContext
from emloop.core.types import Frame, Sampling
from emloop.solvers import stigmation
from emloop.stages import obj_stig
from emloop.supervisor import CONFIGS

from test_thon import film  # same directory (pytest puts it on sys.path)

CFG = load_config(CONFIGS / "instruments" / "edmore_talos_300kv.yaml")


class Tracer:
    def __getattr__(self, name):
        return lambda *a, **k: None


class FakeColumn:
    def __init__(self, a0=(238.0, 90.0), rot_deg=25.0, gain=2000.0):   # nm per unit, Talos-like
        self.config = CFG
        r = np.radians(rot_deg)
        self.R = gain * np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        self.a0 = np.array(a0)
        self.s = {"projector_mode": "imaging", "magnification": 660000.0, "defocus": -60e-9,
                  "objective_stigmator": (0.0, 0.0)}
        self.n = 0

    def read(self, c):
        return self.s[c]

    def apply(self, a):
        self.s[a.control] = a.target

    def astig(self):
        return self.a0 + self.R @ np.asarray(self.s["objective_stigmator"], float)

    def acquire(self, req):
        self.n += 1
        a = self.astig()
        img = film(self.s["defocus"] * 1e9, a[0], a[1], seed=self.n)
        return Frame(Frame.make_id(img, (0.0, 0.0)), img, Sampling("image", 0.175, wavelength_nm=0.001969),
                     (0.0, 0.0), req.detector, req.purpose, {})

    def preview(self, req, mag=None):
        return None


def ctx_for(col, **params):
    return StageContext(instrument=col, belief=Belief(), eyes={}, solvers={}, tracer=Tracer(), priors=None,
                        budget=Budget(), params=params)


def test_solver_nulls_with_a_rotated_response():
    M = 95.0 * np.array([[np.cos(0.4), -np.sin(0.4)], [np.sin(0.4), np.cos(0.4)]])
    a = np.array([238.0, 90.0])
    assert stigmation.usable(M)
    dv = stigmation.null_step(M, a, max_step=10.0)
    assert np.allclose(a + M @ dv, 0.0, atol=1e-9)
    assert np.hypot(*stigmation.null_step(M, a, max_step=1.0)) <= 1.0 + 1e-12


def test_stage_nulls_astigmatism_and_restores_defocus():
    col = FakeColumn()
    res = obj_stig.ObjStigStage().run(ctx_for(col))
    assert res.status == "ok", res.note
    assert np.hypot(*col.astig()) < 20.0
    assert col.s["defocus"] == -60e-9


def test_stage_adapts_the_probe_step_to_a_coarse_stigmator():
    col = FakeColumn(gain=20000.0)                     # 0.05 units = 1 um: rings lost at the first probes
    res = obj_stig.ObjStigStage().run(ctx_for(col))
    assert res.status == "ok", res.note
    assert np.hypot(*col.astig()) < 20.0


def test_stage_leaves_stigmator_when_no_rings():
    col = FakeColumn()
    col.acquire = lambda req: Frame("x", np.random.default_rng(0).poisson(5.0, (512, 512)).astype(float),
                                    Sampling("image", 0.175), (0.0, 0.0), req.detector, req.purpose, {})
    res = obj_stig.ObjStigStage().run(ctx_for(col))
    assert res.status == "degraded"
    assert col.s["objective_stigmator"] == (0.0, 0.0) and col.s["defocus"] == -60e-9
