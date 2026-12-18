"""CameraGuard: one offline test per refusal rule, plus the adapter path with a fake AutoScript client."""
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from emloop.core import AcquisitionRequest, CameraRefused, load_config
from emloop.instrument.guard import CameraGuard

CFG = load_config(Path(__file__).resolve().parents[2] / "emloop/configs/instruments/edmore_talos_300kv.yaml")

IMG = {"mode": "imaging", "spot": 3, "intensity": 0.75, "c2_um": 150, "beam_stop": "retracted",
       "image_shift": (0.0, 0.0), "mag": 8300.0, "lens_mode": "SA"}


def spread_beam(n=512):
    return np.full((n, n), 1000.0) + np.random.default_rng(0).normal(0, 1, (n, n))


def condensed_beam(n=512):
    d = np.zeros((n, n))
    d[n // 2, n // 2] = 1e6
    return d


def guard_with_probe(state=IMG, frame=None, current=4.4e-9):
    g = CameraGuard(CFG)
    g.record_probe(state, spread_beam() if frame is None else frame, current, 512, "flucam")
    return g


def req(**kw):
    a = dict(detector="ceta", size_px=512, exposure_s=0.05)
    a.update(kw)
    return AcquisitionRequest(**a)


# ------------------------------------------------------------------------------------------- refusals, one each
def test_refuse_unknown_detector():
    assert CameraGuard(CFG).authorize(req(detector="nope"), IMG).rule == "unknown_detector"


def test_refuse_exposure_range():
    assert CameraGuard(CFG).authorize(req(exposure_s=20.0), IMG).rule == "exposure_range"


def test_refuse_size():
    assert CameraGuard(CFG).authorize(req(size_px=300), IMG).rule == "size"


def test_refuse_dose_unverified_without_probe():
    v = CameraGuard(CFG).authorize(req(), IMG)
    assert not v.allowed and v.rule == "dose_unverified" and v.suggest == "probe:flucam"


def test_refuse_condensed_imaging_after_probe_of_spread_beam():
    g = guard_with_probe()
    assert g.authorize(req(), IMG).allowed
    condensed = dict(IMG, intensity=0.495)                 # same mag, beam condensed: a new dose state
    assert g.authorize(req(), condensed).rule == "dose_unverified"
    g.record_probe(condensed, condensed_beam(), 4.4e-9, 512, "flucam")
    assert g.authorize(req(), condensed).rule == "damage_rate"


def test_refuse_damage_rate():
    g = guard_with_probe(frame=condensed_beam())
    v = g.authorize(req(), IMG)
    assert not v.allowed and v.rule == "damage_rate" and v.predicted_peak_rate > 1e5 / 3


def test_refuse_over_exposure():
    g = CameraGuard(CFG)
    g.records.clear()
    from emloop.instrument.guard import DoseRecord, dose_key
    g.records[dose_key(IMG)] = DoseRecord(dict(IMG), 1.0e4, "probe:flucam")   # below damage/3, high per frame
    v = g.authorize(req(exposure_s=1.0), IMG)
    assert v.rule == "over_exposure" and "exposure <=" in v.suggest
    assert g.authorize(req(exposure_s=0.05), IMG).allowed


def test_refuse_atomic_not_final():
    g = guard_with_probe()
    assert g.authorize(req(), dict(IMG, mag=660000.0)).rule == "atomic_not_final"


def test_refuse_second_final_frame():
    g = guard_with_probe()
    hr = dict(IMG, mag=660000.0)
    assert g.authorize(req(final=True), hr).allowed                  # scaled from the 8.3 kx probe (rate ~ M^-2)
    assert g.authorize(req(final=True), hr).rule == "final_budget"


def test_refuse_screen_camera_at_atomic_mag():
    assert CameraGuard(CFG).authorize(req(detector="flucam"), dict(IMG, mag=660000.0)).rule == "slow_screen_atomic"


def test_refuse_large_frame_at_high_mag():
    g = guard_with_probe(dict(IMG, mag=150000.0))
    assert g.authorize(req(size_px=2048), dict(IMG, mag=150000.0)).rule == "slow_large_frame"


def test_refuse_auto_function():
    assert CameraGuard(CFG).authorize_auto_function("auto_focus", {}).rule == "auto_function"


def test_refuse_scaling_across_lens_mode():
    g = guard_with_probe()
    assert g.authorize(req(), dict(IMG, mag=150000.0, lens_mode="Mh")).rule == "dose_unverified"


def test_refuse_diffraction_with_stop_without_exact_probe():
    d = {"mode": "diffraction", "spot": 9, "intensity": 0.5, "c2_um": 150, "beam_stop": "inserted",
         "image_shift": (0.0, 0.0), "cl_m": 0.33, "mag": None}
    g = CameraGuard(CFG)
    g.record_probe(d, spread_beam(), 1e-10, 512, "flucam")
    assert g.authorize(req(), d).allowed
    moved = dict(d, image_shift=(1e-7, 0.0))                          # direct beam may now miss the stop
    assert g.authorize(req(), moved).rule == "dose_unverified"


def test_screen_camera_allowed_without_probe():
    assert CameraGuard(CFG).authorize(req(detector="flucam"), IMG).allowed


# ------------------------------------------------------------------------------------------- adapter with fake client
class _Stage:
    def __init__(self):
        self.position = NS(x=0.0, y=0.0, z=0.0, a=0.0, b=0.0)

    def absolute_move(self, p):
        for k in "xyzab":
            v = getattr(p, k, None)
            if v is not None:
                setattr(self.position, k, v)


class _Acq:
    def __init__(self, m):
        self.m, self.calls = m, []

    def acquire_camera_image(self, cam, size, exposure):
        self.calls.append((str(cam), size, exposure))
        data = spread_beam(size).astype(np.uint16)
        md = NS(binary_result=NS(pixel_size=NS(x=1e-8)),
                imaging_detectors=[NS(gain=30.0, binning=NS(x=4096 / size))],
                optics=NS(spherical_aberration=1.3e-3, defocus=0.0, screen_current=4.4e-9, nominal_magnification=8300.0))
        return NS(data=data, metadata=md)


class _SAMech:
    """Selected-area mechanism as the twin server shows it: diameters in um, position only while inserted."""
    def __init__(self):
        self.insertion_state = "Retracted"
        self.apertures = [NS(name="%d um" % d, diameter=float(d)) for d in (200, 100, 40, 10)]
        self.aperture = self.apertures[0]
        self._pos = NS(x=0.0, y=0.0)

    def insert(self):
        self.insertion_state = "Inserted"

    def retract(self):
        self.insertion_state = "Retracted"

    @property
    def position(self):
        if self.insertion_state != "Inserted":
            raise RuntimeError("position is available only while the aperture is inserted")
        return self._pos

    @position.setter
    def position(self, p):
        if self.insertion_state != "Inserted":
            raise RuntimeError("position is available only while the aperture is inserted")
        self._pos = NS(x=p.x, y=p.y)


def fake_client():
    mags = [NS(nominal=v, magnification_sub_mode="SA") for v in (8300.0, 150000.0, 660000.0)]
    m = NS()
    m.specimen = NS(stage=_Stage())
    m.optics = NS(magnification=NS(value=mags[0], available_values=mags), focusing=NS(tem=NS(defocus=0.0)),
                  deflectors=NS(beam_tilt=NS(x=0.0, y=0.0), beam_shift=NS(x=0.0, y=0.0), image_shift=NS(x=0.0, y=0.0)),
                  intensity=0.75, spot_size_index=3, projector_mode="ProjectorMode.IMAGING",
                  camera_length=NS(value=NS(nominal=0.33), available_values=[NS(nominal=0.33)]),
                  beam_stopper=NS(insertion_state="Retracted"),
                  aperture_mechanisms=NS(C2=NS(aperture=NS(diameter=150e-6)), objective=NS(insertion_state="Retracted"),
                                         get_mechanism=lambda n: sa if n == "SA" else NS(insertion_state="Retracted")))
    sa = _SAMech()
    m.detectors = NS(screen=NS(position="Retracted", insert=lambda: None, retract=lambda: None,
                               measure_current=lambda: 4.4e-9))
    m.acquisition = _Acq(m)
    return m


def test_adapter_refuses_before_calling_vendor_then_probe_unblocks():
    pytest.importorskip("autoscript_tem_microscope_client")
    from emloop.instrument.autoscript_tem import AutoScriptInstrument
    m = fake_client()
    inst = AutoScriptInstrument(m, CFG)
    with pytest.raises(CameraRefused) as ex:
        inst.acquire(req())
    assert ex.value.verdict.rule == "dose_unverified" and m.acquisition.calls == []
    inst.acquire(req(detector="flucam"))                                  # probe on the non-logged camera
    f = inst.acquire(req())
    assert len(m.acquisition.calls) == 2 and f.sampling.kind == "image" and abs(f.sampling.pixel - 10.0) < 1e-9
    assert f.sampling.optics["cs_nm"] == pytest.approx(1.3e6)
    # a beam condensed THROUGH the adapter is a new dose state in any mode
    from emloop.core.types import Action
    inst.apply(Action("intensity", 0.495))
    with pytest.raises(CameraRefused):
        inst.acquire(req())
    # diffraction: state the adapter did not write is re-read before every logged frame, so a change behind the
    # adapter's back is still caught (imaging relies on the adapter being the only writer)
    inst.apply(Action("projector_mode", "diffraction"))
    inst.acquire(req(detector="flucam"))
    assert inst.preview(req(exposure_s=0.001)).rule != "dose_unverified"     # a record exists for this state
    m.optics.spot_size_index = 9                                        # behind the adapter's back
    with pytest.raises(CameraRefused) as ex:
        inst.acquire(req(exposure_s=0.001))
    assert ex.value.verdict.rule == "dose_unverified"
    with pytest.raises(CameraRefused):
        inst.auto_function("auto_focus")


# ------------------------------------------------------------------------------------------- diffraction (workstream C)
DIFF = {"mode": "diffraction", "spot": 9, "intensity": 0.5, "c2_um": 150, "beam_stop": "inserted",
        "image_shift": (1e-7, 0.0), "beam_tilt": (0.0, 0.0), "beam_shift": (0.0, 0.0), "cl_m": 0.33, "mag": None}


@pytest.mark.parametrize("change", [{"beam_tilt": (1.5e-3, 0.0)}, {"beam_shift": (2e-8, 0.0)},
                                    {"image_shift": (1.2e-7, 0.0)}, {"spot": 8}, {"c2_um": 70}, {"cl_m": 0.42},
                                    {"beam_stop": "retracted"}, {"sa_aperture": "inserted"},
                                    {"sa_aperture": "inserted", "sa_um": 10, "sa_position_m": (0.0, 0.0)}])
def test_refuse_diffraction_after_any_beam_change(change):
    g = CameraGuard(CFG)
    g.record_probe(DIFF, spread_beam(), 1e-10, 512, "flucam")
    assert g.authorize(req(), DIFF).allowed
    assert g.authorize(req(), dict(DIFF, **change)).rule == "dose_unverified"


def test_diffraction_uses_worst_case_ratio_until_calibrated():
    g = CameraGuard(CFG)
    rec = g.record_probe(DIFF, spread_beam(), 1e-10, 512, "flucam")
    assert rec.peak_rate == pytest.approx(rec.raw_rate * CFG.safety["flucam_ceta_ratio_worst"])
    assert "worst_case" in rec.source


def test_refuse_unsafe_calibration_probe():
    g = CameraGuard(CFG)
    g.record_probe(DIFF, condensed_beam(), 1e-10, 512, "flucam")      # predicted rate too close to the limit
    v = g.authorize(req(exposure_s=0.005, calibration=True), DIFF)
    assert v.rule in ("calibration_unsafe", "damage_rate") and not v.allowed


def test_refuse_long_calibration_probe():
    g = CameraGuard(CFG)
    g.record_probe(DIFF, spread_beam(), 1e-12, 512, "flucam")
    assert g.authorize(req(exposure_s=0.1, calibration=True), DIFF).rule == "calibration_exposure"


def test_calibration_probe_sets_ratio_for_context():
    g = CameraGuard(CFG)
    rec = g.record_probe(DIFF, spread_beam(), 1e-12, 512, "flucam")
    assert g.authorize(req(exposure_s=0.005, calibration=True), DIFF).allowed
    # logged frame measured 7x the raw screen estimate: calibrate
    rate = 7.0 * rec.raw_rate
    px = np.full((512, 512), rate * 30.0 * 0.005 * 64)                  # counts = rate * gain * t * binning^2
    g.record_measured(DIFF, px, 0.005, 8.0, 30.0, "ceta")
    assert g.ratios[("diffraction", "inserted")] == pytest.approx(7.0, rel=1e-6)
    other = dict(DIFF, beam_tilt=(1e-3, 0.0))
    rec2 = g.record_probe(other, spread_beam(), 1e-12, 512, "flucam")
    assert "calibrated" in rec2.source and rec2.peak_rate == pytest.approx(7.0 * rec2.raw_rate)


def test_twin_artifact_reachable_from_context():
    from emloop.core import Belief, Budget, StageContext
    ctx = StageContext(NS(config=CFG), Belief(), {}, {}, None, None, Budget())
    assert ctx.twin_artifact("lattice_offset_reads_beam_tilt", default=True) is False
    assert ctx.twin_artifact("not_there") is False


def test_aperture_read_in_um_whatever_unit_the_server_reports():
    pytest.importorskip("autoscript_tem_microscope_client")
    from emloop.instrument.autoscript_tem import AutoScriptInstrument, aperture_um
    assert aperture_um(150e-6) == pytest.approx(150.0) and aperture_um(150.0) == 150.0
    m = fake_client()
    inst = AutoScriptInstrument(m, CFG)
    for raw in (150e-6, 150.0):                              # vendor doc (metres) / twin Talos server (um)
        m.optics.aperture_mechanisms.C2.aperture = NS(diameter=raw)
        assert inst.read("c2_aperture") == 150
    m.optics.aperture_mechanisms.C2.apertures = [NS(diameter=d) for d in (50.0, 70.0, 150.0)]
    inst.apply(__import__("emloop.core.types", fromlist=["Action"]).Action("c2_aperture", 70))
    assert m.optics.aperture_mechanisms.C2.aperture.diameter == 70.0


def test_adapter_cache_cuts_vendor_reads_in_imaging():
    pytest.importorskip("autoscript_tem_microscope_client")
    from emloop.core.types import Action
    from emloop.instrument.autoscript_tem import AutoScriptInstrument
    m = fake_client()
    inst = AutoScriptInstrument(m, CFG)
    inst.apply(Action("projector_mode", "imaging"))
    inst.acquire(req(detector="flucam"))
    inst.acquire(req())
    n = inst.stats["vendor_calls"]
    inst.acquire(req())
    assert inst.stats["vendor_calls"] - n == 0                     # all dose state cached, screen already out
    inst.apply(Action("defocus", -1e-6))                           # exact readback: no read
    assert inst.read("defocus") == -1e-6 and inst.stats["readbacks_skipped"] >= 2


@pytest.mark.parametrize("change", [{"sa_aperture": "retracted"}, {"sa_um": 40}, {"sa_position_m": (2e-6, 0.0)}])
def test_refuse_diffraction_after_sa_aperture_change(change):
    g = CameraGuard(CFG)
    st = dict(DIFF, sa_aperture="inserted", sa_um=10, sa_position_m=(1e-6, -1e-6))
    g.record_probe(st, spread_beam(), 1e-10, 512, "flucam")
    assert g.authorize(req(), st).allowed
    assert g.authorize(req(), dict(st, **change)).rule == "dose_unverified"


def test_adapter_sa_aperture_controls():
    pytest.importorskip("autoscript_tem_microscope_client")
    from emloop.core.types import Action
    from emloop.instrument.autoscript_tem import AutoScriptInstrument
    m = fake_client()
    inst = AutoScriptInstrument(m, CFG)
    assert inst.read("sa_aperture") == "retracted" and inst.read("sa_position_m") is None   # no vendor error
    with pytest.raises(RuntimeError):
        inst.apply(Action("sa_position_m", (1e-6, 0.0)))                  # cannot move a retracted aperture
    inst.apply(Action("sa_aperture", "inserted"))
    assert inst.read("sa_position_m") == (0.0, 0.0)                     # re-read after the insert, not stale None
    assert inst.apply(Action("sa_aperture_um", 12))["sa_aperture_um"] == 10   # nearest discrete size, in um
    assert inst.apply(Action("sa_position_m", (2e-6, -1e-6)))["sa_position_m"] == (2e-6, -1e-6)
    assert inst.apply(Action("sa_position_m", (1e-6, 1e-6), mode="relative"))["sa_position_m"] == (3e-6, 0.0)


def test_adapter_diffraction_rereads_sa_moved_behind_its_back():
    pytest.importorskip("autoscript_tem_microscope_client")
    from emloop.core.types import Action
    from emloop.instrument.autoscript_tem import AutoScriptInstrument
    m = fake_client()
    inst = AutoScriptInstrument(m, CFG)
    inst.apply(Action("projector_mode", "diffraction"))
    inst.apply(Action("sa_aperture", "inserted"))
    s0 = inst.dose_state()
    assert s0["sa_aperture"] == "inserted" and s0["sa_um"] == 200
    sa = m.optics.aperture_mechanisms.get_mechanism("SA")
    sa.aperture = sa.apertures[3]                                         # resized without the adapter
    assert inst.dose_state()["sa_um"] == 10                               # never written by it -> re-read
    sa._pos = NS(x=5e-6, y=0.0)                                           # moved without the adapter: never written
    assert inst.dose_state()["sa_position_m"] == (5e-6, 0.0)              # -> re-read in diffraction
