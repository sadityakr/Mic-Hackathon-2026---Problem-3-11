"""CameraGuard: authorises every acquisition from freshly read dose-relevant state (ADR 0009 rule 3).

Vendor-free (tested offline with plain state dicts). The adapter re-reads the state right before calling
``authorize`` and feeds measurements back with ``record_probe`` (non-logged screen camera) and ``record_measured``
(logged camera frame).

Dose records are keyed on the dose state (mode, spot, intensity, C2, mag or camera length, beam stop, and in
diffraction with the stop in also the diffraction shift). A logged-camera frame needs a record for the current
state, or one it can be scaled from by a configuration response of status known/calibrated/measured_on_spot
(imaging: same illumination and lens mode, rate ~ mag^-2; diffraction without stop: rate ~ CL^-2). Records start
empty in every run, so the state left by a previous run is unknown until probed."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from emloop.core.config import VERIFIED, InstrumentConfig
from emloop.core.interfaces import GuardVerdict
from emloop.core.types import AcquisitionRequest

E_CHARGE = 1.602176634e-19
AUTO_FUNCTIONS_REFUSED = True


def _r(x, q):
    return None if x is None else round(float(x) / q) * q


def illumination_key(s: Mapping[str, Any]) -> tuple:
    k = (s.get("mode"), s.get("spot"), _r(s.get("intensity"), 1e-4), s.get("c2_um"))
    st = s.get("condenser_stigmator")                  # present only once a stage has changed it (beam shape)
    if st is not None:
        k += ("cstig", _r(st[0], 1e-5), _r(st[1], 1e-5))
    return k


def dose_key(s: Mapping[str, Any]) -> tuple:
    if s.get("mode") == "imaging":
        return illumination_key(s) + ("mag", s.get("mag"))
    # diffraction: the direct beam sits off-centre and is covered by the stop only after being steered under it,
    # so ANY deflector, spot, C2 or camera-length change is a new dose state (workstream C, measured: a 1.5 mrad
    # beam-tilt change moved it off the stop and raised the peak 40-80x)
    k = illumination_key(s) + ("cl", _r(s.get("cl_m"), 1e-4), "stop", s.get("beam_stop"))
    for name, q in (("image_shift", 1e-10), ("beam_tilt", 1e-6), ("beam_shift", 1e-10)):
        v = s.get(name) or (0.0, 0.0)
        k += (name, _r(v[0], q), _r(v[1], q))
    # selected-area aperture: inserting, resizing or moving it changes what reaches the camera (workstream C, E6)
    sa = s.get("sa_aperture", "retracted")
    k += ("sa", sa)
    if sa == "inserted":
        p = s.get("sa_position_m") or (None, None)
        k += (s.get("sa_um"), _r(p[0], 1e-8), _r(p[1], 1e-8))
    return k


def context_key(s: Mapping[str, Any]) -> tuple:
    """Where a calibrated screen->camera rate ratio applies: same mode and beam-stop state."""
    return (s.get("mode"), s.get("beam_stop"))


@dataclass
class DoseRecord:
    state: dict
    peak_rate: float                     # e / native px / s, already including the source's blur margin / ratio
    source: str                          # "probe:<detector>" or "measured:<detector>"
    t: float = field(default_factory=time.time)
    raw_rate: float | None = None        # screen-camera estimate before any margin or ratio (probe records only)


class CameraGuard:
    def __init__(self, config: InstrumentConfig):
        self.cfg = config
        self.safety = dict(config.safety)
        self.records: dict[tuple, DoseRecord] = {}
        self.final_frames = 0
        self.log: list[GuardVerdict] = []
        self.ratios: dict[tuple, float] = {}     # calibrated screen->logged-camera rate ratio per context_key

    # ------------------------------------------------------------------------------------------------ predictions
    def _scale_ok(self, control: str) -> bool:
        r = self.cfg.response(control, "peak_dose_rate")
        return r.status in VERIFIED and r.model == "power"

    def same_place(self, a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
        """Diffraction: the record was made with the specimen at the same tilt and position (within the configured
        tolerances). A state without stage readings (older traces, fakes) is treated as the same place."""
        ta, tb = a.get("tilt_rad"), b.get("tilt_rad")
        xa, xb = a.get("stage_xy_m"), b.get("stage_xy_m")
        tt = float(self.safety.get("diffraction_tilt_tol_rad", 1.75e-3))
        tx = float(self.safety.get("diffraction_xy_tol_m", 1.0e-8))
        if ta is not None and tb is not None and max(abs(ta[0] - tb[0]), abs(ta[1] - tb[1])) > tt:
            return False
        if xa is not None and xb is not None and max(abs(xa[0] - xb[0]), abs(xa[1] - xb[1])) > tx:
            return False
        return True

    def predict_rate(self, s: Mapping[str, Any], bound: float | None = None) -> tuple[float | None, str]:
        rec = self.records.get(dose_key(s))
        if rec is not None:
            if s.get("mode") == "diffraction" and not self.same_place(rec.state, s):
                # the pattern changed with the specimen (a reflection may light up at the next tilt): the record
                # says nothing about it; only a physical bound for this optical state does (breaker finding 1)
                if bound is None:
                    return None, "record made at another specimen tilt/position, no Bragg bound given"
                return max(rec.peak_rate, float(bound)), "bragg_bound(specimen moved; record %s)" % rec.source
            return rec.peak_rate, "record:" + rec.source
        best = None
        if s.get("mode") == "imaging" and self._scale_ok("magnification") and s.get("mag"):
            ex = float(self.cfg.response("magnification", "peak_dose_rate").params.get("exponent", -2))
            for rec in self.records.values():
                r = rec.state
                if r.get("mode") == "imaging" and illumination_key(r) == illumination_key(s) \
                        and r.get("lens_mode") == s.get("lens_mode") and r.get("mag"):
                    pred = rec.peak_rate * (float(s["mag"]) / float(r["mag"])) ** ex
                    if best is None or pred > best[0]:                     # most conservative
                        best = (pred, "scaled_mag_from:%s@%g" % (rec.source, r["mag"]))
        # diffraction: no scaling between states (exact state only, see dose_key)
        return (best[0], best[1]) if best else (None, "no_record")

    # ------------------------------------------------------------------------------------------------ authorise
    def _v(self, ok, rule, reason, s, rate=None, pe=None, suggest=None) -> GuardVerdict:
        v = GuardVerdict(ok, rule, reason, rate, pe, suggest, dict(s))
        if not self._dry:
            self.log.append(v)
        return v

    _dry = False

    def authorize(self, req: AcquisitionRequest, s: Mapping[str, Any], dry: bool = False) -> GuardVerdict:
        self._dry = dry
        try:
            return self._authorize(req, s)
        finally:
            self._dry = False

    def _authorize(self, req: AcquisitionRequest, s: Mapping[str, Any]) -> GuardVerdict:
        det = self.cfg.detectors.get(req.detector)
        if det is None or det.kind == "screen_current":
            return self._v(False, "unknown_detector", "no camera detector %r in the configuration" % req.detector, s)
        lo, hi = det.exposure_range_s or (0.0, math.inf)
        if not lo <= req.exposure_s <= hi:
            return self._v(False, "exposure_range", "exposure %g s outside %g-%g s" % (req.exposure_s, lo, hi), s)
        if det.sizes and req.size_px not in det.sizes:
            return self._v(False, "size", "size %d not in %s" % (req.size_px, list(det.sizes)), s)
        mag = float(s.get("mag") or 0.0)
        imaging = s.get("mode") == "imaging"
        atomic_mag = float(self.safety.get("atomic_from_mag", math.inf))
        # ---- known slow calls (any detector)
        if imaging and mag >= atomic_mag:
            if not det.logged:
                return self._v(False, "slow_screen_atomic", "screen-camera frame at %.0f x is atomic-regime (~26 s) "
                               "and gives no dose information the final frame needs" % mag, s)
            if not req.final:
                return self._v(False, "atomic_not_final", "atomic-regime frame at %.0f x is reserved for the "
                               "designated final frame (26-125 s each)" % mag, s)
            if self.final_frames >= int(self.safety.get("max_final_frames", 1)):
                return self._v(False, "final_budget", "the final atomic frame was already taken", s)
        if imaging and req.size_px >= int(self.safety.get("slow_size_px", 1 << 30)) \
                and mag >= float(self.safety.get("slow_size_from_mag", math.inf)):
            return self._v(False, "slow_large_frame", "%d px at %.0f x takes 13-125 s" % (req.size_px, mag), s)
        if not det.logged:
            return self._v(True, "screen_camera", "non-logged screen camera: safe for any beam", s)
        # ---- logged camera: dose model must be verified for this state
        if det.damage_rate_e_px_s is None or det.full_well_e is None or det.status not in VERIFIED:
            return self._v(False, "limits_unknown", "detector limits not verified in the configuration", s)
        rate, how = self.predict_rate(s, req.peak_rate_bound)
        probe = "probe:%s" % self.safety.get("probe_detector", "flucam")
        if rate is None:
            return self._v(False, "dose_unverified", "no verified dose model for this state (%s)" % how, s,
                           suggest=probe)
        rm, wm = float(self.safety.get("rate_margin", 3.0)), float(self.safety.get("well_margin", 2.0))
        frames = self.frames_per_acquisition(det, req)
        pe = rate * req.exposure_s / frames
        if req.calibration:
            cm = float(self.safety.get("calibration_probe_margin", 100.0))
            tmax = float(self.safety.get("calibration_max_exposure_s", 0.01))
            if rate * cm >= det.damage_rate_e_px_s:
                return self._v(False, "calibration_unsafe", "calibration probe needs predicted %.3g e/px/s x %.0f "
                               "< %.3g (%s)" % (rate, cm, det.damage_rate_e_px_s, how), s, rate, pe)
            if req.exposure_s > tmax or pe * cm >= det.full_well_e:
                return self._v(False, "calibration_exposure", "calibration probe must be <= %g s and far below the "
                               "full well" % tmax, s, rate, pe, suggest="exposure <= %g s" % tmax)
            return self._v(True, "calibration_ok", "calibration probe: predicted %.3g e/px/s (%s)" % (rate, how),
                           s, rate, pe)
        if rate * rm >= det.damage_rate_e_px_s:
            return self._v(False, "damage_rate", "predicted peak %.3g e/px/s x %.1f >= %.3g (%s)" % (
                rate, rm, det.damage_rate_e_px_s, how), s, rate, pe, suggest="reduce spot/C2 or lengthen CL")
        if pe * wm >= det.full_well_e:
            tmax = det.full_well_e / wm / rate * frames
            return self._v(False, "over_exposure", "predicted %.3g e/px/frame x %.1f >= full well %.0f (%s)" % (
                pe, wm, det.full_well_e, how), s, rate, pe, suggest="exposure <= %.3g s" % tmax)
        if req.final and imaging and mag >= atomic_mag and not self._dry:
            self.final_frames += 1
        return self._v(True, "dose_ok", "predicted %.3g e/px/s, %.3g e/px/frame (%s)" % (rate, pe, how), s, rate, pe)

    @staticmethod
    def frames_per_acquisition(det, req: AcquisitionRequest) -> int:
        """Frames the exposure is split over: the request's explicit frame_combining, else the detector's default
        only when its status is verified, else 1 (worst case: the whole exposure lands in one frame)."""
        if req.frames_combined > 1:
            return int(req.frames_combined)
        if getattr(det, "frames_status", "unknown") in VERIFIED:
            return max(int(getattr(det, "frames_per_acquisition", 1)), 1)
        return 1

    def authorize_auto_function(self, name: str, s: Mapping[str, Any]) -> GuardVerdict:
        return self._v(False, "auto_function", "vendor auto function %r refused: fails on these specimens and costs "
                       "0.2-16 s (recon section 9)" % name, s)

    # ------------------------------------------------------------------------------------------------ measurements
    def estimate_from_screen_frame(self, pixels: np.ndarray, current_a: float, size_px: int) -> float:
        """Peak rate per native logged-camera pixel from a screen-camera frame and the screen current: the fraction
        of counts in the brightest pixels times the beam current, over the native pixels one screen pixel covers.
        Counts outside the field are not seen, which over-estimates the fraction (conservative). The dark level is
        the 0.1 percentile (the screen camera's corners lie outside the round screen); a beam filling the whole frame
        is then over-estimated, again conservative."""
        ceta = next((d for d in self.cfg.detectors.values() if d.logged and d.native_px), None)
        native = float(ceta.native_px if ceta else 4096)
        d = np.asarray(pixels, float)
        d = np.clip(d - np.percentile(d, 0.1), 0, None)     # dark level: outside the round screen; a beam
        tot = float(d.sum())
        if tot <= 0:
            return math.inf
        f_peak = float(np.sort(d.ravel())[-3:].mean() / tot)
        rate = current_a / E_CHARGE * f_peak / (native / size_px) ** 2
        return rate * float(self.safety.get("flucam_blur_margin", 3.5))

    def screen_ratio(self, s: Mapping[str, Any]) -> tuple[float, str]:
        """Factor from the raw screen-camera estimate to the logged-camera peak rate. Imaging: the blur margin.
        Diffraction: a ratio calibrated on the spot in this context (mode, beam stop), x rate_margin is applied
        later; otherwise the configured worst case (workstream C measured 6.97 on 3 specimens and 16.6 with the
        beam half under the stop: the ratio is not universal)."""
        if s.get("mode") != "diffraction":
            return float(self.safety.get("flucam_blur_margin", 3.5)), "blur_margin"
        r = self.ratios.get(context_key(s))
        if r is not None:
            return r, "calibrated"
        return float(self.safety.get("flucam_ceta_ratio_worst", 20.0)), "worst_case"

    def record_probe(self, s: Mapping[str, Any], pixels: np.ndarray, current_a: float, size_px: int,
                     detector: str) -> DoseRecord:
        bm = float(self.safety.get("flucam_blur_margin", 3.5))
        raw = self.estimate_from_screen_frame(pixels, current_a, size_px) / bm
        ratio, how = self.screen_ratio(s)
        rec = DoseRecord(dict(s), raw * ratio, "probe:%s(%s)" % (detector, how), raw_rate=raw)
        k = dose_key(s)
        old = self.records.get(k)
        if old is None or not self.same_place(old.state, s) or rec.peak_rate >= old.peak_rate:
            self.records[k] = rec
        return rec

    def record_measured(self, s: Mapping[str, Any], pixels: np.ndarray, exposure_s: float, binning: float,
                        counts_per_e: float | None, detector: str) -> DoseRecord | None:
        """Peak rate measured on the logged camera itself (single brightest pixel, counts -> e via metadata gain).
        A measurement never lowers the record of the same dose state at the same specimen place, whatever its
        source (a cautious probe record stays); a record made at another specimen tilt/position is replaced."""
        if not counts_per_e or exposure_s <= 0:
            return None
        pk = float(np.max(np.asarray(pixels, float)))
        rate = max(pk / counts_per_e / exposure_s / max(binning, 1.0) ** 2, 0.0)
        k = dose_key(s)
        old = self.records.get(k)
        same = old is not None and self.same_place(old.state, s)
        if same and old.raw_rate and s.get("mode") == "diffraction" and rate > 0:
            self.ratios[context_key(s)] = max(rate / old.raw_rate, self.ratios.get(context_key(s), 0.0))
        rec = DoseRecord(dict(s), rate, "measured:" + detector)
        if old is None or not same or rate > old.peak_rate:
            self.records[k] = rec
        return rec
