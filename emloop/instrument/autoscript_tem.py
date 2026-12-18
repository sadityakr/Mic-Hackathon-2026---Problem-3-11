"""AutoScript TEM adapter: the ONLY module that holds the vendor client (ADR 0009 rule 3).

Controls and detectors are addressed by their configuration names; ``adapter_key`` in the YAML maps them to
vendor calls here. Every acquisition passes ``CameraGuard.authorize`` with state read fresh from the microscope.
Never reads twin truth (``twin.*`` configuration values)."""
from __future__ import annotations

import math
import time
from typing import Any, Mapping

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings, Point, StagePosition

from emloop.core.config import InstrumentConfig
from emloop.core.interfaces import CameraRefused, GuardVerdict
from emloop.core.types import AcquisitionRequest, Action, Frame, Sampling

from .guard import CameraGuard

_CAMS = {"BM_CETA": CameraType.BM_CETA, "FLUCAM": CameraType.FLUCAM}
_STAGE_AX = {"stage.x": "x", "stage.y": "y", "stage.z": "z", "stage.a": "a", "stage.b": "b"}


def aperture_um(diameter) -> float:
    """Aperture diameter in um. The AutoScript structure documents metres, but the twin's Talos-profile server
    reports um (diameter=150); an aperture larger than 1 mm does not exist, so values >= 1e-3 are taken as um."""
    d = float(diameter)
    return d if d >= 1e-3 else d * 1e6


def _pt(v) -> tuple[float, float]:
    return (float(v.x), float(v.y))


# writes that may change other controls on the column (mode/lens memory, normalisation): the whole cache is dropped
# mechanical axes may settle / drift after a move (read-back != target in 20-70 % of moves): never served from cache
_VOLATILE = frozenset({"stage_x", "stage_y", "stage_z", "stage_alpha", "stage_beta"})
# position reads None while the SA aperture is retracted: re-read it after an insert / retract
_DEPENDENT = {"sa_aperture": ("sa_position_m", "sa_aperture_um")}
_COUPLED = frozenset({"magnification", "projector_mode", "camera_length", "spot"})


def connect(host: str = "127.0.0.1", port: int = 7524):
    """A vendor client connected to the microscope server at host:port (for tools that are not handed a client)."""
    import contextlib
    import io
    from autoscript_tem_microscope_client import TemMicroscopeClient
    client = TemMicroscopeClient()
    with contextlib.redirect_stdout(io.StringIO()):
        client.connect(host, int(port))
    return client


class VendorDeadline(RuntimeError):
    """A vendor call was attempted after the hard call deadline the supervisor set for this stage."""


class VendorTimeout(RuntimeError):
    """A vendor call did not return within the configured per-call timeout."""

class AutoScriptInstrument:
    def __init__(self, client, config: InstrumentConfig, tracer=None, guard: CameraGuard | None = None):
        self._m = client
        self.config = config
        self.tracer = tracer
        self.guard = guard or CameraGuard(config)
        self._mags = None
        self._cls = None
        self.n_frames: dict[str, int] = {}
        self.acq_s = 0.0
        self.last_image: Frame | None = None              # last imaging frame (insurance for the supervisor)
        self.max_frames: int | None = None                # run frame budget (set by the supervisor)
        self._cache: dict[str, Any] = {}
        self._lens: str | None = None
        self._exact = {n for n, ctl in config.controls.items()
                       if (config.raw.get("controls", {}).get(n) or {}).get("readback_exact")}
        self._written: set[str] = set()
        self.stats = {"vendor_calls": 0, "vendor_s": 0.0, "cache_hits": 0, "readbacks_skipped": 0}
        self.deadline: float | None = None                # wall-clock time after which only the final frame is allowed
        # hard stop for vendor calls (set by the supervisor per stage): a call after it raises VendorDeadline, so a
        # stage looping on the microscope cannot run past the run budget (breaker finding 3)
        self.call_deadline: float | None = None
        # optional per-call timeout (s), off by default: it runs each call on a helper thread, and whether the vendor
        # client tolerates calls from changing threads on the real instrument is not verified (twin: HTTP client)
        t = config.safety.get("vendor_call_timeout_s")
        self.call_timeout: float | None = float(t) if t else None

    # ------------------------------------------------------------------------------------------------ tables
    def magnifications(self) -> list[float]:
        if self._mags is None:
            self._mags = list(self._m.optics.magnification.available_values)
        return [float(v.nominal) for v in self._mags]

    def camera_lengths(self) -> list[float]:
        if self._cls is None:
            self._cls = list(self._m.optics.camera_length.available_values)
        return [float(v.nominal) for v in self._cls]

    # ------------------------------------------------------------------------------------------------ read
    # ------------------------------------------------------------------------------------------------ state cache
    # Every vendor call costs ~75-130 ms on the twin (profile, workstream A), so values are cached:
    #  - a value the adapter itself wrote (and, where the server may round, read back once) is served from the cache;
    #  - a value only observed (read, never written by the adapter) is served from the cache in IMAGING mode only;
    #    in DIFFRACTION mode it is re-read from the microscope every time (guard rule: state the adapter did not set
    #    is re-read before a logged-camera frame in diffraction);
    #  - a failed write drops the control from the cache (unknown state); ``invalidate()`` drops everything.
    def invalidate(self, control: str | None = None) -> None:
        if control in (None, "magnification"):
            self._lens = None
        if control is None:
            self._cache.clear()
            self._written.clear()
        else:
            self._cache.pop(control, None)
            self._written.discard(control)

    def _mode_cached(self) -> str | None:
        """Projector mode as last written or read by the adapter (only the adapter changes it during a run)."""
        return self._cache.get("projector_mode")

    def read(self, control: str, fresh: bool = False) -> Any:
        if not fresh and control in self._cache and control not in _VOLATILE:
            if control in self._written or self._mode_cached() == "imaging":
                self.stats["cache_hits"] += 1
                return self._cache[control]
        t0 = time.time()
        try:
            v = self._vcall(self._read_vendor, control)
        finally:
            self.stats["vendor_calls"] += 1
            self.stats["vendor_s"] += time.time() - t0
        self._cache[control] = v
        return v

    def _read_vendor(self, control: str) -> Any:
        key = self.config.controls[control].adapter_key
        m = self._m
        if key in _STAGE_AX:
            return float(getattr(m.specimen.stage.position, _STAGE_AX[key]))
        if key == "optics.magnification":
            v = m.optics.magnification.value                       # one call gives nominal + objective lens mode
            self._lens = str(getattr(v, "objective_lens_mode", None) or getattr(v, "magnification_sub_mode", "?"))
            return float(v.nominal)
        if key == "optics.defocus":
            return float(m.optics.focusing.tem.defocus)
        if key in ("optics.beam_tilt", "optics.beam_shift", "optics.image_shift"):
            return _pt(getattr(m.optics.deflectors, key.split(".")[1]))
        if key == "optics.intensity":
            return float(m.optics.intensity)
        if key == "optics.condenser_stigmator":
            return _pt(m.optics.stigmators.condenser_stigmator)
        if key == "optics.objective_stigmator":
            return _pt(m.optics.stigmators.objective_stigmator)
        if key == "optics.spot":
            return int(m.optics.spot_size_index)
        if key == "optics.projector_mode":
            return "diffraction" if "iffr" in str(m.optics.projector_mode) else "imaging"
        if key == "optics.camera_length":
            return float(m.optics.camera_length.value.nominal)
        if key == "optics.beam_stop":
            return "inserted" if "nsert" in str(m.optics.beam_stopper.insertion_state) else "retracted"
        if key == "detectors.screen":
            return "inserted" if "nsert" in str(m.detectors.screen.position) else "retracted"
        if key.startswith("aperture."):
            name, _, prop = key.split(".", 1)[1].partition(".")
            mech = self._aperture(name)
            if control == "c2_aperture" or prop == "size":
                return round(aperture_um(mech.aperture.diameter))
            if prop == "position":
                # the vendor reports the mechanism position only while the aperture is inserted: retracted -> None
                if "nsert" not in str(mech.insertion_state):
                    return None
                q = mech.position
                return (float(q.x), float(q.y))
            return "inserted" if "nsert" in str(mech.insertion_state) else "retracted"
        raise KeyError("no adapter read for %s (%s)" % (control, key))

    def _aperture(self, name):
        am = self._m.optics.aperture_mechanisms
        return am.objective if name == "Objective" else (am.C2 if name == "C2" else am.get_mechanism(name))

    def _vcall(self, fn, *args, timeout_extra: float = 0.0):
        """Every vendor call goes through here: the run's hard call deadline, and the optional per-call timeout."""
        if self.call_deadline is not None and time.time() > self.call_deadline:
            raise VendorDeadline("vendor call after the stage's hard deadline (run budget)")
        if not self.call_timeout:
            return fn(*args)
        import threading
        box: dict = {}

        def work():
            try:
                box["v"] = fn(*args)
            except BaseException as ex:                  # re-raised in the caller's thread
                box["e"] = ex
        th = threading.Thread(target=work, name="vendor-call", daemon=True)
        th.start()
        th.join(self.call_timeout + float(timeout_extra))
        if th.is_alive():
            self.stats["timeouts"] = self.stats.get("timeouts", 0) + 1
            self.invalidate()                            # state unknown after a hung call
            raise VendorTimeout("vendor call %s exceeded %.0f s" % (getattr(fn, "__name__", "?"),
                                                                   self.call_timeout + timeout_extra))
        if "e" in box:
            raise box["e"]
        return box.get("v")

    def _stage_position(self):
        """One vendor read of the whole stage position (always fresh: mechanical axes are never cached)."""
        t0 = time.time()
        try:
            return self._vcall(lambda: self._m.specimen.stage.position)
        except Exception:
            return None
        finally:
            self.stats["vendor_calls"] += 1
            self.stats["vendor_s"] += time.time() - t0

    def lens_mode(self) -> str:
        """Objective lens mode, captured with the magnification read (no extra vendor call while it is cached)."""
        try:
            self.read("magnification")
            if self._lens is None:
                self.read("magnification", fresh=True)
            return self._lens or "?"
        except Exception:
            return "?"

    def dose_state(self) -> dict:
        """All state that enters the guard's dose key for the current mode, through ``read`` (see the state cache: in
        diffraction every value the adapter did not write itself is re-read from the microscope).
        Imaging: mode, spot, intensity, C2, beam stop, magnification + objective lens mode (one read of the
        magnification value). Diffraction adds camera length and the three deflectors. Each vendor call costs
        ~35-130 ms on the twin, so state the dose key does not use is not read (profile, workstream A)."""
        s = {"mode": self.read("projector_mode"), "spot": self.read("spot"),
             "intensity": self.read("intensity"), "c2_um": self.read("c2_aperture"),
             "beam_stop": self.read("beam_stop")}
        # condenser stigmator: changes the beam shape (peak rate) at fixed spot / intensity / C2. Part of the dose key
        # once the adapter has changed it in this run (then served from the cache: no extra vendor call otherwise).
        if "condenser_stigmator" in self._written:
            s["condenser_stigmator"] = self.read("condenser_stigmator")
        if s["mode"] == "imaging":
            s["mag"] = self.read("magnification")
            s["lens_mode"] = self.lens_mode()
        else:
            s["cl_m"] = self.read("camera_length")
            s["mag"] = None
            for c in ("image_shift", "beam_tilt", "beam_shift"):
                s[c] = self.read(c)
            # where the beam meets the specimen: a tilt or position change changes the pattern at fixed optics
            pos = self._stage_position()
            if pos is not None:
                s["tilt_rad"] = (float(pos.a), float(pos.b))
                s["stage_xy_m"] = (float(pos.x), float(pos.y))
            if "sa_aperture" in self.config.controls:       # SA aperture: changes what reaches the camera
                s["sa_aperture"] = self.read("sa_aperture")
                if s["sa_aperture"] == "inserted":
                    s["sa_um"] = self.read("sa_aperture_um")
                    s["sa_position_m"] = self.read("sa_position_m")
        return s

    def state(self) -> dict:
        """Readback of every configured control (for the trace)."""
        out = {}
        for name in self.config.controls:
            try:
                out[name] = self.read(name)
            except Exception as ex:                          # a missing control is a finding, not a crash
                out[name] = "error: %s" % ex
        return out

    # ------------------------------------------------------------------------------------------------ apply
    def apply(self, action: Action) -> Mapping[str, Any]:
        c = action.control
        key = self.config.controls[c].adapter_key
        m = self._m
        tgt = action.target
        if action.mode == "relative" and key not in ("optics.magnification", "optics.camera_length"):
            cur = self.read(c)
            tgt = (cur[0] + tgt[0], cur[1] + tgt[1]) if isinstance(cur, tuple) else cur + tgt
        t0 = time.time()
        try:
            self._vcall(self._write_vendor, c, key, tgt)
        except Exception:
            self.invalidate(c)
            raise
        finally:
            self.stats["vendor_calls"] += 1
            self.stats["vendor_s"] += time.time() - t0
        if c in _COUPLED:                                     # may move other optics (lens normalisation, mode memory):
            keep = {k: self._cache[k] for k in ("screen",) if k in self._cache}   # forget everything else
            self.invalidate()
            self._cache.update(keep)
            self._written.update(keep)
        if c in self._exact:
            v = (float(tgt[0]), float(tgt[1])) if isinstance(tgt, (tuple, list)) else tgt
            if isinstance(v, (int, float)) and not isinstance(v, bool) and c != "spot":
                v = float(v)
            if c == "spot":
                v = int(v)
            self._cache[c] = v
            self.stats["readbacks_skipped"] += 1
        else:
            self.read(c, fresh=True)
        self._written.add(c)
        for d in _DEPENDENT.get(c, ()):                      # values whose meaning the write changes
            if d not in self._written:
                self._cache.pop(d, None)
        rb = {c: self._cache[c]}
        if self.tracer is not None:
            self.tracer.action(action, rb)
        return rb

    def _write_vendor(self, c: str, key: str, tgt) -> None:
        m = self._m
        if key in _STAGE_AX:
            m.specimen.stage.absolute_move(StagePosition(**{_STAGE_AX[key]: float(tgt)}))
        elif key == "optics.magnification":
            vals = self._mags if self._mags is not None else list(m.optics.magnification.available_values)
            self._mags = vals
            m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(float(v.nominal) / float(tgt))))
        elif key == "optics.defocus":
            m.optics.focusing.tem.defocus = float(tgt)
        elif key in ("optics.beam_tilt", "optics.beam_shift", "optics.image_shift"):
            setattr(m.optics.deflectors, key.split(".")[1], Point(float(tgt[0]), float(tgt[1])))
        elif key == "optics.intensity":
            m.optics.intensity = float(tgt)
        elif key == "optics.condenser_stigmator":
            m.optics.stigmators.condenser_stigmator = Point(float(tgt[0]), float(tgt[1]))
        elif key == "optics.objective_stigmator":
            m.optics.stigmators.objective_stigmator = Point(float(tgt[0]), float(tgt[1]))
        elif key == "optics.spot":
            m.optics.spot_size_index = int(tgt)
        elif key == "optics.projector_mode":
            m.optics.projector_mode = ProjectorMode.DIFFRACTION if tgt == "diffraction" else ProjectorMode.IMAGING
        elif key == "optics.camera_length":
            vals = self._cls if self._cls is not None else list(m.optics.camera_length.available_values)
            self._cls = vals
            m.optics.camera_length.value = min(vals, key=lambda v: abs(float(v.nominal) - float(tgt)))
        elif key == "optics.beam_stop":
            (m.optics.beam_stopper.insert if tgt == "inserted" else m.optics.beam_stopper.retract)()
        elif key == "detectors.screen":
            (m.detectors.screen.insert if tgt == "inserted" else m.detectors.screen.retract)()
        elif key.startswith("aperture."):
            name, _, prop = key.split(".", 1)[1].partition(".")
            mech = self._aperture(name)
            if c == "c2_aperture" or prop == "size":
                ap = min(mech.apertures, key=lambda a: abs(aperture_um(a.diameter) - float(tgt)))
                mech.aperture = ap
            elif prop == "position":
                if "nsert" not in str(mech.insertion_state):
                    raise RuntimeError("%s: the aperture position can be set only while it is inserted" % c)
                mech.position = Point(float(tgt[0]), float(tgt[1]))
            else:
                (mech.insert if tgt == "inserted" else mech.retract)()
        else:
            raise KeyError("no adapter apply for %s (%s)" % (c, key))

    # ------------------------------------------------------------------------------------------------ acquire
    def sampling(self, detector: str, size_px: int) -> Sampling | None:
        return None                                          # planning table not yet measured (config: unknown)

    def preview(self, req: AcquisitionRequest, **overrides) -> GuardVerdict:
        """What the guard would say for ``req`` in the current state with ``overrides`` (e.g. mag=660000.0);
        nothing is acquired, traced or counted."""
        s = dict(self.dose_state(), **overrides)
        return self.guard.authorize(req, s, dry=True)

    def _authorize(self, req: AcquisitionRequest) -> tuple[GuardVerdict, dict]:
        s = self.dose_state()
        n = sum(self.n_frames.values())
        if not req.final and self.max_frames is not None and n >= self.max_frames:
            v = GuardVerdict(False, "frame_budget", "run frame budget %d reached" % self.max_frames, state=s)
        elif not req.final and self.deadline is not None and time.time() > self.deadline:
            v = GuardVerdict(False, "time_budget", "run wall-clock budget reached; only the final frame", state=s)
        else:
            v = self.guard.authorize(req, s)
        if self.tracer is not None:
            self.tracer.guard(req, v)
        return v, s

    def acquire(self, req: AcquisitionRequest) -> Frame:
        v, s = self._authorize(req)
        if not v.allowed:
            raise CameraRefused(v)
        det = self.config.detectors[req.detector]
        m = self._m
        if det.kind == "screen_camera":
            self._screen("inserted")
        elif det.kind == "camera":
            self._screen("retracted")
        cam = _CAMS[det.adapter_key]
        t0 = time.time()
        if req.frames_combined > 1:
            img = self._vcall(lambda: m.acquisition.acquire_camera_image_advanced(CameraAcquisitionSettings(
                camera_detector=cam, size=int(req.size_px), exposure_time=float(req.exposure_s),
                frame_combining=int(req.frames_combined))), timeout_extra=req.exposure_s * req.frames_combined)
        else:
            img = self._vcall(m.acquisition.acquire_camera_image, cam, int(req.size_px), float(req.exposure_s),
                              timeout_extra=req.exposure_s)
        t1 = time.time()
        if det.kind == "screen_camera":
            self._screen("retracted")
        px = np.asarray(img.data)
        frame = self._frame(img, px, req, s, (t0, t1))
        self.n_frames[req.detector] = self.n_frames.get(req.detector, 0) + 1
        self.acq_s += t1 - t0
        if det.kind == "screen_camera":
            try:
                cur = float(m.detectors.screen.measure_current())
            except Exception:
                cur = None
            if cur is not None:
                rec = self.guard.record_probe(s, px, cur, int(px.shape[-1]), req.detector)
                if self.tracer is not None:
                    self.tracer.note("dose probe", detector=req.detector, screen_current_a=cur,
                                     predicted_peak_rate=rec.peak_rate, state=s)
        else:
            md = frame.meta
            rec = self.guard.record_measured(s, px, req.exposure_s, md.get("binning") or 1.0,
                                             md.get("counts_per_e"), req.detector)
            if rec is not None and self.tracer is not None:
                self.tracer.note("dose measured", detector=req.detector, peak_rate=rec.peak_rate)
        if frame.sampling.kind == "image":
            self.last_image = frame
        if self.tracer is not None:
            self.tracer.frame(frame, req)
        return frame

    def _screen(self, pos: str) -> None:
        """Move the fluorescent screen unless the adapter itself left it there (no trace event: housekeeping)."""
        if "screen" in self._written and self._cache.get("screen") == pos:
            self.stats["cache_hits"] += 1
            return
        t0 = time.time()
        try:
            self._vcall(self._m.detectors.screen.insert if pos == "inserted" else self._m.detectors.screen.retract)
        except Exception:
            self.invalidate("screen")
            raise
        finally:
            self.stats["vendor_calls"] += 1
            self.stats["vendor_s"] += time.time() - t0
        self._cache["screen"] = pos
        self._written.add("screen")

    def _frame(self, img, px, req, s, t) -> Frame:
        meta: dict[str, Any] = {"state": s}
        kind = "image" if s.get("mode") == "imaging" else "diffraction"
        lam_nm = self.config.wavelength_nm
        pixel, cpe, optics = float("nan"), None, {}
        try:
            md = img.metadata
            p = float(md.binary_result.pixel_size.x)
            pixel = p * 1e9 if kind == "image" else p * lam_nm * 1e-9 * 1e3   # 1/m x lambda(m) -> rad -> mrad
            try:
                d0 = md.imaging_detectors[0]
                cpe = float(d0.gain) if d0.gain else None
                meta["binning"] = float(d0.binning.x)
                meta["counts_per_e"] = cpe
            except Exception:
                pass
            try:
                o = md.optics
                if o.spherical_aberration:
                    optics["cs_nm"] = float(o.spherical_aberration) * 1e9
                meta["nominal_defocus_m"] = float(o.defocus) if o.defocus is not None else None
                meta["screen_current_a"] = float(o.screen_current) if o.screen_current is not None else None
                meta["nominal_magnification"] = float(o.nominal_magnification or 0)
            except Exception:
                pass
        except Exception:
            pass
        samp = Sampling(kind=kind, pixel=pixel, wavelength_nm=lam_nm, counts_per_e=cpe, optics=optics,
                        status="known")
        return Frame(Frame.make_id(px, t[0]), px, samp, t, req.detector, req.purpose, meta)

    # ------------------------------------------------------------------------------------------------ refused calls
    def auto_function(self, name: str, *a, **k):
        v = self.guard.authorize_auto_function(name, {})
        if self.tracer is not None:
            self.tracer.guard(AcquisitionRequest("-", 0, 0.0, purpose="auto:" + name), v)
        raise CameraRefused(v)
