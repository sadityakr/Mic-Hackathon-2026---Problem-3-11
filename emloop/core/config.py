"""Instrument configuration: declarative description of one microscope (ADR 0009 rule 4).

Loaded from YAML (``emloop/configs/instruments/*.yaml``), immutable during a run. Every response and sampling
entry carries a ``status``; ``source_read`` marks numbers taken from the twin's source code (legitimate as a first
configuration, but auditable)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
import yaml

Status = Literal["known", "calibrated", "measured_on_spot", "unknown", "source_read"]
STATUSES = ("known", "calibrated", "measured_on_spot", "unknown", "source_read")
VERIFIED = ("known", "calibrated", "measured_on_spot")            # usable for safety decisions without a probe


@dataclass(frozen=True)
class Control:
    name: str
    unit: str
    adapter_key: str
    range: tuple | None = None
    quantum: float | None = None
    backlash: Mapping[str, Any] | None = None
    values: tuple | None = None                                   # enum / table controls
    settle_s: float = 0.0
    dose_relevant: bool = False


@dataclass(frozen=True)
class Detector:
    name: str
    kind: Literal["camera", "screen_camera", "screen_current"]
    adapter_key: str
    logged: bool = True                                          # its frames count for the camera-safety score
    native_px: int | None = None
    full_well_e: float | None = None                             # e per native pixel and frame
    damage_rate_e_px_s: float | None = None                      # e per native pixel and second
    sizes: tuple = ()
    exposure_range_s: tuple | None = None
    status: Status = "known"
    provenance: str = ""
    # frames the camera sums per acquisition when the request does not set it (vendor frame_combining default);
    # trusted by the guard only when its status is verified, otherwise 1 (the whole exposure in one frame)
    frames_per_acquisition: int = 1
    frames_status: Status = "unknown"


@dataclass(frozen=True)
class Response:
    """How a control acts on a physical quantity."""
    control: str
    quantity: str
    model: Literal["linear", "affine", "table", "power"]   # power: q = q_ref * (c / c_ref) ** exponent
    params: Mapping[str, Any]
    status: Status
    cov: Any = None
    valid_for: Mapping[str, Any] = field(default_factory=dict)
    provenance: str = ""


@dataclass(frozen=True)
class InstrumentConfig:
    id: str
    adapter: str
    ht_kv: float
    optics: Mapping[str, Any]
    controls: Mapping[str, Control]
    detectors: Mapping[str, Detector]
    sampling_tables: Mapping[str, Any]
    responses: tuple[Response, ...]
    safety: Mapping[str, Any]
    raw: Mapping[str, Any] = field(default_factory=dict)

    def response(self, control: str, quantity: str) -> Response:
        for r in self.responses:
            if r.control == control and r.quantity == quantity:
                return r
        return Response(control, quantity, "linear", {}, "unknown", provenance="not in configuration")

    def responses_for(self, quantity: str) -> list[Response]:
        return [r for r in self.responses if r.quantity == quantity]

    def detector(self, name: str) -> Detector:
        return self.detectors[name]

    def control(self, name: str) -> Control:
        return self.controls[name]

    @property
    def wavelength_nm(self) -> float:
        v = self.ht_kv * 1e3
        return 1.2264262862 / np.sqrt(v * (1 + 0.97848e-6 * v))

    @property
    def twin_artifacts(self) -> Mapping[str, Any]:
        """Labelled twin behaviours (status source_read) that stages may consult; empty for a real instrument."""
        return dict(self.raw.get("twin_artifacts") or {})

    @property
    def dose_relevant_controls(self) -> list[str]:
        return [c.name for c in self.controls.values() if c.dose_relevant]


def _num(v):
    """PyYAML reads '1.0e5' (no exponent sign) as a string: coerce numeric-looking strings."""
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def _tuple(v):
    return tuple(_tuple(x) for x in v) if isinstance(v, list) else v


def load_config(path: str | Path) -> InstrumentConfig:
    raw = yaml.safe_load(Path(path).read_text())
    raw["safety"] = {k: _num(v) for k, v in (raw.get("safety") or {}).items()}
    controls = {}
    for name, c in (raw.get("controls") or {}).items():
        controls[name] = Control(name=name, unit=c.get("unit", "-"), adapter_key=c.get("adapter_key", name),
                                 range=_tuple(c.get("range")), quantum=c.get("quantum"), backlash=c.get("backlash"),
                                 values=_tuple(c.get("values")), settle_s=float(c.get("settle_s", 0.0)),
                                 dose_relevant=bool(c.get("dose_relevant", False)))
    detectors = {}
    for name, d in (raw.get("detectors") or {}).items():
        detectors[name] = Detector(name=name, kind=d["kind"], adapter_key=d.get("adapter_key", name),
                                   logged=bool(d.get("logged", True)), native_px=d.get("native_px"),
                                   full_well_e=_num(d.get("full_well_e")), damage_rate_e_px_s=_num(d.get("damage_rate_e_px_s")),
                                   sizes=tuple(d.get("sizes") or ()), exposure_range_s=_tuple(d.get("exposure_range_s")),
                                   status=d.get("status", "known"), provenance=d.get("provenance", ""),
                                   frames_per_acquisition=int(d.get("frames_per_acquisition", 1)),
                                   frames_status=d.get("frames_status", "unknown"))
    responses = []
    for r in raw.get("responses") or []:
        st = r.get("status", "unknown")
        if st not in STATUSES:
            raise ValueError("response %s->%s: bad status %r" % (r.get("control"), r.get("quantity"), st))
        responses.append(Response(control=r["control"], quantity=r["quantity"], model=r.get("model", "linear"),
                                  params=r.get("params") or {}, status=st, cov=r.get("cov"),
                                  valid_for=r.get("valid_for") or {}, provenance=r.get("provenance", "")))
    return InstrumentConfig(id=raw["id"], adapter=raw.get("adapter", ""), ht_kv=float(raw["ht_kv"]),
                            optics=raw.get("optics") or {}, controls=controls, detectors=detectors,
                            sampling_tables=raw.get("sampling_tables") or {}, responses=tuple(responses),
                            safety=raw.get("safety") or {}, raw=raw)
