"""Protocols: Eye, Solver, Instrument, Stage; and the result / context records around them."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable

from .belief import Belief
from .config import InstrumentConfig, Response
from .types import AcquisitionRequest, Action, Feature, Frame, FrameView, PhysicalChange


# ------------------------------------------------------------------------------------------------------------ eye
@runtime_checkable
class Eye(Protocol):
    """Frames (and optionally a known physical change between them) -> physical features in the detector/beam frame.
    Receives FrameView only: never control values, the specimen name or the instrument identity."""
    id: str
    version: str
    accepts: frozenset
    produces: frozenset
    requires: frozenset                                          # Sampling.optics keys it needs

    def observe(self, frames: Sequence[FrameView], change: PhysicalChange | None = None,
                hints: Mapping[str, Feature] | None = None) -> list[Feature]: ...


# ------------------------------------------------------------------------------------------------------------ solver
@dataclass(frozen=True)
class PerturbationRequest:
    """'I lack this response or state: change X by d and show me.'"""
    action: Action
    expected: PhysicalChange | None = None
    eyes: tuple[str, ...] = ()
    reason: str = ""


@dataclass
class SolverResult:
    belief: Belief
    actions: list[Action] = field(default_factory=list)
    request: PerturbationRequest | None = None
    learned_responses: list[Response] = field(default_factory=list)   # status measured_on_spot (run-local overlay)
    diagnostics: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class Solver(Protocol):
    """Features + configuration -> hidden state + actions. Never reads pixels."""
    id: str
    consumes: frozenset
    estimates: frozenset

    def update(self, belief: Belief, features: Sequence[Feature], config: InstrumentConfig,
               applied: Sequence[Action] = ()) -> SolverResult: ...


# ------------------------------------------------------------------------------------------------------------ instrument
class CameraRefused(RuntimeError):
    """The camera guard refused an acquisition. ``verdict`` explains why and what probe would unblock it."""

    def __init__(self, verdict: "GuardVerdict"):
        super().__init__(verdict.reason)
        self.verdict = verdict


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    rule: str                                                    # which rule decided
    reason: str
    predicted_peak_rate: float | None = None                     # e / native px / s (before margin)
    predicted_peak_e_frame: float | None = None
    suggest: str | None = None                                   # e.g. "probe:flucam"
    state: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class Instrument(Protocol):
    """The ONLY path to the microscope. Controls and detectors by configuration name."""
    config: InstrumentConfig

    def read(self, control: str) -> Any: ...

    def apply(self, action: Action) -> Mapping[str, Any]: ...    # returns readback after the change

    def acquire(self, req: AcquisitionRequest) -> Frame: ...     # always through the camera guard

    def sampling(self, detector: str, size_px: int) -> Any: ...  # predicted Sampling before acquiring (planning)


# ------------------------------------------------------------------------------------------------------------ stage
@dataclass
class Cost:
    frames: Counter = field(default_factory=Counter)             # by detector
    atomic_frames: int = 0
    wall_s: float = 0.0
    acq_s: float = 0.0
    compute_s: float = 0.0

    def add_frame(self, detector: str, acq_s: float, atomic: bool = False) -> None:
        self.frames[detector] += 1
        self.acq_s += acq_s
        self.atomic_frames += int(atomic)

    @property
    def n_frames(self) -> int:
        return sum(self.frames.values())

    def as_dict(self) -> dict:
        return {"frames": dict(self.frames), "n_frames": self.n_frames, "atomic_frames": self.atomic_frames,
                "wall_s": round(self.wall_s, 3), "acq_s": round(self.acq_s, 3), "compute_s": round(self.compute_s, 3)}


@dataclass(frozen=True)
class Budget:
    max_frames: int | None = None
    max_wall_s: float | None = None
    max_atomic_frames: int = 0


@dataclass
class StageResult:
    status: Literal["ok", "degraded", "failed", "skipped"]
    belief: Belief
    cost: Cost = field(default_factory=Cost)
    criteria: dict[str, tuple] = field(default_factory=dict)     # name -> (value, threshold, met)
    note: str = ""
    images: list[str] = field(default_factory=list)              # files written by the stage (insurance / final)
    outcome: dict = field(default_factory=dict)                  # typed facts about how the stage ended (plain
    #                                                              JSON values; for the supervisor's rules and the trace)


@dataclass
class StageContext:
    instrument: Instrument
    belief: Belief
    eyes: Mapping[str, Eye]
    solvers: Mapping[str, Solver]
    tracer: Any                                                  # emloop.core.trace.Trace
    priors: Any | None                                           # None when priors are off
    budget: Budget
    out_dir: str = ""
    params: Mapping[str, Any] = field(default_factory=dict)      # the stage's own parameters from pipeline.yaml
    deadline: float | None = None                                # absolute wall-clock time the stage must end by

    def twin_artifact(self, name: str, default: Any = False) -> Any:
        """A labelled twin behaviour from the instrument configuration's `twin_artifacts` section (off by default).
        Reached through the configuration object, so stages need not import instrument code."""
        cfg = getattr(self.instrument, "config", None)
        arts = getattr(cfg, "twin_artifacts", None) or {}
        v = arts.get(name, default)
        return v.get("value", default) if isinstance(v, dict) else v


@runtime_checkable
class Stage(Protocol):
    name: str
    requires: frozenset                                          # belief keys needed before running
    provides: frozenset

    def run(self, ctx: StageContext) -> StageResult: ...
