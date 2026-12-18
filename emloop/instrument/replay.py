"""Open-loop replay of stored trace frames (ADR 0009 section 4, simplest form).

``ReplayInstrument(run_dir)`` serves the frames a run stored under ``<run_dir>/frames/`` in trace order, so eyes and
solvers can be re-run offline on them (``frames()``), or a stage can be driven open-loop (``acquire`` returns the
next stored frame of the requested detector; ``apply`` only records the action). Not a closed-loop simulator."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from emloop.core.config import InstrumentConfig
from emloop.core.trace import read
from emloop.core.types import AcquisitionRequest, Action, Frame, Sampling


class ReplayInstrument:
    def __init__(self, run_dir: str | Path, config: InstrumentConfig | None = None):
        self.dir = Path(run_dir)
        self.config = config
        self.events = read(self.dir / "trace.jsonl")
        self._frames = [e for e in self.events if e.get("event") == "frame" and e.get("stored")]
        self._next: dict[str, int] = {}
        self.applied: list[Action] = []

    def _load(self, e: Mapping[str, Any]) -> Frame:
        z = np.load(self.dir / e["stored"])
        s = e.get("sampling") or {}
        samp = Sampling(kind=s.get("kind", str(z["kind"])), pixel=float(s.get("pixel", z["pixel"])),
                        status=s.get("status", "known"))
        px = z["pixels"]
        if px.dtype == np.float16:                       # old traces: float16 overflowed to inf above 65504
            px = np.nan_to_num(px.astype(np.float32), nan=0.0, posinf=65504.0, neginf=-65504.0)
        return Frame(e["frame_id"], px.astype(np.float32), samp, (e.get("t0", 0.0), e.get("t1", 0.0)),
                     e.get("detector", "?"), e.get("purpose", ""), {"stage": e.get("stage"), "replay": True})

    def frames(self, stage: str | None = None, detector: str | None = None) -> Iterator[Frame]:
        for e in self._frames:
            if (stage is None or e.get("stage") == stage) and (detector is None or e.get("detector") == detector):
                yield self._load(e)

    def acquire(self, req: AcquisitionRequest) -> Frame:
        cands = [e for e in self._frames if e.get("detector") == req.detector or req.detector in ("*", None)]
        i = self._next.get(req.detector, 0)
        if i >= len(cands):
            raise IndexError("replay: no more stored frames for %s" % req.detector)
        self._next[req.detector] = i + 1
        return self._load(cands[i])

    def apply(self, action: Action) -> Mapping[str, Any]:
        self.applied.append(action)
        return {action.control: action.target}

    def read(self, control: str) -> Any:
        for a in reversed(self.applied):
            if a.control == control:
                return a.target
        return None

    def sampling(self, detector: str, size_px: int):
        return None
