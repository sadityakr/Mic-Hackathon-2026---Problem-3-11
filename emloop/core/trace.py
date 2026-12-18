"""Run trace: ``<out_dir>/trace.jsonl`` + compressed frames under ``<out_dir>/frames/``.

A superset of the bench311 convention (``bench311/trace.py``): every line has ``t`` and ``event``; ``stage_start`` /
``stage_end`` (with ``ok`` and ``estimate``), ``frame`` (``detector``, ``t0``, ``t1``, ``size``, ``exposure_s``,
``mode``), ``estimate`` and ``compute`` keep their bench311 meaning. emloop adds: ``feature``, ``action``, ``readback``,
``belief``, ``guard``, ``config_used``, ``note``, ``run_start`` / ``run_end``.

When the run executes under bench311, the harness's stage-end observer (a hook in the harness process that
snapshots ground truth for the report) is called after each event, exactly as bench311's own Tracer does. The hook
is looked up in ``sys.modules`` without importing the harness; its return value is ignored, so nothing flows back."""
from __future__ import annotations

import json
import queue
import shutil
import threading
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .types import AcquisitionRequest, Action, Feature, Frame

FRAME_MAX_PX = 1024                  # frames larger than this are stored 2x2-binned (trace copy only)
FRAME_DISK_CAP_MB = 300.0            # per run; beyond this frames are listed but not stored
MIN_FREE_GB = 15.0                   # never store frames when the disk is this full


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    try:
        return float(o)
    except Exception:
        return str(o)


def _harness_observer():
    mod = sys.modules.get("bench311.trace")
    return getattr(mod, "_OBSERVER", None) if mod is not None else None


class Trace:
    def __init__(self, out_dir: str | Path, name: str = "trace.jsonl", save_frames: bool = True):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / name
        self.frames_dir = self.dir / "frames"
        self.rotated: str | None = None
        if self.path.exists() and self.path.stat().st_size > 0:
            # a reused out_dir: never mix two runs in one trace; the earlier run moves aside with its frames
            tag = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.path.stat().st_mtime))
            k, old = 0, self.dir / ("%s.%s%s" % (self.path.stem, tag, self.path.suffix))
            while old.exists():
                k += 1
                old = self.dir / ("%s.%s-%d%s" % (self.path.stem, tag, k, self.path.suffix))
            self.path.rename(old)
            if self.frames_dir.is_dir():
                self.frames_dir.rename(self.dir / ("frames.%s" % old.stem.split(".", 1)[1]))
            self.rotated = old.name
        self._f = open(self.path, "w", buffering=1)
        self.stage_name: str | None = None
        self.save_frames = save_frames
        self.frame_bytes = 0
        self._n = 0
        self._compute_t0: float | None = None
        self._lock = threading.Lock()
        self._q: queue.Queue | None = None                       # frames are compressed and written off the run's
        self._writer: threading.Thread | None = None              # critical path by one background thread

    # ------------------------------------------------------------------------------------------------ core
    def emit(self, event: str, **kw) -> dict:
        with self._lock:                                           # the frame writer thread may emit notes
            self._n += 1
            ev = {"t": time.time(), "event": event, "id": self._n, **kw}
            if self.stage_name is not None and "stage" not in ev:
                ev["stage"] = self.stage_name
            try:
                self._f.write(json.dumps(ev, default=_jsonable) + "\n")
            except Exception:                                      # a trace must never break a run
                pass
        obs = _harness_observer()
        if obs is not None:
            try:
                obs(ev)
            except Exception:
                pass
        return ev

    @contextmanager
    def stage(self, name: str, **kw) -> Iterator[dict]:
        if self.stage_name is not None:                            # stages do not nest: close the open one
            self.emit("stage_end", stage=self.stage_name, ok=False, note="closed by next stage")
        self.stage_name = name
        self.emit("stage_start", stage=name, **kw)
        result: dict = {}
        try:
            yield result
        except BaseException as ex:
            result.setdefault("ok", False)
            result.setdefault("error", repr(ex))
            raise
        finally:
            self.emit("stage_end", stage=name, **result)
            self.stage_name = None

    # ------------------------------------------------------------------------------------------------ typed events
    def frame(self, f: Frame, req: AcquisitionRequest | None = None, **kw) -> dict:
        stored = self._store(f)
        s = f.sampling
        return self.emit("frame", frame_id=f.id, detector=f.detector, t0=f.t_acquire[0], t1=f.t_acquire[1],
                         size=int(f.pixels.shape[-1]), exposure_s=(req.exposure_s if req else None),
                         mode=("imaging" if s.kind == "image" else "diffraction"), purpose=f.purpose,
                         sampling={"kind": s.kind, "pixel": s.pixel, "unit": "nm/px" if s.kind == "image" else "mrad/px",
                                   "status": s.status}, stored=stored,
                         stats={"min": float(np.min(f.pixels)), "max": float(np.max(f.pixels)),
                                "mean": float(np.mean(f.pixels))}, meta=dict(f.meta), **kw)

    def feature(self, feat: Feature, **kw) -> dict:
        return self.emit("feature", quantity=feat.quantity, value=np.asarray(feat.value).tolist(), unit=feat.unit,
                         sigma=feat.sigma.tolist(), ref_frame=feat.frame, valid=feat.valid, source=feat.source,
                         inputs=list(feat.inputs), quality=dict(feat.quality), **kw)

    def estimate(self, quantity: str, value, sigma=None, **kw) -> dict:
        return self.emit("estimate", quantity=quantity, value=value, sigma=sigma, **kw)

    def action(self, a: Action, readback: Mapping[str, Any] | None = None, **kw) -> dict:
        return self.emit("action", control=a.control, target=a.target, mode=a.mode, approach=a.approach,
                         reason=a.reason, readback=dict(readback or {}), **kw)

    def readback(self, values: Mapping[str, Any], **kw) -> dict:
        return self.emit("readback", values=dict(values), **kw)

    def belief(self, b, cause: str = "", **kw) -> dict:
        return self.emit("belief", cause=cause, belief=b.snapshot(), **kw)

    def guard(self, req: AcquisitionRequest, verdict, **kw) -> dict:
        return self.emit("guard", detector=req.detector, size=req.size_px, exposure_s=req.exposure_s,
                         frames_combined=req.frames_combined, purpose=req.purpose, allowed=verdict.allowed,
                         rule=verdict.rule, reason=verdict.reason, predicted_peak_rate=verdict.predicted_peak_rate,
                         predicted_peak_e_frame=verdict.predicted_peak_e_frame, suggest=verdict.suggest,
                         state=dict(verdict.state), **kw)

    def config_used(self, responses: Sequence[Any], **kw) -> dict:
        return self.emit("config_used", responses=[{"control": r.control, "quantity": r.quantity, "model": r.model,
                                                    "params": dict(r.params), "status": r.status,
                                                    "provenance": r.provenance} for r in responses], **kw)

    def compute(self, seconds: float, **kw) -> dict:
        return self.emit("compute", seconds=float(seconds), **kw)

    @contextmanager
    def computing(self, what: str = "") -> Iterator[None]:
        t0 = time.time()
        try:
            yield
        finally:
            self.compute(time.time() - t0, what=what)

    def note(self, text: str, **kw) -> dict:
        return self.emit("note", text=text, **kw)

    # ------------------------------------------------------------------------------------------------ frames on disk
    def _store(self, f: Frame) -> str | None:
        """Queue the frame for compressed storage; returns its relative path (written shortly after; a frame that
        fails to write is reported by a ``note`` event)."""
        if not self.save_frames:
            return None
        if self.frame_bytes > FRAME_DISK_CAP_MB * 1e6:
            return None
        if self._writer is None:
            self._q = queue.Queue()
            self._writer = threading.Thread(target=self._write_loop, name="trace-frames", daemon=True)
            self._writer.start()
        self._q.put(f)
        return "frames/%s.npz" % f.id

    def _write_loop(self) -> None:
        while True:
            f = self._q.get()
            if f is None:
                return
            if self._write(f) is None:
                self.note("frame %s not stored (disk cap, free space or error)" % f.id)

    def _write(self, f: Frame) -> str | None:
        try:
            if self.frame_bytes > FRAME_DISK_CAP_MB * 1e6 or shutil.disk_usage(self.dir).free / 1e9 < MIN_FREE_GB:
                return None
            a = np.asarray(f.pixels)
            while a.shape[-1] > FRAME_MAX_PX:
                h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
                a = a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
            # lossless: uint16 when every value is a non-negative integer below 65536, else float32 (float16
            # overflowed to inf above 65504 and lost precision; old files are clipped on replay)
            if a.size and np.all(np.isfinite(a)) and a.min() >= 0 and a.max() < 65536 and np.all(a == np.round(a)):
                a = a.astype(np.uint16)
            else:
                a = a.astype(np.float32)
            self.frames_dir.mkdir(exist_ok=True)
            p = self.frames_dir / ("%s.npz" % f.id)
            np.savez_compressed(p, pixels=a, pixel=f.sampling.pixel, kind=f.sampling.kind)
            self.frame_bytes += p.stat().st_size
            return str(p.relative_to(self.dir))
        except Exception:
            return None

    def flush_frames(self, timeout: float = 60.0) -> None:
        if self._writer is not None:
            self._q.put(None)
            self._writer.join(timeout)
            self._writer = None

    def close(self) -> None:
        try:
            self.flush_frames()
        except Exception:
            pass
        try:
            self._f.close()
        except Exception:
            pass


def read(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out
