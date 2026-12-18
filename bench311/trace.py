"""Optional per-stage trace convention for 3.11 solutions (bench311).

A solution MAY write ``<out_dir>/trace.jsonl``: one JSON object per line, each with at least ``t`` (unix time, s)
and ``event``.  The harness reads it after the run; a solution that writes nothing still gets whole-run numbers.

Events (all other keys are free-form and copied into the report):

    {"t": ..., "event": "stage_start", "stage": "search"}
    {"t": ..., "event": "stage_end",   "stage": "search", "ok": true,
                                       "estimate": {"defocus_nm": -55.0, "defocus_sigma_nm": 4.0, ...}}
    {"t": ..., "event": "frame", "stage": "search", "detector": "BM-Ceta", "size": 1024, "exposure_s": 0.1,
                                 "t0": ..., "t1": ..., "mode": "imaging"}
    {"t": ..., "event": "estimate", "stage": "orientation", "quantity": "misorientation_mrad", "value": 1.2,
                                    "sigma": 0.3}
    {"t": ..., "event": "compute", "stage": "orientation", "seconds": 3.1}      # optional explicit compute time

Stages must not nest (a new stage_start closes the open one).  Frames and moves need not be logged by the
solution: when it runs under bench311 the harness records every ``acquire_camera_*`` call and every stage move on
the client side and attributes them to stages by time.

``Tracer`` below is a dependency-free helper that writes this format.  It never reads ground truth.  Under bench311
an *observer* may be attached (``set_observer``): the harness uses it to snapshot ground-truth accuracy at each
stage end for the report.  The observer lives in the harness process; nothing flows back into the solution.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

_OBSERVER = None


def set_observer(fn):
    """Harness only: fn(event_dict) is called after every event is written."""
    global _OBSERVER
    _OBSERVER = fn


class Tracer:
    def __init__(self, out_dir, name="trace.jsonl"):
        self.path = Path(out_dir) / name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", buffering=1)
        self.stage_name = None

    def emit(self, event, **kw):
        ev = {"t": time.time(), "event": event, **kw}
        if self.stage_name is not None and "stage" not in ev:
            ev["stage"] = self.stage_name
        self._f.write(json.dumps(ev, default=float) + "\n")
        if _OBSERVER is not None:
            try:
                _OBSERVER(ev)
            except Exception:                       # the harness must never break a run
                pass
        return ev

    @contextmanager
    def stage(self, name, **kw):
        self.stage_name = name
        self.emit("stage_start", stage=name, **kw)
        result = {}
        try:
            yield result                            # the caller may fill result (ok, estimate, ...)
        except BaseException as ex:
            result.setdefault("ok", False)
            result.setdefault("error", repr(ex))
            raise
        finally:
            self.emit("stage_end", stage=name, **result)
            self.stage_name = None

    def estimate(self, quantity, value, sigma=None, **kw):
        return self.emit("estimate", quantity=quantity, value=value, sigma=sigma, **kw)

    def frame(self, detector, t0, t1, **kw):
        return self.emit("frame", detector=detector, t0=t0, t1=t1, **kw)

    def close(self):
        self._f.close()


def read(path):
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
