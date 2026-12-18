"""Runs the calibration procedures in one session: trace, optional prelude (pipeline stages that centre an object at
the eucentric height), each procedure as a traced stage with its own restore, result files."""
from __future__ import annotations

import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

from emloop.core.config import load_config
from emloop.core.interfaces import Budget, CameraRefused, StageContext
from emloop.core.trace import Trace
from emloop.core.types import Action
from emloop.supervisor import CONFIGS, Supervisor, load_pipeline, load_priors

from .procedures import PROCEDURES

DEFAULT_PARAMS = CONFIGS / "calibrate.yaml"


def load_params(path=None) -> dict:
    return yaml.safe_load(Path(path or DEFAULT_PARAMS).read_text())


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _clean(o):
    """NaN / inf -> None so that the result file is strict JSON."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _route_params(pipe: dict, stage_name: str) -> dict:
    return next((dict(s.get("params") or {}) for s in pipe.get("stages") or [] if s.get("name") == stage_name), {})


def _safe_imaging(inst, tr) -> None:
    for c, v in (("projector_mode", "imaging"), ("beam_stop", "retracted")):
        try:
            if inst.read(c, fresh=True) != v:
                inst.apply(Action(c, v, reason="calibrate: safe state between procedures"))
        except Exception as ex:
            tr.note("calibrate: safe state %s failed: %r" % (c, ex))


def _fmt(v, s=None) -> str:
    if v is None:
        return "not determined"
    if isinstance(v, dict):
        return "; ".join("%s = %s" % (k, _fmt(x, (s or {}).get(k) if isinstance(s, dict) else None)) for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return json.dumps(_clean(v))
    try:
        if s is not None and not isinstance(s, (dict, list, tuple)) and math.isfinite(float(s)):
            return "%.6g +- %.2g" % (float(v), float(s))
        return "%.6g" % float(v)
    except (TypeError, ValueError):
        return str(v)


def markdown(result: dict) -> str:
    L = ["# Calibration run", "", "- instrument: `%s`" % result.get("instrument"), "- label: %s" % result.get("label"),
         "- started: %s, wall time %.0f s" % (result.get("started"), result.get("wall_s", 0.0)),
         "- prelude: %s" % json.dumps(result.get("prelude")), "",
         "| quantity | value +- uncertainty | unit | n | ok | note |", "|---|---|---|---|---|---|"]
    for name, r in (result.get("results") or {}).items():
        L.append("| %s (`%s`) | %s | %s | %s | %s | %s |" % (
            r.get("quantity", name), name, _fmt(r.get("value"), r.get("sigma")),
            r.get("unit") if not isinstance(r.get("unit"), dict) else "see keys", r.get("n", ""), r.get("ok"),
            str(r.get("note") or "").replace("|", "/")))
    L += ["", "Method and settings per quantity: `calibration.json`; every frame and action: `trace.jsonl`."]
    return "\n".join(L) + "\n"


def run_calibration(make_instrument, out_dir, which=None, sample=None, params_path=None, pipeline_path=None,
                    label="", prelude=True) -> dict:
    """``make_instrument(config, tracer)`` returns the Instrument (as for ``run_pipeline``). ``which``: procedure
    names (default: the configured order). ``sample`` is passed to the switchable priors of the prelude stages only.
    Returns the result dict that is also written to ``<out_dir>/calibration.json``."""
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    P = load_params(params_path)
    order = [n for n in (which or P.get("order") or list(PROCEDURES)) if n in PROCEDURES]
    tr = Trace(out)
    result = {"schema": "emloop_calibration_result/v0", "label": label, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "procedures": order, "results": {}, "prelude": None}
    try:
        pipe = load_pipeline(pipeline_path)
        cfg = load_config(CONFIGS / pipe["instrument"])
        result["instrument"] = cfg.id
        inst = make_instrument(cfg, tr)
        priors = load_priors(pipe, sample)
        shared = {"route_params": _route_params(pipe, "S6_orientation"),
                  "diff_origin_params": dict(((pipe.get("opt_in") or {}).get("diff_origin") or {}).get("params") or {})}
        tr.emit("calibration_start", procedures=order, params=P, orientation_route=pipe.get("orientation_route"))
        from emloop.core.belief import Belief
        belief = Belief()
        names = list((P.get("prelude") or {}).get("stages") or []) if prelude else []
        if names:
            sub = dict(pipe, stages=[s for s in pipe["stages"] if s.get("name") in names], recovery={},
                       run_budget=dict(pipe.get("run_budget") or {}, reserve_s=0.0, max_frames=None,
                                       max_wall_s=float((P.get("prelude") or {}).get("max_wall_s", 600))))
            sup = Supervisor(inst, tr, sub, priors, str(out))
            sup.recover = {}
            res = sup.run()
            belief = sup.belief
            result["prelude"] = {s["stage"]: s["status"] for s in res.get("stages") or []}
        inst.deadline = inst.max_frames = inst.call_deadline = None          # the prelude's run budget ends here
        ctx = StageContext(inst, belief, {}, {}, tr, priors, Budget(), str(out))
        for name in order:
            t1 = time.time()
            with tr.stage("CAL_" + name) as end:
                try:
                    _safe_imaging(inst, tr)
                    r = PROCEDURES[name](ctx, dict(P.get(name) or {}), shared)
                except CameraRefused as ex:
                    r = {"ok": False, "note": "camera refused: %s" % ex.verdict.reason}
                except Exception as ex:
                    tr.note("calibrate %s raised %r" % (name, ex), tb=traceback.format_exc()[-3000:])
                    r = {"ok": False, "note": "raised: %r" % ex}
                r["wall_s"] = round(time.time() - t1, 1)
                end.update(ok=bool(r.get("ok")), status="ok" if r.get("ok") else "failed", note=r.get("note", ""))
            result["results"][name] = r
            tr.estimate("calibration_result", _clean(r.get("value")), _clean(r.get("sigma")), procedure=name,
                        ok=bool(r.get("ok")), n=r.get("n"), note=r.get("note", ""))
        rig = shared.get("probe_rig")
        if rig is not None:
            try:
                rig.restore(ctx, "calibrate: restore the illumination as found")
            except Exception as ex:
                tr.note("calibrate: restore failed: %r" % ex)
        _safe_imaging(inst, tr)
        result["frames"] = dict(getattr(inst, "n_frames", {}) or {})
    except BaseException as ex:
        tr.note("calibration aborted: %r" % ex, tb=traceback.format_exc()[-3000:])
        result["error"] = repr(ex)
    finally:
        result["wall_s"] = round(time.time() - t0, 1)
        result = _clean(result)
        (out / "calibration.json").write_text(json.dumps(result, indent=1, default=_jsonable))
        (out / "calibration.md").write_text(markdown(result))
        tr.close()
    return result
