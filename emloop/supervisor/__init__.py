"""Supervisor: builds the pipeline from configuration and runs it under the run guarantees (ADR 0009 section 2).

Guarantees: ``run()`` never raises; at least one existing image path is returned (the final HRTEM frame, else an
insurance image already acquired, else a fresh safe frame, else a labelled placeholder); the run ends in TEM imaging
mode at the HRTEM magnification with the imaging image shift restored; wall-clock and frame budgets; priors on/off.
The specimen name reaches only the priors (and only when priors are on)."""
from __future__ import annotations

import os
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

from emloop.core.belief import Belief
from emloop.core.config import load_config
from emloop.core.interfaces import Budget, CameraRefused, StageContext, StageResult
from emloop.core.trace import Trace
from emloop.core.types import AcquisitionRequest, Action
from emloop.stages import resolve

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def priors_enabled(pipe: dict) -> bool:
    v = os.environ.get("EMLOOP_PRIORS", str(pipe.get("priors", "on")))
    return str(v).strip().lower() in ("on", "1", "true", "yes")


def load_priors(pipe: dict, sample: str | None) -> dict | None:
    if not priors_enabled(pipe) or not sample:
        return None
    try:
        raw = yaml.safe_load((CONFIGS / pipe["specimen_priors"]).read_text())
        p = (raw.get("specimens") or {}).get(sample)
        return None if p is None else dict(p, specimen=sample, status=raw.get("status", "source_read"))
    except Exception:
        return None


def load_pipeline(path: str | Path | None = None) -> dict:
    p = Path(path) if path else CONFIGS / "pipeline.yaml"
    pipe = yaml.safe_load(p.read_text())
    sel = os.environ.get("EMLOOP_SELECTION", "").strip()          # A/B switch for S5's crystal selection route
    if sel:
        for st in pipe.get("stages") or []:
            if st.get("stage") == "diff_setup":
                st["params"] = dict(st.get("params") or {}, selection=sel)
    # orientation route (opt-in): `orientation_routes.<name>` in the pipeline file lists per-stage overrides
    # (stage module, params merged over the stage's own, requires); EMLOOP_ORIENTATION picks one, default none
    route = os.environ.get("EMLOOP_ORIENTATION", "").strip() or str(pipe.get("orientation_route") or "").strip()
    if route and route != "default":
        over = (pipe.get("orientation_routes") or {}).get(route)
        if over is None:
            raise ValueError("unknown orientation route %r (pipeline orientation_routes: %s)"
                             % (route, sorted(pipe.get("orientation_routes") or {})))
        for st in pipe.get("stages") or []:
            o = over.get(st.get("name"))
            if o:
                params = dict(st.get("params") or {}, **(o.get("params") or {}))
                st.update({k: v for k, v in o.items() if k != "params"})
                st["params"] = params
        if over.get("run_budget"):                                # a route may need a different run budget
            pipe["run_budget"] = dict(pipe.get("run_budget") or {}, **over["run_budget"])
        for key, mode in (over.get("opt_in") or {}).items():      # opt-in stages the route needs: their default mode
            if key not in (pipe.get("opt_in") or {}):             # (the entry's environment variable still overrides)
                raise ValueError("orientation route %r: unknown opt_in entry %r" % (route, key))
            pipe["opt_in"][key]["default"] = mode
        pipe["orientation_route"] = route
    before = {st.get("name") for st in pipe.get("stages") or []}
    apply_opt_in(pipe)
    if route and route != "default":                              # the route's overrides of stages an opt-in inserted
        for st in pipe.get("stages") or []:
            o = over.get(st.get("name"))
            if o and st.get("name") not in before:
                params = dict(st.get("params") or {}, **(o.get("params") or {}))
                st.update({k: v for k, v in o.items() if k != "params"})
                st["params"] = params
    return pipe


def apply_opt_in(pipe: dict) -> dict:
    """Opt-in stages (pipeline ``opt_in``): the value of each entry's environment variable picks one of its
    ``modes``; a mode inserts stage entries after a named stage and / or overrides existing ones. Unset or
    ``default``: nothing changes. Records what was applied in ``pipe["opt_in_applied"]``."""
    def norm(v) -> str:
        v = str(v).strip().lower()                                # YAML reads a bare on / off as a boolean
        return {"true": "on", "false": "off"}.get(v, v)
    applied = {}
    for key, ent in (pipe.get("opt_in") or {}).items():
        val = norm(os.environ.get(str(ent.get("env") or ""), "") or ent.get("default") or "default")
        if val in ("", "default", "off"):
            continue
        modes = {norm(k): v for k, v in (ent.get("modes") or {}).items()}
        if val not in modes:
            raise ValueError("%s=%r: unknown mode (pipeline opt_in.%s.modes: %s)" % (ent.get("env"), val, key,
                                                                                     sorted(modes)))
        mode = modes[val] or {}
        stages = pipe.get("stages") or []
        for ins in mode.get("insert") or []:
            spec = {k: v for k, v in ins.items() if k != "after"}
            spec["params"] = dict(spec.get("params") or {})
            at = next((i for i, st in enumerate(stages) if st.get("name") == ins.get("after")), None)
            if at is None:
                raise ValueError("opt_in.%s: no stage %r to insert after" % (key, ins.get("after")))
            stages.insert(at + 1, spec)
        for st in stages:
            o = (mode.get("override") or {}).get(st.get("name"))
            if o:
                params = dict(st.get("params") or {}, **(o.get("params") or {}))
                st.update({k: v for k, v in o.items() if k != "params"})
                st["params"] = params
        applied[key] = val
    pipe["opt_in_applied"] = applied
    return pipe


class Supervisor:
    def __init__(self, instrument, tracer: Trace, pipe: dict, priors: dict | None, out_dir: str):
        self.inst, self.tr, self.pipe, self.priors, self.out_dir = instrument, tracer, pipe, priors, out_dir
        self.belief = Belief()
        self.images: list[str] = []
        self.final_image: str | None = None
        self.stage_log: list[dict] = []
        self.status: dict[str, str] = {}                          # stage name -> final status
        self.imaging_ref: dict | None = None                      # illumination after S0 (safe imaging fallback)
        rb = pipe.get("run_budget") or {}
        self.max_wall = float(rb.get("max_wall_s", 900))
        self.reserve = float(rb.get("reserve_s", 120))
        self.max_frames = rb.get("max_frames")
        # recovery rule (opt-in, ADR 0015): orientation ended without tilting the stage -> next candidate
        self.recover = dict(pipe.get("recovery", {}).get("s6_no_move") or {})
        env = os.environ.get("EMLOOP_S6_RECOVER", "").strip().lower()
        if env:
            self.recover["enabled"] = env in ("on", "1", "true", "yes")
        if self.recover.get("enabled") and self.max_frames:
            self.max_frames = int(self.max_frames) + int(self.recover.get("extra_frames", 0))
        self.recoveries = 0
        self.hrtem_params = next((dict(s.get("params") or {}) for s in pipe["stages"] if s.get("stage") == "hrtem"), {})

    def run(self, t_start: float | None = None) -> dict:
        t0 = t_start or time.time()
        deadline = t0 + self.max_wall
        self.inst.max_frames = int(self.max_frames) if self.max_frames else None
        self.inst.deadline = deadline
        self.tr.emit("run_start", priors="on" if self.priors is not None else "off", config=self.inst.config.id,
                     stages=[s["name"] for s in self.pipe["stages"]],
                     budget={"max_wall_s": self.max_wall, "max_frames": self.max_frames})
        try:
            for spec in self.pipe["stages"]:
                self._run_stage(spec, deadline)
                if spec.get("name") == self.recover.get("after", "S6_orientation"):
                    self._recover_no_move(spec, deadline, t0)
        except BaseException as ex:                              # never let anything escape (KeyboardInterrupt too)
            self.tr.note("supervisor loop aborted: %r" % ex, tb=traceback.format_exc()[-2000:])
        finally:
            self._finish()
        res = self._result(t0)
        self.tr.emit("run_end", **{k: v for k, v in res.items() if k != "stages"})
        return res

    def _run_stage(self, spec: dict, deadline: float) -> None:
        name, always = spec["name"], bool(spec.get("always"))
        stage, why = resolve(spec.get("stage"), name)
        now = time.time()
        if now > deadline - self.reserve and not always:
            why = "run budget: %.0f s left, reserve %.0f s" % (deadline - now, self.reserve)
            stage, _ = resolve("skip", name)
            stage.reason = why
        missing = [k for k in getattr(stage, "requires", ()) if not (self.belief.has(k) or k in self.belief.notes)]
        missing += [d for d in (self.unmet(r) for r in spec.get("requires") or ()) if d]
        ctx = StageContext(instrument=self.inst, belief=self.belief, eyes={}, solvers={}, tracer=self.tr,
                           priors=self.priors, budget=Budget(max_wall_s=spec.get("max_wall_s")),
                           out_dir=self.out_dir, params=spec.get("params") or {},
                           deadline=None if always else deadline - self.reserve)
        n0, a0 = sum(self.inst.n_frames.values()), self.inst.acq_s
        with self.tr.stage(name, module=spec.get("stage"), resolved=type(stage).__name__) as end:
            ts = time.time()
            if spec.get("mode") == "imaging" and not (missing and not always):
                self._ensure_imaging("before %s" % name)
            # hard stop for vendor calls: non-`always` stages end at the reserve (+ grace for the call in flight)
            self.inst.call_deadline = None if always else deadline - self.reserve + float(
                (self.pipe.get("run_budget") or {}).get("call_grace_s", 15.0))
            if missing and not always:
                res = StageResult("skipped", self.belief, note="requires unmet: %s" % missing)
            else:
                try:
                    res = stage.run(ctx)
                except CameraRefused as ex:
                    res = StageResult("failed", self.belief, note="camera refused: %s" % ex.verdict.reason)
                except Exception as ex:
                    self.tr.note("stage %s raised %r" % (name, ex), tb=traceback.format_exc()[-2000:])
                    res = StageResult("failed", self.belief, note="raised: %r" % ex)
            self.inst.call_deadline = None
            if spec.get("stage") == "reset" and res.status in ("ok", "degraded"):
                self.imaging_ref = self._read_illumination()
            if why and res.status == "skipped" and not res.note:
                res.note = why
            if res.belief is not None:
                self.belief = res.belief
            for p in res.images or []:
                if p and Path(p).is_file():
                    self.images.append(p)
            fin = self.belief.notes.get("final_image")
            if fin and Path(fin).is_file():
                self.final_image = fin
            row = {"stage": name, "status": res.status, "note": res.note, "wall_s": round(time.time() - ts, 2),
                   "frames": sum(self.inst.n_frames.values()) - n0, "acq_s": round(self.inst.acq_s - a0, 2),
                   "criteria": res.criteria}
            if getattr(res, "outcome", None):
                row["outcome"] = res.outcome
            self.stage_log.append(row)
            self.status[name] = res.status
            if spec.get("stage") == "centre" and res.status == "failed":
                self._next_candidate_stub()
            self.tr.belief(self.belief, cause="end of %s" % name)
            end.update(ok=None if res.status == "skipped" else res.status in ("ok", "degraded"), status=res.status, note=res.note,
                       criteria=res.criteria, estimate=self.belief.snapshot(),
                       outcome=getattr(res, "outcome", None) or {})

    def unmet(self, r) -> str | None:
        """One ``requires`` entry of the pipeline (see pipeline.yaml); returns why it is unmet, or None.
        ``{stage: S3_centre, status: [ok, degraded]}``  an earlier stage ended with one of these statuses;
        ``{note: name}`` / ``{note: name, equals: v}``  a belief note is present and truthy / equal to v;
        ``{belief: key, max_sigma: s}``                  a belief estimate exists (with sigma <= s if given);
        a plain string is a belief key or note that must be present."""
        if isinstance(r, str):
            return None if (self.belief.has(r) or r in self.belief.notes) else r
        if "stage" in r:
            want = list(r.get("status") or ["ok", "degraded"])
            got = self.status.get(r["stage"], "not run")
            return None if got in want else "%s %s (needs %s)" % (r["stage"], got, "/".join(want))
        if "note" in r:
            v = self.belief.notes.get(r["note"])
            ok = (v == r["equals"]) if "equals" in r else bool(v)
            return None if ok else "note %s=%r" % (r["note"], v)
        if "belief" in r:
            ms = r.get("max_sigma")
            ok = self.belief.has(r["belief"], ms) if ms is not None else self.belief.has(r["belief"])
            return None if ok else "belief %s%s" % (r["belief"], "" if ms is None else " (sigma <= %g)" % ms)
        return "unknown requires entry %r" % (r,)

    SAFE_ILLUMINATION = ("spot", "c2_aperture", "intensity", "beam_shift")

    def _read_illumination(self) -> dict:
        out = {}
        for c in self.SAFE_ILLUMINATION:
            try:
                out[c] = self.inst.read(c)
            except Exception:
                pass
        return out

    def _ensure_imaging(self, reason: str) -> None:
        """Imaging stages (pipeline ``mode: imaging``) start in a safe imaging state. If diffraction was left behind
        (``restore_imaging`` raised: diffraction mode, beam stop or SA aperture still in, or ``diff_ready`` still
        set) force it: SA aperture, objective aperture and beam stop out, imaging mode, then the illumination S5
        saved for imaging (else the one after S0). Never raises (breaker finding 3)."""
        inst, notes = self.inst, self.belief.notes
        def rd(c):
            try:
                return inst.read(c)
            except Exception:
                return None
        left = [c for c, bad in (("projector_mode", rd("projector_mode") not in (None, "imaging")),
                                 ("beam_stop", rd("beam_stop") == "inserted"),
                                 ("sa_aperture", rd("sa_aperture") == "inserted"),
                                 ("diff_ready", bool(notes.get("diff_ready")))) if bad]
        if not left:
            return
        self.tr.note("supervisor: diffraction state left behind (%s); forcing safe imaging %s" % (left, reason))
        saved = notes.get("s5_saved") or {}
        ref = {c: saved.get(c) for c in self.SAFE_ILLUMINATION if saved.get(c) is not None} or dict(self.imaging_ref or {})
        steps = [("sa_aperture", "retracted"), ("objective_aperture", "retracted"), ("beam_stop", "retracted"),
                 ("projector_mode", "imaging")] + [(c, ref[c]) for c in self.SAFE_ILLUMINATION if c in ref]
        for c, v in steps:
            if c not in inst.config.controls:
                continue
            try:
                cur = rd(c)
                if cur != v and not (isinstance(v, (list, tuple)) and cur is not None and tuple(cur) == tuple(v)):
                    inst.apply(Action(c, tuple(v) if isinstance(v, list) else v, reason="supervisor: safe imaging"))
            except Exception as ex:
                self.tr.note("safe imaging %s failed: %r" % (c, ex))
        notes["diff_ready"] = False

    def _recover_no_move(self, spec: dict, deadline: float, t0: float) -> None:
        """ADR 0015: the orientation stage failed without tilting the stage (too little crystal signal, particle
        lost before the series). The pose is as it was, so the cheapest repair is another particle: drive to a
        queued S2 candidate and repeat the configured stages. Decides from the stage outcome only; no pixels."""
        r = self.recover
        while r.get("enabled") and self.recoveries < int(r.get("max", 1)):
            row = self.stage_log[-1] if self.stage_log else {}
            out = row.get("outcome") or {}
            if row.get("stage") != spec["name"] or row.get("status") != "failed" or int(out.get("moves", 1)) != 0:
                return
            ent, fin = out.get("entry_tilt_deg"), out.get("final_tilt_deg")
            queue = self.belief.notes.get("s2_candidate_queue") or []
            origin = self.belief.notes.get("s2_survey_origin")
            elapsed = time.time() - t0
            why = None
            if not queue or not isinstance(origin, dict):
                why = "no queued candidate"
            elif elapsed > float(r.get("max_elapsed_s", 300.0)):
                why = "%.0f s elapsed > %.0f s" % (elapsed, float(r.get("max_elapsed_s", 300.0)))
            elif ent is not None and fin is not None and float(np.max(np.abs(np.subtract(fin, ent)))) > float(
                    r.get("tilt_tol_deg", 0.5)):
                why = "stage tilt differs from the survey tilt"
            if why:
                self.tr.note("S6 recovery not attempted: %s" % why)
                return
            k = 0
            if str(r.get("prefer", "next")) == "largest":
                # a size S2 does not believe (merged group of detections, size_rank) counts as no size
                k = int(np.argmax([float(c.get("size_nm", 0.0)) * bool(c.get("size_believed", True)) for c in queue]))
            nxt = queue.pop(k)
            self.recoveries += 1
            specs = {s["name"]: s for s in self.pipe["stages"]}
            from emloop.stages import centre as centre_stage
            ctx = StageContext(instrument=self.inst, belief=self.belief, eyes={}, solvers={}, tracer=self.tr,
                               priors=self.priors, budget=Budget(), out_dir=self.out_dir, params={},
                               deadline=deadline - self.reserve)
            self.tr.note("S6 recovery %d: stage not tilted (%s); going to queued candidate" % (
                self.recoveries, row.get("note")), size_nm=float(nxt.get("size_nm", 0.0)),
                x_nm=float(nxt["x_nm"]), y_nm=float(nxt["y_nm"]), left_in_queue=len(queue), elapsed_s=round(elapsed, 1))
            try:
                self._ensure_imaging("before S6 recovery")
                centre_stage.switch_to_candidate(ctx, nxt, origin, (specs.get("S3_centre") or {}).get("params") or {},
                                                 "S6 recovery %d: to queued candidate" % self.recoveries)
            except Exception as ex:
                self.tr.note("S6 recovery aborted: %r" % ex, tb=traceback.format_exc()[-2000:])
                return
            for name in r.get("rerun") or ["S3_centre", spec["name"]]:
                if name in specs:
                    self._run_stage(specs[name], deadline)
                    self.stage_log[-1]["attempt"] = self.recoveries + 1

    def _next_candidate_stub(self) -> None:
        """ADR 0009: when S3 fails on the first candidate, fall back to the next one of S2's queue.
        NOT IMPLEMENTED (stub): S2 stores the queue (belief note ``candidates``) in survey-view coordinates, but the
        stage has since moved to candidate 1 and S3 moved further; going to candidate 2 needs workstream B's stage
        move model (K_stage_to_image, gain prior) and a re-run of S3 -- stage logic, not supervisor logic. Until
        then the stages that require a centred particle are skipped and the run goes to focus + final image."""
        q = self.belief.notes.get("candidates") or []
        if len(q) > 1:
            self.tr.note("S3 failed; %d more candidates queued, but fallback to the next candidate is not "
                         "implemented (supervisor stub)" % (len(q) - 1))

    # ------------------------------------------------------------------------------------------------ guarantees
    def _finish(self) -> None:
        """End state + at least one image. Each step guarded on its own."""
        inst, tr = self.inst, self.tr
        inst.call_deadline = None
        self._ensure_imaging("at the end of the run")
        for c, v in (("projector_mode", "imaging"), ("beam_stop", "retracted"), ("screen", "retracted")):
            try:
                if inst.read(c) != v:
                    inst.apply(Action(c, v, reason="supervisor: end in imaging"))
            except Exception as ex:
                tr.note("end state %s failed: %r" % (c, ex))
        try:
            ish = self.belief.get("imaging_image_shift")
            if ish is not None and tuple(inst.read("image_shift")) != (float(ish[0]), float(ish[1])):
                inst.apply(Action("image_shift", (float(ish[0]), float(ish[1])), reason="supervisor: restore"))
        except Exception as ex:
            tr.note("image shift restore failed: %r" % ex)
        if not self.images:
            self._insurance()
        try:
            hr = float(self.hrtem_params.get("mag", 660000.0))
            end = os.environ.get("EMLOOP_END_MAG", "").strip() or (self.pipe.get("end_state") or {}).get("magnification")
            if end and self.final_image:                         # only after the HRTEM image was written
                hr, why = float(end), "supervisor: end at the configured overview magnification (end_state)"
            else:
                why = "supervisor: end at the HRTEM magnification"
            if abs(inst.read("magnification") - hr) / hr > 0.01:
                inst.apply(Action("magnification", hr, reason=why))
        except Exception as ex:
            tr.note("end magnification failed: %r" % ex)

    def _insurance(self) -> None:
        inst, tr = self.inst, self.tr
        li = getattr(inst, "last_image", None)
        try:
            if li is not None:
                p = Path(self.out_dir) / ("insurance_%s.npy" % li.id)
                np.save(p, np.asarray(li.pixels))
                self.images.append(str(p))
                tr.note("insurance: saved last image frame %s" % li.id)
                return
        except Exception as ex:
            tr.note("insurance save failed: %r" % ex)
        try:                                                   # one safe frame below the atomic regime
            from emloop.stages.common import acquire_safe
            inst.deadline = None
            inst.max_frames = None
            if inst.read("magnification") >= float(inst.config.safety.get("atomic_from_mag", 1e12)):
                inst.apply(Action("magnification", float(self.hrtem_params.get("probe_mag", 150000.0)),
                                  reason="insurance frame below atomic mag"))
            ctx = StageContext(inst, self.belief, {}, {}, tr, None, Budget(), self.out_dir)
            f = acquire_safe(ctx, AcquisitionRequest("ceta", 512, 0.05, purpose="insurance (supervisor)"))
            p = Path(self.out_dir) / ("insurance_%s.npy" % f.id)
            np.save(p, np.asarray(f.pixels))
            self.images.append(str(p))
            return
        except Exception as ex:
            tr.note("insurance frame failed: %r" % ex)
        try:                                                   # last resort, labelled: prevents the scorer crash
            p = Path(self.out_dir) / "placeholder_no_frame.npy"
            np.save(p, np.zeros((1, 1), np.uint16))
            self.images.append(str(p))
            tr.note("PLACEHOLDER image written (no frame could be acquired): not a result")
        except Exception:
            pass

    def _result(self, t0: float) -> dict:
        fin = self.final_image
        pix = self.belief.notes.get("final_pixel_nm")
        imgs = ([fin] if fin else []) + [p for p in self.images if p != fin]
        return {"images": imgs, "final_image": fin, "final_pixel_nm": pix,
                "rule_compliant_image": bool(fin and pix is not None and pix <= 0.2),
                "priors": "on" if self.priors is not None else "off",
                "frames": dict(self.inst.n_frames), "acq_s": round(self.inst.acq_s, 2),
                "wall_s": round(time.time() - t0, 2), "stages": self.stage_log, "trace": str(self.tr.path)}


def run_pipeline(make_instrument, sample: str | None, out_dir: str, pipeline_path: str | None = None) -> dict:
    """Entry used by solution.py. ``make_instrument(config, tracer)`` returns the Instrument. Never raises."""
    t0 = time.time()
    out = Path(out_dir)
    tr = None
    try:
        out.mkdir(parents=True, exist_ok=True)
        tr = Trace(out)
        if tr.rotated:
            tr.note("out_dir reused: the previous run's trace was moved to %s (never appended)" % tr.rotated)
        pipe = load_pipeline(pipeline_path)
        cfg = load_config(CONFIGS / pipe["instrument"])
        inst = make_instrument(cfg, tr)
        priors = load_priors(pipe, sample)
        res = Supervisor(inst, tr, pipe, priors, str(out)).run(t0)
        if isinstance(getattr(inst, "stats", None), dict):
            tr.emit("instrument_stats", **inst.stats)
        return res
    except BaseException as ex:
        if tr is not None:
            tr.note("run_pipeline failed before the supervisor: %r" % ex, tb=traceback.format_exc()[-2000:])
        try:
            p = out / "placeholder_no_frame.npy"
            np.save(p, np.zeros((1, 1), np.uint16))
            return {"images": [str(p)], "error": repr(ex), "rule_compliant_image": False}
        except Exception:
            return {"images": [], "error": repr(ex)}
    finally:
        if tr is not None:
            tr.close()
