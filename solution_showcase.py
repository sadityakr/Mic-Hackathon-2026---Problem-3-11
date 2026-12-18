"""Showcase entry point: the same run as solution.py, ending with an HRTEM image a microscopist would accept.

``run(microscope, sample, out_dir)`` has the signature of solution.py and runs the same emloop pipeline
(emloop/configs/pipeline.yaml, read at run time, so it follows every change to the scored pipeline) with only the
end changed (ADR 0015):
  * S7b_obj_stig (opt-in stage): objective stigmation from the Thon rings of the carbon film, through the vendor
    objective stigmator, before the final image (the scored pipeline never touches the objective stigmator);
  * the run's frame budget +40 for S7b's frames;
  * S8_hrtem: the final image summed from SHOWCASE_FRAMES separate frames of SHOWCASE_EXPOSURE_S each (default
    6 x 10 s; the camera allows 10 s per frame, and vendor frame combining only splits one exposure) instead of one
    0.5 s frame, so the particle is visible above the shot noise; the guard's final-frame budget is raised to match
    in a copy of the instrument configuration written to the run folder.
Use it for demonstrations and videos (`python -m bench311.live --solution solution_showcase.py --record`); it scores
on the official scorer like solution.py, a little lower through the extra wall time. solution.py stays the entry
point for benchmarks and the hand-in."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

EXPOSURE_S = float(os.environ.get("SHOWCASE_EXPOSURE_S", "10"))       # camera limit: 10 s per frame
FRAMES = int(os.environ.get("SHOWCASE_FRAMES", "6"))                  # separate final frames, summed (6 x 10 s)
OBJ_STIG = os.environ.get("SHOWCASE_OBJ_STIG", "on").strip().lower() != "off"
EXTRA_FRAMES = 40                                                   # S7b takes up to ~30 frames (3 per measurement)

OBJ_STIG_STAGE = {"name": "S7b_obj_stig", "stage": "obj_stig", "mode": "imaging",
                  "requires": [{"stage": "S3_centre", "status": ["ok", "degraded"]}]}


def showcase_pipeline(out_dir) -> Path:
    """pipeline.yaml with the showcase end, written into out_dir (so the run records exactly what it ran)."""
    import yaml
    from emloop.supervisor import CONFIGS

    pipe = yaml.safe_load((CONFIGS / "pipeline.yaml").read_text())
    stages = pipe["stages"]
    i8 = next(i for i, s in enumerate(stages) if s.get("stage") == "hrtem")
    s8 = dict(stages[i8])
    s8["params"] = dict(s8.get("params") or {}, exposure_s=EXPOSURE_S, final_frames=FRAMES)
    stages[i8] = s8
    if OBJ_STIG:
        stages.insert(i8, dict(OBJ_STIG_STAGE))
        for rb in [pipe.get("run_budget")] + [r.get("run_budget") for r in (pipe.get("orientation_routes") or {}).values()]:
            if isinstance(rb, dict) and "max_frames" in rb:
                rb["max_frames"] = int(rb["max_frames"]) + EXTRA_FRAMES
    # the instrument configuration with room for FRAMES final frames (the guard's final-frame budget), written next to
    # the pipeline; everything else in it unchanged
    inst = yaml.safe_load((CONFIGS / pipe["instrument"]).read_text())
    inst.setdefault("safety", {})["max_final_frames"] = max(int(inst["safety"].get("max_final_frames", 1)), FRAMES)
    ip = Path(out_dir) / "instrument_showcase.yaml"
    ip.parent.mkdir(parents=True, exist_ok=True)
    ip.write_text(yaml.safe_dump(inst, sort_keys=False))
    pipe["instrument"] = str(ip)
    pipe["specimen_priors"] = str(CONFIGS / pipe["specimen_priors"])
    p = Path(out_dir) / "pipeline_showcase.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(pipe, sort_keys=False))
    return p


def run(microscope, sample, out_dir):
    try:
        from emloop.supervisor import run_pipeline

        def make_instrument(config, tracer):
            from emloop.instrument.autoscript_tem import AutoScriptInstrument
            return AutoScriptInstrument(microscope, config, tracer)

        return run_pipeline(make_instrument, sample, out_dir, pipeline_path=str(showcase_pipeline(out_dir)))
    except BaseException as ex:                                  # never raise, always an image (as solution.py)
        import numpy as np
        p = Path(out_dir) / "placeholder_no_frame.npy"
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        np.save(p, np.zeros((1, 1), np.uint16))
        return {"images": [str(p)], "error": repr(ex), "rule_compliant_image": False}
