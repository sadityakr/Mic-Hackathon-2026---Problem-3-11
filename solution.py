"""Challenge 3.11 entry point: builds the emloop pipeline from configuration and runs it (ADR 0009).

``run(microscope, sample, out_dir)`` wraps the vendor client in the instrument adapter at once (the only holder of
the client from here on) and hands control to the supervisor, which never raises and always returns at least one
written image. The specimen name is used only by the switchable priors (EMLOOP_PRIORS=on|off)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def run(microscope, sample, out_dir):
    try:
        from emloop.supervisor import run_pipeline

        def make_instrument(config, tracer):
            from emloop.instrument.autoscript_tem import AutoScriptInstrument
            return AutoScriptInstrument(microscope, config, tracer)

        return run_pipeline(make_instrument, sample, out_dir)
    except BaseException as ex:                                  # import failure: still never raise, still an image
        import numpy as np
        p = Path(out_dir) / "placeholder_no_frame.npy"
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        np.save(p, np.zeros((1, 1), np.uint16))
        return {"images": [str(p)], "error": repr(ex), "rule_compliant_image": False}
