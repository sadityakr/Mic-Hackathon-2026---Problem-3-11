"""Run the calibration tool (emloop.calibrate) against a twin that this harness starts, prepares and stops.

    python -m bench311.slot python -m bench311.calibrate --sample MgO_small_cubes --seed 201 --out <dir> [--only ...]

Harness only: the official prepare(m, sample, seed) loads the specimen and randomises the column exactly as for a
benchmark run; what it returns (ground truth) is discarded here and nothing of it reaches the tool. Seeds are limited
to the tuning seeds. The tool itself (emloop/calibrate/) knows nothing of the twin."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT / "MLM3_Challenges"))
sys.path.insert(0, str(WT))

from bench311 import twin as btwin  # noqa: E402

TUNING_SEEDS = (201, 202, 203)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench311.calibrate", description=__doc__.split("\n")[0])
    ap.add_argument("--sample", required=True)
    ap.add_argument("--seed", type=int, required=True, choices=TUNING_SEEDS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--params", default=None)
    ap.add_argument("--route", default="tilt_index", help="orientation route whose pre-stages and probe settings are used")
    ap.add_argument("--no-prelude", action="store_true")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.route:
        os.environ["EMLOOP_ORIENTATION"] = a.route
    btwin.restart(out / "twin.log")                              # a fresh twin: no state of an earlier run
    try:
        from mlm3 import zone_axis as za
        m = btwin.connect()
        t0 = time.time()
        za.prepare(m, a.sample, a.seed)                          # return value (truth) deliberately unused
        print("prepared %s seed %d in %.0f s" % (a.sample, a.seed, time.time() - t0), flush=True)
        from emloop.calibrate import run_calibration
        from emloop.instrument.autoscript_tem import AutoScriptInstrument
        res = run_calibration(lambda cfg, tr: AutoScriptInstrument(m, cfg, tr), str(out),
                              which=[s for s in a.only.split(",") if s] or None, sample=a.sample, params_path=a.params,
                              label=a.label or "%s seed %d" % (a.sample, a.seed), prelude=not a.no_prelude)
        print((out / "calibration.md").read_text(), flush=True)
        return 0 if not res.get("error") else 1
    finally:
        btwin.stop()


if __name__ == "__main__":
    sys.exit(main())
