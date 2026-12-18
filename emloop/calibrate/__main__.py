"""python -m emloop.calibrate --host 127.0.0.1 --port 7524 --out DIR [--only drift,radius_law,...] [--no-prelude]

Connects to the microscope server, runs the calibration procedures (emloop/configs/calibrate.yaml) and writes
DIR/calibration.json, calibration.md, trace.jsonl and the frames. The specimen must be loaded and the beam on."""
from __future__ import annotations

import argparse
import sys

from .procedures import PROCEDURES
from .runner import run_calibration


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m emloop.calibrate", description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7524)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma-separated procedures: %s" % ", ".join(PROCEDURES))
    ap.add_argument("--sample", default=None, help="specimen name for the switchable priors of the prelude stages")
    ap.add_argument("--params", default=None, help="calibration settings (default emloop/configs/calibrate.yaml)")
    ap.add_argument("--no-prelude", action="store_true")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    from emloop.instrument.autoscript_tem import AutoScriptInstrument, connect
    client = connect(a.host, a.port)
    res = run_calibration(lambda cfg, tr: AutoScriptInstrument(client, cfg, tr), a.out,
                          which=[s for s in a.only.split(",") if s] or None, sample=a.sample, params_path=a.params,
                          label=a.label, prelude=not a.no_prelude)
    print(open("%s/calibration.md" % a.out).read())
    return 0 if all(r.get("ok") for r in res.get("results", {}).values()) and not res.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
