"""Offline replay of S2's selection on recorded runs: which candidate does the default ranking take, which one the
size-aware ranking (pipeline ``size_rank``, EMLOOP_S2_SIZE_RANK)? Reads the stored survey frame of each run
directory (``trace.jsonl`` + ``frames/``); no twin, no truth.

    python -m bench311.replay_survey tmp/base/base-official_r0/*_s201

The specimen (for the switchable priors: size hint, object class) is taken from the directory name ``<sample>_s<seed>``.
The defocus the stage had set (facet eye's fringe hint) is the S2 default; a run that re-grabbed with another rung
is replayed with its last survey frame.
"""
from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import numpy as np

from emloop.core.types import Frame, Sampling
from emloop.stages import imaging as im
from emloop.stages import objects, survey
from emloop.supervisor import load_pipeline, load_priors


class _Quiet:
    def note(self, *a, **k):
        pass

    feature = note


def replay(run_dir, pipe=None):
    """(object class name, default ranking, size-aware ranking, recorded "S2 candidates" note) or None."""
    run_dir = Path(run_dir)
    pipe = pipe or load_pipeline()
    s2 = next(s for s in pipe["stages"] if s["stage"] == "survey").get("params") or {}
    frames, notes = [], []
    for line in (run_dir / "trace.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "frame" and str(e.get("purpose", "")).startswith("S2 survey"):
            frames.append(e)
        elif e.get("event") == "note" and e.get("text") == "S2 candidates":
            notes.append(e)
    if not frames:
        return None
    e = frames[-1]
    lam = float(e["sampling"].get("wavelength_nm", 0.0) or 0.00197)
    f = Frame(e["frame_id"], np.load(run_dir / e["stored"])["pixels"], Sampling("image", float(e["sampling"]["pixel"]),
                                                                              wavelength_nm=lam), (0.0, 0.0), "replay")
    sample = re.sub(r"_s\d+$", "", run_dir.name)
    p = dict(survey.DEFAULTS, **s2)
    ctx = types.SimpleNamespace(priors=load_priors(pipe, sample), tracer=_Quiet(), eyes={}, params=s2,
                                belief=types.SimpleNamespace(notes={}),
                                instrument=types.SimpleNamespace(config=types.SimpleNamespace(wavelength_nm=lam)))
    classes = objects.survey_classes(ctx, p)
    p = objects.survey_params(p, classes)
    real, im.defocus_nm = im.defocus_nm, lambda ctx: float(p["defocus_offset_nm"])
    try:
        on = {**survey.SIZE_RANK_DEFAULTS, **(p.get("size_rank") or {}), "enabled": True}
        oc, _, old, _ = objects.detect(ctx, f, classes, dict(p, size_rank={"enabled": False}))
        _, _, new, _ = objects.detect(ctx, f, classes, dict(p, size_rank=on))
    finally:
        im.defocus_nm = real
    return oc.name, old, new, (notes[-1] if notes else None)


def _fmt(c):
    return "(%6.0f, %6.0f) nm  size %5.1f nm  iso %4.0f nm  conf %.2f  n_merged %d  elong %.2f  %s" % (
        c["x_nm"], c["y_nm"], c["size_nm"], c["iso_eff_nm"], c["confidence"], c.get("n_merged", 1),
        c.get("elongation", 1.0), c.get("tier"))


def main(argv=None):
    pipe = load_pipeline()
    for d in (argv if argv is not None else sys.argv[1:]):
        r = replay(d, pipe)
        if r is None:
            print("%s: no survey frame" % d)
            continue
        name, old, new, _ = r
        key = lambda c: (round(c["x_nm"]), round(c["y_nm"]))
        ranks = [key(c) for c in old]
        print("%s  class %s  ranked: default %d, size-aware %d" % (d, name, len(old), len(new)))
        if old:
            print("  default   :", _fmt(old[0]))
        if new:
            k = key(new[0])
            print("  size-aware:", _fmt(new[0]), "| default rank %s%s" % (
                ranks.index(k) + 1 if k in ranks else "-", "  SAME" if old and key(old[0]) == k else "  CHANGED"))


if __name__ == "__main__":
    main()
