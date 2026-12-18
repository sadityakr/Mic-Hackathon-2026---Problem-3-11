"""S0 reset: undo state carried over from a previous run (ADR 0009 S0; recon section 4; physicist amendment 10).

prepare() leaves stage z, objective defocus, beam tilt, image shift, magnification (and camera length) as the
previous run set them. Reset them to the configured neutral values, put the column in imaging mode with the beam
stop and screen out, check the apertures, and record before/after readback. No frames."""
from __future__ import annotations

import time

from emloop.core.interfaces import StageContext, StageResult
from emloop.core.types import Action

DEFAULTS = {
    "magnification": 9500.0,          # low magnification: a first frame here is meso and cheap
    "stage_z": 0.0,                   # makes the documented 15-45 um height prior valid regardless of carry-over
    "defocus": 0.0,
    "beam_tilt": (0.0, 0.0),
    "beam_shift": (0.0, 0.0),
    "image_shift": (0.0, 0.0),
    "condenser_stigmator": (0.0, 0.0),
    "spot": 3,                        # wide-beam imaging neutral (matches prepare() / edmore_talos_300kv)
    "intensity": 0.75,                # wide-beam imaging neutral (matches prepare() / edmore_talos_300kv)
    "c2_aperture": 150,               # um, wide-beam imaging neutral (matches prepare() / edmore_talos_300kv)
    "camera_length": 0.33,            # m, physicist rule 300-380 mm; set only in diffraction mode (vendor API:
                                      # "Camera length is only available in diffraction mode"), else left to S5
    "projector_mode": "imaging",
    "beam_stop": "retracted",
    "screen": "retracted",
    "objective_aperture": "retracted",   # a beam-tilt or focus measurement must not be cut by an off-centre aperture
    "sa_aperture": "retracted",
}
ORDER = [
    "projector_mode", "beam_stop", "screen",
    "spot", "c2_aperture", "magnification",
    "intensity", "condenser_stigmator",
    "stage_z", "defocus", "beam_tilt", "beam_shift", "image_shift",
    "camera_length", "objective_aperture", "sa_aperture",
]
OPTIONAL_CONTROLS = frozenset({"beam_shift", "condenser_stigmator", "spot", "intensity", "c2_aperture"})
RECORD_ONLY = ["stage_alpha", "stage_beta", "stage_x", "stage_y"]


def after_mode(inst) -> str:
    try:
        return inst.read("projector_mode")
    except Exception:
        return "imaging"


def read_all(inst) -> dict:
    out, mode = {}, after_mode(inst)
    for c in ORDER + RECORD_ONLY:
        if c == "camera_length" and mode != "diffraction":
            out[c] = "n/a (imaging mode)"
            continue
        try:
            out[c] = inst.read(c)
        except Exception as ex:
            out[c] = "error: %r" % ex
    return out


class ResetStage:
    name = "S0_reset"
    requires: frozenset = frozenset()
    provides = frozenset({"imaging_image_shift", "reset_done"})

    def run(self, ctx: StageContext) -> StageResult:
        inst, tr = ctx.instrument, ctx.tracer
        targets = dict(DEFAULTS, **{k: v for k, v in (ctx.params or {}).items() if k in DEFAULTS})
        before = read_all(inst)
        tr.readback(before, what="before reset")
        failed = []
        skipped = []
        controls = getattr(getattr(inst, "config", None), "controls", None)
        for c in ORDER:
            tgt = targets[c]
            if controls is not None and c not in controls:
                skipped.append(c)
                continue
            if c == "camera_length" and after_mode(inst) != "diffraction":
                skipped.append(c)                            # not settable in imaging: the diffraction stage sets it
                continue
            cur = before.get(c)
            if c in OPTIONAL_CONTROLS and isinstance(cur, str) and cur.startswith("error:"):
                skipped.append(c)                            # minimal fake / instrument lacking this attribute
                tr.note("reset skipped unsupported control %s (%s)" % (c, cur))
                continue
            try:
                if isinstance(tgt, (tuple, list)):
                    tgt = (float(tgt[0]), float(tgt[1]))
                if cur == tgt:
                    continue
                inst.apply(Action(c, tgt, "absolute", reason="S0 reset carry-over"))
            except Exception as ex:                          # a control the instrument lacks: record, continue
                failed.append(c)
                tr.note("reset failed for %s: %r" % (c, ex))
        after = read_all(inst)
        tr.readback(after, what="after reset", not_applicable=skipped)
        b = ctx.belief
        ish = after.get("image_shift")
        b.set("imaging_image_shift", ish if isinstance(ish, tuple) else (0.0, 0.0), [0.0, 0.0], cause="S0 reset")
        b.notes["reset_done"] = True
        b.notes["start_tilt_rad"] = (after.get("stage_alpha"), after.get("stage_beta"))
        b.notes["reset_t"] = time.time()
        status = "ok" if not failed else "degraded"
        return StageResult(status, b, criteria={"controls_reset": (len(ORDER) - len(failed), len(ORDER),
                                                                   not failed)},
                           note="failed: %s" % failed if failed else "")


STAGE_CLASS = ResetStage
