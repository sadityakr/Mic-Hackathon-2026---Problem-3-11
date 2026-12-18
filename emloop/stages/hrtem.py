"""S8 HRTEM: one atomic-regime frame at the HRTEM magnification, written to disk (ADR 0009 S8).

Policy: imaging mode, beam stop and screen out, the imaging image shift restored, defocus set so that the true
defocus is Scherzer according to the belief (``defocus_offset_nm``: true defocus = setting + offset; without it the
setting itself is Scherzer, i.e. an unknown height error stays uncorrected), Cs from the latest frame metadata or
the configuration. The guard must be able to verify the dose at the HRTEM mag: if it cannot, a screen-camera probe
is taken at ``probe_mag`` (same illumination, rate scaled by mag^-2) before switching. One final frame only."""
from __future__ import annotations

from dataclasses import replace

import time
from pathlib import Path

import numpy as np

from emloop.core.interfaces import CameraRefused, StageContext, StageResult
from emloop.core.types import AcquisitionRequest, Action

from .common import acquire_safe, probe_request, scherzer_nm

DEFAULTS = {"mag": 660000.0, "size_px": 512, "exposure_s": 0.5, "probe_mag": 150000.0, "detector": "ceta",
            # vendor frame combining: splits exposure_s into frames (the dose stays exposure_s)
            "frames_combined": 1,
            # separate final frames, summed into the saved image (more dose than the 10 s camera limit); each is a
            # final atomic frame, so the instrument's safety.max_final_frames must allow them. >1 only in the showcase
            "final_frames": 1,
            "insurance": True, "insurance_size_px": 512, "insurance_exposure_s": 0.05,
            # last-moment re-centre at <= 320 kx after the Scherzer step (the particle walks 5-15 nm after S7):
            "recentre": True, "recentre_max_mag": 400000.0, "recentre_tol_nm": 4.0, "recentre_window_nm": 30.0,
            "recentre_max_moves": 2}


def recentre(ctx, P) -> dict | None:
    """Re-centre at the current (<= recentre_max_mag) magnification with workstream B's particle locator and
    centring solver, at the Scherzer setting (stage x/y moves do not change defocus). Returns a summary or None
    when not applicable (no centred particle in the belief, mag too high, or B's modules absent)."""
    inst, tr, b = ctx.instrument, ctx.tracer, ctx.belief
    if not P["recentre"] or not b.has("particle_offset_nm"):
        return None
    mag = float(inst.read("magnification"))
    if mag > float(P["recentre_max_mag"]) or mag >= float(inst.config.safety.get("atomic_from_mag", 1e12)):
        return None
    try:
        from emloop.core.interfaces import Cost
        from emloop.solvers import centring
        from . import imaging as im
        from .centre import locate
    except Exception as ex:                                       # image-loop modules not installed
        tr.note("S8 re-centre unavailable: %r" % ex)
        return None
    K = im.K_stage_to_image(inst.config)
    g, _ = im.gain_prior(inst.config)
    cost, out = Cost(), {"moves": 0, "offsets_nm": [], "ok": False}
    for k in range(int(P["recentre_max_moves"]) + 1):
        f = im.grab(ctx, cost, "S8 re-centre %g x" % mag, int(P["insurance_size_px"]))
        o, s, valid, q = locate(ctx, f, (0.0, 0.0), 2 * float(P["recentre_window_nm"]))
        tr.estimate("particle_offset_nm", o.tolist(), s, valid=valid, mag=mag, purpose="S8 re-centre", **q)
        if not valid:
            out["reason"] = "particle-offset eye invalid"
            break
        out["offsets_nm"].append([float(o[0]), float(o[1])])
        if np.hypot(*o) <= float(P["recentre_tol_nm"]):
            out["ok"] = True
            break
        if k == int(P["recentre_max_moves"]):
            break
        im.move_stage_nm(ctx, centring.stage_move_for_offset(o, K, gain=g), "S8: re-centre before 660 kx")
        out["moves"] += 1
    if out["offsets_nm"]:
        b.set("particle_offset_nm", out["offsets_nm"][-1], [s ** 2] * 2, cause="S8 re-centre")
    return out


def save_image(out_dir: str, frame, label: str) -> str:
    p = Path(out_dir) / ("%s_%s_%d.npy" % (label, frame.id, int(time.time() * 1000)))
    np.save(p, np.asarray(frame.pixels))
    return str(p)


class HrtemStage:
    name = "S8_hrtem"
    requires: frozenset = frozenset()
    provides = frozenset({"final_image"})

    def run(self, ctx: StageContext) -> StageResult:
        P = dict(DEFAULTS, **(ctx.params or {}))
        inst, tr, b = ctx.instrument, ctx.tracer, ctx.belief
        images: list[str] = []
        for c, v in (("projector_mode", "imaging"), ("beam_stop", "retracted"), ("screen", "retracted")):
            if inst.read(c) != v:
                inst.apply(Action(c, v, reason="S8: imaging state"))
        ish = b.get("imaging_image_shift")
        if ish is not None and tuple(np.round(inst.read("image_shift"), 12)) != tuple(np.round(ish, 12)):
            inst.apply(Action("image_shift", (float(ish[0]), float(ish[1])), reason="S8: restore imaging image shift"))
        # ---- defocus: Scherzer for the true defocus as far as the belief knows it
        li = getattr(inst, "last_image", None)
        cs_nm = b.notes.get("cs_nm") or (li.sampling.optics.get("cs_nm") if li is not None else None)
        cs_src = "metadata" if cs_nm else "config"
        if not cs_nm:
            cs = inst.config.optics.get("cs_mm", {})
            cs_nm = float(cs.get("value", 1.2) if isinstance(cs, dict) else cs) * 1e6
        fac = inst.config.optics.get("scherzer_factor", {})
        fac = float(fac.get("value", -1.2) if isinstance(fac, dict) else fac)
        sch = scherzer_nm(cs_nm, inst.config.wavelength_nm, fac)
        off = b.get("defocus_offset_nm")
        setting_nm = sch - (float(off[0]) if off is not None else 0.0)
        tr.estimate("scherzer_nm", sch, None, cs_nm=cs_nm, cs_source=cs_src)
        tr.estimate("defocus_setting_nm", setting_nm, float(b.sigma("defocus_offset_nm")[0]) if off is not None else None,
                    defocus_offset_known=off is not None)
        inst.apply(Action("defocus", setting_nm * 1e-9, reason="S8: Scherzer (offset %s)" %
                          ("from belief" if off is not None else "unknown, uncorrected")))
        final = AcquisitionRequest(P["detector"], int(P["size_px"]), float(P["exposure_s"]),
                                   frames_combined=int(P["frames_combined"]), purpose="HRTEM final", final=True)
        # ---- insurance: an image frame must exist before the expensive final one
        if P["insurance"] and getattr(inst, "last_image", None) is None:
            try:
                if inst.read("magnification") >= float(inst.config.safety.get("atomic_from_mag", 1e12)):
                    inst.apply(Action("magnification", float(P["probe_mag"]), reason="S8: insurance below atomic mag"))
                f = acquire_safe(ctx, AcquisitionRequest(P["detector"], int(P["insurance_size_px"]),
                                                         float(P["insurance_exposure_s"]), purpose="insurance image"))
                images.append(save_image(ctx.out_dir, f, "insurance"))
            except CameraRefused as ex:
                tr.note("insurance image refused: %s" % ex.verdict.reason)
        # ---- dose verifiable at the HRTEM mag? else probe below it with the same illumination (at the current
        # mag when it is below the atomic regime, so the re-centre that follows is the last step before the switch)
        hr_mag = float(P["mag"])
        atomic = float(inst.config.safety.get("atomic_from_mag", 1e12))
        preview = getattr(inst, "preview", None)
        if preview is not None:
            v = preview(final, mag=hr_mag)
            if not v.allowed and v.rule == "dose_unverified":
                if inst.read("magnification") >= atomic:
                    inst.apply(Action("magnification", float(P["probe_mag"]), reason="S8: dose probe below atomic mag"))
                inst.acquire(probe_request(ctx, "dose probe for HRTEM"))
        # ---- last-moment re-centre (B's locator + centring solver), then switch without looking (E5)
        rc = None
        try:
            rc = recentre(ctx, P)
        except CameraRefused as ex:
            tr.note("S8 re-centre refused: %s" % ex.verdict.reason)
        if rc is not None:
            tr.note("S8 re-centre", **rc)
        inst.apply(Action("magnification", hr_mag, reason="S8: HRTEM magnification"))
        try:
            f = acquire_safe(ctx, final)
        except CameraRefused as ex:
            tr.note("HRTEM frame refused: %s" % ex.verdict.reason)
            return StageResult("failed", b, images=images, note="final refused: %s" % ex.verdict.rule)
        n_final = max(1, int(P["final_frames"]))
        if n_final > 1:                                  # showcase: sum more final frames (each through the guard)
            acc, taken = np.asarray(f.pixels, np.float64).copy(), 1
            for _ in range(n_final - 1):
                try:
                    g = acquire_safe(ctx, final)
                except CameraRefused as ex:
                    tr.note("extra final frame refused: %s" % ex.verdict.reason)
                    break
                acc += np.asarray(g.pixels, np.float64)
                taken += 1
            tr.note("S8 final frames summed", frames=taken, exposure_s=float(P["exposure_s"]) * taken)
            f = replace(f, pixels=acc)
        path = save_image(ctx.out_dir, f, "hrtem")
        images.append(path)
        b.notes["final_image"] = path
        b.notes["final_pixel_nm"] = f.sampling.pixel
        ok = f.sampling.pixel <= 0.2
        return StageResult("ok", b, images=images,
                           criteria={"pixel_nm<=0.2": (f.sampling.pixel, 0.2, ok)},
                           note="final %s, pixel %.4g nm" % (Path(path).name, f.sampling.pixel))


STAGE_CLASS = HrtemStage
