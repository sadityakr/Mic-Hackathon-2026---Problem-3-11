"""Calibration procedures: each measures one instrument response through the adapter and returns a result dict.

Policy only. Frames are interpreted by the existing eyes (beam disc / beam shape, direct beam, image shift), numbers
are fitted by ``emloop.solvers.calibration``; the probe and diffraction helpers of the stages are reused
(``BayesRockStage`` for the condensed probe, ``DiffOriginStage`` for the transmitted beam), so a calibration sees
the instrument the way the route does. Every frame goes through the camera guard: condensed-beam and diffraction
frames are taken on the screen camera only, logged-camera frames only with the wide illumination as found.

Result dict of a procedure: ``ok``, ``quantity``, ``value``, ``sigma``, ``unit``, ``n``, ``settings``, ``method``,
``data`` (the rows the fit used), ``note``.

Frames of reference: disc positions and transmitted-beam positions are in the detector frame with y UP (the eyes'
convention); the image-shift eye reports scene displacements with y DOWN (pixel rows) and is converted here
(``scene_to_y_up``; tests/emloop/test_calibrate.py checks both conventions against synthetic frames).
"""
from __future__ import annotations

import math
import time

import numpy as np

from emloop.core.interfaces import Cost
from emloop.core.types import Action
from emloop.eyes import beam_shape as shape_eye
from emloop.eyes.direct_beam import DirectBeamEye
from emloop.eyes.image_shift import ImageShiftEye
from emloop.solvers import calibration as cal
from emloop.stages import bayes_rock as br
from emloop.stages import diff_origin as do
from emloop.stages import imaging as im
from emloop.stages import tilt_index as tix


# --------------------------------------------------------------------------------------------- small helpers
def cross_steps(sizes) -> list:
    """(+s, 0), (-s, 0), (0, +s), (0, -s) for every size."""
    out = []
    for s in sizes:
        s = float(s)
        out += [(s, 0.0), (-s, 0.0), (0.0, s), (0.0, -s)]
    return out


def scene_to_y_up(v) -> np.ndarray:
    """Image-shift eye (x right, y down the pixel rows) -> detector frame with y up."""
    v = np.asarray(v, float)
    return np.array([v[0], -v[1]])


def _lst(a):
    return np.asarray(a, float).tolist()


def _set(ctx, control, value, why):
    return ctx.instrument.apply(Action(control, value, reason=why))


def _pair(v, scale=1.0):
    return (float(v[0]) * scale, float(v[1]) * scale)


def _fit_json(fit: dict) -> dict:
    return {k: (_lst(v) if isinstance(v, np.ndarray) else v) for k, v in fit.items() if k != "cov_M"}


def _similarity_sigma(fit, n_draw=3000, seed=0) -> dict:
    """Gain / rotation of a fitted 2x2 response with uncertainties sampled from its covariance."""
    sim = cal.similarity(fit["M"])
    cov = np.asarray(fit["cov_M"], float)
    if not np.isfinite(cov).all():
        return dict(sim, sigma_gain=math.nan, sigma_rot_deg=math.nan)
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(np.asarray(fit["M"], float).ravel(), cov, size=int(n_draw)).reshape(-1, 2, 2)
    s = [cal.similarity(d) for d in draws]
    rot = [(x["rot_deg"] - sim["rot_deg"] + 180.0) % 360.0 - 180.0 for x in s]
    return dict(sim, sigma_gain=float(np.std([x["gain"] for x in s])), sigma_rot_deg=float(np.std(rot)))


class ProbeRig(br.BayesRockStage):
    """The condensed-probe helpers of the beam-rocking / tilt_index stages (disc and shape frames on the screen
    camera, stigmation, placement by beam shift) with the route's parameters, outside a stage run."""

    def __init__(self, ctx, route_params=None, **overrides):
        base = dict(br.DEFAULTS)
        base.update(tix.DEFAULTS)
        self.P = dict(base, **(route_params or {}))
        self.P.update(overrides)
        self._begin(ctx)                                          # saves the controls as found
        self.place_mag = float(self.P["place_mag"])
        self.Ic = self.k = None                                   # radius law measured in this run
        self.law = None

    def restore(self, ctx, why):
        self._restore(ctx, why)


class OriginRig(do.DiffOriginStage):
    """The transmitted-beam observation of the origin stage (exposure adapted, direct-beam eye), outside a run."""

    def __init__(self, ctx, params=None):
        self.P = dict(do.DEFAULTS, **(params or {}))
        self.P["eye"] = dict(do.DEFAULTS["eye"], **(self.P.get("eye") or {}))
        self.cost = Cost()
        self.eye = DirectBeamEye(**self.P["eye"])
        self.exposure = float(self.P["exposure_s"])
        self.changed = set()

    def enter(self, ctx, illumination):
        """Measuring illumination, beam stop out, diffraction. Returns the controls as found."""
        inst = ctx.instrument
        saved = {c: self._read(ctx, c) for c in do.SAVE if c in inst.config.controls}
        for c in do.ILLUMINATION_ORDER:
            v = (illumination or {}).get(c)
            if v is not None and c in inst.config.controls and saved.get(c) != v:
                _set(ctx, c, v, "calibrate: measuring illumination")
                self.changed.add(c)
        if saved.get("beam_stop") == "inserted":
            _set(ctx, "beam_stop", "retracted", "calibrate: transmitted beam must be visible")
            self.changed.add("beam_stop")
        if saved.get("projector_mode") != "diffraction":
            _set(ctx, "projector_mode", "diffraction", "calibrate: diffraction")
            self.changed.add("projector_mode")
        return saved

    def leave(self, ctx, saved):
        why = "calibrate: restore"
        if "projector_mode" in self.changed:
            _set(ctx, "projector_mode", saved.get("projector_mode") or "imaging", why)
        for c in ("image_shift", "beam_tilt"):
            v = saved.get(c)
            if v is not None:
                cur = self._read(ctx, c)
                if cur is None or _pair(cur) != _pair(v):
                    _set(ctx, c, _pair(v), why)
        for c in ("beam_stop",) + tuple(reversed(do.ILLUMINATION_ORDER)):
            if c in self.changed and saved.get(c) is not None:
                _set(ctx, c, saved[c], why)
        self.changed = set()
        ctx.belief.notes["diff_ready"] = False


# --------------------------------------------------------------------------------------------- 5. drift after a tilt
def measure_drift(ctx, P, shared) -> dict:
    """Scene position against time after a stage-tilt step (logged camera, wide illumination as found)."""
    inst, tr = ctx.instrument, ctx.tracer
    cost = Cost()
    eye = ImageShiftEye(**dict(P.get("eye") or {}))
    mag0, d0 = float(inst.read("magnification")), im.defocus_nm(ctx)
    a0 = float(inst.read("stage_alpha"))
    step = math.radians(float(P["step_deg"])) * (-1.0 if a0 > 0 else 1.0)
    why = "calibrate drift"
    series = []
    try:
        im.set_mag(ctx, float(P["mag"]), why)
        im.set_defocus_nm(ctx, d0 + float(P["defocus_offset_nm"]), why + ": contrast offset")
        first = -1 if float(P.get("baseline_s") or 0.0) > 0 else 0
        for k in range(first, int(P["steps"])):                   # k = -1: no step (what drifts before the tilt)
            target = a0 if k < 0 else (a0 + step if k % 2 == 0 else a0)
            if k >= 0:
                _set(ctx, "stage_alpha", float(target), "%s: tilt step %d" % (why, k))
            t_move = time.time()
            rb = float(inst.read("stage_alpha"))
            frames = []
            while True:
                t_f = time.time()
                frames.append(im.grab(ctx, cost, "%s series %d" % (why, k), int(P["size_px"])))
                if time.time() - t_move >= float(P["baseline_s"] if k < 0 else P["duration_s"]):
                    break
                time.sleep(max(0.0, float(P["interval_s"]) - (time.time() - t_f)))
            px, n = float(frames[0].sampling.pixel), int(np.asarray(frames[0].pixels).shape[-1])
            feats = eye.observe([f.view() for f in frames], hints={
                "field_radius_frac": float(P["field_radius_frac"]), "max_shift_nm": float(P["max_shift_frac"]) * n * px})
            t = [0.5 * (f.t_acquire[0] + f.t_acquire[1]) - t_move for f in frames]
            pos = [[0.0, 0.0]] + [(_lst(scene_to_y_up(ft.value)) if ft.valid else [math.nan, math.nan]) for ft in feats]
            sig = [float(np.max(ft.sigma)) for ft in feats if ft.valid]
            fit = cal.fit_drift_decay(t, pos)
            row = {"step": k, "baseline": k < 0, "alpha_from_deg": math.degrees(a0 if (k < 0 or k % 2 == 0) else a0 + step),
                   "alpha_to_deg": math.degrees(target), "alpha_readback_deg": math.degrees(rb),
                   "n_frames": len(frames), "n_valid": 1 + len(sig), "pixel_nm": px,
                   "eye_sigma_nm": float(np.median(sig)) if sig else math.nan, "t_s": t, "pos_nm": pos, "fit": fit}
            series.append(row)
            tr.estimate("calibrate_drift_series", {k_: v for k_, v in fit.items()}, None, step=k,
                        t_s=t, pos_nm=pos, alpha_to_deg=row["alpha_to_deg"])
    finally:
        try:
            if abs(float(inst.read("stage_alpha")) - a0) > 1e-5:
                _set(ctx, "stage_alpha", a0, why + ": tilt as found")
        finally:
            im.set_defocus_nm(ctx, d0, why + ": restore defocus")
            im.set_mag(ctx, mag0, why + ": restore magnification")
    base = [s for s in series if s["baseline"]]
    series = [s for s in series if not s["baseline"]]
    good = [s for s in series if s["fit"]["constrained"]]
    taus = [s["fit"]["tau_s"] for s in good]
    if good:
        lo, hi = min(s["fit"]["tau_lo_s"] for s in good), max(s["fit"]["tau_hi_s"] for s in good)
        value, sigma = float(np.mean(taus)), float(max(0.5 * (hi - lo), np.std(taus)))
        note = "decay time constrained in %d of %d series" % (len(good), len(series))
    else:
        value = sigma = None
        note = "decay time NOT constrained: " + "; ".join(
            "series %d: %s (travel %.1f nm, residual %.2f nm, tau interval %.0f-%s s)" % (
                s["step"], s["fit"]["verdict"], s["fit"]["travel_nm"], s["fit"]["rms_decay_nm"], s["fit"]["tau_lo_s"],
                "inf" if not math.isfinite(s["fit"]["tau_hi_s"]) else "%.0f" % s["fit"]["tau_hi_s"]) for s in series)
    return {"ok": bool(series), "quantity": "drift_decay_s", "value": value, "sigma": sigma, "unit": "s",
            "n": len(good), "method": "scene registration against the first frame after a stage-tilt step; "
            "p(t) = p_inf + a exp(-t/tau) against constant velocity and no motion",
            "settings": {"mag": float(P["mag"]), "step_deg": float(P["step_deg"]), "duration_s": float(P["duration_s"]),
                         "detector": "ceta", "size_px": int(P["size_px"])},
            "data": {"series": series, "baseline": base}, "note": note + (
                "; before the tilt: %.2f nm/s over %.0f s" % (float(np.hypot(*base[0]["fit"].get("v_linear_nm_s", [math.nan] * 2))),
                                                              base[0]["fit"]["span_s"]) if base else "")}


# --------------------------------------------------------------------------------------------- 4. radius law
def _scan(ctx, rig, settings, purpose):
    rows = []
    for I in settings:
        rig._set(ctx, "intensity", float(I), "calibrate radius law: scan")
        f = rig._flucam(ctx, purpose, rig.P["disc_exposure_s"])
        px = float(f.sampling.pixel)
        sh = shape_eye.observe_shape(f.pixels, px)
        ctx.tracer.estimate("beam_shape", {"a_nm": sh["a_nm"], "b_nm": sh["b_nm"], "ellipticity": list(sh["ellipticity"]),
                                           "radius_nm": sh["radius_nm"], "centre_nm": list(sh["centre_nm"])}, None,
                            valid=sh["valid"], frame_id=f.id, eye="beam_shape@%s" % shape_eye.VERSION, intensity=float(I),
                            pixel_nm=px)
        rows.append({"intensity": float(I), "radius_nm": float(sh["radius_nm"]), "a_nm": float(sh["a_nm"]),
                     "b_nm": float(sh["b_nm"]), "valid": bool(sh["valid"]), "centre_nm": _lst(sh["centre_nm"]),
                     "pixel_nm": px})
    return rows


def _law_fit(rows):
    return cal.fit_radius_law([r["intensity"] for r in rows], [r["radius_nm"] for r in rows], [r["valid"] for r in rows])


def _law_fit_linear(rows):
    return cal.fit_radius_law_linear([r["intensity"] for r in rows], [r["radius_nm"] for r in rows],
                                     [r["valid"] for r in rows])


def measure_radius_law(ctx, P, shared) -> dict:
    """Illuminated radius against the condenser setting for one spot / C2 aperture (imaging, screen camera)."""
    inst, tr = ctx.instrument, ctx.tracer
    rig = shared.get("probe_rig") or ProbeRig(ctx, shared.get("route_params"))
    shared["probe_rig"] = rig
    rig.P.update(spot=int(P["spot"]), c2_aperture_um=float(P["c2_aperture_um"]))
    lo, hi, st = (float(v) for v in P["coarse_intensities"])
    grid = np.arange(lo, hi + 0.5 * st, st)
    why = "calibrate radius law"
    # coarse: where is the crossover (nothing taken from the configuration)
    rig.intensity = float(grid[len(grid) // 2])
    rig._condensed(ctx, why + ": condensed illumination")
    coarse_rows, coarse = [], {"ok": False}
    for mag in P["coarse_mags"]:                                  # the first field in which the scan can be fitted
        rig._set(ctx, "magnification", float(mag), why + ": coarse search field")
        coarse_rows = _scan(ctx, rig, grid, "calibrate radius coarse scan")
        coarse = _law_fit(coarse_rows)
        if coarse["ok"]:
            break
    if coarse["ok"]:
        Ic0, how = coarse["Ic"], "coarse fit"
    else:
        fin = [r for r in coarse_rows if math.isfinite(r["a_nm"]) and r["a_nm"] > 0]
        if not fin:
            raise br.RouteError("coarse scan: no beam seen at any setting")
        Ic0, how = min(fin, key=lambda r: max(r["a_nm"], r["b_nm"]))["intensity"], "smallest beam of the coarse scan"
    tr.estimate("calibrate_crossover_coarse", Ic0, coarse.get("sigma_Ic"), how=how, fit=coarse)
    # centre the disc, null the astigmatism (measured responses)
    rig.intensity = float(Ic0 + float(P["centre_offset"]))
    rig._set(ctx, "intensity", rig.intensity, why + ": disc for centring")
    rig._set(ctx, "magnification", float(P["centre_mag"]), why + ": centring field")
    d = rig._disc(ctx, "calibrate disc for centring")
    if not d["valid"]:
        raise br.RouteError("disc not seen at the centring magnification")
    rig.J = rig._jacobian(ctx, d, max(100.0, min(400.0, 1.2 * d["radius_nm"])))
    rig._place(ctx, (0.0, 0.0), "calibrate centring")
    rig._set(ctx, "magnification", float(P["fine_mag"]), why + ": fine field")
    if P.get("stigmate", True) and "condenser_stigmator" in inst.config.controls:
        rig._stigmate(ctx, Ic0, min_offset=float(P["centre_offset"]))
    rig._set(ctx, "intensity", float(Ic0 + 0.012), why + ": disc for placement")
    rig._place(ctx, (0.0, 0.0), "calibrate placement before the fine scan")
    # fine scan and fit
    offs = [float(o) for o in P["fine_offsets"]]
    fine_rows = _scan(ctx, rig, [Ic0 + o for o in offs], "calibrate radius fine scan")
    fit, centre = _law_fit(fine_rows), Ic0
    passes = [{"centre": Ic0, "fit": fit}]
    if fit["ok"] and abs(fit["Ic"] - Ic0) > float(P["refit_if_off_by"]):
        centre = fit["Ic"]
        rows2 = _scan(ctx, rig, [centre + o for o in offs], "calibrate radius fine scan (2)")
        fit2 = _law_fit(rows2)
        passes.append({"centre": centre, "fit": fit2})
        if fit2["ok"]:
            fine_rows, fit = rows2, fit2
    # two descriptions of the same scan: quadrature blur (w0) and a constant edge broadening of the measured disc
    lin = _law_fit_linear(fine_rows)
    use_lin = bool(lin["ok"] and (not fit["ok"] or lin["rms_nm"] < fit["rms_nm"]))
    best = lin if use_lin else fit
    px_fine = float(np.median([r["pixel_nm"] for r in fine_rows]))

    def predict(r):
        dI = abs(r["intensity"] - best["Ic"])
        if use_lin:                                               # the broadening scales with the pixel (eye threshold)
            return float(best["k"] * dI + best["offset"] * r["pixel_nm"] / px_fine)
        return float(math.hypot(best["w0"], best["k"] * dI))
    # the law at larger discs (check, not in the fit)
    far_rows = []
    if best["ok"] and P.get("far_offsets"):
        rig._set(ctx, "magnification", float(P["far_mag"]), why + ": far check field")
        far_rows = _scan(ctx, rig, [best["Ic"] + float(o) for o in P["far_offsets"]], "calibrate radius far check")
        for r in far_rows:
            r["predicted_nm"] = predict(r)
    if best["ok"]:
        rig.Ic, rig.k, rig.law = float(best["Ic"]), float(best["k"]), best
        rig.intensity = float(best["Ic"] + 80.0 / best["k"])
    stig = dict(rig.report.get("stigmator") or {})
    value = {"crossover": best["Ic"], "nm_per_unit": best["k"]}
    sigma = {"crossover": best["sigma_Ic"], "nm_per_unit": best["sigma_k"]}
    if use_lin:
        value.update(offset_nm=lin["offset"], offset_px=lin["offset"] / px_fine)
        sigma.update(offset_nm=lin["sigma_offset"], offset_px=lin["sigma_offset"] / px_fine)
    else:
        value.update(w0_nm=fit["w0"])
        sigma.update(w0_nm=fit["sigma_w0"])
    tr.estimate("response.intensity->beam_disc_radius", value, sigma, status="calibration run", rms_nm=best["rms_nm"],
                n=best["n"], ok=best["ok"], model="linear + offset" if use_lin else "quadrature", quadrature_fit=fit,
                linear_fit=lin)
    far_ok = [r for r in far_rows if r["valid"]]
    far_rel = [r["radius_nm"] / r["predicted_nm"] - 1.0 for r in far_ok]
    return {"ok": bool(best["ok"]), "quantity": "intensity -> beam_disc_radius", "value": value, "sigma": sigma,
            "unit": {"crossover": "intensity units", "nm_per_unit": "nm per intensity unit", "offset_nm": "nm", "w0_nm": "nm"},
            "n": best["n"], "method": "disc-shape eye (area-equivalent radius) on the screen camera after stigmation; "
            "fitted r = offset + k |I - Ic| (edge broadening) and r^2 = w0^2 + k^2 (I - Ic)^2 (blur in quadrature), the "
            "one with the smaller residual is reported; leave-one-out uncertainties",
            "settings": {"spot": int(P["spot"]), "c2_aperture_um": float(P["c2_aperture_um"]), "fine_mag": float(P["fine_mag"]),
                         "pixel_nm": px_fine, "detector": "flucam", "stigmator": stig, "stigmator_value": _lst(rig.stig),
                         "model": "linear + offset" if use_lin else "quadrature"},
            "data": {"coarse": coarse_rows, "coarse_fit": coarse, "fine": fine_rows, "passes": passes, "far": far_rows,
                     "far_relative_error": far_rel, "rms_nm": best["rms_nm"], "n_below": best["n_below"],
                     "n_above": best["n_above"], "quadrature_fit": fit, "linear_fit": lin},
            "note": ("%s fit, rms %.2f nm (quadrature %.2f, linear %.2f); far check measured / predicted - 1 = %s" % (
                "linear + offset" if use_lin else "quadrature", best["rms_nm"], fit["rms_nm"], lin["rms_nm"],
                ", ".join("%+.3f" % v for v in far_rel)))}


# --------------------------------------------------------------------------------------------- 3. image shift -> probe
def _disc_response(ctx, rig, control, base_m, steps_nm, repeats, purpose):
    """Disc centre (nm, y up) against steps of a deflector (nm). Returns (steps, centres) of the valid frames; the
    base setting is measured before, between and after the steps (a baseline drift shows in the fit residual)."""
    S, D = [], []
    base_m = np.asarray(base_m, float)
    for _ in range(int(repeats)):
        for s in [(0.0, 0.0)] + list(steps_nm) + [(0.0, 0.0)]:
            rig._set(ctx, control, _pair(base_m + np.asarray(s, float) * 1e-9), "calibrate: %s step" % control)
            d = rig._disc(ctx, purpose)
            if d["valid"]:
                S.append([float(s[0]), float(s[1])])
                D.append(_lst(d["centre_nm"]))
    rig._set(ctx, control, _pair(base_m), "calibrate: %s back" % control)
    return S, D


def measure_image_shift_beam(ctx, P, shared) -> dict:
    """How the illuminated point moves on the specimen per unit of the image-shift deflector, and the beam shift
    that cancels it: K = -J^-1 (B - C)."""
    inst, tr = ctx.instrument, ctx.tracer
    rig = shared.get("probe_rig") or ProbeRig(ctx, shared.get("route_params"))
    shared["probe_rig"] = rig
    why = "calibrate image shift -> probe"
    if rig.Ic is not None:
        Ic, k, law_src = rig.Ic, rig.k, "this run"
    else:
        r = inst.config.response("intensity", "beam_disc_radius")
        Ic, k, law_src = float(r.params["crossover"]), float(r.params["nm_per_unit"]), "configuration (%s)" % r.status
    rig.intensity = float(Ic + float(P["disc_radius_nm"]) / k)
    rig._condensed(ctx, why + ": condensed illumination")
    rig._set(ctx, "magnification", float(P["mag"]), why)
    d0 = rig._disc(ctx, "calibrate disc")
    if not d0["valid"]:
        raise br.RouteError("disc not seen at %g x" % float(P["mag"]))
    rig.J = rig._jacobian(ctx, d0, 150.0)
    d0 = rig._place(ctx, (0.0, 0.0), "calibrate placement")
    bs = rig.bs0.copy()
    is0 = np.asarray(inst.read("image_shift"), float)
    reps = int(P["repeats"])
    Sj, Dj = _disc_response(ctx, rig, "beam_shift", bs, cross_steps(P["beam_shift_steps_nm"]), reps, "calibrate disc vs beam shift")
    J = cal.fit_linear_response(Sj, Dj)
    Sb, Db = _disc_response(ctx, rig, "image_shift", is0, cross_steps(P["image_shift_steps_nm"]), reps, "calibrate disc vs image shift")
    B = cal.fit_linear_response(Sb, Db)
    # scene displacement with the wide illumination, on each listed detector (the first that gives a fit is the one
    # the compensation uses: the screen camera first, the detector the disc was measured on)
    rig._imaging_as_found(ctx, why + ": wide illumination for the scene")
    cost, eye = Cost(), ImageShiftEye(**dict(P.get("scene_eye") or {}))
    df0 = im.defocus_nm(ctx)
    scenes, n_bad = {}, 0
    try:
        im.set_defocus_nm(ctx, df0 + float(P["scene_defocus_offset_nm"]), why + ": contrast offset")
        for det in P.get("scene_detectors") or ["ceta"]:
            exp = (P.get("scene_exposure_s") or {}).get(det)
            Sc, Dc = [], []
            for _ in range(reps):
                for s in cross_steps(P["image_shift_steps_nm"]):
                    f0 = im.grab(ctx, cost, "calibrate scene: reference", int(P["scene_size_px"]), exp, det)
                    _set(ctx, "image_shift", _pair(is0 + np.asarray(s) * 1e-9), why + ": image-shift step")
                    f1 = im.grab(ctx, cost, "calibrate scene: after the step", int(P["scene_size_px"]), exp, det)
                    _set(ctx, "image_shift", _pair(is0), why + ": image shift back")
                    px, n = float(f0.sampling.pixel), int(np.asarray(f0.pixels).shape[-1])
                    ft = eye.observe([f0.view(), f1.view()], hints={
                        "field_radius_frac": float(P["scene_field_radius_frac"]),
                        "max_shift_nm": float(P["scene_max_shift_frac"]) * n * px})[0]
                    tr.feature(ft, purpose="calibrate scene displacement", image_shift_step_nm=list(s), detector=det)
                    if ft.valid:
                        Sc.append([float(s[0]), float(s[1])])
                        Dc.append(_lst(scene_to_y_up(ft.value)))
                    else:
                        n_bad += 1
            # each pair has its own reference: no offset
            scenes[det] = {"fit": cal.fit_linear_response(Sc, Dc, with_offset=False), "rows": [Sc, Dc]}
    finally:
        _set(ctx, "image_shift", _pair(is0), why + ": image shift as found")
        im.set_defocus_nm(ctx, df0, why + ": restore defocus")
    scene_det = next((d for d, v in scenes.items() if v["fit"]["ok"]), None)
    C = scenes[scene_det]["fit"] if scene_det else {"ok": False, "n": 0}
    Sc, Dc = scenes[scene_det]["rows"] if scene_det else ([], [])
    scene_sim = {d: (dict(_similarity_sigma(v["fit"]), n=v["fit"]["n"], rms_nm=v["fit"]["rms"], matrix=_lst(v["fit"]["M"]))
                     if v["fit"]["ok"] else {"ok": False, "n": v["fit"]["n"]}) for d, v in scenes.items()}
    ok = bool(J["ok"] and B["ok"] and C["ok"])
    out = {"ok": ok, "quantity": "image_shift -> beam_position", "unit": "m of beam shift per m of image shift; deg",
           "method": "disc centre on the screen camera against beam shift (J) and image shift (B); scene displacement "
                     "against image shift by frame registration with the wide illumination (C; the first detector of "
                     "scene_detectors that gives a fit); K = -J^-1 (B - C)",
           "settings": {"mag": float(P["mag"]), "disc_radius_nm": float(P["disc_radius_nm"]), "intensity": rig.intensity,
                        "radius_law_from": law_src, "spot": int(rig.P["spot"]), "c2_aperture_um": float(rig.P["c2_aperture_um"]),
                        "beam_shift_steps_nm": list(P["beam_shift_steps_nm"]), "image_shift_steps_nm": list(P["image_shift_steps_nm"])},
           "data": {"J_nm_per_nm": _fit_json(J), "B_nm_per_nm": _fit_json(B), "C_nm_per_nm": _fit_json(C) if C["ok"] else None,
                    "J_rows": [Sj, Dj], "B_rows": [Sb, Db], "C_rows": [Sc, Dc], "scene_pairs_rejected": n_bad,
                    "scene_detector": scene_det, "scene_per_detector": scene_sim},
           "value": None, "sigma": None, "n": int(J["n"] + B["n"] + C["n"]), "note": ""}
    if not ok:
        out["note"] = "a response could not be fitted (J %s, B %s, C %s)" % (J["ok"], B["ok"], C["ok"])
        return out
    comp = cal.compose_compensation(J, B, C)
    P_spec = np.asarray(B["M"]) - np.asarray(C["M"])              # probe displacement relative to the specimen
    out["value"] = {"gain": comp["gain"], "rot_deg": comp["rot_deg"], "matrix": _lst(comp["K"])}
    out["sigma"] = {"gain": comp["sigma_gain"], "rot_deg": comp["sigma_rot_deg"], "matrix": _lst(comp["sigma_K"])}
    out["data"].update(nonconformity=comp["nonconformity"], det_sign=comp["det_sign"],
                       probe_on_specimen_nm_per_nm=_lst(P_spec), J_similarity=cal.similarity(J["M"]),
                       B_similarity=cal.similarity(B["M"]), C_similarity=cal.similarity(C["M"]))
    tr.estimate("response.image_shift->beam_position", out["value"], out["sigma"], status="calibration run",
                nonconformity=comp["nonconformity"], J=_lst(J["M"]), B=_lst(B["M"]), C=_lst(C["M"]),
                scene_detector=scene_det, scene_per_detector=scene_sim)
    # closure: an image-shift step WITH the compensation must move the disc exactly as the scene moves
    closure = []
    try:
        rig._condensed(ctx, why + ": condensed illumination (closure)")
        ref = rig._disc(ctx, "calibrate closure: reference")
        for s in P.get("closure_steps_nm") or []:
            s = np.asarray(s, float)
            _set(ctx, "image_shift", _pair(is0 + s * 1e-9), why + ": closure step")
            _set(ctx, "beam_shift", _pair(bs + (comp["K"] @ s) * 1e-9), why + ": closure compensation")
            d = rig._disc(ctx, "calibrate closure: compensated")
            _set(ctx, "image_shift", _pair(is0), why + ": closure back")
            _set(ctx, "beam_shift", _pair(bs), why + ": closure back")
            if ref["valid"] and d["valid"]:
                moved = np.asarray(d["centre_nm"], float) - np.asarray(ref["centre_nm"], float)
                scene = np.asarray(C["M"]) @ s
                closure.append({"step_nm": _lst(s), "disc_moved_nm": _lst(moved), "scene_moves_nm": _lst(scene),
                                "probe_off_object_nm": float(np.hypot(*(moved - scene))),
                                "uncompensated_nm": float(np.hypot(*(P_spec @ s)))})
    finally:
        _set(ctx, "image_shift", _pair(is0), why + ": image shift as found")
        _set(ctx, "beam_shift", _pair(bs), why + ": beam shift back")
    out["data"]["closure"] = closure
    if closure:
        out["note"] = "closure: probe off the object by %s nm with the compensation (%s nm without)" % (
            ", ".join("%.1f" % c["probe_off_object_nm"] for c in closure),
            ", ".join("%.0f" % c["uncompensated_nm"] for c in closure))
    return out


# --------------------------------------------------------------------------------------------- diffraction
def _measuring_illumination(ctx, P, shared, params):
    """Illumination of the transmitted-beam measurements: the origin stage's, with the intensity from this run's
    radius law when it was measured (else the stage's configured value, labelled)."""
    ill = dict((params or {}).get("illumination") or do.DEFAULTS["illumination"])
    rig = shared.get("probe_rig")
    if rig is not None and rig.Ic is not None and P.get("convergence_disc_nm"):
        ill["intensity"] = float(rig.Ic + float(P["convergence_disc_nm"]) / rig.k)
        return ill, "radius law of this run"
    return ill, "pipeline diff_origin illumination"


def _beam_rows(ctx, rig, control, base, steps, scale, L, tag):
    """Transmitted-beam position (mrad, y up) against steps of ``control`` (base + step * scale)."""
    S, D, px = [], [], math.nan
    base = np.asarray(base, float)
    for s in [(0.0, 0.0)] + list(steps) + [(0.0, 0.0)]:
        _set(ctx, control, _pair(base + np.asarray(s, float) * scale), "%s: %s step" % (tag, control))
        o = rig._observe(ctx, L, None, tag)
        px = float(o["px"])
        if o["feat"].valid:
            S.append([float(s[0]), float(s[1])])
            D.append(_lst(o["feat"].value))
    _set(ctx, control, _pair(base), "%s: %s back" % (tag, control))
    return S, D, px


def _lengths(ctx, rig, wanted, tag):
    """Set each wanted camera length; yield the realised ones once."""
    seen = set()
    for want in wanted:
        rb = _set(ctx, "camera_length", float(want), "%s: camera length" % tag)
        L = float((rb or {}).get("camera_length") or ctx.instrument.read("camera_length"))
        if round(L, 4) in seen:
            continue
        seen.add(round(L, 4))
        yield L


def measure_diffraction_scale(ctx, P, shared) -> dict:
    """Angular pixel size of the screen camera in diffraction from the transmitted-beam displacement under known
    beam-tilt steps, per camera length, against the pixel size the frames carry."""
    inst, tr = ctx.instrument, ctx.tracer
    params = shared.get("diff_origin_params") or {}
    rig = OriginRig(ctx, params)
    ill, ill_src = _measuring_illumination(ctx, P, shared, params)
    T = np.asarray((inst.config.response("beam_tilt", "beam_direction").params or {}).get("matrix", np.eye(2)), float)
    T_status = inst.config.response("beam_tilt", "beam_direction").status
    tag, rows = "calibrate diffraction scale", []
    saved = rig.enter(ctx, ill)
    try:
        bt0 = np.asarray(inst.read("beam_tilt"), float)
        for L in _lengths(ctx, rig, P["camera_lengths_m"], tag):
            S, D, px = _beam_rows(ctx, rig, "beam_tilt", bt0, cross_steps(P["beam_tilt_steps_mrad"]), 1e-3, L, tag)
            n_px = int(rig.P["size_px"])
            # beam direction steps (configured response of the deflector) -> displacement in pixels
            fit = cal.fit_linear_response([_lst(T @ np.asarray(s)) for s in S], [[d[0] / px, d[1] / px] for d in D])
            row = {"camera_length_m": L, "n": fit["n"], "ok": fit["ok"], "metadata_mrad_per_px": px, "size_px": n_px}
            if fit["ok"]:
                sim = _similarity_sigma(fit)
                mpp = 1.0 / sim["gain"]
                row.update(mrad_per_px=mpp, sigma_mrad_per_px=sim["sigma_gain"] / sim["gain"] ** 2,
                           ratio_to_metadata=mpp / px, rot_deg=sim["rot_deg"], sigma_rot_deg=sim["sigma_rot_deg"],
                           nonconformity=sim["nonconformity"], det_sign=sim["det_sign"], rms_px=fit["rms"],
                           screen_width_mm=mpp * L * n_px, sigma_screen_width_mm=sim["sigma_gain"] / sim["gain"] ** 2 * L * n_px,
                           px_per_mrad_matrix=_lst(fit["M"]), steps_mrad=S, positions_mrad=D)
            rows.append(row)
            tr.estimate("calibrate_flucam_mrad_per_px", row.get("mrad_per_px"), row.get("sigma_mrad_per_px"),
                        camera_length_m=L, metadata_mrad_per_px=px, rms_px=row.get("rms_px"), n=fit["n"])
    finally:
        rig.leave(ctx, saved)
    good = [r for r in rows if r.get("ok")]
    out = {"ok": bool(good), "quantity": "flucam_diffraction.screen_width_mm", "unit": "mm",
           "method": "transmitted-beam centroid (direct-beam eye) against beam-tilt steps; the deflector's "
                     "beam-direction response (%s) converts the steps to mrad; screen width = mrad/px x L x n" % T_status,
           "settings": {"illumination": ill, "illumination_from": ill_src, "beam_tilt_steps_mrad": list(P["beam_tilt_steps_mrad"]),
                        "size_px": int(rig.P["size_px"]), "detector": "flucam", "beam_tilt_response_status": T_status},
           "data": {"per_camera_length": rows}, "value": None, "sigma": None, "n": len(good), "note": ""}
    if good:
        w = np.array([r["screen_width_mm"] for r in good])
        ratio = np.array([r["ratio_to_metadata"] for r in good])
        out["value"] = float(w.mean())
        out["sigma"] = float(max(w.std(ddof=1) / math.sqrt(len(w)) if len(w) > 1 else 0.0,
                                 math.sqrt(np.mean([r["sigma_screen_width_mm"] ** 2 for r in good]) / len(w))))
        out["data"].update(ratio_to_metadata_mean=float(ratio.mean()), ratio_to_metadata_spread=float(np.ptp(ratio)),
                           screen_width_mm_spread=float(np.ptp(w)))
        out["note"] = "measured / metadata pixel size = %.4f (spread %.4f over %d camera lengths)" % (
            ratio.mean(), np.ptp(ratio), len(good))
    return out


def measure_diffraction_shift(ctx, P, shared) -> dict:
    """Transmitted-beam displacement on the detector plane per unit of the diffraction shift (the image-shift
    deflector in diffraction mode), at several camera lengths."""
    inst, tr = ctx.instrument, ctx.tracer
    params = shared.get("diff_origin_params") or {}
    rig = OriginRig(ctx, params)
    ill, ill_src = _measuring_illumination(ctx, P, shared, params)
    tag, rows = "calibrate diffraction shift", []
    saved = rig.enter(ctx, ill)
    try:
        ds0 = np.asarray(inst.read("image_shift"), float)
        for L in _lengths(ctx, rig, P["camera_lengths_m"], tag):
            S, D, px = _beam_rows(ctx, rig, "image_shift", ds0, cross_steps(P["shift_steps_nm"]), 1e-9, L, tag)
            fit = cal.fit_linear_response(S, [[d[0] * L, d[1] * L] for d in D])       # mrad x m = mm
            row = {"camera_length_m": L, "n": fit["n"], "ok": fit["ok"], "metadata_mrad_per_px": px}
            if fit["ok"]:
                sim = _similarity_sigma(fit)
                row.update(matrix_mm_per_nm=_lst(fit["M"]), mm_per_nm=sim["gain"], sigma_mm_per_nm=sim["sigma_gain"],
                           nm_per_mm=1.0 / sim["gain"], rot_deg=sim["rot_deg"], sigma_rot_deg=sim["sigma_rot_deg"],
                           nonconformity=sim["nonconformity"], det_sign=sim["det_sign"], rms_mm=fit["rms"],
                           mrad_per_nm=sim["gain"] / L, steps_nm=S, positions_mrad=D)
            rows.append(row)
            tr.estimate("calibrate_diffraction_shift_mm_per_nm", row.get("matrix_mm_per_nm"), None, camera_length_m=L,
                        mm_per_nm=row.get("mm_per_nm"), rot_deg=row.get("rot_deg"), n=fit["n"])
    finally:
        rig.leave(ctx, saved)
    good = [r for r in rows if r.get("ok")]
    out = {"ok": bool(good), "quantity": "image_shift -> direct_beam_screen_position (diffraction)", "unit": "mm per nm",
           "method": "transmitted-beam centroid against diffraction-shift steps; displacement in mrad (frame pixel "
                     "size) x camera length = mm on the detector plane",
           "settings": {"illumination": ill, "illumination_from": ill_src, "shift_steps_nm": list(P["shift_steps_nm"]),
                        "detector": "flucam"},
           "data": {"per_camera_length": rows}, "value": None, "sigma": None, "n": len(good), "note": ""}
    if good:
        Ms = np.array([r["matrix_mm_per_nm"] for r in good])
        g = np.array([r["mm_per_nm"] for r in good])
        ga = np.array([r["mrad_per_nm"] for r in good])
        sem = Ms.std(axis=0, ddof=1) / math.sqrt(len(good)) if len(good) > 1 else np.zeros((2, 2))
        out["value"] = {"matrix_mm_per_nm": _lst(Ms.mean(axis=0)), "mm_per_nm": float(g.mean()), "nm_per_mm": float(1.0 / g.mean()),
                        "rot_deg": float(np.mean([r["rot_deg"] for r in good]))}
        out["sigma"] = {"matrix_mm_per_nm": _lst(sem), "mm_per_nm": float(max(g.std(ddof=1) / math.sqrt(len(g)) if len(g) > 1 else 0.0,
                                                                              math.sqrt(np.mean([r["sigma_mm_per_nm"] ** 2 for r in good]) / len(g))))}
        out["data"].update(mm_per_nm_spread_rel=float(np.ptp(g) / g.mean()), mrad_per_nm_spread_rel=float(np.ptp(ga) / ga.mean()))
        out["note"] = ("relative spread over camera lengths: %.3f as a displacement on the detector plane (mm per nm), "
                       "%.3f as an angle (mrad per nm)" % (np.ptp(g) / g.mean(), np.ptp(ga) / ga.mean()))
    return out


# --------------------------------------------------------------------------------------------- 3b. the same in diffraction
class PatternRig(tix.TiltIndexStage):
    """The probe and pattern helpers of the tilt_index stage (probe on the particle, diffraction, origin, spot eye)
    with the route's parameters, outside a stage run. No survey, no solver, no compensation."""

    def __init__(self, ctx, route_params=None, probe_radius_nm=None):
        from emloop.solvers import tilt_index as ti_solver
        self.cfg = ti_solver.load_params()
        base = dict(br.DEFAULTS)
        base.update(tix.DEFAULTS)
        self.P = P = dict(base, **(route_params or {}))
        self._begin(ctx)
        self.report = {"tilt_log": [], "solves": [], "moves": [], "recoveries": 0, "stop": None, "pivot": {}}
        self.degraded, self.views = [], {}
        self.drift, self.lead_set = None, np.zeros(2)
        self.comp, self.axis_comp_on, self.ds_nm = None, False, None
        self.since_track, self.on_pattern_axis = 0, False
        self.is_imaging = tuple(float(v) for v in (self.saved.get("image_shift") or (0.0, 0.0)))
        self.tau = (0.0, 0.0)
        self.eye_kw = dict(self.cfg.get("eye") or {})
        self.eye_kw["q_range_mrad"] = tuple(self.eye_kw.get("q_range_mrad", (4.0, 24.0)))
        self.exposure = float(P["exposure_s"])
        ladder, _ = self._recentre_ladder(ctx)
        self.place_mag = max(float(P["min_place_mag"]), min(float(P["place_mag"]), float(ladder[-1][0])))
        r = float(probe_radius_nm or P["probe_radius_nm"])
        P["disc_radius_nm"] = r
        P["disc_radius_ideal_nm"] = (r - float(P["probe_radius_tol_nm"]), r + float(P["probe_radius_tol_nm"]))

    def signal(self, ctx, beam_shift_nm, purpose):
        """Summed spot counts of one pattern with the beam shift at ``beam_shift_nm`` (control units, nm)."""
        self._set(ctx, "beam_shift", _pair(np.asarray(beam_shift_nm, float) * 1e-9), purpose)
        _, res = self._pattern(ctx, purpose)
        return (float(res.I.sum()) if res.n else 0.0), int(res.n)


def find_signal_peak(signal, start_nm, step_nm, tol_nm=4.0, iters=3) -> dict:
    """Centre of a signal profile over a 2D control: cross scans (5 points per axis, pitch ``step_nm``) around the
    current estimate, moved to the signal-weighted centre until the move is below ``tol_nm``.
    ``signal(position (2,)) -> float``. Returns position_nm, converged, iterations, peak (signal at the last centre),
    scans; position_nm is None when a cross shows no signal at all."""
    c = np.asarray(start_nm, float).copy()
    h, scans, move, s0 = float(step_nm), [], np.full(2, np.inf), 0.0
    for it in range(int(iters)):
        s0 = float(signal(c))
        line, move = {}, np.zeros(2)
        for ax in (0, 1):
            offs, vals = [-2 * h, -h, 0.0, h, 2 * h], []
            for o in offs:
                if o == 0.0:
                    vals.append(s0)
                else:
                    p = c.copy()
                    p[ax] += o
                    vals.append(float(signal(p)))
            m = cal.centroid_step(offs, vals)
            line["xy"[ax]] = vals
            if m is None:
                return {"position_nm": None, "converged": False, "iterations": it + 1, "peak": s0, "scans": scans + [line]}
            move[ax] = m
        scans.append(dict(line, centre=_lst(c), move=_lst(move)))
        c = c + move
        if float(np.hypot(*move)) <= float(tol_nm):
            break
    return {"position_nm": _lst(c), "converged": bool(np.hypot(*move) <= float(tol_nm)), "iterations": len(scans),
            "peak": s0, "scans": scans}


def measure_image_shift_beam_diffraction(ctx, P, shared) -> dict:
    """The beam shift that keeps the diffraction signal of a small object when the diffraction shift (the image-shift
    deflector) changes: the route's use of the response image_shift -> beam_position, measured in diffraction.

    A condensed probe is placed on the centred object, a pattern with spots is found (stage tilts are tried), then
    for a series of diffraction shifts the beam shift of the signal maximum is located by cross scans; the positions
    are fitted with p = p0 + K d + v t (v: drift of the object during the series)."""
    inst, tr = ctx.instrument, ctx.tracer
    old = shared.pop("probe_rig", None)
    if old is not None:                                           # the wide illumination as found must be back first
        old.restore(ctx, "calibrate: restore before the diffraction measurement")
    why = "calibrate image shift -> probe (diffraction)"
    a_entry, b_entry = float(inst.read("stage_alpha")), float(inst.read("stage_beta"))
    step = math.radians(float(P["tilt_step_deg"]))
    tilts = [(a_entry, b_entry), (a_entry + (-step if a_entry > 0 else step), b_entry),
             (a_entry, b_entry + (-step if b_entry > 0 else step))][:int(P["orientations"])]
    rig, chosen, tried = None, None, []
    rows = []
    try:
        for (a, b) in tilts:
            if abs(float(inst.read("stage_alpha")) - a) > 1e-5:
                _set(ctx, "stage_alpha", a, why + ": orientation with reflections")
            if abs(float(inst.read("stage_beta")) - b) > 1e-5:
                _set(ctx, "stage_beta", b, why + ": orientation with reflections")
            rig = PatternRig(ctx, shared.get("route_params"), P.get("probe_radius_nm"))
            off = rig._recentre(ctx, why + ": object before the probe", allow_ladder=True)
            if off is None:
                tried.append({"alpha_deg": math.degrees(a), "beta_deg": math.degrees(b), "note": "object not confirmed"})
                rig._restore(ctx, why)
                continue
            rig._probe(ctx, off)
            rig._diffraction(ctx)
            rig.origin = rig._origin(ctx)
            bs0 = np.asarray(inst.read("beam_shift"), float) * 1e9
            s, n = rig.signal(ctx, bs0, "calibrate pattern at the placed probe")
            tried.append({"alpha_deg": math.degrees(a), "beta_deg": math.degrees(b), "spots": n, "counts": s})
            if n >= int(P["min_spots"]):
                chosen = (a, b)
                break
            rig._restore(ctx, why + ": no reflections here")
        tr.estimate("calibrate_orientations_tried", tried, None)
        if chosen is None:
            raise br.RouteError("no orientation with >= %d reflections (%s)" % (int(P["min_spots"]), tried))
        is0 = np.asarray(inst.read("image_shift"), float) * 1e9   # nm, as found (shared by imaging and diffraction)
        seq = [(0.0, 0.0)]
        for ax in (0, 1):
            for sign in P.get("signs") or [1.0]:
                for m in P["shifts_nm"]:
                    d = [0.0, 0.0]
                    d[ax] = float(sign) * float(m)
                    seq.append(tuple(d))
                seq.append((0.0, 0.0))
        t_start, pos, K_est = time.time(), bs0.copy(), np.zeros((2, 2))
        p_zero = None
        for d in seq:
            d = np.asarray(d, float)
            _set(ctx, "image_shift", _pair((is0 + d) * 1e-9), why + ": diffraction shift step")
            rig.origin = rig._origin(ctx)                         # the pattern moved on the detector
            start = pos if p_zero is None else p_zero + K_est @ d  # prediction from the steps so far
            sig_at = lambda p: rig.signal(ctx, p, "calibrate signal scan")[0]
            pk = find_signal_peak(sig_at, start, float(P["scan_step_nm"]), float(P["scan_tol_nm"]), int(P["scan_iters"]))
            if pk["position_nm"] is None and float(P.get("search_nm") or 0.0) > 0.0:
                # no signal on the cross: coarse grid around the start, then the cross scans from its maximum
                g = np.arange(-float(P["search_nm"]), float(P["search_nm"]) + 1e-9, 2.0 * float(P["scan_step_nm"]))
                grid = [(float(sig_at(start + np.array([gx, gy]))), gx, gy) for gx in g for gy in g]
                best = max(grid)
                if best[0] > 0.0:
                    pk = find_signal_peak(sig_at, start + np.array(best[1:]), float(P["scan_step_nm"]),
                                          float(P["scan_tol_nm"]), int(P["scan_iters"]))
                pk["grid_search"] = {"points": len(grid), "best": list(best)}
            row = {"shift_nm": _lst(d), "t_s": time.time() - t_start, "start_nm": _lst(start), **pk}
            rows.append(row)
            tr.estimate("calibrate_signal_peak", {k: v for k, v in row.items() if k != "scans"}, None, scans=pk["scans"])
            if pk["position_nm"] is None:
                continue
            pos = np.asarray(pk["position_nm"], float)
            if not d.any():
                p_zero = pos
            elif p_zero is not None:
                ax = int(np.argmax(np.abs(d)))
                K_est[:, ax] = (pos - p_zero) / d[ax]
    finally:
        try:
            if rig is not None:
                rig._restore(ctx, why + ": restore")              # imaging, illumination, deflectors as found
        finally:
            if abs(float(inst.read("stage_alpha")) - a_entry) > 1e-5:
                _set(ctx, "stage_alpha", a_entry, why + ": tilt as found")
            if abs(float(inst.read("stage_beta")) - b_entry) > 1e-5:
                _set(ctx, "stage_beta", b_entry, why + ": tilt as found")
    good = [r for r in rows if r["position_nm"] is not None and r["converged"]]
    zero = [float(r["peak"]) for r in good if not np.any(r["shift_nm"])]
    if zero and float(P.get("peak_ratio_max") or 0.0) > 0.0:      # not the object's reflections: left out
        lim = float(P["peak_ratio_max"]) * float(np.median(zero))
        for r in rows:
            r["signal_comparable"] = bool(float(r["peak"]) <= lim)
        good = [r for r in good if r["signal_comparable"]]
    fit = cal.fit_response_with_drift([r["shift_nm"] for r in good], [r["t_s"] for r in good],
                                      [r["position_nm"] for r in good])
    out = {"ok": bool(fit["ok"]), "quantity": "image_shift -> beam_position (diffraction)",
           "unit": "m of beam shift per m of diffraction shift; deg",
           "method": "beam shift of the diffraction-signal maximum (summed spot counts, cross scans) against the "
                     "diffraction shift; p = p0 + K d + v t",
           "settings": {"probe_radius_nm": float(rig.P["disc_radius_nm"]) if rig else None, "shifts_nm": list(P["shifts_nm"]),
                        "scan_step_nm": float(P["scan_step_nm"]), "camera_length_m": float(rig.P["camera_length_m"]) if rig else None,
                        "exposure_s": float(rig.exposure) if rig else None, "orientation_deg": None if chosen is None else
                        [math.degrees(chosen[0]), math.degrees(chosen[1])]},
           "data": {"points": rows, "orientations": tried, "n_points": len(rows), "n_used": len(good)},
           "value": None, "sigma": None, "n": len(good), "note": ""}
    if not fit["ok"]:
        out["note"] = "%d of %d signal peaks usable: no fit" % (len(good), len(rows))
        return out
    sim = _similarity_sigma(fit)
    sig = np.sqrt(np.diag(np.asarray(fit["cov_M"]))).reshape(2, 2)
    out["value"] = {"gain": sim["gain"], "rot_deg": sim["rot_deg"], "matrix": _lst(fit["M"])}
    out["sigma"] = {"gain": sim["sigma_gain"], "rot_deg": sim["sigma_rot_deg"], "matrix": _lst(sig)}
    out["data"].update(nonconformity=sim["nonconformity"], det_sign=sim["det_sign"], rms_nm=fit["rms"],
                       drift_nm_s=_lst(fit["v"]), sigma_drift_nm_s=_lst(fit["sigma_v"]), max_residual_nm=fit["max_residual"])
    out["note"] = "residual %.1f nm over %d peaks; object drift %.2f nm/s during the series" % (
        fit["rms"], len(good), float(np.hypot(*fit["v"])))
    tr.estimate("response.image_shift->beam_position(diffraction)", out["value"], out["sigma"], status="calibration run",
                rms_nm=fit["rms"], drift_nm_s=_lst(fit["v"]), n=len(good))
    return out


PROCEDURES = {"drift": measure_drift, "radius_law": measure_radius_law, "image_shift_beam": measure_image_shift_beam,
              "diffraction_scale": measure_diffraction_scale, "diffraction_shift": measure_diffraction_shift,
              "image_shift_beam_diffraction": measure_image_shift_beam_diffraction}
