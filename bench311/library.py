"""Offline frame library for 3.11 (phase 0 part B): recorder and loader.

Layout (``output/library311`` by default, never committed)::

    <root>/<set>/<specimen>/<seed>_<index>_<name>.npz          frame + settings (what a solution could know)
    <root>/<set>/<specimen>/<seed>_<index>_<name>.truth.json   twin ground truth (solution code must not read it)
    <root>/<set>/<specimen>/<seed>_<index>_<name>.truth.npz    optional ground-truth maps (class labels)
    <root>/<set>/index.jsonl                                   one line per record: path + key settings (no truth)

Each ``.npz`` holds ``frame`` (the camera data as returned, uint16) and ``meta`` (a JSON string): detector, size,
exposure, readout pixel size and units, magnification, camera length, projector mode, spot, intensity, C2,
nominal defocus, beam tilt / beam shift / image shift, beam stop, screen current, stage readback (x, y, z in m;
a, b in rad and deg), wall-clock time and compute seconds of the acquisition, plus the recorder's free-form
``extra`` (the commanded change, the series it belongs to, ...).  Units are SI as AutoScript reports them.

Loader::

    from bench311 import library as lib
    for rec in lib.records("D", specimen="MgO_small_cubes"):
        img = rec.frame                       # numpy array, loaded lazily
        s = rec.settings                      # dict (meta), no truth
        t = rec.truth()                       # explicit call: ground truth (benchmark / training labels only)

``records(..., with_truth=True)`` attaches ``rec.truth_dict`` eagerly.  Truth is never read unless asked.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = WT / "output" / "library311"


# ------------------------------------------------------------------------------------------------ loader
@dataclass
class Record:
    path: Path
    settings: dict
    _frame: np.ndarray | None = field(default=None, repr=False)
    truth_dict: dict | None = field(default=None, repr=False)

    @property
    def frame(self):
        if self._frame is None:
            with np.load(self.path) as z:
                self._frame = z["frame"]
        return self._frame

    def truth(self):
        """Ground truth of this record (twin internals). Only for benchmarks and training labels."""
        p = self.path.with_suffix(".truth.json")
        return json.loads(p.read_text()) if p.is_file() else None

    def truth_maps(self):
        p = self.path.with_suffix(".truth.npz")
        if not p.is_file():
            return None
        with np.load(p) as z:
            return {k: z[k] for k in z.files}


def records(set_name, specimen=None, root=DEFAULT_ROOT, with_truth=False, where=None):
    """Iterate the records of a set (optionally one specimen; optional predicate where(settings) -> bool)."""
    idx = Path(root) / set_name / "index.jsonl"
    if not idx.is_file():
        return
    for line in idx.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if specimen and e.get("specimen") != specimen:
            continue
        p = Path(root) / e["path"]
        if not p.is_file():
            continue
        with np.load(p) as z:
            meta = json.loads(str(z["meta"]))
        if where is not None and not where(meta):
            continue
        r = Record(p, meta)
        if with_truth:
            r.truth_dict = r.truth()
        yield r


def load(path, with_truth=False):
    p = Path(path)
    with np.load(p) as z:
        r = Record(p, json.loads(str(z["meta"])), z["frame"])
    if with_truth:
        r.truth_dict = r.truth()
    return r


def mrad_per_px(settings):
    """Diffraction: scattering angle per pixel in mrad (pixel_size is reported in 1/m: angle / wavelength)."""
    return settings["pixel_size"] * settings["wavelength_m"] * 1e3


def inv_nm_per_px(settings):
    """Diffraction: reciprocal-space pixel in 1/nm."""
    return settings["pixel_size"] * 1e-9


# ------------------------------------------------------------------------------------------------ recorder
def wavelength_m(kv):
    h, m0, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 2.99792458e8
    V = kv * 1e3
    return h / math.sqrt(2 * m0 * e * V * (1 + e * V / (2 * m0 * c * c)))


def _try(f, default=None):
    try:
        return f()
    except Exception:
        return default


def vendor_settings(m):
    """Every relevant state readback through the vendor API (what a solution can know)."""
    from autoscript_tem_microscope_client.enumerations import ProjectorMode  # noqa: F401
    o = m.optics
    pos = m.specimen.stage.position
    pt = lambda p: [p.x, p.y] if p is not None else None  # noqa: E731
    c2 = _try(lambda: o.aperture_mechanisms.get_mechanism("C2").aperture.name)
    mode = str(_try(lambda: o.projector_mode))
    kv = float(_try(lambda: o.acceleration_voltage.value) or 300e3) / 1e3
    return {
        "projector_mode": mode, "magnification": _try(lambda: o.magnification.value.nominal),
        "camera_length_m": _try(lambda: o.camera_length.value.nominal), "spot_size_index": _try(lambda: o.spot_size_index),
        "intensity": _try(lambda: o.intensity), "c2_aperture": c2, "defocus_m": _try(lambda: o.focusing.tem.defocus),
        "beam_tilt_rad": pt(_try(lambda: o.deflectors.beam_tilt)), "beam_shift_m": pt(_try(lambda: o.deflectors.beam_shift)),
        "image_shift_m": pt(_try(lambda: o.deflectors.image_shift)),
        "beam_stop": str(_try(lambda: o.beam_stopper.insertion_state)),
        "stage": {"x_m": pos.x, "y_m": pos.y, "z_m": pos.z, "a_rad": pos.a, "b_rad": pos.b,
                  "a_deg": math.degrees(pos.a), "b_deg": math.degrees(pos.b)},
        "high_tension_kv": kv, "wavelength_m": wavelength_m(kv),
    }


class Recorder:
    """Acquire frames through AutoScript and store them with settings; truth goes to separate files.

    The recorder itself is a diagnostic tool: it reads twin truth (twin.metrics / twin.mtruth / twin.camlog) only to
    write the .truth files.  Solutions never import it."""

    def __init__(self, m, set_name, specimen, seed, root=DEFAULT_ROOT, truth_fn=None):
        self.m, self.set, self.specimen, self.seed = m, set_name, specimen, seed
        self.root = Path(root)
        self.dir = self.root / set_name / specimen
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = m.service.autoscript.server.configuration
        self.truth_fn = truth_fn                     # optional callable(recorder, meta) -> extra truth dict
        self.n = len(list(self.dir.glob("%d_*.npz" % seed)))

    def _J(self, k):
        return json.loads(self.cfg.get_value(k))

    def base_truth(self):
        met = self._J("twin.metrics")
        last = (self._J("twin.mtruth") or {}).get("last") or {}
        last = {k: v for k, v in last.items() if k not in ("objects",)} | {"objects": last.get("objects")}
        cam = self._J("twin.camlog")["frames"]
        keys = ("eucentricZ_um", "defocus_nm", "scherzer_nm", "rotationCentre_mrad", "comaFree_mrad", "objStig_nm",
                "stageTilt_deg", "drift_nm", "seed", "threefoldAstig_nm")
        t = {k: met.get(k) for k in keys}
        t["tau_mrad_vec"] = (met.get("fullsim") or {}).get("tilt_mrad")
        t["A1_deg"] = (met.get("fullsim") or {}).get("A1_deg")
        t["last"] = last
        t["camlog_last"] = cam[-1] if cam else None
        return t

    def grab(self, detector, size, exposure, name, extra=None, classmap=0, screen=False):
        """detector 'BM-Ceta' or 'Flucam'; returns the record path.  classmap=n stores the n x n ground-truth label
        map (extra compute, truth file only)."""
        from autoscript_tem_microscope_client.enumerations import CameraType
        m = self.m
        if detector == "Flucam":
            m.detectors.screen.insert()
        t0 = time.time()
        try:
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA if detector == "BM-Ceta" else "Flucam", size, exposure)
        finally:
            if detector == "Flucam":
                m.detectors.screen.retract()
        t1 = time.time()
        data = np.asarray(img.data)
        md = img.metadata
        meta = vendor_settings(m)
        br = md.binary_result
        meta.update({
            "specimen": self.specimen, "seed": self.seed, "set": self.set, "name": name, "detector": detector,
            "size": int(size), "exposure_s": float(exposure), "shape": list(data.shape), "dtype": str(data.dtype),
            "pixel_size": float(br.pixel_size.x),
            "pixel_size_unit": "m" if "IMAGING" in meta["projector_mode"].upper() else "1/m (diffraction: angle/wavelength)",
            "screen_current_A": _try(lambda: float(md.optics.screen_current)),
            "acquired_unix": t0, "acquire_seconds": t1 - t0, "extra": extra or {},
        })
        stem = "%d_%04d_%s" % (self.seed, self.n, name)
        self.n += 1
        p = self.dir / (stem + ".npz")
        np.savez_compressed(p, frame=data, meta=np.array(json.dumps(meta, default=float)))
        truth = self.base_truth()
        if self.truth_fn is not None:
            try:
                truth.update(self.truth_fn(self, meta) or {})
            except Exception as ex:
                truth["truth_fn_error"] = repr(ex)
        if detector == "Flucam":
            truth["camlog_last"] = None              # Flucam frames are not logged
        (self.dir / (stem + ".truth.json")).write_text(json.dumps(truth, default=float))
        if classmap:
            import base64
            cm = self._J("twin.classmap=%d" % classmap)
            lab = np.frombuffer(base64.b64decode(cm["data"]), np.uint8).reshape(cm["n"], cm["n"])
            np.savez_compressed(self.dir / (stem + ".truth.npz"), labels=lab, px_nm=cm["px_nm"],
                                origin_nm=np.array([cm["origin_nm"]["x"], cm["origin_nm"]["y"]]),
                                names=np.array(cm["names"]))
        idx = {"path": str(p.relative_to(self.root)), "specimen": self.specimen, "seed": self.seed, "name": name,
               "detector": detector, "size": int(size), "projector_mode": meta["projector_mode"],
               "magnification": meta["magnification"], "camera_length_m": meta["camera_length_m"],
               "a_deg": meta["stage"]["a_deg"], "b_deg": meta["stage"]["b_deg"], "extra": extra or {}}
        with open(self.root / self.set / "index.jsonl", "a") as f:
            f.write(json.dumps(idx, default=float) + "\n")
        return p
