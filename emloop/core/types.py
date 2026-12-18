"""Data types of the eye / configuration / solver chain (ADR 0009). No vendor imports, no instrument names.

An eye sees only a ``FrameView`` (pixels + ``Sampling``); the readback ``meta`` of a ``Frame`` is for the trace and
for solvers' bookkeeping, never for eyes. Quantities are plain strings from ``QUANTITIES`` (name -> unit, frame)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import numpy as np

FrameKind = Literal["image", "diffraction"]
RefFrame = Literal["detector", "beam", "specimen", "crystal", "-"]

# Controlled vocabulary (additive: append, never rename). name -> (unit, reference frame, dims)
QUANTITIES: dict[str, tuple[str, str, int]] = {
    "image_shift": ("nm", "detector", 2),
    "particle_offset": ("nm", "detector", 2),
    "particle_list": ("nm", "detector", -1),
    "defocus": ("nm", "-", 1),
    "astigmatism": ("nm", "detector", 2),
    "beam_disc_radius": ("nm", "detector", 1),
    "beam_disc_centre": ("nm", "detector", 2),
    "peak_dose_rate": ("e/native_px/s", "detector", 1),
    "spot_list": ("mrad", "beam", -1),
    "zone_offset": ("mrad", "beam", 2),
    "friedel_balance": ("-", "beam", -1),
    "direct_beam_position": ("mrad", "detector", 2),
    "lattice_origin_offset": ("mrad", "beam", 2),
    "friedel_pair_balance": ("-", "beam", -1),
    "selected_area_centre": ("nm", "specimen", 2),     # SA aperture centre projected to the specimen
    "selected_area_radius": ("nm", "specimen", 1),
    "ridge_list": ("nm", "detector", -1),              # elongated objects: midpoint, axis, length, width (ridge eye)
    "plate_list": ("nm", "detector", -1),              # faceted plates: centroid, size, outline (plate eye)
    "spot_tracks": ("mrad", "beam", -1),               # reflections tracked through a beam-tilt series
    "crystal_tilt": ("mrad", "beam", 2),               # beam tilt at which the beam runs along the zone
    "facet_list": ("nm", "detector", -1),              # closed faceted outlines (emloop.eyes.facets.COLUMNS)
}


@dataclass(frozen=True)
class Sampling:
    """The ONLY calibration an eye receives. ``pixel`` is nm/px at the specimen (image) or mrad/px (diffraction)."""
    kind: FrameKind
    pixel: float
    pixel_sigma_rel: float = 0.0
    wavelength_nm: float = 0.0
    counts_per_e: float | None = None
    optics: Mapping[str, float] = field(default_factory=dict)   # declared physical constants only, e.g. cs_nm
    status: str = "known"                                        # provenance of `pixel` (see config.STATUSES)


@dataclass(frozen=True)
class FrameView:
    """What an eye may see: pixels in detector orientation (row 0 = top) and the sampling. Nothing else."""
    id: str
    pixels: np.ndarray
    sampling: Sampling


@dataclass(frozen=True)
class Frame:
    id: str
    pixels: np.ndarray
    sampling: Sampling
    t_acquire: tuple[float, float]
    detector: str
    purpose: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)       # instrument readback: trace / solvers only

    def view(self) -> FrameView:
        return FrameView(self.id, self.pixels, self.sampling)

    @staticmethod
    def make_id(pixels: np.ndarray, t0: float) -> str:
        h = hashlib.sha1(np.ascontiguousarray(pixels[::7, ::7]).tobytes())
        h.update(repr(t0).encode())
        return h.hexdigest()[:12]


@dataclass(frozen=True)
class PhysicalChange:
    """A known change expressed physically (built by a solver through the configuration), e.g. {"defocus": [2000.]}."""
    quantities: Mapping[str, np.ndarray]
    covariance: Mapping[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class Feature:
    quantity: str
    value: np.ndarray
    unit: str
    cov: np.ndarray
    frame: RefFrame
    valid: bool
    source: str                                                  # "eye_id@version"
    inputs: tuple[str, ...] = ()                                 # frame ids
    quality: Mapping[str, float] = field(default_factory=dict)

    @property
    def sigma(self) -> np.ndarray:
        c = np.atleast_2d(np.asarray(self.cov, float))
        return np.sqrt(np.clip(np.diag(c), 0, None))


@dataclass(frozen=True)
class Action:
    """A control change. ``control`` is a configuration control name; values in the control's unit."""
    control: str
    target: Any
    mode: Literal["absolute", "relative"] = "absolute"
    approach: Literal["direct", "same_direction"] = "direct"
    reason: str = ""


@dataclass(frozen=True)
class AcquisitionRequest:
    detector: str                                                # configuration detector name
    size_px: int
    exposure_s: float
    frames_combined: int = 1
    purpose: str = ""
    final: bool = False                                          # the designated final (HRTEM) frame
    calibration: bool = False                                    # short logged frame to calibrate screen->camera ratio
    # physical upper bound on any pixel's rate (e/native px/s) for the current optical state, established by a stage
    # measurement (S5's Bragg bound, via the belief); the guard uses it in diffraction when the specimen moved
    peak_rate_bound: float | None = None
