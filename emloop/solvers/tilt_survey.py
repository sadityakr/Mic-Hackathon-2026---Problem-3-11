"""Stage-tilt survey planner (solver): which stage tilts to take diffraction patterns at, and which to add next.

Written from the AutoZoneAxis method specification (section 2e; numbers not yet validated live). Never sees pixels.

All views lie on ONE circle in the (alpha, beta) command plane, centred on a reference tilt:
    (alpha_i, beta_i) = centre + r (cos(2 pi i / N), sin(2 pi i / N)),  i = 0 .. N-1  (N = 88).
Few views far apart index a crystal in 3D (each reflection is seen at the tilt where it is excited, and the stage
readback gives its full reciprocal vector); the set grows 4 -> 8 -> 12 -> 20 -> 32 -> 88 only when the fit asks
for it. Views are cached by circle index: a view already taken is never repeated when the set grows.

Angles: degrees at this module's interface (as everywhere in ``zone_planner``); the radius is configured in rad.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .zone_planner import Kinematics


@dataclass(frozen=True)
class SurveyParams:
    """Numbers of the survey (emloop/configs/tilt_index.yaml, block ``survey``)."""
    n_positions: int = 88
    radius_rad: float = 0.1643                       # phase-free default (spec 4.1 contract notes)
    sizes: tuple = (4, 8, 12, 20, 32, 88)
    centre_deg: tuple = (0.0, 0.0)
    max_step_rad: float = 0.3                        # intermediate stops of a move
    readback_tol_mrad: float = 0.2                   # |readback - target| accepted for a view
    bragg_inner_mrad: float = 0.09                   # excitation windows of the sensitive-view selection
    bragg_outer_mrad: float = 0.14
    bragg_plane_tol_mrad: float = 0.5
    bragg_max_views: int = 65
    bragg_min_extra: int = 3

    @classmethod
    def from_mapping(cls, d=None):
        d = dict(d or {})
        known = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def circle_positions(radius_rad: float, n_positions: int = 88, centre_deg=(0.0, 0.0)) -> np.ndarray:
    """(n_positions, 2) stage tilts (alpha, beta) in degrees."""
    i = np.arange(int(n_positions))
    r = math.degrees(float(radius_rad))
    th = 2.0 * math.pi * i / int(n_positions)
    return np.stack([centre_deg[0] + r * np.cos(th), centre_deg[1] + r * np.sin(th)], 1)


def subset_indices(n: int, n_positions: int = 88) -> list[int]:
    """Circle indices of the n-view set: ``round(k N / n)`` (halves round up). The 8-view set is the 4-view set
    plus one neighbour of each (two thirds of the 12-view set: four antipodal pairs), so 4 < 8 < 12 are nested."""
    n, N = int(n), int(n_positions)
    if n >= N:
        return list(range(N))
    if n == 8 and N % 4 == 0:
        twelve = subset_indices(12, N)
        return sorted(v for k, v in enumerate(twelve) if k % 3 != 2)
    return sorted({int(math.floor(k * N / n + 0.5)) % N for k in range(n)})


def move_path(a0: float, b0: float, a1: float, b1: float, max_step_rad: float = 0.03) -> list[tuple[float, float]]:
    """Straight line in (alpha, beta) deg from the current tilt to the target with stops at most ``max_step_rad``
    apart; the last entry is the target itself."""
    d = math.hypot(math.radians(a1 - a0), math.radians(b1 - b0))
    n = max(1, int(math.ceil(d / max(float(max_step_rad), 1e-9))))
    return [(a0 + (a1 - a0) * k / n, b0 + (b1 - b0) * k / n) for k in range(1, n + 1)]


@dataclass
class SurveyPlan:
    """View cache and growth rule of one survey. ``taken`` maps circle index -> readback (alpha, beta) deg."""
    params: SurveyParams = field(default_factory=SurveyParams)
    kin: Kinematics = field(default_factory=Kinematics)
    taken: dict = field(default_factory=dict)

    def positions(self) -> np.ndarray:
        return circle_positions(self.params.radius_rad, self.params.n_positions, self.params.centre_deg)

    def reachable(self, index: int) -> bool:
        a, b = self.positions()[int(index)]
        k = self.kin
        return (k.alpha_lim[0] + k.margin_deg <= a <= k.alpha_lim[1] - k.margin_deg
                and k.beta_lim[0] + k.margin_deg <= b <= k.beta_lim[1] - k.margin_deg)

    def record(self, index: int, alpha_read_deg: float, beta_read_deg: float) -> None:
        self.taken[int(index)] = (float(alpha_read_deg), float(beta_read_deg))

    def reset(self) -> None:
        """After a recovery (target lost and found again) stale views are never mixed with new ones."""
        self.taken.clear()

    def readback_ok(self, index: int, alpha_read_deg: float, beta_read_deg: float) -> bool:
        a, b = self.positions()[int(index)]
        return math.hypot(math.radians(alpha_read_deg - a), math.radians(beta_read_deg - b)) * 1e3 \
            <= self.params.readback_tol_mrad

    def current_size(self) -> int:
        """Largest configured set that is completely taken (0 if none)."""
        done = 0
        for n in self.params.sizes:
            if all(i in self.taken for i in subset_indices(n, self.params.n_positions) if self.reachable(i)):
                done = n
            else:
                break
        return done

    def next_size(self) -> int | None:
        """The next configured set size, or None when every position has been taken."""
        cur = self.current_size()
        for n in self.params.sizes:
            if n > cur:
                return n
        return None

    def views_for(self, n: int) -> list[dict]:
        """Views still to take for the n-view set, in ascending circle index: dicts(index, alpha, beta) in deg."""
        pos = self.positions()
        return [{"index": i, "alpha": float(pos[i, 0]), "beta": float(pos[i, 1])}
                for i in subset_indices(n, self.params.n_positions) if i not in self.taken and self.reachable(i)]

    def next_views(self) -> list[dict]:
        """Views to add for the next set size (empty when the circle is exhausted)."""
        n = self.next_size()
        return self.views_for(n) if n is not None else []

    def views_by_index(self, indices) -> list[dict]:
        pos = self.positions()
        return [{"index": int(i), "alpha": float(pos[int(i), 0]), "beta": float(pos[int(i), 1])}
                for i in sorted(set(int(j) for j in indices)) if int(i) not in self.taken and self.reachable(int(i))]


def bragg_sensitive_views(plan: SurveyPlan, planes_spec_mrad: np.ndarray, width_mrad: float,
                          tau_mrad=(0.0, 0.0)) -> list[int]:
    """Circle indices at which at least one of the given lattice planes (reciprocal vectors in the SPECIMEN frame,
    mrad) is within ``width_mrad`` of the exact Bragg condition: | |g . n| - |g|^2 / 2000 | < width, with n the
    incident-beam direction in the specimen frame at that view. Used to choose additional views that re-observe
    planes already seen (spec 2e.4, step 5)."""
    g = np.asarray(planes_spec_mrad, float).reshape(-1, 3)
    if not len(g):
        return []
    g2 = (g * g).sum(1)
    out = []
    for i, (a, b) in enumerate(plan.positions()):
        if not plan.reachable(i):
            continue
        n = plan.kin.stage_rotation(a, b).T @ np.array([tau_mrad[0] * 1e-3, tau_mrad[1] * 1e-3, 1.0])
        if (np.abs(np.abs(g @ n) - 0.0005 * g2) < float(width_mrad)).any():
            out.append(i)
    return out


def bragg_window_views(plan: SurveyPlan, planes_spec_mrad: np.ndarray, tau_mrad=(0.0, 0.0)):
    """Nested inner / outer view sets around the taken views (spec 2e.4, step 5). Returns (inner, outer, usable):
    sorted circle indices and whether the outer set is worth taking (not too large, enough new views)."""
    P = plan.params
    cur = set(plan.taken)
    inner = cur | set(bragg_sensitive_views(plan, planes_spec_mrad, P.bragg_inner_mrad, tau_mrad))
    outer = inner | set(bragg_sensitive_views(plan, planes_spec_mrad, P.bragg_outer_mrad, tau_mrad))
    usable = len(outer) <= P.bragg_max_views and len(outer) - len(inner) >= P.bragg_min_extra
    return sorted(inner), sorted(outer), bool(usable)
