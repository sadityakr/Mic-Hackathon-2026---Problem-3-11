"""Belief: the hidden-state blackboard solvers share. v0: per-key mean + covariance, no cross terms."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Belief:
    mean: dict[str, np.ndarray] = field(default_factory=dict)
    cov: dict[str, np.ndarray] = field(default_factory=dict)
    history: list[str] = field(default_factory=list)            # trace event ids / causes that changed it
    notes: dict[str, Any] = field(default_factory=dict)         # non-numeric state (e.g. selected candidate id)

    def set(self, key: str, mean, cov, cause: str = "") -> None:
        m = np.atleast_1d(np.asarray(mean, float))
        c = np.asarray(cov, float)
        if c.ndim == 0 or c.size == 1 and m.size == 1:
            c = np.atleast_2d(c)
        elif c.ndim == 1:
            c = np.diag(c)
        self.mean[key], self.cov[key] = m, c
        if cause:
            self.history.append("%s:%s" % (key, cause))

    def has(self, key: str, max_sigma: float | None = None) -> bool:
        if key not in self.mean:
            return False
        return max_sigma is None or bool(np.all(self.sigma(key) <= max_sigma))

    def sigma(self, key: str) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(np.atleast_2d(self.cov[key])), 0, None))

    def get(self, key: str, default=None):
        return self.mean.get(key, default)

    def snapshot(self) -> dict:
        return {k: {"mean": self.mean[k].tolist(), "sigma": self.sigma(k).tolist()} for k in self.mean} | \
            ({"notes": {k: v for k, v in self.notes.items() if isinstance(v, (str, int, float, bool, type(None)))}}
             if self.notes else {})
