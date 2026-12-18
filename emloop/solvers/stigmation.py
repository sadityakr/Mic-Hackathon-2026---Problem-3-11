"""Stigmation solver: from measured twofold astigmatism vectors (nm) to stigmator moves (vendor units). No pixels.

The response of the astigmatism to the stigmator is a 2x2 matrix M (nm per unit), measured with one probe step per
axis; the move that nulls a measured astigmatism a is -M⁻¹ a, capped in length."""
from __future__ import annotations

import numpy as np


def response(a0, a_x, a_y, step) -> np.ndarray:
    """M (nm per vendor unit), columns = change of the astigmatism vector per unit stigmator x / y."""
    a0 = np.asarray(a0, float)
    return np.column_stack([(np.asarray(a_x, float) - a0) / float(step), (np.asarray(a_y, float) - a0) / float(step)])


def usable(M, min_det=100.0, max_cond=10.0) -> bool:
    """A response is usable when the two probe steps moved the astigmatism measurably and independently."""
    M = np.asarray(M, float)
    return bool(np.all(np.isfinite(M)) and abs(np.linalg.det(M)) >= min_det and np.linalg.cond(M) <= max_cond)


def null_step(M, a, max_step) -> np.ndarray:
    """Stigmator move (vendor units) that nulls the astigmatism a (nm), capped at max_step in length."""
    dv = -np.linalg.solve(np.asarray(M, float), np.asarray(a, float))
    n = float(np.hypot(*dv))
    return dv * (float(max_step) / n) if n > float(max_step) else dv
