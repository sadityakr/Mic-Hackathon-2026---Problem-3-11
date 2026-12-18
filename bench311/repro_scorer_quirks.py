"""Minimal reproduction of two interacting quirks in the official 3.11 scorer (no twin needed).

    cd MLM3_Challenges && EDMORE=/data/aditya/Projects/other/EDMORE-upstream \
        <python> ../bench311/repro_scorer_quirks.py

The twin's ground truth exposes each particle's orientation matrix rounded to 5 decimals
(multiscale/components.py: ``Rc.round(5)``), and ``zone_misorientation`` (mlm3/zone_axis.py) computes
``acos(min(1, |d . beam| / |d|))`` with ``beam = (R_stage @ Rc).T @ z`` NOT normalised.  With a rounded Rc, |beam|
differs from 1 by up to ~1e-5:
  * |beam| < 1: the official angle has a floor sqrt(2 (1 - |beam|)), a few mrad, even when exactly on the zone;
  * |beam| > 1: within sqrt(2 (|beam| - 1)) of the zone the clipped cosine is 1, the angle is exactly 0.0, and
    ``max(0, 1 - (mis or 1e9) / 10)`` turns that perfect alignment into a score of 0.
"""
import math
import sys

import numpy as np

sys.path.insert(0, ".")
from mlm3 import zone_axis as za  # noqa: E402
from tem_twin3 import multiscale as ms  # noqa: E402
from tem_twin3.multiscale import fields as fl  # noqa: E402


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def score_factor(mis):
    return max(0.0, 1 - (mis or 1e9) / 10.0)          # the scorer's orientation factor, verbatim


st = ms.material("MgO").structure                     # cubic: [001] is a zone axis
rng = np.random.default_rng(0)
print("case  |beam|-1     official_mrad  true_mrad  official_factor")
for k in range(8):
    R_true = rot(rng.normal(size=3), math.radians(rng.uniform(1, 4)))   # a cube a few degrees off [001]
    R_round = R_true.round(5)                                            # what the twin's truth gives the scorer
    # stage tilts that put the true [001] exactly on the beam: R_s(a, b) @ (R_true @ c) = z
    v = R_true @ np.array([0, 0, 1.0])
    a = math.degrees(math.atan2(v[1], v[2]))           # rot_x(a) brings v into the xz plane
    w = fl.stage_rotation(a, 0) @ v
    b = -math.degrees(math.atan2(w[0], w[2]))
    beam_true = (fl.stage_rotation(a, b) @ R_true).T @ np.array([0, 0, 1.0])
    true_mrad = 1e3 * math.atan2(np.linalg.norm(np.cross(beam_true, [0, 0, 1])), abs(beam_true[2]))
    mis, uvw = za.zone_misorientation(R_round, st, a, b)
    nb = np.linalg.norm((fl.stage_rotation(a, b) @ R_round).T @ np.array([0, 0, 1.0])) - 1
    print("%d     %+.2e   %8.4f       %.1e    %.3f" % (k, nb, mis, true_mrad, score_factor(mis)))
print("Every case is exactly on [001] (true_mrad ~ 0).  Expected official factor 1.0; observed: a floor of a few mrad"
      " when |beam| < 1, and factor 0 (mis == 0.0 -> 'mis or 1e9') when |beam| > 1.")
