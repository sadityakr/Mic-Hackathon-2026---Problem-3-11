"""Friedel-balance eye: a diffraction frame -> per Friedel pair (g, -g) the normalised intensity asymmetry.

D_g = (I_g - I_-g) / (I_g + I_-g), with sigma from the spot fits. Exactly on a zone axis every ZOLZ pair is balanced
(two-beam and kinematic: s_g = s_-g), whatever the phase or thickness; the sign of D_g versus tilt depends on thickness
(Pendelloesung), so a solver must calibrate the slope per pair (tilt cross, model-free) or with a forward model.
Detector frame, mrad, y up. Knows nothing of controls, holder angles or the specimen.
"""
from __future__ import annotations

import numpy as np

from . import spots as _spots  # noqa: F401  (namespace package import once core v0 lands)

EYE_ID = "friedel"
VERSION = "0.1"


def pair_balance(res) -> dict:
    """From a spots.SpotResult: g (k,2) mrad of the '+' member (canonical half-plane), D (k,), sigma_D (k,), wsum (k,)."""
    g, D, sD, W = [], [], [], []
    for i, j in res.pairs:
        a, b = (i, j)
        p = res.pos[a]
        if p[0] < 0 or (p[0] == 0 and p[1] < 0):
            a, b = b, a
        Ia, Ib = float(res.I[a]), float(res.I[b])
        sa, sb = float(res.sigma_I[a]), float(res.sigma_I[b])
        S = Ia + Ib
        if S <= 0:
            continue
        d = (Ia - Ib) / S
        sd = 2.0 * np.hypot(Ib * sa, Ia * sb) / S ** 2
        g.append(res.pos[a]); D.append(d); sD.append(sd); W.append(S)
    return {"g": np.array(g).reshape(-1, 2), "D": np.array(D), "sigma_D": np.array(sD), "sum": np.array(W)}


def observe(pixels, mrad_per_px, frame_id="", **kw):
    res = _spots.observe_pattern(pixels, mrad_per_px, **kw)
    pb = pair_balance(res)
    k = len(pb["D"])
    return [dict(quantity="friedel_balance", value=pb, unit="-", cov=np.diag(pb["sigma_D"] ** 2) if k else np.zeros((0, 0)),
                 frame="detector", valid=k >= 2, source=f"{EYE_ID}@{VERSION}", inputs=(frame_id,),
                 quality={"n_pairs": float(k)})], res


def match_pairs(gs: list[np.ndarray], tol_mrad: float = 0.6):
    """Indices of pairs present in every frame of a series (the reference is the first frame): list of index tuples."""
    out = []
    for i, g in enumerate(gs[0]):
        idx = [i]
        for G in gs[1:]:
            if len(G) == 0:
                break
            d = np.linalg.norm(G - g, axis=1)
            dn = np.linalg.norm(G + g, axis=1)
            j = int(np.argmin(np.minimum(d, dn)))
            if min(d[j], dn[j]) > tol_mrad:
                break
            idx.append(j if d[j] <= dn[j] else -(j + 1))     # negative: stored with the opposite sign convention
        if len(idx) == len(gs):
            out.append(tuple(idx))
    return out
