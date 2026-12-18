"""Synthetic beam-rocking series for offline tests: a crystal near a zone, the forward model ``edmore_twobeam`` with
the frame's beam tilt in the place of the incident-beam tilt, rendered on a circular screen. Independent of the
solver's reduced (2-dof) model: the spots come from the full 3-d ``predict_spots``."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "zone_axis"))
import diffraction_model as dm  # noqa: E402

LAM = dm.wavelength_nm(300.0)


def crystal(u_mrad, roll_deg=20.0, phase="MgO", zone=(0, 0, 1)):
    """R_c (crystal -> specimen at stage 0,0) whose zone ``zone`` points along (u_x, u_y, 1) in the beam frame."""
    ph = dm.load_phase(phase)
    z = np.asarray(zone, float) @ ph.A
    z = z / np.linalg.norm(z)
    a = np.cross(z, [1.0, 0.3, 0.1]); a /= np.linalg.norm(a)
    C = np.stack([a, np.cross(z, a), z], axis=1)               # crystal columns -> zone frame
    r = math.radians(roll_deg)
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    v = np.array([u_mrad[0] * 1e-3, u_mrad[1] * 1e-3, 1.0]); v /= np.linalg.norm(v)
    x = np.cross([0, 1.0, 0], v); x /= np.linalg.norm(x)
    T = np.stack([x, np.cross(v, x), v], axis=1)               # zone frame -> beam frame, z -> v
    return T @ Rz @ C.T


def ring(radius, n, centre=(0.0, 0.0), phase0=0.0):
    phi = phase0 + np.arange(n) * 2 * np.pi / n
    return np.asarray(centre, float) + radius * np.c_[np.cos(phi), np.sin(phi)]


def spots(R_c, tilt, t_nm=12.0, phase="MgO", tau=(0.0, 0.0)):
    ph = dm.load_phase(phase)
    r = dm.predict_spots(ph, R_c, 0.0, 0.0, tau=(tilt[0] + tau[0], tilt[1] + tau[1]), t=t_nm)
    return r["pos"], r["I"]


def render(R_c, tilts, n=512, px=0.33, t_nm=12.0, walk=0.0 + 0.0j, beam_gain=1.0, beam0=(6.0, -4.0), lattice_offset=(0.0, 0.0),
           total=4e6, noise=3.0, sigma_px=2.2, seed=0, static=((120.0, 300.0, 600.0),), phase="MgO", beam_peak=6e4):
    """Frames (F, n, n) with: transmitted beam at beam0 + beam_gain * tilt (mrad from the frame centre, y up);
    reflections at beam + pos + lattice_offset + walk * tilt; a static artifact; a circular screen; noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2
    out = []
    for d in np.asarray(tilts, float):
        img = np.full((n, n), 20.0)
        b = np.asarray(beam0) + beam_gain * d
        bx, by = c + b[0] / px, c - b[1] / px
        img += beam_peak * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * sigma_px ** 2))
        pos, I = spots(R_c, d, t_nm, phase)
        w = complex(walk) * complex(*d)
        for p, i in zip(pos, I):
            if i < 1e-5:
                continue
            x = bx + (p[0] + lattice_offset[0] + w.real) / px
            y = by - (p[1] + lattice_offset[1] + w.imag) / px
            if not (4 < x < n - 5 and 4 < y < n - 5):
                continue
            img += total * i / (2 * np.pi * sigma_px ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma_px ** 2))
        for sx, sy, amp in static:
            img += amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sigma_px ** 2))
        img = np.where(np.hypot(xx - c, yy - c) < n / 2 - 2, img, 0.0)
        out.append(img + rng.normal(0.0, noise, img.shape))
    return np.array(out)
