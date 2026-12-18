"""Thon-ring eye: defocus and two-fold astigmatism from the power spectrum of images of an amorphous region.

Pixels in, physics out: ``measure(images, px_nm, wavelength_nm, cs_nm)`` fits, across 24 angular sectors of the
averaged power spectrum, one twofold defocus curve d(φ) = d0 + a·cos 2φ + b·sin 2φ to the Thon-ring oscillation
sin²χ(k), χ = π λ d k² + ½ π Cs λ³ k⁴ (d < 0 underfocus). Returns the mean defocus d0 and the astigmatism vector (a, b)
in nm with a fit quality, or None when no ring system fits (no amorphous film, too little dose, too close to focus).
The rings must be dense enough to fit: measure at a defocus of several hundred nm, not at Scherzer.

Ported from tem_studio/tools/live_agent_run.py (_measure_thon_astigmatism, observe-only) with the astigmatism range
widened (the twin's hidden objective astigmatism reaches a few hundred nm) and the defocus search configurable."""
from __future__ import annotations

from typing import Iterable

import numpy as np

SECTORS = 24


def power_spectrum(images: Iterable[np.ndarray], tile_px: int | None = 256) -> np.ndarray:
    """Hann-windowed power spectrum, averaged over the images (all the same square size). With ``tile_px``, each
    image's spectrum is the per-pixel MEDIAN over half-overlapping tiles: a particle or straight edge in a few tiles
    (whose streaks would swamp the rings in some directions) drops out; the rings of the film are in every tile."""
    imgs = [np.asarray(im, dtype=np.float64) for im in images]
    n = imgs[0].shape[0]
    t = int(tile_px) if tile_px and 2 * int(tile_px) <= n else n
    w = np.outer(np.hanning(t), np.hanning(t))
    out = []
    for im in imgs:
        ps = [np.abs(np.fft.fftshift(np.fft.fft2((p - p.mean()) * w))) ** 2
              for y in range(0, n - t + 1, max(1, t // 2)) for x in range(0, n - t + 1, max(1, t // 2))
              for p in (im[y:y + t, x:x + t],)]
        out.append(np.median(ps, axis=0))
    return np.mean(out, axis=0)


def measure(images, px_nm: float, wavelength_nm: float, cs_nm: float, defocus_range_nm=(-3000.0, 200.0),
            max_astig_nm: float = 400.0, min_quality: float = 0.30, k_band=(0.25, 0.92),
            tile_px: int | None = 256) -> dict | None:
    """Fit defocus and twofold astigmatism to the Thon rings; None if no ring system fits."""
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.ndimage import map_coordinates
    from scipy.optimize import minimize

    P = power_spectrum(images, tile_px)
    n = P.shape[0]
    lam, cs = float(wavelength_nm), float(cs_nm)
    c = n // 2
    jj, ii = np.indices(P.shape)
    kx = (ii - c) / (n * px_nm)
    ky = -(jj - c) / (n * px_nm)
    k = np.hypot(kx, ky)
    ang = np.mod(np.arctan2(ky, kx), np.pi)
    kmax = 0.5 / px_nm
    kb = np.linspace(k_band[0] * kmax, k_band[1] * kmax, 72)
    band = (k >= kb[0]) & (k < kb[-1])
    rb = np.clip(np.searchsorted(kb, k[band]) - 1, 0, len(kb) - 2)
    sb = np.clip((ang[band] / np.pi * SECTORS).astype(int), 0, SECTORS - 1)
    logP = np.log(P[band] + 1e-12)
    prof = np.zeros((SECTORS, len(kb) - 1))
    cnt = np.zeros_like(prof)
    np.add.at(prof, (sb, rb), logP)
    np.add.at(cnt, (sb, rb), 1)
    prof /= np.maximum(cnt, 1)
    kc = 0.5 * (kb[1:] + kb[:-1])
    pad = np.pad(prof, ((0, 0), (5, 5)), mode="edge")
    bg = sliding_window_view(pad, 11, axis=1).mean(axis=2)
    osc = prof - bg
    osc = (osc - osc.mean(axis=1, keepdims=True)) / (osc.std(axis=1, keepdims=True) + 1e-9)
    step = 4.0
    d = np.arange(defocus_range_nm[0], defocus_range_nm[1], step)
    chi = np.pi * lam * d[:, None] * kc[None, :] ** 2 + 0.5 * np.pi * cs * lam ** 3 * kc[None, :] ** 4
    model = np.sin(chi) ** 2
    model = (model - model.mean(axis=1, keepdims=True)) / (model.std(axis=1, keepdims=True) + 1e-9)
    score = osc @ model.T / osc.shape[1]                       # sector x trial defocus
    theta = (np.arange(SECTORS) + 0.5) * np.pi / SECTORS
    X = np.column_stack([np.ones(SECTORS), np.cos(2 * theta), np.sin(2 * theta)])
    # coarse joint search: one twofold curve across all sectors (sector maxima alone lock onto unrelated rings)
    grid = np.arange(-max_astig_nm, max_astig_nm + 1e-9, max(15.0, max_astig_nm / 12))
    offsets = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
    offsets = offsets[np.hypot(offsets[:, 0], offsets[:, 1]) <= max_astig_nm]
    shifts = np.rint(offsets @ X[:, 1:].T / step).astype(int)  # (n_offsets, sectors)
    lo = int(np.ceil(max_astig_nm / step)) + 1
    hi = len(d) - lo
    if hi <= lo:
        return None
    centres = np.arange(lo, hi, 2)
    joint = np.zeros((len(centres), len(offsets)))
    for j in range(SECTORS):
        joint += score[j, centres[:, None] + shifts[None, :, j]]
    i, h = np.unravel_index(joint.argmax(), joint.shape)
    start = np.r_[d[centres[i]], offsets[h]]

    def loss(p):
        coords = np.array([np.arange(SECTORS), np.clip((X @ p - d[0]) / step, 0, len(d) - 1)])
        return -map_coordinates(score, coords, order=1).mean()

    span = max(25.0, grid[1] - grid[0])
    coef = minimize(loss, start, method="Powell", bounds=list(zip(start - span, start + span))).x
    quality = -loss(coef)
    if quality < min_quality or np.hypot(*coef[1:]) > max_astig_nm:
        return None
    # refine on the full half-plane without sector rounding (opposite frequencies of a real image are conjugates)
    use = ky[band] > 0
    phi = ang[band][use]
    k2 = k[band][use] ** 2
    basis = np.stack((np.ones_like(phi), np.cos(2 * phi), np.sin(2 * phi)))
    phase = (2 * np.pi * lam * k2) * basis
    spherical = np.pi * cs * lam ** 3 * k2 ** 2
    data = np.clip(logP[use] - bg[sb[use], rb[use]], -3.0, 2.0)
    data = data - data.mean()

    def objective(p):
        t = np.einsum("i,ij->j", p, phase) + spherical
        return float(np.sum(data * np.cos(t)) / len(t)), -(np.einsum("ij,j->i", phase, data * np.sin(t))) / len(t)

    ref = minimize(objective, coef, jac=True, method="L-BFGS-B", bounds=list(zip(coef - 10, coef + 10)))
    if ref.success and np.max(np.abs(ref.x - coef)) < 9.9 and np.hypot(*ref.x[1:]) <= max_astig_nm:
        coef = ref.x
    return {"defocus_nm": float(coef[0]), "astig_nm": (float(coef[1]), float(coef[2])),
            "astig_amp_nm": float(np.hypot(coef[1], coef[2])), "quality": float(quality)}
