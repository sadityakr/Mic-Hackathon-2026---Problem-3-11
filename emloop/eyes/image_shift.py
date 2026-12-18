"""Image-shift eye: rigid displacement between two image frames, in nm in the detector frame.

Contract (ADR 0009): pixels + pixel size in, physical feature out.  The eye knows nothing about the
instrument: it does not know which control was changed between the two frames.  The solver attaches
the physical meaning (defocus x beam tilt, height x stage tilt, stage move).

Convention: the returned shift ``s = (sx, sy)`` [nm] is the displacement of the image CONTENT from
frame ``a`` to frame ``b``: ``b(x) ~ a(x - s)``.  x = column index (to the right), y = row index (down),
both scaled by the pixel size.  Detector frame, as returned by the camera (row 0 = top).

Method: background flattening (high-pass), mild low-pass against shot noise, apodisation, generalised
(partially whitened) cross-correlation, sub-pixel refinement by a local upsampled DFT.  Uncertainty and
validity come from the correlation peak: peak-to-sidelobe ratio (PSR), the ratio to the second-highest
peak, and the local curvature.  Optional weights (mask) suppress regions whose contrast is expected to
change between the frames (e.g. a crystalline particle under beam tilt).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

EYE_ID = "image_shift"
EYE_VERSION = "0.1"


@dataclass(frozen=True)
class ShiftFeature:
    """Physical feature: image displacement b relative to a."""
    shift_nm: np.ndarray            # (2,) [sx, sy] nm, detector frame
    cov_nm2: np.ndarray             # (2, 2)
    valid: bool
    quality: dict = field(default_factory=dict)   # psr, peak_ratio, sigma_px, shift_px, ...
    quantity: str = "image_shift"
    unit: str = "nm"
    frame: str = "detector"
    source: str = "%s@%s" % (EYE_ID, EYE_VERSION)


def _gblur(x, sigma):
    """Gaussian blur by FFT (periodic boundary; cost independent of sigma)."""
    ny, nx = x.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.rfftfreq(nx)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))
    return np.fft.irfft2(np.fft.rfft2(x) * g, s=x.shape)


def _prep(img, weights, hp_sigma, lp_sigma):
    f = np.asarray(img, dtype=np.float64)
    if weights is None:
        w = np.ones_like(f)
    else:
        w = np.clip(np.asarray(weights, dtype=np.float64), 0, 1)
    # normalised background (weighted Gaussian), robust to masked areas
    num = _gblur(f * w, hp_sigma)
    den = _gblur(w, hp_sigma) + 1e-9
    bg = num / den
    g = (f - bg) / np.sqrt(np.maximum(bg, 1.0))          # Poisson-normalised contrast
    if lp_sigma > 0:
        g = ndimage.gaussian_filter(g, lp_sigma)
    g = g * w
    # Tukey-like apodisation
    ny, nx = g.shape
    def tukey(n, a=0.25):
        x = np.linspace(0, 1, n)
        t = np.ones(n)
        e = x < a / 2
        t[e] = 0.5 * (1 + np.cos(2 * np.pi / a * (x[e] - a / 2)))
        e = x > 1 - a / 2
        t[e] = 0.5 * (1 + np.cos(2 * np.pi / a * (x[e] - 1 + a / 2)))
        return t
    g = g * np.outer(tukey(ny), tukey(nx))
    return g - g.mean()


def _upsampled_peak(F, r0, c0, up=20, half=1.5):
    """Refine the correlation peak near integer (r0, c0) by a local upsampled inverse DFT of F."""
    ny, nx = F.shape
    n = int(np.ceil(half * 2 * up)) + 1
    rr = r0 + (np.arange(n) - n // 2) / up
    cc = c0 + (np.arange(n) - n // 2) / up
    ky = np.fft.fftfreq(ny)
    kx = np.fft.fftfreq(nx)
    Er = np.exp(2j * np.pi * np.outer(rr, ky))      # (n, ny)
    Ec = np.exp(2j * np.pi * np.outer(kx, cc))      # (nx, n)
    C = (Er @ F @ Ec).real
    i, j = np.unravel_index(np.argmax(C), C.shape)
    return rr[i], cc[j], C


def measure_shift(a, b, pixel_nm, weights=None, max_shift_px=None, hp_sigma=None, lp_sigma=1.0,
                  whiten=0.0, psr_min=7.0, ratio_min=1.25, up=20, whiten_noise=0.0):
    """Image shift of b relative to a.  Returns ShiftFeature (nm, detector frame).

    weights: optional array in [0, 1] (same shape) that down-weights regions; applied to both frames.
    max_shift_px: restrict the peak search to |shift| <= this (prior from the solver, physical hint).
    whiten: exponent p of the generalised cross-correlation F_a F_b* / |F_a F_b|^p (0 = plain XC, 1 = phase corr).
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("frames must have the same shape")
    ny, nx = a.shape
    hp = hp_sigma if hp_sigma is not None else max(ny, nx) / 16.0
    ga = _prep(a, weights, hp, lp_sigma)
    gb = _prep(b, weights, hp, lp_sigma)
    Fa = np.fft.fft2(ga)
    Fb = np.fft.fft2(gb)
    X = Fb * np.conj(Fa)
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2)
    # noise-adaptive whitening: phase correlation where the signal dominates, plain cross-correlation where
    # shot noise dominates.  The noise floor is the cross-power level at high k, after the low-pass in _prep.
    mag = np.abs(X)
    hi = k > 0.30
    noise = float(np.median(np.sqrt(np.abs(Fa[hi]) ** 2 * np.abs(Fb[hi]) ** 2))) if hi.any() else 0.0
    if lp_sigma > 0:      # _prep low-passed the frames: estimate the floor from the white part before the filter
        noise = float(np.median(mag[(k > 0.05) & (k < 0.5)]))
    X = X / (mag + noise * whiten_noise + 1e-30) ** whiten
    X = X * np.exp(-(k / 0.35) ** 4)
    C = np.fft.ifft2(X).real
    C = np.fft.fftshift(C)
    cy, cx = ny // 2, nx // 2
    search = C.copy()
    if max_shift_px is not None:
        yy, xx = np.mgrid[:ny, :nx]
        search[np.hypot(yy - cy, xx - cx) > max_shift_px] = -np.inf
    r0, c0 = np.unravel_index(np.argmax(search), C.shape)
    peak = C[r0, c0]
    # sidelobe statistics outside an exclusion radius
    excl = 5
    yy, xx = np.ogrid[:ny, :nx]
    far = np.hypot(yy - r0, xx - c0) > excl
    side = C[far]
    mu, sd = side.mean(), side.std() + 1e-30
    psr = float((peak - mu) / sd)
    s2 = search.copy()
    s2[~far] = -np.inf
    second = float(np.max(s2))
    ratio = float((peak - mu) / max(second - mu, 1e-30))
    # sub-pixel refinement on the unshifted spectrum
    rr, cc, Cu = _upsampled_peak(X, r0 - cy, c0 - cx, up=up)
    dy, dx = rr, cc
    # curvature of the upsampled surface -> peak width (px)
    i, j = np.unravel_index(np.argmax(Cu), Cu.shape)
    h = 1.0 / up
    try:
        cxx = (Cu[i, j + 1] - 2 * Cu[i, j] + Cu[i, j - 1]) / h ** 2
        cyy = (Cu[i + 1, j] - 2 * Cu[i, j] + Cu[i - 1, j]) / h ** 2
        wx = np.sqrt(max(-Cu[i, j] / min(cxx, -1e-30), 1e-6))
        wy = np.sqrt(max(-Cu[i, j] / min(cyy, -1e-30), 1e-6))
    except IndexError:
        wx = wy = 1.0
    # heuristic 1-sigma: peak width / PSR, floored at the upsampling step (calibrate on library pairs)
    sig_x = max(wx / max(psr, 1e-3), 0.5 / up)
    sig_y = max(wy / max(psr, 1e-3), 0.5 / up)
    valid = bool(psr >= psr_min and ratio >= ratio_min and np.isfinite(dx) and np.isfinite(dy))
    if max_shift_px is not None and np.hypot(dx, dy) > max_shift_px:
        valid = False
    shift_px = np.array([dx, dy])
    return ShiftFeature(
        shift_nm=shift_px * pixel_nm,
        cov_nm2=np.diag([(sig_x * pixel_nm) ** 2, (sig_y * pixel_nm) ** 2]),
        valid=valid,
        quality=dict(psr=psr, peak_ratio=ratio, sigma_px=float(np.hypot(sig_x, sig_y) / np.sqrt(2)),
                     shift_px=[float(dx), float(dy)], width_px=[float(wx), float(wy)], pixel_nm=float(pixel_nm)),
    )


def central_mask(shape, radius_px, soft_px=4.0, centre=None):
    """Weights that are 0 inside a disc (e.g. a centred particle) and 1 outside, with a soft edge."""
    ny, nx = shape
    cy, cx = centre if centre is not None else (ny / 2.0, nx / 2.0)
    yy, xx = np.ogrid[:ny, :nx]
    r = np.hypot(yy - cy, xx - cx)
    return np.clip((r - radius_px) / soft_px, 0, 1)


class ImageShiftEye:
    """Eye protocol wrapper.  observe([a, b]) -> [Feature('image_shift')] ; observe([a, b, c, ...]) -> one feature per
    frame relative to frames[0].  hints: optional 'particle_offset' Feature (detector nm) -> masked out with a disc
    of radius hints['mask_radius_nm'] (contrast of a crystal changes under beam tilt). hints['field_radius_frac']:
    only a disc of this radius (fraction of the frame size) around the frame centre is compared;
    hints['max_shift_nm']: bound on the displacement."""
    id = EYE_ID
    version = EYE_VERSION
    accepts = frozenset({"image"})
    produces = frozenset({"image_shift"})
    requires = frozenset()

    def __init__(self, **params):
        self.params = params

    def observe(self, frames, change=None, hints=None):
        from emloop.core.types import Feature
        hints = hints or {}
        a = frames[0]
        px = float(a.sampling.pixel)
        w = None
        po = hints.get("particle_offset")
        r_nm = hints.get("mask_radius_nm")
        if po is not None and r_nm:
            v = np.asarray(po.value if hasattr(po, "value") else po, float)[:2]
            ny, nx = a.pixels.shape
            w = central_mask(a.pixels.shape, float(r_nm) / px, centre=(ny / 2 + v[1] / px, nx / 2 + v[0] / px))
        fr = hints.get("field_radius_frac")
        if fr:                                   # keep a disc around the frame centre (a stationary rim stays out)
            ny, nx = a.pixels.shape
            disc = 1.0 - central_mask(a.pixels.shape, float(fr) * min(ny, nx))
            w = disc if w is None else w * disc
        kw = dict(self.params)
        if hints.get("max_shift_nm"):            # physical bound on the displacement (from the solver)
            kw["max_shift_px"] = float(hints["max_shift_nm"]) / px
        out = []
        for b in frames[1:]:
            f = measure_shift(a.pixels, b.pixels, px, weights=w, **kw)
            out.append(Feature(quantity="image_shift", value=f.shift_nm, unit="nm", cov=f.cov_nm2, frame="detector",
                               valid=f.valid, source=f.source, inputs=(a.id, b.id), quality=f.quality))
        return out
