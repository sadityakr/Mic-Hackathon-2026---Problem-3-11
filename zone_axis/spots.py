"""Spot extraction from a nano-beam diffraction pattern image (challenge 3.11).  Offline numpy/scipy only.

    result = extract_spots(img, kernel, mrad_per_px, centre_guess=None, beamstop=False, ...)
    result["pos"]   (n,2) mrad relative to the transmitted beam, x right, y UP (image rows run down: y = -(row-row0))
    result["I"]     (n,)  integrated counts of every diffracted spot (background-subtracted, kernel-normalised)
    result["sigma_I"], result["snr"], result["beam"] = dict(centre_px=(col,row), I, ok)
    result["pattern"]  = dict(pos=..., I=...) ready for orientation_fit (alpha/beta are added by the caller).

Method
 1. matched filter: zero-mean version of the beam kernel (kz = k - mean(k) inside its window) cross-correlated with the image
    (FFT).  A_hat = corr / sum(kz*k)  is the amplitude (counts) of a kernel copy; a smooth amorphous halo cancels (zero-mean).
    Poisson variance of A_hat from the smoothed image.  Detection = local maxima of SNR = A_hat/sigma above `snr_min`.
 2. transmitted beam: the strongest peak near `centre_guess` (image centre by default).  With a beam stop (x0.01 shadow on the
    transmitted beam) the beam is NOT the brightest peak: use beamstop=True -> the peak nearest the guess within `beam_search_px`
    (even when weak), else the brightest.  If no peak is found there, the guess itself is used (beam['ok'] = False).
 3. refine each spot: sub-pixel position by parabolic interpolation of the filter map, then a linear LSQ (Poisson weights) of
    [shifted kernel, 1, x, y] over a window -> amplitude (integrated counts for a unit-sum kernel) with local plane background.
 4. convert px -> mrad relative to the beam, optionally drop spots closer than `min_sep_px` to a stronger one.

Gray zone: none (pure image processing; no twin internals).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve


# ------------------------------------------------------------------ kernels
def disc_kernel(radius_px=3.0, blur_px=1.0, size=None):
    """Unit-sum nano-beam disc (flat top of radius radius_px, gaussian edge blur blur_px) - a typical beam kernel."""
    size = size or int(2 * (radius_px + 4 * blur_px) + 3) | 1
    y, x = np.mgrid[:size, :size] - (size - 1) / 2
    r = np.hypot(x, y)
    k = 0.5 * (1 - np.vectorize(__import__("math").erf)((r - radius_px) / (blur_px * 2 ** 0.5 + 1e-9)))
    return k / k.sum()


def estimate_kernel(img, centre_px, half=9, bg_ring=2):
    """Kernel from the image itself (use only when the transmitted beam is not shadowed): cutout around the centre minus the
    edge-ring median, clipped at 0, unit sum."""
    c, r = int(round(centre_px[0])), int(round(centre_px[1]))
    cut = img[r - half:r + half + 1, c - half:c + half + 1].astype(float)
    ring = np.concatenate([cut[:bg_ring].ravel(), cut[-bg_ring:].ravel(), cut[:, :bg_ring].ravel(), cut[:, -bg_ring:].ravel()])
    k = np.clip(cut - np.median(ring), 0, None)
    return k / k.sum()


def shift_kernel(k, dx, dy):
    return ndi.shift(k, (dy, dx), order=3, mode="constant")


# ------------------------------------------------------------------ main
def _matched(img, kernel):
    kz = kernel - kernel.mean()
    den = float((kz * kernel).sum())
    A = fftconvolve(img, kz[::-1, ::-1], mode="same") / den
    # Poisson variance of A_hat: sum(kz^2 * lambda) / den^2  with lambda = locally smoothed counts
    lam = np.clip(fftconvolve(img, np.ones((5, 5)) / 25.0, mode="same"), 0.05, None)
    var = fftconvolve(lam, (kz ** 2)[::-1, ::-1], mode="same") / den ** 2
    return A, np.sqrt(np.clip(var, 1e-12, None))


def _peaks(snr, snr_min, min_sep):
    mx = ndi.maximum_filter(snr, size=int(min_sep) | 1)
    r, c = np.nonzero((snr == mx) & (snr > snr_min))
    return r, c


def _parabolic(A, r, c):
    if r < 1 or c < 1 or r >= A.shape[0] - 1 or c >= A.shape[1] - 1:
        return 0.0, 0.0
    def one(m, p0, pp):
        d = m - 2 * p0 + pp
        return 0.0 if abs(d) < 1e-12 else float(np.clip(0.5 * (m - pp) / d, -0.7, 0.7))
    return one(A[r, c - 1], A[r, c], A[r, c + 1]), one(A[r - 1, c], A[r, c], A[r + 1, c])


def fit_spot(img, kernel, c0, r0, half=None, n_iter=2):
    """Refine (col,row) and amplitude of one kernel copy with a local plane background by iterated linear LSQ.
    Returns (col, row, amplitude, sigma_amp)."""
    kh = kernel.shape[0] // 2
    half = half or kh + 3
    c, r = float(c0), float(r0)
    ci, ri = int(round(c)), int(round(r))
    if ri - half < 0 or ci - half < 0 or ri + half >= img.shape[0] or ci + half >= img.shape[1]:
        return c, r, float("nan"), float("nan")
    win = img[ri - half:ri + half + 1, ci - half:ci + half + 1].astype(float)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    pad = np.zeros_like(win)
    amp, sig = 0.0, float("nan")
    lam_w = ndi.uniform_filter(win, 5, mode="nearest").ravel()      # Poisson weights from the smoothed data (raw weights bias low)
    for _ in range(n_iter + 1):
        k = shift_kernel(kernel, c - ci, r - ri)
        kp = pad.copy()
        s = half - kh
        kp[s:s + kernel.shape[0], s:s + kernel.shape[1]] = k
        Xm = np.stack([kp.ravel(), np.ones(win.size), xx.ravel(), yy.ravel()], 1)
        w = 1 / np.sqrt(np.clip(lam_w, 1.0, None))
        sol, *_ = np.linalg.lstsq(Xm * w[:, None], win.ravel() * w, rcond=None)
        cov = np.linalg.inv((Xm * w[:, None] ** 2).T @ Xm + 1e-12 * np.eye(4))
        amp, sig = float(sol[0]), float(np.sqrt(max(cov[0, 0], 0)))
        if _ == n_iter:
            break
        # position update: gradient of the model w.r.t. shift (finite difference), 2-parameter Gauss-Newton
        eps = 0.2
        base = (Xm @ sol)
        lam_w = np.clip(base, 0.5, None)
        g = []
        for dx, dy in ((eps, 0), (0, eps)):
            k2 = shift_kernel(kernel, c - ci + dx, r - ri + dy)
            kp2 = pad.copy()
            kp2[s:s + kernel.shape[0], s:s + kernel.shape[1]] = k2
            g.append((kp2.ravel() - kp.ravel()) / eps * sol[0])
        Jm = np.stack(g, 1) * w[:, None]
        res = (win.ravel() - base) * w
        step, *_ = np.linalg.lstsq(Jm, res, rcond=None)
        c += float(np.clip(step[0], -0.5, 0.5))
        r += float(np.clip(step[1], -0.5, 0.5))
    return c, r, amp, sig


def extract_spots(img, kernel, mrad_per_px, centre_guess=None, beamstop=False, snr_min=5.0, min_sep_px=None,
                  beam_search_px=12.0, max_spots=200, edge_px=None):
    img = np.asarray(img, float)
    ny, nx = img.shape
    kh = kernel.shape[0] // 2
    min_sep = min_sep_px or max(5.0, 1.6 * kernel.shape[0] / 2)
    edge = edge_px if edge_px is not None else kh + 3
    A, sA = _matched(img, kernel)
    snr = A / sA
    snr[:edge] = 0
    snr[-edge:] = 0
    snr[:, :edge] = 0
    snr[:, -edge:] = 0
    rr, cc = _peaks(snr, snr_min, min_sep)
    guess = np.array(centre_guess if centre_guess is not None else ((nx - 1) / 2, (ny - 1) / 2), float)
    # --- transmitted beam
    beam = {"ok": False, "centre_px": tuple(guess), "I": float("nan")}
    if len(rr):
        d = np.hypot(cc - guess[0], rr - guess[1])
        near = d <= beam_search_px
        if beamstop or centre_guess is not None:
            cand = np.nonzero(near)[0]
        else:
            cand = np.arange(len(rr))
        if len(cand):
            j = cand[np.argmin(d[cand])] if beamstop else cand[np.argmax(A[rr[cand], cc[cand]])]
            beam["ok"] = True
            dx, dy = _parabolic(A, rr[j], cc[j])
            beam["centre_px"] = (cc[j] + dx, rr[j] + dy)
    else:
        pass
    bc, br, bamp, bsig = fit_spot(img, kernel, *beam["centre_px"])
    if beam["ok"] or np.isfinite(bamp):
        beam.update(centre_px=(bc, br), I=bamp, sigma_I=bsig)
    # --- diffracted spots
    order = np.argsort(-snr[rr, cc])[:max_spots + 1]
    spots = []
    for j in order:
        c0, r0 = cc[j], rr[j]
        if np.hypot(c0 - beam["centre_px"][0], r0 - beam["centre_px"][1]) < min_sep:
            continue                                                   # the beam itself
        dx, dy = _parabolic(A, r0, c0)
        c, r, amp, sig = fit_spot(img, kernel, c0 + dx, r0 + dy)
        if not np.isfinite(amp) or amp <= 0 or amp / max(sig, 1e-9) < snr_min * 0.6:
            continue
        spots.append((c, r, amp, sig, snr[r0, c0]))
    spots = np.array(spots).reshape(-1, 5)
    ox, oy = beam["centre_px"]
    pos = np.stack([(spots[:, 0] - ox) * mrad_per_px, -(spots[:, 1] - oy) * mrad_per_px], 1)
    out = {"pos": pos, "I": spots[:, 2], "sigma_I": spots[:, 3], "snr": spots[:, 4], "beam": beam,
           "pos_px": spots[:, :2]}
    tot = float(spots[:, 2].sum()) if len(spots) else 1.0
    out["I_rel"] = spots[:, 2] / tot                                  # absolute scale unknown: intensities relative to the spot sum
    out["pattern"] = {"pos": pos, "I": spots[:, 2], "I_rel": out["I_rel"], "tau": (0.0, 0.0)}
    return out


# ------------------------------------------------------------------ synthetic patterns (for tests)
def render_pattern(n, centre_px, spots_px, spots_I, kernel, halo_counts=0.0, halo_sigma_px=40.0, beam_I=0.0, beam_scale=1.0,
                   rng=None):
    """Poisson image: kernel copies (sub-pixel placed, total counts spots_I) + transmitted beam (beam_I*beam_scale) + amorphous
    halo (gaussian-ish, total counts halo_counts, centred on the beam).  Returns (image, truth dict)."""
    rng = np.random.default_rng() if rng is None else rng
    img = np.zeros((n, n))
    kh = kernel.shape[0] // 2

    def paste(c, r, I):
        ci, ri = int(round(c)), int(round(r))
        if ri - kh < 0 or ci - kh < 0 or ri + kh >= n or ci + kh >= n:
            return
        img[ri - kh:ri + kh + 1, ci - kh:ci + kh + 1] += I * shift_kernel(kernel, c - ci, r - ri)
    for (c, r), I in zip(spots_px, spots_I):
        paste(c, r, I)
    paste(centre_px[0], centre_px[1], beam_I * beam_scale)
    if halo_counts > 0:
        yy, xx = np.mgrid[:n, :n]
        h = np.exp(-np.hypot(xx - centre_px[0], yy - centre_px[1]) / halo_sigma_px)
        img += halo_counts * h / h.sum()
    img = np.clip(img, 0, None)
    return rng.poisson(img).astype(float), {"centre_px": centre_px, "spots_px": np.asarray(spots_px), "I": np.asarray(spots_I)}
