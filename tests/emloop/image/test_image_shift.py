"""Image-shift eye: sign convention, sub-pixel accuracy, validity on featureless frames, masking."""
import numpy as np

from emloop.eyes.image_shift import central_mask, measure_shift


def _texture(n=256, seed=0):
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(n, n)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
    return 1000 + 200 * np.fft.ifft2(f * np.exp(-(k / 0.15) ** 2)).real


def _fshift(img, sx, sy):
    ny, nx = img.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    return np.fft.ifft2(np.fft.fft2(img) * np.exp(-2j * np.pi * (kx * sx + ky * sy))).real


def test_sign_and_subpixel():
    rng = np.random.default_rng(1)
    a0 = _texture()
    b0 = _fshift(a0, 3.3, -1.7)          # content moves +3.3 px right, 1.7 px up
    a = rng.poisson(a0).astype(float)
    b = rng.poisson(b0).astype(float)
    f = measure_shift(a, b, pixel_nm=2.0)
    assert f.valid
    assert np.allclose(f.shift_nm, [6.6, -3.4], atol=0.5)


def test_invalid_on_noise():
    rng = np.random.default_rng(2)
    a = rng.poisson(1000, size=(256, 256)).astype(float)
    b = rng.poisson(1000, size=(256, 256)).astype(float)
    f = measure_shift(a, b, pixel_nm=1.0)
    assert not f.valid


def test_mask_ignores_changing_centre():
    rng = np.random.default_rng(3)
    a0 = _texture(seed=4)
    b0 = _fshift(a0, 2.0, 1.0)
    w = central_mask(a0.shape, 40)
    b0 = b0.copy()
    b0[88:168, 88:168] = _texture(seed=9)[88:168, 88:168]     # central object changes completely
    f = measure_shift(rng.poisson(a0).astype(float), rng.poisson(b0).astype(float), 1.0, weights=w)
    assert f.valid
    assert np.allclose(f.shift_nm, [2.0, 1.0], atol=0.3)
