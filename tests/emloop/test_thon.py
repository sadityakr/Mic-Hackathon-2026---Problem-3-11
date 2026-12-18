"""Thon-ring eye on synthetic amorphous-film images with known defocus and twofold astigmatism."""
import numpy as np
import pytest

from emloop.eyes import thon

LAM, CS = 0.001969, 1.3e6          # 300 kV, Cs 1.3 mm (nm)


def film(d0, a, b, n=512, px=0.175, dose=None, seed=0):
    """Weak-phase amorphous film imaged with defocus d(φ) = d0 + a cos2φ + b sin2φ; optional Poisson dose per px."""
    rng = np.random.default_rng(seed)
    obj = np.fft.fft2(rng.normal(size=(n, n)))
    f = np.fft.fftfreq(n, d=px)
    kx, ky = np.meshgrid(f, -f)
    k2, phi = kx ** 2 + ky ** 2, np.arctan2(ky, kx)
    dphi = d0 + a * np.cos(2 * phi) + b * np.sin(2 * phi)
    chi = np.pi * LAM * dphi * k2 + 0.5 * np.pi * CS * LAM ** 3 * k2 ** 2
    env = np.exp(-(k2 / 4.0 ** 2))
    img = 1.0 + 0.1 * np.real(np.fft.ifft2(obj * 2 * np.sin(chi) * env))
    if dose is not None:
        img = rng.poisson(np.clip(img, 0, None) * dose).astype(float)
    return img


@pytest.mark.parametrize("d0,a,b", [(-900.0, 0.0, 0.0), (-900.0, 120.0, -60.0), (-1200.0, -200.0, 150.0)])
def test_recovers_defocus_and_astigmatism_noise_free(d0, a, b):
    r = thon.measure([film(d0, a, b)], 0.175, LAM, CS)
    assert r is not None
    assert abs(r["defocus_nm"] - d0) < 15
    assert abs(r["astig_nm"][0] - a) < 15 and abs(r["astig_nm"][1] - b) < 15


def test_recovers_with_shot_noise_when_frames_are_summed():
    imgs = [film(-1000.0, 150.0, 80.0, dose=50, seed=s) for s in range(3)]
    r = thon.measure(imgs, 0.175, LAM, CS)
    assert r is not None
    assert abs(r["defocus_nm"] + 1000.0) < 25 and abs(r["astig_nm"][0] - 150) < 25 and abs(r["astig_nm"][1] - 80) < 25


def test_returns_none_without_rings():
    rng = np.random.default_rng(1)
    assert thon.measure([rng.poisson(5.0, size=(512, 512)).astype(float)], 0.175, LAM, CS) is None
