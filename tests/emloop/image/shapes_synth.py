"""Small synthetic frames for the ridge / plate eyes and the object-class stages (no recorded frames in git)."""
import numpy as np
from scipy import ndimage as ndi


def noise(size, seed=0, base=400.0, sd=15.0):
    return base + np.random.default_rng(seed).normal(0, sd, (size, size))


def _coords(size, x, y, angle_deg):
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    c = (size - 1) / 2.0
    a = np.radians(angle_deg)
    dx, dy = xx - (c + x), yy - (c + y)
    return dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)        # along, across


def needle(img, x, y, angle_deg, length, width, amp=70.0):
    """A defocused rod: dark rim inside, bright fringe outside (midpoint (x, y) px from the centre)."""
    t, u = _coords(img.shape[0], x, y, angle_deg)
    d = np.maximum(np.abs(t) - length / 2.0, np.abs(u) - width / 2.0)       # signed distance to the rectangle
    img += -amp * np.exp(-0.5 * ((d + 1.0) / 0.9) ** 2) + 0.8 * amp * np.exp(-0.5 * ((d - 1.2) / 0.9) ** 2)
    return img


def thin_line(img, x, y, angle_deg, length, amp=20.0):
    """A one-pixel dark line (a tube at survey sampling): per-pixel contrast about the noise (sd 15), as recorded."""
    t, u = _coords(img.shape[0], x, y, angle_deg)
    img += -amp * np.exp(-0.5 * (u / 0.6) ** 2) * (np.abs(t) <= length / 2.0)
    return img


def strand(img, x0, curvature=0.0012, width=14.0, amp=110.0):
    """A support strand crossing the frame top to bottom (curved, strong fringes on both edges)."""
    size = img.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    centre = x0 + curvature * (yy - size / 2.0) ** 2
    d = np.abs(xx - centre) - width / 2.0
    img += -amp * np.exp(-0.5 * ((d + 1.0) / 0.9) ** 2) + 0.8 * amp * np.exp(-0.5 * ((d - 1.2) / 0.9) ** 2)
    return img


def polygon(img, x, y, radius, n=3, rot_deg=10.0, amp=80.0):
    """A plate outline: regular n-gon of circumradius ``radius`` px, dark rim inside, bright fringe outside."""
    size = img.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    c = (size - 1) / 2.0
    d = np.full((size, size), -1e9)
    for k in range(n):                                             # half-plane distances -> signed distance (convex)
        a = np.radians(rot_deg + (k + 0.5) * 360.0 / n)
        d = np.maximum(d, (xx - c - x) * np.cos(a) + (yy - c - y) * np.sin(a) - radius * np.cos(np.pi / n))
    img += -amp * np.exp(-0.5 * ((d + 1.0) / 0.9) ** 2) + 0.8 * amp * np.exp(-0.5 * ((d - 1.2) / 0.9) ** 2)
    return img


def blur(img, s=0.6):
    return ndi.gaussian_filter(img, s)
