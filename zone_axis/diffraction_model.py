"""Offline fast nano-beam diffraction model for challenge 3.11 (zone-axis alignment). No twin server needed.

Mirrors EDMORE main  vendor/talos-twin/tem_twin3/multiscale/beams.py (ReflectionSet) and engine.py diffraction():
  spot position  theta_g = lam * G_beam[:2] (rad) + tau,   G_beam = G_cryst @ R^T,  R = stage_rotation(a,b) @ R_c,
  stage_rotation = rot_y(b) @ rot_x(a),   s_g = -(gz + lam g^2 / 2),  gz = G_beam . (tau_x, tau_y, 1)
  two-beam (Howie-Whelan) per reflection with q = sigma |V_g| / pi (1 + i kappa), kappa = 0.08, gamma = sqrt(s^2+q^2)
  |phi_g|^2 = |q|^2 sin^2(pi gamma t)/|gamma|^2   (exact twin formula incl. the exp(i pi s t) phase, irrelevant for |.|^2)
  phi_0 = prod_g [cos(pi gamma t) - i s sin(pi gamma t)/gamma] ; total renormalised per column if |phi0|^2+sum|phig|^2 > 1.
NEW in twin main (nano-beam discs, radius <= 100 nm): the pattern is the average over >= 64x64 sample columns of the
illuminated disc, each with the LOCAL projected thickness of the particle, so  I_g = sum_k w_k |phi_g(s_g, t_k)|^2
(transmitted beam attenuated per column).  Here: ``thickness_columns`` gives (t_k, w_k) for flat / sphere / wedge shapes.
Wide discs use one mean thickness (tmean = vol/a_proj) like the old model -> pass shape='flat'.

Conventions: positions in mrad, x right, y up (image rows run downwards in the twin pattern: v = -y).
Reciprocal vectors in 1/nm, no 2 pi.  V_g in volts.  lambda in nm.

RULES GRAY ZONE: the Fourier potentials V_g (structure factors, scattering factors, Debye-Waller from the CIFs) come from
the twin's crystal code via ONE function, ``build_vg_table_from_twin`` (used only to create the .npz cache in
zone_axis/vg_cache/).  Everything else here is independent.  For a pure-offline use ship the cache files.
"""
from __future__ import annotations

import itertools
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "vg_cache"
PHASES = ["MgO", "Au", "Ag", "ZnO", "graphite", "hBN", "Fe2O3_hematite", "FeO"]
KAPPA = 0.08
G_MAX, V_MIN, N_MAX = 12.0, 0.05, 400          # twin ReflectionSet defaults (1/nm, volt, count)


# ------------------------------------------------------------------ physics constants
def wavelength_nm(kv):
    V = kv * 1e3
    return 12.2643 / math.sqrt(V * (1 + 0.97848e-6 * V)) / 10


def sigma_rad_per_Vnm(kv):
    m0, e, h, c = 9.1093837e-31, 1.602176634e-19, 6.62607015e-34, 2.99792458e8
    V = kv * 1e3
    m = m0 * (1 + e * V / (m0 * c * c))
    lam = wavelength_nm(kv) * 1e-9
    return 2 * math.pi * m * e * lam / (h * h) * 1e-9


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def stage_rotation(alpha_deg, beta_deg):
    """Specimen -> beam frame (same as multiscale/fields.py)."""
    return rot_y(math.radians(beta_deg)) @ rot_x(math.radians(alpha_deg))


def expm_so3(w):
    """Rotation matrix of rotation vector w (rad)."""
    th = float(np.linalg.norm(w))
    if th < 1e-14:
        return np.eye(3)
    k = np.asarray(w, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def rotation_angle(R):
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))


# ------------------------------------------------------------------ phases
class Phase:
    """Reflection list + Fourier potentials of one crystal phase (cached .npz)."""

    def __init__(self, name, A, hkl, G, V, V0=0.0):
        self.name = name
        self.A = np.asarray(A, float)              # direct lattice vectors (rows, Angstrom, crystal Cartesian)
        self.hkl, self.G, self.V, self.V0 = np.asarray(hkl, float), np.asarray(G, float), np.asarray(V, complex), V0
        self.g = np.linalg.norm(self.G, axis=1)
        self.absV = np.abs(self.V)
        self.B = np.linalg.inv(self.A).T           # reciprocal rows, 1/Angstrom
        self._ops = None

    def __len__(self):
        return len(self.g)

    @property
    def ops(self):
        if self._ops is None:
            self._ops = proper_ops(self)
        return self._ops


_PH = {}


def load_phase(name):
    """Load a phase from the cache (builds the cache via the twin the first time: gray zone, see module doc)."""
    if name in _PH:
        return _PH[name]
    f = CACHE / ("%s.npz" % name)
    if not f.exists():
        build_vg_table_from_twin(name)
    d = dict(np.load(f))
    ph = Phase(name, d["A"], d["hkl"], d["G"], d["V"], float(d["V0"]))
    if "ops" in d:
        ph._ops = d["ops"]
    else:                                          # compute once (~1 s) and store with the table
        d["ops"] = ph.ops
        np.savez(f, **d)
    _PH[name] = ph
    return ph


def build_vg_table_from_twin(name, out=None):
    """GRAY ZONE: V_g and cell of a twin material, via the twin's own crystal code (offline; not a server call).
    Writes the same reflection selection as the twin ReflectionSet (g <= 12/nm, |V| >= 0.05 V, 400 strongest)."""
    import sys
    repo = HERE.parent
    sys.path.insert(0, str(repo))
    from MLM3_Challenges.mlm3 import edmore
    edmore.setup()
    from tem_twin3.multiscale import materials as M
    from tem_twin3.multiscale.beams import ReflectionSet
    m = M.material(name)
    rs = ReflectionSet(m, 300)
    CACHE.mkdir(exist_ok=True)
    out = Path(out) if out else CACHE / ("%s.npz" % name)
    np.savez(out, A=np.asarray(m.structure.A, float), hkl=rs.hkl, G=rs.G, V=rs.V, V0=float(m.V0))
    return out


# ------------------------------------------------------------------ symmetry (intensity-invariant proper rotations)
def proper_ops(phase, tol=1e-3):
    """Proper rotations (Cartesian crystal frame) that map the lattice onto itself AND leave |V_g| invariant: the
    orientation ambiguity of any intensity pattern (Laue-group rotations).  Found from integer matrices in the (A) basis."""
    A = phase.A
    metric = A @ A.T
    # integer matrices M with  M metric M^T = metric  -> rotation matrices Q = A^T M^T A^-T ... brute force on small entries
    cand = np.array(list(itertools.product(range(-2, 3), repeat=9)), dtype=np.int8).reshape(-1, 3, 3)
    Mf = cand.astype(float)
    det = np.linalg.det(Mf)
    keep = np.abs(det - 1) < 1e-9
    Mf = Mf[keep]
    d = np.einsum("nij,jk,nlk->nil", Mf, metric, Mf) - metric
    Mf = Mf[np.abs(d).reshape(len(Mf), -1).max(1) < 1e-3 * np.abs(metric).max()]
    ops = []
    hk = phase.hkl
    key = {tuple(np.round(h).astype(int)): a for h, a in zip(hk, phase.absV)}
    for M in Mf:
        # direct lattice vectors transform  a_i -> sum_j M_ij a_j  (rows of A):  Q^T acting on columns: A' = M A = A Q^T
        Q = np.linalg.solve(A, M @ A).T                # A Q^T = M A  ->  Q^T = A^-1 M A
        if not np.allclose(Q @ Q.T, np.eye(3), atol=1e-6):
            continue
        # hkl' = hkl M^-T for reflections;  check |V| invariance on the strongest reflections
        Minv_T = np.linalg.inv(M).T
        ok = True
        for h, a in list(key.items())[:60]:
            h2 = tuple(np.round(np.array(h) @ Minv_T).astype(int))
            if h2 in key and abs(key[h2] - a) > 0.02 * a + 1e-3:
                ok = False
                break
            if h2 not in key and a > 0.3:
                ok = False
                break
        if ok:
            ops.append(Q)
    return np.array(ops) if ops else np.eye(3)[None]


# ------------------------------------------------------------------ thickness distribution
def thickness_columns(T, shape="flat", n=8):
    """(t_k nm, w_k) columns of the local projected thickness over the illuminated particle for max thickness T.
    flat: one column; sphere: t = T sqrt(1-x), x uniform (disc area); wedge: t uniform in (0, T); cube45: mix."""
    if shape == "flat" or n <= 1:
        return np.array([float(T)]), np.array([1.0])
    x = (np.arange(n) + 0.5) / n
    if shape == "sphere":
        return T * np.sqrt(1 - x), np.full(n, 1.0 / n)
    if shape == "wedge":
        return T * x, np.full(n, 1.0 / n)
    raise ValueError(shape)


# ------------------------------------------------------------------ forward model
def excitation(G_beam, lam, g2, tau_mrad=(0.0, 0.0)):
    tx, ty = tau_mrad[0] * 1e-3, tau_mrad[1] * 1e-3
    gz = G_beam[:, 2] + tx * G_beam[:, 0] + ty * G_beam[:, 1]
    return -(gz + 0.5 * lam * g2)


def amplitudes(q, s, t, w=None):
    """Two-beam intensities for columns t (K,) and excitation errors s (G,):  returns I_g (K,G) (renormalised per column)
    and I_0 (K,) (the transmitted fraction)."""
    t = np.asarray(t, float)[:, None]
    s = s[None, :]
    q = q[None, :]
    gam = np.sqrt(s * s + q * q)
    gam = np.where(np.abs(gam) < 1e-12, 1e-12, gam)
    arg = math.pi * gam * t
    sn = np.sin(arg) / gam
    phig2 = np.abs(q * sn) ** 2
    phi0 = np.prod(np.cos(arg) - 1j * s * sn, axis=1)
    p02 = np.abs(phi0) ** 2
    tot = p02 + phig2.sum(1)
    f = np.where(tot > 1, 1 / tot, 1.0)
    return phig2 * f[:, None], p02 * f


def predict_spots(phase, R_c, alpha=0.0, beta=0.0, tau=(0.0, 0.0), t=10.0, shape="flat", columns=None, kv=300.0,
                  kappa=KAPPA, thresh=0.02, min_I=1e-8, all_reflections=False, n_cols=8):
    """Spots of one particle with orientation R_c (crystal -> specimen) at stage tilts (alpha, beta) deg.
    t: (max) thickness nm; shape selects the thickness columns (see thickness_columns), or pass columns=(t_k, w_k).
    Returns dict: pos (n,2) mrad relative to the transmitted beam, pos_abs = pos + tau, I (n,) fractions of the incident
    intensity per spot, hkl, s (1/nm), I0 (transmitted fraction, per column average), cols.
    all_reflections=True keeps every reflection of the list (fixed length, used by the fit)."""
    lam = wavelength_nm(kv)
    sig = sigma_rad_per_Vnm(kv)
    tk, wk = columns if columns is not None else thickness_columns(t, shape, n_cols)
    Rb = stage_rotation(alpha, beta) @ np.asarray(R_c)
    Gb = phase.G @ Rb.T
    s = excitation(Gb, lam, phase.g ** 2, tau)
    q = sig * phase.absV / math.pi * (1 + 1j * kappa)
    # reflections that can be noticeably excited (twin ReflectionSet.active)
    qa = np.abs(q)
    amp = np.minimum(qa / np.sqrt(s * s + qa * qa), math.pi * qa * float(np.max(tk)))
    act = amp > thresh
    I = np.zeros(len(s))
    Ig, I0 = amplitudes(q[act], s[act], tk) if act.any() else (np.zeros((len(tk), 0)), np.ones(len(tk)))
    I[act] = wk @ Ig
    T0 = float(wk @ I0)
    pos = Gb[:, :2] * lam * 1e3
    sel = np.ones(len(I), bool) if all_reflections else I > min_I
    return {"pos": pos[sel], "pos_abs": pos[sel] + np.asarray(tau, float), "I": I[sel], "hkl": phase.hkl[sel], "s": s[sel],
            "I0": T0, "Gb": Gb[sel]}


def beam_direction_crystal(R_c, alpha, beta):
    """Unit beam direction in the crystal Cartesian frame."""
    return (stage_rotation(alpha, beta) @ np.asarray(R_c)).T @ np.array([0.0, 0.0, 1.0])


def render_pattern(spots, n=256, field_mrad=80.0, sigma_px=1.2, tau=(0, 0)):
    """Crude image of a spot list (gaussian spots, rows downwards) for plots/debugging."""
    P = np.zeros((n, n))
    pxm = field_mrad / n
    yy, xx = np.mgrid[:n, :n]
    for (x, y), I in zip(spots["pos_abs"], spots["I"]):
        u, v = x / pxm + (n - 1) / 2, -y / pxm + (n - 1) / 2
        if 0 <= u < n and 0 <= v < n:
            P += I * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * sigma_px ** 2))
    return P
