"""Independent electron scattering factors and crystal Fourier potentials (Lobato & Van Dyck 2014).

Pure published crystallography + parameterized neutral-atom electron scattering amplitudes:
    I. Lobato & D. Van Dyck, "An accurate parameterization for scattering factors, electron
    densities and electrostatic potentials for neutral atoms that obey all physical constraints",
    Acta Cryst. A 70, 636-649 (2014).

Formula (Eq. 12 of Lobato & Van Dyck 2014):
    f_e(g) = sum_{i=1}^{5} a_i * (2 + b_i * g^2) / (1 + b_i * g^2)^2   [Angstrom]
where g = 1/d = 2 sin(theta) / lambda is the scattering vector magnitude in Angstrom^-1.

Crystal Fourier potential (rest-mass electrostatic potential, Volts):
    V_g = (h^2 / (2 pi m_0 e Omega)) * F_g
        = (47.877647... / Omega [A^3]) * F_g [A]
    F_g = sum_j f_{e,j}(g) * exp(-B_j * (g / 2)^2) * exp(+2 pi i * h . r_j)
where Omega = |det(A)| is the unit-cell volume in A^3 and B_j = 8 pi^2 <u^2> is the
isotropic room-temperature Debye-Waller factor in A^2. The relativistic electron mass
factor gamma = 1 + e V / (m_0 c^2) enters through the interaction constant
``sigma_rad_per_Vnm(kv)``.

Conventions (compatible with ``zone_axis.diffraction_model.Phase``):
    - Direct lattice matrix ``A``: (3, 3) rows in Angstrom, crystal Cartesian frame.
      Hexagonal/trigonal cells use the standard a1 || +x, a2 at 120 deg in the xy-plane,
      c || +z setting.
    - Reciprocal lattice matrix ``B = inv(A).T``: (3, 3) rows in Angstrom^-1 (no 2 pi).
    - Reciprocal vectors ``G = hkl @ B * 10``: (N, 3) in nm^-1 (no 2 pi).
    - ``V``: (N,) complex Fourier potentials in Volts; ``V0``: mean inner potential in Volts.

Published crystal data and room-temperature (293-300 K) Debye-Waller B_iso sources:
    - MgO (rocksalt, Fm-3m): a = 4.2117 A; B_Mg = 0.30, B_O = 0.35 A^2
      (Tsirelson et al., Acta Cryst. B 54, 8, 1998; Gao & Peng, Acta Cryst. A 55, 926, 1999).
    - Au (FCC, Fm-3m): a = 4.0782 A; B_Au = 0.62 A^2
      (Sears & Shelley, Acta Cryst. A 47, 441, 1991; Peng et al., Acta Cryst. A 52, 456, 1996).
    - Ag (FCC, Fm-3m): a = 4.0853 A; B_Ag = 0.72 A^2
      (Sears & Shelley, Acta Cryst. A 47, 441, 1991; Peng et al., Acta Cryst. A 52, 456, 1996).
    - ZnO (wurtzite, P6_3mc): a = 3.2498 A, c = 5.2066 A, u = 0.3820; B_Zn = B_O = 0.45 A^2
      (Kisi & Elcombe, Acta Cryst. C 45, 1867, 1989).
    - Fe2O3_hematite (corundum, R-3c hex setting): a = 5.0356 A, c = 13.7489 A,
      z_Fe = 0.3553, x_O = 0.3059; B_Fe = 0.32, B_O = 0.37 A^2
      (Blake et al., Am. Mineral. 51, 123, 1966; Finger & Hazen, J. Appl. Phys. 51, 5362, 1980).
    - FeO (wustite, Fm-3m): a = 4.307 A; B_Fe = B_O = 0.50 A^2
      (Wyckoff, Crystal Structures; Peng et al., Acta Cryst. A 52, 456, 1996).
    - graphite (2H, P6_3/mmc): a = 2.464 A, c = 6.711 A; B_C = 0.40 A^2
      (Trucano & Chen, Nature 258, 136, 1975).
    - hBN (AA' 2H, P6_3/mmc): a = 2.504 A, c = 6.661 A; B_B = B_N = 0.40 A^2
      (Pease, Acta Cryst. 5, 356, 1952; Solozhenko et al., J. Phys. Chem. Solids 56, 1339, 1995).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

# ------------------------------------------------------------------ constants (CODATA 2018)
_H_SI = 6.62607015e-34            # J s
_M0_SI = 9.1093837015e-31         # kg
_E_SI = 1.602176634e-19           # C
_C_SI = 299792458.0               # m / s
# h^2 / (2 pi m_0 e) in V * Angstrom^2 (~47.877647 V A^2)
_POTENTIAL_PREFACTOR_VA2 = (_H_SI ** 2 / (2.0 * math.pi * _M0_SI * _E_SI)) * 1e20

PHASES: tuple[str, ...] = (
    "MgO",
    "Au",
    "Ag",
    "ZnO",
    "Fe2O3_hematite",
    "FeO",
    "graphite",
    "hBN",
)

SCATTERING_MODELS: tuple[str, ...] = ("lobato", "vg_cache")

# Default TEM reflection-selection cutoffs (1/nm, Volts, max count)
G_MAX_DEFAULT = 12.0
V_MIN_DEFAULT = 0.05
N_MAX_DEFAULT = 400


# ------------------------------------------------------------------ relativistic electron optics
def wavelength_nm(kv: float = 300.0) -> float:
    """Relativistic de Broglie electron wavelength in nm at accelerating voltage ``kv`` (kV)."""
    V = float(kv) * 1e3
    if V <= 0.0:
        raise ValueError(f"Accelerating voltage kv must be positive, got {kv}")
    return _H_SI / math.sqrt(2.0 * _M0_SI * _E_SI * V * (1.0 + _E_SI * V / (2.0 * _M0_SI * _C_SI ** 2))) * 1e9


def sigma_rad_per_Vnm(kv: float = 300.0) -> float:
    """Relativistic electron interaction constant sigma in rad / (V * nm) at ``kv`` (kV)."""
    V = float(kv) * 1e3
    gamma = 1.0 + _E_SI * V / (_M0_SI * _C_SI ** 2)
    m = _M0_SI * gamma
    lam_m = wavelength_nm(kv) * 1e-9
    return 2.0 * math.pi * m * _E_SI * lam_m / (_H_SI ** 2) * 1e-9


# ------------------------------------------------------------------ Lobato & Van Dyck (2014) Table 1
# Maps element symbol -> (a[5], b[5]) with a_i in Angstrom, b_i in Angstrom^2,
# from I. Lobato & D. Van Dyck, Acta Cryst. A 70, 636-649 (2014), Table 1 / supplementary data.
LOBATO_2014: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "B": (
        (1.47279248639329, -0.401933042199387, 0.305998956982689, 0.0196144217173168, 0.0009771771060882),
        (3.74974048281819, 0.588066536139673, 0.515639613103011, 0.121377570080603, 0.0680982412160313),
    ),
    "C": (
        (124.466088621343, -220.352857078963, 195.235352280479, -98.1079361269799, 0.0142023041213623),
        (2.42120849256005, 2.30537943752425, 2.04851932106564, 1.93352552917547, 0.0768976818478339),
    ),
    "N": (
        (58.1327150702556, -147.542409087812, 130.143065649639, -39.6195674084154, 0.010595776333148),
        (1.70044856413471, 1.5590385260174, 1.41576827473146, 1.27841818205455, 0.0565587798474805),
    ),
    "O": (
        (29.9474045242362, -77.6101266255278, 99.8817764623144, -51.2127005505673, 0.00819618954446032),
        (1.3028398788001, 1.15794105258309, 1.00988549338025, 0.943327971433266, 0.0433197611321825),
    ),
    "Mg": (
        (4.85501047687149, -2.66220906476843, 0.478001236085108, -0.0702307064692064, 0.00398905828104019),
        (5.94639273842456, 4.17130312520697, 0.398269808150374, 0.161886185837474, 0.0195345056363103),
    ),
    "Fe": (
        (3.79810090836859, -91.6893549381687, 91.4454252155429, 0.0272754344027604, 0.00030337985438377),
        (5.31712645899433, 1.49713094884748, 1.4680924180441, 0.0427247850128954, 0.00332791855231874),
    ),
    "Zn": (
        (2.46637110499459, -61.4678541332537, 62.0176945237481, 0.0164160173931416, 0.00017248711759538),
        (4.91028078493815, 0.967898520322992, 0.951283834775355, 0.0269600967667566, 0.00234109611046253),
    ),
    "Ag": (
        (1.55317216680389, 2.63930364699988, 0.142015486956788, 0.0010085046009976, 1.9463842997e-07),
        (8.15620235758956, 1.21600887481801, 0.0790098864915873, 0.00296547901363949, 0.00017459309591915),
    ),
    "Au": (
        (1.6759346706487, 3.00486602969729, 0.595340013161635, 0.0117163186623094, 4.296782976398e-05),
        (5.52231093211402, 1.38007223007196, 0.162229237655945, 0.00901814890416575, 0.00037927766747767),
    ),
}

_LOBATO_ARRAYS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    sym: (np.asarray(ab[0], dtype=float), np.asarray(ab[1], dtype=float))
    for sym, ab in LOBATO_2014.items()
}


def lobato_fe(symbol: str, g_inv_angstrom: np.ndarray | float) -> np.ndarray:
    """Neutral-atom electron scattering amplitude f_e(g) in Angstrom (Lobato & Van Dyck 2014).

    Parameters
    ----------
    symbol : str
        Element symbol (must be present in ``LOBATO_2014``).
    g_inv_angstrom : array-like or float
        Scattering vector magnitude ``g = 1/d = 2 sin(theta) / lambda`` in Angstrom^-1.

    Returns
    -------
    np.ndarray
        Electron scattering amplitude ``f_e(g)`` in Angstrom, same shape as ``g_inv_angstrom``.
    """
    if symbol not in _LOBATO_ARRAYS:
        raise KeyError(f"Element {symbol!r} not in LOBATO_2014 table (available: {sorted(LOBATO_2014)})")
    a, b = _LOBATO_ARRAYS[symbol]
    g = np.asarray(g_inv_angstrom, dtype=float)
    bg2 = b * (g[..., None] ** 2)
    denom = (1.0 + bg2) ** 2
    return np.sum(a * (2.0 + bg2) / denom, axis=-1)


# ------------------------------------------------------------------ published crystal definitions
def _cubic_lattice(a: float) -> np.ndarray:
    return np.diag([float(a), float(a), float(a)])


def _hexagonal_lattice(a: float, c: float) -> np.ndarray:
    """Standard hexagonal/trigonal Cartesian cell: a1 || +x, a2 at 120 deg, c || +z."""
    return np.array(
        [
            [a, 0.0, 0.0],
            [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0],
            [0.0, 0.0, c],
        ],
        dtype=float,
    )


def _fcc_sites(symbol: str, b_iso: float) -> tuple[tuple[str, tuple[float, float, float], float], ...]:
    return tuple((symbol, pos, b_iso) for pos in ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)))


def _rocksalt_sites(
    cation: str, b_cat: float, anion: str, b_an: float
) -> tuple[tuple[str, tuple[float, float, float], float], ...]:
    cat = _fcc_sites(cation, b_cat)
    an = tuple(
        (anion, ((p[0] + 0.5) % 1.0, (p[1] + 0.5) % 1.0, (p[2] + 0.5) % 1.0), b_an)
        for _, p, _ in cat
    )
    return cat + an


def _hematite_sites(
    z_fe: float = 0.3553, x_o: float = 0.3059, b_fe: float = 0.32, b_o: float = 0.37
) -> tuple[tuple[str, tuple[float, float, float], float], ...]:
    """Corundum (alpha-Fe2O3, space group R-3c #167, hexagonal obverse setting, Z=6)."""
    r_shifts = ((0.0, 0.0, 0.0), (2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0))
    fe_12c = ((0.0, 0.0, z_fe), (0.0, 0.0, 0.5 - z_fe), (0.0, 0.0, 1.0 - z_fe), (0.0, 0.0, 0.5 + z_fe))
    o_18e = (
        (x_o, 0.0, 0.25),
        (0.0, x_o, 0.25),
        (1.0 - x_o, 1.0 - x_o, 0.25),
        (1.0 - x_o, 0.0, 0.75),
        (0.0, 1.0 - x_o, 0.75),
        (x_o, x_o, 0.75),
    )
    sites: list[tuple[str, tuple[float, float, float], float]] = []
    for sx, sy, sz in r_shifts:
        for px, py, pz in fe_12c:
            sites.append(("Fe", ((px + sx) % 1.0, (py + sy) % 1.0, (pz + sz) % 1.0), b_fe))
        for px, py, pz in o_18e:
            sites.append(("O", ((px + sx) % 1.0, (py + sy) % 1.0, (pz + sz) % 1.0), b_o))
    return tuple(sites)


# Crystal structure table: phase_name -> (A (3x3 Angstrom), sites ((symbol, frac_xyz, B_iso_A2), ...))
_CRYSTAL_STRUCTURES: dict[str, tuple[np.ndarray, tuple[tuple[str, tuple[float, float, float], float], ...]]] = {
    "MgO": (_cubic_lattice(4.2117), _rocksalt_sites("Mg", 0.30, "O", 0.35)),
    "Au": (_cubic_lattice(4.0782), _fcc_sites("Au", 0.62)),
    "Ag": (_cubic_lattice(4.0853), _fcc_sites("Ag", 0.72)),
    "ZnO": (
        _hexagonal_lattice(3.2498, 5.2066),
        (
            ("Zn", (1.0 / 3.0, 2.0 / 3.0, 0.0), 0.45),
            ("Zn", (2.0 / 3.0, 1.0 / 3.0, 0.5), 0.45),
            ("O", (1.0 / 3.0, 2.0 / 3.0, 0.3820), 0.45),
            ("O", (2.0 / 3.0, 1.0 / 3.0, 0.8820), 0.45),
        ),
    ),
    "Fe2O3_hematite": (_hexagonal_lattice(5.0356, 13.7489), _hematite_sites()),
    "FeO": (_cubic_lattice(4.307), _rocksalt_sites("Fe", 0.50, "O", 0.50)),
    "graphite": (
        _hexagonal_lattice(2.464, 6.711),
        (
            ("C", (0.0, 0.0, 0.25), 0.40),
            ("C", (0.0, 0.0, 0.75), 0.40),
            ("C", (1.0 / 3.0, 2.0 / 3.0, 0.25), 0.40),
            ("C", (2.0 / 3.0, 1.0 / 3.0, 0.75), 0.40),
        ),
    ),
    "hBN": (
        _hexagonal_lattice(2.504, 6.661),
        (
            ("B", (1.0 / 3.0, 2.0 / 3.0, 0.25), 0.40),
            ("B", (2.0 / 3.0, 1.0 / 3.0, 0.75), 0.40),
            ("N", (2.0 / 3.0, 1.0 / 3.0, 0.25), 0.40),
            ("N", (1.0 / 3.0, 2.0 / 3.0, 0.75), 0.40),
        ),
    ),
}


# ------------------------------------------------------------------ fast Laue-group proper rotations
_OPS_CACHE: dict[tuple[bytes, bytes, bytes, float], np.ndarray] = {}


def proper_ops(A: np.ndarray, hkl: np.ndarray, absV: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    """Fast exact generator of proper Laue-group rotation matrices (crystal Cartesian frame).

    Finds all proper rotations Q in SO(3) that map the direct lattice ``A`` onto itself
    and preserve reflection structure-factor amplitudes ``|V_g|`` (diffraction intensity
    symmetry group).

    Uses metric-tensor Cauchy-Schwarz integer bounds on each row of the unimodular matrix M
    (``M G M^T = G``, ``det(M) = +1``), running in a few milliseconds for any Bravais lattice.
    """
    A_arr = np.ascontiguousarray(A, dtype=float)
    hkl_arr = np.ascontiguousarray(hkl, dtype=float)
    absV_arr = np.ascontiguousarray(absV, dtype=float)

    cache_key = (A_arr.tobytes(), hkl_arr.tobytes(), absV_arr.tobytes(), float(tol))
    cached = _OPS_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    metric = A_arr @ A_arr.T
    metric_inv_diag = np.diag(np.linalg.inv(metric))
    max_metric = float(np.abs(metric).max())
    mtol = tol * max_metric

    # Candidate integer rows m_i satisfying m_i^T metric m_i == metric[i, i]
    row_cands: list[np.ndarray] = []
    for i in range(3):
        target = float(metric[i, i])
        # Exact Cauchy-Schwarz bound: |m_j| <= sqrt(target * (G^-1)_{jj})
        b = np.ceil(np.sqrt(np.maximum(target * metric_inv_diag, 0.0) * (1.0 + tol))).astype(int)
        r0 = np.arange(-b[0], b[0] + 1, dtype=int)
        r1 = np.arange(-b[1], b[1] + 1, dtype=int)
        r2 = np.arange(-b[2], b[2] + 1, dtype=int)
        gx, gy, gz = np.meshgrid(r0, r1, r2, indexing="ij")
        vecs = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        lens2 = np.einsum("ni,ij,nj->n", vecs, metric, vecs)
        row_cands.append(vecs[np.abs(lens2 - target) < mtol])

    c0, c1, c2 = row_cands
    g01 = c0 @ metric @ c1.T
    g02 = c0 @ metric @ c2.T
    g12 = c1 @ metric @ c2.T
    pairs01 = np.argwhere(np.abs(g01 - metric[0, 1]) < mtol)

    m_mats: list[np.ndarray] = []
    for i0, i1 in pairs01:
        ok2 = (np.abs(g02[i0] - metric[0, 2]) < mtol) & (np.abs(g12[i1] - metric[1, 2]) < mtol)
        for i2 in np.flatnonzero(ok2):
            M = np.vstack((c0[i0], c1[i1], c2[i2])).astype(float)
            if abs(float(np.linalg.det(M)) - 1.0) < 1e-6:
                m_mats.append(M)

    order = np.argsort(-absV_arr)
    key = {tuple(np.round(hkl_arr[idx]).astype(int)): float(absV_arr[idx]) for idx in order}
    top_items = list(key.items())[:80]

    ops: list[np.ndarray] = []
    for M in m_mats:
        # Direct lattice transforms as A' = M A = A Q^T -> Q = (A^-1 M A)^T
        Q = np.linalg.solve(A_arr, M @ A_arr).T
        if not np.allclose(Q @ Q.T, np.eye(3), atol=1e-6):
            continue
        m_inv_t = np.linalg.inv(M).T
        ok = True
        for h, a in top_items:
            h2 = tuple(np.round(np.asarray(h, dtype=float) @ m_inv_t).astype(int))
            if h2 in key:
                if abs(key[h2] - a) > 0.02 * a + 1e-3:
                    ok = False
                    break
            elif a > 0.3:
                ok = False
                break
        if ok:
            ops.append(Q)

    result = np.asarray(ops, dtype=float) if ops else np.eye(3, dtype=float)[None]
    _OPS_CACHE[cache_key] = result
    return result.copy()


# ------------------------------------------------------------------ PhaseData
class PhaseData:
    """Crystal phase reflection table and Fourier potentials (duck-type compatible with ``diffraction_model.Phase``)."""

    def __init__(
        self,
        name: str,
        A: np.ndarray,
        hkl: np.ndarray,
        G: np.ndarray,
        V: np.ndarray,
        V0: float = 0.0,
        *,
        model: str = "lobato",
        ops: np.ndarray | None = None,
    ):
        self.name = str(name)
        self.A = np.asarray(A, dtype=float)
        self.B = np.linalg.inv(self.A).T
        self.hkl = np.asarray(hkl, dtype=float)
        self.G = np.asarray(G, dtype=float)
        self.V = np.asarray(V, dtype=complex)
        self.g = np.linalg.norm(self.G, axis=1)
        self.absV = np.abs(self.V)
        self.V0 = float(V0)
        self.model = str(model)
        self._ops = None if ops is None else np.asarray(ops, dtype=float)

    def __len__(self) -> int:
        return len(self.g)

    @property
    def ops(self) -> np.ndarray:
        """Proper Laue-group rotation matrices (M, 3, 3) in the crystal Cartesian frame (cached)."""
        if self._ops is None:
            self._ops = proper_ops(self.A, self.hkl, self.absV)
        return self._ops

    def __repr__(self) -> str:
        return f"PhaseData(name={self.name!r}, n={len(self)}, V0={self.V0:.3f}V, model={self.model!r})"


# ------------------------------------------------------------------ builders & loaders
_LOBATO_PHASE_CACHE: dict[tuple[str, float, float, int], PhaseData] = {}
_VG_CACHE_PHASE_CACHE: dict[str, PhaseData] = {}


def build_phase_lobato(
    name: str,
    g_max: float = G_MAX_DEFAULT,
    v_min: float = V_MIN_DEFAULT,
    n_max: int = N_MAX_DEFAULT,
) -> PhaseData:
    """Build a crystal ``PhaseData`` purely from published crystallography + Lobato & Van Dyck (2014).

    Parameters
    ----------
    name : str
        Phase name in ``PHASES``.
    g_max : float
        Maximum scattering vector magnitude ``|G|`` in nm^-1 (default 12.0).
    v_min : float
        Minimum Fourier potential magnitude ``|V_g|`` in Volts (default 0.05).
    n_max : int
        Maximum number of strongest reflections retained (default 400).
    """
    if name not in _CRYSTAL_STRUCTURES:
        raise KeyError(f"Unknown phase {name!r}; expected one of {PHASES}")
    cache_key = (name, float(g_max), float(v_min), int(n_max))
    cached = _LOBATO_PHASE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    A, sites = _CRYSTAL_STRUCTURES[name]
    A = A.copy()
    B = np.linalg.inv(A).T
    vol = abs(float(np.linalg.det(A)))

    # Mean inner potential V0 at g = 0 (Debye-Waller = 1 at g = 0)
    f0_sum = sum(float(lobato_fe(sym, 0.0)) for sym, _, _ in sites)
    V0 = _POTENTIAL_PREFACTOR_VA2 / vol * f0_sum

    # Enumerate all (h, k, l) with 0 < |G| <= g_max (nm^-1)
    # Using |h_i| = |G_A . a_i| <= g_max_A * |a_i|
    g_max_inv_a = float(g_max) / 10.0
    bounds = np.ceil(g_max_inv_a * np.linalg.norm(A, axis=1)).astype(int) + 1
    hs = np.arange(-bounds[0], bounds[0] + 1, dtype=int)
    ks = np.arange(-bounds[1], bounds[1] + 1, dtype=int)
    ls = np.arange(-bounds[2], bounds[2] + 1, dtype=int)
    hh, kk, ll = np.meshgrid(hs, ks, ls, indexing="ij")
    hkl = np.column_stack([hh.ravel(), kk.ravel(), ll.ravel()]).astype(float)

    G = hkl @ B * 10.0
    g_nm = np.linalg.norm(G, axis=1)
    in_sphere = (g_nm > 1e-9) & (g_nm <= float(g_max) + 1e-9)
    hkl = hkl[in_sphere]
    G = G[in_sphere]
    g_nm = g_nm[in_sphere]

    g_inv_a = g_nm / 10.0
    s2 = (0.5 * g_inv_a) ** 2

    # Group sites by (symbol, B_iso) so Lobato scattering amplitude is evaluated once per species
    F = np.zeros(len(hkl), dtype=complex)
    species_groups: dict[tuple[str, float], list[tuple[float, float, float]]] = {}
    for sym, frac_pos, b_iso in sites:
        species_groups.setdefault((sym, float(b_iso)), []).append(frac_pos)

    for (sym, b_iso), positions in species_groups.items():
        fe_dw = lobato_fe(sym, g_inv_a) * np.exp(-b_iso * s2)
        pos_arr = np.asarray(positions, dtype=float)
        # Standard crystallographic structure factor convention: exp(+2 pi i h . r_j)
        phase_sum = np.exp(2j * math.pi * (hkl @ pos_arr.T)).sum(axis=1)
        F += fe_dw * phase_sum

    V = (_POTENTIAL_PREFACTOR_VA2 / vol) * F
    absV = np.abs(V)

    keep = absV >= float(v_min)
    hkl = hkl[keep]
    G = G[keep]
    V = V[keep]
    absV = absV[keep]
    g_nm = g_nm[keep]

    # Deterministic sort: descending |V_g|, then ascending |g|, then (h, k, l)
    order = np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0], np.round(g_nm, 9), -np.round(absV, 9)))
    if len(order) > int(n_max):
        order = order[: int(n_max)]

    phase = PhaseData(
        name=name,
        A=A,
        hkl=hkl[order],
        G=G[order],
        V=V[order],
        V0=V0,
        model="lobato",
    )
    _LOBATO_PHASE_CACHE[cache_key] = phase
    return phase


def _load_phase_vg_cache(name: str) -> PhaseData:
    """Lazy twin-derived fallback loader wrapping ``zone_axis.diffraction_model.load_phase``."""
    cached = _VG_CACHE_PHASE_CACHE.get(name)
    if cached is not None:
        return cached
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from zone_axis import diffraction_model as dm  # noqa: PLC0415

    raw = dm.load_phase(name)
    phase = PhaseData(
        name=raw.name,
        A=raw.A,
        hkl=raw.hkl,
        G=raw.G,
        V=raw.V,
        V0=float(raw.V0),
        model="vg_cache",
        ops=raw.ops,
    )
    _VG_CACHE_PHASE_CACHE[name] = phase
    return phase


def load_phase(name: str, model: str = "lobato") -> PhaseData:
    """Load a crystal phase under the requested scattering model.

    Parameters
    ----------
    name : str
        Crystal phase name (e.g. ``"MgO"``, ``"Au"``, ``"Fe2O3_hematite"``).
    model : {"lobato", "vg_cache"}
        - ``"lobato"`` (default): independent published crystallography + Lobato & Van Dyck (2014);
          zero dependency on ``zone_axis`` or twin caches.
        - ``"vg_cache"``: twin-derived fallback loaded lazily from ``zone_axis/vg_cache/*.npz``.
    """
    if model == "lobato":
        return build_phase_lobato(name)
    if model == "vg_cache":
        return _load_phase_vg_cache(name)
    raise ValueError(f"Unknown scattering model {model!r}; expected one of {SCATTERING_MODELS}")


# ------------------------------------------------------------------ CompositePhase
def _validate_rotation(R: np.ndarray, atol: float = 1e-5) -> np.ndarray:
    R_arr = np.asarray(R, dtype=float)
    if R_arr.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got shape {R_arr.shape}")
    if not np.allclose(R_arr @ R_arr.T, np.eye(3), atol=atol) or abs(float(np.linalg.det(R_arr)) - 1.0) > atol:
        raise ValueError("Relative epitaxy matrix must be a proper 3x3 rotation (SO(3))")
    return R_arr


class CompositePhase:
    """Co-oriented multi-phase crystal sharing a single specimen orientation ``R_c``.

    Used for core-shell / heterostructure crystals such as hematite (Fe2O3) + wustite (FeO),
    where the constituent phases share one common crystal-frame orientation (or differ by a
    known fixed epitaxy rotation ``R_rel`` per component, defaulting to ``I``).

    Exposes the same reflection attributes as ``PhaseData`` (``A``, ``B``, ``hkl``, ``G``,
    ``V``, ``g``, ``absV``, ``V0``, ``ops``, ``model``, ``name``) plus component metadata
    (``phases``, ``rotations``, ``weights``, ``phase_id``, ``phase_names``, ``slices``).
    """

    def __init__(
        self,
        components: Sequence[str | PhaseData],
        *,
        model: str = "lobato",
        rotations: Sequence[np.ndarray | None] | None = None,
        weights: Sequence[float] | None = None,
        name: str | None = None,
    ):
        if not components:
            raise ValueError("CompositePhase requires at least one component phase")

        resolved: list[PhaseData] = []
        for comp in components:
            if isinstance(comp, PhaseData):
                resolved.append(comp)
            elif isinstance(comp, str):
                resolved.append(load_phase(comp, model=model))
            else:
                raise TypeError(f"Component must be phase name or PhaseData, got {type(comp).__name__}")
        self.phases: tuple[PhaseData, ...] = tuple(resolved)

        if rotations is None:
            rots = [np.eye(3, dtype=float) for _ in self.phases]
        else:
            if len(rotations) != len(self.phases):
                raise ValueError(f"rotations length ({len(rotations)}) != components length ({len(self.phases)})")
            rots = [np.eye(3, dtype=float) if r is None else _validate_rotation(r) for r in rotations]
        self.rotations: tuple[np.ndarray, ...] = tuple(rots)

        if weights is None:
            ws = [1.0 for _ in self.phases]
        else:
            if len(weights) != len(self.phases):
                raise ValueError(f"weights length ({len(weights)}) != components length ({len(self.phases)})")
            ws = [float(w) for w in weights]
            if any(w <= 0.0 for w in ws):
                raise ValueError("All component weights must be positive")
        self.weights: tuple[float, ...] = tuple(ws)

        self.phase_names: tuple[str, ...] = tuple(p.name for p in self.phases)
        self.name: str = name if name is not None else "+".join(self.phase_names)
        models = {p.model for p in self.phases}
        self.model: str = next(iter(models)) if len(models) == 1 else "mixed"

        self.primary: PhaseData = self.phases[0]
        self.A: np.ndarray = self.primary.A.copy()
        self.B: np.ndarray = self.primary.B.copy()
        w_sum = sum(self.weights)
        self.V0: float = sum(w * p.V0 for w, p in zip(self.weights, self.phases)) / w_sum

        g_parts: list[np.ndarray] = []
        hkl_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        id_parts: list[np.ndarray] = []
        slices: list[slice] = []
        offset = 0
        for idx, (ph, R_rel, w) in enumerate(zip(self.phases, self.rotations, self.weights)):
            n = len(ph)
            g_parts.append(ph.G @ R_rel.T)
            hkl_parts.append(ph.hkl)
            v_parts.append(ph.V * w)
            id_parts.append(np.full(n, idx, dtype=int))
            slices.append(slice(offset, offset + n))
            offset += n

        self.G: np.ndarray = np.vstack(g_parts)
        self.hkl: np.ndarray = np.vstack(hkl_parts)
        self.V: np.ndarray = np.concatenate(v_parts)
        self.g: np.ndarray = np.linalg.norm(self.G, axis=1)
        self.absV: np.ndarray = np.abs(self.V)
        self.phase_id: np.ndarray = np.concatenate(id_parts)
        self.slices: tuple[slice, ...] = tuple(slices)
        self._ops: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.g)

    def component_mask(self, component: int | str) -> np.ndarray:
        """Boolean mask selecting reflections belonging to component index or phase name."""
        if isinstance(component, int):
            return self.phase_id == component
        if isinstance(component, str):
            idx = self.phase_names.index(component)
            return self.phase_id == idx
        raise TypeError(f"Expected int or str, got {type(component).__name__}")

    @property
    def ops(self) -> np.ndarray:
        """Proper Laue-group rotations shared by all components in the composite Cartesian frame.

        Computed as the group intersection ``cap_k (R_k @ ops_k @ R_k^T)``, guaranteed to
        contain at least the identity matrix and to leave every component's diffraction
        amplitudes invariant simultaneously.
        """
        if self._ops is None:
            # Transform each component's symmetry ops into the composite frame: Q' = R Q R^T
            frame_ops = [
                np.einsum("ij,njk,lk->nil", R_rel, ph.ops, R_rel)
                for ph, R_rel in zip(self.phases, self.rotations)
            ]
            common = list(frame_ops[0])
            for other in frame_ops[1:]:
                common = [q for q in common if any(np.allclose(q, q2, atol=1e-5) for q2 in other)]
            self._ops = np.asarray(common, dtype=float) if common else np.eye(3, dtype=float)[None]
        return self._ops

    def __repr__(self) -> str:
        return (
            f"CompositePhase(name={self.name!r}, components={self.phase_names}, "
            f"n={len(self)}, model={self.model!r})"
        )
