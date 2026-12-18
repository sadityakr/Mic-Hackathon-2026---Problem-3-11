"""Tests for emloop.solvers.scattering_lobato (Lobato & Van Dyck 2014 scattering physics)."""
from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from emloop.solvers import scattering_lobato as sl

REPO_ROOT = Path(__file__).resolve().parents[2]
VG_CACHE_DIR = REPO_ROOT / "zone_axis" / "vg_cache"

EXPECTED_LAUE_ORDER = {
    "MgO": 24,
    "Au": 24,
    "Ag": 24,
    "FeO": 24,
    "ZnO": 12,
    "graphite": 12,
    "hBN": 12,
    "Fe2O3_hematite": 6,
}

ATOMIC_NUMBERS = {
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "Mg": 12,
    "Fe": 26,
    "Zn": 30,
    "Ag": 47,
    "Au": 79,
}


# ------------------------------------------------------------------ Lobato (2014) table & electron optics
def test_lobato_table_physical_constraints():
    """Verify exact Mott-Bethe high-g asymptote sum(a_i / b_i) = Z / (2 pi^2 a_0) and monotonicity."""
    bohr_angstrom = 0.529177210903
    g_grid = np.linspace(0.0, 2.0, 101)
    for sym, z in ATOMIC_NUMBERS.items():
        assert sym in sl.LOBATO_2014
        a, b = sl.LOBATO_2014[sym]
        a_arr = np.asarray(a, dtype=float)
        b_arr = np.asarray(b, dtype=float)
        assert a_arr.shape == (5,) and b_arr.shape == (5,)
        assert np.all(b_arr > 0.0)

        # High-g Mott-Bethe nuclear cusp condition: lim_{g->inf} g^2 f_e(g) = sum(a_i/b_i) = Z / (2 pi^2 a_0)
        asymp = float(np.sum(a_arr / b_arr))
        expected = z / (2.0 * math.pi ** 2 * bohr_angstrom)
        assert asymp == pytest.approx(expected, rel=1e-4)

        # Forward scattering f_e(0) = sum(2 a_i) > 0 and strictly decreasing with g
        fe_vals = sl.lobato_fe(sym, g_grid)
        assert fe_vals.shape == g_grid.shape
        assert fe_vals[0] == pytest.approx(float(np.sum(2.0 * a_arr)), rel=1e-12)
        assert np.all(fe_vals > 0.0)
        assert np.all(np.diff(fe_vals) < 0.0)


def test_lobato_fe_shapes_and_errors():
    f_scalar = sl.lobato_fe("Au", 0.5)
    assert f_scalar.shape == ()
    f_2d = sl.lobato_fe("O", np.array([[0.0, 0.5], [1.0, 1.5]]))
    assert f_2d.shape == (2, 2)
    with pytest.raises(KeyError):
        sl.lobato_fe("Unobtainium", 0.5)


def test_electron_optics_constants():
    # 300 kV relativistic wavelength (~1.96875 pm = 0.00196875 nm) and interaction constant
    lam300 = sl.wavelength_nm(300.0)
    sig300 = sl.sigma_rad_per_Vnm(300.0)
    assert lam300 == pytest.approx(0.001968749, rel=1e-5)
    assert sig300 == pytest.approx(0.00652616, rel=1e-4)
    # Higher accelerating voltage -> shorter wavelength
    assert sl.wavelength_nm(300.0) < sl.wavelength_nm(200.0)
    with pytest.raises(ValueError):
        sl.wavelength_nm(0.0)


# ------------------------------------------------------------------ per-phase validation against vg_cache
@pytest.mark.parametrize("phase_name", sl.PHASES)
def test_phase_lattice_and_reflections_vs_vg_cache(phase_name: str):
    """Verify direct/reciprocal lattice, systematic absences, and |V_g| within 5% against vg_cache."""
    ph = sl.build_phase_lobato(phase_name)
    assert ph.name == phase_name
    assert ph.model == "lobato"
    assert len(ph) > 0
    assert ph.G.shape == (len(ph), 3)
    assert ph.hkl.shape == (len(ph), 3)
    assert ph.V.shape == (len(ph),)
    assert ph.g.shape == (len(ph),)
    assert ph.absV.shape == (len(ph),)
    assert np.allclose(ph.A @ ph.B.T, np.eye(3), atol=1e-12)
    assert np.allclose(ph.G, ph.hkl @ ph.B * 10.0, atol=1e-10)
    assert np.all(ph.g <= sl.G_MAX_DEFAULT + 1e-9)
    assert np.all(ph.absV >= sl.V_MIN_DEFAULT - 1e-12)

    ref = np.load(VG_CACHE_DIR / f"{phase_name}.npz")
    A_ref = ref["A"]
    hkl_ref = ref["hkl"]
    V_ref = ref["V"]
    V0_ref = float(ref["V0"])

    # 1. Direct lattice A matches to < 1e-3 A, reciprocal metric matches
    assert np.max(np.abs(ph.A - A_ref)) < 1e-3
    B_ref = np.linalg.inv(A_ref).T
    assert np.allclose(ph.B @ ph.B.T, B_ref @ B_ref.T, rtol=1e-4, atol=1e-6)

    # 2. Mean inner potential V0 matches closely (< 1.5% across Lobato vs twin parameterization)
    assert abs(ph.V0 - V0_ref) / V0_ref < 0.015

    # 3. Systematic absences and reflection set match
    lob_map = {tuple(np.round(h).astype(int)): float(a) for h, a in zip(ph.hkl, ph.absV)}
    ref_map = {tuple(np.round(h).astype(int)): float(abs(v)) for h, v in zip(hkl_ref, V_ref)}
    strong_1v = {h for h, a in ref_map.items() if a >= 1.0}
    assert strong_1v.issubset(lob_map.keys())
    if len(ref_map) < sl.N_MAX_DEFAULT:
        assert set(lob_map.keys()) == set(ref_map.keys())
    else:
        # When truncated at n_max=400, a degenerate reflection family can straddle the cutoff;
        # every reflection strictly above the cutoff value must match identically.
        cutoff_v = min(ref_map.values()) + 0.02
        above_cut_ref = {h for h, a in ref_map.items() if a >= cutoff_v}
        assert above_cut_ref.issubset(lob_map.keys())
        ph_full = sl.build_phase_lobato(phase_name, n_max=2000)
        lob_full = {tuple(np.round(h).astype(int)): float(a) for h, a in zip(ph_full.hkl, ph_full.absV)}
        assert set(ref_map.keys()).issubset(lob_full.keys())

    # 4. |V_g| relative error < 5% on major reflections (|V_g| >= 1.0 V and >= 0.5 V)
    rel_1v = np.array([abs(lob_map[h] - a) / a for h, a in ref_map.items() if a >= 1.0])
    common_05v = [h for h, a in ref_map.items() if a >= 0.5 and h in lob_map]
    rel_05v = np.array([abs(lob_map[h] - ref_map[h]) / ref_map[h] for h in common_05v])
    assert np.median(rel_1v) < 0.05
    assert np.max(rel_1v) < 0.05
    assert np.mean(rel_05v) < 0.05
    assert np.max(rel_05v) < 0.05


@pytest.mark.parametrize("phase_name", sl.PHASES)
def test_proper_ops_group_order_orthogonality_and_speed(phase_name: str):
    """Verify exact Laue group order, proper orthogonality, speed (< 0.2 s), and vg_cache match."""
    ph = sl.build_phase_lobato(phase_name)
    # Clear ops cache to measure cold generation time
    sl._OPS_CACHE.clear()
    t0 = time.perf_counter()
    ops = sl.proper_ops(ph.A, ph.hkl, ph.absV)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2, f"proper_ops({phase_name}) took {elapsed:.3f}s (> 0.2s)"

    expected_order = EXPECTED_LAUE_ORDER[phase_name]
    assert ops.shape == (expected_order, 3, 3)

    # Every op is proper orthogonal: Q @ Q.T == I, det(Q) == +1
    for Q in ops:
        assert np.allclose(Q @ Q.T, np.eye(3), atol=1e-6)
        assert float(np.linalg.det(Q)) == pytest.approx(1.0, abs=1e-6)

    # Identity is present
    assert any(np.allclose(Q, np.eye(3), atol=1e-6) for Q in ops)

    # Matches cached ops in vg_cache
    ref = np.load(VG_CACHE_DIR / f"{phase_name}.npz")
    if "ops" in ref:
        ref_ops = ref["ops"]
        assert len(ops) == len(ref_ops)
        for Q in ops:
            assert any(np.allclose(Q, R, atol=1e-5) for R in ref_ops)

    # Lazy property on PhaseData matches
    assert ph.ops.shape == (expected_order, 3, 3)


# ------------------------------------------------------------------ switchability & independence
def test_load_phase_switchable_lobato_vs_vg_cache():
    ph_lob = sl.load_phase("MgO", model="lobato")
    ph_cache = sl.load_phase("MgO", model="vg_cache")
    assert ph_lob.model == "lobato"
    assert ph_cache.model == "vg_cache"
    assert ph_lob is sl.load_phase("MgO")  # default is lobato & cached
    assert len(ph_lob) == len(ph_cache)
    assert np.allclose(ph_lob.A, ph_cache.A, atol=1e-6)
    assert ph_lob.ops.shape == ph_cache.ops.shape == (24, 3, 3)
    # Distinct forward-model V_g values (not silently aliasing the same object)
    assert ph_lob is not ph_cache
    assert not np.allclose(ph_lob.absV, ph_cache.absV, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError):
        sl.load_phase("MgO", model="invalid_model")


def test_lobato_default_has_zero_zone_axis_import():
    """Verify loading all 8 Lobato phases in a clean interpreter never imports zone_axis."""
    code = (
        "import sys; "
        "from emloop.solvers.scattering_lobato import PHASES, load_phase; "
        "[load_phase(p).ops for p in PHASES]; "
        "bad = [m for m in sys.modules if 'zone_axis' in m or 'diffraction_model' in m]; "
        "assert not bad, f'Unexpected imports: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


# ------------------------------------------------------------------ CompositePhase
def test_composite_phase_hematite_feo():
    comp = sl.CompositePhase(["Fe2O3_hematite", "FeO"])
    hem = sl.load_phase("Fe2O3_hematite")
    feo = sl.load_phase("FeO")

    assert comp.name == "Fe2O3_hematite+FeO"
    assert comp.model == "lobato"
    assert comp.phase_names == ("Fe2O3_hematite", "FeO")
    assert len(comp) == len(hem) + len(feo)
    assert np.allclose(comp.A, hem.A)
    assert np.allclose(comp.G[: len(hem)], hem.G)
    assert np.allclose(comp.G[len(hem) :], feo.G)
    assert np.sum(comp.component_mask("Fe2O3_hematite")) == len(hem)
    assert np.sum(comp.component_mask("FeO")) == len(feo)
    assert np.sum(comp.component_mask(0)) == len(hem)
    assert np.sum(comp.component_mask(1)) == len(feo)

    # Proper symmetry ops: intersection of hematite (6) and cubic FeO (24) in shared frame -> {I, C2x} (order 2)
    ops = comp.ops
    assert ops.shape[1:] == (3, 3)
    assert len(ops) == 2
    for Q in ops:
        assert np.allclose(Q @ Q.T, np.eye(3), atol=1e-6)
        assert float(np.linalg.det(Q)) == pytest.approx(1.0, abs=1e-6)
        # Every op must be in both component symmetry groups
        assert any(np.allclose(Q, qh, atol=1e-5) for qh in hem.ops)
        assert any(np.allclose(Q, qf, atol=1e-5) for qf in feo.ops)


def test_composite_phase_epitaxy_rotation_and_cubic_pair():
    # Two co-oriented cubic phases share all 24 proper cubic ops
    cubic_pair = sl.CompositePhase(["MgO", "FeO"])
    assert cubic_pair.ops.shape == (24, 3, 3)

    # Special epitaxy rotation (30 deg about z): aligns FeO y-axis (90+30=120 deg) with hematite a2 2-fold -> order 2
    def _rz(deg: float) -> np.ndarray:
        a = math.radians(deg)
        return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])

    hem = sl.load_phase("Fe2O3_hematite")
    feo = sl.load_phase("FeO")
    Rz30 = _rz(30.0)
    comp_30 = sl.CompositePhase([hem, feo], rotations=[None, Rz30], weights=[1.0, 0.5])
    assert np.allclose(comp_30.G[comp_30.slices[1]], feo.G @ Rz30.T)
    assert np.allclose(comp_30.absV[comp_30.slices[1]], 0.5 * feo.absV)
    assert comp_30.ops.shape == (2, 3, 3)

    # Generic rotation (17 deg about z) breaks all non-trivial shared 2-folds -> only identity remains
    comp_17 = sl.CompositePhase([hem, feo], rotations=[None, _rz(17.0)])
    assert comp_17.ops.shape == (1, 3, 3)
    assert np.allclose(comp_17.ops[0], np.eye(3), atol=1e-6)

    # Validation checks
    with pytest.raises(ValueError):
        sl.CompositePhase([])
    with pytest.raises(ValueError):
        sl.CompositePhase(["MgO"], rotations=[np.diag([-1.0, 1.0, 1.0])])
    with pytest.raises(ValueError):
        sl.CompositePhase(["MgO", "FeO"], weights=[1.0])
