"""Worst-case Bragg peak rate (camera safety), physical rule valid on any TEM:
a crystal diffracts at most the current that hits it, and a Bragg spot is the direct-beam profile convolved with the
crystal's shape function, so
    peak_Bragg <= peak_direct * min(1, k * A_crystal_max / A_disc).
A_crystal_max is the LARGEST crystal that can be inside the disc; k covers the size-eye bias. Any unknown (disc radius,
neighbour sizes) gives the fraction 1 (no credit). Pure function: numbers in, verdict out.
"""
from __future__ import annotations

import math


def area_fraction(disc_r_nm: float | None, crystal_d_max_nm: float | None, k: float) -> float:
    if not disc_r_nm or not crystal_d_max_nm or disc_r_nm <= 0 or crystal_d_max_nm <= 0:
        return 1.0
    return float(min(1.0, k * (0.5 * crystal_d_max_nm) ** 2 / disc_r_nm ** 2))


def largest_crystal_in_disc(target_size_nm: float | None, isolation_nm: float | None, disc_r_nm: float | None,
                            placement_sigma_nm: float) -> float | None:
    """Largest crystal that could be inside the disc. Known only when the nearest neighbour lies outside
    (disc radius + placement uncertainty); then it is the target. Otherwise unknown (None -> fraction 1)."""
    if target_size_nm is None or isolation_nm is None or disc_r_nm is None:
        return None
    return float(target_size_nm) if isolation_nm > disc_r_nm + 3.0 * placement_sigma_nm else None


def bragg_bound(direct_peak_rate: float, disc_r_nm: float | None, crystal_d_max_nm: float | None, k: float,
                damage_rate: float, margin: float) -> dict:
    f = area_fraction(disc_r_nm, crystal_d_max_nm, k)
    bound = float(direct_peak_rate) * f
    m = damage_rate / bound if bound > 0 else math.inf
    return {"direct_peak": float(direct_peak_rate), "area_fraction": f, "k": float(k), "disc_r_nm": disc_r_nm,
            "crystal_d_max_nm": crystal_d_max_nm, "bound": bound, "margin": m, "required_margin": float(margin),
            "verdict": "ok" if m >= margin else "refuse"}
