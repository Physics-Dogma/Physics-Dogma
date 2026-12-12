"""Closed-form reference solutions for the verification of the nonlinear object model.

* Homogeneous uniaxial compression of a compressible neo-Hookean block between frictionless
  plates (lateral faces traction free): ``F = diag(λ_t, λ_t, λ)``; ``λ_t`` solves
  ``σ_xx(λ, λ_t) = 0`` and the plate force per undeformed area is ``P_zz = σ_zz λ_t²``.
* Hertz: elastic sphere of radius R between two rigid flat plates, total approach d
  (each contact ``δ = d/2``): ``F = 4/3 E* √R δ^{3/2}``, ``E* = E / (1 - ν²)``.
* Plane-strain cylinder (radius R, force per length P) between two rigid plates. Hertz
  half-width ``b = √(4 P R / (π E*))``; the change of the loaded diameter, from the Flamant
  solutions of the two contacts plus the uniform field ``P / (π R)`` that frees the
  boundary (Brazilian-disc solution) and the Hertz pressure near the contacts, integrated
  along the loaded diameter, is

      Δ = 2 P / (π E*) · (2 ln(4 R / b) - 1)

  (the classical result quoted in Johnson, *Contact Mechanics*, 1985, for a cylinder
  between two plates). Solved for P(Δ) by root finding.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .hyperelastic import NeoHookeanMaterial


def uniaxial_lateral_stretch(material: NeoHookeanMaterial, stretch: float) -> float:
    """Lateral stretch λ_t with zero lateral Cauchy stress for axial stretch ``stretch``."""
    def sxx(lt):
        return material.cauchy_stress(np.diag([lt, lt, stretch]))[0, 0]

    lo, hi = 0.2, 5.0
    return float(brentq(sxx, lo, hi, xtol=1e-14, rtol=1e-14))


def uniaxial_nominal_stress(material: NeoHookeanMaterial, stretch: float) -> tuple[float, float]:
    """``(P_zz, λ_t)``: plate force per undeformed area (negative in compression) and lateral stretch."""
    lt = uniaxial_lateral_stretch(material, stretch)
    s = material.cauchy_stress(np.diag([lt, lt, stretch]))
    return float(s[2, 2] * lt**2), lt


def hertz_sphere_force(E: float, nu: float, R: float, d_total) -> np.ndarray:
    """Hertz force [N] of a sphere squeezed by a total approach ``d_total`` [m] between rigid plates."""
    Es = E / (1.0 - nu**2)
    delta = 0.5 * np.asarray(d_total, float)
    return 4.0 / 3.0 * Es * np.sqrt(R) * delta**1.5


def hertz_sphere_contact_radius(R: float, d_total) -> np.ndarray:
    return np.sqrt(R * 0.5 * np.asarray(d_total, float))


def cylinder_line_contact_compression(E: float, nu: float, R: float, P: float) -> float:
    """Diametral compression Δ [m] of a plane-strain cylinder under force per length P [N/m]."""
    Es = E / (1.0 - nu**2)
    b = np.sqrt(4.0 * P * R / (np.pi * Es))
    return float(2.0 * P / (np.pi * Es) * (2.0 * np.log(4.0 * R / b) - 1.0))


def cylinder_line_contact_force(E: float, nu: float, R: float, delta_total: float) -> float:
    """Force per unit length P [N/m] for a diametral compression ``delta_total`` (inverse of the above)."""
    if delta_total <= 0:
        return 0.0
    Es = E / (1.0 - nu**2)
    f = lambda P: cylinder_line_contact_compression(E, nu, R, P) - delta_total
    hi = Es * delta_total
    while f(hi) < 0:
        hi *= 2.0
    return float(brentq(f, 1e-12 * hi, hi, xtol=1e-16, rtol=1e-13))
