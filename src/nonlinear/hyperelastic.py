"""Compressible neo-Hookean materials and their first and second derivatives in F.

Strain energy
-------------
Both laws are written in the isochoric first invariant ``Ī1 = J^{-2/3} tr(FᵀF)`` and
``J = det F``, ``W = W̃(Ī1, J)``, so the same element code serves the pure displacement
and the mean-dilatation formulation (:mod:`src.nonlinear.solid`):

* ``form='coupled'`` (default; Ogden 1984, Bonet & Wood):

      W = μ/2 (I1 - 3 - 2 ln J) + λ/2 (ln J)²
        = μ/2 (J^{2/3} Ī1 - 3) - μ ln J + λ/2 (ln J)²

* ``form='decoupled'`` (Simo, Miehe):

      W = μ/2 (Ī1 - 3) + κ/2 (ln J)²,     κ = λ + 2μ/3

μ, λ are the small-strain Lamé constants from (E, ν), so both laws reduce to the linear
material of :class:`src.fem.material.LinearElasticMaterial` for small strain. Units: Pa.

Derivatives in F (index pairs ``ij`` with ``F_ij``; ``F^{-T}`` written ``H``):

    ∂J/∂F_ij           = J H_ij
    ∂²J/∂F_ij∂F_kl     = J (H_ij H_kl - H_il H_kj)
    ∂Ī1/∂F_ij          = J^{-2/3} (2 F_ij - 2/3 I1 H_ij)
    ∂²Ī1/∂F_ij∂F_kl    = J^{-2/3} [2 δ_ik δ_jl - 4/3 (F_ij H_kl + H_ij F_kl)
                                    + 4/9 I1 H_ij H_kl + 2/3 I1 H_il H_kj]

First Piola–Kirchhoff stress ``P = W̃_1 ∂Ī1 + W̃_J ∂J`` and the material tangent
``A = ∂P/∂F`` follow by the chain rule (:func:`stress_and_tangent`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

_EYE = np.eye(3)


@dataclass(frozen=True)
class NeoHookeanMaterial:
    """Compressible neo-Hookean solid with small-strain moduli (E, ν) and density ρ."""

    youngs_modulus: float  # E [Pa]
    poisson_ratio: float  # ν [-]
    density: float = 0.0  # ρ [kg/m^3]
    name: str = "neo-Hookean"
    form: str = "coupled"  # 'coupled' | 'decoupled'

    def __post_init__(self) -> None:
        if self.youngs_modulus <= 0:
            raise ValueError("Young's modulus must be positive")
        if not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("Poisson ratio must be in (-1, 0.5)")
        if self.form not in ("coupled", "decoupled"):
            raise ValueError("form must be 'coupled' or 'decoupled'")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "NeoHookeanMaterial":
        m = cfg.get("material", cfg)
        return cls(float(m["youngs_modulus"]), float(m["poisson_ratio"]), float(m.get("density", 0.0)),
                   str(m.get("name", "neo-Hookean")), str(m.get("form", "coupled")))

    # ------------------------------------------------------------- moduli
    @property
    def mu(self) -> float:
        return self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def lam(self) -> float:
        E, nu = self.youngs_modulus, self.poisson_ratio
        return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    @property
    def kappa(self) -> float:
        return self.lam + 2.0 * self.mu / 3.0

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "youngs_modulus": self.youngs_modulus, "poisson_ratio": self.poisson_ratio,
                "density": self.density, "form": self.form, "mu": self.mu, "lambda": self.lam}

    def with_form(self, form: str) -> "NeoHookeanMaterial":
        return NeoHookeanMaterial(self.youngs_modulus, self.poisson_ratio, self.density, self.name, form)

    # ------------------------------------------------------------- W̃(Ī1, J)
    def energy_derivatives(self, I1b: np.ndarray, J: np.ndarray):
        """``(W, W_1, W_J, W_11, W_1J, W_JJ)`` of ``W̃(Ī1, J)`` (arrays of the input shape).

        Requires ``J > 0``.
        """
        mu, lam = self.mu, self.lam
        lnJ = np.log(J)
        zero = np.zeros_like(J)
        if self.form == "coupled":
            J23 = J ** (2.0 / 3.0)
            Jm13 = J ** (-1.0 / 3.0)
            W = 0.5 * mu * (J23 * I1b - 3.0) - mu * lnJ + 0.5 * lam * lnJ**2
            W1 = 0.5 * mu * J23
            WJ = mu / 3.0 * Jm13 * I1b - mu / J + lam * lnJ / J
            W1J = mu / 3.0 * Jm13
            WJJ = -mu / 9.0 * Jm13 / J * I1b + mu / J**2 + lam * (1.0 - lnJ) / J**2
            return W, W1, WJ, zero, W1J, WJJ
        k = self.kappa
        W = 0.5 * mu * (I1b - 3.0) + 0.5 * k * lnJ**2
        return W, 0.5 * mu + zero, k * lnJ / J, zero, zero, k * (1.0 - lnJ) / J**2

    # ------------------------------------------------------------- analytic homogeneous states
    def cauchy_stress(self, F: np.ndarray) -> np.ndarray:
        """Cauchy stress (3, 3) for one deformation gradient (closed form, independent of the
        element code; used by the verification tests)."""
        F = np.asarray(F, float)
        J = np.linalg.det(F)
        b = F @ F.T
        mu, lam = self.mu, self.lam
        if self.form == "coupled":
            return mu / J * (b - _EYE) + lam * np.log(J) / J * _EYE
        bb = J ** (-2.0 / 3.0) * b
        return mu / J * (bb - np.trace(bb) / 3.0 * _EYE) + self.kappa * np.log(J) / J * _EYE


# --------------------------------------------------------------------------- #
# presets used for the grasped objects
# --------------------------------------------------------------------------- #
# Densities: platinum-cure silicone (Smooth-On Ecoflex 00-30 / Dragon Skin data sheets, specific
# gravity 1.07) and soft silicones in general 1050-1150 kg/m^3; filled natural / synthetic rubber
# 1100-1250 kg/m^3 (unfilled natural rubber is lighter, ~920); flexible polyurethane foam 20-60 kg/m^3.
SILICONE = NeoHookeanMaterial(0.1e6, 0.49, 1100.0, "silicone")
RUBBER = NeoHookeanMaterial(1.0e6, 0.49, 1150.0, "rubber")
FOAM = NeoHookeanMaterial(0.05e6, 0.20, 50.0, "foam")
MATERIALS = {m.name: m for m in (SILICONE, RUBBER, FOAM)}


# --------------------------------------------------------------------------- #
# kinematic derivatives (vectorised over leading axes)
# --------------------------------------------------------------------------- #
def invariants_and_derivatives(F: np.ndarray, second: bool = True):
    """Ī1, J and their first (and second) derivatives in F.

    Parameters
    ----------
    F : (..., 3, 3)

    Returns
    -------
    I1b, J : (...)
    dI1b, dJ : (..., 3, 3)
    d2I1b, d2J : (..., 3, 3, 3, 3) (only with ``second=True``; else None)
    """
    J = np.linalg.det(F)
    H = np.linalg.inv(F).swapaxes(-1, -2)  # F^{-T}
    I1 = np.einsum("...ij,...ij->...", F, F)
    a = np.abs(J) ** (-2.0 / 3.0)
    I1b = a * I1
    dJ = J[..., None, None] * H
    dI1b = a[..., None, None] * (2.0 * F - (2.0 / 3.0) * I1[..., None, None] * H)
    if not second:
        return I1b, J, dI1b, dJ, None, None
    HH = np.einsum("...ij,...kl->...ijkl", H, H)
    HHt = np.einsum("...il,...kj->...ijkl", H, H)
    d2J = J[..., None, None, None, None] * (HH - HHt)
    FH = np.einsum("...ij,...kl->...ijkl", F, H)
    I4 = np.einsum("ik,jl->ijkl", _EYE, _EYE)
    I1e = I1[..., None, None, None, None]
    d2I1b = a[..., None, None, None, None] * (2.0 * I4 - (4.0 / 3.0) * (FH + FH.swapaxes(-4, -2).swapaxes(-3, -1))
                                              + (4.0 / 9.0) * I1e * HH + (2.0 / 3.0) * I1e * HHt)
    return I1b, J, dI1b, dJ, d2I1b, d2J


def stress_and_tangent(material: NeoHookeanMaterial, F: np.ndarray, tangent: bool = True):
    """Energy density W, first Piola–Kirchhoff stress P (..., 3, 3) and tangent A = ∂P/∂F
    (..., 3, 3, 3, 3) of the pure displacement formulation."""
    I1b, J, dI, dJ, d2I, d2J = invariants_and_derivatives(F, second=tangent)
    W, W1, WJ, W11, W1J, WJJ = material.energy_derivatives(I1b, J)
    P = W1[..., None, None] * dI + WJ[..., None, None] * dJ
    if not tangent:
        return W, P, None
    e = (..., None, None, None, None)
    A = (W11[e] * np.einsum("...ij,...kl->...ijkl", dI, dI)
         + W1J[e] * (np.einsum("...ij,...kl->...ijkl", dI, dJ) + np.einsum("...ij,...kl->...ijkl", dJ, dI))
         + WJJ[e] * np.einsum("...ij,...kl->...ijkl", dJ, dJ) + W1[e] * d2I + WJ[e] * d2J)
    return W, P, A
