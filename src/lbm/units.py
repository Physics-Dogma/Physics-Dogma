"""Conversion between physical and lattice units for the native LBM engine.

The lattice time step follows from the grid spacing and a characteristic velocity: the largest
velocity expected in the flow is mapped to a lattice velocity ``u_lat = mach / sqrt(3)`` (lattice
speed of sound ``c_s = 1 / sqrt(3)``), so ``dt = u_lat dx / u_char``. Then

* lattice viscosity ``nu_lat = nu dt / dx^2`` and relaxation time ``tau = 3 nu_lat + 1/2``,
* lattice gravity ``g_lat = g dt^2 / dx``,
* velocity scale ``dx / dt``, pressure scale ``rho (dx / dt)^2``, force scale ``rho dx^4 / dt^2``.

For water at millimetre resolution ``tau`` is within 1e-4 of 1/2: the molecular viscosity is far
below what the grid resolves, and the simulation relies on the Smagorinsky eddy viscosity (LES)
for stability. :func:`lattice_units` warns about that, about Mach numbers above 0.1 and about
large hydrostatic density variations (weak compressibility).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

CS = 1.0 / math.sqrt(3.0)


@dataclass
class LBMUnits:
    """Physical-to-lattice scales of one LBM simulation (SI units)."""

    dx: float
    dt: float
    nu: float
    rho: float
    gravity: np.ndarray
    u_char: float
    warnings: list[str] = field(default_factory=list)

    @property
    def velocity_scale(self) -> float:
        """Physical velocity of lattice velocity 1 [m/s]."""
        return self.dx / self.dt

    @property
    def u_lat(self) -> float:
        """Lattice velocity of ``u_char``."""
        return self.u_char / self.velocity_scale

    @property
    def mach(self) -> float:
        """Mach number of ``u_char`` on the lattice (``u_lat / c_s``)."""
        return self.u_lat / CS

    @property
    def nu_lat(self) -> float:
        return self.nu * self.dt / self.dx**2

    @property
    def tau(self) -> float:
        """BGK / symmetric TRT relaxation time of the molecular viscosity."""
        return 3.0 * self.nu_lat + 0.5

    @property
    def g_lat(self) -> np.ndarray:
        return np.asarray(self.gravity, dtype=np.float64) * self.dt**2 / self.dx

    @property
    def pressure_scale(self) -> float:
        """Physical pressure of lattice pressure 1 [Pa] (lattice pressure = (rho_lat - 1) / 3)."""
        return self.rho * self.velocity_scale**2

    @property
    def force_scale(self) -> float:
        """Physical force of lattice force 1 [N]."""
        return self.rho * self.dx**4 / self.dt**2

    def check(self, height: float | None = None, warn: bool = True) -> list[str]:
        """Check the stability / accuracy limits; returns (and by default warns) the problems.

        Args:
            height: largest liquid depth [m]; enables the compressibility and free-fall checks.
        """
        msgs = []
        if self.mach > 0.1 + 1e-12:
            msgs.append(f"Mach number {self.mach:.3f} > 0.1: compressibility errors grow (reduce dt / mach)")
        if self.tau - 0.5 < 5e-3:
            msgs.append(
                f"tau - 1/2 = {self.tau - 0.5:.2e}: the molecular viscosity is under-resolved, stability relies on the "
                "Smagorinsky eddy viscosity (keep smagorinsky > 0)"
            )
        if self.tau > 2.0:
            msgs.append(f"tau = {self.tau:.3f} > 2: accuracy degrades (refine dx or increase u_char)")
        g = float(np.linalg.norm(self.g_lat))
        if height is not None and g > 0:
            drho = 3.0 * g * height / self.dx
            if drho > 0.05:
                msgs.append(f"hydrostatic density variation {drho:.3f} > 0.05: weakly compressible error (reduce dt)")
            v_ff = math.sqrt(2.0 * float(np.linalg.norm(self.gravity)) * height)
            if v_ff > 1.5 * self.u_char:
                msgs.append(f"free-fall velocity sqrt(2 g h) = {v_ff:.3f} m/s exceeds u_char = {self.u_char:.3f} m/s")
        if warn:
            for m in msgs:
                warnings.warn(m, RuntimeWarning, stacklevel=3)
        self.warnings = msgs
        return msgs

    def summary(self) -> str:
        return (
            f"dx = {self.dx:.3e} m, dt = {self.dt:.3e} s, tau = {self.tau:.6f}, nu_lat = {self.nu_lat:.3e}, "
            f"Mach = {self.mach:.3f}, |g_lat| = {np.linalg.norm(self.g_lat):.3e}"
        )


def lattice_units(
    dx: float,
    nu: float = 1.0e-6,
    gravity: Sequence[float] = (0.0, 0.0, -9.81),
    u_char: float = 1.0,
    rho: float = 1000.0,
    mach: float = 0.1,
    dt: float | None = None,
    height: float | None = None,
    warn: bool = True,
) -> LBMUnits:
    """Lattice scales from physical grid spacing, viscosity, gravity and a characteristic velocity.

    Args:
        dx: grid spacing [m].
        nu: kinematic viscosity [m^2/s] (water 1.0e-6).
        gravity: gravitational acceleration [m/s^2].
        u_char: largest velocity expected in the flow [m/s] (for a free-falling liquid of depth
            ``h``: about ``sqrt(2 g h)``; dam break front: ``2 sqrt(g h)``).
        rho: liquid density [kg/m^3].
        mach: target Mach number of ``u_char`` (default 0.1).
        dt: impose the time step instead (then Mach follows from it).
        height: largest liquid depth [m], for the compressibility check.
        warn: issue ``RuntimeWarning`` for violated limits.
    """
    if dt is None:
        dt = mach * CS * dx / u_char
    u = LBMUnits(dx=float(dx), dt=float(dt), nu=float(nu), rho=float(rho), gravity=np.asarray(gravity, dtype=np.float64), u_char=float(u_char))
    u.check(height=height, warn=warn)
    return u
