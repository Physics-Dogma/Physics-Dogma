"""Elastic-plastic shell materials: plane-stress J2 with a tabulated isotropic hardening curve.

The flow stress is stored as a table sigma_y(ep) on a uniform grid of the accumulated plastic strain
(``dep`` spacing, ``n`` entries); between entries it is linear and beyond the last entry it is
extrapolated with the last slope. The same table is used by the Python, C++ and Warp engines, so all of
them see an identical hardening law. Closed forms (Voce, Swift, linear) only generate the table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TABLE_N = 2048
TABLE_EP_MAX = 2.0


def make_table(fn, ep_max: float = TABLE_EP_MAX, n: int = TABLE_N):
    """Tabulate ``fn(ep) -> sigma_y [Pa]``; returns ``(table, dep)``."""
    dep = ep_max / (n - 1)
    ep = np.arange(n) * dep
    return np.asarray(fn(ep), dtype=np.float64), dep


@dataclass
class ShellMaterial:
    """Isotropic shell material. ``table is None`` means linear elastic."""

    E: float
    nu: float
    rho: float
    table: np.ndarray | None = None
    dep: float = TABLE_EP_MAX / (TABLE_N - 1)
    name: str = ""

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    @property
    def wave_speed(self) -> float:
        """Plane-stress dilatational wave speed sqrt(E / (rho (1 - nu^2)))."""
        return float(np.sqrt(self.E / (self.rho * (1.0 - self.nu**2))))

    @property
    def elastic(self) -> bool:
        return self.table is None

    def yield_table(self):
        if self.table is None:
            return np.full(TABLE_N, 1e30), self.dep
        return self.table, self.dep

    def sigma_y(self, ep):
        t, dep = self.yield_table()
        x = np.asarray(ep) / dep
        i = np.clip(np.floor(x).astype(int), 0, len(t) - 2)
        return t[i] + (x - i) * (t[i + 1] - t[i])


def elastic(E: float, nu: float, rho: float, name: str = "elastic") -> ShellMaterial:
    return ShellMaterial(E, nu, rho, None, name=name)


def voce(E, nu, rho, sy0, q, b, h_lin=0.0, name="voce") -> ShellMaterial:
    """sigma_y = sy0 + q (1 - exp(-b ep)) + h_lin ep."""
    tab, dep = make_table(lambda ep: sy0 + q * (1.0 - np.exp(-b * ep)) + h_lin * ep)
    return ShellMaterial(E, nu, rho, tab, dep, name)


def swift(E, nu, rho, K, ep0, n, name="swift") -> ShellMaterial:
    """sigma_y = K (ep0 + ep)^n."""
    tab, dep = make_table(lambda ep: K * (ep0 + ep) ** n)
    return ShellMaterial(E, nu, rho, tab, dep, name)


def linear_hardening(E, nu, rho, sy0, H, name="linear") -> ShellMaterial:
    tab, dep = make_table(lambda ep: sy0 + H * ep)
    return ShellMaterial(E, nu, rho, tab, dep, name)


def tabulated(E, nu, rho, ep, sy, name="table") -> ShellMaterial:
    """From a (ep, sigma_y) curve (ep[0] must be 0); resampled on the uniform grid."""
    ep = np.asarray(ep, float)
    sy = np.asarray(sy, float)
    tab, dep = make_table(lambda e: np.interp(e, ep, sy, right=None) + np.where(e > ep[-1], (e - ep[-1]) * (sy[-1] - sy[-2]) / (ep[-1] - ep[-2]), 0.0))
    return ShellMaterial(E, nu, rho, tab, dep, name)
