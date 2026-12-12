"""Added resistance in waves for the reduced model: the radiated-energy method of Gerritsma & Beukelman (1972), "Analysis of
the resistance increase in waves of a fast cargo ship", Int. Shipbuild. Progr. 19, 285, in the form of Journee's strip-theory
program SEAWAY (Journee & Adegeest 2003, TU Delft report 1370, Sect. 8):

    R_aw = (k / (2 omega_e)) int_L b'_33(x) |V_za(x)|^2 dx,   b'_33 = N'_33(x, omega_e) - U dM'_33/dx,
    V_z(x, t) = z_dot - x theta_dot + U theta - zeta_dot*(x, t),   zeta* = zeta exp(-k T*)   (Smith effect, T* = A_s / B_s),

the mean resistance from the energy the hull radiates by its vertical motion relative to the water (heave positive up, pitch
positive bow down, x forward from the CoG). Here it is evaluated in the time domain with the reduced model's own motions:
R(t) = (k / omega_e) int b' V_z(t)^2 dx (its mean is the formula above), low-passed over one encounter period (a mean force).
For oblique waves the wavenumber component along the hull, -k cos(beta), replaces k (beta = pi in head seas), the leading term
of the extension of Loukakis & Sclavounos (1978, J. Ship Res. 22, 1); the mean sway force and yaw moment of oblique waves are
not included.

Sectional N'_33, M'_33: 2-D heave damping and added mass of the Wigley sections (one parabola scaled in breadth) from
Capytaine prisms (examples/n_boat/capytaine_roll.py strips).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


class AddedResistanceGB:
    def __init__(self, strips_json, hull, n: int = 41):
        d = json.loads(Path(strips_json).read_text())
        self.ratios = np.array(d["ratios"], float)
        self.om = np.array(d["omega"], float)
        self.a33 = np.array(d["a33"], float)      # (ratio, omega) per metre
        self.b33 = np.array(d["b33"], float)
        self.hull = hull
        xs = np.linspace(-0.5 * hull.L, 0.5 * hull.L, n)
        self.x = 0.5 * (xs[1:] + xs[:-1])
        self.dx = np.diff(xs)
        self.r = np.array([2.0 * float(hull.half_breadth(x, 0.0)) / hull.B for x in self.x])
        self.Tstar = 2.0 / 3.0 * hull.d           # parabolic sections: A_s / B_s = 2/3 d
        self.R_mean = 0.0
        self.R_inst = 0.0

    def _coef(self, tab, om):
        """Sectional coefficient at every strip (interpolated in breadth ratio and frequency; zero breadth: zero)."""
        col = np.array([np.interp(om, self.om, tab[i]) for i in range(len(self.ratios))])
        r0 = np.concatenate([[0.0], self.ratios])
        c0 = np.concatenate([[0.0], col])
        return np.interp(self.r, r0, c0)

    def instantaneous(self, rom) -> float:
        """R(t) [N] (positive: resistance) for the reduced model's state. Several wave components (an irregular sea): the
        relative velocity holds all of them, and k cos(beta) / omega_e and b'_33 are taken at their energy-weighted means
        (the spectral form, the mean over the components of the regular-wave transfer function, needs each component's motion,
        which a time-domain model does not separate); one component: the formula exactly."""
        if not rom.waves:
            self.R_inst = 0.0
            return 0.0
        u, v, w, p, q, r = rom.nu
        U = max(u, 0.0)
        th = rom.eta[4]
        psi = rom.eta[5]
        Wv = np.array(rom.waves, float).reshape(-1, 5)
        a, om, k, chi, ph = Wv.T
        beta = chi - psi
        kx = -k * np.cos(beta)
        om_e = np.maximum(np.abs(om - k * U * np.cos(beta)), 1e-6)
        e = a * a
        kx_m = float((e * kx).sum() / e.sum())
        ome_m = float((e * om_e).sum() / e.sum())
        c, s_ = math.cos(psi), math.sin(psi)
        xw = rom.eta[0] + c * self.x
        yw = rom.eta[1] + s_ * self.x
        phase = k[:, None] * (xw[None, :] * np.cos(chi)[:, None] + yw[None, :] * np.sin(chi)[:, None]) - om[:, None] * rom.t + ph[:, None]
        zdot = ((a * om)[:, None] * np.sin(phase) * np.exp(-k * self.Tstar)[:, None]).sum(axis=0)
        N = self._coef(self.b33, ome_m)
        M = self._coef(self.a33, ome_m)
        b = N - U * np.gradient(M, self.x)
        Vz = w - self.x * q + U * th - zdot
        R = kx_m / ome_m * float(np.sum(b * Vz ** 2 * self.dx))
        self.R_inst = R
        self.om_e_mean = ome_m
        return R

    def update(self, rom, dt: float) -> float:
        """Low-passed mean added resistance [N] (first-order filter with the encounter period as time constant)."""
        R = self.instantaneous(rom)
        tau = 2 * math.pi / max(getattr(self, "om_e_mean", 1.0), 1.0)
        self.R_mean += (R - self.R_mean) * min(1.0, dt / tau)
        return self.R_mean
