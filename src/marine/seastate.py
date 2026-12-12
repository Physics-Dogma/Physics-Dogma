"""Irregular, short-crested (multi-directional) sea as a sum of regular components (linear random-phase model).

* Frequency spectrum: JONSWAP (Hasselmann et al. 1973, Dtsch. Hydrogr. Z. A8(12)), in the form of DNV-RP-C205 (2021), Sect.
  3.5.5: S(w) = A_gamma S_PM(w) gamma^exp(-(w - w_p)^2 / (2 sigma^2 w_p^2)), S_PM(w) = 5/16 Hs^2 w_p^4 w^-5 exp(-5/4 (w/w_p)^-4),
  A_gamma = 1 - 0.287 ln(gamma), sigma = 0.07 (w <= w_p), 0.09 (w > w_p); gamma = 1 is Pierson-Moskowitz.
* Directional spreading: the cos-2s function of Longuet-Higgins, Cartwright & Smith (1963) with Mitsuyasu et al. (1975),
  D(theta) = G(s) cos^(2s)((theta - theta_m)/2), normalised over -pi..pi; s = 10 for wind waves (Goda 2010, "Random seas and
  design of maritime structures", 3rd ed., Sect. 2.3.2, s_max = 10 for wind waves).
* Discretisation: the single-summation method (each frequency band gets one direction; Jefferys 1987, Appl. Ocean Res. 9, 2;
  compared with the double summation by Miles & Funke 1989): N frequency bands of equal width between 0.5 w_p and 3.5 w_p,
  the component frequency drawn uniformly within its band (no repetition period), the direction drawn from D by inverse
  sampling, a random phase; a_i = sqrt(2 S(w_i) dw). A fixed seed makes the sea reproducible; the components are recorded.
* Froude scaling of a full-scale sea state to the model (scale ratio lambda_s): Hs_m = Hs / lambda_s, Tp_m = Tp / sqrt(lambda_s).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

G = 9.81


def jonswap(w, Hs: float, Tp: float, gamma: float = 3.3):
    w = np.asarray(w, float)
    wp = 2 * math.pi / Tp
    S_pm = 5.0 / 16.0 * Hs ** 2 * wp ** 4 * w ** -5.0 * np.exp(-1.25 * (w / wp) ** -4.0)
    sig = np.where(w <= wp, 0.07, 0.09)
    Ag = 1.0 - 0.287 * math.log(gamma) if gamma > 1.0 else 1.0
    return Ag * S_pm * gamma ** np.exp(-((w - wp) ** 2) / (2 * sig ** 2 * wp ** 2))


def cos2s(theta, s: float):
    """Normalised cos-2s spreading over theta in (-pi, pi] (theta relative to the mean direction)."""
    th = np.asarray(theta, float)
    # normalisation: int_-pi^pi cos^(2s)(th/2) dth = 2 sqrt(pi) Gamma(s + 1/2) / Gamma(s + 1)
    norm = 2 * math.sqrt(math.pi) * math.gamma(s + 0.5) / math.gamma(s + 1)
    return np.abs(np.cos(0.5 * th)) ** (2 * s) / norm


def wavenumber(omega, h, g=G):
    k = omega * omega / g
    for _ in range(100):
        t = math.tanh(k * h)
        f = g * k * t - omega * omega
        k -= f / (g * t + g * k * h * (1 - t * t))
    return k


@dataclass
class SeaState:
    Hs: float = 0.025               # significant wave height [m] (model scale)
    Tp: float = 0.85                # peak period [s]
    gamma: float = 3.3              # JONSWAP peak enhancement (3.3: the mean JONSWAP value; 1: Pierson-Moskowitz)
    mean_dir: float = 0.0           # mean direction the waves travel towards [rad] (0: +x)
    s: float = 10.0                 # cos-2s spreading parameter (10: wind waves)
    n: int = 120                    # components
    seed: int = 20261123
    depth: float = 0.5
    w_lo: float = 0.5               # band from w_lo w_p ...
    w_hi: float = 3.5               # ... to w_hi w_p
    scale: float = 100.0            # Froude scale of the full-scale sea state it represents (documentation)

    @classmethod
    def from_full_scale(cls, Hs_full: float, Tp_full: float, scale: float, **kw):
        return cls(Hs=Hs_full / scale, Tp=Tp_full / math.sqrt(scale), scale=scale, **kw)

    def components(self):
        """List of (a, omega, k, chi, phase): eta = sum a cos(k (x cos chi + y sin chi) - omega t + phase)."""
        rng = np.random.default_rng(self.seed)
        wp = 2 * math.pi / self.Tp
        edges = np.linspace(self.w_lo * wp, self.w_hi * wp, self.n + 1)
        dw = np.diff(edges)
        w = edges[:-1] + rng.random(self.n) * dw
        a = np.sqrt(2.0 * jonswap(w, self.Hs, self.Tp, self.gamma) * dw)
        # directions by inverse sampling of the cos-2s distribution
        th = np.linspace(-math.pi, math.pi, 4001)
        cdf = np.cumsum(cos2s(th, self.s))
        cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
        dirs = self.mean_dir + np.interp(rng.random(self.n), cdf, th)
        ph = rng.random(self.n) * 2 * math.pi
        return [(float(a[i]), float(w[i]), float(wavenumber(w[i], self.depth)), float(dirs[i]), float(ph[i])) for i in range(self.n)]

    def record(self) -> dict:
        comps = self.components()
        a = np.array([c[0] for c in comps])
        return {**asdict(self), "Hs_check_4sqrt_m0": float(4 * math.sqrt(0.5 * np.sum(a ** 2))),
                "Hs_full_scale": self.Hs * self.scale, "Tp_full_scale": self.Tp * math.sqrt(self.scale),
                "lambda_p": float(2 * math.pi / wavenumber(2 * math.pi / self.Tp, self.depth)),
                "spectrum": "JONSWAP (Hasselmann et al. 1973; DNV-RP-C205 form)", "spreading": "cos-2s (Longuet-Higgins et al. 1963; Mitsuyasu et al. 1975)",
                "discretisation": "single summation, random frequency within equal bands, random phases (Jefferys 1987)",
                "components": comps}
