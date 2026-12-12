"""Linear and second-order regular-wave theory, wavemaker theory and the separation of incident and reflected waves.

Sources (named again in ``examples/n_boat/research.md``):

* Dispersion relation and Stokes second order: Dean & Dalrymple, *Water Wave Mechanics for Engineers and Scientists*
  (World Scientific 1991), eqs. 4.18 (dispersion) and 11.12 (second-order surface).
* Piston wavemaker, first order: Biesel & Suquet (1951), as written in Dean & Dalrymple 1991, eq. 6.24:
  H / S = 2 (cosh 2kh - 1) / (sinh 2kh + 2kh)  (S: full stroke).
* Second-order piston correction (suppression of the free second harmonic): Madsen (1971), "On the generation of long
  waves", J. Geophys. Res. 76, 8672; written for a piston in Schaffer (1996), J. Fluid Mech. 307, 31 (superharmonic
  part, monochromatic case).
* Two-probe separation: Goda & Suzuki (1976), "Estimation of incident and reflected waves in random wave experiments",
  Proc. 15th ICCE, 828. Three-probe least squares: Mansard & Funke (1980), "The measurement of incident and reflected
  spectra using a least squares method", Proc. 17th ICCE, 154.
"""

from __future__ import annotations

import math

import numpy as np

G = 9.81


def wavenumber(omega: float, h: float, g: float = G) -> float:
    """Wavenumber k of the linear dispersion relation omega^2 = g k tanh(k h) (Newton iteration)."""
    k = omega * omega / g  # deep-water start
    k = max(k, omega / math.sqrt(g * h))
    for _ in range(100):
        t = math.tanh(k * h)
        f = g * k * t - omega * omega
        df = g * t + g * k * h * (1.0 - t * t)
        dk = f / df
        k -= dk
        if abs(dk) < 1e-14 * k:
            break
    return k


def piston_biesel(k: float, h: float) -> float:
    """Wave height to full stroke ratio H / S of a piston wavemaker (Biesel transfer function)."""
    kh2 = 2.0 * k * h
    return 2.0 * (math.cosh(kh2) - 1.0) / (math.sinh(kh2) + kh2)


def stokes2_eta(x, t, H: float, k: float, omega: float, h: float):
    """Stokes second-order surface elevation of a regular wave travelling in +x (Dean & Dalrymple 11.12)."""
    th = k * x - omega * t
    a2 = math.pi * H * H / (8.0 * (2.0 * math.pi / k)) * math.cosh(k * h) * (2.0 + math.cosh(2 * k * h)) / math.sinh(k * h) ** 3
    return 0.5 * H * np.cos(th) + a2 * np.cos(2 * th)


def stokes2_second_amplitude(H: float, k: float, h: float) -> float:
    """Amplitude of the bound second harmonic of a Stokes second-order wave [m]."""
    L = 2.0 * math.pi / k
    return math.pi * H * H / (8.0 * L) * math.cosh(k * h) * (2.0 + math.cosh(2 * k * h)) / math.sinh(k * h) ** 3


def ursell(H: float, L: float, h: float) -> float:
    return H * L * L / h ** 3


def piston_madsen_second_order(H: float, k: float, h: float):
    """Paddle signal of a piston for a second-order Stokes wave without the spurious free second harmonic (Madsen 1971):
    X(t) = X1 sin(w t) + X2 sin(2 w t), X1 = S / 2 from the Biesel function and
    X2 = H^2 / (32 h) * (3 cosh(kh) / sinh^3(kh) - 2 / n1), n1 = (1 + 2kh / sinh 2kh) / 2
    (Madsen 1971, eq. 31, in the form quoted by Schaffer 1996, J. Fluid Mech. 307, eq. 4.4 for the monochromatic case).
    Returns ``(X1, X2)`` [m]."""
    n1 = 0.5 * (1.0 + 2.0 * k * h / math.sinh(2.0 * k * h))
    X1 = 0.5 * H / piston_biesel(k, h)
    X2 = H * H / (32.0 * h) * (3.0 * math.cosh(k * h) / math.sinh(k * h) ** 3 - 2.0 / n1)
    return X1, X2


def goda_suzuki(eta1: np.ndarray, eta2: np.ndarray, dl: float, k: float, omega: float, t: np.ndarray):
    """Incident and reflected amplitudes of a regular wave from two probes a distance ``dl`` apart (Goda & Suzuki 1976).

    The complex amplitudes of the two records at ``omega`` (least-squares fit of cos and sin over whole periods)
    give a_I and a_R; returns ``(a_I, a_R, K_R)``. Valid away from k dl = n pi.
    """
    A1 = _complex_amp(eta1, omega, t)
    A2 = _complex_amp(eta2, omega, t)
    # eta = Re[(a_I e^{-ikx} + a_R e^{ikx}) e^{i w t}] with x1 = 0, x2 = dl
    s = 2.0 * math.sin(k * dl)
    aI = abs(A2 - A1 * np.exp(1j * k * dl)) / abs(s)
    aR = abs(A2 - A1 * np.exp(-1j * k * dl)) / abs(s)
    return aI, aR, aR / aI


def mansard_funke(etas, xs, k: float, omega: float, t: np.ndarray):
    """Incident and reflected amplitudes from three or more probes at ``xs`` by least squares (Mansard & Funke 1980):
    B_p = Z_I e^{-i k x_p} + Z_R e^{+i k x_p} (+ error), solved for Z_I, Z_R. Returns ``(a_I, a_R, K_R, residual)``."""
    B = np.array([_complex_amp(e, omega, t) for e in etas])
    xs = np.asarray(xs, float)
    M = np.stack([np.exp(-1j * k * xs), np.exp(1j * k * xs)], axis=1)
    Z, res, *_ = np.linalg.lstsq(M, B, rcond=None)
    r = float(np.linalg.norm(M @ Z - B) / max(np.linalg.norm(B), 1e-30))
    return abs(Z[0]), abs(Z[1]), abs(Z[1]) / abs(Z[0]), r


def _complex_amp(eta: np.ndarray, omega: float, t: np.ndarray) -> complex:
    """Complex amplitude A of eta(t) ~ Re[A e^{i omega t}] + mean (least squares over the window)."""
    eta = np.asarray(eta, float)
    M = np.stack([np.cos(omega * t), -np.sin(omega * t), np.ones_like(t)], axis=1)
    c, *_ = np.linalg.lstsq(M, eta, rcond=None)
    return complex(c[0], c[1])


def harmonic_amplitudes(eta: np.ndarray, omega: float, t: np.ndarray, n: int = 3) -> np.ndarray:
    """Amplitudes of the first ``n`` harmonics of a record over a window (least squares)."""
    cols = [np.ones_like(t)]
    for j in range(1, n + 1):
        cols += [np.cos(j * omega * t), np.sin(j * omega * t)]
    c, *_ = np.linalg.lstsq(np.stack(cols, axis=1), np.asarray(eta, float), rcond=None)
    return np.array([math.hypot(c[2 * j - 1], c[2 * j]) for j in range(1, n + 1)])


def zero_crossing_heights(eta: np.ndarray) -> np.ndarray:
    """Heights of the zero-upcrossing waves of a record (mean removed)."""
    e = np.asarray(eta, float) - float(np.mean(eta))
    up = np.where((e[:-1] < 0) & (e[1:] >= 0))[0]
    return np.array([e[a:b].max() - e[a:b].min() for a, b in zip(up[:-1], up[1:])])
