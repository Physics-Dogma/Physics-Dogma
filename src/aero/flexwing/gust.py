"""Wind, discrete gusts and continuous turbulence for the flexible-wing glider (world frame, z up).

* Mean wind: constant vector.
* Discrete gust (MIL-F-8785C, 1980, sec. 3.7.4; MIL-HDBK-1797, 1997, appendix A): the "1 - cosine" shape
  ``v = v_m / 2 (1 - cos(pi x / d_m))`` for ``0 <= x <= 2 d_m``, frozen in space: ``x`` is the distance of a point
  past the gust's leading plane, which lies across the track the aircraft had when the gust was armed, so the
  wing meets it before the tail (gust penetration).
* Continuous turbulence: Dryden forms of MIL-F-8785C (sec. 3.7.2.2) at low altitude (below 1000 ft):
  ``L_w = h``, ``L_u = L_v = h / (0.177 + 0.000823 h)^1.2`` (h in ft), ``sigma_w = 0.1 W_20``,
  ``sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4``, with the transfer functions

      H_u = sigma_u sqrt(2 L_u / (pi V)) / (1 + L_u s / V),
      H_v = sigma_v sqrt(L_v / (pi V)) (1 + sqrt(3) L_v s / V) / (1 + L_v s / V)^2   (same for w),
      H_p = sigma_w sqrt(0.8 / V) (pi / (4 b))^(1/6) / (L_w^(1/3) (1 + 4 b s / (pi V)))

  driven by unit white noise (one-sided spectral density 1, so the outputs have the variances sigma^2);
  ``u`` along the flight path, ``v`` across, ``w`` vertical, and the rolling gust ``p_g`` as a spanwise gradient of
  the vertical gust ``w(y) = w_g + p_g y`` (body ``y``). The filters run at the physics step with the exact
  discretisation of their state space (zero-order hold of the noise sample). The turbulence is uniform along the
  body (no time delay to the tail). ``W_20``: wind speed at 20 ft, light 15 kt, moderate 30 kt, severe 45 kt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla

FT = 0.3048
KT = 0.514444
SEVERITY_W20 = {"light": 15.0 * KT, "moderate": 30.0 * KT, "severe": 45.0 * KT}


@dataclass
class OneMinusCosineGust:
    """Discrete gust of amplitude ``v_m`` [m/s] (``direction`` unit vector, e.g. up) and gradient distance
    ``d_m`` [m], to be armed at time ``t0`` (by the scene, :meth:`arm`): its leading plane then passes through the
    point ``origin`` across ``track``."""

    v_m: float
    d_m: float
    t0: float
    direction: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    origin: np.ndarray | None = None
    track: np.ndarray | None = None

    def arm(self, p: np.ndarray, v: np.ndarray, lead: float = 0.0) -> None:
        """Place the leading plane ``lead`` metres ahead of point ``p`` across the horizontal track of ``v``."""
        tr = np.array([v[0], v[1], 0.0])
        tr /= max(np.linalg.norm(tr), 1e-9)
        self.track = tr
        self.origin = np.asarray(p, float) + lead * tr

    def velocity(self, X: np.ndarray, t: float) -> np.ndarray:
        if self.origin is None:
            return np.zeros_like(X)
        x = (X - self.origin) @ self.track
        a = np.where((x >= 0.0) & (x <= 2.0 * self.d_m), 0.5 * self.v_m * (1.0 - np.cos(math.pi * x / self.d_m)), 0.0)
        return a[:, None] * np.asarray(self.direction, float)[None, :]


def _ss(num: list, den: list):
    """Controllable canonical state space of a proper transfer function (descending powers of s)."""
    den = np.asarray(den, float)
    num = np.concatenate([np.zeros(len(den) - len(num)), np.asarray(num, float)]) / den[0]
    den = den / den[0]
    n = len(den) - 1
    A = np.zeros((n, n))
    A[0, :] = -den[1:]
    A[1:, :-1] = np.eye(n - 1)
    B = np.zeros((n, 1))
    B[0, 0] = 1.0
    D = num[0]
    C = (num[1:] - D * den[1:])[None, :]
    return A, B, C, D


class DrydenTurbulence:
    """Dryden turbulence of MIL-F-8785C at altitude ``h`` [m] above ground, airspeed ``V``, wing span ``b``."""

    def __init__(self, severity: str = "moderate", h: float = 20.0, V: float = 11.0, b: float = 2.4,
                 dt: float = 1e-3, seed: int = 1, w20: float | None = None) -> None:
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.severity = severity
        W20 = SEVERITY_W20[severity] if w20 is None else float(w20)
        hf = max(h / FT, 10.0)
        self.L_w = hf * FT
        self.L_u = hf / (0.177 + 0.000823 * hf) ** 1.2 * FT
        self.L_v = self.L_u
        self.sigma_w = 0.1 * W20
        self.sigma_u = self.sigma_v = self.sigma_w / (0.177 + 0.000823 * hf) ** 0.4
        self.V, self.b = float(V), float(b)
        self._build()
        self.enabled = True

    def _build(self) -> None:
        V, b = self.V, self.b
        Lu, Lv, Lw = self.L_u, self.L_v, self.L_w
        tfs = {
            "u": ([self.sigma_u * math.sqrt(2 * Lu / (math.pi * V))], [Lu / V, 1.0]),
            "v": (self.sigma_v * math.sqrt(Lv / (math.pi * V)) * np.array([math.sqrt(3) * Lv / V, 1.0]),
                  [(Lv / V) ** 2, 2 * Lv / V, 1.0]),
            "w": (self.sigma_w * math.sqrt(Lw / (math.pi * V)) * np.array([math.sqrt(3) * Lw / V, 1.0]),
                  [(Lw / V) ** 2, 2 * Lw / V, 1.0]),
            "p": ([self.sigma_w * math.sqrt(0.8 / V) * (math.pi / (4 * b)) ** (1 / 6) / Lw ** (1 / 3)],
                  [4 * b / (math.pi * V), 1.0]),
        }
        self.filters = {}
        for k, (num, den) in tfs.items():
            A, B, C, D = _ss(list(num), list(den))
            n = A.shape[0]
            Mx = sla.expm(np.block([[A, B], [np.zeros((1, n + 1))]]) * self.dt)
            self.filters[k] = {"Ad": Mx[:n, :n], "Bd": Mx[:n, n:], "C": C, "D": D, "x": np.zeros((n, 1))}
        # white noise of one-sided spectral density 1 [per rad/s]: sample variance pi / dt
        self.noise_std = math.sqrt(math.pi / self.dt)
        self.out = {"u": 0.0, "v": 0.0, "w": 0.0, "p": 0.0}

    def step(self) -> dict:
        for k, f in self.filters.items():
            e = self.noise_std * self.rng.standard_normal() if self.enabled else 0.0
            y = float((f["C"] @ f["x"])[0, 0]) + f["D"] * e
            f["x"] = f["Ad"] @ f["x"] + f["Bd"] * e
            self.out[k] = y if self.enabled else 0.0
        return self.out


class WindField:
    """Mean wind + discrete gusts + Dryden turbulence. :meth:`velocity` gives the wind at world points; the
    turbulence components are turned from the flight-path axes (heading of the body ``R``) to the world."""

    def __init__(self, mean=(0.0, 0.0, 0.0), turbulence: DrydenTurbulence | None = None) -> None:
        self.mean = np.asarray(mean, float)
        self.gusts: list[OneMinusCosineGust] = []
        self.turb = turbulence
        self.turb_scale = 0.0  # 0: off, 1: on (ramped by the scene)

    def step(self) -> None:
        if self.turb is not None:
            self.turb.step()

    def turbulence_world(self, R: np.ndarray, y_body: np.ndarray | None = None) -> np.ndarray:
        if self.turb is None or self.turb_scale == 0.0:
            return np.zeros(3) if y_body is None else np.zeros((len(y_body), 3))
        o = self.turb.out
        fwd = np.array([R[0, 0], R[1, 0], 0.0])
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        left = np.array([-fwd[1], fwd[0], 0.0])
        base = self.turb_scale * (o["u"] * fwd + o["v"] * left + o["w"] * np.array([0.0, 0.0, 1.0]))
        if y_body is None:
            return base
        # rolling gust: w grows to the left with p_g (right wing down for p_g > 0: FRD convention p positive
        # right wing down; a positive p_g raises the left wing's gust)
        return base[None, :] + self.turb_scale * o["p"] * np.asarray(y_body)[:, None] * np.array([0.0, 0.0, 1.0])

    def velocity(self, X: np.ndarray, t: float, R: np.ndarray, y_body: np.ndarray) -> np.ndarray:
        W = np.tile(self.mean, (len(X), 1)) + self.turbulence_world(R, y_body)
        for g in self.gusts:
            W += g.velocity(X, t)
        return W
