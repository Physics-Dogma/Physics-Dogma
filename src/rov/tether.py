"""Excursion tether of the ROV: lumped-mass cable (Driscoll, Lueck & Nahon 2000, Appl. Ocean Res. 22, 169; the model of the
tether in von Benzon et al. 2022, sec. 6), between a fixed clump weight (node 0) and the vehicle (node n, its position
prescribed by the vehicle's attachment point).

Per segment i (nodes i, i+1, unstretched length l0): axial tension ``T = EA (|r|/l0 - 1)`` when stretched, zero when slack (a
cable takes no compression), axial internal damping ``C_t (v_{i+1} - v_i) . t`` (von Benzon's eq. 29); hydrodynamic drag
(Morison, normal and tangential components of the velocity of the water relative to the segment, von Benzon's eq. 30 to 34)
``F_n = 1/2 rho d C_n |v_n| v_n l``, ``F_t = 1/2 rho d C_t' |v_t| v_t l`` (both with the diameter as reference length, as
in von Benzon's eq. 31, 32), each segment's drag shared equally by its two nodes. Node mass: half of each adjacent segment's cable
mass, plus the normal added mass ``C_a rho pi d^2/4`` per length (no tangential added mass): ``M_i = m (I) + m_a (I - t t^T)``.
Net weight in water: the cable is neutral in fresh water (Blue Robotics' standard tether), so its displaced volume per
length is ``m' / 1000`` and in sea water it is slightly buoyant: ``(rho - 1000) / 1000 m' g`` per length upwards.

Values (``TetherParams``): diameter 7.6 mm (Blue Robotics standard tether), m' = 0.043 kg/m, C_n 1.2, C_t 0.01 (von Benzon
2022 Table A1); internal axial damping: von Benzon list C_t = 100 N s/m (from Souza & Maruyama 2007; their simulator file
uses 0); with 1 m segments of 43 g that is a relaxation rate of 4 600 1/s, far above any physical damping of the cable and
the reason an explicit integration needs 0.1 ms steps; used instead: Kelvin-Voigt damping with a loss factor of 0.04 at the
highest axial mode of the chain (``c = loss_factor sqrt(k m_node)``; synthetic fibre ropes have loss factors of a few per cent),
which only damps the axial ringing of the discretisation (the cable's dynamics that matter to the vehicle are its drag and
its weight). EA = 5.6e4 N, our estimate from Blue Robotics' breaking strength 155 kgf with an aramid
(Kevlar 49) strength member: yarn tenacity about 3 GPa gives a load-bearing area of about 0.5 mm^2, times E = 112 GPa
(DuPont data). (von Benzon's E = 6.4e10 Pa over the full 7.5 mm section gives EA = 2.8e6 N, fifty times stiffer than the
strength member can be; with either value the cable is practically inextensible at the loads here, research.md.)

Integration: symplectic (semi-implicit) Euler with sub-steps ``dt_sub`` below the stability limit of the axial waves
(``omega_max dt < 2`` with ``omega_max = 2 sqrt(EA / (l0 m_node))``); NumPy, vectorised over the nodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TetherParams:
    length: float = 25.0
    n_seg: int = 25
    d: float = 0.0076
    m_per_len: float = 0.043
    EA: float = 5.6e4
    Cn: float = 1.2
    Ct: float = 0.01
    C_int: float | None = None   # axial internal damping [N s]; None: from the loss factor below
    loss_factor: float = 0.04
    Ca: float = 1.0
    rho: float = 1025.0
    g: float = 9.81


class Tether:
    def __init__(self, P: TetherParams, anchor: np.ndarray, end: np.ndarray, sag: float = 0.0):
        self.P = P
        n = P.n_seg
        self.l0 = P.length / n
        self.anchor = np.asarray(anchor, float)
        a, b = self.anchor, np.asarray(end, float)
        s = np.linspace(0.0, 1.0, n + 1)[:, None]
        X = a + s * (b - a)
        # initial shape: a catenary-like sag (NED z down) so that the cable is not pre-stretched
        X[:, 2] += sag * 4 * s[:, 0] * (1 - s[:, 0])
        self.x = X
        self.v = np.zeros_like(X)
        m_seg = P.m_per_len * self.l0
        self.m = np.full(n + 1, m_seg)
        self.m[0] = self.m[-1] = 0.5 * m_seg
        self.ma_seg = P.Ca * P.rho * np.pi * P.d ** 2 / 4 * self.l0
        k = P.EA / self.l0
        mn = m_seg
        self.c_int = P.C_int if P.C_int is not None else P.loss_factor * np.sqrt(k * mn)
        # stability of symplectic Euler for the stiffest axial mode (omega = 2 sqrt(k/m)) and the damping (rate 4 c/m)
        self.dt_max = min(1.6 / (2.0 * np.sqrt(k / mn)), 1.0 / (4.0 * self.c_int / mn))
        self.F_end = np.zeros(3)
        self.tension = np.zeros(n)

    def forces(self, x, v, vc):
        P = self.P
        r = x[1:] - x[:-1]
        L = np.linalg.norm(r, axis=1)
        t = r / L[:, None]
        dv = v[1:] - v[:-1]
        T = P.EA * (L / self.l0 - 1.0) + self.c_int * np.einsum("ij,ij->i", dv, t)
        T = np.maximum(T, 0.0)
        self.tension = T
        F = np.zeros_like(x)
        Ft = T[:, None] * t
        F[:-1] += Ft
        F[1:] -= Ft
        # drag on each segment with the mean node velocity, half to each node
        vs = 0.5 * (v[1:] + v[:-1])
        vr = vc[None, :] - vs
        vt = np.einsum("ij,ij->i", vr, t)[:, None] * t
        vn = vr - vt
        Fd = 0.5 * P.rho * P.d * L[:, None] * (P.Cn * np.linalg.norm(vn, axis=1)[:, None] * vn
                                               + P.Ct * np.linalg.norm(vt, axis=1)[:, None] * vt)
        F[:-1] += 0.5 * Fd
        F[1:] += 0.5 * Fd
        # net buoyancy (NED: up is -z)
        wnet = (P.rho - 1000.0) / 1000.0 * P.m_per_len * P.g * self.l0
        F[:, 2] -= wnet * np.r_[0.5, np.ones(len(x) - 2), 0.5]
        return F, t

    def _accel(self, F, t):
        # node tangent: mean of the adjacent segments; M = m I + m_a (I - tt^T) -> inverse in closed form
        tn = np.zeros((len(F), 3))
        tn[:-1] += t
        tn[1:] += t
        tn /= np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-12)
        ma = np.full(len(F), self.ma_seg)
        ma[0] = ma[-1] = 0.5 * self.ma_seg
        Ft = np.einsum("ij,ij->i", F, tn)[:, None] * tn
        Fn = F - Ft
        return Fn / (self.m + ma)[:, None] + Ft / self.m[:, None]

    def step(self, dt: float, p_end0: np.ndarray, p_end1: np.ndarray, current_fn, t0: float) -> np.ndarray:
        """Advance by ``dt`` with the end node moving linearly from ``p_end0`` to ``p_end1``; returns the force of the tether on
        the vehicle (NED) at the end of the step."""
        n_sub = int(np.ceil(dt / self.dt_max))
        h = dt / n_sub
        vend = (p_end1 - p_end0) / dt
        x, v = self.x, self.v
        for k in range(n_sub):
            tt = t0 + k * h
            vc, _ = current_fn(tt)
            F, t = self.forces(x, v, vc)
            a = self._accel(F, t)
            v[1:-1] += h * a[1:-1]
            x[1:-1] += h * v[1:-1]
            x[0] = self.anchor
            v[0] = 0.0
            x[-1] = p_end0 + (k + 1) * h * vend
            v[-1] = vend
        vc, _ = current_fn(t0 + dt)
        F, t = self.forces(x, v, vc)
        # force on the vehicle: the last segment's tension towards the cable plus the half segment of drag at the end node
        self.F_end = F[-1].copy()
        return self.F_end
