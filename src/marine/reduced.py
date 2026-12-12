"""Reduced model of the boat: Cummins-equation seakeeping with MMG manoeuvring terms (real time; the LBM is the reference).

Equations of motion in the body frame (x forward, y port, z up; origin at the centre of gravity), 6 DoF, velocities
nu = (u, v, w, p, q, r):

    (M_RB + A_inf) nu_dot + C_RB(nu) nu + mu(t) + D_visc(nu) + G(eta) = F_wave(t) + F_MMG(nu) + F_prop + F_rudder

* Cummins (1962), "The impulse response function and ship motions", Schiffstechnik 9, 101: radiation force
  mu(t) = int_0^t K(t - tau) nu(tau) dtau with the retardation kernels K_ij(t) = (2 / pi) int_0^inf B_ij(omega) cos(omega t) domega
  from Capytaine's radiation damping (Ogilvie 1964 relation), the infinite-frequency added mass A_inf from Capytaine; the
  kernels are realised as discrete state-space systems by the eigensystem realisation algorithm (Juang & Pappa 1985,
  J. Guid. Control Dyn. 8, 620), the identification route reviewed by Taghipour, Perez & Moan (2008), Mar. Struct. 21, 18;
  the direct convolution is kept as the reference (``kernel_mode="convolution"``).
* Forward-speed radiation terms in heave and pitch (``speed_terms``, on by default): the strip-theory speed terms of Salvesen,
  Tuck & Faltinsen (1970, Trans. SNAME 78, 250; no transom), A35 - (U/w^2) B33, B35 + U A33, A53 + (U/w^2) B33, B53 - U A33,
  A55 + (U/w^2)^2 w^2 A33, B55 + (U/w)^2 B33, written in the time domain with the heave kernel K33 and A33_inf (they form
  the transfer functions -(iU/w) K33(w) + U A33_inf and (U/w)^2 (K33 + i w A33_inf), which are causal):
      F3 += -U A33_inf q - U (K33 * theta),
      F5 += U A33_inf (w + U theta) + U K33 * (z + U int theta).
  The zero-speed coefficients alone overpredict pitch at Fn 0.2 by 30 % at lambda/L 1.5 and 100 % at 2.0 (Journee 1992).
* Wave excitation: regular waves, F_i(t) = Re[X_i(omega, beta) a exp(i k (x cos chi + y sin chi) - i omega t)] with X from
  Capytaine (Froude-Krylov + diffraction, zero speed, relative heading beta = chi - psi); moving with the boat gives the
  encounter frequency. The zero-speed X at forward speed is the usual approximation of unified seakeeping-manoeuvring
  models (Fossen 2005, Int. J. Bifurc. Chaos 15, 2717; Skejic & Faltinsen 2008, J. Mar. Sci. Technol. 13, 371).
  Mean (second-order) wave drift forces are not included.
* Restoring: linear hydrostatics (heave rho g A_wp, roll rho g V GM_T, pitch rho g V GM_L) about the equilibrium, or
  (``nonlinear=True``) the body-nonlinear hydrostatic + Froude-Krylov force: the incident-wave pressure integrated over the
  exact hull below the incident wave surface at the instantaneous pose (:mod:`src.marine.hydro_nl`, the standard
  "blended" method of parametric-roll codes, ITTC 7.5-02-07-04.5); then only the diffraction part of X stays linear.
* Viscous roll damping: linear + quadratic, B44 p + B44q |p| p, identified from an LBM roll decay of the hull.
* Manoeuvring (MMG standard method, Yasukawa & Yoshimura 2015, J. Mar. Sci. Technol. 20, 37): hull X_H = -R(u)
  (resistance from the LBM towed run), Y_H = 1/2 rho L d U^2 (Y'_v v' + Y'_r r'), N_H = 1/2 rho L^2 d U^2 (N'_v v' + N'_r r')
  with the derivatives identified from LBM runs (``Coefficients``, each with its source); propeller X_P = (1 - t_P) T with the
  thrust T the control input (the LBM model's actuator disk); rudder F_N = 1/2 rho A_R U_R^2 f_alpha sin(alpha_R) with
  U_R and alpha_R from the MMG inflow model, its coefficients identified from the LBM rudder inflow.
* Added resistance in waves (``enable_added_resistance``): Gerritsma & Beukelman (1972) radiated-energy method with the model's
  own vertical motions (src/marine/added_resistance.py).
Coefficients that could not be identified are zero and listed in ``Coefficients.unidentified``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RHO, G = 1000.0, 9.81


# ------------------------------------------------------------------------------------------------ radiation kernels
def retardation_kernels(omega, B, t):
    """K_ij(t) = (2/pi) int B_ij(w) cos(w t) dw (trapezoid on the given frequencies, B(0) = 0 added; B_inf = 0)."""
    w = np.concatenate([[0.0], np.asarray(omega, float)])
    Bw = np.concatenate([np.zeros((1,) + np.asarray(B).shape[1:]), np.asarray(B, float)])
    # taper the last 10 % of the frequency range to zero (truncation of the integral)
    n = len(w)
    tap = np.ones(n)
    m = max(2, n // 10)
    tap[-m:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, m)))
    Bw = Bw * tap[:, None, None]
    C = np.cos(np.outer(t, w))                                  # (T, W)
    dw = np.diff(w)
    wts = np.zeros(n)
    wts[:-1] += 0.5 * dw
    wts[1:] += 0.5 * dw
    return (2.0 / np.pi) * np.einsum("tw,w,wij->tij", C, wts, Bw)


def era(g: np.ndarray, order: int):
    """Eigensystem realisation of a SISO discrete impulse response g_k (k = 0..): returns (A, B, C, D)."""
    g = np.asarray(g, float)
    D = g[0]
    h = g[1:]
    r = (len(h) - 1) // 2
    H0 = np.array([h[i:i + r] for i in range(r)])
    H1 = np.array([h[i + 1:i + 1 + r] for i in range(r)])
    U, s, Vt = np.linalg.svd(H0)
    n = min(order, int(np.sum(s > s[0] * 1e-10)))
    Un, sn, Vn = U[:, :n], s[:n], Vt[:n].T
    S12 = np.diag(np.sqrt(sn))
    Si12 = np.diag(1.0 / np.sqrt(sn))
    A = Si12 @ Un.T @ H1 @ Vn @ Si12
    Bv = (S12 @ Vn.T)[:, 0]
    Cv = (Un @ S12)[0, :]
    # stabilise: reflect eigenvalues outside the unit circle (a fitting artefact) back inside
    lam, Vec = np.linalg.eig(A)
    if np.any(np.abs(lam) >= 1.0):
        lam = np.where(np.abs(lam) >= 1.0, 0.999 * lam / np.abs(lam), lam)
        A = np.real(Vec @ np.diag(lam) @ np.linalg.inv(Vec))
    return A, Bv, Cv, D


class Radiation:
    """mu(t) = int K(t - tau) nu(tau) dtau for 6 DoF: per pair (i, j) with a significant kernel, a state-space system from
    ERA (``mode="ss"``) or the direct convolution over the kernel's length (``mode="convolution"``, the reference)."""

    def __init__(self, omega, B, dt: float, T_k: float = 6.0, order: int = 8, mode: str = "ss", tol: float = 1e-3):
        self.dt, self.mode = float(dt), mode
        self.t = np.arange(0.0, T_k + 0.5 * dt, dt)
        self.K = retardation_kernels(omega, B, self.t)           # (T, 6, 6)
        kd = np.array([np.abs(self.K[:, i, i]).max() for i in range(6)])
        self.pairs = [(i, j) for i in range(6) for j in range(6)
                      if np.abs(self.K[:, i, j]).max() > tol * math.sqrt(max(kd[i] * kd[j], 1e-300))]
        self.hist = np.zeros((len(self.t), 6))                  # newest first
        self.ss = {}
        self.fit_err = {}
        for (i, j) in self.pairs:
            g = self.K[:, i, j] * dt
            g[0] *= 0.5
            A, Bv, Cv, D = era(g, order)
            self.ss[(i, j)] = [A, Bv, Cv, D, np.zeros(len(Bv))]
            # impulse response check
            x = np.zeros(len(Bv))
            y = []
            for k in range(len(g)):
                u = 1.0 if k == 0 else 0.0
                y.append(Cv @ x + D * u)
                x = A @ x + Bv * u
            self.fit_err[(i, j)] = float(np.linalg.norm(np.array(y) - g) / max(np.linalg.norm(g), 1e-30))

    def step(self, nu: np.ndarray) -> np.ndarray:
        """Radiation memory force for the velocity ``nu`` of this step (call once per step)."""
        mu = np.zeros(6)
        if self.mode == "convolution":
            self.hist = np.roll(self.hist, 1, axis=0)
            self.hist[0] = nu
            w = np.ones(len(self.t)) * self.dt
            w[0] *= 0.5
            w[-1] *= 0.5
            return np.einsum("t,tij,tj->i", w, self.K, self.hist)
        for (i, j), s in self.ss.items():
            A, Bv, Cv, D, x = s
            mu[i] += Cv @ x + D * nu[j]
            s[4] = A @ x + Bv * nu[j]
        return mu


# ------------------------------------------------------------------------------------------------ coefficients
@dataclass
class Coefficients:
    """Manoeuvring and damping coefficients with their source (``sources``) and the ones not identified."""

    C_T: float = 0.0             # resistance coefficient R = 1/2 rho S U^2 C_T
    S: float = 0.15              # wetted surface [m^2]
    Yv: float = 0.0              # Y'_v (on 1/2 rho L d U^2, v' = v / U)
    Yr: float = 0.0
    Nv: float = 0.0              # N'_v (on 1/2 rho L^2 d U^2)
    Nr: float = 0.0
    t_P: float = 0.0             # thrust deduction
    eps_wP: float = 1.0          # epsilon (1 - w_P): rudder inflow / ship speed without the slipstream
    kappa: float = 0.5           # slipstream factor of the MMG rudder inflow
    gamma_R: float = 0.5         # flow straightening
    Yvvv: float = 0.0            # cubic hull terms (MMG: Y'_vvv v'^3, N'_vvv v'^3, N'_rrr r'^3)
    Nvvv: float = 0.0
    Nrrr: float = 0.0
    a_H: float = 0.0             # hull-rudder interaction: hull side force a_H F_N cos(delta) (MMG)
    x_H: float = 0.0             # its position [m] from the CoG
    l_R: float = -1.0            # effective rudder position for the inflow angle (on L)
    B44: float = 0.0             # linear viscous roll damping [N m s]
    B44q: float = 0.0            # quadratic [N m s^2]
    # viscous roll damping by Ikeda's components (examples/n_boat/ikeda_roll.py), speed dependent; used when ikeda_omega > 0:
    #   linear  B_F0 (1 + 4.1 U / (omega L)) + B_L1 U          (friction, Kato with Ikeda's speed term; hull lift)
    #   quadratic B_Eq K^2 / (1 + K^2), K = 0.04 omega L / U  (eddy making, equivalent quadratic coefficient, Ikeda's speed reduction)
    ikeda_omega: float = 0.0
    B_F0: float = 0.0
    B_L1: float = 0.0
    B_Eq: float = 0.0
    sources: dict = field(default_factory=dict)
    unidentified: list = field(default_factory=list)

    def to_json(self):
        return json.dumps(self.__dict__, indent=1, default=float)

    @classmethod
    def load(cls, p):
        return cls(**json.loads(Path(p).read_text()))


# ------------------------------------------------------------------------------------------------ the model
class BoatROM:
    def __init__(self, capy_json, coef: Coefficients, dt: float = 0.01, kernel_mode: str = "ss", rudder=None, prop=None):
        d = json.loads(Path(capy_json).read_text())
        self.d = d
        self.dt = dt
        h = d["hull"]
        self.L, self.B_, self.dr = h["L"], h["B"], h["d"]
        self.m = d["mass"]
        Ix, Iy, Iz = d["inertia_diag"]
        self.M_RB = np.diag([self.m, self.m, self.m, Ix, Iy, Iz])
        om_all = np.array(d["omega"], float)
        fin = np.isfinite(om_all)
        Araw = np.array(d["A"], float)
        if Araw.ndim == 4 and not fin.all():
            # the dataset holds the infinite-frequency problems as an extra (infinite) water depth: A_inf from there
            with np.errstate(all="ignore"):
                self.A_inf = np.nanmean(Araw[:, ~fin][:, 0], axis=0)
        else:
            self.A_inf = np.array(d["A_inf"])
        # symmetric-hull couplings only (numerical noise of the panel method set to zero)
        mask = np.zeros((6, 6), bool)
        for grp in ((0, 2, 4), (1, 3, 5)):
            for i in grp:
                for j in grp:
                    mask[i, j] = True
        self.A_inf = np.where(mask, self.A_inf, 0.0)
        self.M = self.M_RB + self.A_inf
        self.Minv = np.linalg.inv(self.M)
        self.omega = om_all[fin]
        Bw = np.where(mask[None], _clean(np.array(d["B"], float)[..., fin, :, :], self.omega), 0.0)
        self.A_w = _clean(Araw[..., fin, :, :], self.omega)
        self.rad = Radiation(self.omega, Bw, dt, mode=kernel_mode)
        # second copy of the heave kernel (state space) for the speed terms of the pitch moment, and the integral of pitch
        self.speed_terms = True
        self._k33b = [a.copy() for a in self.rad.ss[(2, 2)][:4]] + [np.zeros(len(self.rad.ss[(2, 2)][1]))] if (2, 2) in self.rad.ss else None
        self._k33c = [a.copy() for a in self.rad.ss[(2, 2)][:4]] + [np.zeros(len(self.rad.ss[(2, 2)][1]))] if (2, 2) in self.rad.ss else None
        self._int_theta = 0.0
        # A_inf from Ogilvie's (1964) relation A(w) = A_inf - (1/w) int_0^inf K(t) sin(w t) dt, averaged over the computed
        # frequencies (the direct infinite-frequency solution of the panel code was not reliable for this mesh, research.md)
        tk = self.rad.t
        wts = np.full(len(tk), dt)
        wts[0] = wts[-1] = 0.5 * dt
        Ainf_o = np.zeros((len(self.omega), 6, 6))
        for n_, w_ in enumerate(self.omega):
            Ainf_o[n_] = self.A_w[n_] + np.einsum("t,tij->ij", wts * np.sin(w_ * tk), self.rad.K) / w_
        sel = self.omega >= 0.3 * self.omega.max()
        self.A_inf_ogilvie = np.where(mask, Ainf_o[sel].mean(axis=0), 0.0)
        self.A_inf_panel = self.A_inf
        self.A_inf = self.A_inf_ogilvie
        self.M = self.M_RB + self.A_inf
        self.Minv = np.linalg.inv(self.M)
        hs = d["hydrostatics"]
        self.C33 = RHO * G * hs["Awp"]
        self.C44 = RHO * G * hs["V"] * hs["GM_T"]
        self.C55 = RHO * G * hs["V"] * hs["GM_L"]
        self.beta = np.array(d["beta"])
        self.X = (np.array(d["X_re"]) + 1j * np.array(d["X_im"]))[fin]  # (omega, beta, dof)
        self.XFK = (np.array(d["XFK_re"]) + 1j * np.array(d["XFK_im"]))[fin] if "XFK_re" in d else None
        self.nonlinear = False
        self.nlfk = None
        self.raw = None        # added resistance in waves (src/marine/added_resistance.py), set by enable_added_resistance
        self.coef = coef
        self.rudder = rudder or dict(A_R=0.05 * 0.04, f_alpha=2.189, x_R=-0.575, z_R=-0.0, D_P=0.045, H_R=0.05)
        # state: earth-fixed position and Euler angles (x, y, z, roll, pitch, yaw), body velocities
        self.eta = np.zeros(6)
        self.nu = np.zeros(6)
        self.t = 0.0
        self.thrust = 0.0
        self.delta = 0.0
        self.waves = []          # list of (a, omega, chi, phase)
        self.depth = d["depth"]
        self.last = {}
        self.dof = np.ones(6)          # 0: the DoF is held (e.g. heave and pitch only, as Journee's tests)

    # -------------------------------------------------------------- waves
    def add_wave(self, a: float, omega: float, chi: float, phase: float = 0.0):
        k = wavenumber(omega, self.depth)
        self.waves.append((a, omega, k, chi, phase))
        self._wv = None

    def set_sea(self, components):
        """An irregular, multi-directional sea: components (a, omega, k, chi, phase) (src/marine/seastate.py)."""
        self.waves = [tuple(float(v) for v in c) for c in components]
        self._wv = None

    def _prep(self):
        """Per-component arrays and the excitation of every component tabulated over the relative heading 0..2 pi (the panel
        code's headings 0..pi mirrored: sway, roll, yaw change sign), interpolated once in frequency."""
        if getattr(self, "_wv", None) is not None:
            return self._wv
        W = np.array(self.waves, float).reshape(-1, 5)
        a, om, k, chi, ph = W.T
        bt = np.concatenate([self.beta, 2 * math.pi - self.beta[::-1][1:]])
        sgn = np.array([1, -1, 1, -1, 1, -1], float)
        def table(X):
            io = np.clip(np.searchsorted(self.omega, om) - 1, 0, len(self.omega) - 2)
            fo = np.clip((om - self.omega[io]) / (self.omega[io + 1] - self.omega[io]), 0, 1)
            Xw = (1 - fo)[:, None, None] * X[io] + fo[:, None, None] * X[io + 1]          # (N, nbeta, 6)
            return np.concatenate([Xw, Xw[:, ::-1][:, 1:] * sgn], axis=1)               # (N, 2 nbeta - 1, 6)
        XT = table(self.X)
        XD = table(self.X - self.XFK) if self.XFK is not None else None
        XN = table(self.X - self.XFK) if self.XFK is not None else None   # the non-Froude-Krylov part (nonlinear mode)
        self._wv = dict(a=a, om=om, k=k, chi=chi, ph=ph, cc=np.cos(chi), sc=np.sin(chi), bt=bt, XT=XT, XD=XD, XN=XN)
        return self._wv

    def _Xb(self, T, beta):
        """Interpolate the tables T (N, nb, 6) at the relative headings beta (N,)."""
        wv = self._wv
        b = np.mod(beta, 2 * math.pi)
        j = np.clip(np.searchsorted(wv["bt"], b) - 1, 0, len(wv["bt"]) - 2)
        f = (b - wv["bt"][j]) / (wv["bt"][j + 1] - wv["bt"][j])
        n = np.arange(len(b))
        return (1 - f)[:, None] * T[n, j] + f[:, None] * T[n, j + 1]

    def wave_elevation(self, x, y, t):
        if not self.waves:
            return 0.0 * np.asarray(x, float)
        wv = self._prep()
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        eta = np.zeros(np.broadcast(x, y).shape)
        for i in range(len(wv["a"])):
            eta += wv["a"][i] * np.cos(wv["k"][i] * (x * wv["cc"][i] + y * wv["sc"][i]) - wv["om"][i] * t + wv["ph"][i])
        return eta

    def enable_added_resistance(self, strips_json):
        """Mean added resistance in waves by the radiated-energy method of Gerritsma & Beukelman (1972) with this model's motions."""
        from .added_resistance import AddedResistanceGB
        from .hull import Wigley
        h = self.d["hull"]
        w = Wigley.model("III", L=h["L"])
        w.KG = h["KG"]
        self.raw = AddedResistanceGB(strips_json, w)

    def set_nonlinear(self, on: bool = True, nx: int = 120, nz: int = 16, nzf: int = 8):
        """Body-nonlinear hydrostatics and Froude-Krylov force (needs the panel-code file with X_FK, capytaine_boat.py v2)."""
        if not on:
            self.nonlinear = False
            return
        if self.XFK is None:
            raise ValueError("the Capytaine file has no Froude-Krylov part (rerun capytaine_boat.py)")
        from .hull import Wigley
        from .hydro_nl import NonlinearFK
        h = self.d["hull"]
        w = Wigley.model("III", L=h["L"])
        w.KG = h["KG"]
        P, N, A = w.surface(nx=nx, nz=nz, nzf=nzf, with_deck=True)
        self.nlfk = NonlinearFK(P, N, A, self.depth)
        # calm-water equilibrium of the quadrature (heave of the CoG where the buoyancy equals the weight)
        z = h["KG"] - h["d"]
        mg = self.m * G
        for _ in range(30):
            F0 = self.nlfk.force(np.array([0, 0, z]), np.eye(3), 0.0, [])[0][2]
            F1 = self.nlfk.force(np.array([0, 0, z + 1e-5]), np.eye(3), 0.0, [])[0][2]
            z -= (F0 - mg) / ((F1 - F0) / 1e-5)
        self.z_cg_eq = z
        self.nonlinear = True

    def _X(self, om, beta, X=None):
        """Excitation per unit amplitude at (omega, beta) in the body frame (mirror for beta in (pi, 2 pi))."""
        b = (beta + 2 * math.pi) % (2 * math.pi)
        sgn = np.ones(6)
        if b > math.pi:
            b = 2 * math.pi - b
            sgn = np.array([1, -1, 1, -1, 1, -1], float)
        io = np.clip(np.searchsorted(self.omega, om) - 1, 0, len(self.omega) - 2)
        fo = np.clip((om - self.omega[io]) / (self.omega[io + 1] - self.omega[io]), 0, 1)
        ib = np.clip(np.searchsorted(self.beta, b) - 1, 0, len(self.beta) - 2)
        fb = np.clip((b - self.beta[ib]) / (self.beta[ib + 1] - self.beta[ib]), 0, 1)
        X = self.X if X is None else X
        X = ((1 - fo) * ((1 - fb) * X[io, ib] + fb * X[io, ib + 1]) + fo * ((1 - fb) * X[io + 1, ib] + fb * X[io + 1, ib + 1]))
        return X * sgn

    def wave_force(self):
        """Linear excitation of all components at the boat's position (the phase follows the moving boat, so each component
        acts at its encounter frequency), X at the component's frequency and relative heading (zero speed); with the
        strip-theory speed term of the pitch moment; nonlinear mode: without the Froude-Krylov part."""
        if not self.waves:
            return np.zeros(6)
        wv = self._prep()
        x, y, psi = self.eta[0], self.eta[1], self.eta[5]
        beta = wv["chi"] - psi
        X = self._Xb(wv["XN"] if self.nonlinear else wv["XT"], beta)                    # (N, 6)
        U = max(self.nu[0], 0.0)
        if self.speed_terms and wv["XD"] is not None and U > 0 and self.dof[4] > 0:
            # STF (1970) speed term of the pitch excitation: F5 += -U int F3_diffraction dt, i.e. + U X3_D / (i omega_e) in the
            # e^{-i omega t} convention (the same structure as the radiation speed terms above)
            XD3 = self._Xb(wv["XD"], beta)[:, 2]
            om_e = np.maximum(np.abs(wv["om"] - wv["k"] * U * np.cos(beta)), 1e-6)
            X = X.copy()
            X[:, 4] += U * XD3 / (1j * om_e)
        # Capytaine's convention: eta = Re(a e^{-i omega t}) at the origin, F = Re(X a e^{-i omega t})
        ph = wv["k"] * (x * wv["cc"] + y * wv["sc"]) + wv["ph"] - wv["om"] * self.t
        return np.real((X * (wv["a"] * np.exp(1j * ph))[:, None]).sum(axis=0))

    # -------------------------------------------------------------- forces
    def mmg_forces(self):
        c = self.coef
        u, v, w, p, q, r = self.nu
        U = math.hypot(u, v) + 1e-9
        vp, rp = v / U, r * self.L / U
        qd = 0.5 * RHO * self.L * self.dr * U * U
        X_H = -0.5 * RHO * c.S * u * abs(u) * c.C_T
        Y_H = qd * (c.Yv * vp + c.Yr * rp + c.Yvvv * vp ** 3)
        N_H = qd * self.L * (c.Nv * vp + c.Nr * rp + c.Nvvv * vp ** 3 + c.Nrrr * rp ** 3)
        # propeller
        X_P = (1.0 - c.t_P) * self.thrust
        # rudder (MMG): inflow from the propeller slipstream (ideal actuator disk) and the hull's lateral motion
        rd = self.rudder
        uP = c.eps_wP * max(u, 0.0)
        eta_ = rd["D_P"] / rd["H_R"]
        CTh = 8.0 * self.thrust / (RHO * math.pi * rd["D_P"] ** 2 * max(uP, 0.05) ** 2) if self.thrust > 0 else 0.0
        uR = uP * math.sqrt(eta_ * (1.0 + c.kappa * (math.sqrt(1.0 + CTh) - 1.0)) ** 2 + (1.0 - eta_))
        # lateral inflow at the rudder: body velocity there (v + x_R r, y to port) straightened by gamma_R; positive towards port
        vR = -c.gamma_R * (v + c.l_R * self.L * r)
        UR2 = uR * uR + vR * vR
        beta_R = math.atan2(vR, max(uR, 1e-6))
        alpha_R = self.delta - beta_R
        F_N = 0.5 * RHO * rd["A_R"] * UR2 * rd["f_alpha"] * math.sin(alpha_R)
        X_R = -F_N * math.sin(self.delta)
        Y_R = -(1.0 + c.a_H) * F_N * math.cos(self.delta)
        N_R = -(rd["x_R"] + c.a_H * c.x_H) * F_N * math.cos(self.delta)
        self.last.update(U_R=math.sqrt(UR2), alpha_R=alpha_R, F_N=F_N)
        F = np.zeros(6)
        F[0] = X_H + X_P + X_R
        F[1] = Y_H + Y_R
        F[5] = N_H + N_R
        F[3] = -rd.get("z_R", 0.0) * Y_R
        return F

    def restoring(self):
        if self.nonlinear:
            # hydrostatic + incident-wave pressure over the hull below the incident surface at the pose, minus the weight;
            # world frame -> body frame (the equations of motion are in body axes)
            R = self.rotation()
            xc = np.array([self.eta[0], self.eta[1], self.z_cg_eq + self.eta[2]])
            F, M = self.nlfk.force(xc, R, self.t, self.waves)
            F[2] -= self.m * G
            self.last["F_nl"] = F
            return np.concatenate([R.T @ F, R.T @ M])
        z, phi, th = self.eta[2], self.eta[3], self.eta[4]
        return np.array([0.0, 0.0, -self.C33 * z, -self.C44 * phi, -self.C55 * th, 0.0])

    # -------------------------------------------------------------- integration
    def step(self, dt: float | None = None):
        dt = self.dt if dt is None else dt
        nu = self.nu
        u, v, w, p, q, r = nu
        m = self.m
        # rigid-body Coriolis about the CoG (Fossen's C_RB): -[m (w q - v r), m (u r - w p), m (v p - u q), (I) w x I w]
        Ix, Iy, Iz = np.diag(self.M_RB)[3:]
        crb = np.array([m * (q * w - r * v), m * (r * u - p * w), m * (p * v - q * u),
                        (Iz - Iy) * q * r, (Ix - Iz) * r * p, (Iy - Ix) * p * q])
        mu = self.rad.step(nu)
        if self.speed_terms and self._k33b is not None and self.dof[2] > 0 and self.dof[4] > 0:
            U = max(u, 0.0)
            z_, th_ = self.eta[2], self.eta[4]
            a33 = self.A_inf[2, 2]
            def ss(sys_, inp):
                A_, B_, C_, D_, x_ = sys_
                y = C_ @ x_ + D_ * inp
                sys_[4] = A_ @ x_ + B_ * inp
                return y
            k_th = ss(self._k33b, th_)                      # K33 * theta
            k_z = ss(self._k33c, z_ + U * self._int_theta)  # K33 * (z + U int theta)
            mu[2] += U * a33 * q + U * k_th
            mu[4] -= U * a33 * (w + U * th_) + U * k_z
            self._int_theta += dt * th_
        Fv = np.zeros(6)
        c = self.coef
        b1, b2 = c.B44, c.B44q
        if c.ikeda_omega > 0:
            U = max(u, 0.0)
            b1 = b1 + c.B_F0 * (1 + 4.1 * U / (c.ikeda_omega * self.L)) + c.B_L1 * U
            K2 = (0.04 * c.ikeda_omega * self.L / U) ** 2 if U > 1e-6 else math.inf
            b2 = b2 + c.B_Eq * (1.0 if math.isinf(K2) else K2 / (1 + K2))
        Fv[3] = -(b1 * p + b2 * abs(p) * p)
        F = -crb - mu + self.restoring() + Fv + self.wave_force() + self.mmg_forces()
        if self.raw is not None and self.waves:
            R_aw = self.raw.update(self, dt)
            F[0] -= R_aw
            self.last["R_aw"] = R_aw
        free = self.dof > 0
        nud = np.zeros(6)
        if free.all():
            nud = self.Minv @ F
        elif free.any():
            nud[free] = np.linalg.solve(self.M[np.ix_(free, free)], F[free])
        self.nu = (nu + dt * nud) * self.dof
        # kinematics: earth position from body velocities (yaw rotation; small roll and pitch for the position)
        psi = self.eta[5]
        c, s = math.cos(psi), math.sin(psi)
        u, v, w, p, q, r = self.nu
        self.eta[0] += dt * (c * u - s * v)
        self.eta[1] += dt * (s * u + c * v)
        self.eta[2] += dt * w
        phi, th = self.eta[3], self.eta[4]
        self.eta[3] += dt * (p + math.sin(phi) * math.tan(th) * q + math.cos(phi) * math.tan(th) * r)
        self.eta[4] += dt * (math.cos(phi) * q - math.sin(phi) * r)
        self.eta[5] += dt * (math.sin(phi) / math.cos(th) * q + math.cos(phi) / math.cos(th) * r)
        self.t += dt

    def rotation(self):
        phi, th, psi = self.eta[3:]
        cf, sf, ct, st, cp, sp = math.cos(phi), math.sin(phi), math.cos(th), math.sin(th), math.cos(psi), math.sin(psi)
        Rz = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1.0]])
        Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
        Rx = np.array([[1, 0, 0], [0, cf, -sf], [0, sf, cf]])
        return Rz @ Ry @ Rx


def _clean(a: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Capytaine's assembled arrays may carry an extra leading axis (all NaN in one slice) and NaN at single frequencies:
    merge the slices and interpolate the missing frequencies."""
    if a.ndim == 4:
        with np.errstate(all="ignore"):
            a = np.nanmean(a, axis=0)
    a = a.copy()
    bad = np.isnan(a).any(axis=(1, 2))
    if bad.any() and (~bad).sum() >= 2:
        for i in range(a.shape[1]):
            for j in range(a.shape[2]):
                a[bad, i, j] = np.interp(omega[bad], omega[~bad], a[~bad, i, j])
    return np.nan_to_num(a)


def wavenumber(omega, h, g=G):
    k = omega * omega / g
    for _ in range(100):
        t = math.tanh(k * h)
        f = g * k * t - omega * omega
        k -= f / (g * t + g * k * h * (1 - t * t))
    return k
