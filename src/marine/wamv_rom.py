"""Reduced model of the WAM-V 16 USV (src/marine/wamv.py): the Cummins seakeeping model of src/marine/reduced.py (BoatROM)
with the vessel's own Capytaine coefficients (both demihulls, examples/n_boat/capytaine_wamv.py), and manoeuvring forces of a
twin-hull with two fixed stern thrusters (differential thrust, no rudder).

Body frame at the centre of gravity, x forward, y port, z up; velocities (u, v, w, p, q, r).

* Surge resistance, per demihull at its own axial speed u_j = u - r y_j (the yaw moment of a catamaran from the different
  speeds of its demihulls): X_j = -R(u_j) / 2. Default (``Params.propulsion = "propeller"``): R(u) = X_u u + X_uu u |u| re-derived
  from the acceleration tests of the WAM-V USV16 (Sarda et al. 2016, Ocean Eng. 127, 305, Fig. 5) with the thrust the
  propellers give at speed (examples/n_boat/wamv_propeller.py; results/wamv/propulsion.json): Sarda's fit
  D(u) = 51.3 u + 72.4 u |u| was made with the bollard thrust at every speed, so it lumps the hull resistance and the loss of
  thrust with speed. ``propulsion = "bollard"``: the previous model, D(u) with the bollard thrust (research.md W1 to W14).
* Lateral hull force and yaw moment, per demihull (no interaction of the demihulls in the manoeuvring terms):
  - linear (lift of a low-aspect-ratio hull): the regressions of Clarke, Gedling & Hine (1983, Trans. RINA 125, 45) for
    Y'_v, Y'_r, N'_v, N'_r (on 1/2 rho L^2 U, 1/2 rho L^3 U) with the demihull's L, B, T, C_B, at the demihull's speed |u_j|;
  - quadratic cross-flow drag (the cross-flow principle; Faltinsen 2005, "Hydrodynamics of high-speed marine vehicles",
    Sect. 10.3; Fossen 2011, Handbook of marine craft hydrodynamics, Sect. 6.4): Y = -1/2 rho int C_D T(x) v_x |v_x| dx,
    N = -1/2 rho int x C_D T(x) v_x |v_x| dx with v_x = v + r x; the 2-D drag coefficient C_D of the section, from
    Hoerner's (1965) data for ship sections against B / 2T (the table of Fossen's MSS toolbox, Hoerner.m), unless an
    identified value is given (``Params.CD_cross``).
* The thrusters' underwater units (struts and pods of the VRX engine mesh): lateral force per leg
  -1/2 rho A (C_1 v_s |u_s| + C_DC v_s |v_s|) at the leg's local inflow (u_s, v_s) (the low-aspect-ratio lifting-surface form
  of Hoerner 1965: linear lift plus cross-flow drag), and the force a_H F it induces on the hull at x_H (the MMG rudder-hull
  interaction, Yasukawa & Yoshimura 2015). Textbook defaults: C_1 = Fujii's slope 6.13 Lambda / (Lambda + 2.25), C_DC = 1.1
  (flat plate normal to the flow), a_H = 0. Identified: C_1, C_DC, a_H, x_H from LBM captive runs of the hull with the legs
  (examples/n_boat/captive_wamv.py --legs, identify_wamv.py; ``load_identified``). Off with ``Params.struts = False``.
* Thrust (default): src/marine/propeller.py: the command sets the armature voltage of a 12 V DC trolling motor (the map
  that reproduces Sarda's Table 2 at J = 0), the shaft speed is a state (motor torque against the propeller torque and the
  rotor inertia), the VRX propeller's four-quadrant open-water characteristics (BEMT from the VRX mesh) give thrust and torque
  at the propeller's advance speed V_A = (1 - w)(u + q z_p - r y_p) (wake fraction w and thrust deduction t: 0, see
  wamv_propeller.py); thrust along the body x axis at the VRX propeller position, the motor's reaction torque about it.
  ``propulsion = "bollard"``: half of the measured total bollard thrust of both motors at the command (Sarda et al. 2016,
  Table 2, linear between the measured commands), at every speed.
* Restoring and Froude-Krylov force: linear (Capytaine's X) or, by default, body-nonlinear in heave, roll and pitch over strips
  of the two round demihulls under the local incident-wave surface (circular-segment areas, the incident pressure with the
  Smith factor exp(k z) at the strip's mean depth), with the linear diffraction force (X - X_FK) added; surge, sway and yaw
  take the full linear X. The thin pontoons (draft 0.10 m, tubes 0.43 m) can come out of the water in the short waves:
  the nonlinear buoyancy keeps that physical. Mean wave drift forces are not included.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .reduced import BoatROM, Coefficients
from .wamv import SARDA_TABLE2, WamV, sarda_drag

G = 9.81
# the converged panel-code file (examples/n_boat/capytaine_wamv.py --nx 200 --nth 16 --nomega 120 --omin 0.2 --omax 14 --tag _nx200)
CAPY_DEFAULT = Path(__file__).resolve().parents[2] / "examples" / "n_boat" / "results" / "wamv" / "capytaine_wamv_nx200.json"

# 2-D cross-flow drag coefficient of ship sections against B / (2 T): Hoerner's data as digitised in Fossen's MSS toolbox
# (github.com/cybergalactic/MSS, HYDRO/Hoerner.m, MIT licence; data reference Leite, Aranha, Umeda & de Conti 1998, Appl. Ocean
# Res. 20, 145), clamped to the tabulated range as there
HOERNER_X = np.array([0.0108623, 0.176606, 0.353025, 0.451863, 0.472838, 0.492877, 0.493252, 0.558473, 0.646401, 0.833589,
                      0.988002, 1.30807, 1.63918, 1.85998, 2.31288, 2.59998, 3.00877, 3.45075, 3.7379, 4.00309])
HOERNER_Y = np.array([1.96608, 1.96573, 1.89756, 1.78718, 1.58374, 1.27862, 1.21082, 1.08356, 0.998631, 0.87959, 0.828415,
                      0.759941, 0.691442, 0.657076, 0.630693, 0.596186, 0.586846, 0.585909, 0.559877, 0.559315])


COEF_DEFAULT = Path(__file__).resolve().parents[2] / "examples" / "n_boat" / "results" / "wamv" / "coefficients.json"
PROP_DEFAULT = Path(__file__).resolve().parents[2] / "examples" / "n_boat" / "results" / "wamv" / "propulsion.json"


def load_identified(p: "Params", path=COEF_DEFAULT, which: str = "identified") -> "Params":
    """Fill ``p`` with the coefficients identified from the LBM captive runs (examples/n_boat/identify_wamv.py).
    ``which``: "identified" (the hull's cross-flow C_D from the spin runs and the engine-leg model from the runs with the
    legs: the default since research.md W12; linear hull derivatives only if the file carries a converged "hull" entry,
    otherwise Clarke's), or "previous" (the first version: textbook legs). Leaves the defaults where the file has none."""
    path = Path(path)
    if not path.exists():
        return p
    c = json.loads(path.read_text())
    if which == "previous":
        cd = c.get("CD_spin_with_clarke", c.get("CD_cross"))
        if cd is not None:
            p.CD_cross = cd
        return p
    if c.get("CD_cross") is not None:
        p.CD_cross = c["CD_cross"]
    if c.get("hull"):
        p.hull_lin = {k: c["hull"][k] for k in ("Yv", "Yr", "Nv", "Nr")}
    lg = c.get("legs", {}).get("model")
    if lg:
        p.leg_C1, p.C_DC, p.leg_A = lg["C1"], lg["CDC"], lg["A"]
        p.leg_pos = tuple(lg["pos"])
        p.leg_aH, p.leg_xH = lg.get("aH", 0.0), lg.get("xH", 0.0)
        p.leg_source = lg.get("source", "identified")
    return p


def thrust_one(cmd: float) -> float:
    """Thrust of one thruster [N] at the command in [-1, 1]: half the measured total of both (Sarda et al. 2016, Table 2)."""
    c = 100.0 * float(np.clip(cmd, -1.0, 1.0))
    ks = np.array(sorted(SARDA_TABLE2))
    ks = np.insert(ks, np.searchsorted(ks, 0), 0)
    vs = np.array([0.0 if k == 0 else SARDA_TABLE2[k] for k in ks], float)
    return 0.5 * float(np.interp(c, ks, vs))


@dataclass
class Params:
    CD_cross: float | None = None    # 2-D cross-flow drag coefficient of the demihull section (None: Hoerner)
    struts: bool = True
    strut_span: float = 0.50         # submerged span of a thruster's strut and pod [m] (VRX engine mesh: base z -0.40 to the water line)
    strut_chord: float = 0.16        # [m] (VRX engine mesh: lateral area below the water line 0.080 m^2 over the 0.50 m span)
    C_DC: float = 1.1
    # identified leg model (examples/n_boat/identify_wamv.py from the LBM captive runs with the legs, research.md W10 on);
    # None / defaults: the textbook model above
    leg_C1: float | None = None      # coefficient of the v_s |u_s| term (None: Fujii's lift slope of the strut)
    leg_A: float | None = None       # lateral area below the water line [m^2] (None: span x chord)
    leg_pos: tuple | None = None     # (x, |y|, z) of the leg's lateral-area centre, body frame (None: the textbook position)
    leg_aH: float = 0.0              # force the legs induce on the hull, as a fraction of their own (MMG a_H)
    leg_xH: float = 0.0              # its longitudinal position, body frame (MMG x_H) [m]
    leg_source: str = "textbook (Fujii lift slope, flat-plate cross-flow drag)"
    hull_lin: dict | None = None     # identified linear derivatives Y'v, Y'r, N'v, N'r of the demihull (None: Clarke 1983)
    nonlinear: bool = True
    n_strips: int = 48
    omega_max: float = 8.8           # panel-code frequencies used (the irregular frequencies above, see trimmed_capytaine)
    kernel_mode: str = "convolution" # direct convolution of the retardation kernels (the ERA fits of order 8 missed by up to 50 %)
    speed_terms: bool = False
    T_kernel: float = 25.0           # length of the retardation kernels [s] (the gap resonances ring long; below half the
                                     # period 2 pi / d omega = 55 s of the discrete frequency set)
    propulsion: str = "propeller"    # "propeller": motor + propeller at speed, re-derived resistance; "bollard": the previous model
    prop_file: str | None = None     # results of examples/n_boat/wamv_propeller.py (None: PROP_DEFAULT)
    sources: dict = field(default_factory=dict)


def trimmed_capytaine(capy_json, omega_max: float):
    """The panel-code file restricted to omega <= omega_max (written next to it once). Above about 8.8 rad/s the radiation
    damping of the WAM-V mesh turns negative at the irregular frequencies of the demihulls (the first one of a 0.36 m wide,
    0.10 m deep section is near 11 rad/s) in spite of the lid: those frequencies are left out and the kernel integral is
    tapered to zero below omega_max (reduced.retardation_kernels). The few negative values of the diagonal damping at the
    lowest frequencies (roll and yaw, |B| < 1e-3 of their peak: round-off) are set to zero."""
    p = Path(capy_json)
    q = p.with_name(p.stem + f"_w{omega_max:g}.json")
    if q.exists() and q.stat().st_mtime >= p.stat().st_mtime:
        return q
    d = json.loads(p.read_text())
    om = np.array(d["omega"], float)
    keep = om <= omega_max
    for k in ("A", "B", "X_re", "X_im", "XFK_re", "XFK_im"):
        d[k] = np.array(d[k])[keep].tolist()
    B = np.array(d["B"])
    for i in range(6):
        B[:, i, i] = np.maximum(B[:, i, i], 0.0)
    d["B"] = B.tolist()
    d["omega"] = om[keep].tolist()
    d["trimmed"] = {"omega_max": omega_max, "from": p.name}
    q.write_text(json.dumps(d, default=float))
    return q


class WamvROM(BoatROM):
    def __init__(self, capy_json, params: Params | None = None, dt: float = 0.01, hull: WamV | None = None):
        self.p = params or Params()
        capy_json = trimmed_capytaine(capy_json, self.p.omega_max)
        super().__init__(capy_json, Coefficients(), dt=dt, kernel_mode=self.p.kernel_mode)
        # the strip-theory forward-speed terms of reduced.py are off: their time-domain form carries the integral of the
        # pitch angle, which is not bounded at low encounter frequencies (following seas): the model went unstable there
        self.speed_terms = self.p.speed_terms
        if self.p.T_kernel != 6.0:
            self._rebuild_radiation(self.p.T_kernel)
        d = self.d
        self.rho = d["rho"]
        hs = d["hydrostatics"]
        self.C33 = self.rho * G * hs["Awp"]
        self.C44 = self.rho * G * hs["V"] * hs["GM_T"]
        self.C55 = self.rho * G * hs["V"] * hs["GM_L"]
        if hull is None:
            geo = json.loads((Path(capy_json).parent / "geometry.json").read_text())["sections"]
            hull = WamV(x=np.array(geo["x"]), yc=np.array(geo["yc"]), zc=np.array(geo["zc"]), r=np.array(geo["r"]))
        self.hull = hull
        self.cmd = np.zeros(2)               # thruster commands (port, starboard) in [-1, 1]
        self.T = np.zeros(2)
        hp = hull.thruster_positions_body()
        self.prop_b = hp                     # (port, starboard) propeller hub positions, body frame
        self.Xu, self.Xuu = 51.3, 72.4       # surge resistance (Sarda's fit; replaced below with the propeller model)
        self.prop = None
        if self.p.propulsion == "propeller":
            from .propeller import Propulsor, load_propulsion

            ow, mo, pd = load_propulsion(self.p.prop_file or PROP_DEFAULT)
            self.prop = Propulsor(ow, mo, 2, pd["rho"])
            self.prop_info = pd
            self._cmap_c = np.asarray(pd["command_map"]["cmd"], float)
            self._cmap_V = np.asarray(pd["command_map"]["V"], float)
            self.Xu, self.Xuu = pd["drag"]["Xu"], pd["drag"]["Xuu"]
            self.w_wake, self.t_ded, self.hand = pd["w"], pd["t"], float(pd["hand"])
            self._prop_t = None
        elif self.p.propulsion != "bollard":
            raise ValueError(self.p.propulsion)
        self.Qm = np.zeros(2)
        # strips of each demihull over the wetted length (calm water), body frame
        z_wl = hull.z_wl
        yc, zc, r = hull.section(hull.x)
        wet = (zc - r) < z_wl
        xa, xb = hull.x[wet][0], hull.x[wet][-1]
        n = self.p.n_strips
        xe = np.linspace(xa, xb, n + 1)
        xs = 0.5 * (xe[1:] + xe[:-1])
        self.sx = xs - hull.LCG                # strip centres, body x
        self.sdx = np.diff(xe)
        syc, szc, sr = hull.section(xs)
        self.syc, self.sr = syc, sr
        self.szc = szc - hull.KG               # circle centre height, body frame
        self.T0 = np.clip(z_wl - (szc - sr), 0.0, None)            # calm draft of the strip
        hw = np.sqrt(np.clip(sr ** 2 - (z_wl - szc) ** 2, 0, None))
        self.B0 = 2 * hw
        # demihull particulars (Clarke's regressions)
        L = xb - xa
        Tm = float(self.T0.max())
        Bm = float(self.B0.max())
        Vd = 0.5 * hs["V"]
        CB = Vd / (L * Bm * Tm)
        self.demi = dict(L=L, T=Tm, B=Bm, CB=CB, x_mid=0.5 * (xa + xb) - hull.LCG)
        k = math.pi * (Tm / L) ** 2
        self.clarke = dict(Yv=-k * (1 + 0.40 * CB * Bm / Tm), Yr=-k * (-0.5 + 2.2 * Bm / L - 0.080 * Bm / Tm),
                           Nv=-k * (0.5 + 2.4 * Tm / L), Nr=-k * (0.25 + 0.039 * Bm / Tm - 0.56 * Bm / L))
        self.lin = dict(self.clarke) if self.p.hull_lin is None else {k: float(self.p.hull_lin[k]) for k in ("Yv", "Yr", "Nv", "Nr")}
        BT = np.where(self.T0 > 1e-4, self.B0 / (2 * np.maximum(self.T0, 1e-4)), 4.0)
        self.CD_hoerner = np.interp(BT, HOERNER_X, HOERNER_Y)
        self.CD = self.CD_hoerner if self.p.CD_cross is None else np.full_like(self.CD_hoerner, self.p.CD_cross)
        self.z_lat = float((self.szc[np.argmax(self.T0)] - sr.max()) + 0.5 * Tm)   # height of the lateral force (mid draft), body
        # thruster struts
        self.strut_A = self.p.strut_span * self.p.strut_chord if self.p.leg_A is None else self.p.leg_A
        Lam = self.p.strut_span / self.p.strut_chord
        self.f_alpha = 6.13 * Lam / (Lam + 2.25) if self.p.leg_C1 is None else self.p.leg_C1
        self.strut_b = hp.copy()
        if self.p.leg_pos is None:
            self.strut_b[:, 2] = (z_wl - hull.KG) - 0.5 * self.p.strut_span
            self.strut_b[:, 0] += 0.20                                # the strut stands ahead of the propeller (VRX engine mesh)
        else:
            xl, yl, zl = self.p.leg_pos
            self.strut_b = np.array([[xl, yl, zl], [xl, -yl, zl]])
        # nonlinear restoring
        self.nonlinear = False
        if self.p.nonlinear:
            self._setup_nonlinear()
        self.last = {}

    def _rebuild_radiation(self, T_k: float):
        """Retardation kernels over T_k seconds (the gap resonances between the demihulls ring longer than the default 6 s)
        and A_inf again from Ogilvie's relation, as BoatROM.__init__ does."""
        from .reduced import Radiation, _clean
        d = self.d
        om_all = np.array(d["omega"], float)
        fin = np.isfinite(om_all)
        mask = np.zeros((6, 6), bool)
        for grp in ((0, 2, 4), (1, 3, 5)):
            for i in grp:
                for j in grp:
                    mask[i, j] = True
        Bw = np.where(mask[None], _clean(np.array(d["B"], float)[..., fin, :, :], self.omega), 0.0)
        self.rad = Radiation(self.omega, Bw, self.dt, T_k=T_k, mode=self.p.kernel_mode)
        tk = self.rad.t
        # Gaussian lag window on the kernels (spectral analysis, e.g. Jenkins & Watts 1968): K_w(t) = K(t) exp(-t^2 / (2 tau^2)).
        # Its Fourier transform is positive, so the damping the windowed kernel realises, B smoothed over 1 / tau in
        # frequency, is never negative: the memory force stays passive. A hard truncation of the long-ringing kernels of the
        # gap resonances between the demihulls (B44 = 3.7e4 N m s at 7.74 rad/s, narrower than the 0.115 rad/s frequency step)
        # gave -5e3 N m s near the roll natural frequency and an unstable roll.
        tau = T_k / 4.0
        win = np.exp(-0.5 * (tk / tau) ** 2)
        self.rad.K = self.rad.K * win[:, None, None]
        self.kernel_window = {"type": "gaussian", "tau_s": tau, "smoothing_rad_s": 1.0 / tau}
        wts = np.full(len(tk), self.dt)
        wts[0] = wts[-1] = 0.5 * self.dt
        Ainf_o = np.zeros((len(self.omega), 6, 6))
        for n_, w_ in enumerate(self.omega):
            Ainf_o[n_] = self.A_w[n_] + np.einsum("t,tij->ij", wts * np.sin(w_ * tk), self.rad.K) / w_
        sel = self.omega >= 0.3 * self.omega.max()
        self.A_inf = np.where(mask, Ainf_o[sel].mean(axis=0), 0.0)
        self.M = self.M_RB + self.A_inf
        self.Minv = np.linalg.inv(self.M)

    # -------------------------------------------------------------- time step
    def step(self, dt: float | None = None):
        """BoatROM.step with the radiation memory of the new velocity taken implicitly: the convolution integral of Cummins'
        equation by the trapezoid rule, sum_k w_k K(t_k) nu_{n+1-k}, its k = 0 term (weight dt / 2) on the left-hand side,
        (M + A_inf + dt/2 K(0)) (nu_{n+1} - nu_n) = dt (F_n - sum_{k>=1} w_k K_k nu_{n+1-k} - dt/2 K(0) nu_n).
        Explicitly (BoatROM) the roll of the catamaran grew: its memory carries a nearly undamped potential-flow mode of the
        water between the demihulls near 7.7 rad/s (research.md W5)."""
        if self.p.kernel_mode != "convolution":
            return super().step(dt)
        dt = self.dt if dt is None else dt
        nu = self.nu
        u, v, w, p, q, r = nu
        m = self.m
        Ix, Iy, Iz = np.diag(self.M_RB)[3:]
        crb = np.array([m * (q * w - r * v), m * (r * u - p * w), m * (p * v - q * u),
                        (Iz - Iy) * q * r, (Ix - Iz) * r * p, (Iy - Ix) * p * q])
        rad = self.rad
        if not hasattr(self, "_w_conv"):
            wk = np.full(len(rad.t), self.dt)
            wk[0] *= 0.5
            wk[-1] *= 0.5
            self._w_conv = wk
            self._WK = wk[:, None, None] * rad.K                     # (T, 6, 6)
            self._K0 = self._WK[0]
        WK = self._WK
        past = np.einsum("tij,tj->i", WK[1:], rad.hist[:-1])     # hist[0] = nu_n: the k = 1 term
        F = -crb - past - self._K0 @ nu + self.restoring() + self.wave_force() + self.mmg_forces()
        Meff = self.M + self._K0
        free = self.dof > 0
        dnu = np.zeros(6)
        if free.all():
            dnu = np.linalg.solve(Meff, dt * F)
        elif free.any():
            dnu[free] = np.linalg.solve(Meff[np.ix_(free, free)], dt * F[free])
        self.nu = (nu + dnu) * self.dof
        rad.hist = np.roll(rad.hist, 1, axis=0)
        rad.hist[0] = self.nu
        psi = self.eta[5]
        c, s_ = math.cos(psi), math.sin(psi)
        u, v, w, p, q, r = self.nu
        self.eta[0] += dt * (c * u - s_ * v)
        self.eta[1] += dt * (s_ * u + c * v)
        self.eta[2] += dt * w
        phi, th = self.eta[3], self.eta[4]
        self.eta[3] += dt * (p + math.sin(phi) * math.tan(th) * q + math.cos(phi) * math.tan(th) * r)
        self.eta[4] += dt * (math.cos(phi) * q - math.sin(phi) * r)
        self.eta[5] += dt * (math.sin(phi) / math.cos(th) * q + math.cos(phi) / math.cos(th) * r)
        self.t += dt

    # -------------------------------------------------------------- nonlinear strip hydrostatics + Froude-Krylov
    def _setup_nonlinear(self):
        # equilibrium height of the CoG above the still water from the strips (Newton)
        self.nonlinear = True
        self.z_cg_eq = self.hull.KG - self.hull.z_wl
        mg = self.m * G
        for _ in range(40):
            f0 = self._strip_force(np.array([0, 0, self.z_cg_eq]), np.eye(3), 0.0, waves=False)[0][2] - mg
            f1 = self._strip_force(np.array([0, 0, self.z_cg_eq + 1e-5]), np.eye(3), 0.0, waves=False)[0][2] - mg
            self.z_cg_eq -= f0 / ((f1 - f0) / 1e-5)

    def _strip_force(self, xc, R, t, waves=True):
        """Vertical buoyancy + incident-wave (Froude-Krylov) force of every strip and its moment about the CoG, world frame."""
        Ps = []
        for side in (1.0, -1.0):
            Ps.append(np.stack([self.sx, side * self.syc, self.szc], 1))
        P = np.concatenate(Ps)                                     # circle centres, body frame
        rr = np.concatenate([self.sr, self.sr])
        dx = np.concatenate([self.sdx, self.sdx])
        W = xc[None, :] + P @ R.T                                  # world
        eta = np.zeros(len(P))
        if waves and self.waves:
            wv = self._prep()
            zref = -0.5 * np.concatenate([self.T0, self.T0])        # mean depth of the strip
            ph = np.outer(W[:, 0], wv["k"] * wv["cc"]) + np.outer(W[:, 1], wv["k"] * wv["sc"]) - wv["om"] * t + wv["ph"]
            eta = (np.cos(ph) * (wv["a"][None, :] * np.exp(np.outer(zref, wv["k"])))).sum(1)
        # the section in the plane normal to the body x axis: a circle; its depth below the water at the strip (heel enters
        # through the centre height of each demihull)
        h = eta - (W[:, 2] - rr)
        A, _ = WamV.segment(rr, h)
        Fz = self.rho * G * A * dx
        F = np.array([0.0, 0.0, Fz.sum()])
        arm = W - xc[None, :]
        M = np.array([(arm[:, 1] * Fz).sum(), -(arm[:, 0] * Fz).sum(), 0.0])
        self.last["wet_fraction"] = float(np.mean(h > 0))
        self.last["min_immersion"] = float(h.min())
        return F, M

    def restoring(self):
        if not self.nonlinear:
            return super().restoring()
        R = self.rotation()
        xc = np.array([self.eta[0], self.eta[1], self.z_cg_eq + self.eta[2]])
        F, M = self._strip_force(xc, R, self.t)
        F[2] -= self.m * G
        return np.concatenate([R.T @ F, R.T @ M])

    def wave_force(self):
        """Linear excitation; in the nonlinear mode heave, roll and pitch take only the diffraction part (their Froude-Krylov
        part is in the strip forces)."""
        if not self.waves:
            return np.zeros(6)
        nl = self.nonlinear
        self.nonlinear = False
        F = super().wave_force()
        if nl:
            wv = self._prep()
            beta = wv["chi"] - self.eta[5]
            XFK = self._Xb(table_fk(self), beta)
            ph = wv["k"] * (self.eta[0] * wv["cc"] + self.eta[1] * wv["sc"]) + wv["ph"] - wv["om"] * self.t
            Ffk = np.real((XFK * (wv["a"] * np.exp(1j * ph))[:, None]).sum(axis=0))
            F[2:5] -= Ffk[2:5]
        self.nonlinear = nl
        return F

    # -------------------------------------------------------------- manoeuvring
    def mmg_forces(self):
        rho = self.rho
        u, v, w, p, q, r = self.nu
        F = np.zeros(6)
        Xh = Yh = Nh = 0.0
        dm = self.demi
        c = self.lin
        L = dm["L"]
        for yj in (self.syc.mean(), -self.syc.mean()):
            uj = u - r * yj
            Xj = -0.5 * (self.Xu * uj + self.Xuu * uj * abs(uj))
            Uj = abs(uj)
            sgn = 1.0 if uj >= 0 else -1.0                         # going astern: bow and stern swap (asymmetric terms change sign)
            vm = v + r * dm["x_mid"]
            Yl = 0.5 * rho * L * L * Uj * (c["Yv"] * vm + sgn * c["Yr"] * r * L)
            Nl = 0.5 * rho * L ** 3 * Uj * (sgn * c["Nv"] * vm + c["Nr"] * r * L)
            Xh += Xj
            Yh += Yl
            Nh += Nl + dm["x_mid"] * Yl - yj * Xj
        # cross-flow drag over the strips of both demihulls
        vx = v + r * self.sx
        dY = -0.5 * rho * self.CD * self.T0 * vx * np.abs(vx) * self.sdx
        Ycf = 2.0 * float(dY.sum())
        Ncf = 2.0 * float((self.sx * dY).sum())
        Yh += Ycf
        Nh += Ncf
        F[0] += Xh
        F[1] += Yh
        F[5] += Nh
        F[3] += -self.z_lat * Yh
        # thrusters
        if self.prop is None:
            self.T = np.array([thrust_one(self.cmd[0]), thrust_one(self.cmd[1])])
            Tb = self.T
        else:
            if self._prop_t != self.t:           # advance the motors once per time step
                self._prop_t = self.t
                pb = self.prop_b
                Va = (1.0 - self.w_wake) * (u + q * pb[:, 2] - r * pb[:, 1])
                V = np.interp(self.cmd, self._cmap_c, self._cmap_V)
                self.T, self.Qm = self.prop.step(V, Va, self.dt)
            Tb = (1.0 - self.t_ded) * self.T
            F[3] -= self.hand * float(self.Qm[0] + self.Qm[1])      # reaction torque of the motors about the shafts (body x)
        for i in range(2):
            Ft = np.array([Tb[i], 0.0, 0.0])
            F[:3] += Ft
            F[3:] += np.cross(self.prop_b[i], Ft)
        # struts of the thrusters
        Ys = 0.0
        if self.p.struts:
            for i in range(2):
                xs, ys, zs = self.strut_b[i]
                us, vs = u - r * ys, v + r * xs
                Fy = -0.5 * rho * self.strut_A * (self.f_alpha * vs * abs(us) + self.p.C_DC * vs * abs(vs))
                Fs = np.array([0.0, Fy, 0.0])
                F[:3] += Fs
                F[3:] += np.cross(self.strut_b[i], Fs)
                Ys += Fy
                if self.p.leg_aH:
                    # the lateral force the leg induces on the hull (MMG: a_H F at x_H), at the hull's lateral-force height
                    Fh = np.array([0.0, self.p.leg_aH * Fy, 0.0])
                    F[:3] += Fh
                    F[3:] += np.cross(np.array([self.p.leg_xH, 0.0, self.z_lat]), Fh)
        self.last.update(X_hull=Xh, Y_hull=Yh, N_hull=Nh, Y_cross=Ycf, N_cross=Ncf, Y_struts=Ys, T_port=self.T[0], T_stbd=self.T[1])
        if self.prop is not None:
            self.last.update(rpm_port=float(self.prop.rpm[0]), rpm_stbd=float(self.prop.rpm[1]))
        return F

    def describe(self):
        return {"demihull": self.demi, "clarke": self.clarke, "linear_derivatives_used": self.lin, "CD_cross_mean": float(np.average(self.CD, weights=self.T0 * self.sdx)),
                "CD_source": "Hoerner (1965) via Fossen's MSS Hoerner.m" if self.p.CD_cross is None else "identified (Params.CD_cross)",
                "strut": {"A": self.strut_A, "C1": self.f_alpha, "C_DC": self.p.C_DC, "aH": self.p.leg_aH, "xH": self.p.leg_xH,
                          "pos_body": self.strut_b.tolist(), "on": self.p.struts, "source": self.p.leg_source},
                "prop_body": self.prop_b.tolist(), "z_lat": self.z_lat,
                "propulsion": self.p.propulsion, "surge_resistance": {"Xu": self.Xu, "Xuu": self.Xuu}, "nonlinear": self.nonlinear,
                "z_cg_eq": getattr(self, "z_cg_eq", None), "A_inf_diag": np.diag(self.A_inf).tolist(), "rho": self.rho}


def table_fk(rom):
    """The Froude-Krylov excitation per component, tabulated over the relative heading like BoatROM._prep (cached)."""
    wv = rom._prep()
    if "XFKT" in wv:
        return wv["XFKT"]
    om = wv["om"]
    io = np.clip(np.searchsorted(rom.omega, om) - 1, 0, len(rom.omega) - 2)
    fo = np.clip((om - rom.omega[io]) / (rom.omega[io + 1] - rom.omega[io]), 0, 1)
    X = rom.XFK
    Xw = (1 - fo)[:, None, None] * X[io] + fo[:, None, None] * X[io + 1]
    sgn = np.array([1, -1, 1, -1, 1, -1], float)
    wv["XFKT"] = np.concatenate([Xw, Xw[:, ::-1][:, 1:] * sgn], axis=1)
    return wv["XFKT"]
