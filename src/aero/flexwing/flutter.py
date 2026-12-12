"""Linear aeroelastic stability (flutter and divergence) from the time-domain model, and the Goland wing.

The continuous-time model of :meth:`FlexibleAircraft.derivative` (structure, apparent mass, Wagner lag states,
the same load code as the time steps) is linearised by central differences about the undeformed state at each
airspeed; flutter is the lowest airspeed at which an oscillatory eigenvalue crosses into the right half-plane,
divergence the lowest at which a real eigenvalue does (eigenvalue sweep plus bisection).

Goland wing (Goland, J. Appl. Mech. 12 (1945) A197-A208): uniform cantilever, half span 6.096 m, chord 1.8288 m,
elastic axis at 33 % chord, centre of mass at 43 %, mass 35.71 kg/m, polar inertia about the elastic axis
8.64 kg m, EI 9.77e6 N m^2, GJ 0.987e6 N m^2 (the data set of Patil, Hodges and Cesnik, J. Aircraft 37 (2000)
753-760, and Durmus and Kaya, WCCM-ECCOMAS 2020, table 5). Reference flutter speed and frequency of Theodorsen
strip theory: 137.2 m/s and 70.7 rad/s (Goland 1945, corrected, as tabulated by Patil et al. 2000 and Durmus and
Kaya 2020, table 6). The air density of that value is sea level, 1.225 kg/m^3: our independent frequency-domain
solution with the exact Theodorsen function (:func:`theodorsen_k_method`) gives 136.9 m/s and 70.0 rad/s there
(146.6 m/s at 1.02 kg/m^3, a density some later papers quote).

:func:`theodorsen_k_method`: the classical k (V-g) method on the clamped beam modes with Theodorsen's exact
``C(k) = H1(k) / (H1(k) + i H0(k))`` (Hankel functions of the second kind), lift and moment in the form of
Smilg and Wasserman (e.g. Hodges and Pierce, Introduction to Structural Dynamics and Aeroelasticity, 2nd ed.,
2011, sec. 5.5), integrated over the span: an independent check of the time-domain model's strip mode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .aero import Strip
from .aircraft import FlexibleAircraft, GliderControls
from .beam import Beam, BeamProps
from .glider import Configuration
from .structure import ElasticWing, HalfFrame

GOLAND = {"half_span": 6.096, "chord": 1.8288, "ea": 0.33, "cg": 0.43, "mass": 35.71, "I_ea": 8.64, "EI": 9.77e6,
          "GJ": 0.987e6, "rho": 1.225}
GOLAND_REF = {"flutter_speed": 137.2, "flutter_frequency": 70.7,
              "source": "Goland (1945), strip theory, corrected; tabulated by Patil, Hodges and Cesnik (2000) and "
                        "Durmus and Kaya (2020); sea-level density"}


def build_goland(n_el: int = 20, n_strips: int = 20, n_modes: int | None = 8, rho: float | None = None) -> Configuration:
    g = GOLAND
    L, c = g["half_span"], g["chord"]
    d = (g["cg"] - g["ea"]) * c
    props = BeamProps(EI_n=g["EI"], EI_f=100.0 * g["EI"], GJ=g["GJ"], m=g["mass"], I_a=g["I_ea"], d=d)
    beams = [Beam(L, props, n_el=n_el) for _ in range(2)]
    x_ea = -g["ea"] * c
    frames = [HalfFrame(np.array([x_ea, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0, 0]),
                        np.array([0.0, 0, 1.0])),
              HalfFrame(np.array([x_ea, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0, 0]),
                        np.array([0.0, 0, 1.0]))]
    wing = ElasticWing(beams, frames, n_modes=n_modes, zeta=0.0)
    ys = np.linspace(-L, L, 2 * n_strips + 1)
    a = (-0.5 * c - x_ea) / (0.5 * c)
    strips = []
    e_f, n_up = np.array([1.0, 0, 0]), np.array([0.0, 0, 1.0])
    for k in range(2 * n_strips):
        y0, y1 = ys[k], ys[k + 1]
        ym = 0.5 * (y0 + y1)
        A = np.array([-0.25 * c, y0, 0.0])
        B = np.array([-0.25 * c, y1, 0.0])
        strips.append(Strip(A=A, B=B, P=np.array([-0.75 * c, ym, 0.0]), n0=n_up, e_p=np.cross(e_f, n_up),
                            E=np.array([x_ea, ym, 0.0]), chord=c, a=a, group="wing", half=0 if ym > 0 else 1,
                            cd0=0.0, cd_k=0.0))
    m = 2 * L * g["mass"]
    return Configuration(name="Goland wing", mass=m, inertia=np.eye(3) * m, wing=wing, strips=strips,
                         rho=g["rho"] if rho is None else rho, info={"a": a})


def clamped_jacobian(ac: FlexibleAircraft, V: float, eps: float = 1e-6, ctrl: GliderControls | None = None,
                     x0: np.ndarray | None = None) -> np.ndarray:
    ac.v_clamped = np.array([V, 0.0, 0.0])
    ctrl = ctrl or GliderControls()
    nx = 2 * ac.ne + 2 * ac.aero.n
    x0 = np.zeros(nx) if x0 is None else x0
    J = np.zeros((nx, nx))
    for i in range(nx):
        e = np.zeros(nx)
        e[i] = eps
        J[:, i] = (ac.derivative(x0 + e, ctrl) - ac.derivative(x0 - e, ctrl)) / (2 * eps)
    return J


@dataclass
class StabilityPoint:
    V: float
    eig: np.ndarray


def eigen_sweep(ac: FlexibleAircraft, speeds, n_track: int = 6) -> dict:
    """Eigenvalues of the clamped wing over ``speeds``: for each speed the ``n_track`` oscillatory eigenvalues
    of lowest frequency (frequency, damping ratio) and the largest real part of all."""
    out = {"V": [], "freq": [], "zeta": [], "max_real": [], "max_real_osc": [], "max_real_real": []}
    for V in speeds:
        lam = np.linalg.eigvals(clamped_jacobian(ac, float(V)))
        osc = lam[lam.imag > 1e-3]
        osc = osc[np.argsort(osc.imag)][:n_track]
        real = lam[np.abs(lam.imag) <= 1e-3]
        out["V"].append(float(V))
        f = np.full(n_track, np.nan)
        z = np.full(n_track, np.nan)
        f[:len(osc)] = osc.imag
        z[:len(osc)] = -osc.real / np.abs(osc)
        out["freq"].append(f)
        out["zeta"].append(z)
        out["max_real"].append(float(lam.real.max()))
        out["max_real_osc"].append(float(osc.real.max()) if len(osc) else -np.inf)
        out["max_real_real"].append(float(real.real.max()) if len(real) else -np.inf)
    return {k: np.asarray(v) for k, v in out.items()}


def critical_speed(ac: FlexibleAircraft, V_lo: float, V_hi: float, kind: str = "flutter", n_scan: int = 24,
                   tol: float = 0.05) -> dict:
    """Lowest speed in [V_lo, V_hi] at which an oscillatory (``flutter``) or real (``divergence``) eigenvalue has a
    positive real part; ``None`` if there is none. Frequency [rad/s] of the critical eigenvalue for flutter."""

    def crit(V):
        lam = np.linalg.eigvals(clamped_jacobian(ac, V))
        sel = lam[lam.imag > 1e-3] if kind == "flutter" else lam[np.abs(lam.imag) <= 1e-3]
        if len(sel) == 0:
            return -np.inf, 0.0
        # undamped modes the air does not touch (in-plane bending without drag) sit on the imaginary axis:
        # count an eigenvalue as unstable only below a damping ratio of -1e-5
        score = sel.real / np.maximum(np.abs(sel), 1e-12) - 1e-5 if kind == "flutter" else sel.real - 1e-9
        i = int(np.argmax(score))
        return float(score[i]), float(abs(sel[i].imag))

    Vs = np.linspace(V_lo, V_hi, n_scan)
    prev = None
    for V in Vs:
        r, _ = crit(V)
        if r > 0.0:
            if prev is None:
                return {"speed": float(V), "frequency": crit(V)[1], "bracket": False}
            a, b = prev, V
            while b - a > tol:
                m = 0.5 * (a + b)
                if crit(m)[0] > 0.0:
                    b = m
                else:
                    a = m
            # frequency of the eigenvalue that crossed, read just above the crossing
            return {"speed": float(0.5 * (a + b)), "frequency": crit(b)[1], "bracket": True}
        prev = V
    return {"speed": None, "frequency": None, "bracket": False}


def goland_benchmark(mode: str = "strip", n_modes: int | None = 8, n_el: int = 20, n_strips: int = 20) -> dict:
    cfg = build_goland(n_el=n_el, n_strips=n_strips, n_modes=n_modes)
    ac = FlexibleAircraft(cfg, aero_mode=mode, clamped=True, gravity=False)
    fl = critical_speed(ac, 100.0, 200.0, "flutter")
    dv = critical_speed(ac, 100.0, 400.0, "divergence")
    return {"mode": mode, "flutter_speed": fl["speed"], "flutter_frequency": fl["frequency"],
            "divergence_speed": dv["speed"], "reference": GOLAND_REF, "n_modes_per_half": n_modes,
            "n_elements": n_el, "n_strips_per_half": n_strips, "natural_frequencies": cfg.wing.halves[0]["freq"][:4]}


def theodorsen_k_method(beam, b: float, a: float, rho: float, n_modes: int = 8, k_range=(0.05, 2.0),
                        n_k: int = 4000) -> dict:
    """Flutter of a clamped straight beam (:class:`~src.aero.flexwing.beam.Beam`, semichord ``b``, elastic axis
    ``a`` semichords behind mid-chord) by the k method with the exact Theodorsen function. Structural damping
    ``g`` required for neutral motion at each reduced frequency; flutter where ``g`` of a mode crosses zero
    from below. Returns the lowest crossing (speed, frequency, k)."""
    import scipy.linalg as sla
    import scipy.special as sp

    w, V = beam.modes(n_modes)
    X = beam.nodal(V)
    s = beam.s
    M, K = V.T @ beam.M @ V, V.T @ beam.K @ V
    wt = np.gradient(s) * 0.0
    wt[1:-1] = 0.5 * (s[2:] - s[:-2])
    wt[0], wt[-1] = 0.5 * (s[1] - s[0]), 0.5 * (s[-1] - s[-2])
    T = np.stack([-X[:, 0], X[:, 4]], axis=1)  # (nodes, 2, modes): plunge down, pitch up
    ks = np.linspace(k_range[0], k_range[1], n_k)
    rows = []
    for k in ks:
        H1, H0 = sp.hankel2(1, k), sp.hankel2(0, k)
        C = H1 / (H1 + 1j * H0)
        Lh = 1 - 2j * C / k
        La = 0.5 - 1j * (1 + 2 * C) / k - 2 * C / k**2
        Mh, Ma = 0.5, 3.0 / 8.0 - 1j / k
        A = math.pi * rho * np.array([[b**2 * Lh, b**3 * (La - (0.5 + a) * Lh)],
                                      [b**3 * (Mh - (0.5 + a) * Lh),
                                       b**4 * (Ma - (0.5 + a) * (La + Mh) + (0.5 + a) ** 2 * Lh)]])
        Ab = np.einsum("i,iam,ab,ibn->mn", wt, T, A, T)
        lam = 1.0 / sla.eigvals(K, M + Ab)    # (1 + i g) / w^2
        om = 1.0 / np.sqrt(lam.real)
        g = lam.imag / lam.real
        o = np.argsort(om)
        rows.append((om[o], g[o]))
    best = None
    for i in range(1, len(ks)):
        for j in range(min(4, len(rows[i][0]))):
            g0, g1 = rows[i - 1][1][j], rows[i][1][j]
            if g0 < 0.0 <= g1 or g1 < 0.0 <= g0:
                t = g0 / (g0 - g1)
                k = ks[i - 1] + t * (ks[i] - ks[i - 1])
                om = rows[i - 1][0][j] + t * (rows[i][0][j] - rows[i - 1][0][j])
                Vf = om * b / k
                if best is None or Vf < best["speed"]:
                    best = {"speed": float(Vf), "frequency": float(om), "k": float(k)}
    return best or {"speed": None, "frequency": None, "k": None}


__all__ = ["theodorsen_k_method", "GOLAND", "GOLAND_REF", "build_goland", "clamped_jacobian", "eigen_sweep", "critical_speed",
           "goland_benchmark"]


def free_flight_jacobian(config, V: float, aero_mode: str = "vlm", eps: float = 1e-6) -> tuple[np.ndarray, dict]:
    """Linearisation of the free-flying aircraft (rigid body + modes + lag states) about the static aeroelastic
    trim in level flight at ``V`` (:func:`~src.aero.flexwing.trim.trim`; the thrust is set to the drag, capped
    at full throttle). State of :meth:`FlexibleAircraft.derivative`."""
    from .trim import trim

    tr = trim(config, V, 1.0, aero_mode=aero_mode)
    ac = FlexibleAircraft(config, aero_mode=aero_mode)
    al = math.radians(tr["alpha_deg"])
    thr = ac.thrust(1.0, V)
    ctrl = GliderControls(elevator=math.radians(tr["elevator_deg"]),
                          throttle=float(min(1.0, tr["drag_N"] / thr)) if thr > 0 else 0.0)
    n = ac.aero.n
    x0 = np.zeros(8 + 2 * ac.ne + 2 * n)
    x0[:3] = V * np.array([math.cos(al), 0.0, -math.sin(al)])
    x0[7] = al
    x0[8:8 + ac.ne] = tr["eta"]
    # lag states at rest: x_k = b / lambda_k with b of the trimmed state
    from .aircraft import FlexState

    st = FlexState(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), tr["eta"], np.zeros(ac.ne),
                   np.zeros(ac.ne), np.zeros((2, n)))
    ac.clamped, ac.v_clamped = True, x0[:3].copy()
    _, out, _, _, Vr = ac.loads(st, ctrl, np.zeros((n, 3)))
    ac.clamped = False
    x0[8 + 2 * ac.ne:] = (out.b[None, :] / (ac.aero.lam_coef * Vr)).ravel()
    nx = len(x0)
    J = np.zeros((nx, nx))
    for i in range(nx):
        e = np.zeros(nx)
        h = eps * max(1.0, abs(x0[i]))
        e[i] = h
        J[:, i] = (ac.derivative(x0 + e, ctrl) - ac.derivative(x0 - e, ctrl)) / (2 * h)
    return J, tr


def free_flight_modes(config, V: float, f_min_hz: float = 2.0, **kw) -> dict:
    """Eigenvalues of the free aircraft at ``V``: the least damped elastic-range oscillation (frequency above
    ``f_min_hz``) and the rigid-body ones (short period, Dutch roll, phugoid, spiral, roll) below it."""
    J, tr = free_flight_jacobian(config, V, **kw)
    lam = np.linalg.eigvals(J)
    osc = lam[lam.imag > 1e-3]
    el = osc[osc.imag / (2 * math.pi) >= f_min_hz]
    rb = lam[np.abs(lam.imag) / (2 * math.pi) < f_min_hz]
    i = int(np.argmax(el.real / np.abs(el))) if len(el) else None
    return {"V": V, "elastic_min_damping": float(-el[i].real / abs(el[i])) if i is not None else None,
            "elastic_min_damping_freq_hz": float(el[i].imag / (2 * math.pi)) if i is not None else None,
            "rigid_max_real": float(rb.real.max()) if len(rb) else None, "rigid": rb, "all": lam}
