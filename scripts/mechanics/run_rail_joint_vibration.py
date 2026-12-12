#!/usr/bin/env python
"""Passenger rail vehicle over dipped rail joints every 25 m: frequency response from constant-speed runs of the
package's rigid-body engine against linear vibration theory of the same vehicle.

Vehicle (masses, inertias, stiffnesses, geometry: E. Demir, "3D suspension characterization of a rapid transit vehicle
using a multi-body dynamic model", Urban Rail Transit 2 (2016), doi 10.1007/s40864-016-0045-x, Table 4):
car body on a free 6-DOF base; per bogie a vertical slide (secondary suspension, two air springs) and a pitch hinge
at the bogie centre of mass; per wheelset a vertical slide in the bogie (primary suspension, two axle boxes).
The wheelsets do not pitch with the bogie in reality (axle bearings), so their pitch inertia is set to zero.
Dampers: the published vertical dampers give a critically damped body (damping ratio about 1), so the secondary and
primary dampers are sized here for a body bounce damping ratio of 0.15 and a bogie damping ratio of 0.30
(typical passenger-coach design values; an assumption, chosen by the user on 2026-11-18). The 0.30 is set on the bogie
pitch mode, which only the primary dampers damp; the bogie bounce modes, damped by both stages, then come out above
0.30 (with the secondary dampers alone they already reach 0.31).

Wheel-rail contact: Hertz, F = C_H delta^1.5 with C_H from Hertz theory (sphere on plane, equivalent radius
sqrt(r_wheel r_railhead), steel), unilateral, at the lowest point of each wheel (left and right).
Track: under every wheel a moving track mass on a spring and damper (rail on pads, sleepers, ballast): stiffness of a
rail on an elastic foundation (k = 8 EI beta^3), mass and damping by a Ritz reduction on the static deflection shape,
rail and sleeper data of N. Mandal, M. Dhanasekar, Y. Q. Sun, "Impact forces at dipped rail joints", Proc. IMechE F
(2016), Table 2. Dipped joint: their eq. (7), depth 0.8 mm, quarter wavelength 0.5 m (Table 1, set 2), on both rails.

Theory (the reference, written independently of the engine): planar kinematics of the same tree (body x, z, pitch;
bogie slide and pitch; wheelset slides; track masses), mass matrix from the point Jacobians, stiffness as the Hessian
of the potential energy at static equilibrium (gravity, preloaded joint springs, Hertz energy, track springs; this
includes the gravity and contact geometric terms), damping from the joint and track dampers. The periodic input is
solved exactly in the frequency domain (every harmonic n v / L, each wheelset delayed by its position). Steady-state
amplitude = (max - min) / 2 over one period.

Flexible car body (2026-11-19, default when ``results/studies/rail_joint/carbody/rom.npz`` exists): the car body is the
reduced model of a shell FEM (``rail_carbody_fem.py``: three free-free vertical bending modes, 10.0, 21.0 and 28.7 Hz,
plus two static correction vectors, mean axes, 2 % modal damping). The floating base of the engine is the mean-axis frame
(rigid mass and pitch inertia of the FEM = Demir's); the modal coordinates are appended to the joint coordinates. The
secondary slides are measured from the mean-axis frame, so the air spring and damper of bogie i act on ``s_i -
phi_att_i xi`` (the elastic displacement of the floor patch over the spring) and their reaction enters the modal
equations through ``phi_att``; the modal coordinates start at zero = the static deflection under weight and preloads.
The theory gets the same coordinates (unit modal mass, the air springs and dampers on ``s_i - phi_att_i xi``, modal
stiffness and damping). The dampers keep the sizing on the rigid car body. ``RSIM_RAIL_RIGID=1``: the rigid car body.

Run:
    python scripts/mechanics/run_rail_joint_vibration.py                 # sweep, theory, figure, metrics.json
    python scripts/mechanics/run_rail_joint_vibration.py --dt-check      # time-step check at three speeds
    python scripts/mechanics/run_rail_joint_vibration.py --plot-only
    python scripts/mechanics/run_rail_joint_vibration.py --video-states  # step 1 of the video (rail_joint_video.py)
    python scripts/mechanics/run_rail_joint_vibration.py --backend-check # native loop against the Python reference
    ... --backend python                                                 # the Python reference loop (default: native)
Outputs: results/studies/rail_joint/

Native time loop (2026-11-19): ``simulate`` runs the whole loop (body poses, the 8 Hertz contacts on the rail profile,
the wheelset wrenches, the track masses, the semi-implicit step with the implicit joint springs) in C++ in one call,
``rail_run`` in ``cpp/floating_base/fbase.cpp`` (module ``src/robot/_fbase_native``, built by
``python scripts/build/build_fbase_native.py``). Same physics, parameters and dt; the Python loop stays the reference and
the fallback (``--backend python``, or ``RSIM_FBASE_NATIVE=0``, or the module not built). The two agree to round-off
(``backend_check.json``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import fsolve

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.robot.dynamics import G_STD, TreeModel  # noqa: E402
from src.robot.floating_base import FloatingBaseBody  # noqa: E402

OUT = ROOT / "results/studies/rail_joint"
g = G_STD

# ----------------------------------------------------------------------------- parameters
V = dict(  # Demir 2016, Table 4 (per element: Kpz per axle box, Ksz per air spring)
    mc=48_200.0, Icx=8.167e5, Icy=4.5e6, Icz=4.5e6,
    mb=3000.0, Ibx=2.312e3, Iby=3.0e3, Ibz=4.73e3,
    mw=981.0, Iwx=539.0, Iwz=539.0,
    lp=1.08, ls=14.57, a=1.435 / 2, r0=0.42,
    Kpz=0.78e6, Ksz=0.55e6,
    hbp=0.078, hbs=0.061, hcs=1.321,
)
m_int = 1.0                                      # [kg] massless slide body between car body and bogie (numerical)
H_b = V["r0"] + V["hbp"]                          # bogie COM (and pitch hinge) above the rail top
H_c = H_b + V["hbs"] + V["hcs"]                   # car body COM above the rail top
TR = dict(EI=2.07e11 * 2.94e-5, rhoA=68.0, k_pad=450e6, c_seat=65e3, m_sleeper=270.0, Ls=0.685,
          E_bal=130e6, A_bal=1.075 * 0.24, H_bal=0.30)   # Mandal et al. 2016, Table 2
JOINT = dict(L=25.0, h=0.8e-3, lam_q=0.5)                 # spacing; dip depth; quarter wavelength (Table 1, set 2)
ZETA_BODY, ZETA_BOGIE = 0.15, 0.30   # body bounce (secondary dampers), bogie pitch (primary dampers)
DT = 2.0e-5


def track_params():
    k_bal = TR["E_bal"] * TR["A_bal"] / TR["H_bal"]
    k_seat = 1 / (1 / TR["k_pad"] + 1 / k_bal)
    beta = (k_seat / TR["Ls"] / (4 * TR["EI"])) ** 0.25
    k_t = 8 * TR["EI"] * beta**3                              # point stiffness of a rail on an elastic foundation
    chi = TR["k_pad"] / (TR["k_pad"] + k_bal)                 # sleeper motion / rail motion (static)
    shape = 3 / (2 * beta)                                    # int phi^2 dx of the static shape (phi(0) = 1)
    m_t = shape * (TR["rhoA"] + chi**2 * TR["m_sleeper"] / 2 / TR["Ls"])
    c_t = shape * TR["c_seat"] / TR["Ls"]                     # pad damping per rail seat, smeared (assumption)
    return dict(k_t=k_t, m_t=m_t, c_t=c_t, beta=beta, k_seat=k_seat, chi=chi)


TRK = track_params()
E_star = 2.07e11 / (2 * (1 - 0.3**2))
C_H = 4 / 3 * E_star * np.sqrt(np.sqrt(V["r0"] * 0.30))       # rail head transverse radius 0.30 m (assumed)
W_c, W_b, W_w = V["mc"] * g, V["mb"] * g, V["mw"] * g
P0 = (W_c + 2 * (W_b + m_int * g) + 4 * W_w) / 8              # static load per wheel
DELTA0 = (P0 / C_H) ** (2 / 3)
F_S0 = W_c / 2                                                # secondary preload per bogie (two air springs)
F_P0 = (W_c / 2 + W_b + m_int * g) / 2                        # primary preload per wheelset (two axle boxes)
XB = [V["ls"], -V["ls"]]                                      # bogie positions (front first)
XW = [V["lp"], -V["lp"]]                                      # wheelsets in a bogie
SEC_IDS = (0, 4)                                              # joint index of the secondary slide of bogie 0 (front), 1
CARBODY_ROM = OUT / "carbody/rom.npz"                         # scripts/mechanics/rail_carbody_fem.py


def load_flex(path=CARBODY_ROM):
    """The flexible car body's reduced model (``rail_carbody_fem.py``): modal coordinates xi of the car body in mean axes
    (unit modal masses), measured from the static deflection under weight and air spring preloads. ``phi_att`` (2, nm):
    mean vertical displacement of the air spring patches of bogie 0 (front, x = +ls) and 1 per unit xi; ``phi_mid`` (nm,):
    floor centre at mid car; ``lam`` = omega^2, ``cm`` = 2 zeta omega. None if the file is missing."""
    path = Path(path)
    if not path.exists():
        return None
    d = np.load(path)
    spec = json.loads(bytes(d["spec_json"]))
    if abs(spec["ls"] - V["ls"]) > 1e-12 or abs(float(d["mass"]) / V["mc"] - 1) > 1e-9:
        raise ValueError("car body ROM built for another geometry or mass: rerun rail_carbody_fem.py")
    w = 2 * np.pi * d["f_hz"]
    fl = dict(nm=len(w), f_hz=d["f_hz"].copy(), lam=w**2, cm=2 * d["zeta"] * w, zeta=d["zeta"].copy(),
              phi_att=d["phi_att"].copy(), phi_mid=d["phi_mid"].copy(), eta0=d["eta0"].copy(),
              labels=[str(x) for x in d["labels"]], inertia=d["inertia"].copy(), H_c_fem=float(d["com_rail"][2]))
    # the static modal deflection balances the air spring preloads: lam eta0 = phi_att^T (F_S0, F_S0); the potential and
    # the time loop use this (xi measured from eta0)
    res = fl["lam"] * fl["eta0"] - fl["phi_att"].T @ np.array([F_S0, F_S0])
    fl["static_residual_rel"] = float(np.abs(res).max() / np.abs(fl["lam"] * fl["eta0"]).max())
    assert fl["static_residual_rel"] < 1e-9 and abs(fl["H_c_fem"] - H_c) < 1e-9, fl["static_residual_rel"]
    return fl


FLEX = None if os.environ.get("RSIM_RAIL_RIGID", "0") == "1" else load_flex()   # --rigid: the rigid car body


def rail(s):
    """Rail-head height (negative: dip) and slope; Mandal et al. eq. (7) centred on every joint s = k L:
    depth h (1 - sin(2 pi u / lam_d)) for |u| <= lam_d / 4 (lam_d = 4 lam_q), V-shaped at the joint."""
    L, h, lq = JOINT["L"], JOINT["h"], JOINT["lam_q"]
    u = np.abs(np.mod(np.asarray(s, float) + L / 2, L) - L / 2)
    lam = 4 * lq
    inside = u <= lq
    return np.where(inside, -h * (1 - np.sin(2 * np.pi * u / lam)), 0.0)


def rail_fourier(nmax, nsamp=2**16):
    """Fourier coefficients of the periodic rail profile (FFT of a fine sampling; the cusp makes c_n ~ n^-2)."""
    s = np.arange(nsamp) * JOINT["L"] / nsamp
    c = np.fft.rfft(rail(s)) / nsamp
    return c[:nmax + 1]


# ----------------------------------------------------------------------------- theory: planar linear model
NQ = 15   # X, Zc, thc, s1, b1, s2, b2, w11, w12, w21, w22, u1..u4 (track masses, one per wheelset, both rails)
#           then, for the flexible car body, the modal coordinates xi_1..xi_nm (q[15:])


def nq(flex):
    return NQ + (flex["nm"] if flex else 0)


def Ry(t):
    return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])   # (x, z) rotation of pitch t about y


def kinematics(q):
    """World (x, z) of every COM and the absolute pitch of every rigid body, plus the wheel contact points (x, z)."""
    X, Zc, tc = q[0], q[1], q[2]
    pc = np.array([X, H_c + Zc])
    Rc = Ry(tc)
    bodies, contacts = [("c", pc, tc, V["mc"], V["Icy"])], []
    for i in range(2):
        s, b = q[3 + 2 * i], q[4 + 2 * i]
        piv = pc + Rc @ np.array([XB[i], -(H_c - H_b)]) + Rc @ np.array([0.0, s])
        bodies.append(("i", piv, tc, m_int, 0.0))
        Rb = Rc @ Ry(b)
        bodies.append(("b", piv, tc + b, V["mb"], V["Iby"]))
        for j in range(2):
            w = q[7 + 2 * i + j]
            pw = piv + Rb @ np.array([XW[j], -(H_b - V["r0"])]) + Rb @ np.array([0.0, w])
            bodies.append(("w", pw, None, V["mw"], 0.0))             # wheelset pitch decoupled (bearings)
            contacts.append(pw - np.array([0.0, V["r0"]]))           # lowest point of the wheel
    return bodies, contacts


_B0 = None


def potential(q, flex=None):
    """Potential energy relative to the static state (gravity measured from the rest heights, so that the finite
    differences of the Hessian keep their precision with steps of 1e-8).

    Flexible car body (``flex``, q[15:] = xi): the air springs of bogie i act on ``s_i - phi_att_i xi`` (the slide is
    measured from the mean-axis frame, the spring from the deformed floor) and the body stores ``xi^T lam xi / 2``. With xi
    measured from the static deflection eta0 the full expression ``(xi + eta0)^T lam (xi + eta0) / 2 + sum_i [k d_i^2 / 2 +
    F_S0 d_i]`` reduces to the one below up to a constant, because ``lam eta0 = phi_att^T (F_S0, F_S0)`` (checked in
    :func:`load_flex`)."""
    global _B0
    if _B0 is None:
        _B0 = [p[1] for _, p, _, _, _ in kinematics(np.zeros(NQ))[0]]
    bodies, contacts = kinematics(q)
    Vg = sum(m * g * (p[1] - z0) for (_, p, _, m, _), z0 in zip(bodies, _B0))
    Vs = 0.0
    for i in range(2):
        s = q[3 + 2 * i]
        d = s - flex["phi_att"][i] @ q[NQ:] if flex else s
        Vs += 0.5 * 2 * V["Ksz"] * d**2 + F_S0 * s
        for j in range(2):
            w = q[7 + 2 * i + j]
            Vs += 0.5 * 2 * V["Kpz"] * w**2 + F_P0 * w
    Vh = 0.0
    for k, cp in enumerate(contacts):
        u = q[11 + k]
        delta = DELTA0 + u - cp[1]                # overlap: rail top (u) minus wheel bottom (0 at rest) + static

        Vh += 2 * 0.4 * C_H * (max(delta, 0.0) ** 2.5 - DELTA0 ** 2.5) + 0.5 * 2 * TRK["k_t"] * u**2 - 2 * P0 * u
    if flex:
        xi = q[NQ:]
        Vs += 0.5 * xi @ (flex["lam"] * xi)
    return Vg + Vs + Vh


def gap_gradient(n=NQ):
    """d delta_k / d q of each wheelset's contact (planar, both rails), for the input force k_H r d delta/dq."""
    NQ = n
    out = []
    for k in range(4):
        def dk(q, k=k):
            _, contacts = kinematics(q)
            return q[11 + k] - (contacts[k][1] + DELTA0)
        e = 1e-7
        out.append(np.array([(dk(np.eye(NQ)[i] * e) - dk(-np.eye(NQ)[i] * e)) / (2 * e) for i in range(NQ)]))
    return np.array(out)


def linear_model(Csz, Cpz, flex=None):
    """M, C, K, input matrix B (forces = B r, r = rail dips under the 4 wheelsets) of the planar model; with ``flex``
    the car body's modal coordinates are appended (unit modal mass, no inertia coupling with the rigid coordinates in
    mean axes; stiffness from the potential; air spring dampers on ``s_i - phi_att_i xi`` and modal damping)."""
    NQ = nq(flex)
    q0 = np.zeros(NQ)
    e = 1e-6
    # mass matrix from point Jacobians (finite differences of the kinematics)
    M = np.zeros((NQ, NQ))
    b0, _ = kinematics(q0)
    for nb in range(len(b0)):
        Jp = np.zeros((2, NQ)); Jt = np.zeros(NQ)
        for i in range(NQ):
            bp, _ = kinematics(np.eye(NQ)[i] * e)
            bm, _ = kinematics(-np.eye(NQ)[i] * e)
            Jp[:, i] = (bp[nb][1] - bm[nb][1]) / (2 * e)
            if b0[nb][2] is not None:
                Jt[i] = (bp[nb][2] - bm[nb][2]) / (2 * e)
        m, I = b0[nb][3], b0[nb][4]
        M += m * Jp.T @ Jp + I * np.outer(Jt, Jt)
    for k in range(4):
        M[11 + k, 11 + k] += 2 * TRK["m_t"]
    M[15:, 15:] += np.eye(NQ - 15)
    # stiffness: Hessian of the potential at equilibrium; check the gradient vanishes there
    h = 1e-8    # contact overlap at rest is 85 um: larger steps see the Hertz nonlinearity (1e-6 rad of pitch moves
                # a wheel by 15 um and lowered the pitch frequency by 9 %)
    hg = 1e-8   # the Hertz energy has a large third derivative: central differences need a small step for the gradient
    P = lambda q: potential(q, flex)  # noqa: E731
    grad = np.array([(P(np.eye(NQ)[i] * hg) - P(-np.eye(NQ)[i] * hg)) / (2 * hg) for i in range(NQ)])
    K = np.zeros((NQ, NQ))
    for i in range(NQ):
        for j in range(i, NQ):
            ei, ej = np.eye(NQ)[i] * h, np.eye(NQ)[j] * h
            K[i, j] = K[j, i] = (P(ei + ej) - P(ei - ej) - P(-ei + ej) + P(-ei - ej)) / (4 * h * h)
    C = np.zeros((NQ, NQ))
    for i in range(2):
        C[3 + 2 * i, 3 + 2 * i] += 2 * Csz
        for j in range(2):
            C[7 + 2 * i + j, 7 + 2 * i + j] += 2 * Cpz
    for k in range(4):
        C[11 + k, 11 + k] += 2 * TRK["c_t"]
    if flex:
        for i in range(2):
            ph = flex["phi_att"][i]
            C[3 + 2 * i, 15:] -= 2 * Csz * ph
            C[15:, 3 + 2 * i] -= 2 * Csz * ph
            C[15:, 15:] += 2 * Csz * np.outer(ph, ph)
        C[15:, 15:] += np.diag(flex["cm"])
    kH = 1.5 * C_H * DELTA0**0.5
    B = 2 * kH * gap_gradient(NQ).T               # (NQ, 4)
    return M, C, K, B, grad


def modes(M, C, K):
    NQ = len(M)
    keep = np.arange(1, NQ)                       # drop X (free horizontal motion, zero frequency)
    M, C, K = M[np.ix_(keep, keep)], C[np.ix_(keep, keep)], K[np.ix_(keep, keep)]
    n = len(keep)
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]])
    lam, vec = np.linalg.eig(A)
    out = []
    for l, x in zip(lam, vec.T):
        if l.imag < 1e-9 and abs(l.imag) > 1e-9:
            continue
        if l.imag < 0:
            continue
        phi = x[:n]
        ke = np.abs(phi) ** 2 * np.diag(M)
        frac = ke / ke.sum()
        out.append(dict(f_n=abs(l) / 2 / np.pi, zeta=-l.real / abs(l), frac=frac, phi=phi))
    return sorted(out, key=lambda d: d["f_n"])


def mode_zeta(Csz, Cpz, flex=None):
    """Body bounce and bogie pitch modes (damping ratios); ``flex=None``: the rigid car body, as the dampers are sized."""
    M, C, K, _, _ = linear_model(Csz, Cpz, flex)
    ms = modes(M, C, K)
    # index in the reduced vector (X dropped): Zc 0, thc 1, s1 2, b1 3, s2 4, b2 5
    body = max(ms, key=lambda d: d["frac"][0])
    bogie = max([d for d in ms if 3 < d["f_n"] < 20], key=lambda d: d["frac"][3] + d["frac"][5])   # bogie pitch
    return body, bogie, ms


def size_dampers():
    def res(x):
        b, bo, _ = mode_zeta(*np.exp(x))
        return [b["zeta"] - ZETA_BODY, bo["zeta"] - ZETA_BOGIE]
    x = fsolve(res, np.log([1.6e4, 8.5e3]), xtol=1e-10)
    return tuple(float(v) for v in np.exp(x))


def theory_amplitude(v, model, nmax=400, nt=4096, flex="auto"):
    """Steady amplitudes (max - min) / 2 over one period: body bounce ``z_c``, pitch, and with the flexible body ``bend``,
    the elastic vertical deflection of the floor centre at mid car (``phi_mid xi``, mean axes)."""
    flex = FLEX if isinstance(flex, str) else flex
    M, C, K, B = model
    NQ = len(M)
    cn = rail_fourier(nmax)
    T = JOINT["L"] / v
    t = np.arange(nt) * T / nt
    xw = np.array([XB[i] + XW[j] for i in range(2) for j in range(2)])
    resp = np.zeros((NQ, nt))
    for n in range(1, nmax + 1):
        w = 2 * np.pi * n / T
        Y = cn[n] * np.exp(1j * w * xw / v)       # a wheelset ahead of the body centre meets the profile earlier
        Z = -w * w * M + 1j * w * C + K
        Xn = np.linalg.solve(Z, B @ Y)
        resp += 2 * np.real(Xn[:, None] * np.exp(1j * w * t)[None, :])
    out = {"z_c": 0.5 * float(np.ptp(resp[1])), "pitch": 0.5 * float(np.ptp(resp[2]))}
    if NQ > 15:
        out["bend"] = 0.5 * float(np.ptp(flex["phi_mid"] @ resp[15:]))
    return out


# ----------------------------------------------------------------------------- simulation (3D engine)
def build_vehicle(Csz, Cpz):
    names, parent, jtype, axis, p_tree, mass, Icom, damp = [], [], [], [], [], [], [], []

    def add(n, par, jt, ax, p, m, I, c):
        names.append(n); parent.append(par); jtype.append(jt); axis.append(ax); p_tree.append(p)
        mass.append(m); Icom.append(I); damp.append(c)
    ez, ey = [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]
    for i, xb in enumerate(XB):
        base = len(names)
        add(f"sec{i}", -1, 1, ez, [xb, 0.0, -(H_c - H_b)], m_int, np.eye(3) * 1e-3, 2 * Csz)
        add(f"bogie{i}", base, 0, ey, [0.0, 0.0, 0.0], V["mb"], np.diag([V["Ibx"], V["Iby"], V["Ibz"]]), 0.0)
        for j, xw in enumerate(XW):
            add(f"ws{i}{j}", base + 1, 1, ez, [xw, 0.0, -(H_b - V["r0"])], V["mw"],
                np.diag([V["Iwx"], 0.0, V["Iwz"]]), 2 * Cpz)
    n = len(names)
    tree = TreeModel(names=names, joint_names=[x + "_j" for x in names], parent=np.array(parent),
                     jtype=np.array(jtype), axis=np.array(axis), R_tree=np.tile(np.eye(3), (n, 1, 1)),
                     p_tree=np.array(p_tree), mass=np.array(mass), com=np.zeros((n, 3)), I_com=np.array(Icom),
                     armature=np.zeros(n), damping=np.array(damp), q_min=np.full(n, -np.inf),
                     q_max=np.full(n, np.inf), attach={x: (i, np.eye(3), np.zeros(3)) for i, x in enumerate(names)})
    body = FloatingBaseBody(tree, (V["mc"], np.zeros(3), np.diag([V["Icx"], V["Icy"], V["Icz"]])))
    kj = np.array([2 * V["Ksz"], 0, 2 * V["Kpz"], 2 * V["Kpz"]] * 2)
    f0 = np.array([F_S0, 0, F_P0, F_P0] * 2)
    ws = [k for k, x in enumerate(names) if x.startswith("ws")]
    return body, kj, f0, ws


def _native_ok():
    from src.robot import floating_base_native as fbn
    return fbn.enabled() and hasattr(fbn._ext, "rail_run") and hasattr(fbn._ext, "rail_run_flex")


def flex_matrices(kj, Csz, flex):
    """Stiffness ``Kx`` and extra damping ``Bx`` on x = [z; xi] (joint coordinates, then the car body's modal coordinates):
    the joint springs, the air springs of bogie i on ``z_sec_i - phi_att_i xi`` (their dampers' ``2 Csz z_sec`` part stays
    in the tree's joint damping D), the modal stiffness ``lam`` and damping ``2 zeta omega``."""
    n, nm = len(kj), flex["nm"]
    Kx = np.zeros((n + nm, n + nm))
    Bx = np.zeros((n + nm, n + nm))
    Kx[:n, :n] = np.diag(kj)
    for i, j in enumerate(SEC_IDS):
        ph = flex["phi_att"][i]
        for A, c in ((Kx, kj[j]), (Bx, 2 * Csz)):
            A[j, n:] -= c * ph
            A[n:, j] -= c * ph
            A[n:, n:] += c * np.outer(ph, ph)
    Kx[n:, n:] += np.diag(flex["lam"])
    Bx[n:, n:] += np.diag(flex["cm"])
    return Kx, Bx


def step_flex(body, s, xi, xid, f0, dt, fe, Kx, Bx):
    """:meth:`FloatingBaseBody.step` on the system augmented by the car body's modal coordinates (unit modal masses, no
    inertia coupling in mean axes): semi-implicit Euler, implicit in the joint damping D, ``Kx`` and ``Bx``:

        (blkdiag(M + dt D, I) + dt Bf + dt^2 Kf) dv = dt (-h - D nu + [0; -f0 - Kx x] - Bf v - dt Kf v),

    v = [nu; xid], x = [z; xi]. Returns the new state, xi, xid."""
    from src.robot.floating_base import FloatingState, se3_exp_update

    n, nv, nm = body.n, body.nv, len(xi)
    M, h = body.terms(s, fe)
    A = np.zeros((nv + nm, nv + nm))
    A[:nv, :nv] = M + dt * body.D
    A[nv:, nv:] = np.eye(nm)
    v = np.concatenate([s.nu, xid])
    x = np.concatenate([s.z, xi])
    r = np.zeros(nv + nm)
    r[:nv] = -h - body.D @ s.nu
    Q = -(Kx @ x)
    Q[:n] -= f0
    r[6:] += Q
    A[6:, 6:] += dt * Bx + dt * dt * Kx
    r[6:] -= Bx @ v[6:] + dt * (Kx @ v[6:])
    L = np.linalg.cholesky(A)
    dv = np.linalg.solve(L.T, np.linalg.solve(L, dt * r))
    nu1 = s.nu + dv[:nv]
    R1, p1 = se3_exp_update(s.R, s.p, nu1[:6], dt)
    xid1 = xid + dv[nv:]
    return FloatingState(R1, p1, s.z + dt * nu1[6:], nu1), xi + dt * xid1, xid1


def simulate(v, Csz, Cpz, dt=DT, settle=None, periods=3, capture_every=None, backend=None, flex="auto"):
    """``capture_every``: also record the state of every ``capture_every``-th step for the video (base pose, poses of
    the tree bodies, track masses, wheel forces) in ``out["frames"]``; it only reads the state, the physics and the
    returned numbers stay the same (``rtf_physics`` leaves out the time spent recording).

    ``backend``: ``"python"`` (the loop below, the reference) or ``"native"`` (the same loop in C++, one call for the whole
    run: ``rail_run`` of ``cpp/floating_base/fbase.cpp`` through :func:`src.robot.floating_base_native.rail_run`, built by
    ``scripts/build/build_fbase_native.py``); default ``BACKEND`` (native when the module is built and not switched off
    by ``RSIM_FBASE_NATIVE=0``). The two agree to round-off (``--backend-check``). Native ``rtf_physics`` includes the
    copying of the recorded states inside the C++ loop (one in ``capture_every`` steps).

    ``flex``: the car body's reduced model (default ``FLEX``, from ``carbody/rom.npz``; None: the rigid car body). Its
    modal coordinates start at zero (the static deflection), so the run starts at rest; ``amp["bend"]`` is the steady
    amplitude of the elastic deflection of the floor centre at mid car and the frames hold ``xi``."""
    flex = FLEX if isinstance(flex, str) else flex
    backend = BACKEND if backend is None else backend
    if backend == "auto":
        backend = "native" if _native_ok() else "python"
    body, kj, f0, ws = build_vehicle(Csz, Cpz)
    frames, t_cap = [], 0.0
    T_exc = JOINT["L"] / v
    settle = SETTLE if settle is None else settle
    nsteps = int(np.ceil((settle + periods * T_exc) / dt))
    x0 = -JOINT["L"] / 2 + 3.0 - XB[0] - XW[0]   # the leading wheelset starts on flat rail
    s = body.state(np.zeros(len(kj)), R=np.eye(3), p=np.array([x0, 0.0, H_c - DELTA0]),
                   V=np.array([0, 0, 0, v, 0, 0.0]))
    Kj = np.diag(kj)
    u = np.zeros((4, 2)); ud = np.zeros((4, 2))          # track masses (wheelset, side)
    side = np.array([V["a"], -V["a"]])
    log_every = max(1, int(round(1e-3 / dt)))
    rec, Fmin, Fmax = [], np.inf, 0.0
    nm = flex["nm"] if flex else 0
    xi, xid = np.zeros(nm), np.zeros(nm)
    if flex:
        Kx, Bx = flex_matrices(kj, Csz, flex)
    keys = ("R", "p", "Rw", "pw", "u", "F") + (("xi",) if flex else ())
    t0 = time.perf_counter()
    if backend == "native":
        from src.robot import floating_base_native as fbn
        params = [V["a"], V["r0"], C_H, JOINT["L"], JOINT["h"], JOINT["lam_q"], TRK["k_t"], TRK["c_t"], TRK["m_t"], P0,
                  H_c - DELTA0]
        if flex:
            s, xi, xid, u, ud, rec, Fmin, Fmax, fr = fbn.rail_run_flex(body, s, xi, xid, u, ud, ws, params, Kx, Bx, f0,
                                                                       flex["phi_mid"], dt, 0, nsteps, log_every,
                                                                       capture_every or 0)
        else:
            s, u, ud, rec, Fmin, Fmax, fr = fbn.rail_run(body, s, u, ud, ws, params, kj, f0, dt, 0, nsteps, log_every,
                                                         capture_every or 0)
        if capture_every is not None:
            tc = time.perf_counter()
            frames = [dict(t=float(fr["t"][i]), **{k: fr[k][i] for k in keys}) for i in range(len(fr["t"]))]
            t_cap += time.perf_counter() - tc
        nsteps_py = 0
    elif backend == "python":
        nsteps_py = nsteps
    else:
        raise ValueError(backend)
    for it in range(nsteps_py):
        Rw, pw = body.poses(s)
        fe = np.zeros((len(kj), 6))
        F = np.zeros((4, 2))
        for k, b in enumerate(ws):
            R, c = Rw[b], pw[b]
            for sd in range(2):
                pc = c + R @ np.array([0.0, side[sd], 0.0]) - np.array([0.0, 0.0, V["r0"]])
                delta = u[k, sd] + rail(pc[0]) - pc[2]
                F[k, sd] = C_H * delta**1.5 if delta > 0 else 0.0
                n_world = np.cross(pc - c, [0.0, 0.0, F[k, sd]])
                fe[b, :3] += R.T @ n_world
                fe[b, 3:] += R.T @ np.array([0.0, 0.0, F[k, sd]])
        Fmin, Fmax = min(Fmin, F.min()), max(Fmax, F.max())
        if capture_every is not None and it % capture_every == 0:
            tc = time.perf_counter()
            frames.append(dict(t=it * dt, R=s.R.copy(), p=s.p.copy(), Rw=np.array(Rw, float), pw=np.array(pw, float),
                               u=u.copy(), F=F.copy(), **({"xi": xi.copy()} if flex else {})))
            t_cap += time.perf_counter() - tc
        udd = (-TRK["k_t"] * u - TRK["c_t"] * ud - (F - P0)) / TRK["m_t"]
        ud += dt * udd
        u += dt * ud
        if flex:
            s, xi, xid = step_flex(body, s, xi, xid, f0, dt, fe, Kx, Bx)
        else:
            s = body.step(s, -f0 - kj * s.z, dt, fe, K=Kj)
        if it % log_every == 0:
            pitch = np.arctan2(s.R[0, 2], s.R[0, 0])
            rec.append((it * dt, s.p[2] - (H_c - DELTA0), pitch, (s.R @ s.nu[3:6])[0])
                       + ((float(flex["phi_mid"] @ xi),) if flex else ()))
    wall = time.perf_counter() - t0
    rec = np.array(rec)
    t = rec[:, 0]
    sel = t >= t[-1] - periods * T_exc
    last = t >= t[-1] - T_exc
    prev = (t >= t[-1] - 2 * T_exc) & ~last
    extra = {}
    if capture_every is not None:
        extra = dict(frames=frames, rtf_physics=float(nsteps * dt / (wall - t_cap)), wall_s=float(wall),
                     wall_capture_s=float(t_cap), nsteps=int(nsteps), body_names=list(body.tree.names), wheelset_ids=list(ws))
    amp = {"z_c": 0.5 * float(np.ptp(rec[sel, 1])), "pitch": 0.5 * float(np.ptp(rec[sel, 2]))}
    if flex:
        amp["bend"] = 0.5 * float(np.ptp(rec[sel, 4]))
    return dict(**extra, v=float(v), f_exc=float(v / JOINT["L"]), amp=amp, flexible=bool(flex),
                periodicity_rel=float(abs(np.ptp(rec[last, 1]) - np.ptp(rec[prev, 1])) / np.ptp(rec[last, 1])),
                F_min_N=float(Fmin), F_max_N=float(Fmax), lift_off=bool(Fmin <= 0.0),
                speed_drift_rel=float(np.ptp(rec[:, 3]) / v), rtf=float(nsteps * dt / wall), dt=dt,
                static_drift_m=float(rec[0, 1]), backend=backend)


SETTLE = None
BACKEND = "auto"          # simulate(): "native" if the compiled module is there, else "python" (--backend)
V_VIDEO = 22.697          # [m/s] the sweep's speed at the body bounce resonance (81.7 km/h)
V_MAX = 70.0              # [m/s] highest speed of the sweep (252 km/h; was 60 with the rigid car body)
VIDEO_CAPTURE = 200       # steps between recorded states (dt 2e-5 s: 250 states per second, 5 per 50 fps video frame)


def _job(args):
    return simulate(*args)


def _kw_job(kw):
    return simulate(**kw)


def video_states(Csz, Cpz, model, args):
    """Step 1 of the video pipeline (``rail_joint_video.py`` draws steps 2 and 3): one run at ``args.video_speed`` for the
    settling time plus ``args.video_steady_s``, every ``VIDEO_CAPTURE``-th step saved to ``video/states``. A second run
    with the sweep's own arguments (also recording) checks that recording leaves the numbers of ``sweep.json`` unchanged."""
    import os

    from src.utils import video_pipeline as vp

    v = float(args.video_speed)
    T = JOINT["L"] / v
    periods = int(np.ceil(args.video_steady_s / T))
    sweep = {round(r["v"], 3): r for r in json.loads((OUT / "sweep.json").read_text())}
    v_chk = min(sweep, key=lambda x: abs(x - v))
    jobs = [dict(v=v, Csz=Csz, Cpz=Cpz, settle=SETTLE, periods=periods, capture_every=VIDEO_CAPTURE),
            dict(v=sweep[v_chk]["v"], Csz=Csz, Cpz=Cpz, capture_every=VIDEO_CAPTURE)]
    load0 = os.getloadavg()
    t0 = time.time()
    with Pool(2) as pool:
        run, chk = pool.map(_kw_job, jobs)
    load1 = os.getloadavg()
    ref = sweep[v_chk]
    check = dict(v=ref["v"], amp_sweep=ref["amp"], amp_with_recording=chk["amp"],
                 identical=bool(chk["amp"] == ref["amp"] and chk["F_min_N"] == ref["F_min_N"] and chk["F_max_N"] == ref["F_max_N"]),
                 rel_diff={k: chk["amp"][k] / ref["amp"][k] - 1 for k in ref["amp"]})
    print("recording check:", json.dumps(check))
    fr = run.pop("frames")
    chk.pop("frames")
    vdir = OUT / "video"
    vdir.mkdir(parents=True, exist_ok=True)
    keys = ("R", "p", "Rw", "pw", "u", "F") + (("xi",) if FLEX else ())
    arrays = {k: np.stack([f[k] for f in fr]) for k in keys}
    th = theory_amplitude(v, model)
    meta = dict(v=v, dt=DT, capture_every=VIDEO_CAPTURE, settle_s=SETTLE, periods=periods, T_exc=T, Csz=Csz, Cpz=Cpz,
                vehicle={k: float(x) for k, x in V.items()}, H_b=H_b, H_c=H_c, delta0=DELTA0, P0=P0, XB=XB, XW=XW,
                joint=JOINT, track={k: float(x) for k, x in TRK.items()}, body_names=run["body_names"],
                wheelset_ids=run["wheelset_ids"], amp_sim=run["amp"], amp_theory=th, F_min_N=run["F_min_N"],
                F_max_N=run["F_max_N"], lift_off=run["lift_off"], periodicity_rel=run["periodicity_rel"],
                rtf_physics=run["rtf_physics"], rtf_with_recording=run["rtf"], wall_s=run["wall_s"],
                wall_capture_s=run["wall_capture_s"], loadavg_start=list(load0), loadavg_end=list(load1),
                cpus=os.cpu_count(), parallel_note="ran next to the recording check (2 processes) and other users' jobs",
                recording_check=check, wall_total_s=time.time() - t0,
                flex=None if not FLEX else dict(f_hz=FLEX["f_hz"].tolist(), zeta=FLEX["zeta"].tolist(), labels=FLEX["labels"],
                                                phi_mid=FLEX["phi_mid"].tolist(), phi_att=FLEX["phi_att"].tolist(),
                                                eta0=FLEX["eta0"].tolist(),
                                                rom=str(CARBODY_ROM.relative_to(ROOT))))
    idx = vp.save_states(vdir / "states", arrays, times=[f["t"] for f in fr], meta=meta,
                         units={"R": "car body rotation (body -> world)", "p": "car body centre of mass [m]",
                                "Rw": "rotation of every tree body", "pw": "origin of every tree body [m]",
                                "u": "track mass displacement per wheelset and side [m], up, 0 at static load",
                                "F": "wheel-rail force per wheelset and side [N]",
                                "xi": "car body modal coordinates (mean axes, unit modal mass), 0 at the static deflection"})
    (vdir / "states" / "run.json").write_text(json.dumps(dict(meta, n_frames=idx["n_frames"], mb=idx["mb"]), indent=1,
                                                         default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    print(json.dumps({k: meta[k] for k in ("amp_sim", "amp_theory", "rtf_physics", "loadavg_start", "periodicity_rel")}, default=float))


def _check_job(a):
    v, Csz, Cpz, backend = a
    return simulate(v, Csz, Cpz, capture_every=VIDEO_CAPTURE, backend=backend)


def backend_check(Csz, Cpz, model, speeds=(20.5, 11.4, 39.6)):
    """Native time loop against the Python reference: the same runs as the sweep (settling time + 3 periods) at three of
    its speeds, every ``VIDEO_CAPTURE``-th state compared (body and tree poses, track masses, wheel forces), the steady
    amplitudes against each other, ``sweep.json`` and the linear theory. The three Python runs go in parallel while the
    native ones run one after the other (their real-time factor is measured on a machine loaded by at least these three)."""
    import os

    sweep = {round(r["v"], 3): r for r in json.loads((OUT / "sweep.json").read_text())}
    vs = [sweep[min(sweep, key=lambda x: abs(x - v))]["v"] for v in speeds]      # the nearest speeds of the sweep
    load0 = os.getloadavg()
    with Pool(len(vs)) as pool:
        apy = pool.map_async(_check_job, [(v, Csz, Cpz, "python") for v in vs])
        nat = [_check_job((v, Csz, Cpz, "native")) for v in vs]
        py = apy.get()
    load1 = os.getloadavg()
    rows = []
    for v, a, b in zip(vs, py, nat):
        fa, fb = a.pop("frames"), b.pop("frames")
        diff = {k: float(max(np.max(np.abs(np.asarray(x[k]) - np.asarray(y[k]))) for x, y in zip(fa, fb)))
                for k in ("R", "p", "Rw", "pw", "u", "F") + (("xi",) if FLEX else ())}
        ref, th = sweep[round(v, 3)], theory_amplitude(v, model)
        rows.append(dict(v=v, n_states_compared=len(fa), max_abs_diff=diff,
                         F_max_abs_N=float(max(np.max(np.abs(x["F"])) for x in fa)),
                         amp_python=a["amp"], amp_native=b["amp"], amp_sweep=ref["amp"], amp_theory=th,
                         rel_native_vs_python={k: b["amp"][k] / a["amp"][k] - 1 for k in th},
                         rel_native_vs_theory={k: b["amp"][k] / th[k] - 1 for k in th},
                         sweep_backend=ref.get("backend", "python"),
                         same_backend_identical_to_sweep=bool((b if ref.get("backend") == "native" else a)["amp"] == ref["amp"]),
                         F_min_N=[a["F_min_N"], b["F_min_N"]], F_max_N=[a["F_max_N"], b["F_max_N"]],
                         rtf_physics_python=a["rtf_physics"], rtf_physics_native=b["rtf_physics"]))
        print(json.dumps(rows[-1], default=float), flush=True)
    out = dict(runs=rows, loadavg_start=list(load0), loadavg_end=list(load1), cpus=os.cpu_count(),
               note="native runs measured while the three Python runs (and possibly other users' jobs) ran")
    (OUT / "backend_check.json").write_text(json.dumps(out, indent=1, default=float))


# ----------------------------------------------------------------------------- figure
def plot(res, theory, out_png, theory_rigid=None, vmax=None, f_bend=None):
    """Steady amplitudes against the joint-passing frequency: theory (line) and simulation (circles) for the body bounce,
    pitch and, with the flexible car body, the elastic deflection at mid car; ``theory_rigid``: the theory of the rigid
    car body (dashed) for comparison; ``f_bend``: the coupled first bending frequency, to label the bending peaks with the
    harmonic order n = f_bend / joint-passing frequency."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    L = JOINT["L"]
    panels = [("z_c", 1e3, "Bounce amplitude of the car body (mm)", "(a) Bounce: vertical motion of the body centre"),
              ("pitch", 1e3, "Pitch amplitude of the car body (mrad)", "(b) Pitch: rotation about the lateral axis")]
    if "bend" in theory:
        panels.append(("bend", 1e6, "Elastic deflection at mid car (\u00b5m)",
                       "(c) Bending: floor centre at mid car,\nelastic part (mean axes)"))
    fig, axs = plt.subplots(1, len(panels), figsize=(5.25 * len(panels), 4.3))
    fT = np.array(theory["v"]) / L
    vmax = vmax or max(r["v"] for r in res)
    for ax, (key, sc, ylab, title) in zip(axs, panels):
        if theory_rigid is not None and key in theory_rigid:
            ax.plot(np.array(theory_rigid["v"]) / L, sc * np.array(theory_rigid[key]), color="#777777", lw=1.0, ls="--",
                    label="Linear theory, rigid car body")
        ax.plot(fT, sc * np.array(theory[key]), color="#000000", lw=1.2,
                label="Linear vibration theory" + (", flexible car body" if "bend" in theory else ""))
        ax.plot([r["f_exc"] for r in res], [sc * r["amp"][key] for r in res], "o", color="#0000FF", ms=4.5,
                mfc="none", mew=1.1, label="Simulation, one run per speed")
        ax.set_xlabel("Joint-passing frequency, speed / 25 m (Hz)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=10, weight="bold", pad=30)
        ax.set_xlim(0, vmax / L)
        ax.set_ylim(0, 1.22 * sc * max(max(theory[key]), max(r["amp"][key] for r in res)))
        if key == "bend" and f_bend:
            a = np.array(theory[key])
            pk = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:])) + 1
            for i in pk[a[pk] > 0.6 * a.max()]:
                ax.annotate(f"n = {f_bend / fT[i]:.0f}", (fT[i], sc * a[i]), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=8, color="#444444")
        sec = ax.secondary_xaxis("top", functions=(lambda f: 3.6 * f * L, lambda kmh: kmh / 3.6 / L))
        sec.set_xlabel("Speed (km/h)")
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


def main():
    global SETTLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt-check", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--video-states", action="store_true",
                    help="step 1 of the video: one constant-speed run at the bounce resonance, states saved to video/states")
    ap.add_argument("--video-speed", type=float, default=V_VIDEO)
    ap.add_argument("--video-steady-s", type=float, default=15.0, help="simulated time kept after the settling time")
    ap.add_argument("--backend", choices=["auto", "native", "python"], default="auto",
                    help="time loop: native C++ (default when built) or the Python reference")
    ap.add_argument("--backend-check", action="store_true",
                    help="native against Python at three sweep speeds (trajectories, forces, amplitudes): backend_check.json")
    ap.add_argument("--v-max", type=float, default=V_MAX, help="highest speed of the sweep [m/s]")
    args = ap.parse_args()
    global BACKEND
    BACKEND = args.backend
    OUT.mkdir(parents=True, exist_ok=True)
    Csz, Cpz = size_dampers()                     # sized on the rigid car body (as before), kept for the flexible one
    M, C, K, B, grad = linear_model(Csz, Cpz, FLEX)
    body_mode, bogie_mode, ms = mode_zeta(Csz, Cpz, FLEX)
    rb_body, rb_bogie, _ = mode_zeta(Csz, Cpz, None)
    slow = min(d["zeta"] * 2 * np.pi * d["f_n"] for d in ms if d["f_n"] > 0.05)
    SETTLE = 10.0 / slow
    model = (M, C, K, B)
    model_rigid = linear_model(Csz, Cpz, None)[:4]
    info = dict(Csz_per_damper=Csz, Cpz_per_axlebox=Cpz, track=TRK, C_H=C_H, P0_wheel=P0, delta0=DELTA0,
                H_b=H_b, H_c=H_c, settle_s=SETTLE, equilibrium_gradient_max=float(np.abs(grad).max()),
                modes=[dict(f_n=d["f_n"], zeta=d["zeta"], elastic_share=float(d["frac"][14:].sum())) for d in ms[:16]],
                body_bounce=dict(f_n=body_mode["f_n"], zeta=body_mode["zeta"]),
                bogie_pitch=dict(f_n=bogie_mode["f_n"], zeta=bogie_mode["zeta"]),
                rigid_car_body=dict(body_bounce=dict(f_n=rb_body["f_n"], zeta=rb_body["zeta"]),
                                    bogie_pitch=dict(f_n=rb_bogie["f_n"], zeta=rb_bogie["zeta"])),
                flexible_car_body=None if not FLEX else dict(
                    rom=str(CARBODY_ROM.relative_to(ROOT)), labels=FLEX["labels"], f_hz_free=FLEX["f_hz"].tolist(),
                    zeta=FLEX["zeta"].tolist(), phi_att=FLEX["phi_att"].tolist(), phi_mid=FLEX["phi_mid"].tolist(),
                    coupled_elastic_modes=[dict(f_n=d["f_n"], zeta=d["zeta"]) for d in ms if d["frac"][14:].sum() > 0.5],
                    dampers="sized on the rigid car body (body bounce 0.15, bogie pitch 0.30), not resized"))
    print(json.dumps({k: v for k, v in info.items() if k != "modes"}, indent=1, default=float))
    for d in ms[:10]:
        print(f"  mode {d['f_n']:8.3f} Hz  zeta {d['zeta']:.3f}  share Zc {d['frac'][0]:.2f} pitch {d['frac'][1]:.2f}"
              f" elastic {d['frac'][14:].sum():.2f}")
    if args.video_states:
        video_states(Csz, Cpz, model, args)
        return
    if args.backend_check:
        backend_check(Csz, Cpz, model)
        return
    if args.dt_check:
        # speeds: the largest bending response (20.4 m/s), 40 m/s and 60.2 m/s (largest sim - theory gap of the bending)
        cases = [(v, Csz, Cpz, dt) for v in [20.409, 40.0, 60.159] for dt in [4e-5, 2e-5, 1e-5, 5e-6]]
        with Pool(min(args.procs, len(cases))) as pool:
            out = pool.map(_job, cases)
        rows = []
        for (v, _, _, dt), r in zip(cases, out):
            th = theory_amplitude(v, model)
            rows.append(dict(v=v, dt=dt, amp=r["amp"], theory=th, rel_err={k: r["amp"][k] / th[k] - 1 for k in th},
                             F_min=r["F_min_N"], F_max=r["F_max_N"], periodicity=r["periodicity_rel"], rtf=r["rtf"]))
            print(json.dumps(rows[-1]), flush=True)
        (OUT / "dt_check.json").write_text(json.dumps(rows, indent=1))
        return
    if not args.plot_only:
        dense = np.geomspace(4.0, args.v_max, 700)
        amps = [theory_amplitude(x, model, nmax=200, nt=1024) for x in dense]
        v = list(np.geomspace(4.0, args.v_max, 40))
        for key in amps[0]:
            a = np.array([x[key] for x in amps])
            pk = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:])) + 1
            v += list(dense[pk[a[pk] > 0.15 * a.max()]])
        v = np.unique(np.round(v, 3))
        t0 = time.time()
        with Pool(args.procs) as pool:
            res = pool.map(_job, [(x, Csz, Cpz) for x in v])
        print(f"{len(v)} runs in {time.time() - t0:.0f} s")
        (OUT / "sweep.json").write_text(json.dumps(res, indent=1))
        vt = np.geomspace(3.0, args.v_max + 2.0, 1400)
        amps = [theory_amplitude(x, model) for x in vt]
        (OUT / "theory.json").write_text(json.dumps({"v": vt.tolist(), **{k: [a[k] for a in amps] for k in amps[0]}}))
        amps = [theory_amplitude(x, model_rigid, flex=None) for x in vt]
        (OUT / "theory_rigid.json").write_text(json.dumps({"v": vt.tolist(), **{k: [a[k] for a in amps] for k in amps[0]}}))
    res = json.loads((OUT / "sweep.json").read_text())
    theory = json.loads((OUT / "theory.json").read_text())
    tr = OUT / "theory_rigid.json"
    f_bend = min((d["f_n"] for d in ms if d["frac"][14:].sum() > 0.5), default=None) if FLEX else None
    plot(res, theory, OUT / "rail_joint_frequency_response.png", json.loads(tr.read_text()) if tr.exists() else None,
         vmax=args.v_max, f_bend=f_bend)
    errs = {}
    for key in res[0]["amp"]:
        sim = np.array([r["amp"][key] for r in res])
        th = np.array([theory_amplitude(r["v"], model)[key] for r in res])
        big = th > 0.2 * th.max()
        errs[key] = dict(max_rel_err_above_20pct=float(np.max(np.abs(sim[big] / th[big] - 1))),
                         rms_rel_err_above_20pct=float(np.sqrt(np.mean((sim[big] / th[big] - 1) ** 2))),
                         max_abs_err=float(np.max(np.abs(sim - th))), peak_theory=float(th.max()))
    metrics = dict(info, errors=errs, lift_off_runs=[r["v"] for r in res if r["lift_off"]],
                   F_min_N=min(r["F_min_N"] for r in res), F_max_N=max(r["F_max_N"] for r in res),
                   max_periodicity_rel=max(r["periodicity_rel"] for r in res),
                   max_speed_drift_rel=max(r["speed_drift_rel"] for r in res),
                   rtf_range=[min(r["rtf"] for r in res), max(r["rtf"] for r in res)],
                   backend=sorted({r.get("backend", "python") for r in res}),
                   note=f"rtf measured with {args.procs} runs in parallel (machine loaded by this sweep, maybe other jobs)")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    print(json.dumps(errs, indent=1))
    print("lift-off:", metrics["lift_off_runs"], "F range", metrics["F_min_N"], metrics["F_max_N"])


if __name__ == "__main__":
    main()
