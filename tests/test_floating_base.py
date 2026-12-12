"""Floating-base dynamics of the Panda (src/robot/floating_base.py): validation.

Independent references used here (written in this file, without the spatial-vector code): the total momentum of
the bodies from classical rigid-body kinematics (body angular velocities and COM velocities by the chain rule),
differentiated in time by the complex step (round-off accurate), and the closed-form base rotation of a planar
two-body system (a free base and one hinged link) with zero momentum.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from src.robot.dynamics import G_STD, TreeModel, aba, rnea, skew
from src.robot.floating_base import (FloatingBaseBody, FloatingState, PandaFloatingBase, R_to_quat, fb_aba,
                                     fb_crba, fb_rnea, fb_rnea_free, panda_base_inertial, quat_rate, se3_exp_update,
                                     so3_exp)
from src.robot.mjcf import axis_angle_R, quat_to_R
from src.robot.panda import PANDA_XML

pytestmark = pytest.mark.skipif(not PANDA_XML.exists(), reason="third_party Panda model missing")
RNG = np.random.default_rng(20261115)
G0 = (0.0, 0.0, 0.0)
PAYLOAD = (40.0, np.array([0.05, -0.02, -0.25]), np.diag([1.2, 1.0, 0.8]) + 0.05)   # a test servicer body


def random_state(d: FloatingBaseBody, rng=RNG, base_vel=True) -> FloatingState:
    t = d.tree
    lo = np.where(np.isfinite(t.q_min), t.q_min, -np.pi)
    hi = np.where(np.isfinite(t.q_max), t.q_max, np.pi)
    q = rng.uniform(lo, hi)
    z = np.linalg.lstsq(d.G, q, rcond=None)[0]
    V = rng.normal(size=6) if base_vel else np.zeros(6)
    return d.state(z, R=so3_exp(rng.normal(size=3)), p=rng.normal(size=3), V=V, zd=rng.normal(size=d.n))


# ----------------------------------------------------------------------------- independent momentum
def indep_momentum(d: FloatingBaseBody, R, p, z, nu):
    """(H_O, L) of all bodies by classical kinematics; works with complex arguments (complex step)."""
    t = d.tree
    q, qd = d.G @ z, d.G @ nu[6:]
    w0, v0 = R @ nu[:3], R @ nu[3:6]
    Rs, os_, ws, vs = [], [], [], []
    m0, c0, J0 = d.base_inertial
    c = R @ c0 + p
    cd = v0 + np.cross(w0, c - p)
    L = m0 * cd
    H = np.cross(c, m0 * cd) + R @ J0 @ R.T @ w0
    for i in range(t.n):
        k = t.parent[i]
        Rp, op, wp, vp = (R, p, w0, v0) if k < 0 else (Rs[k], os_[k], ws[k], vs[k])
        a = t.axis[i]
        if t.jtype[i] == 0:
            Rl, pl = t.R_tree[i] @ axis_angle_R(a, q[i]), t.p_tree[i]
        else:
            Rl, pl = t.R_tree[i], t.p_tree[i] + t.R_tree[i] @ (a * q[i])
        Ri, oi = Rp @ Rl, Rp @ pl + op
        wi = wp + (Ri @ a * qd[i] if t.jtype[i] == 0 else 0.0)
        vi = vp + np.cross(wp, oi - op) + (Ri @ a * qd[i] if t.jtype[i] == 1 else 0.0)
        Rs.append(Ri), os_.append(oi), ws.append(wi), vs.append(vi)
        ci = Ri @ t.com[i] + oi
        cdi = vi + np.cross(wi, ci - oi)
        L = L + t.mass[i] * cdi
        H = H + np.cross(ci, t.mass[i] * cdi) + Ri @ t.I_com[i] @ Ri.T @ wi
    return H, L


def indep_momentum_rate(d: FloatingBaseBody, s: FloatingState, nudot, h=1e-30):
    """d/dt (H_O, L) along (nu, nudot) by the complex step: R(e) = R exp(e omega_b~), p(e) = p + e R v_b."""
    e = 1j * h
    W = skew(s.V[:3])
    Re = s.R @ (np.eye(3) + e * W + 0.5 * e * e * (W @ W))
    pe = s.p + e * (s.R @ s.V[3:])
    H, L = indep_momentum(d, Re, pe, s.z + e * s.zd, s.nu + e * np.asarray(nudot))
    return H.imag / h, L.imag / h


def gravity_wrench(d: FloatingBaseBody, s: FloatingState):
    """Weight of all bodies as (moment about O, force), world."""
    Rw, pw = d.poses(s)
    g = d.tree.gravity
    m0, c0, _ = d.base_inertial
    cs = np.concatenate([(s.R @ c0 + s.p)[None], np.einsum("nij,nj->ni", Rw, d.tree.com) + pw])
    ms = np.r_[m0, d.tree.mass]
    F = ms[:, None] * g[None]
    return np.cross(cs, F).sum(0), F.sum(0)


def ext_wrench_world(d, s, fe, fb):
    Rw, pw = d.poses(s)
    N, F = np.zeros(3), np.zeros(3)
    for R, p, w in [(s.R, s.p, fb)] + [(Rw[i], pw[i], fe[i]) for i in range(d.tree.n)]:
        Fi = R @ w[3:]
        N, F = N + R @ w[:3] + np.cross(p, Fi), F + Fi
    return N, F


# ----------------------------------------------------------------------------- data, kernels
def test_base_inertial_default_is_link0_and_payload_merged():
    m, c, I = panda_base_inertial()
    assert m == pytest.approx(0.629769) and np.allclose(c, [-0.041018, -0.00014, 0.049974])
    d = PandaFloatingBase(base_payload=PAYLOAD)
    assert d.base_inertial[0] == pytest.approx(m + 40.0)
    assert d.mass_total == pytest.approx(m + 40.0 + d.tree.mass.sum())


@pytest.mark.parametrize("coupled", [False, True])
def test_python_and_numba_agree(coupled):
    a = PandaFloatingBase(coupled_fingers=coupled, backend="python", base_payload=PAYLOAD)
    b = PandaFloatingBase(coupled_fingers=coupled, backend="numba", base_payload=PAYLOAD)
    for _ in range(30):
        s = random_state(a)
        fe, fb = RNG.normal(size=(a.tree.n, 6)), RNG.normal(size=6)
        Ma, ha = a.terms(s, fe, fb)
        Mb, hb = b.terms(s, fe, fb)
        assert np.abs(Ma - Mb).max() <= 1e-13 * np.abs(Ma).max()
        assert np.abs(ha - hb).max() <= 1e-13 * np.abs(ha).max()
        assert np.abs(Ma - Ma.T).max() == 0.0 and np.linalg.eigvalsh(Ma).min() > 0.0
        Pa, Pb = a.poses(s), b.poses(s)
        assert np.abs(Pa[0] - Pb[0]).max() < 1e-14 and np.abs(Pa[1] - Pb[1]).max() < 1e-14
        sa, sb = a.step(s, np.ones(a.n), 1e-3, fe, fb), b.step(s, np.ones(a.n), 1e-3, fe, fb)
        assert np.abs(sa.nu - sb.nu).max() < 1e-12 and np.abs(sa.R - sb.R).max() < 1e-15


# ----------------------------------------------------------------------------- (a) algorithm consistency
@pytest.mark.parametrize("gravity", [G0, (0.0, 0.0, -G_STD)])
@pytest.mark.parametrize("ext", [False, True])
def test_aba_crba_rnea_round_trip(gravity, ext):
    """ABA vs CRBA + Cholesky, RNEA(FD(tau)) = (0, tau), hybrid free-base RNEA, RNEA - bias = H nudot: round-off."""
    d = PandaFloatingBase(coupled_fingers=False, backend="python", gravity=gravity, base_payload=PAYLOAD)
    t = d.tree
    worst = np.zeros(5)
    for _ in range(50):
        s = random_state(d)
        fe, fb = (RNG.normal(size=(t.n, 6)), RNG.normal(size=6)) if ext else (None, None)
        tau = 10.0 * RNG.normal(size=d.n)
        x = d.forward_dynamics(s, tau, fe, fb)
        y = d.forward_dynamics_aba(s, tau, fe, fb)
        worst[0] = max(worst[0], np.abs(x - y).max() / np.abs(x).max())
        f0, tq = d.inverse_dynamics(s, x[:6], x[6:], fe, fb)
        worst[1] = max(worst[1], np.abs(np.r_[f0, tq - tau]).max() / np.abs(tau).max())
        a0, tq = fb_rnea_free(t, d.I0, s.R, s.z, s.V, s.zd, x[6:], fe, fb)
        worst[2] = max(worst[2], np.abs(a0 - x[:6]).max() / np.abs(x[:6]).max())
        worst[3] = max(worst[3], np.abs(tq + t.armature * x[6:] + d.D[6:, 6:] @ s.zd - tau).max() / np.abs(tau).max())
        f0a, ta = fb_rnea(t, d.I0, s.R, s.z, s.V, s.zd, x[:6], x[6:], fe, fb)
        f0b, tb = fb_rnea(t, d.I0, s.R, s.z, s.V, s.zd, np.zeros(6), np.zeros(t.n), fe, fb)
        r = np.r_[f0a - f0b, ta - tb] - fb_crba(t, d.I0, s.z) @ x
        worst[4] = max(worst[4], np.abs(r).max() / np.abs(np.r_[f0a, ta]).max())
    assert worst.max() < 1e-12, worst


# ----------------------------------------------------------------------------- (b) fixed-base limit
@pytest.mark.parametrize("gravity", [G0, (0.0, 0.0, -G_STD)])
def test_clamped_base_is_fixed_base_rnea_and_base_reaction_is_newton_euler(gravity):
    """Base at rest with zero acceleration: the joint forces are the fixed-base RNEA (tree placed at the base pose),
    and the base wrench is the whole-system Newton-Euler reaction dH/dt - (weights) - (external) (complex step)."""
    d = PandaFloatingBase(coupled_fingers=False, backend="python", gravity=gravity)
    t = d.tree
    worst = np.zeros(2)
    for _ in range(30):
        s = random_state(d, base_vel=False)
        qdd = RNG.normal(size=t.n)
        fe = RNG.normal(size=(t.n, 6))
        f0, tau = fb_rnea(t, d.I0, s.R, s.z, np.zeros(6), s.zd, np.zeros(6), qdd, fe)
        tf = replace(t, base_R=s.R, base_p=s.p)
        tau_fix = rnea(tf, s.z, s.zd, qdd, fe)
        worst[0] = max(worst[0], np.abs(tau - tau_fix).max() / np.abs(tau_fix).max())
        Hd, Ld = indep_momentum_rate(d, s, np.r_[np.zeros(6), qdd])
        Ng, Fg = gravity_wrench(d, s)
        Ne, Fe = ext_wrench_world(d, s, fe, np.zeros(6))
        F0 = s.R @ f0[3:]
        N0 = s.R @ f0[:3] + np.cross(s.p, F0)
        ref = np.r_[Hd - Ng - Ne, Ld - Fg - Fe]
        worst[1] = max(worst[1], np.abs(np.r_[N0, F0] - ref).max() / np.abs(ref).max())
    assert worst.max() < 1e-12, worst


def base_mass_limit(gravity, masses=(1e1, 1e2, 1e3, 1e4, 1e5, 1e6), n_states=10, rng=None):
    """Max relative difference of the joint accelerations of a floating Panda with a base payload of mass ``M`` (base
    at rest; with gravity the payload weight is supported by an external base force) from the fixed-base ABA."""
    rng = np.random.default_rng(7) if rng is None else rng
    base = PandaFloatingBase(coupled_fingers=False, backend="python", gravity=gravity)
    states = [random_state(base, rng, base_vel=False) for _ in range(n_states)]
    taus = [10.0 * rng.normal(size=base.n) for _ in range(n_states)]
    fes = [rng.normal(size=(base.tree.n, 6)) for _ in range(n_states)]
    out = []
    for M in masses:
        payload = (M, np.array([0.0, 0.0, -0.3]), M * 0.25 * np.eye(3))   # radius of gyration 0.5 m
        d = PandaFloatingBase(coupled_fingers=False, backend="python", gravity=gravity, base_payload=payload)
        err = 0.0
        for s, tau, fe in zip(states, taus, fes):
            m0, c0, _ = d.base_inertial
            F = -m0 * (s.R.T @ d.tree.gravity)
            fb = np.r_[np.cross(c0, F), F]                       # support of the base weight
            x = d.forward_dynamics(s, tau, fe, fb)
            tf = replace(d.tree, base_R=s.R, base_p=s.p)
            ref = aba(tf, s.z, s.zd, tau - d.D[6:, 6:] @ s.zd, fe)
            err = max(err, np.abs(x[6:] - ref).max() / np.abs(ref).max())
        out.append(err)
    return np.asarray(masses), np.asarray(out)


@pytest.mark.parametrize("gravity", [G0, (0.0, 0.0, -G_STD)])
def test_heavy_base_tends_to_fixed_base(gravity):
    M, err = base_mass_limit(gravity)
    rate = np.log10(err[:-1] / err[1:])
    # O(1/M) once M is large against the arm (about 17 kg): from 1e3 kg on, one decade of error per decade of mass
    assert np.all(np.abs(rate[2:] - 1.0) < 0.02), (err, rate)
    assert err[-1] < 2e-5


# ----------------------------------------------------------------------------- (c) momentum and energy
@pytest.mark.parametrize("gravity", [G0, (0.0, 0.0, -G_STD)])
def test_momentum_rate_equals_external_wrench(gravity):
    """Free system, joint damping on, arbitrary joint torques: dH/dt and dL/dt from the forward-dynamics accelerations
    equal the external wrench (zero with g = 0 and no loads), by the spatial-vector sum and by the independent
    complex-step derivative of the classical momentum."""
    for coupled in (True, False):
        d = PandaFloatingBase(coupled_fingers=coupled, gravity=gravity, base_payload=PAYLOAD)
        worst = np.zeros(2)
        for k in range(30):
            s = random_state(d)
            tau = 20.0 * RNG.normal(size=d.n)
            fe, fb = (None, None) if k % 2 == 0 else (RNG.normal(size=(d.tree.n, 6)), RNG.normal(size=6))
            x = d.forward_dynamics(s, tau, fe, fb)
            Ng, Fg = gravity_wrench(d, s)
            Ne, Fe = (np.zeros(3), np.zeros(3)) if fe is None else ext_wrench_world(d, s, fe, fb)
            ref = np.r_[Ng + Ne, Fg + Fe]
            mom = d.momentum(s)
            scale = max(np.abs(np.r_[mom["H_O"], mom["L"]]).max(), np.abs(x).max(), 1.0)
            a = np.r_[d.momentum_rate(s, x)]
            b = np.r_[indep_momentum_rate(d, s, x)]
            worst[0] = max(worst[0], np.abs(a - ref).max() / scale)
            worst[1] = max(worst[1], np.abs(b - ref).max() / scale)
        assert worst.max() < 1e-12, worst


def test_momentum_function_matches_independent():
    d = PandaFloatingBase(base_payload=PAYLOAD)
    for _ in range(20):
        s = random_state(d)
        m = d.momentum(s)
        H, L = indep_momentum(d, s.R, s.p, s.z, s.nu)
        assert np.abs(m["H_O"] - H).max() < 1e-12 * np.abs(H).max() and np.abs(m["L"] - L).max() < 1e-12 * np.abs(L).max()
        assert np.allclose(m["H_c"], m["H_O"] - np.cross(m["c"], m["L"]), rtol=0, atol=1e-13)


def free_flight(d, s0, stepper, dt, T, tau_fn):
    """Trajectory drift of (L, H_O, H_c, v_c) and of the kinetic energy; ``tau_fn(t)`` held over each step."""
    m0 = d.momentum(s0)
    E0 = d.energy(s0)[0]
    s, out = s0.copy(), np.zeros(5)
    for k in range(int(round(T / dt))):
        s = stepper(s, tau_fn(k * dt), dt)
        m = d.momentum(s)
        out = np.maximum(out, [np.linalg.norm(m["L"] - m0["L"]), np.linalg.norm(m["H_O"] - m0["H_O"]),
                               np.linalg.norm(m["H_c"] - m0["H_c"]), np.linalg.norm(m["v_c"] - m0["v_c"]),
                               abs(d.energy(s)[0] - E0)])
    return out, s


def panda_free_case(damping=True, payload=PAYLOAD):
    d = PandaFloatingBase(gravity=G0, base_payload=payload)
    if not damping:
        d.D[:] = 0.0
    z0 = np.r_[0.3, -0.4, 0.2, -1.8, 0.4, 1.5, 0.6, 0.02]
    s0 = d.state(z0, R=so3_exp([0.2, -0.1, 0.3]), p=np.array([0.1, 0.2, -0.3]),
                 V=np.r_[0.3, -0.2, 0.25, 0.05, -0.1, 0.08], zd=np.r_[0.8, -0.5, 0.6, 0.7, -1.0, 0.9, 1.2, 0.0])
    return d, s0


def smooth_tau(t):
    """Smooth internal joint torques [N m] (and gripper force [N])."""
    k = np.arange(8)
    return np.r_[8.0 * np.sin(2.0 * np.pi * (0.7 + 0.13 * k[:7]) * t + 0.5 * k[:7]), 2.0 * np.sin(3.0 * t)]


def test_momentum_drift_first_order_euler_fourth_order_rk4():
    """g = 0, no loads, damping on, smooth joint torques: semi-implicit Euler keeps the momenta to O(dt) (explicit
    gyroscopic terms; not exactly), RK4 to O(dt^4)."""
    d, s0 = panda_free_case()
    T = 0.5
    e = [free_flight(d, s0, lambda s, tau, dt: d.step(s, tau, dt), dt, T, smooth_tau)[0] for dt in (1e-3, 5e-4)]
    ratio = e[0][:4] / e[1][:4]
    assert np.all((ratio > 1.7) & (ratio < 2.3)), (e, ratio)
    m0 = d.momentum(s0)
    # measured 2026-11-15: 1.9 % of |L0| and 1.2 % of |H_O0| at 1 ms over 0.5 s of this aggressive motion
    assert e[0][0] < 0.025 * np.linalg.norm(m0["L"]) and e[0][1] < 0.015 * np.linalg.norm(m0["H_O"])
    r = [free_flight(d, s0, lambda s, tau, dt: d.step_rk4(s, tau, dt), dt, T, smooth_tau)[0] for dt in (2e-3, 1e-3)]
    ratio = r[0][:3] / r[1][:3]
    assert np.all(ratio > 12.0) and r[1][:4].max() < 1e-8, (r, ratio)


def test_kinetic_energy_conserved_to_integrator_order():
    """g = 0, damping off, tau = 0: kinetic energy constant, Euler error O(dt), RK4 O(dt^4)."""
    d, s0 = panda_free_case(damping=False)
    T = 0.5
    zero = lambda t: np.zeros(8)
    e = [free_flight(d, s0, lambda s, tau, dt: d.step(s, tau, dt), dt, T, zero)[0][4] for dt in (1e-3, 5e-4)]
    assert 1.7 < e[0] / e[1] < 2.3 and e[0] < 1e-2 * d.energy(s0)[0], e
    r = [free_flight(d, s0, lambda s, tau, dt: d.step_rk4(s, tau, dt), dt, T, zero)[0][4] for dt in (2e-3, 1e-3)]
    assert r[0] / r[1] > 12.0 and r[1] < 1e-9 * d.energy(s0)[0], r


def test_damped_free_system_loses_energy_keeps_momentum_zero():
    """Zero momentum start, damping on, tau = 0: the base and arm come to a common rigid rotation; with zero momentum
    everything comes to rest and the COM stays put (RK4)."""
    d, s0 = panda_free_case()
    s0.nu[:6] = 0.0
    A = d.mass_matrix(s0)
    s0.nu[:6] = -np.linalg.solve(A[:6, :6], A[:6, 6:] @ s0.zd)     # zero total momentum
    m0 = d.momentum(s0)
    assert np.abs(np.r_[m0["L"], m0["H_O"]]).max() < 1e-13
    s = s0.copy()
    for _ in range(500):
        s = d.step_rk4(s, np.zeros(8), 2e-3)
    m = d.momentum(s)
    assert np.abs(np.r_[m["L"], m["H_O"]]).max() < 1e-9 and np.linalg.norm(m["c"] - m0["c"]) < 1e-9
    assert d.energy(s)[0] < 0.2 * d.energy(s0)[0]


# ----------------------------------------------------------------------------- (d) base reaction, two-body case
def two_body(m0=3.0, J0=0.15, d0=0.4, m1=1.2, J1=0.05, d1=0.35):
    """Free base (COM at its origin, inertia J0 about z) and one link hinged about z at (d0, 0, 0) of the base, its
    COM at (d1, 0, 0) of the link frame, inertia J1 about z: planar motion."""
    tree = TreeModel(names=["link"], joint_names=["j"], parent=np.array([-1]), jtype=np.array([0]),
                     axis=np.array([[0.0, 0.0, 1.0]]), R_tree=np.eye(3)[None], p_tree=np.array([[d0, 0.0, 0.0]]),
                     mass=np.array([m1]), com=np.array([[d1, 0.0, 0.0]]),
                     I_com=np.diag([0.02, 0.03, J1])[None], armature=np.zeros(1), damping=np.zeros(1),
                     q_min=np.array([-np.inf]), q_max=np.array([np.inf]), gravity=np.zeros(3))
    return FloatingBaseBody(tree, (m0, np.zeros(3), np.diag([0.1, 0.12, J0])), backend="python")


def two_body_closed_form(q0, q1, m0=3.0, J0=0.15, d0=0.4, m1=1.2, J1=0.05, d1=0.35):
    """Base rotation for a joint move q0 -> q1 with zero momentum: angular momentum about the system COM
    ``J0 th' + J1 (th' + q') + mu r x r' = 0``, ``r = d0 e(th) + d1 e(th + q)``, ``mu = m0 m1 / (m0 + m1)``:
    ``th' = -[J1 + mu (d1^2 + d0 d1 cos q)] / [J0 + J1 + mu (d0^2 + d1^2 + 2 d0 d1 cos q)] q'``."""
    mu = m0 * m1 / (m0 + m1)
    f = lambda q: -(J1 + mu * (d1 ** 2 + d0 * d1 * np.cos(q))) / (J0 + J1 + mu * (d0 ** 2 + d1 ** 2 + 2 * d0 * d1 * np.cos(q)))
    return quad(f, q0, q1, epsabs=1e-14, epsrel=1e-13)[0]


def prescribed_joint_motion(d, s0, qfun, T, rtol=1e-12):
    """Integrate the free base under a prescribed joint motion ``qfun(t) -> (z, zd, zdd)`` (hybrid dynamics) with
    DOP853; returns the final state and the max momentum norm along the way."""
    def rhs(t, y):
        qt = y[:4]
        z, zd, zdd = qfun(t)
        s = FloatingState(quat_to_R(qt), y[4:7], z, np.r_[y[7:13], zd])
        a_b, _ = d.inverse_dynamics_free(s, zdd)
        return np.r_[quat_rate(qt, y[7:10]), s.R @ y[10:13], a_b]

    y0 = np.r_[R_to_quat(s0.R), s0.p, s0.V]
    sol = solve_ivp(rhs, (0.0, T), y0, method="DOP853", rtol=rtol, atol=rtol, dense_output=True)
    worst = 0.0
    for t in np.linspace(0, T, 21):
        y = sol.sol(t)
        z, zd, _ = qfun(t)
        m = d.momentum(FloatingState(quat_to_R(y[:4]), y[4:7], z, np.r_[y[7:13], zd]))
        worst = max(worst, np.abs(np.r_[m["L"], m["H_O"]]).max())
    y = sol.y[:, -1]
    z, zd, _ = qfun(T)
    return FloatingState(quat_to_R(y[:4] / np.linalg.norm(y[:4])), y[4:7], z, np.r_[y[7:13], zd]), worst


def smooth_move(q0, dq, T):
    """q(t) = q0 + dq (1 - cos(pi t / T)) / 2: starts and ends at rest."""
    w = np.pi / T
    return lambda t: (q0 + dq * 0.5 * (1 - np.cos(w * t)), dq * 0.5 * w * np.sin(w * t), dq * 0.5 * w * w * np.cos(w * t))


def test_two_body_counter_rotation_closed_form():
    d = two_body()
    q0, dq, T = 0.3, 2.0, 1.0
    qf = smooth_move(np.array([q0]), np.array([dq]), T)
    s0 = d.state(np.array([q0]), R=np.eye(3), p=np.zeros(3))
    # base at rest, joint at rest: zero momentum. The base origin is its COM, so it also translates.
    s1, mom = prescribed_joint_motion(d, s0, qf, T)
    th = np.arctan2(s1.R[1, 0], s1.R[0, 0])
    ref = two_body_closed_form(q0, q0 + dq)
    assert abs(th - ref) < 1e-9 and mom < 1e-11, (th, ref, mom)
    assert np.allclose(s1.R[2], [0, 0, 1], atol=1e-12)          # stays planar


def test_point_jacobian_and_base_wrench():
    """v = J_v nu, omega = J_w nu (complex step of the classical kinematics) and h(f) - h(0) = -J^T [F; T] for a load
    on the hand and on the base."""
    d = PandaFloatingBase(gravity=G0, base_payload=PAYLOAD)
    for _ in range(10):
        s = random_state(d)
        Rw, pw = d.poses(s)
        h = 1e-30
        e = 1j * h
        W = skew(s.V[:3])
        Re, pe, ze = s.R @ (np.eye(3) + e * W), s.p + e * (s.R @ s.V[3:]), s.z + e * s.zd
        for name, local in (("hand", np.array([0.01, -0.02, 0.1])), ("link0", np.array([0.1, 0.0, -0.2])),
                            ("left_finger", np.array([0.0, 0.01, 0.04]))):
            host, Rh, ph = d.tree.attach[name]
            # the point fixed to the body, by the classical chain (complex step)
            def point(R, p, z):
                q = d.G @ z
                Rc, pc = R, p
                chain = []
                i = host
                while i >= 0:
                    chain.append(i)
                    i = d.tree.parent[i]
                for i in reversed(chain):
                    if d.tree.jtype[i] == 0:
                        Rl, pl = d.tree.R_tree[i] @ axis_angle_R(d.tree.axis[i], q[i]), d.tree.p_tree[i]
                    else:
                        Rl, pl = d.tree.R_tree[i], d.tree.p_tree[i] + d.tree.R_tree[i] @ (d.tree.axis[i] * q[i])
                    Rc, pc = Rc @ Rl, Rc @ pl + pc
                return Rc @ (Rh @ local + ph) + pc
            x = point(s.R, s.p, s.z).real
            Jv, Jw = d.point_jacobian(s, name, x)
            vx = point(Re, pe, ze).imag / h
            assert np.abs(Jv @ s.nu - vx).max() < 1e-12 * max(1, np.abs(vx).max())
            F, T = RNG.normal(size=3), RNG.normal(size=3)
            fe, fb = d.wrench(s, [(name, F, x, T)])
            s0 = FloatingState(s.R, s.p, s.z, np.zeros(d.nv))
            dh = d.terms(s0, fe, fb)[1] - d.terms(s0)[1]
            assert np.abs(dh + Jv.T @ F + Jw.T @ T).max() < 1e-12


def test_se3_update_stays_on_so3_and_matches_closed_form():
    for _ in range(20):
        R = so3_exp(RNG.normal(size=3))
        V = RNG.normal(size=6) * 3
        R1, p1 = se3_exp_update(R, np.zeros(3), V, 0.7)
        assert np.abs(R1.T @ R1 - np.eye(3)).max() < 1e-15 * 10 and abs(np.linalg.det(R1) - 1) < 1e-14
        # rigid-body flow with constant body twist: solve Tdot = T V^ numerically
        def rhs(t, y):
            Rt = y[:9].reshape(3, 3)
            return np.r_[(Rt @ skew(V[:3])).ravel(), Rt @ V[3:]]
        sol = solve_ivp(rhs, (0, 0.7), np.r_[R.ravel(), np.zeros(3)], method="DOP853", rtol=1e-13, atol=1e-13)
        assert np.abs(sol.y[:9, -1].reshape(3, 3) - R1).max() < 1e-10 and np.abs(sol.y[9:, -1] - p1).max() < 1e-10
        assert np.abs(quat_to_R(R_to_quat(R)) - R).max() < 1e-15 * 10
    assert np.abs(so3_exp([1e-5, 2e-5, -1e-5]) - axis_angle_R(np.array([1, 2, -1]) / np.sqrt(6), 1e-5 * np.sqrt(6))).max() < 1e-16


def test_implicit_damping_and_coupling_stiffness_on_floating_base():
    """The K / B hook of step: a stiff joint spring (1e7 N m/rad, explicit limit 2e-4 s) at 1 ms stays stable."""
    d = PandaFloatingBase(gravity=G0, base_payload=PAYLOAD)
    K = np.zeros((8, 8))
    K[6, 6] = 1e7
    B = np.zeros((8, 8))
    B[6, 6] = 10.0
    s = d.state(np.r_[0, 0, 0, -1.5, 0, 1.5, 0.3, 0.02])
    E = []
    for _ in range(500):
        tau = np.zeros(8)
        tau[6] = -1e7 * (s.z[6] - 0.29)
        s = d.step(s, tau, 1e-3, K=K, B=B)
        E.append(d.energy(s)[0] + 0.5e7 * (s.z[6] - 0.29) ** 2)
    assert np.isfinite(s.nu).all() and E[-1] < 0.5e7 * 0.01 ** 2 and abs(s.z[6] - 0.29) < 1e-4
