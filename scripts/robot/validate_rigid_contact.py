#!/usr/bin/env python
"""Validation of the rigid-rigid contact and joint limits of Phase 3 (src/robot/nonsmooth.py, collision.py,
panda_collision.py), each check against an analytic solution or a law the scheme must satisfy exactly:

* ``incline``: block on an inclined plane, sticking below ``tan(phi) = mu``, sliding with ``a = g (sin - mu cos)`` above;
* ``bounce``: ball with restitution ``e``: apex heights against ``h0 e^(2n)`` (first order in the step), rebound speed;
* ``stack``: three boxes resting on the table for 10 s: drift and jitter;
* ``limit``: arm joints and the finger slide pushed into their limits (gravity compensation plus a push torque): the
  constraint torque against the commanded excess, penetration;
* ``table``: the passive arm falling onto the table: Newton's law on the impact, the impulse against the one-step
  laws, the impulse energy identity ``T(v1) - T(v_f) = (u1 + u_f) . P / 2`` (W metric), energy never increasing;
* ``self``: the arm driven into self-collision by the controller: stopped at contact, no penetration;
* ``cup``: a rigid cup lifted by the pads by friction alone; the slip onset as the grip force is lowered, against
  ``F = m g / (2 mu)``;
* ``convergence``: PGS sweeps against the velocity residual for representative problems, the Newton polish.

    python scripts/robot/validate_rigid_contact.py [checks ...] [--out results/panda_dynamics/phase3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.grasp.dynamic_carry import box_inertia  # noqa: E402
from src.robot.collision import Geom  # noqa: E402
from src.robot.nonsmooth import FreeBody, Materials, RigidWorld, expm_so3  # noqa: E402

G = 9.80665


# ----------------------------------------------------------------------------- free bodies
def incline(angles=(10, 20, 25, 26, 27, 30, 35, 45), mu=0.5, T=1.0, h=1e-3) -> dict:
    out = []
    for deg in angles:
        th = np.radians(deg)
        Rp = expm_so3([0.0, -th, 0.0])
        hx = np.array([0.05, 0.04, 0.02])
        m = 0.3
        x0 = Rp @ np.array([0.0, 0.0, hx[2]])
        b = FreeBody("block", m, box_inertia(m, hx), Rp, x0, geoms=[Geom("box", hx, material="b")])
        W = RigidWorld(static=[Geom("plane", R=Rp, material="p")], bodies=[b], materials=Materials({("p", "b"): (mu, 0.0)}))
        s, it = [], []
        for _ in range(int(round(T / h))):
            r = W.step(h=h)
            W.commit(r)
            s.append(-(Rp.T @ (b.x - x0))[0])     # downhill distance along the slope
            it.append(r.iterations)
        s = np.asarray(s)
        t = h * np.arange(1, len(s) + 1)
        a_ex = G * (np.sin(th) - mu * np.cos(th))
        m_ = t > 0.2
        a_fit = 2.0 * np.polyfit(t[m_], s[m_], 2)[0]
        stick = a_ex <= 0.0
        out.append({"angle_deg": deg, "regime": "stick" if stick else "slide", "a_exact": max(a_ex, 0.0), "a_sim": a_fit,
                    "a_rel_err": None if stick else abs(a_fit - a_ex) / a_ex, "displacement_1s_m": float(s[-1]),
                    "pgs_sweeps_mean": float(np.mean(it))})
    return {"mu": mu, "atan_mu_deg": float(np.degrees(np.arctan(mu))), "h": h, "rows": out}


def rolling(angles=(10.0, 20.0, 30.0), mu=0.5, T=0.6, h=1e-3) -> dict:
    """Solid sphere on an incline: rolling without slipping, ``a = (5/7) g sin(th)``, while ``tan(th) <= (7/2) mu``;
    above, sliding with ``a = g (sin - mu cos)`` and the spin ``alpha = (5/2) mu g cos / r`` (the free body's rotational
    coupling through the contact)."""
    out = []
    for deg in angles + (70.0,):
        th = np.radians(deg)
        Rp = expm_so3([0.0, -th, 0.0])
        r, m = 0.02, 0.1
        x0 = Rp @ np.array([0.0, 0.0, r])
        b = FreeBody("ball", m, np.eye(3) * 0.4 * m * r * r, Rp, x0, geoms=[Geom("sphere", r, material="b")])
        W = RigidWorld(static=[Geom("plane", R=Rp, material="p")], bodies=[b], materials=Materials({("p", "b"): (mu, 0.0)}))
        s, wy = [], []
        for _ in range(int(round(T / h))):
            W.commit(W.step(h=h))
            s.append(-(Rp.T @ (b.x - x0))[0])
            wy.append(float(b.w @ (Rp @ np.array([0.0, 1.0, 0.0]))))
        t = h * np.arange(1, len(s) + 1)
        a = 2.0 * np.polyfit(t[t > 0.1], np.asarray(s)[t > 0.1], 2)[0]
        alpha = np.polyfit(t[t > 0.1], np.asarray(wy)[t > 0.1], 1)[0]
        roll = np.tan(th) <= 3.5 * mu
        a_ex = 5.0 / 7.0 * G * np.sin(th) if roll else G * (np.sin(th) - mu * np.cos(th))
        al_ex = (a_ex / r) if roll else 2.5 * mu * G * np.cos(th) / r
        out.append({"angle_deg": deg, "regime": "roll" if roll else "slide", "a_exact": a_ex, "a_sim": a,
                    "a_rel_err": abs(a - a_ex) / a_ex, "alpha_exact": al_ex, "alpha_sim": float(abs(alpha)),
                    "alpha_rel_err": abs(abs(alpha) - al_ex) / al_ex})
    return {"mu": mu, "rows": out}


def bounce(es=(0.5, 0.8), hs=(1e-3, 5e-4, 2.5e-4), h0=0.5) -> dict:
    out = []
    for e in es:
        for h in hs:
            r, m = 0.02, 0.05
            b = FreeBody("ball", m, np.eye(3) * 0.4 * m * r * r, np.eye(3), [0.0, 0.0, r + h0], geoms=[Geom("sphere", r, material="ball")])
            W = RigidWorld(static=[Geom("plane", material="t")], bodies=[b], materials=Materials({("t", "ball"): (0.3, e)}))
            z, vz, ratios = [], [], []
            for _ in range(int(round(2.0 / h))):
                res = W.step(h=h)
                W.commit(res)
                for c in res.contacts:
                    if c["index_set"] and c["u0n"] < -0.05:
                        ratios.append(-c["u1"][0] / c["u0n"])
                z.append(b.x[2] - r)
                vz.append(b.v[2])
            z, vz = np.asarray(z), np.asarray(vz)
            ap = [float(z[i]) for i in range(1, len(z)) if vz[i - 1] > 0 and vz[i] <= 0][:4]
            ex = [h0 * e ** (2 * (k + 1)) for k in range(len(ap))]
            out.append({"e": e, "h": h, "apex_m": ap, "apex_exact_m": ex,
                        "apex_rel_err": [abs(a - x) / x for a, x in zip(ap, ex)],
                        "rebound_ratio_minus_e_max": float(np.max(np.abs(np.asarray(ratios) - e))) if ratios else None,
                        "lowest_point_m": float(z.min())})
    return {"h0": h0, "rows": out}


def stack(n=3, T=10.0, h=1e-3, es=(0.0, 0.5)) -> dict:
    out = []
    for e in es:
        hx = np.array([0.03, 0.03, 0.02])
        m = 0.2
        bodies = [FreeBody(f"b{i}", m, box_inertia(m, hx), np.eye(3), [0.002 * i, 0.0, hx[2] * (2 * i + 1)],
                           geoms=[Geom("box", hx, material="w")]) for i in range(n)]
        W = RigidWorld(static=[Geom("plane", material="t")], bodies=bodies,
                       materials=Materials({("t", "w"): (0.5, e), ("w", "w"): (0.5, e)}))
        x0 = np.array([b.x.copy() for b in bodies])
        R0 = [b.R.copy() for b in bodies]
        vmax, its, nw, t0 = 0.0, [], 0, time.perf_counter()
        for k in range(int(round(T / h))):
            r = W.step(h=h)
            W.commit(r)
            its.append(r.iterations)
            nw += r.newton > 0
            if (k + 1) * h > 0.5:
                vmax = max(vmax, max(np.linalg.norm(b.v) for b in bodies))
        x1 = np.array([b.x for b in bodies])
        rot = max(np.linalg.norm(np.array(b.R) - R) for b, R in zip(bodies, R0))
        out.append({"e": e, "boxes": n, "T": T, "drift_max_m": float(np.abs(x1 - x0).max()), "rotation_max": float(rot),
                    "speed_max_after_0.5s": float(vmax), "pgs_sweeps_mean": float(np.mean(its)), "pgs_sweeps_max": int(max(its)),
                    "newton_steps": int(nw), "wall_s_loaded_or_not": time.perf_counter() - t0})
    return {"rows": out}


def cradle(n=5, r=0.0125, v0=0.5, h=1e-3, T=0.2) -> dict:
    """Newton's cradle without gravity: ``n`` steel balls (radius 12.5 mm, 64 g) in a row, the first hitting the others
    at ``v0``, ``e`` = 1 (and 0.95). The physical result for touching balls is the sequence of binary collisions (the
    last ball leaves at ``v0``, the others stay at rest: momentum and energy conserved); a time-stepping scheme with
    Newton's law per contact resolves the impacts of touching balls simultaneously in one step, a known limitation
    (Acary and Brogliato 2008, sec. 4.3; B. Brogliato, *Nonsmooth Mechanics*, 3rd ed., Springer 2016, ch. 6) checked
    here with numbers, against balls separated by gaps that make the impacts sequential in time."""
    m = 7850.0 * 4.0 / 3.0 * np.pi * r ** 3
    out = []
    for e in (1.0, 0.95):
        for gap in (0.0, 2e-4, 1e-3):
            bodies = []
            for k in range(n):
                x = 2 * r * k + gap * k + (0.0 if k == 0 else 0.005)
                bodies.append(FreeBody(f"b{k}", m, np.eye(3) * 0.4 * m * r * r, np.eye(3), [x, 0.0, 0.0],
                                       geoms=[Geom("sphere", r, material="s")], v=[v0 if k == 0 else 0.0, 0, 0], gravity=False))
            W = RigidWorld(bodies=bodies, materials=Materials({("s", "s"): (0.0, e)}))
            for _ in range(int(round(T / h))):
                W.commit(W.step(h=h))
            v = np.array([b.v[0] for b in bodies])
            seq = np.zeros(n)
            # sequential binary collisions of equal masses with restitution e: each transfer leaves (1-e)/2 behind
            vv = np.zeros(n)
            vv[0] = v0
            for k in range(n - 1):
                a, b = vv[k], vv[k + 1]
                vv[k], vv[k + 1] = 0.5 * (a + b) - 0.5 * e * (a - b), 0.5 * (a + b) + 0.5 * e * (a - b)
            seq = vv
            out.append({"e": e, "gap_m": gap, "h_v0_m": h * v0, "v_final": v.tolist(), "v_sequential_binary": seq.tolist(),
                        "momentum_rel_err": float(abs(v.sum() - v0) / v0),
                        "energy_ratio": float((v ** 2).sum() / v0 ** 2),
                        "max_abs_diff_to_sequential": float(np.abs(v - seq).max())})
    return {"n": n, "mass_kg": m, "v0": v0, "h": h, "rows": out}


# ----------------------------------------------------------------------------- the arm
def _robot(**kw):
    from src.robot.coupling import DynamicPanda
    from src.robot.panda_collision import HOME

    R = DynamicPanda(HOME, 0.03)
    R.enable_contact(**kw)
    return R


def limit(push=2.0, T=4.0, h=1e-3) -> dict:
    """Gravity compensation plus ``sgn * push`` on one coordinate starting 0.02 from its limit."""
    rows = []
    for j, side in ((0, 1), (3, 1), (6, -1), (7, -1), (7, 1)):
        R = _robot(static=[], self_collision=False)
        lo, hi = R.joint_limits()
        lim = hi[j] if side > 0 else lo[j]
        R.z[j] = lim - side * 0.02
        pk = push if j < 7 else 5.0       # [N] on the finger coordinate
        pen, tq, its = 0.0, [], []
        v_hit = 0.0
        for k in range(int(round(T / h))):
            M, hb = R.dyn.terms(R.z, R.zd)
            tau = hb.copy()
            tau[j] += side * pk
            z1, zd1 = R.advance(tau, M, hb)
            res = R.pending
            if res.limits and abs(R.zd[j]) > v_hit and any(l["coord"] == j and l["P"] > 0 for l in res.limits):
                v_hit = abs(R.zd[j])
            R.commit(z1, zd1, tau)
            pen = max(pen, side * (R.z[j] - lim))
            its.append(res.iterations)
        res = R.last
        P = sum(l["P"] for l in res.limits if l["coord"] == j)
        torque = -side * P / h        # generalised constraint force on the coordinate
        rows.append({"coordinate": j, "side": "upper" if side > 0 else "lower", "push": side * pk,
                     "constraint_torque": torque, "rel_err": abs(torque + side * pk) / pk,
                     "speed_at_hit": v_hit, "penetration_max": float(pen), "rest_gap": float(-side * (R.z[j] - lim)),
                     "final_speed": float(abs(R.zd[j])), "pgs_sweeps_mean": float(np.mean(its))})
    return {"rows": rows}


def _lowest(R):
    Rw, pw = R.poses()
    zmin = np.inf
    for b, g in R.geoms:
        if b < 0:
            continue
        if g.kind == "hull":
            V = g.verts @ (Rw[b] @ g.R).T + (Rw[b] @ g.p + pw[b])
            zmin = min(zmin, V[:, 2].min() - g.size[0])
    return zmin


def table(es=(0.0, 0.5), drop=0.03, T=0.8, h=1e-3) -> dict:
    rows = []
    for e in es:
        R = _robot(static=[], self_collision=True)
        tz = _lowest(R) - drop
        W = R.enable_contact(static=[Geom("plane", p=[0, 0, tz], material="table")], self_collision=True,
                             materials=Materials({("table", "arm"): (0.4, e), ("table", "pad"): (0.4, e)}))
        E, first, ident, newton_law, pen, D_work = [], None, [], [], 0.0, 0.0
        for k in range(int(round(T / h))):
            M, hb = R.dyn.terms(R.z, R.zd)
            tau = np.zeros(8)
            KE, PE = R.dyn.energy(R.z, R.zd)
            E.append(KE + PE)
            zd0 = R.zd.copy()
            z1, zd1 = R.advance(tau, M, hb)
            res = R.pending
            if res.contacts or res.limits:
                Wm = M + h * R.dyn.D
                zf = R.dyn.step(R.z, R.zd, tau, h, terms=(M, hb))[1]
                Pn = np.concatenate([c["P"] for c in res.contacts] + [[l["P"]] for l in res.limits])
                dT = 0.5 * zd1 @ Wm @ zd1 - 0.5 * zf @ Wm @ zf
                J = res.impulse_gen
                ident.append(abs(dT - 0.5 * (zd1 + zf) @ J) / max(abs(dT), 1e-12))
                for c in res.contacts:
                    if c["index_set"] and c["P"][0] > 0 and c["u0n"] < -0.1:
                        newton_law.append(abs(c["u1"][0] + e * c["u0n"]))
                if first is None and any(c["P"][0] > 0 for c in res.contacts):
                    c0 = max(res.contacts, key=lambda c: c["P"][0])
                    first = {"step": k, "t": (k + 1) * h, "contacts": len(res.contacts),
                             "geoms": sorted({W.pairs[c["pair"]][5].name for c in res.contacts if c["P"][0] > 0}),
                             "u0n": c0["u0n"], "u1n": float(c0["u1"][0]), "impulse_total_N_s": float(sum(c["P"][0] for c in res.contacts)),
                             "dT_J": float(dT), "pgs": res.iterations, "newton": res.newton, "residual": res.residual}
            pen = max(pen, res.proj_before)
            R.commit(z1, zd1, tau)
            D_work += h * float(zd1 @ R.dyn.D @ zd1)
        E = np.asarray(E)
        dE = np.diff(E)
        rows.append({"e": e, "table_z": tz, "first_impact": first, "energy_start_J": float(E[0]), "energy_end_J": float(E[-1]),
                     "energy_max_increase_per_step_J": float(dE.max()), "damping_dissipation_J": D_work,
                     "newton_law_err_max": float(max(newton_law)) if newton_law else None,
                     "impulse_energy_identity_rel_err_max": float(max(ident)) if ident else None,
                     "penetration_max_m": pen})
    return {"rows": rows}


def self_collision(T=2.5, h=1e-3) -> dict:
    """Find a configuration in which the hand or a finger overlaps link 0, 1 or 2 (self-collision pairs) and drive
    the arm there from a collision-free start with the computed-torque controller (reference a smooth joint path)."""
    from src.robot.collision import collide

    R = _robot(static=[], self_collision=True)
    W = R.world
    rng = np.random.default_rng(3)
    lo, hi = R.joint_limits()

    def depth(z):
        c, _ = W.detect(z, margin=0.0, pairs=list(range(len(W.pairs))))
        return min([0.0] + [ct.g for _, ct in c]), c

    # target: the first random sample with an overlap of 2 to 4 cm; start: the home pose
    z_start = R.z.copy()
    target = None
    for _ in range(20000):
        z = R.z.copy()
        z[:7] = rng.uniform(lo[:7], hi[:7])
        d, c = depth(z)
        if -0.04 < d < -0.02:
            # the straight joint path from home must be free for its first 60 %
            ok = all(depth(z_start + x * (z - z_start))[0] >= 0.0 for x in np.linspace(0.0, 0.6, 13))
            if ok:
                target = z
                break
    if target is None:
        return {"error": "no target found"}
    pair_names = sorted({(W.pairs[ip][2].name, W.pairs[ip][5].name) for ip, _ in depth(target)[1]})
    from src.robot.control import JointTrajectory
    out = {}
    for sc in (True, False):
        R = _robot(static=[], self_collision=sc)
        traj = JointTrajectory([0.0, 2.0], np.stack([z_start[:7], target[:7]]))
        dmin, imp, its = 0.0, 0.0, []
        for k in range(int(round(T / h))):
            q, qd, qdd = traj((k + 1) * h)
            tau, M, hb = R.control((q, qd, qdd, z_start[7], 0.0))
            z1, zd1 = R.advance(tau, M, hb)
            res = R.pending
            R.commit(z1, zd1, tau)
            imp = max(imp, max([c["P"][0] for c in res.contacts], default=0.0))
            its.append(res.iterations)
            dmin = min(dmin, depth(R.z)[0])
        out["with_self_collision" if sc else "without"] = {
            "deepest_overlap_m": float(dmin), "largest_normal_impulse_N_s": float(imp),
            "final_joint_error_rad": float(np.abs(target[:7] - R.z[:7]).max()),
            "pgs_sweeps_mean": float(np.mean(its))}
    return {"target_overlap_m": float(depth(target)[0]), "pairs_at_target": pair_names, **out}


# ----------------------------------------------------------------------------- the cup in the pads
def cup(h=1e-3) -> dict:
    """Lift an empty glass cup (gripped at its centre of mass) 5 cm by friction alone at 30 N per finger, hold, lower
    the grip to 1.6 N in 0.5 s, then ramp it down at 0.1 N/s: the slip onset against ``F = m g / (2 mu)``."""
    from src.grasp.dynamic_carry import CUP_MATERIALS, FloatingCupCarrier, container_payload
    from src.grasp.liquid_scene import CUP_R0
    from src.grasp.material_scene import Container, ScriptedPanda

    C0 = Container(inner=(0.048, 0.044, 0.048), wall=0.003, front=True, grip=(0.004, 0.024), grasp="side")
    m, com, _ = container_payload(C0, np.zeros(3), np.eye(3), np.eye(3), np.zeros(3))
    C = Container(inner=C0.inner, wall=C0.wall, front=True, grip=(com[0], com[2]), grasp="side")
    c0 = np.array([0.45, 0.0, C.wall + 1e-4])
    p0, R0 = C.pad_pose(c0, CUP_R0)
    pl = ScriptedPanda(p0, R0, gap=C.outer_width)
    D = FloatingCupCarrier(pl, C, grip_force=30.0, arm_table=False)
    mu = CUP_MATERIALS[("pad", "glass")][0]
    dt, lift, T_lift = 0.01, 0.05, 1.0
    F_on = m * G / (2.0 * mu)

    def track(t):
        x = min(max((t - 0.3) / T_lift, 0.0), 1.0)
        return p0 + np.array([0.0, 0.0, lift * x ** 3 * (10 - 15 * x + 6 * x * x)]), R0

    def plan(t):
        pl.track(*track(t))
        return pl.q.copy()

    def grip(t):
        if t < 2.5:
            return 30.0
        if t < 3.0:
            return 30.0 + (1.6 - 30.0) * (t - 2.5) / 0.5
        return max(0.0, 1.6 - 0.1 * (t - 3.0))

    t, rows = 0.0, []
    t_end = 3.0 + (1.6 - 0.5 * F_on) / 0.1
    onset = None
    while t < t_end - 1e-9:
        t1 = t + dt
        q_target = D.targets(plan, t1)
        for k in range(D.n_sub):
            tk = t + (k + 1) * h
            F = grip(tk)
            D.robot.ctrl.F_grip, D.grip_force = F, F
            D.step(D.reference(k, q_target), [], [])
            x, Rc, v, w = D.cup.state()
            L = D.contact_log
            Ft = np.asarray(L["F_t_left"][-1]) + np.asarray(L["F_t_right"][-1])
            rows.append((tk, F, L["F_n_left"][-1], L["F_n_right"][-1], Ft[2], L["slip_mm"][-1], v[2], x[2],
                         L["table_N"][-1]))
            if onset is None and tk > 3.0 and v[2] < -1e-3:
                onset = (tk, F)
        D.end_control_step(q_target)
        t = t1
    A = np.asarray(rows)
    tt = A[:, 0]
    lift_m = (tt > 0.35) & (tt < 1.3)
    hold = (tt > 1.8) & (tt < 2.5)
    acc = np.gradient(A[:, 6], tt)
    w_lift = m * (G + acc[lift_m])
    return {"cup_mass_kg": m, "mu_pad_glass": mu, "weight_N": m * G, "slip_onset_exact_N": F_on,
            "slip_onset_sim": None if onset is None else {"t": onset[0], "F_cmd_N": onset[1],
                                                          "rel_err": abs(onset[1] - F_on) / F_on},
            "lift_friction_vs_m(g+a)_max_abs_N": float(np.abs(A[lift_m, 4] - w_lift).max()),
            "hold_friction_N": float(A[hold, 4].mean()), "hold_normal_N": [float(A[hold, 2].mean()), float(A[hold, 3].mean())],
            "slip_mm_after_lift_and_hold": float(A[tt < 2.5, 5].max()),
            "slip_mm_before_onset_ramp": float(A[(tt > 2.5) & (tt < 3.0), 5].max()),
            "cup_height_lifted_m": float(A[hold, 7].mean() - A[0, 7]), "table_force_at_start_N": float(A[tt < 0.3, 8].max()),
            "ramp_rate_N_per_s": 0.1}


# ----------------------------------------------------------------------------- solver convergence
def convergence() -> dict:
    """PGS sweeps against the velocity residual (no warm start) and the Newton polish, for the stack, the arm's
    impact on the table and the cup held in the pads."""
    from src.robot.nonsmooth_kernels import newton_ac, pgs, velocity_residual

    def study(W, label):
        G_, c, bs, bz, mu, _ = W.last_problem
        out = {"problem": label, "rows": int(len(c)), "blocks": int(len(bs))}
        P = np.zeros(len(c))
        hist, vh = np.zeros(2000), np.zeros(2000)
        n = pgs(G_, c, bs, bz, mu, P, 2000, 0.0, 3, hist, 1e-30, vh)
        out["pgs_velocity_residual"] = {int(k): float(vh[k - 1]) for k in (1, 3, 10, 30, 100, 300, 1000, 2000) if k <= n}
        for k0 in (10, 100):
            P = np.zeros(len(c))
            pgs(G_, c, bs, bz, mu, P, k0, 0.0, 3, np.zeros(k0))
            r0 = velocity_residual(G_, c, bs, bz, mu, P)
            Pn, it, r = newton_ac(G_, c, bs, bz, mu, P, 1e-12, 50)
            out[f"newton_after_{k0}_sweeps"] = {"residual_before": float(r0), "iterations": int(it), "residual_after": float(r)}
        return out

    res = []
    hx = np.array([0.03, 0.03, 0.02])
    bodies = [FreeBody(f"b{i}", 0.2, box_inertia(0.2, hx), np.eye(3), [0.002 * i, 0, hx[2] * (2 * i + 1)],
                       geoms=[Geom("box", hx, material="w")]) for i in range(3)]
    W = RigidWorld(static=[Geom("plane", material="t")], bodies=bodies, materials=Materials({("t", "w"): (0.5, 0.0), ("w", "w"): (0.5, 0.0)}))
    for _ in range(50):
        W.commit(W.step(h=1e-3))
    res.append(study(W, "3 stacked boxes at rest (12 contacts)"))
    R = _robot(static=[], self_collision=True)
    tz = _lowest(R) - 0.03
    W = R.enable_contact(static=[Geom("plane", p=[0, 0, tz], material="table")], materials=Materials({("table", "arm"): (0.4, 0.5)}))
    for k in range(800):
        M, hb = R.dyn.terms(R.z, R.zd)
        z1, zd1 = R.advance(np.zeros(8), M, hb)
        hit = R.pending.contacts and any(c["P"][0] > 0 for c in R.pending.contacts)
        R.commit(z1, zd1, np.zeros(8))
        if hit:
            break
    res.append(study(W, "arm impact on the table (finger box, two nearly redundant points, e = 0.5)"))
    return {"rows": res}


# ----------------------------------------------------------------------------- FEM coupling + rigid contact
def _fem_sim(**kw):
    sys.path.insert(0, str(ROOT / "examples"))
    sys.path.insert(0, str(ROOT / "examples" / "linear_fem"))
    import _common as C
    import linear_fem as lf
    from src.grasp.dynamic_grasp import DynamicArmGraspSim

    args = C.argument_parser("linear_fem", lf.MATERIALS, "rubber", "x").parse_args(["--rom", "--no-adaptive"])
    s = C.grasp_settings(args, lf.BASE_FORCE["rubber"])
    s.idle_s, s.approach_s, s.lift_height, s.lift_speed, s.hold_s, s.release_s = 0.0, 1.0, 0.02, 0.02, 0.6, 0.0
    sim = DynamicArmGraspSim(lf.make_physics(args), s, **kw)
    C.apply_contact_options(sim, args)
    return sim


def fem_split() -> dict:
    """The short grasp of the reduced rubber cylinder (CMS-POD, the Phase 2 test grasp: squeeze to 16 N, lift 20 mm,
    hold 0.6 s): (A) without rigid contact, (B) with it (table, self-collision, joint limits; nothing active: must be
    identical to A bit for bit), (C) with the upper or lower limit of the joint that moves most in the lift placed at
    the middle of its lift motion (a test device): the limit becomes active while the FEM pads hold the object, the
    joint stops there and the controller pushes into it; the FEM contact stays in the staggered interface iteration,
    the limit in the Moreau-Jean step with the interface tangent in W."""
    from src.grasp.dynamic_grasp import dynamic_summary

    def run(sim):
        t0 = time.perf_counter()
        while not sim.done and sim.t < 12.0:
            sim.step()
        return sim, time.perf_counter() - t0

    A, wa = run(_fem_sim())
    B, wb = run(_fem_sim(rigid_contact=True))
    DA, DB = A.dyn_arrays(), B.dyn_arrays()
    same = all(np.array_equal(DA[k], DB[k]) for k in ("z", "zd", "tau", "W", "M", "iters", "P_arm", "P_obj"))
    same_obj = np.array_equal(A.physics.z, B.physics.z)
    ph = np.asarray(A.log["phase"])
    zl = DA["z"][ph == "lift"]
    dq = zl[-1, :7] - zl[0, :7]
    j = int(np.argmax(np.abs(dq)))
    mid = 0.5 * (zl[0, j] + zl[-1, j])
    Cs = _fem_sim(rigid_contact=True)
    t0 = time.perf_counter()
    while not Cs.done and Cs.phase != "lift":
        Cs.step()
    k_lift = len(Cs.dlog["t"])
    Wc = Cs.robot.world
    if dq[j] > 0:
        Wc.limits[1][j] = mid
    else:
        Wc.limits[0][j] = mid
    while not Cs.done and Cs.t < 12.0:
        Cs.step()
    wc = time.perf_counter() - t0
    DC = Cs.dyn_arrays()
    sC = dynamic_summary(Cs, DC)
    zc = DC["z"][k_lift:, j]
    pen = float(np.max((zc - mid) * np.sign(dq[j])))
    L = {k: np.asarray(v) for k, v in Cs.rc_log.items()}
    act = L["n_active"] > 0
    lt = L["limit_torque"][act, j] if act.any() else np.zeros(1)
    phC = np.asarray(Cs.log["phase"])
    held = phC == "hold"
    grip_err = float(np.abs(np.asarray(Cs.log["grip"])[held] / Cs.settings.force_target - 1.0).max()) if "grip" in Cs.log and held.any() else None
    sA = dynamic_summary(A, DA)
    return {"A_vs_B_bit_identical_arm_and_interface": bool(same), "A_vs_B_object_state_identical": bool(same_obj),
            "B_rigid_contact": dynamic_summary(B, DB).get("rigid_contact"),
            "limited_joint": j + 1, "limit_value_rad": mid, "lift_motion_of_joint_rad": float(dq[j]),
            "C": {"success": bool(Cs.success()), "message": Cs.message, "failed": Cs.failed,
                  "steps_limit_active": int(act.sum()), "limit_overshoot_rad": pen,
                  "limit_torque_Nm_range": [float(lt.min()), float(lt.max())],
                  "interface_iterations_mean": sC["interface_iterations_mean"],
                  "interface_iterations_max": sC["interface_iterations_max"],
                  "work_mismatch_total_rel": sC["work_mismatch_total_rel"],
                  "interface_force_mismatch_max_N": sC["interface_force_mismatch_max_N"],
                  "lift_height_mm": 1e3 * Cs.lift_height(), "rigid_contact": sC.get("rigid_contact"),
                  "grip_force_end_N": float(Cs.grip_force())},
            "A": {"success": bool(A.success()), "interface_iterations_mean": sA["interface_iterations_mean"],
                  "work_mismatch_total_rel": sA["work_mismatch_total_rel"], "lift_height_mm": 1e3 * A.lift_height(),
                  "grip_force_end_N": float(A.grip_force())},
            "wall_s_loaded_or_not": [wa, wb, wc]}


CHECKS = {"incline": incline, "rolling": rolling, "bounce": bounce, "stack": stack, "limit": limit, "table": table, "self": self_collision,
          "cup": cup, "convergence": convergence, "fem_split": fem_split, "cradle": cradle}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checks", nargs="*", default=list(CHECKS))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "panda_dynamics" / "phase3")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.checks:
        t0 = time.perf_counter()
        r = CHECKS[name]()
        r["wall_s"] = time.perf_counter() - t0
        (a.out / f"validate_{name}.json").write_text(json.dumps(r, indent=1, default=float))
        print(f"{name}: {json.dumps(r, default=float)[:1500]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
