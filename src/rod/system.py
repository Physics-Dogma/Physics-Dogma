"""Several discrete elastic rods in one implicit Euler step (Python reference of the native engine ``cpp/rod``).

Time stepping (Bergou et al. 2010; Jawed et al. 2018): implicit (backward) Euler on all degrees of freedom,

    R(q1) = M (q1 - q0 - dt v0) / dt^2 + dE/dq(q1) - F_g - F_drag(v1) - F_contact(q1, v1) = 0,   v1 = (q1 - q0) / dt,

solved by Newton's method on the free degrees of freedom (prescribed ones: clamps) to the tolerance
``|R|_inf <= rtol * scale`` (``scale`` the largest single force term of the residual at that iteration: weight,
inertia, elastic, drag, contact), with a backtracking line search on ``|R|_2`` (Armijo condition, the Newton direction
is a descent direction of ``|R|^2``). The reference frames are time-parallel transported from the start of the step to
every Newton iterate (Bergou 2010, Sec. 4.2). The mass matrix is lumped: node ``i`` carries ``rho A`` times its Voronoi
length, the twist of edge ``j`` the rotary inertia ``rho A r^2 / 2`` times its length. A step that does not converge in
``max_iter`` iterations is cut in halves (``max_cut`` times, the clamp and body poses interpolated); if it still does
not converge, :class:`RodStepError` is raised: an unconverged step is never accepted.

Implicit Euler damps oscillations with ``omega dt`` near or above 1 (amplitude factor ``(1 + omega^2 dt^2)^(-1/2)`` per
step): this numerical dissipation is a property of the integrator (Bergou 2010 use it for the same reason: stiff
stretching), measured in ``examples/thread/validate_energy.py``. There is no other damping: no material damping, no
artificial velocity damping.

Clamps (``Clamp``): the first two nodes and the first twist of a rod follow a rigid body (positions from the body pose,
the material director ``m1`` of the first edge equal to the body's direction ``m1_local``). The force of the rod on the
clamp is minus the residual at the clamped degrees of freedom (the reaction), returned as a wrench.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import der as D
from . import forces as Fo


class RodStepError(RuntimeError):
    pass


@dataclass
class RodParams:
    """Material and section of one rod (SI units). ``E``: Young's modulus, ``G``: shear modulus, ``radius``, ``rho``:
    density (or ``rho_line``: linear density, overrides ``rho``); ``EI``/``GJ``/``EA`` override the section formulas
    when given (e.g. a measured bending stiffness)."""

    radius: float
    E: float
    G: float
    rho: float = 0.0
    rho_line: float | None = None
    EI: float | None = None
    GJ: float | None = None
    EA: float | None = None

    def section(self) -> dict:
        r = self.radius
        A = np.pi * r * r
        I = np.pi * r ** 4 / 4.0
        rhoA = self.rho_line if self.rho_line is not None else self.rho * A
        return {"EA": self.EA if self.EA is not None else self.E * A, "EI": self.EI if self.EI is not None else self.E * I,
                "GJ": self.GJ if self.GJ is not None else self.G * 2.0 * I, "rhoA": rhoA, "radius": r,
                "rot_inertia": rhoA * r * r / 2.0}


@dataclass
class Clamp:
    """Rod ``rod``'s nodes 0 and 1 at ``X_local`` (2, 3) in a rigid body's frame, its first material director along
    ``m1_local``; the body's pose moves from ``(R0, p0)`` to ``(R, p)`` over a step (``set_pose``)."""

    rod: int
    X_local: np.ndarray
    m1_local: np.ndarray
    R: np.ndarray
    p: np.ndarray
    R0: np.ndarray | None = None
    p0: np.ndarray | None = None
    ref: np.ndarray | None = None      # reference point of the reaction moment (default p)
    end: int = 0                       # 0: nodes 0, 1 and twist 0; 1: the last two nodes and the last twist

    def __post_init__(self) -> None:
        self.X_local = np.asarray(self.X_local, float).reshape(2, 3)
        self.m1_local = np.asarray(self.m1_local, float)
        self.R, self.p = np.asarray(self.R, float).copy(), np.asarray(self.p, float).copy()
        if self.R0 is None:
            self.R0, self.p0 = self.R.copy(), self.p.copy()

    def set_pose(self, R, p) -> None:
        self.R, self.p = np.asarray(R, float).copy(), np.asarray(p, float).copy()

    def commit(self) -> None:
        self.R0, self.p0 = self.R.copy(), self.p.copy()


@dataclass
class NewtonSettings:
    rtol: float = 1e-10
    max_iter: int = 30
    max_cut: int = 4
    ls_max: int = 12
    min_cut: int = 0       # every step split into 2^min_cut substeps (a smaller rod time step inside the caller's step)


def _so3_log(R):
    c = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    th = np.arccos(c)
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w if th < 1e-9 else w * th / np.sin(th)


def _so3_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-15:
        return np.eye(3)
    k = w / th
    K = D.cross_mat(k)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * K @ K


def interp_pose(R0, p0, R1, p1, s):
    return R0 @ _so3_exp(s * _so3_log(R0.T @ R1)), (1.0 - s) * p0 + s * p1


class RodSystem:
    """Rods, clamps, rigid bodies; one implicit Euler step per :meth:`step` (see the module docstring).

    ``rods``: list of ``(nodes (n+1, 3), RodParams, d1_first (3,), rest)``; ``rest``: None (straight, no natural
    curvature or twist, rest lengths of the given nodes) or ``(x_rest (n+1, 3), d1_rest (3,))`` (natural curvature and
    twist of that rest polyline, :func:`src.rod.der.natural_strains`; rest lengths too)."""

    def __init__(self, rods, *, gravity=(0.0, 0.0, -9.80665), air=None, contact: Fo.ContactParams | None = None,
                 newton: NewtonSettings | None = None) -> None:
        self.gravity = np.asarray(gravity, float)
        self.air = air                      # None or (rho_air, mu_air)
        self.cp = contact or Fo.ContactParams()
        self.ns = newton or NewtonSettings()
        self.rods = []
        off = 0
        for nodes, par, d1_first, rest in rods:
            x = np.asarray(nodes, float)
            n_e = len(x) - 1
            sec = par.section()
            if rest is None:
                xr, d1r = x, d1_first
                kbar, mbar = np.zeros((n_e, 2)), np.zeros(n_e)
                l_bar = np.linalg.norm(np.diff(x, axis=0), axis=1)
            else:
                xr, d1r = np.asarray(rest[0], float), np.asarray(rest[1], float)
                kbar, mbar, _ = D.natural_strains(xr, d1r)
                l_bar = np.linalg.norm(np.diff(xr, axis=0), axis=1)
            l_vor = np.zeros(n_e)
            l_vor[1:] = 0.5 * (l_bar[:-1] + l_bar[1:])
            node_len = np.zeros(n_e + 1)
            node_len[:-1] += 0.5 * l_bar
            node_len[1:] += 0.5 * l_bar
            mass = np.zeros(4 * n_e + 3)
            for i in range(n_e + 1):
                mass[4 * i:4 * i + 3] = sec["rhoA"] * node_len[i]
            for j in range(n_e):
                mass[4 * j + 3] = sec["rot_inertia"] * l_bar[j]
            rod = dict(n_e=n_e, off=off, ndof=4 * n_e + 3, l_bar=l_bar, l_vor=l_vor, node_len=node_len, kbar=kbar,
                       mbar=mbar, mass=mass, **sec)
            self.rods.append(rod)
            off += rod["ndof"]
        self.ndof = off
        self.q = np.zeros(off)
        self.v = np.zeros(off)
        self.a = np.zeros(off)        # acceleration of the last step (only the Newton initial guess uses it)
        self.mass = np.concatenate([r["mass"] for r in self.rods])
        self.d1, self.tang, self.ref = [], [], []
        for (nodes, par, d1_first, rest), rod in zip(rods, self.rods):
            x = np.asarray(nodes, float)
            for i in range(rod["n_e"] + 1):
                self.q[rod["off"] + 4 * i:rod["off"] + 4 * i + 3] = x[i]
            t = D.tangents(x)
            d1 = np.empty_like(t)
            d = np.asarray(d1_first, float)
            d = d - np.dot(d, t[0]) * t[0]
            d1[0] = d / np.linalg.norm(d)
            for j in range(1, len(t)):
                u = D.parallel_transport(d1[j - 1], t[j - 1], t[j])
                u = u - np.dot(u, t[j]) * t[j]
                d1[j] = u / np.linalg.norm(u)
            self.d1.append(d1)
            self.tang.append(t)
            self.ref.append(D.reference_twist(d1, t, np.zeros(len(t))))
        self.bodies: list[Fo.RigidBox] = []
        self.clamps: list[Clamp] = []
        self.fixed = np.zeros(off, bool)
        self.t = 0.0
        self.last = {}

    # ------------------------------------------------------------ helpers
    def x_of(self, k, q=None) -> np.ndarray:
        q = self.q if q is None else q
        r = self.rods[k]
        return np.stack([q[r["off"] + 4 * i:r["off"] + 4 * i + 3] for i in range(r["n_e"] + 1)])

    def theta_of(self, k, q=None) -> np.ndarray:
        q = self.q if q is None else q
        r = self.rods[k]
        return np.array([q[r["off"] + 4 * j + 3] for j in range(r["n_e"])])

    def add_body(self, box: Fo.RigidBox) -> int:
        self.bodies.append(box)
        return len(self.bodies) - 1

    def add_clamp(self, cl: Clamp) -> int:
        self.clamps.append(cl)
        b = self.clamp_base(cl)
        self.fixed[b:b + 7] = True
        return len(self.clamps) - 1

    def set_all_clamp_poses(self, R, p) -> None:
        """Every clamp to the same body pose (the hair tress: all roots in one clamp)."""
        for cl in self.clamps:
            cl.set_pose(R, p)

    def clamp_base(self, cl) -> int:
        r = self.rods[cl.rod]
        return r["off"] + (0 if cl.end == 0 else 4 * (r["n_e"] - 1))

    def get_state(self) -> dict:
        return {"q": self.q.copy(), "v": self.v.copy(), "a": self.a.copy(), "d1": [a.copy() for a in self.d1], "tang": [a.copy() for a in self.tang],
                "ref": [a.copy() for a in self.ref], "t": self.t,
                "bodies": [(b.c0.copy(), b.R0.copy(), b.c.copy(), b.R.copy()) for b in self.bodies],
                "clamps": [(c.R0.copy(), c.p0.copy(), c.R.copy(), c.p.copy()) for c in self.clamps]}

    def set_state(self, s: dict) -> None:
        self.q, self.v, self.a = s["q"].copy(), s["v"].copy(), s["a"].copy()
        self.d1 = [a.copy() for a in s["d1"]]
        self.tang = [a.copy() for a in s["tang"]]
        self.ref = [a.copy() for a in s["ref"]]
        self.t = s["t"]
        for b, (c0, R0, c, R) in zip(self.bodies, s["bodies"]):
            b.c0, b.R0, b.c, b.R = c0.copy(), R0.copy(), c.copy(), R.copy()
        for cl, (R0, p0, R, p) in zip(self.clamps, s["clamps"]):
            cl.R0, cl.p0, cl.R, cl.p = R0.copy(), p0.copy(), R.copy(), p.copy()

    def set_qv(self, q, v) -> None:
        """Overwrite positions and velocities (setup only: the frames are the current ones)."""
        self.q, self.v = np.asarray(q, float).copy(), np.asarray(v, float).copy()
        self.a = np.zeros_like(self.q)

    def sync_frames(self) -> None:
        pass

    # ------------------------------------------------------------ frames of a configuration
    def frames(self, q):
        out = []
        for k, r in enumerate(self.rods):
            x = self.x_of(k, q)
            t = D.tangents(x)
            d1 = D.transport_frames(self.d1[k], self.tang[k], t)
            ref = D.reference_twist(d1, t, self.ref[k])
            m1, m2 = D.material_frames(d1, t, self.theta_of(k, q))
            out.append((x, t, d1, ref, m1, m2))
        return out

    def clamp_targets(self, s_frac: float):
        """Prescribed values of the clamped DOFs at the fraction ``s_frac`` of the step (interpolated poses)."""
        vals = {}
        for cl in self.clamps:
            R, p = interp_pose(cl.R0, cl.p0, cl.R, cl.p, s_frac)
            r = self.rods[cl.rod]
            off = self.clamp_base(cl)
            je = 0 if cl.end == 0 else r["n_e"] - 1
            x0, x1 = p + R @ cl.X_local[0], p + R @ cl.X_local[1]
            t0 = (x1 - x0) / np.linalg.norm(x1 - x0)
            d1 = D.parallel_transport(self.d1[cl.rod][je], self.tang[cl.rod][je], t0)
            d1 = d1 - np.dot(d1, t0) * t0
            d1 /= np.linalg.norm(d1)
            m1 = R @ cl.m1_local
            m1 = m1 - np.dot(m1, t0) * t0
            m1 /= np.linalg.norm(m1)
            th_old = self.q[off + 3]
            th = D.signed_angle(d1, m1, t0)
            th += 2.0 * np.pi * np.round((th_old - th) / (2.0 * np.pi))
            for k in range(3):
                vals[off + k] = x0[k]
                vals[off + 4 + k] = x1[k]
            vals[off + 3] = th
        return vals

    # ------------------------------------------------------------ residual and Newton matrix
    def residual(self, q, q0, v0, dt, *, jacobian: bool = True, bodies_at=None):
        n = self.ndof
        Rv = self.mass * (q - q0 - dt * v0) / (dt * dt)
        scale = np.abs(Rv).copy()
        rows, cols, vals = [], [], []

        def add_block(idx, H):
            if jacobian:
                ii, jj = np.meshgrid(idx, idx, indexing="ij")
                rows.append(ii.ravel())
                cols.append(jj.ravel())
                vals.append(H.ravel())

        if jacobian:
            rows.append(np.arange(n))
            cols.append(np.arange(n))
            vals.append(self.mass / (dt * dt))
        fr = self.frames(q)
        vel = (q - q0) / dt
        body_F = [np.zeros(3) for _ in self.bodies]
        body_T = [np.zeros(3) for _ in self.bodies]
        body_pts = [[] for _ in self.bodies]      # (dof idx (6,), weights, Kp) for the condensed tangent
        stats = {"pen_max": 0.0, "n_contact": 0, "pen_rr": 0.0, "n_rr": 0}
        dxs = q - q0
        work = {"W_drag": 0.0, "W_body_n": 0.0, "W_body_f": 0.0, "W_rr_n": 0.0, "W_rr_f": 0.0, "W_body_n_rel": 0.0, "W_body_f_rel": 0.0}
        K1, K2 = self.cp.K1, self.cp.K2
        for k, r in enumerate(self.rods):
            off, n_e = r["off"], r["n_e"]
            x, t, d1, ref, m1, m2 = fr[k]
            th = self.theta_of(k, q)
            # gravity
            for i in range(n_e + 1):
                fg = r["rhoA"] * r["node_len"][i] * self.gravity
                Rv[off + 4 * i:off + 4 * i + 3] -= fg
                scale[off + 4 * i:off + 4 * i + 3] = np.maximum(scale[off + 4 * i:off + 4 * i + 3], np.abs(fg))
            # stretching
            for j in range(n_e):
                G, H, _ = D.grad_hess_stretch(x[j], x[j + 1], r["l_bar"][j], r["EA"])
                idx = np.r_[off + 4 * j:off + 4 * j + 3, off + 4 * j + 4:off + 4 * j + 7]
                Rv[idx] += G
                scale[idx] = np.maximum(scale[idx], np.abs(G))
                add_block(idx, H)
            # bending and twisting
            for i in range(1, n_e):
                idx = np.arange(off + 4 * (i - 1), off + 4 * (i - 1) + 11)
                G, H, _ = D.grad_hess_bend(x[i - 1], x[i], x[i + 1], m1[i - 1], m2[i - 1], m1[i], m2[i], r["kbar"][i],
                                           r["l_vor"][i], r["EI"])
                G2, H2, _ = D.grad_hess_twist(x[i - 1], x[i], x[i + 1], th[i - 1], th[i], ref[i], r["mbar"][i],
                                              r["l_vor"][i], r["GJ"])
                Rv[idx] += G + G2
                scale[idx] = np.maximum(scale[idx], np.maximum(np.abs(G), np.abs(G2)))
                add_block(idx, H + H2)
            # air drag
            if self.air is not None:
                rho_a, mu_a = self.air
                for i in range(n_e + 1):
                    if i == 0:
                        tn = t[0]
                    elif i == n_e:
                        tn = t[-1]
                    else:
                        tn = t[i - 1] + t[i]
                        tn = tn / np.linalg.norm(tn)
                    idx = np.arange(off + 4 * i, off + 4 * i + 3)
                    f, K = Fo.drag_node(vel[idx], tn, r["node_len"][i], 2.0 * r["radius"], rho_a, mu_a)
                    work["W_drag"] += float(f @ dxs[idx])
                    Rv[idx] -= f
                    scale[idx] = np.maximum(scale[idx], np.abs(f))
                    add_block(idx, K / dt)
            # rigid bodies (line penalty, quadrature)
            nq = self.cp.n_quad
            for b, box in enumerate(self.bodies):
                if not box.active:
                    continue
                cb, Rb = (box.c, box.R) if bodies_at is None else bodies_at[b]
                vb = (cb - box.c0) / dt
                wb = _so3_log(Rb @ box.R0.T) / dt
                for j in range(n_e):
                    xm = 0.5 * (x[j] + x[j + 1])
                    hl = 0.5 * np.linalg.norm(x[j + 1] - x[j])
                    dm = Fo.sdf_world(box, xm, cb, Rb)[0]
                    if dm - hl > r["radius"] + 20.0 / K1:
                        continue
                    wl = r["l_bar"][j] / nq
                    idx = np.r_[off + 4 * j:off + 4 * j + 3, off + 4 * j + 4:off + 4 * j + 7]
                    for a in range(nq + 1):        # composite trapezoidal rule: the nodes are quadrature points (rod ends)
                        s = a / nq
                        w = wl * (0.5 if a in (0, nq) else 1.0)
                        xp = (1.0 - s) * x[j] + s * x[j + 1]
                        d, nrm, Hd = Fo.sdf_world(box, xp, cb, Rb)
                        delta = r["radius"] - d
                        if K1 * delta < -20.0:
                            continue
                        spv, sig = Fo.softplus(K1, delta)
                        fn = w * box.k_line * spv * sig
                        f = fn * nrm
                        dsig = K1 * sig * (1.0 - sig)
                        Kn = w * box.k_line * ((sig * sig + spv * dsig) * np.outer(nrm, nrm) - spv * sig * Hd)
                        dfn_dx = -w * box.k_line * (sig * sig + spv * dsig) * nrm
                        vp = (1.0 - s) * vel[idx[:3]] + s * vel[idx[3:]]
                        vrel = vp - (vb + np.cross(wb, xp - cb))
                        Ff, Kf = Fo.friction(vrel, nrm, fn, dfn_dx, box.mu, 15.0 / box.nu if box.nu > 0 else K2, dt)
                        ftot = f + Ff
                        Kp = Kn + Kf
                        dxp = (1.0 - s) * dxs[idx[:3]] + s * dxs[idx[3:]]
                        work["W_body_n"] += float(f @ dxp)
                        work["W_body_f"] += float(Ff @ dxp)
                        dxr = dxp - dt * (vb + np.cross(wb, xp - cb))
                        work["W_body_n_rel"] += float(f @ dxr)
                        work["W_body_f_rel"] += float(Ff @ dxr)
                        Nw = np.array([1.0 - s, s])
                        Rv[idx[:3]] -= Nw[0] * ftot
                        Rv[idx[3:]] -= Nw[1] * ftot
                        scale[idx] = np.maximum(scale[idx], np.abs(np.concatenate([Nw[0] * ftot, Nw[1] * ftot])))
                        add_block(idx, np.kron(np.outer(Nw, Nw), Kp))
                        body_F[b] -= ftot
                        body_T[b] -= np.cross(xp - cb, ftot)
                        body_pts[b].append((idx, Nw, Kp))
                        stats["pen_max"] = max(stats["pen_max"], delta)
                        stats["n_contact"] += 1
        # rod-rod contact (IMC)
        if self.cp.k_rod > 0.0:
            for (ka, ja, kb, jb) in self.rod_pairs(fr):
                ra, rb = self.rods[ka], self.rods[kb]
                xa, xb = fr[ka][0], fr[kb][0]
                s0, t0, _, _ = Fo.closest_segments(xa[ja], xa[ja + 1], xb[jb], xb[jb + 1])
                d0 = np.linalg.norm(xa[ja] + s0 * (xa[ja + 1] - xa[ja]) - xb[jb] - t0 * (xb[jb + 1] - xb[jb]))
                if K1 * (ra["radius"] + rb["radius"] - d0) < -20.0:
                    continue
                Dd, g, Hd, s, tt, cw, nrm = Fo.segment_distance(xa[ja], xa[ja + 1], xb[jb], xb[jb + 1])
                delta = ra["radius"] + rb["radius"] - Dd
                if K1 * delta < -20.0:
                    continue
                spv, sig = Fo.softplus(K1, delta)
                kc = self.cp.k_rod
                fn = kc * spv * sig
                dsig = K1 * sig * (1.0 - sig)
                Fvec = fn * g
                Fn_only = Fvec.copy()
                Kn = kc * ((sig * sig + spv * dsig) * np.outer(g, g) - spv * sig * Hd)
                ia = np.r_[ra["off"] + 4 * ja:ra["off"] + 4 * ja + 3, ra["off"] + 4 * ja + 4:ra["off"] + 4 * ja + 7]
                ib = np.r_[rb["off"] + 4 * jb:rb["off"] + 4 * jb + 3, rb["off"] + 4 * jb + 4:rb["off"] + 4 * jb + 7]
                idx = np.r_[ia, ib]
                Kt = Kn.copy()
                if self.cp.mu_rod > 0.0:
                    vr = sum(cw[m] * vel[idx[3 * m:3 * m + 3]] for m in range(4))
                    dfn = -kc * (sig * sig + spv * dsig) * g          # d fn / d q (12,)
                    Ff, Kf3 = Fo.friction(vr, nrm, fn, np.zeros(3), self.cp.mu_rod, K2, dt)
                    # distribute: node m gets cw[m] Ff
                    for m in range(4):
                        Fvec[3 * m:3 * m + 3] += cw[m] * Ff
                    Kt += np.kron(np.outer(cw, cw), Kf3)
                    # friction magnitude through fn: dF_m/dq = cw[m] (-mu gamma vh) dfn^T
                    vT = vr - np.dot(vr, nrm) * nrm
                    u = np.linalg.norm(vT)
                    if u > 0.0:
                        gvh = np.tanh(0.5 * K2 * u) * vT / u
                        for m in range(4):
                            Kt[3 * m:3 * m + 3, :] -= cw[m] * (-self.cp.mu_rod) * np.outer(gvh, dfn)
                Rv[idx] -= Fvec
                work["W_rr_n"] += float(Fn_only @ dxs[idx])
                work["W_rr_f"] += float((Fvec - Fn_only) @ dxs[idx])
                scale[idx] = np.maximum(scale[idx], np.abs(Fvec))
                add_block(idx, Kt)
                stats["pen_rr"] = max(stats["pen_rr"], delta)
                stats["n_rr"] += 1
        J = None
        if jacobian:
            J = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()
        return Rv, J, scale, dict(body_F=body_F, body_T=body_T, body_pts=body_pts, stats=stats, frames=fr, work=work)

    def rod_pairs(self, fr):
        """Edge pairs within reach (all pairs tested; the native engine uses a grid)."""
        out = []
        reach = self.cp.reach + 20.0 / self.cp.K1
        segs = []
        for k, r in enumerate(self.rods):
            x = fr[k][0]
            for j in range(r["n_e"]):
                segs.append((k, j, x[j], x[j + 1], r["radius"]))
        for a in range(len(segs)):
            ka, ja, pa, qa, ra = segs[a]
            for b in range(a + 1, len(segs)):
                kb, jb, pb, qb, rb = segs[b]
                if ka == kb and abs(ja - jb) <= self.cp.self_skip:
                    continue
                lo_a, hi_a = np.minimum(pa, qa), np.maximum(pa, qa)
                lo_b, hi_b = np.minimum(pb, qb), np.maximum(pb, qb)
                m = ra + rb + reach
                if np.any(lo_a - m > hi_b) or np.any(lo_b - m > hi_a):
                    continue
                out.append((ka, ja, kb, jb))
        return out

    # ------------------------------------------------------------ one step
    def step(self, dt: float) -> dict:
        """One implicit Euler step of ``dt`` to the poses set on the bodies and clamps (cut in halves when Newton fails)."""
        s0 = self.get_state()
        for depth in range(self.ns.min_cut, self.ns.min_cut + self.ns.max_cut + 1):
            nsub = 2 ** depth
            ok = True
            infos = []
            self.set_state(s0)
            for k in range(nsub):
                fa, fb = k / nsub, (k + 1) / nsub
                info = self._substep(dt / nsub, fa, fb, s0)
                if info is None:
                    ok = False
                    break
                infos.append(info)
            if ok:
                for b in self.bodies:
                    b.commit()
                for c in self.clamps:
                    c.commit()
                out = infos[-1]
                out["iters"] = sum(i["iters"] for i in infos)
                for key in ("W_drag", "W_body_n", "W_body_f", "W_rr_n", "W_rr_f", "W_clamp", "W_body_n_rel", "W_body_f_rel"):
                    out[key] = sum(i[key] for i in infos)
                out["cuts"] = depth
                self.last = out
                return out
        self.set_state(s0)
        raise RodStepError(f"Newton did not converge at t = {self.t:.6f} s (dt {dt:g}, {self.ns.max_cut} cuts)")

    def _substep(self, dt, fa, fb, s0):
        """One implicit Euler step from the current state over the fraction ``[fa, fb]`` of the outer step."""
        # poses at the end of this substep (bodies keep their start pose of the outer step in s0)
        pose_b = []
        for b, (c0, R0, c1, R1) in zip(self.bodies, s0["bodies"]):
            Rb, cb = interp_pose(R0, c0, R1, c1, fb)
            Ra, ca = interp_pose(R0, c0, R1, c1, fa)
            b.c0, b.R0 = ca, Ra
            pose_b.append((cb, Rb))
        cl_end = []
        for cl, (R0, p0, R1, p1) in zip(self.clamps, s0["clamps"]):
            Ra, pa = interp_pose(R0, p0, R1, p1, fa)
            Rb, pb = interp_pose(R0, p0, R1, p1, fb)
            cl.R0, cl.p0, cl.R, cl.p = Ra, pa, Rb, pb
            cl_end.append((R1, p1))
        q0, v0 = self.q.copy(), self.v.copy()
        q = q0 + dt * v0 + dt * dt * self.a    # initial guess: constant-acceleration extrapolation of the last step
        tgt = self.clamp_targets(1.0)
        for i, val in tgt.items():
            q[i] = val
        free = ~self.fixed
        it = 0
        conv = False
        res_hist = []
        while it < self.ns.max_iter:
            R, J, scale, aux = self.residual(q, q0, v0, dt, bodies_at=pose_b)
            rn = np.max(np.abs(R[free])) if free.any() else 0.0
            tol = self.ns.rtol * np.max(scale[free]) if free.any() else 0.0
            tol += self.roundoff_floor(q, J, free)
            res_hist.append(rn)
            if rn <= tol:
                conv = True
                break
            Jf = J[free][:, free]
            dq = np.zeros(self.ndof)
            dq[free] = spla.spsolve(Jf.tocsc(), -R[free])
            r2 = np.linalg.norm(R[free])
            alpha = 1.0
            for _ in range(self.ns.ls_max):
                Rt = self.residual(q + alpha * dq, q0, v0, dt, jacobian=False, bodies_at=pose_b)[0]
                if np.linalg.norm(Rt[free]) <= (1.0 - 1e-4 * alpha) * r2:
                    break
                alpha *= 0.5
            q = q + alpha * dq
            it += 1
        # restore the outer poses of the bodies / clamps for the caller
        for b, (c0, R0, c1, R1), (cb, Rb) in zip(self.bodies, s0["bodies"], pose_b):
            b.c, b.R = cb, Rb
        if not conv:
            return None
        fr = aux["frames"]
        self.v = (q - q0) / dt
        self.a = (self.v - v0) / dt
        self.q = q
        for k in range(len(self.rods)):
            _, t, d1, ref, _, _ = fr[k]
            self.d1[k], self.tang[k], self.ref[k] = d1, t, ref
        self.t += dt
        for b, (cb, Rb) in zip(self.bodies, pose_b):
            b.c0, b.R0 = cb, Rb
        for cl in self.clamps:
            cl.R0, cl.p0 = cl.R.copy(), cl.p.copy()
        # reactions at the clamps: the force of the rod on the clamp is -R at the clamped DOFs
        clamp_w = []
        for cl in self.clamps:
            off = self.clamp_base(cl)
            x0, x1 = q[off:off + 3], q[off + 4:off + 7]
            f0, f1, mth = -R[off:off + 3], -R[off + 4:off + 7], -R[off + 3]
            t0 = (x1 - x0) / np.linalg.norm(x1 - x0)
            ref = cl.p if cl.ref is None else cl.ref
            clamp_w.append((f0 + f1, np.cross(x0 - ref, f0) + np.cross(x1 - ref, f1) + mth * t0))
        W_clamp = float(np.sum(R[self.fixed] * (q - q0)[self.fixed]))
        info = {"iters": it, "residual": res_hist[-1], "W_clamp": W_clamp, **aux["work"], "res_hist": res_hist, "body_F": aux["body_F"], "body_T": aux["body_T"],
                "clamp_wrench": clamp_w, "stats": aux["stats"], "J": J, "body_pts": aux["body_pts"], "free": free, "dt": dt}
        return info

    def roundoff_floor(self, q, J, free) -> float:
        """Round-off level of the residual: a position known to ``eps |x|`` moves the residual by ``J_ii eps |x|``; the
        tolerance is never set below ``4 eps max(J_ii) max|x|`` (free DOFs)."""
        if not free.any():
            return 0.0
        pos = np.ones(self.ndof, bool)
        for r in self.rods:
            pos[r["off"] + 3:r["off"] + r["ndof"]:4] = False
        xmax = float(np.max(np.abs(q[pos])))
        return 4.0 * np.finfo(float).eps * float(np.max(np.abs(J.diagonal()[free]))) * xmax

    # ------------------------------------------------------------ condensed stiffness of the bodies
    def condensed_stiffness(self, bodies, info=None) -> np.ndarray:
        """``S = -dF/dc`` (3 nb, 3 nb): change of the rods' contact force on the listed bodies with a translation of
        those bodies at the end of the last step, the rods' free DOFs re-equilibrated (their Newton matrix)."""
        info = info or self.last
        J, free, pts = info["J"], info["free"], info["body_pts"]
        nb = len(bodies)
        S = np.zeros((3 * nb, 3 * nb))
        Jf = J[free][:, free].tocsc()
        lu = spla.splu(Jf)
        fidx = -np.ones(self.ndof, int)
        fidx[free] = np.arange(free.sum())
        for bi, b in enumerate(bodies):
            for k in range(3):
                # dR/dc_b,k = -sum N^T Kp e_k
                dR = np.zeros(self.ndof)
                for idx, Nw, Kp in pts[b]:
                    col = Kp[:, k]
                    dR[idx[:3]] -= Nw[0] * col
                    dR[idx[3:]] -= Nw[1] * col
                dq = np.zeros(self.ndof)
                dq[free] = lu.solve(-dR[free])
                for bj, b2 in enumerate(bodies):
                    dF = np.zeros(3)
                    for idx, Nw, Kp in pts[b2]:
                        dxp = Nw[0] * dq[idx[:3]] + Nw[1] * dq[idx[3:]]
                        if b2 == b:
                            dxp = dxp - np.eye(3)[k]
                        dF += Kp @ dxp             # F_body = -sum f, df = -Kp dx_rel  ->  dF = +Kp dx_rel
                    S[3 * bj:3 * bj + 3, 3 * bi + k] = -dF
        return S

    # ------------------------------------------------------------ energy
    def energies(self) -> dict:
        """Kinetic, gravitational and elastic energy of the current state."""
        Ek = 0.5 * float(np.sum(self.mass * self.v * self.v))
        Eg, Ee = 0.0, 0.0
        for k, r in enumerate(self.rods):
            x = self.x_of(k)
            Eg -= float(np.sum(r["rhoA"] * r["node_len"][:, None] * x * self.gravity[None, :]))
            rest = dict(l_bar=r["l_bar"], EA=r["EA"], kbar=r["kbar"], l_vor=r["l_vor"], EI=r["EI"], mbar=r["mbar"], GJ=r["GJ"])
            Ee += D.elastic_energy_rod(x, self.theta_of(k), self.d1[k], self.tang[k], self.ref[k], rest)
        return {"kinetic": Ek, "gravity": Eg, "elastic": Ee, "total": Ek + Eg + Ee}
