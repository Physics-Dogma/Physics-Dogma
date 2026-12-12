"""Floating-base articulated rigid-body dynamics (the Franka Panda on a free base): our own implementation.

The fixed-base algorithms of :mod:`src.robot.dynamics` extended to a kinematic tree whose root (the base body,
``link0`` of the Panda plus an optional rigid base payload such as the servicer the arm is mounted on) is free in
space, with the base treated as a 6-DOF joint (R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer 2008,
"RBDA", chapter 9 "Dynamics of floating-base systems"):

* floating-base inverse dynamics: RNEA with the base as body 0 (RBDA Table 5.1 with the base acceleration as an
  input; given base and joint accelerations -> base wrench and joint forces), :func:`fb_rnea`;
* the hybrid inverse dynamics of the unactuated base (RBDA ch. 9: given the joint accelerations and the external
  base wrench -> base acceleration ``a_0 = -(I_0^c)^-1 p_0^c`` and joint forces), :func:`fb_rnea_free`;
* the (6+n) x (6+n) joint-space inertia matrix by the CRBA with the base as a 6-DOF joint (RBDA ch. 9,
  ``H = [[I_0^c, F^T], [F, H_joints]]``), :func:`fb_crba`;
* forward dynamics by the floating-base articulated-body algorithm (RBDA ch. 9, the ABA of Table 7.1 with the
  articulated inertia of the base solved for ``a_0 = -(I_0^A)^-1 p_0^A``), :func:`fb_aba`, and by CRBA + Cholesky.

Conventions (as :mod:`src.robot.dynamics`, RBDA chapter 2). Spatial motion ``[omega; v]`` and force ``[n; f]``
vectors are in body coordinates. The base state is its pose ``(R, p)`` (``R``: base -> world rotation, ``p``: world
position of the base frame origin, the frame of ``link0``) and its spatial velocity ``V = [omega_b; v_b]`` in base
coordinates (``omega_b = R^T omega_world``, ``v_b = R^T pdot`` = velocity of the base origin in base axes; the body
twist, ``d/dt (R, p) = (R omega_b~, R v_b)``). The generalised velocity is ``nu = [V; zd]`` (6 + n), the joint
coordinates ``z`` are those of :class:`~src.robot.dynamics.ArticulatedBody` (``q = G z``, fixed bodies merged).
Since ``d/dt V`` (base coordinates) equals the spatial acceleration of the base in base coordinates (``V x V = 0``),
``nudot = [a_b; zdd]`` with ``a_b`` the base spatial acceleration. Gravity enters as the fictitious base
acceleration ``-[0; R^T g]`` (RBDA ch. 5).

Equations of motion (z coordinates, ``G_f = blockdiag(1_6, G)``)

    M(x) nudot + h(x, nu) + D nu = [0; tau],     M = G_f^T (H(q) + blockdiag(0_6, diag(armature))) G_f,
                                                 h = G_f^T (C nu + g - sum_b J_b^T w_b - J_0^T w_0),

``D = blockdiag(0_6, G^T diag(damping) G)``. ``w_b`` (n_tree, 6): body-frame spatial forces on the tree bodies (as
the fixed-base code), ``w_0`` (6,): a spatial force on the base body in base coordinates (``[moment about the base
origin; force]``, e.g. thrusters of a servicer). The armature (reflected rotor inertia) is the joint-space diagonal of
the fixed-base model (as MuJoCo); it does not depend on the base motion, so the base rows of ``M`` and with them the
conserved momentum are those of the rigid bodies alone (the rotors' own spin momentum is not modelled).

:mod:`src.robot.floating_base_kernels` is the compiled (numba) path of ``(M, h)``; this module is the reference.
``tests/test_floating_base.py`` checks both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import (G_STD, TreeModel, _composite, body_poses, crf, crm, finger_coupling, panda_tree,
                       spatial_inertia, transforms, xform, skew)
from .mjcf import quat_to_R


# ----------------------------------------------------------------------------- SO(3), SE(3), quaternions
def so3_exp(phi) -> np.ndarray:
    """Rotation matrix ``exp(phi~)`` (Rodrigues; Taylor series of the coefficients below 1e-3 rad)."""
    phi = np.asarray(phi, float)
    t2 = float(phi @ phi)
    W = skew(phi)
    if t2 < 1e-6:
        A = 1.0 - t2 / 6.0 + t2 * t2 / 120.0
        B = 0.5 - t2 / 24.0 + t2 * t2 / 720.0
    else:
        t = np.sqrt(t2)
        A, B = np.sin(t) / t, (1.0 - np.cos(t)) / t2
    return np.eye(3) + A * W + B * (W @ W)


def so3_left_jacobian(phi) -> np.ndarray:
    """``V(phi) = I + (1 - cos t)/t^2 phi~ + (t - sin t)/t^3 phi~^2`` (translation part of the SE(3) exponential)."""
    phi = np.asarray(phi, float)
    t2 = float(phi @ phi)
    W = skew(phi)
    if t2 < 1e-6:
        B = 0.5 - t2 / 24.0 + t2 * t2 / 720.0
        C = 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0
    else:
        t = np.sqrt(t2)
        B, C = (1.0 - np.cos(t)) / t2, (t - np.sin(t)) / (t2 * t)
    return np.eye(3) + B * W + C * (W @ W)


def se3_exp_update(R, p, V, dt) -> tuple[np.ndarray, np.ndarray]:
    """Pose after moving for ``dt`` with the constant body twist ``V = [omega_b; v_b]``: ``T exp(dt V^)``,
    ``R1 = R exp(dt omega_b~)``, ``p1 = p + R V(dt omega_b) dt v_b`` (exact flow of ``Tdot = T V^``)."""
    phi, rho = dt * V[:3], dt * V[3:]
    return R @ so3_exp(phi), p + R @ (so3_left_jacobian(phi) @ rho)


def R_to_quat(R) -> np.ndarray:
    """Unit quaternion ``(w, x, y, z)`` of a rotation matrix (Shepperd's method), ``w >= 0``."""
    R = np.asarray(R, float)
    tr = np.trace(R)
    d = np.array([tr, R[0, 0], R[1, 1], R[2, 2]])
    k = int(np.argmax(d))
    if k == 0:
        s = 2.0 * np.sqrt(1.0 + tr)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif k == 1:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif k == 2:
        s = 2.0 * np.sqrt(1.0 - R[0, 0] + R[1, 1] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 - R[0, 0] - R[1, 1] + R[2, 2])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q if q[0] >= 0 else -q


def quat_rate(qt, omega_b) -> np.ndarray:
    """``qdot = 1/2 q (x) (0, omega_b)`` (body angular velocity)."""
    w, x, y, z = qt
    a, b, c = omega_b
    return 0.5 * np.array([-x * a - y * b - z * c, w * a + y * c - z * b, w * b + z * a - x * c, w * c + x * b - y * a])


# ----------------------------------------------------------------------------- reference algorithms
def _g_base(model: TreeModel, R) -> np.ndarray:
    """Gravity in base coordinates."""
    return np.asarray(R, float).T @ model.gravity


def _forward(model, X, V0, qd, ag0, qdd):
    """Velocities and gravity-shifted accelerations of the tree bodies from the base ``V0`` / ``ag0``."""
    n = model.n
    v = np.zeros((n, 6))
    a = np.zeros((n, 6))
    for i in range(n):
        k = model.parent[i]
        vJ = model.S[i] * qd[i]
        vp, ap = (V0, ag0) if k < 0 else (v[k], a[k])
        v[i] = X[i] @ vp + vJ
        a[i] = X[i] @ ap + model.S[i] * qdd[i] + crm(v[i]) @ vJ
    return v, a


def fb_rnea(model: TreeModel, I0, R, q, V0, qd, a0, qdd, f_ext=None, f_base=None) -> tuple[np.ndarray, np.ndarray]:
    """Floating-base inverse dynamics (RNEA with the base as body 0, RBDA ch. 9): base spatial acceleration ``a0``
    (true, base coordinates) and joint accelerations ``qdd`` -> ``(f0, tau)``: ``f0`` the spatial force the base
    joint must apply to the base body (base coordinates, e.g. the support of a clamped base) and the joint forces
    ``tau`` (no armature, no damping). ``I0``: base spatial inertia (6, 6) at the base origin, ``R``: base -> world
    rotation (for gravity), ``f_ext`` (n, 6) / ``f_base`` (6,) external spatial forces in body coordinates."""
    n = model.n
    X = transforms(model, q)
    ag0 = np.asarray(a0, float).copy()
    ag0[3:] -= _g_base(model, R)
    v, a = _forward(model, X, np.asarray(V0, float), qd, ag0, qdd)
    f = np.zeros((n, 6))
    for i in range(n):
        f[i] = model.I6[i] @ a[i] + crf(v[i]) @ model.I6[i] @ v[i]
        if f_ext is not None:
            f[i] -= f_ext[i]
    f0 = I0 @ ag0 + crf(V0) @ I0 @ V0
    if f_base is not None:
        f0 = f0 - f_base
    tau = np.zeros(n)
    for i in range(n - 1, -1, -1):
        tau[i] = model.S[i] @ f[i]
        k = model.parent[i]
        if k >= 0:
            f[k] += X[i].T @ f[i]
        else:
            f0 = f0 + X[i].T @ f[i]
    return f0, tau


def _composite_inertias(model, X, I0):
    Ic = model.I6.copy()
    Ic0 = np.array(I0, float)
    for i in range(model.n - 1, -1, -1):
        k = model.parent[i]
        if k >= 0:
            Ic[k] += X[i].T @ Ic[i] @ X[i]
        else:
            Ic0 += X[i].T @ Ic[i] @ X[i]
    return Ic, Ic0


def fb_rnea_free(model: TreeModel, I0, R, q, V0, qd, qdd, f_ext=None, f_base=None) -> tuple[np.ndarray, np.ndarray]:
    """Hybrid inverse dynamics of an unactuated floating base (RBDA ch. 9): joint accelerations ``qdd`` and the
    external base force ``f_base`` given, the base is free -> ``(a0, tau)``. RNEA with zero gravity-shifted base
    acceleration gives the bias forces ``f_i'``; the base equation ``I_0^c a~_0 + p_0^c = 0`` gives ``a~_0``; the joint
    forces are ``tau_i = S_i^T (f_i' + I_i^c X_{i<-0} a~_0)``. ``a0`` is the true base acceleration ``a~_0 + [0; g_b]``."""
    n = model.n
    X = transforms(model, q)
    V0 = np.asarray(V0, float)
    v, a = _forward(model, X, V0, qd, np.zeros(6), qdd)
    f = np.zeros((n, 6))
    for i in range(n):
        f[i] = model.I6[i] @ a[i] + crf(v[i]) @ model.I6[i] @ v[i]
        if f_ext is not None:
            f[i] -= f_ext[i]
    p0 = crf(V0) @ I0 @ V0
    if f_base is not None:
        p0 = p0 - f_base
    for i in range(n - 1, -1, -1):
        k = model.parent[i]
        if k >= 0:
            f[k] += X[i].T @ f[i]
        else:
            p0 = p0 + X[i].T @ f[i]
    Ic, Ic0 = _composite_inertias(model, X, I0)
    ag0 = -np.linalg.solve(Ic0, p0)
    b = np.zeros((n, 6))
    tau = np.zeros(n)
    for i in range(n):
        k = model.parent[i]
        b[i] = X[i] @ (ag0 if k < 0 else b[k])
        tau[i] = model.S[i] @ (f[i] + Ic[i] @ b[i])
    a0 = ag0.copy()
    a0[3:] += _g_base(model, R)
    return a0, tau


def fb_crba(model: TreeModel, I0, q) -> np.ndarray:
    """(6+n) x (6+n) inertia matrix ``[[I_0^c, F^T], [F, H]]`` of the floating tree (no armature; RBDA ch. 9):
    composite inertias down to the base, ``F_i = (X_{i<-0})^T I_i^c S_i`` (base coordinates)."""
    n = model.n
    X = transforms(model, q)
    Ic, Ic0 = _composite_inertias(model, X, I0)
    H = np.zeros((6 + n, 6 + n))
    H[:6, :6] = 0.5 * (Ic0 + Ic0.T)       # symmetric exactly (the congruences X^T I X are symmetric up to round-off)
    for i in range(n):
        F = Ic[i] @ model.S[i]
        H[6 + i, 6 + i] = model.S[i] @ F
        j = i
        while True:
            F = X[j].T @ F
            j = model.parent[j]
            if j < 0:
                H[:6, 6 + i] = H[6 + i, :6] = F
                break
            H[6 + i, 6 + j] = H[6 + j, 6 + i] = F @ model.S[j]
    return H


def fb_aba(model: TreeModel, I0, R, q, V0, qd, tau, f_ext=None, f_base=None, *, armature: bool = True
           ) -> tuple[np.ndarray, np.ndarray]:
    """Forward dynamics of the floating tree by the articulated-body algorithm (RBDA ch. 9, Table 7.1 with the base
    as a free body): articulated inertias ``I^A`` and bias forces ``p^A`` accumulated down to the base, then
    ``a~_0 = -(I_0^A)^-1 p_0^A`` and the forward pass of the joints. Returns the true base acceleration ``a0`` (base
    coordinates) and ``qdd``. ``tau``: total joint force (damping by the caller), armature on ``D_i``."""
    n = model.n
    X = transforms(model, q)
    V0 = np.asarray(V0, float)
    v = np.zeros((n, 6))
    c = np.zeros((n, 6))
    IA = model.I6.copy()
    pA = np.zeros((n, 6))
    for i in range(n):
        k = model.parent[i]
        vJ = model.S[i] * qd[i]
        v[i] = X[i] @ (V0 if k < 0 else v[k]) + vJ
        c[i] = crm(v[i]) @ vJ
        pA[i] = crf(v[i]) @ model.I6[i] @ v[i]
        if f_ext is not None:
            pA[i] -= f_ext[i]
    IA0 = np.array(I0, float)
    pA0 = crf(V0) @ IA0 @ V0
    if f_base is not None:
        pA0 = pA0 - f_base
    U = np.zeros((n, 6))
    D = np.zeros(n)
    u = np.zeros(n)
    for i in range(n - 1, -1, -1):
        S = model.S[i]
        U[i] = IA[i] @ S
        D[i] = S @ U[i] + (model.armature[i] if armature else 0.0)
        u[i] = tau[i] - S @ pA[i]
        Ia = IA[i] - np.outer(U[i], U[i]) / D[i]
        pa = pA[i] + Ia @ c[i] + U[i] * (u[i] / D[i])
        k = model.parent[i]
        if k >= 0:
            IA[k] += X[i].T @ Ia @ X[i]
            pA[k] += X[i].T @ pa
        else:
            IA0 += X[i].T @ Ia @ X[i]
            pA0 += X[i].T @ pa
    ag0 = -np.linalg.solve(IA0, pA0)
    a = np.zeros((n, 6))
    qdd = np.zeros(n)
    for i in range(n):
        k = model.parent[i]
        ap = X[i] @ (ag0 if k < 0 else a[k]) + c[i]
        qdd[i] = (u[i] - U[i] @ ap) / D[i]
        a[i] = ap + model.S[i] * qdd[i]
    a0 = ag0.copy()
    a0[3:] += _g_base(model, R)
    return a0, qdd


# ----------------------------------------------------------------------------- state and facade
@dataclass
class FloatingState:
    """``R`` (3, 3) base -> world, ``p`` (3,) base origin (world), ``z`` (n,) joint coordinates, ``nu`` (6 + n,) =
    ``[omega_b; v_b; zd]`` with the base twist in base coordinates."""

    R: np.ndarray
    p: np.ndarray
    z: np.ndarray
    nu: np.ndarray

    @property
    def V(self) -> np.ndarray:
        return self.nu[:6]

    @property
    def zd(self) -> np.ndarray:
        return self.nu[6:]

    def copy(self) -> "FloatingState":
        return FloatingState(self.R.copy(), self.p.copy(), self.z.copy(), self.nu.copy())


class FloatingBaseBody:
    """Dynamics of a :class:`~src.robot.dynamics.TreeModel` on a free base (see the module docstring).

    ``base_inertial = (mass, com, I_com)`` of the base body in the base frame (the tree's root frame; ``I_com`` about
    the COM, base axes); ``G``: joint coupling ``q = G z``; ``gravity``: world gravity (default the tree's; ``(0, 0,
    0)`` in orbit); ``backend``: ``"numba"`` (:mod:`src.robot.floating_base_kernels`) or ``"python"`` (the reference
    above)."""

    def __init__(self, tree: TreeModel, base_inertial, G: np.ndarray | None = None, *, gravity=None,
                 backend: str = "numba") -> None:
        if gravity is not None:
            from dataclasses import replace
            tree = replace(tree, gravity=np.asarray(gravity, float))
        self.tree = tree
        m0, c0, J0 = base_inertial
        self.base_inertial = (float(m0), np.asarray(c0, float), np.asarray(J0, float))
        self.I0 = spatial_inertia(*self.base_inertial)
        self.G = np.eye(tree.n) if G is None else np.asarray(G, float)
        self.n = self.G.shape[1]
        self.nv = 6 + self.n
        self.Gf = np.zeros((6 + tree.n, self.nv))
        self.Gf[:6, :6] = np.eye(6)
        self.Gf[6:, 6:] = self.G
        self.D = np.zeros((self.nv, self.nv))
        self.D[6:, 6:] = self.G.T @ np.diag(tree.damping) @ self.G
        self._G_identity = self.G.shape == (tree.n, tree.n) and np.array_equal(self.G, np.eye(tree.n))
        self.mass_total = float(m0 + tree.mass.sum())
        self.backend = backend
        if backend == "numba":
            from . import dynamics_kernels as K
            from . import floating_base_kernels as FK
            self._K, self._FK = K, FK
            self._arrays = K.pack(tree)[:7]
        elif backend != "python":
            raise ValueError(backend)

    # ------------------------------------------------------------ state
    def state(self, z, R=None, p=None, V=None, zd=None) -> FloatingState:
        """State from parts (defaults: the tree's base pose, zero velocities)."""
        z = np.asarray(z, float).copy()
        nu = np.zeros(self.nv)
        if V is not None:
            nu[:6] = V
        if zd is not None:
            nu[6:] = zd
        return FloatingState(np.array(self.tree.base_R if R is None else R, float),
                             np.array(self.tree.base_p if p is None else p, float), z, nu)

    def full(self, z) -> np.ndarray:
        return self.G @ np.asarray(z, float)

    # ------------------------------------------------------------ core terms
    def terms(self, s: FloatingState, f_ext=None, f_base=None) -> tuple[np.ndarray, np.ndarray]:
        """``M`` (6+n, armature included) and ``h = G_f^T (C nu + g - sum J^T w - J_0^T w_0)`` (damping excluded)."""
        q, qd = self.full(s.z), self.full(s.zd)
        V = np.asarray(s.V, float)
        if self.backend == "numba":
            fe = np.zeros((self.tree.n, 6)) if f_ext is None else np.ascontiguousarray(f_ext, float)
            fb = np.zeros(6) if f_base is None else np.ascontiguousarray(f_base, float)
            gb = np.ascontiguousarray(_g_base(self.tree, s.R))
            H, h = self._FK.fb_terms(q, qd, np.ascontiguousarray(V), fe, fb, *self._arrays[:6], self.I0,
                                     self._arrays[6], gb)
        else:
            H = fb_crba(self.tree, self.I0, q)
            H[6:, 6:] += np.diag(self.tree.armature)
            f0, tau = fb_rnea(self.tree, self.I0, s.R, q, V, qd, np.zeros(6), np.zeros(self.tree.n), f_ext, f_base)
            h = np.concatenate([f0, tau])
        if self._G_identity:
            return H, h
        return self.Gf.T @ H @ self.Gf, self.Gf.T @ h

    def mass_matrix(self, s: FloatingState) -> np.ndarray:
        s0 = FloatingState(s.R, s.p, s.z, np.zeros(self.nv))
        return self.terms(s0)[0]

    def inverse_dynamics(self, s: FloatingState, a_base, zdd, f_ext=None, f_base=None) -> tuple[np.ndarray, np.ndarray]:
        """Base and joint accelerations given -> ``(f0, tau)``: the spatial force on the base body (base coordinates)
        that the base motion requires (zero for a free base moving consistently; the support reaction of a clamped base)
        and the joint forces ``tau`` (armature and damping included): ``[f0; tau] = M nudot + h + D nu``."""
        M, h = self.terms(s, f_ext, f_base)
        r = M @ np.concatenate([a_base, zdd]) + h + self.D @ s.nu
        return r[:6], r[6:]

    def inverse_dynamics_free(self, s: FloatingState, zdd, f_ext=None, f_base=None) -> tuple[np.ndarray, np.ndarray]:
        """Unactuated free base (hybrid dynamics, RBDA ch. 9): joint accelerations given -> base acceleration ``a_b``
        (base coordinates) and joint forces ``tau``; the base rows ``M_00 a_b + M_0j zdd + h_0 = 0``."""
        M, h = self.terms(s, f_ext, f_base)
        zdd = np.asarray(zdd, float)
        a_b = -np.linalg.solve(M[:6, :6], h[:6] + M[:6, 6:] @ zdd)
        tau = M[6:, :6] @ a_b + M[6:, 6:] @ zdd + h[6:] + self.D[6:, 6:] @ s.zd
        return a_b, tau

    def forward_dynamics(self, s: FloatingState, tau, f_ext=None, f_base=None) -> np.ndarray:
        """``nudot = [a_b; zdd] = M^-1 ([0; tau] - h - D nu)`` (CRBA + Cholesky)."""
        M, h = self.terms(s, f_ext, f_base)
        r = -h - self.D @ s.nu
        r[6:] += tau
        L = np.linalg.cholesky(M)
        return np.linalg.solve(L.T, np.linalg.solve(L, r))

    def forward_dynamics_aba(self, s: FloatingState, tau, f_ext=None, f_base=None) -> np.ndarray:
        """``nudot`` by the floating-base ABA (:func:`fb_aba`). Needs independent tree joints (``G`` the identity): the
        finger mimic coupling is a constraint between two branches, which the ABA recursion does not represent."""
        if not self._G_identity:
            raise NotImplementedError("floating ABA with a joint coupling G: use forward_dynamics (CRBA + Cholesky)")
        tq = np.asarray(tau, float) - self.D[6:, 6:] @ s.zd
        a0, qdd = fb_aba(self.tree, self.I0, s.R, s.z, s.V, s.zd, tq, f_ext, f_base)
        return np.concatenate([a0, qdd])

    # ------------------------------------------------------------ time stepping
    def step(self, s: FloatingState, tau, dt, f_ext=None, f_base=None, *, K=None, B=None, terms=None) -> FloatingState:
        """One step of semi-implicit (symplectic) Euler, linearly implicit in the joint damping ``D`` and an optional
        extra stiffness ``K`` / damping ``B`` (as :meth:`~src.robot.dynamics.ArticulatedBody.step`):

            (M + dt (D + B) + dt^2 K) dnu = dt ([0; tau] - h - D nu - dt K nu),   nu1 = nu + dnu,
            z1 = z + dt zd1,   (R1, p1) = (R, p) exp(dt V1^)   (SE(3) exponential, :func:`se3_exp_update`).

        ``K`` / ``B``: (n, n) on the joint coordinates, or (6+n, 6+n) on ``nu`` (the base block then refers to the base
        displacement in base coordinates, ``dt V1`` to first order). ``tau`` (n,) joint forces held over the step
        (zero-order hold); Coriolis, gravity and the external forces explicit at the start. The rotation stays on SO(3)
        (the exponential map of a skew matrix is orthogonal; no re-orthonormalisation). ``terms``: ``(M, h)`` already
        computed at ``(s, f_ext, f_base)``.

        Momentum: the free system's linear and angular momentum are kept to O(dt) only, not exactly (the world momentum
        ``X_0^*(R, p) M_0(z) nu`` is nonlinear in the configuration while the base rows of the update use the explicit
        gyroscopic terms and ``M`` at the step start; validated first order, tests/test_floating_base.py). The
        kinetic energy of the undamped free system is likewise kept to O(dt). :meth:`step_rk4` keeps both to O(dt^4)."""
        M, h = self.terms(s, f_ext, f_base) if terms is None else terms
        A = M + dt * self.D
        r = -h - self.D @ s.nu
        r[6:] += np.asarray(tau, float)
        if B is not None:
            A = A + dt * self._embed(B)
        if K is not None:
            Kf = self._embed(K)
            A = A + dt * dt * Kf
            r = r - dt * (Kf @ s.nu)
        if self.backend == "numba" and K is None and B is None:
            dnu = self._K.chol_solve(np.ascontiguousarray(A), dt * r)
        elif np.array_equal(A, A.T):
            L = np.linalg.cholesky(A)
            dnu = np.linalg.solve(L.T, np.linalg.solve(L, dt * r))
        else:
            dnu = np.linalg.solve(A, dt * r)
        nu1 = s.nu + dnu
        R1, p1 = se3_exp_update(s.R, s.p, nu1[:6], dt)
        return FloatingState(R1, p1, s.z + dt * nu1[6:], nu1)

    def _embed(self, K) -> np.ndarray:
        K = np.asarray(K, float)
        if K.shape == (self.nv, self.nv):
            return K
        if K.shape != (self.n, self.n):
            raise ValueError(f"K / B shape {K.shape}")
        out = np.zeros((self.nv, self.nv))
        out[6:, 6:] = K
        return out

    def step_rk4(self, s: FloatingState, tau, dt, f_ext=None, f_base=None) -> FloatingState:
        """Classical RK4 (reference integrator) on ``(quaternion, p, z, nu)`` with ``qdot = 1/2 q (x) (0, omega_b)``,
        ``pdot = R(q) v_b``; ``tau`` and the external forces held over the step; the quaternion is renormalised at the
        end of the step (a projection that keeps the fourth order)."""
        def f(qt, p, z, nu):
            st = FloatingState(quat_to_R(qt), p, z, nu)
            return quat_rate(qt, nu[:3]), st.R @ nu[3:6], nu[6:], self.forward_dynamics(st, tau, f_ext, f_base)

        y0 = (R_to_quat(s.R), s.p, s.z, s.nu)
        k1 = f(*y0)
        k2 = f(*(y + 0.5 * dt * k for y, k in zip(y0, k1)))
        k3 = f(*(y + 0.5 * dt * k for y, k in zip(y0, k2)))
        k4 = f(*(y + dt * k for y, k in zip(y0, k3)))
        y1 = [y + dt / 6.0 * (a + 2.0 * b + 2.0 * c + d) for y, a, b, c, d in zip(y0, k1, k2, k3, k4)]
        qt = y1[0] / np.linalg.norm(y1[0])
        return FloatingState(quat_to_R(qt), y1[1], y1[2], y1[3])

    # ------------------------------------------------------------ geometry and wrenches
    def poses(self, s: FloatingState) -> tuple[np.ndarray, np.ndarray]:
        """World rotation (body -> world) and origin of every tree body (base pose included)."""
        q = self.full(s.z)
        if self.backend == "numba":
            a = self._arrays
            return self._K.body_poses(q, a[0], a[1], a[2], a[3], a[4], np.ascontiguousarray(s.R, float),
                                      np.ascontiguousarray(s.p, float))
        from dataclasses import replace
        return body_poses(replace(self.tree, base_R=np.asarray(s.R, float), base_p=np.asarray(s.p, float)), q)

    def body_index(self, name: str) -> int:
        """Tree body that the description body ``name`` is attached to; -1: the base body (``link0``)."""
        return self.tree.attach[name][0]

    def wrench(self, s: FloatingState, loads, poses=None) -> tuple[np.ndarray, np.ndarray]:
        """``(f_ext (n_tree, 6), f_base (6,))`` body-frame spatial forces from ``loads`` = iterable of ``(body name,
        world force, world point [, world torque])``; loads on the base body go to ``f_base``."""
        Rw, pw = self.poses(s) if poses is None else poses
        fe = np.zeros((self.tree.n, 6))
        fb = np.zeros(6)
        for ld in loads:
            b = self.body_index(ld[0])
            R, p = (s.R, s.p) if b < 0 else (Rw[b], pw[b])
            F = np.asarray(ld[1], float)
            nm = np.cross(np.asarray(ld[2], float) - p, F) + (np.asarray(ld[3], float) if len(ld) > 3 else 0.0)
            w = np.concatenate([R.T @ nm, R.T @ F])
            if b < 0:
                fb += w
            else:
                fe[b] += w
        return fe, fb

    def point_jacobian(self, s: FloatingState, name: str, point, poses=None) -> tuple[np.ndarray, np.ndarray]:
        """``(J_v, J_w)`` (3, 6+n) of the world point ``point`` fixed to the description body ``name``: ``v = J_v nu``,
        ``omega = J_w nu`` (world frame). Base columns (``nu[:6] = [omega_b; v_b]``, base coordinates):
        ``J_v = [-(x - p)~ R, R]``, ``J_w = [R, 0]``; joint columns as the fixed base (``a_i x (x - o_i)``, ``a_i`` for a
        hinge, ``a_i``, 0 for a slide, world axes), times ``G``."""
        Rw, pw = self.poses(s) if poses is None else poses
        x = np.asarray(point, float)
        Jv = np.zeros((3, 6 + self.tree.n))
        Jw = np.zeros((3, 6 + self.tree.n))
        Jv[:, :3] = -skew(x - s.p) @ s.R
        Jv[:, 3:6] = s.R
        Jw[:, :3] = s.R
        i = self.body_index(name)
        while i >= 0:
            a = Rw[i] @ self.tree.axis[i]
            if self.tree.jtype[i] == 0:
                Jv[:, 6 + i] = np.cross(a, x - pw[i])
                Jw[:, 6 + i] = a
            else:
                Jv[:, 6 + i] = a
            i = self.tree.parent[i]
        return Jv @ self.Gf, Jw @ self.Gf

    def energy(self, s: FloatingState) -> tuple[float, float]:
        """Kinetic (armature included) and gravitational potential energy (zero at the world origin), base included."""
        M = self.mass_matrix(s)
        Rw, pw = self.poses(s)
        c = np.einsum("nij,nj->ni", Rw, self.tree.com) + pw
        c0 = s.R @ self.base_inertial[1] + s.p
        g = self.tree.gravity
        return 0.5 * float(s.nu @ M @ s.nu), -float(np.sum(self.tree.mass * (c @ g)) + self.base_inertial[0] * (c0 @ g))

    # ------------------------------------------------------------ momentum
    def _body_twists(self, s: FloatingState, nudot=None):
        q, qd = self.full(s.z), self.full(s.zd)
        X = transforms(self.tree, q)
        a0 = np.zeros(6) if nudot is None else np.asarray(nudot[:6], float)
        qdd = np.zeros(self.tree.n) if nudot is None else self.full(nudot[6:])
        v, a = _forward(self.tree, X, np.asarray(s.V, float), qd, a0, qdd)
        return v, a

    def _to_world(self, s, Rw, pw, hb):
        """Sum of body-frame spatial forces / momenta ``hb`` (n+1, 6; base first) as ``[moment about O; force]``."""
        R = np.concatenate([s.R[None], Rw])
        p = np.concatenate([s.p[None], pw])
        F = np.einsum("nij,nj->ni", R, hb[:, 3:])
        N = np.einsum("nij,nj->ni", R, hb[:, :3]) + np.cross(p, F)
        return N.sum(0), F.sum(0)

    def momentum(self, s: FloatingState, poses=None) -> dict:
        """Total momentum of the rigid bodies (base included), world frame: linear ``L``, angular about the world origin
        ``H_O`` and about the system COM ``H_c``; system mass ``m``, COM ``c``, COM velocity ``v_c = L / m``."""
        Rw, pw = self.poses(s) if poses is None else poses
        v, _ = self._body_twists(s)
        hb = np.concatenate([(self.I0 @ s.V)[None], np.einsum("nij,nj->ni", self.tree.I6, v)])
        H_O, L = self._to_world(s, Rw, pw, hb)
        cs = np.einsum("nij,nj->ni", Rw, self.tree.com) + pw
        c = (self.base_inertial[0] * (s.R @ self.base_inertial[1] + s.p) + self.tree.mass @ cs) / self.mass_total
        return dict(L=L, H_O=H_O, H_c=H_O - np.cross(c, L), m=self.mass_total, c=c, v_c=L / self.mass_total)

    def momentum_rate(self, s: FloatingState, nudot, poses=None) -> tuple[np.ndarray, np.ndarray]:
        """``d/dt (H_O, L)`` from the accelerations ``nudot``: ``sum_i X_i^* (I_i a_i + v_i x* I_i v_i)`` in world
        coordinates (the net external wrench on the system by Newton-Euler)."""
        Rw, pw = self.poses(s) if poses is None else poses
        v, a = self._body_twists(s, nudot)
        V, A0 = np.asarray(s.V, float), np.asarray(nudot[:6], float)
        fb = [self.I0 @ A0 + crf(V) @ self.I0 @ V]
        fb += [self.tree.I6[i] @ a[i] + crf(v[i]) @ self.tree.I6[i] @ v[i] for i in range(self.tree.n)]
        return self._to_world(s, Rw, pw, np.asarray(fb))


# ----------------------------------------------------------------------------- the Panda
def panda_base_inertial(tree: TreeModel | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, COM and inertia about the COM (base frame = ``link0``) of the description bodies fixed to the Panda base:
    ``link0`` of panda.xml (mujoco_menagerie: 0.629769 kg, COM (-0.041018, -0.00014, 0.049974) m)."""
    from .panda import panda_model
    model = panda_model()
    tree = panda_tree() if tree is None else tree
    out = None
    for b in model.bodies:
        host, R, p = tree.attach[b.name]
        if host >= 0 or b.inertial is None or b.inertial.mass <= 0.0:
            continue
        mi, ci, Ii = b.inertial.mass, R @ b.inertial.com + p, R @ b.inertial.I @ R.T
        out = (mi, ci, Ii) if out is None else _composite(*out, mi, ci, Ii)
    return float(out[0]), np.asarray(out[1]), np.asarray(out[2])


class PandaFloatingBase(FloatingBaseBody):
    """Franka Panda on a free base (6-DOF base joint + 7 arm joints + the finger slide(s)).

    Base body = ``link0`` of the description (:func:`panda_base_inertial`, the only default) plus an optional rigid
    ``base_payload = (mass, com, I_com)`` in the ``link0`` frame (e.g. the servicer the arm is mounted on), merged with
    the parallel-axis rule. ``gravity`` default: standard gravity along world -z (pass zeros for orbit)."""

    def __init__(self, *, base_payload=None, coupled_fingers: bool = True, backend: str = "numba",
                 gravity=(0.0, 0.0, -G_STD), tree: TreeModel | None = None) -> None:
        tree = panda_tree(gravity=gravity) if tree is None else tree
        m, c, I = panda_base_inertial(tree)
        if base_payload is not None:
            m, c, I = _composite(m, c, I, float(base_payload[0]), np.asarray(base_payload[1], float),
                                 np.asarray(base_payload[2], float))
        super().__init__(tree, (m, c, I), finger_coupling() if coupled_fingers else None, gravity=gravity,
                         backend=backend)
        self.coupled_fingers = coupled_fingers
        self.n_arm = 7
