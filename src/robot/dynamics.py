"""Articulated rigid-body dynamics of a kinematic tree (the Franka Panda): our own implementation.

Featherstone's spatial-vector algorithms in generalised coordinates (R. Featherstone, *Rigid Body
Dynamics Algorithms*, Springer 2008, "RBDA"): the recursive Newton-Euler algorithm (RNEA, inverse
dynamics, RBDA Table 5.1), the composite-rigid-body algorithm (CRBA, joint-space inertia matrix,
RBDA Table 6.2) and the articulated-body algorithm (ABA, forward dynamics, RBDA Table 7.1). The
model is read from the MJCF robot description (:mod:`src.robot.mjcf`): body tree, joint axes, body
inertials, joint damping and armature. No physics engine is used.

Conventions (RBDA chapter 2). Spatial motion ``[omega; v]`` and force ``[n; f]`` vectors are in body
coordinates (origin and axes of the body frame). ``X_i`` maps motion from the parent frame to body
``i``: ``X = [[E, 0], [-E r~, E]]`` with ``E`` the parent-to-body rotation and ``r`` the body origin in
parent coordinates. Gravity enters as the base acceleration ``a_0 = -[0; g]``.

The equations of motion in the coordinates ``z`` of the integrator (``q = G z``, ``G`` constant; the
identity, or the mimic coupling of the two Panda fingers of the URDF, ``finger_joint2`` = ``finger_joint1``)
are

    M(z) zdd + h(z, zd) + D zd = tau + sum_b J_b(z)^T w_b,     M = G^T (H(q) + diag(armature)) G,
                                                               h = G^T (C(q, qd) qd + g(q)),

with ``w_b`` external wrenches on bodies ``b`` (contact, FEM, LBM, MPM forces later). Fixed bodies
(``hand`` on ``link7``) are merged into their parent; the base body (``link0``) is fixed to the world.
Joint limits are not enforced (no constraint) in this first phase; dry friction (``frictionloss``) is
zero in the description and not implemented (a non-zero value raises).

:mod:`src.robot.dynamics_kernels` is the compiled (numba) speed path of the same algorithms; this
module is the reference. ``tests/test_dynamics.py`` checks both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mjcf import MJCFModel, axis_angle_R

G_STD = 9.80665  # [m/s^2] standard gravity, as src/grasp (object_grasp.G)


# ----------------------------------------------------------------------------- spatial algebra
def skew(v) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def xform(E: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Motion transform ``[[E, 0], [-E r~, E]]`` (RBDA eq. 2.24)."""
    X = np.zeros((6, 6))
    X[:3, :3] = E
    X[3:, 3:] = E
    X[3:, :3] = -E @ skew(r)
    return X


def crm(v: np.ndarray) -> np.ndarray:
    """Spatial cross product for motion vectors ``v x`` (RBDA eq. 2.31)."""
    out = np.zeros((6, 6))
    w, u = skew(v[:3]), skew(v[3:])
    out[:3, :3] = w
    out[3:, 3:] = w
    out[3:, :3] = u
    return out


def crf(v: np.ndarray) -> np.ndarray:
    """Spatial cross product for force vectors ``v x*`` = ``-crm(v)^T`` (RBDA eq. 2.32)."""
    return -crm(v).T


def spatial_inertia(m: float, c: np.ndarray, Ic: np.ndarray) -> np.ndarray:
    """Spatial inertia at the body origin of a body of mass ``m``, COM ``c`` and inertia ``Ic`` about the
    COM (RBDA eq. 2.63)."""
    C = skew(c)
    I = np.zeros((6, 6))
    I[:3, :3] = Ic + m * C @ C.T
    I[:3, 3:] = m * C
    I[3:, :3] = m * C.T
    I[3:, 3:] = m * np.eye(3)
    return I


# ----------------------------------------------------------------------------- model
@dataclass
class TreeModel:
    """One-DOF-per-body kinematic tree (bodies in topological order, ``parent[i] < i``)."""

    names: list[str]
    joint_names: list[str]
    parent: np.ndarray            # (n,) int, -1: the fixed base
    jtype: np.ndarray             # (n,) int, 0 hinge (revolute), 1 slide (prismatic)
    axis: np.ndarray              # (n, 3) unit joint axis in the body frame
    R_tree: np.ndarray            # (n, 3, 3) body -> parent rotation at zero joint value
    p_tree: np.ndarray            # (n, 3) body origin in parent coordinates at zero joint value
    mass: np.ndarray              # (n,)
    com: np.ndarray               # (n, 3) in the body frame
    I_com: np.ndarray             # (n, 3, 3) about the COM, body axes
    armature: np.ndarray          # (n,)
    damping: np.ndarray           # (n,)
    q_min: np.ndarray
    q_max: np.ndarray
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -G_STD]))  # world frame
    base_R: np.ndarray = field(default_factory=lambda: np.eye(3))   # base (fixed root) frame in the world
    base_p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    attach: dict[str, tuple[int, np.ndarray, np.ndarray]] = field(default_factory=dict)
    # every description body -> (tree body it is rigidly attached to (-1: base), R, p of it in that body)

    def __post_init__(self) -> None:
        self.n = len(self.names)
        self.I6 = np.stack([spatial_inertia(m, c, I) for m, c, I in zip(self.mass, self.com, self.I_com)])
        self.S = np.zeros((self.n, 6))
        for i in range(self.n):
            if self.jtype[i] == 0:
                self.S[i, :3] = self.axis[i]
            else:
                self.S[i, 3:] = self.axis[i]
        if np.any(self.parent >= np.arange(self.n)):
            raise ValueError("bodies must be in topological order")

    def joint_transform(self, i: int, qi: float) -> tuple[np.ndarray, np.ndarray]:
        """Body ``i`` -> parent rotation and body origin (parent coordinates) at joint value ``qi``."""
        if self.jtype[i] == 0:
            return self.R_tree[i] @ axis_angle_R(self.axis[i], qi), self.p_tree[i]
        return self.R_tree[i], self.p_tree[i] + self.R_tree[i] @ (self.axis[i] * qi)


def _composite(m1, c1, I1, m2, c2, I2):
    """Mass, COM and inertia about the COM of two rigid bodies given in the same frame."""
    m = m1 + m2
    c = (m1 * c1 + m2 * c2) / m
    def shift(mi, ci, Ii):
        d = ci - c
        return Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, c, shift(m1, c1, I1) + shift(m2, c2, I2)


def tree_from_mjcf(model: MJCFModel, *, base=(0.0, 0.0, 0.0), gravity=(0.0, 0.0, -G_STD)) -> TreeModel:
    """Tree model of an MJCF description: bodies with one hinge or slide joint become tree bodies,
    fixed bodies are merged into their parent (inertia moved with the parallel-axis rule), bodies
    fixed to the world form the base. The base is the first world body (its pose and the ``base``
    offset, as :class:`src.robot.panda.PandaKinematics`)."""
    bodies = model.bodies
    roots = [k for k, b in enumerate(bodies) if b.parent < 0]
    if len(roots) != 1 or bodies[roots[0]].joints:
        raise ValueError("expected one world body without joints (the fixed base)")
    # attach[k] = (tree index or -1 for the base, R, p of body k in that frame)
    attach: dict[int, tuple[int, np.ndarray, np.ndarray]] = {roots[0]: (-1, np.eye(3), np.zeros(3))}
    rows: list[dict] = []
    for k, b in enumerate(bodies):
        if k in attach:
            continue
        host, Rh, ph = attach[b.parent]
        R_rel, p_rel = Rh @ b.R, Rh @ b.pos + ph   # body k at zero joint value in the host frame
        if not b.joints:
            attach[k] = (host, R_rel, p_rel)
            continue
        if len(b.joints) > 1:
            raise NotImplementedError(f"body {b.name}: more than one joint")
        j = b.joints[0]
        if np.any(j.pos):
            raise NotImplementedError(f"joint {j.name}: anchor off the body origin")
        if j.frictionloss != 0.0 or j.stiffness != 0.0:
            raise NotImplementedError(f"joint {j.name}: frictionloss / stiffness not implemented")
        rng = j.range if j.range is not None else (-np.inf, np.inf)
        rows.append(dict(name=b.name, joint=j.name, parent=host, jtype=0 if j.type == "hinge" else 1, axis=j.axis,
                         R=R_rel, p=p_rel, armature=j.armature, damping=j.damping, range=rng,
                         m=0.0, c=np.zeros(3), I=np.zeros((3, 3))))
        attach[k] = (len(rows) - 1, np.eye(3), np.zeros(3))
    # inertials: every description body adds its inertia to the tree body it is attached to
    for k, b in enumerate(bodies):
        host, Rh, ph = attach[k]
        if host < 0 or b.inertial is None or b.inertial.mass <= 0.0:
            continue
        r = rows[host]
        ci, Ii = Rh @ b.inertial.com + ph, Rh @ b.inertial.I @ Rh.T
        if r["m"] == 0.0:
            r["m"], r["c"], r["I"] = b.inertial.mass, ci, Ii
        else:
            r["m"], r["c"], r["I"] = _composite(r["m"], r["c"], r["I"], b.inertial.mass, ci, Ii)
    root = bodies[roots[0]]
    st = lambda key: np.array([r[key] for r in rows], float)
    return TreeModel(
        names=[r["name"] for r in rows], joint_names=[r["joint"] for r in rows],
        parent=np.array([r["parent"] for r in rows], int), jtype=np.array([r["jtype"] for r in rows], int),
        axis=st("axis"), R_tree=st("R"), p_tree=st("p"), mass=st("m"), com=st("c"), I_com=st("I"),
        armature=st("armature"), damping=st("damping"),
        q_min=np.array([r["range"][0] for r in rows]), q_max=np.array([r["range"][1] for r in rows]),
        gravity=np.asarray(gravity, float), base_R=root.R.copy(), base_p=root.pos + np.asarray(base, float),
        attach={bodies[k].name: v for k, v in attach.items()},
    )


# ----------------------------------------------------------------------------- reference algorithms
def _gravity_base(model: TreeModel) -> np.ndarray:
    return model.base_R.T @ model.gravity


def transforms(model: TreeModel, q: np.ndarray) -> list[np.ndarray]:
    """Motion transforms ``X_i`` (parent -> body ``i``)."""
    out = []
    for i in range(model.n):
        R, p = model.joint_transform(i, q[i])
        out.append(xform(R.T, p))
    return out


def body_poses(model: TreeModel, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World rotation (body -> world) and origin of every tree body."""
    Rw = np.zeros((model.n, 3, 3))
    pw = np.zeros((model.n, 3))
    for i in range(model.n):
        R, p = model.joint_transform(i, q[i])
        k = model.parent[i]
        Rp, pp = (model.base_R, model.base_p) if k < 0 else (Rw[k], pw[k])
        Rw[i], pw[i] = Rp @ R, Rp @ p + pp
    return Rw, pw


def rnea(model: TreeModel, q, qd, qdd, f_ext=None, *, gravity: bool = True) -> np.ndarray:
    """Inverse dynamics ``tau = H qdd + C qd + g - sum J^T w`` (no armature, no damping); ``f_ext``
    (n, 6) spatial forces ``[n; f]`` on each body in body coordinates (RBDA Table 5.1)."""
    n = model.n
    X = transforms(model, q)
    v = np.zeros((n, 6))
    a = np.zeros((n, 6))
    f = np.zeros((n, 6))
    a0 = np.zeros(6)
    if gravity:
        a0[3:] = -_gravity_base(model)
    for i in range(n):
        k = model.parent[i]
        vJ = model.S[i] * qd[i]
        vp, ap = (np.zeros(6), a0) if k < 0 else (v[k], a[k])
        v[i] = X[i] @ vp + vJ
        a[i] = X[i] @ ap + model.S[i] * qdd[i] + crm(v[i]) @ vJ
        f[i] = model.I6[i] @ a[i] + crf(v[i]) @ model.I6[i] @ v[i]
        if f_ext is not None:
            f[i] -= f_ext[i]
    tau = np.zeros(n)
    for i in range(n - 1, -1, -1):
        tau[i] = model.S[i] @ f[i]
        k = model.parent[i]
        if k >= 0:
            f[k] += X[i].T @ f[i]
    return tau


def crba(model: TreeModel, q) -> np.ndarray:
    """Joint-space inertia matrix ``H(q)`` without armature (RBDA Table 6.2)."""
    n = model.n
    X = transforms(model, q)
    Ic = model.I6.copy()
    for i in range(n - 1, -1, -1):
        k = model.parent[i]
        if k >= 0:
            Ic[k] += X[i].T @ Ic[i] @ X[i]
    H = np.zeros((n, n))
    for i in range(n):
        F = Ic[i] @ model.S[i]
        H[i, i] = model.S[i] @ F
        j = i
        while model.parent[j] >= 0:
            F = X[j].T @ F
            j = model.parent[j]
            H[i, j] = H[j, i] = F @ model.S[j]
    return H


def aba(model: TreeModel, q, qd, tau, f_ext=None, *, armature: bool = True) -> np.ndarray:
    """Forward dynamics by the articulated-body algorithm (RBDA Table 7.1); armature on the joint's
    ``D_i`` (it is a diagonal joint-space inertia). ``tau`` is the total joint force (damping included
    by the caller)."""
    n = model.n
    X = transforms(model, q)
    v = np.zeros((n, 6))
    c = np.zeros((n, 6))
    IA = model.I6.copy()
    pA = np.zeros((n, 6))
    for i in range(n):
        k = model.parent[i]
        vJ = model.S[i] * qd[i]
        v[i] = (X[i] @ v[k] if k >= 0 else 0.0) + vJ
        c[i] = crm(v[i]) @ vJ
        pA[i] = crf(v[i]) @ model.I6[i] @ v[i]
        if f_ext is not None:
            pA[i] -= f_ext[i]
    U = np.zeros((n, 6))
    D = np.zeros(n)
    u = np.zeros(n)
    for i in range(n - 1, -1, -1):
        S = model.S[i]
        U[i] = IA[i] @ S
        D[i] = S @ U[i] + (model.armature[i] if armature else 0.0)
        u[i] = tau[i] - S @ pA[i]
        k = model.parent[i]
        if k >= 0:
            Ia = IA[i] - np.outer(U[i], U[i]) / D[i]
            pa = pA[i] + Ia @ c[i] + U[i] * (u[i] / D[i])
            IA[k] += X[i].T @ Ia @ X[i]
            pA[k] += X[i].T @ pa
    a = np.zeros((n, 6))
    qdd = np.zeros(n)
    a0 = np.zeros(6)
    a0[3:] = -_gravity_base(model)
    for i in range(n):
        k = model.parent[i]
        ap = X[i] @ (a[k] if k >= 0 else a0) + c[i]
        qdd[i] = (u[i] - U[i] @ ap) / D[i]
        a[i] = ap + model.S[i] * qdd[i]
    return qdd


def point_wrench(model: TreeModel, q, body: int, force, point, torque=None, poses=None) -> np.ndarray:
    """Spatial force in body ``body`` coordinates of a world force ``force`` applied at the world point
    ``point`` (plus a world couple ``torque``)."""
    Rw, pw = body_poses(model, q) if poses is None else poses
    R, p = Rw[body], pw[body]
    F = np.asarray(force, float)
    n = np.cross(np.asarray(point, float) - p, F) + (0.0 if torque is None else np.asarray(torque, float))
    return np.concatenate([R.T @ n, R.T @ F])


# ----------------------------------------------------------------------------- facade
class ArticulatedBody:
    """Dynamics of a :class:`TreeModel` in the coordinates ``z`` (``q = G z``).

    ``backend``: ``"numba"`` (compiled kernels, :mod:`src.robot.dynamics_kernels`) or ``"python"`` (the
    reference above). All methods take and return ``z`` coordinates; external wrenches are (n_tree, 6)
    spatial forces in body coordinates (build them with :meth:`wrench`)."""

    def __init__(self, tree: TreeModel, G: np.ndarray | None = None, backend: str = "numba") -> None:
        self.tree = tree
        self.G = np.eye(tree.n) if G is None else np.asarray(G, float)
        self.n = self.G.shape[1]
        self.armature_full = tree.armature.copy()
        self.D = self.G.T @ np.diag(tree.damping) @ self.G
        self.backend = backend
        if backend == "numba":
            from . import dynamics_kernels as K
            self._K = K
            self._arrays = K.pack(tree)
        elif backend != "python":
            raise ValueError(backend)

    # coordinates
    def full(self, z) -> np.ndarray:
        return self.G @ np.asarray(z, float)

    # core terms
    def terms(self, z, zd, f_ext=None) -> tuple[np.ndarray, np.ndarray]:
        """``M(z)`` (armature included) and ``h(z, zd) = G^T (C qd + g - sum J^T w)`` (damping excluded)."""
        q, qd = self.full(z), self.full(zd)
        if self.backend == "numba":
            fe = np.zeros((self.tree.n, 6)) if f_ext is None else np.ascontiguousarray(f_ext, float)
            H, h = self._K.terms(q, qd, fe, *self._arrays)
        else:
            H = crba(self.tree, q) + np.diag(self.armature_full)
            h = rnea(self.tree, q, qd, np.zeros(self.tree.n), f_ext)
        return self.G.T @ H @ self.G, self.G.T @ h

    def mass_matrix(self, z) -> np.ndarray:
        return self.terms(z, np.zeros(self.n))[0]

    def inverse_dynamics(self, z, zd, zdd, f_ext=None) -> np.ndarray:
        """Joint force ``tau`` (actuators) giving ``zdd``: ``M zdd + h + D zd``."""
        M, h = self.terms(z, zd, f_ext)
        return M @ zdd + h + self.D @ zd

    def forward_dynamics(self, z, zd, tau, f_ext=None) -> np.ndarray:
        """``zdd = M^-1 (tau - h - D zd)`` (CRBA + Cholesky)."""
        M, h = self.terms(z, zd, f_ext)
        L = np.linalg.cholesky(M)
        return np.linalg.solve(L.T, np.linalg.solve(L, tau - h - self.D @ zd))

    def gravity_torque(self, z) -> np.ndarray:
        return self.terms(z, np.zeros(self.n))[1]

    # time stepping
    def step(self, z, zd, tau, dt, f_ext=None, *, K=None, B=None, terms=None):
        """One step of semi-implicit (symplectic) Euler, linearly implicit in the velocity-dependent
        passive forces: joint damping ``D`` and an optional extra stiffness ``K`` / damping ``B`` of
        forces outside the tree (coupling, Phase 2: contact or FEM tangent condensed onto ``z``):

            (M + dt (D + B) + dt^2 K) dzd = dt (tau - h - D zd - dt K zd),
            zd1 = zd + dzd,  z1 = z + dt zd1.

        ``tau`` is held over the step (zero-order hold, as a 1 kHz digital controller); Coriolis,
        gravity and the external wrenches are explicit at ``(z, zd)``. ``terms``: ``(M, h)`` already
        computed at ``(z, zd, f_ext)`` (the controller needs them too)."""
        z, zd = np.asarray(z, float), np.asarray(zd, float)
        M, h = self.terms(z, zd, f_ext) if terms is None else terms
        A = M + dt * self.D
        r = np.asarray(tau, float) - h - self.D @ zd
        if B is not None:
            A = A + dt * B
        if K is not None:
            A = A + dt * dt * K
            r = r - dt * (K @ zd)
        if self.backend == "numba" and K is None and B is None:
            dzd = self._K.chol_solve(np.ascontiguousarray(A), dt * r)
        elif np.array_equal(A, A.T):
            L = np.linalg.cholesky(A)
            dzd = np.linalg.solve(L.T, np.linalg.solve(L, dt * r))
        else:   # a non-symmetric coupling tangent (friction of a contact in slip): LU
            dzd = np.linalg.solve(A, dt * r)
        zd1 = zd + dzd
        return z + dt * zd1, zd1

    def step_rk4(self, z, zd, tau, dt, f_ext=None):
        """Classical RK4 on the same equations (reference integrator for the tests; ``tau`` and ``f_ext``
        held over the step)."""
        def f(x, v):
            return v, self.forward_dynamics(x, v, tau, f_ext)
        k1 = f(z, zd)
        k2 = f(z + 0.5 * dt * k1[0], zd + 0.5 * dt * k1[1])
        k3 = f(z + 0.5 * dt * k2[0], zd + 0.5 * dt * k2[1])
        k4 = f(z + dt * k3[0], zd + dt * k3[1])
        return (z + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                zd + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))

    # geometry and wrenches
    def poses(self, z) -> tuple[np.ndarray, np.ndarray]:
        """World rotation (body -> world) and origin of every tree body."""
        if self.backend == "numba":
            a = self._arrays
            return self._K.body_poses(self.full(z), a[0], a[1], a[2], a[3], a[4], self.tree.base_R, self.tree.base_p)
        return body_poses(self.tree, self.full(z))

    def body_index(self, name: str) -> int:
        """Tree body that the description body ``name`` is rigidly attached to (``hand`` -> ``link7``)."""
        host = self.tree.attach[name][0]
        if host < 0:
            raise ValueError(f"{name} is fixed to the world")
        return host

    def wrench(self, z, loads, poses=None) -> np.ndarray:
        """(n_tree, 6) spatial forces from ``loads`` = iterable of ``(body name, world force, world point
        [, world torque])``."""
        poses = self.poses(z) if poses is None else poses
        fe = np.zeros((self.tree.n, 6))
        q = self.full(z)
        for ld in loads:
            b = self.body_index(ld[0])
            fe[b] += point_wrench(self.tree, q, b, ld[1], ld[2], ld[3] if len(ld) > 3 else None, poses)
        return fe

    def point_jacobian(self, z, name: str, point, poses=None) -> tuple[np.ndarray, np.ndarray]:
        """Linear and angular velocity Jacobians ``(J_v, J_w)`` (3, n) in ``z`` coordinates of the world point
        ``point`` fixed to the description body ``name``: ``v = J_v zd``, ``omega = J_w zd`` (world frame). A
        hinge ``i`` of the chain gives ``a_i x (x - o_i)`` and ``a_i``, a slide ``a_i`` and 0 (``a_i``: joint axis in
        the world, ``o_i``: the joint anchor = origin of body ``i``)."""
        Rw, pw = self.poses(z) if poses is None else poses
        x = np.asarray(point, float)
        chain = self._chains.get(name) if hasattr(self, "_chains") else None
        if chain is None:
            chain, i = [], self.body_index(name)
            while i >= 0:
                chain.append(i)
                i = self.tree.parent[i]
            chain = np.asarray(chain, np.int64)
            self.__dict__.setdefault("_chains", {})[name] = chain
        a = np.einsum("kij,kj->ki", Rw[chain], self.tree.axis[chain])      # joint axes in the world
        r = x - pw[chain]
        hinge = (self.tree.jtype[chain] == 0)[:, None]
        lin = np.where(hinge, np.stack([a[:, 1] * r[:, 2] - a[:, 2] * r[:, 1], a[:, 2] * r[:, 0] - a[:, 0] * r[:, 2],
                                        a[:, 0] * r[:, 1] - a[:, 1] * r[:, 0]], axis=1), a)
        Jv = np.zeros((3, self.tree.n))
        Jw = np.zeros((3, self.tree.n))
        Jv[:, chain] = lin.T
        Jw[:, chain] = np.where(hinge, a, 0.0).T
        return Jv @ self.G, Jw @ self.G

    def energy(self, z, zd) -> tuple[float, float]:
        """Kinetic (armature included) and gravitational potential energy (zero at the world origin)."""
        M = self.mass_matrix(z)
        Rw, pw = self.poses(z)
        c = np.einsum("nij,nj->ni", Rw, self.tree.com) + pw
        return 0.5 * float(zd @ M @ zd), -float(np.sum(self.tree.mass * (c @ self.tree.gravity)))


def with_payload(tree: TreeModel, body: int, mass: float, com, I_com) -> TreeModel:
    """Copy of ``tree`` with a rigid payload (mass ``mass``, centre of mass ``com`` and inertia ``I_com`` about it,
    both in the frame of tree body ``body``) merged into that body with the parallel-axis rule (as the fixed bodies
    of the description, :func:`tree_from_mjcf`). Used for a carried container clamped in the hand."""
    from dataclasses import replace

    m, c, I = _composite(float(tree.mass[body]), tree.com[body], tree.I_com[body], float(mass),
                         np.asarray(com, float), np.asarray(I_com, float))
    mass_new, com_new, I_new = tree.mass.copy(), tree.com.copy(), tree.I_com.copy()
    mass_new[body], com_new[body], I_new[body] = m, c, I
    return replace(tree, mass=mass_new, com=com_new, I_com=I_new)


# ----------------------------------------------------------------------------- the Panda
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")


def panda_tree(*, base=(0.0, 0.0, 0.0), gravity=(0.0, 0.0, -G_STD)) -> TreeModel:
    from .panda import panda_model
    t = tree_from_mjcf(panda_model(), base=base, gravity=gravity)
    if tuple(t.joint_names) != ARM_JOINTS + FINGER_JOINTS:
        raise ValueError(f"unexpected Panda joints {t.joint_names}")
    return t


def finger_coupling() -> np.ndarray:
    """``q = G z``: ``z = (joint1..7, s)``, both finger slides equal ``s`` (URDF mimic of franka_description)."""
    G = np.zeros((9, 8))
    G[:7, :7] = np.eye(7)
    G[7, 7] = G[8, 7] = 1.0
    return G


class PandaDynamics(ArticulatedBody):
    """Franka Panda (7 revolute arm joints, the hand merged into ``link7``, two prismatic fingers).

    ``coupled_fingers=True`` (default): 8 coordinates, the fingers move together (``s`` = each finger's
    slide, the Panda hand's mechanism; franka_description: ``finger_joint2`` mimics ``finger_joint1``);
    False: 9 independent coordinates (as the MJCF joints without the soft equality)."""

    def __init__(self, *, base=(0.0, 0.0, 0.0), coupled_fingers: bool = True, backend: str = "numba",
                 gravity=(0.0, 0.0, -G_STD), tree: TreeModel | None = None) -> None:
        tree = panda_tree(base=base, gravity=gravity) if tree is None else tree   # tree: e.g. with_payload(...)
        super().__init__(tree, finger_coupling() if coupled_fingers else None, backend)
        self.coupled_fingers = coupled_fingers
        self.n_arm = 7
