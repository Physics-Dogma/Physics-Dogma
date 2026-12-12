"""Rigid-rigid contact and joint limits for our own dynamic Panda: Moreau-Jean time stepping (Phase 3).

**Time stepping.** The velocity-level, impulse-based scheme of Moreau and Jean (J. J. Moreau, "Unilateral contact
and dry friction in finite freedom dynamics", in *Nonsmooth Mechanics and Applications*, CISM 302, Springer 1988;
M. Jean, Comput. Methods Appl. Mech. Engrg. 177 (1999) 235-257; V. Acary and B. Brogliato, *Numerical Methods for
Nonsmooth Dynamical Systems*, Springer 2008, sec. 10.1), with ``theta = 1`` so that it is exactly the Phase 1
integrator of the arm (:meth:`~src.robot.dynamics.ArticulatedBody.step`) plus the contact impulses ``J^T P``:

    W (v1 - v0) = h (tau - h_b(q0, v0) - D v0 - h K v0) + J^T P,     W = M + h (D + B) + h^2 K,
    q1 = q0 + h v1,

``M`` from the CRBA, ``D`` the joint damping, ``K``, ``B`` the implicit stiffness / damping of the coupling forces
(the condensed FEM interface tangent of Phase 2; zero otherwise). Free rigid bodies (a cup, a block) have
``W = diag(m I, I_world)``, the explicit gyroscopic term and ``R1 = exp(h [w1]) R0``. The unconstrained step gives
the free velocity ``v_f``; with the contact Jacobians ``J`` (normal and two tangents per contact, one row per joint
limit) the impulses solve the one-step problem of :mod:`src.robot.nonsmooth_kernels` on the Delassus operator
``G = J W^-1 J^T`` (``W`` the arm's own matrix of the step; the arm and the free bodies are independent blocks of
``W``):

* Signorini with Newton's impact law at velocity level: ``0 <= P_n _|_ u_n1 + e min(u_n0, 0) >= 0`` (``u_n0`` the
  normal velocity at the start of the step, ``e`` the restitution coefficient of the pair);
* Coulomb friction on the disk (the exact cone; no pyramid): ``|P_t| <= mu P_n``, sliding opposite to ``u_t1``;
* joint position limits ``q_lo <= q <= q_hi`` as scalar unilateral constraints in the same problem (no friction,
  ``e = 0``); velocity limits stay in the controller (:mod:`src.robot.control`).

**Index set.** A contact (or limit) takes part in the step when it would close within the step under the free
motion, ``g0 + h u_nf <= 0`` (``g0`` the gap at the start of the step from the narrow phase,
:mod:`src.robot.collision`), the activation of the Moreau-Jean scheme with the predicted rather than the old velocity
(so that a resting body under gravity stays in the index set and does not alternate). The step is first order: an
impact is resolved at the step whose free motion would close the gap, i.e. up to ``h |u_n|`` before the surfaces
touch.

**Drift.** The velocity-level scheme keeps ``u_n1 >= 0`` but not ``g >= 0`` exactly (nonlinear geometry, rotating
bodies). Post-stabilisation by projection (M. B. Cline and D. K. Pai, "Post-stabilization for rigid body simulation
with contact and constraints", ICRA 2003; V. Acary, "Projected event-capturing time-stepping schemes for nonsmooth
mechanical systems with unilateral contact and Coulomb's friction", Comput. Methods Appl. Mech. Engrg. 256 (2013)
224-250): after the step, the configuration is corrected by ``dq = W^-1 J_n^T mu`` with ``0 <= mu _|_ g1 + G_nn mu
>= 0`` for the constraints that penetrate by more than ``proj_tol`` (one Gauss-Newton step of the projection onto
``g >= 0`` in the metric of ``W``); the velocities are not changed, so the stabilisation injects no kinetic energy
(unlike Baumgarte's velocity bias). No Baumgarte term is used.

**When nothing is active** the step is exactly the arm's Phase 1/2 step (same call, same floating-point operations):
results without an active contact are unchanged bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .collision import Contact, Geom, collide, tangent_basis
from .nonsmooth_kernels import newton_ac, pgs, velocity_residual

G_STD = 9.80665


def expm_so3(w) -> np.ndarray:
    """Rotation ``exp([w])`` (Rodrigues)."""
    th = float(np.linalg.norm(w))
    if th < 1e-14:
        return np.eye(3)
    a = np.asarray(w, float) / th
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def skew(v) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


# ----------------------------------------------------------------------------- materials
@dataclass
class Materials:
    """Friction coefficient and restitution of each pair of materials (they are properties of the pair, not of one
    surface): ``pairs[(a, b)] = (mu, e)`` or ``(mu, e, k)``, unordered; ``default`` for the pairs not listed.

    ``k`` [N/m]: normal stiffness per contact point of a compliant layer (the elastomer pad of the Panda fingers). A
    rigid flat face on a flat face is statically indeterminate: the normal force distribution over its contact points
    is not defined by the rigid model and the solver's choice can carry locked-in moments. With the layer the normal
    law of the point is the backward-Euler spring on the end-of-step gap, ``P_n / h = k max(0, -(g0 + h u_n1))``, i.e.
    ``0 <= P_n _|_ u_n1 + P_n / (h^2 k) + g0 / h >= 0`` (the regularised Moreau-Jean step of C. Lacoursiere, *Ghosts
    and machines: regularized variational methods for interactive simulations of multibodies with dry frictional
    contacts*, PhD thesis, Umea University 2007, with the layer's physical stiffness and no damping term); for equal
    ``k`` at all points of a flat face this gives the elastic (Winkler) distribution, independent of the value of ``k``,
    and a compression ``F / k``. The tangential law stays rigid (a tangential regularisation without the stick
    displacement would creep)."""

    pairs: dict = field(default_factory=dict)
    default: tuple = (0.5, 0.0)

    def __call__(self, a: str, b: str) -> tuple:
        v = self.pairs.get((a, b), self.pairs.get((b, a), self.default))
        return (v[0], v[1], v[2] if len(v) > 2 else None)


# ----------------------------------------------------------------------------- free rigid body
@dataclass
class FreeBody:
    """A 6-DOF rigid body. Reference frame: rotation ``R`` (body -> world) and origin ``o``; the centre of mass at
    ``com`` (reference frame), inertia ``I_com`` about it (reference axes); ``geoms`` in the reference frame. State:
    ``x`` (COM, world), ``R``, ``v`` (COM velocity, world), ``w`` (angular velocity, world)."""

    name: str
    mass: float
    I_com: np.ndarray
    R: np.ndarray
    o: np.ndarray
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    geoms: list = field(default_factory=list)
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    w: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gravity: bool = True

    def __post_init__(self) -> None:
        self.I_com = np.asarray(self.I_com, float).reshape(3, 3)
        self.R = np.asarray(self.R, float).reshape(3, 3).copy()
        self.com = np.asarray(self.com, float).reshape(3)
        self.x = np.asarray(self.o, float).reshape(3) + self.R @ self.com
        self.v = np.asarray(self.v, float).copy()
        self.w = np.asarray(self.w, float).copy()

    @property
    def origin(self) -> np.ndarray:
        return self.x - self.R @ self.com

    def inertia_world(self, R=None) -> np.ndarray:
        R = self.R if R is None else R
        return R @ self.I_com @ R.T

    def state(self) -> tuple:
        return self.x.copy(), self.R.copy(), self.v.copy(), self.w.copy()

    def set_state(self, s) -> None:
        self.x, self.R, self.v, self.w = (np.asarray(a, float).copy() for a in s)

    def energy(self, g) -> tuple[float, float]:
        Iw = self.inertia_world()
        return 0.5 * self.mass * float(self.v @ self.v) + 0.5 * float(self.w @ Iw @ self.w), -self.mass * float(g @ self.x)


# ----------------------------------------------------------------------------- results
@dataclass
class StepResult:
    z1: np.ndarray | None
    zd1: np.ndarray | None
    bodies: list            # new (x, R, v, w) of each free body
    contacts: list          # active contacts: dicts (pair, p, n, g0, P (n, t1, t2), u1)
    limits: list            # active joint limits: (coordinate, side, g0, P, u1)
    n_active: int = 0
    iterations: int = 0        # PGS sweeps
    newton: int = 0            # Newton iterations of the polish (0: PGS met the tolerance)
    residual: float = 0.0      # velocity residual of the accepted impulses [m/s] (nonsmooth_kernels.velocity_residual)
    hist: np.ndarray | None = None
    proj_before: float = 0.0   # largest penetration after the velocity step [m] (limits: [rad] or [m])
    proj_after: float = 0.0    # ... after the projection
    impulse_gen: np.ndarray | None = None   # J^T P on the arm (generalised impulse, z coordinates)
    warm: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- world
class RigidWorld:
    """Moreau-Jean stepper for an articulated arm (optional), free rigid bodies and static geometry (see the module
    docstring).

    ``arm``: an :class:`~src.robot.dynamics.ArticulatedBody`; ``arm_geoms``: list of ``(tree body index, Geom)`` (index
    -1: the fixed base); ``self_pairs``: pairs of indices into ``arm_geoms`` checked for self-collision;
    ``arm_static_exclude``: indices of arm geoms not checked against the static geometry (the base standing on the
    table); ``static``: list of Geoms in the world frame; ``bodies``: list of :class:`FreeBody`;
    ``limits``: ``(lo, hi)`` arrays of the arm's coordinates (``None``: no joint limits)."""

    def __init__(self, *, arm=None, arm_geoms=(), self_pairs=(), arm_static_exclude=(), static=(), bodies=(),
                 materials: Materials | None = None, limits=None, gravity=(0.0, 0.0, -G_STD), margin: float = 0.005,
                 tol: float = 1e-12, max_iter: int = 30, local_iter: int = 3, project: bool = True,
                 vtol: float = 1e-8, newton_iter: int = 30,
                 proj_tol: float = 1e-6, warm_start: bool = True, warm_radius: float = 2e-3,
                 arm_body_exclude=(), limit_margin: float = 0.05) -> None:
        self.arm = arm
        self.n_arm = 0 if arm is None else arm.n
        self.arm_geoms = list(arm_geoms)
        self.static = list(static)
        self.bodies = list(bodies)
        self.materials = materials or Materials()
        self.gravity = np.asarray(gravity, float)
        self.margin, self.tol, self.max_iter, self.local_iter = float(margin), float(tol), int(max_iter), int(local_iter)
        self.vtol, self.newton_iter = float(vtol), int(newton_iter)   # [m/s] accepted velocity residual; Newton cap
        self.max_iter_fallback = 200   # Gauss-Seidel sweeps when the polish from the capped iterate fails
        self.project, self.proj_tol = bool(project), float(proj_tol)
        self.warm_start, self.warm_radius = bool(warm_start), float(warm_radius)
        self.warm_tangent = False
        self.limit_margin = float(limit_margin)   # [rad] or [m]: limits closer than this enter the one-step problem
        self.limits = None if limits is None else (np.asarray(limits[0], float), np.asarray(limits[1], float))
        self.N = self.n_arm + 6 * len(self.bodies)
        # candidate pairs: (kindA, ownerA, geomA, kindB, ownerB, geomB); owner kinds 's' static, 'a' arm, 'b' body
        P = []
        ex = set(arm_static_exclude)
        for i, g in enumerate(self.static):
            for j, (b, ga) in enumerate(self.arm_geoms):
                if j not in ex:
                    P.append(("s", -1, g, "a", j, ga))
            for k, body in enumerate(self.bodies):
                for gb in body.geoms:
                    P.append(("s", -1, g, "b", k, gb))
        abx = set(arm_body_exclude)
        for j, (b, ga) in enumerate(self.arm_geoms):
            for k, body in enumerate(self.bodies):
                if (j, k) in abx:
                    continue
                for gb in body.geoms:
                    P.append(("a", j, ga, "b", k, gb))
        for k1 in range(len(self.bodies)):
            for k2 in range(k1 + 1, len(self.bodies)):
                for g1 in self.bodies[k1].geoms:
                    for g2 in self.bodies[k2].geoms:
                        P.append(("b", k1, g1, "b", k2, g2))
        for i, j in self_pairs:
            P.append(("a", i, self.arm_geoms[i][1], "a", j, self.arm_geoms[j][1]))
        self.pairs = P
        # geom table for the vectorised broad phase: every geom once, with its owner
        tab, key = [], {}
        for g in self.static:
            key[("s", -1, id(g))] = len(tab)
            tab.append(("s", -1, g))
        for j, (b, g) in enumerate(self.arm_geoms):
            key[("a", j, id(g))] = len(tab)
            tab.append(("a", j, g))
        for k, body in enumerate(self.bodies):
            for g in body.geoms:
                key[("b", k, id(g))] = len(tab)
                tab.append(("b", k, g))
        self.gtab = tab
        self.pA = np.array([key[(ka, oa, id(ga))] for ka, oa, ga, kb, ob, gb in P], np.int64)
        self.pB = np.array([key[(kb, ob, id(gb))] for ka, oa, ga, kb, ob, gb in P], np.int64)
        self.gbound = np.array([g.bound for _, _, g in tab])
        self.gplane = np.array([g.kind == "plane" for _, _, g in tab])
        self.arm_host = np.array([b for b, _ in self.arm_geoms], np.int64)
        self.arm_gR = np.array([g.R for _, g in self.arm_geoms]).reshape(-1, 3, 3)
        self.arm_gp = np.array([g.p for _, g in self.arm_geoms]).reshape(-1, 3)
        self.margin0 = 5e-4    # [m] detection margin beyond twice the predicted motion of the two geoms over the step
        self._init_coherence()
        self.warm: dict = {}
        self.stats = {"steps": 0, "active_steps": 0, "iterations": [], "newton": [], "residual": [], "n_active": [],
                      "proj_before": [], "proj_after": []}
        # native step (src/robot/robot_native.py, cpp/robot): the same step in one C++ call; RSIM_ROBOT_NATIVE=0 or no
        # compiled module: this Python implementation (the reference). Subclasses keep the Python path.
        self._nat, self._nat_arm, self._nat_params, self._nat_serial = None, None, None, 0
        if type(self) is RigidWorld:
            from . import robot_native

            if robot_native.enabled():
                self._nat = robot_native.build(self)
                self._nat_arm, self._nat_params = self.arm, robot_native.params(self)

    @property
    def native(self) -> bool:
        """True if :meth:`step` runs the native step (:mod:`src.robot.robot_native`)."""
        return self._nat is not None

    @property
    def last_problem(self):
        """The one-step problem ``(G, c, bstart, bsize, mus, P_warm)`` of the last step that formed one."""
        if self.__dict__.get("_lp_native"):
            self._last_problem = self._nat.last_problem()
            self._lp_native = False
        return self.__dict__.get("_last_problem")

    @last_problem.setter
    def last_problem(self, v) -> None:
        self._lp_native = False
        self._last_problem = v

    # ------------------------------------------------------------ geometry
    # ------------------------------------------------------------ temporal coherence of the broad phase
    def _init_coherence(self) -> None:
        """Exact skipping of far pairs: for every pair of static and arm geoms a lower bound ``lb`` of its gap at the
        configuration ``zref`` of its last check; the motion of a geom between two configurations is bounded by
        ``sum_k |dz_k| L[g, k]`` (``L``: for each joint of the geom's chain, the length of the chain from the joint to
        the geom plus the geom's extent, configuration independent; slides 1). A pair whose ``lb`` minus the motion of
        both geoms since ``zref`` and over the step exceeds its margin cannot be a candidate and is not evaluated; the
        candidates, and so the results, are the same as with the full broad phase."""
        self.coherent = self.arm is not None and bool(self.arm_geoms)
        P = len(self.pairs)
        kinds = [(pr[0], pr[3]) for pr in self.pairs]
        self._eligible = np.array([a != "b" and b != "b" for a, b in kinds], dtype=bool)
        self._lb = np.full(P, -np.inf)
        if not self.coherent:
            return
        tree, G = self.arm.tree, self.arm.G
        nq = tree.n
        span = np.zeros(nq)          # upper bound of the distance from the parent's origin to body i's origin
        for i in range(nq):
            span[i] = float(np.linalg.norm(tree.p_tree[i]))
            if tree.jtype[i] == 1 and np.isfinite(tree.q_max[i]):
                span[i] += max(abs(tree.q_min[i]), abs(tree.q_max[i]))
        ng = len(self.gtab)
        Lq = np.zeros((ng, nq))
        ns = len(self.static)
        for j, (b, g) in enumerate(self.arm_geoms):
            if b < 0:
                continue
            ext = float(np.linalg.norm(g.p)) + g.bound
            chain, i = [], b
            while i >= 0:
                chain.append(i)
                i = tree.parent[i]
            for i in chain:
                if tree.jtype[i] == 1:
                    Lq[ns + j, i] = 1.0
                else:
                    # from joint i's origin (body i's origin) down the chain to body b, then within b
                    path, k = 0.0, b
                    while k != i:
                        path += span[k]
                        k = tree.parent[k]
                    Lq[ns + j, i] = path + ext
        self._Lz = Lq @ np.abs(G)                      # (geoms, n_z)
        self._zref = np.zeros((P, self.n_arm))

    def _motion_bound(self, dz_abs):
        """(geoms,) bound of each geom's displacement for joint changes ``|dz|`` (rows: the same change for all)."""
        return self._Lz @ dz_abs

    def geom_poses(self, z, body_states, arm_poses=None, poses_only_arm=False):
        """World rotation (G, 3, 3) and origin (G, 3) of every geom of the table ``gtab`` (``poses_only_arm``: the
        free bodies' entries are left unset)."""
        n = len(self.gtab)
        R = np.empty((n, 3, 3))
        p = np.empty((n, 3))
        ns, na = len(self.static), len(self.arm_geoms)
        for i, g in enumerate(self.static):
            R[i], p[i] = g.R, g.p
        if na:
            if arm_poses is None:
                arm_poses = self.arm.poses(z)
            Rw, pw = arm_poses
            host = self.arm_host
            Rb = np.where((host < 0)[:, None, None], self.arm.tree.base_R, Rw[np.maximum(host, 0)])
            pb = np.where((host < 0)[:, None], self.arm.tree.base_p, pw[np.maximum(host, 0)])
            R[ns:ns + na] = Rb @ self.arm_gR
            p[ns:ns + na] = np.einsum("kij,kj->ki", Rb, self.arm_gp) + pb
        i = ns + na
        for k, body in enumerate(self.bodies):
            if poses_only_arm:
                break
            x, Rk = body_states[k][0], body_states[k][1]
            o = x - Rk @ body.com
            for g in body.geoms:
                R[i], p[i] = Rk @ g.R, Rk @ g.p + o
                i += 1
        return R, p, arm_poses

    def detect(self, z=None, body_states=None, margin=None, pairs=None, disp=None, poses=None, bounds=None):
        """Candidate contacts ``(pair index, Contact)`` at the configuration ``z`` and body states (default: the bodies'
        present states): every pair (or the pair indices ``pairs``) whose gap is below its margin, ``margin`` (a
        constant) or, with ``disp`` (the predicted displacement bound of each geom over the step), ``margin0 + 2 (disp_A
        + disp_B)``. Bounding spheres first (vectorised), then the narrow phase of :mod:`src.robot.collision`."""
        body_states = [b.state() for b in self.bodies] if body_states is None else body_states
        R, p, arm_poses = self.geom_poses(z, body_states) if poses is None else poses
        idx = np.arange(len(self.pairs)) if pairs is None else np.asarray(pairs, np.int64)
        if len(idx) == 0:
            return [], arm_poses
        A, B = self.pA[idx], self.pB[idx]
        if disp is not None:
            mg = self.margin0 + 2.0 * (disp[A] + disp[B])
        else:
            mg = np.full(len(idx), self.margin if margin is None else float(margin))
        plane = self.gplane[A]
        d = np.where(plane, np.einsum("ki,ki->k", R[A][:, :, 2], p[B] - p[A]),
                     np.linalg.norm(p[B] - p[A], axis=1) - self.gbound[A])
        keep = np.nonzero(d <= self.gbound[B] + mg)[0]
        if bounds is not None:   # lower bounds of the gaps at this configuration (temporal coherence, see above)
            lbq = d - self.gbound[B]
            for q in range(len(idx)):
                if not self._eligible[idx[q]] or lbq[q] > 0.05:
                    continue
                lbq[q] = max(lbq[q], self._pair_lower_bound(A[q], B[q], R, p))
            bounds[idx] = lbq
        out = []
        for q in keep:
            ip = int(idx[q])
            a, b = A[q], B[q]
            for ct in collide(self.gtab[a][2], R[a], p[a], self.gtab[b][2], R[b], p[b], float(mg[q])):
                out.append((ip, ct))
        return out, arm_poses

    def _pair_lower_bound(self, a, b, R, p) -> float:
        """A lower bound of the gap of geoms ``a``, ``b`` (table indices) at the poses ``R``, ``p``: plane against a hull
        or box, the exact gap of its lowest point; else the separating-axis bound of the boxes that contain them."""
        from .collision import _box_of
        from .gjk import boxes_gap_lower_bound

        ga, gb = self.gtab[a][2], self.gtab[b][2]
        if ga.kind == "plane":
            n = R[a][:, 2]
            if gb.kind == "hull":
                return float(((gb.verts @ R[b].T + p[b] - p[a]) @ n).min() - gb.size[0])
            if gb.kind == "box":
                from .collision import box_corners
                return float(((box_corners(p[b], R[b], np.asarray(gb.size)) - p[a]) @ n).min())
            return -np.inf
        bA, bB = _box_of(ga, R[a], p[a]), _box_of(gb, R[b], p[b])
        if bA is None or bB is None:
            return -np.inf
        return float(boxes_gap_lower_bound(bA[0], np.ascontiguousarray(bA[1]), bA[2], bB[0], np.ascontiguousarray(bB[1]),
                                           bB[2]))

    # ------------------------------------------------------------ jacobians
    def _arm_point_jacobians(self, cands, z, arm_poses) -> dict:
        """``J_v`` (3, n) of every arm-side contact point, ``{(candidate index, side): J_v}``, evaluated per arm body for
        all its points at once (the same formula as :meth:`~src.robot.dynamics.ArticulatedBody.point_jacobian`)."""
        if self.arm is None or not cands:
            return {}
        groups = {}
        for q, (ip, ct) in enumerate(cands):
            pr = self.pairs[ip]
            for side, (kind, owner) in enumerate(((pr[0], pr[1]), (pr[3], pr[4]))):
                if kind == "a" and self.arm_geoms[owner][0] >= 0:
                    groups.setdefault(self.arm_geoms[owner][0], []).append((q, side, ct.p))
        if not groups:
            return {}
        tree, Rw, pw = self.arm.tree, arm_poses[0], arm_poses[1]
        if not hasattr(self, "_chains"):
            self._chains = {}
        out = {}
        for b, items in groups.items():
            chain = self._chains.get(b)
            if chain is None:
                chain, i = [], b
                while i >= 0:
                    chain.append(i)
                    i = tree.parent[i]
                chain = self._chains[b] = np.asarray(chain, np.int64)
            a = np.einsum("kij,kj->ki", Rw[chain], tree.axis[chain])          # joint axes (world)
            X = np.array([x for _, _, x in items])                           # (m, 3)
            r = X[:, None, :] - pw[chain][None, :, :]                       # (m, c, 3)
            hinge = (tree.jtype[chain] == 0)[None, :, None]
            lin = np.where(hinge, np.cross(a[None, :, :], r), a[None, :, :])  # (m, c, 3)
            Jv = np.zeros((len(items), 3, tree.n))
            Jv[:, :, chain] = lin.transpose(0, 2, 1)
            Jv = Jv @ self.arm.G
            for k, (q, side, _) in enumerate(items):
                out[(q, side)] = Jv[k]
        return out

    def _point_rows(self, kind, owner, x, z, arm_poses, body_states, dirs, Jv=None) -> np.ndarray:
        """Rows ``d_k^T (velocity of the point x of the owner)`` for the directions ``dirs`` (3, 3) -> (3, N)."""
        Jr = np.zeros((len(dirs), self.N))
        if kind == "s":
            return Jr
        if kind == "a":
            b = self.arm_geoms[owner][0]
            if b < 0:
                return Jr
            if Jv is None:
                Jv, _ = self.arm.point_jacobian(z, self.arm.tree.names[b], x, arm_poses)
            Jr[:, :self.n_arm] = dirs @ Jv
            return Jr
        s = self.n_arm + 6 * owner
        r = x - body_states[owner][0]
        Jr[:, s:s + 3] = dirs
        Jr[:, s + 3:s + 6] = dirs @ skew(r).T       # d . (w x r) = (r x d) . w, row (r x d)^T = d^T [r]x^T
        return Jr

    # ------------------------------------------------------------ one step
    def step(self, z=None, zd=None, tau=None, h: float = 1e-3, *, terms=None, K=None, B=None, f_ext=None,
             body_loads=None, commit_bodies: bool = False) -> StepResult:
        """One Moreau-Jean step of ``h``; returns the new arm state and body states (not committed unless
        ``commit_bodies``; :meth:`commit` commits a result). ``terms`` = ``(M, h_b)`` of the arm at the step start
        (the explicit generalised force, e.g. the coupling force ``-Q_c``, already in ``h_b``); ``body_loads[k]`` =
        ``(force, point, torque)`` lists of world loads on free body ``k`` held over the step."""
        if self._nat is not None:
            return self._step_native(z, zd, tau, h, terms, K, B, f_ext, body_loads, commit_bodies)
        arm = self.arm
        nA = self.n_arm
        # ---- free step
        if arm is not None:
            z, zd = np.asarray(z, float), np.asarray(zd, float)
            z1f, zd1f = arm.step(z, zd, tau, h, f_ext, K=K, B=B, terms=terms)
        bs0 = [b.state() for b in self.bodies]
        vf = np.zeros(self.N)
        v0 = np.zeros(self.N)
        if arm is not None:
            vf[:nA], v0[:nA] = zd1f, zd
        Minv = []
        for k, b in enumerate(self.bodies):
            x, R, v, w = bs0[k]
            Iw = b.inertia_world(R)
            F, T = np.zeros(3), np.zeros(3)
            for ld in (body_loads[k] if body_loads is not None and k < len(body_loads) and body_loads[k] else ()):
                F = F + np.asarray(ld[0], float)
                T = T + np.cross(np.asarray(ld[1], float) - x, ld[0]) + (np.asarray(ld[2], float) if len(ld) > 2 and ld[2] is not None else 0.0)
            gF = b.mass * self.gravity if b.gravity else 0.0
            s = nA + 6 * k
            vf[s:s + 3] = v + h * (gF + F) / b.mass
            Iinv = np.linalg.inv(Iw)
            vf[s + 3:s + 6] = w + h * (Iinv @ (T - np.cross(w, Iw @ w)))
            v0[s:s + 3], v0[s + 3:s + 6] = v, w
            Minv.append(Iinv)
        # ---- one-step problem: every candidate within the detection margin. Index set of the Moreau-Jean scheme
        # (the free motion would close the gap within the step): Signorini at velocity level with Newton's impact law,
        # u_n1 >= -e min(u_n0, 0). Candidates outside it (gap open, not closing under the free motion, but other
        # impulses may push them shut: stacks, chains, a body between two others): the Stewart-Trinkle condition of
        # no penetration at the end of the step, u_n1 >= -g0 / h.
        check = None
        if self.coherent:
            step_bound = self._motion_bound(np.abs(z1f - z))                # this step's free motion, per geom
            el = self._eligible
            dzp = np.abs(z[None, :] - self._zref)                            # since each pair's last check
            mv = np.einsum("pk,pk->p", dzp, self._Lz[self.pA]) + np.einsum("pk,pk->p", dzp, self._Lz[self.pB])
            sAB = step_bound[self.pA] + step_bound[self.pB]
            far = el & (self._lb - mv - sAB > self.margin0 + 2.0 * sAB)
            check = np.nonzero(~far)[0]
            self.stats["skipped"] = self.stats.get("skipped", 0) + int(far.sum())
        if check is not None and len(check) == 0:   # nothing within reach: no poses, no narrow phase
            cands, arm_poses = [], None
        else:
            disp = np.zeros(len(self.gtab))   # bound of each geom's motion over the free step
            ns, na = len(self.static), len(self.arm_geoms)
            poses0 = self.geom_poses(z, bs0)
            if na:
                R0, p0, ap0 = poses0
                R1, p1, _ = self.geom_poses(z1f, bs0, poses_only_arm=True)
                ang = np.arccos(np.clip(0.5 * (np.einsum("kij,kij->k", R0[ns:ns + na], R1[ns:ns + na]) - 1.0), -1.0, 1.0))
                disp[ns:ns + na] = np.linalg.norm(p1[ns:ns + na] - p0[ns:ns + na], axis=1) + ang * self.gbound[ns:ns + na]
            i = ns + na
            for k, b in enumerate(self.bodies):
                s0 = nA + 6 * k
                dk = h * (np.linalg.norm(vf[s0:s0 + 3]) + np.linalg.norm(vf[s0 + 3:s0 + 6]) * max(
                    np.linalg.norm(g.p - b.com) + g.bound for g in b.geoms)) if b.geoms else 0.0
                disp[i:i + len(b.geoms)] = dk
                i += len(b.geoms)
            cands, arm_poses = self.detect(z, bs0, disp=disp, poses=poses0, pairs=check,
                                           bounds=self._lb if self.coherent else None)
            if self.coherent:   # the checked pairs: their lower bounds were refreshed at z
                sel = check[self._eligible[check]]
                self._zref[sel] = z
        self._cand_pairs = sorted({ip for ip, _ in cands})
        rows, blocks, info = [], [], []
        jac = self._arm_point_jacobians(cands, z, arm_poses)     # one batched evaluation per arm body
        for q, (ip, ct) in enumerate(cands):
            ka, oa, ga, kb, ob, gb = self.pairs[ip]
            n = ct.n
            t1, t2 = tangent_basis(n)
            D = np.stack([n, t1, t2])
            Jr = (self._point_rows(kb, ob, ct.p, z, arm_poses, bs0, D, jac.get((q, 1)))
                  - self._point_rows(ka, oa, ct.p, z, arm_poses, bs0, D, jac.get((q, 0))))
            if not np.any(Jr):
                continue
            unf = float(Jr[0] @ vf)
            mu, e, kc = self.materials(ga.material, gb.material)
            mj = ct.g + h * unf <= 0.0
            un0 = float(Jr[0] @ v0)
            if kc is not None:      # compliant layer: spring on the end-of-step gap (no restitution, no projection)
                e, off = 0.0, ct.g / h
            else:
                off = e * min(un0, 0.0) if mj else max(ct.g, 0.0) / h
            rows.append(Jr)
            blocks.append((3, mu))
            info.append(("c", ip, ct, D, e if mj else 0.0, un0, self._local_point(ip, ct.p, z, arm_poses, bs0), off, mj,
                         0.0 if kc is None else 1.0 / (h * h * kc)))
        if self.limits is not None and arm is not None:
            lo, hi = self.limits
            for i in range(nA):
                for side, g0, sgn in ((-1, z[i] - lo[i], 1.0), (1, hi[i] - z[i], -1.0)):
                    if not np.isfinite(g0) or g0 > self.limit_margin:
                        continue
                    mj = g0 + h * sgn * zd1f[i] <= 0.0
                    Jr = np.zeros((1, self.N))
                    Jr[0, i] = sgn
                    rows.append(Jr)
                    blocks.append((1, 0.0))
                    info.append(("l", i, side, g0, 0.0, sgn * zd[i], None, 0.0 if mj else max(g0, 0.0) / h, mj, 0.0))
        self.stats["steps"] += 1
        if not rows:
            res = StepResult(z1f if arm is not None else None, zd1f if arm is not None else None, [], [], [])
            res.bodies = [self._integrate(k, vf, h) for k in range(len(self.bodies))]
            res.impulse_gen = np.zeros(nA)
            self._last = None
            if commit_bodies:
                self.commit(res)
            return res
        J = np.vstack(rows)
        m = J.shape[0]
        # ---- Delassus operator G = J W^-1 J^T (blockwise W)
        X = np.zeros((self.N, m))
        if arm is not None:
            Wa = self._arm_W(z, zd, h, terms, K, B)
            JaT = J[:, :nA].T
            if np.any(JaT):
                X[:nA] = self._solve_arm(Wa, JaT)
        for k, b in enumerate(self.bodies):
            s = nA + 6 * k
            Jb = J[:, s:s + 6]
            if np.any(Jb):
                X[s:s + 3] = Jb[:, :3].T / b.mass
                X[s + 3:s + 6] = Minv[k] @ Jb[:, 3:].T
        G = J @ X
        r = 0
        for (sz, _), inf in zip(blocks, info):
            G[r, r] += inf[9]      # compliance of a compliant layer (normal row only)
            r += sz
        c = J @ vf
        bstart, bsize, mus = [], [], []
        r = 0
        for (sz, mu), inf in zip(blocks, info):
            bstart.append(r)
            bsize.append(sz)
            mus.append(mu)
            c[r] += inf[7]       # Newton impact law (index set) or the gap of the end of the step (outside it)
            r += sz
        bstart, bsize, mus = np.array(bstart, np.int64), np.array(bsize, np.int64), np.array(mus, float)
        P = self._warm(info, bstart, h) if self.warm_start else np.zeros(m)
        hist = np.zeros(self.max_iter)
        P_ws = P.copy()
        vhist = np.zeros(self.max_iter)
        it = pgs(G, c, bstart, bsize, mus, P, self.max_iter, self.tol, self.local_iter, hist, self.vtol, vhist)
        vres = velocity_residual(G, c, bstart, bsize, mus, P)
        n_newton = 0
        if vres > self.vtol:   # polish by the semismooth Newton of the Alart-Curnier function (redundant contacts)
            Pn, n_newton, vn = newton_ac(G, c, bstart, bsize, mus, P, self.vtol, self.newton_iter)
            if vn < vres:
                P, vres = Pn, vn
            if vres > self.vtol and self.max_iter_fallback > self.max_iter:
                # Newton did not reach the tolerance from the capped Gauss-Seidel iterate: more sweeps from the better
                # iterate, then the polish again (the tolerance is kept; only hard steps pay for it)
                P2 = P.copy()
                h2, v2 = np.zeros(self.max_iter_fallback), np.zeros(self.max_iter_fallback)
                it += pgs(G, c, bstart, bsize, mus, P2, self.max_iter_fallback, self.tol, self.local_iter, h2, self.vtol, v2)
                r2 = velocity_residual(G, c, bstart, bsize, mus, P2)
                if r2 > self.vtol:
                    P3, n2, r3 = newton_ac(G, c, bstart, bsize, mus, P2, self.vtol, self.newton_iter)
                    n_newton += n2
                    if r3 < r2:
                        P2, r2 = P3, r3
                if r2 < vres:
                    P, vres = P2, r2
                self.stats["fallback"] = self.stats.get("fallback", 0) + 1
        self.last_problem = (G, c, bstart, bsize, mus, P_ws)
        if not np.any(P):     # no impulse: the free step, unchanged (bit for bit)
            res = StepResult(z1f if arm is not None else None, zd1f if arm is not None else None, [], [], [])
            res.bodies = [self._integrate(k, vf, h) for k in range(len(self.bodies))]
            res.impulse_gen = np.zeros(nA)
            res.n_active, res.iterations = len(blocks), int(it)
            if self.project:
                self._project(res, h, terms, K, B, zd)
            if commit_bodies:
                self.commit(res)
            return res
        v1 = vf + X @ P
        u1 = G @ P + c
        res = StepResult(None, None, [], [], [])
        res.n_active, res.iterations, res.hist = len(blocks), int(it), hist[:it].copy()
        res.vhist = vhist[:it].copy()
        res.residual, res.newton = vres, n_newton
        offs = np.zeros(m)
        for k, inf in enumerate(info):
            offs[bstart[k]] = inf[7] + inf[9] * P[bstart[k]]
        u1 = u1 - offs        # the post-step relative velocity (without the restitution / gap offset)
        res.impulse_gen = J[:, :nA].T @ P if nA else np.zeros(0)
        if arm is not None:
            res.zd1 = v1[:nA].copy()
            res.z1 = z + h * res.zd1
        res.bodies = [self._integrate(k, v1, h) for k in range(len(self.bodies))]
        warm = {}
        for k, inf in enumerate(info):
            i0 = bstart[k]
            if inf[0] == "c":
                _, ip, ct, D, e, un0, lp, off, mj, _ = inf
                Pk = P[i0:i0 + 3].copy()
                res.contacts.append({"pair": ip, "p": ct.p, "n": ct.n, "g0": ct.g, "P": Pk, "u1": u1[i0:i0 + 3].copy(),
                                     "u0n": un0, "e": e, "mu": float(mus[k]), "index_set": bool(mj)})
                warm.setdefault(("c", ip), []).append((lp, D.T @ Pk / h))   # world impulse per unit time (a force)
            else:
                _, i, side, g0, _, u0, _, off, mj, _ = inf
                res.limits.append({"coord": i, "side": side, "g0": g0, "P": float(P[i0]), "u1": float(u1[i0]),
                                   "index_set": bool(mj)})
                warm[("l", i, side)] = float(P[i0]) / h
        res.warm = warm
        # ---- post-stabilisation (projection of the configuration, velocities unchanged)
        if self.project:
            self._project(res, h, terms, K, B, zd)
        self.stats["active_steps"] += 1
        for key, val in (("iterations", res.iterations), ("newton", res.newton), ("residual", res.residual),
                         ("n_active", res.n_active),
                         ("proj_before", res.proj_before), ("proj_after", res.proj_after)):
            self.stats[key].append(val)
        if commit_bodies:
            self.commit(res)
        return res

    def _step_native(self, z, zd, tau, h, terms, K, B, f_ext, body_loads, commit_bodies):
        """:meth:`step` by the native module (same algorithm; see :mod:`src.robot.robot_native`): the arm's free step and
        its matrix ``W`` of the step are the Python calls of the reference, the rest is one native call."""
        from . import robot_native as rn

        arm = self.arm
        nat = self._nat
        if arm is not self._nat_arm:     # the plant's arm was replaced (e.g. a payload dropped): same kinematics
            if arm is not None:
                rn.set_arm(nat, arm)
            self._nat_arm = arm
        prm = rn.params(self)
        if prm != self._nat_params:      # (solver settings changed after the construction)
            nat.set_params(*rn._param_args(prm))
            self._nat_params = prm
        if arm is not None:
            z, zd = np.asarray(z, float), np.asarray(zd, float)
            z1f, zd1f = arm.step(z, zd, tau, h, f_ext, K=K, B=B, terms=terms)
            W = self._arm_W(z, zd, h, terms, K, B)
            sym = bool(np.array_equal(W, W.T))
        else:
            z = zd = z1f = zd1f = np.zeros(0)
            W, sym = np.zeros((0, 0)), True
        nb = len(self.bodies)
        states = np.empty((nb, 18))
        for k, b in enumerate(self.bodies):
            states[k, 0:3], states[k, 3:12], states[k, 12:15], states[k, 15:18] = b.x, b.R.reshape(9), b.v, b.w
        loads = [rn.body_loads_array(body_loads[k] if body_loads is not None and k < len(body_loads) else None)
                 for k in range(nb)]
        out = nat.step(np.ascontiguousarray(z, float), np.ascontiguousarray(zd, float), np.ascontiguousarray(z1f, float),
                       np.ascontiguousarray(zd1f, float), np.ascontiguousarray(W, float), sym, float(h), states, loads)
        self._nat_serial += 1
        res = rn.NativeStepResult(out, self._nat_serial, arm is not None)
        st = self.stats
        st["steps"] += 1
        if self.coherent:
            st["skipped"] = st.get("skipped", 0) + int(out["skipped"])
        if out["fallback"]:
            st["fallback"] = st.get("fallback", 0) + 1
        if out["active"]:
            self._lp_native = True
        if out["impulse"]:
            st["active_steps"] += 1
            for key in ("iterations", "newton", "residual", "n_active", "proj_before", "proj_after"):
                st[key].append(getattr(res, key))
        if commit_bodies:
            self.commit(res)
        return res

    def _arm_W(self, z, zd, h, terms, K, B):
        arm = self.arm
        M = terms[0] if terms is not None else arm.terms(z, zd)[0]
        W = M + h * arm.D
        if B is not None:
            W = W + h * B
        if K is not None:
            W = W + h * h * K
        return W

    @staticmethod
    def _solve_arm(W, rhs):
        if np.array_equal(W, W.T):
            L = np.linalg.cholesky(W)
            return np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        return np.linalg.solve(W, rhs)

    def _integrate(self, k, v, h):
        b = self.bodies[k]
        s = self.n_arm + 6 * k
        x, R = b.x, b.R
        v1, w1 = v[s:s + 3].copy(), v[s + 3:s + 6].copy()
        R1 = expm_so3(h * w1) @ R
        U, _, Vt = np.linalg.svd(R1)   # keep it a rotation (round-off)
        return (x + h * v1, U @ Vt, v1, w1)

    def _local_point(self, ip, p, z, arm_poses, bs):
        ka, oa = self.pairs[ip][0], self.pairs[ip][1]
        if ka == "s":
            return np.asarray(p, float).copy()
        if ka == "a":
            b = self.arm_geoms[oa][0]
            Rb, pb = (self.arm.tree.base_R, self.arm.tree.base_p) if b < 0 else (arm_poses[0][b], arm_poses[1][b])
            return Rb.T @ (p - pb)
        x, R = bs[oa][0], bs[oa][1]
        return R.T @ (p - x)

    def _warm(self, info, bstart, h):
        """Warm start: the force of the previous step's contact of the same pair nearest to this one (within
        ``warm_radius``, in the frame of body A) times ``h``. Only the normal part by default (``warm_tangent``): where
        the contact is statically indeterminate (several rigid points on one face, two pads on one object) the
        tangential split is not unique, and a warm-started split carries self-equilibrated friction loops of the
        solver's history from step to step, which a rigid model has no physical reason for (they made a rigid cup slip
        1.9 % early in the slip-onset check, docs/DETAILS.md, Phase 3)."""
        P = np.zeros(int(bstart[-1]) + (3 if info[-1][0] == "c" else 1))
        if not self.warm:
            return P
        for k, inf in enumerate(info):
            i0 = bstart[k]
            if inf[0] == "l":
                P[i0] = self.warm.get(("l", inf[1], inf[2]), 0.0) * h
                continue
            prev = self.warm.get(("c", inf[1]))
            if not prev:
                continue
            best, dbest = None, self.warm_radius
            for xl, Fw in prev:
                d = float(np.linalg.norm(xl - inf[6]))
                if d < dbest:
                    best, dbest = Fw, d
            if best is not None:
                Pk = inf[3] @ best * h
                Pk[0] = max(Pk[0], 0.0)
                if not self.warm_tangent:
                    Pk[1:] = 0.0
                P[i0:i0 + 3] = Pk
        return P

    def _project(self, res, h, terms, K, B, zd0):
        """One Gauss-Newton step of the projection onto ``g >= 0`` (normal directions, metric ``W``)."""
        nA = self.n_arm
        z1 = res.z1
        bs1 = res.bodies
        rigid = [ip for ip in self._cand_pairs
                 if self.materials(self.pairs[ip][2].material, self.pairs[ip][5].material)[2] is None]
        if not rigid and (self.limits is None or self.arm is None):
            return
        cands, arm_poses = self.detect(z1, bs1, margin=self.margin0, pairs=rigid)
        rows, gaps = [], []
        for ip, ct in cands:
            ka, oa, ga, kb, ob, gb = self.pairs[ip]
            D = ct.n[None, :]
            Jr = (self._point_rows(kb, ob, ct.p, z1, arm_poses, bs1, D) - self._point_rows(ka, oa, ct.p, z1, arm_poses, bs1, D))
            if np.any(Jr):
                rows.append(Jr)
                gaps.append(ct.g)
        if self.limits is not None and self.arm is not None:
            lo, hi = self.limits
            for i in range(nA):
                for g, sgn in ((z1[i] - lo[i], 1.0), (hi[i] - z1[i], -1.0)):
                    if np.isfinite(g) and g < self.limit_margin:
                        Jr = np.zeros((1, self.N))
                        Jr[0, i] = sgn
                        rows.append(Jr)
                        gaps.append(g)
        pen = float(max(0.0, -min([0.0] + gaps)))
        res.proj_before = res.proj_after = pen
        if pen <= self.proj_tol:
            return
        J = np.vstack(rows)
        g = np.asarray(gaps)
        m = J.shape[0]
        X = np.zeros((self.N, m))
        if self.arm is not None and np.any(J[:, :nA]):
            Wa = self._arm_W(z1, zd0, h, terms, K, B)
            X[:nA] = self._solve_arm(Wa, J[:, :nA].T)
        for k, b in enumerate(self.bodies):
            s = nA + 6 * k
            Jb = J[:, s:s + 6]
            if np.any(Jb):
                X[s:s + 3] = Jb[:, :3].T / b.mass
                X[s + 3:s + 6] = np.linalg.inv(b.inertia_world(bs1[k][1])) @ Jb[:, 3:].T
        Gn = J @ X
        mu = np.zeros(m)
        hist = np.zeros(self.max_iter)
        pgs(Gn, g.copy(), np.arange(m, dtype=np.int64), np.ones(m, np.int64), np.zeros(m), mu, self.max_iter,
            self.tol, 1, hist)
        dq = X @ mu
        if self.arm is not None:
            res.z1 = z1 + dq[:nA]
        new = []
        for k, (x, R, v, w) in enumerate(bs1):
            s = nA + 6 * k
            R1 = expm_so3(dq[s + 3:s + 6]) @ R
            U, _, Vt = np.linalg.svd(R1)
            new.append((x + dq[s:s + 3], U @ Vt, v, w))
        res.bodies = new
        c2, _ = self.detect(res.z1, res.bodies, margin=0.0, pairs=rigid)
        after = [ct.g for _, ct in c2]
        if self.limits is not None and self.arm is not None:
            lo, hi = self.limits
            after += [float(v) for v in np.concatenate([res.z1 - lo, hi - res.z1]) if np.isfinite(v)]
        res.proj_after = float(max(0.0, -min([0.0] + after)))

    def commit(self, res: StepResult) -> None:
        for b, s in zip(self.bodies, res.bodies):
            b.set_state(s)
        if self._nat is not None and getattr(res, "serial", None) is not None:   # native: its warm-start data
            if res.serial != self._nat_serial:
                raise RuntimeError("the native world commits only the result of its last step")
            self._nat.commit_warm()
            self.warm = {}
            return
        self.warm = res.warm if res.warm else {}
