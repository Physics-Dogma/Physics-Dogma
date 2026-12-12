"""Python reference of MuJoCo's cloth step: a 2D flex under the ``discrete`` integrator with soft-constraint contact, solved by
MuJoCo's primal Newton method. Our own implementation (no MuJoCo at run time); the C++ engine ``cpp/cloth_mj`` follows it
operation by operation (tests/test_cloth_mj.py), and both are checked against MuJoCo 3.16 itself
(tests/test_cloth_mj_vs_mujoco.py, examples/m_cloth/validate_mj.py).

One step of ``h`` from ``(x, v)`` (MuJoCo ``mj_step``; file and function names of MuJoCo 3.16 in brackets):

1. **Collision** at the start positions [engine_collision_driver.c, engine_collision_flex.c]: every geom (box, capsule,
   sphere, plane) against every flex triangle inflated by the flex ``radius`` with MuJoCo's primitives ``boxTriangle``,
   ``capsuleTriangle``, ``sphereTriangle``, ``mjc_PlaneFlex``, a mesh geom by its convex hull through MuJoCo's general convex
   collision ``mjc_ConvexElem`` (native GJK / EPA, one contact per element, ported in src/cloth/mj_ccd.py); flex self-collision between triangles that share no vertex,
   as two inflated triangles (MuJoCo's convex collision ``mjc_ConvexElem``: one contact at the midpoint of the closest points
   of the cores, normal from the first to the second element; here the exact closest points, where MuJoCo's GJK stops at
   ``ccd_tolerance``). A contact exists only where the surfaces overlap (``dist < margin - gap``, ``mj_setContact``): there is no
   continuous collision detection. Contact parameters mixed as ``mj_contactParam`` (priority, else max friction, mean
   solref / solimp). Contact frame ``mju_makeFrame``.
2. **Rows** [engine_core_constraint.c]: per contact of ``condim`` 3 the pyramidal cone (MuJoCo's default): 4 rows
   ``J_n +- mu J_t1``, ``J_n +- mu J_t2``. The contact point moves with a geom's body and, on a flex element, with the
   element's vertices weighted by their inverse distance to the point (``mj_elemVertWeight``). Impedance ``d`` (solimp),
   ``R = (1 - d)/d diagA`` with MuJoCo's approximate diagonal ``diagA`` (``mj_diagApprox``: inverse masses weighted as the
   Jacobian, ``(1 + mu^2)`` for the pyramid), ``K, B`` from solref, and the discrete integrator's implicit rows (``mj_makeImpedance``
   / ``mj_referenceConstraint``): ``f = 1 + h B + h^2 K d``, ``R <- max(R / f, R_min)``, ``aref = (-B v - K d (pos - margin + h v)) / f``;
   ``refsafe`` (default on) replaces rows with ``h^2 K d > 1`` by the stiffest resolvable one; ``R_pyramid = 2 mu^2 R``.
3. **Smooth dynamics in the effective metric** [engine_forward.c, engine_metric.c, engine_passive.c]:
   ``Mhat = M + h D + h^2 K`` with ``K`` the flex stiffness (membrane material term plus the tensile part of the geometric
   term, bending stencil) and ``D`` the drag derivative (MuJoCo puts "the dissipative drag component of fluid forces" into
   ``D``); right-hand side ``f(x, v) - h K v`` (``mj_effShift``).
4. **Constraint solve** [engine_solver.c, ``mj_solPrimal`` Newton]: minimise
   ``1/2 (a - a0)^T Mhat (a - a0) + sum_rows 1/2 D_i min(J_i a - aref_i, 0)^2`` over the step acceleration ``a``
   (Todorov 2014, "Convex and analytically-invertible dynamics with contacts and constraints", ICRA), Newton steps with the
   Hessian ``Mhat + J_A^T D_A J_A`` and an exact line search, MuJoCo's stopping test (improvement, gradient or Newton
   decrement below ``tolerance`` 1e-8 in units scaled by ``1 / (meaninertia nv)``), at most ``iterations`` (100).
   The problem is strictly convex, so the minimiser is unique: any solver converged to the tolerance gives it.
5. **Update** (``mj_discrete``): ``v <- v + h a``, ``x <- x + h v``.

The air drag is ours (MuJoCo's fluid model is a body / ellipsoid model, not per face): per face
``F = -1/2 rho Cd A (v.n)|v.n| n`` (flat-plate Cd, src/cloth/params.py), evaluated at the start of the step with its velocity
derivative in ``D`` (linearly implicit, as MuJoCo's discrete integrator treats fluid drag).

Two-way coupling with an articulated arm (:class:`ArmTerms`): the arm's generalised accelerations join the same solve with
its metric ``M + h D_joint`` and its smooth force ``tau - c(q, qd) - D_joint qd``; a contact on a finger geom has the arm
columns ``-frame J_point`` (MuJoCo: one constraint solve for robot and cloth).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .mj_ccd import mesh_triangle
from .mj_model import MJ_EDGES, MJClothModel

mjMINVAL = 1e-15
mjMAXIMP = 0.9999
mjMINIMP = 0.0001

BOX, CAPSULE, SPHERE, PLANE, CYLINDER, MESH = "box", "capsule", "sphere", "plane", "cylinder", "mesh"


# ------------------------------------------------------------------------------------------------ parameters
@dataclass
class ContactSpec:
    """MuJoCo contact attributes of a geom or of the flex."""

    friction: float = 1.0               # sliding friction (MuJoCo default 1)
    solref: tuple = (0.02, 1.0)        # MuJoCo default
    solimp: tuple = (0.9, 0.95, 0.001, 0.5, 2.0)
    condim: int = 3
    priority: int = 0
    solmix: float = 1.0
    margin: float = 0.0
    gap: float = 0.0


@dataclass
class Geom:
    """A MuJoCo geom: ``kind`` box (``size`` = half sizes), capsule (radius, half length along local z), sphere (radius), plane
    (normal = local z) or mesh (``verts``: the vertices of its convex hull in the geom frame; MuJoCo collides a mesh geom by its
    hull, src/cloth/mj_ccd.py). ``body``: None (static) or the name of an arm body it moves with."""

    kind: str
    size: tuple
    pos: np.ndarray
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    spec: ContactSpec = field(default_factory=ContactSpec)
    body: str | None = None
    name: str = ""
    verts: np.ndarray | None = None


@dataclass
class MJOptions:
    """``mjOption`` values used (MuJoCo defaults)."""

    timestep: float = 2.0e-3
    iterations: int = 100
    tolerance: float = 1e-8
    ls_iterations: int = 50
    ls_tolerance: float = 0.01
    impratio: float = 1.0
    cone: str = "pyramidal"
    refsafe: bool = True
    gravity: tuple = (0.0, 0.0, -9.81)
    warmstart: bool = True
    self_collide: bool = True
    # C++ engine only (performance, the same Hessian up to round-off; the Python reference always refactorises):
    # incremental: MuJoCo's HessianIncremental / HessianCone (rank-1 updates of the factor, MuJoCo's fold rule with fold_ratio);
    # off by default because on the supernodal factor it is slower in this scene (research.md 17.3)
    incremental: bool = False
    fold_ratio: float = 10.0 / 3.0


@dataclass
class ArmBody:
    """A rigid body of the arm: the point Jacobian at ``o`` (``Jv``, ``Jw``: 3 x na); a point p of the body moves with
    ``Jv - [p - o]x Jw``. ``invweight``: MuJoCo's ``body_invweight0`` (translation) of the body."""

    o: np.ndarray
    Jv: np.ndarray
    Jw: np.ndarray
    invweight: float = 0.0


@dataclass
class ArmTerms:
    """The arm's part of one coupled step: metric ``Mhat = M + h D_joint``, smooth force ``tau - c - D_joint qd``, velocity
    ``qvel`` and its bodies (name -> :class:`ArmBody`) that carry geoms."""

    Mhat: np.ndarray
    rhs: np.ndarray
    qvel: np.ndarray
    bodies: dict

    def jac(self, body: str, p) -> np.ndarray:
        b = self.bodies[body]
        r = np.asarray(p, float) - b.o
        S = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
        return b.Jv - S @ b.Jw

    @property
    def invweight(self) -> dict:
        return {k: b.invweight for k, b in self.bodies.items()}


@dataclass
class MJStepInfo:
    newton: int = 0
    converged: bool = True
    n_contacts: int = 0
    n_rows: int = 0
    n_active: int = 0
    min_dist: float = 0.0              # deepest contact distance of the step's contacts (negative: overlap) [m]
    geom_force: list = field(default_factory=list)       # force of the cloth on each geom (world) [N]
    geom_moment: list = field(default_factory=list)      # its moment about the geom's position [N m]
    a_arm: np.ndarray | None = None
    cost: float = 0.0
    gradient: float = 0.0
    prof: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------ geometry helpers
def make_frame(normal: np.ndarray, tangent=None) -> np.ndarray:
    """``mju_makeFrame``: rows normal, tangent 1, tangent 2."""
    f = np.zeros(9)
    f[0:3] = normal
    if tangent is not None:
        f[3:6] = tangent
    nrm = np.linalg.norm(f[0:3])
    f[0:3] /= nrm
    if f[3:6] @ f[3:6] < 0.25:
        f[3:6] = 0.0
        if -0.5 < f[1] < 0.5:
            f[4] = 1.0
        else:
            f[5] = 1.0
    f[3:6] -= f[0:3] * (f[0:3] @ f[3:6])
    f[3:6] /= np.linalg.norm(f[3:6])
    f[6:9] = np.cross(f[0:3], f[3:6])
    return f.reshape(3, 3)


def tri_weights(p, a, b, c):
    """``mjc_triWeights``: barycentric weights of the closest point of triangle abc to p (Ericson 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    bp, cp = p - b, p - c
    d1, d2, d3, d4, d5, d6 = ab @ ap, ac @ ap, ab @ bp, ac @ bp, ab @ cp, ac @ cp
    if d1 <= 0 and d2 <= 0:
        return np.array([1.0, 0.0, 0.0])
    if d3 >= 0 and d4 <= d3:
        return np.array([0.0, 1.0, 0.0])
    if d6 >= 0 and d5 <= d6:
        return np.array([0.0, 0.0, 1.0])
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return np.array([1 - v, v, 0.0])
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return np.array([1 - w, 0.0, w])
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return np.array([0.0, 1 - w, w])
    den = 1.0 / (va + vb + vc)
    v, w = vb * den, vc * den
    return np.array([1 - v - w, v, w])


def sphere_triangle(margin, s, rs, t1, t2, t3, rt):
    """``sphereTriangle``: list of (dist, pos, normal), normal from the sphere to the triangle."""
    w = tri_weights(s, t1, t2, t3)
    X = w[0] * t1 + w[1] * t2 + w[2] * t3
    nrm = X - s
    dst = float(np.linalg.norm(nrm))
    if dst > margin + rs + rt:
        return []
    nrm = nrm / dst if dst > mjMINVAL else nrm
    dist = dst - rs - rt
    return [(dist, s + nrm * (rs + dist / 2), nrm)]


def box_triangle(margin, pos, mat, size, t1, t2, t3, rt):
    """``boxTriangle``: the triangle's vertices inside the inflated box, then the box corners against the triangle."""
    out = []
    for vtx in (t1, t2, t3):
        local = mat.T @ (vtx - pos)
        over = np.abs(local) - size
        ax = int(np.argmax(over))
        maxval = over[ax]
        if ax != 0 and over[0] == maxval:      # MuJoCo keeps the first axis on ties
            ax = 0
        elif ax == 2 and over[1] == maxval:
            ax = 1
        if maxval - rt > margin:
            continue
        if np.any(np.abs(local) > size + margin + rt):
            continue
        nl = np.zeros(3)
        nl[ax] = 1.0 if local[ax] > 0 else -1.0
        n = mat @ nl
        dist = maxval - rt
        out.append((dist, vtx - n * (rt + dist * 0.5), n))
    for i in range(8):
        vec = np.array([size[0] if i & 1 else -size[0], size[1] if i & 2 else -size[1], size[2] if i & 4 else -size[2]])
        corner = mat @ vec + pos
        out += sphere_triangle(margin, corner, 0.0, t1, t2, t3, rt)
    return out


def cylinder_triangle(margin, pos, mat, size, t1, t2, t3, rt):
    """A cylinder (radius, half height, axis local z) against a triangle, in the manner of ``boxTriangle``: each vertex inside
    the inflated cylinder, pushed out through the nearest of the side and the two caps. (MuJoCo collides a cylinder with a flex
    element by its general convex collision; used here only for the support disc of the drape test, whose rim is rounded by
    a ring of capsules.)"""
    out = []
    R, hh = size[0], size[1]
    for vtx in (t1, t2, t3):
        local = mat.T @ (vtx - pos)
        r = float(np.hypot(local[0], local[1]))
        side, cap = r - R, abs(local[2]) - hh
        maxval = max(side, cap)
        if maxval - rt > margin or r > R + margin + rt or abs(local[2]) > hh + margin + rt:
            continue
        if cap >= side or r <= mjMINVAL:
            nl = np.array([0.0, 0.0, 1.0 if local[2] > 0 else -1.0])
        else:
            nl = np.array([local[0] / r, local[1] / r, 0.0])
        n = mat @ nl
        dist = maxval - rt
        out.append((dist, vtx - n * (rt + dist * 0.5), n))
    return out


def capsule_triangle(margin, pos, mat, size, t1, t2, t3, rt):
    """``capsuleTriangle``: the two end spheres against the triangle, then the triangle's vertices against the axis interior."""
    radius, ln = size[0], size[1]
    axis = mat[:, 2]
    p1, p2 = pos - axis * ln, pos + axis * ln
    out = sphere_triangle(margin, p1, radius, t1, t2, t3, rt) + sphere_triangle(margin, p2, radius, t1, t2, t3, rt)
    ab = p2 - p1
    for vtx in (t1, t2, t3):
        t = float((vtx - p1) @ ab) / (4 * ln * ln)
        if t <= mjMINVAL or t >= 1 - mjMINVAL:
            continue
        closest = p1 + ab * t
        vec = vtx - closest
        dist = float(np.linalg.norm(vec))
        if dist > radius + rt + margin:
            continue
        vec = vec / dist
        cpos = 0.5 * (closest + vtx + vec * (radius - rt))
        out.append((dist - radius - rt, cpos, vec))
    return out


def seg_seg(p1, q1, p2, q2):
    """Closest points of two segments (Ericson 5.1.9): (c1, c2)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > 1e-30 * a * e else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = min(max(-c / a, 0.0), 1.0)
    elif t > 1.0:
        t = 1.0
        s = min(max((b - c) / a, 0.0), 1.0)
    return p1 + s * d1, p2 + t * d2


def seg_tri_intersect(p, q, a, b, c) -> bool:
    n = np.cross(b - a, c - a)
    dp, dq = (p - a) @ n, (q - a) @ n
    if dp * dq > 0 or dp == dq:
        return False
    t = dp / (dp - dq)
    x = p + t * (q - p)
    w = tri_weights(x, a, b, c)
    return bool(np.linalg.norm(w @ np.array([a, b, c]) - x) <= 1e-14 * max(1.0, np.linalg.norm(n)))


def tri_tri(T1, T2):
    """Closest points of two triangles (cores): (c1, c2, intersecting). For disjoint triangles the closest pair is a vertex
    against the other triangle or an edge against an edge."""
    best = (np.inf, None, None)
    for P, Q, swap in ((T1, T2, False), (T2, T1, True)):
        for k in range(3):
            w = tri_weights(P[k], Q[0], Q[1], Q[2])
            y = w @ Q
            d = float(np.linalg.norm(y - P[k]))
            if d < best[0]:
                best = (d, y, P[k]) if swap else (d, P[k], y)
    for i in range(3):
        for j in range(3):
            c1, c2 = seg_seg(T1[i], T1[(i + 1) % 3], T2[j], T2[(j + 1) % 3])
            d = float(np.linalg.norm(c2 - c1))
            if d < best[0]:
                best = (d, c1, c2)
    inter = False
    if best[0] < 1e-12:
        inter = any(seg_tri_intersect(T1[i], T1[(i + 1) % 3], *T2) for i in range(3)) or \
            any(seg_tri_intersect(T2[i], T2[(i + 1) % 3], *T1) for i in range(3))
    return best[1], best[2], inter


def tri_tri_penetration(T1, T2):
    """Minimum translation of two intersecting triangle cores (separating-axis test over the two normals and the 9 edge
    cross products): (depth, normal from T1 to T2, point)."""
    axes = [np.cross(T1[1] - T1[0], T1[2] - T1[0]), np.cross(T2[1] - T2[0], T2[2] - T2[0])]
    for i in range(3):
        for j in range(3):
            axes.append(np.cross(T1[(i + 1) % 3] - T1[i], T2[(j + 1) % 3] - T2[j]))
    best = (np.inf, None)
    for a in axes:
        na = np.linalg.norm(a)
        if na < 1e-14:
            continue
        a = a / na
        p1, p2 = T1 @ a, T2 @ a
        o1, o2 = p1.max() - p2.min(), p2.max() - p1.min()      # move T2 by +o1 a, or by -o2 a
        if o1 < best[0]:
            best = (o1, a)
        if o2 < best[0]:
            best = (o2, -a)
    return best[0], best[1], 0.5 * (T1.mean(axis=0) + T2.mean(axis=0))


def newton_bracket(dphi, iterations: int = 50) -> float:
    """Root of the non-decreasing derivative ``dphi(alpha) -> (phi', phi'')`` of a convex function on alpha > 0 (0 if
    phi'(0) >= 0): bracket by doubling from the first Newton step, then Newton steps kept inside the bracket (bisection
    otherwise) until |phi'| <= 1e-10 |phi'(0)| or the bracket is at round-off."""
    d0, dd0 = dphi(0.0)
    if d0 >= 0:
        return 0.0
    lo, hi = 0.0, None
    al = -d0 / dd0 if dd0 > 0 else 1.0
    for _ in range(200):
        d, dd = dphi(al)
        if d >= 0:
            hi = al
            break
        lo = al
        al *= 2.0
    if hi is None:
        return lo
    al = hi
    d, dd = dphi(al)
    for _ in range(iterations):
        if abs(d) <= 1e-10 * abs(d0) or hi - lo <= 1e-14 * hi:
            break
        nxt = al - d / dd if dd > 0 else 0.5 * (lo + hi)
        if not (lo < nxt < hi):
            nxt = 0.5 * (lo + hi)
        al = nxt
        d, dd = dphi(al)
        if d < 0:
            lo = al
        else:
            hi = al
    return al


# ------------------------------------------------------------------------------------------------ impedance
def get_impedance(solimp, pos, margin):
    """``getimpedance``: (imp, imp')."""
    s0, s1, width, mid, power = solimp
    if s0 == s1 or width <= mjMINVAL:
        return 0.5 * (s0 + s1), 0.0
    x = (pos - margin) / width
    x = abs(x)
    if x >= 1 or x <= 0:
        return (s1 if x >= 1 else s0), 0.0
    if power == 1:
        y = x
    elif x <= mid:
        a = 1 / mid ** (power - 1)
        y = a * x ** power
    else:
        b = 1 / (1 - mid) ** (power - 1)
        y = 1 - b * (1 - x) ** power
    return s0 + y * (s1 - s0), 0.0


def clamp_solimp(solimp):
    s = list(solimp)
    s[0] = min(mjMAXIMP, max(mjMINIMP, s[0]))
    s[1] = min(mjMAXIMP, max(mjMINIMP, s[1]))
    s[2] = max(0.0, s[2])
    s[3] = min(mjMAXIMP, max(mjMINIMP, s[3]))
    s[4] = max(1.0, s[4])
    return s


def contact_param(a: ContactSpec, b: ContactSpec):
    """``mj_contactParam``: (condim, solref, solimp, friction)."""
    if a.priority > b.priority:
        return a.condim, tuple(a.solref), tuple(a.solimp), a.friction
    if a.priority < b.priority:
        return b.condim, tuple(b.solref), tuple(b.solimp), b.friction
    condim = max(a.condim, b.condim)
    if a.solmix >= mjMINVAL and b.solmix >= mjMINVAL:
        mix = a.solmix / (a.solmix + b.solmix)
    elif a.solmix < mjMINVAL and b.solmix < mjMINVAL:
        mix = 0.5
    elif a.solmix < mjMINVAL:
        mix = 0.0
    else:
        mix = 1.0
    if a.solref[0] > 0 and b.solref[0] > 0:
        solref = tuple(mix * x + (1 - mix) * y for x, y in zip(a.solref, b.solref))
    else:
        solref = tuple(min(x, y) for x, y in zip(a.solref, b.solref))
    solimp = tuple(mix * x + (1 - mix) * y for x, y in zip(a.solimp, b.solimp))
    return condim, solref, solimp, max(a.friction, b.friction)


@dataclass
class Contact:
    dist: float
    pos: np.ndarray
    frame: np.ndarray            # (3, 3) rows normal, t1, t2
    geom: int                    # geom index or -1 (self-contact)
    elem: tuple                  # (element of side 0 or -1, element of side 1)
    vert: int = -1               # vertex of side 1 (plane contacts) or -1
    condim: int = 3
    solref: tuple = (0.02, 1.0)
    solimp: tuple = (0.9, 0.95, 0.001, 0.5, 2.0)
    friction: float = 1.0
    includemargin: float = 0.0


# ------------------------------------------------------------------------------------------------ engine
class ClothMJPython:
    """MuJoCo's cloth step (module docstring) in Python. ``model``: :class:`~src.cloth.mj_model.MJClothModel`; ``geoms``:
    list of :class:`Geom`; ``flex_spec``: the flex's contact attributes; ``self_collide``: flex self-collision."""

    def __init__(self, model: MJClothModel, geoms: list | None = None, opt: MJOptions | None = None,
                 flex_spec: ContactSpec | None = None, self_collide: bool = True, drag=None, pinned=None,
                 arm_inertia_diag: np.ndarray | None = None) -> None:
        self.mdl = model
        self.m = model.m
        self.geoms = list(geoms or [])
        self.opt = opt or MJOptions()
        self.flex_spec = flex_spec or ContactSpec()
        self.self_collide = self_collide
        self.drag = drag                 # None or (rho, Cd)
        n = model.n
        self.n = n
        self.x = model.X.copy()
        self.v = np.zeros((n, 3))
        self.t = 0.0
        self.free = np.ones(n, bool)
        if pinned is not None:
            self.free[np.asarray(pinned, int)] = False
        diag = np.repeat(model.m[self.free], 3)
        if arm_inertia_diag is not None:
            diag = np.r_[diag, arm_inertia_diag]
        self.meaninertia = float(diag.mean())         # mj_setConst: trace(M(qpos0)) / nv
        self.qacc_warm = None
        self.last = MJStepInfo()
        # element-element exclusion: triangles sharing a vertex (same body)
        self._vert_tris = [[] for _ in range(n)]
        for t, tri in enumerate(model.tris):
            for v in tri:
                self._vert_tris[v].append(t)

    # -------------------------------------------------------------- collision
    def _elem_aabb(self, x):
        P = x[self.mdl.tris]
        return P.min(axis=1), P.max(axis=1)

    def collide(self, x) -> list[Contact]:
        mdl, rt = self.mdl, self.mdl.radius
        tris = mdl.tris
        lo, hi = self._elem_aabb(x)
        cons: list[Contact] = []
        for gi, g in enumerate(self.geoms):
            condim, solref, solimp, fr = contact_param(g.spec, self.flex_spec)
            margin = g.spec.margin + self.flex_spec.margin
            gap = g.spec.gap + self.flex_spec.gap
            incl = margin - gap
            mat = np.asarray(g.R, float)
            pos = np.asarray(g.pos, float)
            if g.kind == PLANE:
                nrm = mat[:, 2]
                for i in range(mdl.n):
                    dist = float((x[i] - pos) @ nrm)
                    if dist > margin + rt:
                        continue
                    d = dist - rt
                    if d >= incl:
                        continue
                    cons.append(Contact(d, x[i] - nrm * (d * 0.5 + rt), make_frame(nrm), gi, (-1, -1), i, condim, solref,
                                        solimp, fr, incl))
                continue
            # midphase: element boxes against the geom's world box (a superset of MuJoCo's candidate pairs)
            gc = pos
            if g.kind == MESH:
                W = np.asarray(g.verts, float) @ mat.T + pos
                gc, ext = 0.5 * (W.min(axis=0) + W.max(axis=0)), 0.5 * (W.max(axis=0) - W.min(axis=0))
                Vl = [tuple(map(float, p)) for p in np.asarray(g.verts, float)]
            elif g.kind == BOX:
                ext = np.abs(mat) @ np.asarray(g.size, float)
            elif g.kind == CAPSULE:
                ext = np.abs(mat[:, 2]) * g.size[1] + g.size[0]
            elif g.kind == CYLINDER:
                ext = np.abs(mat[:, 2]) * g.size[1] + np.sqrt(np.maximum(0.0, 1.0 - mat[:, 2] ** 2)) * g.size[0]
            else:
                ext = np.full(3, g.size[0])
            bound = margin + rt
            cand = np.nonzero(np.all(lo - bound <= gc + ext, axis=1) & np.all(hi + bound >= gc - ext, axis=1))[0]
            for e in cand:
                t1, t2, t3 = x[tris[e, 0]], x[tris[e, 1]], x[tris[e, 2]]
                if g.kind == MESH:      # mjc_ConvexElem: MuJoCo's GJK / EPA on the hull and the inflated triangle (mj_ccd.py)
                    pre = mesh_triangle(Vl, pos, mat, t1, t2, t3, rt, margin + gap)
                elif g.kind == BOX:
                    pre = box_triangle(margin + gap, pos, mat, np.asarray(g.size, float), t1, t2, t3, rt)
                elif g.kind == CAPSULE:
                    pre = capsule_triangle(margin + gap, pos, mat, g.size, t1, t2, t3, rt)
                elif g.kind == CYLINDER:
                    pre = cylinder_triangle(margin + gap, pos, mat, g.size, t1, t2, t3, rt)
                else:
                    pre = sphere_triangle(margin + gap, pos, g.size[0], t1, t2, t3, rt)
                for dist, cpos, nrm in pre:
                    if dist >= incl:
                        continue
                    cons.append(Contact(dist, cpos, make_frame(nrm), gi, (-1, int(e)), -1, condim, solref, solimp, fr, incl))
        if self.self_collide:
            cons += self._self_contacts(x, lo, hi)
        return cons

    def _self_pairs(self, lo, hi, rt):
        """Candidate element pairs (e1 < e2) whose boxes inflated by the radius overlap and that share no vertex."""
        T = len(self.mdl.tris)
        c = 0.5 * (lo + hi)
        cell = max(float(np.max(hi - lo)) + 2 * rt, 1e-9)
        keys = np.floor(c / cell).astype(np.int64)
        grid = {}
        for e in range(T):
            grid.setdefault(tuple(keys[e]), []).append(e)
        tris = self.mdl.tris
        out = []
        for e1 in range(T):
            k = keys[e1]
            s1 = set(tris[e1])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for e2 in grid.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                            if e2 <= e1:
                                continue
                            if np.any(lo[e1] - rt > hi[e2] + rt) or np.any(lo[e2] - rt > hi[e1] + rt):
                                continue
                            if s1.intersection(tris[e2]):
                                continue
                            out.append((e1, e2))
        out.sort()
        return out

    def _self_contacts(self, x, lo, hi) -> list[Contact]:
        rt = self.mdl.radius
        fs = self.flex_spec
        condim, solref, solimp, fr = contact_param(fs, fs)
        out = []
        tris = self.mdl.tris
        for e1, e2 in self._self_pairs(lo, hi, rt):
            T1, T2 = x[tris[e1]], x[tris[e2]]
            c1, c2, inter = tri_tri(T1, T2)
            if not inter:
                dv = c2 - c1
                dc = float(np.linalg.norm(dv))
                dist = dc - 2 * rt
                if dist >= 0.0 or dc <= 0.0:
                    continue
                nrm = dv / dc
                cpos = 0.5 * (c1 + c2)
            else:
                depth, nrm, cpos = tri_tri_penetration(T1, T2)
                dist = -depth - 2 * rt
            out.append(Contact(dist, cpos, make_frame(nrm), -1, (e1, e2), -1, condim, solref, solimp, fr, 0.0))
        return out

    # -------------------------------------------------------------- rows
    def _side_weights(self, x, con: Contact, side: int):
        """Vertices and weights of the contact point on a flex side (``mj_contactBodyWeight``)."""
        if side == 1 and con.vert >= 0:
            return [con.vert], np.array([1.0])
        e = con.elem[side]
        tri = self.mdl.tris[e]
        w = 1.0 / np.maximum(mjMINVAL, np.linalg.norm(x[tri] - con.pos, axis=1))
        return list(tri), w / w.sum()

    def rows(self, x, v, cons, h, arm: ArmTerms | None):
        """Constraint rows: J (sparse, nefc x nv), aref, D, and per row the contact index."""
        o = self.opt
        n3 = 3 * self.n
        na = 0 if arm is None else len(arm.rhs)
        nv = n3 + na
        Jr, Jc, Jv = [], [], []
        aref, Dd, cid = [], [], []
        groups = []                         # elliptic contacts: (first row, regularised mu, friction)
        r = 0
        for ic, con in enumerate(cons):
            # point Jacobian difference (side 1 minus side 0), 3 x nv, as a dict col -> 3-vector
            cols = {}
            sides = []
            for side in (0, 1):
                if side == 0 and con.geom >= 0:
                    g = self.geoms[con.geom]
                    if g.body is not None and arm is not None:
                        Jp = arm.jac(g.body, con.pos)                     # (3, na)
                        for j in range(na):
                            cols[n3 + j] = cols.get(n3 + j, np.zeros(3)) - Jp[:, j]
                        sides.append(("arm", arm.invweight.get(g.body, 0.0)))
                    else:
                        sides.append(("static", 0.0))
                    continue
                verts, w = self._side_weights(x, con, side)
                sg = -1.0 if side == 0 else 1.0
                tran = 0.0
                for vi, wi in zip(verts, w):
                    tran += wi / self.mdl.m[vi] if self.free[vi] else 0.0
                    if not self.free[vi]:
                        continue
                    for k in range(3):
                        c = 3 * vi + k
                        e = np.zeros(3)
                        e[k] = sg * wi
                        cols[c] = cols.get(c, np.zeros(3)) + e
                sides.append(("flex", tran))
            if not cols:
                continue
            ck = np.array(sorted(cols))
            Jw = np.array([cols[c] for c in ck]).T                         # (3 world, ncol)
            Jf = con.frame @ Jw                                            # (3 frame, ncol)
            tran = sum(s[1] for s in sides)
            fr = con.friction
            ell = con.condim == 3 and o.cone == "elliptic"
            if con.condim == 1:
                rws = [Jf[0]]
                dA = [tran]
            elif ell:
                rws = [Jf[0], Jf[1], Jf[2]]
                dA = [tran] * 3
            else:
                rws = [Jf[0] + fr * Jf[1], Jf[0] - fr * Jf[1], Jf[0] + fr * Jf[2], Jf[0] - fr * Jf[2]]
                dA = [tran + fr * fr * tran] * 4
            # impedance (mj_makeImpedance)
            solref = list(con.solref)
            solimp = clamp_solimp(con.solimp)
            imp, _ = get_impedance(solimp, con.dist, con.includemargin)
            Rs, kbips = [], []
            for j in range(len(rws)):
                R = max(mjMINVAL, (1 - imp) * dA[j] / imp)
                if ell and j > 0:              # elliptic friction rows: no spring (K = 0), damping from solref
                    K = 0.0
                else:
                    K = 1 / max(mjMINVAL, solimp[1] ** 2 * solref[0] ** 2 * solref[1] ** 2) if solref[0] > 0 else \
                        -solref[0] / max(mjMINVAL, solimp[1] ** 2)
                B = 2 / max(mjMINVAL, solimp[1] * solref[0]) if solref[1] > 0 else -solref[1] / max(mjMINVAL, solimp[1])
                I = imp
                if o.refsafe and solref[0] > 0 and K > 0:
                    excess = h * h * K * I
                    if excess > 1:
                        fmax = mjMAXIMP * (1 - I) / max(mjMINVAL, I * (1 - mjMAXIMP))
                        K = 1 / (h * h * I)
                        B = min(B / math.sqrt(excess), max(0.0, fmax - 2) / h)
                f = 1 + h * B + h * h * K * I
                Rmin = max(mjMINVAL, (1 - mjMAXIMP) * dA[j] / mjMAXIMP)
                Rs.append(max(R / f, Rmin))
                kbips.append((K, B, I, f))
            if con.condim > 1:
                R0 = Rs[0]
                R1 = R0 / max(mjMINVAL, o.impratio)
                mu = fr * math.sqrt(R1 / R0)
                if ell:
                    Rs = [R0, R1, R1]          # R[j+1] = R[1] fr^2 / fr^2 (isotropic sliding friction)
                    groups.append((r, mu, fr))
                else:
                    Rs = [2 * mu * mu * R0] * len(rws)
            vfull = np.concatenate([v.ravel(), arm.qvel if arm is not None else np.zeros(0)])[ck]
            for j, row in enumerate(rws):
                K, B, I, f = kbips[j]
                vrow = float(row @ vfull)
                pos = con.dist - con.includemargin if not (ell and j > 0) else 0.0
                ar = (-B * vrow - K * I * (pos + h * vrow)) / f
                for c, val in zip(ck, row):
                    if val != 0.0:
                        Jr.append(r)
                        Jc.append(int(c))
                        Jv.append(float(val))
                aref.append(ar)
                Dd.append(1.0 / Rs[j])
                cid.append(ic)
                r += 1
        J = sp.csr_matrix((Jv, (Jr, Jc)), shape=(r, nv))
        self._groups = groups
        return J, np.array(aref), np.array(Dd), np.array(cid, int)

    # -------------------------------------------------------------- smooth dynamics
    def smooth(self, x, v, h):
        """Metric ``Mhat`` (sparse, 3n x 3n) and the right-hand side ``f(x, v) - h K v`` of the cloth."""
        mdl = self.mdl
        n = self.n
        W, f, ev, ten = mdl.membrane(x)
        Hb = mdl.membrane_hessian_blocks(ev, ten)
        tris = mdl.tris
        rows, cols, vals = [], [], []
        idx3 = np.arange(3)
        for a in range(3):
            for b in range(3):
                ra = (3 * tris[:, a])[:, None, None] + idx3[None, :, None]
                cb = (3 * tris[:, b])[:, None, None] + idx3[None, None, :]
                rows.append(np.broadcast_to(ra, Hb[:, a, b].shape).ravel())
                cols.append(np.broadcast_to(cb, Hb[:, a, b].shape).ravel())
                vals.append(Hb[:, a, b].ravel())
        Km = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n, 3 * n))
        Kb = sp.kron(mdl.Q, sp.eye(3), format="csr")
        K = (Km + Kb).tocsr()
        g = np.asarray(self.opt.gravity, float)
        fb = -(mdl.Q @ x)
        F = f + fb + mdl.m[:, None] * g[None, :]
        Dd = sp.csr_matrix((3 * n, 3 * n))
        if self.drag is not None:
            rho, Cd = self.drag
            P = x[tris]
            nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            A = 0.5 * np.linalg.norm(nrm, axis=1)
            nh = nrm / (2 * A[:, None])
            vb = v[tris].mean(axis=1)
            s = np.einsum("ij,ij->i", vb, nh)
            fface = (-0.5 * rho * Cd * A * s * np.abs(s))[:, None] * nh
            for k in range(3):
                np.add.at(F, tris[:, k], fface / 3.0)
            dmat = (rho * Cd * A * np.abs(s) / 9.0)[:, None, None] * np.einsum("ti,tj->tij", nh, nh)
            rr, cc, vv = [], [], []
            for a in range(3):
                for b in range(3):
                    ra = (3 * tris[:, a])[:, None, None] + idx3[None, :, None]
                    cb = (3 * tris[:, b])[:, None, None] + idx3[None, None, :]
                    rr.append(np.broadcast_to(ra, dmat.shape).ravel())
                    cc.append(np.broadcast_to(cb, dmat.shape).ravel())
                    vv.append(dmat.ravel())
            Dd = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(3 * n, 3 * n))
        M = sp.diags(np.repeat(mdl.m, 3))
        Mhat = (M + h * Dd + h * h * K).tocsr()
        rhs = F.ravel() - h * (K @ v.ravel())
        return Mhat, rhs

    # -------------------------------------------------------------- solve
    @staticmethod
    def constraint_update(jar, D, groups, ell_rows):
        """MuJoCo's ``mj_constraintUpdate`` for unilateral rows (pyramidal / frictionless: quadratic where ``jar < 0``) and
        elliptic contacts (``groups``: first row, regularised mu, friction; top, bottom and middle zone, cone Hessian).
        Returns (cost, force, w, cones): the Hessian is ``J^T diag(w) J + sum_cones J_g^T H_g J_g``."""
        act = (jar < 0) & ~ell_rows
        force = np.where(act, -D * jar, 0.0)
        w = np.where(act, D, 0.0)
        cost = 0.5 * float(np.sum(D[act] * jar[act] ** 2))
        cones = []
        for r0, mu, fr in groups:
            j = jar[r0:r0 + 3]
            U = np.array([j[0] * mu, j[1] * fr, j[2] * fr])
            N, T = U[0], float(np.hypot(U[1], U[2]))
            if N >= mu * T or (T <= 0 and N >= 0):
                continue                                                   # top zone: no force
            if mu * N + T <= 0 or (T <= 0 and N < 0):                      # bottom zone: quadratic in all dimensions
                force[r0:r0 + 3] = -D[r0:r0 + 3] * j
                w[r0:r0 + 3] = D[r0:r0 + 3]
                cost += 0.5 * float(np.sum(D[r0:r0 + 3] * j * j))
                continue
            Dm = D[r0] / (mu * mu * (1 + mu * mu))                         # middle zone
            NmT = N - mu * T
            cost += 0.5 * Dm * NmT * NmT
            f0 = -Dm * NmT * mu
            force[r0] = f0
            force[r0 + 1] = -f0 / T * U[1] * fr
            force[r0 + 2] = -f0 / T * U[2] * fr
            H = np.zeros((3, 3))
            H[0, 0] = 1.0
            H[0, 1:] = -mu / T * U[1:]
            H[1:, 1:] = mu * N / T ** 3 * np.outer(U[1:], U[1:]) + (mu * mu - mu * N / T) * np.eye(2)
            sc = np.array([mu, fr, fr])
            H = np.triu(H)
            H = H + np.triu(H, 1).T
            H = Dm * H * np.outer(sc, sc)
            cones.append((r0, H))
        return cost, force, w, cones

    def linear_solver(self, matrix):
        return spla.splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A")

    def solve(self, Mhat, rhs, J, aref, D, a0):
        """MuJoCo's primal Newton (``mj_solPrimal``, flg_Newton); exact line search for piecewise-quadratic costs (pyramidal
        cones), a safeguarded Newton line search with elliptic cones; returns (a, iterations, info)."""
        o = self.opt
        nv = len(rhs)
        scale = 1.0 / (self.meaninertia * max(1, nv))
        groups = getattr(self, "_groups", [])
        ell_rows = np.zeros(len(aref), bool)
        for r0, _, _ in groups:
            ell_rows[r0:r0 + 3] = True

        def evaluate(a):
            Ma = Mhat @ a
            jar = J @ a - aref
            c, force, w, cones = self.constraint_update(jar, D, groups, ell_rows)
            cost = 0.5 * a @ Ma - rhs @ a + c
            grad = Ma - rhs - J.T @ force
            return cost, grad, (w, cones), Ma, jar

        a = a0.copy()
        cost, grad, st, Ma, jar = evaluate(a)
        it = 0
        if not len(aref):
            return a, 0, dict(cost=cost, gradient=scale * np.linalg.norm(grad))

        def factor(st):
            w, cones = st
            H = Mhat + J.T @ sp.diags(w) @ J
            for r0, Hg in cones:
                Jg = J[r0:r0 + 3]
                H = H + Jg.T @ sp.csr_matrix(Hg) @ Jg
            return self.linear_solver(H)

        lu = factor(st)
        Mgrad = lu.solve(grad)
        gn = scale * np.linalg.norm(grad)
        if gn < o.tolerance and 0.5 * scale * grad @ Mgrad < o.tolerance:
            return a, 0, dict(cost=cost, gradient=gn)
        search = -Mgrad
        while it < o.iterations:
            if groups:
                alpha = self._linesearch_newton(Mhat, rhs, J, aref, D, a, search, Ma, jar, groups, ell_rows)
            else:
                alpha = self._linesearch(Mhat, rhs, J, aref, D, a, search, Ma, jar)
            if alpha == 0.0:
                break
            a = a + alpha * search
            cost_old = cost
            cost, grad, st, Ma, jar = evaluate(a)
            lu = factor(st)
            Mgrad = lu.solve(grad)
            it += 1
            improvement = scale * (cost_old - cost)
            gradient = scale * np.linalg.norm(grad)
            decrement = max(0.0, 0.5 * scale * grad @ Mgrad)
            if (0 < improvement < o.tolerance) or gradient < o.tolerance or decrement < o.tolerance:
                break
            search = -Mgrad
        return a, it, dict(cost=cost, gradient=scale * np.linalg.norm(grad))

    def _linesearch_newton(self, Mhat, rhs, J, aref, D, a, p, Ma, jar, groups, ell_rows):
        """Minimiser along p of the convex C1 cost with elliptic cones: Newton steps on the derivative inside a bracket
        that always contains the root (bisection when a Newton step leaves it), up to ``ls_iterations``."""
        A = float(p @ (Mhat @ p))
        Bc = float(p @ (Ma - rhs))
        jv = J @ p

        def dphi(al):
            _, force, w, cones = self.constraint_update(jar + al * jv, D, groups, ell_rows)
            d = A * al + Bc - float(force @ jv)
            dd = A + float(np.sum(w * jv * jv))
            for r0, Hg in cones:
                g = jv[r0:r0 + 3]
                dd += float(g @ Hg @ g)
            return d, dd

        return newton_bracket(dphi, self.opt.ls_iterations)

    @staticmethod
    def _linesearch(Mhat, rhs, J, aref, D, a, p, Ma, jar):
        """Exact minimiser over alpha of the convex piecewise quadratic cost along p (its derivative is piecewise linear and
        non-decreasing)."""
        Mp = Mhat @ p
        A = float(p @ Mp)
        Bc = float(p @ (Ma - rhs))
        jv = J @ p
        # the derivative A alpha + Bc + sum_active D_i (jar_i + alpha jv_i) jv_i is piecewise linear and non-decreasing:
        # sweep the sorted breakpoints, toggling each row where it enters or leaves the active set
        act = (jar < 0) | ((jar == 0) & (jv < 0))
        S = A + float(np.sum(D[act] * jv[act] ** 2))
        O = Bc + float(np.sum(D[act] * jar[act] * jv[act]))
        if O >= 0:
            return 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            bk = np.where(jv != 0, -jar / np.where(jv != 0, jv, 1.0), np.inf)
        idx = np.nonzero((bk > 0) & np.isfinite(bk))[0]
        idx = idx[np.lexsort((idx, bk[idx]))]
        alpha = -O / S
        for r in idx:
            if alpha <= bk[r]:
                break
            sg = -1.0 if jv[r] > 0 else 1.0
            S += sg * D[r] * jv[r] ** 2
            O += sg * D[r] * jar[r] * jv[r]
            alpha = -O / S
        return alpha

    # -------------------------------------------------------------- step
    def step(self, h: float | None = None, arm: ArmTerms | None = None) -> MJStepInfo:
        h = self.opt.timestep if h is None else float(h)
        x, v = self.x, self.v
        cons = self.collide(x)
        Mc, rc = self.smooth(x, v, h)
        n3 = 3 * self.n
        if arm is not None:
            na = len(arm.rhs)
            Mhat = sp.bmat([[Mc, None], [None, sp.csr_matrix(arm.Mhat)]], format="csr")
            rhs = np.r_[rc, arm.rhs]
        else:
            na = 0
            Mhat, rhs = Mc, rc
        J, aref, D, cid = self.rows(x, v, cons, h, arm)
        # pinned vertices: their dofs are not in the system (fixed rows / columns)
        keep = np.r_[np.repeat(self.free, 3), np.ones(na, bool)]
        Pk = sp.eye(n3 + na, format="csr")[keep]
        Mr = (Pk @ Mhat @ Pk.T).tocsr()
        rr = Pk @ rhs
        Jr = (J @ Pk.T).tocsr()
        ell_rows = np.zeros(len(aref), bool)
        for r0, _, _ in self._groups:
            ell_rows[r0:r0 + 3] = True
        have_warm = (self.opt.warmstart and self.qacc_warm is not None
                     and self.qacc_warm.shape == rr.shape and len(aref) > 0
                     and np.isfinite(self.qacc_warm).all())
        a_smooth = self.linear_solver(Mr).solve(rr)
        a0 = a_smooth
        if have_warm:
            def cost_of(a):
                delta = a - a_smooth
                return 0.5 * delta @ (Mr @ delta) + self.constraint_update(
                    Jr @ a - aref, D, self._groups, ell_rows)[0]
            if cost_of(self.qacc_warm) < cost_of(a_smooth):
                a0 = self.qacc_warm
        a, it, sinfo = self.solve(Mr, rr, Jr, aref, D, a0)
        self.qacc_warm = a.copy()
        afull = Pk.T @ a
        jar = Jr @ a - aref
        force = self.constraint_update(jar, D, self._groups, ell_rows)[1]
        info = MJStepInfo(newton=it, converged=it < self.opt.iterations, n_contacts=len(cons), n_rows=len(aref),
                          n_active=int(np.sum(force != 0)), min_dist=min([c.dist for c in cons], default=0.0),
                          cost=sinfo["cost"], gradient=sinfo["gradient"])
        info.geom_force, info.geom_moment = self.geom_forces(cons, force, cid)
        if arm is not None:
            info.a_arm = afull[n3:]
        dv = h * afull[:n3].reshape(-1, 3)
        self.v = v + dv
        self.x = x + h * self.v
        self.t += h
        self.contacts, self.efc_force, self.efc_cid = cons, force, cid
        self.last = info
        return info

    def geom_forces(self, cons, force, cid):
        """Force of the cloth on each geom (world) and its moment about the geom position, from the pyramid forces
        (``mj_contactForce``: normal = sum, tangents = mu (f+ - f-))."""
        F = [np.zeros(3) for _ in self.geoms]
        Mo = [np.zeros(3) for _ in self.geoms]
        for ic, con in enumerate(cons):
            if con.geom < 0:
                continue
            fr = force[cid == ic]
            if not len(fr):
                continue
            if con.condim == 1:
                fc = np.array([fr[0], 0.0, 0.0])
            elif len(fr) == 3:                      # elliptic: normal and the two friction components
                fc = fr.copy()
            else:
                fc = np.array([fr.sum(), con.friction * (fr[0] - fr[1]), con.friction * (fr[2] - fr[3])])
            fw = con.frame.T @ fc                   # on side 1 (cloth); the geom gets -fw
            F[con.geom] -= fw
            Mo[con.geom] -= np.cross(con.pos - np.asarray(self.geoms[con.geom].pos, float), fw)
        return F, Mo
