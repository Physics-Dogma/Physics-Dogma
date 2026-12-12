"""Load cases of the grasped object: squeeze between two rigid plates (the stand-in for the fingers).

The two plates are parallel (or tilted by small angles, which moves the contact away from the
antipodal points) and approach each other symmetrically along ``direction``; the total
squeeze ``d`` is the reduction of the plate gap. Rigid-body motion of the object is removed
either by the floating-frame constraints ``C u = 0`` (mean translation and mean linearised
rotation zero; :meth:`HyperelasticSolid.rigid_body_constraints`) or, for symmetric parts,
by the symmetry planes.

The force reported is the normal force of one plate on the object (for a symmetric part,
multiplied by the number of mirror copies that make the full object).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contact import PenaltyContact, RigidPlane
from .hyperelastic import NeoHookeanMaterial
from .mesher import ObjectMesh
from .solid import HyperelasticSolid
from .static import NewtonOptions, StaticProblem


def orthonormal_tangents(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(n, float) / np.linalg.norm(n)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1)


def rotate_about(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    v = np.asarray(v, float)
    return v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + axis * (axis @ v) * (1 - np.cos(angle))


def plate_pair(om: ObjectMesh, direction, depth: float, tilt=(0.0, 0.0), tilt_axis_angle: float = 0.0,
               mu: float = 0.0, one_sided: bool = False, tilt_axis=None) -> list[RigidPlane]:
    """Two rigid plates touching the object on both sides of ``direction`` that close by ``depth`` in total at t = 1.

    ``tilt`` = (angle_top, angle_bottom) [rad] rotates each plate normal about an axis
    perpendicular to ``direction`` (chosen by ``tilt_axis_angle`` in the frame of
    :func:`orthonormal_tangents`, or given as the vector ``tilt_axis``), so the plates touch the
    object away from the antipodal points. Each plate starts at the support point of the
    object along its own normal. With ``one_sided`` only the ``+direction`` plate moves (by
    ``depth``) and the other stays fixed (use with symmetry planes or Dirichlet supports).
    """
    n = np.asarray(direction, float)
    n = n / np.linalg.norm(n)
    ax = tilt_axis_vector(n, tilt_axis_angle) if tilt_axis is None else np.asarray(tilt_axis, float)
    ax = ax - (ax @ n) * n
    ax /= np.linalg.norm(ax)
    n_top = rotate_about(-n, ax, tilt[0])  # top plate normal points towards the object (-n side)
    n_bot = rotate_about(n, ax, tilt[1])
    planes = []
    for nn, name, share in ((n_top, "plate+", 1.0 if one_sided else 0.5), (n_bot, "plate-", 0.0 if one_sided else 0.5)):
        point = (om.nodes @ nn).min() * nn  # support plane: the object lies on the +nn side
        planes.append(RigidPlane(point=point, normal=nn, motion=share * depth * nn, mu=mu, name=name))
    return planes


def tilt_axis_vector(direction, tilt_axis_angle: float) -> np.ndarray:
    """Tilt axis used by :func:`plate_pair` for a given ``tilt_axis_angle``."""
    t1, t2 = orthonormal_tangents(direction)
    return np.cos(tilt_axis_angle) * t1 + np.sin(tilt_axis_angle) * t2


def transform_planes(planes: list[RigidPlane], Q: np.ndarray, om: ObjectMesh) -> list[RigidPlane]:
    """Planes mapped by the orthogonal ``Q`` (a symmetry of the object): normals and motions are
    rotated / mirrored and each plate is put back on the support of the mesh along its new normal."""
    out = []
    for p in planes:
        n = Q @ p.normal
        out.append(RigidPlane(point=(om.nodes @ n).min() * n, normal=n, motion=Q @ p.motion, mu=p.mu, name=p.name))
    return out


def canonical_rotation(shape: str, direction, tilt_axis=None) -> np.ndarray:
    """Orthogonal ``Q`` from the shape's symmetry group that maps a grasp into the canonical set.

    * sphere: any rotation; ``Q n = e_z`` and ``Q a = e_x`` for the tilt axis ``a`` (all grasps become
      a squeeze along z with tilts about x),
    * cylinder (axis z): rotation about z bringing n into the half-plane y = 0, x ≥ 0, followed by the
      half turn about x if needed so that n_z ≥ 0,
    * box: the mirror planes x = 0, y = 0, z = 0 bring n into the positive octant.

    The material is isotropic and the structured meshes are mirror symmetric, so for the box the
    mapped problem is exactly the same discrete problem; for the round shapes it is the same
    continuum problem on a rotated discretisation (difference of the order of the mesh error).
    """
    n = np.asarray(direction, float)
    n = n / np.linalg.norm(n)
    if shape == "sphere":
        a = orthonormal_tangents(n)[0] if tilt_axis is None else np.asarray(tilt_axis, float)
        a = a - (a @ n) * n
        a /= np.linalg.norm(a)
        return np.stack([a, np.cross(n, a), n])
    if shape == "cylinder":
        phi = np.arctan2(n[1], n[0])
        c, s_ = np.cos(phi), np.sin(phi)
        Q = np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]])
        if (Q @ n)[2] < 0:
            Q = np.diag([1.0, -1.0, -1.0]) @ Q
        return Q
    if shape == "box":
        return np.diag(np.where(n >= 0, 1.0, -1.0))
    raise ValueError(shape)


def symmetry_node_map(om: ObjectMesh, Q: np.ndarray, tol: float = 1e-9) -> np.ndarray | None:
    """``π`` with ``Q X_i = X_π(i)`` if ``Q`` maps the mesh nodes onto themselves, else None."""
    from scipy.spatial import cKDTree

    d, idx = cKDTree(om.nodes).query(om.nodes @ Q.T)
    if d.max() > tol * max(1.0, np.abs(om.nodes).max()) + 1e-12:
        return None
    # the triangulation must map onto itself too (true for even cell counts of the structured meshes)
    a = np.sort(om.tets[:, :4], axis=1)
    b = np.sort(idx[om.tets[:, :4]], axis=1)
    sa = {tuple(r) for r in a}
    return idx if all(tuple(r) in sa for r in b) else None


def mesh_size(om: ObjectMesh) -> float:
    """Typical corner-edge length of the mesh (median)."""
    e = om.mesh.element_edges
    return float(np.median(np.linalg.norm(om.nodes[e[:, 0]] - om.nodes[e[:, 1]], axis=1)))


@dataclass
class SqueezeCase:
    """A squeeze of ``om`` between two plates with all the pieces of the full-order problem."""

    om: ObjectMesh
    material: NeoHookeanMaterial
    planes: list[RigidPlane]
    depth: float
    formulation: str = "displacement"
    penalty_alpha: float = 200.0
    floating: bool = True
    dirichlet_dofs: np.ndarray | None = None
    options: NewtonOptions = field(default_factory=NewtonOptions)
    solid: HyperelasticSolid | None = None

    def __post_init__(self) -> None:
        if self.solid is None:
            self.solid = HyperelasticSolid(self.om.nodes, self.om.tets, self.material, self.formulation)
        self.h = mesh_size(self.om)
        self.eps_n = self.penalty_alpha * self.material.youngs_modulus / self.h
        self.contact = PenaltyContact(self.om.nodes, self.om.contact_tris, self.planes, self.eps_n)
        C = self.solid.rigid_body_constraints() if self.floating else None
        self.problem = StaticProblem(self.solid, [self.contact], dirichlet_dofs=self.dirichlet_dofs,
                                     constraints=C, options=self.options)

    def run(self, n_steps: int = 10, t_targets=None, keep_states: bool = False):
        """Solve along the squeeze; returns a dict with squeeze [m], force [N] per plate and diagnostics."""
        tt = np.linspace(1.0 / n_steps, 1.0, n_steps) if t_targets is None else np.asarray(t_targets)
        mult = self.om.symmetry_multiplicity()

        def cb(t, u, pb):
            self.contact.evaluate(u, t, tangent=False)
            info = self.contact.last_info
            forces = [float(f @ p.normal) for f, p in zip(info["force"], self.planes)]
            return {"t": float(t), "squeeze": float(t * self.depth), "force_planes": forces,
                    "force": float(np.mean(forces[:1])) * self._mult_force(),
                    "max_penetration": float(max(info["max_penetration"])),
                    "u_max": float(np.linalg.norm(u.reshape(-1, 3), axis=1).max()),
                    "u": u.copy() if keep_states else None}

        u, out, ok = self.problem.solve_path(tt, callback=cb)
        return {"ok": ok, "steps": out, "u": u, "stats": dict(self.problem.stats), "multiplicity": mult}

    def _mult_force(self) -> float:
        # force per plate of the full object: a symmetric part carries 1/2^k of it, but mirror
        # planes containing the squeeze direction split the plate, the one normal to it does not
        n = self.planes[0].normal
        k = sum(1 for ax in self.om.symmetry_axes if abs(n[ax]) < 0.5)
        return float(2**k)


def symmetry_dirichlet(om: ObjectMesh, extra_axes: tuple[int, ...] = ()) -> np.ndarray:
    """DOFs ``3 a + i`` of the nodes on the symmetry planes ``X_i = 0`` (normal component fixed).

    ``extra_axes`` adds axes whose component is fixed on *every* node (plane strain: 2)."""
    out = []
    for ax in om.symmetry_axes:
        out.append(3 * om.nodes_on_symmetry_plane(ax) + ax)
    for ax in extra_axes:
        out.append(3 * np.arange(om.n_nodes) + ax)
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def symmetric_squeeze_case(om: ObjectMesh, material: NeoHookeanMaterial, axis: int, depth: float,
                           formulation: str = "displacement", penalty_alpha: float = 200.0,
                           extra_dirichlet_axes: tuple[int, ...] = (), options: NewtonOptions | None = None) -> SqueezeCase:
    """Squeeze of a symmetric part (``axis`` must be one of its symmetry axes): a single plate at the
    top along ``+axis`` moves by ``depth / 2``; the mirror plane ``X_axis = 0`` stands for the
    other half and the other plate. The reported force is that of one plate on the full object."""
    if axis not in om.symmetry_axes:
        raise ValueError("the squeeze axis must be a symmetry axis of the part")
    n = np.zeros(3)
    n[axis] = -1.0
    top = float(om.nodes[:, axis].max())
    plane = RigidPlane(point=-top * n, normal=n, motion=0.5 * depth * n, name="plate+")
    dd = symmetry_dirichlet(om, extra_dirichlet_axes)
    return SqueezeCase(om, material, [plane], depth, formulation, penalty_alpha, floating=False,
                       dirichlet_dofs=dd, options=options or NewtonOptions())
