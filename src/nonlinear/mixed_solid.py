"""Hyperelastic solid on a mixed H20 + T10 mesh with hanging-node ties (hex-dominant object meshes).

Blocks
------
:class:`MixedHyperelasticSolid` holds one :class:`~src.nonlinear.solid.HyperelasticSolid` per element block
(T10 with the 4-point rule, H20 with 3×3×3 Gauss) on the same nodes and sums their energies, forces and
tangents. Every block uses the same material and formulation (displacement or mean dilatation per element).

Ties
----
The hex/tet interface of :func:`src.geometry.finger.build_quadratic_mesh` has hanging nodes: the mid node of a
quad diagonal is a node of the T10 but not of the H20, and is tied to the quad's 8 nodes,
``u_s = Σ_k w_k u_mk`` (corner -1/4, mid-edge 1/2: the quad8 shape functions at the centre). The ties are
imposed exactly by master-slave elimination, as in :func:`src.fem.solver.tie_transformation`: ``u = T ũ``
with ``T`` the identity on the non-slave DOFs and the tie weights on the slave rows (slave columns zero), so

    f̃ = Tᵀ f(T ũ),     K̃ = Tᵀ K(T ũ) T + k_s P_s,

``P_s`` the projector on the slave DOFs of ``ũ`` (dummy unknowns that carry no physics: they are held at 0 by
the spring ``k_s`` of the order of the stiffness diagonal and never enter ``u``). :class:`TiedSolid` wraps any
solid this way and has the interface of :class:`~src.nonlinear.solid.HyperelasticSolid` that the static
solver, the plate / face contact and the grasp objects use (``assemble``, ``nodes``, ``n_dof``,
``nodal_volumes``, ``gravity_force``, ``rigid_body_constraints``, ``rigid_body_modes``), all in the ``ũ``
coordinates. Slave nodes are interior (the hex core never reaches the surface), so contact, which acts on
surface nodes only, sees ``ũ = u`` there.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..fem.solver import tie_transformation
from .hyperelastic import NeoHookeanMaterial
from .solid import HyperelasticSolid, rigid_body_constraint_matrix, rigid_body_mode_matrix


class MixedHyperelasticSolid:
    """Sum of :class:`HyperelasticSolid` blocks (``blocks``: list of connectivities, T10 and / or H20)."""

    def __init__(self, nodes: np.ndarray, blocks, material: NeoHookeanMaterial, formulation: str = "displacement") -> None:
        self.nodes = np.ascontiguousarray(nodes, dtype=float)
        self.material = material
        self.formulation = formulation
        self.parts = [HyperelasticSolid(self.nodes, np.asarray(c, np.int64), material, formulation) for c in blocks if len(c)]
        self._sum = None

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_dof(self) -> int:
        return 3 * self.n_nodes

    @property
    def n_elements(self) -> int:
        return int(sum(p.n_elements for p in self.parts))

    def assemble(self, u: np.ndarray, tangent: bool = True, weights=None):
        if weights is not None:
            raise ValueError("element weights are not supported by the mixed solid")
        E, f, K = 0.0, np.zeros(self.n_dof), None
        for p in self.parts:
            e, fp, Kp = p.assemble(u, tangent=tangent)
            E += e
            f += fp
            if tangent:
                K = Kp if K is None else K + Kp
        return E, f, (K.tocsr() if tangent else None)

    def energy(self, u: np.ndarray) -> float:
        return self.assemble(u, tangent=False)[0]

    def internal_force(self, u: np.ndarray) -> np.ndarray:
        return self.assemble(u, tangent=False)[1]

    def nodal_volumes(self) -> np.ndarray:
        return np.sum([p.nodal_volumes() for p in self.parts], axis=0)

    def gravity_force(self, gvec=(0.0, 0.0, -9.81)) -> np.ndarray:
        m = self.material.density * self.nodal_volumes()
        return (m[:, None] * np.asarray(gvec, float)[None, :]).reshape(-1)

    def rigid_body_constraints(self, center=None) -> np.ndarray:
        return rigid_body_constraint_matrix(self.nodes, self.nodal_volumes(), center)

    def rigid_body_modes(self) -> np.ndarray:
        return rigid_body_mode_matrix(self.nodes, self.nodal_volumes())


class TiedSolid:
    """Master-slave elimination of the hanging-node ties of ``mesh`` around ``solid`` (module docstring)."""

    def __init__(self, solid, mesh) -> None:
        self.solid = solid
        self.mesh = mesh
        self.T = tie_transformation(mesh)
        if self.T is None:
            raise ValueError("mesh has no ties; use the solid directly")
        self.T = self.T.tocsr()
        self.TT = self.T.T.tocsr()
        self.slave_dofs = np.sort((3 * mesh.tie_slaves[:, None] + np.arange(3)[None, :]).reshape(-1))
        _, _, K0 = solid.assemble(np.zeros(solid.n_dof), tangent=True)
        Kt = self.TT @ K0 @ self.T
        d = np.abs(Kt.diagonal())
        self.k_slave = float(np.median(d[d > 0]))
        self.P = sp.csr_matrix((np.full(len(self.slave_dofs), self.k_slave), (self.slave_dofs, self.slave_dofs)),
                               shape=K0.shape)
        self.material = getattr(solid, "material", None)
        self.formulation = getattr(solid, "formulation", None)

    # ------------------------------------------------------------ sizes / geometry
    @property
    def nodes(self) -> np.ndarray:
        return self.solid.nodes

    @property
    def n_nodes(self) -> int:
        return self.solid.n_nodes

    @property
    def n_dof(self) -> int:
        return self.solid.n_dof

    @property
    def n_elements(self) -> int:
        return self.solid.n_elements

    def expand(self, u_tilde: np.ndarray) -> np.ndarray:
        """Physical displacement ``u = T ũ`` (3N,)."""
        return np.asarray(self.T @ np.asarray(u_tilde, float)).reshape(-1)

    # ------------------------------------------------------------ mechanics
    def assemble(self, u_tilde: np.ndarray, tangent: bool = True, weights=None):
        ut = np.asarray(u_tilde, float)
        u = self.T @ ut
        E, f, K = self.solid.assemble(u, tangent=tangent, weights=weights)
        us = ut[self.slave_dofs]
        ft = self.TT @ f
        ft[self.slave_dofs] += self.k_slave * us
        E = E + 0.5 * self.k_slave * float(us @ us)
        if not tangent:
            return E, ft, None
        Kt = (self.TT @ K @ self.T + self.P).tocsr()
        return E, ft, Kt

    @property
    def K(self) -> sp.csr_matrix:
        """Constant tangent at ``ũ = 0`` (linear solids)."""
        if not hasattr(self, "_K0"):
            self._K0 = self.assemble(np.zeros(self.n_dof), tangent=True)[2]
        return self._K0

    def energy(self, u_tilde: np.ndarray) -> float:
        return self.assemble(u_tilde, tangent=False)[0]

    def internal_force(self, u_tilde: np.ndarray) -> np.ndarray:
        return self.assemble(u_tilde, tangent=False)[1]

    def nodal_volumes(self) -> np.ndarray:
        """``Tᵀ m``: the volume shares of the slave nodes passed to their masters (same total)."""
        m = self.solid.nodal_volumes()
        return np.asarray(self.TT @ np.repeat(m, 3)).reshape(-1, 3)[:, 0]

    def gravity_force(self, gvec=(0.0, 0.0, -9.81)) -> np.ndarray:
        return np.asarray(self.TT @ self.solid.gravity_force(gvec)).reshape(-1)

    def rigid_body_constraints(self, center=None) -> np.ndarray:
        C = self.solid.rigid_body_constraints(center)
        C = np.asarray((self.TT @ C.T).T)  # C T
        return C / np.linalg.norm(C, axis=1, keepdims=True)

    def rigid_body_modes(self) -> np.ndarray:
        """Rigid modes in ``ũ``: the physical modes with the (dummy) slave rows zeroed (``T`` reproduces
        linear fields, so ``T ũ`` is the rigid motion on every node)."""
        R = np.array(self.solid.rigid_body_modes())
        R[self.slave_dofs] = 0.0
        return R


def solid_for_mesh(om, material: NeoHookeanMaterial, formulation: str = "displacement"):
    """The hyperelastic solid of an :class:`~src.nonlinear.mesher.ObjectMesh`: plain T10, or the mixed H20 +
    T10 solid with the ties eliminated (:class:`TiedSolid`) for a hex-dominant mesh."""
    fe = om.mesh
    if fe.n_hexes == 0 and fe.n_ties == 0:
        return HyperelasticSolid(fe.nodes, fe.tets, material, formulation)
    s = MixedHyperelasticSolid(fe.nodes, [fe.tets, fe.hexes], material, formulation)
    return TiedSolid(s, fe) if fe.n_ties else s


def linear_solid_for_mesh(om, material):
    """Linear elastic counterpart of :func:`solid_for_mesh` (small strain, the T10 / H20 stiffness of
    :mod:`src.fem.assembly`), ties eliminated the same way."""
    from ..fem.linear_solid import LinearElasticSolid

    fe = om.mesh
    if fe.n_hexes == 0 and fe.n_ties == 0:
        return LinearElasticSolid(fe.nodes, fe.tets, material)
    s = MixedLinearSolid(fe.nodes, [fe.tets, fe.hexes], material)
    return TiedSolid(s, fe) if fe.n_ties else s


class MixedLinearSolid:
    """Linear elastic solid on T10 + H20 blocks (``K`` from :func:`src.fem.assembly.assemble_global_stiffness`)."""

    formulation = "linear"

    def __init__(self, nodes: np.ndarray, blocks, material) -> None:
        from ..fem.assembly import assemble_global_stiffness

        self.nodes = np.ascontiguousarray(nodes, dtype=float)
        self.material = material
        self.blocks = [np.asarray(c, np.int64) for c in blocks if len(c)]
        K, data = assemble_global_stiffness(self.nodes, self.blocks, material, return_element_data=True)
        self.K = sp.csr_matrix(0.5 * (K + K.T))
        m = np.zeros(len(self.nodes))
        for c, ms in zip(self.blocks, data.mass_shares):
            m += np.bincount(c.reshape(-1), weights=ms.reshape(-1), minlength=len(self.nodes))
        self._m = m

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_dof(self) -> int:
        return 3 * self.n_nodes

    @property
    def n_elements(self) -> int:
        return int(sum(len(c) for c in self.blocks))

    def assemble(self, u: np.ndarray, tangent: bool = True, weights=None):
        if weights is not None:
            raise ValueError("element weights are not supported by the linear solid")
        f = self.K @ np.asarray(u, float)
        return 0.5 * float(u @ f), f, (self.K if tangent else None)

    def nodal_volumes(self) -> np.ndarray:
        return self._m

    def gravity_force(self, gvec=(0.0, 0.0, -9.81)) -> np.ndarray:
        m = self.material.density * self._m
        return (m[:, None] * np.asarray(gvec, float)[None, :]).reshape(-1)

    def rigid_body_constraints(self, center=None) -> np.ndarray:
        return rigid_body_constraint_matrix(self.nodes, self._m, center)

    def rigid_body_modes(self) -> np.ndarray:
        return rigid_body_mode_matrix(self.nodes, self._m)
