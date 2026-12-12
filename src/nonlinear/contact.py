"""Penalty contact between the object surface and rigid planes, with optional Coulomb friction.

Surface discretisation
----------------------
The outer boundary is a set of tri6 faces ``[c0 c1 c2 m01 m12 m02]`` (quadratic, may be
curved). Contact is enforced at the 7 Dunavant quadrature points of every face rather
than at the nodes: for quadratic faces the consistent nodal shares of a uniform pressure
are zero at the corners, so node-based penalties would distort the pressure. With the
reference area element ``dA`` and the shape functions ``N_a`` at a quadrature point

    x = Σ_a N_a x_a,    g = n · (x - x_p(t)),    p = ε_N ⟨-g⟩,
    f_a = Σ_qp N_a (p n + t_T) dA,

``n`` is the unit normal of the plate pointing towards the object and ``x_p(t)`` a point on
the plate. ``p`` is a nominal (per reference area) pressure; the frictionless part derives
from the energy ``Σ ε_N/2 ⟨-g⟩² dA``.

Friction (regularised Coulomb)
------------------------------
Elastic-slip regularisation with a return map (the frictional analogue of plasticity). Each
quadrature point stores an anchor ``a`` in the plate's frame (it moves with the plate):

    s = P_T (x - a - d(t)),  t_tr = -ε_T s,
    stick  |t_tr| ≤ μ p :  t_T = t_tr,              ∂t_T/∂x = -ε_T P_T
    slip                 :  t_T = μ p t_tr/|t_tr|,   ∂t_T/∂x = -μ p ε_T (P_T - e eᵀ)/|t_tr| + μ e ⊗ ∂p/∂x

with ``P_T = I - n nᵀ`` and ``e = t_tr/|t_tr|``. :meth:`PenaltyContact.commit` updates the
anchors after a converged load step. The slip tangent is not symmetric. ``ε_T`` is the
tangential penalty (stick stiffness per area); the slip before sliding is ``μ p / ε_T``.

Sign convention: ``evaluate`` returns the contact force on the object ``f_c`` and its
derivative ``K_c = ∂f_c/∂u``; the residual of the object is ``f_int - f_c`` with tangent
``K_int - K_c``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

# --------------------------------------------------------------------------- #
# tri6 shape functions and quadrature
# --------------------------------------------------------------------------- #
_A1, _B1 = 0.059715871789770, 0.470142064105115
_A2, _B2 = 0.797426985353087, 0.101286507323456
_W0, _W1, _W2 = 0.225, 0.132394152788506, 0.125939180544827
TRI7_BARY = np.array([[1 / 3, 1 / 3, 1 / 3],
                      [_A1, _B1, _B1], [_B1, _A1, _B1], [_B1, _B1, _A1],
                      [_A2, _B2, _B2], [_B2, _A2, _B2], [_B2, _B2, _A2]])
TRI7_W = 0.5 * np.array([_W0, _W1, _W1, _W1, _W2, _W2, _W2])  # reference triangle area 1/2


def tri6_shape(bary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shape functions (Q, 6) and derivatives w.r.t. (ξ, η) (Q, 6, 2) at barycentric points
    ``(L0, L1, L2)`` with ``ξ = L1, η = L2``; node order c0 c1 c2 m01 m12 m02."""
    L0, L1, L2 = bary[:, 0], bary[:, 1], bary[:, 2]
    N = np.stack([L0 * (2 * L0 - 1), L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), 4 * L0 * L1, 4 * L1 * L2, 4 * L0 * L2], 1)
    dxi = np.stack([-(4 * L0 - 1), 4 * L1 - 1, 0 * L0, 4 * (L0 - L1), 4 * L2, -4 * L2], 1)
    deta = np.stack([-(4 * L0 - 1), 0 * L0, 4 * L2 - 1, -4 * L1, 4 * L1, 4 * (L0 - L2)], 1)
    return N, np.stack([dxi, deta], axis=2)


@dataclass
class RigidPlane:
    """Rigid plane ``n · (x - (point + t · motion)) = 0``; the object lives on the ``+n`` side.

    ``motion`` (3,) is the plate displacement at load factor ``t = 1`` (linear in ``t``); a
    callable ``path(t) -> (3,)`` overrides it (e.g. press, then slide).
    """

    point: np.ndarray
    normal: np.ndarray
    motion: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mu: float = 0.0  # Coulomb coefficient (0 = frictionless)
    name: str = "plate"
    path: object = None

    def __post_init__(self) -> None:
        self.point = np.asarray(self.point, float)
        n = np.asarray(self.normal, float)
        self.normal = n / np.linalg.norm(n)
        self.motion = np.asarray(self.motion, float)

    def displacement(self, t: float) -> np.ndarray:
        if self.path is not None:
            return np.asarray(self.path(t), float)
        return t * self.motion

    def position(self, t: float) -> np.ndarray:
        return self.point + self.displacement(t)


class PenaltyContact:
    """Gauss-point penalty contact of a tri6 face set against rigid planes.

    Parameters
    ----------
    nodes : (N, 3) reference coordinates of the whole mesh
    tris : (F, 6) global node ids of the candidate faces
    planes : list of RigidPlane
    eps_n : normal penalty [Pa/m]
    eps_t : tangential penalty [Pa/m] (default ``eps_n``)

    The face set is renumbered locally: ``self.node_ids`` (n_loc,) are the global nodes used
    by the faces, and :meth:`evaluate_local` works on their displacements only, which is what
    the reduced model needs (only those rows of Φ are touched).
    """

    def __init__(self, nodes: np.ndarray, tris: np.ndarray, planes: list[RigidPlane], eps_n: float,
                 eps_t: float | None = None):
        tris = np.asarray(tris, dtype=np.int64)
        self.node_ids, loc = np.unique(tris, return_inverse=True)
        self.tris_local = loc.reshape(tris.shape)
        self.tris = tris
        self.n_global_nodes = int(nodes.shape[0])
        self.X = np.asarray(nodes, float)[self.node_ids]
        self.planes = list(planes)
        self.eps_n = float(eps_n)
        self.eps_t = float(eps_n if eps_t is None else eps_t)
        self.N, dN = tri6_shape(TRI7_BARY)
        Xf = self.X[self.tris_local]  # (F, 6, 3)
        t1 = np.einsum("qa,fai->fqi", dN[:, :, 0], Xf)
        t2 = np.einsum("qa,fai->fqi", dN[:, :, 1], Xf)
        self.dA = np.linalg.norm(np.cross(t1, t2), axis=2) * TRI7_W[None, :]  # (F, Q)
        self.Xq = np.einsum("qa,fai->fqi", self.N, Xf)
        F, Q = self.dA.shape
        self.anchor = [self.Xq.copy() for _ in self.planes]  # in each plate's frame
        self.state = [np.zeros((F, Q), dtype=np.int8) for _ in self.planes]  # 0 off, 1 stick, 2 slip
        self.last_info: dict = {}

    # ------------------------------------------------------------ sizes
    @property
    def n_faces(self) -> int:
        return int(self.tris.shape[0])

    @property
    def n_local(self) -> int:
        return int(self.node_ids.shape[0])

    @property
    def local_dofs(self) -> np.ndarray:
        return (3 * self.node_ids[:, None] + np.arange(3)[None, :]).reshape(-1)

    @property
    def area(self) -> float:
        return float(self.dA.sum())

    # ------------------------------------------------------------ kernel
    def _traction(self, xq: np.ndarray, plane: RigidPlane, k: int, t: float, tangent: bool):
        """Traction (F,Q,3), its x-derivative (F,Q,3,3), gap (F,Q), state (F,Q)."""
        n = plane.normal
        g = (xq - plane.position(t)) @ n
        act = g < 0.0
        p = np.where(act, -self.eps_n * g, 0.0)
        tau = p[..., None] * n
        D = None
        if tangent:
            D = np.where(act[..., None, None], -self.eps_n * np.outer(n, n), 0.0)
        state = act.astype(np.int8)
        if plane.mu > 0.0:
            PT = np.eye(3) - np.outer(n, n)
            s = (xq - self.anchor[k] - plane.displacement(t)) @ PT
            ttr = -self.eps_t * s
            nt = np.linalg.norm(ttr, axis=-1)
            slip = act & (nt > plane.mu * p)
            stick = act & ~slip
            e = np.divide(ttr, nt[..., None], out=np.zeros_like(ttr), where=nt[..., None] > 0)
            tT = np.where(stick[..., None], ttr, 0.0) + np.where(slip[..., None], plane.mu * p[..., None] * e, 0.0)
            tau = tau + tT
            state = np.where(slip, 2, state).astype(np.int8)
            if tangent:
                Dst = -self.eps_t * PT
                ee = np.einsum("...i,...j->...ij", e, e)
                fac = np.divide(plane.mu * p * self.eps_t, nt, out=np.zeros_like(nt), where=nt > 0)
                Dsl = -fac[..., None, None] * (PT - ee) + plane.mu * np.einsum("...i,j->...ij", e, -self.eps_n * n)
                D = D + np.where(stick[..., None, None], Dst, 0.0) + np.where(slip[..., None, None], Dsl, 0.0)
        return tau, D, g, state

    def evaluate_local(self, u_local: np.ndarray, t: float, tangent: bool = True):
        """Contact force on the local nodes (3 n_loc,), tangent ∂f/∂u (sparse, local) or None,
        and the frictionless penalty energy. ``u_local`` is (n_loc, 3) or flat."""
        u_local = np.asarray(u_local, float).reshape(-1, 3)
        xf = self.X[self.tris_local] + u_local[self.tris_local]  # (F, 6, 3)
        xq = np.einsum("qa,fai->fqi", self.N, xf)
        F, Q = self.dA.shape
        f = np.zeros((F, 6, 3))
        Kf = np.zeros((F, 6, 3, 6, 3)) if tangent else None
        any_active = np.zeros(F, dtype=bool)
        energy = 0.0
        info = {"force": [], "max_penetration": [], "n_active": [], "n_slip": []}
        for k, plane in enumerate(self.planes):
            tau, D, g, state = self._traction(xq, plane, k, t, tangent)
            act = state > 0
            if not act.any():
                info["force"].append(np.zeros(3))
                info["max_penetration"].append(0.0)
                info["n_active"].append(0)
                info["n_slip"].append(0)
                continue
            w = self.dA
            f += np.einsum("qa,fq,fqi->fai", self.N, w, tau)
            energy += 0.5 * self.eps_n * float(np.sum(w * np.where(act, g, 0.0) ** 2))
            rows = act.any(axis=1)
            any_active |= rows
            if tangent:
                Kf[rows] += np.einsum("qa,qb,fq,fqik->faibk", self.N, self.N, w[rows], D[rows])
            info["force"].append(np.einsum("fq,fqi->i", w, tau))
            info["max_penetration"].append(float(max(0.0, -g[act].min())))
            info["n_active"].append(int(act.sum()))
            info["n_slip"].append(int((state == 2).sum()))
        fl = np.bincount(self.tris_local.reshape(-1).repeat(3) * 3 + np.tile(np.arange(3), 6 * F),
                         weights=f.reshape(-1), minlength=3 * self.n_local)
        self.last_info = info
        if not tangent:
            return fl, None, energy
        fa = np.flatnonzero(any_active)
        if fa.size == 0:
            return fl, sp.csr_matrix((3 * self.n_local, 3 * self.n_local)), energy
        d = (3 * self.tris_local[fa][:, :, None] + np.arange(3)[None, None, :]).reshape(len(fa), 18)
        rows = np.repeat(d[:, :, None], 18, axis=2).reshape(-1)
        cols = np.repeat(d[:, None, :], 18, axis=1).reshape(-1)
        K = sp.coo_matrix((Kf[fa].reshape(-1), (rows, cols)), shape=(3 * self.n_local, 3 * self.n_local)).tocsr()
        return fl, K, energy

    def evaluate(self, u: np.ndarray, t: float, tangent: bool = True):
        """Global version: ``u`` (3N,) -> force (3N,), sparse tangent (3N × 3N) or None, energy."""
        u = np.asarray(u, float).reshape(-1, 3)
        fl, Kl, e = self.evaluate_local(u[self.node_ids], t, tangent)
        ld = self.local_dofs
        n = 3 * self.n_global_nodes
        f = np.zeros(n)
        f[ld] = fl
        if not tangent:
            return f, None, e
        P = sp.csr_matrix((np.ones(len(ld)), (ld, np.arange(len(ld)))), shape=(n, len(ld)))
        return f, (P @ Kl @ P.T).tocsr(), e

    def commit(self, u_local_or_global: np.ndarray, t: float) -> None:
        """Update the friction anchors after a converged step (no-op without friction)."""
        if not any(p.mu > 0 for p in self.planes):
            return
        u = np.asarray(u_local_or_global, float).reshape(-1, 3)
        if u.shape[0] == self.n_global_nodes and self.n_global_nodes != self.n_local:
            u = u[self.node_ids]
        xq = np.einsum("qa,fai->fqi", self.N, self.X[self.tris_local] + u[self.tris_local])
        for k, plane in enumerate(self.planes):
            if plane.mu <= 0:
                continue
            tau, _, g, state = self._traction(xq, plane, k, t, False)
            d = plane.displacement(t)
            n = plane.normal
            tT = tau - (tau @ n)[..., None] * n
            new = xq - d
            slip = state == 2
            stick = state == 1
            a = self.anchor[k]
            a_slip = xq + tT / self.eps_t - d
            self.anchor[k] = np.where(stick[..., None], a, np.where(slip[..., None], a_slip, new))
            self.state[k] = state

    def reset(self) -> None:
        self.anchor = [self.Xq.copy() for _ in self.planes]
        for s in self.state:
            s[:] = 0

    def plane_forces(self) -> list[np.ndarray]:
        """Resultant force of each plane on the object from the last evaluation."""
        return [np.asarray(f) for f in self.last_info.get("force", [])]


def default_penalty(material_E: float, h: float, alpha: float = 50.0) -> float:
    """Normal penalty ``ε_N = α E / h`` [Pa/m]: the penetration is about ``p h / (α E)``."""
    return alpha * material_E / h
