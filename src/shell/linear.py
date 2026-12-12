"""Linear (small displacement) stiffness and lumped mass of the package's shell element, for modal analysis and static
solves of shell structures (the explicit engines have no stiffness matrix).

The stiffness is the exact linearisation of the Belytschko-Lin-Tsay element of :class:`~.reference.ReferenceEngine` about
the undeformed state: from a zero stress state, one call of ``element_step`` maps the nodal velocities (v, w) times dt to
the internal nodal forces and moments, and for an elastic material this map is linear (membrane, bending, transverse
shear and the stiffness type hourglass resistance all grow from zero in proportion to the strain increment). Element
matrices are found column by column on a disconnected copy of the mesh (every element with its own four nodes), 24 calls
in all, and assembled into a sparse matrix with 6 degrees of freedom per node (ux, uy, uz, rx, ry, rz in the world
frame). The element is used as is, with its one-point integration and hourglass coefficients of the
:class:`~.model.ShellModel`.

Drilling rotations: the element has no stiffness for the rotation about its normal, so a node where all elements are
coplanar would have a zero-energy rotation. A small penalty ties the drilling rotation of every node of an element to
the in-plane rotation of the element, ``k_d (n . theta_a - omega_e)^2 / 2`` per node with
``omega_e = (dv/dx - du/dy) / 2`` at the element centre (Hughes and Brezzi 1989 in its simplest form) and
``k_d = drill * G t A``; rigid rotations stay free of strain energy.

Mass: lumped, translational ``rho t A / 4`` per node and element plus any added (non-structural) nodal mass, rotary
``rho t A / 4 * t^2 / 12`` about all three axes (the physical rotary inertia, not the explicit engine's scaled one).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from .model import ShellModel, element_geometry
from .reference import ReferenceEngine


def element_matrices(model: ShellModel, drill: float = 1e-3) -> np.ndarray:
    """(E, 24, 24) element stiffness matrices, local node order of ``model.quads``, DOFs per node (ux, uy, uz, rx, ry, rz)."""
    E = model.n_elem
    xd = np.ascontiguousarray(model.x0[model.quads].reshape(-1, 3))
    qd = np.arange(4 * E, dtype=np.int32).reshape(E, 4)
    N = 4 * E
    md = replace(model, x0=xd, quads=qd, planes=[], bodies=[], gas=None, self_contact=False,
                 free_v=np.ones((N, 3)), free_w=np.ones((N, 3)), ext_f=np.zeros((N, 3)), ext_m=np.zeros((N, 3)),
                 mass=np.ones(N), inertia=np.ones(N), node_thick=np.repeat(model.thick, 4))
    Ke = np.zeros((E, 24, 24))
    dt = 1e-6
    for a in range(4):
        for c in range(6):
            eng = ReferenceEngine(md)                                  # zero stress, frames of the undeformed mesh
            v = np.zeros((N, 3))
            w = np.zeros((N, 3))
            (v if c < 3 else w)[qd[:, a], c % 3] = 1.0 / dt            # unit displacement / rotation over the step
            fe, me = eng.element_step(xd, v, w, dt)
            Ke[:, :, 6 * a + c] = np.concatenate([fe, me], axis=2).reshape(E, 24)
    if drill > 0:
        e1, e2, n, xl, bx, by, A = element_geometry(model.x0, model.quads)
        G = model.matE[model.mat] / (2 * (1 + model.matNu[model.mat]))
        kd = drill * G * model.thick * A
        g = np.zeros((E, 4, 24))           # g_a . u_e = n . theta_a - omega_e
        for b in range(4):
            # omega_e = 0.5 (sum_b bx_b v_b.e2 - by_b v_b.e1)
            g[:, :, 6 * b:6 * b + 3] -= 0.5 * (bx[:, b, None] * e2 - by[:, b, None] * e1)[:, None, :]
        for a in range(4):
            g[:, a, 6 * a + 3:6 * a + 6] += n
        Ke += kd[:, None, None] * np.einsum("eai,eaj->eij", g, g)
    return Ke


def assemble(model: ShellModel, Ke: np.ndarray) -> sp.csr_matrix:
    """Global (6 N, 6 N) sparse matrix from element matrices (symmetrised)."""
    dof = (6 * model.quads[:, :, None] + np.arange(6)[None, None, :]).reshape(model.n_elem, 24)
    rows = np.repeat(dof, 24, axis=1).ravel()
    cols = np.tile(dof, (1, 24)).ravel()
    K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(6 * model.n_nodes,) * 2).tocsr()
    return (0.5 * (K + K.T)).tocsr()


def asymmetry(Ke: np.ndarray) -> float:
    """Largest |K - K^T| / max|K| over the element matrices (0 for an exactly symmetric element)."""
    return float(np.abs(Ke - Ke.transpose(0, 2, 1)).max() / np.abs(Ke).max())


def lumped_mass(model: ShellModel, added=None) -> np.ndarray:
    """Diagonal of the lumped mass matrix (6 N,): ``added`` (N,) extra translational mass per node [kg]."""
    _, _, _, _, _, _, A = element_geometry(model.x0, model.quads)
    me = model.matRho[model.mat] * model.thick * A / 4.0
    N = model.n_nodes
    m = np.bincount(model.quads.ravel(), weights=np.repeat(me, 4), minlength=N)
    J = np.bincount(model.quads.ravel(), weights=np.repeat(me * model.thick**2 / 12.0, 4), minlength=N)
    if added is not None:
        m = m + np.asarray(added, float)
    return np.repeat(np.c_[m, J], 3, axis=1).ravel()


def rigid_modes(x: np.ndarray, center=None) -> np.ndarray:
    """(6 N, 6) rigid-body displacement fields: translations x, y, z, rotations about x, y, z through ``center``."""
    N = len(x)
    r = x - (np.zeros(3) if center is None else np.asarray(center, float))
    Phi = np.zeros((N, 6, 6))
    for k in range(3):
        Phi[:, k, k] = 1.0
        e = np.eye(3)[k]
        Phi[:, :3, 3 + k] = np.cross(e, r)
        Phi[:, 3 + k, 3 + k] = 1.0
    return Phi.reshape(6 * N, 6)


def free_modes(K: sp.spmatrix, m_diag: np.ndarray, k: int = 30, shift_hz: float = 0.5):
    """Lowest ``k`` free-free modes (rigid modes included): frequencies [Hz] and mass-normalised shapes (6 N, k)."""
    from scipy.sparse.linalg import eigsh

    sigma = -(2 * np.pi * shift_hz) ** 2
    lam, phi = eigsh(K.tocsc(), k=k, M=sp.diags(m_diag).tocsc(), sigma=sigma, which="LM")
    o = np.argsort(lam)
    lam, phi = lam[o], phi[:, o]
    phi /= np.sqrt(np.einsum("ik,i,ik->k", phi, m_diag, phi))[None, :]
    return np.sign(lam) * np.sqrt(np.abs(lam)) / (2 * np.pi), phi


def inertia_relief_static(K: sp.spmatrix, m_diag: np.ndarray, F: np.ndarray, Phi_r: np.ndarray) -> np.ndarray:
    """Static deflection of a free structure under the load ``F`` (6 N,) with inertia relief: the rigid-body part of the
    load is balanced by the d'Alembert forces of the rigid acceleration, the deflection is made mass orthogonal to the
    rigid modes ``Phi_r`` (6 N, 6) (mean axes). Exact for the full model (sparse direct solve)."""
    from scipy.sparse.linalg import spsolve

    M = m_diag
    Mr = Phi_r.T @ (M[:, None] * Phi_r)
    a = np.linalg.solve(Mr, Phi_r.T @ F)                          # rigid acceleration of the free body
    Fe = F - M * (Phi_r @ a)                                       # self-equilibrated load
    # statically determinate 3-2-1 support (no reactions under a self-equilibrated load), then the mean-axis projection
    fix = support_321(Phi_r)
    free = np.setdiff1d(np.arange(K.shape[0]), fix)
    u = np.zeros(K.shape[0])
    u[free] = spsolve(K.tocsr()[free][:, free].tocsc(), Fe[free])
    u -= Phi_r @ np.linalg.solve(Mr, Phi_r.T @ (M * u))
    return u


def support_321(Phi_r: np.ndarray) -> np.ndarray:
    """Six translational DOFs that remove the rigid motion (3-2-1 support), chosen from the rigid modes so that the 6 x 6
    block of the rigid modes on them is well conditioned (greedy pivoting over the translational DOFs)."""
    trans = np.flatnonzero(np.tile([1, 1, 1, 0, 0, 0], len(Phi_r) // 6))
    A = Phi_r[trans].copy()
    pick = []
    for _ in range(6):
        i = int(np.argmax(np.linalg.norm(A, axis=1)))
        pick.append(trans[i])
        r = A[i] / np.linalg.norm(A[i])
        A -= np.outer(A @ r, r)
    return np.array(sorted(pick))
