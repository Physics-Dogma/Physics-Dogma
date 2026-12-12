"""The elastic wing in the body frame: beam halves clamped at the fuselage, their reduced (modal) or full basis,
and the inertial coupling with the rigid body.

Each half is a :class:`~src.aero.flexwing.beam.Beam` along a straight elastic axis from the root node ``r0``
(body frame, FLU, origin at the undeformed centre of mass) in the direction ``e_s`` (outward). Its section
frame: ``e_f`` forward in the chord plane, ``e_n`` the upward normal, and the nose-up axis ``e_p = e_f x e_n``.
The nodal degrees of freedom ``[w, w', v, v', phi]`` map to the displacement and the rotation vector of the
section at node ``k``:

    u_k = w e_n + v e_f,        theta_k = w' (e_s x e_n) + v' (e_s x e_f) + phi e_p,

and a point ``p`` carried by the section moves by ``u + theta x (p - r_k)`` (linear kinematics; between nodes
``u`` and ``theta`` are interpolated linearly).

Basis: generalised elastic coordinates ``eta`` with ``x_half = Phi_half eta_half``; either the first ``n_modes``
clamped natural modes of each half (mass-normalised, the reduced model) or the identity (the full FE beam, the
reference), or any other mass-orthonormal basis given to :meth:`ElasticWing.set_basis` (the adaptive model of
:mod:`src.aero.flexwing.adaptive` enriches the modes with full-beam snapshots). Structural damping: ``zeta`` of
critical in every natural mode of the full beam, ``C = M V diag(2 zeta w) V^T M`` with all modes ``V``; every
basis gets its Galerkin projection ``Phi^T C Phi`` (for the modal basis this is ``diag(2 zeta w)``).

Rigid-body coupling (body-attached frame, clamped modes; e.g. Waszak and Schmidt, J. Aircraft 25 (1988)
563-571, without their mean-axis simplification): the kinetic energy of the beam masses with the rigid motion
``[a, alpha]`` (translation of the origin, rotation) is ``1/2 (T xi + Phi eta_dot)^T M (T xi + Phi eta_dot)`` with
``T`` the nodal DOFs of a rigid motion, so the coupled mass matrix has the blocks ``M_rr = T^T M T`` (plus the
spanwise translation and in-plane rotary terms the beam DOFs lack), ``M_er = Phi^T M T`` and
``M_ee = Phi^T M Phi``. Gravity on the beam masses enters the elastic equations as ``M_er[:, :3] g_body``, so
the modes feel the apparent gravity ``g - a`` (load factor). Not included: the centrifugal and Coriolis terms of
the body rates on the modes and the change of the inertia tensor by the deformation (small rates and
deflections).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .beam import NDOF, Beam


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@dataclass
class HalfFrame:
    r0: np.ndarray   # root node (body frame) [m]
    e_s: np.ndarray  # outward along the elastic axis
    e_f: np.ndarray  # forward, in the chord plane
    e_n: np.ndarray  # upward normal

    @property
    def e_p(self) -> np.ndarray:
        return np.cross(self.e_f, self.e_n)


class ElasticWing:
    """Two clamped beam halves (index 0 left, 1 right) with a common basis type."""

    def __init__(self, beams: list[Beam], frames: list[HalfFrame], n_modes: int | None = 6, zeta: float = 0.02):
        self.beams = beams
        self.frames = frames
        self.zeta = float(zeta)
        self.full = n_modes is None
        self.halves = []
        Phis = []
        for b in beams:
            w, V = b.modes()
            Cphys = b.M @ V @ np.diag(2.0 * self.zeta * w) @ V.T @ b.M
            Phi = np.eye(b.ndof) if self.full else V[:, :n_modes]
            self.halves.append({"w_all": w, "V_all": V, "C_full": Cphys})
            Phis.append(Phi)
        self.set_basis(Phis)

    def set_basis(self, Phis: list[np.ndarray]) -> None:
        """(Re)build every reduced quantity for the bases ``Phis`` (one (ndof, r_h) matrix per half, free DOFs):
        reduced mass, stiffness and damping ``Phi^T (M, K, C) Phi`` of the full beam operators, the nodal shapes and
        the rigid-body coupling. Used at construction and by the adaptive model when its basis grows
        (:mod:`src.aero.flexwing.adaptive`); the full operators of each half are unchanged."""
        for h, b, Phi in zip(self.halves, self.beams, Phis):
            Phi = np.asarray(Phi, float)
            h.update({"Phi": Phi, "M": Phi.T @ b.M @ Phi, "K": Phi.T @ b.K @ Phi, "C": Phi.T @ h["C_full"] @ Phi,
                      "freq": h["w_all"][:Phi.shape[1]]})
        self.sizes = [h["Phi"].shape[1] for h in self.halves]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)]).astype(int)
        self.n = int(self.offsets[-1])
        n = self.n
        self.M = np.zeros((n, n))
        self.K = np.zeros((n, n))
        self.C = np.zeros((n, n))
        for i, h in enumerate(self.halves):
            sl = slice(self.offsets[i], self.offsets[i + 1])
            self.M[sl, sl], self.K[sl, sl], self.C[sl, sl] = h["M"], h["K"], h["C"]
        # nodal displacement / rotation shapes per half: (n_nodes, 3, n)
        self.U, self.TH = [], []
        for i, (b, fr) in enumerate(zip(self.beams, self.frames)):
            Phi = np.zeros((b.ndof, n))
            Phi[:, self.offsets[i]:self.offsets[i + 1]] = self.halves[i]["Phi"]
            X = b.nodal(Phi)  # (nodes, 5, n)
            U = X[:, 0, None, :] * fr.e_n[None, :, None] + X[:, 2, None, :] * fr.e_f[None, :, None]
            TH = (X[:, 1, None, :] * np.cross(fr.e_s, fr.e_n)[None, :, None]
                  + X[:, 3, None, :] * np.cross(fr.e_s, fr.e_f)[None, :, None]
                  + X[:, 4, None, :] * fr.e_p[None, :, None])
            self.U.append(U)
            self.TH.append(TH)
        self._rigid_coupling()

    def basis(self) -> np.ndarray:
        """Block-diagonal basis (sum of the half ``ndof``, n): full free DOFs of both halves = basis @ eta."""
        nd = [b.ndof for b in self.beams]
        B = np.zeros((sum(nd), self.n))
        for i, h in enumerate(self.halves):
            B[sum(nd[:i]):sum(nd[:i + 1]), self.offsets[i]:self.offsets[i + 1]] = h["Phi"]
        return B

    # ------------------------------------------------------------ geometry helpers
    def node_positions(self, half: int) -> np.ndarray:
        fr, b = self.frames[half], self.beams[half]
        return fr.r0[None] + b.s[:, None] * fr.e_s[None]

    def locate(self, half: int, p: np.ndarray):
        """Beam element ``k`` and weight ``t`` of the section through point(s) ``p`` (projection on the axis),
        and the axis point."""
        fr, b = self.frames[half], self.beams[half]
        p = np.atleast_2d(p)
        s = np.clip((p - fr.r0) @ fr.e_s, 0.0, b.L)
        k = np.clip(np.searchsorted(b.s, s) - 1, 0, b.n_el - 1)
        t = (s - b.s[k]) / (b.s[k + 1] - b.s[k])
        return k, t, fr.r0[None] + s[:, None] * fr.e_s[None]

    def point_shapes(self, half: int, p: np.ndarray):
        """Displacement shapes (m, 3, n) of points ``p`` (m, 3) carried by the sections of a half, and the
        section rotation shapes (m, 3, n)."""
        k, t, ax = self.locate(half, p)
        U, TH = self.U[half], self.TH[half]
        u = (1 - t)[:, None, None] * U[k] + t[:, None, None] * U[k + 1]
        th = (1 - t)[:, None, None] * TH[k] + t[:, None, None] * TH[k + 1]
        arm = np.atleast_2d(p) - ax
        # theta x arm for every column: cross over axis 1
        disp = u + np.cross(th, arm[:, :, None], axisa=1, axisb=1, axisc=1)
        return disp, th

    # ------------------------------------------------------------ rigid coupling
    def _rigid_T(self, half: int) -> np.ndarray:
        """Free nodal DOFs (ndof, 6) of a rigid motion [translation, rotation] of the body."""
        fr, b = self.frames[half], self.beams[half]
        P = self.node_positions(half)
        T = np.zeros((NDOF * (b.n_el + 1), 6))
        for k in range(b.n_el + 1):
            r = P[k]
            G = np.hstack([np.eye(3), -_skew(r)])          # displacement d + alpha x r
            Gs = np.hstack([np.zeros((3, 3)), -_skew(fr.e_s)])  # derivative along s: alpha x e_s
            i = NDOF * k
            T[i] = fr.e_n @ G
            T[i + 1] = fr.e_n @ Gs
            T[i + 2] = fr.e_f @ G
            T[i + 3] = fr.e_f @ Gs
            T[i + 4] = np.concatenate([np.zeros(3), fr.e_p])
        return T[b.free]

    def _rigid_coupling(self) -> None:
        self.M_rr = np.zeros((6, 6))
        self.M_er = np.zeros((self.n, 6))
        self.mass = 0.0
        for i, (b, fr) in enumerate(zip(self.beams, self.frames)):
            T = self._rigid_T(i)
            self.M_rr += T.T @ b.M @ T
            Phi = np.zeros((b.ndof, self.n))
            Phi[:, self.offsets[i]:self.offsets[i + 1]] = self.halves[i]["Phi"]
            self.M_er += Phi.T @ b.M @ T
            # spanwise translation and the in-plane rotary inertia the beam DOFs lack (lumped node masses)
            mk = b.M_full[0::NDOF, 0::NDOF].sum(axis=1)  # lumped node masses (rows of the w block)
            P = self.node_positions(i)
            for k in range(b.n_el + 1):
                A = fr.e_s @ np.hstack([np.eye(3), -_skew(P[k])])
                self.M_rr += mk[k] * np.outer(A, A)
                Ia = b.M_full[NDOF * k + 4, NDOF * k + 4]  # rotary inertia about e_n ~ chordwise spread
                An = np.concatenate([np.zeros(3), fr.e_n])
                self.M_rr += Ia * np.outer(An, An)
            self.mass += float(mk.sum())
        self.M_er_t = self.M_er[:, :3]  # translation block: Phi^T M T_t (also the gravity loading)

    # ------------------------------------------------------------ results
    def nodal_state(self, half: int, eta: np.ndarray) -> np.ndarray:
        """(nodes, 5) nodal values of a half for generalised coordinates ``eta``."""
        sl = slice(self.offsets[half], self.offsets[half + 1])
        return self.beams[half].nodal(self.halves[half]["Phi"] @ np.asarray(eta)[sl])

    def tip(self, half: int, eta: np.ndarray) -> tuple[float, float]:
        """Tip deflection along ``e_n`` [m] and tip twist (nose up) [rad]."""
        x = self.nodal_state(half, eta)[-1]
        return float(x[0]), float(x[4])

    def root_moment(self, half: int, eta: np.ndarray) -> tuple[float, float]:
        sl = slice(self.offsets[half], self.offsets[half + 1])
        return self.beams[half].root_moments(self.halves[half]["Phi"] @ np.asarray(eta)[sl])
