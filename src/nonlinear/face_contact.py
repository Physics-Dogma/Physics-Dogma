"""Penalty contact of the object surface with moving rigid faces (finger pads, table), with friction.

The same Gauss-point penalty method as :mod:`src.nonlinear.contact` (7 Dunavant points on every
outer tri6 face, ``p = ε_N ⟨-g⟩`` per reference area, regularised Coulomb friction with a return
map), extended in two ways for the grasp examples:

* **Finite faces with a rounded edge.** A face is a rectangle (:class:`~src.grasp.panda_pads.RigidFace`:
  centre ``c``, axes ``(e1, e2)``, inward normal ``n``, half extents ``(a1, a2)``, edge band ``b``).
  With in-plane coordinates ``ξ_i = e_i · (x - c)`` the penalty energy density is

      ψ = ε_N/2 ⟨-g⟩² w(ξ1, ξ2),   w = φ(ξ1; a1, b) φ(ξ2; a2, b),

  ``φ = 1`` for ``|ξ| ≤ a - b``, ``0`` for ``|ξ| ≥ a`` and the quintic smoothstep in between, so the
  stiffness fades out over the band (a rounded edge) and the energy stays C². Traction and tangent
  follow from ψ (``∇w`` the in-plane gradient, ``H_w`` its Hessian):

      τ_N = p w n - p²/(2 ε_N) ∇w,
      ∂τ_N/∂x = -ε_N w n⊗n + p (n⊗∇w + ∇w⊗n) - p²/(2 ε_N) H_w      (symmetric).

  An infinite face (``a = ∞``) has ``w = 1``: the rigid plane of :mod:`src.nonlinear.contact`.
  Points more than ``depth`` behind the face are not in contact.

* **Faces that move with a full rigid motion.** Between the committed pose ``(c₀, R₀)`` and the
  target pose ``(c₁, R₁)`` of a step the face follows ``c(t) = c₀ + t (c₁ - c₀)``,
  ``R(t) = R₀ exp(t log(R₀ᵀ R₁))``. Friction anchors are stored in face coordinates, so they move and
  turn with the face: ``a(t) = c(t) + R(t) a_loc``.

Friction (elastic-slip regularisation): with ``P_T = I - n nᵀ``, ``s = P_T (x - a)``, the trial
traction ``t_tr = -ε_T s`` and the cone ``μ p w``:

    stick  |t_tr| ≤ μ p w :  t_T = t_tr,           ∂t_T/∂x = -ε_T P_T
    slip                  :  t_T = μ p w e,        ∂t_T/∂x = -μ p w ε_T (P_T - e eᵀ)/|t_tr| + μ e ⊗ (-ε_N w n + p ∇w)

``e = t_tr/|t_tr|``. :meth:`FaceContact.commit` updates the anchors after a converged (sub)step
and makes the reached pose the new committed pose.

Damping (dynamic models only: ``evaluate_local(..., h=h)`` with the substep ``h``; ``h=None`` is the
undamped law above). Per point the committed history holds the gap ``gap0`` at the last commit, the
approach speed at contact onset ``vimp`` (0: not in contact at the last commit) and the spring vector
``sprev`` (face coordinates) at the last commit.

* Normal pressure comes from the penalty contact. The FEM material supplies impact dissipation.
* Tangential (optional, off by default: ``τ_T = 0``), a Cundall-Strack dashpot on the stick spring: ``t_tr = -ε_T (s + τ_T ṡ)``,
  ``ṡ = (s - R sprev)/h``, ``τ_T`` = ``tangential_damping_time`` [s], capped by the cone as above
  (stick tangent ``-ε_T (1 + τ_T/h) P_T``). The element is spring ``ε_T`` parallel to dashpot ``ε_T τ_T``,
  in series with the Coulomb slider; at a slipping commit the slider takes the backward-Euler return, the
  element force equals the cone traction: ``s' = (-t_T/ε_T + (τ_T/h) R sprev) / (1 + τ_T/h)`` (slider
  dissipation ≥ 0; without damping ``s' = -t_T/ε_T``). Spring plus dashpot carry the cone force as in
  LAMMPS ``gran/hooke/history`` and Luding, Granular Matter 10 (2008) 235-246, but those keep the dashpot
  force at its trial value (``s' = -t_T/ε_T - (τ_T/h)(s_tr - R sprev)``, the slider then in series with the
  spring alone), which is not the return of this element and is not dissipative when the dashpot force
  alone exceeds the cone (docs/DETAILS.md, "Backward-Euler slip update").
  The default :data:`TANGENTIAL_DAMPING_TIME` is 0: the stick mode of the penalty spring (about 0.4 to 1 kHz for the
  grasped objects) is not resolved by the step and is removed by backward Euler for any damping ratio of order 1,
  so the dashpot only acts as a viscous friction law at low slip speed, for which there are no material data.

Interface as :class:`src.nonlinear.contact.PenaltyContact` (``evaluate``, ``evaluate_local``,
``commit``, ``local_dofs``), so the reduced contact of :mod:`src.nonlinear.rom` wraps it unchanged.
Sign convention: ``evaluate`` returns the force on the object ``f_c`` and ``K_c = ∂f_c/∂u``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation

from .contact import TRI7_BARY, TRI7_W, tri6_shape
from .contact_kernels import HAVE_NUMBA, face_points, quadrature_points

SLIP_TOL = 1e-8  # relative: slip only if |t_tr| > (1 + SLIP_TOL) μ p
TANGENTIAL_DAMPING_TIME = 0.0  # default τ_T of the friction dashpot [s]: 0, pure penalty-regularised Coulomb friction
                               # (user decision 2026-11-15; the former 0.01 s had no material basis, it was 14 to 34 times
                               # critical for the pad stick mode and only acted as a low-speed viscous friction law;
                               # docs/DETAILS.md, round i, 3, and round k). A nonzero value keeps the dashpot below.
V_FLOOR = 0.1    # lower bound for the legacy onset-speed history in saved states
V_IMPACT = 0.02  # [m/s] normal speed of an active point above which it is in an impact (dynamic step)


_NO_KF = np.zeros((1, 6, 3, 6, 3))  # placeholder tangent buffer of the compiled kernel (tangent off)


def _smoothstep(s: np.ndarray):
    """Quintic smoothstep S(s) on [0, 1] (clamped) and its first two derivatives."""
    s = np.clip(s, 0.0, 1.0)
    S = s**3 * (10.0 - 15.0 * s + 6.0 * s * s)
    dS = 30.0 * s * s * (s - 1.0) ** 2
    d2S = 60.0 * s * (2.0 * s - 1.0) * (s - 1.0)
    return S, dS, d2S


def edge_window(xi: np.ndarray, a: float, b: float):
    """``φ(ξ; a, b)`` and its first and second derivatives in ξ (arrays like ``xi``)."""
    if not np.isfinite(a):
        one = np.ones_like(xi)
        return one, 0.0 * xi, 0.0 * xi
    if b <= 0.0:
        return (np.abs(xi) <= a).astype(float), 0.0 * xi, 0.0 * xi
    s = (a - np.abs(xi)) / b
    S, dS, d2S = _smoothstep(s)
    inside = (s > 0.0) & (s < 1.0)
    d1 = np.where(inside, -np.sign(xi) * dS / b, 0.0)
    d2 = np.where(inside, d2S / (b * b), 0.0)
    return S, d1, d2


def interpolate_pose(c0, R0, c1, R1, t: float):
    """``c(t)``, ``R(t)`` between two poses (linear centre, geodesic rotation)."""
    c = (1.0 - t) * c0 + t * c1
    if t == 0.0:
        return c, R0
    if t == 1.0:
        return c, R1
    dR = R0.T @ R1
    if np.array_equal(R0, R1) or np.abs(dR - np.eye(3)).max() < 1e-15:  # pure translation (the usual case)
        return c, R0
    rv = Rotation.from_matrix(dR).as_rotvec()
    return c, R0 @ Rotation.from_rotvec(t * rv).as_matrix()


class FaceContact:
    """Gauss-point penalty contact of a tri6 face set against moving rigid faces.

    Parameters
    ----------
    nodes : (N, 3) reference coordinates of the mesh (world frame of the placed object)
    tris : (F, 6) global node ids of the candidate faces
    faces : list of :class:`~src.grasp.panda_pads.RigidFace` (initial = committed poses)
    eps_n : normal penalty [Pa/m] (scalar or one per face)
    eps_t : tangential penalty [Pa/m] (default ``eps_n``)
    tangential_damping_time : ``τ_T`` of the friction dashpot [s] (default :data:`TANGENTIAL_DAMPING_TIME`)
    """

    def __init__(self, nodes: np.ndarray, tris: np.ndarray, faces: list, eps_n, eps_t=None,
                 tangential_damping_time: float | None = None):
        tris = np.asarray(tris, dtype=np.int64)
        self.node_ids, loc = np.unique(tris, return_inverse=True)
        self.tris_local = loc.reshape(tris.shape)
        self.tris = tris
        self.n_global_nodes = int(nodes.shape[0])
        self.X = np.asarray(nodes, float)[self.node_ids]
        k = len(faces)
        self.eps_n = np.broadcast_to(np.asarray(eps_n, float), (k,)).copy()
        self.eps_t = self.eps_n.copy() if eps_t is None else np.broadcast_to(np.asarray(eps_t, float), (k,)).copy()
        self.N, dN = tri6_shape(TRI7_BARY)
        Xf = self.X[self.tris_local]
        t1 = np.einsum("qa,fai->fqi", dN[:, :, 0], Xf)
        t2 = np.einsum("qa,fai->fqi", dN[:, :, 1], Xf)
        self.dA = np.linalg.norm(np.cross(t1, t2), axis=2) * TRI7_W[None, :]  # (F, Q)
        self.Xq = np.einsum("qa,fai->fqi", self.N, Xf)
        self.faces = list(faces)       # committed poses
        self.targets = list(faces)     # poses at t = 1 of the current step
        F, Q = self.dA.shape
        self.anchor = [self._local(self.Xq, f.center, f.R) for f in self.faces]
        self.state = [np.zeros((F, Q), dtype=np.int8) for _ in self.faces]  # 0 off, 1 stick, 2 slip
        self.gap0 = [(self.Xq - f.center) @ f.R[:, 2] for f in self.faces]  # gap at the last commit
        self.vimp = [np.zeros((F, Q)) for _ in self.faces]                  # approach speed at contact onset
        self.sprev = [np.zeros((F, Q, 3)) for _ in self.faces]              # spring vector (face coordinates)
        self.tangential_damping_time = (TANGENTIAL_DAMPING_TIME if tangential_damping_time is None
                                        else float(tangential_damping_time))
        self.last_info: dict = {}
        self.sel: np.ndarray | None = None  # faces evaluated this step (:meth:`prepare`); None: all
        self.missed = 0                     # contact points found outside the selection (added at commit)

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
    def names(self) -> list[str]:
        return [f.name for f in self.faces]

    # ------------------------------------------------------------ poses
    @staticmethod
    def _local(x: np.ndarray, c: np.ndarray, R: np.ndarray) -> np.ndarray:
        return (x - c) @ R

    def set_targets(self, faces: list) -> None:
        """Target poses (t = 1) of the next step; same faces, same order (μ, extents may change)."""
        if len(faces) != len(self.faces):
            raise ValueError("number of faces changed")
        self.targets = list(faces)

    def pose(self, k: int, t: float):
        f0, f1 = self.faces[k], self.targets[k]
        return interpolate_pose(f0.center, f0.R, f1.center, f1.R, t)

    def moving(self, tol: float = 0.0) -> bool:
        """True if any target pose differs from the committed one."""
        for f0, f1 in zip(self.faces, self.targets):
            if np.abs(f0.center - f1.center).max() > tol or np.abs(f0.R - f1.R).max() > tol:
                return True
        return False

    # ------------------------------------------------------------ kernel
    def _rows(self, xq: np.ndarray, k: int, t: float, margin: float = 0.0) -> np.ndarray:
        """Faces with a quadrature point that can touch face ``k`` (behind it by less than ``depth`` and
        inside its extents, both widened by ``margin``); every other point has zero traction, so only
        these are evaluated."""
        face = self.targets[k]
        c, R = self.pose(k, t)
        xi = (xq - c) @ R
        g = xi[..., 2]
        near = (g < margin) & (g > -face.depth - margin)
        if face.finite:
            near &= (np.abs(xi[..., 0]) <= face.half[0] + margin) & (np.abs(xi[..., 1]) <= face.half[1] + margin)
        return np.flatnonzero(near.any(axis=1))

    def _xq(self, u: np.ndarray, faces: np.ndarray | None = None) -> np.ndarray:
        tl = self.tris_local if faces is None else self.tris_local[faces]
        if HAVE_NUMBA:
            return quadrature_points(self.N, self.X, np.ascontiguousarray(u, float), tl)
        return np.einsum("qa,fai->fqi", self.N, self.X[tl] + u[tl])

    def prepare(self, u_local_or_global: np.ndarray, margin: float) -> None:
        """Select the faces evaluated during the next step: those within ``margin`` of a rigid face at
        its committed or its target pose (``margin`` must cover the motion of the object in the step).
        :meth:`commit` still updates every point (anchors of the points off contact follow them), checks
        the whole surface and adds any face it finds in contact outside the selection (counted in
        ``missed``)."""
        xq = self._xq(self._as_local(u_local_or_global))
        sel = np.unique(np.concatenate([self._rows(xq, k, t, margin) for k in range(len(self.faces)) for t in (0.0, 1.0)]))
        self.sel = sel

    def _hist(self, k: int, rows):
        gap, spring = self.gap0[k], self.sprev[k]
        if rows is None:
            return gap, spring
        return gap[rows], spring[rows]

    def _damping(self, h):
        return max(float(h or 0.), 0.), self.tangential_damping_time

    def _traction(self, xq: np.ndarray, k: int, t: float, tangent: bool, rows: np.ndarray | None = None, h=None):
        """Traction on the object (F,Q,3), its x-derivative (F,Q,3,3) or None, gap (F,Q), state
        (F,Q), friction part (F,Q,3), window (F,Q), info (normal stiffness, impact points). With ``rows``,
        ``xq`` holds those faces only. ``h``: the substep (damping, see the module docstring)."""
        face = self.targets[k]
        c, R = self.pose(k, t)
        anchor = self.anchor[k] if rows is None else self.anchor[k][rows]
        gap0, sprev = self._hist(k, rows)
        hh, tau_t = self._damping(h)
        e1, e2, n = R[:, 0], R[:, 1], R[:, 2]
        eps, epst, mu = self.eps_n[k], self.eps_t[k], float(face.mu)
        d = xq - c
        g = d @ n
        finite = face.finite and face.band >= 0.0
        if finite:
            w1, dw1, d2w1 = edge_window(d @ e1, face.half[0], face.band)
            w2, dw2, d2w2 = edge_window(d @ e2, face.half[1], face.band)
            w = w1 * w2
        else:
            w = np.ones_like(g)
        act = (g < 0.0) & (g > -face.depth) & (w > 0.0)
        p = np.where(act, -eps * g, 0.0)
        tau = (p * w)[..., None] * n
        gradw = None
        if finite and face.band > 0.0:
            gw1, gw2 = dw1 * w2, w1 * dw2
            gradw = gw1[..., None] * e1 + gw2[..., None] * e2
            tau = tau - (p * p / (2.0 * eps))[..., None] * gradw
        gw = np.zeros_like(xq) if gradw is None else gradw
        dpc = -eps * w[..., None] * n + p[..., None] * gw  # ∂(p w)/∂x on active points
        D = None
        if tangent:
            nn = np.outer(n, n)
            D = (-eps * w * act)[..., None, None] * nn
            if gradw is not None:
                ng = np.einsum("i,...j->...ij", n, gradw)
                H = ((d2w1 * w2)[..., None, None] * np.outer(e1, e1) + (w1 * d2w2)[..., None, None] * np.outer(e2, e2)
                     + (dw1 * dw2)[..., None, None] * (np.outer(e1, e2) + np.outer(e2, e1)))
                D = D + p[..., None, None] * (ng + ng.swapaxes(-1, -2)) - (p * p / (2.0 * eps))[..., None, None] * H
        info = {"k_n": 0.0, "n_impact": 0}
        if hh > 0.0:
            gd = (gap0 - g) / hh
            info["k_n"] = float(np.sum(np.where(act, eps * w * self._dA_rows(rows), 0.0)))
            info["n_impact"] = int(np.sum(act & (np.abs(gd) > V_IMPACT)))
        state = act.astype(np.int8)
        tT = np.zeros_like(xq)
        if mu > 0.0:
            PT = np.eye(3) - np.outer(n, n)
            a = c + anchor @ R.T
            s = (xq - a) @ PT
            tfac = 1.0
            if hh > 0.0 and tau_t > 0.0:
                ttr = -epst * (s + tau_t * (s - sprev @ R.T) / hh)
                tfac = 1.0 + tau_t / hh
            else:
                ttr = -epst * s
            nt = np.linalg.norm(ttr, axis=-1)
            pc = p * w
            # A slipping point starts the next step exactly on the cone (the anchor update puts it there;
            # with the dashpot, a point that stops moving starts inside it by the dashpot part),
            # where the branch is a matter of round-off. It counts as sticking: if the motion reverses
            # (unloading) that is right, and if it keeps slipping the stick tangent is too stiff, which
            # Newton corrects in the next iteration; the soft slip tangent on a point that sticks
            # overshoots and stalls the line search.
            slip = act & (nt > mu * pc * (1.0 + SLIP_TOL))
            stick = act & ~slip
            e = np.divide(ttr, nt[..., None], out=np.zeros_like(ttr), where=nt[..., None] > 0)
            tT = np.where(stick[..., None], ttr, 0.0) + np.where(slip[..., None], (mu * pc)[..., None] * e, 0.0)
            tau = tau + tT
            state = np.where(slip, 2, state).astype(np.int8)
            if tangent:
                ee = np.einsum("...i,...j->...ij", e, e)
                fac = np.divide(mu * pc * epst * tfac, nt, out=np.zeros_like(nt), where=nt > 0)
                Dsl = -fac[..., None, None] * (PT - ee) + mu * np.einsum("...i,...j->...ij", e, dpc)
                D = D + np.where(stick[..., None, None], -epst * tfac * PT, 0.0) + np.where(slip[..., None, None], Dsl, 0.0)
        return tau, D, g, state, tT, w, info

    def _dA_rows(self, rows):
        return self.dA if rows is None else self.dA[rows]

    def _t_hit(self, xq: np.ndarray, k: int, t: float, rows, h) -> float:
        """Smallest predicted time to contact ``g / δ̇`` of the points in front of face ``k`` (inside its
        extents) approaching faster than :data:`V_IMPACT` (``δ̇ = (gap0 - g) / h``); inf if none or h unset."""
        if h is None or h <= 0.0:
            return np.inf
        face = self.targets[k]
        c, R = self.pose(k, t)
        gap0 = self.gap0[k] if rows is None else self.gap0[k][rows]
        d = xq - c
        g = d @ R[:, 2]
        gd = (gap0 - g) / h
        ok = (g >= 0.0) & (gd > V_IMPACT)
        if face.finite and face.band >= 0.0:
            ok &= (edge_window(d @ R[:, 0], face.half[0], face.band)[0]
                   * edge_window(d @ R[:, 1], face.half[1], face.band)[0]) > 0.0
        if not ok.any():
            return np.inf
        return float(np.min(g[ok] / gd[ok]))

    def _kernel(self, xq, k: int, t: float, tangent: bool, faces, dA, f, Kf, active, state, tT, h=None):
        """:func:`~src.nonlinear.contact_kernels.face_points` for rigid face ``k`` on the faces ``faces``
        (None: all) whose quadrature points are ``xq``; accumulates into ``f``, ``Kf``, ``active``."""
        face = self.targets[k]
        c, R = self.pose(k, t)
        anchor = self.anchor[k] if faces is None else self.anchor[k][faces]
        gap0, sprev = self._hist(k, faces)
        hh, tau_t = self._damping(h)
        e, ft, na, ns, mp, kn, ni, th = face_points(
            xq, dA, self.N, np.ascontiguousarray(c, float), np.ascontiguousarray(R, float), float(face.half[0]),
            float(face.half[1]), float(face.band), bool(face.finite and face.band >= 0.0), float(face.depth),
            float(self.eps_n[k]), float(self.eps_t[k]), float(face.mu), SLIP_TOL, np.ascontiguousarray(anchor),
            bool(tangent), f, Kf if tangent else _NO_KF, active, state, tT, hh, tau_t,
            np.ascontiguousarray(gap0, float), np.ascontiguousarray(sprev, float),
            V_IMPACT)
        return float(e), np.asarray(ft), int(na), int(ns), float(mp), R[:, 2], float(kn), int(ni), float(th)

    def _accumulate_numpy(self, xq, t: float, tangent: bool, faces, dA_all, f, Kf, any_active, info, h=None) -> float:
        """NumPy version of the per-face accumulation of :meth:`evaluate_local` (reference, and the path
        without Numba); returns the energy."""
        energy = 0.0
        for k in range(len(self.faces)):
            sel = self._rows(xq, k, t)
            n = self.pose(k, t)[1][:, 2]
            info["t_hit"].append(self._t_hit(xq, k, t, faces, h))
            if sel.size:
                tau, D, g, state, _, w, pinfo = self._traction(xq[sel], k, t, tangent, sel if faces is None else faces[sel], h)
                act = state > 0
            if sel.size == 0 or not act.any():
                info["force"].append(np.zeros(3))
                info["normal"].append(n)
                info["max_penetration"].append(0.0)
                info["n_active"].append(0)
                info["n_slip"].append(0)
                info["k_n"].append(0.0)
                info["n_impact"].append(0)
                continue
            info["k_n"].append(pinfo["k_n"])
            info["n_impact"].append(pinfo["n_impact"])
            dA = dA_all[sel]
            f[sel] += np.einsum("qa,fq,fqi->fai", self.N, dA, tau)
            energy += 0.5 * self.eps_n[k] * float(np.sum(dA * w * np.where(act, g, 0.0) ** 2))
            rows = act.any(axis=1)
            any_active[sel[rows]] = True
            if tangent:
                Kf[sel[rows]] += np.einsum("qa,qb,fq,fqik->faibk", self.N, self.N, dA[rows], D[rows])
            info["force"].append(np.einsum("fq,fqi->i", dA, tau))
            info["normal"].append(n)
            info["max_penetration"].append(float(max(0.0, -g[act].min())))
            info["n_active"].append(int(act.sum()))
            info["n_slip"].append(int((state == 2).sum()))
        return energy

    def evaluate_local(self, u_local: np.ndarray, t: float, tangent: bool = True, blocks: bool = False, h=None):
        """Contact force on the local nodes (3 n_loc,), sparse tangent ∂f/∂u (local) or None, and the
        frictionless penalty energy. ``u_local`` is (n_loc, 3) or flat. ``blocks``: the tangent as the
        element blocks of the active faces instead, ``(dofs (n_f, 18) local, K_e (n_f, 18, 18))``, for a
        reduced model that projects them directly (no sparse assembly). ``h``: the substep of a dynamic
        model (damping from the committed history, see the module docstring); None: no damping.
        ``last_info`` gets per face the force, normal, largest penetration, active and slipping points,
        and (``h`` given) ``k_n`` (Σ ε_N w dA of the active points), ``n_impact`` (active points with
        ``|δ̇| > V_IMPACT``) and ``t_hit`` (smallest predicted time to contact, inf if none)."""
        u_local = np.asarray(u_local, float).reshape(-1, 3)
        faces = self.sel  # None: all faces
        xq = self._xq(u_local, faces)
        tris = self.tris_local if faces is None else self.tris_local[faces]
        dA_all = self.dA if faces is None else self.dA[faces]
        F, Q = dA_all.shape
        f = np.zeros((F, 6, 3))
        Kf = np.zeros((F, 6, 3, 6, 3)) if tangent else None
        any_active = np.zeros(F, dtype=bool)
        energy = 0.0
        info = {"force": [], "normal": [], "max_penetration": [], "n_active": [], "n_slip": [], "names": self.names,
                "k_n": [], "n_impact": [], "t_hit": []}
        if HAVE_NUMBA:  # compiled point kernel (same formulas as _traction)
            state, tT = np.empty((F, Q), np.int8), np.empty((F, Q, 3))
            for k in range(len(self.faces)):
                e, ft, na, ns, mp, n, kn, ni, th = self._kernel(xq, k, t, tangent, faces, dA_all, f, Kf, any_active,
                                                                state, tT, h)
                energy += e
                info["force"].append(ft)
                info["normal"].append(n)
                info["max_penetration"].append(mp)
                info["n_active"].append(na)
                info["n_slip"].append(ns)
                info["k_n"].append(kn)
                info["n_impact"].append(ni)
                info["t_hit"].append(th)
        else:
            energy = self._accumulate_numpy(xq, t, tangent, faces, dA_all, f, Kf, any_active, info, h)
        fl = np.bincount(tris.reshape(-1).repeat(3) * 3 + np.tile(np.arange(3), 6 * F),
                         weights=f.reshape(-1), minlength=3 * self.n_local)
        self.last_info = info
        if not tangent:
            return fl, None, energy
        fa = np.flatnonzero(any_active)
        d = (3 * tris[fa][:, :, None] + np.arange(3)[None, None, :]).reshape(len(fa), 18)
        if blocks:
            return fl, (d, Kf[fa].reshape(len(fa), 18, 18)), energy
        if fa.size == 0:
            return fl, sp.csr_matrix((3 * self.n_local, 3 * self.n_local)), energy
        rows = np.repeat(d[:, :, None], 18, axis=2).reshape(-1)
        cols = np.repeat(d[:, None, :], 18, axis=1).reshape(-1)
        K = sp.coo_matrix((Kf[fa].reshape(-1), (rows, cols)), shape=(3 * self.n_local, 3 * self.n_local)).tocsr()
        return fl, K, energy

    def evaluate(self, u: np.ndarray, t: float, tangent: bool = True, h=None):
        """Global version: ``u`` (3N,) -> force (3N,), sparse tangent (3N × 3N) or None, energy."""
        u = np.asarray(u, float).reshape(-1, 3)
        fl, Kl, e = self.evaluate_local(u[self.node_ids], t, tangent, h=h)
        ld = self.local_dofs
        n = 3 * self.n_global_nodes
        f = np.zeros(n)
        f[ld] = fl
        if not tangent:
            return f, None, e
        P = sp.csr_matrix((np.ones(len(ld)), (ld, np.arange(len(ld)))), shape=(n, len(ld)))
        return f, (P @ Kl @ P.T).tocsr(), e

    def _as_local(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, float).reshape(-1, 3)
        if u.shape[0] == self.n_global_nodes and self.n_global_nodes != self.n_local:
            u = u[self.node_ids]
        return u

    def commit(self, u_local_or_global: np.ndarray, t: float, h=None) -> None:
        """Accept the state at load factor ``t``: update the friction anchors and the damping history
        (``gap0``, ``vimp``, ``sprev``) and make the reached poses the committed ones (the rest of the
        motion to the targets continues from there). ``h``: the substep that led here (dynamic models;
        None: quasi-static, no damping and a newly active point gets ``vimp = V_FLOOR``)."""
        u = self._as_local(u_local_or_global)
        xq = self._xq(u)
        F, Q = self.dA.shape
        hit_faces = np.zeros(F, bool)
        new_faces = []
        for k, face in enumerate(self.targets):
            c, R = self.pose(k, t)
            if HAVE_NUMBA:
                f, active = np.zeros((F, 6, 3)), np.zeros(F, bool)
                state, tT = np.empty((F, Q), np.int8), np.empty((F, Q, 3))
                self._kernel(xq, k, t, False, None, self.dA, f, None, active, state, tT, h)
                hit_faces |= active
            else:
                state, tT = np.zeros((F, Q), np.int8), np.zeros((F, Q, 3))
                sel = self._rows(xq, k, t)
                if sel.size:
                    _, _, _, st, tt, _, _ = self._traction(xq[sel], k, t, False, sel, h)
                    state[sel], tT[sel] = st, tt
                    hit_faces[sel[(st > 0).any(axis=1)]] = True
            act = state > 0
            anchor = self._local(xq, c, R)  # points off contact: anchor where they are
            if face.mu > 0.0:
                stick, slip = (state == 1)[..., None], (state == 2)[..., None]
                # slip: backward-Euler return of the element spring eps_T || dashpot eps_T tau_T in series with the
                # Coulomb slider: the element force at the commit is the cone traction,
                # -t_T = eps_T ((1 + b) s' - b R sprev), b = tau_T / h, so s' = (-t_T / eps_T + b R sprev) / (1 + b)
                # and the anchor is x - s' (the slider moves along the element force: dissipation >= 0;
                # b = 0, no damping: s' = -t_T / eps_T). docs/DETAILS.md, "Backward-Euler slip update".
                hh, tau_t = self._damping(h)
                b = tau_t / hh if (hh > 0.0 and tau_t > 0.0) else 0.0
                if b > 0.0:
                    a_slip = self._local(xq + (tT / self.eps_t[k] - b * (self.sprev[k] @ R.T)) / (1.0 + b), c, R)
                else:
                    a_slip = self._local(xq + tT / self.eps_t[k], c, R)
                anchor = np.where(stick, self.anchor[k], np.where(slip, a_slip, anchor))
                self.state[k] = state.copy()
            self.anchor[k] = anchor
            # damping history: approach speed at onset, gap and spring vector at this commit
            g = (xq - c) @ R[:, 2]
            gdot = (self.gap0[k] - g) / h if h is not None and h > 0.0 else np.zeros_like(g)
            vi = self.vimp[k]
            self.vimp[k] = np.where(act, np.where(vi > 0.0, vi, np.maximum(gdot, V_FLOOR)), 0.0)
            self.gap0[k] = g
            r_loc = self._local(xq, c, R) - anchor  # x - a in face coordinates
            r_loc[..., 2] = 0.0                     # tangential part: s_loc = Rᵀ P_T (x - a)
            self.sprev[k] = np.where(act[..., None], r_loc, 0.0)
            new_faces.append(face.moved(c, R))
        self.faces = new_faces
        if self.sel is not None:  # safety: contact outside the selection joins it (and is counted)
            out = np.setdiff1d(np.flatnonzero(hit_faces), self.sel)
            if out.size:
                self.missed += int(out.size)
                self.sel = np.union1d(self.sel, out)

    def face_forces(self) -> list[dict]:
        """Per face, from the last evaluation: total force on the object (3,), its normal component
        (compressive positive) and tangential part, active / slipping quadrature points."""
        info = self.last_info
        out = []
        for k, name in enumerate(info.get("names", [])):
            fvec = np.asarray(info["force"][k])
            n = np.asarray(info["normal"][k])
            fn = float(fvec @ n)
            out.append({"name": name, "force": fvec, "normal": fn, "tangential": fvec - fn * n,
                        "n_active": info["n_active"][k], "n_slip": info["n_slip"][k],
                        "max_penetration": info["max_penetration"][k]})
        return out

    def snapshot(self) -> dict:
        """Copy of the history state (anchors, damping history, committed poses) for rollback."""
        return {"anchor": [a.copy() for a in self.anchor], "state": [s.copy() for s in self.state],
                "gap0": [a.copy() for a in self.gap0], "vimp": [a.copy() for a in self.vimp],
                "sprev": [a.copy() for a in self.sprev], "faces": list(self.faces), "targets": list(self.targets)}

    def restore(self, snap: dict) -> None:
        self.anchor = [a.copy() for a in snap["anchor"]]
        self.state = [s.copy() for s in snap["state"]]
        for key in ("gap0", "vimp", "sprev"):
            if key in snap:
                setattr(self, key, [a.copy() for a in snap[key]])
        self.faces = list(snap["faces"])
        self.targets = list(snap["targets"])
