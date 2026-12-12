"""Floating-frame reduced model of the shell ping-pong ball's table bounce (``src/grasp/shell_ball.py``, ``examples/c_beer_pong``).

Full model (reference, unchanged): 600 Belytschko-Lin-Tsay shells, J2 plasticity, kinematic rigid-plane contact with Coulomb friction, explicit
central differences, run in the Galilean frame that moves with the incoming ball (:meth:`ShellBall.bounce`).

Reduced model (this module):

* Kinematics (floating frame of reference, mean axes): node ``i`` at ``x_i = c + R (Xb_i + Pt_i q)``, nodal angular velocity
  ``w_i = R (Om + Pr_i qd)``, with ``c`` the centre of mass, ``R`` a finite rotation, ``Om`` the body angular velocity and ``q`` the
  elastic coordinates of a mass-weighted POD basis ``(Pt, Pr)`` of full-model bounces, made mass orthogonal to the six rigid modes
  (so ``c`` is exactly the centre of mass and the elastic modes carry no linear angular momentum at ``q = 0``).
* Dynamics: Lagrange's equations of these kinematics with the full model's lumped masses and rotary inertias (the virtual power of the
  nodal forces on the kinematics; floating frame of reference formulation of flexible multibody dynamics, inertia shape integrals
  precomputed), explicit central differences on the momenta. The elastic generalised force is the projection of the shell element
  forces (corotational, elastic-plastic, the same element kernel as the full model with its own stress / plastic strain / hourglass
  history at every element it evaluates) on the reconstructed state. Evaluated with the nonlinear kernel: the elements near the contact (every
  element that yields in a training run, plus a ring); the far elements stay elastic with small strains and small rotations relative to the
  floating frame, so their generalised force is the reduced linear stiffness times ``q``. With the mirror symmetry of the impact about the
  plane y = 0 only the near elements with y > 0 are evaluated, at weight 2 (exact for the symmetric basis; no empirical hyper-reduction).
* Contact with the table: the full model's kinematic rule (a node that would end the step behind the plane is put on it, Coulomb friction on
  the impulse) on a candidate set of reconstructed nodes, coupled through the reduced mass (a small frictional contact problem per step,
  projected Gauss-Seidel), regularised by a stiff contact spring integrated implicitly (penetration below 1 micrometre); it adds no stiffness
  to the explicit step, whose length is set by the largest frequency of the reduced linearised system.

``full_history`` runs the full model exactly as :meth:`ShellBall.bounce` does (same chunks and time steps) and records the state of
every step (positions, velocities, angular velocities and the integrated nodal rotation) for training and validation.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------------------------------------------------------- full model
def full_history(ball, v_lab, omega_y: float = 0.0, *, gap: float = 1.0e-4, every: int = 1, max_steps: int = 60000) -> dict:
    """Run the full shell bounce of ``ball`` (:class:`ShellBall`) as :meth:`ShellBall.bounce` does (C++ engine, chunks of 10 steps with the
    time step recomputed per chunk, the same stop rule) and keep every ``every``-th step: ``t``, ``x``, ``v``, ``w`` (half step velocities of
    that step), ``th`` (nodal rotation, the time integral of ``w``), ``fz`` (plane force of the step), ``plane_z``, ``plastic`` (work so far).
    Returns these arrays and the scalar outputs of :meth:`ShellBall.bounce`."""
    from ..rendering.deformation_lines import edge_strain
    from . import Plane, ShellSim

    v = np.asarray(v_lab, float)
    m = ball.model()
    pv = -v.copy()
    pv[0] += omega_y * ball.R
    m.planes = [Plane(np.array([0.0, 0.0, -(ball.R + gap)]), np.array([0.0, 0.0, 1.0]), pv, ball.mu)]
    sim = ShellSim(m, "cpp")
    eng = sim.engine
    mass = m.mass
    N = m.n_nodes
    th = np.zeros((N, 3))
    rec = {k: [] for k in ("t", "x", "v", "w", "th", "fz", "plane_z", "plastic", "dt")}
    state, peak, t_first, t_last, n_zero, n_total, strain_max = "pre", 0.0, None, None, 0, 0, 0.0
    k_all = 0
    while n_total < max_steps:
        dt = min(eng.stable_dt(m.dt_safety), m.dt)
        eng.set_dt(dt)
        eng.reset_plane_impulse()
        fz_chunk = 0.0
        for _ in range(10):
            imp0 = float(eng.plane_impulse_total()[0][2])
            eng.step(1)
            k_all += 1
            w = eng.s.w()
            th += dt * w
            fz = -(float(eng.plane_impulse_total()[0][2]) - imp0) / dt
            if k_all % every == 0:
                rec["t"].append(eng.time)
                rec["x"].append(eng.positions())
                rec["v"].append(eng.velocities())
                rec["w"].append(w.copy())
                rec["th"].append(th.copy())
                rec["fz"].append(fz)
                rec["plane_z"].append(float(eng.plane_positions()[0][2]))
                rec["plastic"].append(eng.energies()["plastic"])
                rec["dt"].append(dt)
        n_total += 10
        f = -eng.plane_impulse_total()[0] / (10 * dt)
        fz = float(f[2])
        peak = max(peak, fz)
        xs = eng.positions()
        strain_max = max(strain_max, float(edge_strain(ball.X0, xs, ball.edges).max()))
        if state == "pre" and fz > 0:
            state, t_first = "in", eng.time
        if state == "in" and fz > 0:
            t_last = eng.time
        if state == "in" and fz <= 1e-9 * max(peak, 1e-9):
            n_zero += 1
            if n_zero >= 6 and (mass[:, None] * eng.velocities()).sum(0)[2] / mass.sum() > 0.0:
                break
        elif state == "in":
            n_zero = 0
    vel = eng.velocities()
    x = eng.positions()
    vcm = (mass[:, None] * vel).sum(0) / mass.sum()
    xcm = (mass[:, None] * x).sum(0) / mass.sum()
    L = (mass[:, None] * np.cross(x - xcm, vel - vcm)).sum(0)
    vout = vcm + v
    out = {k: np.array(a) for k, a in rec.items()}
    out.update(v_out=vout, omega_out=L / ball.inertia, v_in=v, omega_in=float(omega_y), e=float(vout[2] / -v[2]),
               kt=float(vout[0] / v[0]) if abs(v[0]) > 1e-9 else 0.0, t_contact=float((t_last or 0.0) - (t_first or 0.0)), peak_force=peak,
               strain_max=strain_max, steps=int(eng.steps), energies=eng.energies(), t_first_contact=t_first)
    return out


# --------------------------------------------------------------------------------------------------------------------------- floating frame
def skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def rotvec_to_matrix(a):
    """Rodrigues: rotation matrix of the rotation vector ``a``."""
    th = float(np.linalg.norm(a))
    K = skew(a)
    if th < 1e-12:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1.0 - np.cos(th)) / th ** 2 * K @ K


def matrix_to_rotvec(R):
    c = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-8:
        return 0.5 * v
    return th / (2.0 * np.sin(th)) * v


def best_rotation(Xb, y, mass):
    """Mass-weighted best-fit (Kabsch) rotation ``R`` with ``y ~ R Xb`` (both centred)."""
    H = (mass[:, None] * Xb).T @ y
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def rigid_modes(Xb):
    """Six rigid modes of the 6-DOF-per-node field ``[u (N,3), theta (N,3)]`` about the centre (``Xb`` centred): (6N, 6), node-major
    ordering ``[u_x, u_y, u_z, th_x, th_y, th_z]`` per node."""
    N = len(Xb)
    G = np.zeros((N, 6, 6))
    for a in range(3):
        G[:, a, a] = 1.0
        e = np.zeros(3)
        e[a] = 1.0
        G[:, 0:3, 3 + a] = np.cross(e, Xb)
        G[:, 3 + a, 3 + a] = 1.0
    return G.reshape(6 * N, 6)


def decompose(x, th, X0, mass):
    """Floating-frame decomposition of full-model states ``x`` (S, N, 3) and nodal rotations ``th`` (S, N, 3): centre of mass ``c`` (S, 3),
    best-fit rotation ``R`` (S, 3, 3) and the body-frame deformation ``d`` (S, 6N) = ``[R^T (x - c) - Xb, R^T th - theta(R)]`` per node."""
    m = mass / mass.sum()
    Xb = X0 - (m[:, None] * X0).sum(0)
    S, N = x.shape[:2]
    c = np.einsum("n,snk->sk", m, x)
    d = np.zeros((S, N, 6))
    Rs = np.zeros((S, 3, 3))
    for s in range(S):
        y = x[s] - c[s]
        R = best_rotation(Xb, y, mass)
        Rs[s] = R
        d[s, :, 0:3] = y @ R - Xb
        d[s, :, 3:6] = th[s] @ R - matrix_to_rotvec(R)
    return c, Rs, d.reshape(S, 6 * N)


def pod_basis(snapshots, Md, G, r):
    """Mass-weighted POD of body-frame deformation snapshots (S, 6N), first made M-orthogonal to the rigid modes ``G``. Returns the
    M-orthonormal basis (6N, r) and the singular values of the weighted snapshot matrix."""
    A = G.T @ (Md[:, None] * G)
    S = snapshots - (G @ np.linalg.solve(A, G.T @ (Md[None, :] * snapshots).T)).T
    sq = np.sqrt(Md)
    U, s, _ = np.linalg.svd((S * sq[None, :]).T, full_matrices=False)
    P = U[:, :r] / sq[:, None]
    # re-orthogonalise against the rigid modes (round-off) and M-normalise
    P = P - G @ np.linalg.solve(A, G.T @ (Md[:, None] * P))
    L = np.linalg.cholesky(P.T @ (Md[:, None] * P))
    return P @ np.linalg.inv(L).T, s


def mirror_nodes(X):
    """Node map of the mirror y -> -y of the mesh (the cube-sphere is symmetric): exact match of the coordinates rounded to 1e-9 of the size."""
    X = np.asarray(X, float)
    h = 1e-9 * np.abs(X).max()
    key = {tuple(k): i for i, k in enumerate(np.round(X / h).astype(np.int64))}
    Xm = np.round(X * np.array([1.0, -1.0, 1.0]) / h).astype(np.int64)
    mp = np.array([key.get(tuple(k), -1) for k in Xm])
    assert (mp >= 0).all(), "the mesh is not mirror symmetric about y = 0"
    return mp


def symmetrize_basis(P, X, Md):
    """Mirror-symmetric part of the basis (translations ``(u_x, -u_y, u_z)``, rotations as axial vectors ``(-th_x, th_y, -th_z)``), M-orthonormal."""
    N = len(X)
    mp = mirror_nodes(X)
    S = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    P3 = np.asarray(P).reshape(N, 6, -1)
    Ps = (0.5 * (P3 + P3[mp] * S[None, :, None])).reshape(6 * N, -1)
    L = np.linalg.cholesky(Ps.T @ (Md[:, None] * Ps))
    return Ps @ np.linalg.inv(L).T, float(np.abs(P3[mp] * S[None, :, None] - P3).max() / np.abs(P3).max())


def element_geo(model):
    m = model
    return dict(quads=m.quads, thick=m.thick, mat=m.mat, matE=m.matE, matNu=m.matNu, tab=m.tab, dep=m.dep, xi=m.xi, wi=m.wi, nip=m.nip,
                kappa_s=m.kappa_s, eps=(m.eps_t, m.eps_w, m.eps_r))


def reduced_stiffness(model, P, elems=None):
    """Tangent stiffness of the basis at the undeformed state, ``P^T K P``, of the elements ``elems`` (default all): one rate-form element step
    with the velocity ``P_j`` and dt = 1 from the stress-free state (linear in the amplitude)."""
    from .rom import ElementBlock

    N = model.n_nodes
    geo = element_geo(model)
    eps = 1e-9
    r = P.shape[1]
    K = np.zeros((r, r))
    for j in range(r):
        blk = ElementBlock(geo, elems, x0=model.x0)
        v = (eps * P[:, j]).reshape(N, 6)[blk.nodes]
        fe, me = blk.step(model.x0[blk.nodes], v[:, :3], v[:, 3:], 1.0)
        f = np.zeros((N, 6))
        for k in range(4):
            np.add.at(f[:, 0:3], blk.nodes[blk.quads[:, k]], fe[:, k])
            np.add.at(f[:, 3:6], blk.nodes[blk.quads[:, k]], me[:, k])
        K[:, j] = P.T @ f.reshape(-1) / eps
    return 0.5 * (K + K.T)


# --------------------------------------------------------------------------------------------------------------------------- reduced model
class BallROM:
    """Reduced model of the shell ball's table bounce.

    Data (``build`` / ``save`` / ``load``): ``P`` (6N, r) M-orthonormal elastic basis (node-major ``[u, theta]``, M-orthogonal to the rigid
    modes), ``near`` the elements evaluated with the full nonlinear element kernel (each with its own stress, plastic strain and hourglass
    history; all elements that yield in the training runs, with a margin), ``Kfar`` the reduced stiffness of the other elements (they stay
    elastic with small strains and small rotations relative to the floating frame, so their force is linear in ``q``), ``cand`` the contact
    candidate nodes, ``dt`` the time step (``safety * 2 / omega_max`` of the reduced linearised system; the kinematic contact adds no
    stiffness). ``ball`` is the :class:`ShellBall` of the full model (geometry, masses, material, friction)."""

    def __init__(self, ball, P, near, cand, Kfar, dt, info=None):
        self.ball = ball
        m = self.model = ball.model()
        self.N = m.n_nodes
        self.mass, self.inertia_n, self.node_thick = m.mass, m.inertia, m.node_thick
        self.mtot = float(self.mass.sum())
        self.c0 = (self.mass[:, None] * m.x0).sum(0) / self.mtot
        self.Xb = m.x0 - self.c0
        self.P = np.asarray(P, float)
        self.r = r = self.P.shape[1]
        P3 = self.P.reshape(self.N, 6, r)
        self.Pt = np.ascontiguousarray(P3[:, 0:3])
        self.Pr = np.ascontiguousarray(P3[:, 3:6])
        self.near = np.asarray(near, np.int64)
        self.cand = np.asarray(cand, np.int64)
        self.Kfar = np.ascontiguousarray(Kfar, float)
        self.dt = float(dt)
        self.info = dict(info or {})
        self.geo = element_geo(m)
        self.Isum = float(self.inertia_n.sum())
        self.pgs_tol, self.pgs_maxit = 1e-6, 20         # contact residual [m/s] and sweep limit (outputs converged to 0.1 percent, README)
        self.k_contact = 1e8                             # stiffness of the implicit contact springs per node [N/m]
        # the inertia shape integrals of second order in q (C2: the change of the body inertia and of the centrifugal coupling with the
        # deformation squared) change e, kt and the spin by less than 1.2e-5 (relative, throw state and (5.5, 2.0, -40)); off by default
        self.second_order_inertia = False
        self.t_wait = 46e-6                              # run on after the last contact (the full model's six chunks of ten steps)
        # inertia shape integrals of the floating frame (mass m_i, rotary inertia I_i of the nodes)
        mm = self.mass
        self.C0 = np.einsum("n,na,nb->ab", mm, self.Xb, self.Xb)
        self.C1 = np.einsum("n,na,nbj->jab", mm, self.Xb, self.Pt)
        self.C2 = np.einsum("n,naj,nbk->jkab", mm, self.Pt, self.Pt)
        self.D = np.einsum("n,naj,nbk,cab->jkc", mm, self.Pt, self.Pt, _EPS)
        self.A0 = np.einsum("n,cab,na,nbj->cj", mm, _EPS, self.Xb, self.Pt) + np.einsum("n,naj->aj", self.inertia_n, self.Pr)
        self.C0, self.C1, self.C2, self.D, self.A0 = [np.ascontiguousarray(a_) for a_ in (self.C0, self.C1, self.C2, self.D, self.A0)]
        # evaluated elements: the near elements, or with the mirror symmetry about the plane y = 0 (impacts in the x-z plane: the full
        # model's response is symmetric to round-off, and the basis is symmetrised in build) the half with y > 0 at weight 2
        self.symmetric = bool(self.info.get("symmetric", False))
        if self.symmetric:
            yc_ = m.x0[m.quads[self.near]].mean(1)[:, 1]
            assert not np.any(np.abs(yc_) < 1e-12), "an element on the symmetry plane"
            self.ev = self.near[yc_ > 0.0]
            self.ew = np.full(len(self.ev), 2.0)
        else:
            self.ev = self.near
            self.ew = np.ones(len(self.ev))
        # mirror image of every contact candidate (itself without the symmetry)
        if self.symmetric:
            mp = mirror_nodes(m.x0)
            self.cmir = np.searchsorted(self.cand, mp[self.cand])
            assert np.array_equal(self.cand[self.cmir], mp[self.cand]), "the candidate set is not mirror symmetric"
        else:
            self.cmir = np.arange(len(self.cand))
        # rows the reduced model reconstructs: nodes of the evaluated elements and the candidates
        q = m.quads[self.ev]
        self.unodes = np.unique(np.concatenate([q.ravel(), self.cand]))
        self.uquads = np.searchsorted(self.unodes, q)
        self.ucand = np.searchsorted(self.unodes, self.cand)
        Ptc = self.Pt[self.cand]
        self.PtPt = np.ascontiguousarray(np.einsum("iaj,kbj->iakb", Ptc, Ptc))
        # edges for the largest edge strain (within 40 degrees of the contact; the full model's largest strain is at the pole in every
        # training and held-out run, and below 15 percent of it beyond 40 degrees)
        X = ball.X0
        E = ball.edges
        mid = 0.5 * (X[E[:, 0]] + X[E[:, 1]])
        pol = np.degrees(np.arccos(np.clip(-mid[:, 2] / np.linalg.norm(mid, axis=1), -1.0, 1.0)))
        self.sedges = E[pol < 40.0]
        self.snodes = np.unique(self.sedges)
        self.sedges_l = np.searchsorted(self.snodes, self.sedges)
        self.l0 = np.linalg.norm(X[self.sedges[:, 1]] - X[self.sedges[:, 0]], axis=1)
        self._PtE = np.ascontiguousarray((self.Pt[self.sedges[:, 1]] - self.Pt[self.sedges[:, 0]]).reshape(-1, r))   # edge vectors (body frame)
        self._dX0 = (self.Xb[self.sedges[:, 1]] - self.Xb[self.sedges[:, 0]]).reshape(-1)

    # ------------------------------------------------------------------ build / io
    @classmethod
    def build(cls, ball, P, near, cand, safety=0.8, info=None):
        m = ball.model()
        far = np.setdiff1d(np.arange(m.n_elem), near)
        Kfar = reduced_stiffness(m, P, far)
        Kall = reduced_stiffness(m, P)
        w2 = float(np.linalg.eigvalsh(Kall).max())
        dt = safety * 2.0 / np.sqrt(w2)
        info = dict(info or {})
        info.update(f_max_hz=float(np.sqrt(w2) / (2 * np.pi)), dt_safety=safety, n_near=int(len(near)), n_far=int(len(far)), r=int(P.shape[1]))
        return cls(ball, P, near, cand, Kfar, dt, info)

    def save(self, path):
        import json

        np.savez_compressed(path, P=self.P, near=self.near, cand=self.cand, Kfar=self.Kfar, dt=self.dt, x0=self.model.x0, sigma_y=self.ball.sigma_y,
                            info=json.dumps(self.info))

    @classmethod
    def load(cls, ball, path):
        import json

        z = np.load(path)
        if not np.allclose(z["x0"], ball.X0, atol=1e-12) or abs(float(z["sigma_y"]) - ball.sigma_y) > 1e-6 * ball.sigma_y:
            raise ValueError(f"reduced model {path} belongs to another shell ball (mesh or yield stress differ); rebuild it (ball_rom_build.py)")
        return cls(ball, z["P"], z["near"], z["cand"], z["Kfar"], float(z["dt"]), json.loads(str(z["info"])))

    # ------------------------------------------------------------------ helpers
    def inertia_terms(self, q, qd, Om):
        """``J(q)``, ``M_wq(q)`` and the generalised inertia force ``dT/dq`` (centrifugal and Coriolis) from the inertia shape integrals
        (second-order terms in ``q`` only with ``second_order_inertia``); :meth:`mass_blocks` and :meth:`inertia_force_direct` are the
        direct sums over all nodes (equal with ``second_order_inertia``, ``tests/test_ball_rom.py``)."""
        Y = self.C1 + (np.einsum("k,kjab->jab", q, self.C2) if self.second_order_inertia else 0.0)
        yy = self.C0 + np.einsum("j,jba->ab", q, self.C1) + np.einsum("j,jab->ab", q, Y)
        J = np.eye(3) * (np.trace(yy) + self.Isum) - yy
        Mwq = self.A0 + np.einsum("k,kja->aj", q, self.D)
        Qi = (Om @ Om) * np.einsum("jaa->j", Y) - np.einsum("a,jab,b->j", Om, Y, Om) - np.einsum("k,kjc,c->j", qd, self.D, Om)
        return J, Mwq, Qi

    def inertia_force_direct(self, q, qd, Om):
        """``dT/dq = sum_i m_i Pt_i^T (vb_i x Om)``, ``vb_i = Om x y_i + Pt_i qd`` (direct sum over all nodes)."""
        y = self.Xb + self.Pt @ q
        vb = np.cross(Om, y) + self.Pt @ qd
        return np.einsum("n,naj,na->j", self.mass, self.Pt, np.cross(vb, Om))

    def mass_blocks(self, q):
        """``J(q)`` (3, 3) body inertia about the centre of mass (with the nodal rotary inertia) and the coupling ``M_wq`` (3, r), direct
        sums over all nodes."""
        y = self.Xb + self.Pt @ q
        m = self.mass
        J = np.eye(3) * (np.sum(m * np.sum(y * y, 1)) + self.Isum) - (m[:, None] * y).T @ y
        Mwq = np.einsum("n,cab,na,nbj->cj", m, _EPS, y, self.Pt) + np.einsum("n,naj->aj", self.inertia_n, self.Pr)
        return J, Mwq

    def _start(self, v_lab, omega_y, gap):
        b = self.ball
        v = np.asarray(v_lab, float)
        if v[2] >= 0.0:
            raise ValueError("the ball must move towards the table")
        pv = -v.copy()
        pv[0] += omega_y * b.R
        zp0 = -(b.R + gap)
        # the first contact needs the plane to rise by the gap: the steps before are at rest (no force, exactly the undeformed state)
        n_skip = max(0, int(np.floor(gap / (abs(v[2]) * self.dt))) - 2)
        return v, pv, zp0, n_skip

    # ------------------------------------------------------------------ reference (numpy)
    def _contact_reference(self, yc, xc, v, Rm, Si, Mwq, zp1, pv, mu, dt, lam, st):
        """Contact of the candidate nodes with the table plane, numpy reference of :func:`ball_rom_native.kinematic_contact`.

        The full model's rule (a node that would end the step behind the plane, offset by half its thickness, is put on it; Coulomb friction
        on the impulse) with the nodes coupled through the reduced mass, and a stiff contact spring ``k_contact`` integrated implicitly
        (backward Euler: the impulse of the step is ``k dt`` times the penetration at its end), which makes the problem well posed although
        the basis cannot move all patch nodes independently. Per node: ``0 <= lam_n  _|_  g0 / dt + u_n + eps lam_n >= 0`` and Coulomb
        friction ``|lam_t| <= mu lam_n`` with sticking ``slip + st / dt + eps lam_t = 0`` (``st`` the elastic tangential displacement of
        the stick spring), ``eps = 1 / (k dt^2)``, ``u = v + W lam`` with the Delassus operator ``W = 1/m + R B M_r^-1 B^T R^T``,
        ``B_i = [-[y_i]x, Pt_i]``. Projected Gauss-Seidel, warm started with the impulses of the previous step, the tangential update a
        projected step of length ``2 / (W_xx + W_yy)`` onto the Coulomb disk (its fixed point is exact Coulomb friction), at most
        ``pgs_maxit`` sweeps or until the residual is below ``pgs_tol`` [m/s]. ``lam`` (nc, 3) and ``st`` (nc, 2) are updated in place."""
        cand = self.cand
        nc = len(cand)
        Ptc = self.Pt[cand]
        eps = 1.0 / (self.k_contact * dt * dt)
        g0 = xc[:, 2] - zp1 - 0.5 * self.node_thick[cand]
        crit = (g0 + dt * v[:, 2] < 0.0) | (lam[:, 2] > 0.0)
        mir = self.cmir
        inws = crit | crit[mir]
        lam[~inws] = 0.0
        st[~inws] = 0.0
        ws = list(np.flatnonzero(inws))
        if not ws:
            return False
        pvt = pv[None, :2] - st / dt
        cm = np.array([-skew(a) for a in yc]) - np.einsum("iaj,bj->iab", Ptc, Mwq)
        tol, res, sweeps = self.pgs_tol, 0.0, 0
        for outer in range(nc):
            k = len(ws)
            W = np.zeros((3 * k, 3 * k))
            for aa, i in enumerate(ws):
                for bb, j in enumerate(ws):
                    W[3 * aa:3 * aa + 3, 3 * bb:3 * bb + 3] = (Rm @ cm[i] @ Si) @ (Rm @ cm[j]).T + Rm @ self.PtPt[i, :, j, :] @ Rm.T + np.eye(3) / self.mtot
            W += eps * np.eye(3 * k)
            u = v[ws].reshape(-1) + W @ lam[ws].reshape(-1)
            for it in range(self.pgs_maxit):
                sweeps += 1
                for aa, i in enumerate(ws):
                    ia = 3 * aa
                    ln = max(0.0, lam[i, 2] - (g0[i] / dt + u[ia + 2]) / W[ia + 2, ia + 2])
                    u += W[:, ia + 2] * (ln - lam[i, 2])
                    lam[i, 2] = ln
                    rho = 2.0 / (W[ia, ia] + W[ia + 1, ia + 1])
                    lt = lam[i, :2] - rho * (u[ia:ia + 2] - pvt[i])
                    nt = np.linalg.norm(lt)
                    if nt > mu * ln:
                        lt = lt * (mu * ln / max(nt, 1e-300))
                    u += W[:, ia:ia + 2] @ (lt - lam[i, :2])
                    lam[i, :2] = lt
                ls = 0.5 * (lam[ws] + lam[mir[ws]] * np.array([1.0, -1.0, 1.0]))      # mirror symmetric impulses
                u += W @ (ls - lam[ws]).reshape(-1)
                lam[ws] = ls
                res = 0.0
                for aa, i in enumerate(ws):
                    ia = 3 * aa
                    an = g0[i] / dt + u[ia + 2]
                    res = max(res, abs(an) if lam[i, 2] > 0.0 else max(0.0, -an))
                    if lam[i, 2] > 0.0:
                        sl = u[ia:ia + 2] - pvt[i]
                        lt = np.linalg.norm(lam[i, :2])
                        if lt < mu * lam[i, 2] * (1.0 - 1e-9):
                            res = max(res, float(np.linalg.norm(sl)))
                        else:
                            dd = -lam[i, :2] / max(lt, 1e-300)
                            res = max(res, float(np.linalg.norm(sl - max(float(sl @ dd), 0.0) * dd)))
                if res <= tol:
                    break
            lw = lam[ws]
            lb = lw @ Rm
            dvc = lw.sum(0) / self.mtot
            dh = np.cross(yc[ws], lb).sum(0)
            dp = np.einsum("naj,na->j", Ptc[ws], lb)
            dOm = Si @ (dh - Mwq @ dp)
            dqd = dp - Mwq.T @ dOm
            dv = dvc + (np.cross(dOm, yc) + Ptc @ dqd) @ Rm.T
            new = [i for i in range(nc) if not inws[i] and g0[i] + dt * (v[i, 2] + dv[i, 2]) < -tol * dt]
            if not new:
                break
            for i in new:
                for j in (i, mir[i]):
                    if not inws[j]:
                        inws[j] = True
                        ws.append(j)
        self.pgs_res, self.pgs_sweeps = res, sweeps
        act = lam[:, 2] > 0.0
        st[act] = -eps * dt * lam[act, :2]
        st[~act] = 0.0
        return bool(act.any())

    def bounce_reference(self, v_lab, omega_y=0.0, gap=1.0e-4, n_max=4000):
        """Numpy reference of the reduced bounce (direct sums over all nodes, :class:`ElementBlock` for the near elements)."""
        from .model import element_geometry
        from .rom import ElementBlock

        b = self.ball
        mu = b.mu
        v, pv, zp0, n_skip = self._start(v_lab, omega_y, gap)
        dt = self.dt
        blk = ElementBlock(self.geo, self.ev, x0=self.model.x0)
        bn = blk.nodes
        ew = self.ew
        cand = self.cand
        c = self.c0.copy()
        vc, L, Om = np.zeros(3), np.zeros(3), np.zeros(3)
        Rm = np.eye(3)
        q, p, qd = np.zeros(self.r), np.zeros(self.r), np.zeros(self.r)
        lam = np.zeros((len(cand), 3))
        stv = np.zeros((len(cand), 2))
        Wp = 0.0
        hist = dict(t=[], fz=[], approach=[], q=[], c=[], R=[], plastic=[])
        peak, t_first, t_last, n_free = 0.0, None, None, 0
        n_wait = int(np.ceil(self.t_wait / dt))
        for n in range(n_skip, n_max):
            t = n * dt
            y = self.Xb + self.Pt @ q
            x = c + y @ Rm.T
            vb = np.cross(Om, y) + self.Pt @ qd
            vv = vc + vb @ Rm.T
            ww = (Om + self.Pr @ qd) @ Rm.T
            ep0 = blk.ep.copy()
            fe, me = blk.step(x[bn], vv[bn], ww[bn], dt)
            # plastic work of the step: d(ep) times the flow stress after the return (the radial return ends on the yield surface)
            A = element_geometry(x[bn], blk.quads)[-1]
            sy = blk.tab[:, :1] + (blk.tab[:, 1:2] - blk.tab[:, :1]) / blk.dep[:, None] * blk.ep
            Wp += float(np.sum(ew[:, None] * A[:, None] * blk.thick[:, None] * blk.wi[None, :] * (blk.ep - ep0) * sy))
            fe = fe * ew[:, None, None]
            me = me * ew[:, None, None]
            f = np.zeros((self.N, 3))
            mo = np.zeros((self.N, 3))
            for k in range(4):
                np.add.at(f, bn[blk.quads[:, k]], -fe[:, k])
                np.add.at(mo, bn[blk.quads[:, k]], -me[:, k])
            Q = np.einsum("naj,na->j", self.Pt, f @ Rm) + np.einsum("naj,na->j", self.Pr, mo @ Rm) - self.Kfar @ q
            J, Mwq, Qi = self.inertia_terms(q, qd, Om)
            Q += Qi                                                                     # dT/dq (centrifugal and Coriolis)
            p = p + dt * Q
            S = J - Mwq @ Mwq.T
            Si = np.linalg.inv(S)
            Om = Si @ (Rm.T @ L - Mwq @ p)
            qd = p - Mwq.T @ Om
            zp1 = zp0 + pv[2] * (t + dt)
            yc, xc = y[cand], x[cand]
            vcn = vc + (np.cross(Om, yc) + self.Pt[cand] @ qd) @ Rm.T
            fz = 0.0
            if self._contact_reference(yc, xc, vcn, Rm, Si, Mwq, zp1, pv, mu, dt, lam, stv):
                vc = vc + lam.sum(0) / self.mtot
                L = L + np.cross(xc - c, lam).sum(0)
                p = p + np.einsum("naj,na->j", self.Pt[cand], lam @ Rm)
                fz = float(lam[:, 2].sum() / dt)
                Om = Si @ (Rm.T @ L - Mwq @ p)
                qd = p - Mwq.T @ Om
            q = q + dt * qd
            Rm = Rm @ rotvec_to_matrix(dt * Om)
            c = c + dt * vc
            for k_, a in (("t", t), ("fz", fz), ("approach", b.R + zp1 - c[2]), ("q", q.copy()), ("c", c.copy()), ("R", Rm.copy()), ("plastic", Wp)):
                hist[k_].append(a)
            if fz > 0.0:
                t_first = t if t_first is None else t_first
                t_last = t
                peak = max(peak, fz)
                n_free = 0
            elif t_first is not None:
                n_free += 1
                if n_free >= n_wait and vc[2] > 0.0:
                    break
        return self._finish(v, omega_y, {k_: np.array(a) for k_, a in hist.items()}, vc, Om, c, Rm, q, qd, t_first, t_last, peak, Wp, pv, zp0)

    # ------------------------------------------------------------------ native
    def bounce(self, v_lab, omega_y=0.0, gap=1.0e-4, t_max=3.0e-3, record_dt=None, lead=0.0, tail=0.0):
        """Reduced bounce (compiled). Same arguments and outputs as :meth:`ShellBall.bounce` (``snapshots``, ``times``, ``plane_z`` with
        ``record_dt``)."""
        import time

        from . import ball_rom_native as nat

        t_wall = time.perf_counter()
        b = self.ball
        gap0 = gap + (abs(float(v_lab[2])) * lead if record_dt else 0.0)
        v, pv, zp0, n_skip = self._start(v_lab, omega_y, gap0)
        dt = self.dt
        n_wait = int(np.ceil((self.t_wait + (tail if record_dt else 0.0)) / dt))
        a = self._native_arrays()
        H = n_max = int(np.ceil((t_max + (tail if record_dt else 0.0)) / dt))       # shell time after the first possible contact
        r = self.r
        hist = dict(t=np.zeros(H), fz=np.zeros(H), approach=np.zeros(H), q=np.zeros((H, r)), c=np.zeros((H, 3)), R=np.zeros((H, 3, 3)),
                    plastic=np.zeros(H), pgs=np.zeros(H))
        fin = np.zeros(23 + 2 * r)
        nat.run(a["Xb"], a["Pt"], a["Pr"], a["PtT"], a["PrT"], a["quads"], a["wgt"], a["thick"], a["E"], a["nu"], a["tab"], a["dep"], a["xi"], a["wi"],
                a["kappa_s"], a["eps_t"], a["eps_w"], a["eps_r"], a["e1p"], self.Kfar, self.C0, self.C1,
                self.C2 if self.second_order_inertia else self.C2[:0], self.D, self.A0, self.Isum,
                self.mtot, self.c0, self.ucand, self.cmir, self.node_thick[self.cand], self.PtPt, float(b.mu), pv, zp0, dt, n_skip, n_skip + n_max, n_wait,
                1.0 / (self.k_contact * dt * dt), self.pgs_tol, self.pgs_maxit, hist["t"], hist["fz"], hist["approach"], hist["q"], hist["c"], hist["R"], hist["plastic"],
                hist["pgs"], fin)
        ns = int(fin[0])
        if ns >= n_max:
            raise RuntimeError(f"reduced bounce not finished after {t_max * 1e3:.1f} ms of shell time")
        hist = {k: a_[:ns] for k, a_ in hist.items()}
        hist["approach"] = b.R + hist["approach"]
        t1, t2 = fin[1], fin[2]
        out = self._finish(v, omega_y, hist, fin[5:8], fin[8:11], fin[11:14], fin[14:23].reshape(3, 3), fin[23:23 + r], fin[23 + r:23 + 2 * r],
                           None if t1 < 0 else t1, None if t2 < 0 else t2, fin[3], fin[4], pv, zp0, native=True)
        if record_dt is not None:
            out.update(self._snapshots(hist, record_dt, n_skip, pv, zp0))
        out["wall"] = time.perf_counter() - t_wall
        return out

    def _native_arrays(self):
        if getattr(self, "_nat", None) is None:
            m = self.model
            e = self.ev
            self._nat = dict(Xb=np.ascontiguousarray(self.Xb[self.unodes]), Pt=np.ascontiguousarray(self.Pt[self.unodes]),
                             Pr=np.ascontiguousarray(self.Pr[self.unodes]), PtT=np.ascontiguousarray(self.Pt[self.unodes].transpose(2, 0, 1)),
                             PrT=np.ascontiguousarray(self.Pr[self.unodes].transpose(2, 0, 1)), quads=np.ascontiguousarray(self.uquads, np.int64),
                             wgt=np.ascontiguousarray(self.ew), thick=np.ascontiguousarray(m.thick[e]), E=np.ascontiguousarray(m.matE[m.mat[e]]),
                             nu=np.ascontiguousarray(m.matNu[m.mat[e]]), tab=np.ascontiguousarray(m.tab[m.mat[e]]), dep=np.ascontiguousarray(m.dep[m.mat[e]]),
                             xi=np.ascontiguousarray(m.xi), wi=np.ascontiguousarray(m.wi), kappa_s=float(m.kappa_s), eps_t=float(m.eps_t),
                             eps_w=float(m.eps_w), eps_r=float(m.eps_r), e1p=np.ascontiguousarray(element_geometry_e1(m.x0, m.quads[e])))
        return self._nat

    # ------------------------------------------------------------------ outputs
    def _finish(self, v, omega_y, hist, vc, Om, c, Rm, q, qd, t_first, t_last, peak, Wp, pv, zp0, native=False):
        b = self.ball
        if native:
            from . import ball_rom_native as nat

            Lt = nat.final_momentum(self.Xb, self.Pt, self.mass, np.ascontiguousarray(q), np.ascontiguousarray(qd), np.ascontiguousarray(Om),
                                    np.ascontiguousarray(Rm))
            # sampled every second step (9 microseconds; the full model samples every 10 steps, 7.7 microseconds)
            strain_max = nat.edge_strain_max(np.ascontiguousarray(hist["q"]), self._dX0, self._PtE, self.l0, 2) if len(hist["q"]) else 0.0
        else:
            y = self.Xb + self.Pt @ q
            x = c + y @ Rm.T
            vv = vc + (np.cross(Om, y) + self.Pt @ qd) @ Rm.T
            Lt = (self.mass[:, None] * np.cross(x - c, vv - vc)).sum(0)      # as the full model: translational angular momentum about the centre
            ev = (self._dX0[None] + (hist["q"][::2] @ self._PtE.T)).reshape(len(hist["q"][::2]), -1, 3)
            el = np.sqrt(np.einsum("sea,sea->se", ev, ev))
            strain_max = float(np.abs(el / self.l0[None] - 1.0).max()) if len(el) else 0.0
        vout = np.asarray(vc, float) + v
        out = dict(v_out=vout, omega_out=Lt / b.inertia, v_in=v, omega_in=float(omega_y), e=float(vout[2] / -v[2]),
                   kt=float(vout[0] / v[0]) if abs(v[0]) > 1e-9 else 0.0, t_contact=float((t_last or 0.0) - (t_first or 0.0)), peak_force=float(peak),
                   strain_max=strain_max, steps=int(len(hist["t"])), plastic=float(Wp), flattening=float(np.max(hist["approach"])),
                   t_first_contact=t_first, force_t=hist["t"] + self.dt, force=hist["fz"], thickness=b.thickness, backend="rom", hist=hist,
                   energies=dict(plastic=float(Wp)))
        return out

    def _snapshots(self, hist, record_dt, n_skip, pv, zp0):
        """Node positions (ball frame) every ``record_dt`` of shell time from t = 0 (the undeformed ball at rest before the reduced run starts),
        the state at the end of the first step at or after each time, as :meth:`ShellBall.bounce`."""
        dt = self.dt
        t_end = hist["t"] + dt
        times, snaps, plane = [], [], []
        tn = 0.0
        x0 = self.model.x0
        while tn <= t_end[-1] + 1e-15:
            if tn <= n_skip * dt + 1e-15:
                x, tt = x0, tn
            else:
                k = int(np.searchsorted(t_end, tn - 1e-15))
                x = hist["c"][k] + (self.Xb + self.Pt @ hist["q"][k]) @ hist["R"][k].T
                tt = t_end[k]
            snaps.append(x.astype(np.float32))
            times.append(tt)
            plane.append(zp0 + pv[2] * tt)
            tn += record_dt
        return dict(snapshots=np.array(snaps), times=np.array(times), plane_z=np.array(plane))


_EPS = np.zeros((3, 3, 3))
_EPS[0, 1, 2] = _EPS[1, 2, 0] = _EPS[2, 0, 1] = 1.0
_EPS[0, 2, 1] = _EPS[2, 1, 0] = _EPS[1, 0, 2] = -1.0


def element_geometry_e1(x, quads):
    from .model import element_geometry

    return element_geometry(x, quads)[0]
