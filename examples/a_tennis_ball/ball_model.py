"""Pressurised tennis ball: hollow neo-Hookean T10 shell, ideal-gas follower pressure, Newmark impact on a rigid floor.

Everything the example needs apart from the scene and the command line (all lengths in metres, SI units).

Model (details and sources in the example README)
-------------------------------------------------
* Geometry: hollow sphere, outer diameter 6.7 cm, wall 3.3 mm (inflated state), total mass 57.7 g. Built as a
  *quarter* model (symmetry planes x = 0, y = 0; the drop is axisymmetric), a cubed-sphere shell: the structured
  Kuhn tetrahedral grid of ``src/nonlinear/mesher.py`` restricted to the outer ``n_layers`` cell layers of the
  L-infinity ball and mapped radially onto the two spheres, promoted to T10. The reference (stress-free) radii
  are found by a fixed-point iteration so that the *inflated* radii are 33.5 and 30.2 mm.
* Material: compressible neo-Hookean, Total Lagrangian, mean dilatation (``src/nonlinear``), nu = 0.49, E calibrated.
  The density is uniform and includes the felt: rho = 57.7 g / rubber volume.
* Gas: follower pressure on the inner surface, p_abs = p_abs0 (V0 / V)^gamma, V the cavity volume of the deformed
  inner surface (exact surface integral, tangent included: rank one ``p'(V) g g^T`` plus the geometric stiffness of
  the pressure load, ``p dg/du``).
* Floor / plates: rigid planes, Gauss-point penalty with Coulomb friction (``src/nonlinear/face_contact.py``).
* Damping: Rayleigh, ``C = beta K`` with K the tangent of the elastic forces at the inflated state; it does not act
  on rigid translation.
* Time integration: Newmark (average acceleration or slightly dissipative), Newton with line search.
"""

from __future__ import annotations

import sys as _sys
import time
from dataclasses import dataclass, field
from pathlib import Path as _Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

from src.grasp.panda_pads import RigidFace, plane_face  # noqa: E402
from src.grasp.fem_dynamic import lumped_mass_t10  # noqa: E402
from src.nonlinear.contact import TRI7_BARY, TRI7_W, tri6_shape  # noqa: E402
from src.nonlinear.face_contact import FaceContact  # noqa: E402
from src.nonlinear.hyperelastic import NeoHookeanMaterial  # noqa: E402
from src.nonlinear.mesher import _finish, structured_tet4  # noqa: E402
from src.nonlinear.solid import HyperelasticSolid, InvertedElementError  # noqa: E402

G = 9.81
P_ATM = 101325.0
PSI = 6894.757
R_OUT = 0.0335          # outer radius of the inflated ball [m] (ITF 6.54 to 6.86 cm diameter, 6.7 cm chosen)
WALL = 0.0033           # wall thickness of the inflated ball [m] (US 5593157: 3.25 to 3.61 mm)
MASS = 0.0577           # total mass rubber + felt [kg] (ITF 56.0 to 59.4 g)
P0_GAUGE = 12.0 * PSI   # initial gauge pressure [Pa] (10 to 15 psi)
NU = 0.49
GAMMA_ADIABATIC = 1.4
MU_FLOOR = 0.5


# --------------------------------------------------------------------------------------------- mesh
@dataclass
class ShellMesh:
    """Quarter cubed-sphere shell in grid space plus its connectivity (reference radii are set later)."""

    grid: np.ndarray         # (N, 3) cube-space coordinates of every node (mid-edge nodes included)
    tets: np.ndarray         # (M, 10)
    outer: np.ndarray        # (Fo, 6) outer sphere tri6 faces (outward)
    inner: np.ndarray        # (Fi, 6) inner sphere tri6 faces (outward from the solid, i.e. into the cavity)
    s_in: float
    n: int
    n_layers: int
    cut_y: np.ndarray = None  # (F, 6) faces on the symmetry plane y = 0 (the section drawn in the close-up)

    def nodes(self, r_in: float, r_out: float) -> np.ndarray:
        """Radial map of the L-infinity shells onto the spheres: s = s_in -> r_in, s = 1 -> r_out (linear in s)."""
        s = np.abs(self.grid).max(axis=1)
        rho = np.linalg.norm(self.grid, axis=1)
        r = r_in + (r_out - r_in) * (s - self.s_in) / (1.0 - self.s_in)
        return self.grid * (r / rho)[:, None]


def shell_mesh(n: int = 16, n_layers: int = 2) -> ShellMesh:
    """Quarter shell (x, y >= 0), ``n`` cells across the diameter (even), ``n_layers`` cell layers through the wall."""
    if n % 2:
        raise ValueError("n must be even")
    h = 2.0 / n
    s_in = 1.0 - n_layers * h
    g = np.linspace(0.0, 1.0, n // 2 + 1)
    gz = np.linspace(-1.0, 1.0, n + 1)
    nodes4, tet4 = structured_tet4(g, g, gz)
    keep = np.abs(nodes4[tet4].mean(axis=1)).max(axis=1) > s_in + 1e-9
    om = _finish(nodes4, tet4[keep], lambda p: p, "shell", {"n": n, "n_layers": n_layers}, (0, 1))
    tris = om.mesh.surface_tris
    gr = om.grid
    s = np.abs(gr).max(axis=1)
    on_plane = np.all(np.abs(gr[tris, 0]) < 1e-12, axis=1) | np.all(np.abs(gr[tris, 1]) < 1e-12, axis=1)
    outer = tris[~on_plane & np.all(s[tris] > 1.0 - 1e-9, axis=1)]
    inner = tris[~on_plane & np.all(np.abs(s[tris] - s_in) < 1e-9, axis=1)]
    cut_y = tris[np.all(np.abs(gr[tris, 1]) < 1e-12, axis=1)]
    return ShellMesh(gr.copy(), om.mesh.tets.copy(), outer, inner, s_in, n, n_layers, cut_y)


# --------------------------------------------------------------------------------------------- gas
def _skew(a: np.ndarray) -> np.ndarray:
    z = np.zeros(a.shape[:-1])
    return np.stack([np.stack([z, -a[..., 2], a[..., 1]], -1), np.stack([a[..., 2], z, -a[..., 0]], -1),
                     np.stack([-a[..., 1], a[..., 0], z], -1)], -2)


class InnerSurface:
    """Cavity volume and the pressure load on the inner tri6 faces (7-point rule, exact for the integrands).

    ``V = -(1/3) int x . n dA`` with the solid-outward normal (pointing into the cavity), ``g = dV/dx = -int N n dA``
    and the derivative ``dg/dx`` (the geometric stiffness of a follower pressure). For the quarter model the volume is
    one quarter of the cavity (the symmetry planes pass through the origin and contribute nothing)."""

    def __init__(self, tris: np.ndarray, n_nodes: int) -> None:
        self.tris = np.asarray(tris, np.int64)
        self.n_nodes = int(n_nodes)
        self.N, dN = tri6_shape(TRI7_BARY)
        self.dxi, self.deta = dN[:, :, 0], dN[:, :, 1]
        self.w = TRI7_W
        self.dofs = (3 * self.tris[:, :, None] + np.arange(3)[None, None, :]).reshape(len(self.tris), 18)

    def _AB(self, x: np.ndarray):
        xf = x[self.tris]                                   # (F, 6, 3)
        return xf, np.einsum("qa,fai->fqi", self.dxi, xf), np.einsum("qa,fai->fqi", self.deta, xf)

    def volume_and_gradient(self, x: np.ndarray):
        xf, A, B = self._AB(x)
        nA = np.cross(A, B)                                 # (F, Q, 3) = n dA in reference measure
        xq = np.einsum("qa,fai->fqi", self.N, xf)
        V = -np.einsum("q,fqi,fqi->", self.w, xq, nA) / 3.0
        gl = -np.einsum("q,qa,fqi->fai", self.w, self.N, nA)  # (F, 6, 3)
        g = np.bincount(self.dofs.reshape(-1), weights=gl.reshape(-1), minlength=3 * self.n_nodes)
        return float(V), g

    def geometric_stiffness(self, x: np.ndarray) -> sp.csr_matrix:
        """dg/du as a sparse symmetric matrix (the pressure tangent is ``p`` times it)."""
        xf, A, B = self._AB(x)
        SA, SB = _skew(A), _skew(B)                         # (F, Q, 3, 3)
        # block (c, i; d, j) = -sum_q w N_c [ -dxi_d SB + deta_d SA ]_ij
        T = (-np.einsum("qd,fqij->fqdij", self.dxi, SB) + np.einsum("qd,fqij->fqdij", self.deta, SA))
        Ke = -np.einsum("q,qc,fqdij->fcidj", self.w, self.N, T).reshape(len(self.tris), 18, 18)
        rows = np.repeat(self.dofs[:, :, None], 18, axis=2).reshape(-1)
        cols = np.repeat(self.dofs[:, None, :], 18, axis=1).reshape(-1)
        n = 3 * self.n_nodes
        return sp.coo_matrix((Ke.reshape(-1), (rows, cols)), shape=(n, n)).tocsr()


# --------------------------------------------------------------------------------------------- ball
def _newton_status(info: dict) -> str:
    return f"{info['iterations']} it, |R| {info['residual']:.1e}"


class StepError(RuntimeError):
    pass


@dataclass
class Ball:
    """Quarter-model tennis ball. ``E``: Young's modulus of the rubber [Pa]; ``beta``: Rayleigh stiffness factor [s]."""

    E: float
    beta: float = 0.0
    n: int = 16
    n_layers: int = 2
    mu: float = MU_FLOOR
    nu: float = NU
    gamma_gas: float = GAMMA_ADIABATIC
    r_out: float = R_OUT
    wall: float = WALL
    mass: float = MASS
    p0_gauge: float = P0_GAUGE
    mesh: ShellMesh = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.mesh = self.mesh or shell_mesh(self.n, self.n_layers)
        self.r_in_target = self.r_out - self.wall
        self.n_nodes = self.mesh.grid.shape[0]
        self.n_dof = 3 * self.n_nodes
        gr = self.mesh.grid
        self.plane_x = np.abs(gr[:, 0]) < 1e-12
        self.plane_y = np.abs(gr[:, 1]) < 1e-12
        self.equator = np.abs(gr[:, 2]) < 1e-12
        self.inner = InnerSurface(self.mesh.inner, self.n_nodes)
        self.outer_nodes = np.unique(self.mesh.outer)
        self.inner_nodes = np.unique(self.mesh.inner)
        self.state_inflated = None
        self._free_dyn = np.ones(self.n_dof, bool)
        self._free_dyn[0::3] &= ~self.plane_x
        self._free_dyn[1::3] &= ~self.plane_y
        self._free_static = self._free_dyn.copy()
        self._free_static[2::3] &= ~self.equator   # mirror plane z = 0 of the symmetric compression / inflation
        self.inflate()

    # ------------------------------------------------------------------ reference state
    def _build(self, r_in0: float, r_out0: float) -> None:
        nodes = self.mesh.nodes(r_in0, r_out0)
        self.X0 = nodes
        mat = NeoHookeanMaterial(self.E, self.nu, 1000.0, "rubber")
        self.solid = HyperelasticSolid(nodes, self.mesh.tets, mat, "mean_dilatation")
        vol4 = float(self.solid.V.sum())               # quarter rubber volume
        self.rho = self.mass / (4.0 * vol4)
        self.solid.material = NeoHookeanMaterial(self.E, self.nu, self.rho, "rubber")
        self.m_node = lumped_mass_t10(nodes, self.mesh.tets, self.rho, self.solid.V)
        self.M = np.repeat(self.m_node, 3)
        self.volume_quarter = vol4

    def inflate(self, tol: float = 2e-8, max_outer: int = 8) -> None:
        """Find the stress-free radii whose inflated shape (gauge pressure ``p0_gauge``) has the target radii."""
        r_in0, r_out0 = self.r_in_target, self.r_out
        for it in range(max_outer):
            self._build(r_in0, r_out0)
            if it == 0:
                u = np.zeros(self.n_dof)
                fracs = (0.25, 0.5, 0.75, 1.0)
            else:
                fracs = (1.0,)       # warm start from the previous reference radii
            for frac in fracs:
                u = self._static(u, lambda V, f=frac: (f * self.p0_gauge, 0.0), None, free=self._free_static)
            x = self.X0 + u.reshape(-1, 3)
            ro = float(np.linalg.norm(x[self.outer_nodes], axis=1).mean())
            ri = float(np.linalg.norm(x[self.inner_nodes], axis=1).mean())
            e1, e2 = self.r_out - ro, self.r_in_target - ri
            self.inflation_iterations = it + 1
            if abs(e1) < tol and abs(e2) < tol:
                break
            r_out0 *= self.r_out / ro          # inflation is nearly a scaling: multiplicative fixed point
            r_in0 *= self.r_in_target / ri
        self.r_in0, self.r_out0 = r_in0, r_out0
        self.u_inf = u
        x = self.X0 + u.reshape(-1, 3)
        self.V0, _ = self.inner.volume_and_gradient(x)
        self.p_abs0 = P_ATM + self.p0_gauge
        _, self.f_inf, K = self.solid.assemble(u)
        self.K_damp = (self.beta * K).tocsr()           # C = beta K(u_inflated) (rebuilt if beta changes)
        self._K_inf = K.tocsr()
        self.eps_n = 30.0 * self.E / 0.004
        self.inflated_info = {"r_out_ref": r_out0, "r_in_ref": r_in0, "r_out": ro, "r_in": ri, "V_cavity_full": 4 * self.V0,
                              "iterations": self.inflation_iterations}

    def set_beta(self, beta: float) -> None:
        self.beta = float(beta)
        self.K_damp = (self.beta * self._K_inf).tocsr()

    # ------------------------------------------------------------------ gas
    def gas(self, V: float):
        """(gauge pressure, dp/dV) of the gas at quarter-cavity volume ``V`` (adiabatic or isothermal via gamma_gas)."""
        pa = self.p_abs0 * (self.V0 / V) ** self.gamma_gas
        return pa - P_ATM, -self.gamma_gas * pa / V

    # ------------------------------------------------------------------ static solves (inflation, plates)
    def _static(self, u0, pressure, contact, free, rtol=1e-9, max_iter=40, verbose=False):
        """Newton on f_int(u) - p g - f_c = 0. ``pressure(V) -> (p, dp/dV)``."""
        u = u0.copy()
        fi = np.flatnonzero(free)

        def resid(u, tangent=True):
            x = self.X0 + u.reshape(-1, 3)
            _, f, K = self.solid.assemble(u, tangent=tangent)
            V, g = self.inner.volume_and_gradient(x)
            p, dp = pressure(V)
            R = f - p * g
            Kt = None
            if tangent:
                Kt = K - p * self.inner.geometric_stiffness(x)
                rank1 = (-dp, g)
            else:
                rank1 = None
            if contact is not None:
                fc, Kc, _ = contact.evaluate(u, 1.0, tangent=tangent)
                R = R - fc
                if tangent:
                    Kt = Kt - Kc
            return R, Kt, rank1

        R, Kt, r1 = resid(u)
        n0 = max(np.linalg.norm(R[fi]), 1e-12)
        scale = max(np.linalg.norm(self.f_inf[fi]) if hasattr(self, "f_inf") else 1.0, 1.0)
        for it in range(max_iter):
            nr = np.linalg.norm(R[fi])
            if verbose:
                print(f"    static it {it}: |R| {nr:.3e}")
            if nr < rtol * max(scale, 1.0) * 1e-2 + 1e-10:
                return u
            Kff = Kt[fi][:, fi].tocsc()
            lu = spla.splu(Kff, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)) \
                if _is_symmetric(Kff) else spla.splu(Kff)
            du = _solve_rank1(lu, -R[fi], r1[1][fi], r1[0])
            a = 1.0
            ok = False
            for _ in range(10):
                try:
                    un = u.copy()
                    un[fi] += a * du
                    Rn, Ktn, r1n = resid(un)
                except InvertedElementError:
                    a *= 0.5
                    continue
                if np.linalg.norm(Rn[fi]) < (1.0 - 1e-4 * a) * nr or nr < 1e-8:
                    ok = True
                    break
                a *= 0.5
            if not ok:
                raise StepError("static line search failed")
            u, R, Kt, r1 = un, Rn, Ktn, r1n
        raise StepError(f"static Newton did not converge (|R| {np.linalg.norm(R[fi]):.2e})")

    # ------------------------------------------------------------------ slow compression between plates
    def plates(self, closure: float, u0=None, steps: int = 8, eps_n=None, verbose=False):
        """Compress the inflated ball between two rigid flat plates (frictional, mu = ``self.mu``), slowly, i.e. quasi-statically
        and isothermally. Returns lists of plate closure [m] and total reaction force [N] (full ball) at ``steps`` increments up
        to ``closure`` [m]."""
        iso = self.gamma_gas
        self.gamma_gas = 1.0
        try:
            ro = self.r_out
            top = RigidFace(np.array([0.0, 0.0, ro]), np.diag([1.0, -1.0, -1.0]), mu=self.mu, name="top", restitution=1.0)
            bot = plane_face([0.0, 0.0, -ro], [0.0, 0.0, 1.0], mu=self.mu, name="bottom", restitution=1.0)
            eps = self.eps_n if eps_n is None else eps_n
            xs = self.X0 + self.u_inf.reshape(-1, 3)
            contact = FaceContact(xs, self.mesh.outer, [top, bot], eps)
            # contact lives in the inflated configuration: nodes are reference + displacement, so give it the reference
            contact = FaceContact(self.X0, self.mesh.outer, [top, bot], eps)
            u = self.u_inf.copy()
            out_c, out_F = [0.0], [0.0]
            for k in range(1, steps + 1):
                d = closure * k / steps
                contact.set_targets([top.moved([0, 0, ro - 0.5 * d], top.R), bot.moved([0, 0, -ro + 0.5 * d], bot.R)])
                u = self._static(u, lambda V: self.gas(V), contact, self._free_static, verbose=verbose)
                contact.evaluate(u, 1.0, tangent=False)
                F = sum(4.0 * float(np.asarray(f)[2]) for f in contact.last_info["force"][1:2])
                contact.commit(u, 1.0)
                out_c.append(d)
                out_F.append(F)
            self._plate_u = u
            return np.array(out_c), np.array(out_F)
        finally:
            self.gamma_gas = iso

    # ------------------------------------------------------------------ dynamics
    def cavity_volume_full(self, u) -> float:
        return 4.0 * self.inner.volume_and_gradient(self.X0 + u.reshape(-1, 3))[0]

    def com_velocity(self, v: np.ndarray) -> float:
        return float((self.M[2::3] * v[2::3]).sum() / self.M[2::3].sum())

    def com_displacement(self, u: np.ndarray) -> float:
        return float((self.M[2::3] * u[2::3]).sum() / self.M[2::3].sum())

    def lowest_point(self, u: np.ndarray) -> float:
        return float((self.X0[:, 2] + u[2::3]).min())

    def kinetic_relative(self, v) -> float:
        """Kinetic energy of the full ball in the frame of its centre of mass [J]."""
        vc = self.com_velocity(v)
        w = v.copy()
        w[2::3] -= vc
        return 2.0 * float((self.M * w * w).sum())

    def new_contact(self, floor_z: float, eps=None) -> FaceContact:
        floor = plane_face([0.0, 0.0, floor_z], [0.0, 0.0, 1.0], mu=self.mu, name="floor", restitution=1.0)
        return FaceContact(self.X0, self.mesh.outer, [floor], self.eps_n if eps is None else eps)

    def accel(self, u, v, gravity=True) -> np.ndarray:
        """Acceleration of the free ball (no contact) at state (u, v)."""
        x = self.X0 + u.reshape(-1, 3)
        _, f = self.solid.assemble(u, tangent=False)[:2]
        V, g = self.inner.volume_and_gradient(x)
        p, _ = self.gas(V)
        a = (p * g - f - self.K_damp @ v) / self.M
        if gravity:
            a[2::3] -= G
        a[~self._free_dyn] = 0.0
        return a

    def step(self, u, v, a, dt, contact=None, gravity=True, gamma=0.5, tol=1e-4, max_iter=30, cache=None):
        """One Newmark step from (u, v, a); returns (u1, v1, a1, info).

        Chord Newton: the tangent is assembled and factorised at the first iteration (and again whenever an iteration
        does not reduce the residual by half); the other iterations only evaluate the residual and back-substitute.
        ``cache`` (a dict) keeps the factorisation between steps of a free flight (no contact, same dt)."""
        bet = 0.25 * (gamma + 0.5) ** 2
        fi = np.flatnonzero(self._free_dyn)
        up = u + dt * v + dt * dt * (0.5 - bet) * a
        vp = v + dt * (1.0 - gamma) * a
        c_m = 1.0 / (bet * dt * dt)
        c_c = gamma / (bet * dt)
        gvec = np.zeros(self.n_dof)
        if gravity:
            gvec[2::3] = -G
        if contact is not None:
            contact.prepare(u, 3e-3)

        def resid(u1, tangent):
            x = self.X0 + u1.reshape(-1, 3)
            _, f, K = self.solid.assemble(u1, tangent=tangent)
            V, g = self.inner.volume_and_gradient(x)
            p, dp = self.gas(V)
            a1 = (u1 - up) * c_m
            v1 = vp + gamma * dt * a1
            R = self.M * (a1 - gvec) + self.K_damp @ v1 + f - p * g
            Kt = None
            if tangent:
                Kt = K + c_c * self.K_damp - p * self.inner.geometric_stiffness(x) + sp.diags(c_m * self.M)
            if contact is not None:
                fc, Kc, _ = contact.evaluate(u1, 1.0, tangent=tangent)
                R = R - fc
                if tangent:
                    Kt = Kt - Kc
            return R, Kt, (-dp, g)

        def factor(Kt):
            Kff = Kt[fi][:, fi].tocsc()
            return spla.splu(Kff, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=contact is None))

        u1 = up.copy()
        lu = r1 = None
        if cache is not None and cache.get("key") == (dt, gamma) and contact is None:
            lu, r1 = cache["lu"], cache["r1"]
        fact = 0
        try:
            R, Kt, r1new = resid(u1, lu is None)
        except InvertedElementError:     # the free predictor can invert the crushed shell under the contact: start from u
            u1 = u.copy()
            lu = None
            R, Kt, r1new = resid(u1, True)
        if lu is None:
            lu, r1, fact = factor(Kt), r1new, 1
        nr = float(np.linalg.norm(R[fi]))
        it, refreshed = 0, fact > 0
        while nr > tol:
            if it >= max_iter:
                raise StepError(f"Newton did not converge in {max_iter} iterations (|R| {nr:.2e})")
            du = _solve_rank1(lu, -R[fi], r1[1][fi], r1[0])
            al, ok = 1.0, False
            for _ in range(12):
                un = u1.copy()
                un[fi] += al * du
                try:
                    Rn, _, _ = resid(un, False)
                except InvertedElementError:
                    al *= 0.5
                    continue
                nrn = float(np.linalg.norm(Rn[fi]))
                if nrn < (1.0 - 1e-4 * al) * nr or nrn <= tol:
                    ok = True
                    break
                al *= 0.5
            if not ok:
                if refreshed:
                    raise StepError("line search failed")
                R, Kt, r1 = resid(u1, True)
                lu, fact, refreshed = factor(Kt), fact + 1, True
                continue
            slow = nrn > 0.5 * nr
            u1, R, nr, it = un, Rn, nrn, it + 1
            refreshed = False
            if slow and nr > tol:
                R, Kt, r1 = resid(u1, True)
                lu, fact, refreshed = factor(Kt), fact + 1, True
        if cache is not None and contact is None:
            cache.update(key=(dt, gamma), lu=lu, r1=r1)
        a1 = (u1 - up) * c_m
        v1 = vp + gamma * dt * a1
        info = {"iterations": it, "residual": nr, "factorisations": fact}
        if contact is not None:
            contact.commit(u1, 1.0)
            fc = contact.last_info["force"] if contact.last_info else None
            info["force"] = 4.0 * float(np.asarray(fc[0])[2]) if fc else 0.0
            info["max_penetration"] = float(contact.last_info["max_penetration"][0]) if contact.last_info else 0.0
        return u1, v1, a1, info


def _is_symmetric(K: sp.spmatrix) -> bool:
    d = K - K.T
    return d.nnz == 0 or abs(d).max() <= 1e-9 * abs(K).max()


def _solve_rank1(lu, b: np.ndarray, g: np.ndarray, c: float) -> np.ndarray:
    """``(K + c g g^T)^-1 b`` from a factorisation of K (Sherman-Morrison); ``c`` may be 0."""
    x = lu.solve(b)
    if c == 0.0:
        return x
    y = lu.solve(g)
    return x - y * (c * (g @ x)) / (1.0 + c * (g @ y))


# --------------------------------------------------------------------------------------------- impact and flight
@dataclass
class ImpactResult:
    t: np.ndarray                 # time since the start of the run [s]
    force: np.ndarray             # floor reaction on the full ball [N]
    com_z: np.ndarray             # centre-of-mass height change relative to the start [m]
    com_v: np.ndarray             # centre-of-mass velocity [m/s]
    penetration: np.ndarray       # largest node penetration into the floor [m]
    pressure: np.ndarray          # gauge pressure [Pa]
    flat: np.ndarray              # lowest point of the surface above its start position, minus com_z: flattening [m]
    t_touch: float
    t_leave: float
    v_in: float
    v_out: float                  # rebound speed (COM) once contact has ended [m/s]
    e: float
    u: np.ndarray                 # final state (relative to the COM motion removed: see ``u_rel``)
    v: np.ndarray
    a: np.ndarray
    frames: list                  # (t, u) of the recorded steps (``record``)
    wall_s: float
    steps: int
    newton: int
    energy_in: float
    kinetic_rel_out: float

    @property
    def contact_time(self) -> float:
        return self.t_leave - self.t_touch


def relative_state(ball: Ball, u: np.ndarray, v: np.ndarray):
    """State with the rigid vertical translation and velocity of the centre of mass removed."""
    ur, vr = u.copy(), v.copy()
    ur[2::3] -= ball.com_displacement(u)
    vr[2::3] -= ball.com_velocity(v)
    return ur, vr


class ImpactSim:
    """Stepwise impact on the rigid floor: the ball (state ``u_rel``, ``v_rel`` relative to its COM; default the inflated ball at
    rest) falls with COM speed ``v_in`` and its lowest point ``gap0`` above the floor. :meth:`step` advances one Newmark step;
    ``done`` is set when the contact has ended (force back to zero after the peak). The rebound speed ``v_out`` is the COM speed
    at the end of the contact (afterwards the COM moves in free fall, whatever the shell does)."""

    def __init__(self, ball: Ball, v_in: float, dt: float, u_rel=None, v_rel=None, gap0: float = 5e-4, t_max: float = 0.03,
                 gamma: float = 0.5, record: bool = False, record_every: int = 1) -> None:
        self.ball, self.dt, self.gamma, self.t_max, self.gap0 = ball, dt, gamma, t_max, gap0
        self.v_in, self.record, self.record_every = v_in, record, record_every
        self.u = ball.u_inf.copy() if u_rel is None else u_rel.copy()
        self.v = np.zeros(ball.n_dof) if v_rel is None else v_rel.copy()
        self.v[2::3] -= v_in
        self.v[~ball._free_dyn] = 0.0
        self.z0 = ball.lowest_point(self.u)
        self.floor_z = self.z0 - gap0                       # floor height in the frame of the run (reference + u)
        self.contact = ball.new_contact(self.floor_z)
        self.a = ball.accel(self.u, self.v)
        self.com0 = ball.com_displacement(self.u)
        p0 = ball.gas(ball.inner.volume_and_gradient(ball.X0 + self.u.reshape(-1, 3))[0])[0]
        self.t, self.steps, self.newton, self.peak, self.done = 0.0, 0, 0, 0.0, False
        self.t_touch = self.t_leave = None
        self.hist = {k: [v] for k, v in dict(t=0.0, force=0.0, com_z=0.0, com_v=ball.com_velocity(self.v), penetration=0.0,
                                             pressure=p0, flat=0.0).items()}
        self.frames = [(0.0, self.u.copy())] if record else []
        self.energy_in = 0.5 * ball.mass * ball.com_velocity(self.v) ** 2
        self.wall = 0.0

    def step(self) -> None:
        b, t0 = self.ball, time.perf_counter()
        self.u, self.v, self.a, info = b.step(self.u, self.v, self.a, self.dt, contact=self.contact, gamma=self.gamma)
        self.t += self.dt
        self.steps += 1
        self.newton += info["iterations"]
        F = info["force"]
        self.peak = max(self.peak, F)
        h = self.hist
        h["t"].append(self.t); h["force"].append(F)
        h["com_z"].append(b.com_displacement(self.u) - self.com0)
        h["com_v"].append(b.com_velocity(self.v))
        h["penetration"].append(info["max_penetration"])
        h["pressure"].append(b.gas(b.inner.volume_and_gradient(b.X0 + self.u.reshape(-1, 3))[0])[0])
        h["flat"].append(b.lowest_point(self.u) - self.z0 - (b.com_displacement(self.u) - self.com0))
        if self.t_touch is None and F > 0.05:
            self.t_touch = self.t - 0.5 * self.dt
        if self.record and self.steps % self.record_every == 0:
            self.frames.append((self.t, self.u.copy()))
        if self.t_touch is not None and self.peak > 5.0 and F < 0.02:
            self.t_leave = self.t - 0.5 * self.dt
            self.done = True
            if self.record:
                self.frames.append((self.t, self.u.copy()))
        elif self.t >= self.t_max:
            raise StepError("no complete contact within t_max")
        self.wall += time.perf_counter() - t0

    def result(self) -> ImpactResult:
        b = self.ball
        h = {k: np.array(v) for k, v in self.hist.items()}
        vout = b.com_velocity(self.v)
        ur, vr = relative_state(b, self.u, self.v)
        return ImpactResult(h["t"], h["force"], h["com_z"], h["com_v"], h["penetration"], h["pressure"], h["flat"],
                            self.t_touch, self.t_leave, self.v_in, vout, vout / self.v_in, ur, vr, self.a.copy(), self.frames,
                            self.wall, self.steps, self.newton, self.energy_in, b.kinetic_relative(self.v))


def run_impact(ball: Ball, v_in: float, dt: float, progress=None, **kw) -> ImpactResult:
    """Run an :class:`ImpactSim` to the end of the contact."""
    sim = ImpactSim(ball, v_in, dt, **kw)
    while not sim.done:
        sim.step()
        if progress is not None:
            progress(sim.t, sim.hist["force"][-1], sim.steps)
    return sim.result()


def run_flight(ball: Ball, u_rel, v_rel, duration: float, dt: float, gamma: float = 0.5, record_energy: bool = True):
    """Free flight of the shell in its COM frame (uniform gravity does not change the relative motion): the full model
    without floor and without gravity. Returns the final relative state and the relative kinetic energy history."""
    u, v = u_rel.copy(), v_rel.copy()
    a = ball.accel(u, v, gravity=False)
    cache = {}
    t, hist = 0.0, [(0.0, ball.kinetic_relative(v))]
    while t < duration - 1e-12:
        h = min(dt, duration - t)
        u, v, a, _ = ball.step(u, v, a, h, contact=None, gravity=False, gamma=gamma, cache=cache if h == dt else None)
        t += h
        if record_energy:
            hist.append((t, ball.kinetic_relative(v)))
    u, v = relative_state(ball, u, v)
    return u, v, np.array(hist)
