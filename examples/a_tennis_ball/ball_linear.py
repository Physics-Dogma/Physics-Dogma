"""Linear small-strain tennis ball on the package's floating-frame dynamic FEM (``src/grasp/fem_dynamic.py``).

Hollow sphere (outer diameter 6.7 cm, wall 3.3 mm, total mass 57.7 g) as a full T10 mesh: the rubber shell (``n_layers`` cell
layers) and a core filled with a fictitious soft solid that stands for the gas. The gas is linearised: a solid with bulk modulus
kappa = gamma p_abs0 and a tiny shear modulus has the uniform pressure change dp = -kappa dV / V of an ideal gas (gamma 1.4
adiabatic in the impact, 1 isothermal in the slow plate test). Rubber: linear elastic, nu 0.49, E calibrated. The felt is folded into
the rubber density. No prestress or geometric stiffness (linear model: a limitation, see README).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

import numpy as np

_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

from src.fem.linear_solid import LinearElasticSolid  # noqa: E402
from src.fem.material import LinearElasticMaterial  # noqa: E402
from src.geometry.finger import build_quadratic_mesh  # noqa: E402
from src.grasp.fem_dynamic import DynamicFEMObject, lumped_mass_t10  # noqa: E402
from src.grasp.fem_object import MESH_TO_GRASP, FEMObject  # noqa: E402
from src.grasp.panda_pads import plane_face  # noqa: E402
from src.nonlinear.face_contact import FaceContact  # noqa: E402
from src.nonlinear.mesher import ObjectMesh, _finish, blended_round_map, structured_tet4  # noqa: E402

G = 9.81
P_ATM = 101325.0
PSI = 6894.757
R_OUT, WALL, MASS = 0.0335, 0.0033, 0.0577
P0_GAUGE = 12.0 * PSI
NU = 0.49
RHO_GAS = 2.2          # kg/m3, air at 1.8 bar absolute and 20 C
GAMMA_AD = 1.4
# self-verifying ROM (src/grasp/adaptive_dynamic.py, README "Self-verifying reduced model"): accepted error of the restitution
# coefficient caused by the reduced model, and the contact time that turns it into a floor-force tolerance
E_TOL_ROM = 0.01       # smaller than the spread of e_1 over the three measured balls (0.69 to 0.72) and than the half width of
                       # the ITF rebound band (135 to 147 cm from 254 cm: e 0.729 to 0.761, +-0.016)
T_CONTACT_REF = 4.5e-3  # [s] mean contact time of a tennis ball on a rigid surface (Tadrist and Darbois Texier 2017, Table 2)


def ball_mesh(n: int = 10, n_layers: int = 2, r_out: float = R_OUT, wall: float = WALL):
    """Full ball mesh: returns (ObjectMesh, shell_mask (M,) bool). ``n`` cells across the diameter (even)."""
    h = 2.0 / n
    s_in = 1.0 - n_layers * h
    g = np.linspace(-1.0, 1.0, n + 1)
    nodes4, tet4 = structured_tet4(g, g, g)
    r_in = r_out - wall

    def mapping(p):
        s = np.abs(p).max(axis=1)
        rho = np.linalg.norm(p, axis=1)
        out = np.empty_like(p)
        sh = s >= s_in - 1e-12
        r = r_in + (r_out - r_in) * (s[sh] - s_in) / (1.0 - s_in)
        out[sh] = p[sh] * (r / rho[sh])[:, None]
        out[~sh] = blended_round_map(p[~sh] / s_in, r_in, 1.0)
        return out

    om = _finish(nodes4, tet4, mapping, "ball", {"n": n, "layers": n_layers}, ())
    cen = np.abs(om.grid[om.tets[:, :4]].mean(axis=1)).max(axis=1)
    shell = cen > s_in + 1e-9
    return om, shell


def t10_volumes(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Volumes of the curved T10 elements (4-point rule, as the stiffness): the shell is thin and curved, corner tets would be wrong."""
    from src.fem.elements import TET10

    _, dN = TET10.evaluate()
    x = nodes[tets]
    dets = np.stack([np.linalg.det(np.einsum("mni,nj->mij", x, dN[g])) for g in range(dN.shape[0])], axis=1)
    return (dets * TET10.quad_weights[None, :]).sum(axis=1)


def outer_tris(om: ObjectMesh, r_out: float = R_OUT) -> np.ndarray:
    t = om.mesh.surface_tris
    r = np.linalg.norm(om.nodes[t], axis=2)
    return t[np.all(r > r_out - 1e-6, axis=1)]


class _BallMixin:
    """Hooks of the package's FEM objects for the shell + gas core ball."""

    def _init_ball(self, E: float, n: int, n_layers: int, gamma_gas: float, p0_gauge: float, rho_shell: float | None = None) -> None:
        self.om, self.shell = ball_mesh(n, n_layers)
        self.gamma_gas = gamma_gas
        self.p_abs0 = P_ATM + p0_gauge
        kappa = gamma_gas * self.p_abs0
        mu_g = 2e-3 * kappa
        E_g = 9 * kappa * mu_g / (3 * kappa + mu_g)
        nu_g = (3 * kappa - 2 * mu_g) / (2 * (3 * kappa + mu_g))
        self.mat_gas = LinearElasticMaterial(E_g, nu_g, RHO_GAS, "gas")
        vol = self._volumes()
        shell_volume = vol[self.shell].sum()
        gas_mass = RHO_GAS * vol[~self.shell].sum()
        self.rho_shell = (MASS - gas_mass) / shell_volume if rho_shell is None else float(rho_shell)
        if not np.isfinite(self.rho_shell) or self.rho_shell <= 0:
            raise ValueError("Shell density must be positive and finite")
        self._ball_mass = MASS if rho_shell is None else self.rho_shell * shell_volume + gas_mass
        self.material = LinearElasticMaterial(float(E), NU, self.rho_shell, "rubber + felt")
        from src.nonlinear.scenarios import mesh_size

        self.h = mesh_size(self.om)

    def _volumes(self) -> np.ndarray:
        return t10_volumes(self.om.nodes, self.om.tets)

    def _build_solid(self, X):
        sol = LinearElasticSolid(X, self.om.tets[self.shell], self.material)
        gas = LinearElasticSolid(X, self.om.tets[~self.shell], self.mat_gas)
        sol.K = (sol.K + gas.K).tocsr()
        sol._m = sol._m + gas._m
        sol.tets = self.om.tets
        sol.material = self.material
        self._gas_solid = gas
        return sol

    def _nodal_masses(self):
        ms = lumped_mass_t10(self.X, self.om.tets[self.shell], self.rho_shell, self._elem_vol()[self.shell])
        mg = lumped_mass_t10(self.X, self.om.tets[~self.shell], RHO_GAS, self._elem_vol()[~self.shell])
        return ms + mg

    def _elem_vol(self):
        return t10_volumes(self.X, self.om.tets)

    @property
    def mass(self) -> float:
        return self._ball_mass

    def _candidate_nodes(self):
        return np.unique(self.om.contact_tris)   # the boundary of the full ball mesh is the outer sphere

    def ball_to_mesh_axes(self) -> np.ndarray:
        """R_grasp that makes the mesh frame equal the world frame (so the mesh z axis points up)."""
        return MESH_TO_GRASP["sphere"].T


class BallStatic(_BallMixin, FEMObject):
    """Quasi-static linear ball (plate test)."""

    def __init__(self, E: float, n: int = 10, n_layers: int = 2, gamma_gas: float = 1.0, p0_gauge: float = P0_GAUGE, rho_shell: float | None = None, **kw):
        super().__init__("linear", "sphere", LinearElasticMaterial(float(E), NU, 1000.0), **kw)
        self._init_ball(E, n, n_layers, gamma_gas, p0_gauge, rho_shell)


class BallDynamic(_BallMixin, DynamicFEMObject):
    """Linear floating-frame dynamic ball, full or reduced (``rom`` = number of POD modes via the subclass basis).

    ``adaptive=`` (:func:`adaptive_settings`): self-verifying ROM, every control step checked against the full model, a failed
    step solved again by the full model (src/grasp/adaptive_dynamic.py); the force tolerance follows each impact
    (:meth:`impact_force_scale`)."""

    def __init__(self, E: float, beta: float, n: int = 10, n_layers: int = 2, gamma_gas: float = GAMMA_AD,
                 p0_gauge: float = P0_GAUGE, dt: float = 5e-4, e_floor: float | None = None, rho_shell: float | None = None, **kw):
        super().__init__("sphere", LinearElasticMaterial(float(E), NU, 1000.0), model="linear", dt=dt, alpha=0.0, beta=beta, **kw)
        # Older calibration files can contain e_floor. FEM separation always uses the solved velocity.
        self.e_floor, self.restitution_log = None, []
        self._init_ball(E, n, n_layers, gamma_gas, p0_gauge, rho_shell)
        self._E, self._beta_fixed, self._n, self._layers = float(E), float(beta), n, n_layers
        self._pen, self._subs = self.penalty_alpha, self.impact_substeps
        self._F_floor_last = 0.0

    def step(self, pads, support=None):
        """One control step; with the self-verifying ROM (``adaptive=``) the whole verified step (ROM, check, FOM
        fallback) runs inside ``super().step``."""
        ad = getattr(self, "_adaptive", None)
        if ad is not None and self._F_floor_last <= 0.05:  # between floor contacts: the force scale of the coming impact
            ad.s.force_ref = self.impact_force_scale()
        st = super().step(pads, support)
        return self.after_step(st)

    def after_step(self, st):
        """Record the accepted floor force for the following adaptive step.
        The native coupling of the dynamic arm (``DynamicArmGraspSim._try_native``, which steps the object through
        ``ReducedAccelerator.step_pending`` / ``accept``) calls it once on the accepted step."""
        self._F_floor_last = float(st.forces["floor"].normal)
        return st

    def com_velocity_world(self) -> np.ndarray:
        """Mass-weighted mean velocity of the nodes in the world, :func:`com_world_velocity`. Reduced model: the same
        linear map of ``vr`` formed once, ``Q (T vr)`` with ``T = sum_i m_i B_i / sum_i m_i`` (3 x n_z), instead of the
        full-mesh product ``B vr`` and the mass-weighted sum of every step (equal to round-off)."""
        if not self.reduced:
            return com_world_velocity(self)
        B, cache = self.B, self.__dict__.get("_T_com")
        if cache is None or cache[0] is not B:   # (formed again if the basis is replaced, e.g. enriched)
            m = self.m3[::3]
            cache = self._T_com = (B, np.stack([(m[:, None] * B[c::3]).sum(axis=0) for c in range(3)]) / m.sum())
        T = cache[1]
        return self.frame_Q @ (T @ self.vr)

    def impact_force_scale(self) -> float:
        """``m v_imp / T_c`` [N]: a floor-force error ``dF`` held over the contact time ``T_c`` changes the impulse by ``dF T_c``
        and the rebound speed by ``dF T_c / m``, the restitution by ``dF / (m v_imp / T_c)``, so ``force_tol_rel = de`` keeps the restitution error of the
        impact within ``de`` (``tol_F = de m v_imp / T_c``). ``v_imp``: impact speed of the coming impact from the present state
        (ballistic: ``v_z^2 + 2 g h`` with ``h`` the height of the lowest point, centre height minus the outer radius)."""
        vz = float((self.frame_Q @ self.vr[:3])[2]) if self.reduced else float(com_world_velocity(self)[2])
        h = max(float(self.frame_p[2]) - R_OUT - FLOOR["point"][2], 0.0)
        return MASS * float(np.sqrt(vz * vz + 2.0 * G * h)) / T_CONTACT_REF

    def _finish_step(self, info):
        """Light step result: the floor force only (the package's version also forms the deformation of every node, a
        matrix-vector product with the whole basis, which costs more than the reduced step itself)."""
        from src.grasp.object_physics import BodyForce, PhysicsState

        fin = self.native_finish()   # the same evaluation in one native call (FEM_NATIVE_FINISH=0: Python)
        if fin is not None:
            fin(dmax=False)
        else:
            self.contact.evaluate_local(self._local_u(self.z), 0.0, tangent=False)
        forces = {d["name"]: BodyForce(d["name"], d["force"], d["normal"], d["tangential"], d["n_active"], d["n_slip"])
                  for d in self.contact.face_forces()}
        self.state = PhysicsState(forces, np.array(getattr(self, "frame_p", self.Xc)), np.array(getattr(self, "frame_Q", np.eye(3))), 0.0,
                                  {**info, "max_penetration": max(self.contact.last_info["max_penetration"])})
        return self.state

    # --- reduced basis: POD of full-model impact runs (examples/a_tennis_ball/ball_rom.py)
    def _basis_path(self, R_obj=None):
        import hashlib

        from ball_rom import training_path

        t = training_path(self._E, self._beta_fixed, self._n, self._layers, self._pen)
        h = hashlib.sha1(f"{t.name}:{self.rom_modes}".encode()).hexdigest()[:12]
        return t.with_name(f"tennis_ball_basis_r{self.rom_modes}_{h}.npz")

    def _cms_pod_basis(self):
        from ball_rom import load_basis

        return load_basis(self._E, self._beta_fixed, self._n, self._layers, self._pen, self._subs, int(self.rom_modes))


FLOOR = dict(point=[0.0, 0.0, 0.0], normal=[0.0, 0.0, 1.0])


def adaptive_settings(de: float = E_TOL_ROM, **kw):
    """Settings of the self-verifying ROM of the ball: output the floor force, tolerance ``de m v_imp / T_c`` per impact
    (``force_tol_rel = de``, ``force_ref`` set before each impact by :meth:`BallDynamic.impact_force_scale`)."""
    from src.grasp.adaptive_dynamic import AdaptiveSettings

    return AdaptiveSettings(force_tol_rel=float(de), output_faces=("floor",), **kw)


def floor_face(mu: float = 0.5):
    return plane_face(FLOOR["point"], FLOOR["normal"], mu=mu, name="floor", restitution=1.0)


def com_world_velocity(obj) -> np.ndarray:
    v = obj.world_velocity()
    m = obj.m3[::3]
    return (m[:, None] * v).sum(0) / m.sum()


def lowest_world_z(obj) -> float:
    return float(obj.world_positions()[:, 2].min())


def start_drop(obj: BallDynamic, gap: float, v_in: float, floor=None, tilt=None):
    """Place the ball on the floor, then put its lowest point ``gap`` above it, moving down at ``v_in`` (undeformed, no spin).
    ``tilt = (axis 'x' or 'y', degrees)``: the ball is rotated about a horizontal axis first (training cases of the reduced model)."""
    floor = floor_face() if floor is None else floor
    obj.place(floor, [], (0.0, 0.0), obj.ball_to_mesh_axes())
    obj.z = np.zeros_like(obj.z)
    if obj.reduced:
        obj.vr = np.zeros_like(obj.vr)
        obj.ar = np.zeros_like(obj.ar)
    else:
        obj.v = np.zeros_like(obj.v)
        obj.a = np.zeros_like(obj.a)
    obj.frame_Q = np.eye(3)
    if tilt is not None:
        a = np.radians(tilt[1])
        c, sn = np.cos(a), np.sin(a)
        obj.frame_Q = np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]]) if tilt[0] == "x" else np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
    obj.frame_p = obj.Xc.copy()
    dz = gap - lowest_world_z(obj)
    obj.frame_p = obj.frame_p + np.array([0.0, 0.0, dz])
    obj._set_gravity()
    if v_in:
        if obj.reduced:
            obj.vr = obj.vr.copy()
            obj.vr[:3] = obj.frame_Q.T @ np.array([0.0, 0.0, -v_in])   # body-frame translation modes (unit translations)
        else:
            obj.set_world_velocity(np.tile([0.0, 0.0, -v_in], (obj.X.shape[0], 1)))
    reset_contact(obj, floor)


def reset_contact(obj, floor) -> None:
    """Contact history (committed pose, friction anchors, damping history) of a floor at its present relative pose."""
    c = obj.contact
    f = obj._to_body(floor)
    c.faces, c.targets = [f], [f]
    xq = c._xq(c._as_local(obj._local_u(obj.z)))
    c.anchor = [c._local(xq, f.center, f.R)]
    c.gap0 = [(xq - f.center) @ f.R[:, 2]]
    c.vimp = [np.zeros_like(c.gap0[0])]
    c.sprev = [np.zeros(c.gap0[0].shape + (3,))]
    c.state = [np.zeros(c.gap0[0].shape, np.int8)]
    obj._h_cap = obj._h_ref = None
    obj._in_impact = False
