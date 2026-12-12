"""Backend independent description of a shell problem (arrays shared by the Python, C++ and Warp engines).

``ShellModel.build`` computes the lumped translational mass and rotary inertia of every node, applies
mass scaling and picks the stable time step. Everything an engine needs is a plain numpy array here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .materials import TABLE_N, ShellMaterial

GAUSS_MAX = 9


def gauss_points(nip: int):
    xi, w = np.polynomial.legendre.leggauss(nip)
    return xi.astype(np.float64), (0.5 * w).astype(np.float64)  # weights sum to 1 over thickness fraction


def element_geometry(x: np.ndarray, quads: np.ndarray):
    """Corotational frame, local node coordinates, shape function gradients at the centre and area.

    Returns ``e1, e2, n`` (E, 3), ``xl`` (E, 4, 2), ``bx, by`` (E, 4) and ``A`` (E,).
    """
    xe = x[quads]
    d1 = xe[:, 2] - xe[:, 0]
    d2 = xe[:, 3] - xe[:, 1]
    n = np.cross(d1, d2)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    s = xe[:, 1] - xe[:, 0] + xe[:, 2] - xe[:, 3]
    e1 = s - np.sum(s * n, axis=1, keepdims=True) * n
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(n, e1)
    c = xe.mean(axis=1, keepdims=True)
    r = xe - c
    xl = np.stack([np.sum(r * e1[:, None, :], axis=2), np.sum(r * e2[:, None, :], axis=2)], axis=2)
    x_, y_ = xl[:, :, 0], xl[:, :, 1]
    A = 0.5 * ((x_[:, 2] - x_[:, 0]) * (y_[:, 3] - y_[:, 1]) - (x_[:, 3] - x_[:, 1]) * (y_[:, 2] - y_[:, 0]))
    # mean gradients of the bilinear shape functions (boundary integral, Flanagan and Belytschko 1981)
    bx = np.stack([y_[:, 1] - y_[:, 3], y_[:, 2] - y_[:, 0], y_[:, 3] - y_[:, 1], y_[:, 0] - y_[:, 2]], 1) / (2 * A[:, None])
    by = np.stack([x_[:, 3] - x_[:, 1], x_[:, 0] - x_[:, 2], x_[:, 1] - x_[:, 3], x_[:, 2] - x_[:, 0]], 1) / (2 * A[:, None])
    return e1, e2, n, xl, bx, by, A


def characteristic_length(x: np.ndarray, quads: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Belytschko-Tsay length: area over the longest diagonal or side."""
    xe = x[quads]
    L = [np.linalg.norm(xe[:, 2] - xe[:, 0], axis=1), np.linalg.norm(xe[:, 3] - xe[:, 1], axis=1)]
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        L.append(np.linalg.norm(xe[:, b] - xe[:, a], axis=1))
    return area / np.max(L, axis=0)


@dataclass
class Plane:
    point: np.ndarray
    normal: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    friction: float = 0.0


@dataclass
class Body:
    """Finite rigid contact primitive: an oriented box of half extents ``half`` grown by ``radius`` (rounded box). A
    capsule is a box with two zero half extents, a sphere has all three zero. ``R`` columns are the box axes in the
    world, ``center`` the box centre; the body moves with the constant linear ``velocity`` inside a step (the host sets
    the orientation between chunks). Coulomb friction ``friction``. Force and moment (about ``center``) on the body
    are reported by the engines."""

    center: np.ndarray
    R: np.ndarray
    half: np.ndarray
    radius: float = 0.0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    friction: float = 0.0


@dataclass
class ShellModel:
    x0: np.ndarray
    quads: np.ndarray
    thick: np.ndarray
    mat: np.ndarray
    matE: np.ndarray
    matNu: np.ndarray
    matRho: np.ndarray
    tab: np.ndarray
    dep: np.ndarray
    nip: int
    xi: np.ndarray
    wi: np.ndarray
    mass: np.ndarray
    inertia: np.ndarray
    node_thick: np.ndarray
    dt: float
    eps_t: float = 0.05
    eps_w: float = 0.1
    eps_r: float = 0.1
    kappa_s: float = 5.0 / 6.0
    damping: float = 0.0
    free_v: np.ndarray = None
    free_w: np.ndarray = None
    ext_f: np.ndarray = None
    ext_m: np.ndarray = None
    planes: list = field(default_factory=list)
    bodies: list = field(default_factory=list)
    self_contact: bool = False
    contact_alpha: float = 0.2
    contact_friction: float = 0.0
    contact_rebuild: int = 10
    contact_skin: float = 0.0
    contact_vreg: float = 0.01
    mass_added_fraction: float = 0.0
    dt_unscaled: float = 0.0
    elem_scale: np.ndarray = None
    dt_safety: float = 0.8
    # Rigid-body projection of every element (Belytschko and Leviathan 1994, "full projection"): the element's nodal velocities are
    # stripped of their rigid-body part before the strain and hourglass rates are formed, and the element's nodal forces and moments are
    # projected so that they have zero resultant force and zero resultant moment. Without it a warped (non planar) element strains under
    # a rigid rotation and its forces carry a net moment, so a free spinning shell does not keep its angular momentum. Off by default
    # (bitwise the old element for the existing examples).
    projection: bool = False
    # Enclosed gas (uniform pressure control volume, as an LS-DYNA *AIRBAG_SIMPLE_PRESSURE_VOLUME): None, or a dict with ``p0`` (absolute
    # pressure at the gas volume ``V0``) [Pa], ``V0`` [m^3], ``gamma`` (polytropic exponent: 1.4 adiabatic air), ``p_amb`` (pressure outside)
    # [Pa] and ``V_off`` [m^3] (enclosed volume of the mid-surface minus the gas volume, constant). The gas pressure p0 (V0 / V)^gamma minus
    # the ambient pressure loads the mid-surface with the nodal forces dp * dV/dx (exact gradient of the enclosed volume of the
    # triangulated mid-surface, so the load is conservative).
    gas: dict = None
    # Linear viscoelasticity (generalized Maxwell, Prony series) in parallel with the elastic-plastic stress: branch b has the relaxation
    # time prony_tau[b] [s] and the modulus prony_g[mat, b] * E (plane stress, the material's nu); its stress obeys
    # ds_b/dt + s_b / tau_b = g_b C de/dt (membrane and bending strains; transverse shear and hourglass stay elastic). None: off.
    prony_tau: np.ndarray = None
    prony_g: np.ndarray = None

    def set_prony(self, g, tau):
        """Switch the viscoelastic branches on: ``g`` (M, B) relative moduli, ``tau`` (B,) relaxation times. The stable time step is reduced
        by the instantaneous modulus E (1 + sum g)."""
        self.prony_g = np.ascontiguousarray(np.atleast_2d(np.asarray(g, float)).reshape(len(self.matE), -1))
        self.prony_tau = np.ascontiguousarray(np.asarray(tau, float).reshape(-1))
        self.dt = float(self.dt / np.sqrt(1.0 + self.prony_g.sum(1).max()))

    def _inst_factor(self):
        return 1.0 if self.prony_g is None else np.sqrt(1.0 + self.prony_g.sum(1))[self.mat]

    @property
    def n_nodes(self):
        return len(self.x0)

    @property
    def n_elem(self):
        return len(self.quads)

    @staticmethod
    def build(x0, quads, thickness, materials, mat_ids=None, nip=5, dt_safety=0.8, mass_factor=1.0,
              target_dt=None, rot_beta=1.0, damping=0.0, eps_t=0.05, eps_w=0.1, eps_r=0.1,
              fix_v=None, fix_w=None, self_contact=False, contact_alpha=0.2, contact_friction=0.0,
              contact_rebuild=10, contact_skin=None):
        x0 = np.ascontiguousarray(x0, dtype=np.float64)
        quads = np.ascontiguousarray(quads, dtype=np.int32)
        E = len(quads)
        N = len(x0)
        thick = np.broadcast_to(np.asarray(thickness, float), (E,)).copy()
        if isinstance(materials, ShellMaterial):
            materials = [materials]
        mat = np.zeros(E, np.int32) if mat_ids is None else np.ascontiguousarray(mat_ids, np.int32)
        tabs, deps = [], []
        for m in materials:
            t, d = m.yield_table()
            tabs.append(t)
            deps.append(d)
        matE = np.array([m.E for m in materials])
        matNu = np.array([m.nu for m in materials])
        matRho = np.array([m.rho for m in materials])
        xi, wi = gauss_points(nip)
        _, _, _, _, _, _, A0 = element_geometry(x0, quads)
        le = characteristic_length(x0, quads, A0)
        c_e = np.array([m.wave_speed for m in materials])[mat]
        dt_e = le / c_e
        scale = np.full(E, float(mass_factor))
        if target_dt is not None:
            scale = scale * np.maximum(1.0, (target_dt / (dt_e * np.sqrt(mass_factor))) ** 2)
        m_phys = matRho[mat] * thick * A0 / 4.0
        m_e = m_phys * scale
        I_e = m_e * np.maximum(thick**2 / 12.0, rot_beta * le**2 / 12.0)
        mass = np.bincount(quads.ravel(), weights=np.repeat(m_e, 4), minlength=N)
        inertia = np.bincount(quads.ravel(), weights=np.repeat(I_e, 4), minlength=N)
        node_thick = np.bincount(quads.ravel(), weights=np.repeat(thick, 4), minlength=N) / \
            np.maximum(np.bincount(quads.ravel(), minlength=N), 1)
        dt_scaled = dt_e * np.sqrt(scale)
        dt = float(dt_safety * dt_scaled.min())
        mdl = ShellModel(
            x0, quads, thick, mat, matE, matNu, matRho, np.array(tabs), np.array(deps), nip, xi, wi, mass, inertia,
            node_thick, dt, eps_t=eps_t, eps_w=eps_w, eps_r=eps_r, damping=damping,
            free_v=np.ones((N, 3)), free_w=np.ones((N, 3)), ext_f=np.zeros((N, 3)), ext_m=np.zeros((N, 3)),
            self_contact=self_contact, contact_alpha=contact_alpha, contact_friction=contact_friction,
            contact_rebuild=contact_rebuild)
        mdl.elem_scale = scale
        mdl.dt_safety = dt_safety
        mdl.mass_added_fraction = float(m_e.sum() / m_phys.sum() - 1.0)
        mdl.dt_unscaled = float(dt_safety * dt_e.min())
        mdl.contact_skin = float(0.25 * np.sqrt(A0.mean())) if contact_skin is None else float(contact_skin)
        if fix_v is not None:
            mdl.free_v[np.asarray(fix_v, bool)] = 0.0
        if fix_w is not None:
            mdl.free_w[np.asarray(fix_w, bool)] = 0.0
        return mdl

    def wave_eff(self):
        """Per element wave speed divided by the square root of the mass scale (so that dt = l / wave_eff)."""
        c_e = np.sqrt(self.matE / (self.matRho * (1 - self.matNu**2)))[self.mat] * self._inst_factor()
        return c_e / np.sqrt(self.elem_scale)

    def refresh_dt(self, x, safety=0.8):
        """Time step from the current geometry (call between chunks of steps when elements shrink)."""
        _, _, _, _, _, _, A = element_geometry(x, self.quads)
        le = characteristic_length(x, self.quads, A)
        c_e = np.sqrt(self.matE / (self.matRho * (1 - self.matNu**2)))[self.mat] * self._inst_factor()
        return float(safety * (le / c_e * np.sqrt(self.elem_scale)).min())
