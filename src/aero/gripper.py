"""Two-finger Fin Ray gripper under the x500's belly: linear FEM fingers reduced to their contact face.

Mechanism (body frame of the x500, FLU, :mod:`src.aero.frames`): an aluminium rail plate under the belly
(``z = -0.048`` m, the lowest point of the airframe near the centre) carries two carriages on a parallel slide
along the body ``y`` axis, driven by one servo through a rack (both carriages move symmetrically). Each carriage
clamps the root of a Fin Ray finger that hangs down; the two front faces face each other across the slide.
The servo follows a gap command at a limited rate (:attr:`FinRayGripper.servo_speed`, a hobby servo with a
rack); closing on an object it is current limited: it slows down as the grip force rises and holds the grip at
:attr:`FinRayGripper.force_limit` (:meth:`FinRayGripper.servo_step`).

Finger: the Fin Ray finger of ``configs/fem_finray.yaml`` scaled to the drone: length 70 mm (100 mm there),
base width 25 mm (30), thickness 20 mm (10, a wider face for a parcel), tip 7 mm, walls 2.5 mm, five 2 mm
ribs, same TPU-like material (E 50 MPa, ν 0.4, ρ 1200 kg/m³), 13 g. Linear FEM (H20, clamped root,
:class:`~src.fem.finger_model.FingerFEMModel`), 22 833 DOF at the 1.5 mm production mesh.

Reduced model of the finger (what the contact needs): the front face is a rigid rectangle whose pose follows
three generalised displacements ``q = (δn, θ, δt)``: recession of the face along its normal, tilt about the
thickness axis (recession growing towards the tip, ``δn + θ (x - x_c)``) and slide along the finger (towards the
tip). They are work-conjugate to the resultants of the contact on the face, ``g = (N, M, T)``: normal force,
moment of the pressure about the strip centre ``x_c`` (``N (x_cop - x_c)``) and tangential force along the
finger. The full FEM gives the face compliance ``q = C g`` once (three solves: uniform pressure, linearly
varying pressure with zero resultant, uniform shear over the contact strip; ``q`` the area-weighted least-squares
rigid fit of the face displacement), and the three displacement fields for drawing the deformed finger
(``u = Σ U_k g_k``). ``C`` comes out symmetric to round-off (``C_nn`` = 0.167 mm/N). What the rigid face leaves
out is the bending of the face itself: the least-squares fit leaves 10 to 17 % (relative RMS over the face) of
the face displacement. ``scripts/mechanics/run_drone_gripper_check.py`` presses the full finger FEM and the rigid face
on a flat over the strip (frictionless). On a Winkler foundation as stiff as a soft object's contact the rigid
face gives 3 % less normal force than the full finger at 10 N/mm, 12 % less at 28.5 N/mm (about the parcel's
contact here) and 34 % less at 100 N/mm. On a rigid flat it fails (11 N against 179 N for 1 mm): the flat must
push the face in by the same amount everywhere, also next to the clamped root, which the one tilt of the rigid
face lets go. So the model is for soft objects only; stiff ones would need more face modes.

Coupling with the deformable parcel (two deformable bodies): the parcel (:class:`~src.grasp.fem_dynamic.
DynamicFEMObject`) sees each finger as a rigid face (:class:`~src.grasp.panda_pads.RigidFace`, its penalty
contact with friction); the finger's compliance enters in two parts, ``C = W + C_e``:

* implicit (inside the parcel's contact law, solved with the parcel's dynamics, no lag): the finger as a
  Winkler layer in series with the contact penalty, ``ε_n ← 1 / (1/ε_n + C_nn A)``, ``ε_t ← 1 / (1/ε_t + C_tt A)``
  on the finger faces (``A`` the strip area). This is exact for the face's mean recession under a pressure
  spread over the whole strip (``W = diag(C_nn, C_nn A / I₂, C_tt)``, ``I₂ = ∫ (x - x_c)² dA``: the layer also
  gives a tilt under a moment, 3.3 times the finger's);
* explicit (staggered per coupling step, 5 ms): the rest, ``q_e = (C - W) g`` (the tilt of the face under the
  normal force, the correction of the layer's tilt compliance, the cross terms), moves and tilts the rigid face
  for the next parcel step.

The finger is about five times softer than the parcel's contact (``C_nn K_n ≈ 5``): a fully explicit coupling
(the face moved by ``C g`` of the last step) diverges, and an under-relaxed one lags by tens of milliseconds,
which pumps energy into the parcel bouncing between the fingers (seen). The explicit remainder has loop gains
below 0.7 (largest for the tilt correction with the whole strip in contact), so the plain staggered update
converges; at steady state the result is the series solution of the rigid-face model. The finger mass (13 g)
and its own vibration are left out (quasi-static finger).

Loads on the drone: the reaction of the parcel's contact force on each finger at its centre of pressure,
``F = -F_parcel``, plus the moment of the gripper's own weight about the base_link (its mass and inertia are
added to the x500's rigid body, :meth:`FinRayGripper.attach`; the 3 mm shift of the centre of mass enters as
that moment, its inertial coupling is left out).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from ..utils.config import PROJECT_ROOT, load_yaml
from .dynamics import G

CACHE_DIR = PROJECT_ROOT / "results" / "rom" / "linear_dynamic"

#: drone-size Fin Ray finger (``configs/fem_finray.yaml`` scaled, see the module docstring)
DRONE_FINGER = {"length": 0.070, "width": 0.025, "height": 0.020, "tip_width": 0.007, "front_wall": 0.0025,
                "back_wall": 0.0025, "rib_thickness": 0.002, "n_ribs": 5, "base_thickness": 0.004, "tip_cap": 0.003}

BELLY_Z = -0.0484        # [m] lowest point of the x500 airframe near the centre (body frame)
RAIL_THICKNESS = 0.012   # rail plate (with the servo) under the belly
CARRIAGE_HEIGHT = 0.012  # carriage block between the rail and the finger root
ROOT_Z = BELLY_Z - RAIL_THICKNESS - CARRIAGE_HEIGHT  # finger root (x_f = 0) [m]


@dataclass
class FinRayFingerModel:
    """Reduced Fin Ray finger: face compliance and drawing fields (see the module docstring).

    Finger frame (as ``src/geometry/finray.py``): ``x`` along the finger from the clamped root, ``y`` towards
    the front (grasp) face ``y = W``, ``z`` through the thickness ``[0, H]``."""

    geometry: dict
    material: dict
    C: np.ndarray                 # (3, 3) [δn, θ, δt] per [N, M, T]
    U: np.ndarray                 # (3, Ns, 3) displacement of the surface nodes per unit load
    X: np.ndarray                 # (Ns, 3) surface nodes
    tris: np.ndarray              # (Fs, 3) surface triangles (indices into X)
    strip: tuple                  # (x0, x1, x_c) contact strip on the front face [m]
    fit_residual: list            # relative RMS of the rigid-face fit per load case
    mass: float
    n_dof: int
    info: dict = field(default_factory=dict)

    @property
    def L(self) -> float:
        return float(self.geometry["length"])

    @property
    def W(self) -> float:
        return float(self.geometry["width"])

    @property
    def H(self) -> float:
        return float(self.geometry["height"])

    @property
    def face_half(self) -> tuple[float, float]:
        """Half extents of the rigid contact face (along the finger, through the thickness)."""
        x0, x1, _ = self.strip
        return 0.5 * (x1 - x0), 0.5 * self.H

    def deflection_field(self, g) -> np.ndarray:
        """(Ns, 3) surface displacement for the face loads ``g = (N, M, T)``."""
        return np.einsum("k,kni->ni", np.asarray(g, float), self.U)


def finger_config(geometry: dict | None = None, element_size: float = 0.0015, nz: int = 4) -> dict:
    cfg = load_yaml(PROJECT_ROOT / "configs" / "fem_finray.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["geometry"].update(DRONE_FINGER if geometry is None else geometry)
    cfg["mesh"].update(element_size=float(element_size), nz=int(nz))
    return cfg


def build_finger(strip_x0: float = 0.005, *, geometry: dict | None = None, element_size: float = 0.0015,
                 nz: int = 4, cache: bool = True, full: bool = False):
    """The reduced finger (cached by a hash of the config); ``full=True`` also returns the full FEM model."""
    cfg = finger_config(geometry, element_size, nz)
    key = json.dumps({"cfg": cfg, "x0": strip_x0, "v": 2}, sort_keys=True, default=float)
    path = CACHE_DIR / f"finray_gripper_{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz"
    if cache and path.exists() and not full:
        with np.load(path, allow_pickle=False) as d:
            info = json.loads(str(d["info"]))
            return FinRayFingerModel(info["geometry"], info["material"], d["C"], d["U"], d["X"], d["tris"],
                                     tuple(info["strip"]), info["fit_residual"], info["mass"], info["n_dof"], info)
    from ..fem.finger_model import FingerFEMModel

    model = FingerFEMModel.from_config(cfg)
    g = model.geometry
    P = model.mesh.nodes
    w = front_face_weights(model, strip_x0)
    idx = np.flatnonzero(w)
    A = w.sum()
    xc = float((w * P[:, 0]).sum() / A)
    I2 = float((w * (P[:, 0] - xc) ** 2).sum())
    loads = []
    for k in range(3):
        f = np.zeros((len(P), 3))
        if k == 0:
            f[:, 1] = -w / A                    # unit normal force, pressing the face towards -y
        elif k == 1:
            f[:, 1] = -w * (P[:, 0] - xc) / I2  # unit moment about the strip centre, zero resultant
        else:
            f[:, 0] = w / A                     # unit force along the finger, towards the tip
        loads.append(f)
    U = np.stack([model.fem.solve(f.reshape(-1)).u.reshape(-1, 3) for f in loads])
    C = np.zeros((3, 3))
    res = []
    for k in range(3):
        q, r = rigid_face_fit(U[k], P, w, xc)
        C[:, k] = q
        res.append(r)
    surf = np.unique(model.mesh.surface_faces)
    loc = -np.ones(len(P), np.int64)
    loc[surf] = np.arange(len(surf))
    info = {"geometry": {k: float(v) for k, v in vars(g).items() if k in DRONE_FINGER or k == "rib_angle_deg"},
            "material": {"E": float(model.material.youngs_modulus), "nu": float(model.material.poisson_ratio),
                         "density": float(model.material.density), "name": cfg["material"].get("name", "")},
            "strip": [float(strip_x0), float(g.length), xc], "fit_residual": [float(r) for r in res],
            "mass": float(model.material.density * model.mesh.total_volume()), "n_dof": int(model.mesh.n_dofs),
            "face_area": float(A), "face_I2": I2, "element_size": float(element_size), "nz": int(nz),
            "symmetry_error": float(np.abs(C - C.T).max() / np.abs(C).max())}
    fm = FinRayFingerModel(info["geometry"], info["material"], C, U[:, surf], P[surf], loc[model.mesh.surface_faces],
                           tuple(info["strip"]), info["fit_residual"], info["mass"], info["n_dof"], info)
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, C=fm.C, U=fm.U, X=fm.X, tris=fm.tris, info=json.dumps(info))
        tmp.replace(path)
    return (fm, model, w) if full else fm


def front_face_weights(model, strip_x0: float) -> np.ndarray:
    """Nodal areas of the front face ``y = W`` on the contact strip ``x ≥ x0`` (lumped from the boundary
    triangulation that uses every boundary node; zero elsewhere)."""
    P = model.mesh.nodes
    F = model.mesh.surface_faces
    tri = P[F]
    on = np.all(np.abs(tri[:, :, 1] - model.geometry.width) < 1e-9, axis=1)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    w = np.zeros(len(P))
    for k in range(3):
        np.add.at(w, F[on, k], area[on] / 3.0)
    return np.where(P[:, 0] >= strip_x0 - 1e-9, w, 0.0)


def rigid_face_fit(U: np.ndarray, P: np.ndarray, w: np.ndarray, xc: float):
    """Area-weighted least-squares rigid motion of the front face for the displacement ``U`` (N, 3):
    ``(δn, θ, δt)`` and the relative RMS of the normal displacement the fit leaves."""
    idx = np.flatnonzero(w)
    wt = w[idx]
    x = P[idx, 0] - xc
    un = -U[idx, 1]                                  # recession into the finger
    Af = np.column_stack([np.ones_like(x), x]) * np.sqrt(wt)[:, None]
    coef = np.linalg.lstsq(Af, un * np.sqrt(wt), rcond=None)[0]
    r = un - coef[0] - coef[1] * x
    rel = float(np.sqrt((wt * r * r).sum() / max((wt * un * un).sum(), 1e-300)))
    dt = float((wt * U[idx, 0]).sum() / wt.sum())
    return np.array([coef[0], coef[1], dt]), rel


class FinRayGripper:
    """The gripper on the x500 (see the module docstring): geometry, servo, finger deflection, loads.

    ``side`` +1 is the left finger (body ``+y``), -1 the right one. All poses are computed from the vehicle's
    world transform ``T`` (base_link → world)."""

    def __init__(self, finger: FinRayFingerModel, *, gap_open: float = 0.08, gap: float | None = None,
                 servo_speed: float = 0.04, force_limit: float = 6.0, mu: float = 0.8,
                 rail_mass: float = 0.08, carriage_mass: float = 0.01) -> None:
        self.finger = finger
        self.gap_open = float(gap_open)
        self.gap = self.gap_open if gap is None else float(gap)   # distance between the two front faces [m]
        self.gap_cmd = self.gap
        self.servo_speed = float(servo_speed)
        self.force_limit = float(force_limit)
        self.mu = float(mu)
        self.rail_mass = float(rail_mass)
        self.carriage_mass = float(carriage_mass)
        self.q = {+1: np.zeros(3), -1: np.zeros(3)}       # explicit part of the deflections (δn, θ, δt)
        self.g = {+1: np.zeros(3), -1: np.zeros(3)}       # face loads (N, M, T)
        self.force = {+1: np.zeros(3), -1: np.zeros(3)}   # contact force on each finger (world) [N]
        self.cop = {+1: None, -1: None}                   # centre of pressure (world)
        self.closing = False                              # current-limited closing on an object
        self.stalled = False                              # the grip force is at the force limit (within 5 %)

    # ------------------------------------------------------------ mass properties
    @property
    def mass(self) -> float:
        return self.rail_mass + 2.0 * (self.carriage_mass + self.finger.mass)

    def mass_points(self) -> list[tuple[float, np.ndarray]]:
        """Point masses (mass, body position) of the gripper at the current gap (rail, carriages, fingers)."""
        fz = ROOT_Z - 0.5 * self.finger.L
        cz = ROOT_Z + 0.5 * CARRIAGE_HEIGHT
        rz = BELLY_Z - 0.5 * RAIL_THICKNESS
        out = [(self.rail_mass, np.array([0.0, 0.0, rz]))]
        for s in (+1, -1):
            y = s * (0.5 * self.gap + 0.5 * self.finger.W)
            out += [(self.carriage_mass, np.array([0.0, y, cz])), (self.finger.mass, np.array([0.0, y, fz]))]
        return out

    def centre_of_mass(self) -> np.ndarray:
        pts = self.mass_points()
        return sum(m * p for m, p in pts) / sum(m for m, _ in pts)

    def attach(self, vehicle) -> None:
        """Add the gripper's mass and inertia (point masses about the base_link origin) to the vehicle."""
        I = np.zeros((3, 3))
        for m, p in self.mass_points():
            I += m * (p @ p * np.eye(3) - np.outer(p, p))
        vehicle.mass += self.mass
        vehicle.I = vehicle.I + I
        vehicle.I_inv = np.linalg.inv(vehicle.I)

    # ------------------------------------------------------------ geometry
    def finger_frame(self, side: int, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World rotation (columns: finger x, y, z) and origin of a finger frame for the vehicle pose ``T``.
        Finger ``x`` points down, ``y`` (front face normal) towards the other finger, the thickness ``z`` along
        the body ``x`` axis, centred on it."""
        f = self.finger
        xf = np.array([0.0, 0.0, -1.0])
        yf = np.array([0.0, -float(side), 0.0])
        zf = np.cross(xf, yf)
        Rb = np.column_stack([xf, yf, zf])
        ob = np.array([0.0, side * (0.5 * self.gap + f.W), ROOT_Z]) - 0.5 * f.H * zf
        return T[:3, :3] @ Rb, T[:3, :3] @ ob + T[:3, 3]

    def faces(self, T: np.ndarray) -> list:
        """The two rigid contact faces for the parcel (left, right) at the current gap and deflections."""
        from ..grasp.panda_pads import RigidFace

        f = self.finger
        x0, x1, xc = f.strip
        out = []
        for side, name in ((+1, "drone_left"), (-1, "drone_right")):
            R, o = self.finger_frame(side, T)
            dn, th, dt = self.q[side]
            e1, n = R[:, 0], R[:, 1]
            c = o + R @ np.array([0.5 * (x0 + x1) + dt, f.W - dn - th * (0.5 * (x0 + x1) - xc), 0.5 * f.H])
            e1p = e1 - th * n
            e1p /= np.linalg.norm(e1p)
            np_ = np.cross(e1p, -R[:, 2])
            np_ /= np.linalg.norm(np_)
            e2 = np.cross(np_, e1p)
            out.append(RigidFace(c, np.column_stack([e1p, e2, np_]), f.face_half, 1e-3, self.mu, name))
        return out

    # ------------------------------------------------------------ servo
    def servo_step(self, h: float, grip_force: float) -> None:
        """Move the slide towards ``gap_cmd`` at the servo rate. While closing on an object the servo is current
        limited: its speed falls linearly with the grip force and reaches zero at :attr:`force_limit` (it backs
        off at a quarter of the speed above it), so the grip settles at the force limit and holds there."""
        v = self.servo_speed
        if self.closing:
            v *= float(np.clip((self.force_limit - grip_force) / (0.5 * self.force_limit), -0.25, 1.0))
            self.stalled = abs(grip_force - self.force_limit) < 0.05 * self.force_limit
            d = -v * h if self.gap > self.gap_cmd or v < 0.0 else 0.0
        else:
            d = float(np.clip(self.gap_cmd - self.gap, -v * h, v * h))
        self.gap += d

    def open(self, gap: float | None = None) -> None:
        self.closing = False
        self.stalled = False
        self.gap_cmd = self.gap_open if gap is None else float(gap)

    def close_on(self, gap_min: float) -> None:
        """Close until the grip force reaches the force limit (or ``gap_min``)."""
        self.closing = True
        self.stalled = False
        self.gap_cmd = float(gap_min)

    # ------------------------------------------------------------ loads and deflection
    def generalised_loads(self, side: int, T: np.ndarray, F_parcel: np.ndarray, cop) -> np.ndarray:
        """``(N, M, T)`` on a finger from the parcel's contact force on its face ``F_parcel`` (force on the
        parcel, world) and the centre of pressure ``cop`` (world point on the face, or None: the strip centre)."""
        f = self.finger
        R, o = self.finger_frame(side, T)
        Ff = -np.asarray(F_parcel, float)          # force on the finger
        N = float(-(Ff @ R[:, 1]))                  # pressing the front face towards -y_f
        Tt = float(Ff @ R[:, 0])
        _, _, xc = f.strip
        x_cop = xc if cop is None else float(R[:, 0] @ (np.asarray(cop, float) - o))
        return np.array([N, N * (x_cop - xc), Tt])

    @property
    def W(self) -> np.ndarray:
        """Compliance of the Winkler layer that stands for the finger in the parcel's contact (module docstring)."""
        info = self.finger.info
        C = self.finger.C
        return np.diag([C[0, 0], C[0, 0] * info["face_area"] / info["face_I2"], C[2, 2]])

    def contact_penalty(self, eps_n: float, eps_t: float) -> tuple[float, float]:
        """Penalties of a finger face: the parcel's ``eps_n``, ``eps_t`` [Pa/m] in series with the finger's layer."""
        A = self.finger.info["face_area"]
        C = self.finger.C
        return 1.0 / (1.0 / eps_n + C[0, 0] * A), 1.0 / (1.0 / eps_t + C[2, 2] * A)

    def update_deflection(self, T: np.ndarray, forces: dict, cops: dict) -> None:
        """Explicit part of the coupling (module docstring) from the parcel's face forces ``forces[side]``
        (world, on the parcel) and centres of pressure ``cops[side]``: ``q_e = (C - W) g``."""
        Ce = self.finger.C - self.W
        for s in (+1, -1):
            g = self.generalised_loads(s, T, forces[s], cops[s])
            if g[0] <= 0.0:
                g = np.zeros(3)
            self.g[s] = g
            self.force[s] = -np.asarray(forces[s], float)
            self.cop[s] = cops[s]
            self.q[s] = Ce @ g

    def deflection(self, side: int) -> np.ndarray:
        """Total rigid-face deflection ``(δn, θ, δt) = C g`` of a finger (Winkler layer plus explicit part)."""
        return self.finger.C @ self.g[side]

    def grip_force(self) -> float:
        """Mean normal force of the two fingers [N] (from the last update)."""
        return 0.5 * float(self.g[+1][0] + self.g[-1][0])

    def wrench(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World force and moment (about the base_link origin) of the contact on the fingers and of the
        gripper weight's offset from the base_link (its weight itself is in the vehicle's mass)."""
        p = T[:3, 3]
        F = np.zeros(3)
        M = np.zeros(3)
        for s in (+1, -1):
            f = self.force[s]
            if not np.any(f):
                continue
            if self.cop[s] is not None:
                r = np.asarray(self.cop[s], float) - p
            else:
                R, o = self.finger_frame(s, T)
                r = o + R @ np.array([self.finger.strip[2], self.finger.W, 0.5 * self.finger.H]) - p
            F += f
            M += np.cross(r, f)
        rc = T[:3, :3] @ self.centre_of_mass()
        M += np.cross(rc, np.array([0.0, 0.0, -G * self.mass]))
        return F, M

    # ------------------------------------------------------------ drawing
    def finger_surfaces(self, T: np.ndarray, deform_scale: float = 1.0):
        """(vertices (Ns, 3) world, triangles, |u| (Ns,)) of each deformed finger (left, right)."""
        out = []
        for s in (+1, -1):
            R, o = self.finger_frame(s, T)
            u = self.finger.deflection_field(self.g[s])
            V = (self.finger.X + deform_scale * u) @ R.T + o
            out.append((V, self.finger.tris, np.linalg.norm(u, axis=1)))
        return out

    def boxes(self, T: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """``(centre, R, half extents)`` of the rigid parts in the world: rail plate (with the servo) and
        the two carriages."""
        R = T[:3, :3]
        p = T[:3, 3]
        f = self.finger
        rail = (np.array([0.0, 0.0, BELLY_Z - 0.5 * RAIL_THICKNESS]), np.array([0.5 * f.H + 0.004, 0.5 * self.gap_open
                                                                                + f.W + 0.004, 0.5 * RAIL_THICKNESS]))
        servo = (np.array([0.5 * f.H + 0.016, 0.0, BELLY_Z - 0.5 * RAIL_THICKNESS]), np.array([0.012, 0.02, 0.5 *
                                                                                               RAIL_THICKNESS]))
        out = []
        for c, h in (rail, servo):
            out.append((p + R @ c, R.copy(), h))
        for s in (+1, -1):
            c = np.array([0.0, s * (0.5 * self.gap + 0.5 * f.W), ROOT_Z + 0.5 * CARRIAGE_HEIGHT])
            out.append((p + R @ c, R.copy(), np.array([0.5 * f.H + 0.002, 0.5 * f.W + 0.002, 0.5 * CARRIAGE_HEIGHT])))
        return out


# --------------------------------------------------------------------------- #
# Error control of the reduced finger (new, 2026-11-12; nothing above is changed)
# --------------------------------------------------------------------------- #
# What the rigid-face model approximates (see results/validation/adaptive_rom/finray.md):
#  * C = Bᵀ K⁻¹ B is the exact work-conjugate condensation of the finger onto the three face load patterns
#    B = [b_N, b_M, b_T] (uniform pressure, linear pressure, uniform shear over the strip): for a face traction
#    in span B the face displacements (δn, θ, δt) = Bᵀ u and the fields U = K⁻¹ B are exact (static, linear).
#  * Approximated: (1) a traction outside span B (the parcel's pressure is not uniform or linear): the model
#    replaces it by the traction with the same resultants; (2) the kinematics of the face seen by the object
#    (rigid, three DOFs; the real face bends: 10 to 17 % of the face displacement); (3) the finger's inertia
#    (quasi-static). Items (1) and (2) are what the residual below measures; (3) is not covered.
#  * For a given nodal traction f on the face, the exact work-conjugate face displacements are q = Uᵀ f
#    (reciprocity: b_kᵀ K⁻¹ f = (K⁻¹ b_k)ᵀ f), so item (1) alone is removed without any solve by
#    :func:`face_displacements_exact`; the rigid-face coupling of the parcel only passes resultants.


def face_displacements_exact(U_full: np.ndarray, f_nodal: np.ndarray) -> np.ndarray:
    """Work-conjugate face displacements ``(δn, θ, δt) = Uᵀ f`` of the full finger FEM for any nodal load ``f``
    (N, 3) on the finger, ``U_full`` (3, N, 3) the unit fields of :func:`build_finger` on all nodes (exact by
    reciprocity, no solve)."""
    return np.einsum("kni,ni->k", np.asarray(U_full, float), np.asarray(f_nodal, float))


@dataclass
class SqueezeFoundation:
    """The object pressed on the finger's front face as a unilateral Winkler foundation (frictionless penalty).

    Object surface (finger frame) ``y = W - δ(x)``, ``δ(x) = d + α (x - x_c)`` on the object patch
    ``x ∈ [xa, xb]`` of the contact strip; a strip node ``i`` penetrates by ``p_i = δ(x_i) + u_{y,i}`` and carries
    ``f_{y,i} = -k_w w_i max(0, p_i)`` (``k_w = K_n / A`` [Pa/m], ``w_i`` the nodal area). The penalty energy
    ``½ Σ k_w w_i max(0, p_i)²`` is convex, so ``u ↦ K u - f_c(u)`` is strongly monotone in the energy norm of
    the clamped finger whatever the active set."""

    K_n: float          # contact stiffness of the object over the whole strip [N/m]
    alpha: float = 0.0  # tilt of the object face [rad]
    patch: tuple | None = None  # (xa, xb) [m]; None = the whole strip


class FingerSqueezeFOM:
    """Full finger FEM + :class:`SqueezeFoundation`, solved by a primal-dual active-set iteration (each
    iteration one sparse factorisation of ``K + K_A``, ``K_A`` the springs of the active nodes)."""

    def __init__(self, model, w: np.ndarray, xc: float, foundation: SqueezeFoundation, max_iter: int = 50):
        import scipy.sparse as sp

        fem = model.fem
        fem.factorize()
        self.model, self.fem, self.found = model, fem, foundation
        P = model.mesh.nodes
        free = fem.partition.free_dofs
        loc = -np.ones(fem.n_dof, np.int64)
        loc[free] = np.arange(free.size)
        strip = np.flatnonzero(w)
        A = float(w.sum())
        kw = foundation.K_n / A * w[strip]
        if foundation.patch is not None:
            xa, xb = foundation.patch
            kw = np.where((P[strip, 0] >= xa - 1e-9) & (P[strip, 0] <= xb + 1e-9), kw, 0.0)
        on = kw > 0.0
        self.nodes = strip[on]
        self.kw = kw[on]
        self.yl = loc[3 * self.nodes + 1]
        self.xt = P[self.nodes, 0] - xc
        self.K = fem.K_ff.tocsc()
        self.n = free.size
        self.max_iter = int(max_iter)
        self._sp = sp

    def delta(self, d: float) -> np.ndarray:
        return d + self.found.alpha * self.xt

    def penetration(self, u: np.ndarray, d: float) -> np.ndarray:
        return self.delta(d) + u[self.yl]

    def contact_force(self, u: np.ndarray, d: float) -> tuple[np.ndarray, float, float]:
        """``f_c(u)`` (free DOFs), normal force ``N`` and moment ``M`` about the strip centre."""
        pf = self.kw * np.maximum(0.0, self.penetration(u, d))
        f = np.zeros(self.n)
        f[self.yl] = -pf
        return f, float(pf.sum()), float((pf * self.xt).sum())

    def solve(self, d: float, active: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        import scipy.sparse.linalg as spla

        act = np.ones(self.nodes.size, bool) if active is None else np.asarray(active, bool).copy()
        n_fact = 0
        for it in range(self.max_iter):
            k = np.where(act, self.kw, 0.0)
            KA = self._sp.csc_matrix((k, (self.yl, self.yl)), shape=self.K.shape)
            rhs = np.zeros(self.n)
            rhs[self.yl] = -k * self.delta(d)
            u = spla.splu((self.K + KA).tocsc()).solve(rhs)
            n_fact += 1
            new = self.penetration(u, d) > 0.0
            if np.array_equal(new, act):
                return u, {"iterations": it + 1, "factorisations": n_fact, "active": act, "n_active": int(act.sum())}
            act = new
        raise RuntimeError("active-set iteration did not converge")


class RigidFaceSqueeze:
    """The drone model's finger against the same foundation: rigid face ``(δn, θ) = C₂ (N, M)`` (frictionless,
    ``T = 0``), the object penetrating the rigid face; the steady state of the coupling of
    :class:`FinRayGripper` (the series layer plus the explicit remainder converge to it, module docstring)."""

    def __init__(self, finger: FinRayFingerModel, fom: FingerSqueezeFOM):
        self.C2 = np.asarray(finger.C, float)[:2, :2]
        self.fom = fom

    def solve(self, d: float) -> tuple[np.ndarray, np.ndarray]:
        f = self.fom
        X = np.column_stack([np.ones_like(f.xt), f.xt])
        q = np.zeros(2)
        act = np.ones(f.xt.size, bool)
        for _ in range(100):
            H = (X[act] * f.kw[act, None]).T @ X[act]
            h = X[act].T @ (f.kw[act] * f.delta(d)[act])
            q = np.linalg.solve(np.eye(2) + self.C2 @ H, self.C2 @ h)
            new = f.delta(d) - X @ q > 0.0
            if np.array_equal(new, act):
                break
            act = new
        p = np.maximum(0.0, f.delta(d) - X @ q)
        g = np.array([(f.kw * p).sum(), (f.kw * p * f.xt).sum()])
        return g, q


class SqueezeErrorBound:
    """Rigorous a posteriori bounds for any finger state ``u`` (free DOFs) of the squeeze (frictionless).

    ``R = f_c(u) - K u``. Strong monotonicity (``K`` SPD, convex penalty) gives, for every active set,

        ‖u_FOM - u‖_K ≤ ‖R‖_{K⁻¹}  ≤  Δ = min( ‖R‖₂ / √σ_I ,  √(Rᵀ D⁻¹ R / σ_D) )

    (``σ`` certified lower bounds of ``λ_min(K)``, ``λ_min(K, D)``, ``D = diag K``,
    :func:`src.fem.condensation.coercivity_lower_bound`); ``‖R‖_{K⁻¹}`` costs one solve with the fixed
    factorisation of ``K`` (no active set). Normal force: ``N(u) = Σ k_w w_i max(0, p_i(u))`` is 1-Lipschitz in
    each ``p_i``, so ``|N_FOM - N(u)| ≤ Σ k_w w_i |e_{y,i}| ≤ √(Σ k_w w_i) ‖e‖_{K_w}`` with ``K_w`` the springs
    of all patch nodes, and ``‖e‖²_{K_w} ≤ μ ‖e‖²_K``, ``μ ≥ λ_max(K_w, K)`` certified by the inertia of
    ``μ K - K_w``. Second, with the minimum-energy lifting ``z`` (``z_y = 1`` on the patch nodes, ``K z = 0``
    elsewhere, Babuška & Miller 1984 extraction): ``N_FOM - N(u) = -zᵀ K e + zᵀ R`` (up to sign), so
    ``|N_FOM - N(u)| ≤ ‖z‖_K ‖e‖_K + |zᵀ R|``. The smaller of the two is used."""

    def __init__(self, fom: FingerSqueezeFOM, safety: float = 0.95):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        from ..fem.condensation import _spd_by_inertia, coercivity_lower_bound

        self.fom = fom
        K = fom.K
        lu = fom.fem._lu
        self.D = np.asarray(K.diagonal())
        t0 = __import__("time").perf_counter()
        self.sigma_I, self.info_I = coercivity_lower_bound(K, lu.solve, safety=safety)
        self.sigma_D, self.info_D = coercivity_lower_bound(K, lu.solve, weight=self.D, safety=safety)
        # μ ≥ λ_max(K_w, K): Lanczos estimate of the largest eigenvalue of K⁻¹ K_w, certified by μ K - K_w ≻ 0
        kw, yl = fom.kw, fom.yl
        sq = np.sqrt(kw)

        def mv(x):
            z = np.zeros(fom.n)
            z[yl] = sq * x
            return sq * lu.solve(z)[yl]

        op = spla.LinearOperator((yl.size, yl.size), matvec=mv, dtype=float)
        mu = float(spla.eigsh(op, k=1, which="LA", tol=1e-10, return_eigenvectors=False)[0]) / safety
        Kw = sp.csc_matrix((kw, (yl, yl)), shape=K.shape)
        for _ in range(20):
            ok, ii = _spd_by_inertia(mu * K - Kw)
            if ok:
                break
            mu *= 2.0
        else:
            raise RuntimeError("could not certify μ")
        self.mu, self.info_mu = mu, ii
        self.sum_kw = float(kw.sum())
        # minimum-energy lifting z
        P = yl
        O = np.setdiff1d(np.arange(fom.n), P)
        z = np.zeros(fom.n)
        z[P] = 1.0
        z[O] = -spla.splu(K[O][:, O].tocsc()).solve(np.asarray(K[O][:, P] @ np.ones(P.size)).reshape(-1))
        self.z = z
        self.z_K = float(np.sqrt(z @ (K @ z)))
        self.t_build_s = __import__("time").perf_counter() - t0

    def __call__(self, u: np.ndarray, d: float, Ku: np.ndarray | None = None, exact: bool = True) -> dict:
        f = self.fom
        fc, N, M = f.contact_force(u, d)
        Ku = f.K @ u if Ku is None else Ku
        R = fc - Ku
        dI = float(np.linalg.norm(R) / np.sqrt(self.sigma_I))
        dD = float(np.sqrt(R @ (R / self.D) / self.sigma_D))
        out = {"N": N, "M": M, "delta_I": dI, "delta_D": dD}
        e = min(dI, dD)
        if exact:
            t0 = __import__("time").perf_counter()
            out["dual_norm"] = float(np.sqrt(max(R @ f.fem._lu.solve(R), 0.0)))
            out["t_dual_s"] = __import__("time").perf_counter() - t0
            e = min(e, out["dual_norm"])
        out["energy_bound"] = e
        out["N_bound_lipschitz"] = float(np.sqrt(self.sum_kw * self.mu) * e)
        out["N_bound_lifting"] = float(self.z_K * e + abs(self.z @ R))
        out["N_bound"] = min(out["N_bound_lipschitz"], out["N_bound_lifting"])
        return out


class AdaptiveSqueezeROM:
    """Galerkin ROM of the squeeze on a trial basis ``V`` (initial: the three unit fields ``K⁻¹ B`` of the face
    patterns, i.e. the span of the rigid-face model's fields), reduced active-set solve, :class:`SqueezeErrorBound`
    every step; over ``tol`` (relative normal-force bound) the FOM re-solves the step from the ROM's active set,
    the snapshot is added by Brand's update (:class:`src.nonlinear.adaptive_rom.IncrementalPOD`, Euclidean) and
    ``K V`` is extended by one sparse product. Quasi-static: no velocity / acceleration state."""

    def __init__(self, fom: FingerSqueezeFOM, bound: SqueezeErrorBound, U0: np.ndarray, tol: float = 0.05,
                 r_max: int = 20, adaptive: bool = True):
        from ..nonlinear.adaptive_rom import IncrementalPOD

        U0 = np.asarray(U0, float)
        U0 = U0 / np.linalg.norm(U0, axis=0)
        self.pod = IncrementalPOD.from_snapshots(U0, energy_tol=0.0, r_max=r_max)
        self.fom, self.bound, self.tol, self.adaptive = fom, bound, float(tol), bool(adaptive)
        self.KV = np.asarray(fom.K @ self.pod.Phi)
        self.n_fom = 0

    def _reduced(self, d: float) -> tuple[np.ndarray, np.ndarray]:
        f = self.fom
        V = self.pod.Phi
        Kr = V.T @ self.KV
        VA = V[f.yl]
        act = np.ones(f.yl.size, bool)
        for _ in range(100):
            k = np.where(act, f.kw, 0.0)
            A = Kr + (VA * k[:, None]).T @ VA
            a = np.linalg.solve(A, -(VA * k[:, None]).T @ f.delta(d))
            new = f.delta(d) + VA @ a > 0.0
            if np.array_equal(new, act):
                break
            act = new
        return a, act

    def step(self, d: float) -> tuple[np.ndarray, dict]:
        a, act = self._reduced(d)
        u = self.pod.Phi @ a
        bd = self.bound(u, d, Ku=self.KV @ a)
        info = {"r": self.pod.r, "N_rom": bd["N"], "N_bound_rel": bd["N_bound"] / max(bd["N"], 1e-300), **bd}
        if self.adaptive and not info["N_bound_rel"] <= self.tol:
            uF, fi = self.fom.solve(d, active=act)
            V_old, KV_old = self.pod.Phi, self.KV
            self.pod.add(uF)
            X, *_ = np.linalg.lstsq(np.concatenate([V_old, uF[:, None]], axis=1), self.pod.Phi, rcond=None)
            self.KV = np.concatenate([KV_old, np.asarray(self.fom.K @ uF)[:, None]], axis=1) @ X
            self.n_fom += 1
            _, N, _ = self.fom.contact_force(uF, d)
            info.update(fallback=True, N=N, r_after=self.pod.r, fom_iterations=fi["iterations"])
            return uF, info
        info["fallback"] = False
        return u, info


def squeeze_validation(cases: dict | None = None, *, d_max: float = 1.2e-3, n_steps: int = 8, tol: float = 0.05,
                       element_size: float = 0.0015, nz: int = 4, log=print) -> dict:
    """Quasi-static squeeze of the drone finger by a soft object: FOM vs the rigid-face model of the drone vs the
    Galerkin ROM on the rigid-face fields, pure and adaptive (``tol``: accepted relative normal-force error).

    ``tol`` = 5 %: the band in which :meth:`FinRayGripper.servo_step` counts the grip as stalled at the force limit
    (``|N - F_limit| < 0.05 F_limit``), the resolution the gripper control works with. ``d_max`` = 1.2 mm: the
    closure that gives about the 6 N force limit with the parcel (series compliance C_nn + 1/K_n). Cases: name ->
    :class:`SqueezeFoundation`."""
    import time as _t

    fm, model, w = build_finger(0.005, element_size=element_size, nz=nz, cache=False, full=True)
    xc = fm.strip[2]
    A, I2 = fm.info["face_area"], fm.info["face_I2"]
    P = model.mesh.nodes
    free = model.fem.partition.free_dofs
    if cases is None:
        x0, x1 = fm.strip[0], fm.strip[1]
        cases = {"parcel_flat": SqueezeFoundation(2.85e4),
                 "parcel_tilt_1deg": SqueezeFoundation(2.85e4, alpha=np.deg2rad(1.0)),
                 "parcel_half_patch": SqueezeFoundation(2.85e4, patch=(xc, x1)),
                 "stiff_object_flat": SqueezeFoundation(1.0e5)}
    # unit fields of the two normal face patterns on the free DOFs (as build_finger), and their loads
    loads = []
    for k in range(2):
        f = np.zeros((len(P), 3))
        f[:, 1] = -w / A if k == 0 else -w * (P[:, 0] - xc) / I2
        loads.append(f.reshape(-1)[free])
    B2 = np.column_stack(loads)
    U2 = np.column_stack([model.fem._lu.solve(B2[:, k]) for k in range(2)])
    out = {"finger": {"n_dof": int(model.mesh.n_dofs), "C": fm.C.tolist(), "tol": tol, "d_max": d_max}, "cases": {}}
    for name, found in cases.items():
        fom = FingerSqueezeFOM(model, w, xc, found)
        t0 = _t.perf_counter()
        bound = SqueezeErrorBound(fom)
        t_bound = _t.perf_counter() - t0
        rigid = RigidFaceSqueeze(fm, fom)
        roms = {"galerkin": AdaptiveSqueezeROM(fom, bound, U2, tol=tol, adaptive=False),
                "adaptive": AdaptiveSqueezeROM(fom, bound, U2, tol=tol, adaptive=True)}
        rows = []
        act = None
        for s in range(1, n_steps + 1):
            d = d_max * s / n_steps
            t0 = _t.perf_counter()
            uF, fi = fom.solve(d, active=act)
            t_fom = _t.perf_counter() - t0
            act = fi["active"]
            _, N_F, M_F = fom.contact_force(uF, d)
            t0 = _t.perf_counter()
            g, q = rigid.solve(d)
            t_rigid = _t.perf_counter() - t0
            ur = U2 @ g
            br = bound(ur, d, Ku=B2 @ g)
            rig_bound = br["N_bound"] + abs(br["N"] - g[0])
            row = {"d_mm": 1e3 * d, "N_fom": N_F, "fom_iterations": fi["iterations"], "t_fom_s": t_fom,
                   "N_rigid": float(g[0]), "N_rigid_bound": rig_bound, "rigid_energy_bound": br["energy_bound"],
                   "rigid_dual_norm": br["dual_norm"], "t_rigid_s": t_rigid,
                   "rigid_true_energy_error": float(np.sqrt(max((uF - ur) @ (fom.K @ (uF - ur)), 0.0)))}
            for key, rom in roms.items():
                t0 = _t.perf_counter()
                u, info = rom.step(d)
                row[f"t_{key}_s"] = _t.perf_counter() - t0
                eK = float(np.sqrt(max((uF - u) @ (fom.K @ (uF - u)), 0.0)))
                row.update({f"N_{key}": info["N"], f"N_{key}_bound": info["N_bound"], f"{key}_fallback": info["fallback"],
                            f"{key}_r": info["r"], f"{key}_energy_bound": info["energy_bound"],
                            f"{key}_true_energy_error": eK, f"{key}_t_dual_s": info.get("t_dual_s")})
            rows.append(row)
            log(f"[drone] {name} d={1e3 * d:.2f} mm: N FOM {N_F:.3f}, rigid {g[0]:.3f} (bound {rig_bound:.3f}), "
                f"Galerkin {row['N_galerkin']:.3f} (bound {row['N_galerkin_bound']:.3f}), adaptive {row['N_adaptive']:.3f} "
                f"(fallback {row['adaptive_fallback']}, r {row['adaptive_r']}), FOM {fi['iterations']} it {t_fom:.2f} s")
        out["cases"][name] = {"K_n": found.K_n, "alpha": found.alpha, "patch": found.patch, "rows": rows,
                              "n_fom_adaptive": roms["adaptive"].n_fom, "r_end": roms["adaptive"].pod.r,
                              "bound_build_s": t_bound, "sigma_I": bound.sigma_I, "sigma_D": bound.sigma_D,
                              "mu": bound.mu, "z_K": bound.z_K}
    return out
