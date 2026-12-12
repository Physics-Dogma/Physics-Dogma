"""Real-time 6-DoF flight dynamics of the PX4 vehicles: the rotor and airframe models of :mod:`src.aero` on a
rigid body with ground contact.

State: position ``p`` and velocity ``v`` of the base_link origin in the world (z up), attitude quaternion ``q``
(body FLU -> world, scalar first), body rates ``w`` (body frame) and the rotor speeds of the motor bank.
The centre of mass is the base_link origin (both PX4 models put the inertial pose there).

Forces and moments per step, all in the body frame about the base_link origin (:mod:`src.aero.frames`):

* rotors: BEMT tables (:func:`src.aero.propeller.px4_rotor_table`) at each rotor's inflow (body velocity and
  rates at the hub, :meth:`RotorMount.air_velocity`), turned into the body frame with the moment arm;
* rotor inertia: reaction to speed changes and gyroscopic moment (:class:`src.aero.motor.MotorBank`);
* airframe: LBM / vortex-lattice tables (:mod:`src.aero.airframe`) at the body's velocity relative to the air
  and its rates (RC Cessna: with the control deflections);
* rotor wake on the airframe (x500): the frame parts under each disk get the slipstream of momentum theory,
  ``F = -1/2 rho (k_w v_i)^2 C_D A_under`` along the rotor axis, ``v_i`` the induced velocity of the thrust and
  axial inflow, ``k_w = 1.5`` (the wake half way to its far value ``2 v_i`` at the frame, 6 cm below the
  rotors), ``C_D = 1.2``, ``A_under`` the frame's top-view area inside the disk (from the visual mesh);
  1.2 to 1.8 % of the thrust in hover (the controller raises the rotor thrusts by it);
* gravity;
* ground contact: penalty spring-damper with Coulomb friction on contact points of the PX4 collision shapes
  (box corners, wheel rims) against the world's static collision boxes (floor, table top).

Integration: semi-implicit Euler at ``dt`` (default 1 ms): rates and velocity first, then position and the
attitude by the exact quaternion exponential of the new rates. The motors use their exact first-order step.

External loads (optional, :meth:`FlightVehicle.step`): a world-frame force and moment about the base_link origin,
added to the others (a payload held in a gripper, :mod:`src.aero.delivery_scene`).

Not included: rotor-rotor interaction, ground effect, vortex ring state, dynamic stall, the RC Cessna's
slipstream over its tail, contact with the robot (only the static boxes).
"""

from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from .frames import VEHICLE_SDF, rotor_mounts
from .motor import MotorBank, px4_motor_params
from .wind_tunnel import PX4_MODELS, _pose

G = 9.80665
RHO = 1.225
WAKE_FACTOR = 1.5
WAKE_CD = 1.2

#: rotor spin inertia [kg m^2]: x500 from the SDF rotor link; rc_cessna from the propeller mesh (the SDF value
#: 1.7e-4 has a radius of gyration larger than the tip radius, see src/aero/motor.py)
ROTOR_INERTIA = {"x500": 2.65e-5, "rc_cessna": 1.24e-5}


# ------------------------------------------------------------------ quaternions
def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_exp(w: np.ndarray, dt: float) -> np.ndarray:
    """Quaternion of the rotation by ``w dt`` (body rates over a step)."""
    th = float(np.linalg.norm(w)) * dt
    if th < 1e-12:
        return np.array([1.0, 0.5 * w[0] * dt, 0.5 * w[1] * dt, 0.5 * w[2] * dt])
    a = w / np.linalg.norm(w)
    s = math.sin(0.5 * th)
    return np.array([math.cos(0.5 * th), a[0] * s, a[1] * s, a[2] * s])


# ------------------------------------------------------------------ contact
@dataclass
class StaticBox:
    """Axis-aligned static collision box of the world (min and max corners) [m]."""

    lo: np.ndarray
    hi: np.ndarray


def scene_boxes(floor_z: float = -0.75, table_center=(0.30, 0.0, -0.02), table_size=(1.0, 0.8, 0.04)) -> list:
    """The floor (a large slab) and the table top of the Panda scene (``PandaSceneLayout`` defaults)."""
    c, s = np.asarray(table_center, float), np.asarray(table_size, float)
    return [StaticBox(np.array([-50.0, -50.0, floor_z - 1.0]), np.array([50.0, 50.0, floor_z])),
            StaticBox(c - 0.5 * s, c + 0.5 * s)]


def contact_points(vehicle: str) -> np.ndarray:
    """Contact points (body frame) of a vehicle's collision shapes: the corners of every box of the airframe
    links (rotor blades left out) and 8 points on the rim of every wheel cylinder."""
    sdf = PX4_MODELS / VEHICLE_SDF[vehicle][0]
    model = ET.parse(sdf).getroot().find("model")
    joints = {j.get("name"): j for j in model.findall("joint")}
    pts = []
    for link in model.findall("link"):
        if link.get("name").startswith("rotor"):
            continue
        lpe = link.find("pose")
        if lpe is not None and lpe.get("relative_to") in joints:
            lp, lR = _pose(joints[lpe.get("relative_to")].find("pose"))
        else:
            lp, lR = _pose(lpe)
        for col in link.findall("collision"):
            cp, cR = _pose(col.find("pose"))
            g = col.find("geometry")
            if g.find("box") is not None:
                s = np.array([float(t) for t in g.find("box").find("size").text.split()])
                loc = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * 0.5 * s
            elif g.find("cylinder") is not None:
                r = float(g.find("cylinder").find("radius").text)
                a = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
                loc = np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros_like(a)])
            else:
                continue
            pts.append((lR @ (cR @ loc.T + cp[:, None]) + lp[:, None]).T)
    return np.concatenate(pts)


# ------------------------------------------------------------------ vehicle
@dataclass
class FlightState:
    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    w: np.ndarray

    @property
    def R(self) -> np.ndarray:
        return quat_to_matrix(self.q)

    def T(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.p
        return T


@dataclass
class Controls:
    """Inputs of a step: rotor speed commands [rad/s] and, for the RC Cessna, deflections [rad]."""

    rotor_speed: np.ndarray
    aileron: float = 0.0
    elevator: float = 0.0
    rudder: float = 0.0
    flap: float = 0.0


@dataclass
class StepInfo:
    F_rotor: np.ndarray = field(default_factory=lambda: np.zeros(3))
    M_rotor: np.ndarray = field(default_factory=lambda: np.zeros(3))
    F_air: np.ndarray = field(default_factory=lambda: np.zeros(3))
    M_air: np.ndarray = field(default_factory=lambda: np.zeros(3))
    F_wake: np.ndarray = field(default_factory=lambda: np.zeros(3))
    F_contact: np.ndarray = field(default_factory=lambda: np.zeros(3))
    thrust: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_contacts: int = 0


class FlightVehicle:
    """One PX4 vehicle (``"x500"``, ``"rc_cessna"``) with its rotor, motor and airframe models."""

    def __init__(self, vehicle: str, *, dt: float = 1e-3, boxes: list | None = None, rho: float = RHO,
                 contact_stiffness: float = 4000.0, contact_mu: float = 0.6) -> None:
        from .airframe import RcCessnaAirframe, X500Airframe
        from .propeller import VEHICLE_PROPELLERS, px4_rotor_table

        self.vehicle = vehicle
        self.dt = float(dt)
        self.rho = float(rho)
        model = ET.parse(PX4_MODELS / VEHICLE_SDF[vehicle][0]).getroot().find("model")
        mass, inertia = 0.0, None
        for link in model.findall("link"):
            i = link.find("inertial")
            if i is None:
                continue
            m = float(i.find("mass").text)
            mass += m
            if link.get("name") == "base_link":
                I = {c.tag: float(c.text) for c in i.find("inertia")}
                inertia = np.array([[I.get("ixx", 0), I.get("ixy", 0), I.get("ixz", 0)],
                                    [I.get("ixy", 0), I.get("iyy", 0), I.get("iyz", 0)],
                                    [I.get("ixz", 0), I.get("iyz", 0), I.get("izz", 0)]])
        self.mass = mass
        self.I = inertia
        self.I_inv = np.linalg.inv(inertia)
        self.mounts = rotor_mounts(vehicle)
        self.table = px4_rotor_table(VEHICLE_PROPELLERS[vehicle] + "_ccw")
        self.ccw = np.array([m.direction == "ccw" for m in self.mounts])
        self.motors = MotorBank(px4_motor_params(PX4_MODELS / VEHICLE_SDF[vehicle][1]),
                                [m.axis for m in self.mounts], ROTOR_INERTIA[vehicle])
        self.airframe = X500Airframe(rho=rho) if vehicle == "x500" else RcCessnaAirframe(rho=rho)
        self.points = contact_points(vehicle)
        self.boxes = scene_boxes() if boxes is None else boxes
        n_ground = max(4, len(self.points) // 4)
        self.k_contact = float(contact_stiffness)
        self.c_contact = 2.0 * math.sqrt(self.k_contact * self.mass / n_ground)
        self.mu = float(contact_mu)
        self.wake_area = self._wake_areas() if vehicle == "x500" else np.zeros(len(self.mounts))
        # hover download fraction of each rotor's thrust on the frame (momentum theory, see the module docstring)
        self.wake_fraction = WAKE_FACTOR**2 * WAKE_CD * self.wake_area / (4.0 * self.table.area)
        F, _ = self.table.forces(np.array([400.0]), np.zeros((1, 3)))
        self.k_thrust = float(F[0, 2]) / 400.0**2  # static thrust = k w^2 (hover allocation)
        Fq = self.table.forces(np.array([400.0]), np.zeros((1, 3)))[1]
        self.k_torque = float(abs(Fq[0, 2])) / 400.0**2
        self.state = FlightState(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3))
        self.info = StepInfo()
        self.t = 0.0

    # ------------------------------------------------------------ setup helpers
    def _wake_areas(self) -> np.ndarray:
        """Top-view area of the airframe inside each rotor disk [m^2] (2 mm raster of the visual mesh)."""
        from .visual import load_vehicle_visual

        V = load_vehicle_visual(self.vehicle).parts[0].vertices
        R_tip = self.table.radius
        out = []
        h = 0.002
        for m in self.mounts:
            sel = V[np.linalg.norm(V[:, :2] - m.p[:2], axis=1) < R_tip]
            if len(sel) == 0:
                out.append(0.0)
                continue
            ij = np.unique(np.floor(sel[:, :2] / h).astype(np.int64), axis=0)
            out.append(len(ij) * h * h)
        return np.array(out)

    def place(self, p, R=None, v=None, w=None) -> None:
        self.state = FlightState(np.asarray(p, float).copy(), np.zeros(3) if v is None else np.asarray(v, float).copy(),
                                 matrix_to_quat(np.eye(3) if R is None else np.asarray(R, float)),
                                 np.zeros(3) if w is None else np.asarray(w, float).copy())

    @property
    def rest_height(self) -> float:
        """Height of the base_link above the ground when resting on the contact points."""
        return -float(self.points[:, 2].min())

    # ------------------------------------------------------------ forces
    def _contact(self, R: np.ndarray, p: np.ndarray, v: np.ndarray, w_world: np.ndarray):
        X = p + self.points @ R.T
        F = np.zeros(3)
        M = np.zeros(3)
        n = 0
        for b in self.boxes:
            inside = np.all((X[:, :2] >= b.lo[:2]) & (X[:, :2] <= b.hi[:2]), axis=1) & (X[:, 2] < b.hi[2]) & \
                (X[:, 2] > b.hi[2] - 0.1)
            for i in np.flatnonzero(inside):
                r = X[i] - p
                vel = v + np.cross(w_world, r)
                d = b.hi[2] - X[i, 2]
                fn = max(self.k_contact * d - self.c_contact * vel[2], 0.0)
                vt = np.array([vel[0], vel[1], 0.0])
                s = np.linalg.norm(vt)
                ft = -min(self.mu * fn, self.c_contact * 4.0 * s) * vt / s if s > 1e-9 else np.zeros(3)
                f = np.array([0.0, 0.0, fn]) + ft
                F += f
                M += np.cross(r, f)
                n += 1
        return F, M, n

    def _rotors(self, v_b: np.ndarray, w: np.ndarray):
        F = np.zeros(3)
        M = np.zeros(3)
        Fw = np.zeros(3)
        om = self.motors.omega
        thrust = np.zeros(len(self.mounts))
        for sel, direction in ((self.ccw, "ccw"), (~self.ccw, "cw")):
            idx = np.flatnonzero(sel)
            if idx.size == 0:
                continue
            va = np.array([self.mounts[i].air_velocity(v_b, w) for i in idx])
            fr, mr = self.table.forces(om[idx], va, rho=self.rho, direction=direction)
            for k, i in enumerate(idx):
                fb, mb = self.mounts[i].to_body(fr[k], mr[k])
                F += fb
                M += mb
                T = fr[k, 2]
                thrust[i] = T
                if self.wake_area[i] > 0.0 and T > 0.0:
                    A = self.table.area
                    vax = -va[k, 2]  # climb speed along the axis
                    vi = -0.5 * vax + math.sqrt(0.25 * vax * vax + T / (2.0 * self.rho * A)) if vax >= 0 else \
                        math.sqrt(T / (2.0 * self.rho * A))
                    f = -0.5 * self.rho * (WAKE_FACTOR * vi) ** 2 * WAKE_CD * self.wake_area[i] * self.mounts[i].axis
                    Fw += f
                    M += np.cross(self.mounts[i].p, f)
        return F + Fw, M, Fw, thrust

    # ------------------------------------------------------------ step
    def step(self, ctrl: Controls, wind=(0.0, 0.0, 0.0), f_ext=None, m_ext=None) -> None:
        """One step of ``dt``. ``f_ext``, ``m_ext``: optional external force [N] and moment [N m] in the world
        frame, the moment about the base_link origin (e.g. a payload's contact forces); added to the other loads."""
        dt = self.dt
        s = self.state
        R = s.R
        self.motors.step(ctrl.rotor_speed, dt)
        v_b = R.T @ (s.v - np.asarray(wind, float))  # body velocity relative to the air
        Fr, Mr, Fw, thrust = self._rotors(v_b, s.w)
        Mr = Mr + self.motors.airframe_moment(s.w)
        if self.vehicle == "x500":
            Fa, Ma = self.airframe.wrench(v_b, s.w)
        else:
            Fa, Ma = self.airframe.wrench(v_b, s.w, aileron=ctrl.aileron, elevator=ctrl.elevator, rudder=ctrl.rudder,
                                          flap=ctrl.flap)
        Fc, Mc, nc = self._contact(R, s.p, s.v, R @ s.w)
        F_world = R @ (Fr + Fa) + Fc + np.array([0.0, 0.0, -G * self.mass])
        M_body = Mr + Ma + R.T @ Mc
        if f_ext is not None:
            F_world = F_world + np.asarray(f_ext, float)
        if m_ext is not None:
            M_body = M_body + R.T @ np.asarray(m_ext, float)
        # semi-implicit Euler: rates and velocity, then attitude and position
        s.w = s.w + dt * (self.I_inv @ (M_body - np.cross(s.w, self.I @ s.w)))
        s.v = s.v + dt * F_world / self.mass
        s.p = s.p + dt * s.v
        q = quat_mul(s.q, quat_exp(s.w, dt))
        s.q = q / np.linalg.norm(q)
        self.t += dt
        self.info = StepInfo(Fr, Mr, Fa, Ma, Fw, Fc, thrust, nc)


def realtime_factor(vehicle: FlightVehicle, ctrl: Controls, seconds: float = 2.0) -> float:
    """Simulated time per wall time of plain steps (physics only)."""
    n = int(seconds / vehicle.dt)
    t0 = time.perf_counter()
    for _ in range(n):
        vehicle.step(ctrl)
    return n * vehicle.dt / (time.perf_counter() - t0)
