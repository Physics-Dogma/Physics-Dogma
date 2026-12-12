"""Motor and rotor dynamics for the PX4 vehicles: first-order speed response, reaction torque on the airframe,
rotor angular momentum (gyroscopic moments) and the rotor inertia estimated from the propeller mesh.

Speed response
--------------
As the PX4 / Gazebo ``MulticopterMotorModel`` (``motorType velocity``), each motor follows its commanded
rotation speed with a first-order lag whose time constant depends on the direction of the change,

    d omega / dt = (omega_cmd - omega) / tau,   tau = timeConstantUp if omega_cmd > omega else timeConstantDown,

integrated exactly over a step (``omega_cmd + (omega - omega_cmd) exp(-dt / tau)``), so any time step is
stable. The command is either a speed [rad/s] or a throttle ``u`` in [0, 1] mapped linearly to
``u * maxRotVelocity`` (PX4 SITL sends motor speeds in rad/s scaled this way). The command is clipped to
``[0, maxRotVelocity]``.

Moments on the airframe
-----------------------
The motor applies the torque ``tau_m`` to the rotor, ``I_r d omega / dt = tau_m - Q`` with ``Q`` the
aerodynamic drag torque (``src.aero.propeller``), and ``-tau_m`` to the airframe. If the airframe and its
rotors are integrated as one rigid body, the motor torques are internal and the rotors enter through
their angular momentum ``h_i = I_r omega_i s_i`` (``s_i`` the unit spin vector, the rotor axis times +1
for ccw and -1 for cw rotation): the body equation becomes

    I_b dw/dt + w x (I_b w) = M_aero - sum_i (dh_i/dt + w x h_i),

where ``M_aero`` includes each propeller's moment (its drag torque ``-Q s_i`` and hub moments, applied
at the hub). ``MotorBank.airframe_moment`` returns ``-sum_i (dh_i/dt + w x h_i)``: the speed-change
reaction (yaw from spinning motors up or down) and the gyroscopic moment. The rotor's own inertia
about axes other than its spin axis is assumed part of the airframe inertia.

Rotor inertia
-------------
``rotor_mass_properties`` slices the propeller mesh normal to the blade span at many stations; each
closed section outline gives its area and second moments (polygon formulas), integrated along the span
into the volume, the mass for a stated material density and the moments of inertia about the hub.
Assumed densities (stated, not measured): 1400 kg/m^3 (glass-fibre-reinforced nylon, typical of APC and
generic moulded props; carbon-fibre composite props are 1500 to 1600 kg/m^3).

``Px4MotorModel`` reproduces the PX4 / Gazebo force model (thrust ``k omega^2``, drag torque
``momentConstant * thrust``, in-plane drag ``-|omega| rotorDragCoefficient v_perp`` and rolling moment
``-|omega| rollingMomentCoefficient v_perp``) as the baseline the BEMT is compared with.

References: PX4-gazebo-models (BSD-3), gz-sim ``MulticopterMotorModel`` (Apache-2.0); rigid body with
internal rotors: e.g. Mahony, Kumar and Corke (2012), IEEE Robotics and Automation Magazine 19(3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROP_DENSITY = 1400.0  # kg/m^3, glass-fibre-reinforced nylon (assumed)


# --------------------------------------------------------------------------------------------------------
# Parameters (from the PX4 SDF motor plugins)
# --------------------------------------------------------------------------------------------------------

@dataclass
class MotorParams:
    """One motor of a PX4 model (``gz::sim::systems::MulticopterMotorModel`` plugin parameters)."""

    time_constant_up: float = 0.0125
    time_constant_down: float = 0.025
    max_rot_velocity: float = 1000.0
    motor_constant: float = 8.54858e-06
    moment_constant: float = 0.016
    rotor_drag_coefficient: float = 8.06428e-05
    rolling_moment_coefficient: float = 1e-06
    direction: str = "ccw"
    joint: str = ""
    link: str = ""

    @property
    def sign(self) -> float:
        return 1.0 if self.direction == "ccw" else -1.0


def px4_motor_params(sdf_path) -> list[MotorParams]:
    """All ``MulticopterMotorModel`` plugins of a PX4 ``model.sdf``, in file order."""
    text = Path(sdf_path).read_text()
    out = []
    for block in re.findall(r"<plugin[^>]*MulticopterMotorModel[^>]*>(.*?)</plugin>", text, re.S):
        def get(tag, default=None, cast=float):
            m = re.search(rf"<{tag}>\s*([^<]+?)\s*</{tag}>", block)
            return cast(m.group(1)) if m else default
        out.append(MotorParams(get("timeConstantUp", 0.0125), get("timeConstantDown", 0.025),
                               get("maxRotVelocity", 1000.0), get("motorConstant", 8.54858e-06),
                               get("momentConstant", 0.016), get("rotorDragCoefficient", 0.0),
                               get("rollingMomentCoefficient", 0.0), get("turningDirection", "ccw", str),
                               get("jointName", "", str), get("linkName", "", str)))
    return out


# --------------------------------------------------------------------------------------------------------
# Speed dynamics and moments
# --------------------------------------------------------------------------------------------------------

class MotorBank:
    """First-order speed dynamics of ``N`` motors and the rotor moments on the airframe (module docstring).

    Args:
        params: one ``MotorParams`` per motor.
        axes: (N, 3) rotor axes (thrust direction) in the body frame.
        rotor_inertia: (N,) or scalar rotor moment of inertia about its spin axis [kg m^2].
        omega0: initial rotation speeds [rad/s].
    """

    def __init__(self, params: list[MotorParams], axes, rotor_inertia, omega0=0.0):
        self.params = list(params)
        n = len(self.params)
        self.axes = np.asarray(axes, np.float64).reshape(n, 3)
        self.axes = self.axes / np.linalg.norm(self.axes, axis=1, keepdims=True)
        self.inertia = np.broadcast_to(np.asarray(rotor_inertia, np.float64), (n,)).copy()
        self.tau_up = np.array([p.time_constant_up for p in self.params])
        self.tau_down = np.array([p.time_constant_down for p in self.params])
        self.omega_max = np.array([p.max_rot_velocity for p in self.params])
        self.sign = np.array([p.sign for p in self.params])
        self.omega = np.broadcast_to(np.asarray(omega0, np.float64), (n,)).copy()
        self.omega_dot = np.zeros(n)

    @property
    def spin_vectors(self) -> np.ndarray:
        """Unit spin vectors ``s_i`` (rotor axis times +1 ccw / -1 cw), (N, 3)."""
        return self.axes * self.sign[:, None]

    def command_from_throttle(self, throttle) -> np.ndarray:
        """Commanded speeds [rad/s] for throttles in [0, 1] (linear, PX4 SITL convention)."""
        return np.clip(np.asarray(throttle, np.float64), 0.0, 1.0) * self.omega_max

    def step(self, command, dt: float, throttle: bool = False) -> np.ndarray:
        """Advance the speeds by ``dt`` toward ``command`` (speeds [rad/s] or throttles if ``throttle``).

        Exact solution of the first-order lag over the step; sets ``omega`` and the mean ``omega_dot``
        over the step. Returns ``omega``."""
        cmd = self.command_from_throttle(command) if throttle else np.asarray(command, np.float64)
        cmd = np.clip(np.broadcast_to(cmd, self.omega.shape), 0.0, self.omega_max)
        tau = np.where(cmd > self.omega, self.tau_up, self.tau_down)
        new = cmd + (self.omega - cmd) * np.exp(-dt / tau)
        self.omega_dot = (new - self.omega) / dt
        self.omega = new
        return self.omega

    def angular_momentum(self) -> np.ndarray:
        """Rotor angular momenta ``h_i = I_r omega_i s_i`` in the body frame, (N, 3)."""
        return (self.inertia * self.omega)[:, None] * self.spin_vectors

    def airframe_moment(self, body_rate) -> np.ndarray:
        """Moment of the rotors on the airframe, ``-sum_i (dh_i/dt + w x h_i)`` [N m] (body frame).

        The first term is the reaction to speed changes, the second the gyroscopic moment. Add the
        propeller aerodynamic moments separately."""
        w = np.asarray(body_rate, np.float64)
        h = self.angular_momentum()
        hdot = (self.inertia * self.omega_dot)[:, None] * self.spin_vectors
        return -(hdot.sum(0) + np.cross(w, h.sum(0)))

    def shaft_torque(self, aero_torque) -> np.ndarray:
        """Motor torque on each rotor ``tau_m = I_r d omega/dt + Q`` [N m] (magnitude about the spin vector)."""
        return self.inertia * self.omega_dot + np.asarray(aero_torque, np.float64)


@dataclass
class Px4MotorModel:
    """PX4 / Gazebo ``MulticopterMotorModel`` forces (baseline; module docstring), rotor frame (+z axis)."""

    params: MotorParams

    def forces(self, omega, v_air):
        """Force and moment on the rotor for speeds ``omega`` (P,) and air velocity relative to the hub
        ``v_air`` (P, 3) in the rotor frame, as in gz-sim (``v_perp``: in-plane velocity of the rotor
        relative to the air, ``-v_air`` projected on the disk plane)."""
        p = self.params
        om = np.atleast_1d(np.asarray(omega, np.float64))
        v = np.atleast_2d(np.asarray(v_air, np.float64))
        T = p.motor_constant * om**2
        v_perp = -v.copy()
        v_perp[:, 2] = 0.0
        F = -np.abs(om)[:, None] * p.rotor_drag_coefficient * v_perp
        F[:, 2] += T
        M = -np.abs(om)[:, None] * p.rolling_moment_coefficient * v_perp
        M[:, 2] += -p.sign * p.moment_constant * T
        return F, M


# --------------------------------------------------------------------------------------------------------
# Rotor inertia from the mesh
# --------------------------------------------------------------------------------------------------------

def _polygon_moments(q):
    """Area and second moments ``int x^2 dA``, ``int y^2 dA`` of a closed polygon (k, 2) (absolute)."""
    x0, y0 = q[:-1, 0], q[:-1, 1]
    x1, y1 = q[1:, 0], q[1:, 1]
    cr = x0 * y1 - x1 * y0
    A = 0.5 * cr.sum()
    Ixx = (cr * (x0 * x0 + x0 * x1 + x1 * x1)).sum() / 12.0
    Iyy = (cr * (y0 * y0 + y0 * y1 + y1 * y1)).sum() / 12.0
    s = 1.0 if A >= 0 else -1.0
    return s * A, s * Ixx, s * Iyy


def rotor_mass_properties(path, *, scale: float = 1.0, hub_center=None, axis: int = 2, span_axis: int = 1,
                          density: float = PROP_DENSITY, n_slices: int = 400) -> dict:
    """Volume, mass and moments of inertia of a propeller mesh about its hub (module docstring).

    The mesh is sliced at ``n_slices`` planes normal to ``span_axis`` across its whole extent (hub and
    both blades); closed section outlines are integrated. ``hub_center`` (mesh frame, before scaling)
    defaults to the bounding-box centre; inertia is about axes through it (the axial coordinate about
    the volume centroid). Nested outlines (holes) would be counted as solid.

    Returns ``volume`` [m^3], ``mass`` [kg], ``I_spin`` (about the rotation axis), ``I_span`` (about the
    blade span axis), ``I_chord`` (about the third axis) [kg m^2] and ``density``."""
    import trimesh  # noqa: PLC0415

    m = trimesh.load(str(path), force="mesh")
    v = np.asarray(m.vertices, np.float64) * scale
    m = trimesh.Trimesh(vertices=v, faces=m.faces, process=False)
    m.merge_vertices()
    c = (0.5 * (v.min(0) + v.max(0))) if hub_center is None else np.asarray(hub_center, np.float64) * scale
    other = [i for i in range(3) if i not in (axis, span_axis)][0]
    lo, hi = v[:, span_axis].min(), v[:, span_axis].max()
    edges = np.linspace(lo, hi, n_slices + 1)
    ys = 0.5 * (edges[1:] + edges[:-1])
    dy = edges[1] - edges[0]
    A = np.zeros(n_slices)
    Iu = np.zeros(n_slices)  # int u^2 dA, u along `other` (from the hub)
    Iz = np.zeros(n_slices)  # int z^2 dA, z along the rotation axis (from the mesh origin)
    Sz = np.zeros(n_slices)  # int z dA
    for k, y in enumerate(ys):
        o = c.copy()
        o[span_axis] = y
        nrm = np.zeros(3)
        nrm[span_axis] = 1.0
        sec = m.section(plane_origin=o, plane_normal=nrm)
        if sec is None:
            continue
        for loop in sec.discrete:
            if len(loop) < 4 or np.linalg.norm(loop[0] - loop[-1]) > 1e-9:
                continue
            q = np.column_stack([loop[:, other] - c[other], loop[:, axis]])
            a, iu, iz = _polygon_moments(q)
            A[k] += a
            Iu[k] += iu
            Iz[k] += iz
            x0, z0, x1, z1 = q[:-1, 0], q[:-1, 1], q[1:, 0], q[1:, 1]
            cr = x0 * z1 - x1 * z0
            Sz[k] += np.sign(np.sum(cr)) * np.sum(cr * (z0 + z1)) / 6.0
    yr = ys - c[span_axis]
    V = A.sum() * dy
    zc = Sz.sum() * dy / max(V, 1e-30)
    Izc = Iz.sum() * dy - zc**2 * V
    I_spin = density * (np.sum(yr**2 * A) + Iu.sum()) * dy
    I_span = density * (Iu.sum() * dy + Izc)
    I_chord = density * (np.sum(yr**2 * A) * dy + Izc)
    return {"volume": float(V), "mass": float(density * V), "I_spin": float(I_spin), "I_span": float(I_span),
            "I_chord": float(I_chord), "density": density}
