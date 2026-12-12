"""The deep-water inspection scene of the BlueROV2 Heavy (examples/o_rov/rov.py).

Site (NED, metres; origin on the sea surface above the structure): flat sea floor at 250 m depth; on it a subsea production
tree of generic, simple geometry (not a model of a specific real unit: a 3.2 m square guide base 0.5 m high, a 1.3 m square
tree body to 3.0 m above the floor with valve blocks and a 0.25 m flowline leaving along north); the ROV works from a clump
weight hanging 8.5 m above the floor 10 m south-west of the tree (the usual way to run a small ROV in deep water: the long
tether from the ship ends at the clump weight, a short excursion tether of 25 m goes to the vehicle; only the excursion
tether is simulated, the clump weight is fixed). Current: src/rov/current.py (0.30 m/s towards south-west, i.e. from the tree towards the clump weight: the vehicle faces
into it while inspecting and the tether streams away from the structure; with the current towards north-east the tether was
carried over the tree, 0.23 m into it, research.md).

Mission (``mission_path``): descend from the clump weight to 1.8 m above the floor (the guide posts reach 1.3 m), transit to the tree, hold station facing it
2.8 m from its axis, inspect along an arc of 2.8 m radius (heading towards the tree axis) 60 deg to one side at 1.8 m above the
floor, rise 1.0 m (to the upper half of the tree body), inspect along the arc 120 deg back to the other side at the upper level, turn and return to the clump
weight. The arcs keep to the clump weight's
side of the tree so that the tether does not wrap round it (contact of the tether with the structure is not modelled).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .control import Controller, Gains, Path, Segment
from .current import Current
from .fossen import ROVParams, quat_to_euler
from .sim import ROVSim
from .tether import Tether, TetherParams
from .thrusters import PropellerBank, T200Table, ThrusterBank, heavy_layout

SEABED_Z = 250.0
TREE_XY = np.array([0.0, 0.0])
CLUMP = np.array([-7.0, -7.0, 241.5])
START = np.array([-6.0, -6.0, 243.5])
BATTERY_V = 14.8          # Blue Robotics 4S lithium-ion battery, nominal [V]


def tree_parts():
    """Boxes (centre NED, half extents) and cylinders (centre, radius, half length, axis) of the generic tree, for the drawing."""
    zb = SEABED_Z
    boxes = [((0.0, 0.0, zb - 0.25), (1.6, 1.6, 0.25)),            # guide base / mudmat
             ((0.0, 0.0, zb - 1.75), (0.65, 0.65, 1.25)),           # tree body
             ((0.0, 0.0, zb - 3.05), (0.45, 0.45, 0.05)),           # cap
             ((0.0, -0.95, zb - 1.6), (0.3, 0.3, 0.35)),             # valve block west
             ((0.95, 0.0, zb - 1.2), (0.3, 0.3, 0.3)),               # valve block north (wing valve)
             ((-0.95, 0.0, zb - 2.2), (0.25, 0.25, 0.25))]           # choke module south
    cylinders = [((0.0, 0.0, zb - 3.25), 0.18, 0.15, 2),             # running tool interface
                 ((4.4, 0.0, zb - 0.95), 0.125, 3.4, 0),             # flowline jumper north, horizontal
                 ((7.8, 0.0, zb - 0.55), 0.125, 0.40, 2),            # vertical leg down to the seabed
                 ((-1.45, -1.45, zb - 0.9), 0.08, 0.4, 2), ((1.45, -1.45, zb - 0.9), 0.08, 0.4, 2),
                 ((-1.45, 1.45, zb - 0.9), 0.08, 0.4, 2), ((1.45, 1.45, zb - 0.9), 0.08, 0.4, 2)]   # guide posts
    return boxes, cylinders


def mission_path(r_arc=2.8, z_low=248.2, z_high=247.2, v_tr=0.5, v_arc=0.3, half_arc_deg=60.0):
    c = TREE_XY
    a_mid = math.radians(225.0)                    # facing the clump weight (south-west)
    a0, a1 = a_mid - math.radians(half_arc_deg), a_mid + math.radians(half_arc_deg)
    hold_pt = np.array([c[0] + r_arc * math.cos(a_mid), c[1] + r_arc * math.sin(a_mid), z_low])
    psi_face = lambda a: math.atan2(-math.sin(a), -math.cos(a))  # noqa: E731  heading towards the centre from angle a
    psi_start = math.atan2(hold_pt[1] - START[1], hold_pt[0] - START[0])
    above = np.array([START[0], START[1], z_low])
    T = lambda L, v: max(6.0, 1.875 * L / v)        # noqa: E731  min-jerk duration for a peak speed v
    segs = [Segment("line", T(z_low - START[2], v_tr), "Descend", p0=START.copy(), p1=above, psi0=psi_start, psi1=psi_start),
            Segment("line", T(np.linalg.norm(hold_pt - above), v_tr), "Transit", p0=above, p1=hold_pt, psi0=psi_start, psi1=psi_face(a_mid)),
            Segment("hold", 10.0, "Hold station", p0=hold_pt, p1=hold_pt, psi0=psi_face(a_mid), psi1=psi_face(a_mid)),
            Segment("arc", T(r_arc * (a_mid - a0), v_arc), "Inspect", centre=c, radius=r_arc, a0=a_mid, a1=a0, z0=z_low, z1=z_low, face_centre=True)]
    p_a0 = lambda z: np.array([c[0] + r_arc * math.cos(a0), c[1] + r_arc * math.sin(a0), z])  # noqa: E731
    segs.append(Segment("line", T(z_low - z_high, 0.25), "Inspect", p0=p_a0(z_low), p1=p_a0(z_high), psi0=psi_face(a0), psi1=psi_face(a0)))
    segs.append(Segment("arc", T(r_arc * (a1 - a0), v_arc), "Inspect", centre=c, radius=r_arc, a0=a0, a1=a1, z0=z_high, z1=z_high, face_centre=True))
    end_arc = np.array([c[0] + r_arc * math.cos(a1), c[1] + r_arc * math.sin(a1), z_high])
    psi_back = math.atan2(START[1] - end_arc[1], START[0] - end_arc[0])
    segs.append(Segment("hold", 6.0, "Return", p0=end_arc, p1=end_arc, psi0=psi_face(a1), psi1=psi_back))
    segs.append(Segment("line", T(np.linalg.norm(START - end_arc), v_tr), "Return", p0=end_arc, p1=START.copy(), psi0=psi_back, psi1=psi_back))
    segs.append(Segment("hold", 6.0, "Hold station", p0=START.copy(), p1=START.copy(), psi0=psi_back, psi1=psi_back))
    return Path(segs)


@dataclass
class SceneSettings:
    dt: float = 1.0 / 120.0
    fps: float = 30.0
    tether: bool = True
    tether_len: float = 25.0
    spinup: float = 60.0          # [s] tether settling with the vehicle held at the start (not recorded)
    current_speed: float = 0.30
    current_heading: float = 225.0
    seed: int = 7
    propulsion: str = "propeller"   # "propeller": T200 motor + propeller at speed (src/marine/propeller.py); "bollard": the previous model


class InspectionScene:
    def __init__(self, P: ROVParams, s: SceneSettings = SceneSettings()):
        self.s = s
        self.P = P
        lay = heavy_layout("cad")
        if s.propulsion == "propeller":
            self.bank = PropellerBank(lay, BATTERY_V, rho=P.rho)
            fmin, fmax = self.bank.f_min[0], self.bank.f_max[0]
        else:
            table = T200Table()
            fmin, fmax = table.limits(BATTERY_V)
            self.bank = ThrusterBank(lay, fmin, fmax)
        self.f_lim = (float(fmin), float(fmax))
        self.current = Current(speed=s.current_speed, heading_deg=s.current_heading, seed=s.seed)
        self.path = mission_path()
        p0, v0, a0, psi0, r0 = self.path.ref(0.0)
        teth = None
        if s.tether:
            teth = Tether(TetherParams(length=s.tether_len), anchor=CLUMP, end=p0, sag=4.0)
        self.sim = ROVSim(P, self.bank, current=self.current, tether=teth, dt=s.dt, p0=p0, euler0=(0.0, 0.0, psi0))
        self.ctrl = Controller(P, self.bank.T, np.full(8, fmin), np.full(8, fmax), Gains())
        self.t = 0.0
        self.tau = np.zeros(6)
        if teth is not None and s.spinup > 0:
            self._spinup()

    def _spinup(self):
        """Let the tether settle in the current with the vehicle held at its start pose (the tether's initial shape is a guess)."""
        teth = self.sim.tether
        p = self.sim.attach_point()
        n = int(self.s.spinup / self.s.dt)
        for k in range(n):
            teth.step(self.s.dt, p, p, self.current, -self.s.spinup + k * self.s.dt)
        self.sim.F_tether = teth.F_end.copy()

    def step(self):
        sim = self.sim
        ref = self.path.ref(self.t)
        f, tau = self.ctrl(self.s.dt, sim.veh.p, sim.veh.q, sim.veh.nu, ref)
        self.tau = tau
        sim.step(f)
        self.t = sim.t
        return ref

    def phase(self):
        return self.path.phase(self.t)

    def frame_state(self):
        sim = self.sim
        d = {"p": sim.veh.p.astype(np.float32), "q": sim.veh.q.astype(np.float32), "nu": sim.veh.nu.astype(np.float32),
             "thrust": sim.thrust.astype(np.float32), "F_tether": sim.F_tether.astype(np.float32)}
        prop = getattr(self.bank, "prop", None)
        if prop is not None:
            d["rpm"] = prop.rpm.astype(np.float32)
            d["prop_angle"] = prop.angle.astype(np.float32)
        if sim.tether is not None:
            d["tether"] = sim.tether.x.astype(np.float32)
        vc, _ = self.current(self.t)
        d["current"] = vc.astype(np.float32)
        return d


def tree_sdf(P: np.ndarray) -> np.ndarray:
    """Signed distance [m] of points P (n, 3) (NED) to the drawn structure (boxes and cylinders of ``tree_parts``) and to the sea
    floor; negative inside. Used to check that the vehicle and the tether stay clear (contact is not modelled)."""
    P = np.atleast_2d(np.asarray(P, float))
    boxes, cyls = tree_parts()
    d = SEABED_Z - P[:, 2]
    for c, h in boxes:
        q = np.abs(P - np.asarray(c)) - np.asarray(h)
        db = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
        d = np.minimum(d, db)
    for c, r, hl, ax in cyls:
        x = P - np.asarray(c)
        a = x[:, ax]
        rad = np.linalg.norm(np.delete(x, ax, axis=1), axis=1)
        q = np.stack([rad - r, np.abs(a) - hl], 1)
        dc = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
        d = np.minimum(d, dc)
    return d
