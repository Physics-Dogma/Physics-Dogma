"""Drone parcel delivery to the Panda: the x500 brings a soft parcel in its Fin Ray gripper, the robot takes it.

A delivery dock in miniature: the PX4 x500 (:class:`~src.aero.dynamics.FlightVehicle`, flown by
:class:`~src.aero.control.X500Controller`) carries a soft parcel in a two-finger Fin Ray gripper under its
belly (:mod:`src.aero.gripper`), flies in to the robot station next to the Panda's table and hovers; the Panda
(rigid fingers, the pads of :mod:`src.grasp.panda_pads`) reaches in under the drone's fingers and squeezes the
parcel's lower part from the sides (force control); the drone's gripper opens, the parcel's weight passes to
the robot, the drone, now lighter, climbs away and leaves; the Panda draws the parcel back towards itself.

Models (all linear):

* parcel: a soft rubber block standing in for a padded parcel, 50 × 60 × 110 mm, E 0.3 MPa, ν 0.45,
  ρ 1000 kg/m³ (330 g); linear T10 FEM (16 575 DOF) with implicit dynamics and penalty contact with Coulomb
  friction (:class:`~src.grasp.fem_dynamic.DynamicFEMObject`), reduced by CMS-POD (six rigid modes, 24
  static + 6 interior modes; :class:`ParcelFEM` adds snapshots of the drone fingers' footprint to the
  default ones of the Panda pads); floating frame for the rigid motion. ``--full`` runs the full model;
* drone fingers: reduced Fin Ray FEM (face compliance, :mod:`src.aero.gripper`), μ = 0.8 against the parcel
  (TPU on rubber), force-limited servo at 6 N per finger;
* Panda pads: rigid, μ = 0.5, grip force 8 N per pad by a PI controller on the jaw gap;
* drone: 6-DoF rigid body at 1 kHz (BEMT rotors, airframe tables, rotor wake on the frame), gripper mass and
  inertia added, the parcel's contact forces on the fingers as an external wrench.

Coupling and time steps: control step 10 ms (scene logic, Panda IK and force control, logging); coupling step
5 ms (parcel FEM step, finger deflection, the parcel's wrench on the drone), 1 ms while the drone and the
robot both hold the parcel; flight step 1 ms. Within a coupling step the drone flies with the parcel's wrench of
the last parcel step, then the parcel steps with the drone's finger faces at the new drone pose and the Panda
pads interpolated over the control step (staggered). The lag on the drone's side acts as a negative damper
``-K τ`` on the drone against the parcel: harmless while the parcel flies with the drone, but once the robot
holds it too, the drone, the parcel and the robot's pads swayed and rolled against each other at 7 to 16 Hz
with a 5 ms coupling step (seen); the 1 ms step during the hand-off removes that. What remains while both hold
the parcel is a slowly growing oscillation at about 8 Hz, the drone's vertical speed ±3 to ±6 mm/s (0.1 mm),
the vertical force shared between drone and robot ±0.5 N, ended by the release about 0.6 s after the robot's
pads touch. It is not the coupling lag (a predictor-corrector on the drone's side, trapezoidal in the wrench,
left it unchanged) and it disappears when only the vertical finger force acts on the drone; most likely the
drone's attitude and rate loops act against the roll stiffness that the robot's grip adds through the parcel,
held 13 cm below the drone's centre (not analysed further). It is left as it is, not damped away.

The payload estimate of the drone's controller (``extra_mass``) comes from the gripper's load cell: the vertical force of the parcel on the fingers over g,
low-pass filtered (30 ms), as a delivery drone would measure it. During the hand-off it is frozen while the
robot squeezes (the load then also depends on how the drone and the robot pull against each other through the
parcel: following it fed back into the thrust and lifted the drone with the parcel against the robot's grip,
seen in a first run) and may only fall while the fingers open.

Before ``t = 0`` (not shown): the parcel is loaded into the gripper with the drone held at its start pose in
the air: the parcel rests on a support, the fingers close at the servo rate until the force limit, the support is
lowered in growing steps until the fingers carry the weight, then removed.

Left out: contact between drone, robot and parcel other than the grasp faces (they are placed so they do not
meet), the rotor downwash on the parcel and the robot, ground effect, the Panda's dynamics (kinematic arm).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import numpy as np

from ..fem.material import LinearElasticMaterial
from ..grasp.fem_dynamic import DynamicFEMObject, _basis_source
from ..grasp.material_scene import ScriptedPanda, smoothstep
from ..grasp.object_physics import PhysicsStepError
from ..grasp.panda_pads import pad_rectangle, plane_face
from .control import X500Controller
from .dynamics import G, FlightVehicle
from .gripper import ROOT_Z, FinRayGripper, build_finger

DRAW_SPIN = 15.0  # [rad/s] largest drawn rotor speed (0.5 rad per frame at 33.3 frames per second: faster rotors alias, the shadows of the blades flicker)
PARCEL_GAP_TOP = 0.005  # [m] parcel top below the finger roots (the contact strip starts there)


@dataclass
class DeliverySettings:
    parcel_size: tuple = (0.05, 0.06, 0.11)       # [m] along the Panda's fingers (x), jaw axis (y), up (z)
    parcel_E: float = 0.3e6                       # [Pa]
    parcel_nu: float = 0.45
    parcel_density: float = 1000.0                # [kg/m^3]
    parcel_mesh: tuple = (6, 8, 12)               # cells per axis
    parcel_beta: float | None = 0.0025            # [s] stiffness-proportional damping of the parcel (rubber, loss
                                                  # factor ω β ≈ 0.14 at 9 Hz); None: the integrator's h / 2
    rom: int | None = 24                          # static CMS-POD modes (None: full model)
    parcel_adaptive: bool = True                  # self-verifying parcel ROM (parcel_adaptive_settings); False: pure ROM
    n_fixed: int = 6                              # interior (fixed-interface) modes
    station: tuple = (0.55, 0.0, 0.235)           # parcel centre at the hand-off [m]
    drone_start: tuple = (1.30, 0.40, 0.90)       # base_link at the start [m]
    pad_offset: float = 0.035                     # Panda pads this far below the parcel centre [m]
    pregrasp_back: float = 0.10                   # Panda pads wait this far back along -x [m]
    finger_force: float = 6.0                     # [N] drone gripper force limit per finger
    finger_mu: float = 0.8
    finger_mesh: float = 0.0015                   # [m] Fin Ray mesh column width
    finger_nz: int = 4
    servo_speed: float = 0.03                     # [m/s] drone gripper slide (gap rate)
    grip_force: float = 8.0                       # [N] Panda pad force target
    pad_mu: float = 0.5
    grip_tol: float = 0.08
    jaw_clearance: float = 0.016                  # [m] Panda pad gap beyond the parcel width while reaching
    dt: float = 0.01                              # control step [s]
    coupling_dt: float = 0.005                    # parcel / finger / wrench step [s]
    handoff_coupling_dt: float = 0.001            # the same while the drone and the robot both hold the parcel [s]
    flight_dt: float = 0.001                      # flight dynamics step [s]
    fly_s: float = 6.0                            # fly in: path to above the station, then down
    hover_s: float = 2.0
    reach_s: float = 1.5
    hold_s: float = 1.4                           # both hold the parcel still this long (counted from the first time the grip force has settled) before the drone lets go
    release_s: float = 2.6                        # release phase: the fingers open (0.8 s), then the drone hovers unloaded until the climb
    climb_s: float = 1.5
    climb_height: float = 0.35
    leave_s: float = 2.5
    leave_to: tuple = (1.5, -0.8, 1.15)
    stow_s: float = 2.0
    stow_by: tuple = (-0.08, 0.0, -0.05)
    end_s: float = 0.5
    load_tau: float = 0.03                        # [s] load-cell low-pass of the payload estimate
    settle_rtol: float = 1e-5                     # Newton tolerance of the parcel's rest state (ParcelFEM.place)
    threads: int | None = None


#: parcel material (linear elastic): a soft rubber block standing in for a padded parcel
def parcel_material(s: DeliverySettings) -> LinearElasticMaterial:
    return LinearElasticMaterial(float(s.parcel_E), float(s.parcel_nu), float(s.parcel_density), "soft rubber")


def min_jerk(p0, p1, T: float, t: float):
    """Position, velocity and acceleration of the minimum-jerk path from ``p0`` to ``p1`` in ``T`` at ``t``."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    x = min(max(t / T, 0.0), 1.0)
    s = 10 * x**3 - 15 * x**4 + 6 * x**5
    ds = (30 * x**2 - 60 * x**3 + 30 * x**4) / T if 0.0 < x < 1.0 else 0.0
    dds = (60 * x - 180 * x**2 + 120 * x**3) / T**2 if 0.0 < x < 1.0 else 0.0
    d = p1 - p0
    return p0 + s * d, ds * d, dds * d


def parcel_adaptive_settings(s: DeliverySettings):
    """Self-verifying parcel ROM (:mod:`src.grasp.adaptive_dynamic`): every parcel step is checked against the full parcel
    FEM and solved again by it when the check fails. Output: the normal forces of the four faces that grip the parcel
    (the drone fingers ``drone_left`` / ``drone_right`` and the Panda pads ``left`` / ``right``). Accepted error 2 % of the
    smaller grip force of the scene (the drone finger force limit, 6 N, below the Panda's 8 N target): both grips are
    force controlled, the Panda's in a band of ``grip_tol`` = 8 % entered at half of it, so a model error of 2 % keeps a
    force the controller reads as inside its band truly inside it (the reason of the default of
    :data:`src.grasp.adaptive_dynamic.FORCE_TOL_REL`)."""
    from ..grasp.adaptive_dynamic import AdaptiveSettings

    return AdaptiveSettings(force_tol_rel=0.02, force_ref=float(min(s.finger_force, s.grip_force)),
                            output_faces=("drone_left", "drone_right", "left", "right"))


class ParcelFEM(DynamicFEMObject):
    """:class:`~src.grasp.fem_dynamic.DynamicFEMObject` box whose CMS-POD snapshots also contain the drone
    fingers' footprint: a ``2 a_x`` wide strip over the top ``strip`` of both jaw-facing sides, pressed flat
    and tilted (both ways), with and without gravity, alone and together with Panda pads on the lower part
    (the default snapshots cover Panda-pad-size pads only).

    Accuracy against the full model (``scripts/mechanics/run_drone_gripper_check.py``: the fingers' faces pushed
    1.6 mm into both sides, the weight taken off a support, then the robot pads pushed in; same prescribed face
    motion for both models): the reduced model is too stiff under the fingers' faces, normal force +17 % with
    24 static + 6 interior modes (the example's default, chosen for real time), +12 % with 40 + 10, +10 % with
    80 + 12 (the error levels off: the penalty contact of the full model indents the surface locally in a way
    the static snapshots do not span); robot pads +14 % / +6 % / +3 %; largest nodal displacement difference
    23 % / 12 % / 12 % of the largest displacement. In the example both grips are force controlled, so the
    error shows as a smaller squeeze depth, not as a larger force. One full-model step costs 35 ms (5 ms step),
    the reduced one 0.9 ms."""

    def __init__(self, *args, finger_patch: tuple = (0.01, 0.065), pad_z: float = -0.035, settle_rtol: float = 1e-5,
                 **kw) -> None:
        self.finger_patch = tuple(float(v) for v in finger_patch)
        self.pad_z = float(pad_z)
        self.settle_rtol = float(settle_rtol)
        super().__init__(*args, **kw)

    def place(self, support, pads, position_xy, R_grasp):
        """As :meth:`DynamicFEMObject.place`, with the quasi-static rest state on the support solved to
        ``settle_rtol`` and the dynamic steps to the default tolerance. The frictionless rest state of this soft
        block on a flat support stalls for some placements already at the smallest gravity increment (the
        residual stays at the size of the load: the contact of the flat bottom flips between equivalent active
        sets), depending only on where the block stands; the placement is then retried shifted sideways by
        0.5 mm (the support is taken away before the run, so this changes nothing that matters)."""
        rtol, it = self.options.rtol, self.options.max_iter
        self.options.rtol, self.options.max_iter = max(rtol, self.settle_rtol), max(it, 30)
        x0, y0 = float(position_xy[0]), float(position_xy[1])
        try:
            for k, (dx, dy) in enumerate(((0.0, 0.0), (5e-4, 0.0), (0.0, 5e-4), (-5e-4, 0.0), (0.0, -5e-4))):
                try:
                    out = super().place(support, pads, (x0 + dx, y0 + dy), R_grasp)
                    self.place_shift = (dx, dy)
                    self._share_with_twin()
                    return out
                except PhysicsStepError:
                    if k == 4:
                        raise
        finally:
            self.options.rtol, self.options.max_iter = rtol, it

    @property
    def dt(self) -> float:
        return self._dt

    @dt.setter
    def dt(self, value: float) -> None:
        """The scene changes the parcel step (5 ms, 1 ms in the hand-off): the full-order twin of the self-verifying ROM
        takes the same step (its fallback solves the ROM's step)."""
        self._dt = float(value)
        ad = getattr(self, "_adaptive", None)
        if ad is not None:
            ad.fom.dt = self._dt

    def _share_with_twin(self) -> None:
        """Self-verifying ROM: the full-order twin and the check use the same penalty arrays as the ROM's contact (the
        scene puts the fingers' compliance into ``eps_n`` / ``eps_t`` of the finger faces after the placement, in place)."""
        ad = getattr(self, "_adaptive", None)
        if ad is None:
            return
        for c in (ad.fom.contact, ad.ind_contact):
            c.eps_n, c.eps_t = self.contact.eps_n, self.contact.eps_t
        ad.fom.dt = self.dt

    def _basis_path(self, R_obj=None):
        p = super()._basis_path(R_obj)
        h = hashlib.sha1((p.name + _basis_source(ParcelFEM._boundary_snapshots) + _basis_source(_side_solver)
                          + repr((self.finger_patch, self.pad_z))).encode())
        return p.with_name(f"parcel_{h.hexdigest()[:16]}.npz")

    def _boundary_snapshots(self, bnd_nodes, G_bb, g_b):
        Fb, Fx = super()._boundary_snapshots(bnd_nodes, G_bb, g_b)
        from ..grasp.fem_object import MESH_TO_GRASP

        R_g = self.R_obj @ MESH_TO_GRASP[self.shape].T
        d = self.X[bnd_nodes] - self.Xc
        c0, c1, c2 = d @ R_g[:, 0], d @ R_g[:, 1], d @ R_g[:, 2]
        solve = _side_solver(self, bnd_nodes, G_bb, g_b, c1, R_g[:, 1])
        ax, strip = self.finger_patch
        top = float(c2.max())
        gap0 = 0.02 * max(self.width, 1e-3)
        finger = (np.abs(c0) <= ax) & (c2 >= top - strip)
        hx, hz = pad_rectangle()["half_xz"]
        pad = (np.abs(c0) <= hx) & (np.abs(c2 - self.pad_z) <= hz)
        out_f, out_x = [Fb], [Fx]
        for depth in (0.25 * gap0, gap0):
            prof = [np.full(c2.size, depth), depth * (c2 - (top - strip)) / strip, depth * (top - c2) / strip]
            for pr in prof:
                for grav, with_pad in ((0.0, False), (1.0, False), (1.0, True)):
                    f = solve([(finger, pr)] + ([(pad, np.full(c2.size, depth))] if with_pad else []), grav)
                    if f is not None:
                        out_f.append(f[:, None])
                        out_x.append([grav])
        return np.concatenate(out_f, axis=1), np.concatenate([np.asarray(x, float) for x in out_x])


def _side_solver(obj, bnd_nodes, G_bb, g_b, c1, ay):
    """Static sticking contact of flat faces pressed into both jaw-facing sides (``±ay``) of the boundary, in
    boundary coordinates (as :meth:`DynamicFEMObject._boundary_snapshots`): ``solve(groups, grav)`` with
    ``groups`` a list of (footprint mask, depth per node), mirrored on both sides; returns the boundary forces."""
    nb = bnd_nodes.size
    R6b = obj.R6.reshape(obj.om.n_nodes, 3, 6)[bnd_nodes]
    Rf_g = obj.R6.T @ obj.f_g
    g_b = g_b.reshape(nb, 3)
    side_p = c1 >= 0.6 * np.abs(c1).max()
    side_m = c1 <= -0.6 * np.abs(c1).max()

    def plane(sel, coord, outward, depth):
        idx = np.flatnonzero(sel)
        gap = coord[idx] - (coord[idx].max() - depth[idx])
        return idx, -gap[:, None] * outward[None, :], outward, gap > 0.0

    def solve(groups, grav):
        planes = []
        for mask, depth in groups:
            planes += [plane(mask & side_p, c1, ay, depth), plane(mask & side_m, -c1, -ay, depth)]
        idx = [p[0] for p in planes]
        ub = [p[1] for p in planes]
        nrm = [np.repeat(p[2][None, :], len(p[0]), axis=0) for p in planes]
        act = [p[3].copy() for p in planes]
        fb = np.zeros((nb, 3))
        for _ in range(12):
            I = np.concatenate([i[a] for i, a in zip(idx, act)])
            if I.size == 0:
                return None
            Ub = np.concatenate([u[a] for u, a in zip(ub, act)])
            dof = (3 * I[:, None] + np.arange(3)).reshape(-1)
            Rp = R6b[I].reshape(-1, 6)
            A = np.block([[G_bb[np.ix_(dof, dof)], Rp], [Rp.T, np.zeros((6, 6))]])
            rhs = np.concatenate([Ub.reshape(-1) - grav * g_b[I].reshape(-1), -grav * Rf_g])
            try:
                sol = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(A, rhs, rcond=1e-12)[0]
            fb[:] = 0.0
            fb[I] = sol[:-6].reshape(-1, 3)
            ub_all = (G_bb @ fb.reshape(-1)).reshape(nb, 3) + grav * g_b + (R6b @ sol[-6:])
            changed = False
            for k, (i, u, nv) in enumerate(zip(idx, ub, nrm)):
                fn = -(fb[i] * nv).sum(1)
                pen = ((ub_all[i] - u) * nv).sum(1) > 1e-12
                new = (act[k] & (fn >= 0.0)) | (~act[k] & pen)
                changed |= bool((new != act[k]).any())
                act[k] = new
            if not changed:
                break
        return fb.reshape(-1).copy()

    return solve


class HandoffPanda(ScriptedPanda):
    """:class:`~src.grasp.material_scene.ScriptedPanda` started from a given joint configuration: a horizontal
    hand at the station's height (pads 0.2 m above the table) is reachable only with the elbow out to the side
    (multi-start damped least squares over the joint limits), which the default start from the ready pose
    does not find."""

    #: elbow towards +y, 0.15 rad from the nearest joint limit, for pads at (0.55, 0, 0.2), fingers along +x
    Q_SEED = np.array([-1.49, -1.42, 1.88, -2.56, -2.75, 2.19, 1.99])

    def __init__(self, p0, R0, *, gap: float, q_seed=None) -> None:
        from ..grasp.panda_pads import PandaPads
        from ..robot.panda import PandaArm

        self.arm = PandaArm()
        self.pads = PandaPads(kin=self.arm.kin)
        self.mid = self.pads.center_in_ee(self.arm.T_hand_ee)
        self.gap = float(gap)
        self.q = self.Q_SEED.copy() if q_seed is None else np.asarray(q_seed, float).copy()

    def move_to(self, p, R, steps: int = 40) -> float:
        """Track to ``(p, R)`` from the current configuration in small steps; returns the position error [m]."""
        from ..grasp.arm import pose_error

        p_now, R_now = self.mid_frame()
        for k in range(1, steps + 1):
            self.track(p_now + (np.asarray(p, float) - p_now) * k / steps, R)
        return float(np.linalg.norm(pose_error(self.arm.fk(self.q), self.ee_pose(p, R))[:3]))


class DroneDeliverySim:
    """The delivery scene (see the module docstring); interface of the material examples (``step``,
    ``build_frame``, ``done``, ``t``, ``phase``, ``dt``, ``success``, ``arrays``, ``describe``)."""

    def __init__(self, settings: DeliverySettings | None = None, progress=None) -> None:
        self.settings = s = settings or DeliverySettings()
        self.dt = float(s.dt)
        self.n_cpl_free = max(1, int(round(s.dt / s.coupling_dt)))
        self.n_cpl_handoff = max(1, int(round(s.dt / s.handoff_coupling_dt)))
        self.n_cpl = self.n_cpl_free
        self.h = self.dt / self.n_cpl
        self.n_fly = max(1, int(round(self.h / s.flight_dt)))
        self.t = 0.0
        self.phase = "fly in"
        self.message = ""
        self.failed = None
        self._report = progress or (lambda stage, frac=None: None)
        L = np.asarray(s.parcel_size, float)
        self.size = L
        self.station = np.asarray(s.station, float)
        # ---- drone and gripper
        from .visual import load_vehicle_visual

        self.visual = load_vehicle_visual("x500")
        self.angles = np.zeros(4)
        self._report("Fin Ray finger (linear FEM)")
        self.finger = build_finger(PARCEL_GAP_TOP, element_size=s.finger_mesh, nz=s.finger_nz)
        from .flight_native import gripper_class, native_flight

        # C++ flight steps and gripper loads (src/aero/flight_native.py) unless the module is not built or
        # RSIM_FLIGHT_NATIVE=0: then the Python FinRayGripper and flight loop (the reference)
        self.gripper = gripper_class()(self.finger, gap_open=L[1] + 0.02, servo_speed=s.servo_speed,
                                       force_limit=s.finger_force, mu=s.finger_mu)
        self.fv = FlightVehicle("x500", dt=self.h / self.n_fly)
        self.drone_mass_bare = float(self.fv.mass)
        self.gripper.attach(self.fv)
        self.ctl = X500Controller(self.fv)
        self.flight_native = native_flight(self.fv, self.ctl)
        #: parcel centre in the body frame (hangs between the fingers, top PARCEL_GAP_TOP below the roots)
        self.parcel_body = np.array([0.0, 0.0, ROOT_Z - PARCEL_GAP_TOP - 0.5 * L[2]])
        self.hover_p = self.station - self.parcel_body
        self.p0 = np.asarray(s.drone_start, float)
        self.fv.place(self.p0)
        # ---- robot
        self.R_grasp = np.eye(3)  # fingers along +x, jaw axis y
        self.gap_open = float(L[1] + s.jaw_clearance)
        pad_station = self.station + np.array([-s.pregrasp_back, 0.0, -s.pad_offset])
        self.robot = HandoffPanda(pad_station, self.R_grasp, gap=self.gap_open)
        err = self.robot.move_to(self.station + np.array([0.0, 0.0, -s.pad_offset]), self.R_grasp, steps=20)
        err = max(err, self.robot.move_to(pad_station, self.R_grasp))
        if err > 1e-4:
            raise RuntimeError(f"Panda start pose not reached (IK error {1e3 * err:.2f} mm)")
        self.q_prev = self.robot.q.copy()
        self.robot_gap_prev = self.robot.gap
        # ---- parcel, loaded into the gripper before t = 0
        self._report("parcel (linear FEM, reduced basis)")
        rom = None if s.rom is None else int(s.rom)
        self.parcel = ParcelFEM("box", parcel_material(s), rom=rom, n_fixed=s.n_fixed, dt=self.h,
                                mesh={"size": [float(v) for v in L], "n": [int(v) for v in s.parcel_mesh]},
                                finger_patch=(0.5 * self.finger.H, self.finger.L - PARCEL_GAP_TOP),
                                pad_z=-float(s.pad_offset), progress=lambda st, fr=None: self._report(st, fr),
                                settle_rtol=s.settle_rtol, beta=s.parcel_beta,
                                adaptive=parcel_adaptive_settings(s) if rom is not None and s.parcel_adaptive else None)
        self.weight = 0.0
        self.log = {k: [] for k in ("t", "phase", "wall_s", "substeps", "drone_p", "drone_ref", "drone_v", "omega",
                                    "omega_hover", "payload_est", "finger_N", "finger_T", "finger_dn", "finger_th",
                                    "finger_slip", "gripper_gap", "robot_gap", "robot_F", "robot_T", "robot_slip",
                                    "parcel_c", "parcel_v", "parcel_body", "deformation", "balance_z", "F_drone",
                                    "F_robot", "finger_q", "solved", "fem_substeps", "fem_newton",
                                    "wall_parcel_s")}
        self._load_parcel()
        self._t_phase = {}
        self._build_timeline()

    # ------------------------------------------------------------ setup
    def _robot_faces(self, q=None, gap=None):
        return self.robot.pads.faces(self.robot.q if q is None else q, self.robot.gap if gap is None else gap)

    def _set_robot_mu(self, faces):
        for f in faces:
            f.mu = self.settings.pad_mu
        return faces

    def _faces(self, T, q=None, gap=None):
        return self.gripper.faces(T) + self._set_robot_mu(self._robot_faces(q, gap))

    def _load_parcel(self) -> None:
        """Parcel into the gripper with the drone held at its start pose (see the module docstring)."""
        s = self.settings
        T = self.fv.state.T()
        c = self.p0 + self.parcel_body
        self.support0 = plane_face([c[0], c[1], c[2] - 0.5 * self.size[2]], [0.0, 0.0, 1.0], mu=0.5, name="support",
                                   half=(0.06, 0.06), band=1e-3, e1=[1.0, 0.0, 0.0])
        self._report("placing the parcel")
        st = self.parcel.place(self.support0, self._faces(T), (c[0], c[1]), np.eye(3))
        self.weight = float(self.parcel.mass) * G
        self.state = st
        self._side_setup()
        g = self.gripper
        c = self.parcel.contact
        for k in (0, 1):  # the finger faces: the finger's compliance as a layer in series with the penalty
            c.eps_n[k], c.eps_t[k] = g.contact_penalty(c.eps_n[k], c.eps_t[k])
        g.close_on(0.5 * self.size[1])
        support = self.support0
        lowered, step_dz, n, n_stall = 0.0, 2e-6, 0, 0
        self._report("loading the parcel into the gripper")
        while True:
            n += 1
            st = self._parcel_step(T, support)
            g.servo_step(self.h, g.grip_force())
            if g.stalled:
                n_stall += 1
            if n_stall > 25:
                if st.forces["support"].normal > 1e-6 * self.weight:
                    lowered += step_dz
                    step_dz = min(2.0 * step_dz, 2e-4)
                    support = self.support0.moved(self.support0.center - [0.0, 0.0, lowered], self.support0.R)
                    if lowered > 0.01:
                        raise RuntimeError("the drone gripper does not hold the parcel (support still loaded)")
                else:
                    break
            if n > 5000:
                raise RuntimeError("loading the parcel did not finish")
        # support out of the way, settle
        self.support_away = self.support0.moved(self.support0.center - [0.0, 0.0, 2.0], self.support0.R)
        for _ in range(int(round(0.3 / self.h))):
            self._parcel_step(T, self.support_away)
        self.load_steps = n
        self.payload_est = max(0.0, self._load_cell()) / G
        self.ctl.extra_mass = self.payload_est
        self._wall_parcel = 0.0
        self._dyn_prev = (self.parcel.dyn_stats["substeps"], self.parcel.dyn_stats["newton"])
        m = self.fv.mass + self.parcel.mass
        w_h = np.sqrt(m * G / 4.0 / self.fv.k_thrust / (1.0 - self.fv.wake_fraction.mean()))
        self.fv.motors.omega[:] = w_h

    def _side_setup(self) -> None:
        """Surface nodes on the jaw-facing sides (centre of pressure of the finger faces) and their basis rows."""
        p = self.parcel
        d = p.X - p.Xc
        side = np.flatnonzero(np.abs(d[:, 1]) >= 0.5 * self.size[1] - 1e-6)
        self._side = side
        if p.reduced:
            dofs = (3 * side[:, None] + np.arange(3)).reshape(-1)
            self._B_side = p.B[dofs]
        else:
            self._B_side = None

    def _side_world(self) -> np.ndarray:
        p = self.parcel
        if self._B_side is not None and self._B_side.shape[1] != p.z.size:  # basis enriched (self-verifying ROM)
            self._side_setup()
        if self._B_side is not None:
            u = (self._B_side @ p.z).reshape(-1, 3)
        else:
            u = p.displacement().reshape(-1, 3)[self._side]
        return p.to_world(p.X[self._side] + u)

    def _cops(self, faces) -> dict:
        """Centre of pressure of each drone finger face: penetration-weighted centroid of the parcel's side
        nodes behind the face (the penalty pressure is proportional to the penetration)."""
        X = self._side_world()
        if hasattr(self.gripper, "cops"):  # NativeFinRayGripper: the same in C++
            return self.gripper.cops(X, faces)
        out = {}
        for side, f in zip((+1, -1), faces[:2]):
            r = X - f.center
            gap = r @ f.R[:, 2]
            a1, a2 = f.half
            s1, s2 = r @ f.R[:, 0], r @ f.R[:, 1]
            w = np.where((gap < 0.0) & (np.abs(s1) <= a1) & (np.abs(s2) <= a2), -gap, 0.0)
            if w.sum() <= 0.0:
                out[side] = None
                continue
            cs1, cs2 = (w * s1).sum() / w.sum(), (w * s2).sum() / w.sum()
            out[side] = f.center + cs1 * f.R[:, 0] + cs2 * f.R[:, 1]
        return out

    def _parcel_step(self, T, support=None, q=None, gap=None):
        faces = self._faces(T, q, gap)
        self.parcel.dt = self.h
        t0 = time.perf_counter()
        st = self.parcel.step(faces, support)
        self._wall_parcel = getattr(self, "_wall_parcel", 0.0) + time.perf_counter() - t0
        self.state = st
        F = {+1: st.forces["drone_left"].force, -1: st.forces["drone_right"].force}
        self.gripper.update_deflection(T, F, self._cops(faces))
        return st

    def _fly(self, F_ext, M_ext) -> None:
        """Flight steps over one coupling step with the external wrench held."""
        n = max(1, int(round(self.h / self.fv.dt)))
        if getattr(self, "flight_native", None) is not None:  # the same steps in C++ (Python below: reference)
            self.flight_native.fly(self._drone_ref, n, F_ext, M_ext)
            return
        for _ in range(n):
            p_ref, v_ref, a_ref = self._drone_ref(self.fv.t + self.fv.dt)
            self.fv.step(self.ctl.update(p_ref, v_ref, a_ref), f_ext=F_ext, m_ext=M_ext)

    def _parcel_velocity(self) -> np.ndarray:
        """Mass-weighted mean velocity of the parcel in the world."""
        p = self.parcel
        return p.frame_Q @ p.mean_velocity(p.vr if p.reduced else p.v)

    def _load_cell(self) -> float:
        """Downward force of the parcel on the drone's fingers [N] (positive: carried by the drone), the upward
        force of the fingers on the parcel."""
        return float(self.state.forces["drone_left"].force[2] + self.state.forces["drone_right"].force[2])

    # ------------------------------------------------------------ timeline
    def _build_timeline(self) -> None:
        s = self.settings
        t = 0.0
        ends = []
        for name, dur in (("fly in", s.fly_s), ("hover", s.hover_s), ("reach", s.reach_s)):
            t += dur
            ends.append((name, t))
        self.ends = dict(ends)  # squeeze and later: set when they start
        self.t_end = None
        self.above = self.hover_p + np.array([0.0, 0.0, 0.25])
        self.squeeze_settle = 0.0
        self.hold_t0 = None
        self.robot_integral = 0.0
        self.robot_touch_gap = None
        self.robot_C = None
        self._robot_prev = None
        self.release_t0 = None
        self.climb_p0 = None
        self.stow_p0 = None
        self.grasp_p = None
        self.reach_p0 = None

    def _drone_ref(self, t: float):
        s = self.settings
        if t < self.ends["fly in"]:
            t1 = 0.65 * s.fly_s
            if t < t1:
                return min_jerk(self.p0, self.above, t1, t)
            return min_jerk(self.above, self.hover_p, s.fly_s - t1, t - t1)
        if self.climb_p0 is None:
            return self.hover_p.copy(), np.zeros(3), np.zeros(3)
        tc = t - self._t_phase["climb"]
        top = self.climb_p0 + np.array([0.0, 0.0, s.climb_height])
        if tc < s.climb_s:
            return min_jerk(self.climb_p0, top, s.climb_s, tc)
        return min_jerk(top, np.asarray(s.leave_to, float), s.leave_s, tc - s.climb_s)

    def _set_phase(self, name: str) -> None:
        if name != self.phase:
            self.phase = name
            self._t_phase[name] = self.t

    def _robot_target(self):
        """Pad midpoint and gap the Panda moves to by the end of this control step."""
        s = self.settings
        st = self.settings
        t = self.t + self.dt
        pre = self.station + np.array([-s.pregrasp_back, 0.0, -s.pad_offset])
        if self.phase in ("fly in", "hover"):
            return pre, self.gap_open
        if self.phase in ("reach", "squeeze") and self.robot_touch_gap is None:
            # aim at the parcel where it is now (as the robot's camera would see it) until the pads touch it
            self.grasp_p = self.state.center + np.array([0.0, 0.0, -st.pad_offset])
        if self.phase == "reach":
            if self.reach_p0 is None:
                self.reach_p0 = self.robot.mid_frame()[0]
            x = smoothstep((t - self._t_phase["reach"]) / s.reach_s)
            return self.reach_p0 + x * (self.grasp_p - self.reach_p0), self.gap_open
        if self.phase in ("stow", "done"):
            x = smoothstep((t - self._t_phase["stow"]) / s.stow_s)
            return self.grasp_p + x * np.asarray(s.stow_by, float), self.robot.gap
        return self.grasp_p, self.robot.gap

    def robot_grip(self) -> float:
        f = self.state.forces
        return 0.5 * (f["left"].normal + f["right"].normal)

    def _robot_force_control(self) -> float:
        """New pad gap: close at 20 mm/s to 2 mm from the parcel, creep at 4 mm/s to the touch, then a PI law on
        the grip force with the gain scaled by the measured contact compliance (secant)."""
        s = self.settings
        F = self.robot_grip()
        gap = self.robot.gap
        if self.robot_touch_gap is None:
            if F > 0.0:
                self.robot_touch_gap = gap
            else:
                v = 0.02 if gap > self.size[1] + 0.002 else 0.004
                return gap - v * self.dt
        if self._robot_prev is not None:
            dg, dF = gap - self._robot_prev[0], F - self._robot_prev[1]
            if abs(dF) > 0.05 and dg < 0.0 and -dg / dF > 0.0:
                C = -dg / dF
                self.robot_C = C if self.robot_C is None else 0.5 * (self.robot_C + C)
        self._robot_prev = (gap, F)
        C = self.robot_C or max(self.robot_touch_gap - gap, 2e-5) / max(F, 0.1)
        e = s.grip_force - F
        if abs(e) <= s.grip_tol * s.grip_force:
            self.squeeze_settle += self.dt
            return gap
        self.squeeze_settle = 0.0
        self.robot_integral = float(np.clip(self.robot_integral + e * self.dt, -s.grip_force, s.grip_force))
        dw = -(0.5 * e + 1.0 * self.robot_integral) * C
        return float(gap + np.clip(dw, -0.005 * self.dt, 0.005 * self.dt))

    # ------------------------------------------------------------ step
    @property
    def done(self) -> bool:
        return self.failed is not None or (self.t_end is not None and self.t >= self.t_end - 1e-9)

    def step(self) -> None:
        if self.done:
            return
        t0 = time.perf_counter()
        s = self.settings
        g = self.gripper
        # ---- scene logic at the start of the control step
        t = self.t
        if self.phase == "squeeze" and self.hold_t0 is None and self.squeeze_settle >= 0.3:
            self.hold_t0 = t   # the grip force has settled: the hold starts
        if self.phase == "fly in" and t >= self.ends["fly in"] - 1e-9:
            self._set_phase("hover")
        elif self.phase == "hover" and t >= self.ends["hover"] - 1e-9:
            self._set_phase("reach")
        elif self.phase == "reach" and t >= self.ends["reach"] - 1e-9:
            self._set_phase("squeeze")
        elif self.phase == "squeeze" and self.hold_t0 is not None and t >= self.hold_t0 + s.hold_s - 1e-9:
            self._set_phase("release")
            g.open()
            self.release_z = float(self.fv.state.p[2])
        elif self.phase == "release" and t >= self._t_phase["release"] + s.release_s - 1e-9:
            self._set_phase("climb")
            self.climb_p0 = self.fv.state.p.copy()
        elif self.phase == "climb" and t >= self._t_phase["climb"] + s.climb_s - 1e-9:
            self._set_phase("stow")
        elif self.phase == "stow" and t >= self._t_phase["stow"] + max(s.stow_s, s.leave_s) - 1e-9:
            self._set_phase("done")
            self.t_end = self.t + s.end_s
        # ---- robot: target pose and jaw for the end of this control step
        p_rob, gap_rob = self._robot_target()
        if self.phase in ("squeeze", "release", "climb", "stow", "done"):
            gap_rob = self._robot_force_control()
        q0, gap0 = self.robot.q.copy(), self.robot.gap
        self.robot.track(p_rob, self.R_grasp)
        self.robot.gap = float(np.clip(gap_rob, 0.3 * self.size[1], self.gap_open))
        q1, gap1 = self.robot.q.copy(), self.robot.gap
        # ---- coupling steps (shorter while the drone and the robot both hold the parcel)
        both = self.robot_touch_gap is not None and self.phase in ("squeeze", "release")
        self.n_cpl = self.n_cpl_handoff if both else self.n_cpl_free
        self.h = self.dt / self.n_cpl
        try:
            for j in range(self.n_cpl):
                F_ext, M_ext = g.wrench(self.fv.state.T())
                self._fly(F_ext, M_ext)
                g.servo_step(self.h, g.grip_force())
                x = (j + 1) / self.n_cpl
                st = self._parcel_step(self.fv.state.T(), None, q0 + x * (q1 - q0), gap0 + x * (gap1 - gap0))
                a = self.h / max(s.load_tau, self.h)
                m_load = max(self._load_cell(), 0.0) / G
                if self.phase == "squeeze":  # the robot holds the parcel too: estimate frozen
                    m_load = self.payload_est
                elif self.phase == "release":  # the fingers open: the estimate may only fall
                    m_load = min(m_load, self.payload_est)
                self.payload_est += a * (m_load - self.payload_est)
                self.ctl.extra_mass = self.payload_est
        except PhysicsStepError as e:
            self.failed = f"{self.phase} at t = {self.t:.2f} s: {e}"
            self.message = self.failed
        self.t += self.dt
        self.angles += np.minimum(self.fv.motors.omega, DRAW_SPIN) * self.dt
        self._record(time.perf_counter() - t0)

    def _record(self, wall: float) -> None:
        L = self.log
        st = self.state
        fv = self.fv
        g = self.gripper
        f = st.forces
        L["t"].append(self.t)
        L["phase"].append(self.phase)
        L["wall_s"].append(wall)
        L["substeps"].append(self.n_cpl)
        L["drone_p"].append(fv.state.p.copy())
        L["drone_ref"].append(self._drone_ref(fv.t)[0])
        L["drone_v"].append(fv.state.v.copy())
        L["omega"].append(fv.motors.omega.copy())
        m = fv.mass + (self.parcel.mass if self._load_cell() > 0.5 * self.weight else 0.0)
        L["omega_hover"].append(float(np.sqrt(m * G / 4.0 / fv.k_thrust)))
        L["payload_est"].append(self.payload_est)
        L["finger_N"].append([g.g[+1][0], g.g[-1][0]])
        L["finger_T"].append([g.g[+1][2], g.g[-1][2]])
        L["finger_dn"].append([g.deflection(+1)[0], g.deflection(-1)[0]])
        L["finger_th"].append([g.deflection(+1)[1], g.deflection(-1)[1]])
        L["finger_q"].append([g.deflection(+1), g.deflection(-1)])
        L["finger_slip"].append(int(f["drone_left"].n_slip + f["drone_right"].n_slip))
        L["gripper_gap"].append(g.gap)
        L["robot_gap"].append(self.robot.gap)
        L["robot_F"].append([f["left"].normal, f["right"].normal])
        L["robot_T"].append(float(f["left"].force[2] + f["right"].force[2]))
        L["robot_slip"].append(int(f["left"].n_slip + f["right"].n_slip))
        L["parcel_c"].append(st.center.copy())
        L["parcel_v"].append(self._parcel_velocity())
        L["parcel_body"].append(fv.state.R.T @ (st.center - fv.state.p))
        L["deformation"].append(st.deformation_max)
        Fd = f["drone_left"].force + f["drone_right"].force
        Fr = f["left"].force + f["right"].force
        L["F_drone"].append(Fd.copy())
        L["F_robot"].append(Fr.copy())
        L["balance_z"].append(float((Fd[2] + Fr[2] - self.weight) / self.weight))
        L["solved"].append(bool(st.info.get("solved", False)))
        ds = self.parcel.dyn_stats
        prev = getattr(self, "_dyn_prev", (0, 0))
        L["fem_substeps"].append(ds["substeps"] - prev[0])
        L["fem_newton"].append(ds["newton"] - prev[1])
        self._dyn_prev = (ds["substeps"], ds["newton"])
        L["wall_parcel_s"].append(self._wall_parcel)
        self._wall_parcel = 0.0

    def run(self, t_max: float = 60.0, callback=None) -> None:
        while not self.done and self.t < t_max:
            self.step()
            if callback is not None:
                callback(self)

    # ------------------------------------------------------------ drawing
    def build_frame(self, deform_scale: float = 1.0):
        from ..grasp.material_scene import box_surface
        from ..rendering.scene_renderer import PandaFrame, SurfaceMesh, VehicleState

        T = self.fv.state.T()
        vs = [VehicleState("x500", self.visual.transforms(T, self.angles))]
        surfaces = []
        V, F, um = self.parcel.surface(deform_scale)
        self._cmax_parcel = max(getattr(self, "_cmax_parcel", 2e-4), float(np.percentile(um, 98)) if len(um) else 0.0)
        surfaces.append(SurfaceMesh(V, F, scalar=um, scalar_max=self._cmax_parcel, rgb=(0.85, 0.45, 0.18)))
        for Vf, Ff, uf in self.gripper.finger_surfaces(T, deform_scale):
            surfaces.append(SurfaceMesh(Vf, Ff, scalar=uf, scalar_max=self.finger_color_max, rgb=(0.2, 0.2, 0.22)))
        for c, R, hh in self.gripper.boxes(T):
            surfaces.append(box_surface(c, R, hh, rgb=(0.32, 0.33, 0.36)))
        z = np.zeros((0, 3))
        return PandaFrame(q_arm=self.robot.q.copy(), nodes_left=z, nodes_right=z, umag_left=np.zeros(0),
                          umag_right=np.zeros(0), object_center=np.zeros(3), object_R=np.eye(3),
                          object_size=np.ones(3), finger_opening=self.robot.finger_joint, surfaces=surfaces,
                          draw_object=False, vehicles=vs)

    @property
    def finger_color_max(self) -> float:
        """Top of the finger |u| colour scale: the deflection at the force limit (C_nn F + margin)."""
        return 1.2 * float(np.abs(self.finger.deflection_field([self.settings.finger_force, 0.0, 0.0])).max())

    # ------------------------------------------------------------ results
    def success(self) -> bool:
        if self.failed is not None or self.t_end is None or not self.done:
            return False
        f = self.state.forces
        held = f["left"].normal > 0.5 * self.settings.grip_force and f["right"].normal > 0.5 * self.settings.grip_force
        return bool(held and self._load_cell() < 1e-3 and self.fv.state.p[2] > self.hover_p[2] + 0.2)

    def arrays(self) -> dict:
        return {k: (np.asarray(v) if k != "phase" else list(v)) for k, v in self.log.items() if len(v)}

    def describe(self) -> dict:
        p = self.parcel
        d = p.describe()
        return {"model": "x500 6-DoF flight (BEMT rotors, airframe tables), reduced Fin Ray FEM fingers, "
                         f"parcel {d['model']}, rigid Panda pads",
                "parcel": d, "finger": {k: v for k, v in self.finger.info.items() if k != "geometry"},
                "finger_geometry": self.finger.geometry, "flight_dt_s": self.fv.dt, "coupling_dt_s": self.dt / self.n_cpl_free, "handoff_coupling_dt_s": self.dt / self.n_cpl_handoff,
                "control_dt_s": self.dt, "backend": None,
                "backend_label": ("C++ flight and gripper + C++ FEM step" if getattr(self, "flight_native", None) is not None
                                  else "Python (NumPy) + C++ FEM step")}
