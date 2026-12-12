#!/usr/bin/env python
"""Drone parcel delivery to the Panda: the x500 brings a soft parcel in a Fin Ray gripper, the robot takes it.

A delivery dock in miniature. The PX4 x500 carries a soft parcel in a two-finger Fin Ray gripper under its
belly, flies in to the robot station next to the Panda's table and hovers; the Panda (rigid fingers) reaches
in under the drone's fingers and squeezes the parcel's lower part (force control, 8 N per pad); the drone's
gripper opens, the parcel's weight passes to the robot and the drone, now 330 g lighter, climbs away and
leaves; the Panda draws the parcel back towards itself.

Models, all linear (``src/aero/delivery_scene.py``, ``src/aero/gripper.py``):

* drone: 6-DoF x500 at 1 kHz (BEMT rotors, LBM / vortex-lattice airframe tables, rotor wake on the frame,
  ``src/aero/dynamics.py``), PX4-style cascaded controller with a load-cell payload estimate; gripper mass
  and inertia added, the parcel's contact forces on the fingers as an external wrench;
* drone fingers: Fin Ray finger of ``configs/fem_finray.yaml`` scaled to 70 mm (TPU-like, E 50 MPa), linear
  FEM (22 833 DOF) reduced to the compliance of its front face; coupled to the parcel as a series layer in the
  parcel's contact (implicit) plus a staggered rigid-face correction (tilt, cross terms);
* parcel: soft rubber block standing in for a padded parcel, 50 x 60 x 110 mm, E 0.3 MPa, nu 0.45, 330 g;
  linear T10 FEM (16 575 DOF), implicit dynamics, CMS-POD reduced model (6 rigid + 24 static + 6 interior
  modes, built at the first run in about a minute, then cached; 17 % too stiff under the fingers against the
  full model, ``--rom 40 --n-fixed 10``: 12 %, about real time); ``--full`` runs the full model (its steps
  alone take 7 times real time);
* Panda: kinematic arm, rigid pads (mu 0.5), PI force control on the jaw gap; ``--arm dynamic`` (with ``--no-adaptive``
  or ``--full``): our dynamic Panda (computed torque at 1 kHz, the Franka Hand as a force-limited drive), two-way coupled
  to the parcel by the interface Newton iteration, the drone the third body (``src/aero/delivery_dynamic.py``).

    python examples/k_drone_delivery/drone_delivery.py                 # headless → examples/k_drone_delivery/results/x500_parcel/
    python examples/k_drone_delivery/drone_delivery.py --video         # simulate once (states), render clips, assemble video_clean.mp4 and video_detailed.mp4
    python examples/k_drone_delivery/drone_delivery.py --interactive   # live window (T: real time / fast, Space: pause, Esc: close)
    python examples/k_drone_delivery/drone_delivery.py --rom 40 --n-fixed 10   # larger parcel basis (closer to the full model)
    python examples/k_drone_delivery/drone_delivery.py --full          # full parcel FEM instead of the reduced model (slow)
    python examples/k_drone_delivery/drone_delivery.py --no-adaptive   # pure parcel ROM (default: self-verifying, checked against the full parcel)
    python examples/k_drone_delivery/drone_delivery.py --no-adaptive --arm dynamic   # the dynamic Panda (pure parcel ROM; or --full)
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # shared helpers in examples/
from _material_common import base_parser, force_axes, run_material, shade_phases  # noqa: E402
import drone_clips as dc  # noqa: E402

from src.aero.delivery_scene import DeliverySettings, DroneDeliverySim  # noqa: E402
from src.aero.dynamics import G  # noqa: E402
from src.rendering.scene_renderer import FreeCamera  # noqa: E402

BADGES = {"fly in": ("Fly in", (47, 125, 225)), "hover": ("Hover", (96, 106, 120)),
          "reach": ("Reach", (47, 125, 225)), "squeeze": ("Squeeze", (232, 128, 32)),
          "release": ("Release", (200, 150, 40)), "climb": ("Climb", (34, 166, 110)),
          "stow": ("Stow", (130, 96, 230)), "done": ("Done", (96, 106, 120))}


def camera(sim) -> FreeCamera:
    return dc.main_camera()


def rows(sim, frame) -> list:
    """Status rows of the live window (the videos use the same builder from the saved states, ``drone_clips.panel_rows``)."""
    L = sim.log
    wall = np.asarray(L["wall_s"][-50:], float)
    rtf = len(wall) * sim.dt / wall.sum() if len(wall) and wall.sum() > 0 else 0.0
    meta = dict(drone_mass=sim.fv.mass, parcel_mass=sim.parcel.mass, weight=sim.weight, grip_force=sim.settings.grip_force,
                parcel_text="soft rubber parcel", rtf_physics=rtf, rtf_note="last 0.5 s", rtf_render=rtf, load_note="live window")
    return dc.panel_rows(sim.t, sim.phase, dict(zip(dc.VALS, dc.panel_values(sim))), meta)


def summary(sim) -> dict:
    """Checks of the run (numbers for the README / report)."""
    L = sim.arrays()
    t = np.asarray(L["t"])
    ph = np.asarray(L["phase"])
    s = sim.settings
    W = sim.weight
    fv = sim.fv
    out = {"parcel_mass_kg": float(sim.parcel.mass), "parcel_weight_N": W,
           "drone_mass_bare_kg": sim.drone_mass_bare, "gripper_mass_kg": float(sim.gripper.mass),
           "finger_compliance_C": sim.finger.C.tolist(), "finger_fit_residual": sim.finger.fit_residual,
           "finger_force_limit_N": s.finger_force, "finger_mu": s.finger_mu, "pad_mu": s.pad_mu,
           "robot_grip_target_N": s.grip_force}
    # hold by the drone fingers: friction margin and slip of the parcel in the gripper
    fly = np.isin(ph, ["fly in", "hover", "reach"])
    N = np.asarray(L["finger_N"])[fly]
    pb = np.asarray(L["parcel_body"])[fly]
    out["hold_min_finger_force_N"] = float(N.min())
    out["hold_friction_margin"] = float((s.finger_mu * N.sum(axis=1)).min() / W)  # μ (N_l + N_r) / m g
    out["hold_parcel_drift_in_gripper_mm"] = float(1e3 * np.linalg.norm(pb - pb[0], axis=1).max())
    acc = np.gradient(np.asarray(L["drone_v"])[fly], t[fly], axis=0)
    out["fly_in_max_drone_accel_m_s2"] = float(np.linalg.norm(acc, axis=1).max())
    # finger deflection against the FEM compliance (steady hover)
    hov = ph == "hover"
    if hov.any():  # a run cut short (--t-max) may end before the hover
        q = np.asarray(L["finger_q"])[hov][-1]  # (2, 3) total rigid-face deflection C g
        out["hover_finger_deflection_mm"] = (1e3 * q[:, 0]).tolist()
        out["hover_finger_tilt_rad"] = q[:, 1].tolist()
        out["hover_finger_force_N"] = np.asarray(L["finger_N"])[hov][-1].tolist()
    out["finger_compliance_mm_per_N"] = 1e3 * float(sim.finger.C[0, 0])
    # hover rotor speed with the payload against sqrt(m g / 4 k)
    om = np.asarray(L["omega"]).mean(axis=1)
    m_full = fv.mass + sim.parcel.mass
    w_static = float(np.sqrt(m_full * G / 4.0 / fv.k_thrust))
    w_wake = float(np.sqrt(m_full * G / 4.0 / fv.k_thrust / (1.0 - fv.wake_fraction.mean())))
    hov_late = hov & (t > t[hov][0] + 1.0) if hov.any() else hov
    out["hover_omega_rad_s"] = float(om[hov_late].mean()) if hov_late.any() else None
    out["hover_omega_static_rad_s"] = w_static
    out["hover_omega_static_with_wake_rad_s"] = w_wake
    w_empty = float(np.sqrt(fv.mass * G / 4.0 / fv.k_thrust))
    done = ph == "done"
    out["omega_after_release_rad_s"] = float(om[done].mean()) if done.any() else None
    out["omega_static_without_parcel_rad_s"] = w_empty
    # force balance at the hand-off (vertical, on the parcel): drone + robot = weight (+ m a)
    hand = np.isin(ph, ["squeeze", "release"])
    if hand.any():
        Fd = np.asarray(L["F_drone"])[hand][:, 2]
        Fr = np.asarray(L["F_robot"])[hand][:, 2]
        a = np.gradient(np.asarray(L["parcel_v"])[:, 2], t)[hand]
        res = (Fd + Fr - W - sim.parcel.mass * a) / W
        out["handoff_balance_rms"] = float(np.sqrt(np.mean(res ** 2)))
        out["handoff_balance_max"] = float(np.abs(res).max())
        out["handoff_static_balance_rms"] = float(np.sqrt(np.mean(((Fd + Fr - W) / W) ** 2)))
    sq = ph == "squeeze"
    out["handoff_drone_share_end_squeeze"] = float(np.asarray(L["F_drone"])[sq][-1, 2] / W) if sq.any() else None
    out["robot_grip_N_end"] = np.asarray(L["robot_F"])[-1].tolist()
    out["robot_vertical_load_N_end"] = float(np.asarray(L["robot_T"])[-1])
    # altitude excursion at the release (until the climb starts)
    rel = ph == "release"
    z = np.asarray(L["drone_p"])[:, 2]
    zr = np.asarray(L["drone_ref"])[:, 2]
    out["release_altitude_excursion_mm"] = float(1e3 * np.abs(z[rel] - zr[rel]).max()) if rel.any() else None
    out["hover_altitude_error_mm"] = float(1e3 * np.abs(z[hov_late] - zr[hov_late]).max()) if hov_late.any() else None
    out["max_parcel_deformation_mm"] = float(1e3 * np.max(L["deformation"]))
    # cost per phase
    wall = np.asarray(L["wall_s"])
    out["rtf_per_phase"] = {p: float(sim.dt * (ph == p).sum() / wall[ph == p].sum()) for p in dict.fromkeys(ph)}
    # the Panda's hold at the end: friction margin of the pads mu (N_l + N_r) / |vertical load|
    RF = np.asarray(L["robot_F"])[-1]
    out["robot_hold_friction_margin_end"] = float(s.pad_mu * RF.sum() / max(abs(float(np.asarray(L["robot_T"])[-1])), 1e-12))
    if getattr(sim, "arm_mode", "kinematic") == "dynamic":   # tracking, limits, interface work, sag (src/aero/delivery_dynamic.py)
        from src.aero.delivery_dynamic import delivery_dynamic_summary

        out["dynamic_arm"] = delivery_dynamic_summary(sim)
    return out


def plot(path, sim) -> None:
    L = sim.arrays()
    t = np.asarray(L["t"])
    ph = L["phase"]
    fig, ax = force_axes(3, "Drone parcel delivery: forces, rotor speed, altitude")
    N = np.asarray(L["finger_N"])
    R = np.asarray(L["robot_F"])
    ax[0].plot(t, N[:, 0], color="#0000FF", lw=1.2, label="drone finger left")
    ax[0].plot(t, N[:, 1], color="#0000FF", lw=1.2, ls="--", label="drone finger right")
    ax[0].plot(t, R[:, 0], color="k", lw=1.2, label="robot pad left")
    ax[0].plot(t, R[:, 1], color="k", lw=1.2, ls="--", label="robot pad right")
    ax[0].set_xlabel("time [s]")
    ax[0].set_ylabel("normal force [N]")
    ax[0].legend(frameon=False, fontsize=9)
    Fd, Fr = np.asarray(L["F_drone"])[:, 2], np.asarray(L["F_robot"])[:, 2]
    ax[1].plot(t, Fd, color="#0000FF", lw=1.2, label="carried by the drone")
    ax[1].plot(t, Fr, color="k", lw=1.2, label="carried by the robot")
    ax[1].axhline(sim.weight, color="0.5", lw=0.8, ls=":", label="parcel weight")
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("vertical force on the parcel [N]")
    ax[1].legend(frameon=False, fontsize=9)
    z = np.asarray(L["drone_p"])[:, 2]
    zr = np.asarray(L["drone_ref"])[:, 2]
    ax[2].plot(t, z, color="#0000FF", lw=1.2, label="drone height")
    ax[2].plot(t, zr, color="k", lw=0.8, ls="--", label="reference")
    ax[2].set_xlabel("time [s]")
    ax[2].set_ylabel("base_link height above the table [m]")
    a2 = ax[2].twinx()
    a2.plot(t, np.asarray(L["omega"]).mean(axis=1), color="r", lw=0.8, label="mean rotor speed")
    a2.set_ylabel("rotor speed [rad/s]", color="r")
    ax[2].legend(frameon=False, fontsize=9, loc="upper left")
    for a in ax:
        shade_phases(a, t, ph)
    fig.savefig(path, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)


def main(argv=None):
    p = base_parser("drone_delivery", __doc__)
    p.add_argument("--full", action="store_true", help="full parcel FEM instead of the reduced model (slow)")
    p.add_argument("--rom", type=int, default=None, help="static CMS-POD modes of the parcel (default 24)")
    p.add_argument("--n-fixed", type=int, default=None, help="interior modes of the parcel's reduced model (default 6)")
    p.add_argument("--finger-force", type=float, default=None, help="drone gripper force limit per finger [N]")
    p.add_argument("--grip-force", type=float, default=None, help="Panda pad force target [N]")
    p.add_argument("--no-adaptive", action="store_true",
                   help="pure parcel ROM: no check against the full parcel FEM and no fallback (default: self-verifying ROM)")
    p.add_argument("--coupling", choices=["python", "native"], default="native",
                   help="with --arm dynamic: the parcel's side of the arm-parcel interface iteration in one native call per "
                        "iteration (default; deferred commit, the wrench of the drone fingers and the Panda pads and the "
                        "condensed tangent from the parcel step's own end state; the parcel ROM) or in Python (the "
                        "reference, grip_interface), as examples/_common.py")
    args = p.parse_args(argv)
    dynamic = args.arm == "dynamic"
    if dynamic and not (args.no_adaptive or args.full):   # (the self-verifying ROM's twin does not follow the rollback)
        p.error("--arm dynamic couples the arm to the pure parcel ROM (--no-adaptive) or the full parcel (--full)")
    s = DeliverySettings()
    case = "x500_parcel"
    if args.full:
        s.rom = None
        case += "_full"
    elif args.rom is not None or args.n_fixed is not None:
        s.rom = s.rom if args.rom is None else int(args.rom)
        s.n_fixed = s.n_fixed if args.n_fixed is None else int(args.n_fixed)
        case += f"_rom{s.rom}_{s.n_fixed}"
    if args.finger_force is not None:
        s.finger_force = float(args.finger_force)
        case += f"_F{args.finger_force:g}"
    if args.grip_force is not None:
        s.grip_force = float(args.grip_force)
        case += f"_G{args.grip_force:g}"
    if args.no_adaptive and not args.full:
        s.parcel_adaptive = False
        case += "_pure_rom"
    if dynamic:
        case += "_dynarm" + ("" if args.arm_dt == 1e-3 else f"{1e3 * args.arm_dt:g}ms")

    def progress(stage, frac=None):
        if frac is None:
            print(f"  setup: {stage}", flush=True)

    if dynamic:   # our dynamic Panda, two-way coupled to the parcel (src/aero/delivery_dynamic.py)
        from src.aero.delivery_dynamic import DynamicDeliverySim

        sim = DynamicDeliverySim(s, progress=progress, arm_dt=float(args.arm_dt), native_coupling=args.coupling == "native")
    else:
        sim = DroneDeliverySim(s, progress=progress)
    if args.video:
        out = run_video(args, sim, case)
    else:
        out = run_material("drone_delivery", args, sim, example_dir=_Path(__file__).resolve().parent, case=case, camera=camera(sim), rows=rows, summary=summary, plot=plot)
    if dynamic and not args.interactive:
        import _material_common as mc
        from pathlib import Path

        run_dir = Path(args.out) if args.out else mc.RESULTS / "k_drone_delivery" / "results" / case
        np.savez_compressed(run_dir / "dyn_log.npz", **{k: np.asarray(v) for k, v in sim.dyn_arrays().items()})
    return out


def run_video(args, sim, case: str) -> dict:
    """Video pipeline (CLAUDE.md): (1) simulate once, saving the state of every third control step; (2) render the clips from the states;
    (3) assemble ``video_clean.mp4`` and ``video_detailed.mp4``. Steps 2 and 3 alone: ``drone_clips.py``."""
    import json
    import time
    from pathlib import Path

    import _material_common as mc
    from src.utils import video_pipeline as vp

    run_dir = Path(args.out) if args.out else mc.RESULTS / "k_drone_delivery" / "results" / case
    run_dir.mkdir(parents=True, exist_ok=True)
    load0 = os.getloadavg()
    caps, last = [], {"phase": None}
    t0 = time.perf_counter()
    n = 0
    while not sim.done and sim.t < args.t_max:
        if n % dc.STRIDE == 0:
            caps.append(dc.capture(sim))
        if sim.phase != last["phase"]:
            print(f"  t = {sim.t:5.2f} s  {sim.phase}", flush=True)
            last["phase"] = sim.phase
        sim.step()
        n += 1
    caps.append(dc.capture(sim))
    t_run = time.perf_counter() - t0
    out = mc.write_outputs(run_dir, "drone_delivery", case, sim, t_run, summary(sim))
    plot(run_dir / "forces.png", sim)
    load1 = os.getloadavg()
    ncpu = os.cpu_count() or 1
    run = dict(rtf_physics=out["physics_rtf"], rtf_run=out["run_rtf"], wall_physics_s=out["wall_physics_s"], loadavg_start=load0, loadavg_end=load1,
               cpus=ncpu, backend_label=out["backend_label"], date=time.strftime("%Y-%m-%d %H:%M"))
    vp_idx = dc.save_states_of_run(run_dir, sim, caps, run)
    print(f"  states: {vp_idx['n_frames']} frames, {vp_idx['mb']} MB; physics {out['physics_rtf']:.3f}x real time, load average {load0[0]:.1f} -> {load1[0]:.1f} on {ncpu} CPUs", flush=True)
    dc.finish(run_dir)
    return out


if __name__ == "__main__":
    out = main()
    sys.exit(0 if out.get("success") else 1)
