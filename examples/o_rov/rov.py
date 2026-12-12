"""BlueROV2 Heavy inspecting a subsea structure at 250 m depth (reduced Fossen model by default; the LBM is the reference for its
damping and Capytaine for its added mass, see README.md and research.md).

    python examples/o_rov/rov.py                       # headless run -> examples/o_rov/results/inspect/ (summary.json, log.npz)
    python examples/o_rov/rov.py --video               # + states/, clips/, video_clean.mp4, video_detailed.mp4
    python examples/o_rov/rov.py --clips-only          # steps 2 and 3 again from the saved states
    python examples/o_rov/rov.py --interactive         # live window (fast mode; T: real time, L: lamps, Space: pause, Esc)
    python examples/o_rov/rov.py --params von_benzon   # the published coefficient set instead of the identified one
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rov import params as PR  # noqa: E402
from src.rov.fossen import quat_to_euler, quat_to_R  # noqa: E402
from src.rov.scene import BATTERY_V, CLUMP, SEABED_Z, InspectionScene, SceneSettings, tree_parts  # noqa: E402

RES = ROOT / "examples" / "o_rov" / "results"
PHASES = ["Descend", "Transit", "Hold station", "Inspect", "Return"]
PHASE_RGB = {"Descend": (47, 125, 225), "Transit": (34, 166, 110), "Hold station": (130, 96, 230), "Inspect": (232, 128, 32),
             "Return": (96, 106, 120)}


def make_params(name: str):
    if name == "identified":
        if not PR.COEFFS.exists():
            raise SystemExit(f"{PR.COEFFS} missing: run examples/o_rov/identify.py (or --params von_benzon)")
        return PR.identified()
    if name == "von_benzon":
        return PR.von_benzon_2022()
    if name == "wu":
        return PR.wu_2018()
    raise SystemExit(name)


def describe(sc: InspectionScene, args) -> dict:
    P = sc.P
    return {"params": args.params, "params_name": P.name, "mass": P.m, "volume": P.volume, "rho": P.rho, "depth_seabed": SEABED_Z,
            "MA_diag": np.diag(P.MA).tolist(), "D_quad": P.D_quad.tolist(), "D_lin": P.D_lin.tolist(),
            "battery_V": BATTERY_V, "thrust_limits": list(sc.f_lim), "current_mean": sc.s.current_speed,
            "current_heading": sc.s.current_heading, "tether": sc.s.tether, "tether_len": sc.s.tether_len, "dt": sc.s.dt,
            "duration": sc.path.duration, "propulsion": sc.s.propulsion}


def run(args):
    s = SceneSettings(tether=not args.no_tether, propulsion="bollard" if args.bollard else "propeller")
    P = make_params(args.params)
    sc = InspectionScene(P, s)
    T = sc.path.duration if args.duration is None else args.duration
    case = args.case or ("inspect" if args.params == "identified" else f"inspect_{args.params}")
    out = RES / case
    out.mkdir(parents=True, exist_ok=True)
    writer = None
    if args.video or args.states:
        from src.utils import video_pipeline as vp
        writer = vp.StateWriter(out / "states", chunk_frames=150)
    n_per_frame = int(round(1.0 / (s.fps * s.dt)))
    snow = np.zeros(3)
    times, phase_ids, log = [], [], {k: [] for k in ("t", "p", "ref", "euler", "psi_ref", "thrust", "F_tether", "current", "nu")}
    from src.utils import machine_state as ms
    m0 = ms.snapshot()
    t_phys = 0.0
    k = 0
    log_tether = []
    log["rpm"] = []
    while sc.t < T - 1e-9:
        t0 = time.perf_counter()
        ref = sc.step()
        t_phys += time.perf_counter() - t0
        vc, _ = sc.current(sc.t)
        snow += s.dt * (vc + np.array([0.0, 0.0, 0.001]))        # marine snow: carried by the water, sinking 1 mm/s
        k += 1
        if k % n_per_frame == 0:
            eul = quat_to_euler(sc.sim.veh.q)
            ph = sc.phase()
            log["t"].append(sc.t); log["p"].append(sc.sim.veh.p.copy()); log["ref"].append(ref[0].copy()); log["euler"].append(eul)
            log["psi_ref"].append(ref[3]); log["thrust"].append(sc.sim.thrust.copy()); log["F_tether"].append(sc.sim.F_tether.copy())
            log["current"].append(vc); log["nu"].append(sc.sim.veh.nu.copy())
            pr = getattr(sc.bank, "prop", None)
            log["rpm"].append(np.zeros(8) if pr is None else pr.rpm.copy())
            log_tether.append(None if sc.sim.tether is None else sc.sim.tether.x.copy())
            if writer is not None:
                fs = sc.frame_state()
                fs["snow"] = snow.astype(np.float32)
                fs["ref"] = ref[0].astype(np.float32)
                fs["scalars"] = np.array([sc.t, np.linalg.norm(sc.sim.veh.p - ref[0]), *np.degrees(eul), math.degrees(ref[3]),
                                          np.abs(sc.sim.thrust).sum(), np.linalg.norm(sc.sim.F_tether), np.linalg.norm(vc),
                                          float(sc.ctrl.saturated), sc.sim.veh.p[2], PHASES.index(ph)], np.float32)
                writer.add(fs)
                times.append(sc.t)
                phase_ids.append(PHASES.index(ph))
    rtf = sc.t / t_phys
    m1 = ms.snapshot()
    ms.save(out, m0, m1)
    L = {k: np.array(v) for k, v in log.items()}
    clear = clearance(L, log_tether)
    err = np.linalg.norm(L["p"] - L["ref"], axis=1)
    ph = np.array([PHASES.index(sc.path.phase(t)) for t in L["t"]])
    summary = {"description": describe(sc, args), "sim_time": sc.t, "rtf_physics": rtf, "rtf_note": "physics only (controller, vehicle, thrusters, tether), no rendering; "
               + ms.panel_text({"start": m0, "end": m1}).replace("\n", " "),
               "track_error_max_m": float(err.max()), "track_error_rms_m": float(np.sqrt(np.mean(err ** 2))),
               "track_error_by_phase": {p: {"max": float(err[ph == i].max()), "rms": float(np.sqrt(np.mean(err[ph == i] ** 2)))}
                                        for i, p in enumerate(PHASES) if (ph == i).any()},
               "max_roll_pitch_deg": np.degrees(np.abs(L["euler"][:, :2]).max(axis=0)).tolist(),
               "max_heading_error_deg": float(np.degrees(np.abs((L["euler"][:, 2] - L["psi_ref"] + np.pi) % (2 * np.pi) - np.pi)).max()),
               "max_thrust_N": float(np.abs(L["thrust"]).max()), "max_rpm": float(np.abs(L["rpm"]).max()), "max_tether_force_N": float(np.linalg.norm(L["F_tether"], axis=1).max()),
               "mean_current_mps": float(np.linalg.norm(L["current"], axis=1).mean()), **clear}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out / "log.npz", **L)
    print(json.dumps({k: v for k, v in summary.items() if k != "description"}, indent=1))
    if writer is not None:
        b, c = tree_parts()
        writer.close(times=times, phases=PHASES, phase_ids=phase_ids,
                     meta={"desc": describe(sc, args), "rtf": rtf, "case": case})
    if args.video:
        render_clips(out)
        assemble(out)


def clearance(L, tether_hist):
    """Smallest distance of the vehicle (its CAD vertices, subsampled) and of the tether to the structure and the sea floor over the
    run (contact is not modelled, so the mission must keep clear)."""
    from src.rov.scene import tree_sdf
    from src.rov.vehicle_mesh import VehicleMesh

    m = VehicleMesh.load()
    pts = m.V[:: max(1, len(m.V) // 3000)]
    from src.rov.fossen import euler_to_quat
    dv = []
    for p, e in zip(L["p"][::3], L["euler"][::3]):
        R = quat_to_R(euler_to_quat(*e))
        dv.append(tree_sdf(p + pts @ R.T).min())
    out = {"min_vehicle_clearance_m": float(min(dv))}
    th = [x for x in tether_hist[::3] if x is not None]
    if th:
        out["min_tether_clearance_m"] = float(min(tree_sdf(x[:-1]).min() for x in th))
    return out


# ------------------------------------------------------------------------------------------------ drawing
def make_renderer(W=1920, H=1080, ss=2):
    """The vehicle without its propellers, and the eight Prop_ parts of the CAD as their own meshes, each with its hub centre,
    its axis (the CAD propeller's axis of symmetry) and its hand (examples/o_rov/t200_propeller.py), in the thrusters' order."""
    from src.marine.propeller import principal_axis
    from src.rov.render import DeepRenderer, site_meshes
    from src.rov.thrusters import NAMES, T200_PROP
    from src.rov.vehicle_mesh import VehicleMesh, part_centroid

    m = VehicleMesh.load()
    lamps = [(part_centroid(m, n), np.array([1.0, 0.0, 0.0])) for n in ("Light_BR", "Light_BL", "Light_TR", "Light_TL")]
    b, c = tree_parts()
    pinfo = json.loads(T200_PROP.read_text())
    props, prop_parts = [], []
    for n in NAMES:
        k = m.names.index(f"Prop_{n}")
        prop_parts.append(k)
        F = m.F[m.part == k]
        c0, ax = principal_axis(m.V, F)
        i = pinfo["names"].index(n)
        e = np.asarray(pinfo["axes_cad"][i], float)
        props.append((m.V, F, m.color[m.part == k], c0, ax * np.sign(ax @ e), pinfo["hands"][i]))
    keep = ~np.isin(m.part, prop_parts)
    return DeepRenderer(m.V, m.F[keep], m.color[keep], lamps, site_meshes(SEABED_Z, b, c, CLUMP), W=W, H=H, ss=ss, props=props)


def panel_rows(sc, desc, rtf, machine_txt="", rpm=None, thrust=None):
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    rpm_h = rpm_v = tmax = None
    if rpm is not None:
        rpm = np.asarray(rpm, float)
        rpm_h, rpm_v = (rpm[:4].min(), rpm[:4].max()), (rpm[4:].min(), rpm[4:].max())
    if thrust is not None:
        tmax = float(np.abs(thrust).max())

    t, err, roll, pitch, yaw, psi_ref, thr, Ft, Uc, sat, depth, ph = [float(v) for v in sc]
    phase = PHASES[int(round(ph))]
    return [Row("Time", [Cell(f"{t:.1f} s")]),
            Row("Action", [Cell(phase, badge=PHASE_RGB.get(phase, (96, 106, 120)))]),
            Row("Simulated", [Cell("BlueROV2 Heavy (Blue Robotics CAD)")],
                note=f"{desc['mass']:.1f} kg, 8 T200 thrusters, {desc['battery_V']:.1f} V\n"
                     f"sea floor at {desc['depth_seabed']:.0f} m, no daylight: lit by\nthe vehicle's 4 lamps and an observer's lamp",
                rule=True),
            Row("Structure", [Cell("generic subsea tree")], note="simple geometry, not a real unit;\nno flow disturbance, no contact (clearance checked)"),
            Row("Model", [Cell("Fossen 6-DoF (reduced)")],
                note="added mass: Capytaine (BEM) on the CAD\nquadratic damping: LBM tow runs (reference)\n"
                     "rotational damping: von Benzon et al. 2022" if desc["params"] == "identified" else f"coefficients: {desc['params_name']}"),
            Row("Tether", [Cell(f"{Ft:.1f} N" if desc["tether"] else "off")],
                note=f"{desc['tether_len']:.0f} m from a fixed clump weight\nlumped mass, Morison drag" if desc["tether"] else None),
            Row("Current", [Cell(f"{Uc:.2f} m/s")], note="slowly varying, towards SW"),
            Row("Depth", [Cell(f"{depth:.1f} m"), Cell(f"{desc['depth_seabed'] - depth:.1f} m above floor", DIM_RGB, font="small")]),
            Row("Track error", [Cell(f"{100 * err:.0f} cm")], note="distance to the reference path"),
            Row("Roll / pitch", [Cell(f"{roll:+.1f} deg"), Cell(f"{pitch:+.1f} deg")]),
            Row("Heading", [Cell(f"{yaw % 360:.0f} deg"), Cell(f"ref {psi_ref % 360:.0f}", DIM_RGB, font="small")]),
            Row("Thrust", [Cell(f"{thr:.0f} N")], note="sum of |thrust| over the 8 thrusters" + (f", max {tmax:.1f} N" if tmax is not None else "")),
            *([Row("Propellers", [Cell(f"{rpm_h[0]:+.0f} to {rpm_h[1]:+.0f} rpm")],
                   note=f"horizontal; vertical {rpm_v[0]:+.0f} to {rpm_v[1]:+.0f} rpm\nDC motor + propeller at the advance speed")]
              if rpm_h is not None else []),
            Row("Sim speed", [Cell(f"{rtf:.1f}x real time")], note="physics only, no rendering" + ("\n" + machine_txt if machine_txt else ""),
                rule=True)]


def render_clips(run_dir: Path, size=(1920, 1080), fps=30.0):
    from src.rendering.status_panel import StatusPanel
    from src.rov.render import NED2R, FollowCam
    from src.utils import video_pipeline as vp

    rd = vp.StateReader(run_dir / "states")
    meta = rd.index["meta"]
    desc, rtf = meta["desc"], meta["rtf"]
    from src.utils import machine_state as ms
    mtxt = ms.panel_text(ms.load(run_dir))
    rend = make_renderer(*size)
    f0 = rd.frame(0)
    R0 = quat_to_R(f0["q"].astype(float))
    psi0 = -math.atan2(R0[1, 0], R0[0, 0])
    cam = FollowCam(NED2R @ f0["p"].astype(float), psi0)
    panel = StatusPanel("Robotics simulator", subtitle="Underwater drone at 250 m: subsea inspection")
    (run_dir / "clips").mkdir(exist_ok=True)
    t0 = time.time()
    with vp.ClipWriter(run_dir / "clips/main_clean.mp4", fps=fps) as wc, vp.ClipWriter(run_dir / "clips/main_detailed.mp4", fps=fps) as wd:
        for i in range(rd.n):
            f = rd.frame(i)
            p = f["p"].astype(float)
            R = quat_to_R(f["q"].astype(float))
            psi_r = -math.atan2(R[1, 0], R[0, 0])          # heading in the z-up drawing frame
            eye, tgt = cam.update(NED2R @ p, psi_r, 1.0 / fps if i else 10.0)
            rpm = f.get("rpm")
            img = rend.render(p, R, f.get("tether"), f["snow"].astype(float), eye, tgt, prop_angle=f.get("prop_angle"),
                              prop_omega=None if rpm is None else rpm.astype(float) * (2 * math.pi / 60))
            wc.write(img)
            wd.write(panel.draw(img.copy(), panel_rows(f["scalars"], desc, rtf, mtxt, rpm=rpm, thrust=f.get("thrust"))))
            if i % 300 == 0:
                print(f"  frame {i}/{rd.n} ({time.time() - t0:.0f} s)", flush=True)


def assemble(run_dir: Path, fps=30.0):
    from src.utils import video_pipeline as vp

    for kind in ("clean", "detailed"):
        r = vp.assemble([vp.Cut(str(run_dir / f"clips/main_{kind}.mp4"))], run_dir / f"video_{kind}.mp4", fps=fps)
        print(f"  video_{kind}.mp4: {r['frames']} frames, {r['seconds']:.2f} s")


def interactive(args):
    """Live window (OpenCV): fast mode by default (as fast as the physics and the drawing go), T toggles real time, L the vehicle's
    lamps, Space pauses, Esc quits."""
    import cv2

    from src.rendering.status_panel import StatusPanel
    from src.rov.render import NED2R, FollowCam

    s = SceneSettings(tether=not args.no_tether)
    sc = InspectionScene(make_params(args.params), s)
    desc = describe(sc, args)
    rend = make_renderer(1280, 720, 1)
    R0 = quat_to_R(sc.sim.veh.q)
    cam = FollowCam(NED2R @ sc.sim.veh.p, -math.atan2(R0[1, 0], R0[0, 0]))
    panel = StatusPanel("Robotics simulator", subtitle="Underwater drone at 250 m: subsea inspection")
    realtime, paused, lamps = False, False, True
    snow = np.zeros(3)
    t_wall = time.perf_counter() - sc.t
    frame_dt = 1.0 / 30.0
    rtf = 0.0
    while sc.t < sc.path.duration:
        if not paused:
            tp = time.perf_counter()
            target = (time.perf_counter() - t_wall) if realtime else sc.t + frame_dt
            n = 0
            while sc.t < target and sc.t < sc.path.duration:
                sc.step()
                vc, _ = sc.current(sc.t)
                snow += s.dt * (vc + np.array([0.0, 0.0, 0.001]))
                n += 1
            if n:
                rtf = n * s.dt / max(time.perf_counter() - tp, 1e-9)
        R = quat_to_R(sc.sim.veh.q)
        eye, tgt = cam.update(NED2R @ sc.sim.veh.p, -math.atan2(R[1, 0], R[0, 0]), frame_dt)
        pr = getattr(sc.bank, "prop", None)
        img = rend.render(sc.sim.veh.p, R, sc.sim.tether.x if sc.sim.tether is not None else None, snow, eye, tgt, lamps_on=lamps,
                          prop_angle=None if pr is None else pr.angle, prop_omega=None if pr is None else pr.omega)
        eul = quat_to_euler(sc.sim.veh.q)
        ref = sc.path.ref(sc.t)
        vc, _ = sc.current(sc.t)
        scal = [sc.t, np.linalg.norm(sc.sim.veh.p - ref[0]), *np.degrees(eul), math.degrees(ref[3]), np.abs(sc.sim.thrust).sum(),
                np.linalg.norm(sc.sim.F_tether), np.linalg.norm(vc), 0.0, sc.sim.veh.p[2], PHASES.index(sc.phase())]
        img = panel.draw(img, panel_rows(scal, desc, rtf, "live window", rpm=None if pr is None else pr.rpm, thrust=sc.sim.thrust))
        cv2.imshow("BlueROV2 Heavy at 250 m (T real time / fast, L lamps, Space pause, Esc)", img[:, :, ::-1])
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord("t"):
            realtime = not realtime
            t_wall = time.perf_counter() - sc.t
        if key == ord("l"):
            lamps = not lamps
        if key == ord(" "):
            paused = not paused
            t_wall = time.perf_counter() - sc.t
    cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--states", action="store_true", help="save the states (step 1) without drawing")
    ap.add_argument("--clips-only", action="store_true", help="steps 2 and 3 from the saved states")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--params", choices=["identified", "von_benzon", "wu"], default="identified")
    ap.add_argument("--no-tether", action="store_true")
    ap.add_argument("--bollard", action="store_true", help="the previous thruster model (bollard thrust at every speed)")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--case", default="")
    args = ap.parse_args(argv)
    if args.interactive:
        return interactive(args)
    if args.clips_only:
        case = args.case or ("inspect" if args.params == "identified" else f"inspect_{args.params}")
        render_clips(RES / case)
        assemble(RES / case)
        return
    run(args)


if __name__ == "__main__":
    main()
