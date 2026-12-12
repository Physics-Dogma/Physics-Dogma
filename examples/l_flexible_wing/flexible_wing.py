#!/usr/bin/env python
"""RC motor glider with a flexible wing flying through gusts, a turn, turbulence and a 2 g pull-up; the camera
follows it.

The aircraft is our own parametric design (``src/aero/flexwing/glider.py``): 2.4 m span, aspect ratio 14.1,
0.72 kg, EPS foam wing with a thin +-45 deg carbon skin and a tapered carbon tube spar, pod and boom fuselage,
T tail. The wing is a linear finite-element beam per half (bending in two planes and torsion), clamped at the
pod and reduced to its first 6 clamped modes per half (``--full-fe``: the full beam, 100 degrees of freedom per
half). By default the modal model verifies itself every step against the full FE beam (residual of the full beam
equations, exact local error and a rigorous bound of the structural subproblem) and, when the root bending moment or
tip deflection error would exceed 0.25 %, re-solves the step with the full beam and adds that snapshot to its basis
(``src/aero/flexwing/adaptive.py``; ``--no-adaptive``: the pure modal model); the modes are coupled with the 6-DoF rigid body through the inertia of the beam masses, and the air
loads come from a vortex lattice on the deformed wing with Wagner lag states and apparent mass, so the
bending and twist change the loads and the loads bend and twist the wing (``src/aero/flexwing/``). Gusts:
1-cosine and Dryden turbulence of MIL-F-8785C. 1 kHz physics in Python (NumPy).

    python examples/l_flexible_wing/flexible_wing.py                     # headless → examples/l_flexible_wing/results/gusts/
    python examples/l_flexible_wing/flexible_wing.py --video             # + states, clips (main, closeup) and video.mp4; --render-only / --assemble-only reuse the states / clips
    python examples/l_flexible_wing/flexible_wing.py --interactive       # live window (camera follows; drag to orbit)
    python examples/l_flexible_wing/flexible_wing.py --deform-scale 3    # wing deformation drawn 3 times larger (display only)
    python examples/l_flexible_wing/flexible_wing.py --turbulence moderate
    python examples/l_flexible_wing/flexible_wing.py --no-adaptive       # pure modal ROM (6 modes per half, no check)
    python examples/l_flexible_wing/flexible_wing.py --full-fe           # full FE beam (the reference)
"""

from __future__ import annotations

import sys

import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # shared helpers in examples/
from _material_common import base_parser, beside_panel, run_material

from src.aero.flexwing.scene import GROUND_Z, FlexWingSim
from src.utils import machine_state as ms
import wing_clips as wclips   # video pipeline: states, clips, assembled video (CLAUDE.md)

BADGES = {"cruise": (47, 125, 225), "gust": (232, 128, 32), "turn": (130, 96, 230), "turbulence": (214, 60, 60),
          "dive": (96, 106, 120), "pull-up": (34, 166, 110), "glide": (64, 138, 156), "done": (96, 106, 120)}
COLOR_MAX = 0.10  # [m] drawn wing displacement at the red end of the colour map


def rows(sim: FlexWingSim, frame) -> list:
    from src.rendering.status_panel import DIM_RGB, Cell, Row

    L = sim.log
    if not L["t"]:
        V, n, tl, tr, twl, twr, gw, alt = sim.V_ref, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, sim.h_ref - GROUND_Z
    else:
        V, n, tl, tr = L["V"][-1], L["n"][-1], L["tip_l"][-1], L["tip_r"][-1]
        twl, twr, gw, alt = L["twist_l"][-1], L["twist_r"][-1], L["gust_w"][-1], L["p"][-1][2] - GROUND_Z
    rtf = sim.t / sim.physics_wall if sim.physics_wall > 0 else float("nan")
    w = sim.cfg.wing
    if getattr(sim, "adaptive", False):
        struct = f"adaptive ROM {w.sizes[0]}+{w.sizes[1]} · {sim.ac.fom_steps} FE steps"
    elif getattr(sim, "struct_label", None):       # replay of the saved states (wing_clips.Views)
        struct = sim.struct_label
    else:
        struct = "full FE beam" if w.full else f"{w.sizes[0]} modes per half"
    ds = sim.deform_scale
    out = [Row("Time", [Cell(f"{sim.t:.2f} s")]),
           Row("Action", [Cell(sim.phase.capitalize(), badge=BADGES.get(sim.phase, (96, 106, 120)))]),
           Row("Model", [Cell("flexible wing + 6-DoF")],
               note=f"{struct} · unsteady VLM · 1 kHz", rule=True),
           Row("Airspeed", [Cell(f"{V:.1f} m/s")], note=f"load factor {n:.2f} g"),
           Row("Altitude", [Cell(f"{alt:.1f} m")], note="above the ground"),
           Row("Tip deflection", [Cell(f"L {100 * tl:+.1f} cm   R {100 * tr:+.1f} cm")], rule=True,
               note=f"twist L {twl:+.2f}°  R {twr:+.2f}° (nose up +)"),
           Row("Gust", [Cell(f"{gw:+.2f} m/s")], note="vertical, at the centre of mass"),
           Row("Throttle", [Cell(f"{100 * sim.ctrl.throttle:.0f} %" if sim.motor_on else "motor off")]),
           Row("Wing colour", [Cell("0"), Cell(f"{100 * COLOR_MAX / ds:.3g} cm")], colorbar="white_red",
               note="displacement of the wing surface"),
           Row("Deformation", [Cell("true scale" if ds == 1.0 else f"drawn × {ds:g} (display only)",
                                    DIM_RGB if ds == 1.0 else (214, 60, 60), font="small")]),
           Row("Physics", [Cell(f"{rtf:.1f}× real time" if np.isfinite(rtf) else "measuring")],
               note="physics alone, this run")]
    return out


def summary(sim: FlexWingSim) -> dict:
    L = sim.arrays()
    ph = L["phase"]
    per = {}
    for name in dict(sim.phases):
        m = ph == name
        if not m.any():
            continue
        per[name] = {"airspeed_m_s": [float(L["V"][m].min()), float(L["V"][m].max())],
                     "load_factor": [float(L["n"][m].min()), float(L["n"][m].max())],
                     "tip_deflection_left_m": [float(L["tip_l"][m].min()), float(L["tip_l"][m].max())],
                     "tip_twist_left_deg": [float(L["twist_l"][m].min()), float(L["twist_l"][m].max())],
                     "root_bending_moment_max_Nm": float(L["root_m"][m].max()),
                     "gust_vertical_m_s": [float(L["gust_w"][m].min()), float(L["gust_w"][m].max())],
                     "strip_cl_max": float(L["cl_max"][m].max())}
    c = sim.cfg
    return {"aircraft": {k: v for k, v in c.info.items() if k != "inertia_kg_m2"},
            "inertia_kg_m2": c.info["inertia_kg_m2"],
            "wing_mode_frequencies_hz": (c.wing.halves[0]["w_all"][:8] / (2 * np.pi)).tolist(),
            "initial_trim": {k: v for k, v in sim.trim0.items() if k != "eta"},
            "turbulence": sim.turb_name, "deform_scale": sim.deform_scale, "phases": per,
            "physics_rtf_this_run": sim.t / sim.physics_wall if sim.physics_wall > 0 else None,
            "physics_wall_per_1ms_step_us": 1e6 * sim.physics_wall / max(sim.ac.steps, 1),
            "adaptive_rom": (dict(sim.ac.summary(), events=sim.ac.events, n_modes=sim.ac.n_modes)
                             if getattr(sim, "adaptive", False) else None)}


def plot(path, sim: FlexWingSim) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = sim.arrays()
    t = L["t"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    ax[0].plot(t, 100 * L["tip_l"], color="#0000FF", lw=1.2, label="left tip")
    ax[0].plot(t, 100 * L["tip_r"], color="#0000FF", lw=1.0, ls="--", label="right tip")
    ax[0].set_ylabel("Tip deflection [cm]")
    ax[1].plot(t, L["n"], color="#0000FF", lw=1.0)
    ax[1].set_ylabel("Load factor [g]")
    ax[2].plot(t, L["V"], color="#0000FF", lw=1.0)
    ax[2].set_ylabel("Airspeed [m/s]")
    ax[3].plot(t, L["gust_w"], color="#0000FF", lw=1.0)
    ax[3].set_ylabel("Vertical gust [m/s]")
    ax[3].set_xlabel("Time [s]")
    ax[0].legend(frameon=False, fontsize=9)
    ph = L["phase"]
    for a in ax:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for i in range(1, len(ph)):
            if ph[i] != ph[i - 1]:
                a.axvline(t[i], color="0.8", lw=0.7, zorder=0)
    idx = [0] + [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]]
    for i in idx:
        if ph[i] != "done":
            ax[0].text(t[i], ax[0].get_ylim()[1], f" {ph[i]}", fontsize=8, color="0.45", va="top")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = base_parser("flexible_wing", __doc__)
    p.add_argument("--deform-scale", type=float, default=1.0,
                   help="drawn wing deformation × this factor (display only, labelled in the panel; default 1)")
    p.add_argument("--turbulence", choices=["light", "moderate", "severe"], default="light",
                   help="Dryden turbulence severity of the turbulence phase (MIL-F-8785C W_20 15 / 30 / 45 kt)")
    p.add_argument("--modes", type=int, default=6, help="clamped wing modes per half (reduced model)")
    p.add_argument("--full-fe", action="store_true", help="full FE beam instead of the modal reduced model")
    p.add_argument("--no-adaptive", action="store_true",
                   help="pure modal ROM: no per-step check against the full FE beam, no basis enrichment")
    p.add_argument("--tol", type=float, default=0.0025,
                   help="accepted root bending moment and tip deflection error of the adaptive ROM, fraction of the 1 g "
                        "trim values (default 0.0025: the discretisation uncertainty of the full FE beam)")
    p.add_argument("--aero", choices=["vlm", "strip"], default="vlm", help="vortex lattice or strip theory")
    p.add_argument("--render-only", action="store_true", help="steps 2 and 3 from the saved states (results/<case>/states): clips and video.mp4")
    p.add_argument("--assemble-only", action="store_true", help="step 3 only: cut results/<case>/clips into video.mp4")
    p.add_argument("--slowmo", action="store_true", help="also the slow-motion close-up (clips/closeup_slowmo_*, video_slowmo_*.mp4); not by default: "
                                                         "every video plays in real time")
    p.add_argument("--machine-state", default=None, help="machine state record of the run for the status panel (default: <out>/machine_state.json, "
                                                         "written by the simulation step; src/utils/machine_state.py)")
    p.set_defaults(t_max=60.0)
    args = p.parse_args(argv)
    adaptive = None
    if not (args.full_fe or args.no_adaptive):
        from src.aero.flexwing.adaptive import AdaptiveSettings

        adaptive = AdaptiveSettings(tol_root_moment=args.tol, tol_tip=args.tol)
    sim = FlexWingSim(n_modes=None if args.full_fe else args.modes, aero_mode=args.aero, deform_scale=args.deform_scale,
                      turbulence=args.turbulence, adaptive=adaptive)
    case = "gusts" + ("_full_fe" if args.full_fe else ("_modal" if args.no_adaptive else "")) \
        + ("" if args.turbulence == "light" else f"_{args.turbulence}") + ("" if args.aero == "vlm" else "_strip")
    sim.color_max = COLOR_MAX
    out = _Path(args.out) if args.out else _Path(__file__).resolve().parent / "results" / case
    do_sim = not (args.render_only or args.assemble_only)
    res = True
    if do_sim:
        rec = wclips.StepRecorder(sim)
        want_video, args.video = args.video, False          # the recording is made from the saved states below, not during the run
        machine0 = ms.snapshot()      # machine state before and after the physics (machine_state.json, the panel's machine line)
        res = run_material("flexible_wing", args, sim, example_dir=_Path(__file__).resolve().parent, case=case, camera=beside_panel(sim.camera()), rows=rows,
                           summary=summary, plot=plot, camera_fn=lambda s, fr: beside_panel(s.camera(fr)))
        if not args.interactive:
            ms.save(out, machine0, ms.snapshot())
        # the adaptive model logs the elastic state in the full FE DOFs (its basis grows): replay with the full beam
        n_saved = None if (args.full_fe or sim.adaptive) else args.modes
        idx = wclips.save_states_of_run(out, sim, rec, dict(n_modes=n_saved, aero=args.aero, turbulence=args.turbulence, case=case,
                                                            adaptive=bool(sim.adaptive),
                                                            struct_label=(f"adaptive ROM {sim.cfg.wing.sizes[0]}+{sim.cfg.wing.sizes[1]}"
                                                                          f" · {sim.ac.fom_steps} FE steps") if sim.adaptive else None))
        print(f"  states: {idx['mb']} MB, {idx['n_frames']} control steps -> {out / 'states'}")
        args.video = want_video
    if args.video or args.render_only or args.assemble_only:
        if not args.assemble_only:
            info = wclips.render_clips(out, rows, only=("main", "closeup") + (("closeup_slowmo",) if args.slowmo else ()), machine_state=args.machine_state)
            print(f"  clips: close-up red end {100 * info['red_end_99th_percentile']:.3f} %, gust window {info['gust_window']}, render {info['render_s']:.0f} s")
        a = wclips.assemble(out, slowmo=args.slowmo)
        print(f"  videos {out / 'video_clean.mp4'} and video_detailed.mp4: {a['seconds']:.1f} s ({a['frames']} frames) from the clips")
    return res


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
