"""Catalog of all Physics Dogma examples and their CLI parameter schemas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ParamKind = Literal["bool", "select", "int", "float", "text"]


@dataclass(frozen=True)
class ParamSpec:
    """Description of a single CLI flag exposed in the Streamlit GUI.

    Set ``flag=""`` for positional arguments (space-separated tokens).
    """

    flag: str
    label: str
    kind: ParamKind
    default: Any
    choices: tuple[str, ...] = ()
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    help: str = ""
    omit_if_default: bool = True
    variants: tuple[str, ...] | None = None


@dataclass(frozen=True)
class VariantSpec:
    """Alternative runnable script for an example."""

    id: str
    label: str
    script: str
    description: str = ""
    cwd: str | None = None


@dataclass(frozen=True)
class ExampleSpec:
    """Metadata and CLI specification for one simulator example."""

    id: str
    panel: str
    title: str
    category: str
    script: str
    description: str
    readme: str | None
    results_dirs: tuple[str, ...]
    params: tuple[ParamSpec, ...] = ()
    variants: tuple[VariantSpec, ...] = ()
    requires_cuda_warp: bool = False
    cwd: str | None = None
    hardware_note: str = ""


EXAMPLES: tuple[ExampleSpec, ...] = (
    ExampleSpec(
        id="a_tennis_ball",
        panel="(a)",
        title="Tennis Ball Drop",
        category="Solids & FEM",
        script="examples/a_tennis_ball/tennis_ball.py",
        description=(
            "Pressurised hollow tennis ball dropped from 1.80 m onto a rigid floor. "
            "Uses T10 linear FEM on a floating frame with a self-verifying POD ROM by default "
            "(or a neo-Hookean nonlinear variant)."
        ),
        readme="examples/a_tennis_ball/README.md",
        results_dirs=("examples/a_tennis_ball/results",),
        variants=(
            VariantSpec(
                id="linear",
                label="Linear FEM / Self-verifying ROM",
                script="examples/a_tennis_ball/tennis_ball.py",
                description="Floating-frame T10 linear FEM with POD ROM and adaptive check.",
            ),
            VariantSpec(
                id="nonlinear",
                label="Nonlinear FEM (neo-Hookean)",
                script="examples/a_tennis_ball/tennis_ball_nonlinear.py",
                description="Compressible neo-Hookean hollow sphere drop.",
            ),
        ),
        params=(
            ParamSpec("--impacts", "Impacts", "int", 5, min_value=1, max_value=20, step=1,
                      help="Number of ground impacts to simulate."),
            ParamSpec("--band", "ITF stiffness band", "select", "mid", choices=("low", "mid", "high"),
                      help="Young's modulus band from ITF slow-compression test."),
            ParamSpec("--rom-r", "ROM modes (r)", "int", 40, min_value=4, max_value=200, step=4,
                      variants=("linear",), help="Initial POD mode count for the reduced model."),
            ParamSpec("--full", "Full linear FEM (no ROM)", "bool", False, variants=("linear",),
                      help="Run the full T10 model instead of the reduced model."),
            ParamSpec("--no-adaptive", "Pure ROM (disable self-verification)", "bool", False,
                      variants=("linear",), help="Skip checking ROM steps against the full model."),
            ParamSpec("--arm", "Arm mode", "select", "kinematic", choices=("kinematic", "dynamic"),
                      variants=("linear",), help="Kinematic display or torque-coupled Panda release."),
            ParamSpec("--video", "Render MP4 videos", "bool", False,
                      help="Also render video_clean.mp4 and video_detailed.mp4."),
            ParamSpec("--out", "Custom output directory", "text", "",
                      help="Optional output folder path (relative to repo root or absolute)."),
        ),
    ),
    ExampleSpec(
        id="b_bluevua",
        panel="(b)",
        title="Bluevua Water Purifier",
        category="Fluids (LBM)",
        script="examples/b_bluevua/bluevua.py",
        description=(
            "Countertop RO water purifier (Bluevua ROPOT) filling a glass carafe from a raw-water "
            "tank via two port-coupled free-surface D3Q19 LBM lattices."
        ),
        readme="examples/b_bluevua/README.md",
        results_dirs=("examples/b_bluevua/results",),
        params=(
            ParamSpec("--backend", "Backend", "select", "auto", choices=("auto", "cpu", "warp"),
                      help="LBM compute backend. 'auto' picks Warp on NVIDIA CUDA GPUs or C++ ('cpu') on non-CUDA systems (Taichi LBM lacks ports)."),
            ParamSpec("--t-max", "Max sim time (s)", "float", 60.0, min_value=0.1, max_value=600.0, step=1.0),
            ParamSpec("--dx", "Carafe lattice spacing (m)", "float", 0.005, min_value=0.001, max_value=0.02, step=0.001),
            ParamSpec("--fps", "Control steps / s", "float", 24.0, min_value=1.0, max_value=120.0, step=1.0),
            ParamSpec("--arm", "Arm mode", "select", "kinematic", choices=("kinematic", "dynamic")),
            ParamSpec("--fast", "Fast mode (no realtime lock)", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
        hardware_note="`auto` picks Warp on NVIDIA CUDA GPUs and C++ (`cpu`) on non-CUDA systems (Taichi LBM has no ports).",
    ),
    ExampleSpec(
        id="c_beer_pong",
        panel="(c)",
        title="Beer Pong",
        category="Fluids (LBM)",
        script="examples/c_beer_pong/beer_pong.py",
        description=(
            "Franka Panda throws a ping-pong ball that bounces on a table and lands in a footed "
            "goblet of beer modelled by free-surface D3Q19 LBM."
        ),
        readme="examples/c_beer_pong/README.md",
        results_dirs=("examples/c_beer_pong/results",),
        params=(
            ParamSpec("--backend", "LBM backend", "select", "auto", choices=("auto", "taichi", "cpu", "warp")),
            ParamSpec("--ball-model", "Ball model", "select", "shell", choices=("shell", "rom")),
            ParamSpec("--shell-backend", "Shell FEM backend", "select", "cpp",
                      choices=("cpp", "warp", "python"), omit_if_default=True,
                      help="Engine for the deformable shell ball ('cpp' uses the built native module)."),
            ParamSpec("--coupling", "Fluid-ball coupling", "select", "hydro", choices=("hydro", "lbm")),
            ParamSpec("--n-float", "Already floating balls", "int", 0, min_value=0, max_value=10, step=1),
            ParamSpec("--fast", "Fast mode", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
        hardware_note="Shell FEM defaults to the C++ native module; LBM `auto` picks Warp on NVIDIA CUDA GPUs, Taichi on other GPUs, or C++ (`cpu`).",
    ),
    ExampleSpec(
        id="d_can_crush",
        panel="(d)",
        title="Aluminium Can Crush",
        category="Solids & FEM",
        script="examples/d_can_crush/can_crush.py",
        description=(
            "Franka Panda crushes a 355 ml aluminium beverage can using an elastoplastic shell FEM "
            "model across upright, dent, side, and dent-poke scenarios."
        ),
        readme="examples/d_can_crush/README.md",
        results_dirs=("examples/d_can_crush/results",),
        params=(
            ParamSpec("--scenario", "Scenario", "select", "upright",
                      choices=("upright", "dent", "side", "dent_poke")),
            ParamSpec("--backend", "Backend", "select", "auto", choices=("auto", "cpu", "warp"),
                      help="Shell backend: 'auto' picks Warp on NVIDIA CUDA GPUs or C++ ('cpu') on non-CUDA systems."),
            ParamSpec("--fast", "Fast mode", "bool", False),
            ParamSpec("--fast-dent", "Fast GPU dent diagnostics (Warp only)", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
        hardware_note="`auto` picks Warp on NVIDIA CUDA GPUs and C++ (`cpu`) on non-CUDA systems (no Taichi shell engine).",
    ),
    ExampleSpec(
        id="e_sandwich_beam",
        panel="(e)",
        title="Sandwich Beam FEM & Vibration",
        category="Solids & FEM",
        script="scripts/mechanics/run_sandwich_beam_verification.py",
        description=(
            "3D quadratic H20 FEM verification of an aluminium-foam sandwich cantilever against "
            "Allen (1969) theory, plus undamped free-vibration release and analytical reference."
        ),
        readme=None,
        results_dirs=("results/studies/sandwich_beam",),
        variants=(
            VariantSpec(
                id="static",
                label="Static Verification (H20 FEM)",
                script="scripts/mechanics/run_sandwich_beam_verification.py",
                description="Compares 3D H20 FEM tip deflection against thin- and thick-face theory.",
            ),
            VariantSpec(
                id="release",
                label="Free Vibration Release",
                script="scripts/mechanics/sandwich_release.py",
                description="250 mm cantilever, 100 N preload and instantaneous release.",
            ),
            VariantSpec(
                id="theory",
                label="Analytical Beam Theory",
                script="scripts/mechanics/sandwich_release_theory.py",
                description="Independent analytical two-field sandwich cantilever model.",
            ),
        ),
        params=(
            ParamSpec("--refine", "Refined mesh (first 10 ms)", "bool", False, variants=("release",),
                      help="Run the second refined mesh level."),
        ),
    ),
    ExampleSpec(
        id="f_lbm_torricelli",
        panel="(f)",
        title="LBM Torricelli / Bernoulli Orifice",
        category="Fluids (LBM)",
        script="scripts/mpm_lbm/validate_lbm_torricelli.py",
        description=(
            "Free-surface LBM validation: a square tank draining through a floor orifice checked "
            "against Bernoulli jet velocity and Torricelli discharge laws."
        ),
        readme=None,
        results_dirs=("results/studies/torricelli",),
        params=(
            ParamSpec("--backend", "Backend", "select", "auto", choices=("auto", "cpu", "warp"),
                      help="LBM backend: 'auto' picks Warp on NVIDIA CUDA GPUs or C++ ('cpu') on non-CUDA systems."),
            ParamSpec("--t-max", "Max sim time (s)", "float", 2.0, min_value=0.1, max_value=30.0, step=0.25),
            ParamSpec("--plot-only", "Plot only (reuse saved data)", "bool", False),
            ParamSpec("--force", "Force recompute", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
    ),
    ExampleSpec(
        id="g_space_pingpong",
        panel="(g)",
        title="Space Ping-Pong",
        category="Robotics & Control",
        script="examples/g_space_pingpong/space_pingpong.py",
        description=(
            "Franka Panda keeps a ping-pong ball bouncing on a rigid paddle across four gravity and "
            "atmosphere environments: Earth, Mars, Moon, and orbit."
        ),
        readme="examples/g_space_pingpong/README.md",
        results_dirs=("examples/g_space_pingpong/results",),
        params=(
            ParamSpec("--env", "Environment", "select", "earth",
                      choices=("earth", "mars", "moon", "orbit", "all")),
            ParamSpec("--t-end", "Duration (s)", "float", 5.0, min_value=0.5, max_value=60.0, step=0.5),
            ParamSpec("--apex", "Target bounce apex (m)", "float", 0.35, min_value=0.1, max_value=2.0, step=0.05),
            ParamSpec("--arm", "Arm mode", "select", "kinematic", choices=("kinematic", "dynamic")),
            ParamSpec("--no-magnus", "Disable Magnus lift", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
    ),
    ExampleSpec(
        id="h_rail_vibration",
        panel="(h)",
        title="Rail Joint Vibration",
        category="Solids & FEM",
        script="scripts/mechanics/run_rail_joint_vibration.py",
        description=(
            "Passenger rail vehicle crossing dipped rail joints every 25 m: frequency response sweep, "
            "suspension dynamics, and optional native-vs-Python check."
        ),
        readme=None,
        results_dirs=("results/studies/rail_joint",),
        params=(
            ParamSpec("--backend", "Time-loop backend", "select", "auto",
                      choices=("auto", "native", "python")),
            ParamSpec("--v-max", "Max sweep speed (km/h)", "float", 0.0, min_value=0.0, max_value=400.0, step=10.0,
                      help="Leave at 0 to use the script default."),
            ParamSpec("--plot-only", "Plot only (reuse saved data)", "bool", False),
            ParamSpec("--dt-check", "Run time-step convergence check", "bool", False),
            ParamSpec("--backend-check", "Compare native vs Python backend", "bool", False),
            ParamSpec("--video-states", "Save video states at bounce resonance", "bool", False),
        ),
    ),
    ExampleSpec(
        id="i_finray_nonlinear",
        panel="(i)",
        title="Nonlinear Fin Ray Grasp",
        category="Solids & FEM",
        script="examples/i_finray_nonlinear/benchmark.py",
        description=(
            "Compressible neo-Hookean H20 Fin Ray finger closing against a 20 mm rigid cylinder: "
            "compares video linear, matched linear, full neo-Hookean, CMS+POD, and cubature ROM."
        ),
        readme="examples/i_finray_nonlinear/README.md",
        results_dirs=("examples/i_finray_nonlinear",),
        cwd="examples/i_finray_nonlinear",
        variants=(
            VariantSpec(
                id="benchmark",
                label="Quasi-static ROM Benchmark",
                script="examples/i_finray_nonlinear/benchmark.py",
                cwd="examples/i_finray_nonlinear",
                description="Compares linear, full neo-Hookean, CMS+POD, and cubature ROM.",
            ),
            VariantSpec(
                id="dynamic_grasp",
                label="1 s Transient Cylinder Closure",
                script="examples/i_finray_nonlinear/dynamic_grasp.py",
                cwd="examples/i_finray_nonlinear",
                description="Dynamic transient cylinder grasp experiment.",
            ),
        ),
        params=(),
    ),
    ExampleSpec(
        id="j_ssdem_hourglass",
        panel="(j)",
        title="SSDEM Hourglass Flip",
        category="Granular (DEM/MPM)",
        script="examples/ssdem_hourglass/run.py",
        description=(
            "Franka Panda rotates a sealed glass hourglass containing 3,468 spheres (2.4 mm) "
            "using the Warp GPU SSDEM contact solver."
        ),
        readme="examples/ssdem_hourglass/README.md",
        results_dirs=("examples/ssdem_hourglass/results",),
        requires_cuda_warp=True,
        hardware_note="Requires NVIDIA Warp (`warp-lang`) with a CUDA-capable NVIDIA GPU.",
        params=(
            ParamSpec("--particles", "Particles", "int", 3468, min_value=100, max_value=5000, step=100),
            ParamSpec("--substeps", "DEM substeps / 20 ms", "int", 140, min_value=20, max_value=400, step=10),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--render-only", "Render from saved states only", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
    ),
    ExampleSpec(
        id="k_drone_delivery",
        panel="(k)",
        title="Drone Parcel Delivery",
        category="Aero & Marine",
        script="examples/k_drone_delivery/drone_delivery.py",
        description=(
            "PX4 x500 quadrotor carrying a soft parcel in a Fin Ray gripper hovers next to the "
            "Panda's station for an autonomous handoff."
        ),
        readme="examples/k_drone_delivery/README.md",
        results_dirs=("examples/k_drone_delivery/results",),
        params=(
            ParamSpec("--full", "Full FEM parcel (no ROM)", "bool", False),
            ParamSpec("--no-adaptive", "Pure ROM (disable self-verification)", "bool", False),
            ParamSpec("--coupling", "Coupling engine", "select", "native", choices=("native", "python")),
            ParamSpec("--fast", "Fast mode", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
    ),
    ExampleSpec(
        id="l_flexible_wing",
        panel="(l)",
        title="Flexible Wing Motor Glider",
        category="Aero & Marine",
        script="examples/l_flexible_wing/flexible_wing.py",
        description=(
            "2.4 m RC motor glider with a flexible composite wing (modal FEM beam + vortex lattice "
            "with Wagner lag) flying through gusts, turns, Dryden turbulence, and a 2 g pull-up."
        ),
        readme="examples/l_flexible_wing/README.md",
        results_dirs=("examples/l_flexible_wing/results",),
        params=(
            ParamSpec("--turbulence", "Turbulence level", "select", "light",
                      choices=("light", "moderate", "severe")),
            ParamSpec("--deform-scale", "Visual deformation scale", "float", 1.0,
                      min_value=1.0, max_value=20.0, step=0.5),
            ParamSpec("--modes", "Modes per wing half", "int", 6, min_value=2, max_value=24, step=1),
            ParamSpec("--full-fe", "Full FE wing beam (reference)", "bool", False),
            ParamSpec("--no-adaptive", "Pure modal ROM (no FE check)", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
    ),
    ExampleSpec(
        id="m_cloth",
        panel="(m)",
        title="Cloth Handkerchief Manipulation",
        category="Cloth & Hair",
        script="examples/m_cloth/cloth.py",
        description=(
            "Dynamic Franka Panda pinches a cotton handkerchief hanging over a steel rail, lifts "
            "it off, carries it, and folds it onto the table."
        ),
        readme="examples/m_cloth/README.md",
        results_dirs=("examples/m_cloth/results",),
        params=(
            ParamSpec("--solver", "Cloth solver", "select", "mujoco",
                      choices=("mujoco", "vbd", "ipc-newton", "isaac")),
            ParamSpec("--N", "Nodes per side", "int", 61, min_value=11, max_value=121, step=2),
            ParamSpec("--t-end", "Duration (s)", "float", 0.0, min_value=0.0, max_value=30.0, step=0.5,
                      help="Leave at 0 to use the solver default."),
            ParamSpec("--python", "Python reference engine (slow)", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
    ),
    ExampleSpec(
        id="n_boat",
        panel="(n)",
        title="Boats on Waves",
        category="Aero & Marine",
        script="examples/n_boat/boat.py",
        description=(
            "WAM-V 16 USV autonomous mission in a JONSWAP irregular sea (default reduced model) "
            "or Wigley III validation hull (ROM or full LBM wave basin)."
        ),
        readme="examples/n_boat/README.md",
        results_dirs=("examples/n_boat/results",),
        hardware_note=(
            "Default reduced-model modes (`wamv` and `wigley` without `--full`) run on CPU without CUDA. "
            "The `--full` LBM wave basin requires NVIDIA Warp/CUDA."
        ),
        params=(
            ParamSpec("--vessel", "Vessel", "select", "wamv", choices=("wamv", "wigley")),
            ParamSpec("--duration", "Duration (s)", "float", 0.0, min_value=0.0, max_value=120.0, step=1.0,
                      help="Leave at 0 to use the vessel default."),
            ParamSpec("--calm", "Calm water", "bool", False),
            ParamSpec("--full", "Full LBM wave basin (requires NVIDIA Warp)", "bool", False),
            ParamSpec("--case", "Output case name", "text", ""),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
        ),
    ),
    ExampleSpec(
        id="o_rov",
        panel="(o)",
        title="BlueROV2 Subsea Inspection",
        category="Aero & Marine",
        script="examples/o_rov/rov.py",
        description=(
            "BlueROV2 Heavy inspecting a subsea structure at 250 m depth using a reduced Fossen "
            "model identified from LBM tow runs and Capytaine added mass."
        ),
        readme="examples/o_rov/README.md",
        results_dirs=("examples/o_rov/results",),
        params=(
            ParamSpec("--params", "Hydrodynamic coefficient set", "select", "identified",
                      choices=("identified", "von_benzon", "wu")),
            ParamSpec("--duration", "Duration (s)", "float", 0.0, min_value=0.0, max_value=120.0, step=1.0,
                      help="Leave at 0 to use the script default."),
            ParamSpec("--no-tether", "Disable tether forces", "bool", False),
            ParamSpec("--bollard", "Use bollard thruster model", "bool", False),
            ParamSpec("--case", "Output case name", "text", ""),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
        ),
    ),
    ExampleSpec(
        id="p_hair",
        panel="(p)",
        title="Hair Tress Dynamics",
        category="Cloth & Hair",
        script="examples/p_hair/hair.py",
        description=(
            "Dynamic Franka Panda holds a hair tress (straight, curly, or long) by its clamp, "
            "lifts it, swings it sideways, and lets it settle."
        ),
        readme="examples/p_hair/README.md",
        results_dirs=("examples/p_hair/results",),
        params=(
            ParamSpec("--hair", "Hair type", "select", "straight", choices=("straight", "curly", "long")),
            ParamSpec("--engine", "Physics engine", "select", "cpu", choices=("cpu", "gpu"),
                      help="'gpu' uses the NVIDIA Warp solver."),
            ParamSpec("--fibres", "Number of fibres", "int", 0, min_value=0, max_value=500, step=2,
                      help="Leave at 0 for preset default (32 straight, 16 curly, 14 long)."),
            ParamSpec("--t-end", "Duration (s)", "float", 0.0, min_value=0.0, max_value=30.0, step=0.5,
                      help="Leave at 0 to use the preset default."),
            ParamSpec("--python", "Python reference engine (slow)", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
    ),
    ExampleSpec(
        id="q_sports_ball_rom",
        panel="(q)",
        title="Five Sports-Ball ROM Agent Experiment",
        category="Agent Experiments",
        script="examples/q_sports_ball_rom/verify.py",
        description=(
            "Recompute dynamical and statistical verification checks for the five-agent sports-ball "
            "property-estimation and ROM-selection study (basketball, soccer, volleyball, handball, futsal)."
        ),
        readme="examples/q_sports_ball_rom/README.md",
        results_dirs=("examples/q_sports_ball_rom/live_results",),
        cwd="examples/q_sports_ball_rom",
        variants=(
            VariantSpec(
                id="verify",
                label="Verify Saved Results",
                script="examples/q_sports_ball_rom/verify.py",
                cwd="examples/q_sports_ball_rom",
                description="Recomputes checks and exports live_results/summary.csv.",
            ),
            VariantSpec(
                id="run",
                label="Run Live Agents (requires APIs)",
                script="examples/q_sports_ball_rom/run.py",
                cwd="examples/q_sports_ball_rom",
                description="Runs live inference backends (api, meta, microsoft, openai, nvidia).",
            ),
        ),
        params=(
            ParamSpec("", "Providers (space-separated)", "text", "api meta microsoft openai nvidia",
                      variants=("run",), omit_if_default=False,
                      help="Positional provider names passed to run.py."),
        ),
    ),
    ExampleSpec(
        id="j_ssdem_box",
        panel="Extra",
        title="SSDEM Box Pouring & Galton Board",
        category="Granular (DEM/MPM)",
        script="examples/j_ssdem_box/ssdem_box.py",
        description=(
            "Franka Panda tips a filled box through 135 degrees to pour spheres into a tray "
            "(or through a Galton board). Compiles and runs the C++ SSDEM engine on CPU."
        ),
        readme="examples/j_ssdem_box/README.md",
        results_dirs=("examples/j_ssdem_box/results",),
        hardware_note=(
            "Defaults to `--backend cpu` here because `cuda` requires `nvcc` and an NVIDIA GPU. "
            "The `--galton` mode requires CUDA."
        ),
        params=(
            ParamSpec("--backend", "Backend", "select", "cpu", choices=("cpu", "cuda"),
                      omit_if_default=False, help="Use 'cuda' on NVIDIA GPUs with nvcc, or 'cpu' on non-CUDA systems."),
            ParamSpec("--packing", "Packing", "select", "small_dense",
                      choices=("grid", "compact", "hcp", "fine", "small", "small_dense")),
            ParamSpec("--particles", "Particles", "int", 0, min_value=0, max_value=5000, step=50,
                      help="Leave at 0 for packing default."),
            ParamSpec("--substeps", "DEM substeps / 20 ms", "int", 0, min_value=0, max_value=400, step=10,
                      help="Leave at 0 for packing default."),
            ParamSpec("--galton", "Galton board (CUDA only)", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--render-only", "Render from saved states only", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
    ),
    ExampleSpec(
        id="mpm_sand",
        panel="Extra",
        title="DP MPM Sand & Gravel Pouring",
        category="Granular (DEM/MPM)",
        script="examples/mpm_sand/mpm.py",
        description=(
            "Rigid Franka Panda pours Drucker-Prager sand or gravel from a cup or grabs into a "
            "granular pile using MLS-MPM (Taichi GPU / Warp / C++)."
        ),
        readme="examples/mpm_sand/README.md",
        results_dirs=("examples/mpm_sand/results",),
        params=(
            ParamSpec("--scene", "Scene", "select", "pour", choices=("pour", "grab")),
            ParamSpec("--material", "Material", "select", "sand", choices=("sand", "gravel")),
            ParamSpec("--backend", "Backend", "select", "auto", choices=("auto", "cpu", "warp"),
                      help="MPM backend: 'auto' picks Warp on NVIDIA CUDA GPUs, Taichi on other GPUs, or C++ ('cpu')."),
            ParamSpec("--t-max", "Max sim time (s)", "float", 60.0, min_value=0.1, max_value=300.0, step=1.0),
            ParamSpec("--fast", "Fast mode", "bool", False),
            ParamSpec("--video", "Render MP4 videos", "bool", False),
            ParamSpec("--out", "Custom output directory", "text", ""),
        ),
        hardware_note="`auto` picks Warp on NVIDIA CUDA GPUs, Taichi on other GPUs, or C++ (`cpu`).",
    ),
)

_BY_ID: dict[str, ExampleSpec] = {ex.id: ex for ex in EXAMPLES}


def get_examples() -> tuple[ExampleSpec, ...]:
    """Return all registered simulator examples in catalog order."""
    return EXAMPLES


def get_example(example_id: str) -> ExampleSpec:
    """Look up an example specification by ID."""
    return _BY_ID[example_id]


def get_categories() -> list[str]:
    """Return unique example categories preserving catalog order."""
    seen: list[str] = []
    for ex in EXAMPLES:
        if ex.category not in seen:
            seen.append(ex.category)
    return seen


def resolve_script(example: ExampleSpec, variant_id: str | None = None) -> tuple[str, str | None]:
    """Return ``(script_rel_path, cwd_rel_path)`` for an example and optional variant ID."""
    if variant_id and example.variants:
        for var in example.variants:
            if var.id == variant_id:
                return var.script, (var.cwd if var.cwd is not None else example.cwd)
    return example.script, example.cwd


def active_params(example: ExampleSpec, variant_id: str | None = None) -> list[ParamSpec]:
    """Return the parameter specs applicable to the selected variant."""
    if variant_id is None and example.variants:
        variant_id = example.variants[0].id
    out: list[ParamSpec] = []
    for p in example.params:
        if p.variants is None or variant_id in p.variants:
            out.append(p)
    return out


def repo_path(repo_root: Path, rel: str | None) -> Path | None:
    """Resolve a repository-relative path if provided."""
    if not rel:
        return None
    return (repo_root / rel).resolve()
