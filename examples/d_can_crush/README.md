# Can crush: explicit shell FEM with plasticity and self contact

The current robot squeeze and platen examples use frictionless normal contact by default, including contact between folded can walls. Historical results below use the friction coefficients recorded with each experiment.

Axial crush of an empty US 355 ml aluminium beverage can (202/211) between two rigid platens (bottom fixed, top moving down)
with the new shell engine `src/shell/`. This stage is the engine plus a headless run (`crush_run.py`); the Panda scenes (the robot
crushing the can as hard as it can) are in `can_crush.py`, section "Panda scenarios" below.

## Method

* Engine (`src/shell/`, documentation in its docstring): Belytschko-Lin-Tsay 4-node shell, one-point in-plane integration, 5 Gauss points
  through the thickness, corotational frame, Flanagan-Belytschko hourglass vectors with stiffness-type resistance, plane-stress J2 plasticity
  with tabulated isotropic hardening (radial return), explicit central differences, thickness per element, rotary inertia scaling, uniform
  and selective mass scaling, kinematic rigid plane contact with Coulomb friction (platen force reported), node-to-triangle penalty self
  contact with thickness offset and grid broad phase, seeded imperfections, energy bookkeeping.
* Three engines with the same algorithm: numpy reference (`reference.py`), C++/OpenMP (`cpp/src/shell.cpp`, double, equals the reference
  to 1e-15 in positions), Warp (`warp_engine.py`, float32, pair rebuild every 10 steps, CUDA graphs of 100 steps, 3 kernels per step since the 2026-11-15 speed-up below). There is no Taichi
  engine for shells (not required). Backend choice: `src.shell.select_backend` (auto = warp, cpp, python; `$SIM_BACKEND` is honoured).
* Can (`can_model.py`): one surface of revolution from `references.md` (OD 66.0 mm, height 122.3 mm, thin wall 0.103 mm, neck 0.18 mm,
  dome 0.29 mm, lid 0.224 mm, linear thickness transitions). Body 3004-H19 (E 69 GPa, nu 0.33, 2720 kg/m3, Voce 254 + 25 (1 - exp(-60 ep)) MPa);
  lid 5182-H19 (yield 393 MPa, Voce +60 MPa, rate 30; our estimate). Left out or assumed (all tagged E in the references): the central 20 mm
  of dome and lid (hole, free edge), no flange, seam, countersink or tab, cosine neck taper to 53 mm, dome as a smooth arch, **the foot between
  standing ring and wall is a quarter ellipse 9.1 mm wide and 10 mm high (not sourced, see the foot study)**. Imperfection: random normal
  offsets of 0.1 t (t = 0.103 mm) on the sidewall. Platens: friction 0.2, self contact friction 0.2.
* Run: `python examples/d_can_crush/crush_run.py --backend warp --h-circ 2 --h-ax 1 --speed 0.5 --target-dt 1.5e-7 --travel 20 --out results/x`;
  studies `studies.py`, figures `make_figures.py`, throughput `benchmark_backends.py`. Tests: `tests/test_shell_*.py` (25 tests, all pass).

## Verification of the engine (each has a test)

| check | result | reference |
|---|---|---|
| membrane patch test, distorted mesh | uniform global stress to 3e-4 | exact |
| rigid rotation (1.5 rad) | no strain (< 1e-6) | exact |
| cantilever under end moment, M = 0.25, 0.75, 1.0 x 2 pi EI/L (Sze, Liu, Lo 2004), 24 x 2 elements | tip u, w within 1e-4 L of the exact circle arc (full circle: u = -12.001, w = 0.0002 for L = 12) | analytic |
| pinched hemisphere, 18 degree hole (MacNeal-Harder linear) F = 2 | u = 0.0966 (48x12), 0.0955 (64x16), 0.0939 (96x24) | 0.0924 |
| uniaxial tension, Voce and linear hardening | strain = sigma/E + ep on the hardening curve, 1 % | table |
| plastic cantilever, free width | elastic curvature 1 %; at 0.9 Mp curvature 2.5 % below the continuum law (7 Gauss points); no static state above Mp = sy b t^2/4 | theory |
| thin cylinder R/t = 100 axial buckling | perfect shell peak 0.976 of 0.605 E t/R (= 0.976 sigma_cl); modal imperfection 0.2 t: peak 0.93, 0.65, 0.61, 0.59, 0.63, 0.69, 0.83 for half-wavelengths 20, 12, 10, 8.6, 7.5, 6.7, 5.5 mm: minimum at 8.6 mm | classical 1.72 sqrt(R t) = 8.6 mm |
| aluminium tube R 30 mm, t 1 mm crush, 3 mm mesh (test) | mean load inside 0.8 to 1.8 x Alexander 11.6 kN, interpenetration < 0.3 of the offset, energy balance < 6 % | Alexander 1960, Abramowicz-Jones 1984 (13.1 kN) |
| C++ vs numpy | positions equal to 1e-15, energies to 1e-9 (plastic, platen friction, self contact) | |
| Warp vs C++ | positions 5e-4 relative to the displacement, forces 2e-3, same pair counts | float32 |

Not done: the slit annular plate benchmark; large deflection numbers of the pinched hemisphere were not compared (I could not verify the
published values). A quarter model of a cylinder with symmetry masks gave a spurious localisation at the symmetry planes, so all cylinder tests
use the full circumference.

## Results (system always: 355 ml can, shell thicknesses above, Warp float32, random imperfection 0.1 t seed 1, platen friction 0.2)

Full table of every run: `results/tables.md`. Figures in `results/`: `force_displacement.png`, `mesh_convergence.png`, `sensitivity.png`,
`foot_sensitivity.png`, `energy_balance.png`, `snapshots.png`.

**Mesh convergence** (platen 1 m/s, 20 mm, no mass scaling; peak is smoothed over 0.2 mm; "mean" = mean load between 5 and 20 mm travel):

| mesh circ x axial (mm) | elements | peak (N) | mean 5-20 mm (N) | mean 10-20 mm (N) | hourglass / internal |
|---|---|---|---|---|---|
| 2 x 2 | 8424 | 1354 | 814 | 792 | 0.29 |
| 2 x 1 | 16744 | 1228 | 604 | 578 | 0.24 |
| 2 x 0.5 | 33488 | 1290 | 508 | 436 | 0.20 |
| 1.5 x 0.75 | 30100 | 1298 | 506 | 467 | 0.20 |
| 1 x 1 | 33488 | 1177 | 443 | 391 | 0.22 |
| 1 x 0.5 | 66976 | 1268 | 352 | 285 | 0.17 |

The 0.5 mm of the references is only reached in the axial direction (the structured revolved mesh keeps the ring count); 0.25 mm was not run.

**Against experiment** (`references.md`, tags S/D/E): the measured empty-can peak is 1.263 to 1.300 kN (S, Hanafusa 1996, 3 lots; US specification
0.89 to 1.34 kN, S). Ours: 1.18 to 1.35 kN on all meshes (within 9 % of the mean experimental value). **But this agreement is not robust**: the peak is
set by the collapse of the can foot, not by sidewall buckling: it does not change with imperfection amplitude 0 to 0.3 t (1215 to 1228 N), and it
changes from 0.77 kN to 1.23 kN to 2.04 kN when the unsourced foot height is 5, 10, 15 mm. The classical sidewall load (2.78 kN, 0.39 knockdown 1.09 kN by NASA SP-8007)
is not reached before the foot gives way. The peak displacement is 3.5 to 4.8 mm against a guess of 0.2 to 0.6 mm (E in the references): the compliance of
our foot is probably too high (disagreement). Post-peak: force drops to 440 to 600 N and settles; the mean over the plateau falls with mesh refinement
from 814 N to 352 N (mean 10-20 mm: 285 N), inside the theory window of 250 to 460 N (D/E, not a measurement; there is no published curve of an empty 355 ml
can). The plateau still depends on the hourglass coefficient: on the finest mesh x0.25 gives 292 N, x1 352 N, x4 610 N, so the mean load is uncertain by about +-25 %.
Fold pattern: the first collapse is at the foot, then irregular diamond folds in the lower third with the can leaning sideways (`snapshots.png`);
the references give no primary description to compare with (only the expectation of diamond folds below the neck or an axisymmetric squat of the dome).

**Quasi-static check, speed and mass scaling** (mesh 2 x 1): kinetic / internal energy (max after the first 5 %) is 0.207, 0.035, 0.007, 0.006 for platen speed 2, 1, 0.5, 0.25 m/s;
peak 1526, 1228, 1151, 1154 N, mean 659, 604, 571, 548 N. Uniform mass factors 4, 16, 64 are not acceptable (peak 1528, 2054, 1657 N; kinetic / internal 0.08, 0.45, 3.3).
Selective scaling to an element step of 1.5e-7 s (adds 6 % mass, only to the tiny elements next to the central holes) changes the peak by -1.4 % and the mean by -1 % at 1 m/s.
Production setting: speed 0.5 m/s with target dt 1.5e-7 s (kinetic / internal 0.007): peak 1152 N, mean 594 N. Halving the speed (0.25 m/s): peak 1143 N (-0.8 %),
mean 533 N (-10 %); halving the scaling (7.5e-8 s): peak 1151 N (-0.1 %), mean 571 N (-4 %). The seed to seed scatter of the mean is 564 to 609 N, so these
differences are of the size of the fold-pattern scatter. Mass scaling plus a proportionally lower speed is an exact symmetry (identical results, identical step count; study `realtime`), so it
cannot buy speed: the step count of a quasi-static crush is fixed by the kinetic-energy criterion.

Other sensitivities (mesh 2 x 1): platen friction 0 / 0.2 / 0.4: peak 1147 / 1228 / 1272 N, mean 538 / 604 / 554 N. Energy balance error of every run below 3.7 %
(external work against kinetic + internal + hourglass + contact dissipation + contact potential).

## Real time (physics alone)

Throughput on the can (4000 steps after a 3000 step warm-up, the can mid crush, no mass scaling; `benchmark_backends.py`, result files deleted 2026-11-01). **GPU shared with other users, 88 to 100 % utilised by them at all times** (nvidia-smi), CPU load average about 10:

| mesh (mm) | elements | backend | steps/s | element updates/s | simulated time / wall time |
|---|---|---|---|---|---|
| 2 x 2 | 8424 | Warp RTX 5070 Ti | 20400 | 1.7e8 | 1.9e-3 |
| 2 x 2 | 8424 | C++ 16 threads (OpenMP) | 2380 | 2.0e7 | 2.2e-4 |
| 2 x 2 | 8424 | numpy | 14 | 1.2e5 | 1.3e-6 |
| 2 x 1 | 16744 | Warp | 16500 | 2.8e8 | 1.3e-3 |
| 2 x 1 | 16744 | C++ | 1230 | 2.0e7 | 9.7e-5 |
| 1 x 1 | 33488 | Warp | 9600 | 3.2e8 | 4.3e-4 |
| 1 x 1 | 33488 | C++ | 600 | 2.0e7 | 2.7e-5 |

**The real-time goal for the 2 mm mesh on Warp is not met.** A complete 20 mm crush of the 2 x 2 mesh takes 18 s (33 s at 0.5 m/s without scaling) at kinetic / internal below 1 %; for a press
shown at 20 mm/s (one second of display) that is about 18 to 30 times slower than real time (simulated time / wall time at the physical density is 1.9e-3, but simulated time
is not meaningful here because of the symmetry above). Profile of one step (2 x 2): element kernel 14 us, node kernel 6 us, contact 4 us, pair rebuild 4 us amortised, plane kernel 4 us, total
about 38 us under GPU sharing (fusing five small kernels already took the step from 55 to 38 us). What would close the gap: (1) accept kinetic / internal near 10 % (platen 3x faster, about
3x), (2) a coarser mesh (4 mm: fewer elements and 2x larger dt, about 4x; but the 2 mm mesh already overestimates the mean load by a factor 2, so this needs the reduced model of
the project rules rather than a coarser shell), (3) a fused element + node kernel and a smaller state (about 1.5x), (4) an exclusive GPU. A reduced model (POD of the crush response, or a trained
force-displacement surrogate) is the route that reaches real time; it is not built here.

## Video of the crush

`python examples/d_can_crush/crush_video.py` (stage `run`, then stage `render`; `--stage render` re-renders from the cached run) crushes the can on
Warp with the settings of the mesh sequence (mesh 1.0 x 0.5 mm, 66,976 elements, platen 1 m/s, ramp 1 ms, no mass scaling, imperfection 0.1 t seed 1,
friction 0.2, hourglass (0.02, 0.05, 0.05), foot 10 mm), but to 60 mm of travel and with one snapshot per 0.1 mm of platen travel
(`crush_run.run(snap_every=...)`, the defaults of `run` are unchanged). Every 2 mm it checks `max_interpenetration`, kinetic / internal energy and
finite positions and would stop early if the contact failed. The frames are drawn with the repo's OpenGL renderer (`src/rendering`, headless EGL,
1920 x 1080, 8x MSAA, shadows): shaded can (white to red face strain heatmap since 2026-11-02), two grey steel platens; no inset, no plot and no text on `video_clean.mp4`, the status panel only on `video_detailed.mp4` (the earlier videos had a force against displacement plot with the measured peak load of Hanafusa 1996, 1.28 kN mean of 3 lots, which is in `force_displacement.png`). Outputs: `results/crush_video/video_clean.mp4`, `video_detailed.mp4` (see the pipeline paragraph below), 
`results/crush_stills.png` (0, 3, 10, 20, 40, 60 mm), `results/crush_video.json`. The snapshot cache (about 0.5 GB) is not kept.

**Video pipeline (2026-11-01, on request: simulate first, render clips, assemble one video)**:
`crush_video.py` (default `--stage all`) is three steps. (1) `--stage run`: the crush is simulated and the snapshots are saved as states in
`results/crush_video/states/` (`src/utils/video_pipeline.py`: float32 compressed npz chunks plus `index.json`; 593 snapshots, **427 MB**, about 0.7 MB per snapshot; the force log and meshes are in `static.npz`).
(2) `--render-only`: the clips are drawn from the states without physics: `clips/main_{clean,detailed}.mp4` (platen camera, full frame, 593 frames, 19.8 s, the can with the face heatmap in every view, no mesh lines; the camera is shifted so that the can appears right of the status panel in `detailed`), `clips/closeup_{clean,detailed}.mp4` (the camera dollies in over 1.0 s from the main view to the lower wall, 0.07 m away, while the rate ramps from 383 to 765 times slower than real time; the dark mesh lines fade in at 2.4 mm of platen travel (every 2nd ring line, every axial line), the window runs to 8 mm on a dense time grid (the snapshots are interpolated linearly in between, no repeated frames), true scale; then the lines fade out and the camera dollies back out over 1.0 s; the clip starts and ends on main clip frames, 194 frames) and `clips/plot_force.mp4` (force against platen displacement, animated; in neither video). (3) `--assemble-only`: `results/crush_video/video_clean.mp4` (simulator view only) and `video_detailed.mp4` (the same plus the status panel: simulated object, platen speed, simulated time, travel, force, face strain scale with ">=", playback rate, simulation speed 6.5e-5 times real time, physics alone, shared loaded GPU) are cut from the clips, 23.0 s each: the first 4 main frames, the close-up clip (5.8 s, including both camera moves) and the main view after it (to 60 mm); no hard cut, no text added by the assembler. `clips/plot_force.mp4` is kept as a component clip but is in neither assembled video (user decision: no plots in the videos). No picture-in-picture and no plot on a view. From the first contact on (snapshot 1) the can has its **faces coloured by the face strain**
(mean edge strain |l / l0 - 1| of the quad, `deformation_lines.face_strain`; white 0, #FF0000 at the **99th percentile of all faces of all 593 snapshots, 8.5 %**, larger values stay red, the colour bar end reads ">= 8.5 %"; the largest face strain of the run is 68 %)
and **mesh lines in one plain dark grey** (`EDGE_COLOR`); the wide view draws every 8th ring line and every 4th axial line (stated in the legend), the close-up every 2nd ring line and every axial line. Hidden lines: a z-buffer test on the edge midpoints and a mask of the visible can, so the platen covers the lines behind it.
A change of the drawing or of the edit needs only `--render-only` / `--assemble-only`. Stills: `results/crush_stills.png` (0, 3, 10, 20, 40, 60 mm) and `results/crush_video/still_closeup_*.png`.
The physics of this run took 826 s for 3.73 million steps (1098 s in all), simulated time / wall time 6.5e-5, on the loaded GPU (100 % utilisation, other users' DiffGLE and membrane jobs); rendering the three clips about 10 minutes with other jobs running.

Result: **travel reached 60.0 mm (half of the can height), self contact held**: interpenetration 0.002 to 0.005 of the contact distance at every
check and 0.004 at the end (0.0018 at 20 mm in the mesh sequence), kinetic / internal energy 0.004 at most after the first 5 %, no stop. The video is
**slowed down**: the simulated crush lasts 53 ms (platen at 1 m/s), shown in 19.8 s (371 times slower than the simulated time). Physics alone took
813 s for 3.73 million steps (4590 steps/s): simulated time / wall time 6.5e-5, nowhere near real time (total 1091 s with the checks and snapshots;
rendering 34 s). The GPU was shared: other users' jobs (DiffGLE driver and membrane runs) kept it at 88 to 89 % utilisation by themselves
(nvidia-smi before and after). The force curve beyond 20 mm (new folds, 250 to 550 N) was not part of the mesh sequence and has no experimental reference.

## Panda scenarios (`can_crush.py`)

`python examples/d_can_crush/can_crush.py --scenario {upright,dent,side}` (also `dent_poke`, the earlier one sided poke) (headless: `results/<scenario>/summary.json`, `force.png`, `log.npz`,
stills `still_*.png`; `--video`: the clips and the two assembled videos `video_clean.mp4` and `video_detailed.mp4`, 1920 x 1080 (see below); `--render-only`: steps 2 and 3 from the saved states; `--assemble-only`: step 3; `--all` runs the three (upright, dent, side; the `dent` scenario now ends with the squeeze, the release and the retreat, no top-down push); `--interactive`: live window, the physics
runs on a worker thread and is far slower than real time, key T does not help; it was started and ran without error for 100 s, I did not
inspect the window; `--backend cpu` runs the C++ engine). Arm poses of the largest push force are stored in `panda_poses.json`
(`--search-poses` redoes the random search). Tests: `tests/test_shell_bodies.py` (contact bodies), `tests/test_panda_push.py` (force limit).

**System of every result below**: empty US 355 ml can (wall 0.103 mm, 3004-H19 body, 5182-H19 lid, imperfection 0.1 t random, seed 1) as in the
sections above, on a rigid table (a plane, friction 0.3), the closed Franka Panda hand (housing box, two finger bodies, two fingertips, all
rounded boxes of 1 mm, friction 0.5; Menagerie MJCF), shell FEM on Warp float32 (RTX 5070 Ti, shared), mesh **1.0 x 1.0 mm, 33,488 elements**
(circumferential x axial; the finest mesh that keeps the scenarios at a minute each), selective mass scaling to 1.5e-7 s (the step is
1.2e-7 s), hourglass (0.02, 0.05, 0.05). The weight of the can (15 g) is not modelled.

**Engine additions** (`src/shell`, numpy reference, C++, Warp, same algorithm): finite rigid contact bodies `Body` (oriented box of half
extents h grown by a radius r: box, capsule when two half extents are 0, sphere when all are 0), prescribed linear velocity (the host sets the
orientation between control steps, 100 shell steps), Coulomb friction, handled like the planes (a node that would end the step inside the body
offset by half the nodal thickness is put on the surface, normal velocity set to the body's, tangential Coulomb impulse); force and moment (about
the body centre) on each body are reported, the work enters the energy balance. Also `set_free(free_v, free_w)` (run time node masks, used to
hold the base of the can in the earlier poke scenario). Warp keeps the body position in float64 (see the log). Tests: signed distance of box / capsule / sphere
against analytic values, each primitive alone and all together C++ vs numpy (positions 1e-12, impulses 1e-8, moments), Warp vs C++ (positions
2e-3 of the travel, impulses 3 %, moments 5 % of F r), pose and velocity changes at run time, node masks, slow body motion far from the origin.
Not done: edge to edge contact between the shell and the box edges (only nodes are tested against the bodies), body rotation inside a step.

**Force limit** (`src/robot/panda_push.py`, test `test_panda_push.py`). At every 0.2 mm of hand travel the largest push force along the push
direction at the current arm pose is computed: motors must supply `tau = G(q) + f J_c^T d` (static), `G` the gravity load of links, hand and
the two fingers from the MJCF inertials (masses and centres of mass are in the file, so gravity is included), `J_c` the Jacobian of the fingertip
contact point (centre of the fingertip end face), and the largest `f` with `|tau_i| <= tau_max` (87 Nm joints 1 to 4, 12 Nm joints 5 to 7, Franka
datasheet; assumption: these limits apply to the static torque including gravity). Results at the poses used: pushing down 162.4 N (136.4 N without
gravity, limited by joint 6, the wrist), pushing horizontally 117.4 N (limited by joint 6 too). These are below the 210 N of the first estimate
because the contact point is the fingertip end (46 mm further from the wrist than the end effector frame) and the poses are in the central 76 % of the
joint ranges (the search itself found 177 N including gravity at the sampled pose, hand within 2 degrees of vertical and within 4 mm of the height; the exact
pose used, vertical hand, exact height, can centred under the fingertips, gives 162 N). Poses: random search (80 x 40,000 samples with elites) for the closed
fingertips at the lid height, the table side height and mid height with the hand pointing down / horizontal, can in front of the robot (x > 0.3 m).
The admittance law: speed `v_sim * clip((F_limit - F_filtered) / (0.05 F_limit), -0.5, 1)`, force filtered with 0.1 ms, hold 1.5 ms when within 2 %
of the limit, then the hand backs off at `v_sim` until the contact is lost plus 1 mm, 2 ms rest. If the hand has advanced 30 mm (side: 45 mm) without
reaching the limit the loading stops (the structure yields below the limit).

**Time scaling and quasi-static check.** The contact phases run on the shell at 0.5 m/s hand speed; the real robot would press at 20 mm/s,
so shell time is stretched by 25 to robot time (`robot_time = shell_time x 25`; the hand path is the same, the deformation is rate independent
apart from the inertia). Check per scenario: kinetic / internal energy (counted when the force is above 10 % of the limit, loading, hold and
unloading) is at most 0.078 (upright), 0.018 (dent push, 0.013 squeeze), 0.069 (side) at 0.5 m/s and 0.034, 0.017 (0.014 squeeze), 0.041 at 0.25 m/s (the maximum is reached
while loading, when the hand arrives at the force limit; unloading stays below 0.034). It is a few percent, not the 1 % of the axial crush, because the
thin lid and wall vibrate when the hand stops. Halving the speed changes the force at equal travel by at most 5 % (squeeze at 5, 10, 15, 20, 25, 30 mm of finger travel: 13.5, 36.3, 49.6, 86.6, 117.7, 124.8 N against 13.6, 36.1, 49.1, 83.6, 112.8, 126.1 N; upright 2.0 to 2.8 mm within 3 %) and the final deformation by 1 to 2 % (lid dish 1.9 against 1.91 mm;
side flattened wall 32.77 against 32.83 mm; the squeeze dents after release 32.5 / 28.5 against 29.7 / 29.7 mm and the can shortening 10.2 against 9.2 mm, 8 to 10 % apart because the pinched waist folds differently, see the poke run for a 1.5 % agreement); the side force beyond 30 mm of travel (folding of the squashed wall) differs by 5 to 18 % (97 N against 114 N
at 38 mm), the fold pattern is not reproducible to better than that. The video plays the contact frames at one frame per 40 us of shell time
(1 ms of robot time) thinned to at most 10 s per phase, so they are shown 4 to 33 times slower than robot time (printed on screen for every frame);
approach and retreat are kinematic at robot speed (3 s for 15 cm); the on-screen clocks are robot time, shell time, force and limit.

**Results** (every number from `results/<scenario>/summary.json`; the limit is that at the moment of the maximum):

| scenario | contact phase | max force (N) | robot limit (N) | hand travel in contact (mm) | outcome |
|---|---|---|---|---|---|
| upright | push on the lid | 167.2 (4 % over the limit: the filtered force overshoots while the hand stops) | 162.4 | 2.88 | held at the limit; **not crushed**: can shortened 0.18 mm under load, 0.00 mm after, the lid under the fingertips dished 1.9 mm under load (0.37 mm after), wall radial change below 0.01 mm |
| dent | squeeze with the gripper at mid height (both sides) | 139.5 per finger (left 142.4, right 137.4) | 140.0 (gripper) | 32.7 per finger | held at the limit (78 ms of shell time, 1.96 s of robot time): **the can is pinched to a waist: inward displacement of the wall 32.6 mm on one side and 28.1 mm on the other under load, 32.5 and 28.5 mm after release** (33 mm radius: the two walls nearly met), the can is 12.5 mm shorter under load and 10.2 mm after release, slid 6.6 mm under load (2.9 mm after), tilted 2.2 degrees under load, did not tip |
| dent | (removed 2026-11-01) the top-down push on the lid after the release | | | | no longer part of the scenario (user request); the numbers of the earlier run: 163.4 N against 162.5 N, the already crushed can was not crushed further (2.1 mm more shortening under load) |
| side | push down on the middle of the wall | 148.9 at 45 mm | 162.2 | 45.0 | **flattened**: the top wall reaches the bottom wall in the middle (inward displacement 32.8 mm of the 33 mm radius), force 14 N at 5 mm, 39 N at 10 mm, 72 N at 20 mm, 89 N at 30 mm, 149 N at 45 mm; the lid and foot ends are pulled in by 11 to 13 mm and the can is 12 mm shorter along its axis; the limit was not reached (loading stopped at 45 mm); the can slid 6.5 mm on the table |

So the robot cannot crush the upright can (the axial peak of the can is 1.25 kN, the limit 162 N is 13 % of it). Squeezed on both sides at mid height by the
gripper (140 N per finger, the 18 mm tall pads) the can is crushed by the squeeze itself (it is pinched to a waist, the walls nearly meet); the force rises
to the limit while the fingers travel 33 mm each (force 14, 36, 50, 87, 118, 125 N at 5, 10, 15, 20, 25, 30 mm) (the push on top that followed the squeeze in the first version was removed on 2026-11-01). A can on its side is flattened with 40 to 150 N, the force increasing with the travel
because the folded wall piles up, far less than axially. The earlier poke with one fingertip (limit 117 N, can held at its base) made a 15.6 mm dent that did
not make the can collapse under the push (see the log).

**Honest list of what the model leaves out or fixes.** The central 20 mm of lid and dome are not modelled (free edge) and the fingertips (18 x 29 mm,
closed) cover the hole, so the lid is loaded around a free edge: the 1.9 mm dish under 160 N is probably larger than that of a real lid (the real
lid has a seam, a countersink and a tab). During the squeeze nothing holds the can except the two pads (it stands on the table with friction 0.3);
it did not tip (at most 2.2 degrees, 6.6 mm slide), so no support was added. The two fingers close at the same speed (the Franka Hand synchronises its
fingers) and the squeeze is controlled with the mean of the two finger forces (the two forces differ by up to 3 % at the maximum, 5 N at most while
loading). **Gripper limit**: Franka Hand datasheet, grasping force 70 N continuous, 140 N maximum (Franka Emika Panda datasheet, e.g.
https://www.generationrobots.com/media/panda-franka-emika-datasheet.pdf; the Franka Hand product manual 1.2 gives an adjustable continuous force of
30 to 70 N and 80 mm travel); the squeeze uses the 140 N maximum, interpreted as the force of each finger on the object, which is the largest the hand is
specified for. The Menagerie `panda.xml` has `forcerange = -100 100` on the finger tendon (actuator8), a MuJoCo model value that differs from the
datasheet (it is on the tendon, the sum of two half joint coefficients, not a grasp force); it is not used. Each finger travels 40 mm at most (pad gap 80 mm
open); the squeeze starts at a 1 mm gap on both sides (finger joint 34.1 mm) and would stop at 0.5 mm of joint value left (it did not). The hand
orientation is constant during a
contact phase and the arm is quasi-static (no dynamics, no impedance control; the real controller would see the compliance of the can and the
force noise). The torque limits are datasheet limits taken as hard static limits. No arm link other than the hand is checked for collisions with
the can or table. Self contact of the can stayed sound (no interpenetration in any run, the measure was at most -0.02 of the contact distance, negative meaning a gap); the largest depth of a
shell node into a hand body beyond the contact thickness was below 3e-5 mm in every run (the contact is exact for nodes), and no node slipped through. The
can slid at most 6.6 mm (squeeze), 6.5 mm (side) and 0 (upright), tilted by up to 2.2 degrees (squeeze, under load) and less than 1.5 degrees otherwise. In the dent transfer (hand moved from the side to the top) the
smallest distance between the hand bodies and the can nodes was 14 mm (43 mm in the earlier poke version).

**Mesh dependence.** The mesh sequence above (axial crush) gives a peak of 1177 N (1 x 1 mm) against 1228 N (2 x 1 mm, 4 % more) and 1354 N (2 x 2 mm)
but the mean post-peak load changes by a factor 1.4 to 2; the local quantities here were checked with the 2 x 1 mm mesh (16,744 elements; `can_crush.py --h-circ 2`, result folders deleted 2026-11-01): upright force, shortening and lid dish identical to 1 %; side flattening identical (32.9 mm), force at the end 162 N at
43.7 mm; **the squeeze dents are 15 to 20 % shallower** (24.9 mm on both sides after release, 26.4 mm under load, against 32.5 / 28.5 mm and 32.6 / 28.1 mm;
force at the end 139 N at 26.4 mm of finger travel instead of 32.7 mm), the push the same outcome (no further crushing). The earlier poke on that mesh gave 13.25 against
15.62 mm after unloading. So dent depths are uncertain by 15 to 20 % and the asymmetry of the two sides (28 to 33 mm) is the scatter of the folding;
finer meshes were not run. The conclusions (upright not crushed, the squeeze crushes the can, the push adds nothing, lying can flattened) do not depend on the mesh.

**Cross checks of the engines.** Warp against C++ (double) on the whole scenario: upright, 1 x 1 mm: max force 167.2 against 166.8 N, travel at the
maximum 2.88 against 2.87 mm, lid dish 1.90 against 1.89 mm; dent_poke, 2 x 1 mm mesh (poke and push, base clamp, node masks): max forces 116.9 / 171.2 N against
117.1 / 167.5 N, dent depth after unloading 13.25 against 13.00 mm. The numpy reference is checked against C++ at round-off and Warp against C++ in
`tests/test_shell_bodies.py` (it is far too slow for a scenario).

**Real-time factors** (physics alone = the time inside the engine steps; GPU shared, nvidia-smi showed 85 to 91 % utilisation by the other users' DiffGLE
jobs before and after every run, CPU load average about 10). Warp, 1 x 1 mm, 33,488 elements: upright 14 s for 15.2 ms of shell time (126,800 steps, 9,100
steps/s), dent 116 s for 116 ms (1,060,400 steps), side 101 s for 102 ms; shell time / wall time 1.0e-3 to 1.1e-3, **robot time / wall time 0.025 to 0.027 (37 to 40 times slower than real time)**;
with the shell FEM nowhere near the real-time rule of this project (it needs 0.1 us steps): the scenarios are the full model, the reduced model is not built.
Per scenario wall time with setup, pose search skipped, stills and video: upright 45 s (video 12.4 s, render 13 s), dent 291 s (video 38.6 s, render 43 s), side 232 s (video 16.7 s, render 20 s).
C++ (16 threads, same machine): upright 264 s (5.7e-5 shell time / wall time, 19 times slower than Warp).
2 x 1 mm mesh on Warp: 7 s, 28 s, 49 s physics.

**Dated log (this stage, including failures)**
* 2026-11-01 Force capability: the first estimate (about 210 N downward) used the end effector point; with the fingertip contact point, gravity and poses
  inside the joint ranges the limits are 162 N (down) and 117 N (horizontal).
* 2026-11-01 First scenario runs on Warp gave rate dependent forces (poke force at 6 mm travel 26.5 N at 0.5 m/s and 45.8 N at 0.25 m/s, with kinetic / internal
  energy only 1 %). Cause: the can sat 0.4 m from the world origin in float32; a slow hand step (1e-8 m) is below the float32 resolution there, the hand moved only 0.3 of the
  commanded distance at 0.0625 m/s and the can nodes lost small increments. Fix: the shell frame is centred on the can (world = shell + origin) and the Warp body
  position is accumulated in float64. All results before this fix were discarded. After the fix the forces at 0.5 and 0.25 m/s agree to a few percent.
* 2026-11-01 The kinetic / internal ratio first counted the first contact impact (0.62 at the first 5 N); it is now taken above 10 % of the limit.
* 2026-11-01 Dent scenario, hand transfer from the side to the top: horizontal waypoints at 0.3 m height are not reachable (IK failed), the joint space path between
  the retreat pose and the pose above the can passed 0.8 mm into the dented can (the dent made the clearance depend on the run); now a straight 6 cm retreat first, then a
  joint path chosen by clearance (43 mm). Contact bodies that start inside the shell (less than the half thickness) blow up (the projection gives a velocity of
  depth / dt): scenarios start with a 1 mm gap, tests with at least the contact distance.
* 2026-11-01 First video camera put the arm links between the camera and the can; the azimuth of the main view and of the close-up is now chosen to minimise arm
  points between the camera and the can and to look across the push direction (can axis).
* 2026-11-01 The `dent` scenario was replaced (request): the first version poked one side with a fingertip (`dent_poke`, still runnable, results kept in `results/dent_poke_one_side/`, checks
  run with `--h-circ 2`, `--v-sim 0.25`, `--backend cpu`, result folders deleted 2026-11-01): limit 117.4 N, max force 115.8 N, hand travel 16.3 mm, dent 17.1 mm under load and 15.6 mm after unloading with the base ring held, then the push on the dented can
  reached 166.7 N (limit 162.5 N), 1.07 mm shortening, dent 15.8 mm, not crushed; speed check 0.25 m/s: poke force at 3, 6, 10, 14 mm 9.3, 23.6, 54.9, 87.1 N against 9.2, 23.8, 56.2, 91.4 N; 2 x 1 mm mesh dent 13.25 mm,
  Warp against C++ on that mesh 116.9 / 171.2 N against 117.1 / 167.5 N; 61 s physics. The grasp version (two Franka Hand fingers, 140 N, no base hold) crushes the can by the squeeze alone (table above); the first
  grasp run at 25 mm finger travel limit had not reached the force limit (118 N, pinched but not through), so the loading limit was raised to the full 34 mm of travel available.
* Not done: finer mesh than 1 mm, other dent shapes or depths, other seeds or foot heights for the Panda scenarios, the C++ run of the side scenario, a reduced model.

## Video pipeline of the Panda scenarios (2026-11-01)

`can_crush.py --scenario X [--video]` (code: `can_crush.py`, `can_clips.py`, `closeup.py`, `src/utils/video_pipeline.py`) works in three steps and keeps every intermediate:

1. **Simulate and save the states** (every run, `results/<scenario>/states/`): the frames that the clips use, float32 and compressed: node positions of the shell (one array per distinct deformed state, the kinematic frames share one),
   arm joints, finger opening, robot and shell time, force and limit, phase, flags of the clip a frame belongs to, and the meshes and the slow-motion factor per frame in `index.json`. Size on disk: upright 60 MB (429 frames, 220 deformed states), dent 171 MB (757, 496),
   side 196 MB (747, 537), dent_poke 208 MB (1173, 618) (about 0.3 MB per deformed state); the crush video 427 MB. The full 40 us log of every shell step is not saved (it would be 1.3 to 4 GB per scenario); the clips use the thinned frames.
2. **Render clips from the states only** (`--render-only`, no physics). Every clip exists in two versions drawn from the same frames: `*_clean.mp4` (the simulator view only: no text, no status panel, no colour bar, no caption, no title) and `*_detailed.mp4` (the same frames plus the status panel on the left,
   `src/rendering/status_panel.py`, which holds all text). The clips are `clips/main_*.mp4` (main camera, full frame, kinematic frames in real time, contact frames thinned to at most 10 s of video per phase; the dent scenario in real robot time), `clips/contact_*.mp4` (the close-up clip, below)
   and `clips/plot_force.mp4` (the contact force against the force limit of the robot as an animated plot; a component file that is in neither video). **The can carries the face heatmap in every view** (mean edge strain of the quad relative to the first frame, white 0, #FF0000 at the 99th percentile of all faces of all contact frames:
   upright 0.142 %, dent 1.49 %, side 1.12 %, dent_poke 0.96 %; larger values stay red); **the dark mesh lines appear only in the close-up**, fading in on arrival and out before the camera leaves (all lines in the close-up).
   **The close-up clip has no hard cut** (CLAUDE.md, `src/rendering/camera_move.py`, `src/utils/closeup_timeline.py`): it starts on a main clip frame with the main camera, the camera dollies in over 1.0 s of video (30 frames, smoothstep) and arrives with the first contact, while the playback rate ramps in log rate from real time to the close-up rate
   (slow motion upright 28, side 4.2, dent_poke 9.5 times slower than robot time; the dent in real time); the camera follows the fingertip, 0.12 m from it (side scenario 0.17 m from above). The close-up window runs from the first contact until the force first reaches 90 % of the largest force of the first phase (at most 300 frames), then the camera dollies back out
   over 1.0 s while the rate ramps to that of the main clip; the clip ends on a main clip frame at the same simulated time, so the cuts into and out of it fall between identical frames. States between the stored frames come from linear interpolation of joints, finger opening and node positions in robot time.
   The panel of `*_detailed` shows: what is simulated (355 ml Al can, shell FEM, plasticity, elements and mesh), the scenario, the action, robot time, shell time, force with the robot limit, the face strain colour bar (">=" red end), the playback rate (real time or "N x slower", live during the ramps) and the **simulation speed**
   (measured physics real-time factor of this run, robot time / wall time, physics alone, Warp float32 GPU shared and loaded with the GPU utilisation at the start of the run; rendering is not included).
3. **Assemble** (`--assemble-only`, or after step 2): `video_clean.mp4` and `video_detailed.mp4`, each: main view up to the first frame of the close-up clip, the close-up clip, main view after its last frame (the remaining phases, release and retreat). The assembler adds no text, no picture-in-picture and no plot.
   Durations (both videos, default 1 x 1 mm mesh): upright 15.3 s, dent 10.7 s (real time), side 18.3 s, dent_poke 36.0 s. The in-move starts about 0.37 s of robot time before the first contact (upright), the out-move ends 0.56 s of robot time after the window (`clips/render.json`, key `timeline`).

`--render-only` / `--assemble-only` need no GPU physics and run with the clips and states of an earlier run; a change of the colours, thinning or edit only repeats steps 2 and 3. The `dent` scenario no longer has the top-down push after the squeeze.
Physics of the final runs: upright 14 s, dent 43 s, side 78 s, dent_poke 43 s (robot time / wall time 0.026, 0.045, 0.033, 0.038; the GPU was shared and loaded, one earlier batch gave 0.02); rendering the clips and the video 3 to 6 minutes per scenario with other jobs running.

## Mesh choice of the Panda scenarios (2026-11-02)

**Default: 1 x 1 mm, 33,488 elements, target dt 1.5e-7 s (rolled back to this by user decision on 2026-11-03; the study below is kept as a record).** On 2026-11-02 the user asked for a coarser mesh for speed and `can_crush.py` briefly defaulted to 1.5 x 1.5 mm, 14,980 elements, target dt 2.25e-7 s; the user then decided "do not make the mesh coarse". The study compared the meshes as follows; the target dt was proportional to the element size, the added mass stayed at 74 to 76 %. Same Panda scenarios as above (poses, force limits, hand speed 0.5 m/s on the shell = 20 mm/s of the robot, friction, imperfection seed 1), Warp float32 on the shared GPU. **Study table** (physics alone; robot time / wall time on a GPU that other users kept 66 to 72 % busy; only the `dent` timing is a controlled back to back comparison):
the mass added by selective scaling stays at 74 to 76 % of the mass. Everything is the Panda scenario of the sections above (same poses, forces limits, hand speed 0.5 m/s on the shell = 20 mm/s of the robot, friction, imperfection seed 1), Warp float32 on the shared GPU. **Study table** (physics alone; robot time / wall time on a GPU that other users kept 66 to 72 % busy; the 1 x 1 reference
numbers of the upright, side and poke rows were measured earlier at 37 to 97 % GPU load, so only the `dent` timing is a controlled back to back comparison):

| dent (squeeze, gripper limit 140 N) | 1 x 1 mm (default) | 1.5 x 1.5 mm (tried) | 2 x 2 mm |
|---|---|---|---|
| elements | 33,488 | 14,980 | 8,424 |
| initial step, target (s) | 1.2e-7, 1.5e-7 | 1.8e-7, 2.25e-7 | 2.4e-7, 3.0e-7 |
| steps | 702,400 | 365,100 | 266,400 |
| physics wall time, robot time / wall time (back to back, GPU 71 % busy) | 54.3 s, 0.036 | 12.6 s, **0.127 (3.5 times faster)** | 8.0 s, 0.196 (5.4 times faster) |
| max squeeze force (limit 140 N) | 139.6 N | 139.0 N | 140.0 N |
| finger travel at the end of the squeeze | 32.7 mm | 26.3 mm | 25.4 mm |
| dents after release (two sides) | 32.5 / 28.4 mm | 24.6 / 25.0 mm | 24.1 / 23.0 mm |
| can height change after release | -10.2 mm | -6.2 mm | -5.7 mm |
| kinetic / internal energy, largest | 0.013 | 0.025 | 0.031 |
| crushed (pinched waist) | yes | yes, shallower | yes, shallower |

Other target steps at 1.5 mm: 1.5e-7 s gives 0.086 (travel 25.9 mm, mass added 10 %), 1.9e-7 s 0.109 (28.7 mm); the kinetic / internal energy stays 0.025 to 0.026, so it comes from the coarser shells, not from the mass scaling. Stills of the squeeze at its largest force for the three meshes: the coarse meshes make a wider pinched waist, the 1 x 1 mesh a thin neck.

| scenario, quantity | 1 x 1 mm (default) | 1.5 x 1.5 mm (tried) | 2 x 2 mm |
|---|---|---|---|
| upright: max force (limit 162.4 N), travel, lid dish | 167.2 N, 2.88 mm, 0.36 mm | 167.0 N, 2.87 mm, 0.26 mm | 165.2 N, 2.91 mm, 0.19 mm |
| upright: outcome | not crushed | not crushed | not crushed |
| upright: robot time / wall time (physics wall time) | 0.026 (14 s, GPU 97 % busy) | 0.133 (3 s) | 0.206 (2 s) |
| side: max force (limit 162.2 N), travel | 148.9 N at 45 mm, no hold | 164.6 N at 43.9 mm, held at the limit | 173.2 N at 43.1 mm of 45, no hold |
| side: flattened (wall moved inward, height change) | yes (32.8 mm, -12.0 mm) | yes (32.7 mm, -13.3 mm) | yes (32.2 mm, -15.3 mm) |
| side: robot time / wall time | 0.033 (78 s) | 0.123 (22 s) | 0.183 (45 s) |
| dent_poke: poke force (limit 117.4 N), travel, dent after | 115.9 N, 16.3 mm, 15.6 mm | 117.1 N, 15.6 mm, 14.7 mm | 117.2 N, 13.8 mm, 12.6 mm |
| dent_poke: push force (limit 162.5 N), height change by the push | 168.7 N, -0.08 mm | 166.8 N, -0.09 mm | 177.3 N, -0.08 mm |
| dent_poke: robot time / wall time | 0.038 (43 s) | 0.114 (15 s) | 0.187 (8 s) |

**Record of the study's conclusion (not the choice):** The conclusions hold (upright not crushed, the squeeze pinches the can to a waist, the push on the dented can adds nothing, the side can is flattened) and the forces are within 11 % of the 1 x 1 numbers (most within 2 %, they are bound by the limits; side +10.5 %). The 2 x 2 mm mesh gives side +16 % and poke push +5 % with a collapse label and a larger kinetic energy, so it is not chosen.
**What is not kept, honestly:** the can is stiffer in its collapse on coarser meshes, as the earlier mesh convergence study found: the dent depths and the finger travel of the dent scenario are 20 to 25 % smaller than on 1 x 1 (finger travel 26.3 against 32.7 mm, dents 24.6 / 25.0 against 32.5 / 28.4 mm), the side can reaches its force limit at 43.9 mm instead of running out of travel at 45 mm, and the kinetic / internal energy is higher (dent 0.025 against 0.013, upright 0.090 against 0.078, side 0.111 against 0.069), still small. Coarser meshes remain available with `--h-circ 1.5 --h-ax 1.5 --target-dt 2.25e-7`.
Speed measured, not estimated: the dent physics wall time fell 4.3 times (54.3 s to 12.6 s; 1.9 times fewer steps and 2.2 times cheaper steps, 34 us against 77 us per step, so the 15k element kernels still use the GPU well); robot time / wall time rose only 3.5 times because the coarser squeeze ends earlier (26 mm of finger travel against 33 mm). Over the four scenarios the rise is 2.9 to 5 times, at different GPU loads.
Regeneration of the study runs (their folders `results/study_*` were deleted after the numbers above were recorded): `python examples/d_can_crush/can_crush.py --scenario <upright|dent|side|dent_poke> --h-circ <1.5|2> --h-ax <1.5|2> --target-dt <2.25e-7|3.0e-7> --out <folder>`; the timing comparison used `--scenario dent` with `--h-circ 1 --h-ax 1 --target-dt 1.5e-7`.

## Reduced model of the can (2026-11-02): POD and ECSW study, not adopted

Goal (project rule "everything real time"): a reduced model of the shell can, trained on and validated against the full 1.5 x 1.5 mm shell FEM, so that the four Panda scenarios run at robot time / wall time of 1 or more (the full model: 0.12 to 0.13, GPU shared and 70 to 96 % busy).
Plan: snapshots, POD basis, ECSW element selection, reduced dynamics, validation on held-out runs, integration. **It stops at the validation: the reduced model is far too stiff, and the cause is understood (below). Nothing of it is used by the scenarios**; the code stays as a documented study.

| stage | what was done | result |
|---|---|---|
| 1 snapshots (`rom_collect.py`) | the full model with the unchanged scenario code (hook in `contact_phase`; new options `offset_mm`, `limit_scale`, `tilt_deg`, `grasp_limit` in `DEFAULTS`): 31 training runs (dent 9, upright 9, side 5, dent_poke 8, finger height -10 to +10 mm, offsets, force limits 0.4 to 1 of the arm limit, grip limit 80 to 140 N, hand tilt -2 to +2 degrees) and 4 held-out runs (finger height +4 mm and grip limit 120 N; offset 3 / -3 mm and limit 0.8; offset 4 / 4 mm; height -4 mm and limit 0.85); displacement of every node every 400 steps (213 to 1550 snapshots per run), velocities, angular velocities and the whole element state every 6th snapshot | 16 GB (deleted afterwards). One run (`side_lim06`, push limit scaled to 0.6) did not finish in 6 minutes (hold / oscillation at the lowered limit) and was dropped |
| 2 POD (`rom_pod.py`) | one basis per scenario (the can lies in another orientation in `side`), generalised displacement [u; L theta] with theta the tangential rotation of the nodal normal (the time integral of the angular velocity is useless: it is dominated by the drilling rotation, which has no stiffness), mass weighted SVD | energy: 99.9 % in 8 (upright), 14 (dent), 9 (side), 15 (poke) modes. **Held-out projection error (largest nodal error over a run, percent of the largest displacement of the run; target below 2 %)**: upright 7.8 / 5.3 / 3.5, dent 9.3 / 7.2 / 5.7, side 3.3 / 2.6 / 2.3, poke 7.6 / 7.6 / 6.4 for 40 / 80 / 160 modes. **Gate not met.** In sample the dent error is 1.4 to 2.4 % at 80 modes; four more training runs did not improve the held-out error; a basis shared by the three upright-can scenarios is worse; snapshots normalised to unit norm do not help (7.6 % at 160 modes) |
| 3 ECSW (`rom_ecsw.py`, `src/shell/rom.py`) | the numpy element block kernel (a subset of the elements with their own stress, plastic and hourglass history) equals the reference engine to round-off (`tests/test_shell_rom.py`); NNLS on the element contributions to the reduced force of 120 training snapshots, 80 modes, dent | 3000 candidate elements: 2063 elements (14 %) with a training residual of **21 %** (the target is a few percent); 9000 candidates did not finish in 49 minutes (stopped). The reduced force is a small difference of large element forces (quasi-static equilibrium), which a sparse sample does not reproduce |
| 4 reduced engine (`src/shell/rom_engine.py`, `can_crush.py --rom FILE --rom-dt DT`) | POD-Galerkin on Warp with all elements evaluated (no hyper-reduction): nodal state from the modes, the unchanged element kernel, penalty contact of 7014 nodes with the hand bodies and the table, projection on the modes, explicit update; modal mass scaling of the modes above the stability limit | stable step 1.1e-6 s without mass scaling (largest reduced elastic frequency 278 kHz, 6 times the full step of 1.8e-7 s), 1e-5 s with modal mass scaling; 193 us per step at 80 modes, so the dent would run at robot time / wall time of about 1.3 at 1e-5 s (physics alone, GPU shared) **if** it were accurate |
| 5 validation | the dent scenario (training run, default parameters), force against finger travel, full model against the reduced engine | **fails**: full 5.1 N at 2 mm, 12.6 N at 5 mm, 138 N at 26.3 mm (the limit, the squeeze is held); reduced, 80 modes: 47.6 N at 2 mm, 111 N at 5 mm, the 140 N limit already at 7 mm; 300 modes: 39.7 N, 85.8 N, limit at 8 mm; 120 normalised modes: 43 N, 83 N. Not a matter of the hand speed (0.02 and 0.1 m/s give the same), of the time step or of the penalty (0.2 mm penetration), and only half of it of the transverse shear (shear switched off: 24 N at 2 mm) |

**Why the reduced model locks.** A replay test drives the reduced kinematics with the projected full trajectory (dent_base, 80 and 300 modes) and lets the element kernel integrate its own stress state: the reduced internal force is **120 to 350 times** the true one (for example 5.1e5 against 1.5e3 at 4.8 mm of finger travel; 7.6e5 against 4.1e3 at 7.1 mm with 300 modes), the largest plastic strain 3 to 40 times larger, the stress about twice as large; switching off the transverse shear and the hourglass control does not change it.
The truncation error of the POD is, by construction, the small energy, element scale roughness of the displacement: an error of 0.3 mm (1.4 % of the 22 mm of the dent) over 1.5 mm elements is a curvature of about 130 1/m and a bending strain of 7e-3 in the 0.1 mm wall, five times the yield strain, so the reconstructed state carries spurious plastic bending that the true state does not have; the thin wall is almost inextensional and bending dominated, and a linear subspace that does not contain the inextensional (zero membrane and bending noise) deformations locks. More modes did not help (80 to 300 gave the same 120 to 350 times), because the residual stays roughness.
Not tried (each is a research step of its own): a quadratic or neural manifold, curvature regularised bases, Petrov-Galerkin least squares (LSPG) projection, local bases per contact configuration, hyper-reduction on the force residual, more than 300 modes.

What stays: the full shell model as the Panda scenarios (the ROM study ran against the 1.5 x 1.5 mm model; the scenarios are on 1 x 1 mm again, robot time / wall time 0.036 to 0.038); `src/shell/rom.py` (element block kernel, tested), `src/shell/rom_engine.py` (the reduced Warp engine), `rom_collect.py`, `rom_pod.py`, `rom_ecsw.py`, `rom_build.py`; `results/rom_data/` keeps the bases (`pod_<group>.npz`), the ECSW weights (`ecsw_dent_80.npz`), the reduced model file used for the numbers above (`rom_dent_80.npz`) and the undeformed meshes (412 MB); the 16 GB of snapshots are deleted.
Regeneration: `python examples/d_can_crush/rom_collect.py --all` (31 training and 4 held-out runs, about 25 minutes of physics, 16 GB), `python examples/d_can_crush/rom_pod.py --study` (bases and projection errors, 2 to 3 minutes per group), `python examples/d_can_crush/rom_ecsw.py --group dent --modes 80 --snap 120 --cand 3000`, `python examples/d_can_crush/rom_build.py --group dent --modes 80`, then `python examples/d_can_crush/can_crush.py --scenario dent --rom examples/d_can_crush/results/rom_data/rom_dent_80.npz --rom-dt 5e-6 --out <folder>`.

## Dated log (including failures)

* 2026-10-31 Python reference of the element. First patch test on a distorted mesh looked non-uniform (10 %): the stress components are in the element frame, converting to global
  components gave 3e-4. (Not an engine bug, a test bug.)
* 2026-10-31 Cantilever with free width and end moment 1.0: lateral instability (kinetic energy grew exponentially) because the rolled-up strip is unstable out of plane; the benchmark uses planar
  symmetry masks. Static tests that looked 20 to 70 % off were not converged: mass proportional damping on the scaled rotary inertia relaxes slowly.
* 2026-10-31 Plastic cantilever with the planar mask was a plane strain problem (sigma_yy 48 MPa), wrong moment; width freed.
* 2026-10-31 Quarter cylinder with symmetry masks: buckling knockdown 0.3 for any imperfection, localised at the symmetry planes. Full circumference gives 0.59 to 0.84. Not understood; quarter models are not used.
* 2026-10-31 Tube crush: energy balance off by factors (contact dissipation 5000 J). Cause 1: dissipation computed with the trial velocity instead of the old velocity. Cause 2: instability from a fixed time step
  while folds shrink the elements (fixed by recomputing the stable dt every chunk, final dt 0.37 of the initial). Cause 3: the end point rule for the internal work adds 0.5 C de de per step; replaced by the trapezoidal rule.
* 2026-10-31 Warp engine, first run matched C++ to 5e-4. Self contact potential accumulated instead of being reset each step (fixed). Quasi-static tube crush: coarse meshes give 21 kN (3 mm), 18 kN (2 mm), 16 kN (1.5 mm), theory 12 to 13 kN; hourglass energy 14 to 17 % of internal; coefficients lowered to (0.02, 0.05, 0.05).
* 2026-11-01 Can: first run 2 x 2 mm, peak 1.4 kN, mean 800 N. Mesh sequence, speed, scaling, hourglass, imperfection, friction, foot studies (all `results/studies`). Peak found to be insensitive to
  imperfection and strongly dependent on the foot height. Mass scaling x4 is already too dynamic (+24 % peak); selective scaling works. Warp step kernels fused (8 to 4 per step).
* Not done / open: 0.25 mm axial mesh, a sourced foot geometry, mesh independent hourglass setting, warping correction (Belytschko-Wong-Chiang), thickness update, edge to edge contact, the Panda press scene.
* 2026-11-01 Deformation drawing (CLAUDE.md rule) added to `crush_video.py` and `can_crush.py`; new `closeup.py`. History, including failures: the first version was a zoomed close-up with an inset of the whole
  scene and mesh lines coloured by edge strain (red at the run maximum). Along the way the strain-centroid target missed the first yielding (the foot ring at the lower platen), the back face test alone drew the dome through the
  wall (fixed with the z-buffer test on the edge midpoints), the line mask had holes where the can colour equals the table colour (fixed by painting the can magenta for the mask render), and the side close-up
  was too close. **On request this was replaced**: no inset and no layout change (user: "do not add any inset video"), the camera and layout of each video as before; faces coloured by face strain with red at the 99th percentile
  (the run maximum of 1 to 113 % came from a few folded edges and left everything pale), lines plain dark. The wide views thin the lines (every 8th ring / 4th axial for the crush video, every 3rd for the Panda main view). A legend text box that was too narrow cut off the last note in the first crush render and was widened before the final render.
* 2026-11-01 Request: the `dent` scenario no longer pushes down on the lid after the squeeze (it ends with squeeze, release and a retreat along the push axis). Re-run: max squeeze force 139.6 N
  (limit 140 N), physics 44 s (robot time / wall time 0.044), video 19.8 s. The stale poke and push stills of `results/dent/` were deleted after the new run. `upright`, `side`, `dent_poke` unchanged
  (re-run only for the close-up: physics 12 s, 65 s, 36 s; robot time / wall time 0.031, 0.039, 0.045, better than the 0.025 of the first runs because the GPU was less busy, but it was still shared at 100 % utilisation).
  The cached 0.5 GB snapshots of `crush_video.py` were deleted after rendering.
* 2026-11-01 Second correction from the user (verbatim: "I said don't make fucking inset close-up of the contact figure and contact force against the limit of the robot figure in the video"): in every can video the
  "Close-up of the contact" inset and the force plots ("Contact force against the limit of the robot" in the Panda videos, the force against platen displacement plot in `crush_video.mp4`) are removed, whether they were
  there before my change or not. The main view is full frame, the strain-coloured faces, dark lines and the small colour bar legend stay, the caption gives the force as text (the crush video caption now has the platen force). My earlier
  reading ("keep the original layout") was wrong for the inset and the plots that I had left in place. `results/<scenario>/force.png` (a separate figure file) is unchanged. All four Panda videos and the crush video were re-run (the frames are
  not saved, only `log.npz`, so a redraw from the logs was not possible; the crush snapshot cache was deleted earlier). The wing video has no inset and no plot (checked on its stills; only the status panel).
* 2026-11-01 Third correction and new pipeline (user, verbatim: "I want to run the simulation first to run videos we need, and then assemble one video (but don't abandon other videos)"): the can videos are now made in three steps (simulate and save states, render
  clips from the states, assemble `video.mp4` from the clips, the clips stay), see the two pipeline sections above. The shared code is `src/utils/video_pipeline.py` (states, clip writer, assembler), tested by `tests/test_video_pipeline.py`. All four Panda scenarios
  and the crush video were re-run this way; no inset and no plot overlay on any view (the inset of the contact and the force plot are now their own full frame clips). Failures: the first batch of runs died on the dent render (a killed process with the log cut off, probably memory with several jobs
  running) and the side and dent_poke runs failed at the start with `Failed to acquire primary context for device cuda:0` (the shared GPU was busy); they were re-run alone. The assembler first looked up the end of the loading in the thinned main clip by exact frame index and raised a
  KeyError for the dent run (the loading window ends on a frame that the main clip does not contain); it now uses the first main frame at or after it.
* 2026-11-01 The force against limit figure was taken out of the assembled videos (user): the edit lists of the four scenarios and the crush video no longer contain `clips/force.mp4`; the clip is kept as a separate file. Re-assembled with `--assemble-only`
  (no physics, no re-render): upright 14.3 s, dent 19.8 s, side 17.9 s, dent_poke 35.5 s, crush video 22.5 s.


* 2026-11-01 Results cleaned up (user): deleted the 10 check runs (`results/check_*`: 2 x 1 mm mesh, 0.25 m/s, C++ engine; `can_crush.py --scenario X --h-circ 2 | --v-sim 0.25 | --backend cpu --out ...`), the raw study runs `results/studies/` and `studies.log` (`studies.py mesh speed scaling hourglass imperfection friction`, then `make_figures.py`) and the throughput files `results/bench_*.json` (`benchmark_backends.py`). Their numbers stay in this README and in the figures and `tables.md`.
* 2026-11-02 Smooth zoom instead of the hard cut into and out of the close-up (user: "I want you to zoom it smoothly"), for the four Panda scenarios and `crush_video.py`; render and assemble only, the saved states were enough (no physics re-run). New shared code `src/utils/closeup_timeline.py`
  (timeline of a close-up clip, tested in `tests/test_video_pipeline.py`) on top of `src/rendering/camera_move.py`. The main clips are now drawn plain (the strain colours exist only inside the close-up). Checked on every frame of the assembled videos (320 x 180 copies, aspect kept) and on contact sheets
  of the moves: the mean absolute difference between consecutive frames at the cuts equals the neighbouring frames (cut-in / cut-out 0.42 / 0.15 upright, 0.15 / 0.23 dent, 0.70 / 0.26 side, 0.78 / 0.28 dent_poke, 0.18 / 0.27 crush; video medians 0.3, 0.3, 1.1, 0.34, 0.14), and
  inside the moves no frame is a spike against its neighbours (largest ratio to the mean of the two neighbours 1.14 upright, 1.07 dent, 1.07 side, 1.08 dent_poke, 1.23 crush). Failure found by this check: the crush move showed a flickering lower platen (the platen top face and the table top were both at z = 0 and
  z-fought when the camera came close); the table is now 0.5 mm lower. Move lengths 1.0 s in and 1.0 s out (30 frames each). The crush data start at contact (no earlier frames), so its camera arrives at 2.4 mm of platen travel, after about 0.8 ms of simulated time of move-in.
* 2026-11-02 The `dent` video plays entirely in real robot time (user: "can we accelerate it to be realtime?"): `can_crush.py --scenario dent --render-only --real-time` (render and assemble only, no physics; the states were enough: the stored contact frames are 7 ms of robot time apart,
  the video needs one frame per 33.3 ms). The main clip samples the states every 1/30 s of robot time over the whole 10.66 s (interpolating joints, finger opening and node positions between stored frames), the close-up window (first contact to 90 % of the largest squeeze force, 1.4 s of robot time) plays at 1 s of robot time per second of video,
  there is no rate ramp (the rate is 1 in the moves and in the window), the camera still dollies in over 1.0 s arriving at the first contact (4.0 s) and out over 1.0 s (ending at 6.4 s), the colours and mesh lines fade in on arrival, and the captions say "real time" (no slow-motion factor). `results/dent/video.mp4` is 10.7 s (320 frames).
  Checked at 3 fps over the whole video (32 frames, the caption robot time advances 0.33 s per 10 frames) and on every frame of both moves (60 frames, aspect kept): the cut differences are 0.15 and 0.28 against a video median of 0.22, the largest spike ratio inside the moves is 1.06 in and 1.26 out. The other scenarios keep their slow motion:
  main clip contact phases upright 16.7x, side 4.2x, dent_poke 8.3x (poke) and 16.7x (second push) slower than robot time, close-ups upright 28x, side 4.2x, dent_poke 9.5x; the crush video 383x (close-up 765x; the platen moves at 1 m/s, an impact rate, not a robot push).
* 2026-11-02 Two videos per result (user: a clean one with no words at all and a detailed one with the status panel; no plots, no abrupt scene changes), render and assemble only, no physics. The clips are now `main_{clean,detailed}.mp4`, `contact_{clean,detailed}.mp4` (crush: `closeup_*`) and `plot_force.mp4`;
  the videos are `video_clean.mp4` and `video_detailed.mp4` (`results/<scenario>/`, `results/crush_video/`). The can has the face heatmap in every view (before: only inside the close-up), the mesh lines only in the close-up; the detailed video has only the status panel as text, with the playback rate and the measured simulation speed
  (robot time / wall time of the physics run: upright 0.026, dent 0.045, side 0.033, dent_poke 0.038; the crush 6.5e-5 simulated time / wall time; Warp float32 GPU shared and loaded; rendering not included). The dent stays in real time, the others keep their slow motion rates.
  Failures and fixes: in the crush `detailed` view the status panel covered the platen and the can, so the main and close-up cameras of the crush video are shifted like the wing's (`beside_panel`, the can right of the panel in both videos, the same camera path); the first panel rows were checked on full size frames.
  Checks (every frame of both videos decoded at 640 x 360): clean and detailed videos have the same number of frames and the same camera path, they differ only in the panel area, the largest spike inside the moves is 1.04 to 1.28 times the mean of its neighbours, the cut differences are at the level of the neighbouring frames (clean video: cut-in / cut-out upright 0.51 / 0.13, dent 0.08 / 0.28, side 0.75 / 0.23, dent_poke 0.90 / 0.21, crush 0.12 / 0.18).
  Removed (replaced by the new files; regenerate the new ones with `python examples/d_can_crush/can_crush.py --scenario <name> --render-only`, the crush video with `python examples/d_can_crush/crush_video.py --render-only`): `results/{upright,dent,side,dent_poke_one_side}/video.mp4`, their `clips/main.mp4`, `clips/contact.mp4`, `clips/force.mp4`, `results/crush_video.mp4`, `results/crush_video/clips/{main,closeup,force}.mp4`, and the stale stills `still_contact_*.png`, `crush_video/still_closeup_*mm.png`, `crush_video/assembled.json`.
* 2026-11-02 Judder removed (the coordinator scanned the clean videos frame by frame: no view jumps, but uneven motion). Causes and fixes, render and assemble only, no new physics: (1) the crush close-up and the wing close-up showed every state twice ("hold 2") to play at half rate: every other frame was an exact repeat. They now sample the window on a dense time grid
  (crush: 2 frames per snapshot interval, wing: 2 frames per control step, 6 times slower than real time) and interpolate the saved states linearly in between (node positions, poses, joints), so every frame has its own scheduled simulated time; I kept the playback rates, because the 0.1 mm snapshots and the 60 Hz steps are dense enough for the linear interpolation to look right.
  (2) In the Panda scenarios the controller updates the arm joints (and the finger opening) only every few shell frames (sample and hold, e.g. every 3rd frame in dent_poke, every 8th in upright), so the hand and the camera that follows the fingertip moved in steps (the period-3 pattern); `smooth_held_pose` in `can_clips.py` interpolates them linearly in robot time between the frames where they change. (3) Wing: one isolated frame (about 0.75 s) where the far edge of the ground tiles
  was recentred (20 m steps, coverage 90 to 100 m against a 100 m far plane); the tile field is now 140 m (`ground_tiles` in `src/aero/flexwing/visual.py`), so its edge is never visible. Per-frame difference scan of the six clean videos (160 x 90 grey, largest ratio of a frame difference to the mean of its two neighbours, where that mean is above 0.3; repeated frames = a difference below 0.05 next to a difference above 0.5):
  upright 1.33, dent 1.33, side 1.47, dent_poke 1.49, crush 1.26, wing 1.62; repeated frames 0 in all six (before: wing every other frame in the close-up, crush every other frame in the close-up window, upright ratios up to 3.5, dent_poke the period-3 pattern). Lengths: crush 23.0 s, wing 52.5 s (the close-ups have a few frames more or fewer), the others unchanged.
* 2026-11-02 Coarser default mesh for the Panda scenarios (user: "make the meshing of the aluminum can a bit coarse ... so that simulation speed can be accelerated"): 1.5 x 1.5 mm, 14,980 elements, target dt 2.25e-7 s (see "Mesh choice of the Panda scenarios": study table, the choice and what is not kept). `can_crush.py` has a new `--target-dt` option. The four scenarios were re-run with state saving and both videos re-rendered and assembled
  (the panel shows 14,980 elements (1.5 x 1.5 mm) and the new speeds: upright 0.131, dent 0.127, side 0.123, dent_poke 0.127 times real time, physics alone, GPU 71 to 72 % busy at the start; before 0.026, 0.045, 0.033, 0.038 at 37 to 97 % load). Judder scan of the new clean videos (largest ratio of a frame difference to its neighbours' mean, repeats): upright 1.32, 0; dent 1.47, 0; side 1.47, 0; dent_poke 1.31, 0.
  Videos: upright 17.2 s, dent 10.3 s (real time), side 18.5 s, dent_poke 38.4 s. The results quoted in the sections above (tables with 33,488 elements) are the 1 x 1 mm reference and were not repeated.
* 2026-11-02 Reduced model study (POD of the deformation, ECSW, reduced Warp engine) against the full 1.5 mm shell FEM, for real time physics of the Panda scenarios: **stopped at the validation, not adopted** (section "Reduced model of the can"). Stage 2 gate (held-out projection error below 2 %) not met (2.3 to 6.4 % at 160 modes); ECSW residual 21 % with 2063 elements; the reduced engine runs at 193 us per step and is stable at 1e-5 s with modal mass scaling,
  but the dent force is 8 to 9 times too high at 2 and 5 mm of finger travel (47.6 / 111 N against 5.1 / 12.6 N) because the POD truncation error is element scale roughness that locks the thin wall (reduced internal force 120 to 350 times the true one in a replay, 80 and 300 modes alike). The scenarios, their videos and the physics speeds stay as they are. New in `can_crush.py`: options `offset_mm`, `limit_scale`, `tilt_deg` (variations for the training runs), a hook in `contact_phase`,
  `--rom FILE`, `--rom-dt`, `--target-dt`. Failures on the way: the first POD used the integral of the angular velocity as the rotation field (dominated by the drilling rotation, about 100 % projection error of the rotation); the first reduced runs blew up at 5e-6 s (the basis contains modes up to 278 kHz) until the modal mass scaling was added.
* 2026-11-03 Mesh rolled back by user decision ("do not make the mesh coarse. roll back with the mesh density"): the defaults of `can_crush.py` are 1.0 x 1.0 mm (33,488 elements) and target dt 1.5e-7 s again; `--target-dt` and the `--rom` options stay, off by default. The four scenarios were re-run on 1 x 1 mm with state saving and both videos rendered and assembled (dent in real time, the others at their earlier playback rates, interpolated frames, smooth moves).
  Outcomes against the earlier 1 x 1 numbers: dent 139.6 N, finger travel 32.7 mm (same); upright 167.2 N, not crushed (same); side 148.9 N at 45 mm, no hold (same); poke 115.8 N (115.9) and push 168.3 N (168.7). Panel: 33,488 elements (1 x 1 mm) and the newly measured speeds, robot time / wall time of the physics alone, GPU 70 to 73 % busy: upright 0.038, dent 0.036, side 0.036, dent_poke 0.037 (earlier 1 x 1 runs: 0.026 to 0.045 at other loads).
  Videos: upright 15.3 s, dent 10.7 s, side 18.3 s, dent_poke 36.0 s. Judder scan of the clean videos (largest ratio of a frame difference to its neighbours' mean, repeated frames): upright 1.32, 0; dent 1.33, 0; side 1.40, 0; dent_poke 1.49, 0; cut differences at the level of neighbouring frames.
* 2026-11-03 Viewpoint of the `dent` videos matched to the experiment `Robot_video/experiments/Aluminum can indent.mp4` (user: the clean simulation is shown next to the experiments). **The experiment corresponds to `dent`**: a hand squeezes the standing can at mid height from the side (fingers and palm on the two sides) until it has an hourglass waist, then lets go (the first 35 s of that file pour the can into a jar and are not part of it). Re-rendered from the saved states (no physics re-run, the camera does not change the physics); `can_crush.py --scenario dent --render-only`.
  **Camera of the experiment** (portrait 720 x 1280, 24 fps, fixed phone camera; fitted from the can, 122.3 mm tall and 66 mm wide, which spans 223 px (1.82 px/mm) with its base at 0.70 and its top at 0.53 of the frame height and its centre at 0.71 of the width): level (pitch 0), 14 cm above the table, 51 cm from the can, vertical field of view 69 degrees, the can 8 cm right of the optical axis. Measured: the can size and position in the frame; guessed: the field of view (a phone main camera, 69 degrees on the long side), from which the distance and height follow (the two are consistent with the pinhole model: 931 px focal length, 1.81 px/mm at 51 cm).
  **Simulation:** `MATCHED_VIEW` and `matched_camera` in `can_clips.py`: the same portrait frame (1080 x 1920 instead of 1920 x 1080 for `video_clean` and `video_detailed`), level camera 0.141 m above the table, 0.513 m from the can, fovy 69 degrees, the can at 0.71 of the width, the base at 0.70 and the top at 0.53 of the height (checked on the rendered frames). The camera stands on the side of the can away from the robot and looks along the hand direction towards the robot, so the two pads close on the left and right of the image and the waist shows as a silhouette like the experiment; the Panda is in the background (in the experiment the hand comes from the right side of the image: not matched, the robot approaches along the viewing axis). The close-up moves from this camera to 0.42 m from the contact point (elevation -6 degrees) and back, 1 s each way, unchanged otherwise. The detailed panel is compact (scale 0.62, top left) and does not cover the can (the can is in the right half). The main view stays real time. Scene differences: dark Panda table instead of the white table, no jar.
  **Trim of the experiment:** `experiments/Aluminum can indent_trimmed.mp4` = 35.0 s to 47.0 s of the original (12.0 s, 720 x 1280, 24 fps, audio kept, video re-encoded with x264 crf 17, no text): the hand enters at about 35.7 s, touches the can at 36.3 s, the can has its waist at about 45 s, the hand leaves at 46.3 s. Original untouched. **The real squeeze is much slower than the simulation:** about 10 s from the first touch to the crushed can against 2 s of robot time (1.96 s) in the simulation (the sim video is 10.7 s with the 4 s approach and the retreat); the simulated hand is a gripper closing at 20 mm/s up to its 140 N limit, the real hand squeezes slowly.
  Videos: `Robot_video/clean_simulation/can_crush_dent.mp4` and `detailed_simulation/can_crush_dent.mp4` (the previous landscape versions are in `Robot_video/_old_viewpoint/<same subfolder>/`). Jump and judder scan of the new clean video (90 x 160 grey): largest frame difference ratio 1.24, 320 frames, no repeated frames. Not done: the other scenarios (landscape, no experiment video), the white table and the jar, a hand-shaped gripper.


* 2026-11-06 No slow motion in the main videos (user decision): slow motion is a separate video. `upright`, `side` and `dent_poke_one_side` were re-rendered with `python examples/d_can_crush/can_crush.py --scenario <name> --render-only --real-time --slowmo`
  (render and assemble only, from the saved states, no physics): `video_clean.mp4` and `video_detailed.mp4` now play in real robot time throughout (panel "real time"; upright 7.4 s, side 9.6 s, dent_poke 20.1 s; the camera moves are
  as before, 1.0 s each way, the close-up window is the real-time stretch from the first contact to 90 % of the first phase's largest force, upright 5 frames, side 66, dent_poke 23). New `video_slowmo_clean.mp4` and `video_slowmo_detailed.mp4` = only the previous slow-motion
  close-up clip (`clips/contact_slowmo_*`: smooth zoom in, rate ramp to upright 28x, side 4.2x, dent_poke 9.5x slower than robot time, zoom out; `detailed` has the live rate in the panel). The old videos, clips, `render.json` and `summary.json` are kept as
  `*_old_slowmotion.*`. `dent` was already real time (no slow motion anywhere) and was not changed, it has no slow-motion video. `crush_video`: the simulated crush lasts 53.7 ms, 1.6 frames at 30 fps, so a real-time video would be
  about two frames long and is not made; its two videos are slow motion by design and are renamed `results/crush_video/video_slowmo_clean.mp4` and `video_slowmo_detailed.mp4` (`crush_video.py` writes these names).
  Code: `can_clips.render_clips(..., slowmo=True)`, `assemble_scenario` (cuts the slow-motion clip alone), `--slowmo` in `can_crush.py`.

* 2026-11-06 (later, replaces the main-video design of the entry above) `video_clean.mp4` and `video_detailed.mp4` of upright, side, dent_poke_one_side and dent are the main clip alone: fixed main camera, real time, no zoom, no close-up, no mesh lines (face heat map stays). The close-up lives only in `video_slowmo_*` (upright, side, dent_poke: slow-motion clip). `dent` has no slow motion (it was always real time), so its close-up clip is `video_closeup_clean.mp4` and `video_closeup_detailed.mp4` at real-time rate. `assemble_scenario` does this (`--assemble-only`, no re-render). Previous versions: `*_old_realtime_zoom.mp4`, `clips/render_old_realtime_zoom.json`. `crush_video` is unchanged.

## 2026-11-12, speed

Question: can the Panda scenarios (default: Warp, 1 x 1 mm, 33,488 elements, selective mass scaling to 1.5e-7 s, step 1.2e-7 s, shell at
v_sim = 0.5 m/s for a robot pressing at v_real = 0.02 m/s, robot time = 25 x shell time; robot time / wall time 0.036 at 71 % GPU load)
reach real time, by (1) software, (2) mass scaling within the accepted quasi-static energy limit, (3) a substructured reduced model?
**Answer: no, by none of the three; numbers below.** Machine: Ryzen 7 9700X, RTX 5070 Ti, Warp 1.18.0. Unless stated, the GPU was idle
when a timing was taken (nvidia-smi 0 %, 16 MiB, load average 0.4 to 2.2, other agents' CPU jobs only); the user re-times on an idle machine.
All result folders of this section are new (`results/qs_*_2026-11-12/`, `results/speed_2026-11-12/`); `results/upright`, `results/dent`,
`results/side` are untouched and serve as the baseline. No default changed: the default physics, scenarios and videos are as before.

### 1. Profile of the Warp engine (dent, mid squeeze)

`profile_warp.py 15` (output `results/speed_2026-11-12/profile_dent.json`): the dent scenario run to 15 mm of finger travel, then measured
there (17,472 self contact pairs, step 1.14e-7 s), idle GPU.

| item | time |
|---|---|
| CUDA graph replay (10 steps per graph incl. the pair rebuild), 1000 and 10,000 steps | **53.9 us per step** |
| uncaptured launches, wall | 84.2 us per step |
| element kernel (stress update, 5 Gauss points, return map, hourglass) | 31.3 us |
| node kernel (assembly of the element forces, update, table and 5 hand bodies) | 12.0 us |
| pair rebuild (grid reset, fill, pair build), every 10 steps | 77.3 us per rebuild = 7.7 us per step |
| self contact pairs (launched over the whole capacity of 803,712 slots, 17,472 used) | 5.4 us |
| pre_step (planes), pre_step_bodies | 3.3, 3.6 us |
| sum of kernel times (event timing, `wp.timing_begin(cuda_filter=wp.TIMING_KERNEL)`, adds about 2 us per small kernel) | 63.3 us |
| **one control step of `contact_phase` (100 shell steps), host wall** | **6.72 ms** = 67 us per shell step: GPU wait 5.39 ms, `energies()` 1.06 ms (2 MB copied to the host and summed in numpy), body velocities 0.12 ms, impulse read 0.08 ms, `stable_dt` 0.05 ms (kernel 18 us), `set_dt` 0.01 ms |

The physics real-time factor of the summaries counts only `step` + `synchronize` (the 5.39 ms), not the 1.3 ms of host work per control step.

**Lower bound.** One second of robot time is 0.04 s of shell time = 351,000 steps of 1.14e-7 s, so real time needs **2.85 us per step**.
`launch_floor.py` (`results/speed_2026-11-12/launch_floor.txt`, idle GPU): a CUDA graph of 5 empty kernels per step (the step has 5) costs
**2.87 us per step**, 4 kernels that touch one float per thread 3.28 us. The element and node state read and written per step is about 30 MB
(estimate: about 550 B per element, sig, ep, hourglass and shear state read and written, nodal gathers, corner forces and moments, energy slots;
about 350 B per node); streaming 32 MB in and 32 MB out takes 15.4 us (4.3 TB/s, the working set fits in L2), 64 MB 70 us. So a perfect
implementation of this algorithm needs about 3 us (launch) + 7 us (traffic) = **about 10 us per step**, 3.5 times more than real time allows,
and the present code is 5.4 times above that bound. Real time is out of reach of any software change of the full model at this step.

**Decision on software speed-ups.** Available exact changes and their size: launching the pair kernel over the pair count instead of the
capacity (about 3 us, needs graphs per launch size), fusing the two pre-step kernels (about 1 us), energies reduced on the device (1 ms of
host time per control step, not in the physics factor): at most 10 % of the GPU time and 20 % of the host loop. They cannot change the
conclusion and were **not implemented**.

**Found instead: float32 positions are wrong at the robot's speed.** At 0.02 m/s a step moves a node by 0.02 x 1.2e-7 = 2.4e-9 m; the
float32 spacing is 3.7e-9 m at 0.03 to 0.06 m and 7.5e-9 m at the lid height (0.12 m) in the can frame, so increments round to 0 or to one
spacing (the 2026-11-01 bug of the hand, now for the can nodes). New option, default off: `model.position_f64 = True` (`can_crush.py --x64`)
in `src/shell/warp_engine.py`: two new kernels `node_kernel_x64` (positions accumulated in float64, the plane and body gaps from the float64
position relative to the plane point / body centre, float32 copy for the element kernel, whose strain increments come from the velocities)
and `contact_pairs_x64` (node-triangle geometry from float64 positions relative to the node). Checks (`check_positions_f64.py`,
`results/speed_2026-11-12/check_positions_f64.txt`): (a) the default float32 path of the edited engine is **bitwise equal** to the backup
engine (positions after a 20,000 step crush with a body, 2 x 2 mm); (b) a box pushed 1 mm into the wall of the can (base ring held, 2 x 2 mm)
against the C++ engine (double): at 0.5 m/s float32 positions are off by 1.2 % of the displacement (force 0.06 %), float64 positions by
3e-6 (force equal); **at 0.02 m/s float32 gives 6.3 % position error and a 10 % low force (4.25 against 4.74 N)**, float64 positions 8e-5
and the same force as C++. Cost: +1.5 to +3 us per step (patch timing below). The x64 path was used for every run of section 2.

### 2. Mass scaling and the quasi-static limit

**Source (verified on the web, 2026-11-12).** The 5 % to 10 % is in *Getting Started with Abaqus*, not in the Analysis User's Guide:
"As a general rule the kinetic energy of the deforming material should not exceed a small fraction (typically 5% to 10%) of its internal
energy throughout most of the process." (Getting Started with Abaqus (Abaqus 2016), section 13.4 "Energy balance",
https://ceae-server.colorado.edu/v2016/books/gsa/ch13s04.html, a university mirror of the Dassault documentation; the same sentence is in
Getting Started with ABAQUS/Explicit v6.5, section 7.4, mirror https://classes.engineering.wustl.edu/2009/spring/mase5513/abaqus/docs/v6.5/books/gsx/ch07s04.html,
which returned 403 to me, so I read it only through search result snippets). The same guide, section 13.3 "Mass scaling"
(https://ceae-server.colorado.edu/v2016/books/gsa/ch13s03.html): "Scaling the mass ... has exactly the same influence on inertial effects as
artificially increasing the loading rate", "a mass scaling factor of 100 corresponds exactly to a loading rate scaling factor of 10", and
"excessive mass scaling, just like excessive loading rates, can lead to erroneous solutions"; in its channel forming example (section 13.5,
https://ceae-server.colorado.edu/v2016/books/gsa/ch13s05.html) the kinetic energy "should be no greater than a few percent of its internal
energy", mass scaling 5 was adequate, 10 near the limit, 25 (speed-up 5) too much. The Analysis User's Guide (Abaqus 2016, section 11.6.1
"Mass scaling", https://ceae-server.colorado.edu/v2016/books/usb/pt04ch11s06aus75.html) gives no number: "A limited amount of mass scaling is
usually possible for most quasi-static cases", useful "for quasi-static analyses in which the kinetic energy in the model should remain small".
So the user's "a few %" is right; the number comes from the Getting Started guide. I read these through WebFetch summaries of the pages
(quotes as returned), not the PDF manuals.

**Runs.** `can_crush.py --scenario S --v-sim V --controller-ref-v 0.5 --x64 --no-states` (new options, defaults unchanged):
`--controller-ref-v 0.5` scales every controller time that is given in shell time (control chunk 100 steps, force filter 0.1 ms, hold 1.5 ms,
settle 2 ms, snapshot 40 us) by 0.5 / V, so that **the robot controller is the same in robot time in every run** and only the shell speed
changes (at 0.02 m/s: chunk 2500, filter 2.5 ms, hold 37.5 ms, settle 50 ms); `--contact-vreg` sets the regularisation speed of the self
contact friction tanh(v / vreg) (model default 0.01 m/s, a speed, so the time scaling symmetry needs it proportional to v_sim: 0.01 x V / 0.5;
runs marked "vreg" do so); `--no-states` skips the frame states (no video). At 0.02 m/s there is no time scaling: shell time is robot time,
and the 0.5 m/s production run is the same robot motion with uniform mass scaling by (0.5 / 0.02)^2 = 625 on top of the selective scaling.
Kinetic / internal energy is the scenario definition (largest value while the force is above 10 % of the limit, loading, hold, unloading;
internal includes hourglass). Comparison script `compare_speeds.py` (outputs `results/speed_2026-11-12/compare_<scenario>.json`).

**Dent (squeeze, gripper 140 N)**, float64 positions, vreg proportional to the speed; the reference is the robot's real speed (0.02 m/s,
no time scaling, 17.44 million steps). Force = filtered finger force at the first control step at or past the finger travel (loading).
"Equivalent mass factor" = uniform mass scaling at the robot's 0.02 m/s that gives the same run, (v_sim / 0.02)^2, on top of the selective scaling.

| v_sim (m/s) | equiv. mass factor | kinetic / internal max | F at 5 / 10 / 15 / 20 / 25 / 30 mm (N) | force vs 0.02 m/s at 10 to 25 mm | max force (N), finger travel (mm) | dents after release (mm), shortening (mm) | steps, physics wall (s), robot time / wall |
|---|---|---|---|---|---|---|---|
| **0.02** (robot speed) | 1 | 0.0125 | 13.4 / 33.6 / 46.0 / 78.7 / 104.2 / 119.8 | reference | 138.6, 32.9 | 32.0 / 27.1, 11.3 | 17,440,000, 973, 0.0020 |
| 0.02, vreg 0.01 (not scaled) | 1 | 0.0125 | 13.4 / 33.6 / 46.0 / 78.7 / 104.2 / 119.4 | 0.0 % | 138.7, 32.9 | 31.9 / 27.1, 11.3 | 17,450,000, 1001 (GPU 54 % busy at start, my nonlinear zone run) |
| 0.1 | 25 | 0.0134 | 13.4 / 35.0 / 46.9 / 83.0 / 110.0 / 112.7 | +2 to +6 % | 139.4, 32.0 | 31.3 / 28.1, 10.1 | 3,256,000, 181, 0.0103 |
| 0.25 | 156 | 0.0132 | 13.5 / 35.7 / 48.9 / 84.1 / 110.2 / 115.5 | +6 to +7 % | 139.1, 31.9 | 31.3 / 28.1, 9.7 | 1,318,400, 73, 0.0255 |
| **0.5** (production) | 625 | 0.0140 | 13.5 / 36.0 / 50.3 / 84.3 / 113.7 / 134.0 | +7 to +9 % | 139.2, 30.9 | 30.4 / 28.5, 9.1 | 626,800, 35, **0.0517** |
| 0.5, float32 baseline `results/dent` | 625 | 0.0128 | 13.5 / 36.3 / 49.6 / 86.6 / 117.6 / 124.8 | +8 to +13 % | 139.6, 32.7 | 32.5 / 28.4, 10.2 | 698,700, 54, 0.036 (GPU 70 % busy) |
| 1.0 | 2,500 | 0.0149 | 13.4 / 35.2 / 50.5 / 88.8 / 119.5 / 133.6 | +5 to +15 % | 138.8, 30.9 | 29.4 / 29.4, 8.8 | 319,850, 18, 0.103 |
| 2.0 | 10,000 | **0.043** | 13.1 / 36.6 / 51.7 / 89.1 / 119.9 / 127.3 | +9 to +15 % | 138.6, 32.0 | 29.7 / 30.0, 9.5 | 169,050, 10, 0.190 |
| 5.0 | 62,500 | **0.32** | 12.7 / 35.4 / 55.9 / 91.9 / 126.3 / 135.3 | +6 to +22 % (+64 % at 2 mm) | 141.0, 30.9 | 28.4 / 28.4, 8.3 | 68,500, 3.8, 0.51 |
| 12.5 | 390,625 | **4.5** | 34.9 / 63.7 / 77.9 / 111.6 / 129.0 / 141.3 | +24 to +90 % (+427 % at 2 mm) | 166.5, 33.5 | 32.2 / 32.8, 12.7 | 42,072, 3.9, 0.70 (chunk of 4 steps: uncaptured launches) |

(0.5 m/s float64 against the float32 baseline: forces within -3 to +7 %, finger travel 30.9 against 32.7 mm; this is the fold-path scatter the
earlier README entries describe, the two 0.02 m/s runs agree to 0.3 %.)

**Upright (push on the lid, arm limit 162.4 N).**

| v_sim (m/s) | kinetic / internal max | F at 1.5 / 2.0 / 2.5 / 2.8 mm (N) | max force (N), travel (mm) | lid dish under load / after (mm) | outcome |
|---|---|---|---|---|---|
| **0.02**, float64, vreg scaled | 0.0084 | 11.9 / 44.1 / 101.7 / 146.7 | 164.8, 2.86 | 1.90 / 0.21 | held at the limit, not crushed |
| 0.02, float64, vreg 0.01 | 0.0082 | the same to 0.1 N | 164.8, 2.86 | 1.90 / 0.19 | the same |
| 0.02, **float32** positions | 0.031 | 10.8 / 41.3 / 97.0 / 141.1 (-3 to -10 %) | 164.6, 2.90 | 1.94 / 0.22 | float32 rounding (section 1) |
| **0.5** float64 | 0.075 | 10.7 / 45.9 / 100.8 / 145.9 (-10 to +4 %) | 166.8, 2.86 | 1.89 / 0.38 | held |
| 0.5 float32 baseline | 0.078 | 10.7 / 45.6 / 101.3 / 147.3 | 167.2, 2.87 | 1.90 / 0.36 | held |
| 1.0 | **0.40** | 11.0 / 44.2 / 93.2 / 149.4 (11.8 N impact at 1.0 mm, 0 at 0.02 m/s) | 166.1, 2.87 | 1.92 / 0.23 | held |
| 2.0 | not finished | | force oscillates between 150 and 179 N around the limit | | **no hold**: the hold test (2 % for 0.375 ms) never passes and the oscillating lid is pushed in to **8.25 mm** of travel (2.9 at 0.02 m/s); stopped by me after 316 ms of shell time |
| 5.0 | not finished | | up to 205 N | | no hold, 6.6 mm at 31 ms, stopped (watchdog) |
| 12.5 | not finished | | up to 256 N | | no hold, 11.8 mm at 30 ms, stopped (watchdog) |

**Side (push on the middle of the wall, 45 mm).** 0.02 m/s against 0.5 m/s (float64): kinetic / internal 0.013 against 0.069; force at 5, 10,
20, 30, 38, 45 mm 12.6, 37.1, 68.3, 89.7, 111.5, 147.1 N against 14.0, 39.0, 71.9, 90.0, 98.4, 150.4 N (0.5 m/s is +11, +5, +5, 0, -12, +2 %; the
38 mm value is a fold event); max 147.1 against 150.4 N; wall flattened 32.80 against 32.81 mm after unloading, can shortened 11.8 against 12.0 mm;
24,167,500 steps in 1354 s (0.0019) against 931,300 in 52 s (0.049). The float32 baseline `results/side` is within 1.5 % of the 0.5 m/s float64 run.

**What this says.** (a) The kinetic / internal ratio of the scenario definition does not measure the loading rate below 1 m/s: in the dent
it is 0.0125 at the robot's speed and 0.013 to 0.015 up to 1 m/s; it is set by the vibration released by local folds and snaps, which happen
at any loading rate. The force is the sensitive measure: in the dent the force at 10 to 25 mm of finger travel rises steadily with the shell
speed, +2 to +6 % at 0.1 m/s, +6 to +7 % at 0.25 m/s, +7 to +9 % at the production 0.5 m/s, +5 to +15 % at 1 and 2 m/s, +6 to +22 % at 5 m/s. (b) **The production
setting (0.5 m/s, uniform mass factor 625 at the robot's speed) is inside the Abaqus energy guideline in every scenario** (dent 0.014, side
0.069, upright 0.075) and its results at the robot's speed differ by: dent force +7 to +9 % in the second half of the squeeze, finger travel
at the limit 30.9 to 32.7 mm against 32.9 mm, dents after release within 0.5 to 1.6 mm, shortening 9.1 to 10.2 against 11.3 mm; upright
within 4 % from 2 mm on (1.2 % at the maximum); side within 5 to 11 % below 20 mm and 2 % at the end. (c) The energy guideline is passed up to
2 m/s in the dent (0.043, equivalent mass factor 10,000) but not in the upright push (0.40 already at 1 m/s, and the controller no longer
holds at 2 m/s).

**Real time by mass scaling.** One robot second at v_sim costs (0.02 / v_sim) / dt steps; measured robot time / wall time on the idle GPU is
0.052 at 0.5 m/s (float64 positions, 55.4 us per step; float32 53.9 us), proportional to v_sim (0.103 at 1, 0.190 at 2, 0.51 at 5 m/s).
**Real time needs v_sim of about 9.7 m/s, a time scaling of 485 against the robot or a uniform mass factor of about 235,000 at the robot's
speed** (19 times the production setting). Measured at the neighbouring speeds: kinetic / internal 0.32 at 5 m/s and 4.5 at 12.5 m/s in the dent
(interpolated in log-log, about 2 at 9.7 m/s; not run), dent forces +17 to +90 % and +64 to +430 % at the first contact; the upright push does
not even hold its limit at 2 m/s. Inside the 5 to 10 % guideline the largest speed-up is v_sim = 2 m/s for the dent (robot time / wall 0.19,
5 times short of real time; force already +9 to +15 %) and about 0.5 m/s for the upright push (0.075; 0.052, 19 times short). **Mass scaling
cannot reach real time inside the accepted energy limit; it falls short by a factor 5 (dent) to 19 (upright).** The 12.5 m/s run measured
0.70 only because its control chunk of 4 steps is shorter than the 10 step CUDA graph (uncaptured launches); with graphs it would be about 1.3.

### 3. Substructured reduced model: feasibility bound (not built)

Idea (the remaining route of the 2026-11-02 study): the full nonlinear shell only in a patch around the fingers, a linear Craig-Bampton
superelement (floating frame) for the rest. Measured before building:

**Extent of the nonlinear zone** (`nonlinear_zone.py`, default scenarios, float32 Warp, every 0.5 ms of shell time; rigid motion of the
whole can removed by a least squares fit; outputs `results/speed_2026-11-12/nonlinear_zone_<scenario>.json/.npz`). An element counts as
outside a linear superelement once it has yielded (any Gauss point), its normal has turned by more than 0.1 rad, or its centre has moved by
more than one wall thickness (0.103 mm) normal to its initial surface (a thin shell is geometrically nonlinear at deflections of the order
of its thickness; the threshold is my choice, the 0.05 rad and 1 mm counts are in the files).

| scenario | plastic (end) | normal rotation > 0.1 rad | normal deflection > t | union, fraction of the 33,488 elements | over time |
|---|---|---|---|---|---|
| dent | 54 % (127 of 161 rings) | 95 % | 100 % | **100 %** | 29 % at 3 mm of finger travel, 52 % at 6 mm, 91 % at 12 mm, 100 % at 30 mm |
| side | 33 % | 94 % | 99.8 % | **100 %** | 48 % at 4 mm, 83 % at 12 mm, 95 % at 20 mm |
| upright | 0.6 % | 6 % | 18 % | **19 % (6,435 elements)** | 0 up to 1 mm, 5.5 % at 1.5 mm, 9 % at 2.5 mm, 19 % at 2.9 mm (lid, neck and foot; rows at both ends of the can) |

In the squeeze and the side push the whole can leaves the linear range (the waist and the flattening involve every ring); a patch would be the
whole can. Only the upright push has a localised zone (19 %, in two separate regions, lid and foot).

**Cost of a patch with the same 1 x 1 mm elements** (`patch_cost.py`, bands of rings cut from the can mesh, same thickness, materials and
selective mass scaling, self contact on, table plane and 5 hand bodies, CUDA graph replay, idle GPU at start; `results/speed_2026-11-12/patch_cost.json`):
the step stays 1.2e-7 s (it is set by the element size), and the cost per step is

| elements | 208 | 416 | 832 | 1,664 | 3,328 | 6,656 | 13,312 | 26,624 | 33,488 (whole can) |
|---|---|---|---|---|---|---|---|---|---|
| us per step (float64 positions) | 18.3 (19.9) | 21.3 (22.6) | 23.5 (25.0) | 23.8 (25.2) | 24.6 (25.8) | 24.8 (26.2) | 27.9 (29.1) | 42.7 (45.0) | 53.0 (56.1) |

A 208 element patch still costs 18 us per step: per kernel (event timing) element kernel 9.5 us (the latency of one thread's stress update with
5 Gauss points, no parallelism left to hide it), node kernel 7.4 us (the loop over the planes and 5 bodies), the small kernels about 3 us each
under event timing. **Bound:** with a superelement that costs nothing and a patch of any size, a step costs at least 18 us against the 2.85 us
real time needs at the production time scaling, so the best possible robot time / wall time is 0.16 (the upright patch of 6,435 elements:
about 25 us, 0.11; the full model 0.052). Real time would additionally need the mass scaling of section 2 (a factor 6 to 9 in speed), which is
outside the energy limit. The coupling was therefore **not built** (no `src/shell/substructure*.py`).

### Optional routes, short assessment (estimates from general knowledge, not measured, not implemented)

* **Implicit quasi-static (Abaqus/Standard style, Newton on the static equilibrium).** No inertia at all, so no rate error, and the increment
  is set by the nonlinearity, not by the element size. But the problem has buckling, snap-through, folding and self contact: a static solver
  needs stabilisation or arc length control (Riks) and many small increments; a sparse factorisation of about 200,000 shell DOF costs of the
  order of 0.1 to 1 s on this CPU per Newton iteration (estimate), and a robot second of the squeeze (16 mm of finger travel) needs hundreds of
  increments with several iterations each: minutes per robot second, not real time; and the self contact with folding is exactly where
  explicit codes are preferred in practice.
* **Local POD per contact configuration.** The 2026-11-02 study showed the global POD locks because its truncation error is element scale
  roughness in an almost inextensional, bending dominated wall (reduced internal force 120 to 350 times the true one); a local basis per
  configuration has the same kind of truncation error, so it does not address the cause. Bases that contain the inextensional deformations
  (nonlinear manifolds, LSPG, curvature regularised bases) are research steps, not established practice.

### Changed and new files (backups `*.bak_2026-11-12`)

* `src/shell/warp_engine.py`: optional float64 positions (`model.position_f64`, kernels `node_kernel_x64`, `contact_pairs_x64`); the
  default path is unchanged (bitwise equal). Backup `src/shell/warp_engine.py.bak_2026-11-12`.
* `examples/d_can_crush/can_crush.py`: options `--x64`, `--controller-ref-v`, `--contact-vreg`, `--no-states`; `summary.json` also records the
  controller times, `position_f64` and `contact_vreg`. Defaults unchanged. Backup `can_crush.py.bak_2026-11-12`.
* New: `profile_warp.py`, `launch_floor.py`, `check_positions_f64.py`, `compare_speeds.py`, `nonlinear_zone.py`, `patch_cost.py`; results
  in `results/speed_2026-11-12/` (logs of every run, `queue.log` with the machine state at the start and end of every run) and `results/qs_*_2026-11-12/`
  (summary, force plot and log of each run, no states).
* Tests: the ten `tests/test_shell_*.py` files and `tests/test_panda_push.py`: 47 passed (run while my side 0.02 m/s run used the GPU).

### Failures and corrections on the way

* The first 0.02 m/s dent run used the default self contact friction regularisation (0.01 m/s), which breaks the time scaling symmetry; a
  second run with 4e-4 m/s gave the same forces to 0.3 % (the friction is fully mobilised either way), so both are kept.
* The fast upright runs (2, 5, 12.5 m/s) never satisfied the hold test of the controller and would have run until the 30,000 s wall limit;
  I stopped them (2 m/s by hand after 316 ms of shell time, 5 and 12.5 m/s by a watchdog at 30 ms); they have no `summary.json`, their
  numbers above are from the logs.
* My first 0.02 m/s upright (float32) and side (vreg not scaled) runs in the first queue were not started: the queue was replaced after the
  vreg finding; the float32 upright run was made with the scaled vreg.

### Conclusion

Real time in robot time is not reachable for this example on this machine with the full shell model, with mass scaling inside the accepted
energy limit, or with a substructured model: (1) the full model is 5.4 times above its own lower bound (about 10 us per step) and that bound is
3.5 times above the 2.85 us real time needs; (2) mass scaling to real time needs a uniform factor of about 235,000 at the robot's speed (v_sim
about 9.7 m/s), where the dent's kinetic / internal energy is of order 1 (0.32 at 5 m/s, 4.5 at 12.5 m/s) and the forces are 20 to 90 % off;
the guideline allows about 2 m/s for the dent (0.19 of real time) and 0.5 m/s for the upright push (0.052); (3) the nonlinear zone is the whole
can in the dent and side scenarios, and even an arbitrarily small patch costs 18 us per step (0.16 of real time at best). The production
setting is quasi-static by the Abaqus guideline (0.014 to 0.075) and its forces are within 2 to 9 % (dent squeeze 7 to 9 % high in its
second half) of the run at the robot's real speed. The project rule "every example real time" is not met by this example; the remaining
honest options are to accept the stated real-time factor (0.052 on an idle GPU, physics alone) or a research-level reduced model.

## 2026-11-15, speed-up of the Warp shell engine (same physics)

Goal: a faster `src/shell/warp_engine.py` without any change of the physics (same element, integration points, time step,
mass scaling, load-rate scaling, contact law, mesh, float32 state). **Result: the dent scenario runs 1.63 times faster, robot
time / wall time 0.052 to 0.085 (physics only), with bitwise equal shell states wherever the old engine itself is reproducible.**
System of every number: dent scenario (`can_crush.py --scenario dent`, kinematic arm), US 355 ml can, mesh 1 x 1 mm, 33,488
elements, 33,696 nodes, Warp float32 on the RTX 5070 Ti, selective mass scaling to 1.5e-7 s (step 1.14e-7 to 1.2e-7 s), hand at
0.5 m/s on the shell (25 x the robot's 0.02 m/s), self contact, table plane, 5 hand bodies; physics only (engine steps plus
synchronisation), no rendering, no states saved. GPU used by no other process in every timed run (nvidia-smi before and after);
see the machine notes below for the CPU load.

### Profile, before and after (`engine_opt_bench.py profile`, state of the dent at 15 mm of finger travel, 17,472 contact pairs)

Per kernel: CUDA events around uncaptured launches (adds about 2 us per launch, so the column sums exceed the graph time); the
graph replay is the real cost (the scenario runs 100-step chunks with a synchronise, which gives the same number within 0.1 us).
Machine idle at the start (load 0.39, GPU 0 %, no compute process, machine lock held).

| per step | before (us) | after (us) |
|---|---|---|
| element kernel (stress update, 5 Gauss points, return map, hourglass) | 31.3 | 18.3 (includes the start of the step) |
| pre_step (plane) + pre_step_bodies (5 bodies) | 3.3 + 3.5 | 0 (done by the first threads of the element kernel) |
| node kernel (assembly, update, table, 5 bodies) | 12.2 | 8.9 |
| self contact pair forces | 5.4 | 5.3 |
| pair search every 10 steps (per rebuild) | 7.0 (69.9) | 5.2 (52.0) |
| grid reset + fill every 10 steps | 0.7 | 0.8 |
| sum of event-timed kernels | 63.4 | 38.4 |
| **CUDA graph replay** | **53.9** | **32.1** |

**What bound it.** Not arithmetic and not plasticity: timing-only ablations of the old element kernel (physics switched off part by
part, graph of 100 launches at the 15 mm state, 27.8 us per launch) gave: the corner force and moment stores 10.5 us, the Gauss
point stress / strain loads and stores 4.5 us, the float64 energy slots 2 us, the return-map Newton iterations 0 us (removing
them changed nothing), sin / cos of the spin 0.3 us. The cost was memory **store patterns**: an element thread wrote its four
corner forces as `vec3` at `fe[4 e + I]`, i.e. 4-byte stores 48 bytes apart across a warp (and 60 bytes apart for the Gauss
point state `sig[e * 5 + k]`); each such store instruction touches 32 to 48 partially written sectors. A plain test kernel
that only writes 5 `vec3` per thread in this layout takes 12.1 us for 33,488 threads, the same data written as contiguous rows
4.3 us (scratch test, described in DETAILS.md). The kernels run in one wave (33,488 threads, about 15
warps per SM), so latency is not hidden either.
*Correction (2026-11-21, section "step cost: occupancy and kernels" below, driver occupancy query): this held for the element
kernel profiled here (122 registers, 2 blocks of 256 per SM, 0.94 waves), not for the tiled element kernel kept below (223
registers, 2 blocks of 128 threads per SM, 262 blocks = 1.87 waves). "About 15 warps per SM" is the warp count per SM, not a
residency check.*

### The changes (all in `src/shell/warp_engine.py`; backup `warp_engine.py.bak_2026-11-15opt`)

| change | gain per step (graph) | effect on results |
|---|---|---|
| corner forces and moments stored component-major, `fem[6 I + c, e]` (consecutive elements write consecutive addresses); the node kernel sums the same values in the same order | element 31.3 to about 19 us (event timing) | bitwise equal |
| start of the step (plane / body impulse, positions, cleared forces and contact potential) done by threads i < 1 and i < 5 of the element kernel instead of two launches | about 5 us (two launches and their latency) | bitwise equal |
| node kernel: the external load and damping terms skipped when they are exactly zero (no float64 read-modify-write of two energy slots per node); `body_sdf` without run-time vector indexing (it put two vectors in local memory) | node 12.2 to 8.7 us | bitwise equal (adding exact zeros) |
| pair search with 8 threads per triangle (one cell each of the 2 x 2 x 2 block; thread 0 also any further cell of a stretched triangle) | 2.0 us (69.9 to 52.0 us per rebuild) | same pair set; the list order differs, as it already did from run to run (atomic counter) |
| tiled element kernel (128 threads): Gauss point stresses and plastic strains written through a shared-memory tile as contiguous rows of the unchanged `sig` / `ep` arrays; through-thickness loop unrolled | 0.8 us (32.9 to 32.1) | bitwise equal |
| one CUDA graph per 100 steps (10 rebuild blocks) besides the 10-step graph | 0.15 us | none |
| pair force kernel on a fixed 65,536 threads looping over the pairs found, instead of one thread per slot of the 803,712-slot capacity | below 0.1 us | none (same pairs, atomic order as before) |

Total in graph replay 53.9 to 32.1 us per step (1.68 x). The first four rows were built and timed together (53.9 to 32.9 us in
graph replay); their split is from the event timing of each kernel and the ablations (pair search, graph size), so it is approximate.

### Verification

* Old against new engine without self contact (`check` script of DETAILS.md: 2 x 2 mm can crushed by the platen with two bodies
  pushing on the wall, 6000 steps; float64 positions 3000 steps; damping 1e3, 3000 steps; 1 x 1 mm, 2557 steps, an odd count to
  use all graph paths): **positions, velocities, rotations, stresses, plastic strains, hourglass and shear state, element and
  node energy slots bitwise equal**. Only the plane and body impulses differ in the last digits, and they differ in the same way
  between two runs of the old engine (float atomics).
* Short axial crush (`engine_opt_bench.py crush`: `crush_run.run`, 1 x 1 mm, 3 m/s, 5 mm, 38,300 steps, self contact on): node
  positions, velocities, stresses and energies bitwise equal between old and new; platen force within 4e-4 N of 1982 N (old vs
  old: 2e-4 N); energy balance error 4.0e-4 in all runs; 48.7 against 30.8 us per step (1.58 x).
* Whole dent scenario, three runs of each engine back to back (`engine_opt_bench.py dent`, `engine_opt_compare.py`,
  `results/speed_2026-11-15opt/dent_compare.json`). Self contact makes every run different in the last digits (atomic order),
  and the fold pattern amplifies that; the new runs lie inside the scatter of the old ones:

| run | us / step | robot / wall | max force (N) | finger travel at max (mm) | dents under load (mm) | dents after release (mm) | shortening (mm) | force at 5, 10, 15, 20, 25, 30 mm (N) |
|---|---|---|---|---|---|---|---|---|
| old 1 | 53.71 | 0.0521 | 139.7 | 32.70 | 32.58 / 28.09 | 32.48 / 28.46 | 10.24 | 13.5, 36.3, 49.6, 86.6, 117.7, 124.8 |
| old 2 | 53.77 | 0.0521 | 139.7 | 32.70 | 32.59 / 28.12 | 32.48 / 28.46 | 10.25 | same to 0.1 N |
| old 3 | 53.81 | 0.0520 | 139.7 | 32.70 | 32.58 / 28.08 | 32.49 / 28.47 | 10.24 | same to 0.1 N |
| new 1 | 32.96 | 0.0849 | 139.4 | 32.69 | 32.58 / 28.08 | 32.50 / 28.43 | 10.24 | same to 0.1 N |
| new 2 | 33.48 | 0.0836 | 139.6 | 32.70 | 32.58 / 28.08 | 32.48 / 28.48 | 10.24 | same to 0.1 N |
| new 3 | 33.05 | 0.0847 | 139.6 | 32.68 | 32.58 / 28.08 | 32.48 / 28.47 | 10.24 | same to 0.1 N |

  The paper run (`results/dent/summary.json`) had 139.5 N, 32.6 / 28.1 and 32.5 / 28.5 mm, 0.0521. Differences new against old: max
  force 0.1 to 0.3 N (old against old 0.0 N; the filtered maximum depends on the 100-step chunk where the hold starts), dents 0.03 mm
  (old against old 0.04 mm), step count 698,400 to 699,200 against 698,600 to 701,500.
* Tests: `tests/test_shell_*.py`, `tests/test_beer_pong_shell.py`, `tests/test_space_pingpong.py`: 71 passed, 1 failed; the failure is
  `test_beer_pong_shell.py::test_status_panel_rows_of_the_detailed_video` (KeyError 'machine' in `beer_pong_clips.py`, the
  status panel of the beer pong video, changed by another agent at 19:25; it does not run the shell engine). The Warp against C++
  (double) tests (`test_shell_engines.py`, `test_shell_bodies.py`) pass with their unchanged tolerances (positions 5e-4 of the
  displacement, forces 2e-3, same pair counts).
* `RomEngine` (reduced engine, subclass; `rom_dent_80.npz`, 1.5 x 1.5 mm, 5e-6 s): 200 steps bitwise equal positions old vs new
  (it now replays the 100-step graph too). With my ad hoc test of the bodies moving at 0.5 m/s from the start pose it gives NaN
  after 1000 steps in the old and the new engine alike (not a scenario setting; not investigated).
* Other users of the engine: `RomEngine` (subclass) keeps `element_kernel`, `fe` / `me`, `pre_step*` unchanged; `can_dynamic.WarpSnapshot`
  copies the same state arrays (no new state array; `fem` is overwritten every step before it is read); `sig` and `ep` keep their
  layout (the new kernel writes them through 2D views of the same memory, so they must not be rebound to new arrays).

### Machine notes of the timing

Every timed run: no other GPU process (nvidia-smi before and after), the machine lock `results/MACHINE_LOCK`, 1-minute load
below 0.5 when the lock was taken. During the dent runs other agents started CPU jobs (load 1 to 4.4: `build_basis.py` with three
workers, then `tennis_ball.py`); the GPU stayed ours. The dent times do not depend on it: new 32.96 us at load 0.8 and 33.05 us at
load 2.7; old 53.71 to 53.81 us throughout; the profile pair (old 53.86, new 32.09 us in graph replay) was taken at load 0.4 to 0.5.

### Tried and not kept (measured)

* Element kernel with all Gauss point state loaded first and the loop unrolled: 173 to 181 registers, two waves instead of one,
  35 us instead of 31 us; with a 128 register cap 35 us (spills). A flat Newton loop (a lane works through its plastic Gauss points
  one after the other instead of waiting at each point for the slowest lane): no gain (the Newton iterations cost nothing measurable).
* Corner forces scattered into node order (so the node kernel reads them contiguously): element +4.4 us, node -2 us, net loss;
  replaced by the component-major layout.
* All element state (also shear, hourglass, frame vector, float64 energy slots) through tiles: 22 us instead of 18, and not
  bitwise equal (not investigated further); the energy slots alone through a tile: +0.8 us. Register cap 128 on the tiled kernel:
  21 us instead of 18.
* Node kernel: bounding-sphere test before the body distance (exact): no gain; one `vec4i` load of the corner list instead of the
  `node_ptr` / `node_list` pair: no gain. The 5-body loop costs about 3 us of the 8.9 us (ablation), but neither the atomics nor the
  distance evaluation (both tested) explain it.
* Pair search: a tighter sphere test before the closest point (exact): no gain. Of the 52 us per rebuild, the linked-list walk is
  about 40 us, the closest-point test 11 us, the appends 3 us.
* Block size 64, 128, 256: within 0.5 us.

### What bounds it now

32 us per step: element kernel about 16 us (graph), node about 7 us, pair forces about 4 us, pair search 5.5 us per step, launch
gaps the rest. Each kernel has one thread per element, node or pair (33,488 / 33,696 / 17,472 threads, one wave of about 15 warps
per SM; *corrected 2026-11-21: the tiled element kernel needs 1.87 waves, 223 registers allow only 2 blocks of 128 threads per SM;
node 0.47 and pair force 0.61 waves, see the section "step cost: occupancy and kernels"*), so every kernel lasts as long as one thread's chain of dependent loads and operations; the remaining strided stores
are those of the public state layouts (`x`, `v`, `w` as `vec3`, the shear and hourglass `vec2`, the float64 energy slots) that the
other code reads. The data touched per step (about 20 MB) fits in L2; streaming it would take about 5 to 7 us, plus about 3 us of
launches (the 10 us bound of 2026-11-12), so the engine is now about 3 times above that bound (was 5.4 times). Real time of the
dent at this load-rate scaling needs 2.85 us per step (README 2026-11-12); it remains out of reach of software changes of this
model: robot time / wall time 0.085.

New files: `engine_opt_bench.py` (state, profile, dent, crush), `engine_opt_compare.py`; results in `results/speed_2026-11-15opt/`
(`profile_final_old.json`, `profile_final_new.json`, `dent_*/summary.json`, `dent_compare.json`, `crush_*.json/.npz`). The paper
(robot time / wall time 0.052) was not edited.

## 2026-11-16, round r: idle timing of the dynamic-arm dent on the new engine, video, Fig. 1 candidate

**Timing** (physics only, `--no-states`, no rendering; `results/timing_1116r/` of the repository: lock file and idle gate before every
run, a sampler during it; RTX 5070 Ti, 16 CPU threads; 2026-11-16 01:08 to 01:56 EST; no other process above 20 % CPU and no other GPU
process in any sample). Robot time / physics wall of the contact phase:

* kinematic 140 N (S = 25, float32): **0.0851 / 0.0850** (round opt 0.085, old engine 0.052);
* dynamic 70 N, `--dyn time_scale=25` (sensitivity): 0.0444 (warm-up), **0.0454**; whole run 0.107; slowest phase the squeeze 0.030;
* dynamic 70 N, the default S = 1 (float64 positions), the Fig. 1 scene: **0.0018** (4.197 s in 2336 s; round l 0.00122 with the old
  engine: 1.47x); whole run 0.0053; slowest phase the hold 0.0016; every coupled arm step late (0.30 to 0.94 s each, 1.81 interface
  iterations on average); approach and retreat 17 to 20x real time.

The 47x between the kinematic and the default dynamic dent is the model: no time scaling (8.65 million shell steps per robot second
against 0.35 million) and the interface iteration with roll-back (1.8 shell intervals per accepted arm step). `can_dynamic.py` now logs
the physics wall of every arm step (`dyn_log.npz` key `wall_step`; backup `can_dynamic.py.bak_2026-11-16r`; no physics change).

**Dent** (S = 1): 70.07 N, finger travel 19.47 / 19.42 mm, dent under load 18.81 / 18.80 and 18.75 / 18.72 mm (timing run, states run),
2 ms after the force reached zero 17.93 / 17.83 and 17.79 / 17.83 mm; no buckling. Round l: 18.90 / 18.94 mm under load. The 0.1 to 0.2 mm
(0.5 to 1 %) is of the size of the run-to-run scatter of this coupled loop (two identical S = 25 runs differ by up to 0.18 mm; the self
contact's atomic summation order of the engine, amplified by the hand-can feedback); see DETAILS round r.

**Video** `results/dent_dyn1116/` (`--scenario dent --arm dynamic --out ...` with states, then `--render-only`): `video_clean.mp4` /
`video_detailed.mp4` (1080 x 1920, 372 frames, 12.4 s at 1x, the experiment camera), `video_closeup_{clean,detailed}.mp4` (63 frames, 1x).
The panel shows 0.0018x real time from `panel_speed.json` (the idle timing run `results/timing_1116r/runs/can_dyn_1` and its machine
state); `can_clips.py` (backup `.bak_2026-11-16r`) now says "Warp GPU, float64 node positions" for such a run (it said float32) and prints
speeds below 0.01 with two significant digits (0.0018 was "0.002"). Candidate Fig. 1 tile: `results/fig1_dyn1116/teaser_can.png` of the
repository (frame 305, 10.17 s, 1.81 s into the retreat as the paper's tile, same window): visibly different from the 140 N tile.

## 2026-11-21, graded mesh (and subcycling bound)

Goal (user request): speed up the Panda can scenarios with a non-uniform mesh, 1 x 1 mm wherever the can yields or folds and coarser
elements (at most 2 mm) only where the wall stays elastic and nearly linear; standard crash-FEM mesh grading and nothing else (same
element, integration points, material, contact law, mass-scaling rule, load-rate scaling). **The default stays the uniform 1 x 1 mm mesh;
the graded mesh is an option (`can_crush.py --mesh-grading <spec>`).** Results: `results/mesh_grading_2026-11-21/`.

**Result in one paragraph.** Only the upright push has an elastic region worth coarsening (the dent squeeze, the side push and the
earlier one-sided poke deform and mostly yield everywhere). For upright, the graded mesh `upright_2x2_taper` (17,368 elements instead
of 33,488) runs at **robot time / wall time 0.125 against 0.093 (1.34 x)** and `upright_2x2_foot_taper` (16,120) at **0.131 (1.40 x)**,
idle machine, back to back, physics only. Their forces differ from the 1 x 1 reference by -0.3 to -0.6 % (max force 166.5 against 167.2 N)
and the lid dish by +0.01 mm under load and -0.03 to -0.05 mm after release; that is outside the run-to-run scatter of the upright reference
(0.01 N and 0.02 mm), and a diagnostic run with the reference's wall mass (below) shows that it comes from the smaller added mass of the
coarse elements, not from their size. Two graded meshes with fewer elements removed (19,864 and 24,128) gave only 1 to 4 %: the step
cost of this engine does not follow the element count but falls in one step between 18,304 and 17,368 elements. Subcycling: the measured
upper bound is 2 to 3 % of the step for the meshes kept (12.5 % for the 19,864 mesh), below the 15 % threshold, and a 2 x 2 mm element
is not stable at 2 dt with the project's safety factor anyway: not implemented.

### 1. Zone map (where the can yields or folds, by ring and angle)

From the `nonlinear_zone.py` outputs (2026-11-12 runs of upright, dent, side in `results/speed_2026-11-12/`; dent_poke newly run,
`results/mesh_grading_2026-11-21/nonlinear_zone_dent_poke.*`). Criteria per element as in 2026-11-12 (rigid motion removed); the maps
are in `zone_maps.json` (161 rings x 26 sectors of 8 elements, every 5th ring; per ring region: dome rings 0-15, foot 16-30, straight
wall 31-124, neck taper 125-143, neck 144, lid 145-160). "Elastic and linear" here: never plastic, normal rotation below 0.05 rad,
normal deflection below 1 mm.

| scenario | plastic | plastic or rotation > 0.1 rad | union of 2026-11-12 (also deflection > t) | elastic and linear | where it stays elastic and linear |
|---|---|---|---|---|---|
| upright | 0.6 % | 6.5 % | 19 % | **90 %** | every ring of dome, foot, wall and taper (144 of 161 rings, whole circumference); nonlinear: neck ring 144 (75 % plastic) and lid; the dome deflects by more than 0.103 mm (the wall t; the dome is 0.29 mm thick) but stays below 1 mm and 0.05 rad |
| dent | 54 % | 96 % | 100 % | **0 %** | nowhere; the straight wall is 85 % plastic (every wall column yields somewhere), the lid elastic but rotated (75 % above 0.1 rad) |
| side | 33 % | 95 % | 100 % | **0 %** | nowhere; 93 % of the wall columns yield, the elastic strips between the hinges rotate (flattening) |
| dent_poke | 16 % | 42 % | 97 % | 24 % | the far side: 45 % of the wall columns never yield or rotate by 0.1 rad, but they deflect by more than 1 mm (the clamped can bends) |

Decision: dent and side have no elastic, nearly linear region; a graded mesh would have to coarsen yielding or folding wall, which is the
uniform coarse mesh of 2026-11-02 (1.5 mm: dents 20 to 25 % smaller). dent_poke has an elastic sector (about 45 % of the wall columns) that
would need a sector patch with circumferential transitions; its measured step cost proxy (a mesh of the same element count, below) shows no
gain, so it was not built. Upright: the whole ring from the dome to the taper may be coarsened, so a band of full rings (axial grading plus a
full-ring 2:1 circumferential transition) suffices; no sector patch is needed.

### 2. The graded mesh (`can_model.py`, new functions; `build_can_mesh` unchanged)

* `build_graded_can_mesh(spec)`: bands `j0:j1:ax:cf` of node rows of the 1 x 1 mm reference lattice (axial step 1 or 2 rows,
  circumferential factor 1 or 2), presets in `GRADING_PRESETS`. Every node of a graded mesh is a node of the 1 x 1 mm mesh (every second
  row / column in the coarse band), so geometry, profile and the random imperfection (copied from the reference nodes, same seed:
  `crush_run.build_can_model(..., grading=spec)`) are those of the reference. Thickness of an element: the reference ring thicknesses
  interpolated at the element centroid (exact on the constant and linear pieces of the references.md profile; volume of metal equal to
  1e-4); material of the covered rings (a band may not cross the body / lid boundary). The self contact search skin is that of the
  reference (a search margin; the pair force uses only the thickness offset).
* Circumferential 2:1 transition: an all-quad conforming strip of 2 rings, 6 quads per 4 fine columns with 3 interior nodes (all on the
  reference lattice), no degenerate quads and no hanging nodes (checked: no free edges besides the two hole rings, no non-manifold edge).
  Quality (with the imperfection): fine 1 x 1 elements unchanged; coarse 2 x 2 elements edge ratio 1.0 to 1.17, angles 89 to 91 degrees;
  transition elements angles 44.9 to 135.1 degrees on the straight wall (39.8 to 139.4 in the taper), warp up to 1.2 degrees (2.6 in the
  taper; the imperfection alone gives up to 6.4 in the reference), size jump (ratio of sqrt(area) of neighbours) at most 1.66, largest edge 2.0 mm.
* Patch test of the BLT element through the transition (`tests/test_shell_graded_mesh.py`, numpy reference engine, planar patch of fine
  rows, the transition strip and coarse rows, tension along either direction): uniform stress within 3e-3.
* Mass: the same selective mass scaling rule (element step to 1.5e-7 s) adds mass to a 1 x 1 mm wall element (factor 1.29: its
  characteristic length 0.71 mm gives 1.32e-7 s) but none to a 2 x 2 mm (2.65e-7 s) or 1 x 2 mm (1.68e-7 s) element; the transition
  elements get 1.39 to 1.44. Total mass with scaling 19.81 g (reference), 18.38 g (`upright_2x2`), physical mass equal to 3e-5. The global
  step is unchanged (1.2e-7 s, set by the 1 mm elements).

| preset (bands) | elements | nodes | coarse band | mass with scaling |
|---|---|---|---|---|
| reference 1 x 1 mm | 33,488 | 33,696 | none | 19.81 g |
| `upright_1x2` (33:123:2:1) | 24,128 | 24,336 | z 12 to 101.8 mm, 1 x 2 mm | 18.26 g |
| `upright_2x2` (33:123:2:2) | 19,864 | 20,072 | z 12 to 101.8 mm, 2 x 2 mm | 18.38 g |
| `upright_2x2_taper` (33:139:2:2) | 17,368 | 17,576 | z 12 to 114.6 mm (lower neck taper; neck ring 144 yields) | 17.84 g |
| `upright_2x2_foot_taper` (25:139:2:2) | 16,120 | 16,328 | upper foot (r 31.3 mm, z 4.3 mm) to z 114.6 mm | 17.69 g |

Tried and not kept: a grading that also coarsens the dome around the hole (`0:15:1:2,...`, 18,408 elements): the transition on the
curved dome has angles 34 to 147 degrees and 5 degrees of warp; not run.

### 3. Accuracy against the 1 x 1 mm reference (upright, 3 runs each)

`mesh_grading.py run` (the unchanged scenario plus an energy hook outside the timed steps), `compare_upright.json`. Range over the runs;
the reference's own scatter is in the first row. Lid dish = dish of the lid under the fingertips; shortening = can height change.

| mesh | max force (N) | F at 1.0 / 1.5 / 2.0 / 2.5 / 2.8 mm of travel (N) | travel at max (mm) | lid dish loaded / after (mm) | shortening loaded / after (mm) | kinetic / internal max | energy balance error end | hourglass / internal |
|---|---|---|---|---|---|---|---|---|
| 1 x 1 reference | 167.22 (all 3) | 2.32 / 10.66 / 45.41 / 100.65 / 146.03 (identical to 0.01) | 2.876 | 1.895-1.896 / 0.350-0.369 | 0.1786-0.1788 / 0.0024-0.0027 | 0.0776 | -0.34 to -0.36 % | 0.014-0.015 |
| `upright_1x2` | 167.15-167.17 | 2.32 / 10.67 / 45.39 / 100.17 / 145.55 | 2.875 | 1.897-1.899 / 0.311-0.336 | 0.1787-0.1788 / 0.0027-0.0032 | 0.0782 | -0.42 to -0.47 % | 0.013-0.014 |
| `upright_2x2` | 166.77-166.81 | 2.32 / 10.63 / 45.44 / 100.25 / 145.51 | 2.873 | 1.896-1.898 / 0.331-0.338 | 0.1780-0.1781 / 0.0027-0.0030 | 0.0780 | -0.43 to -0.49 % | 0.014 |
| **`upright_2x2_taper`** | **166.50** | 2.32 / 10.56 / 45.38 / 99.80 / 145.38 | 2.875 | 1.908-1.910 / 0.313-0.323 | 0.1769-0.1771 / -0.0014-0.0002 | 0.0778 | -0.43 to -0.48 % | 0.014 |
| **`upright_2x2_foot_taper`** | **166.50-166.51** | 2.32 / 10.55 / 45.35 / 99.78 / 145.35 | 2.876 | 1.905-1.907 / 0.301-0.324 | 0.1773-0.1774 / -0.0024 to -0.0011 | 0.0778 | -0.56 to -0.57 % | 0.013-0.014 |
| diagnostic: `upright_2x2`, coarse band mass x 1.289 (2 runs) | 167.41-167.42 | 2.32 / 10.63 / 45.49 / 100.72 / 146.17 | 2.879 | 1.895 / 0.357-0.368 | 0.1788-0.1789 / 0.0023 | 0.0786 | -0.37 to -0.40 % | 0.014 |
| diagnostic: `upright_2x2_taper`, coarse band mass x 1.289 (1 run) | 167.33 | 2.32 / 10.64 / 45.41 / 100.59 / 146.26 | 2.881 | 1.898 / 0.355 | 0.1788 / 0.0030 | 0.0783 | -0.39 % | 0.015 |

Reading: against the reference, the kept meshes change the max force by -0.72 N (-0.43 %), the force at 2.5 and 2.8 mm by -0.8 % and
-0.4 %, the lid dish under load by +0.013 mm (+0.7 %) and after release by -0.03 to -0.05 mm, the shortening under load by -0.0015 mm
(-0.9 %); internal energy at the end -1.1 to -1.3 %. These differences are larger than the scatter of the upright reference (which has no fold path to
scatter: 0.01 N, 0.001 mm under load, 0.02 mm after release), of the order of the README dent scatter (0.1 to 0.3 N, 0.03 to 0.04 mm) and
far below the effect of the production load-rate scaling (0.5 against 0.02 m/s: -10 to +4 % in force, 2026-11-12). The diagnostic runs,
with the coarse band given the reference's mass per area (a diagnostic only: it changes the mass-scaling rule and is not a setting),
fall back to the reference within +0.1 to +0.2 N, 0.07 to 0.2 N along the curve and inside the after-release scatter: the difference
of the production graded meshes is the inertia of the lighter coarse wall (less artificial mass, i.e. closer to the physical mass), not
the element size. Outcome unchanged: held at the limit, not crushed. Energy balance error below 0.6 % in every run.

### 4. Timing (physics only, idle machine)

`mesh_grading.py time`: `can_crush.py --scenario upright [--mesh-grading X] --no-states` subprocesses, interleaved (reference and
graded meshes back to back, 3 rounds), each after the idle gate of `scripts/robot/time_coupling.py` (1 min load below 0.5, GPU 0 %, no GPU
compute process, no other process above 20 % CPU) with the machine lock `results/MACHINE_LOCK` held as `results/timing_1116r/time_1116r.py`
does; a sampler every 5 s. 2026-11-21 04:56 to 05:02 EST, RTX 5070 Ti (70 SMs), Warp float32. Load at the start 0.38 to 0.50 in every
run, at most 0.63 during (our own run); no other GPU process and no other busy process in any sample. `timing/progress.jsonl`,
`timing/timing_summary.json`.

| mesh | elements | steps | us per step (3 runs) | physics wall (s) | robot time / wall time | against the reference |
|---|---|---|---|---|---|---|
| 1 x 1 reference | 33,488 | 127,000-127,300 | 32.06-32.08 | 4.08 | 0.0934 | 1 |
| `upright_1x2` | 24,128 | 127,000-127,200 | 31.65-31.82 | 4.04 | 0.0943 | 1.01 |
| `upright_2x2` | 19,864 | 127,200 | 30.65-30.83 | 3.91 | 0.0973 | 1.04 |
| **`upright_2x2_taper`** | 17,368 | 127,100-127,400 | 23.87-23.93 | 3.04 | **0.1253** | **1.34** |
| **`upright_2x2_foot_taper`** | 16,120 | 127,100-127,700 | 22.89-22.92 | 2.92 | **0.1307** | **1.40** |

Step cost against the element count (`mesh_grading.py cost`, the can at rest with the table plane and 5 hand bodies, 5 x 20,000 steps,
same gate and lock; `step_cost.json`, `step_cost_sweep.json`): 33,488 elements 32.5 us; 31,928 (lid coarsened by 2 around, a dent
candidate) 32.4; 26,104 (a dent_poke sector patch proxy of the same count) 32.5; 24,128 31.8 to 32.1; 19,864 31.0; 18,616 30.0; 18,304 29.6;
**17,368 23.7**; 17,056 23.7; 16,120 23.1; 14,872 22.6; 12,064 22.3; 8,736 21.2 us. The cost is nearly flat in the element count, with
one step of 6 us between 18,304 and 17,368 elements. That the step is where the launches stop fitting in one wave on the 70 SMs (140
blocks of 128 threads = 17,920 elements; or 70 blocks of 256 node threads) is my inference, not profiled. *(Checked 2026-11-21,
section "step cost: occupancy and kernels": it is the element kernel, 223 registers per thread, 2 resident blocks of 128 threads per
SM; the step is between 17,920 and 18,048 elements, element kernel 11.1 to 15.8 us.)* So a graded mesh pays here only
when it brings the element count below about 17,900; that needs 48 % of the elements in the coarse band, possible only in the upright push.
The step and the gain are specific to this GPU and engine version (estimate: another SM count moves the step).

### 5. Subcycling (multi-time-step integration): bound measured, not implemented

Bound: the step cost with all elements against the cost of a step that updates only the fine and transition elements (the fine part of
the mesh as its own model, same contact and bodies); with the coarse band updated on every second step the saving is at most
(full - fine) / (2 full). Measured (same gate and lock): `upright_2x2_taper` 23.74 against 22.30 us: **3.0 %**; `upright_2x2_foot_taper`
23.08 against 22.21: 1.9 %; `upright_2x2` 30.95 against 23.21: 12.5 %; `upright_1x2` 32.11 against 21.90: 15.9 %; the lid and dent_poke
proxies 0.7 and 0.9 %. Below the 15 % threshold for every mesh kept; the one case above it, `upright_1x2`, cannot be subcycled: its 1 x 2 mm
elements have a stable step of 0.8 x 1.68e-7 = 1.34e-7 s, below 2 dt = 2.4e-7 s. Even the 2 x 2 mm elements (0.8 x 2.65e-7 = 2.12e-7 s)
are below 2 dt; by the grouping rule of LS-DYNA *CONTROL_SUBCYCLE (power-of-two multiples of the smallest element step) no element of
these meshes would leave the base group without extra mass. **Not implemented** (no engine change; `warp_engine.py` untouched).

### Files (backups `*.bak_2026-11-21mesh`)

* `can_model.py`: `GRADING_PRESETS`, `parse_grading`, `_transition`, `build_graded_can_mesh`, `mesh_quality` (new; `build_can_mesh` bitwise
  unchanged, checked for 1 x 1, 2 x 1, 1.5 x 1.5 and 4 mm).
* `crush_run.py`: `build_can_model(..., grading=None)` (default path unchanged; model arrays and step bitwise equal to the backup).
* `can_crush.py`: `DEFAULTS["mesh_grading"] = None`, `--mesh-grading`, `mesh_grading` in `summary.json`, the mesh text of the summary.
  The video pipeline was not tried with a graded mesh (the line thinning of the close-up assumes the structured mesh).
* New: `mesh_grading.py` (zone, mesh, run, compare, time, cost), `tests/test_shell_graded_mesh.py` (3 tests),
  `results/mesh_grading_2026-11-21/diag_mass_matched.py` (the diagnostic), results in `results/mesh_grading_2026-11-21/`
  (`zone_maps.json`, `meshes.json`, `runs/upright_*/` with summary, log and energy, `compare_upright.json`, `timing/`, `step_cost*.json`,
  logs and the two queue scripts).
* Tests: `tests/test_shell_*.py` 44 passed (after the timing). The first version of the new mesh test failed on its own angle bound
  (44 degrees; the taper transition has 39.8), bound set to 39 degrees.

### Failures and attempts, in order

1. `upright_2x2` and `upright_1x2` (19,864 and 24,128 elements, the straight wall only): accurate (above) but only 1.04 and 1.01 x faster:
   the step cost is not proportional to the element count. Kept as presets and in the record.
2. Step-cost sweep of band extents found the step at about 17,900 elements; `upright_2x2_taper` and `upright_2x2_foot_taper` extend the band
   into the elastic taper and upper foot to get below it: 1.34 and 1.40 x.
3. The dome grading was rejected on element quality before running (above).

### Regeneration

```
python examples/d_can_crush/nonlinear_zone.py --scenario dent_poke --out examples/d_can_crush/results/mesh_grading_2026-11-21
python examples/d_can_crush/mesh_grading.py zone
python examples/d_can_crush/mesh_grading.py mesh
python examples/d_can_crush/mesh_grading.py run --scenario upright [--grading upright_2x2_taper] --tag <tag>     # or the queue_upright*.sh scripts
python examples/d_can_crush/results/mesh_grading_2026-11-21/diag_mass_matched.py upright_2x2 g2x2_massmatched_1
python examples/d_can_crush/mesh_grading.py compare --scenario upright --tags ref_1,ref_2,ref_3,g2x2t_1,...
python examples/d_can_crush/mesh_grading.py cost --specs "upright_1x2,upright_2x2,145:161:1:2,33:83:2:2,15:123:2:2"
python examples/d_can_crush/mesh_grading.py cost --specs "upright_2x2,25:123:2:2,33:133:2:2,33:139:2:2,25:139:2:2,17:139:2:2" --name step_cost_sweep.json
python examples/d_can_crush/mesh_grading.py time --cases upright_ref,upright_2x2_taper,upright_2x2_foot_taper,upright_2x2,upright_1x2 --repeat 3
python examples/d_can_crush/can_crush.py --scenario upright --mesh-grading upright_2x2_taper --no-states --out <folder>   # a single run
```

## 2026-11-21, step cost: occupancy and kernels

Goal (user request): make one explicit step of the full shell model cheaper without a change of the physics (same element,
integration points, time step, mass scaling, contact, mesh, float32 state; results bitwise equal in the deterministic checks of
2026-11-15). Lead: the step cost of the graded-mesh stage (section above) drops by about 6 us between 18,304 and 17,368 elements.
**Result: the drop is the element kernel, which needed 1.87 waves on the 70 SMs (223 registers per thread allow only 2 resident
blocks of 128 threads per SM = 17,920 threads per wave); the 2026-11-15 statement "one wave" was wrong for the kept tiled kernel.
The element kernel now keeps its through-thickness loop rolled and is capped at 128 registers (no spill), 256 threads per block:
one wave (0.94) for the whole can. Shell states bitwise equal to the engine before this stage in all six deterministic checks.
Whole scenarios, physics only, idle machine, back to back: dent 32.9 to 29.8 us per step, robot time / wall time 0.0850 to
0.0939 (1.10 x); upright 32.0 to 28.1 us, 0.0935 to 0.1065 (1.14 x); with the graded upright meshes of the section above the gain of
this stage is small (they already fit in one wave: 23.7 to 23.4 and 22.9 to 22.8 us), combined against the old engine on the uniform
mesh 0.1280 (`upright_2x2_taper`, 1.37 x) and 0.1313 (`upright_2x2_foot_taper`, 1.40 x).** Every other exact route tried gave nothing measurable (list below). Results: `results/kernel_2026-11-21/`.

Machine: Ryzen 7 9700X, RTX 5070 Ti (70 SMs, sm_120, 64 K registers per SM in 4 partitions), driver 580.178, Warp 1.18.0. No
profiler is installed (no ncu, nsys, cuobjdump); occupancy is the CUDA driver's answer for the compiled functions, timings are CUDA
graph replay (the scenario runs graphs of 100 steps) and CUDA events around uncaptured launches (adds about 2 us per launch). Every
timing below holds the machine lock `results/MACHINE_LOCK` and passed the idle gate first (1 min load below 0.5, GPU 0 %, no other
GPU compute process, no other process above 20 % CPU; for the in-process benchmarks the benchmark's own CUDA context is excluded).

### 1. Occupancy of the kernels of a step (driver query, `kernel_occupancy.py`)

`cuFuncGetAttribute` and `cuOccupancyMaxActiveBlocksPerMultiprocessor` (ctypes on libcuda) on the CUfunction Warp loaded, with
the dynamic shared memory Warp configures; launch sizes of the 1 x 1 mm can (33,488 elements, 33,696 nodes, 65,536 pair-force
threads). `occupancy.json` (engine before this stage), `occupancy_final.json` (this engine), `occupancy_variants.json`,
`occupancy_caps.json`.

| kernel (per step unless noted) | block | registers | shared static / dynamic (B) | local (B per thread) | blocks per SM | blocks at 33,488 | waves |
|---|---|---|---|---|---|---|---|
| element, tiled, unrolled (2026-11-15, before) | 128 | **223** | 512 / 10,240 | 32 | **2** | 262 | **1.87** |
| element, rolled, capped at 128 (**now**) | 256 | 127 | 1,024 / 20,480 | 32 | 2 | 131 | **0.94** |
| node | 256 | 64 | 1,024 / 0 | 0 | 4 | 132 | 0.47 |
| node, float64 positions | 256 | 66 | 1,024 / 0 | 0 | 3 | 132 | 0.63 |
| self contact pair forces | 256 | 40 | 1,024 / 0 | 0 | 6 | 256 | 0.61 |
| pair search (every 10th step) | 256 | 60 | 1,024 / 0 | 0 | 4 | 2,093 | 7.5 |
| grid fill (every 10th step) | 256 | 40 | 1,024 / 0 | 0 | 6 | 132 | 0.31 |
| element kernel of the reduced engine (`element_kernel`, untiled) | 256 | 122 | 1,024 / 0 | 32 | 2 | 131 | 0.94 |

The limit of the tiled kernel was registers, not shared memory (10 KB per block would allow 9 blocks). On this GPU a warp's
registers come from one of the 4 partitions of 16 K registers: up to 128 registers 4 warps fit per partition (16 per SM), from 129
to 168 only 3 (12 warps, 384 threads per SM, 26,880 per wave: 1.25 waves for the can), above 168 only 2 (8 warps, 17,920 per wave).
One wave of the can needs at most 128 registers per thread.

### 2. What caused the step at about 17,900 elements (`kernel_bench.py sweep`)

The can at rest (table plane, 5 hand bodies away from the can; `mesh_grading.py cost`) cut to its first E elements of the 1 x 1 mm
mesh, graph replay of 10,000 steps (3 repeats, median) and CUDA-event time of each kernel; `sweep_E1.json`. Before = the engine of
2026-11-15, now = this engine.

| elements | 12,064 | 16,896 | 17,408 | 17,792 | **17,920** | **18,048** | 18,304 | 18,816 | 19,840 | 24,064 | 33,488 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| step, before (us) | 19.59 | 20.91 | 20.93 | 21.26 | 21.37 | **26.14** | 26.51 | 27.15 | 27.79 | 28.64 | 32.56 |
| element kernel, before (us) | 10.76 | 11.09 | 11.08 | 11.07 | 11.10 | **15.79** | 16.40 | 17.07 | 17.35 | 17.40 | 18.82 |
| step, now (us) | 19.40 | 20.82 | 20.54 | 20.82 | 21.01 | 21.86 | 23.05 | 23.24 | 23.49 | 24.02 | 28.53 |
| element kernel, now (us) | 10.64 | 11.03 | 10.99 | 11.01 | 10.99 | 11.93 | 13.11 | 13.15 | 13.18 | 13.19 | 14.90 |

The step of 4.8 us is exactly between 17,920 (140 blocks of 128 = 2 per SM) and 18,048 elements (141 blocks: a second wave), and
only in the element kernel (node, pair force and pair search kernels change by less than 0.5 us there). With the capped kernel the
jump is gone; what remains (11.0 to 13.2 us from 17,920 to 18,304 elements) is the second block of 256 threads that SMs get from
18,048 elements on: one block per SM runs at the latency of one thread, two blocks share the SM's issue and memory pipes.

### 3. Changes tried on the element kernel (dent state at 15 mm of finger travel, `kernel_bench.py profile`)

`engine_opt_bench.py state` (dent at 15 mm, 17,466 self contact pairs), graph replay of 20,000 steps, variants interleaved, 3
repeats (spread 0.03 us), then CUDA-event times. `profile_variants1.json`, `_2`, `_3`. Exact = shell state bitwise equal to the
engine before (checked with `kernel_check.py` for every variant marked yes).

| variant | registers | local (B) | blocks per SM, waves | graph us per step | element kernel (events, us) | exact | kept |
|---|---|---|---|---|---|---|---|
| before: unrolled, block 128 | 223 | 32 | 2 of 128, 1.87 | 32.04 to 32.06 | 17.88 | (reference) | |
| unrolled, cap 128 | 128 | 120 (spills) | 4 of 128, 0.94 | 34.49 | 21.00 | not checked | no (as in 2026-11-15) |
| rolled loop, block 128 | 151 | 32 | 3 of 128, 1.25 | 31.66 | 17.70 | yes | no |
| rolled, block 32 | 151 | 32 | 12 of 32, 1.25 | 31.21 | 17.48 | not checked | no |
| rolled, cap 128, block 64 | 128 | 40 (8 B spill) | 8 of 64, 0.94 | 31.02 | 17.23 | not checked | no |
| rolled, cap 128, block 128 | 127 | 32 | 4 of 128, 0.94 | 30.63 to 30.66 | 17.03 | yes | no |
| **rolled, cap 128, block 256** | **127** | **32** | **2 of 256, 0.94** | **30.24 to 30.27** | **16.52** | **yes** | **yes (default)** |
| rolled, cap 128, block 512 | 127 | 32 | 1 of 512, 0.94 | 30.34 | 16.98 | not checked | no |
| rolled, Gauss point state preloaded into the shared tiles (coalesced loads), cap 128, block 256 | 128 | 40 | 2 of 256, 0.94 | 30.53 | 16.84 | yes | no (code removed) |
| shear / hourglass update moved before the Gauss point loop (shorter live ranges) | 143 (rolled) | 32 | | not timed | | **no**: the bits change | no |

The last row is the one failure of the round: moving independent code changes the basic blocks the compiler sees and with them
which multiply-add pairs it fuses (FMA), so the shell state differs in the last bits from the first step on (12 state arrays: x, v, w, sig, ep,
qs, hgt, hgz, hgr, e1p, eel, nerg of `crush2`, `check_dev1.json`). Arithmetic in the same place but with the loop rolled and the register cap is bitwise equal. At the dent
state the one-wave kernel gains 1.8 us (6 %); at rest 4.0 us (12 %, sweep): with plasticity the rolled loop loses part of the
overlap of the five return maps that the unrolled code had, so the dent gains less.

### 4. The other routes of the 2026-11-15 list

* **Strided public-state stores (`x`, `v`, `w`, shear / hourglass, float64 energy slots).** Timing-only ablation first (engine copies
  `results/kernel_2026-11-21/abl_*.py`, timing only, not engines to use): the node kernel without its `x`, `v`, `w` stores (values kept live) 8.67 us against 8.66 us
  (`profile_abl_node_nostore.json`). The stores cost nothing measurable, so no layout was changed and no reader had to be adapted
  (readers checked: `can_dynamic.WarpSnapshot` copies the arrays by name, any layout; `rom_engine.RomEngine` has its own kernels on
  `x`, `v`, `w` as vec3 and the untiled `element_kernel`; `positions()` / `velocities()` for the scenario, renderer and tests). The
  shear and hourglass vec2 stores are single 8-byte stores (coalesced already); tiling the energy slots was +0.8 us in 2026-11-15.
* **Float64 atomics of the self contact energy (`pot`, `sfric`, one address for all pairs).** Ablation without them: graph 30.21
  against 30.24 us (`profile_abl_pair_nof64.json`): nothing to gain.
* **Node kernel with the plane and body loops unrolled at compile time (1 plane, 5 bodies).** 30.29 us against 30.24
  (`profile_abl_node_static.json`): no gain.
* **Fusing the element and node kernels, or several steps in one launch.** Both need a grid-wide barrier between the element and
  the node phase. Warp 1.18 offers no cooperative launch (`wp.launch` uses `cuLaunchKernel` / `cuLaunchKernelEx`; no Python API or
  kernel builtin for a grid sync; the string `cuLaunchCooperativeKernel` is only in the driver entry table of `warp.so`). A barrier
  of atomics in an ordinary launch relies on all blocks being resident at once, which CUDA does not guarantee (only a cooperative
  launch does), so it can deadlock: **not built**. Estimate of what it could give: the launch gaps inside the graph are small
  (graph replay 30.2 us against the event-timed kernel sum minus the event overhead, about 30 us), so at most about 1 to 2 us.

### 5. Verification (`kernel_check.py`, `check_old_new.json`)

Old = `src/shell/warp_engine.py.bak_2026-11-21kern` (the engine before this stage), new = this engine with its defaults. The
2026-11-15 cases rebuilt (its check script was a scratch file): no self contact, can crushed by the top platen at 3 m/s with two
boxes pushed into the wall at 1 m/s. All 17 state arrays (x, x64, v, w, sig, ep, qs, hgt, hgz, hgr, e1p, eel, nerg, fc, pp, bp, bpd)
**bitwise equal** in every case; the plane and body impulse sums and last forces (float atomics) differ by the same amount as two
runs of the old engine.

| case | elements | steps | state | impulse sums, old vs new (old vs old) |
|---|---|---|---|---|
| `crush2` 2 x 2 mm, platen and two boxes | 8,424 | 6,000 | bitwise equal | plane 3.2e-9 (1.7e-9), body 2.4e-10 (7.3e-10) |
| `x64` float64 positions | 8,424 | 3,000 | bitwise equal | plane 2.7e-8 (3.7e-8) |
| `damp` mass damping 1e3 1/s | 8,424 | 3,000 | bitwise equal | plane 3.9e-9 (2.2e-8) |
| `h1odd` 1 x 1 mm, 2557 steps (100-step, 10-step and eager paths) | 33,488 | 2,557 | bitwise equal | plane 2.6e-7 (6.5e-9; both of the order of the float32 force sum) |
| `nip3` 3 through-thickness points | 8,424 | 3,000 | bitwise equal | plane 4.7e-8 (2.2e-8) |
| `crush_sc` 1 x 1 mm crush with self contact, 3 m/s, 5 mm | 33,488 | 38,300 | bitwise equal | platen force 2.2e-4 N of 1982 N (old vs old 1.7e-4 N) |

The whole scenarios (self contact, atomic order differs from run to run) are in the timing runs below: 6 dent runs of each engine (two interleaved batches of 3, section 7) give max force 139.48-139.83 N (old) and
139.48-139.79 N (new), force at 5 to 30 mm of finger travel identical to 0.01 N, dents under load 32.579-32.604 / 28.081-28.126 mm
(old) and 32.576-32.588 / 28.077-28.119 mm (new), after release 32.470-32.523 / 28.428-28.475 and 32.465-32.537 / 28.423-28.479 mm,
shortening 10.23-10.25 mm both, 698,600-702,200 and 697,600-701,200 steps: **the new runs lie inside the scatter of the old**
(one after-release dent of a new run, 32.537 mm, is 0.014 mm above the old range, whose own spread is 0.053 mm)
(`compare_dent_timing_runs.json`, `compare_dent_timing_dent_extra.json`). Upright (3 + 3): force curve identical to 0.01 N, max force
167.22-167.23 against 167.20-167.21 N (the 3 energy-hook runs of the new engine in section 6: 167.21-167.23 N), lid dish under load 1.894-1.897 against 1.895-1.896 mm, after release 0.356-0.364 against
0.347-0.368 mm (`compare_upright_timing_runs.json`).

### 6. Option: 3 instead of 5 through-thickness points (study only, not adopted; default stays 5)

The engine takes any `nip` (Gauss-Legendre points, `gauss_points` of `src/shell/model.py`; the tiled kernel is compiled per `nip`); new option
`can_crush.py --nip 3` (default 5, recorded in `summary.json` when not 5). What the manuals say (read 2026-11-21 through WebFetch
summaries of the pages, quotes as returned, not the PDF manuals): Abaqus Analysis User's Guide 2016, section 29.6.5 "Using a shell
section integrated during the analysis" (https://ceae-server.colorado.edu/v2016/books/usb/pt06ch29s06alm19.html, university mirror):
with Simpson's rule "the default number of section points is five for a homogeneous section", with Gauss quadrature "three for a
homogeneous section"; "The default number of section points should be sufficient for routine thermal-stress calculations and
nonlinear applications"; "for more complex nonlinear calculations involving strain reversals, more section points may be
required"; "Gaussian integration normally requires no more than five section points". Ansys LS-DYNA (implicit) user's guide 2025 R2,
"Shell Elements" (https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/lsdyna_imp_an/lsdi_elem_shell.html): "For nonlinear
analyses with plasticity, you should use (at least) five through-thickness integration point layers" (default 2). Other LS-DYNA
guidance (LSTC crash modelling guidelines: at least 3 points for plastic parts; dynasupport: "four or five") was seen only in search
result snippets and is unverified. So 3 Gauss points is Abaqus's Gauss default, and below the 5 that the LS-DYNA guide asks for with
plasticity; the dent squeeze has reversed plastic bending (folds that load and unload).

Runs: `kernel_bench.py run` (the unchanged scenario with an energy hook outside the timed steps, as `mesh_grading.py run`), 3 runs
each with 5 and 3 points, this engine, dent and upright, `runs/<scenario>_nip<n>_<k>/`, `compare_dent_nip.json`,
`compare_upright_nip.json`; cost from the idle timing runs of section 7. Ranges over the 3 runs.

| dent (squeeze, 140 N) | 5 points | 3 points | 3 against 5 | scatter of 5 points |
|---|---|---|---|---|
| max force (N) | 139.69-139.93 | 139.52-139.66 | -0.2 N | 0.24 N |
| finger travel at max (mm) | 32.70-32.71 | 31.96-31.97 | -0.74 mm | 0.01 mm |
| force at 5 / 10 / 15 / 20 / 25 / 30 mm (N) | 13.51 / 36.30 / 49.56 / 86.58 / 117.65 / 124.77 | 13.73 / 36.25 / 49.89 / 86.67 / 113.08 / 116.26 | +1.6 / -0.1 / +0.7 / +0.1 / **-3.9 / -6.8 %** | below 0.01 N |
| dents under load, + / - finger (mm) | 32.58-32.59 / 28.12-28.13 | 32.43 / 31.32-31.37 | -0.16 / **+3.2 mm** | 0.01 mm |
| dents after release (mm) | 32.51-32.53 / 28.45-28.47 | 29.96-30.03 / 29.72-29.73 | **-2.5 / +1.3 mm** | 0.02 mm |
| shortening under load / after (mm) | 12.53 / 10.25-10.26 | 12.04 / 9.80-9.81 | -0.49 / -0.45 mm | 0.005 / 0.012 mm |
| internal energy at the end (J), plastic part | 3.423-3.424, 3.102-3.103 | 3.136-3.137, 2.858 | -8.4 %, -7.9 % | 0.03 % |
| kinetic / internal max, hourglass / internal end, balance error end | 0.0128, 0.138, -0.85 % | 0.0133, 0.143, -0.68 % | | |
| steps; us per step, robot time / wall time (idle timing) | 701,700-702,500; 29.80, 0.0939 | 667,500-670,400; 25.80, 0.1103 | **-13.4 % per step, 1.17 x** | |

| upright (push on the lid, 162.4 N limit) | 5 points | 3 points | 3 against 5 | scatter of 5 points |
|---|---|---|---|---|
| max force (N), travel at max (mm) | 167.21-167.23, 2.876 | 167.04-167.05, 2.890 | -0.1 %, +0.014 mm | 0.02 N |
| force at 1.0 / 1.5 / 2.0 / 2.5 / 2.8 mm (N) | 2.32 / 10.66 / 45.41 / 100.65 / 146.03 | 2.32 / 10.66 / 45.40 / 100.98 / 145.24 | 0 / 0 / 0 / +0.3 / -0.5 % | below 0.01 N |
| lid dish under load / after release (mm) | 1.896-1.898 / 0.348-0.364 | 1.907-1.909 / 0.353-0.359 | **+0.011 mm** / inside the scatter | 0.001 / 0.016 mm |
| shortening under load / after (mm) | 0.1786-0.1787 / 0.0024-0.0028 | 0.1789-0.1790 / 0.0015-0.0021 | +0.0003 / -0.0007 mm | |
| internal energy at the end (mJ), plastic part | 8.85, 7.55 | 11.0, 9.69 | **+24 %, +28 %** | 0.1 % |
| kinetic / internal max, hourglass / internal end, balance error end | 0.0776, 0.0146, -0.34 % | 0.0775, 0.0113, -0.29 % | | |
| us per step, robot time / wall time (idle timing) | 28.10, 0.1065 | 25.01, 0.1197 | **-11 % per step, 1.12 x** | |

Reading: 3 points save 11 to 13 % of the step (the element kernel does 3 return maps instead of 5). In the dent the fold path
changes: the second finger's dent under load is 3.2 mm deeper, the dents after release differ by 1.3 and 2.5 mm, the force in the
second half of the squeeze is 4 to 7 % lower and the plastic work 8 % lower; all of this is more than 100 times the run-to-run scatter. In the
upright push the force curve stays within 0.5 %, but the plastic work is 28 % higher and the loaded lid dish 0.011 mm deeper (5 times
the scatter). With the LS-DYNA guide's "at least five" for plasticity and the dent result, **3 points are not adopted**; the option
stays for studies (`--nip 3`).

### 7. Final timing (whole scenarios, physics only, idle machine)

`kernel_bench.py time`: `can_crush.py ... --no-states` as subprocesses through `kernel_bench.py scenario --engine old|new` (old =
the backup before this stage, installed in place of `WarpEngine` as `engine_opt_bench.py` does), all cases interleaved, 3 rounds,
the lock and the idle gate before every run and a sampler every 5 s; `timing/progress.jsonl`, `timing/<case>_<k>/`. 2026-11-21 05:30 to 05:54 EST (all ten cases, 3 rounds) and 06:00 to 06:09 EST (3 more rounds of dent old / new),
RTX 5070 Ti, Warp float32. 1 min load before every run 0.36 to 0.50, at most 1.81 during a run (the run itself starting up: no other
process above 20 % CPU in any sample of the 5 s sampler, no other GPU compute process in any sample). The 2026-11-21 graded-mesh
timing above was taken the same morning (04:56 to 05:02) with the old engine and gave the same old-engine numbers (32.06-32.08,
23.87-23.93, 22.89-22.92 us).

| case | engine | mesh | elements | us per step (3 runs) | robot time / wall time | against the old engine, same mesh | against the old engine, uniform mesh |
|---|---|---|---|---|---|---|---|
| dent | old (2026-11-15) | 1 x 1 mm | 33,488 | 32.94, 32.95, 32.95 (extra batch 32.90, 32.91, 32.92) | 0.0850 (0.0850) | 1 | 1 |
| dent | **new** | 1 x 1 mm | 33,488 | **29.80, 29.80, 29.81** (extra batch 29.77, 29.77, 29.77) | **0.0939** (0.0940) | **1.105** | 1.105 |
| upright | old | 1 x 1 mm | 33,488 | 32.01, 32.02, 32.02 | 0.0935 | 1 | 1 |
| upright | **new** | 1 x 1 mm | 33,488 | **28.10, 28.11, 28.10** | **0.1065** | **1.139** | 1.139 |
| upright | old | `upright_2x2_taper` | 17,368 | 23.69, 23.70, 23.69 | 0.1264 | 1 | 1.352 |
| upright | **new** | `upright_2x2_taper` | 17,368 | **23.41, 23.41, 23.40** | **0.1280** | 1.012 | **1.369** |
| upright | old | `upright_2x2_foot_taper` | 16,120 | 22.89, 22.89, 22.89 | 0.1309 | 1 | 1.400 |
| upright | **new** | `upright_2x2_foot_taper` | 16,120 | **22.80, 22.81, 22.80** | **0.1313** | 1.003 | **1.404** |
| dent, 3 points (study, not default) | new | 1 x 1 mm | 33,488 | 25.80, 25.80, 25.79 | 0.1103 | | 1.30 |
| upright, 3 points (study, not default) | new | 1 x 1 mm | 33,488 | 25.01, 25.01, 25.01 | 0.1197 | | 1.28 |

Steps per run: dent 697,600 to 702,200, upright 126,800 to 127,600 (the controller decides when a phase ends; self contact makes the
count scatter). Real time of the dent at this load-rate scaling still needs 2.85 us per step (2026-11-12); the full model stays
about 10 times above it.

### Files (backups `*.bak_2026-11-21kern`)

* `src/shell/warp_engine.py`: `element_tiled_kernel(nip, block, rolled=0, maxreg=0)` (the rolled loop writing the Gauss point state
  into shared tiles, `cuda_max_registers`); engine defaults `elem_rolled = 1`, `elem_maxreg = 128`, `elem_block = 256`; the (E, nip)
  vec3 view `_sig3` of `sig`. The unrolled kernel of 2026-11-15 stays selectable (`elem_rolled = 0, elem_maxreg = 0, elem_block = 128`).
  Node, pair and search kernels, public arrays and `element_kernel` (reduced engine) unchanged.
* `examples/d_can_crush/can_crush.py`: `DEFAULTS["nip"] = 5`, `--nip` (study option), `nip` in `summary.json` when not 5.
* New: `kernel_occupancy.py` (driver occupancy query), `kernel_bench.py` (profile, sweep, scenario, time, run, compare; lock and
  idle gate), `kernel_check.py` (bitwise checks); results, logs and the NIP queue script in `results/kernel_2026-11-21/`.
* Corrections added (old text kept) in the 2026-11-15 section (two places), the 2026-11-21 graded-mesh section (the inference of
  the 18k step) and `docs/DETAILS.md` (round opt).
* Tests: `tests/test_shell_*.py` and `tests/test_beer_pong_shell.py`: 59 passed (run after all timings, `log_tests.txt`; the Warp
against C++ tests with their unchanged tolerances).

### Failures and attempts, in order

1. The driver query showed 223 registers and 2 blocks of 128 per SM for the kept element kernel (1.87 waves), not one wave.
2. Rolled loop with the shear / hourglass update moved before the Gauss point loop: 143 registers, but not bitwise equal (FMA
   fusion changes with the code order); reverted to the original order.
3. Rolled loop, original order: 151 registers (1.25 waves), 31.66 us. With the register cap 128: 127 registers and no spill (the
   unrolled kernel spills 88 bytes at the same cap), one wave, bitwise equal; block 256 best of 64 to 512.
4. Preloading the Gauss point state into the shared tiles: 0.3 us slower. Node store ablation, contact f64 atomics ablation,
   compile-time body loops: no gain (section 4). Grid-wide fusion: not built (no cooperative launch in Warp).
5. First timing attempt of `kernel_bench.py profile` waited forever at the idle gate: `time_coupling.wait_idle` counts the
   benchmark's own CUDA context as a GPU compute process; the bench now excludes its own pid (killed and restarted by me, nothing
   was measured in that attempt).

### Regeneration

```
python examples/d_can_crush/kernel_occupancy.py --engine src/shell/warp_engine.py.bak_2026-11-21kern --out occupancy.json
python examples/d_can_crush/kernel_occupancy.py --elem 256rm128 --out occupancy_final.json
python examples/d_can_crush/kernel_occupancy.py --elem 128,128r,96r,64r,32r,64rm128,128rm128,256rm128,512rm128 --out occupancy_variants.json
python examples/d_can_crush/kernel_occupancy.py --elem 128m128,128m168 --out occupancy_caps.json
python examples/d_can_crush/kernel_bench.py sweep --kernels --reps 3 --steps 10000 --elements 12064,16896,17408,17792,17920,18048,18304,18816,19840,24064,33488 \
    --variants "base:elem_rolled=0,elem_maxreg=0,elem_block=128 now:" --name sweep_E1.json
python examples/d_can_crush/kernel_bench.py profile --kernels --variants "base:elem_rolled=0,elem_maxreg=0,elem_block=128 \
    rolled151:elem_maxreg=0,elem_block=128 rolled_cap128:elem_block=128 unrolled_cap128:elem_rolled=0,elem_block=128 \
    rolled_cap128_b64:elem_block=64 rolled_cap128_b256: rolled_b32:elem_maxreg=0,elem_block=32" --name profile_variants1.json
python examples/d_can_crush/kernel_bench.py profile --kernels --variants "cand: cand_b512:elem_block=512 cand_b128:elem_block=128" --name profile_variants2.json
python examples/d_can_crush/kernel_bench.py profile --engine examples/d_can_crush/results/kernel_2026-11-21/abl_<name>.py --kernels --variants "cand:elem_rolled=1,elem_maxreg=128,elem_block=256" --name profile_abl_<name>.json
python examples/d_can_crush/kernel_bench.py table [--out timing_dent_extra]          # timing tables (timing_summary.json)
python examples/d_can_crush/kernel_check.py --cases crush2,x64,damp,h1odd,nip3,crush_sc --name check_old_new.json
python examples/d_can_crush/kernel_bench.py time --repeat 3 --cases dent_old,dent_new --out timing_dent_extra
python examples/d_can_crush/kernel_bench.py time --repeat 3 --cases dent_old,dent_new,upright_old,upright_new,upright_taper_old,upright_taper_new,\
upright_foot_taper_old,upright_foot_taper_new,dent_new_nip3,upright_new_nip3
bash examples/d_can_crush/results/kernel_2026-11-21/queue_nip.sh        # NIP 3 / 5 validation runs with energies (runs/)
python examples/d_can_crush/kernel_bench.py compare --scenario dent --tags nip5_1,nip5_2,nip5_3,nip3_1,nip3_2,nip3_3
python examples/d_can_crush/kernel_bench.py compare --scenario upright --tags nip5_1,nip5_2,nip5_3,nip3_1,nip3_2,nip3_3
```
(The variants of `profile_variants1.json` were run while the engine default was still the 2026-11-15 kernel, named `base:` there;
with the present defaults the 2026-11-15 kernel is `elem_rolled=0,elem_maxreg=0,elem_block=128`.)
