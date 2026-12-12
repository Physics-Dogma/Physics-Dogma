# tennis_ball: a pressurised tennis ball dropped from 1.80 m

The default floor contact uses the FEM separation velocity. One stiffness-proportional damping time (β = 270 µs) balances the absolute height errors of the first two rebounds in Figure 4a. Both peaks are calibration observations. The archived November 16 run used β = 50 µs and capped the outgoing speed ratio at 0.70. The historical comparison below and the archived calibration JSON document that earlier setup.

A tennis ball (hollow rubber shell with felt, gas at 12 psi) falls 1.80 m onto a rigid floor and bounces four times. The rigid Franka
Panda holds it on a 1.40 m stand and opens its fingers. The default model is a reduced order model (ROM, 46 DOF) of a linear FEM of
the ball (27 783 DOF), both on the package's floating-frame dynamic FEM (`src/grasp/fem_dynamic.py`).

```bash
python examples/a_tennis_ball/tennis_ball.py                 # headless, self-verifying ROM -> results/tennis_ball_rom/
python examples/a_tennis_ball/tennis_ball.py --no-adaptive   # pure ROM, no check against the full model (section at the end)
python examples/a_tennis_ball/tennis_ball.py --full          # full linear FEM (reference): outputs in a temporary folder or --out,
                                                           # numbers -> results/tennis_ball_rom/reference_full.json
python examples/a_tennis_ball/tennis_ball.py --interactive   # live window (T: real time / fast, Space: pause, Esc: close)
python examples/a_tennis_ball/tennis_ball.py --video         # + video.mp4 (story) and video_titled.mp4
python examples/a_tennis_ball/rom_study.py                   # ROM against the full model, number of modes and time step
python examples/a_tennis_ball/calibrate_linear.py E 6.2      # E from the ITF compression (also 4.95, 7.4); then: beta, dt
```

Results (`results/<case>/`): `summary.json` (every parameter with its source, all numbers below), `summary.md`, `validation.png`
(force, height, velocity, flight times, bounce heights and restitution against the measurement), `series.npz`, and with `--video`
`video.mp4` and `video_titled.mp4`.

## Data

Measured by the user from 30 fps video (time of flight between successive impacts, s; +-1/30 s per frame):

| ball | T1 | T2 | T3 | T4 | bounce heights g T^2/8 (cm) | e_1 | e_2 |
|---|---|---|---|---|---|---|---|
| 1 | 0.87 | 0.60 | 0.42 | 0.23 | 93, 44, 22, 6 | 0.72 | 0.69 |
| 2 | 0.83 | 0.57 | 0.33 | 0.27 | 84, 40, 13, 9 | 0.69 | 0.69 |
| 3 | 0.84 | 0.60 | 0.36 | 0.27 | 87, 44, 16, 9 | 0.69 | 0.71 |

Impact speed from 1.80 m: 5.94 m/s. e_3 and e_4 from the video are unreliable. Target: e about 0.70 from the first two bounces.

Ball data found online (not measured here):

* ITF: outer diameter 6.54 to 6.86 cm, mass 56.0 to 59.4 g; forward deformation 0.495 to 0.74 cm when compressed slowly to 18 lbf
  (80.1 N); rebound from 254 cm of 135 to 147 cm (e 0.73 to 0.76).
* Rubber core wall about 3.25 to 3.61 mm for pressurised balls: US patent 5593157.
* Internal gauge pressure about 10 to 15 psi (69 to 103 kPa).
* Contact time of a tennis ball on a rigid surface, mean 4.5 ms, e 0.70, speed-independent at small indentation: L. Tadrist and
  B. Darbois Texier, "Open questions on the impact of an inflated ball", arXiv:1708.01282 (2017), Table 2.
* A single value of the rubber Young's modulus was not found (studies use viscoelastic models), so E is calibrated.

## Model (every choice and its source; the same list is in `summary.json`)

* **Geometry**: hollow sphere, outer diameter 6.7 cm, wall 3.3 mm, total mass 57.7 g (ITF ranges, patent wall). Full ball T10 mesh
  (`ball_linear.ball_mesh`): the structured cube-grid sphere of `src/nonlinear/mesher.py` (10 cells across the diameter), the outer 2
  cell layers are the rubber shell (two layers of T10 through the 3.3 mm wall), the inside is the gas core. 9261 nodes, 6000 T10
  elements, **27 783 DOF** (full), outer faces on the exact sphere, curved T10 volumes (shell volume 3.5 percent above the exact one at
  n = 6, the mass is normalised to 57.7 g anyway).
* **Felt**: folded into the density of the shell (uniform rho = (57.7 g - gas mass) / shell volume = 1364 kg/m3), not a separate layer.
* **Rubber**: linear small-strain elasticity, nu 0.49, E calibrated (below).
* **Gas**: linearised ideal gas. The core is a fictitious soft solid with bulk modulus kappa = gamma p_abs0 (gamma 1.4 in the impact,
  p_abs0 = 101 325 + 82 737 Pa for 12 psi gauge: 258 kPa) and a shear modulus of 0.2 percent of it, density 2.2 kg/m3. For a uniform
  volume change it gives dp = -kappa dV / V0, the pressure change of an ideal gas, and it needs no change of the package (a rank-one
  volume stiffness would be a dense matrix). The slow plate test uses gamma 1 (isothermal, 184 kPa). Not included: the
  constant pressure load and the prestress of the inflated shell with their geometric stiffness (linear model).
* **Dynamics**: the package's `DynamicFEMObject` (full, or `rom=r` with a POD basis): state in body coordinates, `x = p + Q (y - X_c)`,
  rigid motion exact, backward Euler between impacts, generalized-alpha (rho_inf 1, no numerical damping) with automatic impact
  substeps (`T_c / 8`, `T_c` from the penalty stiffness), the native C++ step (`src/native_fem`) in both cases.
* **Floor**: rigid plane, the package's Gauss-point penalty contact with Coulomb friction mu 0.5, penalty alpha 20 (softer than the
  package default of 200, which made the impact substeps microseconds long), no restitution term (`RigidFace.restitution = 1`).
* **Damping**: Rayleigh stiffness-proportional, `C = beta K` (beta fixed, no mass term, so a free ball is not braked). One fitted parameter.
* **Air**: no drag, no spin; free fall from the lowest point at 1.80 m gives 5.94 m/s.

## Calibration (static solves for E, one damping parameter, nothing else fitted)

* **E from the ITF slow compression**: the ball between two rigid flat plates (frictional, isothermal gas), quasi-static solves of the
  package's `FEMObject`, closure at 80.1 N must be 0.62 cm (midpoint). Secant on ln E (`plate_test.py`, `calibrate_linear.py E`):

  | ITF forward deformation | 0.495 cm | **0.62 cm** | 0.74 cm |
  |---|---|---|---|
  | E (linear model) | 26.8 MPa | **19.84 MPa** | 15.2 MPa |
  | E (paused nonlinear model, below) | 35.4 MPa | 25.9 MPa | 19.5 MPa |

  Mesh sensitivity of the closure at 80.1 N (E = 19.84 MPa): 5.645 mm (8 cells across), **6.200 mm (10, used)**, 6.343 mm (14),
  5.572 mm (10 cells, 3 wall layers). So E carries a mesh uncertainty of order 5 percent for the in-plane mesh and about 13 percent
  for the number of wall layers (3 layers: E about 17 MPa). The band 0.495 to 0.74 cm is a factor 1.8 in E.
* **beta from e_1 = 0.70** at 5.94 m/s (full model, ball started 1 mm above the floor, one impact, `calibrate_linear.py beta`):
  beta = **2.211e-4 s** (e_1 0.822, 0.757, 0.708, 0.7005, 0.7000 for beta 1.0, 1.6, 2.12, 2.21, 2.21e-4).
* **Time step** (full model, same E and beta, `calibrate_linear.py dt`):

  | control step dt | 2 ms | 1 ms | 0.5 ms | 0.25 ms | 0.1 ms |
  |---|---|---|---|---|---|
  | e_1, fitted beta | 0.6999 | 0.6999 | 0.6999 | 0.6987 | 0.7000 |
  | e_1, beta = 0 (numerical loss only) | 0.9615 | 0.9615 | 0.9615 | 0.9578 | 0.9609 |

  e_1 is converged in dt (the impact substeps, not dt, resolve the contact), and the numerical loss is 4 percent of the speed, so beta
  is not compensating time-step damping. The contact time read from control steps is quantised by dt (3.5 ms at 0.5 ms, 3.7 ms at 0.1 ms).

## Validation (not fitted): full model, reference

| | model | measured |
|---|---|---|
| e_2 (4.15 m/s) | 0.730 | 0.69, 0.69, 0.71 |
| e_3, e_4, e_5 | 0.756, 0.772, 0.783 | unreliable (T3/T2 gives 0.58 to 0.70) |
| contact time, impacts 1 to 5 (dt 0.1 ms run) | 3.7, 4.0, 4.3, 4.4, 4.6 ms | published 4.5 ms (Tadrist 2017) |
| peak floor force, impacts 1 to 5 | 280, 182, 125, 88, 63 N | |
| T1, T2, T3, T4 (impact to impact) | 0.851, 0.622, 0.471, 0.364 s | ball1 0.87, 0.60, 0.42, 0.23; ball2 0.83, 0.57, 0.33, 0.27; ball3 0.84, 0.60, 0.36, 0.27 |
| bounce heights g T^2/8 | 88.9, 47.5, 27.1, 16.2 cm | ball1 93, 44, 22, 6; ball2 84, 40, 13, 9; ball3 87, 44, 16, 9 |

Honest reading: T1 and T2 (and e_2, 0.02 to 0.04 above the three balls, inside their +-0.05) agree within the measurement
(+-0.033 s). T3 and T4 do not: the model keeps e rising from 0.70 to 0.78 as the impact slows (a model feature, cause not
investigated; the measured balls lose more at low speed, with spin, rolling and 30 fps resolution as likely contributors),
so it over-predicts T3 by 0.05 to 0.14 s and T4 by 0.09 to 0.13 s. The contact time at 5.94 m/s is 3.7 ms against the published 4.5 ms (18 percent short, the
published value is the small-indentation limit and the model reaches 4.4 to 4.6 ms at 2 m/s). The ball does not rotate (max rigid
rotation 0.0 degrees). Figure: `results/tennis_ball_rom/validation.png` (the full-model numbers are in `results/tennis_ball_rom/reference_full.json` and `reference_full_series.npz`).

## Reduced order model

* **Basis**: `B = [R6, Phi]` of the package's reduced dynamic model; `Phi` = mass-weighted POD of full-model impact runs
  (`ball_rom.py`, 1472 snapshots, every control step of 23 runs of 16 ms with dt 0.25 ms, snapshots divided by the impact speed): 7 upright drops at 1.0,
  1.4, 2.0, 2.7, 3.6, 4.8, 7.0 m/s and 16 tilted ones (+-5, 12, 22 degrees about x and y at 4 m/s, +-10 degrees at 2 m/s). The test
  drop (5.94, 4.15, 3.03, 2.28, 1.75 m/s) is never a training case. Training takes about 5 minutes (3 processes, loaded machine), the
  basis is cached in `results/rom/`.
* **Contact** in the reduced model is the package's, evaluated on `Bc Phi q` (all outer faces near the floor).

**ROM against the full model** on the 1.80 m drop (full model: dt 0.5 ms; `rom_study.py`, `results/tennis_ball_rom/rom_study.json`; errors are ROM minus full, largest over the impacts / flights; the COM height error at dt above 0.5 ms includes the first-order free-fall error of backward Euler, g dt t / 2, 14 mm at 1 ms):

| modes r | DOF | dt (ms) | max abs e error | max T error (ms) | max bounce height error (cm) | max peak force error | COM height error (mm) | real-time factor (load) |
|---|---|---|---|---|---|---|---|---|
| 10 | 16 | 0.5 | 0.0029 | 3.5 | 0.73 | 5 % | 18.4 | 1.64 (19) |
| 20 | 26 | 0.5 | 0.0038 | 1.5 | 0.21 | 2 % | 6.0 | 1.28 (19) |
| 40 | 46 | 0.5 | 0.0034 | 1.0 | 0.09 | 2 % | 2.3 | 0.89 (18) |
| 80 | 86 | 0.5 | 0.0015 | 0.5 | 0.06 | 2 % | 1.1 | 0.58 (17) |
| 10 | 16 | 1 | 0.0042 | 5.5 | 0.94 | 5 % | 31.2 | 3.10 (16) |
| 20 | 26 | 1 | 0.0028 | 3.5 | 0.52 | 7 % | 18.8 | 2.50 (15) |
| 40 | 46 | 1 | 0.0018 | 2.5 | 0.31 | 9 % | 14.8 | 1.58 (15) |
| 80 | 86 | 1 | 0.0016 | 2.5 | 0.31 | 6 % | 14.0 | 1.05 (13) |
| 40 | 46 | 2 | 0.0041 | 7.5 | 0.73 | 15 % | 34.7 | 2.81 (13) |

Full model: 0.017 x real time. The default is r = 40, dt 1 ms; r = 20 is already close in e. The largest force errors are single-impact peaks read from control steps of 0.5 to 2 ms.

Failure that shaped the basis: with upright training drops only, the first three impacts matched the full model to 0.002 in e, then
a rigid tilt grew by two orders of magnitude per impact (0.0002, 0.085, 21 degrees) and the fourth impact came out with e 0.64 (full 0.772) and 33 percent too much force; a
fresh 2.3 m/s drop was exact, so it was the tilt, not the speed. The tilted training cases fixed it (full model rotation stays 0).
The package's `_finish_step` forms the deformation of every node (a product with the whole basis) at every control step, more than the
reduced step itself; `BallDynamic._finish_step` keeps only the floor force.

## Real time

Physics alone (`obj.step`, no rendering), one CPU thread, native C++ step (`src/native_fem`), machine loaded by other users' jobs
(load average 11 to 27 on 16 logical CPUs while these numbers were taken; numbers move by a factor of 2 with the load):

* full linear model (27 783 DOF, dt 0.5 ms): 0.017 x real time (2.92 s simulated in 169 s).
* ROM (46 DOF, dt 1 ms, the default): **1.65 x real time** (2.91 s simulated in 1.76 s), 96 x faster than the full model; dt 0.5 ms:
  0.9 x, dt 2 ms: 2.8 x with e and T within the table above. The ROM meets the real-time principle on this machine, but not
  by much with the machine loaded; the cost per step is mostly Python and native-call overhead of the package.
* Rendering: the offscreen renderer draws a 960 x 720 frame in about 24 ms (142 frames in 3.4 s). The live window (`--interactive`)
  drew only about 1 frame per second here (window copied through the host on this hybrid-graphics machine, loaded); the physics ran
  at 1.3 x real time on its worker thread. Real time with rendering was therefore not reached in the window; not investigated.

## Scene and videos

The rigid Panda (kinematic, joint values by inverse kinematics, error 0.3 mm) points its hand down on a 1.40 m stand, holds the ball at
its equator between the pads (pad gap = ball diameter), opens the fingers between 0.20 and 0.35 s (pad gap 80 mm, 6.5 mm clearance per
side) and does not touch the ball again. The simulation of the ball starts at the release (the closed-hand phase is not simulated,
the ball rests at its undeformed shape in the hand). The ball is drawn in tennis-ball yellow-green from the deformed FEM surface with
the simulator's own renderer (`src/rendering`), side view, floor visible.

* `video.mp4`: overview at normal speed (30 fps), then slow-motion (x333, 0.1 ms per frame) close-up of the first impact, cut at the
  symmetry plane y = 0 so that the wall and the cavity are visible.
* `video_titled.mp4`: the same frames with the benchmark header (title "This work (Robotics_simulator): tennis ball", subtitle with the
  DOF and the real-time factor) and footer (case, time counter, DejaVu Sans). The video comes from a second ROM run with a 0.1 ms control step (its e
  and contact times are in `summary.json`, `video_run`); the numbers in the subtitle are from the production run.

## Deformation close-up and video pipeline (2026-11-01)

**Order of the video (correction of the same day: the close-up plays at the first impact, not at the end).** `video.mp4` and
`video_titled.mp4` of the default linear ROM run: the drop in the normal overview up to 0.967 s (the last frame before the first
contact, the ball touches the floor at simulation time 0.606 s = video time 0.956 s), then the slow-motion close-up of the first impact
0.967 to 2.267 s (39 frames, x333, zoom x26), then the normal overview again from 2.267 s (first frame after the ball left the floor)
for the following bounces to the end. Nothing of the close-up after the end; no inset, no plot overlay.

**Close-up drawing.** Section y = 0: the faces of the half ball (outer wall, inner wall, cut plane) coloured by face strain (mean
edge strain |l / l0 - 1| of the face against the ball shape before the impact; white 0, #FF0000 at the 99th percentile of all faces
and frames of the close-up, bar end ">= 0.046"), the element edges on top in one dark grey, camera 0.20 m from the ball, true scale.

**Pipeline** (`linear_scene.py`): (1) `results/tennis_ball_rom/states/` (`states.npz`: time, node positions float32, phase; `meta.json`),
(2) `clips/main.mp4` (overview, whole story, normal speed) and `clips/closeup_impact1.mp4`, each also `_titled`, rendered from the saved
states only, (3) `video.mp4` assembled with ffmpeg by cutting main / close-up / main. `python examples/a_tennis_ball/tennis_ball.py
--render-only` redoes steps 2 and 3 from the states (object setup 6 s, no physics). The clips are kept. Checked by extracting frames
of the assembled `video.mp4`: frame 28 (0.93 s) fall in the overview, frames 29 to 67 the close-up (frame 48 at maximum
compression), frame 68 (2.27 s) the overview in flight 1, and the last frame the overview. Still of the largest strain:
`results/tennis_ball_rom/still_closeup.png`. Test: `tests/test_tennis_ball_video.py` (states round trip; the cut frames and times
of `assemble` on synthetic clips). Real-time factor of the linear ROM run: 1.4 to 1.8x (loaded machine).

**Nonlinear (paused) version, `ball_video.py`.** Same order and pipeline (states, `clips/`, cut), for the first impact only (the slow
sections of the later impacts at the end of the video were removed): `tennis_ball_nonlinear.py --video --impacts 1 --beta 7.3e-6`
(the calibration file has no beta because the damping fit never finished; 7.3e-6 s is the estimate above), cuts at 0.967 s and 2.433 s
(44 frames, x167, zoom x26, red end 0.0549, real-time factor 0.003 on the loaded machine, about 10 min for the impact). Its clips
are rendered inside the run (the states are saved, a render-only path from them is not built for this version: it needs the
inflated ball first). Its outputs go to a temporary folder or `--out` (no results folder of its own; the one results folder is `results/tennis_ball_rom/`).
Earlier versions of this section the same day coloured the lines by strain (red at the maximum) and put the close-up after the story;
both were replaced.

## Notes: attempts, failures, paused nonlinear path

* **Paused nonlinear (neo-Hookean T10) version**, kept as it was (`ball_model.py`, `calibrate.py`, `calibration.json`,
  `ball_drop.py`, `ball_video.py`, `ball_scene.py`, `tennis_ball_nonlinear.py`, `tests/test_tennis_ball_nonlinear.py`): quarter model
  (symmetry planes, 18.7k DOF at n = 16, 2 layers), Total Lagrangian T10 with mean dilatation, nu 0.49, exact follower gas pressure
  (volume integral on the inner surface, rank-one plus geometric tangent, checked against finite differences), inflation to the 6.7 cm / 3.3 mm
  shape, Newmark gamma 0.6 with chord Newton, frictional penalty floor. Static E from the same plate test (about 2 min per compression run):
  4.95 mm -> 35.4 MPa, 6.2 mm -> 25.9 MPa, 7.4 mm -> 19.5 MPa (all three finished). Damping fit unfinished: beta 6e-6 s gave e_1 0.730 and 9e-6 s gave 0.6635 (dt 0.05 ms,
  25.9 MPa), so about 7.3e-6 s; undamped e_1 was 0.95; one impact took about 5 minutes at n = 16. Mesh checks of the compression: 12/16/20 cells across
  5.62/5.59/5.61 mm, 3 wall layers 5.47 mm. Open question: 26 MPa looks high for tennis-ball rubber (possible causes: the plate test
  is a static one while the rubber is loaded fast, the coarse shell mesh, the missing felt stiffness; not resolved). The linear model needs 19.8 MPa, a
  third lower, because it has no prestress stiffening and a different contact patch.
* Linear path: penalty alpha 200 (package default) gave 417 impact substeps (67 s for a 4 ms impact) and alpha 20 gave 85 (and 42
  with 4 substeps per contact time) with the same e_1 within 0.005; Newmark average acceleration was not used here (the package's integrators).
* Training the first ROM took 65 s for 5 upright speeds, and the first (upright only) ROM failed at impact 4 (see above).
* Linear tests: `tests/test_tennis_ball.py` (mesh, mass, linearised gas energy, rigid translation, free fall and bounce, ROM
  path with a short training; about 12 s).

## First bounce against the wall-marked video (2026-11-01)

`Robot_video/experiments/Tennis_ball_drop.mp4` (720 x 1280; black arrows on the wall at 30, 60, 90, 120, 150, 180 cm): three drops by hand from
about the 180 cm arrow. Measured with `video_bounce.py` (method in its docstring; the file is 30 fps with every 5th frame dropped,
which the time base corrects: parabola fits 0.4 to 2.1 px rms). The ball is in front of the wall, so its height is taken from its
own fall and arc (scale 453 to 519 px/m at the ball against 422 px/m on the wall), not read against the arrows.

| drop | released above the contact point | first bounce |
|---|---|---|
| 1 | 187 cm | 79.9 cm |
| 2 | 189 cm | 87.8 cm |
| 3 | 180 cm | 98.7 cm |
| mean | | **88.8 cm** (sd 9.4, standard error 5.5) |

Model (dropped from 1.80 m): 88.1 cm full, 87.7 cm ROM (centre of mass apex), 88.9 / 88.6 cm from the flight time. The difference to
the mean (0.7 to 1.1 cm) is far inside the standard error, so E was not changed. The release heights are rough (the moment of release
is read to half a frame), and the spread between the drops (80 to 99 cm) is larger than the release height explains; not resolved.

## Not done

* No air drag, spin, rolling or ball-to-ball scatter; the measured e_3, e_4 (T3, T4) are not reproduced (the model is 0.05 to 0.14 s long).
* Gas heat exchange (adiabatic 1.4 throughout the impact, isothermal in the compression only); no prestress in the linear model.
* The ITF band was calibrated for E only; the drop with E at 4.95 or 7.4 mm was not run (`--band low|high` uses the E but the ROM
  basis would be trained anew, about 5 minutes).
* The linear model was not compared with the nonlinear one on a bounce (the nonlinear damping fit is unfinished), only on E and the compression.
* Mesh uncertainty of E (about 5 to 13 percent) is not propagated to the bounce.
* The live window is slow on this machine; no speed-up of the renderer or the package overhead was attempted.
* No Panda dynamics: the hand and the release are kinematic.

## One results folder, second bounce in the video (2026-11-02)

* `results/` now holds only `tennis_ball_rom/` (the default run: summary, figure, `series.npz`, `states/`, `clips/`, `video.mp4`,
  `video_titled.mp4`, `still_closeup.png`, `rom_study.json`, and the full-model reference `reference_full.json` +
  `reference_full_series.npz`, which the default run and `rom_study.py` read). `tennis_ball_full/` and `tennis_ball_fem/` were
  deleted at the user's request; `python tennis_ball.py --full` writes its outputs to a temporary folder (or `--out`) and copies its
  summary and series to the two reference files; `tennis_ball_nonlinear.py` writes to a temporary folder or `--out`.
* Second bounce in the user's video (`video_bounce.py`, extended; drop 3 is lost after the first bounce): drop 1: second bounce 38.5 cm
  (first arc 92.6 cm above the second contact), drop 2: 35.2 cm (87.0 cm), mean 36.9 cm, h2 / h1 = 0.41, e_2 / e_1 = 0.64. The user's
  estimate is about 30 cm. The model gives 47.3 cm (ROM) and 47.5 cm (full). The damping was not changed (calibrated beta
  2.211e-4 s, e_1 fitted to 0.70); an attempt to add a deformation-only mass-proportional term was stopped and reverted before any use.
  The restitution of the model rises as the impact slows (0.70, 0.73, 0.76, 0.78); how to treat that is open (decision pending).

## Constant restitution: frequency-independent damping instead of beta K, tried and not adopted (2026-11-02)

The user asked for the same e for every bounce, e = 0.70 (first bounce 88.6 cm from 1.80 m), one damping parameter, E unchanged. The
calibrated model (kept, `calibration_linear.json`: stiffness-proportional damping beta = 2.211e-4 s, e_1 fitted to 0.70) gives
e = 0.699, 0.731, 0.756, 0.771, 0.784 at impact speeds 5.93, 4.14, 3.01, 2.26, 1.74 m/s (bounces 88.6, 47.3, 26.9, 16.0 cm; contact 4.0, 4.0, 4.0,
5.0, 4.0 ms). A rising e is the old behaviour and stays in this log. Video (`video_bounce.py`): second bounce 36.9 cm (38.5 and 35.2 cm),
user's estimate 30 cm, constant e = 0.70 would give 43.6 cm, model 47.3 cm.

Tried (ROM, 40 POD modes, existing basis, dt 1 ms, Python step; `zeta` option of `DynamicFEMObject`, `src/grasp/fem_dynamic.py`: a constant damping
ratio zeta on every elastic mode of the reduced model, `C_x = M_q V diag(2 zeta omega) V^T M_q`, the rigid coordinates undamped, off by default;
the native C++ step ignores it, so an object with `zeta` runs the Python step). Impacts 1 to 5, e:

| loss | e_1 | e_2 | e_3 | e_4 | e_5 |
|---|---|---|---|---|---|
| beta K, beta = 2.211e-4 s (the model) | 0.699 | 0.731 | 0.756 | 0.771 | 0.784 |
| zeta = 0.3 | 0.745 | 0.776 | 0.797 | 0.814 | 0.826 |
| zeta = 0.5 | 0.650 | 0.700 | 0.734 | 0.760 | 0.773 |
| zeta = 0.1 | 0.874 | 0.887 | 0.890 | 0.898 | 0.901 |
| mass-proportional alpha M on the elastic coordinates, alpha = 1000 /s | 0.831 | 0.848 | 0.859 | 0.871 | 0.879 |
| no loss (zeta = 0.02 and above change little in the first lines; beta = 0 full model: 0.961) | 0.955 | 0.957 | 0.961 | 0.962 | 0.966 |

Result: no linear loss makes e flat. zeta fitted to e_1 = 0.70 (about 0.4, interpolated, not run) would rise about as much as beta K
(0.745 to 0.826 at zeta = 0.3: +0.08; beta K: +0.085; zeta = 0.5: +0.12), and the mass-proportional term rises too. A zeta of 0.4 is also far above a rubber
damping ratio of a few percent. The rise is therefore not a property of the loss model: any linear viscoelastic loss, together with the
unilateral penalty contact, gives an energy loss per impact that shrinks with the impact energy (the contact patch and its
participation of the elastic modes change with the speed; the undamped model itself rises from 0.955 to 0.966). Making e constant to
0.01 would need a loss that depends on the amplitude (or a contact-level restitution, which was excluded), i.e. one more
parameter. Nothing was changed in the default model, the video or the results (the default run is the one of the section above);
the full-model reference (`reference_full.json`) and the ROM accuracy against it are unchanged. The `zeta` option was removed again afterwards (no dead code).
Frames of the assembled `video.mp4` checked again: the second impact (video frame 93, 3.1 s) is in the normal overview after the first-impact close-up.

### Contact-level loss (Hunt-Crossley normal damping of the floor contact), tried, not adopted (2026-11-02)

The user then chose a constant e = 0.70 through a loss in the floor contact (a dashpot on the penalty contact, normal force proportional to the
penetration rate, never pulling the ball to the floor). The package already has this law in all three contact kernels (numpy, numba and
the C++ step agree): `src/nonlinear/face_contact.py`, Hunt-Crossley type `p_d = p c_hc (dg/dt) / v_ref` with `c_hc = 8 (1 - e) / (5 e)` for the
restitution `e` of the face, clamped so that `p + p_d >= 0` (no adhesion); the floor of this example had `restitution = 1` (off). A plain
linear dashpot `p_d = c dg/dt` has the same two properties that matter here (proportional to the penetration rate, clamped at zero force), so the
existing law was tried instead of a fourth kernel. ROM (40 modes, existing basis, dt 1 ms), small rubber damping beta = 5e-5 s (a loss factor
beta omega = 0.04 at the contact frequency omega = pi / 4 ms = 785 rad/s, "a few percent"), floor restitution from 0.9 down to 0.01 (c_hc from 0.2 to 158):

| beta [s] | floor restitution | e_1 | e_2 | e_3 | e_4 | e_5 |
|---|---|---|---|---|---|---|
| 5e-5 | 0.9 | 0.883 | 0.891 | 0.896 | 0.902 | 0.905 |
| 5e-5 | 0.5 | 0.873 | 0.879 | 0.887 | 0.892 | 0.898 |
| 5e-5 | 0.1 | 0.862 | 0.870 | 0.876 | 0.881 | 0.886 |
| 5e-5 | 0.01 | 0.867 | 0.875 | 0.882 | 0.887 | 0.890 |
| 1.2e-4 | 0.01 | 0.778 | 0.797 | 0.813 | 0.818 | 0.830 |
| 1.6e-4 | 0.01 | 0.735 | 0.763 | 0.776 | 0.794 | 0.801 |

Result: the contact damping saturates at e of about 0.86 (the whole range of the parameter moves e_1 by only 0.02), so e_1 = 0.70 cannot be reached
with a small material loss, and where it is reached with the material (beta about 1.6e-4 to 2.2e-4 s) the rise of e over the five
impacts is 0.066 (against 0.085 without the contact term), still far from flat to 0.01. Why: the dashpot acts on the penetration rate of the
penalty layer, a few micrometres, while the ball gives way by bending of the shell (the contact nodes are held and the contact patch grows); the
dissipated work is bounded by the pressure times the penetration (the force cannot go below zero), so it is small whatever the coefficient. A
contact term that removes the energy of the shell motion would have to act on the velocity of the shell nodes, which is the material damping again.
Nothing was changed: the default model is the calibrated one (beta = 2.211e-4 s, e = 0.70, 0.73, 0.76, 0.77, 0.78; bounces 88.6, 47.3, 26.9, 16.0 cm;
video 88.8 and 36.9 cm), and the code added for the trials (`zeta`, `FLOOR_RESTITUTION`) was removed again.

## Archived constant-restitution run (2026-11-02)

This run targeted the same e at each bounce (0.70, first rebound about 88.6 cm from 1.80 m). It used small fixed material damping and capped the outgoing speed at separation.

* **Rubber damping:** Rayleigh `C = beta K`, `beta = 5e-5 s` for all impacts, a loss factor `beta omega = 0.04` at the contact frequency
  (omega = pi / 4 ms = 785 rad/s), a few percent. E unchanged (ITF compression). On its own it gives e = 0.88 to 0.92 (the old fit, beta = 2.211e-4 s,
  is kept in `calibration_linear.json` as `beta_fit_e1_0.70_old`).
* **Separation-speed cap:** this run enabled `BallDynamic._restitution` in `ball_linear.py` by setting `e_floor`. When the floor contact ends (force back below 0.02 N after a peak above 5 N) the
  vertical velocity of the centre of mass is set to `e_floor` times the impact velocity of that contact (the centre-of-mass velocity one
  step before the contact), by changing the rigid translation of the body only: the elastic state and its velocity, the spin and the horizontal
  velocity are untouched, and it never adds energy. The floor penalty contact is unchanged, so the deformation during contact and the
  close-up are those of the rubber-damped ball. It is a restitution correction at velocity level, not a loss of the material or of the contact
  law. It changes the state both steps start from, so the C++ step and the Python step stay identical (checked: `test_restitution_correction_native_matches_python`).
  The energy it removes is in `summary.json`, `restitution_correction.per_impact`.
* **Result, ROM (default) / full model (reference, dt 0.5 ms):** e_1 to e_5 = 0.700 at every impact (to 1e-11); impact speeds 5.93, 4.15, 2.90,
  2.02, 1.41 m/s; rebound heights from the flight times 89.0, 43.7, 21.5, 10.6 cm (full: 88.8, 43.6, 21.4, 10.6 cm); contact 4.0, 4.0, 5.0, 5.0, 5.0 ms
  (full 3.5, 4.0, 4.5, 4.5, 4.5 ms, published 4.5 ms). Before the correction the rubber damping alone gave e = 0.884, 0.901, 0.913, 0.920, 0.924:
  the correction removes 29, 32, 34, 36, 36 % of the impact kinetic energy, more than the rubber loss of the contact itself (22, 19, 17, 15, 15 %), so most of the
  loss is the correction, as stated.
* **ROM against the full model** (40 modes, dt 1 ms against dt 0.5 ms; ROM basis retrained for beta = 5e-5 s, 5 minutes on the loaded machine): e differs by 1e-11, contact
  time by 0 to 0.5 ms, flight times by 0.5 to 1 ms, bounce heights by 0.03 to 0.21 cm, peak force by -1.0 to +0.6 %. Real-time factor: ROM 1.04 to 1.08 (loaded machine),
  full model 0.017, so the ROM is 62 times faster. The ROM-vs-number-of-modes table `rom_study.json` was not redone (earlier model).
* **Video** (`video_bounce.py`): first bounce 88.8 cm, second 36.9 cm (38.5 and 35.2 cm; drop 3 lost after the first bounce); the model's constant e = 0.70 gives
  43.7 cm for the second bounce (the earlier model: 47.3 cm). The close-up (first impact, section view, faces coloured by face strain, red end 0.0514)
  and the assembled `video.mp4` were redone: normal view up to 0.967 s, close-up 0.967 to 2.267 s, normal view after; frame 93 (about 3.1 s) is the
  second impact in the normal view.
* Tried before and not adopted (kept in the logs above): modal damping ratio, mass-proportional damping and Hunt-Crossley contact damping, none of which made e constant.
* Pitfall met: a script that calls the ROM basis build (multiprocessing, `spawn`) must have an `if __name__ == "__main__"` guard, otherwise every worker
  re-runs the script and spawns more workers (it ran for over an hour before I stopped my own processes).

## Smooth close-up, no hard cut (2026-11-02)

The close-up of the first impact is entered and left by a camera move (CLAUDE.md, "Deformation close-up"); the earlier cut at 0.967 s and 2.267 s of
this README's logs is replaced. `video.mp4` of the default run: normal overview 0 to 0.700 s (main frame k0 = 21), then the close-up clip to 5.333 s
(139 frames), then the normal overview again (it resumes on main frame k1 = 160).
* **Move in (30 frames, 1.00 s):** the camera dollies from the overview (5.2 m) to the close-up (0.20 m, zoom x26) with smoothstep easing while the
  playback rate ramps from real time to the slow motion (log-rate easing, `camera_move.ramp_times`): x1, x2, x4, x10, x26, x61, x128, x224, x297, x333
  (the caption shows the live factor). The look-at point follows the falling ball (ahead of the distance, ease-out, so the ball stays in view) and the
  front half of the ball dissolves into the section view during the move. The move ends 2 ms before the contact.
* **Close-up (81 frames, 2.7 s of video, x333, one control step of 0.1 ms per frame):** as before (faces coloured by face strain, red end 0.0435 = 99th
  percentile of these frames, dark mesh lines, colour bar, caption); the colours, lines, bar and caption fade in over the first 0.3 s of it and out over
  the last 0.3 s.
* **Move out (29 frames, 1.00 s):** rate back to real time, camera back to the overview following the rising ball, the section dissolves back into the
  full ball. The first and last frame of the clip are the main clip's frames k0 and k1 (same camera, same simulated time), so the cuts in the assembled
  video are invisible.
* **Pipeline:** `plan_closeup` (in `linear_scene.py`) fixes the frame times from the contact time of the production run (an estimate is enough: dense frames
  cover 2 ms before the contact and 2 ms after the lift-off); the video run (dt 0.1 ms) records exactly those frames (`LinearDrop(record_times=, dense_window=)`),
  so the physics had to be re-run once for the denser states (about 90 s); the clips and the assembly are steps 2 and 3 (`--render-only`, tested).
  The ramp times are stretched by a few percent so that both ends fall exactly on the main clip's frame grid.
* **Checked on the assembled video (960x720, extracted at native size):** mean absolute difference between consecutive frames: 0.10 to 0.17 up to frame 20,
  1.8 at the first move frame (21), a smooth bell during the move (up to 28 at frame 35, where the falling ball and the dissolve overlap), 1.3 at the
  arrival (49 to 50), and back to 0.33 / 0.09 at frames 159 / 160; no isolated spike at the cuts. The sim clock never jumps: the sim time increment per video
  frame goes 33 ms, 66 ms, ... down to 0.1 ms and back (tested: `tests/test_tennis_ball_video.py::test_plan_has_no_jump_in_time_or_view`, the increment
  changes by less than 30 % from frame to frame). Frames 21 to 49 and 131 to 159 were extracted and looked at.
* **Nonlinear (paused) version:** the same plan and drawing in `ball_video.py` (all its times are available analytically between the stored impact
  frames, no extra physics): `tennis_ball_nonlinear.py --video --impacts 1 --beta 7.3e-6 --out <dir>` gives the same move (0.700 s to 5.367 s, 140 frames,
  slow x333 at the 0.1 ms frame spacing of its impact frames, red end 0.0478); with one impact the main clip ends before the plan's last frame, so that test video ends with the close-up.

## Two videos, heat map in every view (2026-11-02)

`video.mp4` and `video_titled.mp4` (and their clips) are replaced by two videos built from the same saved states and the same camera path (CLAUDE.md):
* `results/tennis_ball_rom/video_clean.mp4` (7.40 s, 960x720): the view only, no text at all (no panel, caption, title, colour bar). The ball carries the face heat
  map (white 0 to #FF0000 at the 99th percentile of the close-up frames, 0.044) in every view; the mesh lines appear only in the close-up and fade in and out.
* `results/tennis_ball_rom/video_detailed.mp4` (same frames): plus one status panel on the left (object, model, material, restitution, clock, phase, the heat-map
  scale as a colour-bar row with a ">=" red end, the live playback rate, and the simulation speed). The panel shows the measured physics speed of the production
  run: 1.16x real time (ROM, dt 1 ms, 2 s of work for 2.5 s of simulation) with the machine loaded (load average 13 on 16 cores); the close-up frames come from a
  second dt 0.1 ms run (not real time, stated in the panel).
* No hard cut and no view jump: the cuts of the assembly fall between identical frames (main frames k0 = 21 and k1 = 160 are the first and last frame of the
  close-up clip); the move in, the slow-motion close-up and the move out are those of the section above. The camera looks at a point right of the middle (the panel
  covers the left): the same camera in both videos. States are interpolated linearly between the two saved frames around each frame's time (no nearest-state repeat).
* Pipeline: `python examples/a_tennis_ball/tennis_ball.py --video` (physics, states, clips, assembly) and `--render-only` (clips and assembly from `states/`, no physics,
  about 2 min). Clips kept: `clips/main_{clean,detailed}.mp4`, `clips/closeup_impact1_{clean,detailed}.mp4`.
* Removed (replaced): `video.mp4`, `video_titled.mp4`, `clips/main.mp4`, `clips/main_titled.mp4`, `clips/closeup_impact1.mp4`, `clips/closeup_impact1_titled.mp4`
  (regenerate the new ones with the command above). `ball_video.py` (the paused nonlinear version, no results folder) still writes the older
  titled video and was not changed.
* Per-frame difference scan of `video_clean.mp4` (160x90 grey, mean absolute difference of consecutive frames): largest ratio of a difference to the mean of its two
  neighbours 1.46 (frame 123, in the close-up while the mesh lines fade out and the ball leaves the floor), no repeated frame, no clear periodic pattern (strongest autocorrelation 0.2 at lag 6).

## Viewpoint of the experiment video (2026-11-03)

`video_clean.mp4` / `video_detailed.mp4` now use the camera of the user's experiment (`Robot_video/experiments/Tennis_ball_drop.mp4`, portrait 720 x 1280, fixed camera,
3 drops by hand against a wall with 6 arrows at 30 to 180 cm), so they can be shown side by side. Sizes: 720 x 1280 portrait, 7.40 s, 30 fps.
* Camera fit (`experiment_camera`, `room_surfaces` in `linear_scene.py`). Measured on the experiment frames: arrow spacing 127 px per 30 cm = 423 px/m at the wall; the ball's own
  scale 463 px/m (6.7 cm ball about 31 px); wall base (baseboard / floor line, height 0) at row 1126; arrows 30 cm at row 1002, so the optical axis (row 640) is 1.156 m above the floor;
  arrow column 40 px right of the image centre; ball released 180 px left of the centre. Guessed: vertical field of view 69.4 deg (26 mm equivalent phone camera, f = 923 px),
  horizontal viewing direction (the arrow column is vertical). Derived from these: camera 1.99 m from the plane of the ball, the wall 0.19 m behind it. The camera is fixed in the main view;
  the move into the close-up and back starts and ends on it (close-up camera fovy 50 deg for the portrait frame).
* Scene: wall plane with baseboard and the six arrows (8.5 cm long) at 30 to 180 cm, brown floor, the ball; the Panda arm enters from the left where the experiment has the hand
  (it releases the ball at the same height and place: 180 px left of the centre, row 125 at the release). The status panel of the detailed video sits bottom right over the floor
  (compact, scale 0.34), clear of the ball, the arrows and the hand. Ball and Panda are white where the heat map is white (zero strain).
* Render-only (the states hold everything; the camera does not change the physics): `python examples/a_tennis_ball/tennis_ball.py --render-only`.
* Trimmed experiment: `Robot_video/experiments/Tennis_ball_drop_trimmed.mp4` (original untouched): drop 2 of 3, from 12.042 s to 15.083 s of the original (frames 289 to 362,
  3.05 s, 720 x 1280, 24 fps, re-encoded crf 17, no text). Why drop 2: both bounces are inside the frame, the ball is in front of the arrows, and drop 1 leaves the frame to the left
  while drop 3 is lost after the first bounce (`video_bounce.py`). The release is 0.33 s into the trim and 0.35 s into the simulation, so the two start together.
  Pace: the experiment file (24 fps, every 5th source frame of a 30 fps recording dropped) plays at real time, the simulation main view also at real time; the first
  contact is at 0.60 s after the release in both (real 0.60 s, simulated 0.606 s). The simulation video is longer (7.4 s): after the first contact it shows the slow-motion close-up
  (x333, 4.6 s with the camera moves), which the experiment cannot show, and then the bounces at real time; the trimmed experiment shows the whole bouncing in 3 s.
* Side-by-side check at the same times after the start (0, 0.35, 0.70, 0.95, 1.20, 1.60 s; trimmed experiment above, `clips/main_clean.mp4` below): the ball in free fall is at the
  same pixel height in both (row 250 at 0.70 s, row 345 and 360 at 1.2 and 1.6 s), the arrows are at the same pixel positions (26 vs 25 px difference at most) and the
  floor line within about 20 px. Differences: the ball is white (heat map, no strain) instead of yellow-green, the Panda arm and its table stand (legs at the left edge) replace the human arm,
  the real ball drifts left and rolls away while the simulated one bounces straight, the real wall is grey-white with a shadow and a ceiling gap, the baseboard and floor colours are approximate,
  and the real camera has a little perspective tilt (not modelled).
* Collection: `Robot_video/clean_simulation/tennis_ball_tennis_ball_rom.mp4` and `detailed_simulation/...` replaced; the old ones are in `Robot_video/_old_viewpoint/<same folder>/`.
* Scan of `video_clean.mp4` (160x90 grey): largest difference ratio 1.36 (frame 110, in the close-up), no repeated frame; the linear and nonlinear tennis tests pass.


## Real-time videos and the separate slow-motion videos (2026-11-06)

User decision: the main videos have no slow motion; slow motion is a separate video. Render and assemble only (the saved states were enough, no physics re-run):
`python examples/a_tennis_ball/tennis_ball.py --render-only` (`--clips main closeup slowmo` picks the clips to draw again).

* `results/tennis_ball_rom/video_clean.mp4` and `video_detailed.mp4` (3.3 s, 99 frames): real time throughout (1 s of video = 1 s simulated; the panel says "real time (1 s = 1 s)").
  The camera zooms in smoothly while the ball is held and falls (0.67 s, eased), shows the section view with the mesh lines and the heat map at the first
  contact, zooms out (0.67 s) and the normal view follows to the end. The close-up clip (`clips/closeup_impact1_*`, plan `plan_realtime`) replaces main frames 0 to 58, starts and
  ends on a main clip frame (no hard cut). The ball is first in the hand for 0.35 s, so the camera cannot start its move earlier: the moves are 0.67 s instead of 1 s.
* **Deformation at rate 1:** the first contact lasts 3.7 ms, a tenth of one 30 fps frame. The video samples the simulated time at i / 30 s minus a hold time that is
  shifted by 9 ms from 0.35 s so that video frame 29 falls in the middle of the contact; that is the only frame with a visible deformation (red at the bottom of
  the ball). The shift only chooses which instants are sampled; the rate stays 1. The impacts 2 to 5 (4 to 5 ms each) are seen in the normal view, where no frame falls in
  the contact (no visible deformation). The slow-motion video is where the deformation can be watched.
* `results/tennis_ball_rom/video_slowmo_clean.mp4` and `video_slowmo_detailed.mp4` (4.6 s, 139 frames): only the close-up clip `clips/closeup_impact1_slowmo_*`: smooth zoom in
  (playback rate ramps from real time to x333), the slow-motion impact, zoom out (rate back to real time). `clean`: no text; `detailed`: the status panel with the live playback rate
  ("x15 slower", "x222 slower", ... "real time").
* The earlier videos (slow-motion close-up inside the story video) and the clips they were cut from are kept as `*_old_slowmotion.*` next to the new files.

**Update 2026-11-06 (later, replaces the main-video design above).** `video_clean.mp4` and `video_detailed.mp4` are now the main clip alone: fixed main camera, real time, no zoom, no close-up, no mesh lines (the heat map stays, true scale), 3.3 s. The close-up exists only in `video_slowmo_clean.mp4` and `video_slowmo_detailed.mp4` (unchanged). The real-time close-up clip `clips/closeup_impact1_*` (`plan_realtime`) is kept as an optional component, in no video. The sampling shift of 9 ms (frame 29 inside the 3.7 ms contact) stays, so frame 29 of the main video shows the deformation as a heat-map colour. The versions with the real-time zoom are kept as `*_old_realtime_zoom.mp4`.

## Self-verifying reduced model, the default of the ROM path (2026-11-12)

`python examples/a_tennis_ball/tennis_ball.py` now runs the ROM self-verifying (`src/grasp/adaptive_dynamic.py`); `--no-adaptive`
runs the pure ROM as before. Every control step of the ROM is checked against the equations of the full model (local
energy-norm bound of every substep and a bound of the floor force); a step whose floor-force bound is above the tolerance is
solved again by the full model from the full state of the ROM (displacement, velocity, acceleration, frame, contact and
friction history, impact-control state; the same integrator: backward Euler, generalized-alpha impact substeps), the full state
enriches the basis (M-orthogonal incremental POD, at most 120 modes) and the ROM continues from its M-projection. The restitution
correction acts once, on the result of the verified step (the full-order twin is stepped without it).

* **Accepted error:** 0.01 in the restitution of each impact (smaller than the spread 0.69 to 0.72 of the three measured balls and
  than the half width +-0.016 of the ITF rebound band 135 to 147 cm from 254 cm). A floor-force error dF held over the contact
  time T_c = 4.5 ms (Tadrist and Darbois Texier 2017, Table 2) changes e by dF T_c / (m v_imp), so the tolerance is
  `0.01 m v_imp / T_c` with the speed of the coming impact (0.76 N at 5.93 m/s): `ball_linear.adaptive_settings`,
  `BallDynamic.impact_force_scale`. Design rule, not a bound on e (the check bounds each step's own defect).
* **Rigorous or not:** the floor-force bound is rigorous on the backward-Euler steps without slipping points (flight, approach); in
  the contact steps the substeps are generalized-alpha and floor points slip, so there it is an estimate (it was still above the
  true error at every step).
* **Result** (dt 1 ms, the full model at the same dt; `examples/a_tennis_ball/validate_adaptive.py`, all numbers in
  `results/validation/adaptive_rom/tennis_ball.md`): 1.80 m drop, 5 impacts: the check sends the 28 contact steps (of 2773) to
  the full model, the basis grows from 40 to 120 modes, the result equals the full model to 1e-7 (pure ROM: peak force within
  0.22 %, e before the correction within 0.0013, bounce heights equal at the 1 ms resolution). The bound held at every step but
  with effectivity about 300 (10 to 1e3 in the contact steps), so every contact step fails the check for any tolerance below
  about 30 % of the peak force. Real-time factor: full model 0.007 to 0.014, pure ROM 0.26 to 0.28, **self-verifying ROM 0.007 to 0.016**
  (the full-model impact steps, 1.5 to 3.3 s each, and the basis updates, 4 to 9 s each, dominate), shared machine (load 7 to 45). A 1.00 m
  drop tilted 15 degrees (no training case): 18 of 1538 steps to the full model; the pure ROM turned the ball 14 degrees more than
  the full model (29 against 15 degrees), the self-verifying one not.
* So the self-verifying ROM is the safe default (it gives the full model's answer in every impact) but it is not faster than the full
  model and far from real time. Use `--no-adaptive` for a real-time-oriented run of the validated pure ROM. Needed to make
  it pay off: a sharper output bound in the contact (dual-weighted residual of the floor force) and a cheaper basis update; not
  done.

### Revision 2 of the self-verifying ROM (2026-11-12, later)

Details: `results/validation/adaptive_rom/dynamic_grasp.md`, section "2026-11-12, revision 2". The check of a ROM step is now
the floor-force error of the step itself, computed by a Newton iteration of the full model's step in the contact-DOF subspace
(the ball is a linear solid: the contact is the only nonlinearity). In flight it costs nothing (no point near the floor).
Impact substeps (generalized-alpha) are not certified by it, so they go to the full model by rule, as before: monitor run of
the 1.80 m drop, 9 of 2773 steps truly over the tolerance, all of them impact substeps. Self-verified run: 28 full-model calls
in 2773 steps (all contact steps, as in revision 1), result equal to the full model (peak floor force within 1.1e-7, e within
2.6e-8), basis updates now 0.6 s in all (bordered operators) instead of 245 s. Real-time factor (physics alone, idle machine,
1 warm-up + 3 repeats, median): self-verifying 0.063 (0.0626 to 0.0630; revision 1: 0.007 to 0.016 on a loaded machine), pure ROM 1.34 (idle measurement of the same day). Not real time
with the self-verification on: the full-model impact steps (about 1.2 s each) dominate.

## Dynamic arm: native coupling, video states (2026-11-16, round m)

`python examples/a_tennis_ball/tennis_ball.py --no-adaptive --arm dynamic --out <dir>` (the torque-controlled Panda holds the
ball by pad friction and the Franka Hand opens, `dynamic_drop.py`; details in `docs/DETAILS.md`, round m):

* **Grip and ROM as in round l**: the light friction-holding grip 2 m g / (2 mu) = 1.13 N per finger (the scene holds the
  ball in the air and drops it, there is no squeeze) and the impacts-only POD basis (`results/rom/tennis_ball_pod_4d1d65d6b545.npz`,
  r = 40). A 30 N default and a POD basis retrained with the pad squeeze were tried in this round and reverted by user
  decision (the retrained file `results/rom/tennis_ball_pod_a2263d20e07a.npz` is kept on disk, unused; see DETAILS round m).
* **Native coupling** (`--coupling native`, default; `--coupling python` the reference): the ball's side of every interface
  iteration in one native call (`DynamicArmGraspSim._try_native`), the restitution correction through
  `BallDynamic.after_step`, the reported state of each step in one native call (`ReducedStepper.finish`), the centre-of-mass
  velocity of the restitution as a fixed linear map of `vr`. Native against Python (1.13 N, same scene): pad force 3.1e-6 N,
  arm joints 1.2e-9 rad, the same interface iterations and release step, impact speeds 3e-12 m/s.
* **Video pipeline with the dynamic arm** (`dynamic_video.py`): `--states` saves the state of every control step (ball nodes,
  arm joints, finger slide, phase) to `<out>/states/`; `--video` then draws `clips/main_{clean,detailed}.mp4` (fixed
  experiment camera, 1x, the arm and hand as simulated) and copies them to `video_{clean,detailed}.mp4`; `--render-only`
  redoes steps 2 and 3. Checked without drawing (`dynamic_video.check_states`, `tests/test_tennis_dynamic.py`); not rendered yet.

## Dynamic-arm video rendered (2026-11-16, round r)

`results/tennis_ball_rom_dyn1116/`: step 1 `tennis_ball.py --no-adaptive --arm dynamic --states --out ...` (the scene of the round-m
idle timing: ROM r = 40, light grip 1.13 N per finger, native coupling; release delay 2.0 ms, restitution 0.70 at all five floor
impacts, impact speeds 5.928 / 4.137 / 2.880 / 2.014 / 1.404 m/s), steps 2 and 3 `--render-only`: `video_clean.mp4`,
`video_detailed.mp4` (720 x 1280, 150 frames, 5.0 s at 1x, fixed experiment camera, the arm and hand as simulated).
The panel's simulation speed is the physics-only RTF of the separate idle timing run `results/timing_1116m/runs/tennis_dyn_1`
(1.657x, 3.0 s of physics), read from `panel_speed.json` in the run folder (`src/utils/machine_state.load_speed`), with that run's
machine state (load 0.40, GPU 0 %); the video run itself was made on a shared machine and its own RTF is not shown. Changes of
the drawing only (backups `.bak_2026-11-16r`): `dynamic_video.py` moves the panel up / left until the whole card is on the frame
(the dynamic panel's two extra rows ran off the bottom edge), prints the grip with two decimals (1.13 N, was "1 N"), takes
`panel_speed.json`; `linear_scene.panel_rows` prints the load average with two decimals (was "0"). Candidate Fig. 1 tile from
these states: `results/fig1_dyn1116/teaser_tennis_v2.png` (see DETAILS round r).
