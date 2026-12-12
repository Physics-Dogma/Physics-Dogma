# Underwater drone in deep water (BlueROV2 Heavy at 250 m; reduced Fossen model by default, LBM and BEM as references)

A BlueROV2 Heavy (Blue Robotics; the real vehicle's CAD assembly) works at 250 m depth: it leaves a clump weight, descends to
1.8 m above the sea floor, transits to a subsea tree, holds station in a 0.3 m/s current, inspects the tree along two arcs at two
heights while facing it, and returns, pulling a 25 m excursion tether. The default run is the reduced model (Fossen 6-DoF with
thruster dynamics, current and a lumped-mass tether) and runs faster than real time on the CPU. Its added mass comes from the
boundary element method (Capytaine) on the CAD geometry, its translational damping from lattice Boltzmann tow runs of the CAD
geometry; both stay as the references. No robot arm in this example (an underwater vehicle; user, 2026-11-23).

All sources, licences and file hashes: [assets/bluerov2_heavy/SOURCE.md](assets/bluerov2_heavy/SOURCE.md). Every attempt and
number: [research.md](research.md).

## Validation

| Stage | What | Checked against | Result |
|---|---|---|---|
| a, check | Capytaine, sphere in unbounded fluid | 1/2 rho V | +2.2 % at 3 200 panels, first-order convergence |
| a | added mass of the CAD geometry (solid model, 14.9 L against the measured 13.5 L), unbounded fluid, 41 500 panels (last refinement changes it by 1 to 2 %) | von Benzon 2022 (Eidsvik's empirical method); Wu 2018 | surge 5.7 kg (vB 6.4), sway 11.7 (7.1), heave 24.9 (18.7), roll 0.27 kg m^2 (0.19), pitch 0.20 (0.14), yaw 0.18 (0.22): sway +65 %, heave +33 %, roll and pitch +45 % above von Benzon, beyond the accuracy of their method |
| b, check | LBM tunnel (recursive regularised LES, interpolated bounce-back, no wall model): sphere Re 1e4, cube Re 1e5 | standard drag data | sphere C_D 0.430 (0.39 to 0.41): +5 to 10 %; cube 1.09 (1.05): +4 % |
| b | LBM tow of the CAD geometry, sea water 10 deg C, 0.5 m/s, Re 1.7e5, dx 6 mm | von Benzon's identified damping; Wu; manufacturer's top speed | C_D 0.99 / 1.02 / 1.06 (surge / sway / heave down), K = 44 / 59 / 111 N s^2/m^2 against von Benzon's 141 / 217 / 190 and Wu's 18 / 22 / 37; heave up 1.11, K = 117; grid 6 to 5 mm: surge C_D -4 %; Re doubled: -0.7 %. The coast-down of von Benzon's test (independent of the thrust) puts the surge K near 70: the LBM is about a third low, von Benzon's identified damping twice too high |
| c | the whole model, 50 % surge input in von Benzon's pool test (their Fig. 5, digitised) | measured speed 0.514 m/s | this code with their set: 0.530 m/s (their simulation 0.531, 0.5 cm rms from their curve); with the identified set: 1.03 m/s with the bollard thrust, 0.97 m/s with the motor and propeller model (0.93 driven by PWM through Blue Robotics' data): still **almost twice too fast**; the thrust at speed explains 6 % of the gap; the coast after the input stops (thrust-independent) is 0.90 m against 0.71 m measured (their own set: 0.28 m); the vehicle would need about 30 % of the bollard thrust with the LBM drag: the LBM surge drag is probably about a third low, and the tether and the pool are in the measurement (research.md 3c, 7.6) |
| T200, J = 0 | motor and propeller model (BEMT of the CAD blade outline with Blue Robotics' pitch, DC motor from their rpm and current data) | Blue Robotics' bollard data, 10 to 20 V | thrust 3 to 4 % rms of the maximum (5 % at 20 V), rpm 1.3 to 2.7 % (5 % at 20 V); the bare rotor's BEMT gives the measured torque within 2 % both ways and the reverse thrust within 1 %, the forward thrust 17 % low (the duct; research.md 7) |

Default run (results/inspect/, 155 s, motor and propeller model since 2026-11-23): track error 0.18 m rms, 0.55 m max (in the
station keeping, the current pushing), 0.23 m max on the inspection arcs (bollard model before: 0.15, 0.45, 0.19: the
controller still allocates bollard forces and gets less thrust at speed and in the current); roll and pitch within 2.0 deg; at
most 14 N per thruster, shaft speeds up to 2240 rpm; tether force at most 1.8 N; the vehicle stays 0.37 m and the tether 1.48 m
clear of the structure (contact is not modelled, the run checks it). Videos: results/inspect/video_clean.mp4 and
video_detailed.mp4 (1x, 2 min 35 s; the previous ones in results/inspect.bak_2026-11-23prop/). Rough physics-only speed of
this run 7.57x real time (load 0.79 at the start, GPU 0 %).

## Run

```bash
python examples/o_rov/rov.py                       # reduced model, headless -> examples/o_rov/results/inspect/ (summary.json, log.npz)
python examples/o_rov/rov.py --video               # + states/, clips/, video_clean.mp4, video_detailed.mp4
python examples/o_rov/rov.py --clips-only          # steps 2 and 3 again from the saved states (drawing changes)
python examples/o_rov/rov.py --interactive         # live window, fast mode; T: real time, L: lamps, Space: pause, Esc
python examples/o_rov/rov.py --params von_benzon   # published coefficients instead of the identified ones (also: wu)
python examples/o_rov/rov.py --no-tether
python examples/o_rov/rov.py --bollard                         # the previous thruster model (bollard thrust at every speed)
```

References and identification (each writes into `examples/o_rov/results/`):

```bash
python examples/o_rov/tow_lbm.py sphere --D-cells 40          # bluff-body checks (GPU, about 5 min each alone)
python examples/o_rov/tow_lbm.py cube --D-cells 40
python examples/o_rov/tow_lbm.py rov --dir x --U 0.5 --dx 0.006   # tow runs: x, y, z (down), -z (up); 9 to 20 min each
python examples/o_rov/capytaine_rov.py surface --h 0.002       # solid model -> voxels -> half surface (project env)
<venv with fast-simplification>/bin/python -I examples/o_rov/capytaine_rov.py decimate --h 0.002 --n 15000 20000 25000
/home/jinu/miniforge3/envs/capytaine/bin/python examples/o_rov/capytaine_rov.py sphere
/home/jinu/miniforge3/envs/capytaine/bin/python examples/o_rov/capytaine_rov.py solve --h 0.002 --n 15000 20000 25000
python examples/o_rov/identify.py                              # -> results/rom/coefficients.json
python examples/o_rov/t200_propeller.py                        # T200 motor + propeller -> results/rom/t200_propulsion.json, t200_propeller.png
python examples/o_rov/validate_model.py                        # stage (c) -> results/validation/fig5.json, fig5.png
python examples/o_rov/plot_coefficients.py                     # -> results/validation/coefficients.png
python -m pytest tests/test_rov.py
```

## Model

* Vehicle (`src/rov/fossen.py`): Fossen 6-DoF, quaternion attitude, rigid-body and added-mass Coriolis with the full 6 x 6
  added mass, linear and quadratic damping on the velocity relative to the water (heave up and down separately), restoring from
  weight and buoyancy (13.5 kg, 13.5 L, centre of buoyancy 1 cm above the centre of gravity: von Benzon 2022), current through
  the relative velocity including the current's acceleration (added-mass and Froude-Krylov terms). RK4, dt 1/120 s.
* Thrusters (`src/rov/thrusters.py`, `src/marine/propeller.py`, shared with the WAM-V): eight T200 at their CAD positions with
  the published thrust directions. The allocated force sets, through the model's own bollard curve at 14.8 V, the armature
  voltage of the ESC (averaged PWM drive); the voltage goes through the thruster dynamics K(s) of von Benzon 2022 eq. 19 (the
  ESC's response); each motor's shaft speed is a state (DC motor, k_e and R from Blue Robotics' rpm and current data); thrust
  and torque from the propeller's four-quadrant open-water table (BEMT of the CAD blade outline with Blue Robotics' 22.5 deg pitch
  at 0.75 R, its bollard level from the data: the duct adds 17 % forward) at each propeller's advance speed through the water
  (vehicle motion and current); the motor's reaction torque on the vehicle. Limits at 14.8 V in sea water -33.2 to +41.6 N.
  No wake fraction or thrust deduction: no standard estimate for an open frame (the jets hit nothing within 2.6 D; research.md
  7.5). `--bollard`: the previous model (Blue Robotics' bollard curve at every speed). `t200_propeller.py` identifies it.
* Current (`src/rov/current.py`): 0.30 m/s towards south-west (from the structure towards the clump weight), slowly varying speed and direction (periods 60 to 600 s).
* Tether (`src/rov/tether.py`): 25 m excursion tether from a fixed clump weight, lumped masses, tension only, Morison drag in
  the current, slightly buoyant in sea water (the method of von Benzon's sec. 6).
* Guidance and control (`src/rov/control.py`): minimum-jerk path, PID with acceleration, damping and restoring feed-forward, roll
  and pitch held level, minimum-norm thrust allocation with scaling at the limits. Ideal navigation (no sensor noise).
* Site (`src/rov/scene.py`): flat sea floor at 250 m (within the 300 m rating of the aluminium-tube BlueROV2); a subsea tree of
  generic, simple geometry (boxes and cylinders, not a model of a real unit); the clump weight 10 m from the tree. The structure
  does not disturb the flow, and the tether does not touch the structure (the path keeps to the clump weight's side).
* Drawing (`src/rov/render.py`, own OpenGL shaders, display only): no daylight at 250 m; lit by the vehicle's four Lumen lamps
  (1500 lm, 135 deg) and an observer's lamp next to the camera; per-channel attenuation of the water along the lamp-surface-camera
  path, single-scattering light cones, marine snow carried by the simulated current. Follow camera, smooth, 1x playback.
  The eight propellers (the Prop_ parts of the CAD) are drawn separately, each turned about its own axis by the simulated
  shaft angle, and drawn the way a film camera records them: integrated over a 180 deg shutter (1/60 s at 30 fps), sampled by
  up to 32 copies (one per 10 deg of rotation) accumulated with weight 1/N over the scene behind. Above about 1200 rpm the
  blades blur into a translucent disc, at a few hundred rpm they are sharp, in between the image strobes as a camera's does.
  The detailed video's panel gives the shaft-speed range of the horizontal and the vertical thrusters and the thrust.

## Speed

Timing of record (2026-11-23, idle machine: 1-minute load 0.45 and GPU 0 % just before the start; checked outside the run):
**7.7x real time**, the default 155 s inspection mission with the tether in 20.0 s of physics (`rov.py --case timing_rov`,
`results/timing_rov/summary.json`; its `rtf_note` says "rough, machine shared", then a fixed text of the script: this run was
alone). Since 2026-11-23 `rov.py` records the machine state before and after the physics (`machine_state.json`) and the panel and
`rtf_note` state it; the default run `inspect/` was redone on the idle machine: 7.70x, load 0.50 at the start, GPU 0 %. Propeller and motor model (2026-11-23, rough, idle machine: load 0.7 to 1.5, GPU 0 %, same command `rov.py --case ...`): before
7.69x; after 7.58x and 7.60x (the previous thruster path in the same code state, `--bollard`: 7.83x twice): about 3 % slower
(the eight motors cost about 18 us per step). Not a timing of record. Earlier rough number on the loaded machine: about 5x real time (Python, one CPU core,
dt 1/120 s; the tether is about half of it), measured while the GPU ran LBM tows: real time by default. LBM tow runs: 25 to 53 M cells, 0.9 to 1.3 G cell updates/s
on the shared RTX 5070 Ti, 5 to 22 min per run. Capytaine: 26 s, 53 s and 180 s (37 GB) per 6-DoF solve at 21 500,
31 500 and 41 500 panels (dense LU, 8 threads). Drawing: about 0.3 s per 1920 x 1080 frame (2 x 2 supersampled), 25 min for the video.

Result folders (`examples/o_rov/results/`): `inspect/` the default run and its videos; `inspect_von_benzon/` the same mission with the
published coefficients; `tow/` LBM tows (json per run, logs/); `capytaine/` BEM surfaces, meshes, added mass (json), logs;
`rom/coefficients.json` the identified set; `validation/` stage (c) (fig5.json, fig5.png) and coefficients.png. Development runs
kept as they were: `inspect_test/` (first 20 s video test, before the panel title and the inspection heights were fixed),
`clr_test_45/` and `clr_test_225/` (current towards north-east and south-west: tether clearance), `gain_test_6.0/` (rotation
bandwidth 6 rad/s).

Timing of record with the propeller model (2026-11-23 19:23, idle machine: load 0.43 to 0.47, GPU 0 %, no GPU process; `rov.py --case timing_rov_prop`): **7.6x real time** for the 155 s mission (bollard model before: 7.7x).
