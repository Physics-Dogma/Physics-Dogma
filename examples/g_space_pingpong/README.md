# Space ping-pong (`space_pingpong/`)

The Franka Panda keeps a ping-pong ball bouncing on a hard bat in four environments: Earth, Mars, the Moon's surface and orbit. The ball is
the 600 element ABS shell FEM of beer pong with four physics corrections of 2026-11-14 (spin, enclosed air, viscoelasticity, temperature),
every impact is computed on that shell, and the flight between impacts uses the drag and lift of a sphere as functions of the Reynolds number.
The same target apex (the ball centre rises 0.30 m above the impact) in every environment, so the airtime differences come from gravity and air.
All attempts, failures included, are in `research.md`.

```bash
python examples/g_space_pingpong/space_pingpong.py                    # Earth, headless -> results/earth/ (summary.json, states/)
python examples/g_space_pingpong/space_pingpong.py --env mars         # earth | mars | moon | orbit | all
python examples/g_space_pingpong/space_pingpong.py --env all --video  # four runs, their videos, and the 2 x 2 comparison (results/comparison/)
python examples/g_space_pingpong/space_pingpong.py --interactive      # live window (T: real time / fast, Space: pause, Esc: close)
python examples/g_space_pingpong/space_pingpong_clips.py              # steps 2 and 3 again from the saved states (no physics)
python examples/g_space_pingpong/run_timed.py earth --video           # timed run: waits for an idle machine, monitors it, then renders
python examples/g_space_pingpong/validate.py [--calibrate]            # ITTF drop (and the sigma_y calibration), terminal velocity, spin, pressures
python -m pytest tests/test_space_pingpong.py                       # 16 tests
```

`--interactive` uses the shared live loop of the examples; it was only checked without a window (no display on this machine: the adapter steps
and builds frames), the window itself was not opened.

## Environments (`src/grasp/pingpong_env.py`, `ENVIRONMENTS`)

| | g [m/s^2] | gas outside | density [kg/m^3] | viscosity [Pa s] | ball temperature | sealed air inside | overpressure |
|---|---|---|---|---|---|---|---|
| Earth | 9.81 | air, 101 325 Pa, 20 C | 1.204 | 1.81e-5 | 20 C | 101.3 kPa | 0 |
| Mars | 3.71 (NASA fact sheet) | CO2, 600 Pa, -50 C | 0.0140 | 1.13e-5 | -50 C (SCENARIO) | 78.6 kPa | 78.0 kPa |
| Moon | 1.62 (NASA fact sheet) | vacuum | 0 | | 20 C (SCENARIO) | 101.3 kPa | 101.3 kPa |
| Orbit | 0 | vacuum | 0 | | 20 C (SCENARIO) | 101.3 kPa | 101.3 kPa |

* Mars air: 600 Pa (the NASA Mars fact sheet gives 636 Pa mean, 400 to 870 Pa), mean molar mass 43.34 g/mol (fact sheet), ideal gas at 223 K:
  0.0140 kg/m^3 (the fact sheet's "about 0.020" is not consistent with its own 636 Pa and 210 K, which give 0.016). Viscosity: Sutherland's law
  for CO2 (White, Viscous Fluid Flow, 3rd ed., Table 1-2: 1.370e-5 Pa s at 273 K, S = 222 K), 1.13e-5 Pa s at 223 K. Sound speed 237 m/s
  (gamma 1.31). Air on Earth: Sutherland for air (1.716e-5, 273 K, 111 K).
* Ball temperature (SCENARIO ASSUMPTIONS). Earth 20 C. Mars -50 C, ball and air at a daytime near-surface temperature: the global mean (about
  210 K) is 13 K below the lowest temperature of the ABS data (-50 C), and extrapolation is not allowed. Moon and orbit: a ball conditioned at
  20 C in a habitat and played in the shade; it radiates 0.50 K/s at the start (emissivity 0.9 assumed, 3 K sky), about 6 K over a 12 s run, which
  is not modelled (about 1 % on E and 2 % on the gas pressure).
* Orbit: with g = 0 a single paddle cannot bring the ball back. A fixed rigid wall of the station at the apex height returns it: the wall impact
  is the same rigid-plane impact on the same shell model as the bat and as the ITTF steel block (no second controlled robot whose own errors
  would mix in), and the scene compares one to one with the others. The ball is pushed off the wall towards the bat at 1.2 m/s (first impact
  after 0.25 s, as the Earth drop), and the controller raises the outgoing speed by at most a factor 1.4 per hit up to
  sqrt(2 g_Earth 0.30 m) = 2.43 m/s (released at 2.43 m/s, the arm would need 1.25 times the Franka joint acceleration limit for its first move).
* No liquids anywhere.

## Physics

### Ball (shell FEM, `src/grasp/shell_ball.py`, engine `src/shell`, C++ with the Python reference)

* 40 mm, 2.7 g ABS shell, 600 Belytschko-Lin-Tsay elements, wall 0.533 mm from the mass at 1040 kg/m^3 (as beer pong), E 2.3 GPa at 23 C,
  nu 0.38, linear hardening 200 MPa (assumed).
* **Rigid-body projection** of the elements (Belytschko and Leviathan 1994): the original element on this warped mesh does not keep the angular
  momentum of a free spinning ball (bug (b) below). With it: L conserved to 1e-15.
* **Real spin**: the shell starts with its rigid motion (omega x r, omega) in the frame that translates with the ball; the spin after the impact
  is its inertia tensor inverted on its angular momentum (bug (a) below is gone).
* **Sealed air**: uniform pressure ideal gas in the cavity, volume from the deformed mid-surface, load (p - p_amb) dV/dx every step; sealed at
  1 atm and 20 C (ASSUMED), p proportional to T at the fixed amount and scaled with the thermal contraction of the cavity; statically inflated
  by dynamic relaxation; adiabatic (gamma 1.4) during the 0.6 ms impact (thermal diffusion time of the air over the radius 18 s).
* **Viscoelasticity**: generalized Maxwell branches (one per decade, 1e-2 to 1e-6 s) in parallel with the J2 plasticity, for a loss factor
  tan delta = 0.0193 at 20 C (0.0173 at -50 C) from the same DMA run, ASSUMED constant over frequency.
* **Temperature**: E(T) = 2.3 GPa x E'(T) / E'(23 C) with E' the storage modulus of a published ABS DMA run (J. A. Jansen, The Madison Group, SPE
  webinar "An Introduction to Dynamic Mechanical Analysis", 2019, slides 40 and 48, TA Q800, -50 to 120 C, Tg 104.6 C; digitized into
  `data/abs_dma_madison.json`, the slides are in `data/`): E'(23 C) = 2301 MPa (it agrees with 2.3 GPa), E'(-50 C) = 2831 MPa. The yield stress
  is scaled with E (ASSUMPTION, constant yield strain, Brown 1971). Thermal expansion 9.0e-5 1/K (middle of 72e-6 to 108e-6, Engineering
  ToolBox). No value outside the measured -50 to 100 C is used.
* **Yield stress: CALIBRATION** to the ITTF drop (below): 27.49 MPa (`data/calibration.json`). Beer pong's 20.17 MPa (fitted to its video at a
  4.4 m/s impact) gives 216 mm, outside the ITTF band.

### Flight (`src/grasp/pingpong_env.py`)

Rigid ball (shell plus 37.2 mg of air inside), RK4 at 1 kHz, contacts by bisection. Drag 1/2 rho Cd(Re) A U v with Clift and Gauvin (1970) in
Clift, Grace and Weber (1978), valid below Re 3e5; Magnus lift with Loth (2008), AIAA J. 46, 801, fitted for Re up to about 2000 (Mars inside;
on Earth above Re 2000 it is used with its Re dependence saturated, FLAGGED; the spin stays below 1 rad/s in this demo, the lift below 1e-5 N);
buoyancy and added mass (C_A 1/2). Not modelled: spin-down torque, Basset force, compressibility (Mach below 0.011). Vacuum: gravity only.

### Bat, robot, controller (`src/grasp/space_pingpong_scene.py`)

* Bat: a flat hard blade (150 mm, wooden colour, no rubber), rigid, of infinite mass, Coulomb friction 0.25 (ESTIMATE); no restitution
  coefficient anywhere: every bat and wall impact is the shell FEM in the frame of the contact point (relative velocity and spin rotated into
  the blade frame, results rotated back, the blade point's velocity added; its rotation during the 0.6 ms contact is neglected).
* Panda: kinematic (perfect tracking of quintic joint trajectories); the handle of the bat is clamped between the fingers along the approach
  axis, the blade normal is the jaw axis. 5-DoF IK (blade face centre and normal).
* Controller: after each impact it predicts the next one with its flight model from the measured ball state, chooses the outgoing velocity
  (vertical part for the 0.30 m rise, by 1-D shooting with the drag, times a gain learnt from the measured apexes; horizontal part back to the
  home point), sets the blade normal along v_out - v_in (mirror law of a frictionless impact) and the blade speed from the restitution measured
  at the last impact.
* Native path (2026-11-16, round m): the 5-DoF IK, the quintic coefficients and limit checks of every candidate, and with `--arm dynamic` in
  orbit the planner's free-base step (base pose predicted from the momentum, IK on the predicted base, generalised-Jacobian loop), the RK4
  step of the free-floating Panda and its momentum run in C++ (`cpp/floating_base`, module `src/robot/_fbase_native`, build with
  `python scripts/build/build_fbase_native.py`). Same algorithms, tolerances and step sizes; `RSIM_FBASE_NATIVE=0` runs the Python
  reference. The 12 s orbit run with the dynamic arm gives the same 27 paddle and 26 wall impacts, the same 54 plans and 455 candidates,
  impact times within 1e-11 s and joints within 5e-10 rad of the Python run (`results/round_m_1116/orbit_compare/`).

## Validation (`validate.py`, `results/validation.json`)

| check | result |
|---|---|
| ITTF T3 B.7 drop 305 mm onto steel, in air, beer pong sigma_y 20.17 MPa | 216.0 mm: outside 240 to 260 mm |
| same, CALIBRATED sigma_y 27.49 MPa | 250.0 mm (e 0.9325; impact 2.380 m/s in air, 2.446 in vacuum; contact 0.60 ms; 33.0 N) |
| mesh dependence at 27.49 MPa (n per cube edge 8 / 10 / 14) | 268 / 250 / 225 mm: the calibration belongs to this mesh |
| cross-check at the beer pong impact (4.36 m/s) | e 0.840 against 0.738 +- 0.029 needed by the beer pong video: disagree |
| restitution against impact speed, Earth, 0.5 / 1 / 2 / 2.5 / 3 / 4 / 5 m/s | 0.976 / 0.976 / 0.958 / 0.925 / 0.885 / 0.846 / 0.795 |
| Earth terminal velocity with Cd(Re) | 8.69 m/s (Re 23 000, Cd 0.463); literature about 8 to 9 m/s |
| free spinning shell, 100 rad/s, 6 ms, no contact | L/L0 = 1 to 1e-15 with the projection; -0.92 (reversed) without |
| rigid flight in vacuum, 1 s | parabola (Moon) and straight line (orbit) to 2e-14 m |
| overpressure 101.3 kPa: hoop stress, model / pR/(2t) | 1.861 / 1.874 MPa (7 % of yield); radial growth 9.8 um / 10.0 um |
| C++ against the Python reference (projection, gas, viscoelasticity on) | velocities within 1e-13 m/s |

## Results (`results/<env>/summary.json`, default run: 12 s, `--video`, timed with `run_timed.py` on an idle machine, 2026-11-14)

| | Earth | Mars | Moon | Orbit |
|---|---|---|---|---|
| ball kept / bat impacts in 12 s | yes / 24 | yes / 15 | yes / 10 | yes / 46 (and 46 wall impacts) |
| rise of the ball centre (after the first 2) | 0.3001 m +- 0.3 mm | 0.30001 m | 0.30001 m | wall at 0.30 m |
| airtime between bat impacts | 0.5002 s | 0.8044 s | 1.2172 s | 0.2541 s (round trip) |
| vacuum value 2 sqrt(2 h / g) | 0.4946 s | 0.8043 s | 1.2172 s | |
| impact speed relative to the bat | 2.50 m/s | 1.52 m/s | 1.01 m/s | 2.40 m/s |
| restitution on the bat (shell FEM) | 0.921 | 0.977 | 0.976 | 0.949 (wall 0.949) |
| loss per bat impact, plastic / viscous | 0.77 / 0.31 mJ | 0 / 0.10 mJ | 0 / 0.05 mJ | 0.33 / 0.28 mJ |
| peak force, contact time, largest edge strain | 35.7 N, 0.59 ms, 0.56 % | 23.8 N, 0.52 ms, 0.29 % | 14.9 N, 0.55 ms, 0.20 % | 34.5 N, 0.58 ms, 0.44 % |
| drag, largest / mean in flight | 1.76 / 0.56 mN (6.5 % of the weight) | 0.027 / 0.010 mN (0.27 %) | 0 | 0 |
| largest Re, Mach | 6437, 0.0068 | 79, 0.0066 | | |
| largest Magnus force, spin | 1.3e-5 N, 1.4 rad/s | 1.1e-7 N, 1.3 rad/s | 0, 0.8 rad/s | 0, 2.5 rad/s |
| ball temperature, E, yield stress | 20 C, 2.32 GPa, 27.5 MPa | -50 C, 2.83 GPa, 33.5 MPa | 20 C, 2.32 GPa, 27.5 MPa | as the Moon |
| sealed air, overpressure | 101.3 kPa, 0 | 78.6 kPa, 78.0 kPa | 101.3 kPa, 101.3 kPa | 101.3 kPa, 101.3 kPa |
| hoop stress pR/(2t) / shell model mean | 0 | 1.44 / 1.43 MPa | 1.87 / 1.86 MPa | 1.87 / 1.86 MPa |
| Panda: largest joint speed / acceleration, fraction of the limits | 0.18 / 0.39 | 0.11 / 0.13 | 0.07 / 0.06 | 0.26 / 0.71 |
| physics real-time factor (idle machine, alone) | 3.45 | 4.25 | 5.99 | 1.50 |

* Airtime scales as sqrt(1/g) for the same rise: Moon / Earth 2.433 (sqrt(9.81 / 1.62) = 2.461), Mars / Earth 1.608 (1.626); the Earth airtime is
  1.1 % longer than in vacuum (the drag slows the descent more than it shortens the climb at the same rise), Mars 0.01 %, Moon exact.
* The drag on Mars is 1.5 % of Earth's at the same rise (largest values), although Cd is 2.5 times higher at its Re of 79: the gas density is
  86 times lower and the speeds are lower.
* The ball is almost elastic on Mars and the Moon (impacts at 1.0 to 1.5 m/s stay below yield, only the viscous loss) and loses more on Earth
  (2.5 m/s, plastic patch); in orbit the 101 kPa overpressure stiffens the shell (e 0.949 at 2.4 m/s against about 0.92 on Earth).
* Physics alone includes the shell impacts (60 to 70 ms each on 4 threads; orbit has 92 of them, 5.5 s of its 8.0 s), the flight, the IK and the
  planning. The videos are rendered afterwards from the saved states.

## Known model limits (FLAGGED)

* The plastic patch of the 600 element mesh is a calibrated stand-in for the real loss of the ball (local buckling, vibration, viscoelasticity
  beyond the constant tan delta); the calibration holds near the 2.4 m/s ITTF speed and is mesh dependent.
* The gas inside has no inertia in the 0.6 ms impact (1.4 % of the mass) and does not spin with the ball.
* Ball temperature constant over a run; no spin-down torque; tan delta of 1 Hz assumed up to 160 kHz; yield stress scaled with E.
* The Panda is kinematic (perfect tracking); the bat is rigid and of infinite mass.

## Bugs found in the original ShellBall bounce (2026-11-14)

* (a) `omega_out` was the change of spin at the impact, not the spin after it (the shell started without spin; the spin was only in the plane's
  velocity), and the inertia used the outer radius (2.7 % high). At the beer pong impact it returned 34.4 rad/s where the ball leaves rolling at
  38 to 39 rad/s. The reduced model (`src/shell/ball_rom.py`) returns the same quantity.
* (b) The BLT element on the warped cube-sphere mesh does not keep the angular momentum of a free spin (13 % lost in 1.15 ms, reversed in 7 ms).
* Both are fixed in the physical bounce (`ShellBall(projection=True, ...)`). The original bounce is kept bitwise for beer pong.

## Beer pong

Not changed. With the corrections off its bounce is bitwise the old one (tested). Physically it should use the gas, the projection and the real
spin, but switching them on changes its fitted yield stress (fitted with the old model to the video), invalidates its reduced model
(`ball_rom_model.npz`, trained on the old bounce) and its paper video; the decision is left to the user. Effect at its impact with its own
yield stress: e 0.748 instead of 0.738, spin after the bounce 39.3 rad/s instead of 34.4.
