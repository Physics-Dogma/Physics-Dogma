# Space ping-pong: research log (2026-11-14)

Every attempt in order, failures included. Ranges are written "A to B". Numbers are from `results/validation.json`, `data/calibration.json`
and the run summaries unless stated otherwise.

## 1. The two ShellBall spin bugs (found, both real)

### (a) "delta spin": the original bounce returns the change of spin, not the spin after the impact

`src/grasp/shell_ball.py::_shell_bounce` starts the shell at rest in the frame that translates with the ball and represents the incoming spin
only by adding `omega_y R` to the table plane's velocity (same slip at the contact point). The shell therefore has no angular momentum at the
start, and `omega_out = L / I` after the separation is the CHANGE of spin, not the spin after it. Evidence: at the beer pong impact
(4.36 m/s normal, 1.26 m/s tangential, 3.55 rad/s spin) the old code returns 34.44 rad/s; the ball leaves rolling, v_t / R = 38.4 rad/s,
and 3.55 + 34.44 = 37.99 rad/s is the rolling value. `beer_pong_scene._table_impact` sets `b.omega = rec["omega_out"]`, so the beer pong ball
flies with 34.4 instead of about 38 to 39 rad/s after the bounce. Second, smaller error: I = 2/3 m R^2 uses the outer radius 20 mm, the mesh
is the mid-surface (19.73 mm): 2.7 % too large. The ROM path (`src/shell/ball_rom.py`) returns the same quantity.

### (b) the BLT element loses angular momentum (and reverses it)

Test: the free shell (no plane) given the exact rigid rotation 100 rad/s (nodal velocities omega x r, nodal rotations omega), C++ engine.
Without any contact the angular momentum must stay constant. Result of the original element: L / L0 = 0.962 after 0.61 ms, 0.453 after
2.45 ms, -0.924 after 6.1 ms (it reverses, a spurious torsion oscillation with a period of about 14 ms); the kinetic energy goes into the
hourglass energy and back. Cause: the cube-sphere quads are warped (their four nodes are not coplanar), and the Belytschko-Lin-Tsay element
without the warping correction is not invariant to a rigid rotation (the module doc says so: "the Belytschko-Wong-Chiang correction is not
included"): a rigid rotation produces hourglass and strain rates, and the element forces carry a net moment, so the angular momentum of the
whole mesh is not conserved. The Python reference engine shows the same numbers to 9 digits, so it is the element, not the C++ port.

Fix (both engines, C++ and the Python reference, option `ShellModel.projection`, default off): the rigid-body projection of Belytschko and
Leviathan (1994, "Projection schemes for one-point quadrature shell elements", CMAME 115, 277), the "full projection" of LS-DYNA. In each
element the nodal velocities (3 translations and 3 rotations per node, local frame, node positions including the warp height) are stripped
of their best-fit rigid motion (6 modes, rotations weighted by the element area so the inner product has one unit) before the strain and
hourglass rates are formed, and the element's nodal forces and moments are projected by the transpose, so they have zero resultant force
and moment. The material spin of the Jaumann update keeps the full velocity. After the fix: L / L0 = 1.000000000 to 1e-15 over 30 ms
(kinetic energy drift +2.4e-4 in 30 ms, below 1e-5 over a 0.6 ms contact). Flat elements are unaffected (their rigid modes give zero rates
already).

New physical bounce (`ShellBall(projection=True, ...)`): the shell starts with its real rigid motion (omega x r, omega), the plane moves
with -v only, and the spin after the impact is the model's inertia tensor (lumped masses plus nodal rotary inertia, deformed) inverted on
the total angular momentum. Check: at the beer pong impact it returns 38.8 rad/s with rolling at 39.1 rad/s; a normal impact at 2 m/s
with 30 rad/s spin ends rolling at 13.2 rad/s (thin shell theory 0.4 x 30 = 12 rad/s, the deformed contact radius makes the difference).

Beer pong is not changed: without `projection`, `gas` and `prony` the original bounce runs bitwise as before (tested:
`e = 0.7381898623599692`, `omega_out = 34.43897691223621`, identical to `ball_fit.json`). The default of `examples/c_beer_pong` was NOT changed
(see the README, "Beer pong").

## 2. Internal gas

* Model: uniform pressure control volume (as LS-DYNA `*AIRBAG_SIMPLE_PRESSURE_VOLUME`), ideal gas, p = p0 (V0 / V)^gamma, V the volume enclosed
  by the triangulated mid-surface (two triangles per quad) minus a constant offset (mid-surface volume of the faceted mesh minus the true
  cavity 4/3 pi (R - t)^3, so the gas volume of the undeformed ball is the cavity). Nodal load (p - p_amb) dV/dx: the exact gradient, so the
  load is conservative and has zero resultant force and moment. Computed every explicit step (a lagged follower load would add energy on the
  21 kHz breathing mode). C++ and Python.
* Adiabatic during the impact (gamma 1.4): thermal diffusion time of the air over the ball radius R^2 / alpha = 0.02^2 / 2.2e-5 = 18 s, the
  thermal boundary layer in 0.6 ms is sqrt(alpha t) = 0.1 mm, against 20 mm.
* Static preload: the ball is sealed at 1 atm and 20 C (ASSUMED room temperature); in the environment its gas is at p = 101 325 (T / 293.15)
  / s^3 (s: thermal strain of ABS). The inflated equilibrium is found by dynamic relaxation (mass damping 4e4 1/s, plane at rest, isothermal
  gas, 550 steps), then the damping is switched off and the gas is adiabatic about that state. The state is cached per ball.
* Checks: Moon / orbit (101.3 kPa overpressure): mean membrane stress 1.861 MPa (1.806 to 1.954 over the elements) against pR/(2t) = 1.874 MPa
  (R_mid 19.73 mm, t 0.533 mm), radial growth 9.82 um against the membrane-sphere value 9.97 um. Mars (78.0 kPa at 223 K): 1.434 MPa against
  1.443 MPa. Below 7 % of the yield stress: elastic. Earth: no overpressure, no preload.
* Effect on the impact (2.45 m/s, rigid plane): Earth air inside at 0 gauge changes nothing measurable (rebound 22.70 vs 22.69 cm in the first
  version without viscoelasticity); at the same 2.45 m/s impact 101 kPa overpressure gives e = 0.947 against about 0.93 without (the pressurised shell flattens less: less plastic work).
  The gas pressure rises by only 30 Pa during the impact (the cavity changes by 0.03 %): the stiffening comes from the membrane prestress, not
  from compressing the gas.
* Gas mass 37.2 mg (1.4 % of the ball): included in the flight (it moves with the ball); not in the shell during the 0.6 ms impact (the gas
  sound crossing time is 0.12 ms, it moves nearly rigidly with the ball; FLAGGED as neglected inertia in the impact); its spin-up (Ekman time
  about 0.7 s) and rotational inertia (0.8 % of the shell's) are not modelled (FLAGGED).

## 3. Viscoelasticity (added after the first demo runs; not asked for, needed)

First runs with plasticity as the only loss gave e = 0.994 at the 1.0 m/s impacts on the Moon and the 1.5 m/s on Mars: below yield the shell
was almost lossless (only the ringing left in the shell). Real ABS loses energy at every amplitude: tan delta about 0.02 in the glassy state.
Added a generalized Maxwell (Prony series) material in parallel with the J2 elastic-plastic stress (C++ and Python, `ShellModel.set_prony`):
branch stresses rotated with the element frame like the stresses, exact exponential update for a constant strain rate, viscous dissipation
accumulated (`energies()["viscous"]`), the stable time step reduced by the instantaneous modulus. Transverse shear and hourglass stay elastic.
Parameters: one branch per decade, tau = 1e-2 to 1e-6 s (16 Hz to 160 kHz), g = 2 ln(10) / pi tan delta each (constant loss factor, Ferry's
approximation E'' = pi/2 H), tan delta from the same DMA run at the ball temperature (0.0193 at 20 C, 0.0173 at -50 C); long-term modulus
= the 1 Hz storage modulus. ASSUMPTION (FLAGGED): the 1 Hz tan delta holds up to 160 kHz (no frequency sweep or time-temperature shift data of
this ABS was found). A ball sealed long ago is in the relaxed equilibrium (all branch stresses zero): the preload is relaxed without the
branches, then they are switched on with zero stress (exact; a first try that relaxed with the branches on needed 70 000 steps for the
10 ms branch).
Result (Earth, 20 C, rigid plane): e = 0.976 at 0.5 to 1.5 m/s (0.995 without), 0.958 at 2 m/s, 0.925 at 2.5 m/s, 0.885 at 3 m/s, 0.846 at 4 m/s,
0.795 at 5 m/s. C++ matches the Python reference to 1e-13 (velocities) with all three additions on.

## 4. Material against temperature

* E(T): the storage modulus of a published DMA run of ABS (J. A. Jansen, The Madison Group, "An Introduction to Dynamic Mechanical Analysis",
  SPE webinar 13 June 2019, slide 40, TA Q800, 2 C/min, -50 to 120 C, Tg 104.6 C), digitized from the slide (`data/abs_dma_madison.json`,
  `data/madison_abs_dma_slide40.png`; the frame is the axis box, one pixel 7.9 MPa). E'(23 C) = 2301 MPa (the ISO 527 value used before, 2.3 GPa,
  agrees), E'(-50 C) = 2831 MPa, E'(20 C) = 2321 MPa. The ball uses E = 2.3 GPa x E'(T) / E'(23 C). No value outside -50 to 100 C is used (the
  function raises).
* First attempt: Mars ball at 210 K (the mean near-surface air temperature). Rejected: -63 C is 13 K below the lowest measured temperature of the
  DMA; extrapolation not allowed. A search for ABS DMA or tensile data below -50 C found only a ResearchGate snippet (3.6 +- 1.0 GPa at -100 C,
  source not readable) and room or cryogenic (77 K) points. Chosen instead: Mars ball and air at 223 K (-50 C), a daytime near-surface value,
  the lowest temperature of the data.
* Yield stress: scaled with E(T) (ASSUMPTION, FLAGGED: constant yield strain, Brown 1971, Mater. Sci. Eng. 8, 69). Mars: x 1.22.
* Thermal contraction of ABS (CTE 9.0e-5 1/K, middle of 72e-6 to 108e-6, Engineering ToolBox): at 223 K the ball is 39.75 mm, the cavity 1.9 %
  smaller, which raises the gas pressure by 1.9 %.
* Moon and orbit: the ball at 20 C as a stated scenario (a habitat-conditioned ball played in the shade). Radiative cooling to a 3 K sky
  (emissivity 0.9 ASSUMED, cp 1400 J/(kg K)) is 0.50 K/s at the start: about 6 K over the 12 s run, which changes E by about 1 % and p by 2 %
  (not modelled, FLAGGED). A sunlit or regolith-facing ball would be a different scenario (its equilibrium temperature depends on absorptivity
  and view factors that are not known for a white ABS ball).

## 5. Aerodynamics

* Drag Cd(Re): Clift and Gauvin (1970) in Clift, Grace and Weber (1978), valid below Re 3e5 (raises above). Earth flight Re up to 6400 (2.4 m/s),
  Mars up to 120. Earth terminal velocity 8.69 m/s (Re 23 000, Cd 0.463), literature about 8 to 9 m/s.
* Magnus: Loth (2008), fitted for Re up to about 2000 and spin parameter up to about 10. Mars is inside. Earth is above Re 2000 during most of the
  flight; there the correlation is used with its Re dependence saturated (it is flat in Re above 300); FLAGGED. In this demo the spin stays below
  1 rad/s (the impacts are almost normal), so the Magnus force is below 1e-5 N everywhere and the choice does not matter here.
* Buoyancy and added mass (C_A = 1/2) included: on Earth buoyancy is 1.5 % of the weight and nearly cancels the weight of the gas inside.
* Mach number below 0.011 everywhere (Mars sound speed 237 m/s, gamma 1.31 for CO2 near 250 K); not modelled.
* Mars density: ideal gas 600 Pa, 223 K, M 43.34 g/mol gives 0.0140 kg/m^3; the NASA fact sheet's "about 0.020" is inconsistent with its own
  636 Pa and 210 K (0.016); the consistent value is used.
* Not modelled (FLAGGED): aerodynamic spin-down torque (laminar rotating-sphere estimate 1 to 2 % of the spin per second on Earth), Basset
  history force (density ratio above 60, Re above 10), unsteady wake effects.

## 6. ITTF validation, then calibration

* ITTF T3 B.7: dropped from 305 mm (ball bottom) onto a steel block (rigid plane), rebound 240 to 260 mm. The drop is simulated in air (drag on
  the way down: impact 2.380 m/s instead of 2.446 m/s in vacuum, and on the way up), so the band needs e = 0.932, not sqrt(250/305) = 0.905.
* With the yield stress of beer pong (20.17 MPa, fitted to the video's rebound apex at a 4.4 m/s impact) and the new model: rebound 216.0 mm.
  FAILS (22.9 cm with the old model in vacuum, as the beer pong README already said).
* Physical reason: the model's loss is mostly rate-independent J2 plasticity of the contact patch, which grows steeply with the impact speed
  (e = 0.976 at 1.5 m/s, 0.795 at 5 m/s), and its single parameter cannot match both the video's e = 0.738 +- 0.029 at 4.4 m/s and the ITTF's
  0.932 at 2.4 m/s. Real ping-pong balls lose energy by viscoelasticity and by vibration and local buckling of the shell; the plastic patch of
  this 600 element mesh is a calibrated surrogate of those, and it is mesh dependent (below).
* CALIBRATION (FLAGGED): sigma_y fitted to the middle of the ITTF band, 250 mm, with the complete model (projection, gas, viscoelasticity, air):
  **sigma_y = 27.49 MPa** (bulk ABS yield about 43 MPa): rebound 250.0 mm, e 0.9325, contact 0.60 ms, peak force 33.0 N, largest edge strain
  0.51 %, loss 0.55 mJ plastic + 0.28 mJ viscous. First calibration (before the viscoelasticity): 26.71 MPa. The ITTF drop speed is the demo's
  impact speed on Earth (2.36 m/s), so the calibration is used where it was made.
* Cross-check at the beer pong impact (4.36 m/s): the calibrated ball gives e = 0.840, the video needs 0.738 +- 0.029: the two data sets
  disagree by 3.5 standard deviations of the video estimate. Not resolved (the video's apex is from an image-plane track with two scales that
  differ by 15 %). Beer pong keeps its own fit.
* Mesh dependence of the calibrated ball at the ITTF drop (n elements per cube edge): n = 8: 268 mm, n = 10 (used): 250 mm, n = 14: 225 mm.
  The calibration belongs to the 600 element mesh (as the beer pong fit).

## 7. Controller and scene

* First mount: blade normal along the hand's approach axis. The stills showed the blade on the hand's side: in `PandaArm.fk` the approach axis
  is the first column, not the third. With the approach axis vertical the Panda needs joint 6 beyond its range (IK ends on the limits).
  Second mount (kept): a bat, the flat handle clamped between the fingers along the approach axis, the blade plane containing it, blade normal =
  the jaw axis (column 1); blade centre 0.255 m from the flange. IK: 5-DoF (face position and normal; the spin of the bat about its normal is
  free), damped Newton, the 2-D null space pulled towards a natural posture; home face centre (0.55, 0, 0.35) m, joint margin 1.12 rad.
* First IK used the arm's damped-LS solver with random restarts: 19 000 IK steps per 3 s, physics RTF 0.79. The Newton IK seeded from the
  planned trajectory made it 3.1.
* First apex feedback (gain on v_z from the measured rise) together with the measured restitution: the two corrected the same error twice and
  the Moon and Mars apex cycled between 0.25 and 0.36 m. Kept: the gain learns only the model error (measured rise against the rise the
  vertical model gives for the measured outgoing v_z): the apex settles at 0.300 m after two bounces in every environment.
* Orbit: g = 0, so a single paddle cannot return the ball to itself. Chosen: one Panda and a fixed rigid wall (part of the station) at the
  apex height above the hit point. Reasons: the wall impact is the same rigid-plane impact on the same shell model as the paddle and the ITTF
  steel block (no second controlled body whose errors would mix in), and the geometry and the panels compare one to one with the other
  environments. The outgoing speed is sqrt(2 g_Earth apex) = 2.43 m/s towards the wall.
* Paddle: rigid, flat, infinite mass, no rubber, Coulomb friction 0.25 (ESTIMATE). No restitution coefficient anywhere: every impact
  (paddle and wall) is computed on the shell FEM.

## 8. Timed runs (three chains; only the third is reported)

* Chain 1 (results kept in `results/run1_shell_1thread_2026-11-14/`): physics 1.64x Earth, 2.08x Mars, 6.00x Moon, 1.48x orbit. The Earth value
  was below the 2.7x of the untimed tests: `space_pingpong.py` sets OMP_NUM_THREADS=1 and the new physical bounce bypassed the wrapper that sets
  the shell engine's 4 threads (0.19 s per impact instead of 0.06 s). Fixed (the thread count does not change the results: same apex and
  airtime to all printed digits). Also the vertical shooting for the apex (the same answer every bounce) was cached.
* Chain 2 (results kept in `results/run2_limit_check_artifact_2026-11-14/`): Earth 3.48x, Mars 4.25x, Moon 6.05x, orbit 1.48x. Its orbit summary
  reported joint speeds 19.8 times the Franka limit. Cause: a bookkeeping error of the limit check, not of the motion: at a replan the running
  quintic segment was dropped from the history, so sampling slightly past times inside a frame evaluated an older polynomial beyond its end
  (the executed joints, finite differences of the saved states, stayed below 0.34 of the speed limits). Fixed (the running segment is kept,
  truncated at the replan). With the correct check the first orbit move still needed 1.25 times the acceleration limit: the ball was released
  at the wall at 2.43 m/s, so the arm had 0.124 s from rest to the impact. Changed: the ball is pushed off the wall at 1.2 m/s (first impact
  after 0.25 s, as the Earth drop) and the controller raises the outgoing speed by at most a factor 1.4 per hit up to 2.43 m/s.
* Chain 3: the reported runs (README).
