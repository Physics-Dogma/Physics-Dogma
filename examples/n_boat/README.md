# Boat on waves: the WAM-V 16 USV at sea (default) and the Wigley validation case

**Default (user, 2026-11-23): a real vessel with a public model.** The WAM-V 16 unmanned surface vehicle (Marine Advanced
Robotics; the vessel of the Maritime RobotX Challenge and of the Virtual RobotX simulator, VRX) at full scale runs a short
autonomous mission in an irregular, multi-directional wind sea: transit in head seas, a turn to port, a leg in beam seas,
another turn, a leg in following seas, then station keeping with the bow into the waves. Its reduced model runs faster than
real time. The engine validation stays with the Wigley III model (lower half of this file); the WAM-V adds its own checks
against published data and LBM runs. All numbers, sources and failed attempts: [research.md](research.md) (sections W1 to W14
for the WAM-V, P1 to P8 for its propellers and motors).

## The vessel (sources: [assets/wamv/SOURCE.md](assets/wamv/SOURCE.md))

* Geometry: the VRX hull mesh (osrf/vrx, Apache 2.0, unmodified), drawn with its albedo texture together with the VRX engine
  and propeller meshes. The two inflatable demihulls are sliced at 238 stations and a circle fitted to each section: tubes of
  0.43 m diameter on 2.05 m centres, keel level from x = -1.33 to +1.30 m, bow rising.
* Mass 180 kg, inertia diag(120, 393, 446) kg m^2 (VRX; the mass also in Sarda et al. 2016). Centre of gravity 0.69 m above
  the keel from the component weights of the RobotX WAM-V manual plus the VRX engines; trimmed level (LCG over LCB).
* Hydrostatics (sea water): draft 9.9 cm, displacement 0.176 m^3, water line 4.11 m, water plane 2.78 m^2, GM_T 16.2 m,
  GM_L 19.5 m, wetted surface 3.25 m^2.
* Propulsion: two fixed stern thrusters, differential thrust, no rudder. Each is a 12 V DC trolling motor driving the VRX
  propeller (three blades, D 0.464 m, P/D 1.36 at 0.7 R, A_E/A_0 0.44, measured on the mesh); the shaft speed is a state; the
  propeller's four-quadrant open-water characteristics come from blade element momentum theory (BEMT, checked against the
  Wageningen B-series to 6 %); the motor constants from the curvature of the measured bollard pull (Sarda et al. 2016,
  Table 2: 254 N for both motors at 100 %, -102 N at -100 %), which the model reproduces at zero speed. At speed the thrust
  falls (one thruster at 100 %: 127 N at rest, 92 N at 0.8 m/s, 71 N at 1.6 m/s) while the motor speeds up (131 to 189 rpm).
  `src/marine/propeller.py` (shared with the BlueROV2), `wamv_propeller.py`. VRX (Bingham et al. 2019) fits Table 2 with a
  logistic function but applies it to each thruster, i.e. twice the measured thrust.

## Sea

A fetch-limited wind sea from the JONSWAP growth laws (wind 8 m/s over 10 km): Hs 0.41 m, Tp 2.69 s (peak wavelength 11 m),
WMO sea state 2 at its upper end, the conditions this 120 N-thrust craft is operated in. JONSWAP spectrum (gamma 3.3) with
cos-2s spreading (s = 10), 120 components with random phases (fixed seed), waves from +x (head seas on the first leg), deep
water.

## Model (`src/marine/wamv_rom.py`, `src/marine/wamv.py`)

* Seakeeping: the 6-DoF Cummins equation of `src/marine/reduced.py` with the vessel's own Capytaine coefficients: both
  demihulls in one body (their hydrodynamic interaction included), 6412 panels and a 1600-panel lid, 120 frequencies
  (`capytaine_wamv.py`); frequencies up to 8.8 rad/s (above, the irregular frequencies of the demihulls); retardation kernels
  over 25 s with a Gaussian lag window (passive) and the instantaneous memory term taken implicitly (W5: the gap between the
  demihulls has sharp potential-flow resonances that made the explicit model unstable in roll).
* Restoring and Froude-Krylov force: body-nonlinear over 2 x 48 strips of the round demihulls under the local incident
  wave (the thin tubes leave the water in the steeper waves), linear diffraction; surge, sway, yaw from the linear excitation.
* Manoeuvring: surge resistance per demihull at its own speed, re-derived from the measured acceleration tests with the
  thrust at speed: R = 23.95 u + 44.63 u|u| N (Sarda et al. 2016 fitted 51.3 u + 72.4 u|u| with the bollard thrust at every
  speed, which lumps the thrust loss into the drag; research.md P4); lateral force and yaw moment per demihull: Clarke's linear
  derivatives and the cross-flow drag with the 2-D drag coefficient **identified from LBM spin runs** (C_D = 1.06, Richardson
  extrapolation over three lattices; Hoerner's ship-section data give 0.65); the underwater legs of the VRX engines (strut and
  pod, 0.079 m^2 each below the water line) as low-aspect-ratio lifting surfaces, lateral force
  -1/2 rho A (C_1 v_s |u_s| + C_DC v_s |v_s|) at the leg's own inflow, with C_1 = 0.41 and C_DC = 1.08 **identified from LBM
  captive runs of the hull with the legs** (spin, spin with surge, sway, oblique tow, circular motion, combined drift and yaw;
  research.md W10 to W12). The textbook values of the first version (Fujii's lift slope 3.56, flat plate 1.1) over-predicted
  the legs' yaw moment 1.6 to 2.7 times.
* Autopilot: line-of-sight waypoint guidance, PI speed and PD heading control, control allocation of surge force and yaw
  moment to the two thrusts within their measured limits (`wamv_mission.py`).
* Not modelled: wave drift forces, the radiated waves and wake on the drawn surface, the forward-speed corrections of the
  radiation (the strip-theory terms of reduced.py went unstable in following seas, W5), the WAM-V's articulated suspension
  (rigid vessel), the propellers' side force and thrust change in oblique inflow, wake fraction and thrust deduction (0).

## Validation of the WAM-V model

| What | Checked against | Result |
|---|---|---|
| hull geometry and mass | builder's drafts (RobotX spec 2022, "estimated") | 154 kg: 8.97 cm (spec 8.9 cm); 374 kg: 16.0 cm (spec 16.5 cm), sea water |
| panel mesh | 2812 against 6412 panels | heave added mass, damping and excitation within 1 to 20 % between the meshes below 6 rad/s (the larger differences where the values are small or at the gap resonances); mesh volume 1.2 % below the hydrostatics |
| hull cross-flow drag (identification) | LBM spin at 0.37 rad/s, bare demihulls, full scale, dx 25 / 20 / 15 mm | yaw moment -95.8 / -104.2 / -110.6 N m, order 2.1, extrapolated -118.3 N m (GCI 8.7 %) -> C_D = 1.06 |
| cross-flow model in sway (not used to fit) | LBM pure sway 0.4 m/s, dx 20 mm | -53.3 N (std of the record 51 N) against -53.2 N from the model with C_D of the same lattice |
| engine legs (identification) | LBM, hull with the VRX engine legs, 7 captive runs at dx 20 mm (u 0 to 1 m/s, 8 to 90 deg at the legs), each leg's force integrated separately | C_1 0.41 +- 0.03, C_DC 1.08 +- 0.02 (textbook 3.56, 1.1); fitted to 4 runs, the other 3 predicted within 1 to 14 %; the legs alone give the same force (the hull does not straighten the flow at the legs) |
| engine legs, grid | spin and oblique tow at dx 25 / 20 / 15 mm | legs' force +2 % / +7 % (spin), oblique tow order 3.5, finest +15 % above 20 mm: effect on the trials 0.005 rad/s at most |
| whole model against the LBM with legs | yaw moment of the 7 runs | identified: within 1 to 5 % at speed, 5 to 11 % in the spin; textbook: 1.6 to 2.7 times too large. Side force at speed 23 to 36 N short: the hull's lift (LBM 3 to 4.5 times Clarke's, not grid-converged, not used) |
| propeller method (BEMT) | Wageningen B-series regression, 9 members | K_T, K_Q within 5.9 and 6.5 % (rms, of the bollard values) over the first quadrant; corrections calibrated there once (research.md P2) |
| propeller and motor at zero speed | Sarda Table 2 (bollard pull against command) | reproduced exactly (the command -> voltage map); the 12 V motor's constants from the table's curvature give 11.8 V at full command and 32 A at the bollard |
| speed, 100 % | sea trials (Sarda Fig. 6) | 1.55 against 1.54 m/s (before and after the propeller model; VRX 1.0: 2.26 m/s) |
| speed, 70 % | sea trials | 1.24 against 1.12 m/s (+11 %: Table 2 and the drag fit of the same paper disagree; VRX 1.0: 1.80) |
| spin on the spot, -100 / +100 % | sea trials (Fig. 7) | yaw rate 0.218 rad/s (bollard model 0.234; trial 0.37; without the engine legs 0.345; VRX 1.0: 0.88); surge 0.68 m/s (bollard model 0.72; trial 0.18) |
| zig-zag 100 / 0 %, 7 s per side | sea trials (Fig. 8) | yaw-rate peaks 0.123 rad/s (bollard model 0.158; trial 0.145; without the legs 0.200; VRX 1.0: 0.62); 0.144 if the drive at 0 % brakes the motor instead of letting it coast |
| heave, pitch in waves | frequency-domain RAOs of the same coefficients | zero-speed head seas: heave std 0.085 m (linear) and 0.088 m (nonlinear) against 0.087 m from the RAOs |

Which vessel the trial comparison is for: the trial vessel of Sarda et al. carried two 120 N trolling motors on azimuthing
mounts, smaller under water than the VRX engine legs drawn and simulated here. The model is the VRX vessel, so the trials are
not a like-for-like check of it. The LBM shows the difference: at the trial's measured spin state (0.18 m/s, 0.37 rad/s) the
VRX legs and hull need 306 N m, the bare hull 110 N m, and the measured thrusts give 183 N m; so the VRX vessel cannot spin
that fast, and the trial boat's motors took about a third of the VRX legs' moment. With the identified legs the zig-zag peak
matches (+9 %), the spin closes from -56 % to -37 %. Most of the remaining spin gap comes from the surge in the spin
(0.72 m/s against 0.18). With the surge held at 0.18 m/s the model spins at 0.295 rad/s with the VRX legs and 0.411 without,
bracketing the trial. The LBM surge force at that state is about zero, while the bollard thrusts give 76 N forward. With the
propeller model (research.md P5) the thrusts at that state are +103 N (forward propeller, advancing at 0.56 m/s) and -48 N
(reversed one): still 55 N net against 6 N of resistance, so the thrust at speed and in reverse explains only a small part of
the surge (0.72 to 0.68 m/s). Probable cause of the rest: the oblique inflow at the propellers (0.96 m/s across each disc in the
trial's spin, more than the axial advance), and the trial boat's own propellers and drives (unknown; the VRX propeller stands
in).

## What is drawn (`src/marine/ocean_render.py`)

The VRX meshes with their textures, posed by the simulated pose; each VRX propeller is its own part, turned about its shaft by
the simulated shaft angle (at the WAM-V's 0 to 210 rpm the blades move less than 21 deg during a 1/60 s exposure and pass at
most 10.5 times a second, below the 15 Hz Nyquist rate of 30 fps: drawn sharp at their angle, as a camera records them; they are
0.3 m under the opaque sea surface and show only when the stern lifts; the status panel of video_detailed.mp4 gives both
shaft speeds and thrusts); the sea is the simulated incident sea itself (the same 120
components, evaluated per vertex on the GPU over a polar grid around the camera, the components shorter than about 6 grid
cells faded out where the grid is coarse), shaded with Fresnel sky reflection, deep-water colour, sun glitter from the
unresolved slopes (Cox & Munk 1954) and aerial perspective to the horizon; sky gradient, sun, the boat's shadow on the water.
No radiated or diffracted waves and no wake (the model computes none on the surface); the panel says so. The camera follows
the boat and orbits it slowly (no cuts), 1x playback.

## Run (WAM-V)

```bash
python examples/n_boat/boat.py                       # mission, reduced model, headless -> results/wamv_mission/ (summary.json, log.npz)
python examples/n_boat/boat.py --video               # + states/, clips/, video_clean.mp4, video_detailed.mp4 (120 s, 1x)
python examples/n_boat/boat.py --clips-only          # steps 2 and 3 from the saved states
python examples/n_boat/boat.py --interactive         # live window, real time (W/S speed, A/D heading, C mission, Space, Esc); not tested (no display)
python examples/n_boat/boat.py --calm | --no-struts  # calm water; without the engine legs
python examples/n_boat/wamv_geometry.py              # sections and hydrostatics from the VRX mesh -> results/wamv/geometry.json
/home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_wamv.py --nx 200 --nth 16 --nomega 120 --omin 0.2 --omax 14 --tag _nx200
python examples/n_boat/captive_wamv.py spin --r 0.37 --dx 0.015    # LBM captive runs, bare hull (spin, sway)
python examples/n_boat/captive_wamv.py sway --v 0.4 --dx 0.02
python examples/n_boat/captive_wamv.py spin --r 0.37 --dx 0.02 --legs                       # with the two VRX engine legs
python examples/n_boat/captive_wamv.py tow --u 1.0 --v 0.14 --dx 0.02 --legs --duration 9 --ramp 1.5 --t-avg 4.5 9 --gamma 20
python examples/n_boat/captive_wamv.py cmt --u 1.0 --r 0.15 --dx 0.02 --legs --duration 9 --ramp 1.5 --t-avg 4.5 9 --gamma 20
python examples/n_boat/captive_wamv.py tow --u 1.0 --v 0.14 --dx 0.02 --legs --no-hull ...   # the legs alone (open water)
bash examples/n_boat/results/wamv/logs/queue_legs.sh  # every run of research.md W11, one after the other
python examples/n_boat/identify_wamv.py              # -> results/wamv/coefficients.json (hull derivatives, C_D, leg model)
python examples/n_boat/wamv_propeller.py             # -> results/wamv/propulsion.json, propeller.png (BEMT, motor, resistance)
python examples/n_boat/validate_wamv.py all          # -> results/wamv/validation.json, trials.png
```

## Speed (WAM-V)

Timing of record (2026-11-23, idle machine: 1-minute load 0.43 and GPU 0 % just before the start, no other GPU process; checked
outside the run, the load in `machine_state.json` includes the run's own set-up): **23.3x real time**, the default 120 s mission
(irregular sea, reduced model, no drawing) in 5.16 s of physics (`boat.py --case timing_wamv`, `results/timing_wamv/summary.json`). Re-timed after the LBM-identified leg coefficients (same day, idle machine, load 0.46, GPU 0 %): 23.2x, 5.17 s (`--case timing_wamv_legs`).
Earlier rough numbers on the loaded machine: about 12 to 21x real time on one CPU thread (Python; OMP_NUM_THREADS=1, multithreaded BLAS on these small
arrays is several times slower on a loaded machine). The default is real time. LBM captive runs at full scale: dx 25 mm,
5.0 M cells, 8 s in 4 min; dx 20 mm, 9.8 M cells, 9 min; dx 15 mm, 23 M cells, 23 min (shared machine). With the legs, on the
idle GPU (rough): spin at dx 20 mm 4 min, runs at 1 m/s (18 to 25 M cells, 9 s) 6 to 8 min, oblique tow at dx 15 mm (42 M
cells) 17 min.

Propeller model (2026-11-23, rough, idle machine: load 0.1 to 1.3, GPU 0 %, same command): before 23.2x, after 23.6x (5.09 s of
physics); the two motors cost about 3 us per step. Not a timing of record.

The timing of record above (23.3x) was measured with the textbook leg model. The identified legs change only the coefficients
of the same few lines of the manoeuvring force (no new computation), so it is not re-measured here.

---

# Validation case: Wigley III model (the engine's validation; `--vessel wigley`)

A 1 m self-propelled model boat sails through an irregular, multi-directional sea, turns from head seas towards beam seas and
rolls. By default a reduced model runs it far faster than real time: Cummins seakeeping with Capytaine (panel method)
coefficients, MMG manoeuvring terms identified from lattice Boltzmann (LBM) captive runs, Ikeda's viscous roll damping, the
Gerritsma-Beukelman added resistance in waves. `--full` runs the reference: the water from the project's own free-surface LBM
engine (`src/lbm`, D3Q19, TRT, Smagorinsky LES, mass-tracking free surface, Warp GPU), the boat a 6-DoF rigid body coupled two
ways with the water, in a piston-wavemaker basin (regular waves) or in a boat-following window (`--window`). No robot arm in this
example (user, 2026-11-22: a sailing simulation).

Sea (default, user 2026-11-23): JONSWAP spectrum (gamma 3.3) with cos-2s spreading (s = 10), 120 components with random phases
(fixed seed), a full-scale sea of Hs 2.5 m, Tp 8.5 s Froude-scaled 1:100 to the model: Hs 25 mm, Tp 0.85 s, mean direction +x
(head seas at the start). `--sea regular` gives the single wave of the first session (lambda 1.25 m, H 40 mm).

Validation (all numbers, sources and failed attempts: [research.md](research.md)):

| Stage | What | Checked against | Result |
|---|---|---|---|
| 1 | numerical wave tank: piston (Biesel), forcing-zone absorbing layer (Peric & Abdel-Maksoud) | linear and Stokes theory, reflection by Goda & Suzuki and Mansard & Funke | dx 5 mm: H -0.3 %, wavelength -0.7 to -1.3 %, K_R 0.5 % |
| 2 | floating box of Jung, Chang & Jo (2006), hinged roll and free heave | experiment, Capytaine | roll period 0.915 s (exp. 0.926 s); roll damping 40 % low; roll RAO within the scatter off resonance, 17 to 25 % high at resonance |
| 3 | Wigley III hull (Journee 1992) scaled to 1 m, free in heave and pitch, head waves | Journee's experiments, Capytaine | heave within 10 %, pitch 7 to 20 % low |
| 4 | wall-stress wall model (Spalding's law) | log law in a channel, Wigley resistance | first-cell velocity +4.7 %; friction -27 %, pressure resistance 7 times too high (staircase bow) |
| 5 | self-propelled boat: actuator-disk propeller, MMG rudder, autopilots | no free-running data for this hull | basin run 8.9 s at 0.005x |
| ROM roll | roll decay of the free boat (6 DoF) | LBM at dx 6.25 mm (not used to build the model) | period 0.622 s against 0.624 s (the LBM at 12.5 mm is 9 % short: it under-resolves the roll, research.md R1); damping 45 % above the LBM's, whose damping is not converged |
| ROM seakeeping | heave, pitch, added resistance at Fn 0.2 | Journee 1992 Table 8-III | at lambda/L 1.25 (the boat's case) heave +30 %, pitch -5 %; over 0.75 to 2.0 heave -76 to +42 %, pitch -21 to +103 % (zero-speed panel coefficients with strip-theory speed terms); added resistance within the measured scatter at lambda/L 0.75, 1.25 and 2.0, 38 % low at 1.0 and 26 to 42 % low at 1.5 |
| ROM speed | the LBM basin run replayed with its thrust and rudder | LBM | speed within 0.04 m/s rms (before: 0.28 m/s), track 0.11 m rms |
| ROM turn | calm-water turn, rudder 30 deg | LBM window run (not used to build the model) | heading after 8 s of rudder 207 deg against 201 deg; established turn rate 4.8 against 7.9 deg/s (r' 29 % low; the LBM first yawed the wrong way for 3.5 s, and its yaw is noisy at dx 12.5 mm) |
| window | boat-following LBM window | full basin, same scenario | heave and pitch within 4 and 17 % once normalised by the local wave amplitude (the window's wave is 0.86 of the target, the basin's 1.15 to 1.3) |

### Run (Wigley case)

```bash
python examples/n_boat/boat.py --vessel wigley                  # reduced model, irregular sea, headless -> results/wigley_rom/ (summary.json, log.npz)
python examples/n_boat/boat.py --vessel wigley --video          # + states/, clips/, video_clean.mp4, video_detailed.mp4
python examples/n_boat/boat.py --vessel wigley --sea regular    # the single regular wave instead
python examples/n_boat/boat.py --vessel wigley --interactive    # live window in real time: W/S speed, A/D rudder (manual), C autopilot, T fast, Space, Esc
python examples/n_boat/boat.py --vessel wigley --full --video   # the LBM reference in the basin (regular waves; results/wigley_lbm/; about 30 min on the shared GPU)
python examples/n_boat/boat.py --vessel wigley --full --window --sea regular --duration 8.85 --case sail_window   # LBM in a boat-following window
python examples/n_boat/boat.py --vessel wigley --full --window --window-size 4 4 --amplitude 0 --t-turn 4 --turn-heading 330 --duration 12 --case turn_window_calm
python examples/n_boat/boat.py --vessel wigley --clips-only [--full]   # steps 2 and 3 again from the saved states (drawing changes)
python examples/n_boat/captive.py roll|tow|yaw [--prop T --rudder deg] [--roll-mode free --dx 0.00625]   # LBM runs for the reduced model
python examples/n_boat/identify.py              # -> results/rom/coefficients.json
python examples/n_boat/rom_validate.py all      # reduced model against LBM runs not used to identify it, and Journee
```

Studies of the second session (each writes into `examples/n_boat/results/`):

```bash
/home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_roll.py hull --nx 25 50 100 160 --nz 5 10 20 32   # mesh convergence, lid
/home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_roll.py section --nz 16 --tag wide --omegas ...    # 2-D midship section
/home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_roll.py strips                                     # sectional heave coefficients
/home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_boat.py --kg 0.5 --depth 0.5                      # -> boat_kg0.5_h0.5_v2.json
python examples/n_boat/roll_section.py --dx 0.0015625 --roll0 5    # 2-D LBM roll decay of the midship section
python examples/n_boat/parametric_roll.py [lbm|hill]                # GM in waves, Mathieu / Hill stability
python examples/n_boat/ikeda_roll.py                                # Ikeda's roll damping components
python examples/n_boat/window_check.py --U 0.6                      # the window without a boat
```

The first-session validation scripts (wave_tank, standing_wave, buoyancy_check, floating_box, analyze_rao, wigley, channel_wm,
resistance, capytaine_box) are unchanged; see research.md.

### Model (Wigley case)

* Reduced model (`src/marine/reduced.py`): 6-DoF Cummins equation, radiation kernels from Capytaine (converged mesh, 4 000
  panels with an interior lid, 57 frequencies 2 to 30 rad/s) as state-space systems; forward-speed terms of Salvesen, Tuck &
  Faltinsen (1970) in heave and pitch; wave excitation summed over the sea's components at their relative headings and encounter
  frequencies; linear hydrostatics (irregular sea) or body-nonlinear hydrostatics and Froude-Krylov force over the instantaneous
  wetted hull (regular waves, `src/marine/hydro_nl.py`); viscous roll damping by Ikeda's components (friction, eddy, hull lift);
  MMG manoeuvring: hull resistance, linear and cubic sway and yaw derivatives, thrust deduction, rudder with flow straightening
  and hull-rudder interaction, all from LBM captive runs (`identify.py`, each with its source in coefficients.json); added
  resistance in waves (Gerritsma & Beukelman 1972) with the model's own motions (`src/marine/added_resistance.py`).
* LBM water: the engine as in the fluid example; opt-in wall-stress wall model; waves from a piston (Biesel) with absorbing
  layers, or, in the boat-following window (`src/marine/window.py`), imposed in forcing zones along the window's rim while the
  engine's arrays shift by whole cells with the boat (nothing in `src/lbm` changed).
* Boat: Wigley III form (Journee 1992) at L = 1 m, B = 0.1 m, draught 62.5 mm, 2.89 kg, ballasted to KG = 31 mm (GM_T 22 mm,
  free roll period 0.62 s); in the LBM the lattice sees boxes (staircase), the force is the pressure integrated over the exact
  hull plus the wall law's friction; sub-iterated coupling.
* Propulsion: actuator disk (Hough & Ordway) and a rudder as an MMG normal-force lifting surface (`src/marine/propulsion.py`);
  speed and course autopilots. Drawn: the rudder on a stock hanging from a stern bracket at deck height (drawing only; the
  physics has the rudder as a lifting surface rigidly attached 75 mm aft of the stern).
* Videos (`results/wigley_rom/`, the same folder as `results/sail_rom/`): 1x playback; the water drawn is the incident sea only (the sum of its linear components), no
  radiated or diffracted waves and no wake: the panel says so.

### Speed (Wigley case)

Timing of record of the reduced model (irregular sea, 30 s, `boat.py --vessel wigley`): **49.7x real time** (physics 0.60 s;
2026-11-23, idle machine: load 0.10, GPU 0 %). Other numbers are rough (machine shared): more with regular waves. LBM basin (12.8 M cells at 12.5 mm, implicit coupling): 0.005x; boat-following
window (3.8 M cells at 12.5 mm): 0.014x; the 2-D validation slices 0.1 to 0.9x. The `--interactive` windows were not tested
(no display in this session).

Timing of record with the propeller model (2026-11-23 19:22, idle machine: load 0.47, GPU 0 %, no GPU process; `boat.py --case timing_wamv_prop`): **23.7x real time**, 120 s in 5.05 s of physics (bollard model before: 23.2x).
