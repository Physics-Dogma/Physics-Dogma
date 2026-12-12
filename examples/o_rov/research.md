# Underwater drone in deep water: research log

User request (2026-11-23): an underwater drone working in deep water, with a real, publicly modelled vehicle (real geometry from
the internet), built after the engine validation. Every attempt is recorded here, failures included, in the order made. No timing
here is a timing of record: the GPU and the CPU were shared the whole time (another agent's boat and cloth runs, and this
example's own LBM and BEM runs in parallel); real-time factors are rough.

## 1. Vehicle and sources

Chosen: **BlueROV2 Heavy** (Blue Robotics, eight T200 thrusters). The REMUS 100 alternative was not needed: the Heavy has a public
CAD assembly, a published coefficient set with a published experiment (von Benzon et al. 2022), a second published set (Wu 2018)
and the manufacturer's thruster data. All files, versions, hashes and licences: [assets/bluerov2_heavy/SOURCE.md](assets/bluerov2_heavy/SOURCE.md).

* Geometry: the Blue Robotics CAD assembly `BROV2-HEAVY-ASM-BROV2-HEAVY-R1`, tessellated, as shipped in the HD visualisation
  world of the open-source ROV Simulator of von Benzon et al. (GitHub ROV-Simulator, 2024a package). 1.20 M triangles, 24 named
  parts. Bounding box 457.3 x 575.0 x 253.8 mm; Blue Robotics gives 457 x 575 x 254 mm for the Heavy. Licence: the CAD carries
  no licence statement (Blue Robotics' documentation is CC BY-SA 4.0, their enclosure designs CC BY 4.0, the vehicle CAD files
  have none); it is publicly downloadable from the manufacturer (the standard R4 and the Heavy kit files at cad.bluerobotics.com)
  and from the simulator's repository (no licence file; the paper is CC BY 4.0). Used for research simulation, not redistributed.
  Blue Robotics' own downloads were checked: `BLUEROV2-R4.zip` is the standard 6-thruster vehicle (STEP, 186 MB; gmsh was installed in a
  scratch venv to tessellate it, which was not needed once the assembled Heavy was found), `BROV2-HEAVY-FILES.zip` holds only the Heavy-kit parts (fairing, guard,
  foam), so the assembled Heavy came from the simulator package.
* Parameters: von Benzon, Sorensen, Uth, Jouffroy, Liniger, Pedersen (2022), J. Mar. Sci. Eng. 10, 1898 (read in full,
  Table A1, eq. 18 and 19, Figures 5 to 7, and the parameter files of their simulator: Robots.mat, TAM.mat, thrusterLimit.mat).
  Wu (2018) Flinders thesis, Tables 4.2 and 5.1 to 5.3: read in full; its hydrodynamic values are not measured on the Heavy (the
  thesis says the vehicle arrived too late for the planned identification; added mass and damping were taken over from Sandoy's
  study of the first BlueROV).
* T200: Blue Robotics' public bollard data, 10 to 20 V (xlsx, September 2019).
* Manufacturer's performance data (standard BlueROV2 page, 2026-11-23): maximum forward speed 1.5 m/s (3 kn), forward bollard
  thrust (45 deg vectored) 9 kgf, vertical 7 kgf, depth rating 100 m (acrylic tubes) or 300 m (aluminium tubes), tether 7.6 mm,
  neutral in fresh water.
* Not obtained: Li, Cao, Li, Ingram & Kiprakis (2020), J. Mar. Sci. Eng. 8, 688 (BlueROV2 in the FloWave current tank, measured
  and RANS drag): the publisher and the university repository refuse automated downloads; its numbers are not used. A later
  paper quotes it as "about 16 N of drag at 0.5 m/s" (second-hand, the configuration not checked): kept as an open item.

### Geometry: what the CAD is and what was done with it

The X3D tree was baked into one triangle list with the X3D transform chain (`src/rov/vehicle_mesh.py`); axes of the assembly: x
forward (lamps and camera dome at +x), y up (blue fairings on top), z to starboard (parts `*_FR`, `*_BR` at +z); body frame of
the model: SNAME (x forward, y starboard, z down), origin at the centre of the bounding box, which the ROV Simulator also takes as
the centre of gravity (r_g = 0, "defined" in Table A1).

Volume check (voxelisation of the parts with hole filling, `src/aero/wind_tunnel.py:voxelize`, 2 mm voxels):

| attempt | displaced volume | remark |
|---|---|---|
| all parts as exported | 6.5 L | far below the measured 13.4 to 13.5 L |
| electronics tube alone at 4 mm voxels | 3.6 L (hull 3.7 L) | at 2 mm only 0.96 L: the tube is a thin wall with end caps that leave 2 to 4 mm crevices, so the inside is not closed |
| "Buoyancy_Tank" parts | 0.44 L closed volume | they are the six blue vacuum-formed fairing shells (about 1 mm thick, 0.09 m^2 each); the R-3318 foam blocks under them are not in the assembly |
| **solid model** (`hydro_parts`): enclosures and each fairing as convex hulls, frame, thrusters, propellers, lamps as they are | **14.9 L** (fine grid 14.86 L) | 10 % above the measured 13.4 to 13.5 L (the hulls fill the notches of the fairings and the space between penetrators) |

The solid model is used by both the BEM and the LBM (the same voxeliser). Thruster positions from the CAD (propeller centres)
differ from the published arms: horizontal thrusters at x = +-0.14, y = +-0.10, z = +5 mm (published: +-0.156, +-0.111, and z =
0.085 in Wu's Table 4.2, z = 0 in von Benzon's TAM); vertical ones at x = +0.13 (front) and -0.11 (rear), y = +-0.21 (published
+-0.12, +-0.218). The scene uses the CAD positions with the published thrust directions; the validation against von Benzon's
experiment uses their arms.

## 2. Model (`src/rov/`)

* `fossen.py`: Fossen 6-DoF with quaternion attitude: rigid-body and added-mass Coriolis (full 6 x 6 added mass, Fossen eq. 6.43),
  linear and quadratic damping on the velocity relative to the water (optionally different for negative velocity: heave up and
  down), restoring from weight and buoyancy with the published r_b = (0, 0, -0.01) m, current through the relative velocity
  with the derivative of the current in the body frame and the Froude-Krylov force of an accelerating current (rho V a_c; zero
  for a constant current, Fossen usually drops it). RK4.
* `thrusters.py`: thrust configuration matrix (published directions, CAD or published arms), Blue Robotics' T200 bollard
  curve at the battery voltage (14.8 V, interpolated between the 14 and 16 V sheets: -36.7 to +47.2 N) and von Benzon's
  thrust regression (eq. 18, +-30.4 N, for their experiment); thruster dynamics K(s) of von Benzon eq. 19, advanced exactly per
  step (zero-order hold, matrix exponential).
* `current.py`: constant 0.30 m/s towards south-west (from the structure towards the clump weight) plus a slow variation of speed (0.06 m/s rms) and direction (8 deg rms):
  sum of 12 sinusoids per component, periods 60 to 600 s, random phases (fixed seed). Chosen over Fossen's first-order
  Gauss-Markov process because its sample paths have a time derivative (the current's acceleration enters the equations).
* `tether.py`: lumped-mass excursion tether (the method of von Benzon's sec. 6 and Driscoll et al. 2000): 25 m, 25 segments,
  tension only (slack when compressed), Morison drag normal (C_n 1.2) and tangential (C_t 0.01) on the velocity relative to the
  current, normal added mass, slightly buoyant in sea water (neutral in fresh water: Blue Robotics), from a fixed clump weight.
  Symplectic Euler sub-steps (0.7 ms). Choices and failures:
  * the project's discrete-elastic-rod engine (`src/rod`) was not used: the tether has no bending stiffness that matters, the
    rod engine's implicit Newton steps cost far more than the vehicle model, and its drag is the isotropic air drag of the hair
    and thread examples (a Morison drag with current would have to be added to a shared file);
  * axial stiffness: von Benzon's E = 6.437e10 Pa on the full 7.5 mm section (EA = 2.8e6 N) is fifty times what the Kevlar strength
    member can have; used EA = 5.6e4 N (breaking strength 155 kgf with aramid of about 3 GPa tenacity -> 0.5 mm^2; E = 112 GPa).
    Either is practically inextensible at the loads here (0.2 % strain at 200 N);
  * attempt 1 with von Benzon's internal damping C_t = 100 N s/m and 0.5 m segments: blew up after 16 s (the damping rate
    100 N s/m / 21 g = 4 600 1/s needs steps below 0.2 ms, the stiffness limit was 0.25 ms). Their simulator file sets it to 0.
    Used: Kelvin-Voigt damping with a loss factor 0.04 at the highest axial mode of the chain (synthetic ropes: a few per cent);
    it damps only the discretisation's axial ringing;
  * cost: 0.17 s per simulated second (NumPy), stable over 60 s with the current.
* `control.py`: minimum-jerk path segments (lines and arcs, heading towards the structure on the arcs); PID with acceleration,
  damping and restoring feed-forward (Fossen 2011 sec. 12.2), integral in NED (the current's steady push), gains from the
  model's inertia (translation 1.0 rad/s, rotation 6.0 rad/s, critically damped); minimum-norm allocation with uniform scaling at
  the thruster limits. Attempt 1 had rotation 1.2 rad/s: the vehicle pitched to 30 to 80 deg during the descent (the Munk
  moment of the added-mass Coriolis term, (Z_wdot - X_udot) u w, against a restoring moment of only B z_b = 1.3 N m/rad and a
  control stiffness of 0.65 N m/rad); with 4.0 rad/s the roll and pitch stayed within 2 to 6 deg with von Benzon's set, but with
  the identified set (heave added mass 24.9 kg against 18.7) the pitch oscillated by +-30 deg with a 3.5 s period during the
  transit into the current (0.7 m/s through the water: Munk stiffness (A33 - A11) u_r^2 = -9.4 N m/rad against 6.8 N m/rad of
  control and 1.3 N m/rad of restoring); with 6.0 rad/s (15.4 N m/rad) roll and pitch stay below 2 deg. Attempt 2 had no damping
  feed-forward: track error up to 2.1 m at 0.5 m/s; with it 0.66 m.

## 3. Validation

### (a) Added mass: Capytaine on the real geometry, deep (unbounded fluid)

Capytaine 3.0 (conda env `capytaine`), radiation problems with no free surface and no sea floor (`free_surface = inf`,
`water_depth = inf`, the frequency-independent Kirchhoff added mass), rho = 1025 kg/m^3, about the origin (CG).

Check, sphere (radius 0.2 m, exact 1/2 rho V = 16.755 kg): 200 / 800 / 1 800 / 3 200 panels: +6.6 / +4.1 / +2.9 / +2.2 %
(first order in the panel size, the extrapolation gives about +0.3 %).

ROV surface: the solid model voxelised at 2 mm (port-starboard mismatch of the CAD 1.6 % of the solid cells; the starboard half
mirrored to make it exactly symmetric), smoothed once (1-2-1), marching cubes (project implementation) on the starboard half
(415 k triangles, open on y = 0), quadric decimation (fast_simplification in a scratch venv), Capytaine's
`ReflectionSymmetricMesh`. Attempts:

* full mesh without symmetry, decimated to 2 000 to 16 000 panels: the decimation stalls at 27 400 triangles and loses 1.5 L
  (thin frame plates collapse);
* half mesh: 4 161 zero-area triangles (marching cubes through samples exactly at the level) removed after decimation;
* 51 700 panels (dense LU, half blocks 25 800^2): killed by the out-of-memory killer (above 48 GB);
* 41 530 panels with Capytaine's GMRES solver (to save the LU's memory): no result after 35 min, stopped; with the dense LU:
  180 s, 37 GB;

| panels (full body) | volume of the BEM surface | A11 surge | A22 sway | A33 heave | A44 roll | A55 pitch | A66 yaw |
|---|---|---|---|---|---|---|---|
| 21 536 | 13.97 L | 5.84 kg | 12.29 kg | 25.30 kg | 0.268 kg m^2 | 0.200 | 0.189 |
| 31 532 | 14.44 L | 5.73 | 11.93 | 25.26 | 0.277 | 0.200 | 0.186 |
| 41 530 | 14.54 L | 5.67 | 11.73 | 24.93 | 0.273 | 0.198 | 0.184 |

Convergence: the last refinement (31 532 to 41 530 panels) changes the diagonal by -1.0 % (surge), -1.7 % (sway), -1.3 %
(heave), -1.4 % (roll), -1.0 % (pitch), -0.9 % (yaw), while the decimated surface gains 0.7 % in volume; with the first-order
convergence of the sphere the remaining discretisation error is a few per cent (upwards: the panel method overestimates).
The model uses the 41 530-panel matrix, symmetrised.

Against the published values (rho 1000 for von Benzon's empirical numbers; our values are for 1025, 2.5 % more):

| | surge | sway | heave | roll | pitch | yaw |
|---|---|---|---|---|---|---|
| this work, Capytaine, 41 530 panels | 5.67 kg | 11.73 kg | 24.93 kg | 0.273 kg m^2 | 0.198 | 0.184 |
| von Benzon 2022 (Eidsvik's empirical method from DNV data) | 6.36 | 7.12 | 18.68 | 0.189 | 0.135 | 0.222 |
| Wu 2018 (from Sandoy, first BlueROV) | 5.5 | 12.7 | 14.57 | 0.12 | 0.12 | 0.12 |
| ratio this / von Benzon | 0.89 | 1.65 | 1.33 | 1.45 | 1.47 | 0.83 |

What does not match: sway (+65 %), heave (+33 %), roll and pitch (+45 %) above von Benzon's values, beyond the accuracy Eidsvik
gives for his method (10 to 20 % in translation, 30 to 100 % in rotation); von Benzon say the Heavy violates the method's
condition (its width is 20 % larger than its length), so their values are expected to be off. Our values carry two
uncertainties of their own: the solid model is 10 % larger in volume than the measured displacement (convex hulls of the
fairings), and potential flow gives the added mass of an open frame at small amplitude (at the Keulegan-Carpenter numbers of
manoeuvring, separation at the frame's plate edges changes it; no experiment of the Heavy's added mass exists to check).
Off-diagonal terms found by the BEM (published sets are diagonal; 41 530 panels, symmetrised): A15 = -0.11 kg m (surge-pitch),
A35 = -0.21 kg m (heave-pitch), A24 = 0.30 kg m (sway-roll), A26 = 0.07 kg m, A13 = 0.03 kg; used in the model.

### (b) Drag: LBM tow runs

Engine: the single-phase D3Q19 tunnel of the project (`src/aero/wind_tunnel.py`, written for the drone example): recursive
regularised collision with a Smagorinsky LES (C_s 0.1), linearly interpolated bounce-back on the exact mesh (wall distances from
ray casts), momentum exchange, free-slip closed test section, sponge layers, Warp GPU. Deep water: no free surface; the test
section walls are the only boundaries, blockage corrected (Barlow, Rae & Pope: solid and wake blockage). Not the free-surface
engine of the boat example with its wall-stress model: that wall model works on the engine's box obstacles only, and a fully
submerged body needs no free surface; the tunnel takes the real mesh. The consequence, no wall model: the skin friction of the
under-resolved boundary layers is not modelled; its size is estimated below.

Bluff-body checks first (`tow_lbm.py sphere|cube`, D = 40 cells, tunnel 12 D x 6 D x 6 D):

| body | Re | LBM C_D (blockage-corrected) | standard value | error |
|---|---|---|---|---|
| sphere | 1e4 | 0.430 (0.436 raw, area ratio 2.2 %) | 0.39 (Morrison 2013 correlation), 0.40 to 0.41 (measurements, e.g. Achenbach) | +5 to +10 % |
| cube, face on (sharp edges, as the ROV's) | 1e5 | 1.090 (1.114 raw, 2.8 %) | 1.05 (Hoerner 1965) | +4 % |

ROV (`tow_lbm.py rov`): sea water at 10 deg C (nu = 1.36e-6 m^2/s, ITTC 2011), U = 0.5 m/s: Re = U L / nu = 1.7e5 on the length
L = 0.457 m; dx = 6 mm (the 10 mm frame plates are one to two cells, the T200 ducts 17 cells across), tunnel 1.5 body lengths
upstream, 4 downstream, blockage 4.4 to 5 %; C_D on von Benzon's projected areas (A_u 0.0877, A_v 0.1131, A_w 0.2049 m^2);
quadratic damping K = 1/2 rho C_D A.

| tow | cells | C_D (corrected) | K [N s^2/m^2] | drag at 0.5 m/s | von Benzon K | Wu K |
|---|---|---|---|---|---|---|
| surge +x, dx 6 mm | 24.9 M | 0.988 | 44.4 | 11.1 N | 141 | 18.2 |
| sway +y | 39.0 M | 1.021 | 59.2 | 14.8 N | 217 | 21.7 |
| heave down +z | 52.8 M | 1.057 | 111.0 | 27.8 N | 190 | 37.0 |
| heave up -z | 52.8 M | 1.110 | 116.6 | 29.2 N | (190, symmetric) | (37.0) |
| surge, U = 1.0 m/s (Re 3.4e5) | 24.9 M | 0.981 | 44.1 | 44.1 N at 1 m/s | | |
| surge, dx 5 mm | 43.0 M | 0.946 | 42.5 | 10.6 N | | |

Grid: dx 6 to 5 mm lowers the surge C_D by 4.3 % (0.988 to 0.946; the projected area of the voxel body grows by 1.8 %); the
trend runs away from the coast-down estimate of section (c), so the grid is not what makes the LBM drag lower than that
estimate. The 6 mm values are used (the other directions were only run at 6 mm); the grid uncertainty is of the order of 5 %.

Reynolds number: doubling Re (0.5 to 1.0 m/s) changes C_D by -0.7 %; the drag is quadratic in the speed and the linear
damping from the two speeds is zero. This is what a sharp-edged bluff body does at these Re, but the tunnel could not show
anything else: its molecular lattice viscosity (tau - 1/2 = 8e-5 and 4e-5) is far below the Smagorinsky eddy viscosity, so the
runs are effectively at infinite Re for the resolved scales (no laminar-turbulent transition, no low-speed linear drag).

Run notes: the heave-up run first failed at once (the batch called `--dir -z`, which argparse reads as an option; rerun as
`--dir=-z`). The GPU was shared with another agent's runs during all tows (0.6 to 1.0 G cell updates/s instead of 1.3).

Per part (heave down, C_D on A_w): frame 0.53, foam/fairings 0.27, electronics tube 0.13, vertical thrusters 0.03 each.

Per part (sway, C_D on A_v): frame 0.57, battery tube 0.19, foam/fairings 0.10, electronics tube 0.06, thrusters on the
upstream side 0.02 to 0.04, lamps 0.03; sway also gives an upward force (C_z = -0.36) and a roll moment.

Per part (surge): frame 0.30, foam/fairings 0.13, front horizontal thrusters 0.10 each, electronics tube 0.11, battery tube 0.08,
lamps 0.07, front vertical thrusters 0.05 each; the rear thrusters lie in the wake (0.01). The surge tow also gives a vertical
force C_z = -0.28 (upwards, 3.1 N at 0.5 m/s) and a pitch moment: couplings the diagonal model does not carry.

Skin friction (not in the lattice): ITTC-57 C_F = 0.075 / (log10 Re - 2)^2 = 0.0072 at Re 1.7e5 on the whole wetted surface of the
solid model (1.31 m^2, as if all of it were aligned with the flow) gives at most 1.2 N at 0.5 m/s, 11 % of the surge drag: the
missing wall model can explain at most about 10 % of the drag.

Summary of (b): all four tows give C_D = 0.99 to 1.11 on the projected areas, the value of a bluff, sharp-edged body (cube
1.05). Against the published damping: von Benzon's identified quadratic coefficients are 3.2 (surge), 3.7 (sway) and 1.7
(heave, down) times the LBM's, i.e. C_D of 3.1, 3.8 and 1.8 on the same areas; Wu's (taken from the first BlueROV) are 0.4, 0.37
and 0.33 times. **What does not match**: neither published set; section (c) shows that von Benzon's experiment itself, in the
coast-down after the thrust stops, implies a surge damping between theirs and ours (about 1.6 times the LBM's). Not checked by
the LBM: rotational damping (the tunnel holds the body fixed; a rotating body would need the moving-body engine), the damping
couplings (the tows show vertical forces in surge and sway: C_z = -0.28 and -0.36, upwards, and pitch/roll moments, which the
diagonal model leaves out), Reynolds-number effects below Re 1e5 (low-speed station keeping: the linear damping is zero in the
identified set).

### (c) The whole vehicle against the published experiment

von Benzon et al. (2022), Figure 5: pool test, 50 % open-loop surge input for 6.45 s; measured: the integral of the surge
velocity. Digitised from the vector paths of the PDF (assets/bluerov2_heavy/digitized/). `validate_model.py`: the four horizontal
thrusters get +-0.5 through von Benzon's thrust regression (16.6 N each, 46.9 N of surge force), the vertical thrusters hold depth
and level attitude (ArduSub's stabilise mode of the Heavy, their depth controller); fresh water (rho 1000, g 9.82).

| model | steady surge speed | distance at 32.5 s |
|---|---|---|
| measured (their Fig. 5) | 0.514 m/s | 3.55 m |
| their simulation (Fig. 5) | 0.531 | 3.59 |
| this code, von Benzon's set (implementation check) | 0.530 | 3.59 (0.5 cm rms from their curve) |
| this code, Wu's set | 1.50 | 10.7 |
| this code, identified set (Capytaine added mass, LBM damping) | 1.03 | 7.52 |

A check of the drag alone, independent of the thrust: with each set, the thrust is scaled until the steady speed equals the
measured 0.514 m/s; after the input stops at 26.45 s the vehicle coasts against its damping alone (the thrust decays within
0.2 s through K(s)). Measured coast: 0.71 m.

| set | thrust scale for 0.514 m/s | coast distance |
|---|---|---|
| von Benzon 2022 | 0.95 | 0.27 m (62 % short) |
| Wu 2018 | 0.15 | 0.97 m (37 % long) |
| identified (LBM surge drag 0.31 u + 43.8 u abs(u)) | 0.25 | 0.91 m (28 % long) |
| identified with surge K 60 / 75 / 90 (diagnostic only; run before the heave tows, with von Benzon's heave damping) | 0.34 / 0.42 / 0.51 | 0.77 / 0.68 / 0.60 m |

The measured coast corresponds to K of about 70 N s^2/m^2 with the Capytaine added mass, 1.6 times the LBM's 44 and half of von
Benzon's 141 (whose own model stops the vehicle within 0.27 m, while their measurement coasts 0.71 m); with K = 70 the
experiment's thrust would be about 40 % of the bollard regression. This K is not used (it is a fit to one experiment and
contains the tether's drag, which the LBM tow does not have; the stopped propellers are in both); taken at face value it says
the LBM surge drag is 37 % low (the coast scales with (m + A11) / K, so an added mass 10 % low would account for a tenth of
that). The second-hand number of Li et al.
(2020) (about 16 N at 0.5 m/s, K about 64) points the same way.

Without the stabilisation the identified set (and Wu's) pitches over in open loop (Munk moment, see the controller notes): the
first try gave a negative distance.

**What does not match**: with the LBM drag the vehicle runs twice as fast as measured for the published thrust. The surge force
that the measured 0.514 m/s needs against the LBM drag is 11.7 N, a quarter of the 46.9 N of the bollard regression; put the other
way, von Benzon's identified damping (13.7 u + 141 u|u|) corresponds to C_D = 3.1 on the frontal area, beyond any bluff body (a
flat plate normal to the flow has 1.2 to 2). Candidates, none quantified: (1) thrust at speed is lower than bollard thrust (no
open-water data of the T200 exist; at 0.5 m/s the advance ratio is about 0.15); (2) thruster-hull interaction of the vectored
layout (the front thrusters' jets run along the frame; the rear thrusters blow through the frame's wake); (3) the tether, which
von Benzon could not keep from loading the vehicle (7.5 mm, several metres in the water: about 1.2 N per metre at 0.5 m/s);
(4) the pool (6.1 m across, 1.15 m deep): the run covers 3.5 m, near the surface and the walls. The manufacturer's numbers point the
other way: 9 kgf of forward bollard thrust and 1.5 m/s top speed (standard BlueROV2, narrower) give K = 39 N s^2/m^2, close to the
LBM's 44 for the Heavy; von Benzon's model gives a top speed of 0.72 m/s (their Table 4). The LBM damping is kept for the scene
(the brief: the LBM is the reference for drag); the thrust is not reduced (no data to do it with), so the scene's vehicle is
probably more agile than the real one by a factor that the published experiment puts at up to 2 in speed.

## 4. Scene (`rov.py`, `src/rov/scene.py`)

Depth: sea floor at 250 m (deep for the vehicle: the aluminium-tube BlueROV2 is rated to 300 m; hydrodynamically deep: no
free-surface effect; at this depth no usable daylight on a shelf edge). Sea water 1025 kg/m^3; the published mass and volume
(13.5 kg, 13.5 L) make the vehicle 3.3 N buoyant in sea water ("slightly positive", as Blue Robotics says of the tether too); an
aluminium-tube vehicle would be re-ballasted to the same trim (not modelled: the published inertia and volume are kept).

Structure: a subsea production tree of generic, simple geometry (boxes and cylinders, sizes typical of such units: 3.2 m guide
base, 3 m tall body, valve blocks, guide posts, a flowline), clearly not a model of a specific real unit; no public, licensed
model of a real tree was looked for. It does not disturb the flow and nothing touches it: the run checks the clearance of the
vehicle's CAD vertices and of the tether nodes to it (signed distance to its boxes and cylinders and to the floor).

Attempts:
1. Current towards north-east (from the clump weight towards the tree): the tether streamed over the tree, its nodes up to 0.23 m
   inside it (contact is not modelled). Changed: current towards south-west (from the tree towards the clump weight): tether
   clearance 1.56 m; the vehicle faces into the current while it inspects.
2. Inspection heights 2.0 m and 3.5 m above the floor: the upper arc ran above the top of the tree; the lower one only 0.03 m
   above the guide posts. Changed to 1.8 m and 2.8 m above the floor: vehicle clearance 0.39 m (over a guide post).
3. Rotation bandwidth 4 rad/s: pitch oscillation +-30 deg during the transit (section 2). 6 rad/s: below 2 deg.

Result of the default run (identified set, results/inspect/summary.json): 155 s mission; track error 0.15 m rms, 0.45 m max (at
the start of the station keeping, the current pushing; 0.19 m max during the inspection arcs); roll and pitch within 0.8 and 1.8
deg; heading within 0.4 deg; thrust at most 14 N per thruster (limits -36.7 / +47.2 N); tether force at most 1.8 N. With von
Benzon's set (`--params von_benzon`): track error 0.39 m rms, 0.86 m max (three times the drag in the current).

Drawing: own shaders (`src/rov/render.py`), display only. Lamps: the four Lumen lamps at their CAD positions (1500 lm, 135 deg,
about 390 cd on the axis), forward; an observer's lamp 1 m above and 0.7 m to the left of the virtual camera (300 cd, 55 deg
half angle) so that the vehicle itself is visible. Water: per-channel attenuation c = (0.33, 0.085, 0.06) 1/m (red, green,
blue) along lamp-surface-camera, single scattering into the view ray (b = 0.03 1/m, Henyey-Greenstein g = 0.85, 32 jittered
samples per pixel; without the jitter the light cones showed bands), a residual blue ambient. The yellow paint of the tree looks
green: that is the red attenuation over the 4 to 6 m light path. Marine snow: 25 000 points carried by the simulated current,
sinking 1 mm/s. Camera: behind and above the vehicle, exponential smoothing of position and heading (1.6 s), no cuts. 1x playback.

## 5. Cost (rough, machine shared the whole time)

* Reduced model: 5.2x real time with the tether (Python, one CPU core, dt 1/120 s; the tether's 0.7 ms sub-steps are about half
  of it); this is the number on the detailed video's panel, measured while the GPU ran this example's LBM tows and another
  agent's jobs. No timing of record (none was made on the idle machine).
* LBM tows: 25 to 53 M cells, 0.9 to 1.3 G cell updates/s, 5 to 22 min each.
* Capytaine: 26 s (21 536 panels), 53 s (31 532), 180 s and 37 GB (41 530).
* Drawing: about 0.3 s per 1920 x 1080 frame (rendered at 3840 x 2160 and averaged), about 25 min for the 4 640 frames, while the
  GPU also ran an LBM tow.

## 6. Open items

* Thrust at speed and thruster-hull interaction of the vectored layout: no public data; the bollard curve is used. Section 3c
  says the real vehicle in von Benzon's test got about 25 to 40 % of the bollard thrust at 0.5 m/s, or had more drag than the
  LBM gives; both cannot be separated with one experiment.
* LBM surge drag about a third below what the coast-down of the same experiment implies; refining the grid (6 to 5 mm) lowers
  it further by 4 %; the wall model (friction at most 10 %) and the tether in the experiment (about 1 N per metre of tether in the
  water at 0.5 m/s) remain as explanations. Li et al. (2020, FloWave) measured the BlueROV2's loads: not read.
* Rotational damping and all damping couplings are von Benzon's (rotation) or absent (couplings).
* Added mass: potential flow on a solid model 10 % larger in volume than the measured displacement; no measurement to compare.
* The structure does not disturb the flow and there is no contact (vehicle, tether): the mission keeps clear by design.
* `--interactive` was tested only with a fake window (no display in this session): the loop, the keys and the drawing run.

## 7. Propeller and motor instead of the bollard curve (2026-11-23, user: model the thrusters the way marine engineers do)

The thrusters now run through the model shared with the WAM-V (`src/marine/propeller.py`; the method, its check against the
Wageningen B-series and the boat's side: examples/n_boat/research.md P1 to P8): command -> ESC duty (armature voltage) -> K(s)
of von Benzon eq. 19 (the ESC's response, kept) -> DC motor with the shaft speed as a state -> four-quadrant open-water table
at each propeller's advance speed (velocity relative to the water, including the current) -> thrust along e and the motor's
reaction torque. Identification: `examples/o_rov/t200_propeller.py` -> results/rom/t200_propulsion.json, t200_propeller.png.
`SceneSettings.propulsion = "bollard"` (`rov.py --bollard`) keeps the previous model. Machine idle (load 0.1 to 1.5, GPU 0 %);
rough timings only.

### 7.1 Geometry

* Diameter 75.8 mm (CAD propeller part; Blue Robotics: 76 mm), three blades, A_E/A_0 0.37 from the CAD outline (c/D 0.27 at
  0.5 R falling to 0.21 at 0.92 R).
* Pitch: the CAD blades are simplified: their chord line makes a constant 44.5 deg with the plane of rotation at every radius
  (P/D from 1.7 at 0.45 R to 2.9 at the tip; not a propeller pitch distribution). Used instead: Blue Robotics' "22.5 deg at 75 %
  of the radius" (T200 product page), constant pitch P/D = 0.976 (Lam et al. 2023 expect zero thrust at J = 0.97 from the same
  number). Camber not resolved by the CAD: 2 %.
* Blue Robotics' public STEP of the standard BlueROV2 R4 (186 MB) was opened (gmsh, OpenCASCADE) to get the real blade: each
  T200 assembly there is a single solid; extracting the blades from it did not finish in 20 min and was stopped (not needed:
  the bollard check below closes).
* Hand of each propeller from its CAD blades: FR +1, FL +1, BR -1, BL -1, TFL -1, TFR +1, TBL +1, TBR -1 (right-handed about
  the direction of positive thrust = +1); the reaction torques of the vertical pair cancel in pure heave.
* Found on the way: the CAD's horizontal propeller axes are at 30 deg (front) and 33 deg (rear) from the x axis, not the 45 deg
  of von Benzon's thrust configuration matrix (TAM) used by the physics; the thruster housings agree with the CAD propellers.
  The physics keeps the published directions (as before); the drawing turns each propeller about its own CAD axis. Open item.

### 7.2 Motor and ESC from Blue Robotics' bollard data

Averaged PWM-drive model: duty l(pwm) linear from the end of the 25 us dead band to 1 at 1900 / 1100 us; armature voltage
l V_bus, bus current l I_m. Steady state V_bus l^2 - k_e omega l - R I_bus = 0 for every row: k_e and R by least squares over
the rows at 12, 14 and 16 V above 800 rpm (the 4S battery's range; at 18 and 20 V the thrust at mid PWM no longer rises with the
voltage, the drive limits): k_e = 0.01329 V s/rad (Kv 719 rpm/V), R = 0.453 ohm (motor, ESC and the test supply's wiring),
rms residual 2.6 %. (Only the ratios k_e / l_max and R / l_max^2 are identifiable from these data; the model needs no more.)
A first fit over all six voltages: k_e 0.01269, R 0.476, residual 5.5 %, thrust at full command 8 to 10 % low at 14 to 16 V.
The measured bollard coefficients then follow from the rows: K_T0 = 0.433 forward, 0.341 reverse (std 0.011; K_T0 grows from
0.40 to 0.43 with the shaft speed, a Reynolds-number effect not modelled), K_Q0 = 0.0403 forward, 0.0395 reverse.

Rotor inertia: 3e-5 kg m^2 (estimate: rotor bell and propeller); the mechanical time constant is a few ms, below the ESC's
K(s) (dominant pole 12.5 rad/s), which stays as identified by von Benzon.

### 7.3 Open water and the duct

BEMT of the bare rotor (the B-series-calibrated settings) against the measured bollard coefficients:

| | BEMT, bare rotor | measured (Blue Robotics data, this motor model) | ratio |
|---|---|---|---|
| K_T0 forward | 0.370 | 0.433 | 1.17 |
| K_T0 reverse | 0.343 | 0.341 | 0.99 |
| K_Q0 forward | 0.0410 | 0.0403 | 0.98 |
| K_Q0 reverse | 0.0388 | 0.0395 | 1.02 |

Torque in both directions and the reverse thrust within 2 %: an independent check of the BEMT (calibrated on open B-series
propellers in the first quadrant only) in the third quadrant. The forward thrust is 17 % higher than the bare rotor's: the duct
(the T200 is a ducted thruster; its nozzle is shaped for forward flow and adds thrust there, as a Kort nozzle does). The table
is scaled to the measured values (forward and reverse shaft halves, blended over +-15 deg around n = 0). Its dependence on the
advance ratio is the bare rotor's: a duct's own thrust falls faster with J than the rotor's (Kuiper 1992, Ka-series), so the
T200's thrust loss at speed is if anything underestimated here.

Open-water and at-speed data of the T200 in the literature: Lam et al. (2023, "Propeller characterization testing of a Blue
Robotics T200 thruster", IEEE, towing tank): bollard tests matching Blue Robotics' data, and a run at 11.6 rev/s (low speed,
to reach the expected zero-thrust J = 0.97 within the tank's 1 m/s) in which the thrust fell linearly with J but reached zero
only near J = 2.3, not 0.97; the paper's figures were not obtainable (publisher and ResearchGate refuse downloads), and at 11.6
rev/s the blade Reynolds number is a fifth of the operating one. Not used. Blue Robotics has no open-water data (forum:
"T200 performance with relative speed", 2022).

### 7.4 Validation at J = 0

The model (motor + table, steady) against every row of the data with |PWM - 1500| >= 60 us:

| bus voltage | 10 V | 12 V | 14 V | 16 V | 18 V | 20 V |
|---|---|---|---|---|---|---|
| thrust, rms error / max thrust | 3.1 % | 3.5 % | 3.9 % | 3.6 % | 3.7 % | 5.4 % |
| rpm, rms error / max rpm | 1.6 % | 1.7 % | 1.5 % | 1.3 % | 2.7 % | 5.4 % |

At full command the thrust is 4 to 6 % low at 12 to 16 V (the K_T0 growth with rpm); the scene's limits at 14.8 V in sea water
are -33.2 / +41.6 N (the table's -36.7 / +47.2 N are the fresh-water data interpolated to 14.8 V).

### 7.5 Thruster-hull interaction

Standard estimates exist for dynamic-positioning thrusters (DNV-ST-0111 and Lehn 1992: thrust loss of a thruster whose jet
hits another thruster or the hull, T / T0 = 1 - 0.8^((x/D)^(2/3)) for a downstream thruster). They do not apply here: ray casts
of the four horizontal jets (surge command) against the CAD find no part of the vehicle within 0.2 m (2.6 D) of any jet (the
front jets leave backwards-outwards, the rear ones cross behind the frame); with the CAD's own axes 17 % of the front jets meet
the frame 0.2 to 0.4 m downstream. The interactions that remain, the suction of each propeller on the frame and tubes ahead of
it (thrust deduction) and the frame's wake in the rear propellers' inflow (wake fraction), have no standard estimate for an
open-frame vehicle; they need a body-force propeller in the LBM tunnel (not available in src/aero/wind_tunnel.py). Not used:
w = t = 0.

### 7.6 The pool test again (`validate_model.py`, results/validation/fig5.json, fig5.png)

Heading hold added to the open-loop surge run (ArduSub's stabilise mode holds the heading as well as roll and pitch): with the
propeller model the identified set turned through 180 deg within 5 s in the first try, a directional instability at 0.97 m/s
(Munk yaw moment (A22 - A11) u v with Capytaine's A22 = 11.7 kg against A11 = 5.7 kg) seeded by the motors' reaction torques; the
bollard model never yawed only because its forces were exactly symmetric. The heading hold changes nothing in the bollard runs.

| run | steady surge speed [m/s] | distance at 32.5 s [m] | thrust scale for the measured speed | coast [m] |
|---|---|---|---|---|
| measured (von Benzon Fig. 5) | 0.514 | 3.55 | | 0.71 |
| their simulation | 0.531 | 3.59 | | |
| identified set, bollard (before) | 1.032 | 7.52 | 0.251 | 0.91 |
| identified set, motor + propeller, bollard thrust = their regression (after) | 0.968 | 7.06 | 0.286 | 0.90 |
| identified set, motor + propeller, PWM 1700 us at 14.8 V (Blue Robotics' data) | 0.925 | 6.76 | 0.314 | 0.90 |
| von Benzon's set, bollard | 0.530 | 3.59 | 0.945 | 0.27 |
| von Benzon's set, motor + propeller | 0.514 | 3.47 | 1.001 | 0.28 |

The thrust at speed explains 6 % of the speed gap (1.03 to 0.97 m/s; measured 0.51): at 0.97 m/s the horizontal propellers
advance at 0.68 m/s along their axes (J 0.25 to 0.3) and give 12 % less than at the bollard; at the measured 0.51 m/s the loss
would be about 7 %. To match the measured speed with the LBM drag the vehicle would still need about 30 % of the bollard thrust
(before: 25 %). So the mismatch is not the thrust at speed: the remaining candidates are those of section 3c (the LBM drag a
third low by the coast-down, the tether in the pool, the pool's walls and surface), plus the unquantified suction of the
propellers on the frame (thrust deduction) and the duct's faster thrust loss with J (7.3).

### 7.7 Scene, drawing and cost

* Default run (results/inspect/, re-made with `--video` on the idle machine: 7.57x, load 0.79 at the start): track error
  0.18 m rms, 0.55 m max (before 0.15, 0.45), 0.23 m max on the arcs (0.19); the controller (unchanged: allocation on bollard
  forces) gets less thrust at speed and in the current; roll and pitch within 2.0 deg; at most 14 N per thruster, shaft speeds
  up to 2240 rpm; clearances 0.37 m (vehicle) and 1.48 m (tether). The first `--video` attempt started while the 1-minute
  load still showed the boat video's encoding (12.5): stopped and re-run on the idle machine.
* Drawing (`src/rov/render.py`): the eight Prop_ parts of the CAD are separated from the static mesh and each turned about its
  own axis by the simulated shaft angle. A film camera integrates the image over its exposure: with a 180 deg shutter (1/60 s at
  30 fps) the propeller is drawn as up to 32 copies over the exposure (one per 10 deg of rotation), accumulated with weight 1/N
  and composited over the scene behind. Above about 1200 rpm (the blades sweep their 120 deg spacing within the exposure) they blur into a translucent disc, below a few hundred rpm they are sharp, in
  between the image strobes as a camera's would. The status panel of video_detailed.mp4 gives the range of shaft speeds of the
  horizontal and of the vertical thrusters, the summed thrust and the largest single thrust.
* Rough real-time factor, the default mission with the tether, idle machine (load 0.7 to 1.5, GPU 0 %): before 7.69x; after
  7.58x and 7.60x (two runs); the previous path in the same code state 7.83x and 7.83x. About 3 % slower: the eight motors cost
  18 us per step (numpy), the advance speeds are the transposed thrust configuration matrix times the relative velocity.
  No timing of record.

### 7.8 Open items

* The pool-test speed (0.93 to 0.97 against 0.51 m/s): drag, tether, pool; thrust deduction of the open frame (needs a
  body-force propeller in the LBM tunnel).
* T200 pitch distribution (constant 22.5 deg at 0.75 R assumed); the duct's own J-dependence; open-water data of the T200.
* The CAD's horizontal thruster axes (30 and 33 deg) against the published TAM (45 deg).
