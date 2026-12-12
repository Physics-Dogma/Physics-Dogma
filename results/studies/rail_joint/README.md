# Rail-joint study: passenger car over dipped joints, flexible car body (2026-11-19)

Passenger car of Demir 2016 (car body 48.2 t, pitch inertia 4.5e6 kg m^2, bogies at +-14.57 m, body centre of mass
1.88 m above the rail) with two bogies (slide + pitch hinge), four wheelsets, Hertz wheel-rail contact, track masses and
dipped joints every 25 m (0.8 mm, Mandal et al. 2016), run at constant speed on the package's floating-base engine and
compared with linear vibration theory of the same vehicle. Since 2026-11-19 the car body is a reduced-order shell FEM
instead of a rigid body. Rigid-body results before this change: `backup_rigid_body_2026-11-19/`,
`video_rigid_body_backup_2026-11-19/` (older: `backup_python_sweep_2026-11-19/`, `video_python_backup_2026-11-19/`,
`v1_*`, `v2_*`).

Scripts: `scripts/mechanics/rail_carbody_fem.py` (FEM, modes, ROM, accuracy), `scripts/mechanics/run_rail_joint_vibration.py`
(theory, simulation, sweep, checks), `scripts/mechanics/rail_joint_video.py` (video). Linear stiffness of the package's
shell element: `src/shell/linear.py` (new).

## 1. Car body FEM (`carbody/carbody.json`, `carbody/carbody_modes.png`)

* Geometry: box car body 33.5 m long (bogie centres +-14.57 m, 2.18 m overhang: the length of the drawn car), 3.0 m wide,
  from 1.0 m (floor) to 3.7 m (roof) above the rail; floor, two side walls, roof, two end walls. 15 windows per side
  (1.0 m x 0.98 m, every 2.0 m), no doors. Body bolsters: the floor within +-0.5 m of each bogie centre. The bogie half
  spacing is a parameter (`--ls`; the ROM is rebuilt for it and the run script checks that it matches).
* Elements: the package's shell element (Belytschko-Lin-Tsay quad, 6 DOF per node) linearised about the undeformed state
  (`src/shell/linear.py`): the explicit engines have no stiffness matrix, but from a zero stress state one
  `element_step` is an exact linear map from nodal displacements to internal forces, so the element matrices are built
  column by column (24 calls on a disconnected copy of the mesh); drilling rotations get a small Hughes-Brezzi type
  penalty (1e-3 G t A, rigid rotations stay free). Element asymmetry 2e-16. Check on a free-free steel strip (2 m x
  0.2 m x 10 mm): first bending 13.29 Hz against 13.29 Hz (Euler-Bernoulli); in-plane bending 256 to 258 Hz against
  265.8 Hz (Euler-Bernoulli; the shear of a 1:10 strip lowers it by a few per cent; 2 % from the hourglass coefficient).
* Mesh: 6160 nodes, 5948 quads (0.25 m), 36 960 DOF; 480 quads removed for the windows.
* Equivalent wall (assumption): one isotropic shell reproduces (i) the membrane stiffness and mass of a steel sheet of
  equivalent thickness **t_m = 6.442 mm** (E 210 GPa, nu 0.3, 7850 kg/m^3; tuned so that the first free-free vertical
  bending frequency is 10.00 Hz) and (ii) the plate bending stiffness of a framed panel, **D = 5 MN m** (bolsters 100 MN m).
  Shell thickness t_b = 200.9 mm (bolsters 898 mm), E_eq = 6.73 GPa, rho_eq = 251.7 kg/m^3. Without (ii) the 3 m wide
  floor carrying the equipment mass would have local plate modes near 1 Hz (hand estimate for an unstiffened 5 to 8 mm
  sheet; not run), which a real car body with cross members and floor stringers does not have.
* Mass: structure 18.64 t (steel sheet of t_m), non-structural 29.56 t on the floor (23.10 t) and roof (6.46 t) nodes in
  proportion to the node area, weighted along the car by 1 + c ((x / 16.75)^2 - 1/3) with c = -0.388 (a little more
  mass towards the middle). Solved so that: **total 48 200.0 kg**, centre of mass **1.8800 m** above the rail,
  **pitch inertia 4.5001e6 kg m^2** (Demir 4.5e6). Also: Ixx 1.19e5 (Demir 8.17e5), Izz 4.48e6 (Demir 4.5e6), Ixz 0. The
  multibody car body keeps Demir's mass and inertias (equal to the FEM's for mass and pitch; roll and yaw are not
  excited by the symmetric input). Note for the open question on the bogie spacing: 4.5e6 kg m^2 for 48.2 t is a radius
  of gyration of 9.66 m, i.e. a uniform body about 33.5 m long, which fits +-14.57 m as the half spacing (a 19 to 20 m car
  with +-7.285 m would have about 1.5e6 to 1.6e6 kg m^2).
* Free-free modes (Lanczos, shift-invert): six rigid modes (|f| < 3e-5 Hz), then vertical bending 1 **10.000 Hz**,
  lateral bending 10.19, vertical bending 2 **21.01**, torsion 21.02, local / breathing 22.1, 23.7, 27.8, vertical bending
  3 **28.74**, vertical bending 4 32.91 Hz, ... Elastic modes are mass-orthogonal to the rigid modes about the centre of
  mass to 5e-13 (mean axes).
* Static sag under weight with the two air spring loads (inertia relief, full FEM): bolster patches +4.98 mm, floor
  centre at mid car -3.90 mm (mean axes), i.e. 8.9 mm between the supports and mid car (a real car body is built with a
  camber for this).
* Range of the first bending frequency: reported passenger car bodies lie around 9 to 11 Hz (FE and test values from
  8.6 to 11.1 Hz in the literature, e.g. https://mdpi.com/2076-3417/14/11/4687, https://www.atlantis-press.com/article/126013000.pdf,
  https://eprints.soton.ac.uk/434724/); the 8 to 12 Hz design range itself was not found in one source, so it is labelled
  an assumption. 10 Hz is the target.

## 2. Reduced model (`carbody/rom.npz`)

* Kept: the modes whose static contribution to the air spring attachment displacement (bounce-like in-phase and
  pitch-like anti-phase loads, (phi_att . F)^2 / omega^2) exceeds 1 % of the largest: **vertical bending 1, 2 and 3 (10.00,
  21.01, 28.74 Hz)**. Lateral bending and torsion have zero generalised force from the vertical air springs of a
  vehicle symmetric about its centre plane (|g| < 7e-11) and are left out; so is vertical bending 4 (0.6 %).
* Plus **two static correction vectors** (modal truncation augmentation): the inertia-relief static deflections under the
  in-phase and anti-phase unit air spring loads, made mass and stiffness orthogonal by a Rayleigh-Ritz solve on the five
  vectors (the three exact modes stay exact; the two new vectors come out at 67.1 and 74.9 Hz). They carry the local
  flexibility of the floor and bolsters under the air springs that the truncated modes would lose.
* Modal damping 2 % of critical on all five (assumption). Mean axes: the modal coordinates have no momentum, gravity has
  no modal load (checked: 8e-12 relative).
* Accuracy against the full FEM (frequencies are exact by construction):

  | load case | three modes alone | ROM (three modes + two corrections) |
  |---|---|---|
  | static, weight + air springs: deflection at the air springs | -6.1 % | 2e-12 |
  | same, mid car | -2.9 % | 7e-13 |
  | same, sag mid car vs supports | -4.7 % | 1e-12 |
  | harmonic in-phase air spring forces, elastic part at the patches, 0.93 to 12 Hz | 2.3 to 6.0 % | <= 2.4e-5 |
  | same at 15 Hz | 9.8 % | 2.0e-4 |
  | harmonic anti-phase, at the patches, 0.93 to 15 Hz | 26 to 41 % | <= 1.2e-3 |
  | harmonic in-phase, mid car, 0.93 to 15 Hz | 0.9 to 3.6 % | <= 4.7e-3 |

  First attempt without bolsters (air springs straight on the floor plate) and four modes: static error at the air
  springs -11 %, anti-phase harmonic 42 to 58 %; the bolsters halved this, the correction vectors removed it.

## 3. Coupling

* The floating base of the multibody model is the mean-axis frame of the car body. The secondary slide coordinate s_i is
  measured from that frame (so the bogie kinematics stay exact and there is no inertia coupling between bogies and modal
  coordinates); the air spring of bogie i acts on **d_i = s_i - phi_att_i xi** (the elastic vertical displacement of its
  floor patches, mean of the patch nodes of both air springs), its damper on the rate of d_i; the reaction enters the
  modal equations as **phi_att_i^T (k d_i + c d_i')**. Modal equations: xi'' + 2 zeta omega xi' + omega^2 xi = that.
* Static start: xi = 0 is the static deflection eta0 = Lambda^-1 phi_att^T (F_S0, F_S0) under weight and air spring
  preloads (gravity has no modal load), so the run starts at rest (equilibrium gradient of the theory 1e-3 N, as before).
* Time step: FloatingBaseBody.step on the augmented system (semi-implicit Euler, the joint damping, the air spring and
  modal stiffness and damping implicit), `step_flex` in Python, `rail_run` / `rail_run_flex` in
  `cpp/floating_base/fbase.cpp`.

## 4. Theory

The planar linear model gets the five modal coordinates: unit modal mass (no inertia coupling in mean axes), the air
springs and dampers on s_i - phi_att_i xi, modal stiffness and 2 % damping; the stiffness is still the Hessian of the
potential (1e-8 steps). Dampers: **not resized**, kept from the rigid car body (secondary 35.8 kN s/m per damper, primary
13.5 kN s/m per axle box). With the flexible body: body bounce 0.920 Hz, zeta 0.146 (rigid 0.927 Hz, 0.150; the floor
flexibility softens the air springs slightly), bogie pitch 5.495 Hz, zeta 0.300; coupled bending modes 9.90 Hz (zeta
0.057: the secondary dampers add damping), 20.99 Hz (0.029), 28.73 Hz (0.023), 67.0, 74.8 Hz.

## 5. Sim vs theory (`sweep.json`, `theory.json`, `theory_rigid.json`, `metrics.json`, `rail_joint_frequency_response.png`)

64 runs from 4 to 70 m/s (range extended from 60 to 70 m/s), native loop, dt 20 us, settling 11.8 s + 3 periods.
Errors over the runs where the theory exceeds 20 % of its peak:

| quantity | peak (theory) | max rel. error | rms rel. error |
|---|---|---|---|
| body bounce | 0.0731 mm | 0.26 % | 0.09 % |
| body pitch | 11.0 urad | 0.34 % | 0.12 % |
| mid-car elastic deflection | 15.3 um | 3.9 % | 0.9 % |

No lift-off (wheel force 8.4 to 232.8 kN; static 71.3 kN). The bending response peaks where a harmonic n of the
joint-passing frequency meets the coupled bending mode (9.90 Hz): n = 12 at 20.4 m/s (15.2 um), n = 24 at 10.3 m/s
(14.4 um), n = 36 at 6.9 m/s; the multiples of 6 dominate because 2 x 14.57 / 25 = 1.166 puts the two bogies in phase
for n = 6, 12, ..., while n near 5.8 is cancelled by the 2.16 m wheelbase. The joint dip (V-shaped, 2 m long) is
impulsive, so harmonics up to n = 36 still carry energy; n = 4 (60.6 m/s) and n = 3 (82.5 m/s, outside the range) give
only small peaks. Bounce and pitch hardly change from the rigid car body (dashed line in the figure).

Time-step check (`dt_check.json`), relative error sim / theory - 1:

| v (m/s) | dt 40 us | 20 us | 10 us | 5 us |
|---|---|---|---|---|
| 20.409 bend | -1.66 % | -0.88 % | -0.48 % | -0.27 % |
| 20.409 bounce / pitch | -0.08 / -0.16 % | -0.05 / -0.14 % | -0.04 / -0.13 % | -0.03 / -0.13 % |
| 40.0 bend | -0.77 % | -0.58 % | -0.47 % | -0.41 % |
| 40.0 bounce / pitch | -0.37 / -0.49 % | -0.36 / -0.46 % | -0.36 / -0.45 % | -0.36 / -0.44 % |
| 60.159 bend | -6.39 % | -3.94 % | -2.60 % | -1.89 % |
| 60.159 bounce / pitch | -1.40 / -1.44 % | -1.39 / -1.43 % | -1.38 / -1.42 % | -1.38 / -1.42 % |

The bending amplitude converges at first order in dt towards the theory; what remains at 60 m/s (about -1.2 %) matches
the bounce and pitch error there, the Hertz nonlinearity (wheel force 16 to 214 kN about 71 kN; with a 10 times
shallower dip the bounce error drops to -0.16 %). At the default dt 20 us the bending carries a time-step error of
about 1 % at 20 m/s and 2.7 % at 60 m/s; bounce and pitch are converged. dt was kept at 20 us (real time).

## 6. Native loop and real time (`backend_check.json`)

`rail_run` in `cpp/floating_base/fbase.cpp` now takes the modal coordinates (nm = 0: the rigid car, unchanged results;
binding `rail_run_flex`). Native against the Python reference at 20.4, 11.3 and 38.9 m/s, full runs, every 200th state:
largest differences R 1e-19, p 2e-16 m, tree poses 3e-16 m, track masses 1e-16 m, wheel forces 3e-7 N (of 2e5 N), modal
coordinates 2e-15 (of 4e-4); steady amplitudes agree to 1e-14 relative, and the native runs reproduce `sweep.json` bit for
bit. Tests: `tests/test_floating_base_native.py::test_rail_vehicle_loop_matches_python[False|True]` (rigid and flexible),
and the floating-base suites (35 passed).

Physics-only real-time factor of one native run at 20.4 m/s, machine nearly idle (load 1.5 on 16 CPUs, other users'
jobs): **flexible 3.9 to 4.0**, rigid 4.0 to 4.3 (same session). Video run 3.90 (load 4.3); backend check 3.8 (three
Python runs in parallel); sweep 1.2 to 2.2 (64 runs, 8 in parallel, plus other jobs, load up to 19). Python reference
loop: 0.11.

## 7. Video (`video/README.md`)

`video/video_clean.mp4`, `video/video_detailed.mp4`: 10 s at 1x, 20.409 m/s (largest bending response), the car body drawn
as its FEM mesh, faces white to red by face strain (99th percentile 1.9e-7), elastic deflection x10000, rigid motion x300,
camera from the whole car to a close-up at mid car where the mesh lines fade in.

## Assumptions

* Box geometry, no doors; window size and pitch; body bolsters as stiffer floor (D 100 MN m within +-0.5 m).
* Equivalent wall: membrane = steel sheet of 6.442 mm (tuned to 10 Hz), plate bending D = 5 MN m, the same everywhere.
* Non-structural mass only on the floor and roof nodes, distribution solved for mass, centre-of-mass height and pitch
  inertia; translational only (no rotary inertia of equipment).
* Air springs at y = +-1.0 m, each on the floor nodes within 0.4 m.
* 2 % modal damping; the dampers sized on the rigid car body.
* Mean-axis decoupling to first order (no second-order deformation terms in the inertia).
* First bending 10 Hz target in an 8 to 12 Hz range (range labelled an assumption, see section 1).

## Attempts and failures (in order)

1. Lumped mass of `src/shell/linear.py` with the DOF order wrong (translational and rotary entries mixed): spurious
   modes at 4.8, 9.6, 14.5 Hz in the strip check; fixed before any car body run.
2. Car body without bolsters, `--keep auto` gave four modes (10.0, 21.0, 28.7 Hz and a 39.8 Hz local mode): static ROM
   error at the air springs -11 %, anti-phase harmonic up to 58 %.
3. Bolsters added, but the element group array was a 4-character string type ("bols"), so the bolsters were silently
   absent in one run (identical frequencies gave it away); fixed, then static error -6 %, anti-phase 41 %.
4. Two static correction vectors added: static exact, harmonic errors below 0.5 %. Final ROM.
5. Mode figure with matplotlib 3D axes was unreadable (tiny); redrawn with an own orthographic projection.
6. `--video-states` first crashed writing the index (NumPy arrays in the metadata); the old states had been backed up.
7. Video lines: the z-buffer tolerance 0.03 m hid 95 % of the wall lines at the oblique close-up (the depth map stores
   one depth per triangle); vertex-normal back-face test let floor edges show as ticks; final: face-based back-face test
   and tolerance 0.2 m.
8. Mid-car bending up to -3.9 % below theory at 60 m/s: traced to the time step (first order, section 5) and the Hertz
   nonlinearity, not to the model.
9. `--plot-only` (run twice for the figure labels) rewrites `metrics.json` from the same `sweep.json` (same numbers).

## Not done

* No resizing of the dampers for the flexible body (kept on purpose, see section 4).
* dt not reduced (20 us kept for real time; the bending error it leaves is reported above).
* No ride comfort (Wz, ISO 2631) evaluation of the bending; no lateral dynamics (lateral bending and torsion not excited).
