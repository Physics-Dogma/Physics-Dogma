# Boat on waves: research log

Every attempt is recorded here, failures included, in the order they were made (2026-11-22). Numbers are from the runs
under `examples/n_boat/results/`. No timing here is a timing of record: the GPU was shared with another agent's runs
(cloth) the whole time; rough real-time factors are given only to size the cost.

Engine: the project's free-surface D3Q19 LBM (`src/lbm/warp_engine.py`: TRT, Smagorinsky LES, mass-tracking free
surface of Koerner et al. 2005 / Thuerey 2007, moving oriented boxes with half-way bounce-back and momentum exchange,
displacement pool). New code for this example: `src/marine/` (wave theory, tank, absorbing layer, probes, rigid body,
surface pressure integration) and the scripts in `examples/n_boat/`.

## Stage 1: numerical wave tank

### Method

* Tank: 2-D slice (4 cells in y, periodic), depth h = 0.9 m (the tank of Jung, Chang & Jo 2006), air 0.15 m above the
  still water.
* Wavemaker: piston = a kinematic box of the engine (moving half-way bounce-back: the water receives the paddle's volume
  flux; force on the paddle by momentum exchange). Stroke from the Biesel transfer function,
  H/S = 2 (cosh 2kh - 1) / (sinh 2kh + 2kh) (Biesel & Suquet 1951; Dean & Dalrymple 1991, eq. 6.24), cosine ramp over
  3 periods. Madsen (1971) second-order correction available (`--second-order`), not used for the linear checks.
* Absorbing layer: forcing zone of Peric & Abdel-Maksoud (2016; 2018, Ocean Eng. 147, 132): momentum source
  q_i = gamma b(x) (u_i,ref - u_i), u_ref = 0, on the x and z momentum (all components here), exponential blending
  b = (exp(chi^2) - 1) / (e - 1) (Choi & Yoon 2009), layer thickness 2 wavelengths, gamma = pi omega (the optimum they
  report for 2 wavelengths: "gamma_opt ~ pi omega, which gives C_R < 1 % for x_d = 2 lambda", Sect. 2 of the 2018 paper).
  Applied to the LBM populations by the exact difference method (Kupershtokh 2009) every 8 lattice steps, the source
  integrated exactly over that interval (u <- u exp(-gamma b dt)); `src/marine/lbm_tools.py` (Warp kernel and NumPy
  reference). This is the "equivalent standard method" allowed in the brief instead of Jacobsen's relaxation of u and
  the volume fraction: in the mass-tracking free surface the fill of a cell cannot be relaxed without converting cells,
  and Peric & Abdel-Maksoud show that forcing the momentum alone reaches C_R below 1 %.
* Time step: the lattice phase speed of the wave c dt / dx = 0.05 (c_s = 0.577, so the compressibility correction of
  the dispersion relation, k'^2 = k^2 + omega^2 / c_s^2 in deep water, is 0.4 % on k). Hydrostatic density variation
  3 g_lat h / dx = 0.03 (weakly compressible limit 0.05).
* Analysis (`examples/n_boat/wave_tank.py`): 31 probes over 1.5 wavelengths from 1 wavelength off the paddle; incident
  and reflected waves by least squares with k free (wavelength), Goda & Suzuki (1976) two-probe and Mansard & Funke
  (1980) three-probe separation (spacings 0.25 L and 0.1 L, 0.25 L, as recommended there), window: the last whole
  periods after the front and its reflection from the layer have passed the probes.

### Attempts and results (T = 0.93 s, H = 0.027 m, h = 0.9 m: kh = 4.19, L = 1.350 m, H/L = 0.020; Jung's resonance case)

| run | dx | Smagorinsky | H incident | L fitted | K_R (Goda / Mansard) | 2nd harmonic | cost |
|---|---|---|---|---|---|---|---|
| 1 | 10 mm | 0.10 | 26.9 mm (-0.3 %) | 1.311 m (-2.9 %) | 1.2 % / 0.9 % | 0.47 mm (Stokes bound 0.42) | 0.93x real time, 0.29 M cells |
| 2 | 10 mm | 0.10 | 26.5 mm (-1.8 %) | 1.312 m (-2.8 %) | 0.8 % / 0.6 % | 0.50 mm | 0.95x |
| 3 | 5 mm | 0.10 | 26.1 mm (-3.2 %) | 1.315 m (-2.6 %) | 3.7 % / 2.9 % | 0.77 mm | 0.13x, 1.2 M cells |
| 4 | 10 mm, c dt/dx = 0.025 | 0.10 | 26.3 mm (-2.8 %) | 1.315 m (-2.5 %) | 0.2 % / 0.3 % | 0.51 mm | 0.48x |
| 5 | 10 mm, 42 s | 0.17 | | 1.326 m at 8 s to 1.315 m at 38 s | | | |
| **6** | **5 mm, 42 s** | **0.17** | **26.9 mm (-0.3 %)** | **1.332 m (-1.3 %); 1.341 m (-0.7 %) at 8 s** | **0.5 % / 0.5 %** | 0.46 mm (bound 0.42) | 0.13x, 1.2 M cells |

* Run 1 had a bug: the water was initialised also where the paddle box stands; the engine hands the water of the cells
  a box covers to the surface pool, which raised the still-water level by 19 mm. Fixed (no water in the paddle's cells,
  `TankSettings`); the same rule (`init_exclude`) is used for floating bodies.
* The wavelength was 2.5 to 3 % short in runs 1 to 4, independently of dx and of the time step (run 4). Two checks:
  (a) a free standing wave in a periodic slice (`standing_wave.py`, L = 1.35 m, a = 5 mm) gives the LBM's own dispersion
  error: period +2.9 % (dx 20 mm), +1.4 % (10 mm), +0.3 % (5 mm); without the engine's surface hydrostatic pressure
  correction the period is 38 % off (that correction is essential). (b) In the tank the fitted wavelength shrinks with
  time (run 2: 1.331 m at 8 s to 1.296 m at 38 s, 10 mm). The time-averaged velocity shows a mean current of -2 to
  -3 cm/s in the top 2 cm of the water (an Eulerian mean that linear theory puts at zero below the trough). With the
  Smagorinsky constant 0.0 the lattice is unstable; with 0.17 (Lilly's value for isotropic turbulence, the classical
  constant) the drift of the wavelength is three times smaller (run 5) and run 6 meets the targets. The default is now
  0.17. The cause of the surface current is not identified (most likely under-resolved shear at the surface cells);
  it is an open item.
* Stage 1 result (run 6, dx = 5 mm): wave height -0.3 %, wavelength -0.7 % to -1.3 % (the larger value after 38 s of
  waves), reflection coefficient 0.5 % (both methods), mass conserved to 2e-8. **Passed** (targets: a few %, K_R < 5 %).

## Stage 2: floating box

### The box

Jung, Chang & Jo (2006), "Viscous effect on the roll motion of a rectangular structure", J. Eng. Mech. 132(2), 190-200.
The original paper is behind the ASCE paywall and could not be read here; the data are taken from the study that
reproduces the experiment in detail (Bath OpenFOAM paper, author manuscript HYDROD_D_15_00036R2 at
purehost.bath.ac.uk, its Sect. 3 and Table 3, Fig. 7) and from papers that quote the inertia: 2-D tank 35 m x 0.9 m x
1.2 m, water depth 0.9 m, box 0.3 m (breadth) x 0.9 m (length, the tank width) x 0.1 m (height), draft 0.05 m, hinged
at the centre of gravity at the still-water level, free in roll only, mass 13.5 kg, roll inertia 0.236 kg m^2 (about
the CoG), GM = 0.125 m; free decay from 15 deg: natural period 0.926 s, damping ratio 0.106 (relative decrement method,
which includes the hinge friction according to the Bath authors); flap wavemaker, T = 0.5 to 2.0 s. Roll RAO
phi / (k A) read from Fig. 7 of the Bath paper (experiment points of Jung et al.): omega/omega_N = 0.62: 1.55,
0.67: 1.65, 0.72: 1.72, 0.775: 1.88, 0.85: 2.17, 0.93: 2.8, 1.0: 2.77 to 4.13 (four wave heights), 1.09: 1.65,
1.16: 1.06, 1.33: 0.33 to 0.45, 1.55: 0.1 (omega_N = 6.78 rad/s).

### Linear potential flow (Capytaine 3.0, new conda env `capytaine`)

`examples/n_boat/capytaine_box.py`: the section as a 9 m long box (30 B) in beam seas, per metre values, panels 12.5 mm
in the section and 0.1 m along, two symmetry planes, depth 0.9 m. Roll about the CoG (hinged, roll only): added inertia
0.1248 kg m^2/m, radiation damping 0.187 N m s/m at the natural frequency, natural period **0.911 s** (Jung 0.926 s),
radiation damping ratio **0.035**. Free heave (3 DoF): natural period 0.790 s, radiation damping ratio 0.189. Roll RAO
(hinged): 2.12 at 0.774, 2.68 at 0.848, 7.8 at 1.0, 1.75 at 1.143, 0.44 at 1.327 (omega/omega_N), the inviscid peak
that Jung et al. also show is far above the experiment.

### Coupling and the force on the body

* Rigid body (`src/marine/rigid.py`): 6 DoF with a mask (the hinged box: roll only), explicit partitioned coupling with
  Soding's (2001) artificial added mass for stability; the estimate is Capytaine's added mass at the natural frequency.
* **Attempt: interpolated bounce-back.** With the engine's half-way bounce-back the hydrostatic force on a box jumps by
  rho g A dx when its bottom crosses a cell centre (`buoyancy_check.py`: Fz constant at 2.941 N for drafts 50, 51,
  52 mm, then 3.224 N at 53 mm: errors -3.3 % to +3.8 % against Archimedes for a 0.3 m box at dx = 5 mm), so heave and
  roll restoring are staircases. I added an opt-in Bouzidi-Firdaouss-Lallemand (2001) interpolated bounce-back with the
  Lallemand & Luo (2003) moving-wall term to the moving boxes of the engine (backup `src/lbm/warp_engine.py.bak_2026-11-22boat`,
  the attempt kept in `examples/n_boat/attempts/warp_engine_ibb_attempt.py.txt`). In steady hydrostatics it changed
  nothing (2.941, 2.943, 2.942, 3.228, 3.226 N): at rest the populations next to the wall adjust until the interpolation
  injects no mass, which is the half-way state again. **Failed; the engine was restored to its backup (bitwise).**
* **Adopted: pressure integrated over the exact surface** (stress integration, Inamuro et al. 2000; compared with momentum
  exchange by Mei et al. 2002, J. Comput. Phys. 179, 568). Quadrature points on the exact box surface (spacing dx/2)
  move with the body's exact pose; the wall pressure is the lattice pressure at 1.5 dx off the wall (trilinear over
  liquid and interface cells) extrapolated to the wall with the Neumann condition of the momentum equation,
  dp/dn = rho (g - a_wall) . n; a wall point where it falls below the gas pressure lies above the local surface and
  carries none (`WallPressure` in `src/marine/lbm_tools.py`). The lattice still sees the staircase body (its kinematic
  condition); the force follows the exact geometry. Check (`buoyancy_check.py`, dx = 5 mm, 3 s settle, mean of the
  last 1 s): vertical force within +0.14 to +0.57 % of Archimedes at drafts 50 to 54 mm in steps of 1 mm, roll moment
  at 3 and 10 deg heel within 0.6 % (momentum exchange: -22 % at 3 deg).
* Skin friction is not in the force yet (stage 4); for a box with sharp corners the viscous roll damping is mainly from
  flow separation at the corners, a pressure force that the integration contains.
* Bug found on the way: the tank only updated the obstacles when it had a wavemaker, so the decay tests first ran with
  a box frozen in the lattice. Fixed.

### Roll decay, hinged box, 15 deg (Jung's test)

| run | dx | layers | Soding A44 | T_n | zeta (extinction slope K1 / pi) | zeta per cycle |
|---|---|---|---|---|---|---|
| a | 5 mm | one side, 2.3 m tank | Capytaine | 0.917, 0.914 s | | 0.063, 0.055 (then reflections) |
| b | 5 mm | both ends, 1.5 L | Capytaine | 0.914 s | 0.057 | 0.055 to 0.063 |

Experiment 0.926 s and 0.106; OpenFOAM laminar (Bath) 0.916 s and 0.077; Capytaine 0.911 s and 0.035 (radiation only).
| c | 2.5 mm | both ends | Capytaine | 0.915 s | 0.061 | 0.060 to 0.074 (first cycles), 4.1 M cells, 0.019x |
| d | 5 mm, 4 s | both ends | 0 | 0.912 s | 0.067 | |
| e | 5 mm, 4 s | both ends | 2 x Capytaine | 0.912 s | 0.060 | |

Result: natural period 0.915 s at 2.5 mm (experiment 0.926 s: -1.2 %; Capytaine 0.911 s). Damping ratio 0.057 (5 mm) and
0.061 (2.5 mm) against 0.106 measured: **40 to 45 % low**. It contains the radiation damping (0.035) and a viscous part of
0.022 to 0.026 that the experiment puts at about 0.07. Part of the measured value is hinge friction (the Bath authors say
so; their laminar OpenFOAM gives 0.077). The resolution trend is upward but slow. Sensitivity to Soding's estimate:
0.060 to 0.067 for 0 to 2 x the added inertia (4 s runs, the fitted range differs slightly), so the explicit coupling adds
an uncertainty of about +-6 % on zeta here; the period does not change.

### Roll in regular waves, hinged box (dx = 5 mm, 1.9 to 3 M cells)

Incident wave from the Mansard & Funke probes one wavelength off the paddle in the window before the box's reflection,
re-reflected by the paddle, comes back (`analyze_rao.py`); roll amplitude in the window before the re-reflection reaches
the box (the paddle has no active absorption; the 35 m flume of the experiment had a beach).

| T [s] | H [mm] | omega/omega_N | incident H [mm] | roll [deg] | LBM phi/(kA) | experiment (Fig. 7) | Capytaine | OpenFOAM (Bath) |
|---|---|---|---|---|---|---|---|---|
| 1.2 | 60 | 0.772 | 60.0 | 9.3 | **1.91** | 1.88 | 2.12 | 1.93 |
| 0.93 | 16 | 0.996 | 16.0 | 10.3 | **4.83** | 2.77 to 4.13 (4 heights, the smallest height gives the largest) | 7.8 | 4.0 |
| 0.93 | 32 | 0.996 | 32.0 | 16.1 | **3.83** | | 7.8 | 2.83 to 3.05 |
| 0.7 | 29 | 1.32 | 29.9 | 1.6 to 2.8 (not steady) | **0.39** (window 11-16.5 s) | 0.33 to 0.45 | 0.44 | 0.2 to 0.3 |

Away from resonance the LBM matches the experiment within the scatter (1.91 against 1.88; 0.39 within 0.33 to 0.45).
At resonance it is 17 % (H = 16 mm) and about 25 % (H = 32 mm) above the largest measured values, consistent with the
low viscous damping of the decay test; it reproduces the measured trend (RAO falls with wave height, nonlinear viscous
damping) that potential flow (7.8) cannot.

### Free heave (box free in heave only, released 10 mm above equilibrium)

The explicit coupling became unstable after 1.5 s: the added mass in heave is 2.1 times the box's mass (Capytaine
A33 = 31.5 kg/m against 15 kg/m), the force jumped between 0 and 6 N per control step and the box was thrown out of the
water. The first 1.5 s (before the instability) gave a period of 0.75 to 0.8 s (Capytaine 0.790 s) and strong decay. Doubling
Soding's estimate made it worse. Fix: a sub-iterated (implicit) coupling, `FloatingBody.implicit` in
`src/marine/coupling.py` (Aitken relaxation, as the soju bomb glass), see below.

## Stage 3: model hull (Wigley III, 1 m)

### Choice and data

The boat size became free (user, 2026-11-22: sailing, no arm). Chosen: the Wigley hull forms of Journee (1992), "Experiments
and calculations on 4 Wigley hull forms in head waves", Delft University of Technology, Ship Hydromechanics Laboratory,
report 0909 (read in the original: archived copy of the PDF and the data files 0909-DUT-92.zip on Journee's former TU Delft
page, via web.archive.org; the TU Delft repository was down). The hull is analytic (Sect. 2 of the report), the data are
tabulated (Table 8: heave and pitch in head waves at Fn 0.2, 0.3, 0.4; Table 10: zero speed; still-water resistance in Sect.
2), and 3-D panel codes and strip theory are compared in the report. Model III (Cm = 0.667, L/B = 10, the simpler form
eta = (1 - zeta^2)(1 - xi^2)(1 + 0.2 xi^2)) scaled from 3 m to L = 1 m (Froude similarity): B = 0.1 m, draught 62.5 mm,
volume 2.889 L (Journee 0.0780 m^3 at 3 m; the quadrature of the formula gives 0.07800), KG 56.7 mm, k_yy 0.25 m. Tank in
proportion to the Delft No. 1 tank (4.22 m x 2.5 m for the 3 m model): 1.41 m wide, 0.83 m deep. Wave amplitude 6.7 mm
(Journee's 2 cm at 3 m).

Lattice: dx = 10 mm (beam 10 cells, draught 6 cells), 9.2 M cells; hull as 762 boxes (slabs of 10 mm along x and z, the
half breadth of the slab centre; the above-water part wall-sided to a deck at 1 draught freeboard); the force from the
pressure on 10 400 points of the exact surface; free heave and pitch, the other DoF held (as in the experiment); Soding's
estimate from Capytaine. Rough cost 0.04x real time when alone on the GPU (6 min for 14 s).

### Zero speed, head waves (Journee Table 10-III)

Capytaine (same geometry, 1 440 panels, depth 0.83 m) agrees with the experiment within about 10 % (heave 0.281 / 0.475 /
0.613 / 0.773 at lambda/L 1.0 / 1.25 / 1.5 / 2.0 against measured 0.29 / 0.45 / 0.57 / 0.74; pitch theta L / (2 pi zeta_a)
0.528 / 0.561 / 0.535 / 0.453 against 0.57 / 0.63 / 0.57 / 0.50).

A first run measured the incident wave with probes on the cell row next to the side wall: 7.6 mm instead of 6.7 mm (the
side-wall row is not representative: the hull's diffracted waves form cross-tank standing waves there). The probes were
moved to the centre line (`WaveTank.probes`, default since then); runs before that are marked "wall probe" below and their
RAOs are also given with the target amplitude.

| lambda/L | probes | incident zeta_a [mm] | LBM heave z_a/zeta_a | measured | Capytaine | LBM pitch theta_a L/(2 pi zeta_a) | measured | Capytaine |
|---|---|---|---|---|---|---|---|---|
| 1.0 | centre | 6.56 | **0.266** | 0.29 | 0.281 | **0.454** | 0.57 | 0.528 |
| 1.25 | wall (first run) | 7.62 (6.7 target) | 0.406 (0.46 with the target) | 0.45 to 0.47 | 0.475 | 0.472 (0.54) | 0.62 to 0.64 | 0.561 |
| 1.25 | centre (rerun) | 6.20 | **0.499** | 0.45 to 0.47 | 0.475 | **0.580** | 0.62 to 0.64 | 0.561 |
| 1.5 | centre | 6.87 | **0.573** | 0.57 | 0.613 | **0.497** | 0.57 | 0.535 |
| 2.0 | wall (first run) | 7.02 (6.7 target) | 0.691 (0.72) | 0.74 | 0.773 | 0.421 (0.44) | 0.50 | 0.453 |

Heave: within 8 to 10 % of the experiment (and of Capytaine). Pitch: 7 to 20 % below the experiment (7 % at lambda/L 1.25
with the centre-line probes) and up to 14 % below Capytaine. Likely causes, not separated yet: the hull is 6 cells deep and 10 cells wide, so the staircase body that the
water sees is fuller at the ends than the fine Wigley ends (the boxes keep the half breadth of a slab's centre, the
lattice voxelises cell centres) and the pitch excitation comes from the ends; the force uses the exact surface, but the
diffraction pressure is that of the staircase body. A finer lattice near the hull is the remedy (the brief's "grid
refinement near the hull"): the engine's two-level refinement (fine at the surface and walls, coarse inside the water)
does not help the resolution at the hull, it only saves cost in deep water, and the absorbing layer acts on the fine
populations only (it would not damp the coarse cells), so it was not used; a local refinement around the hull is not
available in the engine. Open item.

### Free heave of the box with the implicit coupling (stage 2 continued)

Sub-iterated coupling, 2.45 iterations per step on average, 0.063x real time (explicit: 0.17x): stable over the whole
4 s. Released 10 mm above equilibrium: first period 0.74 s (zero up-crossings; after two cycles the amplitude is below
0.3 dx and the period is not measurable), damping ratio of the first cycle 0.23 (peaks 9.8, 2.2 mm). Capytaine: 0.790 s
and 0.189 (radiation only). The period is 6 % short, the damping 20 % higher than the radiation damping (the corners shed
vortices, as in roll). With only two measurable cycles both numbers are rough.

## Stage 4: wall model

### Method

A wall-stress model (the WMLES class reviewed by Larsson, Kawai, Bodart & Bermejo-Moreno 2016, Mech. Eng. Rev. 3,
15-00418), opt-in in the engine (`WarpLBMSolver.wall_model`, prm `_P_WM`; backup `warp_engine.py.bak_2026-11-22boat`):
in every liquid cell next to a wall (static or moving box), the tangential velocity relative to the wall of the last step
gives u_tau by Spalding's (1961) law at the distance y = dx/2 of the half-way wall (kappa 0.41, B 5.2); the cell receives
the wall stress as a force -rho u_tau^2 A t (A: the cell's wetted area, 6 |sum w_i c_i| over its wall links, 1 on a flat
face), and its bounce-back is made tangentially stress-free by adding the cell's tangential slip velocity to the moving-wall
term (so that the wall exerts only the modelled stress). The hull force gets the same law's friction at the pressure
sample points (`WallPressure.friction`).

Bitwise check of the engine with the model off: a moving, rotating box in a free-surface lattice, 320 steps, with and
without the two-level refinement: f, flags, mass and impulse identical to the backup engine (0.0 difference). The
project's LBM tests (test_lbm, test_lbm_refine, test_lbm_ports, test_fluid_stir, test_bluevua, test_soju_bomb) pass.

Attempts before it (all in the engine, recorded in `examples/n_boat/attempts/`):
1. Eddy-viscosity wall function (the first cell's viscosity set so that nu u_t / y = u_tau^2, as finite-volume wall
   functions): the bulk flow of the channel collapsed. With the half-way bounce-back the wall stress is not
   nu u_1 / (dx/2): the bounce-back is a no-slip constraint whatever the cell's viscosity. Failed.
2. Reconstruction of the first cell's populations from the law (Malaspinas & Sagaut 2014 style, velocity from the second
   cell, regularised non-equilibrium part): with the relaxation time of the law's viscosity the wall transmitted about
   10 % of the modelled stress (the bulk accelerated); with tau = 1 + 3 nu_eff (post-collision stress equal to the law's)
   the friction was about 12 times too high. The cause is the mismatch between the reconstructed cell and the
   Smagorinsky viscosity of the second cell (mixing length 0.17 dx against the log law's kappa y = 0.6 dx). Failed.
3. Wall-stress model (above): adopted.

### Channel flow against the log law (`channel_wm.py`)

Periodic channel, 2 delta = 0.1 m, driven by a body force with u_tau = 0.04 m/s (Re_tau = 2000), Smagorinsky 0.17, 50 delta/u_tau
simulated, mean of the second half.

| cells across | y+ of the first cell | wall model | U_b / Dean (1978) | u+ first cell / log law |
|---|---|---|---|---|
| 20 | 100 | off | -51 % | -92 % (u+ 1.3 against 16.4) |
| 20 | 100 | on | **+5.3 %** | **+4.7 %** |
| 40 | 50 | on | +9.8 % | +4.7 % |

With the model the first cell sits on the log law within 5 % and the bulk velocity within 5 to 10 % of Dean's correlation;
above the first cells the profile lies 1 to 3 u+ above the log law (the coarse LES carries too little of the stress as
resolved turbulence, the known log-layer mismatch of wall-modelled LES). Passed for the first-cell law; the outer profile
is an open item.

### Wigley III resistance, Fn = 0.2 (`resistance.py`, dx = 10 mm, 11.1 M cells, free sinkage and trim, mean of the last 2 L)

Reference: Journee's measured 3.42 N for the 3 m model gives C_T = 0.00430; with the ITTC-1957 line (C_F = 0.00378 at
Re 2.85e6) the residuary C_R = 0.00052, so the 1 m model (Re 6.3e5, C_F = 0.00520) should have C_T = 0.00572 (fully
turbulent, as with turbulence stimulators).

| run | C_T | C_F (friction of the wall law) | pressure part | sinkage | trim |
|---|---|---|---|---|---|
| wall model on | 0.00766 (+34 %) | 0.00380 (ITTC-57: 0.00520, -27 %) | 0.00387 (C_R 0.00052: 7 times) | -0.78 mm | -0.01 deg |
| wall model off (the law evaluated at the same points for the friction) | 0.00602 | 0.00167 | 0.00435 | -1.14 mm | -0.05 deg |

* Friction: with the wall model in the lattice the friction is 27 % below the ITTC-57 line (a correlation line, about 5 %
  above flat-plate friction at this Reynolds number). The boundary layer is 2 to 3 cells thick at dx = 10 mm (about 26 mm
  at the stern by the 1/7-power estimate), far below the 10 or more cells a wall-modelled LES needs. Without the model in the
  lattice the no-slip bounce-back slows the near-wall water so much that the same law gives only 0.00167: the model in the
  flow raises the friction 2.3 times towards the correlation. Partly passed.
* Pressure resistance: 7 to 8 times the measured residuary resistance. The lattice sees the hull as boxes of 10 mm length
  with the half breadth of the slab's centre: the bow is a staircase of 10 mm steps, whose stagnation pressures the
  exact-surface integration picks up. Not passed: the remedy is a finer lattice at the hull or a sub-cell wall (the
  interpolated bounce-back of stage 2 changes the moving-wall kinematics and may help here, where the flow moves; not
  tried for lack of time). The total C_T is 34 % high.
* Roll damping with the wall model: not rerun (for the box with sharp corners the damping is dominated by separation).

## Stage 5: self-propelled boat in waves (`boat.py`)

The brief changed (user, 2026-11-22): no Panda; a boat under way in waves, with propeller and rudder, straight course in
head and beam seas and a turn.

### Model

* Hull: the Wigley III form of stage 3 at L = 1 m, now free in all 6 DoF. Journee's KG (0.907 d) gives GM_T = -3.5 mm (his
  models were held in roll), so the model is ballasted to KG = 0.5 d = 31 mm: GM_T = +22 mm, roll period about 0.6 s
  (k_xx = 0.4 B). Mass 2.89 kg, k_yy = k_zz = 0.25 L.
* Propeller: actuator disk of 45 mm diameter 30 mm behind the stern, 0.6 d deep, hub ratio 0.2, Hough & Ordway (1965)
  radial thrust distribution r* sqrt(1 - r*), no swirl; the thrust is the control input of a PI speed autopilot (the
  revolutions of a real model). Body-force propellers are the practice of self-propulsion and manoeuvring CFD when the
  blades are not resolved (e.g. Carrica et al. 2013, J. Mar. Sci. Technol. 18, 166, turning and zigzag of a surface
  combatant with URANS).
* Rudder: 50 mm span, 40 mm chord (aspect ratio 1.25), 75 mm behind the stern; normal force of the MMG standard method
  (Yasukawa & Yoshimura 2015, J. Mar. Sci. Technol. 20, 37): F_N = 1/2 rho A_R U_R^2 f_alpha sin(alpha_R), Fujii's
  f_alpha = 6.13 Lambda / (Lambda + 2.25); U_R and the inflow angle come from the lattice velocity one chord ahead (in
  the propeller slipstream and the hull's wake), so the MMG wake and flow-straightening coefficients are not needed; F_N
  acts on the hull at the rudder and minus F_N on the water in the rudder's cells (a body-force lifting surface). Rudder
  rate 20 deg/s.
* Course autopilot (PD on the heading), scenario: start at rest in the wave field (the basin starts with the paddle's linear
  wave already in it, `init_wave`, so the boat is in waves from the first frame), 0.6 m/s (Fn 0.19) into head seas,
  rudder 30 deg to port at 7 s, course held again after 90 deg of turn (beam seas), end at 16 s or when the boat comes
  within 0.9 m of a wall.
* Basin: 9.5 m x 6 m x 0.5 m deep, piston at x = 0, forcing zone of 2 wavelengths at the far end and 0.5 m along the side
  walls; waves lambda = 1.25 m (T = 0.90 s), H = 40 mm (H/lambda = 3.2 %). dx = 12.5 mm: 760 x 480 x 50 = 18.2 M cells;
  the hull is 8 cells wide and 5 deep.
* Coupling: sub-iterated (implicit); the explicit scheme with Soding's added mass went unstable for the free box in heave
  (added mass 2.1 times the mass) and the boat's sway and yaw added masses are of the same ratio.

### What is validated and what is not

* Validated in the earlier stages: the waves (stage 1), the coupling and the pressure force (stage 2), the hull's heave and
  pitch response at zero speed (stage 3), the wall model in a channel (stage 4).
* Not validated: the manoeuvre itself. Free-running data (turning circle, zigzag) exist for benchmark hulls such as the
  KCS (SIMMAN 2008 / 2014, FORCE Technology and IIHR models of 2.7 to 4.4 m) but not for the Wigley hull, and the KCS
  geometry (IGES surfaces from the SIMMAN workshop) was not available offline here; a KCS model at the scale of this
  basin (L = 1 m, 1 cm cells) would also need a resolved stern and a propeller about 4 cells wide. The propeller and the
  rudder are standard engineering models whose coefficients come from the literature, not from a fit to this boat.
  Consistency checks available from the run: thrust against the stage-4 resistance at the same speed, and the rudder
  normal force against the MMG formula with the measured inflow.

## Cost and real time (rough, GPU shared the whole time, no timing of record)

| run | cells | dx | coupling | rough real-time factor |
|---|---|---|---|---|
| 2-D wave tank | 0.29 M | 10 mm | - | 0.93x |
| 2-D wave tank | 1.2 M | 5 mm | - | 0.13x |
| 2-D hinged box, roll decay | 1.0 M | 5 mm | explicit | 0.14x to 0.34x |
| 2-D free box, heave decay | 1.0 M | 5 mm | implicit, 2.45 iterations | 0.063x |
| 3-D Wigley tank, zero speed | 9.2 M | 10 mm | explicit | 0.04x |
| 3-D resistance run | 11.1 M | 10 mm | explicit, towed | 0.035x |
| 3-D basin, self-propelled boat (`boat.py`) | 12.8 M | 12.5 mm | implicit | 0.007x |

The lattice alone runs at about 1 G cell updates per second on the shared RTX 5070 Ti; one simulated second of the boat
scene needs 41 G updates (12.8 M cells, 3200 steps), times about 2.5 for the sub-iterations: about 140 s of GPU time
per simulated second. Real time is two orders of magnitude away. The project rule asks for a reduced model in that case:
not built here. The obvious one for seakeeping and manoeuvring is a Cummins-equation model (impulse-response radiation
forces, excitation and the viscous damping identified from LBM decay and wave runs as in stages 2 and 3) with MMG
manoeuvring terms identified from LBM captive runs; it would run thousands of times faster than real time, but each of
its coefficients needs the LBM runs of this report at the right resolution first. Open item, the user's call.

### The LBM run (`boat.py --full --video`, results/sail/)

Basin 8 m x 5 m x 0.5 m (first planned 9.5 x 6 m: 18.2 M cells ran at 0.005x, about 50 min for the scenario, over the 30 min
limit; stopped and reduced), forcing zone 1.6 wavelengths at the far end, 0.5 m along the sides, dx 12.5 mm, 640 x 400 x 50 =
12.8 M cells, implicit coupling. A first try with the boat 0.15 m from a side layer showed a 4 % port/starboard pressure
asymmetry (the layer damps the wave next to the hull); the boat was moved 1 m away from it.

Result: 8.85 s simulated (stopped when the boat came within 0.9 m of the paddle end, before the beam-sea leg), 0.005x real
time (about 30 min). Head seas, t = 2.5 to 6 s: speed 0.625 m/s (Fn 0.20), mean thrust 0.50 N (the calm-water LBM resistance
at 0.6 m/s is 0.16 N at this dx: the rest is added resistance in the 40 mm waves and the thrust deduction, not separated),
pitch 5.6 deg rms, heave 15 mm rms, roll 3.2 deg rms (rolling in head seas: the boat's roll period, 0.65 s, is close to half the
encounter period, 1.4 x 0.62 s, a parametric excitation, plausible but not checked further). Turn: 22 deg of heading in the
2.85 s after the rudder order (30 deg at 20 deg/s). Videos: results/sail/video_clean.mp4, video_detailed.mp4 (8.9 s, 1x).
Not validated against a manoeuvre (see above).

## Roll damping 40 % low (box of stage 2): investigation

All at dx = 5 mm, hinged box, 15 deg (exp. zeta 0.106, OpenFOAM laminar 0.077):

| change | zeta (K1 / pi) |
|---|---|
| reference (Smagorinsky 0.17, explicit, no wall model) | 0.057 |
| dx 2.5 mm | 0.061 |
| implicit coupling | 0.059 |
| Smagorinsky 0.10 | 0.051 |
| Smagorinsky 0.05 | unstable (the lattice blows up) |
| wall model on (lattice and force) | 0.052 |
| Soding estimate 0 / 2 x | 0.067 / 0.060 (shorter runs) |

None closes the gap. The coupling is not the cause (implicit = explicit within 3 %). The damping falls with less eddy
viscosity and with the wall model (less friction-like dissipation in the separated layers), and rises slowly with
resolution: the vortices shed at the box's corners are under-resolved (draft 10 cells at 5 mm). Part of the measured 0.106 is
hinge friction (Bath authors); the laminar OpenFOAM at 5 mm x 2.5 mm refined cells gets 0.077. Conclusion: the LBM roll damping
of sharp-cornered sections is 20 to 25 % below a resolved viscous CFD and 40 to 45 % below the experiment at affordable
resolution. The reduced model inherits this through its viscous roll damping (identified from an LBM decay); a correction
from the experiment would be a calibration, not done.

## Reduced model (user decision 2026-11-22: real time by default, the LBM the reference)

(First session. Superseded in part by the second session below, R1 to R6: the roll comparison, the viscous roll damping, the
Capytaine data, the manoeuvring coefficients and the speed; the numbers here are kept as they were.)

`src/marine/reduced.py`, `boat.py` (default path; `--full` runs the LBM). Equations and sources in the module docstring:
Cummins (1962) 6-DoF with A_inf and the retardation kernels from Capytaine (`capytaine_boat.py`: the boat, KG = 0.5 d, depth
0.5 m, 40 frequencies 2 to 25 rad/s, 9 headings), kernels realised by ERA state-space systems (order 8), wave excitation from
Capytaine's X(omega, beta) at the encounter position, linear hydrostatics, viscous roll damping and MMG manoeuvring terms
from LBM runs. Identification: `captive.py` (LBM runs on the boat's lattice) and `identify.py` ->
`results/rom/coefficients.json` (every coefficient with its source, the unidentified ones listed).

Identified (LBM unless noted):

| coefficient | value | source |
|---|---|---|
| A_inf | diag 0.023, 2.71, 2.00, 0.001, 0.071, 0.219 | Capytaine via Ogilvie's relation (the panel code's own infinite-frequency solution was inconsistent between two calls, see below) |
| K(t), X(omega, beta) | | Capytaine |
| C_T | 0.00592 | towed at 0.6 m/s, dx 12.5 mm (dx 10 mm gave 0.0077: the resistance is not grid converged) |
| Y'_v, N'_v | -0.612, -0.189 | oblique towing at 10 deg (linear through the origin, offset of the 0 deg run removed) |
| Y'_r, N'_r | +0.018, -0.075 | pure yaw (planar motion), r' = 0.31 |
| B44, B44q | 0 (linear viscous), 0.0088 N m s^2 | roll decay from 10 deg: zeta = 0.063 + 0.55 phi_a; its linear part (0.0082 N m s) is below Capytaine's radiation damping (0.0168 N m s), so the linear viscous part is set to 0 |
| eps (1 - w_P), kappa | 0.48, 0.475 | rudder inflow of the self-propelled LBM run (straight part), rms error 0.043 m/s |
| gamma_R, l_R | not identified (fit 2.31: unphysical); 1 and -0.575 used (no flow straightening, geometric position) | |
| t_P, nonlinear hull terms, a_H, x_H, wave drift forces | not identified, 0 | listed in coefficients.json |

Problems met: (1) Capytaine's assembled dataset carried the infinite-frequency problems as an extra water depth and the
result order is not the problem order (the first infinite-frequency extraction picked wrong rows): the loader handles it, and
A_inf is computed from Ogilvie's relation (consistent with the dataset's infinite-frequency slice within 15 %). (2) The
first kernel selection dropped the roll kernel (threshold relative to the largest kernel): per-pair threshold now.

Validation (`rom_validate.py`, results/rom/validation.json):

* State-space kernels against the direct convolution (the Python reference): impulse responses within 0.5 to 6.7 % (heave
  the largest), the beam-sea response of heave, roll, pitch within 2.0 %, 0.2 %, 0.4 %.
* Journee's Wigley III at zero speed (Capytaine of that hull, KG 0.907 d, depth 0.83 m; LBM runs of stage 3 never used by the
  model): heave 0.280 / 0.472 / 0.609 / 0.769 at lambda/L 1.0 / 1.25 / 1.5 / 2.0 (experiment 0.29 / 0.45 / 0.57 / 0.74, LBM 0.266 /
  0.499 / 0.573 / 0.691): within 7 % of the experiment, 5 to 11 % of the LBM; pitch 0.521 / 0.557 / 0.533 / 0.451 (experiment 0.57 /
  0.63 / 0.57 / 0.50, LBM 0.454 / 0.580 / 0.497 / 0.421): 9 to 12 % below the experiment, within 4 to 15 % of the LBM.
* Roll decay from 5 deg (the LBM decay from 5 deg was not used): LBM peaks 6.1, 5.1, 3.5, 2.3, 1.8 deg at a half period of
  0.30 s; reduced model 3.4, 2.2, 1.5, 1.0, 0.7 deg at 0.36 s. **Fails**: the potential-flow roll added inertia and radiation
  damping of this slender, low-KG hull are about twice what the LBM decay shows (LBM virtual inertia 0.0067 kg m^2 from its
  period, Capytaine's added inertia about 0.002 to 0.005 kg m^2 depending on frequency; Capytaine's radiation damping alone
  gives zeta 0.13 against the LBM's total 0.063 at small amplitude). Either the LBM under-resolves the roll radiation of a hull
  8 cells wide and 5 deep, or the panel model is off (its mesh is 50 x 10 panels a side); not resolved. The first LBM peak
  (6.1 deg from 5 deg) shows a start-up transient of the LBM decay as well.
* The self-propelled LBM run replayed with its thrust and rudder histories: pitch 5.0 deg rms (LBM 5.5), heave 16.9 mm rms
  (LBM 14.1), roll 0.6 deg rms (LBM 3.0: the parametric roll of the LBM run is not reproduced), speed 0.82 m/s at the end
  against 0.57 m/s (no added resistance in waves and no thrust deduction in the model), heading change 4 deg against 29 deg
  after the rudder order (the turn is too slow; the rudder inflow and the hull's r-derivatives come from short or single runs).
  Track error 0.8 m rms. The time histories are not comparable phase by phase (the positions drift apart).

Cost: the reduced model runs at about 110x real time in Python on the CPU (0.01 s step; the GPU only draws), against 0.005x
for the LBM basin: real time by default. Drawn in its videos: the incident wave from linear theory only, no radiated or
diffracted waves, no wake (results/sail_rom/, 20 s).

## Boat-following LBM window (user request 2026-11-22): not done in the first session (done in the second: R6)

Not implemented in this session. What it needs: shifting all engine arrays by whole cells on the GPU (f, flags, mass, rho, u,
phi, obstacle ids, tile marks, the droplet list), filling the new strip with the incident wave's state, and forcing zones at
the window edges that impose the incident wave (u_ref from linear theory instead of 0) and absorb the outgoing waves; the
mass-tracking free surface cannot be relaxed towards a target level without converting cells, so the zone would force the
momentum only, as the absorbing layer here (Peric & Abdel-Maksoud 2018 show this is enough for absorption; for generation it
is untested). Its validation against the full basin and its cost are open.

## Second session (2026-11-22/23): roll of the reduced model, manoeuvring terms, boat-following window

Order of the work: R1 to R3 (roll) were done first, as the first brief asked. During the session the user changed the priorities
(2026-11-23): an irregular, multi-directional sea as the default (R4), then the turn (R5); roll only needs to be present and
plausible (the deeper roll study stopped there); the window last (R6). The sections are numbered in the order of the work.

System throughout (unless stated): the boat of `boat.py`, Wigley III form at L = 1 m, B = 0.1 m, d = 62.5 mm, 2.889 kg,
KG = 0.5 d = 31.25 mm, GM_T = 21.9 mm, k_xx = 0.4 B (I_xx = 0.00462 kg m^2), water depth 0.5 m. The GPU was shared with
this session's own parallel runs (and the CPU with another agent), so every cost below is rough.

### R1. Which side is wrong in the roll disagreement (potential flow against the LBM)

**Capytaine was converged, but had no lid.** `capytaine_roll.py hull`: cosine-spaced half meshes (finer at the ends, the
water line and the keel) mirrored by the xOz symmetry, roll, sway and yaw about the CoG, 23 frequencies 5 to 16 rad/s:

| panels (2 nx nz) | hinged roll: T_n with A44(omega_n) | hinged: response peak | hinged: zeta (half power) | free roll (sway, yaw free): peak | free: zeta |
|---|---|---|---|---|---|
| 250 (25 x 5) | 0.669 s | 0.715 s | 0.117 | 0.618 s | 0.038 |
| 1 000 (50 x 10) | 0.673 s | 0.718 s | 0.115 | 0.621 s | 0.038 |
| 4 000 (100 x 20) | 0.673 s | 0.716 s | 0.113 | 0.621 s | 0.038 |
| 10 240 (160 x 32) | 0.672 s | 0.715 s | 0.113 | 0.621 s | 0.038 |

Converged to < 0.5 % from 1 000 panels. The first session's `capytaine_boat.py` asked Capytaine for a lid with
`generate_lid(z = -0.01 d)`, which returned an **empty lid** for this slender mesh (default face size; the body was built with
the warning "lid mesh is empty and ignored"), so its runs had no irregular-frequency removal. An explicit structured lid on the
interior water plane (`half_lid`) changes A44 and B44 by less than 0.5 % at 8 to 22 rad/s (the first irregular frequency of a
0.1 m wide section is above the roll band), so the old coefficients were not contaminated, but the lid is now in.
`capytaine_boat.py` was rerun on the converged mesh (100 x 20, cosine) with the lid, 57 frequencies 2 to 30 rad/s, and stores the
Froude-Krylov part separately (`boat_kg0.5_h0.5_v2.json`, `boat_kg0.9067_h0.83_v2.json`; the old files are kept).

The large potential-flow roll damping is physical for this hull: the roll axis (the CoG) is half a draught below the water
line of a narrow, deep section (B/d = 1.6), so the hinged roll sways the water line by 0.5 d phi and radiates like a sway
motion; free, the hull sways under the roll and the radiation drops to zeta 0.038 (the "roll centre" moves up). Hinged and free
are therefore very different systems; the first session compared hinged decays only.

**LBM resolution, 2-D section** (`roll_section.py`): the midship section (parabola, B = 0.1 m, d = 62.5 mm, KG = d/2, k = 0.4 B)
in a 2-D slice, hinged roll decay, against Capytaine's 3 m prism of the same section (`capytaine_roll.py section`, per metre:
T_n 0.607 s, response peak 0.688 s, zeta 0.184, mesh converged between nz 10, 16 and 20) and its Cummins time-domain decay
(`roll_section.compare`, 70 frequencies 1.5 to 36 rad/s):

| dx | cells across the beam | peaks from 5 deg [deg] | half periods [s] |
|---|---|---|---|
| 12.5 mm | 8 | 5, 4.58, 3.06, 2.08, 1.89, 2.05 (then a self-sustained roll of about 2 deg) | 0.27, 0.27, 0.28, 0.27 |
| 6.25 mm | 16 | 5, 3.97, 2.15, 0.84, 0.21 | 0.27, 0.28, 0.29 |
| 3.125 mm | 32 | 5, 3.78, 1.95, 0.90, 0.40 | 0.27, 0.31, 0.34 |
| 1.5625 mm | 64 | 5, 3.81, 2.02, 1.01, 0.50, 0.24 | 0.27, 0.31, 0.34, 0.35 |
| Capytaine (Cummins, radiation only) | | 5, 3.78, 2.19, 1.24, 0.72, 0.42 | 0.28, 0.33, 0.35, 0.35 |

From 2 and 10 deg at 1.5625 mm the ratios of successive peaks are the same as from 5 deg within 3 % (2, 1.53, 0.77, 0.38;
10, 7.57, 3.98, 1.98): linear. The 2-D lattice converges (3.125 and 1.5625 mm agree within 5 % on every peak) to a decay 3 %
shorter in period and more damped than potential flow: zeta per half cycle 0.22 against 0.17, an amplitude-independent excess
of about 0.05. Ikeda's eddy and friction parts for this section are below 0.005 at 5 deg, so the excess is not explained by the
empirical viscous components; it is either a viscous effect at model scale that Ikeda's formula (fitted to sections with a
bilge) does not contain, or a property of the lattice's free surface next to a moving wall (not separated: open). The
least-squares fit of extra linear and quadratic damping to the LBM decay did not move off zero (the phase drift of the 3 %
period difference dominates the residual), so it is quoted as the peak ratio above. At 8 cells across the beam the lattice
adds energy to the roll instead of radiating it.

**LBM resolution, 3-D boat** (`captive.py roll --roll-mode hinged|free --dx`, implicit coupling, from 5 deg; LBM half periods
from the peak spacing):

| case | dx | peaks [deg] | half period | reduced model (Capytaine v2 + Ikeda's viscous parts), same release |
|---|---|---|---|---|
| hinged | 12.5 mm (first session, explicit) | 5, 6.08, 5.08, 3.50, 2.27, 1.78 | 0.30 s | |
| hinged | 12.5 mm | 5, 5.91, 4.50, 2.95, 1.74, 1.25, 1.05, 0.96 | 0.293 s | 5, 3.77, 2.51, 1.72, 1.20, 0.84; 0.360 s |
| hinged | 6.25 mm | 5, 4.21, 2.93, 2.22, 1.76, 1.41, 1.15, 1.01 | 0.364 s | 5, 3.77, 2.51, 1.72, 1.20, 0.84; 0.360 s |
| free (6 DoF) | 12.5 mm | 5, 5.60, 5.24, 4.62, 3.76, 3.22, 2.76, 2.27 | 0.282 s | 5, 4.33, 3.73, 3.21, 2.76, 2.37, 2.05, 1.78; 0.311 s |
| free (6 DoF) | 6.25 mm | 5, 4.60, 4.05, 3.68, 3.30, 2.96, 2.73, 2.49 | 0.312 s | 5, 4.33, 3.73, 3.21, 2.76, 2.37, 2.05, 1.78; 0.311 s |

(22.4 M cells at 6.25 mm; 7 min for the hinged 4 s, 14 min for the free 3 s, shared GPU.)

**Answer.** The potential-flow side is right for the roll inertia and the period, the LBM at the boat's dx (12.5 mm, 8 cells
across the beam) is wrong:
* Halving dx moves the LBM roll period onto potential flow: hinged 0.586 s to 0.728 s (Capytaine 0.715 s, reduced model
  0.720 s), free 0.564 s to 0.624 s (Capytaine 0.621 s, reduced model 0.622 s: 0.3 %). The 2-D section shows the same
  convergence towards Capytaine's period (within 3 %) at 32 and 64 cells across the beam.
* At 12.5 mm the lattice gains energy at the release (the first peak 5.9 deg from 5 deg, hinged; 5.6 deg free) and keeps a
  self-sustained roll of about 1 to 2 deg in calm water (2-D: about 2 deg). Its "small damping" of the first session was this
  energy input, not physics.
* The damping is not converged in 3-D at 6.25 mm: the LBM's free decay has zeta about 0.033 per half cycle against the
  reduced model's 0.048 (radiation 0.038, friction 0.002, eddy about 0.008 at 3 deg); its small-amplitude damping is still
  below the radiation damping alone, so it cannot be used to identify the viscous part. The converged 2-D section is more
  damped than potential flow, not less.
* Literature: for ship sections, Ikeda's method takes the wave component from strip theory (potential flow) as well
  (Himeno 1981); the 3-D panel value is the higher-fidelity version of the same quantity. For roll about an axis away from the
  water line the wave damping is large (B44 about G = B44(O) + 2 OG B24 + OG^2 B22); the hinged zeta 0.113 of this hull is that
  effect.

**Hinged against free.** Hinged at the CoG (roll only) the potential-flow period is 0.715 s and zeta 0.113; free in 6 DoF 0.621 s
and 0.038. The boat in the scene is free; the reduced model is a 6-DoF Cummins model with the sway-roll-yaw couplings of the
panel code, so it has the free behaviour (validated above against the 6.25 mm LBM: period within 0.3 %).

### R2. Is the LBM's head-sea roll parametric roll?

`parametric_roll.py`: body-nonlinear GM_T (the roll moment of the incident-wave and hydrostatic pressure over the exact hull
including the topsides and the deck, `src/marine/hydro_nl.py`, for +-0.5 deg heel) on the wave of `boat.py` (lambda 1.25 m,
a = 20 mm, depth 0.5 m).
* Calm water: GM_T 21.90 mm from the surface quadrature (hull formula 21.93 mm).
* Quasi-static, the hull balanced in sinkage and trim on the wave (the GM-in-waves of the IMO second-generation criteria,
  MSC.1/Circ.1627 Level 2), crest at 25 positions along the hull: GM_T 21.8 to 23.2 mm, mean 22.3, amplitude 0.66 mm (h = 0.03):
  the Wigley sides are vertical at the water line (d eta / d zeta = 0 there), so the water-plane breadth hardly changes with
  the wave.
* Along the LBM run's own heave and pitch (`parametric_roll.py lbm`, t 2.5 to 6 s, pitch about 8 deg amplitude: the deck edges
  at bow and stern immerse and emerge): GM_T between 10.8 and 39.8 mm, mean 25.4 mm, harmonics of the encounter frequency
  10.9 / 2.35 / 0.12 / 0.29 mm.
* Hill's equation with that GM(t) (`parametric_roll.py hill`, Floquet growth rate over one encounter period, omega_e = 10.12
  rad/s): unstable only if the calm-water roll period is near 0.66 s and zeta < 0.035 (growth +0.08 1/s at zeta 0.03); for roll
  periods 0.54 to 0.62 s it is stable for every zeta >= 0.01. The roll period of the free boat is 0.62 s (Capytaine and the
  6.25 mm LBM), 0.56 s in the 12.5 mm LBM: outside the band. The encounter period (0.62 s) is equal to the roll period, not half
  of it, so the principal (2:1) resonance is not reached anyway; the 1:1 region is narrow and damped out.
* The LBM's head-sea roll is at the encounter frequency (spectral peaks at 9.4 and 11.0 rad/s, as pitch and heave), and the
  LBM's heading drifted up to 7 deg off head seas before the rudder order (a beam component of the wave at an encounter
  frequency equal to the roll frequency), plus the 12.5 mm lattice's own roll excitation (R1).
* The reduced model driven along the LBM's own track (`rom_validate.py headsea`: position, heading and forward speed
  prescribed from the LBM log, sway, heave, roll and pitch free; final coefficients of this session): roll 0.84 deg rms
  (linear), 0.68 deg rms (with the body-nonlinear hydrostatics and Froude-Krylov force) against the LBM's 3.15 deg; pitch 4.12 /
  4.18 deg against 5.64 deg; heave 13.0 / 13.6 mm against 14.9 mm rms (Journee's Fn 0.2 measurements at lambda/L 1.25 give pitch 1.10 k zeta_a, 4.5 deg rms at
  this wave, and heave 0.71 zeta_a, 10 mm rms; his waves were 3 times less steep).

**Answer: not parametric roll.** Both the quasi-static GM variation and the one along the run's own motions leave the boat
stable at its roll period; the LBM roll is direct excitation through the heading deviation at resonance plus the 12.5 mm
lattice's spurious roll energy. The body-nonlinear hydrostatic and Froude-Krylov force was added to the reduced model anyway
(`BoatROM.set_nonlinear`, default in `boat.py`): the incident-wave pressure with Wheeler (1970) stretching integrated over the
exact hull (6 240 points: both sides, topsides, deck) below the incident surface at the instantaneous pose, replacing the linear
restoring and the linear Froude-Krylov part of the excitation (diffraction and radiation stay linear), the "blended" method of
parametric-roll codes (ITTC 7.5-02-07-04.5; Spanos & Papanikolaou 2009). About 0.3 ms per step on one core: the reduced model
stays far above real time.

### R3. Viscous roll damping

* LBM decays at more than one amplitude were run (2-D: 2, 5, 10 deg at 3.125 and 1.5625 mm; 3-D: 5 deg at 12.5 and 6.25 mm,
  10 deg at 12.5 mm from the first session), but R1 shows the 3-D lattice is not converged in roll damping at affordable dx and
  the converged 2-D section is linear in amplitude with an excess over potential flow of unknown origin. A linear + quadratic
  viscous part identified from them would carry the lattice's error, so it was not used.
* Ikeda's component method (`ikeda_roll.py`; Ikeda, Himeno & Tanaka 1978; Himeno 1981; ITTC 7.5-02-07-04.5), at the free-roll
  frequency 10.1 rad/s and 5 deg: friction (Kato) zeta 0.0019 (0.0023 at 0.6 m/s), eddy 0.0124 at zero speed (0.0039 at 0.6 m/s,
  Ikeda's speed reduction), hull lift 0.024 at 0.6 m/s (kappa = 0 for C_M = 0.667), wave part from the panel code. The eddy
  formula was fitted to sections with a bilge (sigma 0.5 to 0.99, H0 0.5 to 2.5; here sigma 0.667, H0 <= 0.8): order of
  magnitude only. The formulas were written from Himeno (1981) and checked against an open implementation
  (rolldecay-estimators, M. Alexandersson, github.com/martinlarsalbert/rolldecay-estimators, ikeda_speed.py; read as data, two
  differences found there and not copied: sqrt(A0^2 B0^2) for sqrt(A0^2 + B0^2) and the Lewis contour radius with sin(psi)
  for sin(3 psi)).
* Adopted in the reduced model (`Coefficients.B_F0, B_L1, B_Eq`, `identify.py`): B = B_F0 (1 + 4.1 U / (omega L)) + B_L1 U
  (linear) + B_Eq K^2 / (1 + K^2) |p| p (quadratic, K = 0.04 omega L / U), with B_F0 = 2.6e-4 N m s, B_L1 = 5.5e-3 N m s per m/s,
  B_Eq = 2.3e-3 N m s^2. The previous coefficients (B44 = 0, B44q = 0.0088 N m s^2 from the 12.5 mm decay minus the radiation)
  are replaced; backup `results/rom/coefficients.json.bak_2026-11-22boat2`.
* Result in the free decay (table of R1): the reduced model is 45 % more damped per half cycle than the 6.25 mm LBM, whose
  damping is itself not converged (below potential flow). Open: a resolved viscous reference (finer lattice around the hull,
  or the experiment-backed 2-D excess of R1 understood).

### R4. Irregular, multi-directional sea (user 2026-11-23: the default of `boat.py`)

A real sea is a sum of many regular components with different amplitudes, frequencies and directions. `src/marine/seastate.py`:
* JONSWAP spectrum (Hasselmann et al. 1973), in the DNV-RP-C205 form (A_gamma = 1 - 0.287 ln gamma, sigma 0.07 / 0.09),
  gamma = 3.3; cos-2s directional spreading (Longuet-Higgins, Cartwright & Smith 1963; Mitsuyasu et al. 1975), s = 10, the
  wind-wave value of Goda (2010).
* Sea state: full scale Hs 2.5 m, Tp 8.5 s (the boundary of WMO sea states 4 and 5), the 1 m model standing for a 100 m ship
  (Froude scale 1:100): model Hs 25 mm, Tp 0.85 s, peak wavelength 1.12 m (1.1 L), Hs / lambda_p 2.2 %. Mean direction +x: the boat
  starts in head seas and turns towards beam seas.
* Discretisation: single summation (one direction per frequency band; Jefferys 1987; Miles & Funke 1989), 120 bands of equal
  width from 0.5 to 3.5 omega_p, the frequency drawn inside its band (no repetition period), the direction drawn from the cos-2s
  distribution, random phase, seed 20261123; a_i = sqrt(2 S(omega_i) d omega). Check: 4 sqrt(m0) = 24.96 mm. The components are
  written to the run's summary.json (desc.sea.components).
* Reduced model (`BoatROM.set_sea`): the excitation of every component from Capytaine's X(omega, beta), tabulated per component
  over the relative heading 0 to 2 pi (the 9 computed headings 0 to pi mirrored with sign changes of sway, roll and yaw), so a
  turning boat gets each component at its own relative heading; the phase k (x cos chi + y sin chi) - omega t + phi is taken at
  the boat's moving position, so every component acts at its encounter frequency (the zero-speed X at the absolute frequency,
  the usual approximation of unified models). Vectorised: about 0.1 ms per step for 120 components. Regular waves remain
  (`--sea regular`, and `--amplitude`). The body-nonlinear Froude-Krylov force (R2) is used only with regular waves: over 120
  components the pressure integration costs about 20 ms a step, not real time.
* The drawn water surface is the same superposition (incident sea only; no radiated or diffracted waves, no wake: said in the
  panel).
* The LBM can be driven by the same components through the boat-following window (`boat.py --full --window --sea irregular`:
  the forcing zones impose the sum of the components' Airy velocities, and the strips that enter the window carry their
  elevation and pressure); the piston basin cannot make a directional sea. Not run (no time; the window was validated with a
  regular wave only, R6).
* Result (reduced model, `boat.py --video`, 30 s, results/sail_rom): head seas (t 2 to 6 s) roll 1.4 deg rms (3.5 deg max),
  pitch 1.5 deg rms, heave 4.1 mm rms; during the turn (6 to 20 s, heading 181 to 256 deg) roll 4.1 deg rms (14.8 deg max);
  near beam seas (20 to 30 s) roll 4.3 deg rms (13.1 deg max), pitch 0.9 deg rms. Roll is excited directly by the oblique
  components, of a plausible size for a lightly damped boat (zeta about 0.05 to 0.07 with the hull lift at speed) whose roll
  period (0.62 s) lies in the high-frequency flank of the spectrum (1.4 omega_p); the deck edge (51 deg) is never reached.
  About 45x real time (physics only, Python, shared CPU).

### R6. Boat-following LBM window (`src/marine/window.py`)

* Shift (`Window.shift`): every per-cell array of the engine (both population buffers, flags, mass, fill, density, velocity,
  obstacle ids and stamps, the per-step work arrays, refinement and gap masks) is moved by whole cells on the GPU (copy kernels,
  one per dtype), the lattice origin `lo` moves with it (so boxes, pressure sample points, propeller and rudder cells stay in
  world coordinates), the strip that enters is filled with the incident wave (fill from the linear elevation, density from the
  linear wave pressure including its dynamic part, Airy velocity, equilibrium populations), then the engine's neighbour status
  and all tile marks are rebuilt and its CUDA graphs captured again (they hold `lo`). The window follows the boat whenever it is
  4 cells off the window centre. Nothing in `src/lbm` changed: without a window the engine runs bitwise as before.
* Edges: forcing zones of 0.8 m along all four sides, the momentum source of Peric & Abdel-Maksoud (2018) towards the incident
  wave's Airy velocity (absorbing the radiated, diffracted and wake waves and imposing the incident one), gamma = pi omega,
  exponential blending of the distance to the nearest edge, applied by the exact difference method; the fill is not forced
  (mass-tracking surface). The incident wave in the zones has the lattice's own wavenumber at the paddle frequency (omega_lat^2 /
  (g k tanh kh) = 0.972 at dx 12.5 mm, lambda 1.25 m, from `standing_wave.py`): with linear theory's wavenumber the zones and the
  lattice's wave drift apart in phase (13 deg per metre) and form a partial standing wave.
* Check without a boat (`window_check.py`, lambda 1.25 m, a = 20 mm, dx 12.5 mm, window 4 x 3 x 0.63 m, 3.8 M cells; elevation
  at probes 0.5 m ahead, at and 0.5 m behind the window centre, 2 to 5 s, against linear theory):
  | window | amplitude / target | phase error |
  |---|---|---|
  | still, linear-theory wavenumber | 0.89, 1.10, 1.06 | -14, -20, -27 deg |
  | still, lattice wavenumber | 0.98, 1.10, 0.96 | -5, -11, -14 deg |
  | still, shifted 4 cells forth and back every 0.1 s (49 shifts) | 0.97, 1.12, 0.97 | -4, -10, -14 deg |
  | moving at 0.6 m/s towards the waves (59 shifts, 3 m) | 0.87, 0.87, 0.81 | -4, -2, -4 deg |
  The shift itself loses nothing (third row equals the second). Moving, the wave settles at 0.81 to 0.87 of the target after
  1.5 s (cause not found: open).
* Same case as the full basin (`boat.py --full --window --sea regular --duration 8.85`, dx 12.5 mm, window 4 x 3 m: 3.84 M cells
  against the basin's 12.8 M; rough 0.014x against 0.005x real time on the shared GPU, about 3 times cheaper and not limited by
  the basin length):
  | head seas t 2.5 to 6 s | basin | window |
  |---|---|---|
  | speed | 0.625 m/s | 0.637 m/s |
  | thrust (autopilot) | 0.50 N | 0.31 N |
  | heave rms | 14.9 mm | 9.9 mm |
  | pitch rms | 5.6 deg | 4.7 deg |
  | roll rms | 3.15 deg | 1.10 deg |
  The incident wave differs: the window's is about 17 mm (0.86 of the 20 mm target, row above), the basin's, read from its saved
  surface 0.8 m ahead and behind the boat, 22.9 and 26.3 mm (its paddle wave is not uniform: 7.8 and 17.8 mm 1 m to the sides).
  Normalised with these amplitudes the responses agree within 4 % (heave 0.61 against 0.58 of zeta_a) and 17 % (pitch 0.80 against
  0.94 of k zeta_a); the thrust above the calm-water resistance (0.16 N) over zeta_a^2 within 11 %. Roll drops three times while
  the wave drops 1.4 times: the basin roll was not a clean wave response (R1, R2). The turn (rudder 30 deg from 6 s): 15 deg of
  heading by 8.85 s in the window, 29 deg in the basin (the rudder inflow carries the wave orbital velocity, larger in the basin).

### R5. Manoeuvring and speed of the reduced model

LBM captive runs on the boat's lattice (dx 12.5 mm, towed at 0.6 m/s, free sinkage and trim; `captive.py tow|yaw --prop T
--rudder deg`; the self-propelled boat's actuator disk and rudder at fixed thrust and angle), identified in `identify.py`:

| quantity | runs | result |
|---|---|---|
| thrust deduction t_P | T = 0, 0.15, 0.3 N, rudder 0 | hull resistance 0.1545, 0.1613, 0.1649 N: t_P = 0.037 (least squares through the origin) |
| nominal wake at the disk | T = 0 | axial inflow 0.259 m/s at 0.6 m/s: 1 - w_n = 0.43 (13 points over the disk 30 mm behind the stern; consistent with eps (1 - w_P) = 0.48 identified from the rudder inflow of the self-propelled run in the first session) |
| hull-rudder interaction a_H, x_H | T = 0.15 N, rudder 10, 20, 30 deg | hull side force +0.013, +0.033, +0.033 N against F_N cos(delta) 0.050, 0.091, 0.117 N: a_H = -0.30, x_H = -0.53 m (MMG ships have a_H 0.2 to 0.4; the body-force rudder 55 mm aft of the stern induces a hull force against its own here) |
| flow straightening gamma_R | oblique tow 10 deg, T = 0.15 N, rudder 0 | rudder inflow angle 10.9 deg at U_R 0.455 m/s: gamma_R = 0.86 |
| l_R | pure yaw, T = 0.15 N, rudder 0 | d(tan beta_R u_R / U) / d r' = 0.464: l_R = -0.54 (geometric x_R / L = -0.575) |
| Y'_v, Y'_vvv, N'_v, N'_vvv | oblique tow +-5, +-10 deg (bare hull) | the antisymmetric part (the lattice's offset at 0 deg, Y' 0.0007, N' 0.0001, removed): Y'_v -0.739, Y'_vvv 3.87, N'_v -0.264, N'_vvv 2.61 (the first session's single 10 deg secant gave -0.612 and -0.189) |
| Y'_r, N'_r, N'_rrr | pure yaw r' amplitude 0.156 and 0.312 | equivalent N'_r -0.0646 and -0.0749: N'_r -0.061, N'_rrr -0.187; Y'_r 0.049 (smaller amplitude) |

Not identified (0): X'_vv, X'_vr, X'_rr, Y'_vvr, Y'_vrr, Y'_rrr, N'_vvr, N'_vrr (need combined drift and yaw runs), t_R.

Added resistance in waves (`src/marine/added_resistance.py`): Gerritsma & Beukelman (1972) radiated-energy method, sectional
heave damping and added mass from Capytaine prisms of the Wigley section at 8 breadths (`capytaine_roll.py strips`), the
relative vertical velocity from the model's own motions in the time domain, low-passed over an encounter period. Against
Journee's Table 8-III (Wigley III, Fn 0.2, his KG, `rom_validate.py added_resistance`), R_aw / (rho g zeta_a^2 B^2 / L):

| lambda/L | 0.75 | 1.0 | 1.25 | 1.5 | 1.75 | 2.0 |
|---|---|---|---|---|---|---|
| reduced model | 4.98 | 12.3 | 3.82 | 1.85 | 1.03 | 0.56 |
| Journee (measured, both amplitudes) | 3.3, 5.0 | 19.6, 19.7 | 1.7 to 11.3 | 2.5, 3.2 | -2.1, 0.1 | 0.9, 0.5 |
| heave z_a / zeta_a, model / measured | 0.06 / 0.25 | 0.98 / 0.69 | 0.92 / 0.71 | 0.92 / 0.82 | 0.94 / 0.88 | 0.95 / 0.89 |
| pitch theta_a / (k zeta_a), model / measured | 0.31 / 0.34 | 1.14 / 1.45 | 1.04 / 1.10 | 1.08 / 0.83 | 1.17 / 0.69 | 1.22 / 0.60 |

The speed terms of Salvesen, Tuck & Faltinsen (1970) were added to the reduced model in heave and pitch (radiation, in the time
domain with the heave kernel; and the diffraction term of the pitch moment). A frequency-domain solution with the same 3-D
zero-speed coefficients and the same speed terms gives the same pitch at lambda/L 2.0 (1.22 against Journee's 0.60): the
remaining pitch error at long waves is in the model class (3-D zero-speed coefficients with strip-theory speed corrections,
the diffraction at the absolute instead of the encounter frequency), not in the time-domain realisation. Open.

Results:
* Speed: the self-propelled LBM basin run replayed with its thrust and rudder histories (`rom_validate.py sail`): speed rms
  difference 0.043 m/s (first session 0.28 m/s: no added resistance, no thrust deduction), end speed 0.52 against 0.57 m/s,
  track x within 0.11 m rms (1.0 m before), pitch rms difference 1.8 deg (phases now comparable), heave 5.6 mm.
* Turn. The LBM basin run's 29 deg of heading after the rudder order is not a clean turn: before the order the LBM boat had
  already yawed 7 deg to port against a starboard rudder (in waves; the lattice also has a zero-rudder offset). A calm-water
  turn was therefore run in the LBM window (rudder 30 deg from 4 s, 12 s, not used to identify anything;
  `rom_validate.py turn_calm`). The LBM boat first yawed 4 deg to starboard for 3.5 s with the rudder hard to port (its yaw rate
  fluctuates by +-3 deg/s without cause in calm water, as its roll does: R1), then turned to port at 7.9 deg/s (mean over 8.5 to
  12 s) at 0.60 m/s. The reduced model with the same thrust and rudder histories: heading 206.9 deg at 12 s against the LBM's
  201.4 deg, established rate 4.8 deg/s at 0.51 m/s (r' 0.164 against the LBM's 0.230: 29 % low; the rudder normal force agrees,
  0.12 against 0.10 N). With the first session's coefficients the same comparison gave 4.4 deg/s. The model loses more speed in
  the turn than the LBM (0.51 against 0.60 m/s; X'_vr, the main speed-loss term of a turn, is not identified). Open: combined
  drift and yaw captive runs for the cross terms, which matter at the turn's drift angle and yaw rate.

### R7. Drawing and videos

* The rudder was drawn as a free plate 75 mm aft of the stern (where the physics has it), so it looked detached in the turn
  (results/sail_rom, t = 12 s). It is now drawn on a stock hanging from a stern bracket at deck height, turning about the plate
  centre (the axis the physics turns it about); drawing only.
* `results/sail_rom/` re-rendered (30 s, 1x, irregular sea); the panel states that the drawn surface is the incident sea only
  (no radiated or diffracted waves, no wake) and the sea state with its full-scale equivalent. The first session's files are in
  `results/sail_rom.bak_2026-11-22boat2/`.

### Open items after the second session

* Roll damping: the reduced model (radiation from the panel code, viscous from Ikeda) is 45 % more damped per half cycle than
  the 6.25 mm LBM free decay, whose own damping is not converged; the converged 2-D LBM section is 25 % more damped than 2-D
  potential flow for a reason not identified. The roll period agrees (0.3 %).
* The LBM at dx 12.5 mm puts spurious energy into roll and yaw (calm-water roll of 1 to 2 deg, yaw-rate fluctuations of +-3
  deg/s); results of the 12.5 mm basin and window runs in roll and yaw are not references.
* Seakeeping at speed: pitch at Fn 0.2 is 31 to 103 % high for lambda/L >= 1.5 (model class: zero-speed 3-D coefficients
  with strip-theory speed terms).
* Turn: the reduced model's established turn rate is 29 % below the LBM's calm-water turn (in r'); the cross terms of the
  hull forces and X'_vr are not identified.
* Added resistance in an irregular sea uses the energy-weighted mean k cos(beta) / omega_e (R4); the mean sway force and yaw
  moment of oblique waves are not in the model.
* Window: the moving window's wave is 0.81 to 0.87 of the target (cause not found); the irregular sea in the LBM window was not
  run; validated at 12.5 mm only.
* Jung box roll damping gap and the staircase-bow pressure resistance (task 4 of the brief): not worked on.


## Third session (2026-11-23): a real vessel, the WAM-V 16 USV (user: the scene must use a real, publicly modelled vessel)

The Wigley III model stays the engine's validation case (`boat.py --vessel wigley`; results/wigley_rom and wigley_lbm are
links to the earlier results/sail_rom and results/sail). Its reduced model's timing of record (irregular sea, 30 s): 49.7x real
time (physics 0.60 s, 2026-11-23, load 0.10, GPU 0 %). Its open items (pitch at speed for long waves, turn rate 29 % low,
roll damping reference, window wave amplitude 0.81 to 0.87 of the target) stay as recorded above; none of them is used by the
WAM-V model (its seakeeping runs without the speed terms, its turn terms come from its own data, it has no LBM window run).
The machine was shared with other agents the whole session (load 20 to 33 on 16 threads, GPU 100 %): no timing of record.

### W1. Choice of the vessel and sources

WAM-V 16 of the Virtual RobotX simulator (first candidate of the brief): public 3-D model (osrf/vrx, Apache 2.0, commit
7609d1b; files, licence and hashes in assets/wamv/SOURCE.md and SHA256SUMS), public parameters (VRX 1.0 = Bingham et al. 2019),
and published sea trials of the same vessel type (Sarda et al. 2016, Ocean Eng. 127: bollard pull table, acceleration,
circle and zig-zag trials of the WAM-V USV16, 180 kg) and the builder's drafts (RobotX 16' WAM-V specification 2022; component
weights in the RobotX WAM-V manual). KCS was not needed.

Facts found on the way: (1) VRX 1.0 applies the logistic thrust curve that Bingham et al. fitted to Sarda's Table 2 to each of
the two thrusters, but Table 2 is the total thrust of both motors ("the total thrust the propulsion system was outputting";
two 120 N motors): VRX's WAM-V has twice the measured thrust (top speed 2.26 m/s against the measured 1.54). (2) The logistic
fit itself is 30 to 70 % below Table 2 between 20 and 50 % command (9 against 29 N at 20 %, 81 against 110 N at 50 %): the
model uses Table 2 directly. (3) Sarda's Table 1 is not self-consistent (180 kg against a volumetric displacement of 0.5 m^3
and drafts of 0.23 to 0.30 m); the VRX mesh at 180 kg floats at 9.9 cm, and the builder's two drafts are met (W2).
(4) VRX 3.x changed the drag coefficients (xU 100, xUU 150, yV 100, nR 800, ...) and the thrust model (a propeller thrust
coefficient with a 2353 N limit per thruster); the 1.0 values are the published ones.

### W2. Geometry and hydrostatics (`src/marine/wamv.py`, `wamv_geometry.py`)

The two demihulls of WAM-V-Base.dae are tubes of 16-gon rings; the starboard one is sliced at x every 2 cm and a circle fitted
to each section (Kasa fit; 238 sections from x = -2.24 to 2.50 m): radius 0.2165 m on the parallel part (diameter 0.433 m;
manual: 42.6 cm), centre 1.027 m off the centre plane, keel at z = 6 mm from x = -1.33 to 1.30 m, the bow rising to 0.36 m
at the tip, the stern tapering to r = 0.18 m. Hydrostatics by circular-segment areas over the sections, sea water 1025 kg/m^3.

| mass | draft (model, sea / fresh water) | builder (RobotX spec 2022, "estimated") |
|---|---|---|
| 154 kg (as delivered) | 8.97 / 9.11 cm | 8.9 cm |
| 374 kg (full load) | 16.0 / 16.3 cm | 16.5 cm |

At 180 kg: V 0.1756 m^3, draft 9.9 cm, LWL 4.11 m, Awp 2.78 m^2, KB 0.067 m, BM_T 16.8 m, BM_L 20.1 m, wetted surface 3.25 m^2,
LCB -0.233 m. KG = 0.686 m from the component weights (payload tray 24.7 kg at 1.24 m, arches 20.2 kg at 0.85 m, suspension
15 kg at 0.55 m, skis 38.6 kg at 0.47 m, hulls 18 kg at 0.22 m, VRX engines and propellers 31 kg at 0.10 m, the remaining 32.5
kg of batteries and electronics on the tray at 1.30 m): GM_T 16.2 m, GM_L 19.5 m. LCG put over the LCB (level trim, as the
payload is placed in service).

### W3. Potential flow (`capytaine_wamv.py`, Capytaine 3.0)

Both demihulls in one body (their interaction included), the port half meshed and mirrored, wetted arcs at cosine-spaced
stations, a cap on the submerged stern end, an interior lid; deep water; 6 DoF about the CoG; 13 headings.

| mesh | panels + lid | frequencies | wall time | volume against hydrostatics |
|---|---|---|---|---|
| nx 100, nth 14 | 2812 + 800 | 64, 0.25 to 16 rad/s | 31 s | -2.0 % |
| nx 200, nth 16 (used) | 6412 + 1600 | 120, 0.2 to 14 rad/s | 445 s | -1.2 % |

Between the meshes: A33 1616 / 1523, 1222 / 1112, 326 / 272 kg at 1, 2, 3 rad/s; B33 2022 / 2054, 3500 / 3306 N s/m at 2, 3 rad/s;
head-sea heave excitation within 1 to 4 % below 3 rad/s. The damping has sharp peaks at the resonances of the water between
the demihulls (gap 1.69 m: B44 = 3.7e4 N m s at 7.74 rad/s, the antisymmetric mode with about three half waves across the gap),
and turns negative above 8.9 rad/s at the irregular frequencies of the demihulls in spite of the lid (the first one of a 0.36 m
wide, 0.10 m deep section is near 11 rad/s; the finer mesh has more of them). The reduced model uses omega <= 8.8 rad/s (the
sea's components reach 8.2 rad/s), the few negative diagonal values at the lowest frequencies (round-off) set to 0.
Frequency-domain RAOs from these coefficients: head-sea heave 1.0 below 1.6 rad/s falling to 0.1 at 3.9 rad/s, no resonance
peak (the craft follows the waves: heave natural period about 1 s, heavily damped).

### W4. Hull cross-flow drag from LBM captive runs (`captive_wamv.py`, `identify_wamv.py`)

Full scale (no Froude-scaled model: the lattice runs at the full-scale Reynolds number with the wall-stress model; the lattice
viscosity is that of fresh water, 1.0e-6 m^2/s, against 1.19e-6 of sea water), sea-water density for the forces. Bare demihulls
as boxes (staircase), the force from the pressure integrated over the exact round surface plus the wall law's friction;
fully captive (held at the calm floating position: sinkage and trim are negligible at these speeds; the implicit coupling of
coupling.py prescribes no rotation, so the explicit path is used); square basin of 7.5 m, depth 1 m, absorbing layers of 0.8 m
on all sides. First attempt: heave and pitch free with the implicit coupling, the yaw rate was not applied (wrong path; log
kept as spin_r0.37_dx0.025_implicit_norotation.log).

| run | dx | cells | wall time | result (mean over 3 to 8 s, std of the record) |
|---|---|---|---|---|
| spin 0.37 rad/s (Sarda's circle test rate) | 25 mm | 5.0 M | 4 min | N = -95.8 N m (std 20.8) |
| spin 0.37 rad/s | 20 mm | 9.8 M | 9 min | N = -104.2 N m (std 17.3) |
| spin 0.37 rad/s | 15 mm | 23 M | 23 min | N = -110.6 N m (std 14.1) |
| sway 0.4 m/s (check, not used) | 20 mm | 9.8 M | 8 min | Y = -53.3 N (std 51) |

Richardson extrapolation of the spin moment (non-uniform refinement): observed order 2.09, N = -118.3 N m, grid convergence
index of the finest lattice 8.7 % (Roache). The model's bare-hull moment at u = v = 0, r = 0.37 rad/s is Clarke's linear part
(-25.6 N m, at the demihulls' axial speed 0.38 m/s), the ITTC-1957 friction of the demihulls running axially (-1.1 N m) and the
cross-flow part C_D x (-86.1 N m): C_D = 0.80 / 0.90 / 0.97 on the three lattices, 1.06 extrapolated (used). Hoerner's ship-
section data (Fossen's MSS table, B/2T = 1.84) give 0.65. Check in pure sway (a different motion, not used): the model with
the C_D of the same lattice gives Y = -53.2 N against the LBM's -53.3 N (the record fluctuates by 51 N, vortex shedding off
the tubes; the mean over 5 s is uncertain by roughly 10 N); with the extrapolated C_D the model gives -62.8 N.

### W5. Reduced model (`src/marine/wamv_rom.py`) and what failed on the way

BoatROM with the WAM-V's own terms (module docstring). Attempts, in order:
* ERA state-space kernels of order 8 (BoatROM default): fit errors up to 50 to 80 % (yaw, pitch, roll), the long-ringing
  kernels of the gap resonances are not representable at that order; order 16 to 32 still 30 to 55 %. Replaced by the direct
  convolution.
* The strip-theory forward-speed terms (Salvesen, Tuck & Faltinsen) as in reduced.py: the model went unstable in following
  seas (NaN after 20 to 37 s at 1.3 m/s) and in head seas with the ERA kernels: their time-domain form carries the integral of
  the pitch angle, unbounded at low encounter frequencies. Off for the WAM-V (Fn 0.2; its heave and pitch are dominated by the
  hydrostatics: it follows the waves).
* Kernels of 6 s with all frequencies to 14 rad/s: the negative damping of the irregular frequencies entered; trimmed to 8.8
  rad/s. Kernels of 6 s, 12 s: roll unstable or strongly kernel-length dependent in beam seas (beam roll max 80, 21 deg); 20,
  25, 30 s: 12.4, 12.6 deg. 25 s used (below half the 55 s period of the discrete frequency set).
* Even with 25 s kernels the roll was unstable in calm water over 60 s (sway-roll, all couplings off: roll alone). The
  hard-truncated kernel of the 3.7e4 N m s gap peak realises negative damping (-5.0e3 N m s at 7.94 rad/s, ripples of both signs
  everywhere): a Gaussian lag window K(t) exp(-t^2 / (2 tau^2)), tau = 6.25 s, makes the realised damping the data smoothed over
  0.16 rad/s, never negative (smallest eigenvalue of the realised damping matrix -0.26, round-off against 1.25e4). Still
  unstable: with the explicit memory term (BoatROM) a scalar roll model grew at dt 10 ms and barely decayed at 5 and 2.5 ms. The
  instantaneous term of the trapezoid convolution moved to the left-hand side (implicit): the roll decays. The decay of that
  potential-flow mode is not converged in dt (5 deg initial roll, amplitude after 40 s: 0.004 / 0.011 / 0.019 rad at dt 10 / 5 /
  2.5 ms, implicit): it is a nearly undamped coupled roll / gap-water mode near 7.7 rad/s that potential flow predicts and
  viscosity damps in reality; the sea has little energy there (3.3 omega_p). Open: a damping lid in the gap (Chen 2005), not
  available in Capytaine 3.0.
* Linear hydrostatics in the irregular sea: the tubes leave the water in the steeper waves (fraction of the strips wetted down
  to 0.2 in the mission): body-nonlinear strip buoyancy and Froude-Krylov force used for heave, roll, pitch, the linear
  diffraction kept. Zero-speed head seas over 150 s: heave std 0.088 m (nonlinear), 0.085 m (linear) against 0.087 m from the
  frequency-domain RAOs and the spectrum.
* Free decay (linear, calm): heave period 0.97 s (undamped estimate sqrt(C33 / (m + A33)) 1.06 s), pitch 0.99 s (1.10 s); both
  overdamped (first overshoot 4 % of the release); roll overdamped.

### W6. Checks against the sea trials and VRX 1.0 (`validate_wamv.py`, results/wamv/validation.json, trials.png)

Trial values read from Sarda et al. (2016) Figs. 6 to 8 (accuracy about 0.02 m/s and 0.01 rad/s); calm water, the commands as
in the trials (zig-zag: 7 s per side, read from Fig. 8).

| | trial | reduced model | without the engine legs | VRX 1.0 (Bingham 2019) |
|---|---|---|---|---|
| speed at 100 % [m/s] | 1.54 | 1.55 | 1.55 | 2.26 |
| speed at 70 % [m/s] | 1.12 | 1.24 | 1.24 | 1.80 |
| spin -100 / +100 %: yaw rate [rad/s] | 0.37 | 0.16 | 0.36 | 0.88 |
| spin: surge speed [m/s] | 0.18 | 0.75 | 0.63 | 0.21 |
| zig-zag 100 / 0 %: yaw-rate peak [rad/s] | 0.145 | 0.103 | 0.25 | 0.62 |

The speed at 100 % is the drag fit's own balance; at 70 % the paper's Table 2 (175 N) and its drag fit disagree (the fit
gives 1.24 m/s at 175 N; their tuned simulation shows 1.09). The bare hull, whose cross-flow drag comes from the LBM, gives the
measured spin rate (-2 %). The VRX engine legs (0.080 m^2 each, 2.2 m behind the CoG) damp the yaw strongly; the trial boat
had trolling motors on azimuthing mounts, smaller under water: the measured yaw rates lie between the two model variants.
The simulated vessel is the one drawn (VRX meshes), legs included. The surge speed in the spin is not reproduced: the model's
drag at u = 0.2 to 0.7 m/s with the reversed motor (the lumped drag fit of the forward trials) is too small; in the trials the
reversed motor's jet runs along its demihull and the forward one works in the rotating flow; not modelled. The acceleration
times are not compared (the trials started from 0.5 to 0.9 m/s).

### W7. Mission and sea (`wamv_mission.py`, the default of boat.py)

Sea: JONSWAP growth laws for a fetch-limited sea (CERC Shore Protection Manual 1984 eqs. 3-33 and 3-35: Hs = 1.6e-3 U^2/g
(gF/U^2)^0.5, Tp = 0.2857 U/g (gF/U^2)^(1/3)) at U10 = 8 m/s, F = 10 km: Hs 0.409 m, Tp 2.69 s; JONSWAP gamma 3.3, cos-2s s = 10,
120 components, seed 20261123, mean direction -x (waves from ahead on the first leg), depth 50 m (deep for every component).
Mission: waypoints (0, 0), (38, 0), (38, 26), (12, 26) m, cruise 1.3 m/s, LOS guidance (lookahead 10 m), speed reduced with the
heading error, surge-force / yaw-moment allocation within the thrust limits (yaw first under way, surge first when stopping,
so the boat pivots), station keeping at the last waypoint with the bow into the waves. The first allocation (common and
differential command) could not pivot: at full differential command the thrust limits (-51 / +127 N) leave 76 N of forward
thrust and the boat circled the waypoint.

### W8. Open items (WAM-V)

* Yaw at speed: between the bare hull and the hull with the VRX legs; the legs are modelled as lifting surfaces with textbook
  coefficients, not identified (an LBM run with the legs would settle it).
* Surge in the spin (0.75 against 0.18 m/s): thrust and drag at low speed with one motor reversed.
* The potential-flow gap mode near 7.7 rad/s (W5): its damping in the model depends on dt; a damping lid or a viscous gap
  model is needed for a converged roll at that frequency.
* No forward-speed correction of the radiation and diffraction; no wave drift force (station keeping holds against no mean
  force); no wind.
* The LBM C_D is extrapolated from three lattices with 4 to 7 cells over the draft; the sway check is on one lattice.
* Rigid vessel: the WAM-V's articulated payload tray and suspension are not modelled.

### W9. Drawing (`src/marine/ocean_render.py`)

The VRX meshes with their textures (albedo of the hull 4096^2, downsampled to 2048^2 for the GPU), the engines and propellers
at the VRX positions (fixed, the propellers not spinning: the thrust is a force in the model). The sea drawn is the
simulated incident sea, evaluated per vertex in the vertex shader from the same components (no height field saved: the
components and the time define it), over a polar grid of 720 x 387 vertices to 98 m around the camera; a component is faded out
where it is shorter than about 6 grid spacings (no aliasing far away). Shading: Fresnel reflection of the sky gradient,
deep-water colour, sun glitter with the Cox & Munk slope variance of the unresolved roughness at 8 m/s, the boat's shadow
(only inside the shadow map's box: outside it the first render showed a dark wedge), aerial perspective to the sky colour of
the view direction at the far plane (100 m). Not drawn: radiated and diffracted waves, wake, spray, whitecaps (not computed).

## Fourth session (2026-11-23): the engine legs from LBM captive runs (user: replace the textbook leg coefficients)

Machine idle at the start (load 0.02, GPU 0 %, no other GPU process); the LBM runs ran one at a time on the GPU, the reduced
model checks on the CPU at the same time (load 2 to 4). Wall times below are rough, no timing of record.

### W10. The engine legs in the LBM (`captive_wamv.py --legs`; `src/marine/wamv.py: engine_leg_parts`)

The VRX engine mesh (engine.dae, unmodified) at the VRX engine positions (x = -2.374, y = +-1.027, z = 0.318 m in base_link,
fixed at 0 deg) and immersed as the vessel floats at 180 kg (water line z = 0.105 m). Its underwater unit is a fat streamlined
strut (chord 0.165 m, thickness 0.113 m, t/c 0.69, round nose, pointed tail; tip at z = -0.402 m, 0.507 m below the water line)
with the gearcase pod (z = -0.242 to -0.140 m, aft to the propeller plane at x = -2.65 m). Left out: the propellers (radius
0.21 m; a rotating propeller is not a fixed obstacle, and there is no thrust in a captive run) and the engine head above the
water. Lateral area below the calm water line 0.0792 m^2 per leg (the textbook model used 0.080 m^2); the centre of that area
at x = -2.306 m, z = -0.817 m from the CoG, 0.233 m below the water line (the textbook model had it 0.087 m further forward).
The strut stands 0.21 m behind the end of its demihull, on the demihull's centre line.

Lattice: horizontal sections of the mesh every dx, each layer cut into slabs of length dx with the section's half-width
(boxes, as for the demihulls). Surface for the force: sections every dx / 2; every section edge cut into pieces of at most
dx / 2, each with its outward horizontal normal and area (edge length times layer height). That is the exact horizontal
projection, so X, Y, K and N are integrated exactly. The vertical force of the sloping tip and of the pod's flat faces is
not integrated, and is not used. Edges of the strut inside the pod are dropped. Closure: the sum of n dA over a leg is
1e-4 m^2 or less. Each leg's force (pressure and wall-law friction) is integrated separately, so one run gives the hull force
with the legs in place and the force on each leg. The wall-point acceleration in the pressure extrapolation is now that of
the steady captive motion (w x v at the CoG plus the centripetal term). It is zero for the spin and sway runs of W4, so those
are unchanged.

New captive motions: constant body-frame (u, v, r) after a linear ramp (as in W4): oblique tow (u, v), circular motion test
(u, v, r), spin with surge. The runs at speed use a rectangular basin sized from the swept footprint (plus 0.6 m of water
and the 0.8 m absorbing layers, mean course along x), a 1.5 s ramp, 9 s, the mean over 4.5 to 9 s, and a stronger layer:
gamma 20 / s against 4 / s at u = 0, because the vessel's waves at 1 m/s are 0.64 m long. Trial speeds: in the model's
zig-zag (W6) u = 1.0 m/s, r up to 0.15 rad/s and v up to 0.13 m/s; in the spin, the trial's u = 0.18 m/s and r = 0.37 rad/s.
A legs-alone option (`--no-hull`, the open-water test of an appendage) moves the two legs as if the hull were there.

### W11. Captive runs (full scale, sea water; mean of the record, its std in brackets; total = hull + legs; Y [N], N [N m])

| run | dx | cells | wall | u, v, r | total Y | total N | hull Y / N | port leg Y | stbd leg Y | legs X (port, stbd) |
|---|---|---|---|---|---|---|---|---|---|---|
| spin, hull + legs | 25 mm | 5.0 M | 2 min | 0, 0, 0.37 | 74.8 (56) | -276.4 (127) | 5.2 / -104.1 | 35.2 (35) | 34.5 (33) | 10.8, -0.7 |
| spin, hull + legs | 20 mm | 9.8 M | 4 min | 0, 0, 0.37 | 77.9 (46) | -288.9 (106) | 6.6 / -111.6 | 36.0 (30) | 35.4 (28) | 11.8, -0.8 |
| spin, hull + legs | 15 mm | 23.2 M | 9 min | 0, 0, 0.37 | 83.0 (37) | -305.9 (86) | 6.5 / -116.5 | 37.5 (25) | 39.0 (23) | 12.2, -0.7 |
| spin with surge, hull + legs | 20 mm | 13.9 M | 4 min | 0.18, 0, 0.37 | 85.7 (46) | -305.5 (100) | 9.6 / -113.5 | 35.0 (30) | 41.1 (29) | 9.9, -6.5 |
| spin with surge, bare hull | 20 mm | 13.9 M | 4 min | 0.18, 0, 0.37 | 4.6 (13) | -109.5 (18) | | | | (hull X -0.6) |
| sway, hull + legs | 20 mm | 9.8 M | 4 min | 0, 0.4, 0 | -71.0 (57) | 31.8 (37) | -56.7 / -1.3 | -7.2 (12) | -7.1 (11) | 2.2, 2.3 |
| oblique tow, hull + legs | 25 mm | 9.0 M | 3 min | 1, 0.14, 0 | -50.6 (24) | -3.5 (65) | -45.4 / -10.8 | -5.2 (20) | 0.0 (14) | -13.0, -17.4 |
| oblique tow, hull + legs | 20 mm | 17.6 M | 6 min | 1, 0.14, 0 | -56.2 (43) | 1.9 (103) | -48.9 / -13.0 | -2.4 (23) | -4.8 (30) | -14.5, -16.0 |
| oblique tow, hull + legs | 15 mm | 41.6 M | 17 min | 1, 0.14, 0 | -84.2 (29) | -25.4 (85) | -75.9 / -47.0 | -2.5 (13) | -5.8 (18) | -18.7, -16.1 |
| oblique tow, bare hull | 20 mm | 17.6 M | 6 min | 1, 0.14, 0 | -45.4 (9) | -14.0 (11) | | | | (hull X -4.6) |
| circular motion, hull + legs | 20 mm | 23.7 M | 7 min | 1, 0, 0.15 | 29.2 (31) | -118.9 (72) | 6.9 / -58.1 | 10.1 (17) | 12.3 (21) | -12.6, -22.1 |
| circular motion, bare hull | 20 mm | 23.7 M | 7 min | 1, 0, 0.15 | 6.9 (13) | -58.6 (17) | | | | (hull X -4.3) |
| drift and yaw, hull + legs | 20 mm | 24.8 M | 8 min | 1, -0.14, 0.15 | 96.1 (32) | -153.7 (76) | 56.6 / -53.0 | 18.4 (19) | 21.1 (22) | -13.5, -23.4 |
| drift and yaw, hull + legs | 20 mm | 25.1 M | 8 min | 1, 0.14, 0.15 | -39.3 (33) | -116.3 (74) | -49.8 / -81.4 | 4.9 (17) | 5.6 (22) | -11.9, -22.4 |
| oblique tow, legs alone | 20 mm | 17.6 M | 4 min | 1, 0.14, 0 | | | | -2.4 (25) | -4.4 (31) | -17.7, -18.4 |
| circular motion, legs alone | 20 mm | 23.7 M | 6 min | 1, 0, 0.15 | | | | 12.2 (18) | 16.2 (23) | -14.9, -27.1 |
| spin, legs alone | 20 mm | 9.8 M | 2 min | 0, 0, 0.37 | | | | 35.7 (31) | 35.5 (29) | 12.3, -1.0 |

Fluctuations. At u = 0 the tubes and the struts shed vortices (std 15 to 50 N on the hull, 10 to 35 N per leg). At speed
the leg force carries a 50 Hz line, U / dx, from the staircase crossing the cells (std about 25 N per leg); it averages out
over the 4.5 s window. In the 20 mm oblique tow the means over 2 to 4.5, 4.5 to 6.75 and 6.75 to 9 s agree within 0.3 N on
each leg and on the hull. The hull force of the 20 mm circular motion test drifts over the run (-17.6, +1.5, +12.3 N), its moment by
12 N m. In the 15 mm oblique tow the hull force still grows within the window (means over 4.5 to 6, 6 to 7.5, 7.5 to 9 s: -66.3,
-79.3, -82.0 N); the legs' force does not (-8.2, -7.8, -9.0 N).

Grid dependence (three lattices):

| quantity | 25 mm | 20 mm | 15 mm | verdict |
|---|---|---|---|---|
| legs' Y, spin (both legs) | 69.7 | 71.4 | 76.5 | grows by 2 % and then 7 %: not in the asymptotic range |
| total N, spin with legs | -276.4 | -288.9 | -305.9 | not in the asymptotic range (the bare hull alone: order 2.1, W4) |
| legs' Y, oblique tow (both legs) | -5.2 | -7.2 | -8.3 | order 3.5, extrapolated -8.9 N, GCI 9 % |
| hull's Y, oblique tow (legs in place) | -45.4 | -48.9 | -75.9 | not converged, and not steady on the finest lattice |

The legs are 4.5 / 5.6 / 7.5 cells thick on the three lattices. The leg force on the finest lattice is 7 % (spin) and 15 %
(oblique tow) above the 20 mm values used for the identification below; W13 gives the effect of that on the trials.

### W12. Identification

**Legs (used).** For each leg and run, the inflow at the leg's lateral-area centre comes from the kinematics (u_s = u - r y_s,
v_s = v + r x_s), and the coefficient of the leg's own lateral force is C_Y = Y / (1/2 rho A U_s^2). The fitted form is the
textbook model's, the low-aspect-ratio lifting surface of Hoerner (1965): C_Y = -(C_1 sin a |cos a| + C_DC sin a |sin a|),
sin a = v_s / U_s. It is linear in C_1 and C_DC and is fitted by least squares.

Hold-out test first: fitted to the 8 leg forces of the spin, the sway, the oblique tow and the circular motion test (20 mm),
C_1 = 0.34 +- 0.05, C_DC = 1.09 +- 0.02 (rms 0.027 in C_Y). It then predicts the 6 leg forces of the runs not fitted
(both combined drift-and-yaw runs, the spin with surge; 10 to 77 deg) between 1 % and 14 % low. The model then uses the
regression over all 14 leg forces of the 20 mm lattice (8 to 90 deg), the usual captive-model practice:

| | textbook (before) | identified (LBM, dx 20 mm, 7 runs, 14 leg forces) |
|---|---|---|
| C_1 (lift-like term) | 3.56 (Fujii's slope at aspect ratio 3.1) | 0.41 +- 0.03 |
| C_DC (cross-flow drag) | 1.1 (flat plate, Hoerner) | 1.08 +- 0.02 |
| A per leg [m^2] | 0.080 | 0.0792 (mesh, below the water line) |
| centre x, z [m, body frame] | -2.219, -0.831 | -2.306, -0.817 |
| a_H (force the legs induce on the hull) | 0 | 0 (measured 0.05 from the pairs at speed: hull-force differences of 0.03 and -3.5 N, within the hull record's fluctuation and far within its grid dependence; not used) |

What the LBM says about the legs:
- The cross-flow term is the textbook one: in pure sway (90 deg) the legs give C_Y 1.10 to 1.11.
- The lift-like term is about a ninth of the textbook slope: C_Y 0.06 to 0.12 at 8 deg (textbook 0.52), 0.21 to 0.30 at 17
  to 22 deg (textbook 1.1 to 1.4), 1.00 at 66 deg in the spin (textbook 2.25). The textbook linear-lift term keeps growing
  up to 45 deg, where a real strut has long stalled.
- The hull does not cause this: the legs alone, moved the same way, give the same force in the oblique tow (-2.4 and -4.4 N
  against -2.4 and -4.8 N behind the hull) and in the spin (35.7 and 35.5 against 36.0 and 35.4 N). In the circular motion
  test the hull reduces the legs' force by a fifth (12.2 and 16.2 against 10.1 and 12.3 N). Fitted alone: C_1 0.64,
  C_DC 0.92.
- So the low lift belongs to the strut itself: a section of t/c 0.69 with a pod, piercing the surface, at a chord Reynolds
  number of 1.6e5. Thick sections lose most of their lift slope at such Reynolds numbers. But the lattice resolves the strut
  with only 5.6 cells across its thickness, and its lift grows with refinement (W11). C_1 is therefore uncertain upwards by
  15 to 25 % (finest lattice, extrapolated), still far below the textbook 3.56.
- The two legs differ in the oblique tow (-2.4 against -4.8 N, mirror images at the same incidence). This is the same with
  and without the hull and on every lattice, so it probably comes from the mirror-asymmetric staircase of a body at an angle
  to the lattice. It is a reminder that a single leg's force at 8 deg is uncertain by a few newtons.
- Axial force: in the circular motion test the inner and outer legs see axial speeds of 0.85 and 1.15 m/s. Their drag (12.6
  and 22.1 N) gives a yaw moment of -10 N m. The model gets that part of the yaw damping from the lumped axial drag of the
  trials per demihull (Sarda's fit, which includes the trial boat's appendages): -31 N m in the same motion. It is not added
  again for the legs. Legs' drag at 1 m/s: 14.5 and 16.0 N with the hull, 17.7 and 18.4 N alone (the hull's wake slows the
  inflow by about 8 %).

**Hull at speed (attempt, rejected).** The first comparison of the new runs with the reduced model showed that the hull, not
only the legs, is off at speed. In the oblique tow at 1 m/s, 8 deg, the bare hull's LBM side force is -45.4 N, against
-16.0 N from the model (Clarke's regressions plus the cross-flow drag). Captive-model practice then identifies the linear
derivatives: Y'_v, N'_v from the oblique tow, Y'_r, N'_r from the circular motion test, C_D from the spin, all five solved
together (`hull_fit` in identify_wamv.py). On the 20 mm lattice this gave Y'_v -0.0162 (Clarke -0.00343), Y'_r 0.00081
(0.00109), N'_v -0.00125 (-0.00102), N'_r -0.00102 (-0.00063) and C_D 0.88; the model then gave spin 0.223 rad/s and zig-zag
0.147 rad/s. The 15 mm oblique tow, run as the grid check, gives a hull side force of -75.9 N (25 / 20 / 15 mm: -45.4 /
-48.9 / -75.9 N), still growing at the end of the record. The hull's linear lift at speed is therefore not resolved by these
lattices (5 to 7 cells over the 0.10 m draft), and the attempt is recorded in coefficients.json (`hull_at_speed_attempt`)
but not used. The reduced model keeps Clarke's derivatives and C_D = 1.06 from the spin (W4). Its yaw moment in the runs at
speed matches the LBM anyway, because the extra LBM side force acts near the CoG (in the bare tow its centre is 0.31 m ahead
of the CoG; Clarke's is 1.2 m).

**Whole model (hull + identified legs) against the LBM runs with the legs** (20 mm unless stated; the LBM total contains the
legs' axial drag moment, the model the lumped one of the trials):

| run | fitted | Y LBM | Y model (identified) | Y model (textbook) | N LBM | N model (identified) | N model (textbook) |
|---|---|---|---|---|---|---|---|
| spin u = 0 | yes | 77.9 (46) | 75.6 | 152.7 | -288.9 (106) | -320.4 | -485.2 |
| spin u = 0, 15 mm | no | 83.0 (37) | 75.6 | 152.7 | -305.9 (86) | -320.4 | -485.2 |
| spin with surge 0.18 m/s | yes | 85.7 (46) | 80.7 | 157.9 | -305.5 (100) | -322.8 | -487.6 |
| sway 0.4 m/s | yes | -71.0 (57) | -76.9 | -77.3 | 31.8 (37) | 32.9 | 32.5 |
| oblique tow | yes | -56.2 (43) | -22.4 | -58.6 | 1.9 (103) | 4.4 | 84.3 |
| circular motion | yes | 29.2 (31) | 33.5 | 118.7 | -118.9 (72) | -124.4 | -311.4 |
| drift and yaw, v -0.14 | yes | 96.1 (32) | 73.5 | 194.8 | -153.7 (76) | -155.6 | -421.6 |
| drift and yaw, v +0.14 | yes | -39.3 (33) | -3.0 | 46.1 | -116.3 (74) | -114.9 | -222.8 |

In the yaw moment, the textbook legs over-predicted by a factor of 1.9 to 2.7 in the turning runs at speed (84 against
2 N m in the oblique tow) and 1.6 to 1.7 in the spins. The identified model is within 1 to 5 % in the turning runs (3 N m in
the oblique tow) and 5 to 11 % above in the spins, where the model's hull moment is the Richardson-extrapolated one. The side
force of the runs with drift is under-predicted by 23 to 36 N: that is the hull's lift above, not the legs.

### W13. Re-validation against the sea trials (`validate_wamv.py all`, results/wamv/validation.json, trials.png)

| | trial (Sarda 2016) | before (textbook legs) | after (LBM legs) | after, legs' force at 15 mm (grid sensitivity) | without the legs | VRX 1.0 |
|---|---|---|---|---|---|---|
| speed at 100 % [m/s] | 1.54 | 1.55 | 1.55 | 1.55 | 1.55 | 2.26 |
| speed at 70 % [m/s] | 1.12 | 1.24 | 1.24 | 1.24 | 1.24 | 1.80 |
| spin -100 / +100 %: yaw rate [rad/s] | 0.37 | 0.162 | 0.234 | 0.229 | 0.362 | 0.88 |
| spin: surge speed [m/s] | 0.18 | 0.75 | 0.72 | 0.72 | 0.63 | 0.21 |
| zig-zag 100 / 0 %: yaw-rate peak [rad/s] | 0.145 | 0.103 | 0.158 | 0.154 | 0.246 | 0.62 |

The grid-sensitivity column scales C_1 by 1.149 and C_DC by 1.071, the 15 mm / 20 mm ratios of the legs' force in the
oblique tow and in the spin. It moves the results by 0.005 rad/s at most. Speeds are unchanged: the legs' axial drag is
not modelled separately (above).

**Does the gap close?** The zig-zag peak, yes: 0.158 against 0.145 rad/s (+9 %, within the hull-model uncertainty below;
before -29 %). The spin, partly: 0.234 against 0.37 rad/s (-37 %; before -56 %). The spin's surge, no: 0.72 against 0.18 m/s.

**Which configuration the comparison is valid for.** The trial boat carried two 120 N trolling motors on azimuthing mounts,
whose underwater parts are smaller than the VRX engine legs simulated here. The identified model is the VRX vessel (the one
drawn and simulated); the trials are a different appendage set. Like-for-like, the trials compare with something between
the "after" and "without the legs" columns, nearer the latter, and the LBM supports that:

1. At the trial's measured spin state (u 0.18 m/s, r 0.37 rad/s) the LBM yaw moment is -305.5 N m with the VRX legs and
   -109.5 N m for the bare hull (20 mm). The measured bollard thrusts give 1.027 x (127 + 51) = 183 N m. A vessel with the
   VRX legs cannot spin at 0.37 rad/s on these motors. The bare hull would spin faster. The trial boat's appendages took about
   65 to 73 N m (183 minus the bare hull's 110 to 118 N m, at 20 mm and extrapolated), about a third of the VRX legs'
   196 N m.
2. With the surge held at the trial's 0.18 m/s (a diagnostic, not a model), the model spins at 0.295 rad/s with the VRX
   legs and 0.411 rad/s without: the trial's 0.37 lies between.
3. The zig-zag needs much less from the legs (8 to 20 deg incidence, where the identified C_1 makes them weak), so with and
   without legs differ less there. The trial's 0.145 rad/s lies below both, at the VRX-leg end. Small trolling-motor legs
   should land between 0.158 and 0.246 rad/s. The trial being lower points to the hull model at speed (Clarke's linear
   derivatives, which the LBM puts at 3 to 4.5 times stronger in sway but did not resolve), not to the legs.

**Probable cause of the remaining spin mismatch: the surge, i.e. the thrust in the spin.** The model's spin runs at 0.72 m/s
forward, the trial's at 0.18 m/s. The hull's linear yaw damping and the axial-drag yaw moment both grow with the demihulls'
speed, so the model spins slower (diagnostic 2: holding u at 0.18 m/s raises r from 0.234 to 0.295 rad/s). The surge is a
thrust problem, not a hull or leg problem: at the trial state the LBM's surge force is 2.9 N with the legs and -0.6 N bare,
essentially zero, while Table 2's bollard thrusts give 127 - 51 = 76 N forward. For u to stay at 0.18 m/s, the net thrust in
the spin must have been about 12 N (the drag fit at 0.18 m/s). So the reversed motor gave nearly as much thrust as the
forward one, or the forward one much less in the rotating flow (thrust at advance and in oblique inflow, reverse-thrust
asymmetry). Bollard values do not describe a motor working in the flow of a spinning boat. Not modelled: it needs
open-water or behind-hull propeller data of the motors, which Sarda et al. do not give.

### W14. Open items after this session (replacing W8's first item)

* Hull's linear lift at speed: the LBM gives 3 to 4.5 times Clarke's Y'_v in an 8 deg drift at 1 m/s but is not
  grid-converged (W12); finer lattices near the hull (the engine's two-level lattice, or a boat-following window as in R6)
  are needed before it can replace Clarke's regression. This is the main uncertainty of the zig-zag prediction.
* Leg lift: C_1 from a lattice with 5.6 cells across the strut; it grows by 15 % to the 15 mm lattice (extrapolated 23 %).
  The trials are insensitive to it (W13), the drawn vessel's turning at speed less so.
* Thrust in the spin (W13): the model's surge in the spin (0.72 against 0.18 m/s) and, through it, most of the remaining
  yaw-rate gap; needs propeller data in reverse and oblique flow.
* The trial vessel's own appendages (trolling motors) are not modelled: the trial comparison is not like-for-like for the
  VRX vessel (W13).
* Unchanged from W8: the gap mode near 7.7 rad/s, no forward-speed radiation correction, no drift force, rigid vessel.

## Fifth session (2026-11-23): propeller and motor instead of the bollard thrust (user: model the thrusters the way marine engineers do)

Goal: replace "thrust = bollard thrust at every speed" by the chain command -> motor (shaft speed as a state) -> propeller
open-water characteristics in four quadrants at the actual advance speed -> thrust and torque on the hull, shared with the
BlueROV2 (examples/o_rov), without slowing the reduced model. Code: `src/marine/propeller.py` (shared), `examples/n_boat/wamv_propeller.py`
(identification, results/wamv/propulsion.json, propeller.png, bemt_bseries_check.json), `src/marine/wamv_rom.py`
(`Params.propulsion = "propeller"`, the default; `"bollard"` keeps the previous model). Machine idle at the start (load 0.1,
GPU 0 %); rough timings only.

### P1. Method and sources

* Open-water characteristics: no open-water data of the trial boat's motors or of the VRX propeller exist, so they come from
  the propeller geometry by blade element momentum theory (BEMT): per annulus, the section lift and drag (thin-aerofoil theory
  in the attached range, the flat-plate normal-force model of Viterna & Corrigan 1982 beyond stall, reversed flow from the
  trailing edge with the camber acting the other way; profile drag from ITTC-57 friction with Hoerner's thickness factor),
  Prandtl's tip and hub loss, and momentum in the form valid in every axial flow state (momentum theory in the propeller and
  windmill-brake states, Leishman's 2006 eq. 2.135 empirical fit with kappa = 1 in the vortex-ring and turbulent-wake states);
  swirl from the angular momentum balance. Solved per annulus by bracketing the root of the axial balance, with continuation
  in the advance angle.
* Four quadrants: tabulated over beta = atan2(V_A, 0.7 pi n D) as C_T*(beta), C_Q*(beta) (van Lammeren, van Manen &
  Oosterveld 1969; Carlton 2019, Sect. 6.5), smoothed by 20 harmonics like the published four-quadrant data. The runtime is a
  lookup in that table.
* Motor: DC motor V = k_e omega + R I, torque k_e I, rotor inertia J (shaft speed the state, linearly implicit Euler step).
* Inflow at the propeller: V_A = (1 - w)(u + q z_p - r y_p).

### P2. BEMT against the Wageningen B-series (`bemt_bseries_check.json`)

The raw BEMT (lift slope 2 pi, the geometric camber, stall at 12 deg) over-predicted K_T at mid advance by 30 to 50 % (zero
thrust at too high J: the 2-D camber effect is too strong on a propeller blade) and under-predicted the bollard thrust of
high-pitch members (P/D 1.2: 0.31 against 0.50; early stall at the root). The standard corrections of 2-D section theory on a
propeller blade (a lift-slope factor and an effective-camber factor for the lifting-surface and viscous effects, stall delayed by
rotation) were calibrated once, by a grid search, against the B-series regression of Oosterveld & van Oossanen (1975) over
nine members (Z 3 and 4, A_E/A_0 0.35 to 0.85, P/D 0.6 to 1.4, J from 0 to zero thrust), not against any vessel data: camber
factor 0.3, lift-slope factor 0.9, stall 25 deg from zero lift (flat optimum: 0.3 / 0.9 / 20 to 30 deg within 2 % of the error).
Reverse-flow stall is taken at two thirds of it (17 deg; no reverse data to calibrate, checked on the T200 below).

| member | K_T0 BEMT | K_T0 B-series | rms error K_T / K_T0 | rms error K_Q / K_Q0 |
|---|---|---|---|---|
| B3-50 P/D 0.6 | 0.249 | 0.233 | 4.2 % | 3.6 % |
| B3-50 P/D 1.0 | 0.440 | 0.406 | 5.4 % | 6.6 % |
| B3-65 P/D 0.8 | 0.376 | 0.341 | 6.5 % | 3.5 % |
| B3-65 P/D 1.2 | 0.562 | 0.535 | 5.3 % | 8.8 % |
| B4-55 P/D 0.8 | 0.374 | 0.339 | 5.8 % | 2.6 % |
| B4-70 P/D 1.0 | 0.508 | 0.455 | 7.6 % | 3.9 % |
| B4-55 P/D 1.2 | 0.556 | 0.499 | 7.1 % | 6.4 % |
| B4-85 P/D 1.4 | 0.717 | 0.682 | 6.8 % | 8.6 % |
| B3-35 P/D 1.0 | 0.380 | 0.366 | 3.2 % | 9.9 % |

Over all members: 5.9 % (K_T) and 6.5 % (K_Q) of the bollard values; BEMT's K_T0 is 4 to 12 % above the series. The B-series
blades in the check have the series' chord and thickness tables (Kuiper 1992), constant pitch and the camber of the
segmental sections (f/c = t/2c). An independent check of the method in all four quadrants is the T200 (examples/rov,
research.md section 7): its reverse bollard thrust and both bollard torques come out within 1 to 5 % of Blue Robotics' data.

### P3. The VRX propeller and the trial boat's motors

* Geometry (VRX propeller.dae, the mesh drawn): three blades, D = 0.464 m, hub 0.132 m; cylindrical cuts at 24 radii give chord
  c/D 0.36 (root) to 0.27 (0.9 R), nose-tail pitch P/D 1.23 (0.36 R) to 1.55 (tip), 1.36 at 0.7 R; A_E/A_0 0.44; right-handed
  (forward thrust turning right-handed about +x). The mesh has 11 triangles per blade face: no camber or thickness resolved
  (flat thin sections taken: f/c 0.01, t/c 0.05). The cut at 0.31 R runs through the root fillet (72 deg) and is dropped.
* Open water (BEMT): K_T0 0.561, K_Q0 0.0844 (B3 series of the same P/D and A_E/A_0: 0.505, 0.0984); zero thrust at J 1.40
  (series 1.53); reverse bollard K_T0 -0.478, K_Q0 -0.0712.
* Motors: the trial boat had "two 120 N electric thrusters, each powered by a 12 V lead acid battery" (Sarda et al. 2016):
  permanent-magnet DC trolling motors with PWM speed control. With the propeller's K_T0, K_Q0 the bollard balance reads
  V = a sqrt(T) + b T. Fitting Table 2 with V = 12 V x command over 40 to 100 % (7 rows; residuals 0.06 to 0.26 V) gives
  k_e = 0.274 V s/rad and R = 0.248 ohm. Consistency: the full-command voltage comes out at 11.8 V; the bollard current at
  100 % is 32 A (a 12 V, 30 lb class trolling motor draws about 30 to 40 A at full power); the back-EMF is only 29 % of the
  voltage at the bollard, i.e. the motor speeds up a lot when the propeller unloads (no-load 440 rpm against 131 rpm at the
  bollard). The command -> armature-voltage map is the exact inversion of every row of Table 2 (so J = 0 reproduces it to
  round-off: checked, `J0_check`). Reverse: the drive gives -5.8 V at -100 % (with -12 V the propeller would push -127 N; the
  table says -51 N): trolling motors limit reverse speed; the map carries it.
* Rotor inertia: 0.0164 kg m^2 (VRX propeller link 0.0144, plus an estimated armature 0.002): mechanical time constant about
  0.3 s at the bollard.
* Wake fraction and thrust deduction: w = t = 0. The propeller disc is 0.45 m behind the end of the demihull and its centre
  0.19 m below the keel; the turbulent boundary layer at the stern (about 0.37 x Re_x^-0.2 = 6 cm thick) reaches only the
  upper blade tips; no measurement or CFD of the VRX engine behind the hull exists to set them otherwise (open item: an LBM run
  with the actuator disk of src/marine/propulsion.py behind the hull would give both).

Steady thrust per thruster at 100 % against the advance speed: 127 N (131 rpm) at rest, 113 N at 0.4 m/s, 92 N at 0.8 m/s,
83 N at 1.2 m/s, 71 N (189 rpm) at 1.6 m/s.

### P4. Surge resistance re-derived (`propulsion.json` "drag")

Sarda et al. (2016) fitted D = 51.3 u + 72.4 u|u| to the steady speeds of their acceleration tests (throttle 70 to 100 %,
speeds 0.7 to 1.5 m/s), "assuming that there is no speed dependence on the thrust": at each steady speed u, D(u) is the
bollard thrust of the command that held the boat at u. With the propeller model, the thrust the propellers really gave there
is T(c(u), u); so the hull resistance is R(u) = 2 (1 - t) T(c(u), (1 - w) u), refitted in the same form over 0.7 to 1.55 m/s:

    R(u) = 23.95 u + 44.63 u|u|  [N]    (fit rms 0.2 N; 54 to 57 % of Sarda's D over the range)

| u [m/s] | 0.70 | 0.85 | 1.00 | 1.15 | 1.30 | 1.45 |
|---|---|---|---|---|---|---|
| Sarda's D (bollard thrust of the holding command) [N] | 71 | 96 | 124 | 155 | 189 | 227 |
| thrust at speed = resistance R [N] | 39 | 53 | 68 | 86 | 106 | 129 |
| ITTC-57 friction of the demihulls [N] | 3.2 | 4.5 | 6.1 | 7.8 | 9.8 | 11.9 |

No double counting: the thrust loss is now in the propeller model and the hull keeps only its resistance. The steady speeds of
the fit are reproduced by construction (same command, same speed). The resistance is still 6 to 11 times the friction of the
two bare tubes: wave resistance of the demihulls (Fn 0.11 to 0.24), the VRX engine legs (struts and pods, not separated), the
form drag of the tubes and the trial boat's own appendages (its trolling motors and mounts) are all in it.

### P5. Re-validation against the sea trials (`validate_wamv.py all`, validation.json, trials.png)

| | trial (Sarda 2016) | before: bollard thrust, Sarda's drag | after: motor + propeller, re-derived drag | after, legs' force at 15 mm | bare hull before | bare hull after |
|---|---|---|---|---|---|---|
| speed at 100 % [m/s] | 1.54 | 1.552 | 1.553 | 1.553 | 1.552 | 1.553 |
| speed at 70 % [m/s] | 1.12 | 1.240 | 1.239 | 1.239 | 1.240 | 1.239 |
| spin -100 / +100 %: yaw rate [rad/s] | 0.37 | 0.234 | 0.218 | 0.213 | 0.362 | 0.345 |
| spin: surge speed [m/s] | 0.18 | 0.720 | 0.677 | 0.680 | 0.63 | 0.573 |
| zig-zag 100 / 0 %: yaw-rate peak [rad/s] | 0.145 | 0.158 | 0.123 | 0.119 | 0.246 | 0.200 |

In the spin the forward (starboard) propeller advances at u + 1.03 r = 0.90 m/s and gives 89 N at 149 rpm (bollard 127 N),
the reversed (port) one meets the water coming from ahead at u - 1.03 r = 0.45 m/s (second quadrant, crash-back) and gives
-52 N at -90 rpm (bollard -51 N): its braking barely changes. Net thrust 37 N against the new resistance at 0.68 m/s.

* Speeds: unchanged, as they must be (the re-derived resistance keeps the measured balance). The 70 % mismatch (+11 %) is
  Sarda's own: their Table 2 and their drag fit disagree at 70 %.
* Zig-zag: the yaw-rate peak drops from 0.158 to 0.123 rad/s (trial 0.145, -15 %): the running propeller loses thrust at
  speed (the yaw moment of the 100 % side falls), the lower resistance makes the demihulls' differential drag smaller, and the
  motor at 0 % is switched off: its propeller windmills freely and gives almost no force. That last point is an assumption about
  the trial boat's drives: at zero command a PWM drive with freewheel diodes leaves the armature open (coasting, used here); a
  drive that shorts the armature (dynamic braking) would make the stopped side's propeller a brake. A first version of the model
  had the armature shorted at zero command (V = 0 in V = k_e omega + R I): zig-zag peak 0.144 rad/s, everything else within
  0.001 of the table. Which one the trial boat had is not known; the difference (0.123 against 0.144) is the sensitivity of
  the zig-zag to it.
* Spin: the surge falls from 0.72 to 0.68 m/s and the yaw rate from 0.234 to 0.218 rad/s (the forward propeller's thrust
  loss lowers the yaw moment from 183 to 145 N m). The trial's 0.18 m/s is still not reached. At the trial state (u 0.18,
  r 0.37) the model's propellers give -48 N (port, advance -0.20 m/s) and +103 N (starboard, advance +0.56 m/s): 55 N net
  against 6 N of resistance; to hold 0.18 m/s the two thrusts would have to nearly cancel. Probable causes, not modelled: the
  oblique inflow at the propellers (2.6 m behind the CoG the spin gives 0.96 m/s across each disc, more than the axial
  advance: the propeller's side force and the change of its thrust in oblique flow are not in an axial-momentum model);
  the trial boat's own propellers and drives (unknown; the VRX propeller is a stand-in); the reversed trolling motor's
  behaviour (Table 2 gives its bollard thrust only); wind and current during the trial.

### P6. Mission and speed

The autopilot is unchanged: it allocates thrusts and commands through the inverse of Table 2 (bollard); the feed-forward
D(U_d) of Sarda's fit is, by its construction, the bollard thrust of the command that holds U_d, so it stays right; the PI
loop takes up the rest. In the following-seas leg the boat surfs to 1.9 m/s (2.06 m/s at most) and the controller lowers the commands: the
propellers, still turning ahead at 160 to 190 rpm, run beyond their zero-thrust advance ratio (J about 1.5 against 1.40) and
brake (-75 / -32 N at 60 s). Over the mission the shaft speeds stay within -99 and +207 rpm. The thrust-allocation limits of the controller are the bollard limits.

Rough real-time factor, same command (`boat.py --case speed_*`), idle machine (load 0.1 to 1.3, GPU 0 %): before 23.2x
(5.18 s of physics), after 23.6x (5.09 s); the re-made default run with `--video` 23.8x (load 0.70 at the start). Videos
re-made (results/wamv_mission/; the previous ones in results/wamv_mission.bak_2026-11-23prop/); the first re-make had the
motor's armature shorted at zero command (the version before P5's change) and was redone. The propeller step for two thrusters runs on Python floats (3.4 us per step; the
previous table lookup `thrust_one` cost 16 us per step); no timing of record.

### P7. Drawing

The VRX propeller.dae is drawn as its own part per side, turned about the shaft (the VRX propeller joint's x axis) by the
simulated shaft angle. At the WAM-V's 0 to 210 rpm the blades turn at most 21 deg during a 1/60 s exposure and pass at most
10.5 times a second, below the 15 Hz Nyquist rate of 30 fps: drawn sharp at their angle, as a camera records them (no blurred
disc needed). The propellers are about 0.3 m under water and the sea surface is drawn opaque (research.md W9): they are seen
only when the stern lifts. The status panel of video_detailed.mp4 gives the shaft speeds (port / starboard) and the thrusts.

### P8. Open items

* Spin surge (0.68 against 0.18 m/s): oblique inflow at the propellers; the trial boat's real propellers and drives.
* Zig-zag (0.123 against 0.145 rad/s): depends on what the trial boat's drives do at zero command (coast, used: 0.123; dynamic
  braking: 0.144).
* w and t of the VRX engine behind the demihull (0 here); an LBM run with the actuator disk would give them.
* The BEMT corrections are calibrated on the B-series (first quadrant, open propellers); the reverse-flow stall angle is an
  assumption (17 deg); the vortex-ring fit is for rotors in axial descent, applied per annulus.
* The VRX propeller is coarse (no camber or thickness resolved); the trial boat's propellers are unknown.
* Found after the work: `src/aero/propeller.py` (the drone example's BEMT for air propellers) already solves annuli in
  oblique flow (Glauert's momentum with an in-plane inflow component, azimuthal averaging). The marine module is separate (four
  quadrants tabulated in beta, Leishman's vortex-ring fit, the B-series calibration, the DC motor). Merging the two, and using
  the oblique-flow capability for the WAM-V's propellers in the spin (the first open item), is the natural next step.
