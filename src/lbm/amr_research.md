# Adaptive (multi-level) lattice for the free-surface LBM: research notes

Started 2026-10-31, status at the end of the day: implemented in the C++ and Warp engines, validated, not the default. Goal: coarse cells where accuracy does not matter (deep inside the water), fine
cells where it does (free surface, walls, moving obstacles), as in adaptive mesh refinement of CFD, not
a reduced model. The uniform lattice stays the default and must not change (bit-identical when off).

Status of this file: confirmed numbers (measured here) and estimates are kept apart; every attempt is
logged, failures included. No commits.

## 1. Literature (read: the papers marked [read]; others only abstracts / citations)

| work | what it gives | use here |
|---|---|---|
| Thuerey and Ruede 2009, Comput. Visual Sci. 12:247-263, doi 10.1007/s00791-008-0090-4; tech report TechRep 05-7 (FAU) [read, tech report] https://www10.cs.fau.de/publications/reports/TechRep_2005-07.pdf | free surface LBM (Koerner mass tracking) on adaptively coarsened grids; coarsening criterion = distance to the free surface; all interface cells and obstacle boundaries stay on the finest grid; five-pass rule set that converts transfer cells when the surface moves; Smagorinsky combined directly (turbulence model does not change the equilibrium, free surface equations are independent of the lattice viscosity); speed-up up to 3.85 for 480^3 with three coarse levels (abstract: more than 3 for large volumes); for small domains only the first coarse level pays (speed-up about 1.6 for the smaller test cases); transfer: Filippova-Haenel style (interpolation of the distributions, rescaling of f_neq by 2(tau_c - 1)/(tau_f - 1) with the Smagorinsky tau), which needed a Gaussian restriction kernel to suppress grid-transition artifacts at low viscosity | the REGION RULE (what to coarsen, fine layer at the surface and obstacles, dynamic conversion with consistent transfer layers) |
| Rohde, Kandhai, Derksen, van den Akker 2006, Int. J. Numer. Meth. Fluids 51:439-468, doi 10.1002/fld.1140 [read] https://sites.ualberta.ca/~jos/pbl/ijnmf51p439.pdf | volumetric, cell-centred 2:1 refinement; populations treated as mass N_i = V n_i; coarse to fine: copy (divide the mass over the 2^D children, no interpolation, no rescaling of f_neq); fine to coarse: sum of the children (mean of n_i); time sub-cycling with dx/dt = 1 on every level, no temporal interpolation; mass conserved by construction, works for any collision operator (no f_neq rescaling is needed); accuracy first order at the transition for flow normal to it (staggering on the fine side), second order statistics fine for turbulent channel flow Re 360 | the TRANSFER SCHEME |
| Schornbaum and Ruede 2016, SIAM J. Sci. Comput. 38(2):C96-C126, doi 10.1137/15M1035240, arXiv:1508.07982 [read] | parallel waLBerla implementation of the Rohde scheme (their Algorithm 1: recursive time step, collide, explosion fine<-coarse, stream, coalescence coarse<-fine, two sub-steps per coarse step); omega scaling across levels for SRT and TRT (eq. 2.6 to 2.8: lambda_e from constant nu, lambda_o from constant magic parameter), acceleration scaling a*_L = a*_0 / 2^L; obstacles at level transitions allowed with bounce back; ghost layers 4 fine cells deep | the TIME STEPPING, the TRT and force scaling, the algorithm structure |
| Lagrava, Malaspinas, Latt, Chopard 2012, J. Comput. Phys. 231:4808-4822, doi 10.1016/j.jcp.2012.03.015 [read, author manuscript https://archive-ouverte.unige.ch/unige:34397] | node-based multi-domain refinement (Palabos): filtered reconstruction, f_neq rescaling; stability of the coupling is "of crucial importance"; the non-filtered scheme diverges at high Reynolds number while the filtered one stays stable | not chosen (rescaling and filtering are tied to BGK, no exact mass conservation); background on the stability problem |
| Dupuis and Chopard 2003, Phys. Rev. E 67:066707 [abstract only] | classic node-based refinement with f_neq rescaling and interpolation | background; Rohde 2006 contrasts with it |
| Chen et al. 2006, Physica A 362:158-167 (volumetric formulation, cited by Schornbaum) | mass and momentum conserving interpolation for explosion | optional smoothing of the explosion, not used |
| Eitel-Amor, Meinke, Schroeder 2013, Comput. Fluids 75:127-139 [not read] | LES with local refinement | background |
| Fakhari, Geier, Lee 2016, J. Comput. Phys. (mass conserving LBM with dynamic refinement for immiscible two-phase flow) [only cited in search results] | conservative multiphase refinement | not used (phase-field, not mass-tracking free surface) |
| Gehrke, Mierke, Janssen, Rung 2017 (GPU LBM-VOF with overlapping refinement grids, conference) [only cited] | free surface refinement on the GPU | background |

A search for 2020 to 2025 free-surface refinement in waLBerla, OpenLB or Palabos found nothing newer
that combines mass-tracking free surface and refinement (confirmed: the search returned only the 2009 paper).
Not verified: whether current waLBerla releases ship the free-surface module with refinement.

## 2. Chosen scheme and why

Volumetric Rohde-Schornbaum transfer (2:1, cell-centred, acoustic scaling dt_c = 2 dt_f, dx_c = 2 dx_f)
with the region rule of Thuerey and Ruede (coarse only deep inside the liquid, every interface cell,
every wall, every moving obstacle on the fine lattice, the coarse region follows the water).

Why this combination:

* Mass conservation: the transfer moves populations as mass (copy down, mean up), so the total liquid
  mass is conserved to round-off at the transfer. The Koerner mass tracking stays untouched because
  all interface cells are fine and exchange mass with fine (or exploded) liquid neighbours exactly as
  before. Thuerey and Ruede's own transfer (interpolation plus f_neq rescaling) does not conserve mass
  exactly and needed a Gaussian restriction against artifacts.
* TRT and Smagorinsky: no f_neq rescaling is needed, so the transfer is independent of the collision
  operator. Each level collides with its own lattice relaxation rates: tau_c - 1/2 = (tau_f - 1/2) / 2
  (same physical nu), the TRT magic parameter is kept (lambda_o follows from lambda_e), the Smagorinsky
  eddy viscosity is computed per level from its own f_neq in its own lattice units (filter width =
  the level's dx, so the physical eddy viscosity is consistent), the body acceleration is a*_c = 2 a*_f
  (Schornbaum eq. 2.9). Lattice velocities are the same on every level (dx/dt = const).
* Time sub-cycling: two fine steps per coarse step. Order of one coarse step (state = post-collision
  populations, pull streaming as in the engine): explosion (copy the coarse populations of the
  transfer layer into the fine cells it covers), fine step 1 (fine cells stream and collide, the covered
  cells of the first coarse layer only stream), fine step 2 (same), coalescence (a coarse cell takes
  the mean over its 8 children of the streamed populations that came from the fine region), coarse
  stream and collide.
* Refinement region: coarse blocks = 2x2x2 fine cells, all of them liquid cells with a margin of
  `refine_margin` fine cells (default 4, hysteresis 2 more to coarsen again) that contain no interface,
  gas, solid, moving or port cell. The margin exceeds the largest distance the surface or a moving box
  covers between two adaptations (surface: 1 cell per fine step, 2 per coarse step; boxes: lattice
  speed at most 0.4 cell per step, below 1 cell per coarse step). The region is recomputed every coarse
  step. A coarse cell that becomes fine is exploded (copy), a fine block that becomes coarse is averaged:
  both conserve mass exactly.

### Finding 1 (confirmed by the numpy prototype `src/lbm/amr_proto.py`, periodic, float64)

The plain Rohde transfer conserves mass to round-off for planar, convex (box shaped) coarse regions
(drift 1e-13 on a total of 1e5) but loses or creates mass at concave corners and edge contacts (drift
2e-4 to 7e-3 per step in the tests "box + bump", "corner touching block"). Cause: for a D3Q19
face-diagonal link between two coarse cells whose 2x2 rectangle has a fine cell in it, one fine child
pulls from a fine cell that is not the coarse source, so its flux is counted by no coarse cell. Fix
(confirmed): require that two coarse cells joined by a face-diagonal link have both other cells of their
2x2 rectangle coarse (function `admissible`: remove violating cells until none is left). With that
closure all 6 random multi-box regions conserved to 5e-13 (raw: 3e-4 to 4e-3). It erodes only concave
corners; boxes are unchanged.

### Finding 2 (confirmed)

A refined periodic Taylor-Green flow (32^3 fine, 9x7x9 coarse blocks, TRT tau 0.55, Smagorinsky 0.1)
differs from the uniform fine lattice by 1.5 % rms of the velocity amplitude after 100 fine steps
(fully coarse lattice: 2.0 %, fine part of the refined run 1.2 %), measured on coarse-averaged fields
(the first measurement without averaging gave 14 % and was an artifact of the piecewise constant
display of coarse cells). Without Smagorinsky at tau = 0.505 the refined lattice blew up after about 400
fine steps while the uniform one stayed stable (cs 0, tau 0.505); with Smagorinsky 0.1 (the engine
default) both are stable. Estimate, not confirmed: the Smagorinsky term is needed for refinement in the
water scenes, which use it anyway.

## 3. Validation protocol (decided BEFORE running the refined cases)

Reference = the uniform 2 mm engine of today. Run-to-run noise of the reference is measured (two Warp
runs, one C++ run) because float atomics make Warp runs non-bit-identical and the pour scene splashes.
A refined run passes a metric when it is within the threshold; the reference noise is reported next to
it (a threshold below the reference noise would be meaningless, then the noise is the floor).

| scene | metric | threshold |
|---|---|---|
| all | liquid mass change max abs (engine mass report) | <= 1e-5 (reference 2e-6) |
| all | force of the water on the cup, vector rms difference over the run / weight of the water | <= 5 % |
| all | force vertical component during the pause / hold phase vs the reference, in units of the weight | <= 1 % |
| pour | water in the basin at the end, relative to the reference | <= 2 % |
| pour | water left in the cup at the end, difference / total water | <= 1 % |
| pour | droplets at the end | reported only |
| stir | surface height difference across the cup: mean over the swirl, max over the swirl, first second of the still phase, last second | each within 10 % of the reference |
| stir | water in cup at the end vs the reference | within 0.1 % of the total |
| carry (cup frame) | Fz during the hold phase relative to the weight | within 1 percentage point of the reference |
| speed | physics-alone real-time factor, C++ and Warp, uniform vs adaptive, same machine, load reported | reported, no threshold |

Plus: a unit test set (mass conservation to round-off with refinement, Warp against C++, still pool and
dam break refined vs uniform) and the bit-identity check of the uniform path with refinement off.

## 4. As built

* `cpp/src/lbm_refine.cpp` (+ small hooks in `lbm.cpp`, `lbm.hpp`, `bindings.cpp`): the C++ reference. `src/lbm/warp_refine.py` and the
  hooks in `src/lbm/warp_engine.py`: the Warp port (coarse step, adaptation and explosion run inside the CUDA graph; the
  closure loop is a device loop, `wp.capture_while`). `LBMSimulation(refine=True, refine_margin=2)`, engine attributes `refine`,
  `refine_margin`, `refine_tau_floor` (0.55), C++ also `refine_linear` (1). Taichi: no `refine` attribute, so
  `NotImplementedError`. Periodic axes and `free_surface=False`: `NotImplementedError` / `ValueError`.
* Two levels (fine 2 mm, coarse 4 mm). The fine arrays cover the whole lattice; the coarse cells have their own arrays. The first
  two steps are uniform (the first one voxelises the obstacles), then the coarse level starts; the coarse level advances after
  every second step, together with the adaptation and the explosion. The state is consistent (total mass exact) after an even
  number of steps (`advance` rounds to even; the Warp engine's `total_mass` after an odd step differs by the mass in flight
  through the transition).
* Region: blocks with 8 liquid children and `refine_margin` coarse cells of plain liquid around them (erosion with hysteresis
  of one cell), closed under the face-diagonal rule (finding 1). Covered fine cells: `cmask` 1 (first coarse layer A, they
  stream, no collision), 2 (deeper), 4 (fine cells of the blocks next to the region: relaxation time floor 0.55).
  Transition layer exploded with a linear profile (zero mean, exact in mass; the linear profile made no measurable difference
  once the floor was in, it is kept because it is the scheme of Schornbaum and Ruede).
* Warp only: tile lists. Cells deep inside the coarse region (`cmask` 2) mark no tile, so tiles that are fully covered leave the
  lists of the stream-collide and the surface kernels; the adaptation marks the tiles of cells that leave the region.

### Findings of the implementation (all confirmed by runs unless marked)

3. Without the relaxation time floor the transition is unstable. In a still pool (C++, 2 mm, Smagorinsky 0.1) the largest lattice
   speed grew from 2.6e-3 to 2.5e-2 in 600 steps (uniform lattice: 1.3e-3), in a closed box under gravity the same, in a
   uniformly accelerated periodic flow the fine cells next to the region deviated by up to 15 % of the speed at 200 steps (numpy
   prototype). Cause (partly diagnosed): staggering of the fine cells next to the transition at tau close to 1/2, strongest at the
   edges and corners of the region; mass and momentum are conserved exactly (momentum gain per step = expected to 6 digits), so
   the error is a redistribution. Fix: tau >= 0.55 for the fine cells of the blocks next to the region. With it the still pool
   stays at 1.2e-3 (uniform 1.3e-3), the accelerated flow deviates by 0.6 %. Floors of 0.51, 0.52, 0.55, 0.6 in the hydrostatic
   prototype: 4.2e-3 (no floor), 1.8e-3, 8e-4, 4.5e-4 (uniform 1.4e-4 to 3e-4). The floor adds viscosity only in one layer of
   cells far from the action.
4. Attempts that did not help (numpy prototype and C++): piecewise constant against linear explosion (same); rescaling the
   non-equilibrium part by 0.5 or 0.25 at the explosion (Dupuis-Chopard style, no gain; 2.0 blows up); force-increment
   corrections of the covered streaming cells (worse); extrapolating the ghost populations in time (worse); acceleration scale
   other than 2 or relaxation scale other than (tau - 1/2)/2 (worse, tau scale irrelevant under Smagorinsky); a regular
   explosion of all coarse cells (only needed for A and its neighbours).
5. The closure removes cells at every concave corner and makes the top boundary of the region flat: a surface that is not
   level costs coarse cells. Tilted sloshing pool in a 0.2 x 0.2 m box: 131 coarse cells (0 % of the water) instead of 33 856 (68 %)
   for the level pool. In the cup scenes the surface is never level while the cup moves.
6. `refine_margin` 1 is unsafe: mass changed by 18 % (pour) and 6 % (stir) because the moving cup reached covered cells (a
   covered cell that becomes solid hands its mass to the pool while the coarse cell keeps it). Margin 2 (4 fine cells) is
   the minimum for lattice speeds up to 0.4 cell per step and an adaptation every second step.
7. Warp adaptation costs: per coarse step 3.6 ms at 5.6 M cells before and 1.3 ms of it the explosion; the near-region ring computed
   on the fine grid (two passes of 19 neighbour reads) was replaced by a block-level rule in both engines, and the explosion
   writes only the buffers that are read later. Measured on a large flat pool, Warp: 1.4x (first version), 1.8 to 1.9x (final).
8. Not caused by refinement, seen on the way (Warp engine, uniform lattice as well): in scenes with a box obstacle crossing the
   surface, `mass_report()["relative_change"]` of the Warp engine is offset by -8e-5 to -1.2e-4 from the first step on, the C++
   engine's by 1e-9. The pool, droplets and displaced masses agree between the engines, so the offset comes from the initial
   state or the first step of the Warp engine. Not investigated further.

## 5. Validation (decided in section 3 before the refined runs; numbers measured 2026-10-31)

Runs: `examples/fluid/results_amr/` (`final_*` are the runs of the table, `uniform_*`, `warp_uniform_t*` the repeats of the
uniform lattice; `superseded/` the first refined runs with the ring of two cells instead of the block rule and the margin-1
runs). Tables and figures: `scripts/lbm_amr/figures/summary.md`, `summary.json`, `*_adaptive_vs_uniform.png`
(`python scripts/lbm_amr/report.py`). Reference: the original uniform 2 mm run, Warp (`final_warp_uniform_r1`). The
noise columns: five repeats of the uniform Warp run (the carry run is deterministic: 0; float64 atomics make the pour and stir
runs differ), and the uniform lattice on the C++ engine (the same physics at float round-off level: this is the larger and more
honest spread, because the stir scene is chaotic).

| scene | metric | adaptive vs original (2 runs) | original vs Warp repeats | original vs C++ uniform | threshold | verdict |
|---|---|---|---|---|---|---|
| carry | force rms diff / weight | 0.0215 | 0 | 0.0199 | 0.05 | within |
| carry | Fz hold / pause / settle diff / weight | 0.0073 / 0.0003 / 0.0011 | 0 | 0.0072 / 0.0002 / 0.0012 | 0.01 | within |
| carry | mass change max | 1.1e-8 | 3.6e-8 | 2.3e-8 | 1e-5 | within |
| pour | force rms diff / weight | 0.0306, 0.0307 | 0.011 to 0.015 | 0.0248 | 0.05 | within |
| pour | water in basin at the end, rel. diff | 0.0035, 0.0002 | 0.0003 to 0.0078 | 0.0006 | 0.02 | within |
| pour | water left in the cup, diff / total | 0.0004, 0.0007 | 0.0001 to 0.0009 | 0.0014 | 0.01 | within |
| pour | Fz pause / hold diff / weight | 0.0031 / 0.0004, 0.0010 | 0 to 0.0009 | 0.00001 / 0.0014 | 0.01 | within |
| pour | mass change max | 1.6e-6, 4.2e-6 | 1.8e-6 to 4.2e-6 | 1.5e-6 | 1e-5 | within |
| stir | force rms diff / weight | 0.0546, 0.0555 | 0 to 0.046 | 0.0646 | 0.05 | within noise (threshold exceeded by 0.5 point) |
| stir | surface dh swirl mean / max, rel. diff | 0.047 / 0.091 | 0 to 0.001 / 0 | 0.052 / 0.061 | 0.10 | within |
| stir | surface dh still first s / last s, rel. diff | 0.188 / 0.247 | 0.034 / 0.0002 | 0.263 / 0.497 | 0.10 | within noise only |
| stir | water in cup at the end, diff / total | 4e-5, 9e-5 | 0 to 2e-4 | 2e-4 | 0.01 | within |
| stir | mass change max | 3.4e-7 | 3.2e-7 to 3.7e-7 | 3.9e-7 | 1e-5 | within |

C++ engine, adaptive against uniform (same code, same machine): force rms 0.015 (carry), 0.029 (pour), 0.039 (stir) of the weight;
basin 0.5 %; dh 9.9 %, 7.8 % (swirl mean, max), 19 % and 7.5 % (still phase).
Coarse cells: 5.7 % of the water cells on average and 14 % at most (carry), 1.8 % and 12 % (pour), 1.5 % and 14 % (stir): the
cups are shallow (12 cells of water) and every cell within 4 fine cells of the surface, walls and the moving cup stays fine, so the
scenes test the transfer only weakly. Finer lattice (1 mm fine / 2 mm coarse, Warp, `dx1mm_*`): stir 4.4 % on average, 43 % at most
(force rms 0.087, swirl dh mean 0.9 %, max 2.7 %, still phase 18 % and 56 %, mass 1.4e-6), carry 10 % and 45 % (force rms
0.0055, hold Fz 1e-5 of the weight, mass 1e-7).

Reading: carry and pour pass every threshold. Stir passes the thresholds except the force rms (5.5 against 5 %) and the still
phase surface heights (19 and 25 % against 10 %); these are the quantities in which the uniform lattice itself differs by
0 to 4.6 % between Warp repeats and by 6 to 50 % between the Warp and the C++ engine, so the test cannot resolve the adaptive
lattice from the uniform one there. Honest limit of the validation: with 1 to 6 % coarse cells the scenes can hide errors of the
coarse level (estimate, not measured).

Speed (physics alone, back-to-back runs on a shared machine: load average 10 to 17, another user's jobs at about 100 % GPU
utilisation; factors vary by about 30 % between repeats):

| run | uniform | adaptive | ratio |
|---|---|---|---|
| Warp, carry / pour / stir, real-time factor | 0.88, 0.92 / 0.48, 0.59 / 0.86, 0.74 | 0.60, 0.83 / 0.31, 0.43 / 0.57, 0.51 | 0.68, 0.90 / 0.65, 0.72 / 0.66, 0.69 |
| C++ (16 threads), carry / pour / stir | 0.43 / 0.082 / 0.156 | 0.43 / 0.072 / 0.148 | 0.99 / 0.87 / 0.95 |
| Warp, flat pool 0.4 x 0.4 x 0.16 m, 3.2 M cells, 83 % coarse (`bench_pool.py`) | 106 to 136 steps/s | 189 to 249 steps/s | 1.8 to 1.9 |
| C++, flat pool 0.3 x 0.3 x 0.12 m, 78 % coarse | 16 to 17 steps/s | 18 to 19 steps/s | 1.2 |
| Warp, flat pool 0.2 x 0.2 x 0.08 m, 68 % coarse | 970 to 1000 steps/s | 1120 steps/s | 1.15 |

The Warp scenes are launch-bound (0.2 M cells): the adaptation adds about 30 kernel launches per pair of steps and removes
almost no work. The C++ speed-up is limited because the surface-update passes still visit every cell. Estimate, not measured:
a flat pool of 50 g or less cannot gain; a gain above 2x needs a level surface and a volume of several 10^5 water cells.
The column heights of the large pool agree with the uniform lattice to 0.012 cells rms (sloshing and still pool tests: below
0.1 cell).

## 6. Tests

`tests/test_lbm_refine.py` (C++ and Warp): a margin that leaves no coarse cell is bit-identical to the uniform lattice; mass
conserved (2e-6 in float32, 1e-9 in C++) with a static box (concave region) and a moving box; still pool stays still and
at the uniform level; sloshing and dam break follow the uniform lattice (column heights); ports (sink and source) keep the
mass balance; Warp against C++ (same region, fill fraction rms 2e-3, density rms 1e-3); periodic axes rejected. Existing
`tests/test_lbm.py`, `test_lbm_ports.py`, `test_bluevua.py`, `test_backends.py` pass. Bit-identity of the default (refinement off)
with the engine before the change: a pool with a moving box, 30 control steps, C++ engine built before and after:
populations, density, fill fraction, forces and mass all equal bit for bit (checked once, 2026-10-31); the Warp default path
only gained a mask argument that is all zero.

## 7. Jet probe (for the bluevua stream, read-only use of the engine)

`scripts/lbm_amr/jet_probe.py` runs the carafe lattice of examples/b_bluevua alone with the true 10 mm hole at 0.36 m/s. Uniform
lattice, Warp, 0.4 s, liquid area per layer below the lid (continuity: 39 mm2 at 20 mm below the lid): 2 mm: 140 mm2 at 10 mm,
117 mm2 at 20 mm, 17 % of the liquid within 8 mm of the axis at 20 mm; 1.25 mm (8 cells across): 86 and 103 mm2, 37 % within 8 mm,
centroid 3.6 mm off axis at 20 mm and 11 mm at 80 mm. The stream spreads sideways within 10 to 20 mm of the hole even with 8
cells across (no convergence from 2 to 1.25 mm), so refinement alone would not keep it straight; the real-time factor of the
carafe lattice alone was 0.10 (2 mm) and 0.016 (1.25 mm). The pour scene has the same thin-stream behaviour: the poured
stream (a few cells across at 2 mm) is turned into single droplets (`stage_pour.png`, 0.2 to 0.4 g of droplets at the end,
several drops in flight) rather than a continuous stream.

## 8. Attempts log (chronological)

* numpy prototype `src/lbm/amr_proto.py` (periodic, no free surface): plain Rohde rules conserve mass for boxes, not for concave
  regions (finding 1); a first accuracy measure of 14 % was an artifact of comparing piecewise constant coarse cells with the
  fine field (1.5 % after averaging, finding 2).
* C++ in a separate build (`cpp/amr_proto`, module `_native_amr`, removed after integration). First version: still pool
  unstable (finding 3). Linear explosion, force and time corrections, non-equilibrium rescaling: no help (finding 4). Relaxation
  time floor: stable. Scenes: stir v1 (no floor) swirl dh 45 % off, v2 (floor) within the noise.
* Shared files edited after the coordinator's go (bluevua production finished): C++ module rebuilt, bit-identity checked, existing
  LBM tests pass. Warp port written; closure first with 6 fixed passes (region 336 instead of 128 coarse cells in the same
  state: unclosed corners), then `wp.capture_while`; adaptation before the first voxelisation put coarse cells on obstacle
  cells (48 instead of 32) -> two uniform warm-up steps in both engines; mass offset of the Warp engine (finding 8).
* margin 1: failed (finding 6). Tilted pool: region collapses (finding 5).
* final runs: Warp 2 x (uniform, adaptive) per scene, C++ uniform and adaptive, 1 mm fine lattice for stir and carry; large-pool
  benchmarks.
