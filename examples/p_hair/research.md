# Hair: research log (2026-11-21)

Every attempt in order, failures included. No speed numbers are recorded here: the machine was shared with other jobs during
this work; `run_timed.py` measures the physics alone on an idle machine.

## 1. Parameters

* Diameter, Young's modulus and density: the task's values, consistent with Robbins (2012) ch. 9 as far as could be checked
  without the book. Shear modulus: Wolfram and Albrecht (1985), about 1 GPa at 65 % RH, as quoted in Soft Matter 17, 4578 (2021).
* Hair-on-hair friction: searched (Robbins; Mizuno et al. 2010; the 2025 review in Adv. Colloid Interface Sci.; an Open
  University fibre friction paper, not accessible). No verified single-fibre dry value: 0.2 is an assumption.
* Curl geometry: no published curl radius and pitch were verified; the helix (radius 7.5 mm, pitch 20 mm) is a scene choice.

## 2. Validation against Miller et al. 2014

* Their paper was read (lab copy). The quantitative predictions used: the planar-to-3D threshold w_bar_c = 0.2391 (L_bar large,
  nu = 0.5), the local-helix transition s_bar = 1 / (w_bar C_bar), and the inner-layer solution with the Hastings-McLeod
  solution of Painleve II. The inner-layer prefactor 2 C_bar w_bar^(1/3) / sqrt(4 - 3 C_bar) and f4 = 3 (4 - 3 C_bar) / C_bar^2
  were re-derived here (the PDF text was garbled) and agree with the paper.
* Planar threshold: 0.2397 against 0.2391 (L_bar = 20, 160 edges).
* Localized helix: transition 15.63 against 15.83 (inner layer); hair parameters 17.42 against 17.62.
* Failed attempt: a curly hair fibre of the example (kappa_n = 100 1/m, L = 0.15 m, w_bar = 0.012, L_bar = 15) compared with the
  local-helix angle along the fibre. Started from the stress-free planar coil, the fibre stayed a planar coil (2.4 turns
  overlapping in their plane: without self-contact this is an equilibrium), and the local-helix solution does not apply to a
  global helix of 15 / (2 pi) turns anyway (RMS 42 deg). Replaced by the localized-helix case with the hair's parameters.
* Failed attempt: the static solution of the hair case from the straight fibre by pseudo-transient continuation (velocity reset,
  dt = 50 and 5 ms): Newton with the residual-norm line search stalled (a 70 um fibre has EA l^2 / EI of 1e4: Newton steps from a
  straight rod rotate edges and produce large stretch residuals). Released in air instead (true dynamics, 1 ms, 20 s, then the
  static polish): converges.

## 3. Scene: the curly tress

* First idea: start from combed-straight curly fibres. Newton failed at the first step even at dt/16: the natural curvature
  springs the fibres into curls violently. Started from the stress-free helices instead (the tress hangs in its natural shape
  and gravity stretches it during the 2 s pre-roll).
* Random curl phases per fibre: the helices (radius 7.5 mm) of fibres 1 to 2 mm apart started inside each other. All in phase:
  two translated copies of the helix stay at least 0.39 times their offset apart (the tangent never points along the offset by
  more than 0.92), so no fibre starts inside another.

## 4. Cost of fibre-fibre contact (rough internal profiling only, no numbers kept)

* Without contact the tress is a set of independent banded systems: cheap.
* The candidate edge pairs of a dense tress are many (all neighbouring fibres' 2 to 4 mm edges overlap in their bounding
  boxes). Evaluating every candidate's full Hessian made the step tens of times slower; checking the distance first, then a
  Verlet list (rebuilt only when a node moved more than half the skin relative to the clamp) removed most of that.
* With contacts the coupled Newton system was first solved by GMRES preconditioned with the per-fibre band LU: hundreds of
  iterations (a 70 um fibre is very soft across, so the contact coupling dominates the preconditioned operator). Replaced by an
  exact direct solve: per-fibre band LU plus a dense capacitance system on the contact DOFs (12 per touching pair).
* With 32 curly fibres the capacitance system during the swing (about 30 pairs, 370 unknowns) dominated the cost; 16 curly
  fibres is the default (`--fibres` changes it). Straight fibres do not touch in this scene, so 32 are cheap.
* Larger hair time steps (2 and 4 ms, the arm sub-stepping at 1 ms) needed 9 and 15 Newton iterations on average with step
  cuts (stretch-rotation nonlinearity of thin fibres) and were slower overall: kept 1 ms.

## 5. Clamp and video

* The first clamp (30 x 8 x 12 mm) sat between the pads and was hidden; the fibres seemed to come out of the fingers. Now
  40 x 8 x 30 mm, its lower 9 mm below the pads, drawn dark blue.
* Fibres drawn 0.3 mm thick (true 70 um).

## 6. Follow-up: is the damping in the scene physical or the integrator's? (main agent's question)

The energy check showed implicit Euler losing 9.5 % of the released energy in 0.5 s at 1 ms (no air), so the scene's decay could
have been set by the integrator. Measured in the scene itself: both engines now book, per step, the work of the air drag, of the
contact normal and friction forces (also relative to the moving bodies, for the pads), of the clamps (reactions times the root
increments), and the energy; the remainder is the integrator's dissipation (non-negative in every step; Python and C++ agree,
`tests/test_rod_native.py`). The rods can be stepped with 2^k substeps per arm period (`NewtonSettings.min_cut`, settings
`substeps`). Result (`dissipation_study.py`): the numerical share of the dissipation is 0.5 and 0.9 % (straight: swing, settle), 0.4 and 3.4 % (curly) at the default 1 ms and halves with
dt; the motions in the scenes are slow and drag dominated (the energy check's loss came from the whip of a release from rest in
vacuum). Decision: implicit Euler stays the default; a less dissipative scheme (BDF2, Newmark) was not needed. Numbers in the
README.

## 7. Long tress of uneven fibres (`--hair long`, 2026-11-23 and 24)

Goal (user): individual strands that sway and separate. The default straight tress (32 identical fibres in two sparse rows)
moved as one ribbon: all fibres had the same length, diameter and rest shape, so they followed the same path, and they never
touched. The new variant makes the fibres differ, as real fibres do, and puts the roots close enough for contact; no visual
tricks (the centrelines drawn are the simulated ones). Values and sources are in the README table.

### 7.1 Parameters (sources)

* Length 0.30 m (shoulder length) with an uneven cut: lengths uniform in [0.26, 0.30] m. ASSUMPTION (scene choice; a cut that
  is not blunt).
* Diameter per fibre: normal, mean 70 um, SD 7 um, clipped to [55, 85] um. Range of scalp hair 40 to 120 um (Robbins 2012
  ch. 9, as before). Spread within one head: Berg et al., "Quantifying whole human hair scalp fibres of varying curl: a
  micro-computed tomographic study", J. Microsc. (2025), doi 10.1111/jmi.13365 (PMC11733847): three low-curl (type II) strands
  of one donor, mean major / minor diameters 78.9 / 62.5, 86.7 / 61.5, 73.6 / 53.8 um, i.e. equivalent round diameters
  sqrt(a b) of 70, 73, 63 um. The SD of 7 um (10 %) is an ASSUMPTION consistent with that spread, not a measured
  distribution; the fibres are round (the ellipticity of real hair is not modelled).
* Natural curvature per fibre: uniform in [1, 6] 1/m (curve diameter 0.33 to 2 m) in a random plane through the fibre's
  axis, no natural twist. Bound: Loussouarn et al., "Worldwide diversity of hair curliness: a new method of assessment",
  Int. J. Dermatol. 46 Suppl. 1, 2-6 (2007): type I ("straight") hair has a curve diameter above 10.8 cm (their ranges as
  tabulated in Berg et al. 2025, Table 2), i.e. kappa below 18.5 1/m. The range inside that bound is an ASSUMPTION. Effect:
  under gravity a 70 um fibre is straight beyond its gravito-bending length (EI / (rho A g))^(1/3) = 44 mm, so the natural
  curvature mostly tilts each fibre slightly near its root, in its own direction.
* Roots: random sequential placement (seeded) in a 16 x 4 mm area of the clamp's lower face (40 x 8 mm), at least 0.5 mm
  apart. ASSUMPTION (a real tress of about 2000 fibres fills its bundle densely; 14 fibres cannot, so they are kept close
  enough to touch).
* Motion: the clamp swings side to side (jaw axis) with 7 cm amplitude at 1.1 Hz, four periods with quintic ramps of 0.4 s
  at the start and at the stop (zero velocity and acceleration at both ends), from 2.5 to 6.14 s; then it holds still to
  9.5 s and lowers 5 cm. 1.1 Hz is the first pendulum mode of the hanging tress: for L much longer than the gravito-bending
  length the fibre is a hanging chain, f1 = (2.405 / 2) sqrt(g / L) / (2 pi) = 1.10 to 1.18 Hz for L = 0.30 to 0.26 m.
* Discretisation: 60 edges per fibre (4.4 to 5.0 mm, ten per gravito-bending length); 1 ms; 2 s pre-roll (the start shape is
  straight with the rest arc's chord lengths; the pre-roll lets each fibre take its hanging shape: the nodes move less than
  19 um in the first 0.9 s of the scene).

### 7.2 Speed: all attempts (exploration runs on this machine, alone but one after the other; not of record)

The RTF numbers below are of the physics loop (as `run_timed.py`), measured in exploration runs started back to back (the
load average from my own previous run was 1 to 5 at their start; nothing else was running). The timing of record is 7.4.

| attempt | fibres x edges | result |
|---|---|---|
| first try: 16 x 4 mm bundle, swing 7 cm, 1.1 Hz, 3 periods, ramp 0.5 s | 32 x 60 | 0.25x; 28.7 touching edge pairs on average (48 at most), Newton 2.5 iterations per step on average |
| contact off (`k_rod = 0`), diagnostic only | 32 x 60 | 1.16x (6 s); 1.9 iterations in the swing |
| profile with contact | 32 x 60 | swing 8.3 ms per step, 6 Newton iterations (1.9 without contact); per iteration 0.8 ms at 82 coupled DOFs, 2.6 ms at 374 |
| hair-on-hair friction 0 (diagnostic) | 32 x 60 | 6.5 iterations in the swing: friction is not what slows Newton |
| slip tolerance nu 10 mm/s (diagnostic) | 32 x 60 | 6.1 iterations, 0.20x: no gain |
| smoothing width delta_s 5 um (diagnostic) | 32 x 60 | 6.0 iterations, 0.19x: no gain |
| Verlet skin 1.5 mm (cost only) | 32 x 60 | half the list rebuilds, slower overall (0.17x) |
| Newton residual histories (C++ diagnostics, removed again) | 32 x 60 | the Verlet final check never added a pair; a slow phase of 3 to 6 damped (line-search) steps, then quadratic convergence. The likely cause is the edge-edge distance of nearly parallel fibre segments (the closest points move fast along them); not changed |
| OpenMP threads 1, 2, 4 (default 8) | 16 x 60 | 0.18x, 0.32x, 0.53x (6 s): the default stays |
| capacitance product without the dense G E (C++) | 16 x 60 | 0.963x before, 0.987x after: no real gain; reverted, the C++ sources are the backup's again and the module was rebuilt from them |
| time split of the swing (C++ timers, removed again) | 16 x 60 | per 3 s simulated: residual + Jacobian 2.15 s, linear solve 1.98 s, line search 1.17 s, the rest (arm, Python) 0.97 s |
| fewer fibres (3-period swing) | 16 x 60, 12 x 60, 14 x 60 | 0.96 to 0.99x, 1.56x, 1.38x |
| coarser fibres (3-period swing) | 16 x 48, 20 x 48 | 1.26x, 0.88x |
| final motion, 8 cm | 14 x 60, 16 x 60 | 1.10x, 0.83x (largest joint-acceleration fraction 0.88) |
| final motion, 7 cm (default) | 14 x 60, 15 x 60 | 1.19x, 0.94x (acceleration fraction 0.77) |
| faster shake 1.8 Hz, 4 cm, 6 periods | 14 x 60 | 1.30x, 2.8 touching pairs on average; the tress bends but hardly swings out: not chosen |

Decision: 14 fibres of 60 edges, the largest count that keeps 1x with this motion (15 fell to 0.94x). The cost is set by the
contacts: each touching pair adds Newton iterations (6 instead of 2 during the swing) and coupled unknowns; 16 fibres at 48
edges would also be real time but with 6 mm edges. No reduced model was built (not asked).

### 7.3 Drawing

The 70 um fibres are under one pixel. Main view: strands drawn 0.5 mm thick, close-up 0.25 mm (the old videos: 0.3 and
0.15 mm); the status panel of the detailed videos has a "Strands drawn" row with both widths. The white (unstrained) end of the
heatmap vanished against the light grey sky: the long variant uses a dark sky (top RGB 0.16, 0.17, 0.20, bottom 0.07, 0.075,
0.09); the table stays as it was (dark grey checker). Heatmap unchanged: white to #FF0000 at the run's 99th percentile.
Cameras: main view fixed (look-at 0.45, 0, 0.40 m, 0.70 m away, azimuth 150 deg, elevation -6 deg); close-up fixed (look-at
0.45, 0, 0.34 m, 0.36 m away), from 4.5 to 8.0 s (the last swings, the stop, the free sway and the settling), with node rings.

### 7.4 Timing of record and runs

* `run_timed.py --hair long`, started by a wait loop once the 1-minute load average was below 0.30, nothing else running,
  GPU idle (0 %, 15 MiB, no compute process): 11.0 s simulated in 9.12 s of physics, **1.21x**, load 0.26 before and 1.97
  after (the run's own 8 OpenMP threads), 2026-11-24 00:21. `results/long/timing.json`.
* Video run (`hair.py --hair long --video`): touching edge pairs 5.0 on average, 14 at most; largest overlap 1.9 um; Newton
  1.9 iterations per step on average, 26 at most; clamp force 0.184 mN against the hair's weight 0.1845 mN; joints within
  Franka's limits (acceleration fraction 0.77). Heatmap red end (99th percentile) 0.046 % bending strain.
* Tests after the changes: `tests/test_rod_native.py`, `tests/test_rod_scenes.py` (hair weight on the clamp now also for
  `long`), `tests/test_rod_der.py`: 25 passed.
* Files changed (each backed up as `*.bak_2026-11-23long`): `src/rod/hair_scene.py`, `examples/p_hair/hair.py`, `hair_clips.py`,
  `run_timed.py`, `README.md`, `research.md`, `tests/test_rod_scenes.py`. `cpp/rod/src/*` were changed for the diagnostics of
  7.2 and restored from their backups (identical, `cmp`), the module rebuilt from them. `results/straight` and `results/curly`
  untouched.

## 8. GPU solver for the long tress (`--hair long --engine gpu`, `src/rod/hair_gpu.py`, 2026-11-25)

Goal (user): many strands of the long tress swaying individually, close to real time, on the GPU (NVIDIA Warp). Same
physics as the CPU engine, which stays the reference and the fallback. With the CPU engine the long scene ran 14 fibres at
1.21x and 32 fibres at 0.25x (7.2): the coupled Newton system (fibres linked by contacts, about 6 iterations and a dense
capacitance solve per contact step) is the cost. Porting that algorithm as it is would not help: the problem is small, a
dense factorisation is sequential, kernel launches dominate.

### 8.1 Literature and the choice

* **Daviet, "Interactive Hair Simulation on the GPU using ADMM", SIGGRAPH 2023 Conference Proceedings, article 24,
  doi 10.1145/3588432.3591551** (read from the author's copy, research.nvidia.com/labs/prl/admm_hair). Verified: a
  local-global ADMM for discrete elastic rods with Coulomb friction. Global step: three scalar SPD tridiagonal systems
  per strand (one per axis, the elasticity split into per-edge-pair variables with constant weights) plus one
  tridiagonal Newton step for the twists, solved by parallel cyclic reduction (PCR) in shared memory, strands grouped
  per thread block; local step: a per-edge-pair 6 x 6 Gauss-Newton step (single precision); contacts: hard
  Signorini-Coulomb, batches processed Gauss-Seidel, Jacobi inside a batch with the mass splitting of Tonge et al. 2012
  (each vertex split into as many virtual vertices as it has contacts); linear air drag; the Korner et al. 2021 bending
  measure; 10 ADMM iterations per time step, 4 steps per 24 fps frame. The author states the limits: convergence is not
  well understood, and "very different stretching and bending stiffnesses will negatively impact convergence".
  Not adopted as is: its physics differs from ours (hard contact against our IMC penalty, linear drag against Sucker and
  Brauer, another bending measure), and a 70 um hair has EA l^2 / EI of 1e4, the regime where the author warns that ADMM
  converges slowly; we need convergence to the reference with the iteration count.
* **Vertex Block Descent**, Chen, Liu, Yang, Yuksel, ACM TOG 43(4) 116 (SIGGRAPH 2024): block coordinate descent on the
  implicit Euler incremental potential, one 3 x 3 Newton solve per vertex, vertices coloured. **Augmented VBD**, Giles,
  Diaz, Yuksel, ACM TOG 44(4) 90 (SIGGRAPH 2025), doi 10.1145/3731195: augmented Lagrangian for stiff and hard
  constraints. No rod (DER) variant was found. Not adopted: a vertex sweep moves information one node along a fibre per
  iteration, and the stretching stiffness of a hair edge (EA / l = 2700 N/m) is 1e5 times the node's inertia m / dt^2
  at 1 ms (1e3 at 0.125 ms): along a 60-node chain this needs very many sweeps; DER twisting couples the material frame
  along the fibre too.
* **Per-fibre exact solves with an outer contact iteration** (the third candidate). Chosen, in this form:
  1. small substeps (Macklin, Storey, Lu, Terdiman, Chentanez, Jeschke, Mueller, "Small steps in physics simulation",
     SCA 2019: at small steps inertia dominates the couplings, simple iterations converge fast);
  2. every fibre takes a Newton step on its own degrees of freedom with the other fibres frozen (nonlinear block
     Jacobi over the fibres), its stiff internal coupling (stretching) solved exactly;
  3. the fibre's Newton matrix truncated to its block-tridiagonal part in 4 x 4 blocks (node and twist), solved by
     block PCR in one thread block per fibre (Daviet 2023's per-strand solver, applied to 4 x 4 blocks);
  4. the contact pair's blocks counted twice in each side's matrix (the Jacobi mass splitting of Tonge et al. 2012 and
     Daviet 2023, per pair).
  The residual is the reference's, so the fixed point of the sweeps is the reference's implicit Euler solution with
  the same substeps; a fixed number of sweeps per substep is a truncated iteration, and the error falls as the sweeps
  grow (8.5).

### 8.2 Measurements behind the design (CPU, the reference's Newton matrices)

* Snapshots of the 32-fibre long scene in the swing (28 to 31 touching pairs; `native` engine), the Newton matrix of the
  reference (Python `RodSystem.residual`) at the step's initial guess, solved by block Jacobi over the fibres (each
  fibre's block exact, contacts on its own nodes included), and by Krylov methods with that preconditioner:

  | substep | block Jacobi error after 5 / 20 / 100 sweeps | GMRES / CG iterations to 1e-8 |
  |---|---|---|
  | 1 ms | 1.5e-1 / 9.7e-2 / 5.8e-3 | 35 (not converged) / 56 |
  | 0.5 ms | 8.4e-2 / 2.9e-2 / 4.3e-5 | 27 / 23 |
  | 0.25 ms | 2.5e-2 / 6.2e-4 / 3e-7 | 19 / 13 |
  | 0.125 ms | 6.8e-4 / 1.6e-7 / (round-off) | 12 / 9 |

  Friction off: the same picture (normal contact dominates). At 1 ms the contact coupling (2 N/m per pair) is about
  80 times the inertia of a node (0.025 N/m): no splitting iteration converges; at 0.125 ms (1.6 N/m) block Jacobi does.
* Prototype in Python on the reference residual (one 1 ms step of the snapshot, 8 substeps, the block-tridiagonal
  truncation, Jacobi over fibres): 2 / 3 / 5 sweeps per substep put the nodes 6.5e-8 / 2.4e-8 / 7.7e-9 m from the
  exact Newton step (the step moves them 2.8e-4 m; the exact step needed 18 Newton iterations over its 8 substeps).

### 8.3 The GPU implementation: attempts in order (timings of exploration runs, 100 fibres unless stated)

| attempt | result |
|---|---|
| per-fibre band LU (kl = ku = 10), one thread per fibre, global memory | 2.2 ms per solve: latency bound (every band access a dependent global load) |
| band LU, one warp per fibre, shared memory (native CUDA snippet) | 130 to 150 us per solve: a dependent chain of 243 pivots, each a few shared-memory round trips |
| block-tridiagonal truncation, block Thomas, one thread per fibre | 300 us: Warp's 4 x 4 `inverse` computes its cofactors in float64 (slow on GeForce); an unrolled float32 Cholesky gave no gain, the loop's global loads were the cost |
| struct passed by value into functions called in a loop (Warp copies structs) | inlined; small gain |
| node-major layout (node j of fibre f at j nf + f: the threads of a warp read consecutive memory) | Thomas 300 to 190 us |
| a gather kernel for the block rows, the next row loaded during the current one | 89 us |
| block PCR, one thread block of 64 per fibre, exchange through global memory | 35 us |
| PCR exchange through shared memory | 12 us |
| one fused kernel per sweep (stencils, contacts, rows, PCR in one block per fibre) | 157 us: 2 kB of spilled 12 x 12 contact Hessians per thread |
| contact Jacobian built from own-side 3 x 3 blocks | 60 us |
| bending and twisting Hessian from 3 x 3 blocks instead of 11 x 11 matrices | no gain (the time was not there) |
| clock64 instrumentation: phase A 7.7k cycles, phase B 9.9k, contacts 10k, rows 1.6k, PCR 9.7k (bending alone 30k before the next change) | |
| Gauss-Newton bending and twisting blocks in the Newton matrix (outer products of the curvature and twist gradients; the dropped terms are proportional to the strain deviations, relative order 1e-2, and inertia dominates bending at 0.125 ms: 1.5 N/m against 0.04 N/m per node) | bending 30k to under 10k cycles |
| drag constants per fibre, each edge's frame once (shared memory), float32 trigonometry of the twist | step (8 x 3) 0.73 ms at 14 fibres |
| float32 residual terms from float64 differences (x - x0 - dt v and the strain from l^2 - lbar^2 in float64, the rest float32: the residual floor about 1e-12 N against a node weight of 2.5e-7 N) | fewer float64 operations (1/64 rate on GeForce) |
| the contact candidate list rebuilt every step outside the graph (0.2 ms, BVH rebuild) | moved into the graph: swept edge boxes from the start to the predicted end of the step, BVH refit, pruning by the start distance minus the largest predicted relative motion; validity checked after every substep (each node within half the margin of its prediction, else the step is repeated with a new list) |
| margin that only grew (7457 candidates for 14 fibres) | adaptive margin: 117 then 17 candidates for 14 fibres |
| 400 fibres at 0.1 mm root spacing from the straight start: diverged (fibres spring into their natural curvature at about 200 m/s^2 and collide within a millisecond) | step cutting as the reference (2x substeps when the end residual is above 1e-6 N, not finite, or a pivot is non-positive) |
| contact events: Jacobi 2-cycle (each fibre removes the whole overlap, both separate, no force next sweep, back into overlap); last-sweep updates up to 11 um | the pair's contact and friction blocks counted twice in each fibre's matrix (mass splitting): largest last update 1.2 um, no step cut in the 14-fibre scene (35 before) |
| dense bundles: non-positive pivots (the distance Hessian of nearly parallel fibres grows like 1 / sin^2 of their angle; not resolved in float32) | Gauss-Newton contact Jacobian k (sig^2 + spv dsig) g g^T plus the friction block (both positive semi-definite); the residual stays exact |
| float32 parallel fallback of the segment distance could overestimate the distance of nearly parallel segments by up to L sin(angle) | the float32 pre-test subtracts that bound (never rejects a pair in reach); the closest points stay float64 |
| shared memory 33 kB per block (3 blocks per multiprocessor) | rows accumulated in place (13.6 kB) |
| float atomics into the shared rows | `ATOMS.CAST.SPIN`: shared float atomics are compare-and-swap loops on this GPU (SASS); 10.5k cycles. Replaced by three barrier-separated stages with one writer per row: 0.74 to 0.63 ms (14 fibres), 1.09 to 0.96 ms (100) |
| `__launch_bounds__` (64, 4/6/8) to fit more blocks | registers 255 to 128 with spills; no net gain |
| the end of a substep fused into its last sweep; diagnostic atomics only when a value exceeds the current maximum | no measurable gain inside the graph |
| double-buffered PCR (one barrier per level) | no gain; reverted |
| Nsight Compute | not usable (no permission for the performance counters) |

Not done: one persistent kernel for the whole step with a software grid barrier (all fibres resident; would remove the
launch gaps and keep each fibre's state in shared memory); colouring the contact graph for Gauss-Seidel sweeps.

### 8.4 Convergence: what was tried for contacts and friction

* Contact onset (fibres meeting fast): each fibre's Newton step with the partner frozen removes the whole overlap, both
  separate, the next sweep has no force and both fall back into overlap (a 2-cycle; last-sweep updates up to 11 um, 35
  step cuts in the 14-fibre scene). Counting each pair's blocks twice on each side (mass splitting) solves an isolated
  pair's relative motion in one sweep: largest last update 1.2 um, no cut. The price: the common motion of two touching
  fibres converges slower (factor 2k / (m / dt^2 + 2k) per sweep in the normal direction).
* Friction (unit test: three fibres released from their straight start, colliding at speed): with friction off, 1 / 8 / 32
  sweeps per substep give 1.9e-5 / 5.2e-6 / 5.5e-7 m from the reference after 6 steps; with friction the residual stalls
  at 1e-7 to 7e-7 N in the first contact steps whatever the sweeps (the reference needs 45 Newton iterations with its line
  search there). Sticking friction between fibres (mu fn K2 / (2 dt), about 24 N/m at fn = 2 uN and 0.125 ms) is far
  stiffer than a node's inertia (1.6 N/m): block Jacobi over the fibres converges slowly for it whatever the splitting.
  Tried: the chord gamma / u instead of the exact tangent (monotone, slower: 7e-6 m after the first step at 32 sweeps
  against 3e-6), the mean of both (6.7e-6); kept the exact tangent. A joint solve of touching fibres (pair blocks, or
  Gauss-Seidel over a colouring of the contact graph) would be the fix; not done. In the scene the effect stays small
  (8.5).
* 1 sweep per substep in dense bundles: steps whose end residual stays above 1e-6 N even at 256 substeps (200 fibres in
  the pre-roll, 300 fibres at 5.6 s); a retry now adds sweeps first (3, 6, 12, 24) and substeps from the third retry.
* Pre-roll of dense bundles: released at once from the combed straight start, the fibres spring into their natural
  curves at about 200 m/s^2 and pile up (500 fibres: no convergence at t = 17 ms). The GPU pre-roll ramps the natural
  curvature from zero over its first 0.5 s (quasi-static loading of the rest shape) with 8 sweeps; the scene starts from
  the settled state with the fibres' own curvature. (The validation runs use the CPU's pre-roll, without the ramp.)

### 8.5 Accuracy against the CPU reference (`validate_gpu.py`, `results/long_gpu/validation/`)

The 14-fibre long scene (roots 0.5 mm apart as the CPU default, 2 s pre-roll, 11 s, the arm coupled), every run
compared with the CPU reference (native engine, full Newton to its tolerance) with the same substeps: the GPU solver
converges to that solution. Tip: largest distance of a fibre tip from the reference's over the run (the tips move up to
136.8 mm); clamp force: RMS of the force difference over the run, relative to the hair's weight.

| run | tip largest / RMS [mm] | clamp force RMS | contacts mean / max |
|---|---|---|---|
| GPU 16 substeps x 1 sweep (default) | 0.027 / 0.0027 | 0.007 % | 5.7 / 14 |
| GPU 16 x 2 | 0.020 / 0.0015 | 0.004 % | 5.7 / 14 |
| GPU 16 x 3 | 0.011 / 0.0006 | 0.002 % | 5.7 / 14 |
| GPU 16 x 4 | 0.0060 / 0.0003 | 0.001 % | 5.7 / 14 |
| GPU 16 x 8 | 0.0007 / 0.00004 | 0.0001 % | 5.7 / 14 |
| CPU 1 ms (the default reference) against CPU 16 substeps | 2.61 / 0.29 | 1.02 % | 5.0 / 14 |
| GPU 8 x 1 / 2 / 3 / 4 / 6 / 12 against CPU 8 substeps | 1.47 / 0.56 / 0.14 / 0.041 / 0.064 / 0.011 | 0.04 to 0.001 % | 5.7 / 13 to 15 |
| no contact: GPU 16 x 1 / 16 x 3 against CPU 16 | 0.0005 / 0.0002 | 0.001 % | 0 |
| no contact: GPU 8 x 1 / 8 x 3 against CPU 8 | 0.0042 / 0.0002 | 0.002 % | 0 |
| no contact: CPU 1 ms against CPU 16 | 0.42 / 0.12 | 1.02 % | 0 |

Default 16 x 1: the hair's energy within 7.4e-11 J of the reference (largest kinetic energy 9.2e-7 J), largest clamp force
difference 0.46 % of the weight, largest overlap 7.5 um against 8.0 um, end-of-step residual median 3.9e-10 N, 99th
percentile 1.0e-7 N; 17 steps of 11000 repeated with more sweeps. The solver's error is a hundred times smaller than the
difference between the 1 ms and the 1/16 ms reference (the time step's own effect). With contact the error does not fall
strictly with the sweeps at 8 substeps (0.041 mm at 4 sweeps, 0.064 at 6): contact events amplify small differences.
The residual itself (every force term) at a perturbed state with contacts: within 1.6e-7 of the largest term of the
reference's `RodSystem.residual` (float32 round-off).

### 8.6 Numerical dissipation (the balance of section 6, the 14-fibre long scene)

| run | swing: drag / friction / numerical [J] | settle: drag / numerical [J] | Ek decay rate (settle) |
|---|---|---|---|
| CPU 1 ms (default) | 7.112e-5 / 1.24e-8 / 3.59e-7 (0.50 %) | 9.79e-8 / 2.16e-9 (2.15 %) | 4.83 1/s |
| CPU 8 substeps | 7.133e-5 / 1.25e-8 / 5.47e-8 (0.08 %) | 1.005e-7 / 4.74e-10 (0.47 %) | 4.88 1/s |
| CPU 16 substeps | 7.134e-5 / 1.26e-8 / 3.21e-8 (0.04 %) | 1.008e-7 / 3.27e-10 (0.32 %) | 4.88 1/s |
| GPU 16 x 1 (default) | 7.134e-5 / 1.25e-8 / 3.23e-8 (0.05 %) | 1.008e-7 / 3.29e-10 (0.32 %) | 4.88 1/s |
| GPU 16 x 8 | 7.134e-5 / 1.26e-8 / 3.21e-8 (0.04 %) | 1.008e-7 / 3.27e-10 (0.32 %) | 4.88 1/s |
| GPU 8 x 1 | 7.133e-5 / 1.28e-8 / 5.56e-8 (0.08 %) | 1.004e-7 / 4.88e-10 (0.48 %) | 4.88 1/s |

The unconverged sweeps add no measurable dissipation (GPU 16 x 1 against CPU 16: 3.23e-8 against 3.21e-8 J in the
swing); the small substep has less integrator dissipation than the 1 ms reference (0.32 % against 2.15 % in the settle).
The air damps the hair either way.

### 8.7 Speed against the number of fibres, and the default

Exploration runs first (`scene_stats`, the whole scene, alone on the machine, kernel versions in between): 8 substeps x 3
sweeps gave 0.99x / 0.96x / 0.84x / 0.74x / 0.63x / 0.47x at 14 / 50 / 100 / 150 / 200 / 300 fibres before the
three-stage row accumulation, 1.23x / 1.12x / 0.92x / 0.84x / 0.74x / 0.40x after it; 16 x 1 (after it) 1.45x / 1.32x
/ 1.07x / 0.92x / 0.72x / 0.45x; 16 x 1 failed at 200 fibres in the pre-roll and at 500 (then: retries with more
substeps only, no curvature ramp). 16 x 1 is both cheaper and more accurate than 8 x 3 (8.5: 0.027 against 0.137 mm), so
it is the default.

Timing of record (`run_timed.py --hair long --engine gpu --fibres N`, one run after the other, each started by a wait
loop once the 1-minute load was below 0.5 and no process used the GPU; load 0.39 to 0.49 at the starts, GPU 0 % and
15 MiB, RTX 5070 Ti, 2026-11-25 05:28 to 05:35; `results/long_gpu/timing_N.json`):

| fibres | 14 | 50 | 100 | 150 | 200 | 300 | 500 |
|---|---|---|---|---|---|---|---|
| real-time factor | 1.41x | 1.29x | 1.04x | 0.89x | 0.75x | 0.44x | 0.22x |
| physics wall time for 11 s [s] | 7.80 | 8.52 | 10.61 | 12.39 | 14.61 | 24.75 | 49.29 |
| touching edge pairs mean / max | 14 / 34 | 61 / 110 | 193 / 299 | 340 / 545 | 517 / 758 | 891 / 1299 | 1988 / 2722 |
| repeated steps (pre-roll included) | 2 | 25 | 73 | 99 | 178 | 786 | 874 |

Default: **100 fibres** (1.04x), the largest count at real time. 1000 fibres were not timed. Where the time goes: a sweep
is one thread block per fibre running about 50k cycles (clock64: stencils 6.6k + 10.7k, rows, contacts, the reduction
17.5k at 14 fibres), about 20 us, independent of the fibre count while all blocks are resident (about 280 fibres at 4
blocks per multiprocessor, limited by 255 registers per thread); the step is 16 such sweeps plus the list, the residual
pass and the end of the last substep in one CUDA graph (0.63 ms at 14 fibres), plus the arm (about 80 us) and the host.
Above 280 fibres the blocks run in waves, the contacts grow (4 touching pairs per fibre at 500) and more steps need
retries. Options not taken (time): a persistent kernel for the whole step (no launch gaps, the fibre's state kept in
shared memory), fewer registers without spilling, a joint solve of touching fibres (fewer retries in dense bundles),
or a reduced model of the dense tress (CLAUDE.md: reduced models when a full model cannot be real time).

### 8.8 Video (`results/long_gpu/`)

`hair.py --hair long --engine gpu --video`, 100 fibres: the same pipeline (states, clips, `video_clean.mp4`,
`video_detailed.mp4`, `video_closeup_clean.mp4`, `video_closeup_detailed.mp4`), heatmap and 1x playback as the long
variant; strands drawn 0.3 mm thick (close-up 0.16 mm), true 55 to 85 um. The close-up was reframed (user): the old
long close-up looked from the arm's side (azimuth 150 deg) with the clamp above the frame and the arm's links in front of
the tress. First try: from the +x side towards the robot's base (azimuth 180 deg): no occlusion, but the white arm right
behind the thin strands (poor contrast) and the clamp at the top edge. Four candidates rendered from the saved states
(azimuth 150 / 180 / 210 / 225 deg, looking down 20 to 35 deg); kept: azimuth 210 deg, 20 deg down, 0.40 m from
(0.45, 0, 0.445) m: the clamp and the whole tress in the frame against the table, the arm beside it, the side-to-side
swing across the image. The panel of the detailed videos names the solver (GPU, 16 substeps, 1 sweep), the fibre
count, the strand widths and the speed of record (1.04x, physics only, the load and the GPU state at its start).

### 8.9 Tests and files

* `tests/test_rod_gpu.py` (new): the residual against the reference's at a perturbed state with contacts (1.6e-7 of the
  largest term), the bending and twisting blocks against `der.py` (full and Gauss-Newton), the convergence of the sweeps
  to the native reference with the same substeps (no contact: 2.6e-6 / 1.0e-9 / 7.6e-10 m for 1 / 8 / 32 sweeps; contact
  without friction: 1.9e-5 / 5.2e-6 / 5.5e-7 m), the vectorised bending strain. With `test_rod_native.py`,
  `test_rod_scenes.py`, `test_rod_der.py`: 30 passed.
* New: `src/rod/hair_gpu.py`, `examples/p_hair/validate_gpu.py`, `tests/test_rod_gpu.py`, `results/long_gpu/`. Changed (each
  backed up as `*.bak_2026-11-25gpu`): `src/rod/hair_scene.py` (engine option, GPU pre-roll, vectorised strain, log),
  `examples/p_hair/hair.py`, `hair_clips.py`, `run_timed.py`, `README.md`, `research.md`. Not touched: `cpp/rod`, the CPU
  engine, `results/straight`, `curly`, `long`, other examples.
