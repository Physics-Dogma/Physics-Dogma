# Cloth example: research log (2026-11-21)

Every attempt in order, including the ones that failed. Numbers of the final model are in README.md.

## 1. Choice of the solver: the shell solver of the project is not reused

`src/shell` is an explicit Belytschko-Lin-Tsay quad shell with J2 plasticity (ping-pong ball, can). For a woven fabric it does
not fit: (a) the explicit step is bounded by the membrane wave speed, `sqrt(E t / rho_A) = sqrt(6.3e3 / 0.1036) = 247 m/s`,
so with 12.5 mm elements `dt < 5e-5 s` (2e4 steps per second of a 441-node sheet, plus the stiffer bending modes of the
smaller elements), while the motion of interest (pendulum, drape, about 1 Hz) needs nothing of that; mass scaling or
artificial damping to get around it would change the physics. (b) Plasticity and the BLT rotations are not needed; the cloth
needs bending at very low stiffness against a stiff membrane, i.e. an implicit method. So a new implicit solver was written
(`src/cloth`, `cpp/cloth`).

## 2. Parameters (a literature search by a sub-agent, then my own checks)

* Found and used: Clyde, Teran, Tamstorf 2017 cotton poplin: areal density 103.6 g/m2, thickness 0.18 mm (Table 2), tensile
  curves (Fig. 2, digitised: warp 6.3e3 N/m, weft 8.3e3 N/m secants between 0.6 and 2 % strain), bias curve (shear 2.0e2 N/m
  derived with nu = 0, low confidence).
* Not found: the bending of that poplin (they ran ASTM D1388 but do not print the overhang lengths; their thesis was not
  reachable). Searched for a 100 % cotton plain weave with cantilever bending length and areal density in one readable
  source: none found. Used instead: Ozdil et al. 2014 (Tekstil ve Konfeksiyon 24(2)) fabric Ne 50/1, twist 4.0, 56 x 31
  threads/cm (the poplin has 55.1 x 33.9): G = 14.0 / 4.2 mg cm warp / weft, 7.7 overall (their Fig. 11), drape coefficient
  47.5 % (their Table 2). Their areal density and drapemeter dimensions are not given.
* Friction: Suelar et al. 2013 (cotton on cotton, 0.39 kinetic for the tight plain weave), Inoue 2011 (KES MIU 0.161 against
  steel wires: used for the steel table and rail); cotton on the pad material: no source found, 0.5 is an estimate.
* Air: Cd = 1.17 (Hoerner 1965 via Marchand et al. 2024), impermeable fabric (Rogina-Car et al. 2020 air permeability).
* Papers that were blocked (403 or paywall) are listed in the sub-agent report: Penava 2014, Hu and Chan 1998, Alam 2019,
  MDPI Textiles 2025, Seram and Rupasinghe, Kenkare 2005, Clyde's thesis, Nuru et al. 2025 (SAGE, a 150 g/m2 cotton plain
  weave with bending lengths 4.0 / 4.0 cm or 3.0 / 3.1 cm in two control rows, not readable so not used).

## 3. Bending discretisation

* First: the hinge-based quadratic bending of Bergou et al. 2006 (`3/A_e |K_e x|^2` with cotangent stencils). On the
  regular mesh with alternating diagonals a cylinder of curvature kappa gave 1.46 x and 2.23 x the exact `B kappa^2 / 2` for
  bending along the grid and along the diagonal: strongly anisotropic, rejected.
* Second: the vertex-based form `B L_I^T M^-1 L_I` (Wardetzky et al. 2007) with barycentric vertex areas: 1.10 for every
  direction at 81 x 81 nodes, converging to 1.125, the bias of barycentric areas on this mesh (nodes of valence 8 and 4 get
  4/3 and 2/3 of a cell). Rejected.
* Final: the same with the mixed Voronoi areas of Meyer et al. 2003: 0.901, 0.950, 0.975 at 21, 41, 81 nodes for all three
  directions, the deficit being the half-cell strip along the free edges that the interior-node operator leaves without
  bending energy (natural boundary condition, first order in the element size). Constant Hessian.

## 4. Python reference and the native engine

* `src/cloth/reference.py`: energies, exact gradients checked by finite differences (membrane gradient and Hessian, contact
  barrier, friction, drag: `tests/test_cloth_reference.py`).
* C++ v1 (Eigen SimplicialLLT, sweep-and-prune on x only): equal to the reference (same Newton counts, positions within 1e-8
  m), but far from real time in rough profiling (most time in the pair search, the factorisation and the line search; about
  10 Newton iterations per step).
* C++ v2: uniform spatial hash for the pairs, one candidate search per Newton iteration over the whole sweep of the step
  (it covers the CCD, the line search and the next point), a block sparsity pattern that only grows (the symbolic analysis is
  redone only when a new contact block appears), the supernodal Cholesky of `cpp/fem` compiled into the module. About 3 to 6
  times faster than v1. The iteration count stayed the main cost (section 9).

## 5. Scene design

* Corner of a cloth hanging over the table edge, pinched there: rejected. The jaw axis has to be normal to the hanging flap,
  so the hand straddles the plane of the table edge and its body or the arm intersects the table top.
* Pinching a cloth lying flat (pressing the fingertips on the table, the closing jaws raise a fold): rejected, the fold is
  below the mesh size and needs the fingertip geometry against the table.
* Chosen: the handkerchief hangs over a round steel rail (a towel rail) above the table; the near corner is free in space.
* The symmetric drape put both layers between the jaws (16 mm apart, jaws open 40 mm): the drape was made asymmetric (fold
  line at 0.14 m of 0.25 m), checked against the capstan limit of the rail friction: tension ratio 1.27 < exp(0.161 pi) = 1.66,
  so it stays on the rail.
* First approach path (joint blend from the ready pose) passed through the rail and exceeded the joint speed limits (up to
  2.2 x): the robot now starts with the hand already turned for the side pinch, the approach goes round the cloth with
  Cartesian waypoints (IK every 50 ms, C2 spline), within 47 % of the speed and 72 % of the acceleration limits.
* A square rail (16 x 16 mm box) snagged the coarse cloth at its sharp edges (gaps down to 2e-13 m, Cholesky breakdown): a
  real towel rail is round, the rail is now a capsule (axis segment, offset by the radius). The initial drape around it had
  to put the nodes on a larger circle so that no chord of the mesh cuts into the bar.
* The first lay-down (lowering only, then rising with the open hand) left the cloth in a heap hooked on a finger. Now the hand
  lays the cloth out on the table while lowering, moves the corner back over the laid part (the cloth folds onto itself),
  opens, and pulls the fingers out backwards along their axis before rising; heights keep the hand housing 5 mm above the
  table (arm and hand against the table are not simulated, so the path keeps them apart).

## 6. Two-way coupling problems and their fixes

* First contact of the closing jaws (50 mm/s per finger): the arm's step (linearised pad force with zero stiffness before
  contact) prescribed a pad motion through the cloth thickness, the cloth Newton could not reach it. Fix: the cloth step
  reports "blocked" (obstacles not arrived and the CCD step stays below 5 % for 3 iterations, or below 1e-6), the coupled step
  is rolled back and cut in halves (step cutting as in `src/grasp/dynamic_grasp.py`, down to 78 us), with the 1 kHz
  zero-order hold of the torque kept inside cut steps.
* Interface tolerance 5 mN absolute was incompatible with 30 to 60 N pinch forces: now 5 mN + 0.2 % of the force.
* Closing at the hand's 50 mm/s gave impact transients of 60 to 97 N per pad (rigid fingers on a 0.18 mm layer, the value set
  by the numerical barrier): the hand now closes in position mode to a 6 mm gap, then runs the grasp command at 5 mm/s.
* The interface iteration oscillated while holding (0.1 to 0.5 N): the condensed stiffness was computed per pad and the cross
  term between the two pads was missing (for a squeezed layer it is as large as the direct term). Now the joint 6 x 6 condensed
  tangent of both fingers is used; the interface then converges in one iteration while holding.
* Friction made the cloth's force on the pads inconsistent with the tolerance of the cloth Newton: the stop test bounded only
  the step `|p|/h`, but under sticking friction (regularised Coulomb, damping coefficient `mu lambda / eps_v`) a tiny step
  still leaves a large force residual (about 1.5 N on a pad). A force-residual test was added.
* The rendering sub-agent found the cloth passing through the drawn finger bodies (only the pad faces were obstacles; the cloth
  wrapped round the pad edge into the finger), with up to 9 % local strain and the cloth staying caught after the release.
  Each finger is now two rounded boxes (pad and finger body, bounds of the Menagerie meshes, 1.5 mm edge radius).
* The broad phase did not grow the boxes of rounded obstacles by their radius (pairs missed, a state started intersecting):
  fixed in both engines.

## 7. Contact numerics

* kappa = 1 N/m for the table and rail let the cloth be jammed against the rail at absurd gaps (1e-13 m) and the Cholesky
  broke down: kappa = 100 N/m for table, rail and self-contact, 400 N/m for the fingers. A Levenberg-Marquardt shift of the
  Newton matrix is applied only if the Cholesky still fails by round-off (it changes the iteration path, not the converged
  state; counted per step).
* The parallel supernodal factorisation made runs non-reproducible (a failing run passed when rerun): one thread by default.
* A moving obstacle pressing cloth against the table crept into it (each Newton iteration moved it by the short CCD step, the
  gap shrank tenfold per iteration): the "blocked" criterion above.

## 8. Newton tolerance

* `|p|_inf / h < 1e-4 m/s` alone: inconsistent with friction (section 6).
* Plus `|g_i| < 1e-5 N` per node: stalls in compressed, buckling regions (the incremental potential is not convex there, the
  positive definite Hessian proposes micro-steps along near-zero stiffness directions; the residual hovered at 1.0e-5 N for 40
  iterations in a free pendulum).
* Final: force residual of every node below 20 % of a node's weight (the standard finite element criterion, scaled with the
  mesh) and `|p|_inf / h < 1e-3 m/s`. The effect on the scene is measured with a run at 100 x tighter tolerances
  (README, "Convergence").

## 9. Newton stagnation at round-off (finer meshes)

The finer scene meshes (31 and 41 nodes per side) failed during the grasp ("coupled step not converged even at 78 us"). Trace: in
the stiff frictional pinch at small cut steps the Newton step was already tiny (`|p|/h = 4e-7 m/s`) but the force residual
(5e-5 N) could not be reduced: the energy decrease it needed (about 1e-15 J) is below the round-off of the incremental
potential, so the line search either failed or accepted round-off steps forever. First fix (accept when the line search fails
and the step is within tolerance) did not trigger, because the line search "succeeded" with round-off; final criterion: converged
at round-off when the step is within the step tolerance and the accepted decrease is below 1e-12 of the potential (flag
`roundoff` in the step info). With it the 31-node scene passes the grasp.

## 10. Validation outcomes (numbers in README.md)

* Cantilever: first-order convergence to the exact heavy elastica (58.8, 49.9, 45.8 degrees at l/4, l/8, l/16, extrapolated
  41.6 against 41.49); the l/24 strip stalls at the round-off of the line search before the force tolerance (dropped). At the
  scene's 12.5 mm the bending length is not resolved (81.6 against 62.7 degrees for a two-element overhang).
* Drape: 67 to 72 % against the measured 47.5 %: failed. Sensitivity (one parameter at a time): shear 50 N/m gives 54 %, the weft
  bending alone 71 %, a softer membrane 73 %. The shear stiffness (our derivation from a bias strip, low confidence) controls it;
  not refitted.
* Energy: implicit Euler removes 36 to 64 % of the peak kinetic energy within 1 s of a corner-clamped release without air
  (h 1.25 to 5 ms), about as much as the air drag; slow convergence with h (high-frequency waves). BDF2 would be the next step.
* Self-contact: rod drape, no crossings, every step converged.

* Scene studies: the step (2.5 ms) and tolerance (100 x tighter) variants agree with the default to 0.1 mm on average up to the
  lift, then part by 40 to 140 mm on average (the cloth sliding off the rail and turning while hanging from one corner is a
  bifurcation); forces agree. 31 x 31 mesh: same up to the lift (1.8 mm), but Newton 35 per step and 598 cut steps; 41 x 41
  failed in the lift (coupled step unconverged at the smallest cut, 6.10 s). Open: the solver's robustness in the pinch on fine
  meshes.

## 11. Real time

Rough internal profiling only (shared machine, not reported): the default scene is several times slower than real time, the
largest part being the Newton iterations of the cloth (about 10 per step on average, more when the cloth slides off the rail
and folds) times the factorisation and contact work per iteration. `run_timed.py` measures it on an idle machine. A reduced
model (CLAUDE.md) was not built: the scene is dominated by large rotations, folding and self-contact, where a linear POD basis
of the positions does not apply, and a nonlinear manifold or contact-aware reduced model trained on this full model is a
project of its own.

## 12. Second round (follow-up of the main agent, 2026-11-21 evening)

Idle-machine timing of the first version by the main agent: 0.203 x real time (not real time). Four items: numerical damping,
mesh resolution, shear stiffness, real time.

### 12.1 Energy books and BDF2
* Every step now books the work of the air drag, of the frictional slip (all bodies) and of the moving obstacles (barrier and
  friction on the obstacle vertices), all with the forces at the end of the step; the change of the system energy (kinetic,
  gravity, membrane, bending, barrier) minus these is the integrator's (numerical) share. Both engines, `StepInfo.E_start`,
  `E_end`, `W_drag`, `W_slip`, `W_obst`; the scene sums them over cut sub-steps (`log.npz`).
* First booking: the remainder did not shrink with the step for either integrator, and single steps booked +175 mJ: the 30 N
  pinch times micrometre normal motions of the fingers, integrated with the end-of-step force only. The barrier work of the
  moving obstacles is now booked with the trapezoidal rule (barrier gradient at both ends of the step).
* Variable-step BDF2 (Hairer, Norsett, Wanner, Solving ODEs I, III.5; used for cloth by Choi and Ko 2002, "Stable but
  responsive cloth", SIGGRAPH) in the incremental-potential form, drag and friction on the BDF2 velocity `(x - x_hat)/(beta h)`;
  implicit Euler on the first step and when the step grows more than twofold (zero stability of variable-step BDF2 below
  `w = 1 + sqrt 2`). History (positions, velocities, obstacle vertices, step) saved and restored with the rollbacks of the
  coupled step. Tests: BDF2 free fall approaches the exact parabola with the spurious root 1/3; implicit Euler stays bit-identical
  between the engines; under BDF2 the engines agree to the Newton tolerance (a line-search test decided differently by the
  round-off of differently ordered energy sums makes the paths part at the 1e-7 m level).

### 12.2 Fine-mesh failures: understood and fixed
* The 31 x 31 hold needed about 76 Newton iterations per step, the 41 x 41 run failed in the lift. Single-step experiments on a
  saved hold state: pad friction off did not help (still about 40 iterations), a lower pad barrier stiffness made it worse.
  Cause 1: the barrier between a cloth node and the pad box was summed over the box's triangles, so near the internal diagonal
  of a face and near the box edges a node got a second, concave term (point-edge distance) that pushed it sideways with up to
  about 1 N under the 30 N pinch, invisible to the Gauss-Newton Hessian. Fix: a point against a rigid convex obstacle (table,
  finger boxes) uses its distance to the obstacle as a whole (smallest point-triangle distance, C1 for a convex polyhedron), one
  term per point and obstacle; additive CCD for it with the bound `|P_point| + max |P_vertex|`. Hold steps: 20, 13, 10, 6
  iterations instead of 41, fail, 13, fail.
* Cause 2 (then both fine meshes failed at 4.32 s, the start of the grasp): the cloth wraps the pad's rounded edge along a
  line parallel to it, the cloth-edge against pad-edge pairs became nearly parallel, their closest points jump, the energy is
  not smooth there; Newton stalled with 0.1 to 0.4 N of residual force and the interface iteration oscillated. Fix: the
  edge-edge mollifier of Li et al. 2020 (IPC, sec. 4.3) on all edge-edge barriers (smooth to zero for parallel edges, where the
  point contacts take over), also in the lagged friction normal force. With both fixes the 31 x 31 run passes grasp and hold
  with 3.5 Newton iterations per step on average and one cut step (up to 5.5 s).

### 12.3 Bending resolution
* The cantilever error at coarse elements is the interior discretisation, not the free edges: at 4.5 mm and 2.3 mm a 0.25 m
  wide strip gives 55.9 and 48.7 degrees against 58.8 and 49.9 for the 40 mm strip (exact 41.5). First-order convergence:
  within a few degrees needs elements of about 1 mm (45.8 degrees at 1.1 mm), i.e. about 50 000 nodes for the 25 cm cloth;
  this is not compatible with real time (12.5 mm, 441 nodes, is already slower than real time), nor with my run times here.
  The scene keeps a coarse mesh and the bending error is stated; see README.

### 12.4 Shear stiffness
* A sub-agent search found no shear measurement of a poplin; the best fully read measurement of a 100 % cotton plain weave is
  the KES-FB1 shear rigidity of Patil et al. 2019 (IJFTR 44:217-222, Table 3, control fabric 123.9 g/m2): G = 0.91 gf/(cm deg)
  = 51.1 N/m. It replaces my derivation from the invalid bias strips (200 N/m). Not fitted to the drape test.
  A FAST value of 199.46 N/m for a 55 x 30 /cm poplin (Sayem 2017) was seen only in a search snippet (not used).

### 12.5 Speed
* Rough profile (loaded machine, only for choices): pair search plus CCD 46 %, factorisation 28 %, assembly 9 %, contact 5 %,
  arm 5 %. OpenMP over fixed chunks of the pair search (concatenated in order), the CCD (a min reduction), the contact
  evaluation and the membrane elements (values in parallel, summed and scattered in element order): bit-identical results for 1
  and 8 threads (checked over 6 s of the scene). Default 8 threads. Energy books switched off in run_timed.py (diagnostics; the
  physics is bit-identical). The earlier observation of a run that failed once and passed when repeated is not explained by
  threading (the factorisation with 8 threads also gave identical results).

### 12.6 Results of the second round
* Energy books in the scene windows (6 runs, Euler and BDF2 at 5, 2.5, 1.25 ms): the integrator's share stays 23 to 47 % for
  both schemes and does not fall with the step; with 10 times tighter force tolerance the lift remainder is the same (-1.66 against
  -1.61 mJ), so it is neither the step nor the Newton tolerance: energy removed from the very stiff contact and membrane modes
  (omega h >> 1). Not below 10 %; stated in the README. Pendulum (resolved motion): BDF2 removes about half of what implicit
  Euler removes (32 against 56 % at 5 ms). BDF2 kept as the default.
* Drape with the measured shear stiffness, relaxed to rest with implicit Euler (the first BDF2 drape runs had not come to rest
  after 3 s: 39.7 % and 35.3 % were not static): 53.7 % at 12.5 mm, 39.8 % at 6.25 mm, against 47.5 %: not passed, strongly
  mesh-dependent. Sensitivity at 12.5 mm: shear 200 N/m 70.5 %, weft bending 57.3 %, warp bending 54.7 %, softer membrane 50.5 %
  (not monotonic in the bending: the number of drape folds changes on this coarse mesh).
* Scene convergence after the contact fixes: 31 x 31 and 41 x 41 run through (Newton 15.7 and 17.5 per step, 5 cut steps each);
  pinch 30.0 N and carried load 0.0635 N in all; hanging length 299.3, 298.0, 304.3 mm; node distance to the default up to
  the lift 1.8 and 2.5 mm mean (4.1 and 4.4 mm max). After the slide-off the runs part (bifurcation), as do the step and
  tolerance variants.
* The default mesh stays 21 x 21: the forces and the hanging shape are converged in the sense above; a bending-resolved mesh
  (about 1 mm) is out of reach (section 12.3).

## 13. Third round: accuracy first (user decision 2026-11-21: the cloth example is an exception to the real-time rule)

### 13.1 Bending convergence: the test, not the element
* The first cantilever test fixed three node columns (x <= 0). With rotation-free elements that puts the zero slope half an
  element inside the clamp and leaves a curvature kink at the clamp node (the discrete curvature there is half the true one):
  a first-order error of the TEST. Clamp-free test: a strip of length 2 l with only the centre row fixed; by symmetry the slope
  is zero at the centre, each half is the clamped heavy elastica. Result: 46.0 and 42.55 degrees at l/4 and l/8 (exact 41.49):
  errors 4.5 and 1.06 degrees, ratio 4.2, second order. The element (cotangent Laplacian with Voronoi areas) converges at second
  order, the rate expected of rotation-free and subdivision Kirchhoff-Love elements too, so no new element was implemented.
* A full load from the flat state overshot into another equilibrium on long overhangs (chord angles above 90 degrees, the tip
  curled under the support): static solutions are now found by load continuation (gravity ramped over 40 quasi-static steps,
  a step that does not converge repeated with half the pseudo-time step).
* Scene-scale cantilever (overhang 25 mm, the case of the 12.5 mm mesh, elastica 62.7 degrees): 90.0 (12.5 mm), 81.3 (6.25 mm),
  67.7 (4.17 mm), 65.5 (3.125 mm) degrees on a 50 mm strip and 64.5 degrees at 3.125 mm on a 0.25 m strip (as wide as the
  cloth): within 2 degrees at 3.125 mm. New default 81 x 81 nodes (3.125 mm).
* A second benchmark with a closed form: the first idea, a strip on two node rows fixed in position, is not a simply supported
  beam (it cannot shorten its span and sags only by stretching, about ten times too stiff): rejected. Used: the clamp-free
  cantilever at small deflection (l = 0.7 c) against Euler-Bernoulli q l^4 / (8 B).

## 14. Fourth round (2026-11-22): the method robot simulators use, Vertex Block Descent (user: "a simulation like this cannot take that long")

The converged IPC / Newton solver is an offline method (81 x 81: about 123 Newton iterations per 5 ms step in the lift, 50 min
of wall time per 0.5 s simulated; 121 x 121 did not converge). Survey of MuJoCo, Isaac Sim / PhysX, Newton, Genesis and the
GAUGE benchmark in `survey.md` (sub-agent, checked). Choice: Newton's `SolverVBD` (Vertex Block Descent, Chen et al. 2024),
the only one that is both GPU real time and a minimiser of the implicit Euler incremental potential of a continuum energy.

### 14.1 Implementation
* `src/cloth/vbd.py` (Python reference) and `src/cloth/vbd_warp.py` (GPU, Warp): the reference's potential unchanged
  (orthotropic StVK, cotangent bending, drag, IPC barrier with mollifier, lagged friction), minimised by VBD as in Newton
  (3 x 3 Newton step per vertex, distance-2 colouring: 7 colours on the 81 x 81 grid, Gauss-Seidel across colours, Jacobi
  inside, 10 iterations, inertial start, DAT planes and radius cap, tile solve). Deviations: survey.md section 8.
* Python against Warp, first version all float64: equal to 5e-17 m on a sheet on the table. With self-contact the paths parted
  by 1.7e-4 m in one step: the DAT share `lambda = aB / (aA + aB)` is the ratio of two round-off numbers when neither side wants
  to move (y - x is round-off after an untruncated initialisation); wanted approaches below 1e-6 of the gap now count as zero
  (then 1e-14 m agreement).
* VBD against the converged reference, one step from the same state (folded sheet, round bar, pad pressing and sliding):
  the VBD state approaches the reference's minimiser with the iterations (single-step error 7e-4, 5e-4, 2e-4, 2e-5 m at 10,
  100, 1000, 10000 iterations in the hardest step; 3e-9 m at 10000 in another): same energy, slow convergence of block
  Gauss-Seidel on the stiff membrane, as expected.

### 14.2 Speed (rough profiling, not timings of record)
* First GPU version: 300 ms per 1 ms step at 81 x 81. Causes: (a) the query distance of 3 mm put about 180 inactive in-plane
  neighbour pairs in every vertex list (the 3.125 mm mesh's non-adjacent primitives are 2.2 mm apart): query distance now 2 mm
  (radius cap 0.43 mm per detection, 0.85 mm per step), 1 pair per vertex on average; (b) one thread per vertex: a GPU of
  70 SMs got 35 warps per colour, latency bound: tile solve as in Newton (a block of 8 to 32 lanes per vertex sharing its
  triangles, bending row and pairs, fixed-tree block sums, deterministic); (c) float64 on a consumer GPU (1/64 of float32):
  the membrane, drag, bending, barrier, friction and the block reductions now run in float32 on float64 differences (edges at
  the start of the step plus the float32 step displacements; pair coordinates relative to a member), positions and the
  displacement accumulation stay float64. Strain resolution 3e-8 (the cloth's strains are 1e-5 and up). With that the
  Warp engine agrees with the float64 Python reference to 1e-7 to 5e-6 m per step in a squeezed contact stack (float32
  round-off amplified by the barrier), 3e-7 m with the finger blocks. (d) CUDA graphs for the three phases of a step.
  Per colour about 15 us (latency floor of the block), about 2 ms of GPU per 1 ms step at this stage.

### 14.3 Coupling with the dynamic Panda
* The reference's interface iteration (rollback until the cloth force matches the linearised force to 5 mN + 0.2 %) did not
  converge with VBD: its 10-iteration force is not a smooth function of the finger pose (0.1 to 1 N scatter at 8 N), every step
  was cut to 16 us and failed (4.38 s, first jaw contact).
* One linearly implicit staggered pass instead (Q_c, K_c with the vertex-block Schur complement as S, no iteration): unstable in
  the hold, the hand vibrated by 0.7 to 0.95 mm per 1 ms step (the unconverged VBD response is not the S the arm used; the
  difference acts explicitly on a stiff contact), the cloth got crumpled (pair lists overflowed).
* Final: the fingers are rigid translational VBD blocks inside the cloth solve, as a gripper in Newton's single VBD solve, with
  the exact one-step response of our arm: its semi-implicit step is linear in the contact force, z1 = z_free + dt^2 A^-1 Q
  (A = M + dt D, torque held over the period), so the pad centres move by c_free + G F with G = dt^2 J A^-1 J^T; the block
  energy 1/2 d^T G^-1 d over the fingers' translation d from the free pose is minimised with the cloth (rigid blocks first in
  each iteration, as Newton), then the arm takes its step with the cloth's end force (moments lagged one step). No interface
  iteration, no step cutting; the mismatch between the arm's pad pose and the cloth's finger blocks is logged (iface_err,
  a few um).
* The pinch then held (30 N per finger) but its force was wrong by up to 13 N vertically and the largest nodal force residual
  stayed 3 to 5 N even at 1000 iterations: a vertex at the pad edge oscillated across the 1 um wide stick zone of the lagged
  friction (eps_v h), a full Newton block step without line search overshoots it every iteration (not the DAT truncation:
  checked, no plane bound). Fix: a backtracking (Armijo) line search on the vertex's local incremental potential for
  vertices with contact pairs (inertia and bending exact quadratics, membrane, drag, barrier and friction evaluated); with it
  the residual fell to 0.02 to 0.4 N and the pinch to -29.95 / 29.95 N with the vertical load equal to the cloth's weight.
  Newton has no line search; this is a deviation (an established part of block-descent minimisation, it only changes the
  path, not the minimum).
* Friction smoothing velocity: with the reference's 1 mm/s the stick zone stays too stiff for 10 iterations (vertical load
  3.9 N instead of 0.06 N); Newton's default friction_epsilon 1 cm/s gives 0.09 N. Used for VBD (and in the reference runs
  that VBD is compared with). Creep of a held cloth at that smoothing: about eps_v times load / capacity, 20 um/s here.

### 14.4 Profiling after the coupling and line-search changes (rough, for choices only)
* Finger block: a single-thread 6 x 6 solve with dynamic indexing (local memory) cost 98 us per iteration; block elimination
  in 3 x 3 blocks and a compacted list of the vertices touching a finger (flag, scan) brought it to 16 us.
* The condensed finger stiffness (K_ff - K_fi H_ii^-1 K_if over the vertex blocks) was indefinite when a pair has several cloth
  members (an edge against a pad edge: the vertex-block Schur complement over-subtracts); on 41 x 41 the pinch then produced
  -734 N on the arm and the hand flew off. Only point-against-finger pairs are now condensed (each vertex's term is positive
  semi-definite since its block contains those pairs); the others enter directly. Then the hold on 41 x 41 carried exactly
  the cloth's weight (0.061 to 0.067 N against 0.0635 N), pinch 30.0 / 30.0 N.
* GPU time per 1 ms step at 10 iterations on 81 x 81: about 3 ms (7 colours x 24 us of tiled solve per iteration, detection
  0.3 ms, finger block 0.2 ms).

### 14.5 Convergence of VBD on the measured cotton (the central result of this round)
* Hanging cloth on the rail, 81 x 81, from the IPC-settled state, robot still, 0.3 s, h = 1 ms. Converged IPC / Newton
  (implicit Euler, same potential, 2 Newton iterations per step): largest node motion 0.84 mm, largest speed 1.7 cm/s, largest
  edge strain 0.04 %. VBD: 10 iterations: 7.45 mm from the reference state, speeds 0.15 m/s on average and up to 0.52 m/s
  (free corners flapping), largest strain 1.33 %; 30 iterations: 2.9 mm, 0.06 / 0.13 m/s, 0.49 %; 100 iterations: 3.3 mm
  drift, 0.04 / 0.12 m/s, 0.34 %. Chebyshev acceleration (VBD paper, not in Newton) at 10 iterations: rho 0.9: 4.8 mm,
  0.69 %; rho 0.97 diverged (44 mm, 7.7 %); at 30 iterations rho 0.9 / 0.97: 2.5 / 2.2 mm. (The Chebyshev code was removed
  again: it brought no qualitative change and had no Python mirror.)
* Cantilever, clamp-free strip 50 mm wide, released flat under gravity with air drag, 3 s, h = 1 ms, against the IPC / Newton
  run of the same release (validate_vbd.py cantilever, results/validation/vbd_cantilever.json): 25 mm overhang on 3.125 mm
  elements: reference end chord angle 60.3 deg (heavy elastica 62.7 deg), VBD 86.4 / 81.3 / 86.4 deg at 10 / 30 / 100
  iterations (tip 11 / 9 / 11 mm from the reference); Peirce overhang 2c = 18.1 mm on 2.26 mm elements: reference 43.9 deg
  (elastica 41.5), VBD 133.7 / 95.1 / 98.2 deg (at 10 iterations the tip curled under the clamp). The VBD strip hangs far
  lower than the converged one (largest nodal force residual at the end 0.2 to 13 mN against a node weight of 0.01 mN: the
  iterations stop far from equilibrium every step and the error accumulates as motion), so the measured bending length is not
  reproduced at an affordable iteration count on a mesh that resolves it.
* Drape (Cusick, 30 cm on 18 cm, 6.25 mm mesh, 4 s): VBD 10 iterations 15.4 % with the cloth still moving at 0.54 m/s,
  30 iterations 11.3 % (0.41 m/s) (reference, IPC relaxed to rest: 39.8 %; measured 47.5 %): the unconverged cloth keeps
  moving (jitter) and has not come to rest.
* One step against the reference from the same state (folded sheet, round bar, pad pressing and sliding): with the scene's
  query distance 2 mm the VBD state stopped 0.45 mm from the minimiser at any iteration count: the reference's step moves a
  vertex by 0.55 mm, more than the DAT radius cap (0.43 mm per detection), so the truncation (DAT damping) stops it short;
  with 4 mm (cap 1.3 mm) the error fell to 4e-5 m at 3000 iterations. DAT removes real motion whenever a vertex must move
  more than about 0.4 mm in a step (0.4 m/s at 1 ms).
* Scene. 81 x 81, 10 iterations: the hanging cloth flaps and creeps on the rail, the pinch holds after the fixes above, but in
  the lift (the cloth slides off the rail and hangs from the corner) the edge strain rises to 13 % at 5.5 s and 50 to 70 % at
  6 to 6.5 s, the contact pair lists explode (20 000 pairs) and the run is lost. 30 iterations with Chebyshev 0.9: 42 % at
  6.0 s. 41 x 41, 10 iterations: hanging quiet, hold correct, lift: 36 % at 6.0 s, 88 % at 9 s, vertical load on the fingers
  -16 N (cloth weight 0.06 N); 100 iterations: 12 % at 6.0 s; 300 iterations: 7.8 % at 5.7 s with 1.6 N on the fingers.
  21 x 21, 10 iterations: the cloth slid off the rail during the approach (2.5 to 3.0 s), before the robot reached it.
  The overstretched edges are at the pinch boundary (16 to 20 mm from the pad centres, vertices with 30 to 120 contact pairs
  and 20 to 30 friction records), where the tension of the hanging cloth enters the stick zone of the pads.
* Friction smoothing: 1 cm/s (Newton's default) everywhere made the cloth creep off the rail (utilisation about 0.5 of the
  capstan limit, creep about half the smoothing velocity) and hit the table at 2.4 s; 1 mm/s (the reference) everywhere left
  the pinch force unconverged (vertical load wrong by up to 9 N); now 1 mm/s on table, rail and cloth, 1 cm/s on the pads
  (utilisation below 1 %: creep below 0.1 mm/s).

### 14.6 Conclusion of this round
* VBD as in Newton is implemented (GPU and Python reference, equal to float32 round-off), minimises the reference's potential
  (it converges to the reference's minimiser at thousands of iterations when DAT does not cut the motion) and handles the
  two-way pinch with the dynamic Panda. But with the measured cotton (membrane 6.3e3 to 8.3e3 N/m, bending 7.6e-7 N m) on
  meshes that resolve the bending length it is far from converged at Newton's 10 iterations and still at 100 to 300: the
  cloth behaves as a much softer, jittering material (hanging strain 30 times the converged one, cantilever 20 to 50 deg off,
  drape 15 % instead of 40 %), and the scene's lift tears it. This is what Newton's own tuning guide says ("stiffness values
  derived from measured material properties are usually far too high for VBD to converge at practical iteration counts";
  keep stiffnesses that share vertices within about 10x; raise iterations in proportion to the rings across the object) and
  what the survey found for all four simulators: none of them runs measured fabric stiffness converged in real time (Newton's
  Franka cloth example: tri_ke 1e4 in centimetre units, of the order of 10 N/m in SI if its mass unit is the gram, several
  hundred times softer than the cotton).
* The cause is structural: block Gauss-Seidel moves information one ring per iteration and the stiffness ratio membrane /
  (inertia + bending) per vertex is 1e4 to 1e5 here, so the long-wave stretching modes converge with a rate near one. A solver
  that is fast and converged for this cloth needs a global solve per iteration (Newton or quasi-Newton with a sparse direct
  or multigrid-preconditioned solve on the GPU, as GPU IPC solvers and the projective-dynamics based SolverStyle3D in Newton
  do), not a local one.
* The default of the example stays the converged IPC / Newton solver; VBD is selectable (`cloth.py --solver vbd`). No scene
  video with VBD (the run does not get through the lift).

## 15. Fifth round (2026-11-22): MuJoCo's algorithm (user: "do it the MuJoCo way, and GPU-accelerate it if possible")

### 15.1 Reading MuJoCo
* Source of the installed version (3.16.0 tag) and of MJWarp (main, 2026-11-20) read: engine_passive.c (flex stretch and bend
  forces), engine_core_util.h/.c (stretch metric, Hessian blocks, flex Hessian), engine_metric.c / engine_forward.c (the
  discrete integrator's effective metric, shift, smooth solve), engine_core_constraint.c (contact Jacobian, diagApprox,
  impedance, discrete implicit rows, refsafe, reference), engine_solver.c (primal Newton / CG), engine_collision_flex.c and
  engine_collision_driver.c (flex contacts), user_flexcomp.cc (metric and bending compile), the Computation and Modeling docs.
* MJWarp supports 2D flex under the discrete integrator; its Newton factorises dense / tiled blocks per world (many small
  worlds in parallel), not a single 20 000-dof cloth.

### 15.2 Implementation (src/cloth/mj_model.py, mj_reference.py, mj_native.py, cpp/cloth_mj)
* Model: exact ports of MuJoCo 3.16's compile of the isotropic membrane metric (`ComputeStiffness` / `MetricTensor`), the
  flap stencils (`CreateFlapStencil`) and the bending stencil (`ComputeBending`): equal to MuJoCo's compiled
  `flex_stiffness`, `flex_edge`, `flex_edgeflap`, `flex_bending` to 3e-16 (relative).
* Found on the way, with MuJoCo itself: in 3.16 the 2D membrane is 4 times too soft (a uniaxial sheet stretches 3.98 times
  F L / (E t W)) and the bending rigidity is 3/4 (1 - nu) D; MuJoCo 4.0.0 fixed both (changelog item 11). Our membrane is the
  textbook StVK energy written in MuJoCo's squared-edge-length form, `W = 1/4 s^T K s`, built from the measured orthotropic
  plane-stress stiffness (checked against the Green-strain energy to 1e-12); MuJoCo's isotropic law cannot take the poplin
  (shear 51 N/m against 3.2e3 N/m for an isotropic law with its tensile stiffness).
* Bending: MuJoCo's edge stencil with the measured rigidity (MuJoCo 4.0's factor `B / (A0 + A1)`) on our alternating-diagonal
  mesh: cylinder energy 0.949 / 0.975 / 0.987 of exact along the warp and the weft at 21 / 41 / 81 nodes, but 1.475 / 1.487 /
  1.494 along the diagonal (anisotropic, 49 % too stiff); the vertex form with Voronoi areas: 0.902 / 0.950 / 0.975 in all three
  directions. The vertex form stays the default (`--bending mujoco` not exposed in the scene; `mj_bending` setting).
* Step: MuJoCo's collision primitives, rows, impedance with the discrete integrator's implicit rows and refsafe, the effective
  metric, primal Newton with MuJoCo's stopping test; exact line search for the piecewise-quadratic pyramidal cost (a sweep over
  sorted breakpoints; the first version evaluated the derivative at every breakpoint, O(rows^2), 169 ms per step at 41 x 41),
  a bracketed Newton line search for elliptic cones; arm coupled in the same solve (Schur complement of the 8 arm dofs).

### 15.3 Our implementation against MuJoCo 3.16 itself (tests/test_cloth_mj_vs_mujoco.py, validate_mj.py mujoco)
* Same models in both (MuJoCo's compiled flexcomp grid, vertices, masses; our ports of its 3.16 compile). MuJoCo's own smooth
  solve (block PCG capped at `iterations`) does not converge with 100 iterations for this stiffness ("Flex stiffness is too
  ill-conditioned ..."), so the reference runs use iterations 5000 (it caps both the PCG and Newton).
* A first comparison showed mm differences: MuJoCo's `flexvert_xpos` after `mj_step` holds the start-of-step positions
  (kinematics are not recomputed); with `mj_kinematics` + `mj_flex` before comparing: hanging cloth 5e-10 m after 200 steps.
* Results: hanging 9 x 9 (pinned corners, 0.47 m of swing) and cantilever: 5e-10 m; cloth dropped on a sphere, a rotated box,
  a tilted capsule (default contact parameters): the same contacts and Newton iteration counts in every step, positions
  within 4e-9 m over 250 steps; elliptic cones (impratio 1 and 10): the same, 1e-11 to 4e-9 m; self-collision (13 x 13 on a
  sphere and the floor): one step from MuJoCo's state within 1.3e-6 m (MuJoCo's GJK stops at ccd_tolerance; ours exact),
  contacts equal except in a few steps (a pair overlapping by less than that tolerance); pinch between two force-driven slide
  boxes (their dofs in the same solve): one step from MuJoCo's state within 1e-16 m except where the two stop Newton at
  different points inside the tolerance (1.4e-9 m); the free run of the swinging pinched cloth parts by 1e-4 m after 0.6 s
  (sensitivity, not a model difference: the one-step errors stay at round-off).

### 15.4 MuJoCo's soft contact on the measured cotton (each tried with MuJoCo itself, then in ours)
* Pinch with MuJoCo's defaults (solref 0.02 1, solimp 0.9 0.95 0.001 0.5 2, flex radius = half the thickness 0.09 mm): two
  0.1 kg boxes pushed together with 30 N pass straight through the 21 x 21 cloth within 20 ms and the cloth falls (MuJoCo 3.16).
  Cause: the row regularisation `R = (1 - d)/d diagA` uses the inverse vertex mass (1.5e-5 kg), so the contact stiffness of a
  light vertex is about `K d^2 m / (1 - d)` (0.03 N/m per row at 81 x 81): no stiffness of the soft model holds 30 N on 0.18 mm.
  solref 0.01 / solimp .95 .99 (MuJoCo's flex examples): also lost; solref 1e-4 with refsafe on: lost after 0.2 s; held only
  with a 1 mm flex radius (the pads 0.7 mm into each other) or near the rigid limit (timeconst -> 0, refsafe off: R floors at
  `(1 - mjMAXIMP)/mjMAXIMP diagA`).
* Rigid limit everywhere: about 50 Newton iterations per step for a wavy cloth on the table (MuJoCo itself: 45), and with
  friction the contacts flicker (sliding pushes the end-of-step distance positive, the contact is not detected the next
  step), the cloth slid off the rail faster than with soft rows.
* Rail with MuJoCo's default (pyramidal) soft friction: viscous in the stick regime (MuJoCo docs, "slow slippage"), the
  viscosity per contact proportional to the vertex mass: the draped cloth slides on the rail at 0.5 / 1.5 / 3.5 / 15 mm/s
  (21 / 31 / 41 / 61 nodes, ours) and 3.1 mm/s in MuJoCo itself at 41 (21 x 21 holds in MuJoCo too). impratio 10 or 100 with
  the pyramid: faster (6.5 mm/s, the stiffer pyramid rows flicker). MuJoCo's documented remedy, elliptic cone + impratio 10:
  0.12 mm/s in MuJoCo itself at 41 x 41, 0.1 mm/s in ours at 41, 61 and 81 nodes, 1 Newton iteration per step.
* First choice (later replaced, 15.5): MuJoCo's default solref / solimp on table, rail and self-contact, the rigid limit on the
  pads, elliptic cones with impratio 10, flex radius 0.09 mm. Penetration with the soft rows: the cloth sinks 0.15 mm (core
  below the table top) under a doubled layer, 0.6 mm into the rail, 1.6 to 1.8 mm into the rounded rim of the drape disc.

### 15.5 The scene with MuJoCo's contact parameters (41 x 41, h = 1 ms; independent crossing check of src/cloth/check.py)
* Defaults on table, rail and self, rigid pads (refsafe off), elliptic cone, impratio 10, flex radius 0.09 mm: the story runs
  (pinch 30.0 N held from Close to Fold, load in Carry = the cloth's weight), but the soft rows give way under the robot's
  loads: the lift pulls the cloth 6.4 mm into the rail, the lowering hand presses it 10.6 mm into the table, fold layers overlap
  by the whole 0.18 mm and pass through each other (264 402 edge-triangle crossings summed over 725 checked states, about 1100 at
  the end); edge strain up to 12.8 %. First run 25 min; a profile showed 15 factorisations per step and a symbolic analysis
  nearly every step (self-contact blocks kept growing the pattern): the pattern is now reset to the base graph plus the current
  self-contact blocks when it has grown by 30 %, ranks of the Hessian blocks are cached per row, and the last factorisation of a
  Newton solve is skipped when the improvement or gradient test already stops it (all exact); then 12.5 min.
* Rows "resolved" (solref timeconst 1e-6 s everywhere, refsafe on: MuJoCo replaces each row by the stiffest zero-restitution
  spring the step resolves): the cloth holds on the rail (0.02 mm/s, 6 um), but the pads with the default impedance pass
  through the cloth (pinch 0 N, strain 27 %). "hard" (the same with solimp 0.9999): the cloth slides on the rail at 11 mm/s
  with 16 Newton iterations per step. Rigid limit everywhere (refsafe off): slides at 14 mm/s (the contacts flicker: a rigid
  row ends the step exactly at the distance where MuJoCo stops instantiating the contact).
* "step" (chosen): the resolved spring set directly, solref (timestep, 1) with the default solimp on table, rail and
  self-contact (refsafe then leaves it as authored), the rigid limit on the pads, refsafe off: rail 0.02 mm/s, 6 um; full scene:
  pinch held, the cloth at most 0.35 mm in the rail, 0.30 mm in the table, 0.3 mm in the pads; but self-contact still saturates
  at the full overlap (cores crossing) from the lift on: 27 949 crossings summed, about 110 at the end, edge strain up to 8.9 %
  during the lift (the IPC run: 7.4 % at the pinch). Cause: no continuous collision detection in MuJoCo; a layer that moves more
  than the 0.18 mm thickness in a 1 ms step relative to another is not seen before it is through. Against the IPC run of the
  same mesh: 2.8 mm (hanging) and 3.0 mm (hold) mean node distance, the carried load 0.0634 against 0.0635 N; from the lift on
  the runs part (25 to 120 mm), as the IPC mesh and step variants did among themselves (research 12.6).
* Flex radius 0.5 mm with the "step" rows (41 x 41): no edge-triangle crossing in any of the 725 checked states (the deepest
  self overlap 0.85 mm of the 1 mm between two layers' mid-surfaces), the cloth at most 0.34 mm into the rail and 0.53 mm into
  the table, the pads 0.1 to 0.4 mm into the inflated cloth. One transient: at the first touch of the jaws (4.432 to 4.437 s) an
  edge at the corner stretches to 45 % for 6 ms (two states above 20 %; the 99.9th percentile of the per-state maxima is 9 %):
  the rigid pad rows remove the overlap of the 1 mm thick shell in one step. Chosen: radius 0.5 mm (the cloth's collision shell
  is 1 mm thick, as the gap of the IPC barrier before; MuJoCo's docs: the radius "might be constrained by considerations related
  to collision detection").

### 15.6 Mesh
* Bending resolution (scene-scale cantilever, 25 mm overhang, elastica 62.7 deg; the same static solutions as the IPC solver,
  since the energy is the same: validate_mj.py cantilever): 90.0 / 81.3 / 67.7 / 65.5 deg at 12.5 / 6.25 / 4.17 / 3.125 mm.
  Peirce overhang 2c: 48.6 / 43.5 deg at 4.5 / 2.3 mm (exact 41.5).
* Cost of the MuJoCo-algorithm scene (rough profiling, not timings of record): hanging about 7 ms per step at 41 x 41; in the
  pinch phases about 15 Newton iterations per step, each a sparse Cholesky of the cloth (factorisation 1.5 / 4.4 / 13 ms at
  41 / 61 / 81 nodes with 8 threads; 61: 10.2 ms with 1 thread, 5.3 with 4, 4.9 with 16); a 41 x 41 run 10 to 13 min of physics.
* Chosen 61 x 61 (4.17 mm, 2.2 elements per bending length, cantilever 5 deg off): 81 x 81 (2.8 deg) costs about three times as
  much (each factorisation three times, the same number of Newton iterations), 41 x 41 (19 deg off) does not resolve the
  bending length.

### 15.7 GPU or CPU
* The linear algebra decides: the Newton Hessian `M + h D + h^2 K + J^T D J` of the measured cotton is badly conditioned (largest
  eigenvalue of `Mhat` over the vertex mass 2.3e3, 8.7e3, 3.4e4 at 21, 41, 81 nodes, h = 1 ms); block-Jacobi PCG to MuJoCo's
  1e-8 needs 252, 563, 1050 iterations (MuJoCo's own block-preconditioned smooth solve stops at its 100-iteration cap with a
  4.5e-3 residual). On the GPU each PCG iteration is a few launches of a 20 000-dof sparse product, latency bound (tens of us):
  tens of ms per Newton direction, against 4 to 13 ms for the CPU supernodal Cholesky. Warp has no sparse direct solver; MJWarp
  factorises dense or tiled blocks per world (built for thousands of small worlds), not one 20 000-dof cloth. So the fast path
  is C++ with OpenMP (cpp/cloth_mj, the supernodal Cholesky of cpp/fem); no Warp engine was written for this solver.

### 15.8 Validation numbers (validate_mj.py; README "Validation of the MuJoCo-algorithm solver")
* Against MuJoCo 3.16: hanging 5.5e-10 m (200 steps), cantilever 5.6e-11 m (300), dropped on a sphere 3.5e-9 / 1.7e-10 m
  (pyramidal / elliptic), on a rotated box 5.0e-11 / 6.2e-9 m (250 steps; contacts equal in every step, Newton iterations equal
  except 2 of 250 steps with the elliptic cone); MuJoCo's pinch with its defaults: the boxes 1.6 m through each other after
  0.1 s; held with a 1 mm radius and solref 1e-4 / solimp .95 .99 (pads 0.7 mm into each other) or near the rigid limit.
* Cusick drape with the scene's contact parameters: 40.8 / 44.3 / 20.2 % on 12.5 / 6.25 / 3.125 mm (measured 47.5 %; IPC
  53.7 / 39.8 %), all at rest, no crossing; not converged with the mesh (the finest mesh: more, deeper folds). With MuJoCo's
  defaults and 0.09 mm: 22.2 / 37.9 % (12.5 mm: 15 crossings; the cloth 1.6 to 1.8 mm into the disc rim).
* Scene at 41 x 41 with the final parameters against the IPC run of the same mesh: mean node distance 2.1 mm (hanging), 2.5 mm
  (hold), the carried load 0.0635 N in both, the runs part from the lift on (18 to 49 mm mean).

* Rail creep sweep with the scene's 0.5 mm radius (validate_mj.py rail, mj_rail_creep.json; sliding speed of the longer edge,
  deepest contact, mean Newton iterations): MuJoCo's defaults with the pyramid 1.5 / 12.0 / 11.2 mm/s at 21 / 41 / 61 nodes
  (1.1 to 1.3 mm deep); defaults with the elliptic cone and impratio 10: 0.12 / 0.11 / 0.10 mm/s at 41 / 61 / 81 (1.4 mm deep);
  "step" with the pyramid 1.0 mm/s; "step" with the elliptic cone (the scene): below 0.013 mm/s at 41 / 61 / 81 nodes, 0.18 to
  0.24 mm deep, 1.1 to 1.5 Newton iterations; "resolved" 0.004 mm/s; "hard" 6.2 mm/s with 22 Newton iterations per step.

### 15.9 The default run (61 x 61, h = 1 ms, results/handkerchief)
* Physics 2298 s for 14.5 s (rough; the main agent times it with run_timed.py): over the 20-minute guide. Cause (profiled): in the
  9.5 s from the grasp to the fold Newton needs 17 to 21 iterations per step (the rigid pad rows and the elliptic cones; MuJoCo's
  own Newton behaves the same on such rows, 15.4), each with a sparse Cholesky of the 11 000-dof cloth (about 4.4 ms) and, in the
  fold, a new symbolic analysis when self-contacts appear: 150 to 350 ms per step. Hanging on the rail: 1 iteration, 19 ms.
* Story complete: pinch 30.0 N from Close to Fold, load in Carry 0.0635 N (the weight), laid out and folded (25 % of the nodes
  layered at the end). Penetration: rail 0.40 mm, table 0.87 mm (lay out), pads 0.33 mm (0.95 mm for an instant), self up to the
  whole 1 mm shell; 2 to 4 edges through the cloth from 7.0 s on (894 summed over 725 checked states), at the squeezed pinch;
  edge strain 9 % at the pinched corner (shear 51 N/m), 12 % in the lift, one state 20 %.

### 15.x Timing of record of the MuJoCo-algorithm default (main agent, 2026-11-22)

* First attempt, failed: `run_timed.py` was started with the base `python` (3.13). The C++ module is built for 3.11, so
  `make_mj_cloth` fell back to the Python reference (`ClothMJPython`, dense SuperLU factor of about 7 s per call). 1.0 s was
  simulated in 22 683 s; stopped. Profile of 20 steps: 533 s, of which 476 s in `splu`. Not a timing of the C++ engine.
* Second attempt, `compliant_finger` environment (Python 3.11, C++ engine `ClothMJ`, 8 threads), idle machine (1-minute load 0.42
  at the start, GPU 0 %): 14.5 s simulated in 2304.4 s of physics, **0.0063x real time**. `results/handkerchief/timing.json`.
  The clips were re-rendered afterwards so that the panel of `video_detailed.mp4` shows this value.

### 15.y User decision (2026-11-22)

The user accepted the recommendation: the contact parameters stay as chosen (solref timeconst 1 ms on table, rail and
self-contact; rigid limit with refsafe off on the pads; elliptic cone, impratio 10; flex radius 0.5 mm), not MuJoCo's defaults,
because with the defaults the 30 N grip passes through the cloth. The mesh stays 61 x 61 (accuracy first; 41 x 41 would be about
3x faster but the cantilever is 19 deg off). The cloth stays an exception to the real-time rule (0.0063x).

## 16. Sixth round (2026-11-22): Isaac Sim's FEM cloth, ported (user: "그거 그대로 구현해봐", implement it exactly as Isaac Sim does)

### 16.1 Reading PhysX and omni.physx
* PhysX `main` at 7d6f6ac8 (2026-11-13, the version of Isaac Sim 6.2 / omni.physx 110.4) read again, now in full: the cloth
  kernels (FEMCloth.cu, FEMClothUtil.cuh, FEMClothExternalSolve.cu, FEMClothConstraintPrep.cu), the host side (PxgFEMCloth.cpp:
  triangle pairs, edge ownership, rest data, flexural stiffness; PxgFEMClothCore.cpp: partitions, the copy chains, solve / step /
  finalize), the GPU narrowphase (femClothPrimitives.cu: box vertex and box triangle with the convex SAT and `polyClip4`, capsule
  and sphere triangle; femClothClothMidPhase.cu: self-collision pairs), the shared contact code (deformableAndParticleUtils.cuh:
  `solveRigidDbContact`, `solveDbDbContact`, mass splitting), the TGS loop (PxgTGSCudaSolverCore.cpp) and omni.physx's USD side
  (ovphysx tree: UsdInterfaceDeformable.cpp, omni.physics.parse, Descriptors.h).
* Corrections of survey.md 2b (applied there): Isaac's defaults are not PhysX's header defaults (16 position iterations, not 4;
  linear damping 0.005, not 0.05; self-collision filter 2 rest offsets, not 0.1; rest offset 0.02 m); TGS resets the XPBD
  multipliers in every sub-step (verified: `if (!isTGS)` around every lambda load and store); omni.physx gives every vertex the
  same mass; gravity and damping are applied once per step in Isaac's default scene.

### 16.2 Running Isaac Sim itself
* Isaac Sim 6.2 (conda env `isaacsim`, Python 3.12) runs headless on the RTX 5070 Ti: `SimulationApp({"headless": True})` starts
  in 10 s; the first GPU step compiled the PhysX kernels for sm_120 (180 s, cached afterwards). Two things were needed: attach
  the stage explicitly (`get_physx_simulation_interface().attach_stage`, then `simulate` / `fetch_results`), and the carb
  setting `/physics/suppressReadback` true so that the tensor API (`omni.physics.tensors`, warp backend) runs on the GPU (the CPU
  view does not implement the deformable getters). Runner: `examples/m_cloth/isaacsim_case.py`.
* Defaults measured in Isaac Sim (a body made with `deformableUtils.set_physics_surface_deformable_body`, the path of Isaac's
  `DeformablePrim`): free fall of one step 0.0027237 m = g dt^2 with vz = -0.16343056 m/s, i.e. gravity once per step and linear
  damping 0.005 1/s (unchanged with `PhysxSurfaceDeformableBodyAPI` applied); TGS (a run with `solverType` TGS set is identical to
  the default run, PGS differs by 1e-4 m); rest offset 0.02 m (the cloth rests 20.0 mm above a box; authored 0 also gives 0.02 m,
  authored 0.5 mm gives 0.5 mm).

### 16.3 Implementation
* `src/cloth/isaac_reference.py` (NumPy, float32, the reference), `src/cloth/isaac_warp.py` (Warp kernels, one per PhysX kernel
  launch), `src/cloth/isaac_coupling.py` (the arm), `ClothScene._step_isaac` (scene.py), `--solver isaac` in cloth.py,
  cloth_live.py, run_timed.py, `examples/m_cloth/validate_isaac.py`, `tests/test_cloth_isaac.py`.
* Failures and fixes on the way, in order:
  1. A stretched 5 x 5 patch differed from Isaac by 1.2 mm after one step and oscillated where Isaac's came to rest. Cause: in the
     shared pair, triangle 1's membrane used the positions from before triangle 0's correction (a tuple built before the loop).
     After the fix: 2 x 2 and 3 x 3 node patches agree with Isaac to 2.6e-8 to 2.3e-6 m (round-off of float32).
  2. From 4 x 4 nodes on, our results differ from Isaac's (3e-4 m after one step of a bent 4 x 4 patch). Isaac numbers the
     triangles in the order of its BV32 cooking (not accessible from Python); the triangle order decides the pair matching and the
     Gauss-Seidel order. Test: the same case with 6 random triangle orders in our port spreads by 2 to 3 times our difference to
     Isaac (validate_isaac.py isaacsim, isaac_vs_isaacsim.json). The partition and copy scheme is PhysX's; the order is not.
  3. Contacts: a cloth dropped on a sphere, a capsule and a box touched one step later in Isaac than in our port. Cause: PhysX refits
     the cloth's broadphase bound in `preIntegrate`, after the broadphase of the step, so the broadphase works on the bound of the
     step before. With this (`bp_lag` 2 in our counting) the first contact step agrees to 1.4e-7 m in all three cases, and the
     later differences stay inside the triangle-order spread. Unauthored rigid contact offsets follow omni.physx's
     `max(2 dt^2 g, 0.02 x smallest extent)` (5.45 mm at 60 Hz).
  4. Self-collision (folded 9 x 9 cloth on a box): in Isaac the upper layer passed through the lower one in step 3, in our port
     (adaptive pair refresh, the parser default) it did not. With the pairs refreshed once per step (the value 1 that comes with
     `PhysxSurfaceDeformableBodyAPI`, which must be applied to switch self-collision on) the step-3 state agrees to 8e-5 m (the
     triangle-order spread is 1.3e-4 m) and the layer passes through as in Isaac. Isaac's value therefore depends on the API:
     1 with `PhysxSurfaceDeformableBodyAPI` (the bodies with self-collision), 0 (adaptive, with the speculative bound expansion)
     without; setting 1 for every body first broke the agreement of the drop cases at their first contact step (2.4 cm), now
     `IsaacSettings.pair_updates()` follows the rule.
  5. In the scene the cloth fell off the rail at once: the first broadphase bound was taken from the rest shape (flat at z = 0),
     before the scene set the draped positions. Now the bound of the first step is the one at insertion (as PhysX).
  6. The pads closed through the cloth and through each other (finger slide -1.3 mm): our arm had no joint limits in this coupling.
     A PhysX articulation enforces them; added (hard limits in the sub-step).
* GPU against reference, one step from the same state (tests/test_cloth_isaac.py): 1e-7 to 4e-7 m with box, capsule and sphere
  contacts and with self-collision, 1e-6 to 4e-6 m for strongly stretched free cloth (float32 round-off of 16 sub-steps; atomics
  and FMA on the GPU); the same contact counts and active contacts in every step.

### 16.4 What Isaac's cloth does with the measured cotton (each checked in Isaac Sim itself where possible)
* Hanging on the rail (61 x 61, 16 iterations, 2 s): 26 % edge strain at the 99th percentile in Isaac Sim (ours 25.8 %), mean
  3.86 % (ours 3.88 %), mean node distance ours to Isaac 2.7 mm; physically 1e-5. With 32 / 64 iterations (ours) 5 % / 1 %; with 8
  iterations 99 %, with 4 the cloth falls through the rail. The membrane is effectively orders of magnitude softer than the
  measured 7.3 kN/m (one Jacobi-averaged sweep per sub-step on a 61-node-long cloth).
* Rigid body on cloth: a 50 g box dropped on the cloth lying on a table goes through it in Isaac Sim (the cloth ends 4.5 to 5 mm
  inside the table); our port the same (the box decelerates by 5 % in the contact step). Mass-split position contacts give a
  1.7 mg vertex between two rigid bodies almost no stiffness.
* The pinch: the force-limited 30 N grasp closes the pads onto the finger joint limit (pad gap 0.17 mm); the cloth pushes back with
  9 mN per pad (mean over Hold 9.3 mN), friction can carry at most mu x that: the corner slides out in the lift at 6.1 s. Grip
  lost. This is not repaired: it is what Isaac's contact law does (the rigid box above shows the same law in Isaac Sim).
* The cloth then creeps along the rail (it was asleep until the fingers came within the contact distance at about 3.9 s; once
  awake its lowest point sinks from 67 to 25 mm between 5.3 and 11 s) and falls to the table at about 11.5 s, where it lands
  crumpled (largest edge strain 344 %, layers through each other: the self-collision pairs are refreshed once per step, the bound
  lags one step, the cloth hits the table at about 2 m/s and goes up to 32 mm into it before the contact exists). In the 2 s rail
  comparison Isaac Sim itself sank faster than our port (lowest point 65.0 against 67.6 mm), so the creep is Isaac's too.

### 16.5 Validation (validate_isaac.py; numbers in README "Isaac solver")
* Against Isaac Sim (12 cases, `isaac_vs_isaacsim.json`): round-off up to 3 x 3 nodes; from 4 x 4 on within the triangle-order
  spread in every case and step; the first contact step of drops on a box, a capsule and a sphere agrees to 1e-7 m; the 61 x 61
  handkerchief on the rail 0.25 to 2.7 mm mean node distance over 2 s, hanging strain p99 25.8 % against Isaac's 26.1 %.
* GPU against reference: the capsule case once differed by 8.7e-5 to 1.9e-4 m in its first contact step. Cause: the rail axis is
  parallel to the flat cloth, the closest point of segment and triangle is not unique, and float32 rounding in the two
  narrowphases picks points up to 9 cm apart along the rail. Given the same contact list the engines agree to 3e-8 to 6e-8 m;
  the test compares them on the reference's contacts (PhysX has the same ambiguity).
* Cantilever (16 iterations, the scene's 4.17 mm): 75.5 deg against the elastica's 62.7 (MuJoCo algorithm and IPC on the same
  mesh 67.7); Peirce l = 2c: 61.7 / 74.9 deg on 4.5 / 2.26 mm against 41.5. The error grows with mesh refinement at a fixed
  iteration count (the membrane gives way: strain p99 5 to 10 %) and shrinks with iterations (2.26 mm: 93.8 / 81.8 / 74.9 / 65.9
  deg at 4 / 8 / 16 / 32). Every strip falls asleep within 1.3 s.
* Cusick drape (16 iterations): 66.6 / 67.0 / 63.0 % on 12.5 / 6.25 / 4.17 mm against the measured 47.5 %, not at rest after 4 s.
  The support disc is built from PhysX primitives (12 rotated boxes, 96 capsules) since the port has no cylinder.
* Iteration count, scene (`isaac_iterations_scene.json`): 4 iterations lose the cloth in the settling (it falls through the rail,
  371 nodes end below the table); 8 and 32 iterations let it slide off the rail at 2 to 3 s (8: 99 % strain, too soft to hold; 32:
  5 % strain, it creeps and never falls asleep), 32 then drops it through the 4 cm table top (95 nodes end below it); only 16
  iterations bring the hand to the cloth, because the cloth fell asleep on the rail at 1.3 s. No run holds the pinch (load in
  Carry 0 in all four).

### 16.6 Cost (rough, not timings of record)
* Default run (idle machine at its start): 10.0 s of physics for 14.5 s, 11.5 ms per 1/60 s step, about 1.45 x real time; the cloth
  is asleep (not simulated) for the first 3.9 s. 4 / 8 / 32 iterations: 7.8 / 26.9 / 20.6 s (the crumpled cloths have many more
  contacts).
* An instrumented profile (GPU synchronised around every phase) could only be taken while another user's job held the GPU at 99 %
  (the absolute times were 10 times those of the idle run); shares in the lift .. end window: rigid-contact passes 27 %, membrane and
  bending 26 %, self-collision 15 to 20 %, narrowphase, sort, prep and bound refit 6 %, the arm 3 %. About 1 000 kernel launches
  per step: launch bound at 3 721 nodes.

### 16.7 Conclusion of this round
Isaac Sim's FEM cloth is ported with its defaults and agrees with Isaac Sim itself to round-off where the triangle order is
fixed and to the order spread otherwise. With the measured cotton it is not a usable model of this handkerchief: the default 16
iterations leave the membrane 26 % stretched where the fabric stretches 1e-5, the bending is anisotropic by 52 % on this mesh and
not derived from a material constant, the cantilever and the drape miss the measurements by 13 to 20 deg and 16 to 20 points,
and the mass-split position contact cannot transmit a pinch (9 mN of 30 N) or stop a rigid body pressing the cloth onto another
(checked in Isaac Sim with a falling box). What keeps the Isaac cloth on the rail at 16 iterations is the sleeping. The MuJoCo
algorithm stays the default.

## 17. Seventh round (2026-11-22): the open problems of the MuJoCo-algorithm default (user: "고칠거 다 고쳐", fix everything)

Four problems, in the order given: the Cusick drape, the edges through the cloth at the pinch, the speed, the Isaac port's contact
reduction. Every attempt is listed, including those that did not work. Diagnostics ran from checkpoints of the default scene
(the whole scene state pickled at 3.9, 4.4, 4.7, 5.3, 6.0, 6.9, 6.94, 7.5 and 8.7 s; a restored run reproduces the original run
bit for bit). The machine was shared with another agent's GPU and CPU jobs (load 11 to 53 on 16 cores) during this round: all
times below are rough, none is a timing of record.

### 17.1 Cusick drape (validate_mj.py drape, results/validation/mj_drape.json)

Before: 40.8 / 44.3 / 20.2 % on 12.5 / 6.25 / 3.125 mm (one run each, measured 47.5 %). Checked in the order asked:

1. At rest: yes, in every run. The drape coefficient (projected every 0.1 s) is constant to 0.001 from about 3 s on, the kinetic
   energy at 5 s is 1e-11 to 4e-9 J (the cloth's potential energy changes are 1e-4 J), largest node speed 4e-5 to 1e-2 m/s (a few
   hem nodes). The first study's 4 s were enough; the new study runs 5 s (6 s for the first seeds).
2. The drape coefficient: Ozdil et al. (read again, their section 2 and Fig. 1) compute CD = (S_p - pi R1^2) / (pi R2^2 - pi R1^2)
   from the image of the shadow on a paper ring, S_p including the part on the holder: the same formula and quantity as ours
   (union of the projected triangles, raster 0.5 mm). Specimen and holder radii are not stated in the paper; the standard Cusick
   pair 30 / 18 cm (BS 5058: the 30 cm specimen for drape coefficients between 30 and 85 %) is kept.
3. The support: the Cusick tester (and ISO 9073-9) clamps the specimen between two discs of the holder's diameter; the first study
   had only the lower disc. Without the clamp the folds lift the cloth off the support near its rim (0.6 to 2.4 mm at r = 80 to
   88 mm) and pull it in by 0.06 to 0.4 mm. Added: the upper disc (a MuJoCo cylinder of the same 18 cm diameter, its lower face on
   the cloth's shell). Rim radius 1 mm and the friction 0.161 then no longer matter (the clamped cloth does not slide).
4. The bending operator on the drape mesh (Delaunay disc, not the scene's grid): smallest angle 26 deg, no slivers; cylinder
   energy 0.909 / 0.957 / 0.977 of exact on 12.5 / 6.25 / 3.125 mm, the same within 0.001 for bending about 0, 30, 45 and 90 deg
   (isotropic, converging as on the grid; the missing half-cell strip along the free edge).
5. Membrane and bending: in the draped states the membrane holds 1e-5 to 5e-5 J (in-plane shear, 51 N/m), the bending 7e-5 to
   2.1e-4 J, gravity -0.9e-3 to -1.3e-3 J. The fold pattern sets the drape: with N folds the wavelength at the support rim is
   2 pi 90 mm / N (51 mm for 11 folds), i.e. 16, 8, 4 elements on 3.125, 6.25, 12.5 mm; the fold crests are much sharper than the
   wavelength. The coarse meshes cannot form many-fold patterns (the discrete bending stiffens folds of a few elements), so they
   stop in states of few folds and high drape coefficient.
6. The perturbation: the first study broke the symmetry with white noise of 1 mm/s per node: a different perturbation on each
   mesh (its energy spread over more and more grid-scale modes), so the three meshes did not start from the same problem.
   Replaced by a mesh-independent field (vertical velocity of the overhang, angular modes 1 to 16 with random amplitudes and
   phases, 1 mm/s rms, "modes", seeds 0, 1, 2) and by single modes cos(N theta), 3 mm/s ("mode:N", N = 5 to 11) to look for
   other fold branches.
7. The measured value (Ozdil et al. 2014, read in full): 47.5 % is fabric 3 of their Table 1 (Ne 50/1, twist factor 4.0, 56 x 31
   threads/cm plain), the fabric whose bending rigidity (14.0 / 4.2 mg cm warp / weft, 7.7 overall) the model uses: drape and
   bending are of the same fabric. Not stated: areal density (from the construction 11.8 tex x (56 + 31) /cm = 103 g/m2 without
   crimp, 106 to 111 with 3 to 8 % crimp; the model's 103.6 g/m2 is within 7 %, 2 % in bending length), thickness, shear, specimen
   and holder diameters, the number of folds. The model's shear stiffness (51 N/m) is another fabric's (params.py).

Results (clamped, at rest, no crossing in any run; DC = drape coefficient, U = gravity + membrane + bending energy at rest):

| mesh (nodes) | starts | drape coefficient | folds | U at rest [J] | wall (rough) |
|---|---|---|---|---|---|
| 12.5 mm (481) | modes seeds 0 / 1 / 2 | 54.5 / 43.6 / 44.4 % | 4 / 7 / 7 | -7.64e-4 / -8.23e-4 / -8.21e-4 | under 1 min each |
| 12.5 mm | mode:5 ... mode:10 | 44.6 / 45.7 / 47.3 / 50.9 / 51.9 / 48.0 % | 5 to 8 | -7.6e-4 to -8.2e-4 | |
| 6.25 mm (1876) | modes seeds 0 / 1 / 2 | 43.5 / 40.6 / 41.4 % | 6 / 9 / 8 | -8.93e-4 / -9.40e-4 / -9.23e-4 | 8 to 10 min each |
| 6.25 mm | mode:5 ... mode:11 | 42.5 / 38.2 / 47.6 / 41.9 / 48.4 / 46.5 / 44.2 % | 5 to 9 | -8.69e-4 to -9.56e-4 | |
| 3.125 mm (7351) | modes seed 0, mode:6, mode:9 | 24.2 / 22.4 / 20.8 % (mode:9 stopped at 3 s, KE 2.5e-8 J) | 12 / 13 / - | -1.126e-3 / -1.131e-3 / - | 25 to 30 min each |
| 2.08 mm (16466) | modes seed 0 | 21.2 % | 13 | -1.156e-3 | 62 min |
| unclamped (first protocol, modes seed 0) | 12.5 / 6.25 mm | 44.1 / 43.0 % | 7 / 5 | -9.48e-4 / -9.41e-4 | |
| shear 150 N/m instead of 51 (sensitivity) | 3.125 mm, modes seed 0 | 32.8 % | 10 | -1.040e-3 | |

(folds: maxima of the hem radius; hem radius on 2.08 mm 88 to 121 mm.)

The fold pattern is not unique: on a given mesh the seeds and single-mode starts end in different stable states, and the states
with more folds have the lower potential energy and the lower drape coefficient (6.25 mm: U from -8.69e-4 J at 48.5 % to
-9.56e-4 J at 38.2 %). Refining the mesh lowers the drape coefficient of every start and raises the number of folds, as the
coarse meshes' stiffening of short folds disappears.

* Converged answer: 21 to 22 % (one start: 54.5 / 43.5 / 24.2 / 21.2 % on 12.5 / 6.25 / 3.125 / 2.08 mm; the three 3.125 mm starts
  20.8 to 24.2 %), with 12 to 13 folds, against the measured 47.5 %. The 20.2 % of the first study's finest mesh was not an
  outlier: it was the only mesh fine enough for the folds; the 6.25 mm mesh (and the scene's 4.17 mm) is about 20 points too stiff
  in drape although the cantilever is within 3 to 5 deg there (a smooth curvature against fold crests of a few mm).
* Why it differs from 47.5 %: the model is an elastic sheet with the measured isotropic (geometric-mean) bending rigidity and
  another fabric's shear stiffness, at its elastic energy minimum. Left out: (i) the frictional hysteresis of a woven fabric in
  bending and shear (KES 2HB, 2HG): the real specimen stops in a state of fewer folds before reaching the elastic minimum, which
  is the known reason why drape correlates with the shear hysteresis (Cusick 1965); (ii) the bending anisotropy 14.0 / 4.2 mg cm
  (3.3 : 1; the stiff warp direction resists the folds that cross it); (iii) the poplin's shear stiffness: with 150 N/m (upper end
  of cotton plain weaves) instead of 51 N/m the drape coefficient on 3.125 mm rises from 24.2 to 32.8 % (10 folds instead of 12).
  None of these is a numerical error of the solver; matching 47.5 % would need measured shear and hysteresis of this fabric and
  an anisotropic, hysteretic bending model, not available (params.py). Not passed; the model is not tuned to it.

### 17.2 Edges through the cloth at the squeezed pinch (scene, 61 x 61)

* Where and when (from the saved states of the default run): the first crossing at 6.952 s (Lift), edge 250-311 through
  triangle 613 and edge 312-372 through triangle 491; triangles 491 (nodes 310, 311, 250) and 613 (372, 373, 312) are one
  triangle apart in the sheet, at the pinched corner where the cloth wraps round the edge of the left pad (nodes 250 and 372 0.1
  to 1 mm from the left pad box). The pair stays crossed to the end (2 edges; 4 between 10.7 and 12.2 s with a second pair at
  nodes 646 to 768).
* Which contacts are missing: none. From the 6.94 s checkpoint, step by step: the self-contact of triangles 491 and 613 is in
  the contact list and active in every step, its overlap grows 0.07, 0.17, 0.15, 0.28, 0.53, 0.51, 0.50, 0.48, 0.43, 0.53, 0.85
  mm (6.942 to 6.952 s) until the cores cross (2 r = 1 mm). Not a detection margin, not the pair filter (the two triangles share
  no vertex, MuJoCo's only exclusion), not the selfcollide mode (all modes give the same pairs).
* What drives it: the nodes at the pad edge chatter. Their speed is 0.2 to 2 m/s while the hand moves at a few cm/s, and their
  contacts alternate step by step between the left pad box, the left finger body box and the right pad box. The pad rows are
  rigid (solref timeconst 1e-6 s with refsafe off, the user's setting that holds the 30 N pinch): the discrete integrator's rigid
  row removes the whole overlap in one step (end-of-step distance zero, a dead-beat in position, not in velocity), ejecting the
  light vertex (1.7 mg) at overlap / h; at the end of the step the distance is zero, where MuJoCo stops instantiating the contact
  (dist >= margin - gap), so the next step has no row and the vertex comes back: a period-2 oscillation at 500 Hz. The same 2-cycle
  is in the Hold phase at small amplitude (finger slide velocity +-1e-4 m/s, pad tangential forces alternating 0.31 / 0.50 N in
  successive steps). The soft self-contact rows (timeconst 1 ms) cannot hold a vertex driven by rigid rows (their stiffness for a
  1.7 mg vertex is of the order of 10 N/m, research 15.4), so the layer is pushed through.
* Smaller step (h = 0.5 ms, the arm torque held over two cloth steps, same contact parameters), from the 6.9 s checkpoint: worse,
  vertex speeds up to 5 m/s and 11 to 14 crossings from 6.914 s on (the ejection speed overlap / h does not fall with h).
* MuJoCo's own remedy for rigid rows is refsafe (timeconst at least 2 h). Pad rows at solref (2 ms, 1) from the 6.9 s checkpoint:
  the pads go 3.9 mm into the cloth and the pinch falls to 0.7 N within 0.1 s (as found in 15.5): the grip is lost.
* Margin and gap (MuJoCo's detection settings): a margin m makes MuJoCo instantiate the contact below m - gap and move the rest
  distance to m - gap; with gap = m the contact is detected but never active (engine_collision_driver.c: exclude when
  dist >= includemargin). Neither gives a contact that acts before the overlap, so neither changes the flicker; a margin without
  gap is a thicker shell, i.e. the flex radius the user fixed.
* Not fixed. Within MuJoCo's contact model with the decided parameters there is no setting that removes it: holding 30 N on the
  light cloth needs rigid pad rows (15.4, 15.5), and rigid rows with refsafe off flicker. What would remove it is a user decision on
  the contact parameters (e.g. pad rows at refsafe's floor with a harder impedance, or rounded pad geometry without the concave
  corner between pad and finger body; not tried in the scene).

### 17.3 Speed: what MuJoCo's Newton does, ported (cpp/cloth_mj, cpp/fem/src/supernodal.cpp)

* Checked against engine_solver.c / engine_forward.c of 3.16:
  * warm start (mj_warmstart: the previous acceleration if its cost is lower than the smooth acceleration's): ported before and
    identical. In the pinch phases it is rejected in every step: at 4.7 s the warm start costs 1.19e6 against 3.2e5 for the smooth
    acceleration (final 1.4e3, scaled units), 98 % of it from the rigid pad rows, whose solution alternates between the left and the
    right pad in successive steps (the 2-cycle of 17.2). Newton therefore starts cold in every pinch step: 17 to 21 iterations.
  * incremental Hessian (HessianIncremental): MuJoCo keeps L = chol(M + J'DJ) over the quadratic rows and updates it by rank-1
    updates / downdates (mju_cholUpdateSparse) when rows change state, refactorising when a downdate loses rank; middle-zone
    elliptic contacts go into a copy Lcone by 3 rank-1 updates each, unless its flop model (HessianConeFoldFaster: fold when
    10 U > 3 (Lflops + 2 S)) says one factorisation of the cone-inclusive Hessian is cheaper (HessianConeFolded). Missing in our
    port, now implemented: rank-1 update / downdate of the supernodal factor along the elimination tree (Gill, Golub, Murray,
    Saunders 1974; the first version used a wrong formula for the off-diagonal entries, found with a unit test against a direct
    factorisation, residual 1e-3 before, 2e-16 after), the cone Hessian's 3 x 3 factor as mju_cholFactor (mindiag clamp; Eigen's LLT
    gave garbage on these positive semi-definite blocks), MuJoCo's path costs and fold rule, and L refactorised lazily (while
    MuJoCo folds, its incremental updates of L are discarded work; the next use refactorises it, the same matrix).
  * line search: ours is exact (sorted breakpoints, or a bracketed Newton for elliptic cones) where MuJoCo's stops at
    ls_tolerance; the same minimiser, 3 to 6 % of the step time; not changed.
  * symbolic factorisation: reused (re-analysis only when the self-contact pattern grows, 0.03 to 0.13 per step in the fold phases).
* Result: no speed-up in this scene. In the pinch phases about 2100 of the 2300 contacts are in the middle zone of the elliptic cone
  (the cloth sliding over the rail and in the pads) at every Newton iteration: MuJoCo's flop rule folds every iteration (as MuJoCo
  itself would), i.e. one full factorisation per iteration as before; with the update path forced, 120 000 rank-1 updates per step,
  30 times slower. In the lay-out phase (150 cones) the rule takes the update path in 35 to 45 % of the iterations: 12.5 instead of 21
  factorisations per step but 2.5 times the factor time with one thread (the supernodal factorisation runs dense blocked kernels,
  the rank-1 updates scalar ones; MuJoCo's rule assumes its own scalar factorisation). Kept as an option (`incremental`, default
  off; `tests/test_cloth_mj.py::test_incremental_hessian_matches_python`: update path, MuJoCo's rule and always-fold all give the
  Python reference's contacts and Newton iterations, positions within 1e-8 m; in the scene from the 4.7 s checkpoint 7.8e-16 m
  after 3 steps with the same iteration counts).
* One saving kept (exact algebra, round-off only): the arm's Schur complement needed H_cc^-1 H_ca (8 forward and 8 backward
  solves) per Newton iteration; now Z = L^-1 P H_ca (forward solves only), S = H_aa - Z'Z, and the direction from one forward and
  one backward solve. The solves were 7 to 16 % of the step time; this halves their work. In the scene from the 4.7 s checkpoint:
  positions within 1.9e-15 m of the previous engine after 10 steps, the same Newton iterations.
* Nested dissection instead of AMD for the factorisation: no change (the same factor time within the noise).
* Where the time goes (default run, from its per-step profile; 8 threads): the factorisations are 75 to 84 % of the step in every
  phase; Newton iterations per step 1 (hanging), 4.3 (close), 19.3 (hold), 17.1 (lift), 18.8 (carry), 20.2 (lay out). The cost is
  that of MuJoCo's algorithm with these rows: cold starts (17.2) and a full factorisation per iteration (thousands of sliding
  elliptic contacts).

### 17.4 Isaac port: PhysX's contactReduce

`contactReduce<false, true, 5>` (gpucommon/src/CUDA/contactReduction.cuh, called in femClothPrimitives.cu when a box face and a
triangle give more than 5 valid candidates) ported to the reference (`contact_reduce5`, float32) and the Warp kernel
(`contact_reduce5_mask`, warp lanes = candidate order, ties to the lowest lane as maxIndex / minIndex): duplicates (closer than
1e-4 m to a deeper candidate) dropped, then the candidate of largest separation, the one farthest from it in the contact plane,
the extreme ones on either side of that line, the deepest of the rest. Replaces "the 5 deepest". New test: 300 random small boxes
on crumpled patches, the reduction runs in 2 of them; GPU and reference contacts equal (1e-6 m). tests/test_cloth_isaac.py: 12
passed. results/handkerchief_isaac was not re-run.

### 17.5 The default run again (results/handkerchief; the previous one in results/handkerchief.bak_2026-11-22fix)

* Before re-running: `results/handkerchief` moved to `results/handkerchief.bak_2026-11-22fix` (with its timing.json). The engine of
  the re-run differs from the one before only in the arm's Schur solve (17.3, round-off); `incremental` off (the default).
* The two runs agree to 0.005 mm at 5.0 s and 0.17 mm at 5.5 s, then part (5 mm at 6.0 s, 40 mm at 7.0 s, 150 mm at the end).
* New run: pinch 30.0 N, carried load 0.0635 N (the weight), Newton 19 / 18 / 19 / 18 / 17 iterations in Hold / Lift / Carry /
  Lay out / Fold, mean 11.4, largest 35. Crossings: 2 edges from 7.325 s at a fold of the hanging cloth (nodes at u 88 to 96 mm,
  v 92 to 100 mm), then at 7.836 to 7.837 s nodes of the pinched corner (u 25 to 42 mm, v 17 to 29 mm), chattering at 0.5 to
  0.8 m/s before, are ejected at 3.5 to 5.7 m/s, the pads 2.66 mm into the shell (7.838 s), 42 edges through the cloth in one step,
  36 to 40 to the end (12 374 summed over 725 checked states; the run before: 894, 2 to 4 edges). Edge strain 47 % in that event
  (33.8 % at 7.850 s, 23.5 % at 7.840 s; 2 of 2900 sampled states above 20 %); 99th percentile of the per-state maxima 12.0 %.
  10 % of the nodes layered at the end (25 % before; the cloth folded less in this run).
* The crossings are a sample of the chatter of 17.2: the same model, two runs differing by round-off, give 2 to 4 or 36 to 40
  crossed edges. Physics wall 4174 s under load 9 to 30 (rough; not a timing of record, no timing.json written).
* Clips re-rendered by the run (cloth_clips.py): the four videos and the stills; heatmap red end 0.66 %.

## 18. Eighth round (2026-11-23): the real Franka fingers, and the pad chatter (user: real, publicly available models only; this applies to the gripper)

Task: replace the box-shaped finger pads by the real Franka finger geometry, collided the way MuJoCo collides a flex with a mesh
(or the Menagerie's own collision primitives), port that collision path and test it against MuJoCo 3.16, re-run the default
scene, and find the root cause of the 500 Hz pad chatter if it remains, without changing the user-decided contact parameters.
The machine was shared with other agents' boat and ROV jobs (load 19 to 37 on 16 cores) during the whole round: every time below
is rough, none is a timing of record.

### 18.1 Geometry and sources

* `third_party/mujoco_menagerie/franka_emika_panda` (commit `cda5236`, 2026-10-19, Apache-2.0, `LICENSE` in that folder; the
  Menagerie derived the meshes from Franka's `franka_ros/franka_description`, Apache-2.0). In `panda.xml` each finger has the
  visual meshes `finger_0` (body, off-white) and `finger_1` (the black pad), the collision geom `finger_0` (a mesh: MuJoCo uses
  its convex hull) and five boxes `fingertip_pad_collision_1..5` (README of the Menagerie, step 11: "manually designed collision
  geoms for the fingertips"); the hand has the collision mesh `hand.stl`. There is no `hand.xml` in this copy.
* Shapes, finger frame (y towards the other finger's side is negative, the pad face at y = 0): `finger_1.obj` hull (41
  vertices) is a 17.5 x 10.9 x 17.6 mm block, face at y = -0.08 to +0.03 mm (flat to 0.1 mm, faceted), sharp edges, rounded top
  corners; `finger_0.obj` hull (49 vertices) is at y >= 2.5 mm only at its base (z < 4 mm), its inner face slopes from y = 2.5 mm
  (z = 2 mm) to y = 7.2 mm (z = 35 mm), and under the pad (z = 36 to 54 mm) it is at y = 7 to 9.4 mm, i.e. 7 to 9 mm behind the
  pad face. The earlier collision body box (bounds of `finger_0.obj`) had its inner face at y = 2.5 mm over the whole length: a
  2.5 mm deep concave corner along the bottom and sides of the pad that the real finger does not have. The Menagerie's pad boxes:
  a base box 17 x 8 x 17 mm with its face at y = 1.5 mm and four bumps 6 x 4 x 6 (7) mm at x = +-5.5 mm, z = 39.5 / 50 mm with
  faces at y = 0 (four pockets of 1.5 mm between them).

### 18.2 MuJoCo's flex / mesh collision, ported (cpp/cloth_mj/src/ccd.hpp, src/cloth/mj_ccd.py)

* MuJoCo 3.16 path (read in the scratch copy of the 3.16 source): `mjc_GeomElem` (engine_collision_flex.c) has primitives for
  sphere, box and capsule against a triangle; every other geom goes to `mjc_ConvexElem` (engine_collision_convex.c) ->
  `mjc_penetration` -> `mjc_ccd` (engine_collision_gjk.c) with `max_contacts` 1 and no distance cutoff: native GJK (Montanari's
  sub-distance algorithm, `gjkIntersect` once a tetrahedron is formed), then the EPA polytope (`polytope2/3/4`, horizon, witness
  points); the contact is the midpoint of the two witness points, normal from the geom to the element, `dist = margin +` the
  witness distance; `mjc_fixNormal` does nothing for a mesh and a flex element. Supports: `mjc_meshSupport` / hill climbing on the
  hull graph (the hull vertex of largest projection), `mjc_flexSupport` (the triangle vertex of largest projection plus radius
  times the unit direction). ccd_iterations 35, ccd_tolerance 1e-6.
* Ported function by function with MuJoCo's branches, constants and order of operations, in C++ (header, double[3] arithmetic,
  -ffp-contract=off) and in Python; the hull vertices are searched exhaustively (MuJoCo's own path for meshes under 10 vertices;
  hill climbing on a convex hull ends at the same vertex except for exact ties). New geom kind `mesh` in both engines
  (`Geom.verts`: hull vertices in the geom frame; midphase on the world box of the hull).
* Against MuJoCo 3.16 (tests/test_cloth_mj_vs_mujoco.py): pairs (2 x 2 flex grids, radius 0.5 mm, random poses on the hull surface,
  `finger_1.obj`, `finger_0.obj`, `hand.stl`, about 1 900 contacts in the first check): the same contacts, distance and point
  bit-identical, normal within 4e-16. A 9 x 9 cloth dropped on `hand.stl` / `finger_0.obj` (MuJoCo's defaults, 250 steps): the same
  contacts and Newton iterations in every step, free-run positions within 2.6e-12 / 4.6e-8 m (one step from MuJoCo's state:
  1.2e-12 m). A hanging 21 x 21 cloth squeezed by two slide bodies carrying the `finger_1.obj` pad (the scene's pad rows): one step
  from MuJoCo's state within 1e-7 m, the same contacts, 60 steps. C++ = Python bit for bit (tests/test_cloth_mj.py: a mesh geom
  under a falling sheet, both cones; mesh pads on coupled bodies). The earlier suites pass unchanged.

### 18.3 The real pad mesh by MuJoCo's mesh path cannot hold the pinch

* Scene (`--gripper mesh`: hulls of `finger_1.obj` as pad, `finger_0.obj`, `hand.stl`; from the default run's state, identical up to
  the first gripper contact): at the first squeeze (4.45 to 4.5 s) the pads go 5.8 to 9.4 mm through the cloth, the pinch force
  stays 0, the cloth falls back onto the rail. Grip lost.
* MuJoCo 3.16 itself (`scratch real/mjpinch.py`; two 0.1 kg slide bodies pushed together with 30 N on a hanging cloth of the measured
  mass, the scene's pad rows: rigid limit, refsafe off, elliptic cone, impratio 10, radius 0.5 mm, h = 1 ms): with `finger_1.obj`
  as the pads the pads pass through a 21 x 21 or 41 x 41 cloth within 50 ms (they end metres apart); with boxes of the same face
  the cloth is held (0.02 mm overlap, 1 Newton iteration). At 61 x 61 the mesh pads hold, with the pads 1.1 to 1.6 mm into the
  cloth's 1 mm shell and 12 to 14 Newton iterations per step. With MuJoCo's softer pinch settings of 15.4 (solref 1e-4, refsafe
  on, radius 1 mm) the same: mesh pads through the cloth in 40 ms, boxes hold.
* Why: the mesh path gives one contact per (geom, element), at EPA's deepest point. A triangle squeezed between two faces is held at
  one point per pad, at different points for the two pads, and can turn about them (the corner nodes twist at 22 um per step in
  the first contact step of the 21 x 21 case); `boxTriangle` instead puts a row on every triangle vertex inside the box (and the
  box corners), which fixes the triangle. MuJoCo has no multi-contact for flex elements (`mjc_ConvexElem` asks for one).
* Consequence: the real shape cannot be used for the pads through MuJoCo's mesh path. The finger body and the hand can (they are
  not squeezed).

### 18.4 Default chosen: the Menagerie's own collision model of the hand

`--gripper menagerie` (default): per finger the hull of `finger_0.obj` and the five Menagerie fingertip boxes, the hull of
`hand.stl` on the hand: the collision model the public Panda model defines for simulation, collided as MuJoCo collides it. In the
scene it holds the 30 N pinch (29.6 N at 4.5 s, 30.0 N after). The cloth lies up to 1.7 mm into the base box (it drapes into the
1.5 mm pockets between the bumps). The visual meshes (what the videos draw) are unchanged. Its weak point (seen only in the full
run, 18.7): one or two edges at the outer edge of the bumps are compressed by 26 to 28 % between the opposing bumps during the
whole hold (74.6 % at the first squeeze): an artefact of the bump-and-pocket approximation of a flat pad. Also tried: the real
pad's bounding box (`padbox`, 18.6).

### 18.5 The chatter remains: root cause

Measured in the Hold (from the 4.7 s state of the default run, Menagerie gripper, the user's rigid pad rows; scratch
`real/chatter.py`; "reversal" = fraction of steps in which a node's velocity reverses, 1 = a period-2 oscillation):

* All 38 nodes touching the gripper reverse their velocity in every step (500 Hz), at 0.1 to 0.57 m/s; 55 % of the velocity
  variance is along the jaw axis (the contact normal), the rest tangential. 94 % of them keep the same contacts from step to step,
  so in this gripper the 2-cycle is not contacts appearing and vanishing (the mechanism found at the box corner in 17.2). The finger
  slide alternates by 0.15 um, the pinch force 29.96 / 30.04 N. MuJoCo's warm start is rejected in every step (Newton starts cold,
  18.7 iterations).
* Not the geometry: the real pad's bounding box (one convex box, no pocket; the finger body is never touched) behaves the same
  (warm start 0 %, 19 Newton iterations, 0.37 mm overlap); the previous run with the old boxes has reversal 1.00 in the Hold too.
* Not the controller: with the arm and gripper torque held at the checkpoint's value (open loop) unchanged (reversal 1.00, Newton
  19.6). Not the solver tolerance: tolerance 1e-12 and 1000 iterations unchanged (Newton 21). Not the single slide coordinate of
  the two fingers: a measured-cotton cloth (41 x 41) pinched by two rigid box pads on independent slides or on one shared
  coordinate converges in 4 to 5 Newton iterations with the warm start mostly taken (scratch `real/slide2.py`).
* It is the time constant of the pad rows. Pad solref timeconst (refsafe off as decided), 60 Hold steps from the same state:
  1e-6 s (decided, the rigid limit): reversal 1.00, warm start 0 %, Newton 18.7, pinch 30.0 N; 2e-4 s: reversal 0.04, warm start
  93 %, Newton 8.0, 30.0 N; 5e-4 s: the pinch falls to 10 N; 1e-3 s: reversal 0.09, 1.9 N; 2e-3 s (refsafe's floor 2h): 0.7 N.
  impratio 1 instead of 10: reversal 0.88, Newton 10.
* Mechanism: in the rigid limit the reference acceleration of a row removes its whole overlap in one step
  (`aref = -(B v + K d (pos + h v)) / (1 + h B + h^2 K d)`, with `h^2 K d` about 1e6 the factor of `pos + h v` is 0.998), and
  the row's compliance is MuJoCo's floor `R = (1 - mjMAXIMP)/mjMAXIMP diagA`. A squeezed vertex carries rows from both pads, from
  up to six triangles around it (the box rows of a triangle also move its other vertices through the inverse-distance weights)
  and the elliptic friction rows; under 30 N the pads overlap the shell, so these one-step targets cannot all be met. Each step the
  solve returns their regularised compromise, the next step's targets (computed from the new positions) point back the other way:
  the step map of the squeezed patch has an eigenvalue near -1, a period-2 oscillation, and the warm start (the previous step's
  acceleration) is always the wrong half of the cycle. A single vertex between two rigid rows is dead-beat (it converges in one
  step); the coupled rows are not. With timeconst 2e-4 s the row removes `h^2 K d / f` = 0.70 of its overlap per step and the
  2-cycle disappears. MuJoCo's own guard is refsafe (timeconst at least 2h), which the decided pad rows switch off on purpose:
  rows at or above 2h cannot hold 30 N on 1.7 mg vertices (15.4, 17.2, and above: 0.7 N at 2 ms).

### 18.6 Options (user decision; none applied)

All from the default run's state at 3.9 s (before the jaws touch), same scene otherwise; "Newton" = iterations per step; the
crossing check of src/cloth/check.py on every 20th state. Scratch runs (`real/run_ckpt.py`), not results of record.

| run | pads | pad timeconst | Hold: Newton, warm start, 2-cycle | Lift / Carry / Lay out / Fold Newton | largest strain | gripper overlap | crossings |
|---|---|---|---|---|---|---|---|
| previous default (box, results/handkerchief.bak_2026-11-23real) | old boxes | 1e-6 s | 20.2, cold, reversal 1.00 | 19.1 / 19.8 / 18.8 / 18.3 | 47 % (7.84 s ejection), p99 12 % | 0.3 to 2.7 mm | from 7.34 s, 36 at the end |
| new default (this round, results/handkerchief) | Menagerie set | 1e-6 s | 20.4, 0 %, reversal 0.99 | 16.7 / 18.5 / 17.5 / 19.8 | 74.6 % (4.45 s), 26 to 39 % held (bump edges), p99 44.6 % | 1.76 to 2.48 mm | from 6.20 s, 5 at the end, 1 809 summed |
| A | Menagerie set | 2e-4 s | 4.3, 100 %, 0.00 | Lift 6.2 (to 7 s) | 33 to 37 % (compressive, the cloth bunched into the 1.5 mm pocket between the bumps) | 1.27 to 1.44 mm | none to 7 s |
| B | real pad box (`padbox`) | 1e-6 s | 19.1, 0 %, as the default | (stopped at 5.3 s) | | 0.37 mm | |
| C | real pad box (`padbox`) | 2e-4 s | 2.0, 100 %, 0.00 (node speeds at the pads below 1 mm/s) | 6.2 / 5.4 / 6.3 / 10.8 | 9.6 % (12.65 s, after the release), p99 8.7 % | 0.51 to 0.66 mm | 2 edges from 10.50 s, 4 at the end: fold layers 110 to 135 mm from the pads (self-contact, no CCD), none at the pads |

C (the flat pad face of the real `finger_1.obj`, its bounding box collided per vertex by `boxTriangle`; the hulls of `finger_0.obj`
and `hand.stl`; pad rows at 0.2 ms with refsafe off) holds 30.00 N through Hold, Lift, Carry (vertical load 0.0635 N = the
cloth's weight), Lay out and Fold, has no 2-cycle anywhere (velocity reversal 0.00 to 0.03 near the pads), MuJoCo's warm start is
taken in 98 to 100 % of the steps, 7.0 Newton iterations per step on average from 3.9 s on, and it ran 3.9 to 14.5 s in 2 303 s of
physics against about 4 840 s for the same window of the default run (both under the same load, rough). Its costs: the pad rows
are no longer in the rigid limit (they are still stiffer than refsafe's 2h floor, which loses the grip); the pads sit 0.51 to 0.66 mm
into the cloth's 1 mm shell (the shell is crushed: the mid-surface vertices are up to 0.02 to 0.16 mm inside the pad faces); 0.5 ms and above
lose the grip, so the margin is narrow (2e-4 s holds, 5e-4 s does not, from the Hold state).

Options for the user (none applied; the decided parameters stay):

1. Keep the decided rigid pad rows: the 2-cycle stays (it is a property of rigid rows on a squeezed light cloth, not of the
   gripper shape), with its costs (cold Newton, about 18 iterations per pinch step, ejection events possible).
2. Pad rows at timeconst 2e-4 s (refsafe off), Menagerie collision set: no 2-cycle, but the cloth is pressed into the Menagerie
   pad's pockets (37 % compressive strain): not recommended with this pad model.
3. Pad rows at timeconst 2e-4 s with the real pad's own face (`--gripper padbox`): run C above. Recommended if a non-rigid pad
   row is acceptable.
4. The converged IPC / Newton solver (`--solver ipc-newton`): barrier contact with CCD, no soft rows and no 2-cycle by
   construction; slower and not MuJoCo's method.

### 18.7 The default run with the Menagerie collision set (now results/handkerchief.bak_2026-11-23menagerie; the one before in results/handkerchief.bak_2026-11-23real)

* Before re-running: `results/handkerchief` moved to `results/handkerchief.bak_2026-11-23real`. `python examples/m_cloth/cloth.py
  --video` (defaults: `--gripper menagerie`, the decided contact parameters). Identical to the previous run up to the first touch
  (4.4 s; the hand never touches the cloth before).
* Per phase (scratch `real/analyze_run.py` on the saved states; "reversal" as in 18.5, nodes within 15 mm of the pad midpoint),
  new / previous: Newton per step Close 5.2 / 5.3, Hold 20.4 / 20.2, Lift 16.7 / 19.1, Carry 18.5 / 19.8, Lay out 17.5 / 18.8,
  Fold 19.8 / 18.3, Release 16.5 / 7.6, Retreat 10.1 / 8.0; mean 12.35 / 12.35, largest 34 / 36. Warm start taken (new): Hold 0 %,
  Lift 1 %, Carry 1 %, Lay out 11 %, Fold 0 %. Reversal Hold 0.99 / 1.00, Lift 0.41 / 0.48, Carry 0.65 / 0.75, Lay out 0.35 /
  0.52, Fold 0.52 / 0.62; node speeds at the pads 0.4 to 0.6 m/s (95th percentile) in both. **The chatter is not gone.**
* Pinch 30.00 N from the end of Close to Fold; vertical load in Carry 0.0636 N (weight 0.0635 N).
* Penetration (deepest overlap per class): rail 0.47 / 0.39 mm (Close / Lift), table 1.07 mm (Lay out), gripper 2.48 mm at the
  first squeeze, 1.76 to 1.78 mm in the held phases (99th percentile 1.78 mm; the base box, the bumps 0.2 to 0.5 mm), hand
  0.16 mm, self-contact the whole 1 mm.
* Crossings: from 6.20 s (2 edges, 14 mm from the pad midpoint), up to 8 at 9 s (8 to 11 mm from the pads), 5 at the end, 1 809
  summed over 725 states (previous: from 7.34 s, 36 to 40 at the end after the 7.84 s ejection, 12 374 summed). All but one at
  the pinch: the chatter's.
* Strain: largest 74.6 % at 4.45 s (first squeeze), 26 to 39 % throughout the held phases at the bump edges (18.4), 67 % in the
  release; 99th percentile of the per-state maxima 44.6 % (previous 12.0 %). Face heatmap red end 0.68 %. 23 % of the nodes
  layered at the end.
* Physics wall 5 206 s under load 10 to 37 (other agents' boat and ROV jobs; rough, not a timing of record, no timing.json):
  over the 60-minute guide. Investigated while it ran: the cause is the load plus the cold Newton of the chatter (about 18
  iterations per pinch step); the same window ran in 2 303 s with option C of 18.6 under the same load.
* Videos re-rendered by the run (cloth_clips.py): `video_clean.mp4`, `video_detailed.mp4`, the close-up pair, stills; the hand and
  fingers drawn with the Menagerie's visual meshes (as before); panel speed "not measured yet".

### 18.8 Also in this round

* `run_timed.py`: the idle wait counted the run's own Warp / CUDA context as a foreign GPU process (`gpu_processes` 1), so
  `--wait-idle` never passed for the isaac and vbd solvers. It now counts the compute processes other than its own PID
  (`foreign_gpu_processes`, also recorded in timing.json). Checked: with a Warp context open in the same process, snapshot says 1,
  the new count 0, the wait passes on the idle machine.
* Isaac solver timing of record (measured by the user, idle machine, 2026-11-23): 1.475x real time, 14.5 s in 9.8 s of physics,
  `results/handkerchief_isaac/timing.json` (load 0.10; the cloth asleep until about 3.9 s); recorded in the README.
* Still open at that point: the chatter (a user decision on the pad rows, 18.6; decided and resolved in 18.9); the Menagerie pad's bump artefact in strain; the other solvers
  (ipc-newton, vbd, isaac) still use the old finger boxes; a timing of record of the new default.

### 18.9 User decision (2026-11-23) and the default run with it

* Decision: option 3 of 18.6. `SceneSettings.mj_gripper = "padbox"` (the bounding box of the `finger_1.obj` hull as the pad, the
  hulls of `finger_0.obj` and `hand.stl`) and `mj_pad_timeconst = 2e-4` (gripper rows; refsafe off; table, rail, self-contact,
  flex radius, cone, impratio unchanged). The contact study modes other than "step" (`--contact default|resolved|hard|pads-rigid`)
  keep the rigid limit on the gripper as before; `--gripper menagerie|mesh|box` stay selectable. New test
  `tests/test_cloth_mj.py::test_scene_gripper_defaults`.
* `results/handkerchief` (the Menagerie-set run of 18.7) moved to `results/handkerchief.bak_2026-11-23menagerie`; re-run from
  t = 0: `python examples/m_cloth/cloth.py --video` (compliant_finger env), the four videos, clips and stills regenerated.
* Result (scratch `real/analyze_run.py` on the saved states): pinch 30.00 N from Close to Fold; load in Carry 0.0635 N (the
  weight). Newton per step: hanging 2.0, Close 2.1, Hold 2.0, Lift 6.2, Carry 5.4, Lay out 6.6, Fold 8.0, Release 7.1, Retreat
  10.3; mean 5.3, largest 22 (before 12.35 / 34 to 36). Warm start taken: 100 % from the hanging through the Fold, 97 % in the
  Release, 94 % in the Retreat. 2-cycle (velocity reversal near the pads): 0.00 to 0.02 in every held phase, 0.05 in the
  Release; node speeds at the pads 1 mm/s in the Hold. **The chatter is gone.**
* Crossings: none in the 725 checked states. Largest edge strain 10.5 % (10.45 s, Lay out, at the pinched corner), 99th
  percentile of the per-state maxima 9.5 %, Hold 1.0 %; heatmap red end 0.40 %; 15 % of the nodes layered at the end.
* Penetration: pads 0.66 mm (first squeeze), 0.51 to 0.52 mm held (99th percentile 0.52 mm; the shell crushed to about 0.02 mm
  of the mid-surface by the 30 N); finger bodies 0.56 mm (Lift: the hanging cloth against the right finger body); hand 0.33 mm;
  rail 0.50 mm; table 1.06 mm (Lay out); self-contact 0.82 mm of the 1 mm.
* Agreement with the scratch run C of 18.6 (the same model, resumed from checkpoints at 3.9 and 7.0 s): bit-identical up to
  8.0 s, then apart (6.6 mm mean at 10 s, 110 mm at 14.5 s): the checkpoint does not carry the engine's growing sparsity pattern
  of the self-contact blocks, so the summation order changes at a pattern reset and round-off grows from there, as earlier runs of
  this scene parted. Run C had 2 to 6 edges of a fold layer through another from 10.5 s, 110 to 135 mm from the pads (no CCD in
  MuJoCo's self-contact, the 1 mm shell); this run none. Fold-layer crossings in the lay-out therefore remain possible; the
  pad-driven ones are gone.
* Physics wall 1 027 s for 14.5 s (machine idle at the start, load 0.4, later 4 to 6 from other jobs): rough, not a timing of
  record (the user times it on the idle machine).
* Remaining limits: the gripper rows are not rigid (the pads 0.5 mm into the 1 mm shell; 5e-4 s and softer lose the grip, so
  the margin is narrow); fold-layer crossings without CCD possible (sibling run); the other solvers still use the old finger
  boxes.
