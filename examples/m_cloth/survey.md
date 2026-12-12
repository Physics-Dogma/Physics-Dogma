# How robot simulators simulate cloth: survey of MuJoCo, Isaac Sim / PhysX, Newton, Genesis and the GAUGE benchmark

Date: 2026-11-21 (written by a survey sub-agent, checked and completed by the main cloth agent; sections 7 and 8 are the
choice made for this project). Target case: cotton handkerchief 25 x 25 cm, 103.6 g/m2, membrane stiffness about 6-8 kN/m,
bending rigidity D = 7.55e-7 N m, pinched by a Franka Panda.

Legend used below: **[src]** = read in the source code (commit given), **[doc]** = read in official documentation,
**[paper]** = read in the paper, **[inf]** = my inference, not stated anywhere. "not stated" = I looked and did not find it.

Source snapshots read (shallow clones in the scratchpad, not copied):
- MuJoCo `main` at c34af663 (2026-11-21), changelog top entry 4.0.1 (2026-11-11).
- Newton `main` at f39d8199 (2026-11-21).
- Genesis `main` at 2c2f36e5 (2026-11-22), `pyproject.toml` version 1.4.7.
- PhysX (NVIDIA-Omniverse/PhysX) `main` at 7d6f6ac8 (2026-11-13), GPU FEM-cloth kernels are in the open source tree.

---

## 1. MuJoCo: `flex` / `flexcomp` with `dim=2`

Note: the elasticity plugins named in older docs no longer exist. `membrane` was moved into the engine in 3.2.4 and
`shell` was removed in 3.3.3 (bending now via `elastic2d`) [doc, changelog]. There is no `plugin/elasticity/` folder in
the current tree [src].

**(a) Cloth model**
- Membrane: Saint Venant-Kirchhoff on linear (constant-strain) triangles, plane-stress Lame parameter
  lambda* = E nu/(1-nu^2), energy per area = thickness x (mu tr(eps^2) + lambda*/2 tr(eps)^2), eps = Green strain
  [doc XMLreference `flex/elasticity`]. Implemented as a quadratic form in squared-edge-length differences per triangle
  (`mj_flexPassiveStretch`, engine_passive.c) [src]. Inputs: `young`, `poisson`, `thickness`, `elastic2d =
  none|bend|stretch|both` (default `none`) [doc].
- Alternative "lumped" model: `<edge equality="true"/>`, i.e. soft equality constraints on every edge length (solref
  controls the compliance) [doc modeling.rst].
- Elastic constants in 3.16 [src, measured]: the 2D membrane energy is 1/4 of the StVK energy of `young * thickness` (a
  uniaxial sheet stretches 3.98 times F L / (E t W), measured with MuJoCo 3.16) and the bending rigidity is 3/4 (1 - nu) D;
  both fixed in 4.0.0 (changelog 4.0.0 item 11, "Fixed the elastic constants of non-interpolated flexes").
- Bending: quadratic discrete bending with the Wardetzky et al. 2007 cotangent operator, a constant 4x4 stencil per
  interior edge, scaled by D/(A0+A1), plus a curved-reference term following Garg et al. "Cubic Shells"
  (`ComputeBending` in user_flexcomp.cc, `mj_flexPassiveBend` in engine_passive.c) [src]. Normalised so that bending a
  flat sheet into a cylinder stores D kappa^2/2 per area, D = E t^3/(12(1-nu^2)) [doc]. So the bending rigidity is not
  an independent input: it follows from young, poisson and thickness [doc].
- Mass: `flexcomp` gives every point `mass/npnt` (uniform, not area-weighted; pinned points also take mass) [doc
  `body-flexcomp-mass`, src user_flexcomp.cc].
- Damping: Rayleigh stiffness-proportional damping, `damping` in seconds [doc, src].

**(b) Solver and time integration**
- Integrators: Euler (semi-implicit, default), RK4, implicit, implicitfast, discrete [doc `option-integrator`].
- Flex elasticity is now only allowed with `integrator="discrete"`: models with flex elasticity under
  implicit/implicitfast raise a runtime error (changelog breaking change) [doc]. `discrete` solves the step in the
  effective metric M + hD + h^2 K jointly with the constraint solve (convex Gauss-principle objective), where K is the
  positive (definiteness-safe) part of the stiffness; it is the only MuJoCo integrator implicit in position [doc
  computation "Numerical integration"]. Written as a first-order expansion, i.e. one linearised implicit step per
  time step [doc]. [inf] I did not verify in source whether the nonlinear elasticity is re-linearised inside the
  solver iterations.
- Solvers: Newton (default), CG, PGS (PGS not supported with flex elasticity under discrete) [doc]. Default
  `iterations=100`, `tolerance=1e-8`, `timestep=0.002` s [doc]. Shipped cloth models use more: `drape.xml` uses
  Newton, tolerance 1e-6, iterations 400, discrete, dt 0.002 [src model/flex].
- Experimental `ipc` flag (discrete only): barrier-free augmented-Lagrangian outer loop that minimises an incremental
  potential subject to linearised contact constraints; frictionless; fixed 3 mm detection band and 1 mm rest gap
  [doc `option-flag-ipc`].

**(c) Contact and self-contact**
- Flex elements collide as triangles inflated by `radius` (default 0.005 m, must be > 0 in 2D) [doc]. Contacts are
  MuJoCo soft constraints with `solref`/`solimp` (defaults "0.02 1" and "0.9 0.95 0.001 0.5 2"), friction default
  "1 0.005 0.0001", plus `margin`, `gap`, `condim` [doc]. Cone pyramidal by default, elliptic optional [doc].
- Self-collision: `selfcollide = none|narrow|bvh|sap|auto` (auto: sap in 2D) [doc].
- Optional `passive="true"`: contact applied as an implicit penalty normal force, frictionless, requires discrete
  [doc].

**(d) Robot coupling**
- Same solver, fully two-way: contact Jacobians distribute the contact force to all bodies of the flex element and to
  the robot DOFs [doc modeling "Deformable objects"]. Vertices can be pinned to articulated bodies and apply reaction
  force/torque to the body under Newton or CG with discrete [doc]. Example `model/flex/pinch.xml` is a two-finger
  slide-joint gripper lifting a 9x9 edge-equality cloth [src].

**(e) Reported speed** [doc, `doc/skills/deformables/references/benchmarks.md`, single core of a shared AMD EPYC 7B13,
dt 0.002 s, discrete]:
- Self-colliding cloth on a sphere, ms/step Newton / CG: 11x11 (121 vertices) 1.57 / 0.89; 21x21 (441) 8.80 / 4.28;
  41x41 (1681) 79.3 / 25.0; 61x61 (3721) 515 / 92.4. [inf] At dt 0.002 s, 21x21 with Newton is RTF about 0.23 and
  11x11 about 1.3 on one core.
- Hanging 13x13 edge-equality cloth: 1.28-1.64 ms/step Newton, 0.59-0.72 CG [doc].
- Measured here (main agent, 2026-11-22, idle machine, MuJoCo 3.16 Python bindings, 1 core, 25 cm cloth of the cotton's areal
  mass dropped on a sphere, dt 2 ms, 100 iterations; script `examples/m_cloth/mujoco_bench.py`): StVK membrane + bending
  (`elastic2d="both"`), integrator `discrete`: 21x21 0.35x real time (Newton) / 0.69x (CG); 41x41 0.023x / 0.155x.
  Edge-constraint cloth (`<edge equality="true"/>`): 21x21 0.62x / 1.65x; 41x41 0.026x / 0.37x. [measured] (CG stops at the
  100-iteration cap long before MuJoCo's tolerance for this stiffness, section 10.)

**(f) Accuracy vs measurements**
- Against physical measurements: not stated. Against analytic references [doc benchmarks.md]: membrane uniaxial
  tension exact (-0.1%) at small strain; Kirchhoff plate sag on `type="grid"` meshes 42-44% too small (bending about
  1.8x too stiff, anisotropic because all quads are split on the same diagonal), 2.6-8.3% on a staggered
  near-equilateral `type="direct"` mesh. The doc says grid meshes "remain fine for cloth and drape where bending
  accuracy is secondary".

**(g) Non-physical stabilisation (flagged)**
- Soft-constraint contact: penetration is part of the model (solref/solimp impedance) [doc].
- `refsafe` (default on) replaces contact rows that the step cannot resolve by the stiffest zero-restitution row; the
  discrete integrator adds constraint damping that grows with h/timeconst [doc].
- Equal per-vertex mass instead of area-weighted lumping [doc].
- Edge-equality strain depends on mesh refinement (per-row normalisation by vertex mass) [doc benchmarks].

---

## 2. Isaac Sim / Isaac Lab / PhysX 5

### 2a. Legacy particle cloth (PBD)
- "Particle cloth is implemented using a PBD mass-spring system" (stretch, bend, shear springs) [doc Omni Physics
  migration guide]. The particle cloth feature, its Omni PhysX integration and schemas have been removed and replaced
  by surface deformables [doc migration guide; NVIDIA reply in PhysX discussion #328]. I did not re-read its kernels.

### 2b. Surface deformable (FEM cloth, `PxDeformableSurface`)
**Corrected 2026-11-22** after porting the kernels line by line (`src/cloth/isaac_reference.py`, `isaac_warp.py`) and checking
the port against Isaac Sim 6.2 (omni.physx 110.4.4) itself, headless on this machine (research.md section 16). Statements of the
first version that were wrong are struck through in words ("was: ...").

**(a) Cloth model**
- Membrane: per triangle the XPBD corotated ARAP constraint `C = |F - R|_F` with compliance `1 / (2 mu V)` and, only when nu > 0,
  the area constraint `C = A / A0 - 1` with `1 / (lambda V)`, V = area x thickness, plane-strain Lame parameters from `youngs`,
  `poissons` (`membraneEnergySolvePerTriangle`, FEMClothUtil.cuh; `lameParameters`, deformableUtils.cuh) [src]. With nu = 0 (the
  measured poplin) only ARAP is active.
- Bending: XPBD discrete shells `C = theta - theta0` per interior edge, clamped to +-pi/2, compliance `1 / k`,
  `k = bendStiffness t^3 l / l_dual`, `l_dual = 2 (A0 + A1) / (3 l)` (Heron areas of the rest triangles); the formula
  `E t^3 / (6 (1 - nu^2))` is `#if 0` [src, confirmed]. With Isaac's default `flatDefault` rest bend angles the rest angle is 0
  (flattening) [src, doc]. On our alternating-diagonal grid this hinge gives a rigidity `1.475 kb t^3` when bent about the grid axes
  and `2.24 kb t^3` about the diagonal (61 x 61; converging to 1.5 and 2.25): 52 % anisotropic [computed].
- Mass: omni.physx gives every vertex the same mass, `total mass / n` (`setSurfaceDeformableMass`, UsdInterfaceDeformable.cpp)
  [src]; was: "presumably 1/3 of the triangle mass per vertex" (that is the PhysX snippet, not Isaac).
- Data layout: triangles are grouped into triangle pairs; a greedy matching assigns every triangle to at most one "shared" pair
  that carries the membrane of both its triangles and the bending of their hinge; the other pairs carry bending only, the
  unmatched triangles their membrane only. Each group is coloured (32-bit masks), the colours are folded into 8 partitions, and a
  vertex used by several pairs of one partition gets a private copy per pair; the copies are chained through later partitions and
  averaged at the end (Jacobi with mass splitting: inverse mass x number of copies) (`PxgFEMCloth.cpp`, `PxgFEMClothCore.cpp`) [src].

**(b) Solver**
- Isaac's default scene solver is **TGS** (`physxScene:solverType` fallback and parser default TGS; a run with PGS set explicitly
  differs from the default run, one with TGS set explicitly is identical) [src, measured].
- TGS: every position iteration is a sub-step of `dt / n`: integrate `x += v dt_sub`, self-collision, membrane and bending (one
  sweep, XPBD multipliers start at 0 in every sub-step: `if (!isTGS)` around the lambda loads, so the compliance enters as
  `alpha / dt_sub^2` with no accumulation), rigid contacts, then the articulation's position update (`PxgTGSCudaSolverCore.cpp`)
  [src]. PGS instead integrates once per step and keeps the multipliers over the iterations. Velocity iterations project the
  contact velocities only.
- Defaults in Isaac Sim 6.2 (parser defaults of omni.physics.parse / omni.physx for a body made with Isaac's
  `set_physics_surface_deformable_body`): **16 position iterations** (was: 4, the PhysX header default), 1 velocity iteration,
  physics step **1/60 s**, gravity and damping applied **once per step**, not per sub-step (measured: a free fall drops exactly
  g dt^2 in the first step; `enableExternalForcesEveryIteration` true gives 0.53 g dt^2), linear damping **0.005 1/s**
  (measured; was: 0.05, the PhysX header default), settling threshold 0.1 m/s with settling damping 10 1/s, sleep threshold
  0.005 m/s (wake counter 0.4 s), max depenetration velocity 3 m/s, max linear velocity unlimited [src, measured where stated].
- Finalisation (TGS with external forces once per step): each vertex velocity is clamped in magnitude to its displacement of the
  step over dt, and multiplied by `1 - 10 dt` (= 0.83 per step) when the vertex moved less than 0.1 m/s x dt [src].

**(c) Contact**
- Rest offset: Isaac's default for a surface deformable is **0.02 m** (measured: the cloth rests 20.0 mm above a box; was: not
  stated); an authored positive value is used as is, 0 or -inf fall back to 0.02 m; contact offset 1.2 x rest offset [src,
  measured]. PhysX's own rule `restOffset = thickness / 2` exists in omni.physx but is unreachable from USD.
- Rigid colliders: contact offset `max(2 dt^2 g, 0.02 x smallest extent)` = 5.45 mm at 60 Hz for unauthored offsets, rest offset 0 [src].
- Rigid-cloth contacts are generated once per step (box: every cloth vertex against the box plus a SAT / polygon clipping of
  every triangle; capsule and sphere: one contact per triangle) and only for pairs the broadphase reported; the cloth's
  broadphase bound is refit after the broadphase of the step, so a falling cloth touches a shape **one step late** (measured: a
  cloth falling on a sphere, a capsule and a box passes 9 mm into it in the step where the contact should start) [src, measured].
- Self-collision: off by default; vertex-triangle and edge-edge pairs within 2 contact offsets, filtered by rest distance
  `max(user, 2 rest offset + 1e-5)` (was: 0.1, the PhysX header default), active within 2 rest offsets; with
  `PhysxSurfaceDeformableBodyAPI` applied (needed to switch it on) the pairs are refreshed **once per step**
  (`collisionPairUpdateFrequency` 1; measured: a folded cloth's upper layer passes through the lower one exactly as in our port
  with 1, not with the adaptive refresh) [src, measured].
- Friction: dynamic only, `combineScalars(rigid, cloth, rigid combine mode)`, one Coulomb budget over the whole step (the
  accumulated normal and tangential multipliers persist over the sub-steps) [src].
- Contacts use mass splitting: every contact sees the cloth vertex's inverse mass times its number of contacts and the result is
  averaged. Consequence (measured in Isaac Sim): a rigid body pressing the cloth onto another body gets almost no resistance;
  a 50 g box dropped on cloth lying on a table goes through the cloth to the table, the cloth ends 4.5 to 5 mm inside the table.

**(d) Robot coupling**
- Rigid-cloth contacts write impulses to rigid bodies and articulation links inside the same TGS sub-steps
  (`solveRigidClothContact` -> `rigidDeltaVel` -> `accumulateRigidDeltas` -> `pushImpulse`), the unit response from the link's
  spatial response matrix of the step start [src]. Two-way, confirmed in Isaac Sim with a free box.

**(e) Speed**: not stated by NVIDIA. Our port of the algorithm (Warp, RTX 5070 Ti, 61 x 61, 16 iterations) runs the scene at
about 1.5 times real time (rough, research.md section 16; not a timing of record). **(f) Accuracy**: GAUGE (section 5); our
validation (README "Isaac solver").

**(g) Non-physical stabilisation (flagged)**
- Linear velocity damping 0.005 1/s (per step `v *= 1 - c dt`); settling damping 10 1/s below 0.1 m/s; velocity magnitude
  clamped to the displacement of the step; sleeping below 0.005 m/s for 0.4 s; max depenetration velocity 3 m/s.
- Bending constraint error clamped to +-pi/2; the bending stiffness is a user number not derived from E, nu, t.
- XPBD with one sweep per sub-step and Jacobi averaging: the effective stiffness depends on the iteration count and on the mesh
  (measured: the measured poplin hanging on the rail stretches 26 % at the 99th percentile with 16 iterations in Isaac Sim itself,
  5 % with 32, 1 % with 64; physically 1e-5).

### 2c. Isaac Lab
- Exposes `OmniPhysicsSurfaceDeformableMaterialCfg` (`surface_thickness`, `surface_stretch_stiffness`,
  `surface_shear_stiffness`, `surface_bend_stiffness`) [doc API index]. Defaults and robot examples: not verified.

---

## 3. NVIDIA Newton: `SolverVBD`

Papers: VBD is Chen, Liu, Yang, Yuksel, ACM TOG 43(4) 2024 (Macklin is not an author of VBD) [PUBLICATIONS.md, arXiv].
Contact papers cited by the solver: Offset Geometric Contact (Chen, Hsu, Liu, Macklin, Yang, Yuksel, TOG 44(4) 2025)
and Divide and Truncate (Chen, Hsu, Ayman, Macklin, SIGGRAPH 2026) [src docstring, docs/solvers/vbd.rst].

**(a) Cloth model** [doc docs/solvers/vbd.rst]
- Membrane: stable Neo-Hookean membrane, psi = mu/2 (I_C - 2) + lambda_NH/2 (J_s - alpha)^2, alpha = 1 + mu/lambda_NH,
  mu = `tri_ke`, lambda_NH = `tri_ka` + `tri_ke`; energy A0 psi. `tri_kd` damps the rate of F^T F.
- Bending: dihedral angle, E_b = 1/2 `edge_ke` L0 (theta - theta0)^2 (edge length weighted only, no area or 3l^2/A
  factor); `edge_kd` damps theta-dot.
- Mass: `add_cloth_mesh` lumps density x area / 3 to each vertex [src builder.py].
- Builder defaults: tri_ke = tri_ka = 100, tri_kd = 10, edge_ke = 100, edge_kd = 0 [src builder.py].

**(b) Solver** [doc, src]
- Implicit Euler incremental potential G = sum m/(2h^2)|x - y|^2 + E, minimised by vertex block descent: per
  vertex one 3x3 Newton step, Gauss-Seidel across colours, Jacobi inside a colour; fixed iteration count, no
  convergence check; unfinished solve becomes velocity v = (x_new - x_old)/h. Membrane Hessian projected PSD, bending
  Hessian Gauss-Newton only.
- Defaults: `iterations` 10 (or USD `newton:maxSolverIterations`), `friction_epsilon` 1e-2 m/s,
  `soft_contact_damping_bidirectional` True, `dat_conservative_bound_relaxation` 0.85, self-contact off by default,
  `particle_self_contact_margin` 0.2 (m), gap 0, vertex/edge contact buffers 32/64, topological filter 2 rings
  [src solver_vbd.py].
- Recommended: "60 frames per second with 10 substeps, dt = 1/600 s, with 4 to 20 iterations", and not below
  1/3000 s because positions are float32 [doc simulation_tuning_vbd.rst].
- VBD paper: Chebyshev acceleration (rho = 0.95 in some tests), adaptive initialisation, optional line search not used
  [paper]. Newton's implementation (read by us in `particle_vbd_kernels.py`, `solver_vbd.py`): no Chebyshev acceleration
  and no line search anywhere in the VBD solver; initial guess = the inertial prediction `y` (`forward_step`), truncated
  by DAT; the per-vertex update is `dx = H^-1 f`, skipped when `|det H| <= 1e-8` (float32); a block of threads per
  vertex shares its elements ("tile solve", `particle_enable_tile_solve=True`); all in float32 [src].
- DAT plane placement (`place_dat_division_plane`, `planar_truncation_t`, `apply_truncation_ts`): the gap is split in
  proportion to how far each side wants to approach, each side keeps at least 5 %, the vertex displacement since the
  detection is scaled by the largest factor that keeps it on its side (times the relaxation 0.85), then its length is
  capped ("nuts-saving truncation") [src].

**(c) Contact** [doc vbd.rst]
- Self-contact (vertex-triangle, edge-edge): quadratic penalty k/2 (r - d)^2 for r/2 <= d < r that becomes a log
  barrier below r/2, k = `soft_contact_ke`, r = margin; IPC-style smoothed friction with eps_u = friction_epsilon x h;
  contact normal held fixed in the block solve; damping on gap rate.
- Rigid-soft: quadratic penalty with r = particle_radius + shape margin, material averaged (ke, kd arithmetic, mu
  geometric) [doc]. Full-surface mesh contact (`enable_rigid_soft_full_surface_contact`) uses the OGC feature-region
  test.
- Penetration-free guarantee via DAT truncation of vertex displacements between detections.
- Model defaults: `soft_contact_ke` 1e3, `soft_contact_kd` 10, `soft_contact_mu` 0.5 [src model.py].

**(d) Robot coupling**
- `example_cloth_franka.py` [src]: Franka (URDF scaled to cm) folds a shirt. Robot = `SolverFeatherstone`, but used
  only as forward kinematics: joint velocities set from IK each frame, gravity zeroed and particle count set to 0 for
  the robot step; cloth = `SolverVBD(integrate_with_external_rigid_solver=True)`. So one-way kinematic: cloth forces
  do not reach the robot (the docstring of the flag says "one-way coupling") [src, doc].
- Parameters in that example (cm units, gravity -981): 60 fps, 10 substeps, 5 iterations, tri_ke = tri_ka = 1e4,
  tri_kd 1.5e-2, edge_ke 5, edge_kd 0.5, density 0.02, particle radius 0.8, soft_contact_ke 1e4 / kd 10, robot shape
  ke 5e4 / kd 50 / mu 1.5, self-contact friction 0.25, self-contact margin 0.2, edge_rest_angle zeroed [src]. The
  file says cm scale is used "for better numerical behavior of the VBD solver" [src].
- Two-way options: (i) everything in one VBD solve (robot as VBD rigid bodies with compliant ALM joints, e.g.
  `example_vbd_gripper_soft_grid.py`: 20 substeps, 5 iterations, contact ke 1e3, mu 1.0, full-surface contact);
  (ii) `SolverCoupledProxy` (lagged or staggered proxy, contact forces harvested back to MuJoCo/Kamino bodies) or
  `SolverCoupledADMM` (experimental) [src examples/multiphysics, doc concepts/coupling.rst].

**(e) Speed**
- Newton docs: not stated for cloth. VBD paper (RTX 4090): squishy ball 230K vertices, 15 ms/step at 120
  iterations; VBD 0.031 s/frame vs XPBD 0.32 s/frame in one test [paper]. OGC: 246K-vertex 50-layer cloth, 6.3 ms
  average per step on RTX 4090 [OGC project page].

**(f) Accuracy vs measurements**
- Newton docs state explicitly: "Stiffness values derived from measured material properties (Young's modulus,
  Poisson ratio, thickness) are usually far too high for VBD to converge at practical iteration counts", and the
  example resemblance "is visual, ... not a material measurement" [doc simulation_tuning_vbd.rst, cloth table].
- GAUGE evaluated Newton 1.3.0 VBD (section 5).

**(g) Non-physical stabilisation (flagged)**
- Fixed iteration count; unconverged residual turns into velocity, so effective stiffness depends on iterations,
  substeps and mesh resolution [doc "mental model"]. Docs advise keeping all stiffnesses that share vertices "within
  about 10x of each other" (contact vs membrane, membrane vs bending) [doc]. VBD paper: poor convergence at a 1:10000
  stiffness ratio at 100 iterations [paper].
- "DAT damping": DAT truncation removes motion (displacement capped at 0.5 x relaxation x query radius per detection)
  [doc]. Two-sided contact damping by default [doc].
- [inf] For our handkerchief with 5 mm edges: membrane about 7e3 N/m vs bending D/l^2 about 0.03 N/m vs inertia
  m/h^2 about 0.9 N/m (h = 1/600 s): ratios of 1e5 or more, far outside the 10x rule.

---

## 4. Genesis

**(a) Cloth model (PBD solver, `gs.materials.PBD.Cloth`)** [src cloth.py, pbd_solver.py]
- Stretch: distance constraint per mesh edge, C = |x1 - x2| - L0, `stretch_compliance` (default 1e-7 m/N).
- Bending: dihedral constraint per interior edge (PBD bending of Mueller et al. 2007 form), C = acos(n1.n2) - pi, so
  the rest state is always flat; `bending_compliance` (default 1e-5 rad/N).
- No shear or area term; no Poisson input.
- Mass: rho x surface area / number of particles (uniform), rho default 4.0 kg/m2 [src pbd_entity.py].
- Also: `gs.materials.FEM.Cloth` (NeoHookean shell in libuipc, IPC coupler only, GPU) [src FEM/cloth.py]; not the
  PBD path GAUGE evaluated.

**(b) Solver** [src]
- Per substep: explicit prediction (gravity, quadratic air drag `air_resistance` 1e-3), then stretch projection
  `max_stretch_solver_iterations` times (default 4), bending once (default 1), then collisions, v = displacement/h.
  Jacobi accumulation (atomic add, then apply).
- Compliance term alpha = compliance/h^2 is used, but the multiplier is not accumulated across iterations
  (dp = -C/(w1+w2+alpha) each pass), and every correction is multiplied by `stretch_relaxation` 0.3 /
  `bending_relaxation` 0.1 [src].
- Defaults: SimOptions dt 1e-2 s, substeps 1; tutorial `pbd_cloth.py` uses dt 4e-3 with 10 substeps [src].

**(c) Contact** [src]
- Self-collision and cloth-cloth: particle-particle spheres at `particle_size` (default 1e-2 m), filtered by rest
  distance; position-based static/kinetic friction (static 0.15, kinetic 0.15). No triangle-level self-contact.
- Rigid: particle vs rigid SDF, pushed out to particle_size/2; "friction left out" in that function [src
  legacy_coupler.py].

**(d) Robot coupling** [src]
- Two-way but approximate: the rigid geom receives force -m dv/h from each projected particle (`is_exact=False`).
  Gripping by attaching particles kinematically to a link (`attach_pbd_particles_to_link`).

**(e) Speed**: not stated for cloth. **(f) Accuracy**: GAUGE (section 5), "Genesis v1.12.0" according to the paper
(the repo I read is 1.4.7; the version string in the paper may be a typo, unverified).

**(g) Non-physical stabilisation (flagged)**
- Relaxation factors 0.3 / 0.1 and non-accumulated compliance: stiffness depends on iterations, substeps and mesh
  [src; GAUGE also says the response depends on mesh, substep size, relaxation and iterations].
- Rest angle forced flat; uniform particle mass; rigid contact without friction; air drag on cloth.

---

## 5. GAUGE benchmark (arXiv 2608.05948, Aug 2026)

Wang, Feng, Jiang, ..., Pang, Zhang. "GAUGE: A Measurement-Grounded Benchmark for Physical Fidelity in Simulation
Engines and Video World Models". I read the arXiv HTML v1 (partly through a summariser; tables were extracted in
full, see caveat below).

- Engines: Isaac Sim v6.0.0 (Surface FEM), Genesis v1.12.0 (PBD), Newton v1.3.0 (VBD); 180 Hz simulation, states
  recorded at 30 Hz, RTX 4090. Substeps and iterations: not stated in the parts I read.
- Textile tasks: stretching, bending (natural sagging), flinging, funnel, rotating ball, tablecloth pulling; materials
  rayon, satin, uniform cloth, Oxford, synthetic leather, nylon taslan.
- Measurement: 16 NOKOV mocap cameras at 180 Hz, 6 mm markers, 20 real trials per task. Stretch and bending stiffness
  from Style3D fabric tests (stretch test, cantilever bending); no numerical K_s, K_sh, K_theta values in the text I
  read.
- Parameter mapping: Isaac Sim E = K_s/t, nu = K_s/(2K_sh) - 1 (fallback 0.30 / 0.45), surfaceBendStiffness about
  K_theta/(4t^3) ("not a mesh-independent identity"); Genesis stretch_compliance = 1/K_s, bending_compliance =
  1/K_theta (no shear channel); Newton tri_ke = Kt_sh, tri_ka = 2Kt_sh(K_s - 2Kt_sh)/(4Kt_sh - K_s), Kt_sh = K_s/2.7 (Kt_sh: the paper's K-tilde_sh)
  outside 2 < K_s/K_sh < 4 ("a fixed engineering prior"), edge_ke = K_theta/mean edge length. Other settings at
  defaults, no task-specific tuning.
- Metric: textile trajectory = Gaussian curvature at the markers; RMSE and DTW against the mean real trajectory,
  reported as a ratio to the real within-trial RMSE (1.0 = as good as real trial-to-trial scatter).

Table 5, RMSE ratio (Isaac / Genesis / Newton):

| task | rayon | satin | uniform | nylon taslan | Oxford | synth. leather |
|---|---|---|---|---|---|---|
| stretching | 7.43 / 12.15 / 7.34 | 0.73 / 1.51 / 0.73 | 6.12 / 13.79 / n/a | 5.9 / 12.74 / 5.7 | 18.05 / 51.16 / 15.93 | 6.12 / 18.21 / n/a |
| bending | 7.69 / 20.04 / 37.13 | 7.94 / 11.73 / 19.9 | 7.63 / 14.15 / 36.77 | 7.98 / 9.97 / 20.02 | 4.78 / 7.84 / 12.53 | 12.49 / 14.63 / 21.79 |
| flinging | 61.62 / 9.31 / 11.09 | 128.26 / 8.54 / 9.25 | 78.06 / 7.11 / 18.35 | 104.87 / 3.66 / 11.13 | 115.3 / 5.3 / 15.46 | 77.49 / 6.91 / 27.65 |

Conclusions stated: no engine uniformly faithful; largest errors in impulsive contact, fast textile motion and
volumetric deformation; "quasi-static agreement does not reliably predict fidelity under rapid, spatially varying
deformation"; Genesis "more competitive on dynamic textile" tasks. In bending (sagging) every engine is 5 to 37 times
the real scatter, Isaac Sim best, Newton worst. [inf] The errors mix model error with the parameter mapping (each
engine's mapping is approximate and mesh dependent, as the authors say), so they are not a pure test of the energy
model. Caveat: text extracted through a summarising fetch tool. The satin rows were checked a second time against
Table 3 of the main text (arXiv HTML v1): stretching RMSE 0.73 / 1.51 / 0.73, bending RMSE 7.94 / 11.73 / 19.90 (Isaac /
Genesis / Newton), the same as in the full table above; the other materials were read only once.

---

## 6. Other relevant work (one line each)

- Offset Geometric Contact (Chen et al., TOG 44(4) 2025): offset-volume contact for codimensional objects, per-vertex
  displacement bounds instead of CCD, "more than two orders of magnitude faster" than prior penetration-free methods.
- Augmented VBD (Giles, Diaz, Yuksel, TOG 44(4) 2025): augmented Lagrangian on top of VBD for hard constraints and
  high stiffness ratios (rigid stacks, joints).
- Divide and Truncate (Chen, Hsu, Ayman, Macklin, SIGGRAPH 2026): the penetration-free truncation used in Newton VBD.
- Blanco-Mulero et al., "Benchmarking the Sim-to-Real Gap in Cloth Manipulation", RA-L 2024: MuJoCo, Bullet, FleX,
  SOFA vs real dynamic and quasi-static cloth tasks; open dataset.
- Dadgostar, Alenya, Borras, "Same Action, Different Outcome" (arXiv 2610.10801): 269 real rollouts; real cloth
  variability exceeds robot repeatability by 1-3 orders of magnitude; four calibrated simulators did not reproduce it.
- Newton also ships `SolverStyle3D` (projective-dynamics cloth, Baraff-Witkin / Liu et al. references); its hanging
  example uses anisotropic bending stiffness of order 1e-6, i.e. physical-scale values [src].

---

## Summary table

| simulator | model | solver (iterations / substeps) | contact and self-contact | robot coupling | reported speed | accuracy vs measurements |
|---|---|---|---|---|---|---|
| MuJoCo flex dim=2 | StVK CST membrane (or edge-equality constraints); Wardetzky cotangent quadratic bending, D from E,nu,t; uniform vertex mass | `discrete` integrator, M + hD + h^2K inside Newton/CG constraint solve; default 100 its (cloth examples 400), dt 0.002, no substeps | soft constraints (solref/solimp), triangles with radius; selfcollide sap/bvh; optional experimental IPC-like AL mode (frictionless) | same solver, fully two-way; pins to bodies | 1.57 / 8.8 / 79 ms/step for 121 / 441 / 1681 vertices (Newton, 1 core) | none vs measurements; analytic: membrane exact, grid-mesh bending 1.8x stiff |
| Isaac Sim / PhysX surface deformable | XPBD corotated (ARAP + area) membrane; XPBD discrete-shells dihedral bending set by user bendStiffness x t^3; uniform vertex mass | TGS (Isaac default), 16 position + 1 velocity its, dt 1/60 s (corrected 2026-11-22; PhysX header: 4 + 1) | sim mesh = collision mesh, rest offset 0.02 m by default, contact 1.2 x rest, self-collision filter 2 rest offsets (corrected), mass-split contacts, dynamic friction only | same GPU solver, writes rigid/articulation impulses (two-way; checked in Isaac Sim) | not stated (our port: about 1.5 x real time here, rough) | GAUGE: best in bending, worst in flinging |
| Isaac Sim particle cloth (legacy) | PBD mass-spring (stretch/bend/shear) | PBD | particle contacts | n/a | not stated | removed |
| Newton SolverVBD | stable Neo-Hookean membrane; dihedral bending edge_ke L0 (theta - theta0)^2/2; area-lumped mass | VBD on implicit-Euler potential, default 10 its; recommended dt 1/600 (10 substeps at 60 fps), 4-20 its; Franka example 10 substeps x 5 its | penalty-to-log-barrier self-contact, IPC-style friction, OGC feature test, DAT truncation | Franka example: one-way kinematic (Featherstone used as FK); two-way via single VBD solve or proxy/ADMM coupling | not stated for cloth; OGC cloth 6.3 ms/step at 246K vertices (GPU) | docs: measured stiffness too high to converge; GAUGE: good in stretch, worst in bending |
| Genesis PBD | edge distance + flat-rest dihedral constraints, compliance + relaxation 0.3 / 0.1; uniform mass | Jacobi PBD, 4 stretch + 1 bending its per substep, dt 1e-2, substeps 1 (tutorial 4e-3 x 10) | particle spheres (size 1 cm), position friction; rigid SDF push-out without friction | approximate two-way (-m dv/h to link), kinematic attachment | not stated | GAUGE: best in flinging, poor in stretch |

## Links used

- MuJoCo docs: https://mujoco.readthedocs.io/en/latest/XMLreference.html (flex, flexcomp, option), https://mujoco.readthedocs.io/en/latest/computation/index.html, https://mujoco.readthedocs.io/en/latest/changelog.html
- MuJoCo source: https://github.com/google-deepmind/mujoco (src/engine/engine_passive.c, src/user/user_flexcomp.cc, src/engine/engine_collision_flex.c, model/flex/, doc/skills/deformables/references/benchmarks.md)
- Newton: https://github.com/newton-physics/newton (newton/_src/solvers/vbd/solver_vbd.py, docs/solvers/vbd.rst, docs/concepts/simulation_tuning_vbd.rst, docs/concepts/coupling.rst, newton/examples/m_cloth/example_cloth_franka.py, example_cloth_hanging.py, newton/examples/vbd/example_vbd_gripper_soft_grid.py, PUBLICATIONS.md)
- VBD paper: https://arxiv.org/abs/2403.06321, https://doi.org/10.1145/3658179
- OGC: https://graphics.cs.utah.edu/research/projects/ogc/, https://doi.org/10.1145/3731205
- AVBD: https://graphics.cs.utah.edu/research/projects/avbd/, https://doi.org/10.1145/3731195
- Divide and Truncate: https://doi.org/10.1145/3799902.3811143, https://arxiv.org/abs/2604.15513
- PhysX source: https://github.com/NVIDIA-Omniverse/PhysX (physx/include/PxDeformableSurface.h, PxDeformableBody.h, PxDeformableSurfaceMaterial.h, physx/source/gpusimulationcontroller/src/CUDA/FEMCloth.cu, FEMClothUtil.cuh, FEMClothExternalSolve.cu, PxgFEMCloth.cpp, physx/snippets/snippetdeformablesurface/)
- Omni Physics docs: https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/deformable_bodies.html, https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/deformable_migration.html, https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/omniphysics_deformable_schema.html
- PhysX particle cloth deprecation: https://github.com/NVIDIA-Omniverse/PhysX/discussions/328
- Isaac Lab spawners: https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.sim.spawners.html
- Genesis: https://github.com/Genesis-Embodied-AI/Genesis (genesis/engine/materials/PBD/cloth.py, genesis/engine/solvers/pbd_solver.py, genesis/engine/couplers/legacy_coupler.py, genesis/options/solvers.py, genesis/engine/materials/FEM/cloth.py, examples/tutorials/pbd_cloth.py)
- GAUGE: https://arxiv.org/abs/2608.05948, https://arxiv.org/html/2608.05948v1
- Blanco-Mulero et al.: https://arxiv.org/abs/2310.09543
- Same Action, Different Outcome: https://arxiv.org/abs/2610.10801

---

## 7. Choice for this project: Vertex Block Descent as in Newton

Against the survey:

* **MuJoCo** has the energy closest to ours (StVK membrane on constant-strain triangles, Wardetzky cotangent bending) and
  the only fully two-way robot coupling inside one solver, but its own benchmark gives 79 ms per step for 1681
  self-colliding vertices on one core (dt 2 ms): two orders of magnitude from real time at the 6561 vertices our bending
  length needs. Not real time here.
* **Isaac Sim surface FEM**: no measurement of its speed existed when this was written (corrected 2026-11-22: the earlier
  claim "is real time on the GPU" had no source; our port of the algorithm runs this scene at roughly 1.5 x real time on this
  GPU, research.md 16, not a timing of record). It is an XPBD solver (iteration-dependent effective stiffness),
  has a default linear velocity damping (0.005 1/s in Isaac Sim 6.2, measured; 0.05 is the PhysX header default) and a user-set bending stiffness not derived from a measured
  rigidity: not physically grounded in the sense required here.
* **Genesis PBD**: distance and dihedral constraints with relaxation factors 0.3 / 0.1, uniform particle mass, a flat rest
  angle forced, particle-sphere self-contact: not a continuum energy; rejected.
* **Newton VBD** minimises the implicit Euler incremental potential of a continuum membrane and bending energy, the same
  problem our converged reference solves, with a GPU block coordinate descent (one 3 x 3 Newton step per vertex,
  Gauss-Seidel over a colouring), penetration-free contact by DAT truncation, and it is what NVIDIA's robot simulator ships
  for cloth. It is the only one of the four that is both GPU real time and a minimiser of a physical energy. Chosen.

What is taken from Newton unchanged: the step objective, the block solve (diagonal Hessian blocks, PSD membrane block,
3 x 3 Newton step per vertex), Gauss-Seidel across colours and Jacobi inside a colour, a fixed iteration
count with the published default 10 and no convergence test, the inertial initialisation, the DAT plane placement and
truncation with the default relaxation 0.85 and the 5 % minimum share, the tile solve (a block of threads per vertex).

## 8. Deviations from Newton (and why)

* **Membrane**: Newton's stable Neo-Hookean membrane is isotropic (two Lame parameters). The measured cotton poplin is
  strongly orthotropic: tensile 6.3e3 / 8.3e3 N/m, shear 51 N/m (1/120). An isotropic law cannot represent that, so the
  measured orthotropic Saint Venant-Kirchhoff membrane of the reference is kept (params.py, unchanged).
* **Bending**: Newton's dihedral-angle energy `1/2 edge_ke L0 (theta - theta0)^2` has no area normalisation (its rigidity
  per unit width depends on the mesh); the reference's cotangent quadratic bending with Voronoi areas (the operator MuJoCo
  also uses) converges to the plate energy with the measured rigidity (README, cantilever) and is kept.
* **Contact law**: Newton uses a quadratic penalty that turns into a log barrier at half the margin for self-contact and a
  plain penalty for rigid-soft contact (penetration allowed). We keep the reference's IPC log barrier on every pair
  (self, table, rail, finger boxes, with the edge-edge mollifier) and its lagged smoothed Coulomb friction, so that the VBD
  solver minimises the reference's potential and can be validated against it, and no pair penetrates (Newton's rigid-soft DAT
  is off by default; ours always on). Friction smoothing: Newton's default 1 cm/s on the finger pads (with 1 mm/s the stick
  zone of the pinch did not converge), the reference's 1 mm/s on table, rail and cloth (with 1 cm/s the cloth crept off the
  rail).
* **Line search**: Newton takes the plain Newton step of each block; we add a backtracking (Armijo) line search on the local
  incremental potential for vertices with contact pairs (an established part of block-descent minimisation; it changes the
  path, not the minimum): without it a vertex at a finger edge oscillated across the stick zone of the friction forever.
* **Not copied (non-physical stabilisation)**: contact damping `soft_contact_kd` (two-sided by default in Newton),
  membrane damping `tri_kd`, bending damping `edge_kd`. Our cloth has no damping but the air drag (a physical model) and
  friction.
* **Precision**: positions, contact geometry, barrier and friction in float64; the membrane, drag and bending terms in
  float32 from float64 differences (strain resolution 1e-7). Newton is float32 throughout, which cannot resolve the
  1e-5 strains of a hanging cotton handkerchief in world coordinates (and is one reason its docs advise against measured
  stiffnesses).
* **Detection schedule**: Newton detects before and after the initialisation; we do the same and detect again (up to 4
  cycles per step) while a moving finger has not reached its prescribed pose (Newton's `ITERATIONS` schedule does
  detections inside the iterations). The radius cap is `0.5 relax (r_q - dhat)` instead of `0.5 relax r_q`, so that a pair
  outside the query distance cannot come within the barrier's reach before the next detection.
* **Robot coupling**: Newton's Franka cloth example is one-way (the robot is kinematic); its two-way couplers are
  experimental relaxed fixed-point schemes (proxy bodies with scaled virtual mass and relaxation, or ADMM). Its robust two-way
  case is the gripper inside the VBD solve. We do that with the exact one-step response of our arm instead of a scaled proxy
  mass: the two fingers are rigid translational VBD blocks with the energy 1/2 d^T G^-1 d, G = dt^2 J (M + dt D)^-1 J^T
  (the arm's semi-implicit step is linear in the contact force), solved with the cloth, then the arm steps with the cloth's
  force; one pass, no interface iteration (research.md 14.3: the reference's interface iteration and a linearised staggered
  pass both failed with VBD).

## 9. Outcome for the handkerchief (2026-11-22, research.md 14.5)

The VBD solver was implemented as above and validated against the converged IPC / Newton solver (same potential). With the
measured cotton on meshes that resolve the bending length it is far from converged at Newton's default 10 iterations and still
at 100 to 300 (hanging strain 30 times the converged one, cantilever 20 to 50 deg too low, drape 15 % instead of 40 %), and the
robot scene's lift tears the cloth. This matches Newton's own documentation (measured stiffness "far too high for VBD to
converge at practical iteration counts") and the GAUGE result that Newton VBD is the worst of the three engines in sagging
(bending) against measurements. Every surveyed robot simulator reaches real time on cloth by running unconverged local solvers
on stiffnesses far below the measured ones (Newton's Franka example: tri_ke 1e4 in centimetre units, of the order of 10 N/m in SI
if its mass unit is the gram; the example does not state it).

## 10. MuJoCo's algorithm implemented in our code (2026-11-22, research.md section 15)

What the MuJoCo 3.16 source does for a 2D flex, as implemented in `src/cloth/mj_reference.py` / `cpp/cloth_mj` and checked against
MuJoCo itself (tests/test_cloth_mj_vs_mujoco.py):

* Step map (`discrete`): one linearised implicit Euler step solved jointly with the constraints, metric
  `M + h D + h^2 K` (K: membrane material term plus the tensile part of the geometric term, bending stencil), right-hand side
  `f(q, v) - h K v` (engine_metric.c `mj_effShift`). No re-linearisation of the elasticity inside the step. The smooth
  acceleration (no contact) is an iterative block-PCG capped at `iterations` (100): for the measured cotton it stops at a
  relative residual of 4.5e-3 with the warning "Flex stiffness is too ill-conditioned for the effective-metric block
  preconditioner" [src, measured]; only steps without contact use it as the answer.
* Contacts: geom primitives against every flex triangle (`boxTriangle`, `capsuleTriangle`, `sphereTriangle`; a triangle
  vertex inside the inflated geom, plus box corners / capsule end spheres against the triangle), one contact per triangle and
  feature, so a vertex inside a box gives one contact per triangle around it (up to 6); self-collision between triangles that
  share no vertex (GJK on the inflated triangles). A contact exists only while the inflated surfaces overlap (margin 0): no
  continuous collision detection. The contact point moves with the element's vertices weighted by their inverse distance
  (`mj_elemVertWeight`), not by barycentric weights.
* Soft constraints: `R = (1 - d)/d diagA` with `diagA` the inverse vertex mass (weighted): the contact stiffness of a light
  vertex is proportional to its mass. Consequences measured with MuJoCo itself on the 6.5 g handkerchief (validate_mj.py):
  (a) with the default solref / solimp two boxes pushed together with 30 N pass straight through the cloth (the pinch is
  lost in 20 ms); only near the rigid limit (timeconst -> 0, refsafe off) do they hold it; (b) the default pyramidal friction
  is purely damped in the stick regime ("slow slippage" in MuJoCo's docs) with a viscosity per contact that scales with the
  vertex mass: the cloth draped over the rail creeps (MuJoCo 3.16, 41 x 41: 3.1 mm/s; 21 x 21 holds); MuJoCo's documented
  remedy, the elliptic cone with a raised `impratio` (10), stops it (0.12 mm/s at 41 x 41).
* Solver: primal Newton on Todorov's convex objective, exact Hessian of the piecewise-quadratic cost (cone Hessian for elliptic
  contacts), stopping on improvement, gradient or Newton decrement below `tolerance` (1e-8) scaled by `1/(meaninertia nv)`.
  The problem is strictly convex: the minimiser does not depend on the solver path.
* Used in the scene (README "Contact parameters"): elliptic cone with impratio 10, contact springs as stiff as the 1 ms step
  resolves (solref timeconst = timestep) on table, rail and self-contact, the rigid limit on the finger pads (refsafe off), flex
  radius 0.5 mm (no continuous collision detection: with the measured half thickness 0.09 mm fold layers tunnelled), the arm's
  generalised accelerations in the same solve. 61 x 61 nodes, h = 1 ms.
