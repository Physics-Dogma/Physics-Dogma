# Cloth: the Panda takes a cotton handkerchief off a rail and folds it on the table

A 25 x 25 cm cotton handkerchief (6.5 g) hangs over a round steel rail above the table. The dynamic Panda (our Featherstone
model, computed-torque control at 1 kHz, two-way coupled) comes from the side, pinches the lower corner between its finger pads
(Franka Hand grasp, 30 N), holds still, pulls the cloth off the rail, carries it, lays it out on the table while lowering, moves
the corner back over the laid part so the cloth folds onto itself, opens the hand and pulls the fingers out backwards.

Default solver (2026-11-22, user decision "do it the MuJoCo way"): **MuJoCo's algorithm** for a 2D flex and a robot in one
constraint solve, implemented in our own code (`--solver mujoco`, sections below). The converged IPC / Newton solver
(`--solver ipc-newton`), Vertex Block Descent (`--solver vbd`) and Isaac Sim's FEM cloth ported with Isaac's defaults
(`--solver isaac`, section "Isaac solver": with the measured cotton it stretches 26 % hanging and cannot hold the 30 N pinch,
as in Isaac Sim itself) stay selectable and are described further down.

```bash
python scripts/build/build_cloth_mj_native.py        # once: the C++ engine of the MuJoCo algorithm (cpp/cloth_mj) -> src/cloth/_cloth_mj_native*.so
python scripts/build/build_cloth_native.py           # once, for --solver ipc-newton: cpp/cloth -> src/cloth/_cloth_native*.so
python examples/m_cloth/cloth.py                       # headless run -> examples/m_cloth/results/handkerchief/ (summary.json, log.npz)
python examples/m_cloth/cloth.py --video                # + states/ (step 1), clips/ (step 2), video_clean.mp4, video_detailed.mp4,
                                                      #   video_closeup_clean.mp4, video_closeup_detailed.mp4 (step 3)
python examples/m_cloth/cloth_clips.py examples/m_cloth/results/handkerchief   # steps 2 and 3 again from the saved states
python examples/m_cloth/cloth.py --interactive          # live window (T: real time / fast, Space: pause, Esc: close)
python examples/m_cloth/run_timed.py                    # physics-only timing (alone, idle machine) -> results/handkerchief/timing.json
python examples/m_cloth/validate_mj.py mujoco|pinch|rail|cantilever|drape|ipc   # validation of the MuJoCo-algorithm solver
python examples/m_cloth/mujoco_bench.py                 # MuJoCo 3.16 itself on a cloth (reference speeds, needs the mujoco package)
python examples/m_cloth/cloth.py --solver ipc-newton --N 81 --h 0.005      # the converged IPC / Newton solver
python examples/m_cloth/cloth.py --solver isaac --video                     # Isaac Sim / PhysX 5 FEM cloth, ported (GPU, Warp)
python examples/m_cloth/validate_isaac.py isaacsim|cantilever|drape|hanging|iters   # its validation (isaacsim needs Isaac Sim)
python -m pytest tests/test_cloth_mj.py tests/test_cloth_mj_vs_mujoco.py tests/test_cloth_reference.py tests/test_cloth_native.py
```

Options of `cloth.py`: `--solver mujoco|ipc-newton|vbd|isaac` (`--isaac-iters`, default 16), `--N` nodes per side (default 61), `--gripper menagerie|mesh|padbox|box` (mujoco: the hand's collision geoms, section "Gripper"), `--contact` and `--flex-radius`
(MuJoCo's contact parameters, below), `--h` (1 ms for mujoco and vbd, 5 ms for ipc-newton), `--threads`, `--python` (the Python
reference engine, slow), `--t-end`, `--out`, `--states`; ipc-newton only: `--tol-v` / `--tol-f`, `--integrator`.

## Solver: MuJoCo's algorithm (default, `--solver mujoco`, 2026-11-22)

The cloth and the arm are simulated the way MuJoCo simulates a 2D flex with a robot (MuJoCo 3.16 source read and followed
function by function; our own code, no MuJoCo at run time): `src/cloth/mj_model.py` (the flex), `src/cloth/mj_reference.py`
(Python reference of the step), `cpp/cloth_mj` (C++ engine, OpenMP, the supernodal Cholesky of cpp/fem), `src/cloth/mj_native.py`
(`make_mj_cloth` picks the C++ engine). Step `h` = 1 ms (the arm's 1 kHz torque period).

* **Flex**: MuJoCo's 2D flex: StVK membrane on constant-strain triangles as a quadratic form in the squared-edge-length
  differences of each triangle (`W = 1/4 s^T K s`), constant quadratic bending; masses lumped by area (MuJoCo's flexcomp gives
  every vertex the same mass; a flex built from bodies takes any mass). Mapping of the measured cotton: MuJoCo builds `K` from an
  isotropic law (young, poisson, thickness) and the bending from the plate formula `E t^3 / 12`; neither can take the poplin
  (orthotropic, shear 51 N/m = 1/120 of the tensile stiffness; bending 26 times below the plate formula), so `K` is built from the
  measured orthotropic plane-stress stiffness (the same energy as the IPC solver, exactly representable in MuJoCo's form) and the
  bending takes the measured rigidity `B` directly. Bending operator: the vertex form of the cotangent operator with Voronoi areas
  (default; isotropic and validated against the elastica) instead of MuJoCo's edge stencil, which on this mesh is 49 % too stiff
  for bending along the diagonal (research.md 15.2). Note: MuJoCo 3.16's 2D membrane is 4 times too soft and its bending 3/4 of
  D; fixed in MuJoCo 4.0.0; our constants are the corrected (textbook) ones.
* **Integrator** `discrete`: one linearised implicit Euler step solved jointly with the constraints, metric `M + h D + h^2 K`
  (K: membrane material term, tensile geometric term, bending; D: the drag derivative), right-hand side `f(x, v) - h K v`.
* **Contact**: MuJoCo's primitives (box, capsule, sphere, plane against every inflated triangle; self-collision between
  triangles sharing no vertex) and MuJoCo's mesh collision (a mesh geom by its convex hull, GJK / EPA, below), flex radius
  0.5 mm (below), no continuous collision detection; soft constraints (Todorov 2014)
  with MuJoCo's impedance and the discrete integrator's implicit rows; elliptic friction cone, impratio 10; contact springs as
  stiff as the step resolves on table, rail and self-contact, stiffer than that on the gripper geoms (timeconst 2e-4 s, below). Friction per
  pair via geom priority (MuJoCo's mixing rule): 0.161 steel, 0.39 cotton, 0.5 pad (params.py). The table is a MuJoCo box, the
  rail a capsule, the gripper the Franka Hand of the MuJoCo Menagerie with its own collision geoms (next section).
* **Solver**: MuJoCo's primal Newton (default iterations 100, tolerance 1e-8 in MuJoCo's scaled units), MuJoCo's warm start
  rule (the previous step's acceleration if its cost is lower than the smooth acceleration's). MuJoCo's incremental Hessian
  (rank-1 updates / downdates of the factor when rows change state, cone Hessians by rank-1 updates or MuJoCo's fold rule) is
  implemented in the C++ engine as an option (`MJOptions.incremental`, off by default: on the supernodal factorisation it is
  slower here, research.md 17.3); with it on or off the Hessian is the same up to round-off.
* **Arm in the same solve**: the Panda's 8 generalised accelerations are unknowns of the same convex problem, with the arm's
  metric `M + h D_joint` and smooth force `tau - c - D_joint qd` (exactly the semi-implicit step of DynamicPanda); a finger
  contact row couples them through the finger's point Jacobian (moments included). No interface iteration, no step cutting,
  no lagged force: what MuJoCo does for a robot and a flex, with our Featherstone arm.
* **Air**: per-face quadratic drag (flat-plate Cd, as before), evaluated at the start of the step with its velocity
  derivative in D (MuJoCo's discrete integrator treats the drag of its fluid model this way; its fluid model itself is per
  body / ellipsoid, not per face).

### Gripper: the real Franka Hand (MuJoCo Menagerie), 2026-11-23

User rule (2026-11-23): every simulation uses real, publicly available models, the gripper included. Source: the Franka Emika
Panda of the MuJoCo Menagerie (`third_party/mujoco_menagerie/franka_emika_panda`, commit `cda5236`, Apache-2.0, `LICENSE` there;
the Menagerie derived its meshes from Franka's `franka_ros/franka_description`, also Apache-2.0). Meshes used: `finger_0.obj` (the
finger body, 21 x 24 x 54 mm), `finger_1.obj` (the black fingertip pad, gripping face 17.5 x 17.6 mm, flat to 0.1 mm),
`hand.stl` (the hand's collision mesh). MuJoCo collides every mesh geom by its convex hull (49, 41 and 102 hull vertices). The
videos draw the real visual meshes of hand and fingers (they did before too).

Collision sets (`--gripper`, `SceneSettings.mj_gripper`; research.md 18):

* `menagerie` (the default from the morning of 2026-11-23 until the user's decision below; its run is kept in
  `results/handkerchief.bak_2026-11-23menagerie`): exactly the Menagerie's own collision model of the hand: per finger the hull of `finger_0.obj` and
  its five fingertip boxes (`fingertip_pad_collision_1..5` of panda.xml: a 17 x 8 x 17 mm base box whose face is 1.5 mm behind the
  pad face and four 6 x 4 x 6(7) mm bumps whose faces are the pad face; the Menagerie's "manually designed collision geoms for the
  fingertips"), the hull of `hand.stl` on the hand. The boxes collide by MuJoCo's `boxTriangle`, the hulls by its mesh path.
  Holds the pinch, but one or two edges at the bump edges are compressed by 26 to 28 % between the opposing bumps through the whole
  hold (74.6 % at the first squeeze), an artefact of the bump-and-pocket approximation of a flat pad (research.md 18.7).
* `mesh`: the hulls of the real meshes, `finger_1.obj` as the pad and `finger_0.obj` as the body, plus the hand. **Loses the
  30 N pinch**: MuJoCo collides a mesh with a flex element by GJK / EPA with one contact per (geom, element), at the deepest point,
  so a squeezed triangle is held at one point per pad and can turn about it; in the scene the pads go through the cloth at the
  first squeeze (4.45 to 4.5 s, 5.8 to 9.4 mm, pinch 0). MuJoCo 3.16 itself does the same with this mesh: two slide bodies with the
  `finger_1.obj` pad pushed together with 30 N go through a hanging 21 x 21 or 41 x 41 cloth within 50 ms (boxes hold it); at
  61 x 61 it holds with the pads 1.1 to 1.6 mm into the shell and 12 to 14 Newton iterations per step (boxes: 0.02 mm, 1).
* **`padbox` (default, user decision 2026-11-23)**: the bounding box of the `finger_1.obj` hull as the pad (the hull's face is flat to 0.1 mm; the box path gives a row per
  vertex), the hulls of `finger_0.obj` and `hand.stl`: holds 30 N with the cloth 0.37 mm into the pad box, the finger body
  untouched (its face is 7 to 9 mm behind the pad face; the earlier box body was 2.5 mm behind it over the whole length). With
  rigid pad rows it chatters like the others (Hold: 19 Newton iterations, warm start 0 %); with the pad timeconst 2e-4 s it runs
  the whole story without chatter (research.md 18.6, 18.9).
  Adopted by the user together with the pad timeconst 2e-4 s (next section): the gripping face is the real pad's own face (a box
  fitted to the real mesh; the Menagerie's own pad model is the five boxes above).
* `box`: the earlier geometry (bounding boxes of the two finger meshes, no hand), kept for comparison.

The other solvers (`ipc-newton`, `vbd`, `isaac`) still use the earlier two boxes per finger (not changed in this round).

MuJoCo's mesh path is ported function by function from MuJoCo 3.16 (`mjc_ConvexElem` -> `mjc_penetration` -> `mjc_ccd`: native
GJK with the `gjkIntersect` fallback, polytope construction and EPA, `mjc_meshSupport`, `mjc_flexSupport`): C++
`cpp/cloth_mj/src/ccd.hpp`, Python reference `src/cloth/mj_ccd.py`. Against MuJoCo 3.16 (`tests/test_cloth_mj_vs_mujoco.py`):
single pairs on the three real meshes (2 x 2 flex grids at random poses on the hull surface, about 1 900 contacts): the same
contacts, distance and point bit-identical, normal to 4e-16; a cloth dropped on `hand.stl` and on `finger_0.obj` (250 steps):
the same contacts and Newton iterations every step, positions within 2.6e-12 / 4.6e-8 m (free run; one step from MuJoCo's state
1.2e-12 m); a hanging cloth squeezed by two slide bodies carrying the `finger_1.obj` pad (the scene's rigid pad rows): one step
from MuJoCo's state within 1e-7 m with the same contacts for 60 steps. C++ against the Python port: bit-identical
(`tests/test_cloth_mj.py`, mesh pads on coupled bodies and a mesh geom under a falling sheet).

### Contact parameters (MuJoCo's non-physical knobs) and what each did in this scene

MuJoCo's contact is soft: each row has an impedance `d` (solimp) and a reference spring (solref), and its regularisation
`R = (1 - d)/d diagA` uses the inverse mass of the light cloth vertex, so the contact stiffness of a vertex is proportional to its
mass. The real contacts here (cotton on steel, on the rubber pads, on itself) are far stiffer than any spring a 1 ms step
resolves. Tried in order (MuJoCo itself where marked; research.md 15.4):

1. **MuJoCo's defaults** (solref 0.02 1, solimp 0.9 0.95 0.001 0.5 2) everywhere, flex radius = half the measured thickness
   (0.09 mm): in MuJoCo 3.16 itself two boxes pushed together with 30 N pass straight through the cloth within 20 ms and it
   falls (`validate_mj.py pinch`; ours the same). Only near the rigid limit (timeconst -> 0, refsafe off) or with a 1 mm
   radius did MuJoCo's pads hold it.
2. **Defaults, rigid pads**: the pinch holds, but the default pyramidal friction is purely damped in the stick regime (MuJoCo's
   "slow slippage"), with a viscosity per contact proportional to the vertex mass: the cloth creeps off the rail before the
   robot reaches it (41 x 41: 3.5 mm/s ours, 3.1 mm/s MuJoCo itself; 21 x 21 holds in both). MuJoCo's documented remedy, the
   elliptic cone with impratio 10, stops it (MuJoCo itself 0.12 mm/s at 41 x 41). In the scene the soft rows then gave way under
   the robot's loads: the cloth 6.4 mm into the rail in the lift, 10.6 mm into the table under the lowering hand, fold layers
   through each other.
3. **Rigid limit everywhere** (refsafe off) or **hard impedance** (solimp 0.9999): the cloth slides on the rail at 11 to
   14 mm/s (a rigid row ends the step exactly where MuJoCo stops instantiating the contact, so contacts flicker) and Newton
   needs about 50 iterations per step on the table (MuJoCo itself: 45).
4. **Chosen ("step", `--contact step`)**: on table, rail and self-contact the stiffest spring the step resolves, i.e. what
   MuJoCo's refsafe puts in place of a stiffer row (solref timeconst = timestep 1 ms, dampratio 1, default solimp; MuJoCo's
   discrete integrator honours any timeconst at or above the step), on the gripper (pads, finger bodies, hand) solref timeconst
   2e-4 s with refsafe off (user decision 2026-11-23; until then the rigid limit 1e-6 s, which made the squeezed cloth oscillate
   with period 2, research.md 18.5; 5e-4 s and softer lose the 30 N pinch), elliptic cone, impratio 10. The cloth holds on the
   rail (0.02 mm/s).
5. **Flex radius 0.5 mm, not 0.09 mm**: MuJoCo has no continuous collision detection; with the measured half thickness, fold
   layers moving more than 0.18 mm per step relative to each other pass through each other (110 edges through the cloth at the
   end of the 41 x 41 run). With 0.5 mm no crossing in any checked state; the cloth's collision shell is then 1 mm thick (layers
   and the table rest about 1 mm and 0.5 mm apart, as with the IPC barrier before). MuJoCo's docs: the radius "might be
   constrained by considerations related to collision detection".

What is non-physical about this (MuJoCo's knobs, stated): the contact springs are as stiff as the 1 ms step resolves, not as stiff
as the fabric (the cloth sinks up to 0.3 to 0.5 mm into the rail and the table, and the pads 0.1 to 0.4 mm into the cloth's
shell); the 1 mm collision shell; impratio 10; viscous slip in the stick regime (0.02 mm/s on the rail).

## Mesh: 61 x 61 nodes (4.17 mm)

Bending resolution against cost: the scene-scale cantilever (25 mm overhang, the heavy elastica 62.7 deg) ends at 81.3, 67.7 and
65.5 deg on 6.25, 4.17 and 3.125 mm elements (Validation below; the bending length is 9.06 mm). The cost of a step in the pinch
phases is about 15 Newton iterations, each a sparse Cholesky of the cloth's Hessian, about three times as expensive at 81 x 81 as
at 61 x 61. 61 x 61 resolves the bending length with 2.2 elements and is within 5 deg of the elastica; 81 x 81 (2.8 deg) is three
times the cost for 2 deg; 41 x 41 is 19 deg off. Sharp folds need more: the Cusick drape converges only at about 3 mm and below (12 to 13 folds; 6.25 mm
is 20 points too stiff, research.md 17.1), so the folds of the laid-out and folded handkerchief are coarser and stiffer on this
mesh than the fabric's.

## GPU or CPU

C++ with OpenMP, not Warp: the Newton system of the measured cotton is badly conditioned (block-Jacobi PCG needs 560 and 1050
iterations at 41 and 81 nodes to MuJoCo's tolerance, and MuJoCo's own block-preconditioned smooth solve stops at its cap with a
4.5e-3 residual); an iterative GPU solve is latency bound at tens of ms per Newton direction, against 4 to 13 ms for the
supernodal Cholesky on the CPU, and Warp has no sparse direct solver (MJWarp factorises dense or tiled blocks per world, built
for many small worlds, not one 11 000-dof cloth). research.md 15.7.

## Result of the default run (`results/handkerchief/summary.json`, `log.npz`; MuJoCo's algorithm, 61 x 61, the real pad box, gripper rows 2e-4 s; re-run 2026-11-23)

User decision (2026-11-23): `--gripper padbox` (the real pad's bounding box, the hulls of `finger_0.obj` and `hand.stl`) with the
gripper rows at solref timeconst 2e-4 s, refsafe off; every other setting as before. Earlier runs kept: the same day's
Menagerie-set run with rigid pad rows in `results/handkerchief.bak_2026-11-23menagerie/`, the run with the old finger boxes in
`results/handkerchief.bak_2026-11-23real/`. Per-phase numbers from the saved states (research.md 18.9); "2-cycle" = fraction of
steps in which a node within 15 mm of the pad midpoint reverses its velocity (1 = the 500 Hz chatter).

| phase | Newton per step (now / Menagerie rigid / old boxes rigid) | warm start taken (now / Menagerie) | 2-cycle (now / Menagerie / old) | pinch (now) |
|---|---|---|---|---|
| hanging, approach | 2.0 / 2.0 / 2.0 | 100 % / 100 % | | 0 |
| Close (3.4 to 4.7 s) | 2.1 / 5.2 / 5.3 | 100 % / 80 % | 0.01 / 0.21 / 0.21 | 6.2 N (closing) |
| Hold | 2.0 / 20.4 / 20.2 | 100 % / 0 % | 0.00 / 0.99 / 1.00 | 30.00 N |
| Lift | 6.2 / 16.7 / 19.1 | 100 % / 1 % | 0.00 / 0.41 / 0.48 | 30.00 N |
| Carry | 5.4 / 18.5 / 19.8 | 100 % / 1 % | 0.01 / 0.65 / 0.75 | 30.00 N |
| Lay out | 6.6 / 17.5 / 18.8 | 100 % / 11 % | 0.02 / 0.35 / 0.52 | 30.00 N |
| Fold | 8.0 / 19.8 / 18.3 | 100 % / 0 % | 0.02 / 0.52 / 0.62 | 30.00 N |
| Release, Retreat | 7.1, 10.3 / 16.5, 10.1 / 7.6, 8.0 | 97 %, 94 % | 0.05 / 0.26 / 0.02 | 0 |

* 14.5 s simulated, 14 500 steps of 1 ms; Newton mean 5.3 (12.35 in both earlier runs), largest 22. **The pad chatter is gone**:
  node speeds at the pads 1 mm/s in the Hold (0.4 m/s before), MuJoCo's warm start is taken in 94 to 100 % of the steps.
* Pinch 30.00 N from Close to Fold (mean over Hold..Carry 29.99999 N); vertical load on the fingers in Carry 0.0635 N, the
  cloth's weight (0.0635 N).
* Penetration (deepest overlap of the inflated surfaces per surface, start of step): pads 0.66 mm at the first squeeze, 0.51 to
  0.52 mm while held (99th percentile 0.52 mm: the 30 N pinch crushes the cloth's 1 mm collision shell to about 0.02 mm of the
  mid-surface); finger bodies 0.56 mm (Lift, the cloth swinging against the right finger body), hand 0.33 mm (Lay out, Fold);
  rail 0.50 mm (Lift); table 1.06 mm (Lay out), 0.34 mm at the end; self-contact up to 0.82 mm of the 1 mm between two layers.
* Crossings (every 20th state, 725 checked): **none** (old boxes: 12 374 summed, 36 to 40 at the end; Menagerie set: 1 809,
  5 at the end). A round-off sibling of this run (the same model, resumed from a checkpoint at 7 s, bit-identical to 8.0 s, 7 mm
  apart at 10 s) had 2 to 6 edges of a fold layer through another from 10.5 s, 110 to 135 mm from the pads (self-contact without
  CCD, the 1 mm shell; research.md 18.9): crossings of fold layers in the lay-out remain possible.
* Strain: largest edge strain 10.5 % (10.45 s, Lay out, at the pinched corner), 99th percentile of the per-state maxima 9.5 %
  (old boxes 47 % / 12 %; Menagerie set 74.6 % / 44.6 %); in the Hold 1.0 %. Face heatmap red end (99th percentile of all faces
  of all states) 0.40 %. 15 % of the nodes layered at the end.
* Physics wall time 1 027 s for 14.5 s (C++ engine, 8 threads; the machine idle at the start, load 0.4, later 4 to 6 from other
  jobs): rough; timing of record 1030.3 s, 0.014x (`run_timed.py`, idle machine, 2026-11-23; timing.json). The earlier
  default runs took 2 298 to 5 206 s.

Videos (`results/handkerchief/`): `video_clean.mp4` and `video_detailed.mp4` (14.5 s, 1x, fixed camera), `video_closeup_clean.mp4`
and `video_closeup_detailed.mp4` (6 s, the pinch with the mesh lines); hand and fingers drawn with the Menagerie's visual
meshes. Faces coloured by the edge strain (white 0, red at 0.40 % and above). The panel's speed row shows the timing of record (0.014x, `timing.json`; clips redrawn 2026-11-23, previous videos in `results/handkerchief.bak_2026-11-23timing/`). The
IPC default's results (21 x 21) are kept in `results/handkerchief.bak_2026-11-22mj/`.

## Validation of the MuJoCo-algorithm solver

Scripts: `validate_mj.py` (results in `results/validation/mj_*.json`), tests `tests/test_cloth_mj.py`,
`tests/test_cloth_mj_vs_mujoco.py`.

**Against MuJoCo 3.16 itself** (identical models: MuJoCo's compiled flexcomp grid, its vertices and masses, our exact ports of
its 3.16 membrane and bending compile, which equal MuJoCo's compiled arrays to 3e-16; `mj_vs_mujoco.json`). MuJoCo's own solve
of the smooth acceleration is a block PCG capped at `iterations`; with the default 100 it does not converge for this stiffness
(it warns "Flex stiffness is too ill-conditioned"), so the MuJoCo runs use 5000.

| case (9 x 9 unless stated, MuJoCo's default contact parameters) | steps | largest position difference | contacts, Newton iterations |
|---|---|---|---|
| hanging, two corners pinned | 200 | 5.5e-10 m | none, equal every step |
| cantilever, one edge pinned | 300 | 5.6e-11 m | none, equal |
| dropped on a sphere, pyramidal / elliptic (impratio 10) cone | 250 | 3.5e-9 / 1.7e-10 m | equal in all 250 steps |
| dropped on a rotated box, pyramidal / elliptic | 250 | 5.0e-11 / 6.2e-9 m | equal (Newton 248 of 250 for elliptic) |
| tilted capsule (test) | 250 | below 1e-8 m | equal |
| 21 x 21 cloth of the measured mass pinched by two force-driven slide boxes (their dofs in the same solve) | 300 | one step from MuJoCo's state: 1e-16 m, 1.4e-9 m where the two stop Newton at different points inside the tolerance | equal |
| 13 x 13 with self-collision on a sphere and the floor | 400 | one step from MuJoCo's state: 1.3e-6 m (MuJoCo's GJK stops at ccd_tolerance; ours exact) | equal except a few steps (a pair overlapping by less than that tolerance) |

The free run of the swinging pinched cloth parts from MuJoCo's by 1e-4 m after 0.6 s while every single step agrees to
round-off: sensitivity of that motion, not a model difference. C++ engine against the Python reference: same contacts and Newton
iterations, positions within 1e-9 to 1e-8 m (`tests/test_cloth_mj.py`, all primitives, both cones, self-collision, pinned
nodes, coupled bodies).

**MuJoCo itself on the handkerchief** (`mj_mujoco_pinch.json`, `mj_rail_creep.json`): with MuJoCo's defaults two boxes pushed
together with 30 N pass through the cloth in 20 ms (pad gap -1.6 m after 0.1 s: the cloth is gone); held only with a 1 mm radius
or near the rigid limit. On the rail with MuJoCo's default pyramid the cloth creeps (41 x 41: 3.1 mm/s); elliptic cone with
impratio 10: 0.12 mm/s.

**1. Cantilever** (`mj_cantilever.json`; static equilibrium by load continuation with the discrete step, whose rest state is the
exact static solution). The energy is the IPC solver's, so the static shapes are the same: scene-scale overhang 25 mm (heavy
elastica 62.7 deg): 90.0 / 81.3 / 67.7 / 65.5 deg on 12.5 / 6.25 / 4.17 / 3.125 mm elements; Peirce's overhang 2c = 18.1 mm
(41.5 deg): 48.6 / 43.5 deg on 4.5 / 2.3 mm (50 mm wide strips). On the default 4.17 mm mesh the strip sags 5 deg more than the
elastica (the discrete bending is softer at the scale of a few elements); convergence as in the IPC section.

**2. Drape (Cusick)** (`mj_drape.json`, `validate_mj.py drape`, research.md 17.1; BS 5058 geometry: a 30 cm disc of the fabric
clamped between two 18 cm discs, the lower one's rim rounded by 1 mm, the scene's contact parameters, 5 s, all at rest, no
crossing). The fold pattern is not unique, so every mesh was run from several mesh-independent starts (random angular modes,
three seeds, and single modes cos N theta, N = 5 to 11): drape coefficient **43.6 to 54.5 % on 12.5 mm (9 starts), 38.2 to
48.4 % on 6.25 mm (10), 20.8 to 24.2 % on 3.125 mm (3, one stopped at 3 s; 12 to 13 folds), 21.2 % on 2.08 mm (1; 13 folds)**, against 47.5 % measured.
Converged: 21 to 22 % (the same start gives 54.5 / 43.5 / 24.2 / 21.2 % on 12.5 / 6.25 / 3.125 / 2.08 mm), i.e. the model drapes much softer than the measured fabric. The coarse meshes are too stiff for the short
folds (11 to 13 folds round the support, the fold wavelength 4 to 8 elements at 12.5 and 6.25 mm) and stop in states of fewer
folds and higher potential energy. The measurement is of the same fabric as the bending rigidity (Ozdil et al. 2014, fabric 3);
what the model leaves out: the warp / weft bending anisotropy (14.0 / 4.2 mg cm, the model uses their geometric mean), the
frictional hysteresis of a woven fabric in bending and shear (the model is elastic: it reaches the elastic minimum, the real
specimen stops earlier), and the poplin's own shear stiffness (51 N/m is another fabric's; with 150 N/m, the upper end of cotton
plain weaves, 32.8 % with 10 folds on 3.125 mm instead of 24.2 %). The first study (40.8 / 44.3 / 20.2 %) had no upper disc and a per-node random start
(a different perturbation on each mesh); its 20.2 % on the finest mesh was the converged value, not an outlier. With MuJoCo's
default contact rows and a 0.09 mm radius (unclamped, first study): 22.2 / 37.9 % on 12.5 / 6.25 mm, the cloth 1.6 to 1.8 mm into
the rounded rim (`mj_drape_default_contact_r90um.json`).

**3. Against the converged IPC / Newton solver in the scene** (same 41 x 41 mesh, `mj_vs_ipc_scene_N41.json`; mean / largest
node distance per window): hanging and approach 2.1 / 3.7 mm (the IPC barrier keeps the cloth about 1 mm off the rail, here
0.5 mm shell and a slightly different settled drape), close and hold 2.5 / 13.4 mm; the load on the fingers in Carry 0.0635 N
in both (the cloth's weight), pinch 30.0 N in both; from the lift on the runs part (lift 18 mm, carry 27 mm, lay out and fold
39 mm, end 49 mm on average): which side slips off the rail first and how the cloth turns while it hangs from one corner is a
bifurcation, as the IPC runs with different meshes and steps part among themselves (35 to 52 mm).

**4. Penetration** (MuJoCo's soft rows, the deepest overlap of the inflated surfaces per class and step, `log.npz` "pen"):
see the default run above; MuJoCo's defaults instead: the cloth 6.4 mm into the rail and 10.6 mm into the table, fold
layers through each other (41 x 41, research.md 15.5).

## Limits of the MuJoCo-algorithm solver

* **Contact**: soft (MuJoCo's model): penetration as above; the contact springs are as stiff as the 1 ms step resolves, not as
  stiff as the fabric; in the stick regime friction is viscous (slow slippage, 0.02 mm/s on the rail); impratio 10; the gripper
  rows (timeconst 2e-4 s, refsafe off) are stiffer than MuJoCo's own stability floor (refsafe: 2 h) and still soft enough that
  the 30 N pinch crushes the cloth's 1 mm collision shell (the pads about 0.5 mm into it); the margin to losing the grip is narrow
  (5e-4 s loses it). Before 2026-11-23 the pad rows were in the rigid limit (1e-6 s): they removed an overlap in one step (on the
  41 x 41 mesh a 6 ms strain transient of 45 % at one edge when the jaws first touched) and made the squeezed
  cloth at the pads oscillate with period 2 (500 Hz, 0.1 to 0.6 m/s): each rigid row removes its whole overlap in one step, the
  many coupled rows of a squeezed patch (both pads, several triangles per vertex, friction) cannot all be met and their
  compromise overshoots every step (research.md 18.5; with the old boxes also contacts flickering at the pad / body corner, 17.2).
  It pushes fold layers through the soft self-contact rows at the pinch (2 to 40 edges in the runs so far) and makes MuJoCo's
  warm start fail in every pinch step (Newton starts cold: 17 to 21 iterations). It does not depend on the gripper shape, the
  arm controller or the Newton tolerance; it disappears with a pad timeconst of 2e-4 s (still with refsafe off), which with the
  real pad face holds the pinch (research.md 18.6), adopted by the user on 2026-11-23 (18.9); smaller step, margin / gap and
  refsafe do not help or lose the grip (17.2); no
  continuous collision detection (hence the 1 mm collision shell; a layer moving more than about 1 mm per step relative to
  another could still pass through); contacts only from vertices against a geom (and box corners / capsule ends against a
  triangle), duplicated in each triangle around a vertex, as in MuJoCo.
* **Integrator**: one linearised implicit Euler step (MuJoCo's discrete integrator does not iterate on the elasticity): first
  order, numerically dissipative; the IPC solver's energy books do not apply.
* **Membrane, bending, air, fabric data**: as for the IPC solver (its Limits below): linear StVK in the Green strain,
  isotropic quadratic bending, per-face drag (here explicit in the force, implicit through its derivative), fabric data of three
  different cotton fabrics.
* **Arm**: the arm and hand against the table and the rail are not simulated (Phase 3 rigid contact off), the path keeps them
  apart.

## Isaac solver: Isaac Sim / PhysX 5 surface deformable, ported (`--solver isaac`, 2026-11-22)

User request: implement Isaac Sim's FEM cloth exactly as Isaac Sim does it ("그거 그대로 구현해봐"). The PhysX 5 GPU cloth
(`PxDeformableSurface`, the "surface deformable" of Isaac Sim 6.2 / omni.physx 110.4; PhysX `main` 7d6f6ac8) is ported kernel by
kernel, with Isaac Sim's defaults, and checked against Isaac Sim 6.2 itself, run headless on this machine. The default solver of
the scene stays `mujoco`.

```bash
python examples/m_cloth/cloth.py --solver isaac --video          # -> results/handkerchief_isaac/ (states, clips, 4 videos, stills)
python examples/m_cloth/cloth.py --solver isaac --isaac-iters 32  # other position-iteration counts -> results/handkerchief_isaac_N61_it32/
python examples/m_cloth/cloth.py --solver isaac --interactive
python examples/m_cloth/validate_isaac.py isaacsim                # our port against Isaac Sim itself (Isaac Sim env needed)
python examples/m_cloth/validate_isaac.py cantilever|drape|hanging|iters
python -m pytest tests/test_cloth_isaac.py
```

Files: `src/cloth/isaac_reference.py` (Python / NumPy float32 reference, the port; its docstring maps every function to the
PhysX source), `src/cloth/isaac_warp.py` (GPU engine, Warp, one kernel per PhysX kernel launch), `src/cloth/isaac_coupling.py`
(the arm), `ClothScene._step_isaac` / `isaac_settings` / `isaac_shapes` in `src/cloth/scene.py`, `examples/m_cloth/isaacsim_case.py`
(runs a case in Isaac Sim), `examples/m_cloth/validate_isaac.py`, `tests/test_cloth_isaac.py`.

### What is implemented (PhysX source)

| part | PhysX source | what it does |
|---|---|---|
| topology | PxgFEMCloth.cpp `computeTriangleTopology` (with `PxSort`), `computeEdgeOwnership`, `categorizeClothConstraints` | a triangle pair per interior edge; greedy matching: "shared" pairs carry the membrane of both triangles and their hinge, the other pairs bending only, the unmatched triangles their membrane |
| partitions | PxgFEMClothCore.cpp `classify/writeTriangles`, `classify/writeTrianglePairs`, `combineTrianglePairPartitions` | colouring with 32-bit masks; the colours folded into 8 partitions; per-pair vertex copies chained through later partitions (`remapOutput`) and averaged (`cloth_averageTrianglePairVertsLaunch`); inverse mass x number of copies (mass splitting) |
| membrane | FEMClothUtil.cuh `membraneEnergySolvePerTriangle`, `extractRotation2D` | XPBD ARAP `C = |F - R|`, compliance `1/(2 mu V dt^2)`; area constraint `1/(lambda V dt^2)` only for nu > 0 |
| bending | `bendingEnergySolvePerTrianglePair`, PxgFEMCloth.cpp `updateFlexuralStiffnessPerTrianglePair` | XPBD dihedral angle, `k = kb t^3 l / l_dual`, error clamped to +-pi/2, rest angle 0 (flattening) |
| time stepping | FEMCloth.cu `preIntegrate`, `step`, `finalizeVelocities`, `cloth_sleeping`; PxgTGSCudaSolverCore.cpp | TGS: gravity and damping once per step, 16 sub-steps of dt/16 each: integrate, self-collision, membrane + bending (multipliers reset), rigid contacts, arm position; 1 velocity iteration; velocity clamp to the step's displacement, settling damping, sleeping |
| rigid contact | femClothPrimitives.cu (box vertex + box triangle SAT / `polyClip4`, capsule and sphere triangle), FEMClothConstraintPrep.cu, FEMClothExternalSolve.cu, deformableAndParticleUtils.cuh `solveRigidDbContact` | contacts generated once per step for broadphase pairs (bound one step late), XPBD normal impulse with depenetration clamp 3 m/s, Coulomb friction with one budget per step, mass splitting, impulses to the rigid body / link |
| self-collision | femClothClothMidPhase.cu, `solveDbDbContact`, `cloth_*ClothClothContact*` | vertex-triangle and edge-edge pairs within 2 contact offsets, rest-distance filter, active within 2 rest offsets, magnitude-weighted mass splitting, pairs refreshed once per step |

Not ported (not used in the scene): attachments, particle coupling, cloth-cloth between different cloths, PGS (only TGS, Isaac's
default), the in-plane and bending velocity damping kernels (`elasticityDamping` and `bendDamping` are 0 by default, so these
kernels do nothing in Isaac's default), SDF / mesh / heightfield colliders. The box-triangle contact reduction to 5 contacts is PhysX's
`contactReduce<false, true, 5>` (contactReduction.cuh, ported 2026-11-22 in both engines; before, the 5 deepest were kept): duplicates
within 1e-4 m of a deeper candidate dropped, then the shallowest candidate, the one farthest from it in the contact plane, the two
extreme ones on either side of that line and the deepest of the rest (`contact_reduce5`, `tests/test_cloth_isaac.py`; more than 5
candidates per triangle and box face occur in about 1 % of random small-box test cases; `results/handkerchief_isaac` was made
before this port and was not re-run).

### Isaac Sim defaults used (each with its source; "measured" = observed in Isaac Sim 6.2 itself)

| parameter | value | source |
|---|---|---|
| scene solver | TGS | `physxScene:solverType` fallback, PhysxSceneDesc `solverType = eTGS` (Descriptors.h); measured (PGS set explicitly differs, TGS set explicitly is identical to the default run) |
| physics step | 1/60 s | `physxScene:timeStepsPerSecond` 60 (PhysxSceneAPI docs, ParseScene.cpp) |
| position / velocity iterations | 16 / 1 | `solverPositionIterationCount` 16 (Descriptors.h l. 1195); `PxDeformableBody::setSolverIterationCounts(pos, vel = 1)`, omni.physx passes only pos (UsdInterfaceDeformable.cpp l. 1722) |
| external forces | once per step | measured (first step drops g dt^2; with `enableExternalForcesEveryIteration` set true 0.53 g dt^2) |
| linear damping | 0.005 1/s | Descriptors.h l. 1189; measured (vz after one step -0.16343056 m/s, also with PhysxSurfaceDeformableBodyAPI applied) |
| settling threshold / damping | 0.1 m/s / 10 1/s | ParseDeformableBody.cpp `setToDefault`, Descriptors.h l. 1192; deformableUtils.cuh `finalizeVertexVelocity` |
| sleep threshold, wake counter | 0.005 m/s, 0.4 s | ParseDeformableBody.cpp (5e-5 (10/mpu)^2); PxgFEMClothCore.cpp `resetCounter = 0.4` |
| max depenetration velocity | 3 m/s | ParseDeformableBody.cpp |
| max linear velocity | unlimited | Descriptors.h l. 1191 (1.8e19 > 1e15: no clamp, ScDeformableSurfaceCore.cpp) |
| rest offset | Isaac default 0.02 m; **used: 0.09 mm** | ParseDeformableBody.cpp `restOffset = 0.02 / mpu`, measured (20.0 mm gap above a box). Used: the measured half thickness, which is PhysX's own surface rule (`restOffset = 0.5 thickness` in UsdInterfaceDeformable.cpp, unreachable from USD): with 0.02 m the cloth would hover 2 cm off the rail and the 4 cm open hand could not reach it. Authored as a positive value it is used as is (measured) |
| contact offset | 1.2 x rest offset = 0.108 mm | UsdInterfaceDeformable.cpp l. 1684 |
| rigid shape offsets | contact `max(2 dt^2 g, 0.02 x smallest extent)` = 5.45 mm, rest 0 | UsdInterfaceDeformable.cpp `deriveCollisionOffsets` (the same rule for colliders) |
| self-collision | **on** (Isaac default off) | `physxDeformableBody:selfCollision`; switched on because the scene folds the cloth (an Isaac user applies PhysxSurfaceDeformableBodyAPI for it) |
| self-collision filter distance | 2 x rest offset + 1e-5 m = 0.19 mm | `deriveSelfCollisionFilterDistance` (UsdInterfaceDeformable.cpp l. 246) |
| collision pair updates / collision substeps | 1 per step / 1 (self-collision on); without PhysxSurfaceDeformableBodyAPI 0 = adaptive | the values with PhysxSurfaceDeformableBodyAPI applied (needed for self-collision), parser default 0 without (Descriptors.h l. 1245); measured: the folded cloth agrees with Isaac only with 1, the drops only with 0 |
| friction | dynamic only, rigid material's combine mode | `combineScalars` (deformableAndParticleUtils.cuh); static friction ignored (OmniPhysicsBaseMaterialAPI docs) |
| bending rest angle | 0 (flattening) | `omniphysics:restBendAnglesDefault` flatDefault |
| vertex mass | uniform, total / n | UsdInterfaceDeformable.cpp `setSurfaceDeformableMass` |
| bending / elasticity damping | 0 | Material.cpp |
| broadphase | the cloth bound is refit after the broadphase of the step (contacts one step late) | FEMCloth.cu `cloth_refitBoundLaunch`, PxgSimulationController.cpp; measured (sphere, capsule, box drops) |

### Material mapping (measured poplin -> Isaac's isotropic material)

* Isaac's membrane is isotropic (E, nu, thickness t). Thickness 0.18 mm (measured); density `rho_A / t` = 575.6 kg/m^3 (so the
  cloth weighs the measured 6.5 g); nu = 0 (no measurement; then Isaac solves no area constraint); E t = 7.3 kN/m, the mean of the
  measured warp and weft tensile stiffness (6.3 and 8.3 kN/m): E = 40.6 MPa. Not representable: the warp / weft difference
  (+-14 %), and the shear: an isotropic law with nu = 0 has the shear stiffness E t / 2 = 3.65 kN/m, 71 times the measured
  51 N/m. Friction: the cloth's dynamic friction 0.39 (cotton on cotton, self-contact); steel (table, rail) 0.161 with combine
  mode MIN, pads 0.5 with MAX, so every pair gets its measured value.
* Bending: Isaac takes only `surfaceBendStiffness` kb. Under its hinge formula our alternating-diagonal 61 x 61 mesh has the
  rigidity `1.475 kb t^3` for bending about the warp or weft (1.4625 at 41 x 41, 1.5 in the limit) and `2.24 kb t^3` about the
  diagonal. kb = B / (1.475 t^3) = **8.778e4 Pa** gives the measured B = 7.55e-7 N m along the grid axes; along the diagonal the
  cloth is then 52 % stiffer. No other tuning.

### Robot coupling

The Panda is our DynamicPanda, not a PhysX articulation. Equivalent of PhysX's rigid-cloth contact on an articulation
(`isaac_coupling.py`): each finger (pad box + finger-body box) is one link; a contact's unit response uses the link's response to a
spatial impulse at the step start, `W = [Jv; Jw] (M + dt_sub D)^-1 [Jv; Jw]^T` (PhysX: `spatialResponseMatrixW`); the impulses of
every rigid contact pass go to the arm through `qd += (M + dt_sub D)^-1 J^T P` (PhysX `pushImpulse`), inside the same sub-steps.
Isaac's step is 1/60 s, so the arm is sub-stepped with the cloth: per sub-step (1.042 ms) its free velocity update (our
computed-torque controller, torque held), the cloth sub-step with its contact impulses, then `q += dt_sub qd` (PhysX:
`stepArticulation` after the cloth). Consequence: the torque loop runs at 960 Hz instead of Franka's 1 kHz (16 sub-steps per
1/60 s; running it at exactly 1 kHz would need sub-steps that do not fit Isaac's step). Joint position limits are hard, as in a
PhysX articulation (added after the first run, research.md 16.3). A free rigid body version (`FreeBodyCoupling`) reproduces Isaac
Sim's box dropped on cloth.

### Non-physical parts (kept, because Isaac has them)

1. Linear velocity damping 0.005 1/s, applied every step.
2. Settling damping: a vertex moving slower than 0.1 m/s loses 17 % of its velocity per step (10 1/s x 1/60 s).
3. Velocity clamp: each vertex's speed is limited to its displacement of the step over dt.
4. Sleeping: the cloth stops being simulated when every vertex moved less than 0.005 m/s for 0.4 s (it hangs asleep on the rail
   until the fingers come within the contact distance).
5. XPBD with one sweep per sub-step and Jacobi averaging: the effective stiffness depends on the iteration count and the mesh;
   with 16 iterations the measured 7.3 kN/m membrane behaves orders of magnitude softer (26 % strain hanging, below).
6. Mass-split position contacts: a cloth vertex squeezed between two bodies has no stiffness (the pinch transmits 9 mN of 30 N).
7. The depenetration velocity clamp (3 m/s), the bending error clamp (+-pi/2), the bending stiffness being a free user number.
8. Contacts generated once per step and one step late (broadphase bound refit after the broadphase): a falling cloth enters
   bodies before it is stopped.

### Result of the default run (`results/handkerchief_isaac/`, 61 x 61, 16 iterations, 870 steps of 1/60 s)

* Settled on the rail (2 s, the same model, robot at rest): the cloth falls asleep after 1.3 s and stays asleep until the fingers
  come within the contact distance (3.9 s). Hanging strain 26 % at the 99th percentile (Isaac Sim itself 26.1 %, below);
  face-strain red end of the run (99th percentile of all faces of all states) 14 %.
* **Grip: lost.** The force-limited 30 N grasp closes the pads onto the finger joint limit (pad gap 0.17 mm, the cloth's two rest
  offsets are 0.18 mm); the cloth pushes back with 9.3 mN per pad over the Hold (mean pinch force 3.0 mN over Hold, Lift and
  Carry), so friction can carry at most about 0.5 x 2 x 9 mN = 9 mN of the cloth's 63.5 mN weight. The corner slides out of the
  pads in the lift at 6.1 s; load in Carry 0 N (the converged and the MuJoCo-algorithm solvers: 0.0635 N, the weight).
* The cloth then creeps along the rail (lowest point 67 mm at 5.3 s, 25 mm at 11 s; Isaac Sim itself creeps at least as fast,
  below) and falls to the table at about 11.5 s. It arrives at about 2 m/s; the contact with the table exists only one step late,
  so the cloth goes up to 31.8 mm into the 40 mm table top (at 11.8 s) before it is pushed back out, and lands crumpled: largest edge strain 344 %,
  45 893 edge-triangle crossings summed over the 44 checked states (layers through each other).
* Penetration (end of every step, mid-surface): rail 0 (the cloth rests 0.09 mm off it); pads up to 0.11 mm into the pad boxes
  (the cloth's 0.18 mm between the pads at the joint limit); table up to 31.8 mm (the fall; `log.npz` "pen" saturates at the table's half thickness, 20 mm).
* Mean node distance to the converged MuJoCo-algorithm run (`results/handkerchief`): see the table below (from the lift on the runs
  differ completely: the MuJoCo-algorithm run carries and folds the cloth).
* Physics wall time of this run 10.0 s for 14.5 s (rough, the machine otherwise idle). **Timing of record (user, 2026-11-23):
  1.475x real time**, 14.5 s simulated in 9.8 s of physics (Warp GPU, `run_timed.py --solver isaac`, idle machine: load 0.10 at
  the start, no other GPU process, GPU 0 % (nvidia-smi read 2 % at the start while the run's own Warp context was set up);
  `results/handkerchief_isaac/timing.json`). The cloth is asleep (not simulated, only the arm) until about 3.9 s, when the fingers
  come within the contact distance, so the speed of the awake cloth alone is lower than this average.

Videos: `video_clean.mp4`, `video_detailed.mp4` (14.5 s at 1x), `video_closeup_clean.mp4`, `video_closeup_detailed.mp4`, stills
`still_*.png`, all in `results/handkerchief_isaac/`.

### Validation

**1. Against Isaac Sim 6.2 itself** (`validate_isaac.py isaacsim`, `results/validation/isaac_vs_isaacsim.json`; identical meshes,
materials, offsets; Isaac run headless through `isaacsim_case.py`). Largest node distance ours to Isaac [m] after step 1 / 3 / 10 / 30 (in brackets the largest
difference among our own runs with 4 random triangle orders; Isaac numbers its triangles in the order of its BV32 cooking, which
is not accessible, and the order decides the pair matching and the Gauss-Seidel order):

| case | step 1 | step 3 | step 10 | step 30 |
|---|---|---|---|---|
| 2 x 2 nodes stretched 2 % (one triangle pair) | 7.1e-8 | 2.6e-7 | 1.7e-6 | 6.5e-6 |
| 3 x 3 stretched | 3.7e-8 | 1.4e-7 | 8.8e-7 | 8.6e-6 |
| 3 x 3 bent and stretched | 2.3e-6 (2.3e-3) | 7.6e-6 | 3.3e-5 | 2.1e-3 |
| 4 x 4 bent and stretched | 4.9e-4 (7.9e-4) | 1.1e-3 (2.8e-3) | 6.2e-3 (8.5e-3) | 1.6e-2 (3.9e-2) |
| 5 x 5 / 9 x 9 bent, stretched, bending | 7.9e-4 (1.2e-3) / 5.4e-4 (7.8e-4) | 2.0e-3 (5.1e-3) / 3.4e-3 (7.0e-3) | 7.4e-3 (1.6e-2) / 1.1e-2 (1.4e-2) | 1.3e-2 (3.2e-2) / 2.2e-2 (3.2e-2) |
| 9 x 9 dropped on a box (vertex + triangle contacts) | 2.6e-8 | 9.3e-8 | 1.2e-2 (1.1e-2) | 1.0e-2 (1.9e-1) |
| 9 x 9 dropped on a capsule | 2.6e-8 | 9.3e-8 | 5.7e-3 (5.4e-3) | 1.9e-2 (1.2e-2) |
| 9 x 9 dropped on a sphere | 2.6e-8 | 9.3e-8 | 1.2e-2 (1.9e-2) | 1.6e-2 (1.6e-2) |
| 9 x 9 folded on itself on a box (self-collision) | 4.2e-5 (5.7e-5) | 8.1e-5 (1.2e-4) | 1.8e-2 (2.8e-2) | 2.1e-2 (2.8e-2) |
| 61 x 61 handkerchief draped on the rail (120 steps) | 1.6e-3 | 1.0e-3 | 8.3e-4 | 8.9e-4 (2.9e-3 at step 120; mean node distance 0.25 to 2.7 mm) |

Up to 3 x 3 nodes (one matching, no order freedom) the port agrees with Isaac to float32 round-off; from 4 x 4 on the differences
are of the size of the triangle-order spread, every step, including the first contact step of the drops (which agree to 1e-7 m:
the cloth reaches the shapes in the same step, one step late, as Isaac's broadphase does) and the self-collision case. Hanging
strain of the 61 x 61 handkerchief at 2 s: Isaac Sim 26.1 % (p99), mean 3.86 %; ours 25.8 %, 3.88 %. Rigid body: a 50 g box
dropped on the cloth lying on a table, steps 1 to 3 agree to 1e-8 m; in step 4 the box goes through the cloth in both (Isaac:
cloth centre 5.1 mm inside the table; ours 12.3 mm, because our test has no rigid table contact to stop the box, Isaac's does).

**2. GPU against the Python reference** (tests/test_cloth_isaac.py): one step from the same state, 1e-7 to 4e-7 m with box,
capsule and sphere contacts and with self-collision, 1e-6 to 4e-6 m for a strongly stretched free cloth (float32 round-off over
16 sub-steps, atomics and FMA on the GPU); the same contact counts and active contacts every step.

**3. Cantilever** (`isaac_cantilever.json`; clamp-free strip, centre row with inverse mass 0, released flat, Isaac's dynamics until it
sleeps; chord angle of the tip, deg):

| overhang (exact elastica) | element | 4 iterations | 8 | 16 (Isaac default) | 32 |
|---|---|---|---|---|---|
| Peirce l = 2c = 18.1 mm (41.5) | 4.5 mm | 73.7 | 65.4 | 61.7 | 60.7 |
| | 2.26 mm | 93.8 | 81.8 | 74.9 | 65.9 |
| scene scale 25 mm (62.7) | 6.25 mm | 100.7 | 77.6 | 102.4 | 102.1 |
| | 4.17 mm (scene) | 96.7 | 78.3 | 75.5 | 74.7 |
| | 3.125 mm | 94.3 | 81.5 | 77.4 | 75.0 |

The strip hangs 13 to 20 deg too low at 16 iterations (MuJoCo algorithm and converged IPC on the same 4.17 mm mesh: 67.7): the
membrane gives way (strain p99 5 % at 4.17 mm), and finer meshes need more iterations (2.26 mm: 74.9 at 16, 65.9 at 32). Every
run fell asleep within 1.3 s (sleeping freezes a strip that moves less than 5 mm/s for 0.4 s); 6.25 mm at 16 and 32 iterations
ends past the vertical (102 deg, 4 elements over the overhang with the bending error clamped to +-90 deg).

**4. Cusick drape** (`isaac_drape.json`; 30 cm disc on an 18 cm support made of PhysX primitives: 12 rotated boxes and a ring of
96 capsules for the rounded rim; 4 s; measured 47.5 %): **66.6 / 67.0 / 63.0 %** on 12.5 / 6.25 / 4.17 mm, 16 iterations. NOT
passed: 16 to 20 points too stiff in drape, and not at rest after 4 s (largest speed 0.02 to 0.04 m/s, the folds keep moving).

**5. Hanging on the rail** (`isaac_hanging.json`, 61 x 61, 2 s; physically about 1e-5 strain): edge strain at the 99th percentile
11.5 % (4 iterations, but the cloth falls through the rail: a node ends 17.6 m below), 99 % (8), **25.8 % (16; Isaac Sim 26.1 %)**,
5.1 % (32), 1.0 % (64); mean |strain| 1.6 / 14.8 / 3.9 / 0.8 / 0.13 %.

**6. Against the converged MuJoCo-algorithm run in the scene, grip, penetration, iteration count** (`isaac_iterations_scene.json`):

| position iterations | 4 | 8 | **16 (Isaac default)** | 32 |
|---|---|---|---|---|
| hanging on the rail, strain p99 at 2 s (`isaac_hanging.json`) | 11.5 % (falls through the rail) | 99 % | 25.8 % (Isaac Sim 26.1 %) | 5.1 % |
| cloth on the rail when the hand arrives (3.9 s) | no (lost during the settling) | no (slid off at 2 to 3 s) | yes (asleep since 1.3 s) | no (slid off at 2 to 3 s, never fell asleep) |
| mean pinch force over Hold (30 N commanded) | 4.1 mN | 0 | 9.3 mN | 0 |
| load on the fingers in Carry (weight 63.5 mN) | 0 | 0 | 0 | 0 |
| grip | no cloth to grip | no cloth | lost in the lift (6.1 s) | no cloth |
| lowest cloth node over the run (table top at 0, 4 cm thick) | -69 mm (371 nodes end below the table) | -23 mm (pushed back out) | -32 mm (pushed back out) | -46 mm (95 nodes end below the table) |
| largest edge strain of the run | 867 % | 297 % | 344 % | 265 % |
| mean node distance to the MuJoCo-algorithm run, hanging (0 to 3.4 s) / hold (3.4 to 5.3 s) / lift / carry | 163 / 163 / 254 / 379 mm | 91 / 158 / 247 / 366 mm | **6.8 / 7.0** / 117 / 270 mm | 85 / 160 / 250 / 369 mm |
| physics wall time for 14.5 s (rough) | 7.8 s | 26.9 s | 10.0 s | 20.6 s |

The converged MuJoCo-algorithm run (`results/handkerchief`) holds the 30 N pinch, carries the cloth (load in Carry 0.0635 N, the
weight), lays it out and folds it. None of the Isaac runs does: with fewer iterations the cloth is too soft to stay on the rail,
with more it creeps off it once it no longer falls asleep, and with every count the pinch transmits millinewtons. The 16-iteration
run is the only one where the hand reaches the cloth, because sleeping froze it on the rail. Where the runs can be compared
(hanging, hold) the Isaac cloth is 7 mm from the converged one on average (26 % stretch and a 0.09 mm instead of a 0.5 mm shell).
(8 and 4 iterations: wall time includes clouds of contacts of the crumpled cloth; crossing checks skipped where the check's
candidate count exceeded 1e6, `crossing_frames_skipped` in the summaries.)

### Cost (rough, not a timing of record)

* Timing of record (measured by the user on the idle machine, 2026-11-23): **1.475x real time**, 14.5 s in 9.8 s of physics
  (`run_timed.py --solver isaac`, `results/handkerchief_isaac/timing.json`, load 0.10, GPU 0 %), about 11.3 ms per 1/60 s step on
  average; the cloth is asleep for the first 3.9 s (only the arm is simulated then). The earlier rough value of the video run was
  10.0 s (1.45x). `run_timed.py --wait-idle` no longer counts the run's own Warp context as a foreign GPU process (it did before
  2026-11-23, so the wait never passed for the isaac and vbd solvers).
* Breakdown (`examples/m_cloth/profile_isaac.py`, GPU synchronised around every phase; measured while another
  user's job kept the GPU at 99 %, so the absolute times are inflated several times and only the shares are indicative), per step
  in the lift .. end window: rigid-contact passes (16 position + 1 velocity, each a reference-count, a solve and an apply kernel
  plus the host round trip of the finger impulses) 27 %, membrane and bending (per sub-step: the non-shared-triangle partitions, 8
  shared and 8 bending partitions, two averaging kernels) 26 %, self-collision (pair refresh with BVH queries once per step, VT and
  EE count / solve / apply per sub-step) about 15 to 20 %, the narrowphase of the rigid shapes, its host-side sort and prep and the bound refit 6 %, the arm (16
  controller evaluations, response matrices, impulse applications) 3 %, the rest launch and transfer overhead. About 60 kernel
  launches and 2 to 4 small host-device transfers per sub-step, i.e. 1 000 launches per step: the step is launch bound at this size
  (3 721 nodes); a CUDA graph of the sub-step would remove most of the host overhead (not done: the arm sits on the host between
  the sub-steps).

## Converged IPC / Newton solver (`--solver ipc-newton`): model

Thin shell of constant-strain triangles (`src/cloth/reference.py` is the reference, `cpp/cloth` the native engine; same
algorithm, `tests/test_cloth_native.py` checks agreement to the solver tolerance):

* **Membrane**: orthotropic Saint Venant-Kirchhoff law in the warp / weft axes of the fabric, energy per triangle
  `A0 (1/2 C11 E11^2 + 1/2 C22 E22^2 + C12 E11 E22 + 2 C33 E12^2)` with the Green strain of the 3 x 2 deformation gradient,
  stiffnesses per unit width (N/m). Linear in the Green strain: the measured fabric is nonlinear (the poplin stiffens from
  6.3e3 to 2e4 N/m in the warp between 1 and 3.5 % strain); the strains here stay below 2.5 %, mostly below 0.2 %.
* **Bending**: the quadratic isometric bending energy `B/2 integral |Delta x|^2 dA` (Bergou et al. 2006, Wardetzky et al. 2007),
  equal to the plate energy `B/2 (kappa_1^2 + kappa_2^2)` for deformations that keep lengths (the Gaussian curvature vanishes);
  the cloth's membrane strains stay small, so this holds. Cotangent Laplacian with the mixed Voronoi areas of Meyer et al. 2003
  at the interior nodes; constant Hessian. Isotropic, with the overall rigidity of the fabric (geometric mean of warp and weft,
  Peirce's convention): the measured 3.3 : 1 warp / weft ratio is left out. Bending is resolved at the element size only
  (folds narrower than about two elements are not).
* **Mass and gravity**: lumped masses `rho_A A / 3`.
* **Air**: quadratic drag on every face normal to it, `F = -1/2 rho Cd A (v.n)|v.n| n` (flat-plate Cd), lagged normal and area,
  implicit in the velocity (a convex dissipation potential); no added mass of the air, no tangential skin friction, no flow
  through the fabric.
* **Contact** (Li et al. 2020, Incremental Potential Contact; Li, Kaufman, Jiang 2021, Codimensional IPC): log barrier
  `kappa b(d - xi)`, `b(s) = -(s - dhat)^2 ln(s / dhat)`, on the unsigned distances of point-triangle, edge-edge and
  point-segment pairs: cloth self-contact, the steel table (box), the round rail (axis segment, its radius added to the offset)
  and the two Panda fingers (each two rounded boxes: the black pad and the finger body, from the bounds of the Menagerie meshes,
  1.5 mm edge radius). A cloth node against a rigid convex obstacle (table, finger boxes) uses its distance to the obstacle as a
  whole (the smallest point-triangle distance, C1 for a convex polyhedron): one barrier per node and obstacle, no double count at
  the face diagonals and box edges. Edge-edge barriers carry the IPC mollifier (Li et al. 2020, sec. 4.3), smooth when two edges
  become parallel. Continuous collision detection (additive CCD) in the line search keeps every distance above its offset:
  no penetration by construction, checked independently by an edge-triangle crossing test in the outputs.
  Friction: the lagged, smoothed Coulomb potential of Li et al. 2020 (normal force and tangent basis from the start of the
  step, smoothing velocity `eps_v`), one coefficient per pair type (no static / kinetic distinction).
* **Time integration**: variable-step BDF2 (Hairer, Norsett, Wanner, Solving ODEs I, III.5; for cloth Choi and Ko 2002) written
  as the minimisation of the incremental potential `1/(2 beta^2 h^2)|x - x_tilde|_M^2 + Psi(x) + beta h D(v)` with
  `v = (x - x_hat)/(beta h)` (implicit Euler on the first step and when the step grows more than twofold; `--integrator euler`
  for implicit Euler), full Newton iterations (not a single linearised step) with a backtracking line search, until the force
  residual of every node is below 20 % of a node's weight and the Newton step below `1e-3 m/s * h` (or the potential's
  round-off is reached with the step within that tolerance). Hessian: exact for inertia, gravity, bending and drag,
  exact for the membrane in tension (the geometric term uses the positive part of the stress), Gauss-Newton for the barrier,
  exact for friction in the tangent plane; the converged state solves the BDF2 equations to the tolerance.
* **Energy books** (every step, both engines): work of the air drag, of the frictional slip and of the moving obstacles
  (barrier work by the trapezoidal rule); the rest of the change of the system energy (kinetic, gravity, membrane, bending,
  barrier) is the integrator's share. Logged per step in `log.npz` (`E_start`, `E_end`, `W_drag`, `W_slip`, `W_obst`).
* **Coupling with the arm**: over each 5 ms cloth step the arm takes five 1 ms torque periods with the force of the cloth on
  each finger linearised about the last cloth solution, `F(c) = F* - S (c - c*)`, `S` the joint 6 x 6 condensed contact
  stiffness of both fingers (Schur complement of the cloth's last Newton matrix, with the cross terms between the two
  fingers), `Q_c = J^T F`, `K_c = J^T S J` in the arm's semi-implicit step (`DynamicPanda.advance`); moments explicit, lagged
  one step. Then the cloth takes its step with the fingers moving to the arm's new pose. If the cloth's force differs from the
  one the arm used by more than 5 mN + 0.2 %, both are rolled back and repeated (interface Newton iteration); if a step does not
  converge it is cut in halves (down to 78 us), with the 1 kHz zero-order hold of the torque kept.

Why not the shell solver of the project (`src/shell`, explicit Belytschko-Lin-Tsay shells): its step is bounded by the membrane
wave speed of the fabric (about 250 m/s, i.e. below 5e-5 s at 12.5 mm), against motions of about 1 Hz; mass scaling or
artificial damping to go around that would change the physics. See research.md.

## Parameters and sources

| quantity | value | source |
|---|---|---|
| fabric | 100 % cotton poplin, plain weave, 55.1 x 33.9 threads/cm | Clyde, Teran, Tamstorf 2017, Proc. SCA, Table 2 |
| areal density | 103.6 g/m2 | Clyde et al. 2017, Table 2 (ASTM D3776) |
| thickness | 0.18 mm | Clyde et al. 2017, Table 2 (ASTM D1777): sets the contact offsets |
| tensile stiffness warp / weft | 6.3e3 / 8.3e3 N/m | Clyde et al. 2017, Fig. 2, secants 0.6 to 2 % strain digitised by us (about +-10 %) |
| in-plane shear stiffness | 51.1 N/m | KES-FB1 shear rigidity G = 0.91 gf/(cm deg) of a 100 % cotton plain weave (123.9 g/m2, 31 x 29 threads/cm), Patil et al. 2019, Indian J. Fibre Text. Res. 44:217-222, Table 3 (control); no shear measurement of the poplin exists (a heavier, more open fabric: a denser poplin is likely stiffer in shear, 25 to 150 N/m for cotton plain weaves of 83 to 173 g/m2 in Alam et al. 2019, IJFTR 44:9-15) |
| Poisson ratio | 0 | no small-strain value measured for cotton (Clyde et al.: not identifiable from their data) |
| bending rigidity | 7.7 mg cm = 7.55e-7 N m (warp 14.0, weft 4.2 mg cm) | Ozdil, Ozguney, Supuren Mengue, Sertsoz 2014, Tekstil ve Konfeksiyon 24(2), Fig. 11: 100 % cotton plain weave Ne 50/1, 56 x 31 threads/cm (construction-matched to the poplin; the poplin's own bending is not published) |
| bending length | 0.906 cm | `(B / (rho_A g))^(1/3)` with the two values above |
| air | rho 1.204 kg/m3, Cd 1.17 | ISO 2533 at 20 C; Hoerner 1965 (square flat plate) as quoted by Marchand et al. 2024, J. Fluid Mech. 987 A20 |
| friction cotton / cotton | 0.39 | Suelar, Oener, Okur 2013, Indian J. Fibre Text. Res. 38, tight 100 % cotton plain weave, kinetic (static 0.74) |
| friction cotton / steel (table, rail) | 0.161 | Inoue 2011, InTech "New tribological ways" ch. 13, KES MIU against steel wires |
| friction cotton / finger pad | 0.5 | ESTIMATE: no measurement found (the project's pad value); the pinch holds for any value above 0.003 |
| grip | 30 N per finger, grasp at 5 mm/s after closing to 6 mm | Franka Hand (continuous 30 to 70 N, up to 50 mm/s) |
| barrier width `dhat`, stiffness `kappa` (ipc-newton) | 1 mm; 100 N/m (self, table, rail), 400 N/m (fingers) | numerical, chosen (research.md) |
| friction smoothing `eps_v` (ipc-newton) | 1 mm/s | numerical (Li et al. 2020) |
| flex radius (mujoco) | 0.5 mm (collision shell 1 mm) | MuJoCo's numerical knob, chosen against tunnelling (research.md 15.5) |
| solref (mujoco) | (1 ms, 1) table, rail, self; (2e-4 s, 1) gripper; refsafe off | MuJoCo's knob: the stiffest resolvable spring; stiffer on the gripper (user decision 2026-11-23; before, the rigid limit 1e-6 s) (README "Contact parameters") |
| solimp, cone, impratio (mujoco) | MuJoCo's default (0.9, 0.95, 0.001, 0.5, 2); elliptic; 10 | MuJoCo's defaults except the cone and impratio (MuJoCo's documented remedy for slow slippage) |

Not found anywhere readable: the bending and drape of the poplin itself, a small-strain Poisson ratio, KES tensile data of a
cotton plain weave, friction of cotton on wood / laminate or on rubber or plastic pads (sources tried: research.md).

## Scene

* Cloth 61 x 61 nodes (4.17 mm grid, 7200 triangles; the IPC run below: 21 x 21), warp along x, folded over the rail along the
  warp line at 0.14 m: the near half hangs 0.14 m, the far half 0.11 m (tension ratio 1.27, below the capstan limit
  `exp(0.161 pi) = 1.66`, so it stays). The start state is the cloth settled on the rail by the same model (2 s, robot at rest;
  cached in `data/settled_mj_step_r500um_61.npy`, for ipc-newton `data/settled_<N>.npy`).
* Rail: round steel bar, 16 mm diameter, along y at x 0.52 m, top 0.216 m above the table, 0.6 m long, held by one post at its
  +y end (the post is drawn only; the cloth never reaches it).
* Phases: Idle, Approach (hand already turned for a side pinch, Cartesian waypoints round the cloth), Insert (fingers slide in
  along their axis around the corner), Close (position mode to a 6 mm gap, then the grasp command at 5 mm/s until the fingers
  stall, then 30 N), Hold, Lift (pulls the cloth off the rail), Carry, Lay out (lowered while moving 0.26 m in +y: the cloth lies
  down behind the hand), Fold (the corner moves back over the laid part), Release, Retreat (backwards along the fingers, then up).
  The joint references stay within 47 % of the Franka speed and 72 % of the acceleration limits.
* The arm and hand against the table and the rail are not simulated (Phase 3 rigid contact is off): the path keeps them apart
  (hand housing at least 5 mm above the table).

## IPC / Newton solver: result of its 21 x 21 run (`results/handkerchief.bak_2026-11-22mj/`, the default before 2026-11-22)

* 14.5 s simulated, 2900 coupled steps of 5 ms (BDF2); one step was cut (to 0.625 ms) by the step cutting. The run is
  bit-identical for any number of threads (checked with 1 and 8).
* Pinch force 30.0 N per finger from Close to Fold (the hand's force command); vertical load on the fingers: 0.003 N while the
  cloth still rests on the rail (Hold), 0.0635 N during Carry, equal to the cloth's weight (0.0635 N): the force the arm feels is
  the force the cloth gets.
* Cloth Newton iterations per step: 3 (Hold), 17 (Lift: the cloth slides off the rail), 12 (Carry), 16 (Lay out), 9 (Fold);
  mean 8.7, largest 108. Interface iterations per step: mean 1.17, largest 8.
* Strain: largest edge strain of the run 7.4 % (at 6.3 s, at the pinch: with the measured, low shear stiffness the diagonal
  edges stretch under shear); face heatmap red end (99th percentile of all faces of all states) 0.47 %, largest face strain
  2.5 %. Drawn at true scale (no amplification).
* No edge of the cloth crosses a triangle of the cloth in any of the 145 checked states (every 20th step), by the independent
  test of `src/cloth/check.py`; the lowest node stays 0.74 mm above the table (the barrier's resting gap, see Limits).
* At the end 7.0 % of the nodes lie within 4 mm of a part of the cloth that was more than 3 cm away in the flat sheet (the
  folded part; the folded layers rest about 1 mm apart, the barrier gap, and the crumpled fold lifts other parts more).

Videos (`results/handkerchief.bak_2026-11-22mj/`): `video_clean.mp4` and `video_detailed.mp4` (14.5 s, 1x, fixed camera behind and beside the
robot), `video_closeup_clean.mp4` and `video_closeup_detailed.mp4` (6 s: dolly in to the pinch, 2.4 s of close-up with the
mesh lines from just before the jaws close through the hold and the start of the lift, dolly out). Faces coloured by the
edge strain (white 0, red at 0.47 % and above) in every view. Stills `still_*.png`.

## Validation of the IPC / Newton solver

Scripts: `validate.py` (results in `results/validation/*.json`), `drape_sensitivity.py`; tests `tests/test_cloth_*.py`.

**Implementation.** Finite-difference checks of every gradient (membrane, barrier with the convex-obstacle distance and the
edge-edge mollifier, friction, drag) and of the membrane Hessian in tension; additive CCD conservative on random pairs; free fall
without air: implicit Euler gives its exact discrete parabola, BDF2 approaches the exact one with its spurious root 1/3; the C++
engine against the Python reference: with implicit Euler the same Newton iterations and positions within 1e-7 m (self-contact,
friction, table edge, round rail, two rounded boxes squeezing a strip, their joint condensed stiffness within 1e-5); with BDF2
within the Newton tolerance (a line-search test decided differently by the round-off of differently ordered energy sums makes
the paths part at the 1e-7 m level); energy books equal. 13 tests.

**1. Cantilever (Peirce 1930 / ASTM D1388).** A strip clamped horizontally with an overhang of `l = 2c` (18.1 mm, c = 9.06 mm
the bending length of the parameters) bends under its own weight to a chord angle of 41.49 degrees in the exact inextensible
heavy elastica (Peirce's 41.5 degrees; solved here as a boundary value problem). The model, 40 mm wide strip, static
equilibrium:

| element size | chord angle | Peirce bending length from it |
|---|---|---|
| l/4 = 4.5 mm | 58.8 deg | 7.32 mm |
| l/8 = 2.3 mm | 49.9 deg | 8.27 mm |
| l/16 = 1.1 mm | 45.8 deg | 8.74 mm |
| first-order extrapolation | 41.6 deg | (exact 41.49 deg, c = 9.06 mm) |

The discrete bending converges to the elastica at first order in the element size (the free edges of the strip carry no bending
moment in a half-cell strip; mesh study of the cylinder in `tests/test_cloth_reference.py`). At the scene's 12.5 mm elements the
bending length of the fabric (9 mm) is not resolved: a 25 mm overhang (two elements) gives a chord angle of 81.6 deg where the
elastica gives 62.7 deg (a 0.25 m wide strip, as wide as the handkerchief). The bending of the scene's cloth is therefore softer and less smooth than the fabric's at scales below about 3
elements; folds are coarse (see the mesh study below).

**2. Drape (Cusick).** A 30 cm disc of the fabric settles on an 18 cm support disc (4 s, air on, relaxed to rest with implicit
Euler since the drape coefficient is a static measurement; residual speed below 1.5 mm/s); drape coefficient from the projected
area: **53.7 % (12.5 mm mesh), 39.8 % (6.25 mm)**, against 47.5 % measured for the construction-matched cotton (Ozdil et al.
2014; their disc sizes and areal density are not stated). NOT passed: the coefficient is strongly mesh-dependent (the folds of
the drape are a few elements wide, the bending length is not resolved), and on the finer mesh the model drapes softer than
measured. Sensitivity on the 12.5 mm mesh (`drape_sensitivity.py`, one parameter at a time): the earlier shear stiffness
200 N/m gives 70.5 %, the weft or the warp bending rigidity alone 57.3 % and 54.7 %, a four times softer membrane 50.5 %. The
shear stiffness is now the measured KES value of a cotton plain weave (not fitted to this test).

**3. Energy of the integrator (no air).** A 0.25 m sheet clamped at one corner, released flat (a violent whip of the free corner),
energy lost after 1 s as a share of the largest kinetic energy: implicit Euler 56 %, 53 %, 42 % and BDF2 32 %, 34 %, 24 % at
h = 5, 2.5, 1.25 ms; with air drag the total loss at 5 ms is 11.2 mJ (Euler) and 10.9 mJ (BDF2) of which the drag takes about
half. BDF2 halves the numerical dissipation of the resolved motion; neither scheme converges quickly here because the whipping
corner excites short, stiff waves that both schemes damp at any practical step.

**Energy books in the scene** (`results/validation/energy_scene.json`; all six runs of the scene with implicit Euler and BDF2 at
5, 2.5, 1.25 ms). Numerical share = |integrator remainder| / (|drag| + |frictional slip| + |remainder|) in the windows:

| window | Euler 5 / 2.5 / 1.25 ms | BDF2 5 / 2.5 / 1.25 ms | drag, slip (BDF2 5 ms) |
|---|---|---|---|
| lift (5.3 to 7.5 s) | 47 / 34 / 45 % | 44 / 43 / 41 % | -0.38, -1.64 mJ (remainder -1.61 mJ) |
| hang and carry (7.5 to 8.7 s) | 29 / 33 / 26 % | 30 / 36 / 23 % | -0.17, -0.13 mJ (remainder -0.13 mJ) |
| lay out and fold (8.7 to 12.6 s) | 38 / 32 / 38 % | 24 / 30 / 30 % | -0.52, -4.31 mJ (remainder -1.55 mJ) |

The share is NOT below 10 % and does not fall with the step or with a 10 times tighter Newton tolerance (lift remainder -1.66 mJ
with the tight tolerances): it is energy removed from modes far stiffer than any step resolves (barrier contacts of the pinch,
the rail and the table and the membrane, 1e4 to 1e5 rad/s, so omega h >> 1 for all steps tested), which every A-stable implicit
scheme annihilates. Resolving them would need steps of about 1e-5 s. Real fabric is itself strongly dissipative in contact and
compression (KES compression resilience of the shear fabric 36 %, shear hysteresis 2HG / G = 2.5 deg, Patil et al. 2019), but
the amount here is numerical, not measured. BDF2 is the default because it halves the dissipation of the resolved motion
(pendulum) and is second order.

**4. Self-contact.** A 0.25 m sheet dropped centred over a vertical rod (1 cm radius, 12 cm tall) on the table, 2 s: it drapes
round the rod with folds lying on each other (up to 1096 active contact pairs, 12 % of the nodes on another layer at the end);
every step converged (Newton mean 9.0, max 59), no edge-triangle crossing in any of the 40 checked states. The scene and all its
variants below: no crossing in any checked state.

**5. Convergence of the scene** (`results/validation/mesh_convergence.json`, `compare_meshes.py`, `energy_scene.json`). Quantities
that do not depend on the bifurcation of the slide-off:

| run | Newton per step | cut steps | pinch (N) | load in Carry (N) | hanging length in Carry (mm) | node distance to the default up to the lift, mean (max) |
|---|---|---|---|---|---|---|
| default, 21 x 21 (12.5 mm), 5 ms | 8.7 | 1 | 30.0 | 0.0635 | 299.3 | |
| 31 x 31 (8.3 mm) | 15.7 | 5 | 30.0 | 0.0635 | 298.0 | 1.8 (4.1) mm |
| 41 x 41 (6.25 mm) | 17.5 | 5 | 30.0 | 0.0635 | 304.3 | 2.5 (4.4) mm |
| step 2.5 ms / 1.25 ms | 4.3 / 3.6 | | 30.0 / 30.0 | 0.0634 / 0.0635 | | |
| tolerances 100 / 10 times tighter (step / force) | 11.5 | 1 | 30.0 | 0.0636 | 294.7 | 0.06 (1.2) mm |

(Node distances on the nodes common to the meshes, every 25 mm.) The pinch, the carried load (the cloth's weight) and the
hanging length agree within 2 %; the shape until the lift within a few mm. From the moment the cloth slides off the rail the
runs part (mean node distance 35 to 52 mm afterwards): which side slips first and how the cloth hanging from one corner turns
about the vertical (a mode of very low stiffness) is a bifurcation decided by details at the level of the solver tolerance; it
would also vary between real repetitions. The largest edge strain (at the pinch) is mesh-dependent: 7.4 %, 4.4 %, 8.8 %.
Before the contact fixes of this round the finer meshes failed or crawled (41 x 41 failed in the lift, 31 x 31 needed 598 cut
steps); research.md 12.2.

## Real time: an exception (user decision, 2026-11-21)

This example is an exception to the real-time rule of CLAUDE.md, decided by the user on 2026-11-21: accuracy first. The default
(MuJoCo's algorithm, 61 x 61, h = 1 ms) is not real time. Timing of record of the current default (real pad box, gripper rows 2e-4 s):
**0.014x real time**, 14.5 s simulated in 1030.3 s of physics (C++ engine, 8 threads, `compliant_finger` environment, idle machine:
1-minute load 0.39 and GPU 0 % at the start, no other GPU process, 2026-11-23; `run_timed.py --wait-idle 1800`,
`results/handkerchief/timing.json`). 2.2x faster than the previous default because the pad chatter is gone (warm start taken,
Newton 5.3 per step instead of 12.4). The timing of record of the previous default (rigid pad rows, old boxes): 0.0063x real time (14.5 s simulated in 2304 s of physics, C++ engine,
8 threads, `compliant_finger` environment, idle machine, 1-minute load 0.42 at the start, GPU 0 %, 2026-11-22; `run_timed.py`,
`results/handkerchief.bak_2026-11-22fix/timing.json`; a new `run_timed.py` run writes `results/handkerchief/timing.json`, which feeds the panel of `video_detailed.mp4`). Run it in the `compliant_finger` environment:
with another Python the C++ module (built for 3.11) is not found and the Python reference runs, about 100x slower. Rough profiling only (not timings of
record): hanging on the rail about 20 ms per step, in the pinch phases about 15 Newton iterations per step, each a sparse Cholesky
of the cloth (about 4.4 ms at 61 x 61 with 8 threads). For reference, the measurement of the earlier IPC 21 x 21 default
(12.5 mm, bending not resolved): 0.39x real time (14.5 s simulated in 37.0 s of physics, 8 threads, idle machine, load 0.27 at the
start, GPU 0 %, 2026-11-21; its timing file is kept as `timing.json.bak_2026-11-21acc`, the one of the first version as
`timing.json.bak_2026-11-21cloth`).

MuJoCo-algorithm engine, for speed without changing the results: OpenMP over the triangles (membrane, drag, geom contacts), the
self-collision candidates and narrow phase (concatenated in order), the constraint rows; the supernodal Cholesky of cpp/fem; an
exact separating-axis pre-filter of triangle pairs; the block pattern of the Hessian grows with the self-contacts and is reset
to the base graph plus the current self-contacts when it has grown by 30 %; the last factorisation of a Newton solve is skipped
when the improvement or gradient test already stops it.

IPC / Newton engine, all without changing the physics or the results: OpenMP over fixed chunks of the pair search
(concatenated in order), the CCD (a min reduction), the contact evaluation and the membrane elements (values in parallel, summed
and scattered in element order) and the supernodal Cholesky of cpp/fem on the same threads (bit-identical results for 1 and 8
threads, checked); energy books off in `run_timed.py`. A reduced model was not built: the scene is dominated by large rotations,
folding and self-contact, where a linear (POD) basis does not apply.

## Limits of the IPC / Newton solver (what is not modelled or is approximate)

* **Real time**: not reached; an exception decided by the user (section above).
* **Bending**: isotropic (overall rigidity; the measured warp / weft ratio 3.3 is left out); quadratic isometric model (exact
  for length-preserving deformations, the membrane strains here are below 2 %); the free edges carry no bending moment in a
  half-cell strip; first-order convergence; at the scene's 12.5 mm elements the fabric's 9 mm bending length is not resolved
  (cantilever above). No bending hysteresis (fabrics show it, Livesey and Owen 1964), no plasticity of the fibres.
* **Membrane**: linear in the Green strain (the measured fabric stiffens with strain); compressive stiffness kept (a real
  fabric buckles at the yarn scale under tiny compression; no tension-field relaxation); the shear stiffness is a KES value of
  a different (heavier, more open) cotton plain weave; Poisson ratio 0; drape test not passed.
* **Fabric data**: tensile stiffness and density of one fabric (Clyde et al. poplin), bending of a construction-matched one
  (Ozdil et al.), shear of a third cotton plain weave (Patil et al.); no measurement of the poplin's own bending, shear or drape
  found.
* **Integrator**: BDF2 (implicit Euler on the first step and after steep step changes); like every A-stable implicit scheme it
  annihilates the very stiff contact and membrane modes, which removes 23 to 44 % of the dissipated energy in the scene windows
  (energy books above), independent of the step and of the Newton tolerance; resolving those modes would need about 1e-5 s.
* **Contact**: barrier contact with numerical parameters (`dhat` 1 mm, `kappa` 100 / 400 N/m): cloth layers and the cloth on
  the table rest about 1 mm apart (0.74 mm minimum above the table) instead of touching at their 0.18 mm thickness; the
  through-thickness compression of the fabric between the pads is not modelled (the pads come to 0.6 to 0.9 mm apart at 30 N);
  the transient force when the jaws first touch depends on the barrier (closing at 5 mm/s keeps it small). Friction:
  regularised (below 1 mm/s relative speed it acts like a viscous law, so a held cloth can creep slowly instead of sticking), one coefficient per pair (no static / kinetic difference), lagged normal force and tangent basis (one lag per step).
  Edge-edge pairs have no parallel-edge mollifier.
* **Air**: per-face quadratic drag normal to the face with the flat-plate Cd of a rigid square plate; no added mass of the air
  (significant when the sheet accelerates normal to itself), no tangential friction, no wake or flow through the fabric.
* **Fingers**: two rounded boxes per finger (bounds of the meshes, not their exact shape); the rest of the hand and the arm do
  not meet the cloth; the arm and hand against the table and the rail are not simulated (Phase 3 rigid contact off), the path
  keeps them apart. Pad friction 0.5 is an estimate.
* **Initial state**: settled on the rail by the same model for 2 s with air drag and the integrator's dissipation (not a static
  solve); residual speeds below 3 mm/s.
* **Not modelled**: fibre and yarn mechanics, moisture, temperature, electrostatics, tearing.

## Files

* `src/cloth/params.py` parameters and sources; `mesh.py` meshes, rest operators, bending matrix; `scene.py` the coupled scene;
  `check.py` independent checks (edge-triangle crossings, layering).
* MuJoCo's algorithm: `src/cloth/mj_model.py` (the flex: membrane metric, bending, ports of MuJoCo 3.16's compile),
  `mj_reference.py` (Python reference of the step), `mj_ccd.py` (MuJoCo 3.16's mesh / flex-element collision, GJK / EPA,
  Python port; C++ port `cpp/cloth_mj/src/ccd.hpp`), `mj_native.py` (the C++ engine wrapper, `make_mj_cloth`), `cpp/cloth_mj/`
  (C++ engine, own CMake project, the supernodal Cholesky of `cpp/fem/src/supernodal.cpp` compiled in, unchanged); the
  gripper's collision geoms in `scene.py` (`gripper_hulls`, `ClothScene.gripper_geoms`, `--gripper`),
  `scripts/build/build_cloth_mj_native.py`; `examples/m_cloth/validate_mj.py`, `mujoco_bench.py`;
  `tests/test_cloth_mj.py` (C++ against Python, the model against the textbook energies),
  `tests/test_cloth_mj_vs_mujoco.py` (against MuJoCo 3.16 itself).
* IPC / Newton: `reference.py` the Python reference solver; `native.py` the C++ engine wrapper (`make_cloth` picks it);
  `cpp/cloth/` the C++ engine; `scripts/build/build_cloth_native.py`; `tests/test_cloth_reference.py`, `tests/test_cloth_native.py`.
* VBD: `vbd.py`, `vbd_warp.py`, `validate_vbd.py`, `tests/test_cloth_vbd.py`.
* Isaac Sim / PhysX surface deformable: `isaac_reference.py` (Python reference, the port), `isaac_warp.py` (GPU engine),
  `isaac_coupling.py` (the arm; a free rigid body); `examples/m_cloth/validate_isaac.py`, `isaacsim_case.py` (a case in Isaac Sim
  itself, run with the `isaacsim` env); `tests/test_cloth_isaac.py`; results in `results/handkerchief_isaac*/` and
  `results/validation/isaac_*.json`, `results/validation/isaacsim/` (cases and Isaac Sim's output).
* `examples/m_cloth/cloth.py` (run, states), `cloth_clips.py` (clips and videos), `cloth_view.py` (drawing), `cloth_live.py`
  (live window), `run_timed.py` (timing), `validate.py` (validation of the IPC solver), `drape_sensitivity.py`,
  `compare_meshes.py` (scene convergence), `research.md` (all attempts), `survey.md` (how robot simulators do cloth; section 10
  MuJoCo's algorithm as implemented here).

## Fast solver: Vertex Block Descent as in NVIDIA Newton (2026-11-22, `--solver vbd`)

Why: the converged IPC / Newton solver above is an offline method (81 x 81: about 123 Newton iterations per 5 ms step in the
lift). Survey of how robot simulators do cloth (MuJoCo flex, Isaac Sim / PhysX surface deformables, NVIDIA Newton, Genesis,
the GAUGE benchmark): `survey.md`. Chosen: Newton's `SolverVBD` (Vertex Block Descent, Chen, Liu, Yang, Yuksel 2024, with the
Divide-and-Truncate contact truncation of Chen, Hsu, Ayman, Macklin 2026), the only one that is GPU real time and minimises
the implicit Euler incremental potential of a continuum energy.

```bash
python examples/m_cloth/cloth.py --solver vbd            # VBD on the GPU (Warp), h = 1 ms, 10 iterations (Newton default)
python examples/m_cloth/cloth.py --solver vbd --iterations 100 --N 41
python examples/m_cloth/validate_vbd.py cantilever       # VBD against the converged reference -> results/validation/vbd_*.json
python examples/m_cloth/validate_vbd.py drape
python -m pytest tests/test_cloth_vbd.py               # GPU engine against its Python reference; VBD against IPC / Newton
```

* Files: `src/cloth/vbd.py` (Python reference of the algorithm), `src/cloth/vbd_warp.py` (GPU engine, Warp, CUDA graphs),
  `make_cloth(..., solver="vbd")` in `src/cloth/native.py`, the coupled step `ClothScene._try_vbd` in `src/cloth/scene.py`.
* Energy: the reference's, unchanged (orthotropic StVK membrane, cotangent bending, lagged air drag, IPC barrier with the
  edge-edge mollifier, lagged smoothed Coulomb friction; measured parameters of `params.py`). Solver as in Newton: one 3 x 3
  Newton step per vertex block, distance-2 colouring (7 colours on the grid), Gauss-Seidel across colours, Jacobi inside,
  10 iterations, inertial start, DAT planes (relaxation 0.85, 5 % minimum share) and radius cap, a block of GPU threads per
  vertex (Newton's tile solve). Deviations, with reasons (survey.md, section 8): the measured orthotropic membrane and the
  reference's bending and barrier instead of Newton's isotropic Neo-Hookean, dihedral bending and penalty contact; no contact,
  membrane or bending damping; float64 positions with float32 element terms (Newton: float32 throughout, which cannot resolve
  the cloth's strains); a backtracking line search on the local potential of vertices with contact pairs (Newton has none;
  without it a vertex at the pad edge oscillated across the 1 um stick zone of the friction forever); friction smoothing
  1 cm/s on the pads (Newton's default) and 1 mm/s elsewhere (the reference's).
* Coupling with the dynamic Panda: the fingers are rigid translational VBD blocks inside the cloth solve (as a gripper in
  Newton's single VBD solve) carrying the arm's exact one-step response: our arm's semi-implicit step is linear in the contact
  force, so the pad centres move by `c_free + G F` with `G = dt^2 J (M + dt D)^-1 J^T`; the block energy `1/2 d^T G^-1 d`
  is minimised with the cloth, then the arm takes its step with the cloth's end force (moments lagged one step). One pass, no
  interface iteration (the reference's interface iteration and a linearised staggered pass both failed with VBD's unconverged
  force, research.md 14.3).
* GPU engine against its Python reference: equal to float32 round-off (1e-7 to 5e-5 m per step in a squeezed contact stack,
  finger blocks to 1e-10 m). VBD against the converged reference, one step from the same state: converges to the reference's
  minimiser with the iterations (4e-5 m at 3000 iterations) when the DAT cap does not cut the step.

**Result: VBD is not converged for this cloth, and the scene does not run through with it** (research.md 14.5, 14.6):

| test | converged IPC / Newton | VBD 10 iterations (Newton default) | VBD 30 | VBD 100 |
|---|---|---|---|---|
| hanging on the rail, 81 x 81, 0.3 s: distance from the reference / largest speed / largest edge strain | 0 / 1.7 cm/s / 0.04 % | 7.5 mm / 0.52 m/s / 1.33 % | 2.9 mm / 0.13 m/s / 0.49 % | 3.3 mm (drift) / 0.12 m/s / 0.34 % |
| cantilever 25 mm, 3.125 mm elements, end chord angle (heavy elastica 62.7 deg) | 60.3 deg | 86.4 deg | 81.3 deg | 86.4 deg |
| cantilever 2c = 18.1 mm, 2.26 mm elements (elastica 41.5 deg) | 43.9 deg | 133.7 deg | 95.1 deg | 98.2 deg |
| Cusick drape, 6.25 mm (measured 47.5 %) | 39.8 % (at rest) | 15.4 % (still moving at 0.54 m/s after 4 s) | 11.3 % (0.41 m/s) | |
| scene, 81 x 81 | runs (slow) | lift: strain 13 % at 5.5 s, 50 to 70 % at 6 to 6.5 s, run lost | 42 % at 6 s (with Chebyshev 0.9) | |
| scene, 41 x 41 | runs (slow) | hold correct (load = cloth weight); lift: 36 % at 6 s | | 12 % at 6 s (300: 7.8 % at 5.7 s) |

The membrane of the measured cotton (6.3e3 to 8.3e3 N/m) is 1e4 to 1e5 times stiffer per vertex than inertia and bending at
the step and mesh that resolve the bending length; block Gauss-Seidel moves information one ring per iteration, so the
stretching modes stay far from converged and the cloth behaves as a much softer, jittering material. Newton's tuning guide
states this limit itself, and none of the surveyed simulators runs measured fabric stiffness converged in real time. A fast
and converged solver for this cloth needs a global linear solve per iteration (GPU Newton / quasi-Newton on the same
potential). The default was therefore kept at the converged IPC / Newton solver at the time; since 2026-11-22 it is MuJoCo's
algorithm (top of this file), whose Newton step uses exactly such a global solve.
