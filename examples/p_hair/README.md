# Hair (`hair/`)

The dynamic Panda (our Featherstone model, torque controlled at 1 kHz) holds a tress of human hair by its clamp, lifts it,
swings it sideways and holds it still while the hair settles. Every fibre is a discrete elastic rod (stretching, bending with
natural curvature, twisting) integrated by implicit Euler with full Newton iterations, with air drag and fibre-fibre contact with
friction; the hair's force on the clamp goes back to the arm. Straight, curly and long variants; the long tress also
with many fibres on the GPU (`--engine gpu`, NVIDIA Warp). All attempts, failures included, are
in `research.md`. The rod engine is the one of `examples/thread` (model, contact, friction, coupling: see
[../thread/README.md](../thread/README.md)).

```bash
python scripts/build/build_rod_native.py         # once: the native rod engine
python examples/p_hair/hair.py                     # straight tress -> examples/p_hair/results/straight/
python examples/p_hair/hair.py --hair curly        # curly tress -> examples/p_hair/results/curly/
python examples/p_hair/hair.py --hair long --video # long tress of uneven fibres that touch -> examples/p_hair/results/long/
python examples/p_hair/hair.py --hair long --engine gpu --video   # dense long tress on the GPU -> results/long_gpu/
python examples/p_hair/hair.py --video             # + states/, clips/, video_clean.mp4, video_detailed.mp4, video_closeup_{clean,detailed}.mp4
python examples/p_hair/hair.py --interactive       # live window (T: real time / fast, Space: pause, Esc: close)
python examples/p_hair/hair.py --fibres 48         # another number of fibres (default 32 straight, 16 curly, 14 long)
python examples/p_hair/run_timed.py --hair straight   # physics-only timing (alone, idle machine) -> results/straight/timing.json
python examples/p_hair/run_timed.py --hair curly      # -> results/curly/timing.json
python examples/p_hair/run_timed.py --hair long       # -> results/long/timing.json
python examples/p_hair/hair_clips.py results/curly    # steps 2 and 3 only (after run_timed: --assemble-only)
python examples/p_hair/validate.py                 # Miller et al. 2014 checks, drag -> results/validation/*.json
python examples/p_hair/dissipation_study.py        # physical against numerical damping in the scenes, dt = 1, 0.5, 0.25 ms
```

`--interactive` was only checked without a window (no display on this machine); the adapter is `live.py`.

## How many fibres

**The simulated tress has 32 fibres (straight) or 16 fibres (curly); a real cosmetic-science tress has far more**: a 2 g tress
of 0.15 to 0.2 m has about 1500 to 2500 fibres (2 g divided by the mass of one fibre, 5 mg/m x 0.15 to 0.2 m). Each simulated
fibre is a real 70 um fibre with its own mass, stiffness, drag and contacts, not a "guide hair" standing for many. The curly
default has fewer fibres because fibre-fibre contacts couple the fibres' Newton systems (the cost grows with the number of
touching edge pairs); `--fibres` sets any number.

## Model and parameters

| quantity | value | source |
|---|---|---|
| fibre diameter | 70 um | task value; scalp hair 40 to 120 um (C. R. Robbins, Chemical and Physical Behavior of Human Hair, 5th ed., Springer 2012, ch. 9; not re-checked page by page) |
| Young's modulus | 3.5 GPa | middle of the 3 to 4 GPa of dry hair at about 65 % RH (task value; Robbins 2012 ch. 9, not re-checked) |
| shear modulus | 1.0 GPa | torsion pendulum, 65 % RH: Wolfram and Albrecht, J. Soc. Cosmet. Chem. 36, 87 (1985), as quoted in Soft Matter 17, 4578 (2021) |
| density | 1300 kg/m^3 | task value; keratin fibres about 1.3 g/cm^3 (Robbins 2012, not re-checked) |
| hair-on-hair friction | 0.2 | ASSUMPTION: no single-fibre dry hair-on-hair value could be verified (Mizuno, Luengo, Rutland, Langmuir 26, 18909 (2010) measure crossed fibres, the number was not accessible); 0.2 is inside the 0.1 to 0.3 usually quoted |
| curly fibre | stress-free helix, radius 7.5 mm, pitch 20 mm, no material twist along it (natural curvature and torsion, the super-helix description of Bertails et al., ACM TOG 25(3), 2006) | ASSUMPTION: a scene choice; all fibres in phase (a clump of aligned curls), so no fibre starts inside another |
| clamp | aluminium bar 40 x 8 x 30 mm, 26 g, fibres glued in two rows 30 mm wide, 2 mm apart | ASSUMPTION (a tress clamp); held between the pads as a rigid payload of the hand (pad friction capacity 30 N against loads below 0.4 N) |
| air | 1.204 kg/m^3, 1.81e-5 Pa s, drag Sucker and Brauer (1975), tangential half | see the thread README |
| fibre-fibre penalty | 2 N/m per edge pair, smoothing width 0.5 um | numerical; largest overlap of the curly run 0.12 um (0.2 % of the diameter) |
| slip-velocity tolerance | 1 mm/s | numerical (IMC) |

Fibre-fibre contact is the IMC edge-edge contact of Tong et al. 2023 with regularised Coulomb friction; the native engine finds
the pairs with a Verlet neighbour list (skin 0.3 mm, exact: rebuilt when a node has moved more than half the skin relative to
the clamp's rigid motion; a pair found in reach at the end of a step joins and Newton continues). The coupled Newton system
(fibres linked by contacts) is solved exactly: per-fibre band LU plus a dense capacitance system on the contact DOFs.

Discretisation: 0.15 m below the clamp, 40 edges (3.8 mm) straight, 60 edges (2.5 mm, about 20 per turn of the curl) curly;
time step 1 ms (the torque period). Before the scene the tress settles for 2 s with the clamp still (pre-roll).

**Coupling to the arm.** The clamp is a payload of the hand's tree body (plant and controller model). The fibres' reactions at
their clamped roots (minus the residual of the clamped degrees of freedom) are summed into a wrench on the clamp and applied to
the hand in the next arm step (explicit, lagged one step). Justification: over one step the roots' condensed stiffness is of
the order of the hair's mass over dt^2 (tens of N/m) against the arm's effective mass over dt^2 (about 1e6 N/m): the lag's
error is of relative order 1e-4.

## Long tress of uneven fibres (`--hair long`, `results/long/`)

The straight tress moves as one ribbon: its fibres are identical (same length, diameter and rest shape) and never touch. Real
hair separates into strands because real fibres differ and touch each other. The long variant gives every fibre its own
length, diameter and slight natural curvature (seeded random values) and puts the roots close together on the clamp so that the
fibres touch, rub (contact and friction on) and separate again. Same rod model, air drag, contact, clamp and arm coupling as
above; all attempts, failures included, in `research.md` section 7.

```bash
python examples/p_hair/hair.py --hair long --video                 # simulate, clips, video_{clean,detailed}.mp4, video_closeup_{clean,detailed}.mp4
python examples/p_hair/run_timed.py --hair long                    # physics-only timing (alone, idle machine) -> results/long/timing.json
python examples/p_hair/hair_clips.py examples/p_hair/results/long --assemble-only   # the panel's speed row after run_timed
```

| quantity | value | source |
|---|---|---|
| fibres | 14 | the largest number that keeps the scene real time on this machine (15: 0.94x; `research.md` 7.2) |
| length below the clamp | uniform in 0.26 to 0.30 m per fibre (an uneven cut) | ASSUMPTION (shoulder length, a cut that is not blunt) |
| diameter | normal, mean 70 um, SD 7 um, clipped to 55 to 85 um; this run 60 to 81 um | range 40 to 120 um: Robbins 2012 ch. 9; spread inside one head: Berg et al., J. Microsc. 2025 (doi 10.1111/jmi.13365), three low-curl strands of one donor with equivalent round diameters 63, 70, 73 um; the SD itself is an ASSUMPTION consistent with that |
| natural curvature | uniform in 1 to 6 1/m (curve diameter 0.33 to 2 m), random plane, no natural twist | bound: type I ("straight") hair has a curve diameter above 10.8 cm (Loussouarn et al., Int. J. Dermatol. 46 Suppl. 1, 2007, ranges as tabulated in Berg et al. 2025); the range inside it is an ASSUMPTION |
| roots | seeded random in 16 x 4 mm of the clamp's lower face, at least 0.5 mm apart | ASSUMPTION (dense enough to touch; a real tress fills its bundle with about 2000 fibres) |
| E, G, density, friction, air, contact numerics | as the table above | as above |
| discretisation | 60 edges per fibre (4.4 to 5.0 mm), 1 ms, 2 s pre-roll | gravito-bending length (EI / (rho A g))^(1/3) = 44 mm: about ten edges over it |
| clamp motion | side to side (jaw axis), 7 cm at 1.1 Hz, four periods, quintic ramps of 0.4 s at start and stop (2.5 to 6.14 s), then still to 9.5 s, lower 5 cm | 1.1 Hz: first mode of a hanging chain, (2.405 / 2) sqrt(g / L) / (2 pi) = 1.10 to 1.18 Hz for L = 0.30 to 0.26 m (the fibres are much longer than their gravito-bending length) |
| seed | 20261123 | `HairSettings.seed` |

Scene (11 s): hold (1 s), lift 0.10 m (to 2.5 s), swing (to 6.14 s), stop and hold while the strands sway out and settle (to
9.5 s), lower 5 cm.

Default run (`results/long/summary.json`): hair weight 0.1845 mN; touching edge pairs 5.0 on average, 14 at most; largest
overlap 1.9 um (3 % of the thinnest fibre's diameter); Newton 1.9 iterations per step on average, at most 26; joint reference
and measured joints within Franka's limits (largest fractions: position 0.85, velocity 0.34, acceleration 0.77, jerk 0.02).

Video: the same pipeline and heatmap (bending strain against each fibre's own natural curvature, white to #FF0000 at the run's
99th percentile). Fixed main camera closer on the tress; close-up from 4.5 to 8.0 s (last swings, stop, free sway, settling)
with the node rings. The strands are drawn 0.5 mm thick (close-up 0.25 mm; true 60 to 81 um, under one pixel), stated in the
panel's "Strands drawn" row. Against the light grey sky of the other videos the white (unstrained) strands vanished, so this
variant has a dark sky; the table is unchanged.

Real time: **1.21x** (11.0 s simulated in 9.12 s of physics, `run_timed.py` alone on the idle machine, load 0.26 at the start
(1.97 at the end, the run's own 8 threads), GPU idle (0 %, no compute process), 2026-11-24; `results/long/timing.json`).

Limits of this variant, besides those below: 14 fibres against about 1400 in a 2 g tress of this length (2 g over 5 mg/m x
0.28 m), so the bundle is sparse and the tress is not a dense mass of hair; round fibres (real hair is elliptic: major over
minor diameter 1.26 to 1.41 in the three strands of Berg et al. 2025); the diameter spread and the curvature range are assumptions inside sourced bounds; each fibre sees the drag of an isolated
cylinder (no shielding inside the bundle, no air moved by the hair); the free sway after the stop lasts about a second because
the air damps a 70 um fibre strongly (kinetic-energy decay rate about 5 1/s in the straight tress, see above).

## Dense long tress on the GPU (`--hair long --engine gpu`, `results/long_gpu/`)

The long tress with many more fibres, solved on the GPU (NVIDIA Warp, `src/rod/hair_gpu.py`). Same rod model, air drag,
fibre-fibre contact with friction, clamp and arm coupling as above; only the solver differs. The CPU engine stays the
reference and the fallback. All attempts, failures included, and the sources are in `research.md` section 8.

```bash
python examples/p_hair/hair.py --hair long --engine gpu --video     # default fibres -> results/long_gpu/
python examples/p_hair/hair.py --hair long --engine gpu --fibres 300 --out /tmp/hair300
python examples/p_hair/run_timed.py --hair long --engine gpu [--fibres N --out timing_N.json]   # physics-only timing
python examples/p_hair/validate_gpu.py run --engine gpu --substeps 16 --sweeps 1   # accuracy against the CPU reference
python examples/p_hair/validate_gpu.py compare | dissipation | residual
```

**Solver.** Implicit Euler on the same residual as the reference (stretching, bending against the natural curvature,
twisting, Sucker-Brauer drag, IMC contact and regularised friction, clamped roots), the 1 ms step split into
16 substeps (as the reference's `substeps`). In every substep, 1 sweep (`--gpu-substeps`, `--gpu-sweeps`): each fibre takes a Newton step on its
own nodes and twists with the other fibres frozen (block Jacobi over the fibres); its Newton matrix is the
block-tridiagonal part (4 x 4 blocks, node and twist) of the reference's, with the Gauss-Newton parts of bending,
twisting and contact, each contact pair counted twice on each side (mass splitting); it is solved exactly by block
parallel cyclic reduction, one GPU thread block per fibre. A step whose end residual exceeds 1e-6 N (four node weights)
is repeated with more sweeps (3, 6, 12, 24) and from the third retry also more substeps (the reference cuts failing
steps too). Contact candidates:
swept edge boxes in a BVH every step, exact (each node checked against its predicted path). The whole step is one CUDA
graph; float64 positions, float32 forces from float64 differences.

| quantity | value | source |
|---|---|---|
| fibres | 100 | the largest count at real time (table below) |
| roots | seeded random in the same 16 x 4 mm, at least 0.1 mm apart | ASSUMPTION: no overlap of the glued roots (largest diameter 85 um); a 2 g tress of this length has about 1400 fibres in a bundle of similar size |
| lengths, diameters, natural curvature, swing, clamp | as the long variant above | as above |
| substeps x sweeps | 16 x 1 | accuracy against the reference and cost (research.md 8.5, 8.7) |
| pre-roll | 2 s, the natural curvature ramped up from zero over its first 0.5 s, 8 sweeps | numerical (the start state): released at once from the straight start, a dense bundle springs into its curves at about 200 m/s^2 and piles up (research.md 8.4) |

**Accuracy against the CPU reference** (`validate_gpu.py`, `results/long_gpu/validation/summary.json`; research.md 8.5).
The 14-fibre long scene of the section above (the arm coupled, 11 s), against the CPU engine (full Newton) with the same
substeps, the solution the GPU sweeps converge to. Largest distance of a fibre tip from the reference's over the run (the
tips move up to 137 mm), RMS clamp-force difference relative to the hair's weight:

| GPU, 16 substeps x | 1 sweep (default) | 2 | 3 | 4 | 8 | CPU 1 ms against CPU 16 substeps |
|---|---|---|---|---|---|---|
| tip, largest [mm] | 0.027 | 0.020 | 0.011 | 0.006 | 0.0007 | 2.6 |
| clamp force RMS | 0.007 % | 0.004 % | 0.002 % | 0.001 % | 0.0001 % | 1.0 % |

Without contact: 0.5 um (16 x 1). Contacts per step: 5.7 mean, 14 at most, as the reference. Energy within 7e-11 J of
the reference (largest kinetic energy 9e-7 J). The residual itself (every force term) agrees with the reference's to
float32 round-off (1.6e-7 of its largest term). Numerical dissipation (section 6's balance): 0.05 % (swing) and 0.32 %
(settle) of the dissipation with 16 x 1, as the CPU at 16 substeps; 0.50 % and 2.15 % at the CPU's 1 ms: the air damps
the hair, the GPU sweeps add none measurable. The Miller et al. and drag checks of `validate.py` test the model (static
equilibria, one falling fibre), which the GPU path shares with the reference; they were not repeated on the GPU (the
residual check covers the model's terms).

Convergence limit (research.md 8.4): under block Jacobi over the fibres, sticking friction between touching fibres
(stiff against a node's inertia) converges slowly; at violent contact onsets (fibres released from straight and
colliding at speed, a unit test) the residual stalls near 1e-7 N whatever the sweeps, where the reference needs tens of
Newton iterations with a line search. In the scenes this stays small (the table above); a step whose residual exceeds
1e-6 N is repeated with more sweeps and substeps.

**Speed** (physics only, `run_timed.py --hair long --engine gpu --fibres N`, one run at a time, each started on the idle
machine: load 0.39 to 0.49, GPU idle (0 %, no compute process), RTX 5070 Ti, 2026-11-25; `results/long_gpu/timing_N.json`,
`timing.json` = the 100-fibre run). The whole scene with the arm, 16 x 1:

| fibres | 14 | 50 | 100 (default) | 150 | 200 | 300 | 500 |
|---|---|---|---|---|---|---|---|
| real-time factor | 1.41x | 1.29x | **1.04x** | 0.89x | 0.75x | 0.44x | 0.22x |
| touching edge pairs, mean / max | 14 / 34 | 61 / 110 | 193 / 299 | 340 / 545 | 517 / 758 | 891 / 1299 | 1988 / 2722 |
| steps repeated (more sweeps; pre-roll included) | 2 | 25 | 73 | 99 | 178 | 786 | 874 |

(The CPU engine: 14 fibres at 1.21x, 32 at 0.25x.) The cost of a sweep is the latency of one thread block per fibre
(about 20 us), the same for 1 to about 280 fibres (resident together on the GPU's 70 multiprocessors); above that the
fibres need several waves and the contacts (about 4 touching pairs per fibre at 500) add their own work and more
repeated steps. 1000 fibres were not timed (by this trend about 0.1x).

**Default run and video** (`results/long_gpu/summary.json`, 100 fibres): hair weight 1.402 mN, mean vertical force on
the clamp 1.382 mN over the run (swing included); touching edge pairs 175 on average, 303 at most; largest overlap
6.5 um; end-of-step residual median 3.2e-10 N, 99th percentile 8.2e-7 N; 81 steps repeated with more sweeps (pre-roll
included); joints within Franka's limits (largest fractions: position 0.85, velocity 0.34, acceleration 0.77). Videos
`video_clean.mp4`, `video_detailed.mp4`, `video_closeup_clean.mp4`, `video_closeup_detailed.mp4` (1x, the same pipeline
and heatmap as the long variant): strands drawn 0.3 mm thick (close-up 0.16 mm; true 55 to 85 um). The close-up (4 to
8 s: the last swings, the stop and the free sway) looks down from the side opposite the arm's links, so the clamp and the
whole tress are in the frame and the arm does not cover them (the long variant's close-up had the arm in front and the
clamp above the frame). The panel names the solver (GPU, 16 substeps, 1 sweep), the fibres, the strand widths and the
speed of record (1.04x, physics only, load and GPU state at its start).

Limits, besides those of the long variant: a fixed number of sweeps is a truncated iteration (errors above); the
default substep (1/16 ms) is not the reference's 1 ms (its dissipation is smaller); float32 forces (relative
round-off 1e-7); contact force summation order (atomics) may differ between runs (round-off); every fibre must have the
same number of edges (at most 63).

## Validation (`validate.py`, results in `results/validation/`)

Against J. T. Miller, A. Lazarus, B. Audoly, P. M. Reis, "Shapes of a suspended curly hair", PRL 112, 068103 (2014): a rod with
natural curvature kappa_n clamped at the top and hanging under its weight, w_bar = w / (EI kappa_n^3), L_bar = kappa_n L.

1. **Planar-to-3D threshold.** For long rods the planar hook loses stability out of its plane below w_bar_c = 0.2391 (their
   linear stability analysis, nu = 0.5). Here: Miller's elastomer rod (r 1.55 mm, E 1290 kPa, nu 0.5, 1200 kg/m^3),
   kappa_n = 50 1/m, L_bar = 20, 160 edges; w_bar varied through gravity; at each w_bar the planar equilibrium and the smallest
   eigenvalue of the out-of-plane block of the DER Hessian. Onset **w_bar_c = 0.2397** (0.24 % from 0.2391).
2. **Localized helix** (their Fig. 4 case, L_bar = 19.8, w_bar = 0.12). The 3D equilibrium (relaxed from the perturbed planar
   one) is a helix at the free end below a straight part. Transition (the rod within 1.5 deg of the vertical above it): DER
   s_bar = 15.63; their inner-layer theory (Hastings-McLeod solution of Painleve II, computed in the script) 15.83 (1.3 %); their
   cruder local-helix estimate 1 / (w_bar C_bar) = 12.5. RMS difference of the tilt angle beta(s) against the inner-layer solution
   inside the layer: 2.7 deg.
3. **The same case with the hair fibre of the example** (70 um, E 3.5 GPa, G 1.0 GPa, real gravity: kappa_n = 46 1/m,
   L = 0.43 m, C_bar = GJ / EI = 0.571): transition s_bar = 17.42 against 17.62 from the inner-layer theory (1.1 %), RMS of beta
   1.6 deg. The theory is scale free; this checks the hair's own stiffness ratio and the very stiff stretching of a 70 um fibre.
4. **Drag.** A horizontal 20 mm hair falling in still air reaches 0.4334 m/s, the speed where the Sucker-Brauer drag equals the
   weight (0.4334 m/s, Re 2.0). The drag correlation against Lamb's Oseen solution at low Re: 7 % apart at Re 0.05, 3 % at 0.1.
5. Cantilever, Greenhill and the energy check of the integrator: `examples/thread/README.md`.

## Physical against numerical damping (`dissipation_study.py`, `results/dissipation/`)

Implicit Euler dissipates energy by itself (the integrator check of `examples/thread`: 9.5 % of the released energy of a
whipping thread without air in 0.5 s at 1 ms). Whether the tress's settling is set by the air or by the integrator was measured
in the scene: hair stepped at dt = 1, 0.5 and 0.25 ms (arm at 1 ms, root poses interpolated), every arm period books the hair's
energy (kinetic, gravitational, elastic) and the work of the air drag, of the fibre-fibre contact (normal and friction) and of
the clamp; the remainder `W_total - dE` is the integrator's dissipation.

| variant, dt | swing (2.5 to 5.83 s): drag / friction / numerical | settle (5.83 to 9.5 s): drag / numerical | kinetic energy decay rate in the settle | lateral root force RMS, swing |
|---|---|---|---|---|
| straight, 1 ms | 4.342e-5 / 0 / 2.1e-7 J (0.5 %) | 6.93e-9 / 6.4e-11 J (0.9 %) | 5.21 1/s | 6.76e-5 N |
| straight, 0.5 ms | 4.351e-5 / 0 / 1.1e-7 J (0.2 %) | 7.01e-9 / 3.3e-11 J (0.5 %) | 5.18 1/s | 6.80e-5 N |
| straight, 0.25 ms | 4.355e-5 / 0 / 5.6e-8 J (0.1 %) | 7.06e-9 / 1.6e-11 J (0.2 %) | 5.16 1/s | 6.80e-5 N |
| curly, 1 ms | 2.892e-5 / 6.3e-11 / 1.05e-7 J (0.4 %) | 1.49e-9 / 5.2e-11 J (3.4 %) | 4.44 1/s | 4.46e-5 N |
| curly, 0.5 ms | 2.898e-5 / 6.6e-11 / 5.5e-8 J (0.2 %) | 1.54e-9 / 2.7e-11 J (1.7 %) | 4.36 1/s | 4.45e-5 N |
| curly, 0.25 ms | 2.901e-5 / 6.9e-11 / 2.9e-8 J (0.1 %) | 1.56e-9 / 1.4e-11 J (0.9 %) | 4.31 1/s | 4.45e-5 N |

The numerical share halves with dt and is at most 3.4 % of the dissipation at the default 1 ms (curly, settle); the decay
rate of the kinetic energy changes by 1 % (straight) and 3 % (curly) from 1 ms to 0.25 ms. The straight tress's sideways tip
amplitude relative to the clamp in successive half seconds of the settle is 2.17, 0.29, 0.038, 0.008 mm at 1 ms against 2.16,
0.30, 0.039, 0.008 mm at 0.25 ms (the curly tips hang 2.66 mm off the clamp's centre at rest, a static offset of the helices).
The hair is damped by the air; implicit Euler is kept as the default. The mean vertical root force in the settle is 0.2355 and
0.1174 mN (weights 0.2355 and 0.1178 mN), the same at every dt.

## Default runs (`results/<variant>/summary.json`)

* Straight (32 fibres): the clamp carries the hair's weight (mean vertical force 0.2336 mN over the whole run incl. the swing,
  weight 0.2355 mN); largest force on the clamp 0.29 mN during the swing; no fibre-fibre contact (the fibres hang parallel,
  about 2 mm apart, and stay apart); Newton 1.2 iterations per step on average, at most 2.
* Curly (16 fibres): the curls touch during the swing (up to 24 edge pairs, 0.7 on average over the run), largest overlap
  0.12 um; mean vertical clamp force 0.1184 mN against the weight 0.1178 mN; Newton 1.2 iterations on average, at most 6.
* The joint reference and the measured joints stay within Franka's limits (largest fractions: position 0.84, velocity 0.32,
  acceleration 0.43, jerk 0.007).

Scene (11 s): hold (1 s), lift 0.10 m (to 2.5 s), swing sideways (6 cm amplitude at 1.2 Hz, four periods under a smooth
envelope, to 5.8 s), hold still while the hair settles (to 9.5 s), lower 5 cm.

## Video

`video_clean.mp4` / `video_detailed.mp4`: fixed camera, 1x; `video_closeup_*`: fixed close camera on the tress from 3.0 to 6.0 s
(the swing), the fibres' nodes drawn as dark rings (their mesh lines). Colour of each fibre: bending strain relative to its
natural shape, `r |kappa - kappa_bar|`, white at zero, #FF0000 at the 99th percentile of the run (value in the panel's colour
bar); white to red follows the project's deformation colouring, not the colour of hair. Fibres are drawn 0.3 mm thick
(0.15 mm in the close-up; true 70 um, under one pixel); the centrelines are the simulated ones. The speed row reads
`results/<variant>/timing.json` of `run_timed.py` ("not measured yet" without it).

## Limits

* 32 or 16 fibres instead of about 2000 (see above). The fibres are identical (no spread of diameter, curl or length) and the
  curls are in phase.
* Air: each fibre sees the drag of an isolated cylinder in still air. In a real tress the fibres shield each other, so the drag
  of the tress is overestimated; the air moved by the hair is not modelled.
* No material damping or plasticity of keratin, no humidity dependence (the moduli are for about 65 % RH), no cohesion or
  static charge between fibres.
* Hair-on-hair friction is an assumption (0.2) and regularised (creep of order nu (F_t / mu F_n)); no directional (cuticle)
  friction.
* No contact of the hair with the arm, the fingers or the table (the scene keeps them apart). Contact of a fibre with itself is
  in the engine (edges more than one apart), counted together with the fibre-fibre pairs.
* The clamp is a rigid payload (no slip in the pads, justified by the 30 N friction capacity against loads below 0.4 N).
* Real time: 1.70x straight, 1.96x curly (11.0 s simulated in 6.5 s and 5.6 s of physics, `run_timed.py` alone on the idle
  machine, load 0.30 and 0.29 at the start, 2026-11-21; `results/<variant>/timing.json`).
