# Orthotropic cloth pull-out with finite differences and shell SPH

The trial compares alternative spatial discretizations on the same force-controlled two-pad rig as `../pullout.py`. These are experimental solvers. They do not change the paper's default cloth simulation.

| Case | Dimensions | Points | Pull edge |
|---|---|---:|---|
| coupon | 20 × 40 mm | 5 × 9 | entire edge 40 mm from the short end |
| sheet | 250 × 250 mm | 61 × 61 | entire edge 250 mm from the short end |

Both pads retain 50 g inertia and the reference pad geometry, initial separation, 0.5 mm cloth collision radius and regularized elliptic friction cone (μ = 0.5). The command rises to 30 N per pad in 40 ms. The far edge starts accelerating after 80 ms and reaches 60 mm/s in 20 ms. The pad can move freely along its normal. Gravity, air drag and cloth–cloth contact are disabled for this symmetric pull in all three methods. The sheet trial is an in-plane pull-out of the whole handkerchief. It does not execute a robot fold. The 61 × 61 dots span a much larger physical specimen than the 45-point coupon.

## Internal forces

Both methods use the same orthotropic StVK membrane law and the same measured bending rigidity as the reference. The Green strains use the current 3D positions. Material parameters are read directly from `src/cloth/params.py`. The quadratic flat-reference bending energy uses the material Laplacian at interior samples with free edges, as in the reference's isometric bending approximation. Nodal masses and the free-edge motion match the FEM run.

* FD takes one-sided differences in each available material direction and averages the energy of the available quadrant stencils at each point. Second central differences give the bending operator.
* SPH samples the membrane at material particles. The reference-coordinate Wendland C2 gradient has compact support of 2.1 grid spacings and a first-moment correction, including at the boundary. The bending operator uses a kernel-weighted quadratic fit over the same material neighbors. There is no fitted stiffness, artificial tensile stabilization, volumetric particle lattice or through-thickness director. A particle's original neighbors stay fixed. The membrane and bending require no triangles. All methods retain the original triangles for the *collision surface* so the pad contact discretization is unchanged.
* The step uses the reference linearly implicit update at 1 ms. The solver metric includes the positive part of geometric stress. `operators.py` uses the same FP64 Warp kernel for FD/SPH membrane forces and tangent blocks on CPU and GPU. In the GPU path the large linear systems are solved by cuDSS. Detection, row construction, bending-matrix operations, sparse packing, and some contact work remain on the CPU. These measurements include host–device transfers. They are not timings for a fully GPU-resident implementation.
* The full-sheet solve eliminates the coordinates off the active pad support from the Newton problem, then recovers their accelerations. This uses the full global cloth response, including inertia. CHOLMOD on CPU and cuDSS on GPU solve for the free acceleration and the response to unit trace forces. A dense contact solve updates an elliptic Coulomb cone with the same residual and compliance as the original rig. It does not prescribe how the 30 N load is distributed across the cloth.

## Reproduction

Use Python 3.11 in the simulator environment with NumPy, SciPy, Warp, Matplotlib, CVXOPT with CHOLMOD, and nvmath-python with cuDSS. On the benchmark workstation all dependencies are in `~/.local/share/venvs/can-cudss/bin/python`. From this folder:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python check.py
for case in coupon sheet; do
  python run.py fem cpu "$case"
  for method in fd sph; do
    for backend in cpu gpu; do python run.py "$method" "$backend" "$case"; done
  done
done
python report.py
```

Outputs are in [results/shell_pullout](../results/shell_pullout). Default runs cover 240 ms and 9.03 mm of edge travel. Additional `--tag _extended --steps 650 --until-slip` sheet runs continue until the marker has traveled 4.5 mm and gross slip has occurred or the time limit is reached. SPH coupon extensions stop by 320 ms. Extended runs are for event detection only.

The slip criterion uses compressive load on contacts at the friction limit, with 1% for local onset and 99% for gross sliding, sampled every millisecond after the start of pull. The applied tensile force is reconstructed from the momentum balance at the driven edge. The marker reports tangential cloth motion relative to the pad. It averages the node row under the center 20 mm of the pads (5 mm along the coupon, nearest row at 4.17 mm on the handkerchief). RTF in the comparison uses 0.240 s divided by complete time-stepping-loop wall time, including both pads, contact detection and solve, integration, marker and reaction diagnostics and synchronization. Each primary timing is one run, no rendering/JIT/file output. Raw timings for the physics step alone are also recorded.

The affine extension/shear test uses the continuum energy directly. A separate cylindrical bend with radius 120 mm checks the curvature energy over the integration area. The extra alternating-displacement test exposes sensitivity to unresolved short wavelengths. The unstabilized SPH energy for that small-amplitude checkerboard mode is about 6.6% of the FD value on the coupon and 0.92% on the handkerchief. Neither coefficient was tuned to the pull-out results. This diagnostic alone does not establish the source of any slip error.

[Raw curves, timings and peak CPU/GPU differences](../results/shell_pullout/comparison.json) · [Force and marker curves](../results/shell_pullout/pullout.png) · [Patch checks](../results/shell_pullout/patch_checks.json)

The 99% threshold is an instantaneous force-based indicator. It can miss a moving cloth marker when the load is redistributed. The sheet FEM and FD runs also show a drop in both normal reactions at the event, despite the commanded 30 N per pad. For this reason the output separately records normal reactions at the event, the highest tensile force up to that point, and the first time the marker travels at least 4.5 mm. A missing friction event does not imply that the cloth remained stationary.
