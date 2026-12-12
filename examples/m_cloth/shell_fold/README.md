# Robot folding a cotton handkerchief with GPU finite differences

This experiment runs the paper's complete 14.5 s robot task on its 25 cm square handkerchief, with 61 × 61 material points, 7,200 collision triangles and 1 ms robot and cloth steps. Both runs start from the paper's cached settled position at rest. They plan the same motion, close the fingers under the existing 30 N grasp controller, lift, carry, lay down, fold, release and withdraw. Arm positions and contact forces evolve dynamically. No material point is attached to a finger. Both runs use the original native pad, rail, table and cloth–cloth collisions and elliptic friction, with air drag and gravity. Neither run switches the self-repulsion approximation on.

The CPU baseline uses the default native FEM and sparse Cholesky. The FD run uses the strain energy, one-sided quadrant stencils, material coefficients and finite-difference bending operator of the pull-out experiment. The Warp kernel on the RTX GPU computes membrane forces and their implicit tangent at the current state. cuDSS on the same GPU factors and solves the free cloth and contact Newton systems, including the cloth response in the arm Schur complement. Symbolic analysis is reused while the sparse pattern stays fixed. Assembly of the coupled operator, gravity, drag, bending application, collision detection and the eight-coordinate robot Schur complement run on the CPU. The two wall times therefore compare complete implementations. They cannot isolate the effect of discretization from that of hardware.

Use the simulator's Python 3.11 environment with its native modules, Warp, CUDA 13, cuDSS and nanobind. The local build script copies the native solver source into an ignored, isolated build tree, applies the FD adapter there and builds the benchmark extension. It does not replace the installed simulator library. From the repository root on the benchmark workstation:

```sh
P="$HOME/.local/share/venvs/can-cudss/bin/python"
export LD_LIBRARY_PATH="$HOME/miniforge3/envs/compliant_finger/lib/python3.11/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
"$P" examples/m_cloth/shell_fold/build.py
"$P" examples/m_cloth/shell_fold/run.py fd
"$P" examples/m_cloth/shell_fold/run.py fem
"$P" examples/m_cloth/shell_fold/report.py
```

The timer includes every coupled physics and control step with data transfers, from the beginning to the end of the trajectory. It excludes scene planning, Warp compilation, rendering, snapshot writing and the material marker diagnostics. The large GPU linear systems return solutions to the host within each step. Both timings use the paper's simulation-time / physics-wall-time definition. The same 16 material vertices are tracked in each pad's tangential plane from 4.70 s through 12.60 s. Drift is displacement relative to the start of that interval, sampled every 10 ms.

The final shape is compared directly in the common table frame with corresponding material vertices. The layered fraction uses the paper's 4 mm spatial gap and 30 mm minimum rest separation. Footprint IoU uses the union of projected triangles at 0.25 mm/pixel. A separate edge/triangle test counts final surface crossings. Soft contact between collision shells is distinct from a crossing of the cloth midsurface.

[Run summary](../results/shell_fold/comparison.json) · [Final geometry and pad slip](../results/shell_fold/fold_comparison.png)
