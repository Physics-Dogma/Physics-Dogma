# Nonlinear Fin Ray cylinder grasp

This offline experiment uses the H20 geometry and discretization from the cylinder video. One root-clamped finger closes against a rigid cylinder of radius 20 mm in 29 quasi-static positions. The second finger is its mirror. The material is compressible neo-Hookean with a small-strain Young’s modulus of 50 MPa and Poisson ratio 0.40, taken from the video’s TPU-like model. The constitutive law is a test assumption for this finger.

## Models

- **Video linear** reproduces the clip’s precomputed transverse unit-load solve, unilateral contact optimization, and updates of the cylinder clearance on the displaced finger. The timing includes the displacement reconstruction at each grasp position.
- **Matched linear and full neo-Hookean** use the same mesh and frictionless radial penalty contact. The matched linear control isolates the effect of changing the material and kinematics. The video’s transverse hard-contact law and the benchmark’s radial penalty law differ.
- **CMS+POD** splits the finger into three connected components. Interface POD modes are extended into the interior with the static stiffness solve. Each component adds POD modes from the remaining fixed-interface deformation. All contact nodes are evaluated online.
- **CMS+POD with cubature** uses the same reduced basis. Positive empirical cubature weights fit the generalized internal forces and the initial reduced stiffness. Training uses full nonlinear grasps at cylinder centers of 67 and 75 mm. Every timing and accuracy comparison uses a held-out center of 71 mm. Both reduced models reconstruct all nodal displacements at every step.

## Reproduction

On the benchmark machine, run from this directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 \
  /home/jinu/miniforge3/envs/compliant_finger/bin/python benchmark.py
```

The script writes `results.json` and `comparison.png`. Timings start after compilation and warm-up. The full grasp includes approach before contact; separate contact-only statistics include the loaded steps. Offline training, common setup, basis construction and cubature fitting are recorded separately. Ground truth for reduction error is the full neo-Hookean FEM on the same mesh. No video rendering or robot control loop is included.
