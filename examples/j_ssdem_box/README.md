# Panda pours spheres from a box

The Panda starts with a filled box in its gripper. It tips the box through 135 degrees, empties the grains onto a shallow tray, and returns upright. The same wrist pose drives the five finite collision panels and the box geometry in the simulator renderer. The gripper holds a rigidly attached handle. This example prescribes the robot motion and does not model grasp failure or the reaction of the particles on the arm.

From the repository root in the simulator environment:

```sh
python examples/j_ssdem_box/ssdem_box.py --video
python examples/j_ssdem_box/ssdem_box.py --render-only
```

The default CUDA demonstration pours **3,468 spheres, 5 mm in diameter**, from a **90 × 90 × 65 mm** box. The wrist and handle follow the original 135-degree motion. The square packing starts with 17 × 17 spheres in 12 layers (5.175 mm pitch). This is the capacity of the tested arrangement. The GPU accumulates each sphere's contact forces with four threads and advances 170 steps per 20 ms. Five complete 4.2 s pours on the RTX 5070 Ti reached physics RTF 3.1111–3.1116, with every sphere reaching the tray each time. Rendering is excluded. The 10% and 90% discharge crossings were 1.26 and 1.74 s. Halving the time step gave 1.28 and 1.74 s and the same final count. See the [video](results/cuda_small_dense_3468_5mm_170sub/video_clean.mp4) and [measurements](results/cuda_small_dense_3468_5mm_170sub/capacity_study.csv).

### Earlier large-box 5 mm test

With `--packing fine --particles 1960` the simulator pours 1,960 spheres of diameter **5 mm**. The box and its motion match the earlier 13.6 mm box benchmark. The total solid volume decreases from 2.58 L to 0.128 L, so the box starts with a shallower fill. These are spherical grains with illustrative contact properties. They do not reproduce the elongated shape or calibrated friction of rice. Omit both flags for a headless run. Use `--particles N` and `--out PATH` for another fill level. The driver builds the [native example](pour.cpp) automatically with a C++17 compiler. Its [SSDEM engine](../../cpp/ssdem/ssdem.hpp) uses the C++ standard library on CPU and native CUDA kernels on GPU. The [clean](results/cuda_fine_1960_5mm_175sub/video_clean.mp4) and [detailed](results/cuda_fine_1960_5mm_175sub/video_detailed.mp4) recordings use the same saved trajectory and play at physical speed. The near walls are outlined to keep the interior visible.

Three complete runs with the 5 mm preset gave RTF 3.835–3.836 on an RTX 5070 Ti. Every sphere reached the tray in each run. Peak overlap was 0.253 mm (5.07% of diameter). The solver uses 175 steps per 20 ms. For this fill, normal stiffness scales as particle mass divided by radius squared, anchored at the original stiffness, and tangential stiffness is one third of normal stiffness. The [trial results](results/cuda_fine_1960_5mm_175sub/size_trials.csv) include unsuccessful step-size trials.

### Original 13.6 mm benchmark and physics

The open box has a 210 × 210 mm footprint and 150 mm interior height. Each solid sphere has a 6.8 mm radius and a density of 2000 kg/m³. Grain contacts use a compressive linear spring and dashpot, tangential displacement history, Coulomb friction (0.45), and rotational dynamics. The moving panels supply their local contact velocity. A cell grid builds a list of nearby grain pairs and rebuilds it when a grain moves half the list's extra distance. There is no cohesion or rolling resistance. The illustrative stiffness is set to particle mass times 6 million per second squared, with tangential stiffness one third of normal stiffness. Restitution and material properties have not been calibrated to a physical experiment.

### Particle count and timing

The earlier CPU speed study selected 1,268 grains. [Enlarged-box benchmark](benchmark_210mm.csv) lists the full-motion RTF, final counts and maximum overlap for each run. We screened fills up to 1,960 grains and repeated trials close to RTF 3. A fill qualified when at least three full runs all achieved RTF ≥ 3, all grains reached the tray, and maximum overlap stayed below the existing 10% of diameter limit. This is the largest qualifying count tested on this Ryzen 7 9700X, not a hardware-independent bound. The [previous 180 mm box measurements](benchmark.csv) remain available.

RTF is 4.2 s divided by native solver wall time, including updates of moving contact boundaries and excluding frame output, rendering and encoding. The 0.2 ms step, sphere properties, wrist trajectory and receiving tray are unchanged. The box center is 15 mm farther along the wrist axis so the gripper still holds the same handle. To repeat the near-boundary timing run:

```sh
python examples/j_ssdem_box/benchmark_pour.py 1246 1268 1274 1288 --repeat 5
```

### Native CUDA comparison

CUDA is the default for the paper example. Use `--backend cpu` for the CPU reference. Build the CUDA backend with a CUDA toolkit that supports your GPU. Set `CUDACXX` to the full path of `nvcc` if it is not on PATH. Set `CUDAHOSTCXX` if nvcc needs a particular host C++ compiler.

```sh
python examples/j_ssdem_box/ssdem_box.py --backend cuda --packing grid --particles 1960 --video --out examples/j_ssdem_box/results/cuda_grid_1960
python examples/j_ssdem_box/benchmark_pour.py 1268 1960 --backend cuda --repeat 3
```

CPU and CUDA use the same C++ scene generator, FP64 contact laws, spin, wrist trajectory and fixed time step. CUDA builds buffered neighbor lists on the device, rebuilds them when any center moves half the skin distance, and sorts candidates by particle ID. Each group of eight threads accumulates one sphere's forces and torques. Tangential history is retained for consecutive contacts. The benchmark includes kernel launches, device neighbor rebuilds and a device synchronization per frame. Both backends exclude state output, setup and rendering.

On a Ryzen 7 9700X and RTX 5070 Ti, the original grid at its full 1,960 spheres gave median physics RTF 1.60 on CPU and 5.62 on GPU. Both landed all 1,960. At 20 ms sampling intervals half the grains exited at 1.60 s on both and the last grain at 2.00 s on CPU and 2.02 s on CUDA. Across the trajectory the largest difference in number outside was 17 grains and the maximum center-of-mass separation was 9.3 mm. The CPU's peak overlap was 0.605 mm, the GPU's 1.204 mm. This test establishes agreement in discharge and capture at the stated time step; individual final positions differ.

The optional `--packing compact` fills up to 2,475 with closer center spacing at the same radius. The full compact arrangement passed three GPU runs at RTF 4.35. This is sensitive to initial arrangement and integration step. The full compact CPU run failed at 0.2 ms. At 0.1 ms CPU captured all spheres and GPU lost 38 and showed excessive penetration. The 2,025 and 2,250 compact fills and denser experimental `--packing hcp` tests also failed physical checks. These failures are retained in [the measurements](benchmark_cpu_cuda.csv). The existing tray contact law switches its side-plane forces by center height and can apply a large impulse to an outlying particle. Timing alone is insufficient for accepting these runs.

### Galton board

Run `python examples/j_ssdem_box/ssdem_box.py --galton --video`. The default board is 308 mm wide and 32 mm deep. The Panda pours 3,468 spheres of diameter 5 mm from a 90 × 90 × 65 mm box. Raising the inlet and pins by 50 mm gives the eleven collection bins a 121 mm lip. The 7 staggered rows use 28 mm horizontal spacing. A flared inlet guides grains between the clear faces. The 0.1 ms CUDA solve includes contacts with pins, guides, bin walls, the moving box and other grains.

The [balls-only film](results/cuda_small_dense_3468_5mm_200sub_galton_308x32mm/galton_balls.mp4) shows the throw and then the physical pile from the front. Its last 1.8 s holds the final view. The 4.2 s unextended recording is `video_clean.mp4` in the same directory. All 3,468 centers were inside the bins at the end. The [earlier 330 mm case](results/cuda_small_dense_3468_5mm_170sub_galton_48mm_wide) is retained separately.
