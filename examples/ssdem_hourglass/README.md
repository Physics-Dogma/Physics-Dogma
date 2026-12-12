# Panda flips an hourglass

Run from the Robotics_simulator root in the simulator environment with NVIDIA Warp and FFmpeg installed.

```sh
python examples/ssdem_hourglass/run.py --video
```

The default case uses 3,468 spheres of diameter 2.4 mm. For a lighter run use `--particles 1600`. The executable saves full particle positions and Panda joint poses at 50 Hz in `results/robot_flip_<count>/states/`. The simulator renderer produces `video_clean.mp4` and `video_detailed.mp4`. Use `--render-only` to redraw saved states.

The Panda starts holding a side handle. Joint 7 follows a smooth 180° turn over 2.40 s, with a maximum commanded speed of 2.45 rad/s. The grip is a rigid attachment. The solver includes moving-wall velocity, world gravity, grain spin, damped normal springs and tangential contact history with a Coulomb limit. Material coefficients are illustrative. No grain path or outlet flux is prescribed. Gripper force, slip at the handle and arm torque are outside this example.

The contact solver lives in [src/ssdem/warp_hourglass.py](../../src/ssdem/warp_hourglass.py). Warp launches its kernels on the NVIDIA GPU. No hand-written CUDA solver is invoked by the robot example. The vessel is 136 mm tall with a 13 mm neck. The simulator draws a transparent glass wall with rounded shoulders, thin end caps and a side handle attached at the neck. The sealed inner profile defines grain contact.

The run ends after all sphere surfaces have cleared the neck into the opposite chamber for 0.30 s. `flow.csv` logs the transferred count every 20 ms. `summary.json` reports the simulated duration divided by synchronization-inclusive elapsed time for the Warp physics steps. Timing excludes code generation, graph capture, offline Panda kinematics, snapshots and rendering. Set `--substeps 280 --out <directory>` for a half-step check.

# Legacy stationary hourglass
A 136 mm tall axisymmetric vessel with a 13 mm diameter throat drains 2.4 mm dry spheres under gravity. The recorded positions drive the video. There is no scripted discharge or fitted outlet rate. The sloping glass is a surface of revolution with cylindrical caps and neck, evaluated directly in the CUDA contact kernel. Particle pairs have the original SSDEM tangential history, normal damping, Coulomb friction, and spin. The density (2500 kg/m³), stiffness and friction are illustrative. This is coarse spherical media, not calibrated sand or an accurate timekeeping device.

From the simulator root, run `python examples/ssdem_hourglass/stationary_cuda.py --video` or add `--preset speed`. The build needs nvcc and a C++17 host compiler. Set CUDACXX and CUDAHOSTCXX if needed. Rendering uses NumPy, OpenCV and FFmpeg. Initial packing uses seed 42. All times exclude initialization, state transfer for video, rendering and encoding. Each timed 20 ms block ends with CUDA synchronization. The active period ends when all sphere tops have cleared the lower edge of the neck. A further 0.40 s tests whether grains stay below. Video holds at the beginning and end do not count toward RTF.

| Preset | Grains | Step (µs) | Active RTF | Overall RTF | Time until empty | Half-step time until empty |
|---|---:|---:|---:|---:|---:|---:|
| [Standard film](results/standard_run1/hourglass.mp4) | 3,468 | 156.25 | 2.70 | 2.75 | 1.88 s | 2.00 s |
| [Speed film](results/speed132_run1/hourglass.mp4) | 1,600 | 151.52 | 3.07 | 3.12 | 0.94 s | 0.96 s |

RTFs are medians of three full runs on an RTX 5070 Ti. Both selected presets use two CUDA threads per sphere and ID-sorted buffered neighbor lists. Peak overlap was about 9% of grain diameter. Some faster trial settings exceeded the 10% overlap criterion. The [timing log](results/timings.csv) includes them. See each run's frames.csv for time, count below the neck and solver time per block.
