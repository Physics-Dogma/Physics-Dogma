# bluevua: RO purifier fills its carafe

`python examples/b_bluevua/bluevua.py [--video]` writes `results/fill_5mm/` (summary.json, volumes.png, and with `--video` states, clips, `video_clean.mp4`, `video_detailed.mp4`).
All runs at 1.7 L/min (the sections below up to 2026-10-31) were deleted on 2026-10-31 after the flow changed to 1700 ml per 330 s; their numbers stay here as the record. Regenerate the current-code ones with `bluevua.py --flow 1.7 [--dx ...] [--smagorinsky 0.1] --video`.

## The falling stream (2026-10-31)

Design now: the water leaves the nozzle tip (8 mm bore, v0 = Q / area = 0.564 m/s) as an analytic ballistic stream,
v(z) = sqrt(v0^2 + 2 g (z_tip - z)), d = d0 sqrt(v0 / v), straight on the axis, drawn as a smooth tapered tube from the tip to the
current surface (front and tail fall freely when the pump starts and stops). It carries exactly Q (the existing line transit
delay, plus the free fall time to the lattice nozzle). The carafe LBM lattice is only the pool plus a gap of 15 to 40 mm above it;
its top wall layer holds a one-cell source port, the "virtual nozzle" (v_in = Q / dx^2 = 1.13 m/s at 5 mm). The engine's ports
are fixed wall cells (set_ports needs solid cells, up to 4 ports, no moving), so the window is rebuilt higher when the water is
closer than 15 mm to its top (6 times in the 60 s run, fields and fill copied, the volume difference spread over the top cells of
the pool: residual 0 ml in the log). No engine file was touched.

Momentum flux of the lattice nozzle over the ballistic one at the same height (rho Q v): 0.56 with the nozzle 40 mm over the empty
floor (ballistic 2.0 m/s), 1.10 with the water at the MAX line (0.92 m/s). A one-cell nozzle cannot be narrower, so the early impact
is weaker than the real one (confirmed numbers; the effect on the pool is not quantified).

Results of the 60 s default (5 mm, Warp, GPU shared with other users: 74 to 98 % busy during the runs), before -> after:
carafe final 1702.1 -> 1698.8 ml, level rise 3.036 -> 3.026 mm/s (expected 2.981), source volume error -1.7e-8 -> -1.2e-5,
total mass change max 0.94 -> 0.72 %, volume difference to the old run at most 1.16 % of the final volume (t = 35 s), level difference
at most 4.8 mm (2.6 %, surface waves; the rates agree within 0.4 %). Real-time factor, physics alone 1.22 -> 1.16, with rendering
0.75 -> 0.73 (the tank lattice dominates the cost; not a clean timing).
Looked at: closeups at 7.5, 9, 20, 40, 60, 68 s (script outside the repo): the tube is straight on the axis from the nozzle to the water at all times.
Not done: no clean comparison of the splash with the old run, only the stream was changed; the pool surface still looks lumpy in the render.

## Diagnosis: why a thin stream spreads in the free-surface LBM (uniform lattice, scripts/lbm_amr/jet_diag.py, jet_symmetry.py)

Confirmed by measurement (carafe lattice alone, 10 mm hole at 0.36 m/s, 2 mm cells, mean over t = 0.2 to 0.55 s):

* The area metric of `jet_probe.py` (cells with f > 0.01) counts interface cells fully: it is about 2x the fill-weighted area
  (248 vs 127 mm2 at 5 mm below the exit, 166 vs 103 at 10, 98 vs 77 at 20 mm below). The weighted area is still above continuity
  (59, 50, 39 mm2), so the stream is wider and slower than free fall (mean liquid speed 0.26, 0.35, 0.53 m/s against 0.48, 0.57, 0.72) in
  the first 20 mm, closer to it by 80 mm (1.13 against 1.3). The jet is built from interface cells: 1 to 8 full liquid cells per layer
  against 25 to 65 interface cells.
* Symmetry: a perfectly centred stream (odd lattice, axis through a cell centre) stays mirror symmetric to exactly 0 until the first
  liquid leaves the plug tube (27 ms on Warp, 44 ms on the C++ engine), then differs at the 1e-6 level in the interface cells of the
  exit layers and grows to O(1) within about 10 ms (Warp: 1e-4 at 31 ms, 0.15 at 37 ms, 0.4 at 42 ms). The drift directions are random
  in sign. So the drift is round-off seeded and amplified by the thin stream, not a systematic processing-order bias (both
  backends keep symmetry until the first conversions of the exit cells; they differ in when round-off first appears).
* The exit: after the plug tube the u_z profile along the axis row is erratic (e.g. -0.26, -0.45, -0.43 m/s, +0.10 in neighbours; an
  upward value occurs), the layer 3 mm above the exit is only partly full after the first 40 ms (6 to 13 of 21 cells full) and the
  flux through it jumps to 4x Q once.
* Fragments: 2.6 g of 15.6 g injected in 0.55 s (17 %) is in flight as droplets.
Not established: which rule (interface conversion thresholds, gas-side reconstruction, droplet detachment) seeds the first
amplification; I did not edit the engine and found no single bug. The hypothesis "no surface tension, interface-cell stream of one to three
cells" is consistent with the data but not tested. The pour scene of `examples/fluid` also has a falling stream: likely the same
interface-cell inflation for thin parts, not measured here.

## Dark block in the water (2026-10-31)

A dark block showed in the carafe water. It was a foot of the purifier (`purifier_feet`), not a solid cell (0 solid cells in the pool at 25 and
40 s; the block is also in the run before the ballistic stream). Cause: the water samples the colour picture behind it, shifted by the
refraction, and that picture contained the feet (seen through the X-ray housing and under the base edge). Fix in the drawing only
(`purifier_scene.py`): the feet are drawn after the water, depth-tested against it (opacity 0.999), so they are not in the picture the water refracts
and stay hidden behind it but visible outside; an opaque bottom plate of the housing (2.5 mm, over the feet) hides them from above.
First try, the plate alone, left a small dark streak. Checked at 25, 45, 62 s crops: block gone, nothing else changed. The earlier run was
`results/fill_5mm_ballistic_v1/` (deleted). Physics unchanged; the rerun differs only by GPU atomic round-off (final 1698.4 ml, level rise 3.016 mm/s).
The rerun's real-time factor was lower (physics 0.87x, with rendering 0.59x) because the GPU was loaded by other jobs, not because of this change.

## Damping and lattice spacing (2026-10-31)

Smagorinsky constant raised from 0.1 to 0.15 (default of `bluevua.py`, `--smagorinsky`): with 0.1 the surface was rough and splashy.
All runs: whole 70 s, Warp on an idle GPU (no other process on it), physics alone; results of 0.1 were in `results/fill_*mm_smag0.1/` (deleted).
The 0.1 timings of 5 mm and 2 mm are from headless reruns on the idle GPU (the stored 0.1 folders of 5 and 2 mm were timed under load).

| lattice | Smagorinsky | real-time factor | carafe at the end [ml] | level rise [mm/s] (expected 2.981) | level rms about the fit [mm] | drops in flight, mean [g] | velocity-clamped cell updates |
|---|---|---|---|---|---|---|---|
| 5 mm | 0.1 / 0.15 | 2.35 / 2.53 | 1698.4 / 1697.1 | 3.016 / 3.020 | 0.71 / 0.45 | 0.21 / 0.06 | 3629 / 0 |
| 4 mm | 0.1 / 0.15 | 1.73 / 1.91 | 1694.1 / 1694.6 | 2.967 / 2.973 | 0.60 / 0.45 | 0.09 / 0.02 | 33733 / 11 |
| 3 mm | 0.1 / 0.15 | 0.90 / 1.09 | 1697.9 / 1695.5 | 2.998 / 2.994 | 1.46 / 0.95 | 0.11 / 0.02 | 60199 / 1379 |
| 2 mm | 0.1 / 0.15 | 0.28 / 0.33 | 1695.1 / 1694.6 | 2.955 / 2.970 | 1.00 / 0.87 | 0.08 / 0.03 | 208913 / 2082 |

Volumes and level rates do not change with the constant (within 0.2 %); the surface is calmer and the drops fewer. Virtual nozzle:
one cell at 5 and 4 mm (1.13 and 1.77 m/s), five cells at 3 and 2 mm (0.63 and 1.42 m/s); the cell count is chosen so the inflow
speed is closest to the ballistic speed at mid fill (`fill_2mm_one_cell_nozzle/`, deleted, was the earlier 2 mm run with one cell, 7.1 m/s).

## Flow 1700 ml per 330 s (2026-10-31)

Default flow changed from 1.7 L/min to 1700 ml in 330 s (0.309 L/min): nozzle speed 0.102 m/s, level rise 0.542 mm/s, line transit
20.6 s (was 3.75 s), whole run 357 s. Warp, idle GPU (checked at the start only), Smagorinsky 0.15, physics alone:

| dx | real time factor | carafe at the end [ml] | level rise [mm/s] (expected 0.542) | total volume change max |
|---|---|---|---|---|
| 5 mm | 2.66 | 1700.9 | 0.551 | 0.82 % |
| 4 mm | 2.02 | 1697.4 | 0.542 | 0.70 % |
| 3 mm | 1.24 | 1695.0 | 0.544 | 0.62 % |
| 2 mm | 0.45 | 1694.4 | 0.540 | 0.60 % |

Faster per simulated second than at 1.7 L/min (2.53, 1.91, 1.09, 0.33); the cause was not checked. The rebuild test in
`tests/test_bluevua.py` keeps 1.7 L/min so that it reaches the first rebuild within 25 s of flow.

## Two videos from saved states (2026-11-02)

The titled `video.mp4` is replaced by `video_clean.mp4` (simulator view only, no text) and `video_detailed.mp4` (same frames plus the status panel on the
left: what is simulated, phase, time, flow, carafe and tank, model, backend, playback rate, simulation speed). Three steps: (1) the run saves both
lattices, the arm, the line and the droplets of every control step (24 per second, real time) to `results/<case>/states/` (99 MB for `fill_3mm`);
(2) `bluevua_clips.py` draws `clips/main_clean.mp4` and `clips/main_detailed.mp4` from the states, no physics; (3) both videos are cut from the clips
(one cut each, fixed camera, no deformable solid so no heatmap or close-up).

```bash
python examples/b_bluevua/bluevua.py --dx 0.003 --video                 # steps 1 to 3, results/fill_3mm
python examples/b_bluevua/bluevua_clips.py [--case fill_3mm] [--assemble-only]   # steps 2 and 3 from the saved states
```

`fill_3mm` run of 2026-11-02 (356.6 s simulated, 8559 frames, 356.62 s of video each): physics alone while a lattice runs 0.81x real time, with drawing
0.33x (drawing 75 ms per frame). Machine loaded: load average 24.5 on 16 CPUs and the GPU 55 % busy from other users' jobs before the run, so these are
lower than the 1.24x of the idle-GPU run above. The old `results/fill_3mm/video.mp4` was removed.

## 2026-11-12, speed

Default (`fill_5mm`, two 5 mm lattices, Warp) was already faster than real time on an idle GPU (2.66 in the 2026-10-31 table); the saved
`fill_3mm` run at 0.81 had a loaded GPU (load average 24.5, GPU 55 % busy by other jobs). Nothing in `bluevua.py` changed. The Warp engine
changes of 2026-11-12 (`src/lbm/warp_engine.py`: droplets in parallel with their side effects in creation order, the box grid for many
obstacle boxes, no launch of the gap-model kernels without gap pockets; description and checks in `examples/fluid/README.md`, section
"2026-11-12, speed") apply here too. Check: the whole default run with the old engine module (`warp_engine.py.bak_2026-11-12`) and with the
new one gives identical `summary.json` and `log.npz` (all fields except the wall-time column `diag_s`; carafe at the end 1703.15 ml, level
rise 0.552 mm/s against 0.542 expected). Physics alone, 1 warm-up + 3 repeats, median (2026-11-12 07:40 to 08:01, GPU idle apart from these
runs; CPU load average 5.8 to 1.0 falling, from another agent's jobs): **before 2.351, after 2.413** times real time. No physics change, no
new video. The 3 mm lattice was not re-timed (1.24 on an idle GPU on 2026-10-31).

## Dynamic-arm video rendered (2026-11-16, round r)

`results/fill_3mm_dyn1116/`: step 1 `bluevua.py --dx 0.003 --arm dynamic --states --out ...` (the scene of the round-m idle timing; carafe
1694.75 ml at the end, as round l; 8559 states, 100.5 MB), steps 2 and 3 `bluevua_clips.py --case fill_3mm_dyn1116`: `video_clean.mp4`,
`video_detailed.mp4` (1920 x 1080, 8559 frames at 24 fps, 356.6 s at 1x). The panel's simulation speed is the physics-only RTF of the
separate idle timing run `results/timing_1116m/runs/purifier_dyn_1` (1.127x) from `panel_speed.json` (`src/utils/machine_state.load_speed`,
read in `_material_clips.render_clips`), with that run's machine state. Panel text changes (backups `.bak_2026-11-16r`): the "Simulated"
note names the torque-controlled Panda for a `--arm dynamic` run (it said "rigid Franka Panda"); `_material_clips.speed_rows` says
"shared" only when another GPU process was there at the start (it said it always). Candidate Fig. 1 tile:
`results/fig1_dyn1116/teaser_purifier.png` (frame 7200, t = 300.0 s, the same crop as the paper's tile).
