# drone_delivery

The PX4 x500 carries a soft parcel in a two-finger Fin Ray gripper to the Panda's table, the Panda grips it, the drone lets go and
climbs away. Models and settings are in the docstring of `drone_delivery.py`.

    python examples/k_drone_delivery/drone_delivery.py            # headless run, summary.md / forces.png in results/x500_parcel/
    python examples/k_drone_delivery/drone_delivery.py --video    # simulate once (states), render clips, assemble both videos
    python examples/k_drone_delivery/drone_clips.py               # clips and videos again from the saved states, no physics

## Videos (`results/x500_parcel/`)

* `video_clean.mp4`: the naive simulator view: fixed main camera, real time, no zoom, no close-up, no mesh lines, no text. The
  parcel and the Fin Ray fingers carry the face heatmap (white 0 to #FF0000 at the 99th percentile of the run, mean edge strain
  of a face), true scale.
* `video_detailed.mp4`: the same frames plus the status panel on the left (what is simulated, phase, time, forces, heatmap
  scales, playback rate, simulation speed).
* `video_closeup_clean.mp4` / `video_closeup_detailed.mp4`: the deformation close-up alone, real time (panel: "real time"): the
  camera zooms to the parcel (1 s), stays 2 s with the dark mesh lines while the drone lets go, zooms back (1 s). No slow motion.
* Pipeline: `states/` (every third control step, 33.3 frames per second of simulated time, plays in real time) then `clips/`
  (`main`, `closeup`, each clean and `_panel`) then the four videos (each clip alone). Backups of the earlier videos, where the
  close-up was cut into the main video: `video_*_old_realtime_zoom.mp4`.
* Order: fly in and hover, the Panda reaches and grips; once the grip force has settled (hold of `hold_s` = 1.4 s, a real hold
  in the simulation) the drone lets go and climbs away. The close-up video covers the hold and the release.
* The rotors are drawn at most 15 rad/s (`DRAW_SPIN`): faster rotors alias at 33 frames per second and their shadows flicker.
* The video plots (forces, rotor speed, altitude) are `forces.png`, not in the videos.

## Speed

The physics is slower than real time (reduced parcel model, NumPy flight and coupling loop): about 0.4 to 0.7 times real time,
physics alone, on a machine that was loaded (load average 13 to 22 on 16 CPUs, GPU shared with other jobs). Drawing the clips
adds about 11 s for the 20 s main clip. This does not meet the real-time rule of the project yet; it needs a faster coupling loop.

## Log

* 2026-11-02: two videos (clean, detailed) on the states/clips/assembly pipeline; no cut or viewpoint jump (smooth zoom through the
  hold); face heatmap on the parcel and fingers; `hold_s` hold added before the release, release phase 2.6 s; rotor drawing speed
  limited to 15 rad/s. Run: physics 0.42 times real time with the machine loaded. Old `video.mp4` removed.

## 2026-11-12, speed

What was slow outside the parcel FEM: the flight at 1 kHz in NumPy (about 0.4 ms per flight step: rotor table lookup with its
small-array overhead, `np.cross`, the rotor frame maps, the controller) and the gripper's per-coupling-step geometry and loads.
Both now run in C++, the Python code stays the reference and the fallback (CLAUDE.md):

* `cpp/flight/flight.cpp` (own CMake project `cpp/flight/CMakeLists.txt`, nanobind, built by
  `python scripts/build/build_flight_native.py` into `src/aero/_flight_native*.so`; the existing native modules and their builds are
  untouched), wrapped by `src/aero/flight_native.py`:
  * `NativeFlight.fly`: all `n` flight steps of one coupling step in one call: `X500Controller.update` (position PID, thrust vector,
    tilt limit, geometric attitude error, rate PI, allocation, `sqrt(T / k)`), `MotorBank.step`, the BEMT rotor tables at each
    rotor's inflow (`RotorTable.lookup`, `_rotor_frame`, `RotorMount.air_velocity` / `to_body`), the rotor wake on the frame,
    `MotorBank.airframe_moment`, `X500Airframe.wrench`, ground contact, semi-implicit Euler with the quaternion exponential, the
    external wrench held. The reference trajectory of the `n` steps is still evaluated in Python (`_drone_ref`, same times as the
    Python loop) and passed in. The state stays in the Python objects (read before, written back after each call).
  * `NativeFinRayGripper` (subclass of `FinRayGripper`): `faces`, `update_deflection`, `wrench` and the centre of pressure
    (`DroneDeliverySim._cops`) in C++.
  * The C++ follows the Python expressions operation by operation (compiled with `-ffp-contract=off`, no fast-math). It is not bit
    identical: NumPy's matrix-vector and dot products go through OpenBLAS and its `exp`, `log`, `arctan2` are SIMD versions that
    differ from the C library in the last bit (measured: 4.6 %, 7.7 %, 0.3 % of random arguments), so the two paths agree to
    round-off.
* `src/aero/delivery_scene.py`: three small switches (gripper class, `_fly`, `_cops`) and the backend label of `describe`; `RSIM_FLIGHT_NATIVE=0` (or the module not
  built) runs the Python path, which reproduces the old log `results/x500_parcel/log.npz` bit for bit. `FlightVehicle`,
  `X500Controller` and `FinRayGripper` are unchanged for their other users. No new physical parameter, no change of a model.

Verification

* One flight step from the same state with the same controls and external wrench (`tests/test_flight_native.py`, scratch check):
  p, v, q, w, rotor speeds, rotor / airframe / wake forces identical, the rate integral 3.5e-16 relative. 300 steps (closed loop,
  min-jerk reference, 5 steps per call): state at most 1.2e-15 relative, forces at most 1.7e-14 (the rotor moment, a sum with
  cancellation); 3000 steps: 4.1e-15 / 1.7e-14. Open loop 500 steps: 4e-16. Dropped on the floor (8 contact points, friction)
  2000 steps: p 2.2e-14 relative, v 3.3e-14 m/s absolute (nearly at rest, |v| 5e-4 m/s), contact force 5.8e-14. Gripper (100 to 500 random poses and
  loads): faces, centres of pressure, finger loads, wrench at most 4e-15, the explicit deflection `(C - W) g` 6e-14 (cancelling
  products). Cost: 4.3 us per flight step native (with the Python reference evaluation and the state exchange) against 400 to 770 us
  in NumPy; gripper calls of a coupling step 9 us against 138 us.
* Whole default run, native against Python (`--out` scratch folders, the same 1978 control steps and phase times, success in
  both): largest difference over the run relative to the largest value, drone position 1.8e-12, drone velocity 2.6e-11, rotor
  speeds 4.2e-11, finger normal force 3.9e-10, finger tangential force 2.1e-9, force of the parcel on the drone 7.5e-10, parcel
  centre 3.0e-11, payload estimate 3.1e-10, robot pad force 1.3e-6, robot vertical load 2.1e-7. Summary numbers agree to 10 or
  more digits (e.g. hover rotor speed 413.464635641134 / 413.464635641134, hand-off balance RMS 0.0360287861009 / 0.0360287861037).
  This is round-off amplified by the closed loop, not a systematic difference:
  * the parcel loading before `t = 0` (187 coupled steps of the force-limited servo against the stiff penalty contact, then 60
    settling steps) already leaves the payload estimate 1.0e-11 relative and the parcel centre 5.7e-14 m apart at `t = 0`;
  * the drone position difference is 6e-16 after the first control step, 3e-15 after three, 3e-14 at 1 s, 1e-13 at 11 s,
    2e-12 at 13 s (hand-off), back to 6e-14 at the end: it does not grow steadily;
  * the robot pad force difference jumps from 1e-8 to 4e-6 N at single control steps after the release, the first at 13.22 s
    where the parcel's Newton solves take 3 iterations in one run and 4 in the other (91 of the 1978 control steps differ
    in the iteration count, the first at 13.22 s): the difference is then the Newton tolerance (`rtol = 1e-6` of the force scale,
    `src/grasp/fem_object.py`), i.e. solver tolerance; it stays between 1e-7 and 7e-6 N for a few tenths of a second and falls back to 1e-9 to 1e-8 N;
  * the Python path against itself with the drone's start x moved by one ulp (2.2e-16 m) after the loading gives the same
    picture: robot pad force 1.3e-6, robot vertical load 2.1e-7, force on the drone 2.6e-10, finger force 3.9e-11, parcel centre
    2.7e-11, drone position 2.1e-13 (the native path against itself with the same ulp: 1.2e-6, 2.5e-10, 2.9e-11, 7e-12, 1.9e-13).
    The native-against-Python differences are up to 10 times those of one ulp because round-off enters at every step, not once.
* Tests: `tests/test_flight_native.py` (new: one step, 300 steps, open loop, ground contact, gripper, fallback switch),
  `tests/test_flight.py`, `tests/test_drone_delivery.py`, `tests/test_aero_frames.py`: 21 passed; `tests/test_drone_delivery.py` with
  `RSIM_FLIGHT_NATIVE=0`: 6 passed; `tests/test_drone_delivery_video.py`: 2 passed.

Timings, ms per 10 ms control step, total / parcel FEM step (`wall_parcel_s`) / rest (`wall_s - wall_parcel_s`), median of 3
repeats after 1 warm-up, the two paths interleaved, 2026-11-12 03:30 to 03:37, machine loaded by other jobs (load average 3.1 to
3.5 on 16 threads, GPU 89 to 100 %):

| phase   | Python path (before)   | native path (after)   |
|---------|------------------------|-----------------------|
| fly in  | 10.2 / 5.1 / 5.1       | 5.3 / 4.8 / 0.4       |
| hover   | 7.5 / 2.5 / 5.0        | 2.6 / 2.2 / 0.4       |
| reach   | 7.5 / 2.2 / 5.4        | 2.7 / 1.9 / 0.8       |
| squeeze | 18.8 / 11.4 / 7.3      | 12.4 / 10.9 / 1.4     |
| release | 18.7 / 10.6 / 8.1      | 10.7 / 9.1 / 1.6      |
| climb   | 6.6 / 1.6 / 5.0        | 1.7 / 1.3 / 0.4       |
| stow    | 7.1 / 1.9 / 5.3        | 2.5 / 1.7 / 0.7       |
| done    | 6.3 / 1.4 / 4.9        | 1.6 / 1.2 / 0.4       |
| physics | 0.872 x real time      | 1.684 x real time     |

For comparison, the Python path on the idle machine at 03:06 (load average 0.02 to 0.4, GPU 0 %, one run): 0.946 x real time,
fly in 9.5 / 4.7 / 4.9, squeeze 17.6 / 10.6 / 6.9, release 16.3 / 8.9 / 7.4, climb 6.0 / 1.3 / 4.8.

Re-time (1 warm-up + 3 repeats per path, interleaved, prints the medians, the machine state and the native / Python differences):

    python scripts/flight/time_drone_delivery.py --out /tmp/dd_time

Attempts, in order:

1. C++ flight only: first build failed (constructor arguments shadowing members, a compile error), fixed. Rest 0.7 to 3.0 ms
   (fly in 0.8, squeeze 2.7, release 3.0), physics 1.56 x real time (03:13, load average 2 to 5); trajectory 1.5e-13, rotor speeds
   3.5e-12, finger force 7.9e-12 relative against Python.
2. Plus the gripper in C++: rest 0.4 to 1.6 ms (table above). The differences against Python grow by one to two orders (finger
   force 3.9e-10) because the parcel loading before `t = 0` now also differs by round-off (see above).
3. Not done: the Panda pad faces of every coupling step (`PandaPads.faces`, forward kinematics in `src/grasp/panda_pads.py` /
   `src/robot/panda.py`, shared with the other examples): 74 us per coupling step, 0.74 ms of the 1.4 to 1.6 ms rest during the
   hand-off (10 coupling steps per control step); and the parcel side nodes in the world (`_side_world`, the parcel's basis rows,
   about 20 us per coupling step), part of the parcel model.

Still slower than real time: squeeze (12.4 ms per 10 ms) and release (10.7 ms) because of the parcel FEM step alone (10.9 and 9.1
ms with 10 coupling steps of 1 ms per control step); the rest of these phases is now 1.4 to 1.6 ms. Every other phase runs 2 to 6
times faster than real time. The parcel step is being worked on separately (adaptive reduced model).

## Self-verifying parcel ROM (2026-11-12)

The parcel ROM is now self-verifying by default (`DeliverySettings.parcel_adaptive = True`, `src/aero/delivery_scene.py`
`parcel_adaptive_settings`; `--no-adaptive` turns it off, the results then go to `results/x500_parcel_pure_rom/`): every parcel
step is checked against the full parcel FEM (`src/grasp/adaptive_dynamic.py`) and solved again by it when the bound of a grip
force (drone fingers `drone_left` / `drone_right`, Panda pads `left` / `right`) is above 2 % of 6 N (both grips are force
controlled, the Panda in an 8 % band; the smaller grip force is the reference). The flight loop is unchanged.

Measured (`results/validation/adaptive_rom/drone_parcel.md`, first 2.5 s of the delivery): the bound is no bound here (points slip
in every step) and overestimates the true error by 20 to 4e4 (median 4300); the true error of the pure ROM stays below 0.025 N
(tolerance 0.12 N) in every step, yet every flight step goes to the full parcel. Real-time factor: pure ROM 0.51, full parcel
0.018, **self-verifying 0.003** (6 x slower than the full parcel; FOM steps 191 s and basis updates 812 s for 2.5 s), grip-force
error 1.1 % against 0.12 % of the pure ROM in that window. The self-verifying run did not reach the hand-off (about 2 h). For
videos and the live window use `--no-adaptive` until the estimate is sharper.

### Revision 2 of the self-verifying parcel ROM (2026-11-12, later)

Details: `results/validation/adaptive_rom/dynamic_grasp.md`, section "2026-11-12, revision 2". The check is now the grip-force
error of the parcel step itself (Newton iteration of the full parcel's step in the contact-DOF subspace, with the true contact
law: friction, slip, damping). Monitor run, first 2.5 s: no step truly over the 0.12 N tolerance and none flagged (revision 1
flagged all 749), effectivity 0.96 to 1.15. Self-verified run of the first 2.5 s: 15 full-model calls in 750 steps (the
loading impacts; revision 1: 546), grip error 0.0056 N (0.09 %; revision 1: 1.1 %, pure ROM 0.12 %), largest deformation
0.919 mm against 0.925 mm for the full parcel (pure ROM 0.757 mm). Real-time factor of the first 2.5 s (physics alone, idle,
median of 3): self-verifying 0.063 (revision 1: 0.0029 at load 30; pure ROM 1.90 for the same 2.5 s, idle); the check costs about 85 ms per parcel step in Python, so it is not real time with
the self-verification on; `--no-adaptive` remains the real-time path. `--t-max 2.5` no longer crashes in the summary (the
hover and hand-off quantities are skipped when the run ends before them).

## Dynamic arm: native coupling (2026-11-16, round m)

`python examples/k_drone_delivery/drone_delivery.py --no-adaptive --arm dynamic` now runs the parcel's side of the arm-parcel
interface iteration in one native call per iteration (`--coupling native`, the default; `--coupling python` is the
reference with `grip_interface`): the deferred parcel step gives the wrench of the four grip faces (drone fingers and Panda
pads) and their condensed tangent from its own final evaluation (`DynamicDeliverySim._try_native`); the parcel's reported
state (contact forces, deformation) comes from one native call; the rotation vectors of the drone-side work balance no
longer go through scipy. Native against Python on the whole run: pad force 5.2e-4 N of 8 N (the interface tolerance is
8e-3 N), arm joints 1.1e-6 rad, parcel position 5e-7 m, largest deformation 2e-5 relative, the same coupled steps
(interface iterations 1.0380 / 1.0379 mean). Details in `docs/DETAILS.md`, round m.
