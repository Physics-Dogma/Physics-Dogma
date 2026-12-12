# Beer pong (`beer_pong/`)

The Franka Panda holds a ping-pong ball in its fingers and throws it, the ball bounces once on the table and lands in a footed goblet of beer.
Modelled on the user's video `/home/jinu/workspace/Robot_video/experiments/BeerPong.mp4` (a person throws from the right, the ball bounces on a white table, drops
into the goblet at the left). In this example the Panda stands at the left and the goblet is at the right (mirror image of the video). **One ball**
(no floating balls by default, `--n-float 3` brings them back). The ball is a **thin elastic-plastic shell** (shell FEM, `src/shell`) at its table bounce,
and the video shows that bounce in a magnified slow-motion close-up.

```bash
python examples/c_beer_pong/beer_pong.py                  # headless, full shell FEM bounce (default again since 2026-11-13) -> examples/c_beer_pong/results/throw_dx3mm/ (summary.json, throw.png, log.npz)
python examples/c_beer_pong/beer_pong.py --ball-model rom     # the reduced model of the shell ball -> results/throw_dx3mm_rom/
python examples/c_beer_pong/beer_pong.py --video          # + states/, clips/main.mp4, clips/closeup_slowmo.mp4, video_clean/detailed.mp4 (main view, real time) and video_slowmo_clean/detailed.mp4 (1920x1080, smooth close-up of the bounce) and stills
python examples/c_beer_pong/beer_pong_clips.py            # re-render the clips from states/ and re-cut both videos (no physics)
python examples/c_beer_pong/beer_pong.py --interactive    # live window (T: real time / fast, Space: pause, Esc: close); the shell bounce is a short pause
python examples/c_beer_pong/beer_pong.py --rigid-ball     # rigid ball with the restitution of the ITTF bounce test, e = 0.905 (the throw was designed for the shell ball: it misses)
python examples/c_beer_pong/beer_pong.py --n-float 3      # three balls already floating in the goblet (like the video)
python examples/c_beer_pong/beer_pong.py --backend cpu    # C++ engine for the beer instead of Warp;  --shell-backend warp|python: engine of the shell ball
python examples/c_beer_pong/beer_pong.py --dx 0.002       # finer lattice;  --no-idle-skip: lattice from t = 0;  --coupling lbm: momentum exchange (unstable)
python examples/c_beer_pong/fit_ball.py                   # fit of the ball's yield stress to the video's rebound + throw design (10 to 20 minutes)
python examples/c_beer_pong/cad/make_goblet_cad.py        # goblet CAD (STL, json, dimensioned drawing)
python examples/c_beer_pong/video_analysis/track_ball.py  # ball track of the video;  measure_goblet.py: goblet widths;  apex_after_bounce.py: rebound apex
python -m pytest tests/test_beer_pong.py tests/test_beer_pong_shell.py   # tests (--runslow adds the full run with the lattice)
```

Result of the default run (`results/throw_dx3mm/`, videos `video_clean.mp4` and `video_detailed.mp4`): **the ball lands in the goblet**. It bounces once on the table 0.45 m before it, the shell ball
flattens by 0.84 mm and rebounds with the apex of the video (0.510 m above the table against 0.51 +- 0.04 m), enters the beer at 2.6 m/s and floats.

## Goblet (modelled on the glass of BeerPong.mp4, rim 95 mm; it is its own shape and differs from the glass of the soju video)

CAD: `cad/make_goblet_cad.py` (geometry in `src/grasp/goblet.py`, surface of revolution), outputs `cad/goblet_glass.stl`, `cad/goblet_beer.stl`
(beer to the level, mm), `cad/goblet_cad.json`, `cad/goblet_drawing.png` (section with dimensions, and the outer width against height of the
CAD compared with the video). Dimensions used (outer, **unchanged from the estimate that came with the task**):

| part | value |
|---|---|
| rim outer diameter | 95 mm |
| widest bowl | 105 mm at 113 mm height (27 mm below the rim) |
| hollow lower cylinder | 56 mm outer, from 14 to 56 mm height, filled with beer |
| foot | 70 mm, 14 mm high |
| total height | 140 mm (bowl 84 mm = 60 %, cylinder 42 mm = 30 %, foot 14 mm = 10 %) |
| glass | 2.75 mm wall (guess), 8 mm thick base (inner floor at 8 mm) |
| beer | surface 40 mm below the rim (z = 100 mm), 317 ml (as water, no foam) |

How the video confirms them (`video_analysis/measure_goblet.py`, frames at 6.7, 8.8 and 11.0 s): the rim's outer width is 89 px, the ball is
35 to 39 px (40 mm), so 95 mm / 89 px = 1.067 mm/px (1.03 to 1.14 from the ball); the rim ellipse is 31 / 88 px, camera elevation 21 degrees,
vertical lengths are drawn with cos 21 degrees. The width of the pixels that differ from the table colour against height: rim 95 mm, widest bowl
105 mm at 110 to 114 mm, bowl widths 81, 91, 97 mm at 70, 78, 86 mm height (CAD 81, 91, 97), the bowl starts at 56 mm, the lower cylinder measures
54.4 mm (CAD 56 mm, 3 % less, inside the estimate's tolerance, not changed). The foot width cannot be read: its shadow on the table spoils the rows
below 25 mm.

## Video track and the rebound apex of the ball

`video_analysis/track_ball.py` finds the yellow ball (colour mask, largest blob per frame, the thrower's side and the goblet masked) and writes
`video_analysis/track.npz`. Only the arcs after the bounce are detected cleanly (the ball is blurred and low in contrast on the way down to the table):
**six arcs** (at 4.3, 6.3, 8.4, 10.6, 13.0 and 15.3 s). `video_analysis/apex_after_bounce.py` fits a parabola to each and converts its apex row to the height of the
ball centre above the table (the goblet's foot row, 1315 px, is the table at the goblet's depth), with two vertical scales that disagree by 15 percent:

| calibration | mm per px (vertical) | apex above the table, mean of the six arcs |
|---|---|---|
| ball and rim size (1.067 mm/px, cos 21 deg) | 1.143 | 0.545 m (spread of the arcs 0.005 m) |
| gravity (the parabola's curvature must be g = 9.81 m/s^2 at 29.97 fps) | 0.995 | 0.474 m (spread 0.005 m) |

**Rebound apex of the video: 0.51 +- 0.04 m above the table** (the mean of the two, half their difference plus the spread as the uncertainty; `bounce_apex.json`). The
horizontal speed after the bounce is 0.9 to 1.1 m/s and the ball leaves the table about 0.45 m before the goblet (image plane estimates: the throw is not exactly in the image plane,
the depth is unknown). The video does not give the incoming speed, so the apex fixes the product (rebound speed) not the restitution by itself: the simulated throw
has the same release height geometry class, bounce position and goblet distance as the video, and the ball's elasticity is fitted so that the simulated apex is 0.51 m.

## Physics

### Ball in air (`src/grasp/beer_pong_ball.py`, pure Python, RK4, contacts found by bisection)

* Ping-pong ball: 40 mm, 2.7 g (ITTF Technical Leaflet T3, see the sources below), rigid in flight. Gravity, quadratic drag `1/2 rho Cd A |v| v` with `Cd = 0.45` (smooth sphere, Re = 3e3 to 1e4: Cd 0.4 to 0.5,
  Clift, Grace and Weber, Bubbles, Drops and Particles, 1978; Hoerner, Fluid-Dynamic Drag, 1965). Terminal speed 8.84 m/s (a ping-pong ball falls at about 9 m/s).
* Magnus lift `1/2 rho A C_L |v|^2` with `C_L = 1 / (2.022 + 0.981 / S)`, `S = omega r / |v|` (the fit of Sawicki, Hubbard and Stronge, Am. J. Phys. 71, 1152 (2003)
  for baseballs, used as an estimate). The spin is the hand's rotation at the release (3.6 rad/s) and the spin the table gives.
* Glass: rigid contact, e = 0.70, mu = 0.20 (estimates), against the exact section of the goblet; the table bounce of the thrown ball is the shell below.

### The ball as a shell (`src/grasp/shell_ball.py`, shell engine `src/shell`)

* **Model.** Sphere of 40 mm outer diameter, cube-sphere quad mesh of 600 Belytschko-Lin-Tsay shell elements (10 x 10 per cube face, 602 nodes), five integration points
  through the thickness, explicit central differences (time step 1.3 microseconds, 1400 steps for the contact), J2 plasticity with linear hardening, rigid table plane with Coulomb
  friction 0.25 (estimate). The engine is C++ (default; the Warp and Python engines are the same algorithm and available with `--shell-backend`).
* **Material and wall (checked against sources, 2026-11-01).** ABS: **E = 2.3 GPa, density 1040 kg/m^3** (the ABS example of the ball shell in Table 1 of US patent 10478678 B2, Weener
  Plastik, "Celluloid-free, substantially spherical hollow body": ABS 2300 MPa and 1.04 g/cm^3, with claimed ball-shell ranges of 1500 to 3000 MPa and 1.0 to 1.1 g/cm^3), **Poisson's ratio
  0.38** (lower end of the 0.38 to 0.42 of an Ashby materials-selection course slide; the patent gives none), hardening modulus 200 MPa (an assumption), ball **40 mm and 2.7 g**. The wall
  follows from the mass at that density, **0.533 mm**, inside the patent's wall range of 0.3 to 0.8 mm (claimed range of the ball shell, "particularly 0.3 mm to 0.8 mm"). I found **no measured
  wall thickness** of a real 40+ ball (a paper on plastic ball hardness, Lu et al., PLOS ONE 2024, gives it only in figures and says the seamless balls have "identical thickness"), so the wall is
  the range of the patent and the mass, not a measurement. See "Sources" below for the URLs. The values of the first version (E 2.2 GPa, nu 0.35, 1050 kg/m^3, wall 0.528 mm) were typical numbers from
  memory; they were within these ranges and the fit moved only from 19.6 to 20.2 MPa after the change.
* **Solid contact.** Each table or glass impact of the thrown shell is integrated from its incident state.
  Contact with a floating ball exchanges impulses between the shell nodes and a mobile rigid sphere.
  Between contacts, flight and hydrodynamics use the ball's center velocity and spin. Each impact starts with an undeformed shell.
* **Figure 3c video fit.** The 600-element linear elastic shell has a fixed Young's modulus of 2.3 GPa and zero material damping. With table friction and aerodynamic loads retained, `scripts/mechanics/inverse_video/entry_fit.py` fits the incident motion and video registration to five incoming and seven rising frames.
  The withheld descent has horizontal and vertical RMSEs of 1.6 and 31.2 mm, and the ball first touches the nominal water surface at 0.604 s on the video clock.
  The robot throw and its older apex-only calibration below have a separately specified release.
* **The elasticity (loss) comes from the model, not from a restitution coefficient.** Without any dissipation the elastic shell rebounds with e = 0.985 (3.7 m/s). The engine's mass proportional
  damping is not frame invariant (it would damp the rigid rebound in the ball frame) and has no stiffness proportional part, so it was not used. The physical loss left is the **plastic work
  of the shell**: the flattened patch bends to a strain of about 1.3 percent, ABS yields at about 1.8 percent. The single fitted parameter is the **yield stress**; it is fitted so that the simulated
  rebound apex of the throw equals the video's (`fit_ball.py`): **sigma_y = 20.2 MPa** (bulk ABS tensile strength 43 MPa on Wikipedia, 42.5 to 46 MPa on ABS data sheets; the lower value stands in for the viscoelastic loss that the model does not have, state it as an
  effective yield stress). The loss is speed dependent (plastic): the rebound is e = 0.738 at the 4.4 m/s impact of the throw and 0.866 at the 2.45 m/s of the ITTF drop.
* **Internal air** does not matter: the flattening of 0.84 mm compresses the ball's volume by 0.2 cm^3 of 33.5 (0.6 %), 0.6 kPa on the patch, 0.1 N against a peak force of 63 N. It is not modelled.
* **Results of the fitted ball** at the impact state of the throw (incoming 4.36 m/s normal and 1.26 m/s tangential, spin 3.6 rad/s): normal restitution 0.738, tangential speed ratio 0.608 (the ball grips and starts
  rolling: spin after the bounce 33 rad/s, rolling would be v_t / R = 38 rad/s), contact time 0.56 ms, peak force 63 N, largest edge strain 1.32 %, flattening of the bottom 0.84 mm, contact patch radius 4.4 mm.
* **ITTF check (not a target).** The ITTF bounce test (Technical Leaflet T3, B.7) drops the ball from 305 mm onto a standard steel block and requires a rebound of 240 to 260 mm (celluloid; 240 to 265 mm for
  non-celluloid balls in the 2018 text, as quoted by a forum post, the 2018 PDF itself was not retrievable here). The fitted ball rebounds to **22.9 cm** (e = 0.866 at 2.45 m/s, no air drag): **outside the band by 1.1 cm**. The
  ITTF figure is for a 40+ ball at 2.45 m/s on steel; the fit is to the video's apex at the throw's 4.4 m/s, and the loss of a plastic ball depends on the impact speed. A rigid ball with the restitution of the middle of the
  band (250 / 305 -> e = 0.905) and the same throw rebounds to 0.735 m instead of 0.51 m and misses the goblet (`--rigid-ball`). (The first version of this example used a band of 23 to 25 cm from 30 cm and
  e = 0.876, which was not the ITTF text; corrected.)
* **Mesh dependence.** At the fitted yield stress and the throw's impact state the rebound depends on the mesh: n = 6, 8, 10 (used), 14 elements per cube edge give e = 0.862, 0.758, 0.738, 0.716
  (largest edge strain 0.97, 1.17, 1.33, 1.35 %). The fit is a calibration of this mesh (600 elements), not a mesh independent material law; the apex would be matched by a different yield stress on another mesh.
  The mesh changes e by 3 percent between 10 and 14.

### Panda throw (`src/grasp/beer_pong_throw.py`)

The ball is held at the pad midpoint, jaw axis along y, and released at the instant the fingers start to open (the ball then moves with the hand). Joint-space design with a minimum-jerk profile
from the wind-up pose to the stop pose, release at the speed maximum in the middle:

1. release posture of the planar arm (joints 2, 4, 6) from a grid: the one that needs the least fraction of the joint speed limits (at most 88 percent), fingers pointing down or forward, the wind-up and
   the stop pose inside the joint ranges;
2. release velocity from the ballistic problem (`plan_release`), using drag, Magnus lift and a fresh shell solve at each candidate table impact;
3. joint velocity at the release from a linear program (smallest fraction of the limits for that velocity).

| | |
|---|---|
| release point | (0.281, 0, 1.096) m, ball at the pad midpoint, fingers pointing forward and slightly down, jaw along y |
| release velocity | (1.494, 0, -0.948) m/s = **1.77 m/s, 32.4 degrees below horizontal**; spin 3.6 rad/s about y |
| goblet axis | 1.000 m from the release point (the video: about 1 m), x = 1.281 m |
| bounce | 0.451 m before the goblet axis (the video: 0.45 to 0.5 m), 0.39 s after the release |
| apex after the bounce | 0.510 m above the table (video 0.51 +- 0.04 m) |
| entry | 0.97 s after the release, 2.6 m/s |
| joint speeds | at most **0.62** of the Franka limits (2.175 rad/s joints 1 to 4, 2.61 rad/s joints 5 to 7) |
| joint accelerations | at most 0.27 of 15 rad/s^2 (joints 1 to 4) and 20 rad/s^2 (5 to 7), 4.2 rad/s^2 peak |
| hand | 1.78 m/s Cartesian peak (datasheet about 1.7 to 2), 6.6 m/s^2 peak, joint position margin 0.34 rad |

The video's distances are met (1.0 m, bounce 0.45 m); the release is faster than with a rigid ball because the plastic ball loses more at the bounce. The bounce distance is 0.45 m, the lower end of the video's 0.45 to 0.5 m,
because 0.5 m needs a 2.2 m/s release (above the Panda's Cartesian speed); 0.4 m would need only 1.4 m/s but the apex then falls to 0.47 m. The plan is stored in `throw_plan.json` (written by `fit_ball.py`).

### Beer (`src/grasp/beer_pong_scene.py`, `src/lbm`)

Free-surface D3Q19 lattice Boltzmann (TRT + Smagorinsky, mass tracking), engines: Warp on the NVIDIA GPU, C++ on the CPU, Taichi (same API, same physics). Domain: the inner volume of the goblet from
its floor to 10 mm above the rim, glass = static solid cells from the CAD profile, beer as water (density 1000, nu 1e-6), **no foam**. Default dx = 3 mm: 37 x 37 x 47 = 64 343 cells, lattice dt 173
microseconds (`u_char` 2.5 m/s at lattice Mach 0.25, a numerical speed of sound of 10 m/s), 48 lattice steps per 8.3 ms control step.

**Ball and beer (`--coupling hydro`, default): the ball moves the beer, the force of the beer on the ball is a reduced model.** A ball near the beer is a set of moving box obstacles in the lattice
(137 columns of one cell cross section, exact volume, moved with the ball's velocity); the engine moves the liquid with the moving bounce-back wall and conserves the liquid mass (displacement pool): splash,
level, waves. The force on the ball does **not** come from the lattice. It is (`BeerPongSim._hydro`, substeps of 0.25 ms): buoyancy `rho g V_cap(depth)`, quadratic form drag with Cd 0.5 on the wetted cross
section, linear damping of the radiated waves (damping ratio 0.15 of the heave oscillator, estimate), air drag above the surface, and the added mass in momentum form with the Wagner wetted radius (the slamming
impulse of the entry). The surface height is the median level of the lattice columns inside the glass away from the balls. Ball spin is not coupled. The ball floats with **8.06 % of its volume submerged (6.97 mm)**
(tested). The two-way momentum-exchange coupling (`--coupling lbm`) is kept in the code but is unstable, see the attempts.

**Idle skip (default, `--no-idle-skip` to switch off).** While the beer is at rest and the thrown ball is far, the lattice is not stepped; it starts 0.6 s before the planned entry and then runs to the end.

## Results (default run, `results/throw_dx3mm/`, Warp lattice, C++ shell)

* Lands in the goblet: yes. One table bounce at x = 0.830 m, 0.451 m before the goblet axis (shell ball: flattening 0.84 mm, e = 0.738, edge strain up to 1.32 %). Flight from the release to the entry 0.97 s, entry
  2.6 m/s, 17 mm from the axis. After the splash the ball floats 14 mm above the beer surface (centre; the lattice level is 1 mm above the nominal one) at 22 mm from the axis. Total liquid mass change at most 0.32 %
  (weak compressibility of the lattice), 0.08 % of the mass left as droplets on the glass.
* The minimum gap between the ball and the glass over the whole flight is 7.2 mm (it never touches the glass); the ball entered through the opening.
* **Main videos are a naive simulator view, slow motion is separate (2026-11-06, user decision).** `video_clean.mp4` and `video_detailed.mp4` (61 frames = 2.03 s, 2.467 s to 4.5 s of simulated time, 1 s after the beer entry) are the main clip alone:
  fixed experiment camera, playback rate 1 throughout (the panel reads "real time"), no zoom, no close-up, no magnification, no mesh lines. The deformation is at true scale (0.84 mm flattening, under one pixel in this view); the ball is drawn as the white rigid sphere
  of the main view, so it shows no strain colour here (the heat map is in the close-up only). `video_slowmo_clean.mp4` (no text) and `video_slowmo_detailed.mp4` (status panel with the live playback rate, 1x to 1000x slower) are the close-up clip alone
  (94 frames = 3.13 s: 1 s zoom in with the rate ramp, 1.1 ms of bounce in 1.1 s, 1 s out, heat map and mesh lines). Clips: `clips/main.mp4`, `clips/closeup_slowmo.mp4`. Earlier versions are kept as `video_*_old_slowmotion.mp4`
  (slow motion inside the main video) and `video_*_old_realtime_zoom.mp4` (real-time zoom inside the main video, T_END 3.9 s) with `clips/*_old_*`. Made from the saved states with `beer_pong_clips.py` (steps 2 and 3, no physics).
  The paragraph below describes the earlier single video with the close-up cut in (its frame counts are those of that cut).
* **Two videos** (261 frames = 8.7 s at 30 fps, 1920 x 1080, same frames, same camera path), on the **three step pipeline** of CLAUDE.md: `video_clean.mp4` is the simulator view only (no word or number anywhere: no title, caption, colour bar or panel), `video_detailed.mp4` is the same frames plus the **status panel on the left** (what is simulated, time, action, ball speed and height, the heat map scale with the ">=" red end, the live playback rate "real time" or "N x slower", and the simulation speed: the measured physics real-time factor of the run, the lattice-only factor, with rendering, and whether the machine was loaded); nothing else is on the frame. The ball is white (zero strain) and carries the face heat map in every view; the mesh lines only in the close-up.
  (1) `states/` (719 control steps: ball positions, beer fill fraction and solid mask of the lattice, droplets, the dense 1 kHz track of the thrown ball, the shell snapshots of the bounce; 3.4 MB);
  (2) `clips/main.mp4` (main camera, normal speed, 180 frames) and `clips/closeup.mp4` (94 frames), both rendered from the states only (`beer_pong_clips.py`);
  (3) `video_clean.mp4` = main clip up to frame 80 (t = 2.667 s), the close-up clip, main clip from frame 94 (t = 3.133 s), then `video_detailed.mp4` = those frames with the panel drawn on; `clips/edit.json` lists the simulated time and the playback rate of every frame.
  **No cut into the close-up: a smooth camera move.** The close-up clip starts on the main camera at t = 2.676 s (0.22 s of simulated time before the contact) and the camera dollies in over **30 frames (1.0 s)** with
  smoothstep easing (distance 2.05 m to 0.09 m, geometric; the look-at follows the falling ball), while the playback rate ramps from 1 to 1/1000 (smooth in the logarithm, `camera_move.ramp_times`: simulated
  time per video second 0.99, 0.77, 0.44, 0.20, 0.075, 0.027, 0.0098, 0.0039, 0.0019, 0.0012 over the move). It arrives at the first frame of the recorded shell window (0.23 ms before the contact) with the rate at 1/1000.
  The slow-motion window is the 34 shell snapshots (1.1 ms of the bounce in 1.1 s). Then **30 frames (1.0 s) back out**: the rate ramps from 1/1000 to 1, the camera dollies back to the main camera and
  ends at t = 3.112 s on the main view, and the main clip continues. During the move in the **front half of the ball fades out** (the rigid yellow sphere of the main view cross-fades to the section view, whose
  rear half has the plain ball colour and the cut wall), during the move out the front half fades back in; the **mesh lines fade in over 0.3 s after the arrival** and out before leaving (the heat map colours are always on; the playback rate is in the panel of the detailed video and follows the ramps live). The ball is **cut in two by the vertical plane through its centre and only the rear half drawn** (section through the centre, rear half, as for the tennis ball: the inner surface and the flattening are seen in section; the plane is fixed in the ball's rest frame,
  normal to the view axis, the ball only rotates about that axis; the cut wall is drawn as a strip of its true thickness: 0.53 mm = 12 px), the faces coloured by their
  strain (the mean |l / l0 - 1| of the face's edges: white 0, #FF0000 at the 99th percentile of all faces and frames of the run, 0.43 %, larger values stay red, colour bar end labelled ">= 0.43 %"; the largest value is 0.99 %), the mesh edges in one plain dark colour. The deformation is
  drawn at **true scale**: the flattening of 0.84 mm is 19 px in the close-up (22 px per mm), so no amplification is used. The stills `still_closeup_before.png` and `still_closeup_peak.png` show the close-up (drawn by `src/grasp/shell_ball_view.py`, `section_colour_image`: flat-coloured rear faces seen from inside with a mild shading by the angle to the view, the cut wall in near black, the table and the shadow from a render of the rear half; no inset video).
  **Checked (2026-11-02): every one of the 94 frames of the close-up clip and the 10 frames around each junction** were extracted from `video_clean.mp4` and `video_detailed.mp4` and looked at (contact sheets of the 30 move-in frames, the window end and the 30 move-out frames):
  the view changes smoothly, no frame jumps; the simulated time is strictly increasing with steps of at most one video frame (the two junctions with the main clip are 9.5 ms and 21 ms of simulated time, less than
  the 33 ms of a frame at normal speed); the mean absolute difference between the frames across the two junctions (1.1 and 4.7 grey levels) is within that of the neighbouring frames (2.6 to 9.3), the median of the main parts 1.3.
  Frames looked at: release, bounce, close-up (before, contact, peak, after), flight, entry, splash, floating.
* Rendering: OpenGL, glass goblet (translucent mesh from the CAD), beer as clear water with absorption (amber), white table, Panda with its fingers. In the splash the thin sheets of liquid are drawn dark olive
  in places (a limit of the water look for thin sheets, not physics).

Other runs (results deleted on 2026-11-01 at the user's request, only the default throw is kept; numbers recorded here):
three floating balls (`--n-float 3`: lands, the three float at 13.0 mm), lattice from t = 0 (`--no-idle-skip`: lands),
2 mm lattice (`--dx 0.002`, 56 x 56 x 71 cells: lands), rigid ball with e = 0.905 (`--rigid-ball`: misses, the rebound apex is 0.735 m). The C++ CPU lattice (`--backend cpu`) was started but abandoned: the CPUs were at a load average of 25 to 29 and it ran at 0.01x real time
(not finished); with three floating balls it had run and agreed in an earlier version of this example (rigid ball), not repeated for the shell ball.

### Real-time factors (physics alone, with rendering) and load

Measured on 2026-11-01 on the shared machine (RTX 5070 Ti, Ryzen 7 9700X, 16 cores). **The GPU was at 100 % utilisation from two DiffGLE jobs (`membrane_run.py`) and a second example's runs during all
of them, and the CPU load average was 12 to 29**, so these are loaded numbers (`nvidia-smi` at the end of each run is in `summary.json`, `gpu_load_at_end`).

| run | physics alone, whole run | lattice running | lattice not stepped | with rendering (video) |
|---|---|---|---|---|
| default (Warp lattice, dx 3 mm, idle skip, C++ shell), GPU 100 % | 0.46x | 0.24x | 18.5x | 0.28x |
| default rerun 2026-11-02, three step pipeline, quieter moment (GPU 58 %, CPU load average 13) | 0.76x | 0.40x | 16.6x | 0.16x (clips and stills 29.5 s of rendering for 5.97 s) |
| **final `results/throw_dx3mm` (the numbers in the panel of `video_detailed.mp4`)**, machine loaded (CPU load average 35, GPU shared) | **0.12x** | **0.06x** | 16.2x | **0.06x** (48 s of rendering and assembly) |
| lattice from t = 0 (`--no-idle-skip`), GPU 100 % | 0.35x | 0.35x | | |
| Warp dx 2 mm, GPU 100 % | 0.18x | 0.09x | 24x | |
| three floating balls, GPU 100 % | 0.25x | 0.14x | 1.9x | |
| rigid ball (misses, no ball in the beer), GPU 100 % | 1.1x | 0.66x | 26x | |

The numbers of the previous version of this example, measured before the parameter check and with a lighter load, were 0.68x / 0.36x / 15.9x / 0.34x for the default run; the factor changes with the load of the other jobs by a
factor of two between runs minutes apart.

**It is not real time while the beer lattice runs on a saturated GPU** (0.2 to 0.4x). With the GPU less loaded the lattice alone ran at 1.4x (an earlier rigid-ball run at 38 % GPU load; no ball entered the beer in that run, so it is the lattice
without the ball coupling), and the whole default run was about 1x in a quieter moment earlier in this session (1.06x, lattice 0.57x). Not measured on a free GPU. The shell bounce takes
0.03 to 0.3 s of wall time in quiet moments (C++, 8 threads, 1400 steps) and up to 17 s when the CPUs were saturated; it happens once; the physics of the whole run without the lattice is 18x real time.
The ball's physics (flight, shell bounce, Panda) alone is real time; what is slower than real time is the beer lattice on the loaded GPU, as before.

## Attempts, failures and fixes (all 2026-11-01)

1. **Cartesian line throw with fixed hand orientation (ScriptedPanda IK).** The speed the Panda can give along x with the hand orientation fixed is only 0.4 to 1.3 m/s, and the IK path had joint
   speeds 2.4 to 14 times the limits. Discarded for the joint-space design.
2. First joint-space design: the best posture had the fingers pointing up (forbidden since); a release height of 1.10 m gave a rebound apex 0.15 m too high for the video with the rigid ball (restitution 0.876).
3. Throw duration 0.9 s put the wind-up pose 0.04 rad beyond a joint limit; the duration is shortened to the limit.
4. Goblet profile bug found by a test: the lower cylinder was interpolated from the foot to the first bowl point (57 mm instead of 56 mm wide).
5. **Two-way momentum-exchange coupling of the balls and the beer**, in this order: added-mass estimate 1/2 rho V_cap, three floating balls blew up after 0.5 s (a lagged coupling of a light body
   diverges when the added-mass estimate is below the true one); estimate raised to 1.5, 3, 6, 10 times: 3 times stable for 1 to 1.4 s then the bobbing grows (the force noise doubles about every 0.5 s), 6 and 10
   times worse; obstacles moved with the mid-step velocity and the correction `1.5 a(n-1) - 0.5 a(n-2)`: no better; 2 or 4 coupling steps per control step: no better. With the ball held fixed the force is quiet
   (3 % of the weight, 0.81 to 0.84 of the weight at the analytic draft), so the lattice and the force are fine, the loop is not (numerical speed of sound 10 m/s, acoustic mode of the water column about 30 Hz,
   staircase buoyancy steps of 2 to 7 % of the weight). The entry at 3 m/s reversed within 2 steps and the ball left the goblet. Result: the ball's hydrodynamics is the reduced model; the lattice receives the ball's motion.
6. A ring of columns around each ball for the local level closed a delayed feedback loop through the lattice (bobbing +-15 mm after 3 s); one level from the columns away from all balls fixed it.
7. The goblet profile (PCHIP) was rebuilt in every contact test (95 % of the run time without the lattice); cached, 6x faster. A first CPU run overwrote the results folder of the Warp run (case names end with the backend).
8. **Shell ball, first runs.** The shell's plane contact is offset by half the nodal thickness: with the mid surface at 20 mm the contact began 0.26 mm early; the mesh is now built at the radius 20 mm - t/2 so the
   outer surface is the 40 mm sphere. The plane force has the sign of the push on the plane (negative z), my first contact detection never fired. The first elastic run gave e = 0.985: no loss
   without damping. Plasticity was the loss that is physical and frame invariant (see above).
9. **Fit 1** (release posture fixed from the rigid design): the fitted ball (sigma_y 22.9 MPa, apex 0.51 m) needed a 1.87 m/s release, and the speed along the throw needed 100.6 % of the joint limits (violated); the
   posture is now searched again for the speed the shell ball needs. **Fit 2** (db = 0.5 m): sigma_y 20.1 MPa, but the release speed 2.23 m/s (Cartesian peak 2.23 m/s, above the 1.7 to 2 of the datasheet). The apex fixes
   the ball's horizontal speed after the bounce (about 0.95 m/s, as in the video) and the unique ballistic solution for db = 0.5 m is 2.2 m/s, for db = 0.4 m 1.4 m/s (apex 0.47 m); **db = 0.45 m** (the video: 0.45 to 0.5 m) gives 1.78 m/s
   and the fit (sigma_y 19.6 MPa, with the first material values).
10. A test called the rigid-ball design with db = 0.5 and overwrote `throw_plan.json` (it held the shell plan); regenerated, and `load_or_design` never writes the stored plan any more (tests read it directly).
11. The ball's flattening is 0.84 mm, 19 px at the first close-up camera of 0.14 m: the camera now frames the lower two thirds of the ball (0.09 m, 22 px per mm); the ball was cropped at the top in the first
    frames, the lookat was raised by 1.5 mm. The still of the peak is chosen by the largest flattening, not by the mean strain (that picked a frame before the contact).
12. The first three-floating-balls version of this example (rigid ball) is replaced; its numbers are not used here.
13. **Close-up colouring changed on request (2026-11-01, CLAUDE.md rule).** The first close-up coloured the mesh edges by edge strain; it now colours the faces (face strain) with white 0 to #FF0000 at the 99th percentile
    of the run and plain dark edges. `src/rendering/closeup.py` was being rewritten by another agent at the time, so the drawing is my own module (`src/grasp/shell_ball_view.py`) and only uses `deformation_lines.py`
    (`face_strain`, `red_end`, `strain_colors`, `EDGE_COLOR`). First version of the faces multiplied the colour by a lighting factor of 0.55 to 1.0 and the white faces came out grey and the red dark; the factor is now
    0.82 to 1.0 (lit faces exact colour). The colour bar label was cut at the right edge once; moved. Test: `test_closeup_faces_are_coloured_by_strain_and_edges_are_one_dark_colour`.
14. **Section view of the close-up (2026-11-01, on request: "cut it into two pieces and show the rear one", as the tennis ball).** The first section attempt drew the cut wall nowhere: the cut plane normal was taken from the
    ball-to-camera direction, which has a small x component when the ball is not under the camera, so no node lay on the plane; the normal is now the horizontal view axis (fixed, the same in the rest frame). The faces
    are the mid-surface of the shell, so both sides of the wall are the same faces; the inner side is what the camera sees. Tests: `test_section_view_draws_the_rear_half_and_the_cut_wall_at_its_thickness`.
15. **Smooth close-up and the three step pipeline (2026-11-02, CLAUDE.md "Video pipeline" and "no hard cut").** Before, the video cut from the main view to the close-up and back, and the frames were rendered while the
    physics ran. Now: states saved during the run, clips rendered from them (`beer_pong_clips.py`, can be redone without physics), video cut from the clips. Issues met: the ball in the close-up has to be the ball of the main view
    at the start and the end of the move, so the close-up clip draws the main drawing (rigid yellow sphere) and cross-fades it with the section view while the front half goes; the shell ends its window 2 mm from the rigid
    ball's track (the contact lasts 0.57 ms, the rigid ball bounces instantly), so the displayed centre joins the track by an offset that decays during the move out; the ball falls 0.7 m in the time of the move in, so the camera
    look-at follows it (a straight blend of the look-at point lost the ball below the frame at mid move); the cut wall appeared at the first frame of the cross-fade as a black ring and is kept (it fades with the front half);
    the main clip is on a 1/30 s grid and the move starts at an arbitrary time, so the cut times are the nearest frames (steps of 9.5 and 21 ms, no jump). Tests: `test_closeup_plan_is_a_smooth_move_in_slow_motion_and_move_out`,
    `test_closeup_geometry_is_continuous_at_the_ends_of_the_window`. The `--every` option (one video frame per N control steps) is gone: the clips are rendered at the 30 fps grid from the states.
16. **Two videos and no text on the frame (2026-11-02, CLAUDE.md "Video pipeline", user request).** `video.mp4` (title banner, caption bar and colour bar burned into the frame) is replaced by `video_clean.mp4` (no text at all) and
    `video_detailed.mp4` (the same frames plus the left status panel of `src/rendering/status_panel.py`, with the playback rate and the simulation speed row). The clips are now clean (no text, no colour bar, no caption), the panel is
    drawn on the clean frames at assembly. The ball is white (heat map zero) in all views instead of yellow (the heat map rule), the mesh lines are the only thing that fades with the close-up. The wide camera is moved so that the Panda base and
    the goblet stay right of the panel (panel 32 % of the width: look-at x 0.72 to 0.235, distance 2.05 to 2.23; the close-ups are shifted by 8 mm and 2 cm). The panel's colour bar uses a new additive colour map `white_redff` in
    `src/visualization/colormap.py` (white to #FF0000, like the faces; the existing `white_red` ends in dark red). Panel notes had to be kept to about 40 characters per line: the first version made the panel 44 % of the frame.
    The held ball's position was wrong in the first saved state (the thrown ball is only placed in the hand by the first step), which showed as a ball speed of 46 m/s in the panel at t = 0; fixed in the recorder (the default run was
    repeated to save the states again, the physics is deterministic and gave the same throw). The simulation speed shown is that of this run: 0.12x real time (lattice running 0.06x, with rendering 0.06x), **machine loaded** (load average 35,
    GPU shared); the quieter runs of 2026-11-01 gave 0.46 to 0.79x. Removed: `results/throw_dx3mm/video.mp4` (regenerated now as the two files by `python examples/c_beer_pong/beer_pong.py --video`, or from the states by
    `python examples/c_beer_pong/beer_pong_clips.py`). Tests: `test_status_panel_rows_of_the_detailed_video`, `test_clean_clips_have_no_text_hooks`.
18. **No view jump at the beer entry, slower pan to the goblet (2026-11-02, on request after a frame scan of the clean video).** Two causes. (a) `main_camera` switched its aim at water entry (`air` branch): the
    zoom grew from 75 px to 100 px goblet width in one frame (frames 184 to 185, difference ratio 2.06). The aim now uses the height above the rim averaged over +-0.15 s with a floor of zero, no branch.
    (b) The pan from the robot to the goblet took 0.64 s (difference 20.8 between frames 172 and 173); it is now eased over 1.1 s (`MAIN_BLEND_S`), the aim leading the zoom by a factor 1.4 so the goblet and the ball stay in view.
    A third spike (frames 110 to 111, ratio 1.88) was a 1 mm step of the close-up camera aim at the start of the recorded window (`_tracking_lookat` took the reference time `t_e` inside the window); the camera is now fixed
    on the contact point inside the window. Only the clips and the two videos were re-rendered (no physics). Check: `python examples/c_beer_pong/video_analysis/scan_jumps.py <video> --from 170`.
19. **Viewpoint of the experiment video (2026-11-03, on request: show the clean simulation next to the experiment).** The main camera is now the fixed camera of `BeerPong.mp4` (portrait 1080 x 1920, phone upright, camera fixed,
    perpendicular to the throw plane, thrower on the right, so the image right is world -x). Fitted by `video_analysis/fit_camera.py` from the goblet in the experiment frame at 13 s. Measured: rim centre pixel (128, 1193),
    foot (128, 1312), rim outer width 89 px = 95 mm, rim ellipse 31 / 88 px (line of sight 20.6 deg down). Assumed: vertical field of view 69 deg (a typical phone main lens; it fixes distance and height only,
    the picture is the same for 55 to 75 deg), principal point at the image centre. Result: lookat (0.832, 0, 0.397) m, 12.03 deg down, 1.455 m, azimuth -90 (camera height 0.70 m); rim width 88 px, fit residual 4 px.
    The sim table (z = 0, far edge and near edge) falls at the same pixel rows as the real table (far edge about row 1160, near edge about 1620). The Panda base is outside the frame; its hand enters at the right edge as the thrower's hand does.
    The video starts at t = 2.45 s (before it the arm is out of the frame) and ends at t = 3.9 s, 0.43 s after the ball enters the beer (`T_START`, `T_END`); the close-up (camera az -90 as well, 40 deg, 0.15 m) moves in and out as before.
    Detailed video: panel at the top left (`PANEL_SCALE` 0.8), above the ball path. Experiment trim: `Robot_video/experiments/BeerPong_trimmed.mp4` = the 5th throw, 12.55 s to 13.75 s of the original (hand with the ball at 12.6 s,
    entry into the beer at 13.41 s, next throw's hand at 13.8 s); `ffmpeg -ss 12.55 -t 1.2` with libx265 crf 12, colour tags and audio kept. Pace: the real ball takes about 0.7 s from the release to the beer, the simulated throw 0.97 s
    (release 1.1 m up, slower), so the real event is about 30 % faster; after the bounce both take about 0.55 s to the beer. States were enough (camera only), no physics re-run: `python examples/c_beer_pong/beer_pong_clips.py`.
20. **Hand cropped (2026-11-03, on request: "crop the human hand from the video").** The thrower's hand is at the right edge from the first to the last frame of the window; its left-most pixel runs from x = 1040 (release) to x = 1000
    (wind-up of the next throw, frames 22 to 23 of the 36). Shifting the window does not help (the hand is in every frame between 12.55 s and 13.75 s). The experiment is cropped by 104 px on the right (x = 0 to 975, margin 24 px,
    full height, 976 x 1920, same codec settings): `BeerPong_trimmed.mp4`; the version with the hand is kept as `BeerPong_trimmed_with_hand.mp4`. Checked on all 36 frames (right strip, rows 550 to 1100): no hand pixels remain.
    Lost: the first 0.1 s of the ball (it leaves the hand at the right edge), the right table corner and the black chair legs; goblet, table far/near edges and the ball path from the bounce are intact. The simulation is rendered at the same
    976 x 1920 with the camera refitted to the cropped frame (`fit_camera.py`, `CROP_RIGHT`): look-at (0.889, 0, 0.397) m, 11.83 deg down, 1.456 m, field of view 69 deg (assumed), goblet rim at pixel (128, 1193), rim width 88 px, residual 3.4 px.
    The Panda hand stays visible at the top right edge; the panel (top left) fits. States re-rendered, no physics re-run. Previous collection copies: `Robot_video/_old_viewpoint/*_simulation/beer_pong_throw_dx3mm_pre_crop.mp4`.
17. **Parameter check against sources (2026-11-01, on request).** (a) The ITTF bounce band I had used (30 cm to 23 cm, e = 0.876, "23 to 25 cm") was not the ITTF text: Technical Leaflet T3 B.7 is
    305 mm to 240 to 260 mm. The rigid reference restitution is now sqrt(250/305) = 0.905 and the check is against the real band; the fitted ball rebounds to 22.9 cm, 1.1 cm below it (reported, not fitted).
    (b) E, density and Poisson's ratio were typical values from memory (2.2 GPa, 1050 kg/m^3, 0.35); they are now the patent's ABS example (2.3 GPa, 1040 kg/m^3) and 0.38; the wall (0.533 mm) is inside the
    patent's 0.3 to 0.8 mm; **a measured wall thickness of a real ball was not found**. The fit was repeated (sigma_y 19.6 -> 20.2 MPa, apex 0.510 m, release 1.77 m/s) and all runs, the video and the tests were rerun.
    (c) The ITTF leaflet of 2018 (ittf.com PDF) could not be downloaded here (Cloudflare 403); the text used is the 2014 leaflet (BoD approval 2014) from a mirror, read from the PDF, and a forum quotation of the 2018 text.

## Sources of the ball parameters

| item | value used | source |
|---|---|---|
| ball size, mass | 40 mm, 2.7 g (any single ball 2.67 to 2.77 g, sample mean 2.69 to 2.76 g; non-celluloid ("40+") diameter 40.00 to 40.60 mm) | ITTF Technical Leaflet T3, The Ball (version for 40 mm balls), BoD approval 2014, B.1 and B.3 (read from the PDF): https://nttc.nl/wp-content/uploads/2015/05/ITTF_T3.pdf; Laws of Table Tennis 2.3.2: 2.7 g (https://tabletennisengland.co.uk/content/uploads/2024/07/Laws-2023-24-July-24.pdf) |
| bounce test | drop from 305 mm onto a standard steel block (steel S235, Ra <= 1.0 micrometre, at least 20 mm x 200 x 200 mm), rebound 240 to 260 mm (celluloid) | same leaflet, B.7 and the test method (2014 text, read from the PDF). For non-celluloid balls the 2018 text (as quoted in https://www.pingskills.com/table-tennis-forum/the-table-tennis-ball-bounce, which links the ITTF PDF https://www.ittf.com/wp-content/uploads/2018/07/T3_Ball_BoD2018.pdf, not retrievable here) gives 240 to 265 mm |
| shell material | ABS: E = 2300 MPa (ISO 527), density 1.04 g/cm^3; claimed ranges for the ball shell 1500 to 3000 MPa, 1.0 to 1.1 g/cm^3; example ABS bounce 265 mm | US patent 10478678 B2, Weener Plastik GmbH, "Celluloid-free, substantially spherical hollow body and fabrication thereof", Table 1: https://patents.google.com/patent/US10478678B2/en |
| shell wall | 0.3 to 0.8 mm (claimed range of the ball shell); used 0.533 mm (from the mass) | same patent. No measurement of a real ball's wall was found |
| ABS strength | tensile strength 43 MPa (data sheets 42.5 to 46 MPa); only a reference for the fitted yield stress (20.2 MPa) | https://en.wikipedia.org/wiki/Acrylonitrile_butadiene_styrene, ABS data sheets such as https://xometry.asia/wp-content/uploads/2020/11/ABS_Data_sheet.pdf |
| Poisson's ratio | 0.38 (ABS 0.38 to 0.42) | Ashby, materials selection slides: https://users.fs.cvut.cz/libor.benes/vyuka/engineeringmaterials/ASHBY%20METHOD%20_%20SM_2.1.pdf (not a data sheet; weak influence on the result) |
| hardening modulus 200 MPa, table friction 0.25, glass restitution and friction | assumptions | none |
| drag and Magnus | Cd 0.45, C_L = 1 / (2.022 + 0.981 / S) | Clift, Grace, Weber (1978), Hoerner (1965), Sawicki, Hubbard, Stronge, Am. J. Phys. 71, 1152 (2003), cited from memory, not re-checked |

## Not modelled

* Foam (the head of the beer), carbonation, surface tension and wetting; beer is water (density 1000, nu 1e-6; real beer 1010 to 1020, 1.5e-6).
* Two-way force coupling of the beer with the ball (see above), the ball's rotation in the beer, the liquid's torque on the ball, the buoyancy of the ball from the actual lattice pressure.
* The residual dent is discarded between contacts. The wall thickness is uniform, the interior gas is neglected and shell loss during the impact comes from plastic work.
* The table and glass are rigid surfaces. The hydrodynamic model uses a spherical ball boundary.
* The Panda's fingers do not collide with the ball in the lattice (the held ball is only a point in the hand; the release is the instant the fingers open). The Panda does not pick the ball up; it starts with it in
  the fingers. The arm is kinematic (joint trajectory), no motor dynamics or controller error.
* Glass refraction and the thin-sheet shading of the splash in the renderer are approximate; the close-up draws the ball in neutral grey (the rule's body colour) with the mesh lines.
* The video comparison is an image-plane estimate (black and grey dots in `throw.png`: the two vertical scales), the thrower's release height and the glass thickness are guesses.

## Files

* `beer_pong.py`: the example (headless, `--video`, `--interactive`), `fit_ball.py`: yield stress fit and throw design, `ball_fit.json`, `throw_plan.json`: their results.
* `cad/`: `make_goblet_cad.py`, `goblet_glass.stl`, `goblet_beer.stl`, `goblet_cad.json`, `goblet_drawing.png`.
* `video_analysis/`: `track_ball.py`, `track.npz`, `measure_goblet.py`, `goblet_widths.csv`, `apex_after_bounce.py`, `bounce_apex.json`.
* `results/throw_dx3mm/` (default: `video_clean.mp4`, `video_detailed.mp4`, `states/`, `clips/` (`main.mp4`, `closeup.mp4`, `edit.json`, `render.json`), `still_*.png` including `still_closeup_before.png` and `still_closeup_peak.png`, `throw.png`, `summary.json`, `summary.md`, `log.npz`); the only result folder.
* Code: `src/grasp/goblet.py`, `src/grasp/beer_pong_ball.py`, `src/grasp/shell_ball.py`, `src/grasp/beer_pong_throw.py`, `src/grasp/beer_pong_scene.py`; tests: `tests/test_beer_pong.py` (goblet, ITTF bounce test of the
  rigid reference (305 mm to 250 mm), drag terminal speed 8.8 m/s, Magnus sign, bounce spin, glass contact, Panda limits and release state, ballistic plan lands in the goblet, floating at 0.08 of the volume submerged, entry
  impulse, sphere columns, lattice buoyancy, integrated run with three floating balls, slow: full run with the lattice) and `tests/test_beer_pong_shell.py` (cube-sphere mesh, shell mass 2.7 g and wall 0.53 mm, elastic
  limit and plastic loss of the rebound, frame invariance and rolling, ITTF drop check of the fitted ball, the video's apex, linear impact map, the single thrown ball in the scene with the shell bounce).

## 2026-11-12, speed

**Before** (saved run `results/throw_dx3mm`, machine loaded, load average 35): physics 0.12 times real time, of 48 s of physics 42 s
in the shell bounce. **Profile on a quiet machine** (2026-11-12, GPU idle, load average below 1): physics 1.54 times real time, lattice
running 0.82; the shell bounce took 18 ms of wall time (8 OpenMP threads, 820 explicit steps; 74 ms with 1 thread, 41 ms with 2, 25 ms
with 4, 21 ms with 16; bitwise the same result for every thread count), so the 42 s were the OpenMP threads of the shell spinning on a
saturated CPU (oversubscription), not the model. While the lattice runs, a control step (8.31 ms) cost 9 to 12.5 ms: per lattice step
(211 us after the entry) the single-thread droplet kernel `_k_mid` 57 to 67 us, the voxelisation of the 137 ball columns (`_k_vox_stamp`
loops over all 137 boxes in every cell of the box tiles) 47 us, `_k_tiles` 13 us; on the host the glass contact test of the reduced
hydrodynamic model (33 sub-steps per control step, each a distance to all segments of the goblet section) 0.74 ms per control step.

**Software changes (bitwise identical results):**

* LBM engine (`src/lbm/warp_engine.py`): droplets in parallel with their side effects in creation order, the box grid for the many ball
  columns, the gap-model kernels only when the gap mask has pockets. Details and the bitwise checks: `examples/fluid/README.md`, section
  "2026-11-12, speed". After the entry a lattice step costs 128 us instead of 211 us.
* Glass contact (`BeerPongSim._glass_contact`, `src/grasp/beer_pong_scene.py`): the gap is the distance from the ball centre to the glass
  section minus the radius, a 1-Lipschitz function of the ball position, so while the gap at the last evaluated position minus the
  distance moved since stays positive (margin 1e-9 m) the ball cannot touch the glass and the test is skipped: the same result as testing
  every sub-step. 0.74 ms to 0.06 ms per control step.
* Check: the whole run with the old modules (the `.bak_2026-11-12` files of the engine, the scene, the shell ball and this script)
  against the new code with the full shell (`--ball-model shell`): identical `log.npz` (ball, forces, mass, trajectory) and summary.

**Reduced model of the shell ball (new default).** Built and validated by a sub-agent; text below. Even on an idle machine the full shell
bounce (18 ms) is two times the control step, and on a loaded machine it is unbounded (OpenMP), so by the project rule the reduced model is
the default of `beer_pong.py` since 2026-11-12 (`--ball-model rom`, results folder `results/throw_dx3mm_rom`); the full shell stays the
reference (`--ball-model shell`, results folder `results/throw_dx3mm`, kept as it was). `BeerPongSettings.ball_model` stays `"shell"`
for the library and the tests.
**2026-11-13, user decision:** the default of `beer_pong.py` is the full shell again (`--ball-model shell`, results folder
`results/throw_dx3mm`); the reduced model stays available with `--ball-model rom` (results folder `results/throw_dx3mm_rom`).

### 2026-11-12, speed: reduced model of the shell ball

The full shell bounce takes 18 ms of wall time with 8 OpenMP threads on an idle machine, for a control step of 8.31 ms, and 42 s at
load average 35. The reduced model (`src/shell/ball_rom.py`, compiled path `src/shell/ball_rom_native.py` (numba, single thread),
model file `ball_rom_model.npz`, built by `ball_rom_collect.py` and `ball_rom_build.py`, validated by `ball_rom_validate.py`, consistency
checks `ball_rom_check.py`, test `tests/test_beer_pong_rom.py`) takes about 3 ms.

**Model.**
- Training: 30 full-model bounces (C++ engine, unchanged). The response depends on the impact state only through the normal speed vn and
  the slip speed vs = vt - omega R, because the shell starts at rest in the ball frame. Training grid vn in {2, 3, 4, 5, 6} m/s by vs in
  {-1, 0, 1, 2, 3, 3.5} m/s. Held out: 10 states, among them the throw's impact state and the ITTF drop.
- Floating frame of reference: x = c + R (X + Pt q), nodal angular velocity w = R (Omega + Pr q'); c the centre of mass, R a finite
  rotation, q the coordinates of a mass-weighted POD of the body-frame deformation (translations and integrated nodal rotations); each
  run's snapshots scaled to unit RMS norm, the basis orthogonal to the six rigid modes and symmetric about y = 0. 40 modes; missing POD
  energy 3.3e-4; held-out projection error (mass norm, all snapshots) 2.1 % for the throw, 1.5 % for ITTF, 2.4 % at worst.
- Dynamics: Lagrange's equations of these kinematics with the full model's lumped masses and rotary inertias, with inertia shape
  integrals (Shabana, Dynamics of Multibody Systems, chapter 5). Explicit central differences on the momenta. The terms of second order in
  q change e, kt and spin by less than 1.2e-5 and are dropped. Time step 4.43 us (0.8 of 2 / omega_max of the reduced linearised system,
  57 kHz) against 0.77 us of the full model.
- **Plasticity** (the bounce is plastic: e = 0.985 without it, 0.738 with it, the plastic work is the only loss): not linear POD. The 44
  elements whose centroid is within 32 degrees of the contact pole use the full model's element kernel (corotational Belytschko-Lin-Tsay,
  J2 return mapping) with their own stress, plastic strain and hourglass history, evaluated on the reconstructed state; every element that
  yields in training lies within 30.4 degrees. With the mirror symmetry only the 22 with y > 0 are evaluated, at weight 2. The 556 far
  elements are elastic in every training run and use the reduced linear stiffness. The plastic work is an output of the reduced model:
  9.37 mJ against 9.43 mJ (throw). Replay test (the projected full trajectory through the kernel, the failure check of the can crush
  study): plastic strain sum +1.4 %, largest plastic strain -0.6 %; no locking (the can showed 120 to 350 times the true force).
- Contact: the full model's kinematic rule (a node that would end behind the plane is put on it, Coulomb friction 0.25 on the impulse) on
  the 25 nodes within 25 degrees of the pole (training touches up to 18 degrees), coupled through the reduced mass, projected Gauss-Seidel
  (20 sweeps, warm started, mirror-symmetric impulses), regularised by a stiff contact spring integrated implicitly, k = 1e8 N/m per node
  (penetration below 1 um); k = 1e7, 1e8, 1e9 give e 0.7357, 0.7340, 0.7337 for the throw, 5 / 10 / 20 / 50 sweeps spin 35.64 / 35.70 /
  35.69 / 35.69 rad/s.
- The close-up snapshots come from the reduced model (34 over 1.1 ms); at the largest flattening the nodes differ from the full model by
  at most 10 um, the red end of the colour scale is 0.43 % for both.
- Outside vn 2 to 6 m/s, vs -1 to 3.5 m/s, or for v_y not 0, the full shell is used, with a warning (`rom_fallback` in the record).

**Accuracy (held out, full / ROM).** Throw: e 0.7382 / 0.7340 (-0.6 %), kt 0.6083 / 0.6022 (-1.0 %), spin 34.44 / 35.69 rad/s,
contact 0.56 / 0.55 ms, peak force (40 us mean) 62.3 / 62.6 N, edge strain 1.33 / 1.37 %, flattening 0.839 / 0.840 mm, plastic work
9.43 / 9.37 mJ, rebound apex 0.5103 / 0.5050 m (video 0.51 +- 0.04 m). All ten states: |de| <= 1.0 %, |dkt| <= 1.1 % (absolute <= 0.03 m/s
where kt is near 0). Spin within 2.3 % of the full model's contact-impulse spin for spins of 30 rad/s and more, +8 % / -7 % for two states
at about 20 rad/s (1 to 2 rad/s). Full table: `results/ball_rom_2026-11-12/validation.json`.

**Two findings on the full model (not fixed, open for a decision).**
1. `ShellBall.bounce` returns as outgoing spin the angular momentum the shell gains over its inertia, i.e. the change of spin: the shell
   starts at rest in the ball frame and the incoming spin enters only through the plane's tangential velocity, so the incoming spin is never
   added back. For the throw it reports 34.44 rad/s; the outgoing spin is 3.55 + 34.44 = 37.99 rad/s (then the ball rolls: 0.767 m/s
   against 37.99 x 0.02 m = 0.760 m/s). One-line fix (add `(0, omega_y, 0)` to `omega_out` in the shell and the reduced path); it changes
   the post-bounce Magnus force, so the yield-stress fit (`fit_ball.py`) and `throw_plan.json` would have to be redone. The reduced model
   uses the same convention, so the comparisons above are like for like.
2. The full model does not conserve angular momentum exactly: the moment of its element forces is not zero (Belytschko-Lin-Tsay elements
   without the Belytschko-Wong-Chiang warping correction on the warped spherical mesh), about 2.5 % of the spin over a bounce (-0.86 rad/s
   for the throw); spin cannot be validated better than that. The reduced model conserves it.

**Attempts of the reduced model, including failures.** (1) Linearised rigid rotation modes stretch the ball by theta^2 / 2 (strain 3e-4 at
the 0.026 rad of a bounce): replaced by a finite-rotation frame. (2) All 600 elements nonlinear: correct but 15 ms per bounce: replaced by
the near / far split and the mirror half. (3) Explicit penalty contact: e of the throw +1.7 / +0.1 / -1.2 % for 3e5 / 7e5 / 1.5e6 N/m,
penetration 16 to 85 um (2 to 10 % of the flattening), shorter step: rejected. (4) Kinematic contact without regularisation: the Delassus
operator of the contact nodes is singular (the basis cannot move the patch nodes independently), Gauss-Seidel did not converge in 500
sweeps; a 2 x 2 block friction step with radial scaling does not converge to exact Coulomb friction: fixed by the implicit spring and a
scalar-step projection. (5) The Gauss-Seidel sweep order broke the mirror symmetry (v_y up to -11 mm/s, entry 1.8 mm sideways): fixed by
mirror-symmetric impulses. (6) A frequency-filtered basis (modes below 30 or 40 kHz, for a longer step): e +2 to +14 %; the stiff local
flattening shapes are needed. (7) A NumPy product inside the compiled loop ran on 16 BLAS threads (23 ms of CPU for 3 ms of wall time):
removed. (8) 30 / 35 / 40 modes, scaled or unscaled snapshots: e within 1 % for all; 40 scaled has the best kt (used); 30 unscaled is the
fastest (1.7 ms, kt up to 2.8 %).

**OpenMP of the full shell under load** (the sub-agent's own 16 busy processes plus other jobs, load average 22 to 47; results bitwise
identical for any thread count): 8 threads 27 s with the default wait policy, 24 s with `OMP_WAIT_POLICY=active`, 0.24 s with
`OMP_WAIT_POLICY=passive`; 1 thread 0.31 s. Near idle the passive policy is 2 times slower (66 against 32 ms with 8 threads).
`BeerPongSettings.shell_threads = 1` is the robust setting for the full shell (default unchanged, None).

**Citations** (checked on the web by the sub-agent): Farhat, Avery, Chapman, Cortial 2014, IJNME 98(9) 625-662 (ECSW; not needed here:
the near / far split with the mirror symmetry is exact for this case); Hernandez, Caicedo, Ferrer 2017, CMAME 313 687-722 (empirical
cubature with plasticity); Balajewicz, Amsallem, Farhat 2016, IJNME 106(8) 644-663 (reduced contact); Shabana, Dynamics of Multibody
Systems, Cambridge University Press, chapter 5 (floating frame, inertia shape integrals); Jean 1999, CMAME 177 235-257 (non-smooth contact
dynamics); Belytschko, Wong, Chiang 1992, CMAME 96 93-107 (warping correction). From memory, not verified: the LS-DYNA friction spring
stiffness, Belytschko-Leviathan 1993/94, Moreau's sweeping process; the scalar-step projected Gauss-Seidel fixed point being exact Coulomb
friction is the sub-agent's own derivation.

### Real-time factors after the changes

Physics alone, 1 warm-up + 3 repeats, median, 2026-11-12 07:19 to 07:21; GPU idle apart from these runs (nvidia-smi 0 to 1 %), CPU load
average 5.5 to 7.8 on 16 threads from another agent's jobs (so the shell bounce of the reference ran with contended OpenMP threads):

| run | whole run | lattice running | slowest phase | bounce step (host part) | control steps over 8.31 ms |
|---|---|---|---|---|---|
| before (old code, full shell) | 1.434 | 0.759 | settle 0.68 | 36 to 39 ms | 304 of 719 |
| after, full shell (`--ball-model shell`) | 2.291 | 1.236 | splash 1.17 | 35 to 89 ms | 6 to 10 |
| **after, default (reduced ball)** | **2.325** | **1.258** | splash 1.19 | **6.1 to 6.4 ms** | 5 to 9 |

The few steps over the budget are the first lattice step (the CUDA graphs are captured once, 26 to 34 ms) and the ball entry (new graphs for
the 137 obstacle boxes, 9 to 16 ms), plus the bounce with the full shell. Output difference of the default against the old run (the
reduced ball): apex 0.5050 against 0.5103 m, flight to the entry the same (0.967 s), lands in the goblet with one table bounce, floats
14.07 against 14.17 mm above the beer, final distance from the axis 16.9 against 22.2 mm, smallest gap to the glass 12.7 against 7.4 mm.
With the full shell the new code gives the old results exactly.

**New videos of the new default** (the physics changed by the reduced ball): `python examples/c_beer_pong/beer_pong.py --video`, 2026-11-12
08:01 (GPU idle, load average 0.8): `results/throw_dx3mm_rom/` with `states/`, `clips/`, `video_clean.mp4`, `video_detailed.mp4`
(61 frames, main view, real time), `video_slowmo_clean.mp4`, `video_slowmo_detailed.mp4` (94 frames: 30 move in, 34 slow motion of the
reduced-model snapshots, 30 move out) and the stills; physics 2.646 times real time in that run (lattice running 1.429), rendering 13 s.
The close-up stills (`still_closeup_peak.png`) of the reduced and the full model look the same (flattening 0.840 against 0.839 mm). The
old full-shell results and videos stay in `results/throw_dx3mm/`; `beer_pong_clips.py` now re-renders `throw_dx3mm_rom` by default.
Tests: `tests/test_beer_pong_rom.py` (new: the consistency checks of `ball_rom_check.py`, and e, kt, spin, contact time, peak force of
the reduced model against the full shell on the throw), `tests/test_beer_pong.py`, `tests/test_beer_pong_shell.py`: 30 passed, 1 skipped.

## Dynamic-arm video rendered, panel test fixed (2026-11-16, round r)

`results/throw_dx3mm_dyn1116/`: `beer_pong.py --arm dynamic --video --out ...` (the scene of the round-m idle timing: shell FEM ball, beer
LBM 3 mm; landed in the cup, entry 3.467 s), then `beer_pong_clips.py results/throw_dx3mm_dyn1116 --assemble-only` after writing
`panel_speed.json`: `video_clean.mp4`, `video_detailed.mp4` (976 x 1920, 61 frames, 2.03 s at 1x, the arm drawn from the measured joints).
The panel shows one speed only: the physics-only RTF of the separate idle timing run `results/timing_1116m/runs/beer_dyn_1` (2.152x) and its
machine state; the second speed number of the panel ("beer lattice running ...x") was removed (rule: the panel shows the physics-only RTF
only). `tests/test_beer_pong_shell.py::test_status_panel_rows_of_the_detailed_video` failed with `KeyError: 'machine'` since 2026-11-14b:
the test still built the run record of the older panel (keys `load`, `rtf_render`) and asserted the playback row and the speed with
rendering that the rules of 2026-11-14 removed. The code is right; the test now builds the record as `assemble_videos` / `run_summary` do
(`machine` from `machine_state.panel_text`) and checks the current contract (six rows, no playback row, one speed number, the recorded
machine state). `tests/test_beer_pong_shell.py` and `tests/test_beer_pong.py`: all passed, 1 skipped. Backups `.bak_2026-11-16r`.
Candidate Fig. 1 tile: `results/fig1_dyn1116/teaser_beerpong_v2.png`.
