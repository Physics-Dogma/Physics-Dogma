# Torricelli / Bernoulli check of the free-surface LBM: log of every attempt

Script: `scripts/mpm_lbm/validate_lbm_torricelli.py`. Machine: RTX 5070 Ti (Warp backend), idle GPU at the start
(2026-11-18, 0 % utilisation, load average about 1 to 3 from other users' CPU jobs). Water, nu = 1e-6 m^2/s, TRT +
Smagorinsky 0.1, Mach 0.1 at u_char = 1.2 sqrt(2 g (h + z_o)).

Geometry: tank 30 x 30 mm, square orifice d = 6 mm in a vertical plate, orifice centre 15 mm above the floor, catch
box 45 mm long with a sink port in its floor, source port on the back wall of the tank (PI control of the tank mass).

## Attempt 1: plate 1.5 mm (t/d = 0.25), dx = 0.75 mm (d/dx = 8), h = 4 cm, 0.4 s (window 0.2 to 0.4 s)

* Closed orifice, 0.15 s: catch mass change -7e-10 m^3 (no leakage through the plate), tank mass change -5e-10
  (relative), surface std 0.002 mm, largest speed in the tank 5 mm/s (start-up acoustics), mass balance 1e-9.
* Open: v_jet / sqrt(2 g h) = 0.996, but Cd = 0.995 and the jet section was larger than the orifice. Field dump
  (y = centre plane): the 2-cell bore of the orifice is full of liquid moving at the full Bernoulli speed with gauge
  pressure near zero, i.e. the orifice behaved like a short rounded nozzle, no contraction. Liquid also creeps along
  the downstream face of the plate (interface cells on the wall above and beside the hole).
* The jet-speed definition used then (u_x at the centroid, maximum along x, against sqrt(2 g (H - z_c))) mixed u_x with
  the head at the fallen jet height: replaced by |u| at the centroid against sqrt(2 g (H - z_c)) at the same plane
  (Bernoulli along the core streamline, valid wherever the jet pressure is atmospheric), averaged over the planes
  1.5 d to 2.5 d past the plate. u_x / sqrt(2 g h) (h to the orifice centre) is kept as a second number.

## Attempt 2: plate thickness and resolution (h = 4 cm, 0.4 s, window 0.2 to 0.4 s, old jet-speed definition)

| plate | d/dx | t/d | Cv (old def.) | Cd |
|---|---|---|---|---|
| 1.5 mm (2 cells) | 8 | 0.25 | 0.996 | 0.995 |
| 0.75 mm (1 cell) | 8 | 0.125 | 0.994 | 0.966 |
| 0.75 mm (2 cells) | 16 | 0.125 | 0.992 | 0.855 |

Cd falls with refinement (contraction starts to appear), Cv does not move. Decision: plate 0.75 mm (t/d = 0.125, a
thin plate in the textbook sense) at every resolution, d/dx = 8, 16, 24 (dx = 0.75, 0.375, 0.25 mm; the spacings
must divide 0.75 mm, so d/dx = 12 is not possible with this plate).

## Attempt 3: new Cv definition, plate 0.75 mm

* d/dx = 8, h = 3.98 cm: Cv = 1.001 +- 0.007 (u_x based 0.999), Cd = 0.966 +- 0.007, core pressure in the
  plateau +0.04 rho g h, mass balance 5e-7, 1389 MLUPS physics (RTF 0.134).
* d/dx = 16, h = 3.99 cm: Cv = 0.999 +- 0.006 (u_x based 0.998), Cd = 0.855 +- 0.010, mass balance 2e-6,
  1479 MLUPS (RTF 0.0089).
* d/dx = 24, h = 3.99 cm: Cv = 0.999 +- 0.008 (u_x based 0.992), Cd = 0.791 +- 0.005, mass balance 5e-6,
  1252 MLUPS (RTF 0.0015). These three runs are the production runs at h = 4 cm (same code and settings).
* Cd sequence 0.966, 0.855, 0.791 at d/dx = 8, 16, 24: the differences shrink only as a logarithm of the spacing
  would (ratio 1.73 of the successive differences, which is ln 2 / ln 1.5), so the runs are not in an asymptotic
  range and no extrapolated Cd is given.
* Velocity clamp counter (|u_lat| > 0.4): 5e3 (d/dx 16) and 1.3e6 (d/dx 24) cell-steps. Located at d/dx = 16
  (snapshot every 2 ms up to 0.25 s): gas and interface cells of the splash in the catch box (x = 7 to 33 mm past
  the plate), not in the liquid core of the jet where the speed is read.
* Field dump at d/dx = 16 (y = centre plane, 0.25 s): the 2-cell bore is full of liquid; liquid hangs on the
  downstream face of the plate below the lip (4 to 5 cells of interface and liquid cells under the jet) and a film
  sits above the top lip, so the jet does not spring clear of the edge as a real sharp-edged jet does. This is
  the likely reason for the small contraction (no contact-line or separation treatment at a wall in the
  mass-tracking free surface; not an engine bug that can be pointed to, a model limit).

## Attempt 4: Smagorinsky constant at h = 4 cm (plate 0.75 mm)

| Smagorinsky | d/dx | Cv | Cd |
|---|---|---|---|
| 0.05 | 8 | (unstable: jet 3.9 m/s, Q 3.5 times Torricelli, clamped cells) | |
| 0.05 | 16 | (stopped after 9 min, about 10 times slower than normal, diverging) | |
| 0.1 (default) | 8 | 1.001 | 0.966 |
| 0.2 | 8 | 1.007 | 0.889 |
| 0.1 (default) | 16 | 0.999 | 0.855 |
| 0.2 | 16 | 1.021 | 0.829 |

Cd depends on the LES constant as much as on the resolution (8 % at d/dx = 8, 3 % at 16); Cv stays within 2 % of 1.
The production uses the engine default 0.1 (the value of the examples). Cv slightly above 1 (up to 1.02) is not
physical (energy cannot grow along the jet); it sets the measurement and model uncertainty of Cv at about 2 %, the
same size as the textbook departure of Cv from 1, so this check confirms Bernoulli to about 2 % but cannot resolve
the viscous loss of a real orifice.

## Attempt 5: heads 2 to 15 cm at d/dx = 8 (plate 0.75 mm, first production try)

Cv = 1.00, 1.00 at h = 2, 4 cm but 0.90 +- 0.04, 0.72 +- 0.12, 0.67 +- 0.10 at h = 7, 10, 15 cm, Cd 0.99 to 0.88.
Field dump at h = 15 cm: the jet hits the end wall of the catch box (45 mm) and the splash fills the whole catch
box with spray (interface cells up to 30 mm high on the plate face and around the jet); the centroid window then
held spray and the measured jet "speed" was polluted. Superseded (files in `superseded/`).

Two changes: (1) the jet window follows the jet from plane to plane (square of d + 5 cells about the previous
centroid, starting on the orifice axis) instead of a fixed band; (2) an outflow port on the end wall of the catch
box (floor to 21 mm, drawing at sqrt(2 g h)) takes the jet out of the lattice without a splash.
Separating the two at d/dx = 8: tracked window alone, h = 15 cm: Cv 0.936 +- 0.033, Cd 0.864 +- 0.035 (block values
0.80 to 0.94); h = 7 cm: Cv 0.974, Cd 0.898. With the end port as well: h = 15 cm: Cv 0.979 +- 0.008, Cd 0.957 +- 0.009;
h = 4 cm: Cv 1.007, Cd 0.976 (0.966 without the port). The splash back disturbs the outflow itself, not only the
measurement, so the end port is kept.

Side effect of the end port: the interface cells next to it run at the velocity clamp (|u_lat| = 0.4; about 600 of
the 900 cells above 0.3 in a snapshot at h = 15 cm are in the last column next to the port, flag interface + port
neighbour). The velocity clamp counter therefore grows to millions of cell-steps. They are 45 mm from the measured
jet, and the mass balance stays at 1e-5 to 5e-5 of the liquid mass. A sink port facing interface cells drawing at
about the jet speed is outside the use the port documentation describes (a source needs a liquid cell in front); I
did not dig into the engine: reported as an observation, not as a confirmed bug.

## Attempt 6: production with the end-wall outflow port (stopped, superseded/endport/)

Started 2026-11-18 23:03 EST; d/dx = 8 (5 heads, draining) and d/dx = 16 at h = 2 cm were done when the closed-orifice
check of this version showed a problem and the chain was stopped:

* closed orifice, 0.15 s: the catch box held a 3 mm pool of 4.05 mL; the end-wall port (drawing at 0.89 m/s) reported
  22 mL drawn and the liquid mass of the catch box went to -18 mL (series 4.05, 2.49, 0.51, -2.05, -4.95, -8.69,
  -13.04, -18.02 mL every 20 ms, the draw accelerating). The total mass balance (lattice + port) stays at 2e-6, so
  the port books exactly what it takes, but it takes it from interface cells that the engine never turns into gas
  next to a port, which go to large negative mass.

## Attempt 7: long catch box with the floor sink only (stopped after a check)

End port removed; the catch box made long enough for the jet to land in the pool (sqrt(2 g h) sqrt(2 (z_o - pool) / g)
+ 25 mm). d/dx = 8: h = 15 cm: Cv 1.010 +- 0.008, Cd 0.970 +- 0.012 (the splash at the far end no longer reaches the
jet); h = 4 cm: Cv 1.011, Cd 0.987. But a new diagnostic (sum of negative interface mass) gave 7 % (h = 4 cm) and
10 % (h = 15 cm) of the tank liquid mass. Located (h = 4 cm, d/dx = 8): all in interface cells in the bottom layer of
the catch box, next to the floor sink port, cell masses down to -33 (lattice units; a full cell holds 1), growing
steadily with time. It stays with the sink velocity set to zero (the port cells are still ports) and also with the
tank raised on a 9 mm block and a 10 mm deep pool over the sink (gas and interface cells appear in the bottom two
layers under the pool, flags with bits 32 and 64 set). The source port in the tank (facing liquid) shows nothing:
no negative cells in the tank, no interface cell there with mass above its density.

Suspected engine problem (not fixed, src/ untouched): interface cells next to a port are never converted to gas
(engine_api.py port docs), and next to a sink, or a port at zero velocity under a moving pool, their mass runs
negative without bound while the total mass stays booked. Evidence above; reproduction: diag4.py logic, i.e.
Rig(0.75 mm, h = 4 cm) with a floor port over the catch box, sum mf[mf < 0 & INTERFACE] every 40 ms.

## Attempt 8: production without any port in the catch box (log_production.txt)

Geometry for every run from here on: the tank stands on a 9 mm solid block (tank floor z = 9 mm, orifice centre
z_o = 24 mm), the catch box floor is z = 0 with a 3 mm pool at the start and no port: it is long enough for the jet
to land in the pool with 25 mm to spare and to hold the outflow of the run (a sqrt(2 g h) t_end for the steady
runs, A (h0 - h1) for the draining run) within a 12 mm rise of the pool (orifice bottom at 21 mm). Only port: the
source in the tank. Check at d/dx = 8: h = 15 cm: Cv 1.000 +- 0.005, Cd 0.968 +- 0.018, negative mass 9e-5 of the
tank mass, mass balance 1e-6; h = 4 cm: Cv 1.016 +- 0.008, Cd 1.006 +- 0.008, negative mass 2e-4.

Chain (started 2026-11-18 23:10 EST): check at d/dx = 8; steady d/dx = 8 (5 heads) and draining (12 to 3 cm)
at d/dx = 8; steady d/dx = 16 (5 heads); steady d/dx = 24 at h = 2, 4, 7 cm (10 and 15 cm left out for compute
time; h = 15 cm would take about 40 min alone).

Draining run at d/dx = 8 (12 cm to 3 cm, catch box 225 mm): sqrt(h) fell at 0.037, 0.035, 0.034 m^0.5 per 0.5 s up
to t = 1.5 s (h = 5.8 cm) and then slowed (0.025, 0.011, 0.008 per 0.5 s; h = 4.6, 4.2, 3.8 cm at 2.0, 2.5, 3.0 s).
Stopped by hand at t = 3 s (23:29) to keep the compute budget; no file written. The cause of the slow-down was not
seen (no pool diagnostic then); a pool diagnostic next to the plate was added and the draining run is redone from
12 to 5 cm after the steady runs (see below).

Attempt 8 status when it was stopped (23:40, change of plan): d/dx = 8 at 5 heads done (Cv 0.97 to 1.016, Cd 0.97 to
1.006); d/dx = 16 at 2, 4, 7, 10 cm done (Cv 0.985 to 1.014, Cd 0.85 to 0.87, the Cd block values falling by 3 to 6 %
inside the 0.2 to 0.4 s window, i.e. not steady yet); d/dx = 24 not run. Files: superseded/small_rig_6mm/ (runs,
log, metrics, figure) and superseded/validate_lbm_torricelli_small_rig.py (the script that made them).

## Change of plan (user request, 2026-11-18 23:40): one simple draining case that runs in real time

Reason: the user asked for a simpler check whose setup runs at least in real time (project rule "everything real
time"). Bernoulli and Torricelli are scale-free, so the rig was scaled up until a 5 mm lattice puts 8 cells across
the orifice. The fine-resolution chain (pids 23281, prod2.sh, prod3.sh, all mine) was stopped.

New rig (script rewritten, docstring has the details): tank 160 x 160 mm on a one-cell floor plate with a 40 mm
square orifice in its centre (A / a = 16), catch box of the same footprint 360 mm below, no ports. The tank drains
from h = 25 cm to 4 cm (about 2.2 s); h is measured to the plate mid-plane from the surface columns more than
1.25 d from the orifice axis. Jet speed: |u| at the centroid of the falling jet, planes 1.5 d to 2.5 d below the
plate, against sqrt(2 g (H - z)) with H taken one transit time earlier. Q = -dV/dt of the tank liquid. Analysis
over h = 6 to 22 cm, after 0.3 s.

Machine: GPU idle before each run (nvidia-smi 0 %, 15 MiB; one stale first reading showed 100 % at 195 MHz idle
clock); CPU load average about 8 from eight python processes of another job on the machine (not mine, untouched).

| attempt | lattice | u_lat jet | RTF physics | Cv | Cd | notes |
|---|---|---|---|---|---|---|
| 9a | 5 mm (d/dx 8) | 0.07 | 0.96 | 1.019 (no lag correction) | 1.022 | h over all columns; below real time |
| 9b | 5 mm | 0.07, 20 ms sampling | 0.94 | 1.020 (no lag) | 1.021 | h away from the dip: no change in Cd, so the dip was not the issue; sampling interval does not matter (step overhead bound, 780 to 800 MLUPS on 131k cells) |
| 9c | 5 mm | 0.085 | 1.17 | 1.018 (1.027 without lag) | 0.997 | production real-time lattice |
| 9d | 5 mm | 0.05 | 0.69 | 1.022 (1.032 without lag) | 1.037 | Mach check (mach_check/): Cv not a Mach effect |
| 9e | 2.5 mm (d/dx 16) | 0.085 | 0.09 | 1.008 (1.016 without lag) | 0.880 | resolution check |

Transit-lag correction: the water on the measuring planes left the orifice about 0.04 s earlier, when the surface
was up to 5 mm higher; using the surface height of that earlier time lowers Cv by about 1 %. Applied in the
analysis (no rerun); both values are stored in metrics.json.

Torricelli (sqrt(h) against t over h = 6 to 22 cm): R^2 0.99978 (d/dx 8) and 0.99998 (16); fitted slope against the
slope from the run's own mean Cd: -0.7 % and -1.6 %; h(t) from Torricelli with that Cd within 2.7 and 2.2 mm of
the simulation. This is a consistency check (the same run gives Cd), not an independent one. Cd is not constant:
1.03 to 0.98 (d/dx 8) and 0.91 to 0.86 (d/dx 16) from h = 8 to 20 cm. Part of the rise at small heads is the
unsteadiness of the draining (decelerating flow, about d / (2 (A / a) h) = 1.5 % at h = 8 cm), part is the plate
thickness (h is to the plate mid-plane; at the exit face h is 2.5 mm larger, 1.5 % in Cd at 8 cm).

Cd stays far above the sharp-edge 0.61: the staircase box orifice at 8 or 16 cells does not produce the sharp-edge
vena contracta; it moves towards it with refinement (1.00 to 0.88 here; 0.97, 0.86, 0.79 at 8, 16, 24 cells on the
small rig). Nothing was tuned.

## Videos (user request, 2026-11-19 00:12)

`scripts/mpm_lbm/torricelli_video.py`, outputs in `video/` (see `video/README.md`). Same 5 mm draining run, measured every video frame
(174 steps) and continued to h = 1 cm (3.24 s). This run: physics RTF 1.19 (machine idle at the start: load 0.3, GPU 0 %), Cd 0.997,
Cv 1.019, mass change 5e-6. Videos 3.27 s at 29.95 frames/s, 1x.
