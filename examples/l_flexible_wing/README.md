# flexible_wing

RC glider with a flexible wing through gusts, a turn, turbulence and a 2 g pull-up (`flexible_wing.py`; see `examples/README.md`).

Videos (`results/gusts/`, from `states/` and `clips/`, see `wing_clips.py`):

* `video_clean.mp4` / `video_detailed.mp4`: the naive simulator video: fixed follow camera, real time, no zoom, no close-up, no mesh lines
  (the detailed one has the status panel). The wing carries the panel-strain heat map, true scale.
* `video_closeup_*.mp4`, `video_slowmo_*.mp4`: the first-gust close-up alone (zoom in, dark mesh lines, zoom out), real time and 6 times
  slower (smooth rate ramp; the panel shows the live rate). `clean` has no text.
* Earlier videos: `video_*_old_slowmotion.mp4` (6x slow-motion close-up inside the video), `video_*_old_realtime_zoom.mp4` (real-time close-up inside).

## Self-verifying modal wing (default)

The modal wing (6 clamped modes per half) checks itself every step against the full FE beam
(`src/aero/flexwing/adaptive.py`): the residual of the full beam equations at the lifted modal state (same Newmark step,
same lattice, gravity and apparent-mass loads, same rigid-body accelerations), the exact one-step error
`||delta_u||_A = ||r||_{A^-1}` and a rigorous global bound of the structural subproblem in the energy norm, and a
quasi-static estimate `l . K^-1 r` of the root bending moment and tip deflection errors. When the estimate or the
one-step error exceeds 0.25 % of the 1 g trim value (the discretisation uncertainty of the full FE beam), the step is
re-solved with the full beam, its snapshot is added to the basis (mass inner product, modes kept, incremental POD,
at most 24 per half) and the state is re-projected.

    python examples/l_flexible_wing/flexible_wing.py                 # adaptive ROM (default)
    python examples/l_flexible_wing/flexible_wing.py --no-adaptive   # pure modal ROM -> results/gusts_modal
    python examples/l_flexible_wing/flexible_wing.py --tol 0.01      # accepted error 1 %
    python examples/l_flexible_wing/validate_adaptive.py --stage run && python examples/l_flexible_wing/validate_adaptive.py --stage report

Whole flight (gusts, 360 deg turn, turbulence, dive, 2 g pull-up, glide), against the full FE beam coupled run, root
bending moment error relative to the 1 g value, physics real-time factor (one thread, load 4 to 6):

| model | FE steps | basis per half | root moment error max / rms | tip error max | RTF |
|---|---|---|---|---|---|
| full FE beam | all | 100 | 0 | 0 | 3.5 |
| pure modal ROM | 0 | 6 | 4.5 to 9.1 % / 2.3 to 2.6 % | 1.06 % | 4.1 |
| adaptive ROM (default) | 10 | 16 | 0.99 % (0.70 % after the first second) / 0.05 to 0.08 % | 0.07 % | 3.7 |

The rigorous bounds hold for the structural subproblem (the full beam driven by the ROM's loads), not for the
aeroelastic and flight coupling, and the global one is 1e2 to 1e5 times the error. The structure is a small part of the
step here (the lattice dominates), so the adaptive check gives up most of the ROM's small speed-up. Details, derivation
and all attempts: `results/validation/adaptive_rom/flexible_wing.md`. The videos in `results/gusts/` are from the earlier
pure modal run.
