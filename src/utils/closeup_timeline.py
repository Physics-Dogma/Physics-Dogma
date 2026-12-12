"""Timeline of a close-up clip with smooth camera moves (see CLAUDE.md "Deformation close-up", ``src/rendering/camera_move.py``).

A close-up clip is: a move-in (the camera dollies from the main view to the close-up, ``move_s`` of video, eased, the playback rate
ramps from the main clip's rate to the close-up's), the close-up window (strain colours fade in on arrival and out before leaving), and a
move-out (camera and rate back). The first frame of the clip is a main clip frame (same simulated time, main camera) and the last frame
is a main clip frame too, so the cuts into and out of the clip in the assembled video are invisible.

    tl = build_timeline(fps, t_arrive, win_t, main_times, rate_in, rate_out, hold=2)
    tl["t"][k]      simulated time of video frame k      tl["cam"][k]    0 main camera ... 1 close-up camera
    tl["style"][k]  strain colour / line / legend opacity  tl["rate"][k]  simulated s per video s (caption: slow-motion factor 1 / rate)
    tl["t_start"], tl["t_end"]   simulated times of the first and last frame (both are main clip times)
"""

from __future__ import annotations

import numpy as np

from src.rendering.camera_move import FADE_S, MOVE_S, ramp_times, smooth


def move_cover(fps: float, rate0: float, rate1: float, move_s: float = MOVE_S) -> float:
    """Simulated time covered by a move of ``move_s`` of video while the rate goes from ``rate0`` to ``rate1``."""
    n = int(round(move_s * fps))
    return float(ramp_times(0.0, n + 1, fps, rate0, rate1)[-1])


def _snap(times: np.ndarray, t: float, mode: str) -> float:
    """Nearest main clip time at or below ('down'), at or above ('up') ``t`` (clamped to the available range)."""
    i = int(np.searchsorted(times, t))
    if mode == "down":
        j = i if (i < len(times) and times[i] == t) else i - 1
        return float(times[max(j, 0)])
    return float(times[min(i, len(times) - 1)])


def build_timeline(fps: float, t_arrive: float, win_t, main_times, rate_in: float, rate_out: float, hold: int = 1,
                   move_s: float = MOVE_S, fade_s: float = FADE_S) -> dict:
    """Frames of a close-up clip. ``win_t``: simulated times of the close-up window states (increasing, the first is the arrival,
    ``t_arrive``), each shown ``hold`` video frames; ``main_times``: sorted simulated times of the main clip frames (the clip starts and ends
    on two of them); ``rate_in`` / ``rate_out``: playback rate of the main clip before / after (simulated s per video s)."""
    win_t = np.asarray(win_t, float)
    main_times = np.asarray(main_times, float)
    nw = len(win_t) * hold
    rate_win = float((win_t[-1] - win_t[0]) * fps / max(nw - hold, 1)) if len(win_t) > 1 else rate_in
    n = int(round(move_s * fps))
    # move-in: n frames, camera 0 ... (n-1)/n, the window's first frame is the arrival (camera 1); starts on a main clip frame
    tt = ramp_times(0.0, n + 1, fps, rate_in, rate_win)
    t0 = _snap(main_times, t_arrive - tt[-1], "down")
    t_in = t0 + tt[:-1] * (t_arrive - t0) / tt[-1]
    # window
    t_w = np.repeat(win_t, hold)
    # move-out: n frames after the window, camera (n-1)/n ... 0, the last frame is a main clip frame
    tt = ramp_times(0.0, n + 1, fps, rate_win, rate_out)
    t1 = _snap(main_times, win_t[-1] + tt[-1], "up")
    t_out = win_t[-1] + tt[1:] * (t1 - win_t[-1]) / tt[-1]
    t = np.concatenate([t_in, t_w, t_out])
    cam = np.concatenate([[smooth(k / n) for k in range(n)], np.ones(nw), [1.0 - smooth(j / n) for j in range(1, n + 1)]])
    nf = int(round(fade_s * fps))
    sty = np.zeros(len(t))
    for i in range(nw):
        sty[n + i] = min(smooth((i + 1) / nf), smooth((nw - i) / nf))
    rate = np.gradient(t) * fps
    rate[n:n + nw] = rate_win     # inside the window the states change in steps; the nominal rate is the mean
    return dict(t=t, cam=cam, style=sty, rate=rate, t_start=float(t[0]), t_end=float(t[-1]), n_in=n, n_win=nw, n_out=n, rate_win=rate_win)
