"""Smooth camera moves between the main view and a deformation close-up (no hard cut, see CLAUDE.md).

A close-up clip starts at the main camera, dollies in (``blend_camera`` with ``smooth`` easing), stays on the close-up, and dollies
back out to the main camera, so the cuts into and out of it in the assembled video are invisible. For slow-motion close-ups the
playback rate is ramped too (``ramp_times``): simulated time per video second goes smoothly from 1 (real time) to 1 / slow and back,
so nothing jumps in time either. The reference is the story video of visual_force_sensing (``src/grasp/panda_demo.py``).

    times = ramp_times(t0, n=30, fps=30, rate0=1.0, rate1=1 / 333)   # in-move, sim time of each video frame
    cam = blend_camera(main_cam, close_cam, smooth(k / (n - 1)))      # camera of frame k
"""

from __future__ import annotations

import numpy as np

from .scene_renderer import FreeCamera

MOVE_S = 1.0  # default length of a camera move [s of video]
FADE_S = 0.3  # default fade of the strain colours, mesh lines, colour bar and caption [s of video]


def smooth(t: float) -> float:
    """Smoothstep easing on [0, 1] (zero speed at both ends), clipped outside."""
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def blend_camera(a: FreeCamera, b: FreeCamera, t: float) -> FreeCamera:
    """Camera between ``a`` (t = 0) and ``b`` (t = 1): look-at point linear, distance geometric,
    azimuth along the shorter way round, elevation linear (a dolly move, not a cut)."""
    d_az = (b.azimuth - a.azimuth + 180.0) % 360.0 - 180.0
    return FreeCamera(lookat=(1.0 - t) * np.asarray(a.lookat, float) + t * np.asarray(b.lookat, float),
                      distance=float(np.exp((1.0 - t) * np.log(a.distance) + t * np.log(b.distance))),
                      azimuth=a.azimuth + t * d_az, elevation=(1.0 - t) * a.elevation + t * b.elevation,
                      fovy=(1.0 - t) * a.fovy + t * b.fovy)


def ramp_times(t0: float, n: int, fps: float, rate0: float, rate1: float) -> np.ndarray:
    """Simulated time of ``n`` video frames starting at ``t0`` while the playback rate (simulated s per video s) goes from
    ``rate0`` to ``rate1`` with smoothstep easing in log rate (a slow-motion ramp has no jump in speed)."""
    k = np.arange(n)
    lr = np.log(rate0) + np.array([smooth(j / max(n - 1, 1)) for j in k]) * (np.log(rate1) - np.log(rate0))
    dt = np.exp(lr) / fps
    return t0 + np.concatenate([[0.0], np.cumsum(0.5 * (dt[1:] + dt[:-1]))])


def window_schedule(i: int, a: int, b: int, n_move: int, n_fade: int) -> tuple[float, float]:
    """Camera blend ``t`` (0 main view, 1 close-up) and colour opacity ``alpha`` of video frame ``i`` of a real-time close-up that
    holds the close-up camera on frames ``a`` to ``b - 1``: the camera dollies in over the ``n_move`` frames before ``a`` and out over the
    ``n_move`` frames from ``b``; the strain colours, mesh lines, colour bar and caption fade in over ``n_fade`` frames from ``a`` and fade
    out over the ``n_fade`` frames before ``b`` (camera at the main view and no colours outside ``[a - n_move, b + n_move)``)."""
    if i < a:
        t = smooth((i - (a - n_move)) / max(n_move, 1))
    elif i >= b:
        t = 1.0 - smooth((i - b + 1) / max(n_move, 1))
    else:
        t = 1.0
    alpha = min(smooth((i - a) / max(n_fade, 1)), 1.0 - smooth((i - (b - n_fade)) / max(n_fade, 1))) if a <= i < b else 0.0
    return t, alpha


if __name__ == "__main__":
    a = FreeCamera(lookat=np.zeros(3), distance=2.0, azimuth=170.0, elevation=-20.0, fovy=45.0)
    b = FreeCamera(lookat=np.ones(3), distance=0.2, azimuth=-170.0, elevation=-10.0, fovy=45.0)
    assert np.allclose(blend_camera(a, b, 0.0).lookat, a.lookat) and np.isclose(blend_camera(a, b, 1.0).distance, 0.2)
    assert np.isclose(blend_camera(a, b, 0.5).azimuth % 360.0, 180.0)  # shorter way round through 180, not through 0
    t = ramp_times(1.0, 31, 30.0, 1.0, 1e-3)
    assert t[0] == 1.0 and np.all(np.diff(t) > 0) and np.isclose(t[1] - t[0], 1 / 30, rtol=0.02)
    assert np.isclose(t[-1] - t[-2], 1e-3 / 30, rtol=0.05)
    ts = [window_schedule(i, 40, 100, 30, 9) for i in range(0, 140)]
    assert ts[10] == (0.0, 0.0) and ts[139][0] == 0.0 and ts[70] == (1.0, 1.0) and ts[100][0] < 1.0 and ts[40][1] == 0.0
    assert all(abs(ts[k + 1][0] - ts[k][0]) < 0.12 for k in range(139))   # no jump of the camera blend
    print("ok")
