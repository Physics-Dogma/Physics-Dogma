"""Smooth camera moves (src/rendering/camera_move.py): self-check of the helper, the schedule of a real-time close-up has no jump."""

import numpy as np

from src.rendering import camera_move as cm


def test_helper_self_check():
    import runpy

    runpy.run_module("src.rendering.camera_move", run_name="__main__")


def test_window_schedule_camera_and_fade_are_continuous():
    a, b, n, nf = 100, 170, 33, 9
    s = [cm.window_schedule(i, a, b, n, nf) for i in range(0, b + n + 20)]
    t, al = np.array([x[0] for x in s]), np.array([x[1] for x in s])
    assert t[:a - n].max() == 0.0 and al[:a].max() == 0.0 and t[b + n - 1:].max() == 0.0 and al[b:].max() == 0.0   # main view, no colours outside
    assert t[a:b].min() == 1.0 and al[a + nf:b - nf].min() == 1.0                                                  # close-up with full colours inside
    assert np.max(np.abs(np.diff(t))) < 0.1 and np.max(np.abs(np.diff(al))) < 0.25                                # no jump in the view
    assert np.all(np.diff(t[a - n:a + 1]) >= 0) and np.all(np.diff(t[b - 1:b + n]) <= 0)                           # dolly in, then out
