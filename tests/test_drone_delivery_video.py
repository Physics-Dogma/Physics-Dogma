"""Edit plan of the drone_delivery videos (examples/k_drone_delivery/drone_clips.py): the camera moves, the hold, the seams."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "k_drone_delivery"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import drone_clips as dc  # noqa: E402
from src.rendering.camera_move import blend_camera, window_schedule  # noqa: E402


def _reader(t_settled=11.28, t_climb=15.28):
    return SimpleNamespace(index={"meta": {"dt": 0.01, "t_settled": t_settled, "t_climb": t_climb, "t_contact": 10.7}})


def test_schedule_order_and_hold():
    fps = 1.0 / (dc.STRIDE * 0.01)
    sc = dc.schedule(_reader(), fps)
    dt = dc.STRIDE * 0.01
    assert sc["i0"] * dt >= 11.28 - 0.05                      # the zoom starts after the grip force settled (grip in the main view)
    assert abs((sc["b"] - sc["a"]) / fps - dc.HOLD_CLOSE_S) < 0.05   # about 2 s on the close-up
    assert sc["i1"] * dt <= 15.28 + 1e-9                      # the camera is back on the main view when the drone climbs
    assert sc["a"] - sc["i0"] == sc["n_move"] == int(round(fps))   # moves of about 1 s


def test_no_jump_of_the_view():
    fps = 1.0 / (dc.STRIDE * 0.01)
    sc = dc.schedule(_reader(), fps)
    main, close = dc.main_camera(), dc.close_camera(np.array([0.55, 0.0, 0.235]))
    u = [window_schedule(i, sc["a"], sc["b"], sc["n_move"], sc["n_fade"]) for i in range(sc["i0"], sc["i1"] + 1)]
    assert u[0] == (0.0, 0.0) and u[-1][0] == 0.0 and u[-1][1] == 0.0      # clip starts and ends on the main camera, no lines
    assert max(abs(u[k + 1][0] - u[k][0]) for k in range(len(u) - 1)) < 0.1
    c0, c1 = blend_camera(main, close, u[0][0]), blend_camera(main, close, u[-1][0])
    assert np.allclose(c0.lookat, main.lookat) and np.isclose(c1.distance, main.distance)
