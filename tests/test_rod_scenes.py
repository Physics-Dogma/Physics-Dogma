"""Thread and hair scenes (src/rod/thread_scene.py, src/rod/hair_scene.py): short runs on the native engine; the thread
rests on the table without sinking into it, the pads close on it with the Franka Hand's 30 N, the hair's force on the
clamp is its weight at rest, the two-way coupling reaches the arm."""

import numpy as np
import pytest

from src.rod.native import available

pytestmark = pytest.mark.skipif(not available(), reason="src/rod/_rod_native not built")


def test_thread_rests_and_is_gripped():
    from src.rod.thread_scene import ThreadScene, ThreadSettings

    sc = ThreadScene(ThreadSettings(preroll=0.3))
    sc.settle()
    X = sc.rods.x_of(0)
    on = X[:, 0] < sc.s.x_edge - 0.07             # behind the edge the overhang lifts the thread (up to 0.25 mm)
    assert np.all(np.abs(X[on, 2] - sc.par.radius) < 0.1 * sc.par.radius)      # lying on the table, no sinking
    sc.plan()
    sc.t = 3.9                                   # jump the reference to the end of the descent (arm still at its start)
    sc.robot.z[:7] = sc.traj(3.9)[0]
    from src.rod.arm_scene import pad_poses

    for b, (c, R) in zip(sc.pad_ids, pad_poses(sc.robot, sc.pads)):
        sc.rods.bodies[b].set_pose(c, R)
        sc.rods.bodies[b].commit()
    for _ in range(700):                          # close (grasp mode) and press
        info = sc.step()
        sc.record_log(info)
    assert sc.log["grip_N"][-1] == pytest.approx(30.0, rel=0.02)
    assert max(sc.log["coupling_iters"]) <= 4
    assert sc.log["pen_max"][-1] < sc.par.radius


@pytest.mark.parametrize("variant", ["straight", "curly", "long"])
def test_hair_weight_on_clamp(variant):
    from src.rod.hair_scene import HairScene, HairSettings

    sc = HairScene(HairSettings(variant=variant, n_fibres=8, preroll=1.0, t_end=1.0))
    sc.plan()
    sc.settle()
    for _ in range(200):
        info = sc.step()
        sc.record_log(info)
    w = sum(r["rhoA"] * L for r, L in zip(sc.rods.rods, sc.lengths)) * 9.80665
    assert w == pytest.approx(sc.hair_weight())
    F = np.array(sc.log["clamp_F"][-50:]).mean(axis=0)
    assert F[2] == pytest.approx(-w, rel=0.05)                     # hanging still: the clamp carries the hair's weight
    assert abs(F[0]) < 0.05 * w and abs(F[1]) < 0.05 * w
