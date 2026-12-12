"""The purifier's button press on the dynamic arm (src/grasp/purifier_dynamic.py), arm alone (no lattices, about 5 s)."""

import numpy as np
import pytest

from src.grasp.purifier_dynamic import press_arm_only


@pytest.fixture(scope="module")
def press():
    A = press_arm_only()
    A.advance_to(5.5)
    return A, A.summary(A.t3)


def test_guarded_press_reaches_the_force_before_the_pump(press):
    A, S = press
    p = S["press"]
    assert p["guard_reached_before_pump"] and not p["travel_limit_hit"]
    assert A.t2 < p["t_first_contact_s"] < p["t_guard_s"] < A.t3
    assert p["F_est_at_guard_N"] >= A.cfg.F_stop
    assert p["peak_contact_force_other_geoms_N"] == 0.0          # only the start button is touched
    assert p["peak_contact_force_any_N"] < 70.0
    assert p["est_vs_true_max_abs_diff_N"] < 1e-3                 # joint-torque wrench estimate = contact force


def test_franka_limits_and_no_saturation(press):
    A, S = press
    lim = S["franka_limits"]
    assert lim["reference"]["within_limits"] and lim["measured"]["within_limits"]
    assert max(S["tau_peak_over_limit"]) < 1.0
    assert all(sum(v) == 0 for v in S["limit_hits_periods"].values())


def test_arm_comes_to_rest_after_the_retreat(press):
    A, S = press
    assert S["t_at_rest_not_stepped_after_s"] is not None
    assert np.abs(A.robot.zd).max() < A.cfg.sleep_tol
    assert np.linalg.norm(A.pad_point() - A.p_away) < 1e-4
