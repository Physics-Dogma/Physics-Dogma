"""Checks of the ROV model (examples/o_rov): the Fossen model against the published simulation of von Benzon et al. (2022),
thruster dynamics, restoring forces, tether statics."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_vonbenzon_fig5_reproduced():
    """Our implementation with the published parameters reproduces their simulated surge run (Fig. 5) to within 2 cm rms."""
    import sys
    sys.path.insert(0, str(ROOT))
    from examples.o_rov.validate_model import FIG5, surge_run
    from src.rov.params import von_benzon_2022

    d = json.loads(FIG5.read_text())
    ts, xs = np.array(d["simulation"]["t"]), np.array(d["simulation"]["x"])
    t, x, _ = surge_run(von_benzon_2022(rho=1000.0, g=9.82))
    x = x - np.interp(20.01, t, x)
    m = (ts >= 20.0) & (ts <= 32.5)
    assert np.sqrt(np.mean((np.interp(ts[m], t, x) - xs[m]) ** 2)) < 0.02


def test_thruster_dc_gain_and_zoh():
    from src.rov.sim import _zoh
    from src.rov.thrusters import ThrusterBank, heavy_layout

    bank = ThrusterBank(heavy_layout("published"), -50, 50)
    Ad, Bd = _zoh(0.01)
    x = np.zeros((8, 3))
    cmd = np.linspace(-20, 20, 8)
    for _ in range(300):
        x = x @ Ad.T + np.outer(cmd, Bd)
    assert np.allclose(bank.output(x), cmd, rtol=1e-6, atol=1e-6)


def test_restoring_upright_and_righting():
    from src.rov.fossen import euler_to_quat, quat_to_R, restoring
    from src.rov.params import von_benzon_2022

    P = von_benzon_2022(rho=1000.0, g=9.82)
    g0 = restoring(P, np.eye(3))
    assert np.allclose(g0, 0.0, atol=1e-9)                       # neutral, CB above CG: no moment upright
    g = restoring(P, quat_to_R(euler_to_quat(0.0, 0.2, 0.0)))   # pitched nose up
    assert g[4] > 0                                              # g enters with + on the left side: restoring moment is -g[4]


def test_tether_hangs_still_without_current():
    from src.rov.current import ConstantCurrent
    from src.rov.tether import Tether, TetherParams

    T = Tether(TetherParams(length=10.0, n_seg=10), anchor=np.array([0.0, 0.0, 0.0]), end=np.array([6.0, 0.0, 0.0]), sag=3.0)
    c = ConstantCurrent()
    for _ in range(9000):                                        # 90 s: the cable swings, drag damps it
        T.step(0.01, np.array([6.0, 0, 0]), np.array([6.0, 0, 0]), c, 0.0)
    assert np.abs(T.v).max() < 0.05
    assert np.all(np.isfinite(T.x))


def _t200():
    import pytest

    from src.rov.thrusters import T200_PROP
    if not T200_PROP.exists():
        pytest.skip("run examples/o_rov/t200_propeller.py first")
    return json.loads(T200_PROP.read_text())


def test_t200_model_reproduces_the_bollard_data():
    """J = 0: the motor + propeller model against Blue Robotics' data at the battery's voltages (12 to 16 V)."""
    d = _t200()
    for v in ("12", "14", "16"):
        assert d["J0_validation"][v]["T_err_rms_of_max"] < 0.06
        assert d["J0_validation"][v]["rpm_err_rms_of_max"] < 0.04
    # the BEMT of the bare rotor against the measured bollard coefficients: torque within 10 %, thrust within 25 % (the duct)
    b, m = d["bollard_bemt_bare_rotor"], d["bollard_measured"]
    assert abs(b["KQ0_fwd"] / m["KQ0_fwd"] - 1) < 0.1 and abs(abs(b["KQ0_rev"]) / m["KQ0_rev"] - 1) < 0.1
    assert abs(b["KT0_fwd"] / m["KT0_fwd"] - 1) < 0.25 and abs(abs(b["KT0_rev"]) / m["KT0_rev"] - 1) < 0.1


def test_propeller_bank_static_map_and_thrust_at_speed():
    import sys
    sys.path.insert(0, str(ROOT))
    from src.marine.propeller import Propulsor
    from src.rov.thrusters import PropellerBank, heavy_layout

    _t200()
    bank = PropellerBank(heavy_layout("published"), 14.8)
    f = np.array([20.0, -15.0, 5.0, -2.0, 30.0, -25.0, 1.0, 0.0])
    bank.set_command(f)
    p = Propulsor(bank.prop.ow, bank.prop.m, 8, bank.prop.rho)
    p.steady(bank.Vcmd, np.zeros(8))
    assert np.allclose(p.T, f, atol=0.05)
    # advancing in the thrust direction lowers the thrust, against it raises it (reverse inflow)
    T0 = p.T.copy()
    p.steady(bank.Vcmd, 0.5 * np.sign(f))
    assert (np.abs(p.T[f != 0]) < np.abs(T0[f != 0])).all()
    # the reaction torques of the pairs cancel in yaw for a pure heave command of the vertical thrusters
    tau = bank.tau_from(np.array([0, 0, 0, 0, -10, 10, 10, -10.0]), np.array([0, 0, 0, 0, -0.1, 0.1, 0.1, -0.1]))
    assert abs(tau[5]) < 1e-9
