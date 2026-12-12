"""Fast checks of the RO purifier example (examples/b_bluevua): scene setup, schedule, and a few control steps with both
lattices running (coarse lattice, so that it takes seconds)."""

import numpy as np
import pytest

from src.grasp.purifier_scene import PurifierSettings, PurifierSim
from src.native import backends


def _sim(**kw):
    be = "warp" if backends.backend_available("warp", "lbm") else "cpu"
    if not backends.backend_available(be, "lbm"):
        pytest.skip("no LBM backend")
    return PurifierSim(PurifierSettings(dx=0.008, dx_tank=0.008, backend=be, threads=2, **kw))


def test_setup_numbers_of_the_cad():
    s = _sim()
    assert s.Q == pytest.approx(1.7e-3 / 330)
    assert s.level_max == pytest.approx(0.17888, abs=1e-4)          # MAX line of the carafe, 1700 ml
    assert 1e3 * s.Q / s.A_in == pytest.approx(0.542, abs=0.001)       # level rise [mm/s]
    assert s.L_line > 1.0 and s.transit == pytest.approx(s.L_line / s.v_tube, abs=s.dt)
    assert s.V_tank0 == pytest.approx(0.07 * 0.2 * 0.236, rel=0.05)
    assert s.phase_at(0.0) == "idle" and s.phase_at(s.t_press0 + 0.1) == "press"


def test_pump_draws_q_and_the_carafe_receives_it_after_the_transit():
    s = _sim()
    while s.t < s.t_src + 1.0:
        s.step()
    assert s.drawn == pytest.approx(s.Q * (s.t - s.t_pump), rel=1e-3)
    # the source is the virtual nozzle, a free fall from the nozzle tip after the line's transit
    fall = s.flight_time(s.z_nozzle)
    src = s.src_volume
    assert src == pytest.approx(s.Q * (s.t - s.t_src - fall), rel=0.08, abs=2e-6)
    L = s.arrays()
    assert np.abs(L["mass_rel_tank"]).max() < 1e-5 and np.abs(L["mass_rel_carafe"]).max() < 1e-5   # lattice mass vs ports
    assert np.abs(L["mass_total_rel"]).max() < 0.02                                                 # tank + carafe + line
    assert max(L["jet_r_exit"]) < s.ri
    fr = s.build_frame()
    assert len(fr.fluids) > 20 and len(fr.particles) >= 1
    assert any(f.name == "Stream" for f in fr.fluids)


def test_ballistic_stream_is_free_fall_with_continuity():
    s = _sim()
    assert s.v0 == pytest.approx(s.Q / (np.pi * 0.004 ** 2))
    z = np.array([s.z_tip, s.z_tip - 0.1, s.z_tip - 0.23])
    v, r = s.stream_speed(z), s.stream_radius(z)
    assert v[0] == pytest.approx(s.v0) and v[2] == pytest.approx(np.sqrt(s.v0 ** 2 + 2 * 9.81 * 0.23))
    assert np.pi * r ** 2 * v == pytest.approx(np.full(3, s.Q))         # continuity: the stream carries exactly Q
    assert s.flight_time(z[2]) == pytest.approx((v[2] - s.v0) / 9.81)


def test_virtual_nozzle_rises_with_the_water_and_keeps_the_volume():
    s = _sim(flow_lpm=1.7)      # the old 60 s fill: the first rebuild comes within 25 s of flow
    n0, v_before = s.carafe.shape[2], None
    while s.t < s.t_src + 25.0 and not s.rebuilds:
        s.step()
    assert s.rebuilds and s.carafe.shape[2] > n0
    r = s.rebuilds[0]
    assert abs(r["volume_new_ml"] - r["volume_old_ml"]) < 1e-3 * r["volume_old_ml"] + 1e-3
    assert s.z_top - s.surface_under_jet() > 0.5 * s.settings.nozzle_gap_min
