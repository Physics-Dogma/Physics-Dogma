"""Mass source and sink ports of the free-surface LBM (wall cells with a prescribed velocity): the delivered volume rate,
mass conservation, and the Warp engine against the C++ reference."""

import numpy as np
import pytest

from src.lbm import LBMSimulation, lattice_units
from src.native import backends

DX = 4e-3


def _box(backend, steps=400):
    """Water 5 cm deep in a 6 x 6 x 20 cm box; a sink (3 x 3 cells, bottom) and a source (a disc in the lid, a short
    tube of solid cells around it, liquid in the hole) with a nominal 0.1 m/s each."""
    if not backends.backend_available(backend, "lbm"):
        pytest.skip(f"{backend} backend not available")
    u = lattice_units(DX, u_char=1.0, warn=False)
    sim = LBMSimulation((0, 0, 0), (0.06, 0.06, 0.2), units=u, backend=backend, num_threads=2)
    X, Y, Z = np.meshgrid(*sim.cell_centers(), indexing="ij")
    hole = np.hypot(X - 0.03, Y - 0.03) <= 0.006
    tube = Z > 0.19
    phi = np.where(tube & hole, 1.0, sim.fill_box((0, 0, 0), (0.06, 0.06, 0.05)))
    sim.set_fluid(phi=phi, solid=tube & ~hole, velocity=(0, 0, -0.1))
    cells = sim.set_ports([((0.0, 0.0, -DX), (0.06, 0.06, 0.0), (0, 0, -0.1), (0.03, 0.03, 0.006)),
                           ((0.0, 0.0, 0.2), (0.06, 0.06, 0.2 + DX), (0, 0, -0.1), (0.03, 0.03, 0.006))])
    sim.step(steps)
    return sim, cells


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_ports_deliver_the_prescribed_rate_and_conserve_mass(backend):
    sim, cells = _box(backend)
    assert cells == [9, 9]
    Q = 0.1 * 9 * DX * DX                     # nominal volume rate of each port [m^3/s]
    sink, src = sim.port_volume
    assert sink == pytest.approx(-Q * sim.time, rel=1e-3)     # the sink removes exactly Q
    assert src == pytest.approx(Q * sim.time, rel=0.02)       # the source too, once the liquid in front of it is there
    m = sim.mass_report()
    assert (m["current"] - m["initial"]) / sim.units.rho == pytest.approx(sink + src, abs=2e-9)   # total mass balance


def test_ports_warp_matches_cpu():
    a, _ = _box("cpu")
    b, _ = _box("warp")
    assert np.allclose(a.port_volume, b.port_volume, rtol=1e-4)
    fa, fb = np.asarray(a.fill_fraction, float), np.asarray(b.fill_fraction, float)
    assert abs(fa.sum() - fb.sum()) < 0.5               # cells of 1 each: round-off level and a few interface cells
    assert np.mean(np.abs(fa - fb)) < 2e-3



def _side_sink(backend, steps=6000):
    """Water 4 cells deep in a 6 x 6 x 4 cm box; a sink in the side wall x = 6 cm from 2 cells above the floor to the top
    (its lowest cells reach the second water layer through the diagonal links) draws at 0.2 m/s."""
    if not backends.backend_available(backend, "lbm"):
        pytest.skip(f"{backend} backend not available")
    u = lattice_units(DX, u_char=1.0, warn=False)
    sim = LBMSimulation((0, 0, 0), (0.06, 0.06, 0.04), units=u, backend=backend, num_threads=2)
    sim.set_fluid(phi=sim.fill_box((0, 0, 0), (0.06, 0.06, 4 * DX)))
    v0 = sim.total_mass() / sim.units.rho
    sim.set_ports([((0.06, 0.0, 2 * DX), (0.06 + DX, 0.06, 0.04), (0.2, 0, 0))])
    lowest = 0.0
    for _ in range(steps // 100):
        sim.step(100)
        fl = np.asarray(sim._s.flags())
        ms = np.asarray(sim._s.mass())[:, :, -2][(fl[:, :, -2] & 2) != 0]  # interface cells next to the port wall
        lowest = min(lowest, float(ms.min()) if ms.size else 0.0)
    return sim, v0, lowest


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_sink_cannot_draw_more_than_is_there(backend):
    """2026-11-19 port fix: a sink above the bottom water layer takes at most the water that reaches it (before the fix
    the interface cells next to it were never emptied and it drew without bound, cell masses -30 and below), the cells
    next to it empty normally (mass above -0.05, a full cell holds 1) and the total (lattice + port) stays booked."""
    sim, v0, lowest = _side_sink(backend)
    drawn = -sim.port_volume[0]
    m = sim.mass_report()
    assert 0.4 * v0 < drawn < 0.75 * v0                    # drains the upper layers, leaves the bottom one
    assert lowest > -0.05                                   # no runaway negative interface mass next to the port
    assert (m["current"] - m["initial"]) / sim.units.rho == pytest.approx(-drawn, abs=2e-9)
