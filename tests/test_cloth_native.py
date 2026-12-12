"""The native cloth step (cpp/cloth) against the Python reference (src/cloth/reference.py): same algorithm, the results agree to the
solver tolerance (positions to 1e-7 m over many steps with contact, self-contact, friction, moving obstacles)."""

import numpy as np
import pytest

from src.cloth.mesh import grid_sheet
from src.cloth.native import ClothNative, available
from src.cloth.params import ClothParams
from src.cloth.reference import PAD, ClothReference, box_obstacle, capsule_obstacle

pytestmark = pytest.mark.skipif(not available(), reason="native cloth module not built (scripts/build/build_cloth_native.py)")


def _pair(obstacles_fn, mesh_fn, params=None):
    return (ClothReference(mesh_fn(), params or ClothParams(), obstacles_fn()), ClothNative(mesh_fn(), params or ClothParams(), obstacles_fn()))


def _params(integrator):
    p = ClothParams()
    p.solver.integrator = integrator
    return p


@pytest.mark.parametrize("integrator", ["euler", "bdf2"])
def test_drop_over_table_edge_with_self_contact(integrator):
    """Implicit Euler: the same iterations, positions to round-off. BDF2: round-off decides some line-search tests differently
    (energies summed in another order), both converge, positions within a few Newton tolerances (tol_v h = 5e-6 m per step)."""
    a, b = _pair(lambda: [box_obstacle([-0.3, -0.3, -0.04], [0.0, 0.3, 0.0])], lambda: grid_sheet(0.1, 0.1, 9, 9, origin=(-0.03, -0.05, 0.01)),
                 _params(integrator))
    for k in range(40):
        ia, ib = a.step(), b.step()
        assert ia.converged and ib.converged
        if integrator == "euler":
            assert ia.newton == ib.newton
    tol = 1e-7 if integrator == "euler" else 5e-5
    assert np.abs(a.x - b.x).max() < tol
    for k in ("E_end", "W_drag", "W_slip", "W_obst"):
        assert abs(getattr(ia, k) - getattr(ib, k)) < (1e-12 if integrator == "euler" else 1e-6)


def test_round_rail():
    a, b = _pair(lambda: [capsule_obstacle([0, -0.1, 0], [0, 0.1, 0], 0.01)], lambda: grid_sheet(0.06, 0.06, 7, 7, origin=(-0.03, -0.03, 0.0105)),
                 _params("euler"))
    for _ in range(15):
        ia, ib = a.step(), b.step()
        assert ia.converged and ib.converged
    assert np.abs(a.x - b.x).max() < 1e-7


def test_moving_rounded_boxes_squeeze_and_condensed_tangent():
    """Two rounded boxes (finger pads) close on a hanging strip from both sides and squeeze it; forces and the joint condensed
    stiffness of the two boxes agree."""
    def obst():
        return [box_obstacle([-0.01, -0.012, -0.03], [0.01, -0.004, 0.0], "l", 1e-3, kind=PAD),
                box_obstacle([-0.01, 0.004, -0.03], [0.01, 0.012, 0.0], "r", 1e-3, kind=PAD)]

    def mesh():
        return grid_sheet(0.04, 0.04, 6, 6, origin=(-0.02, 0.0, -0.035), axes=[[1, 0], [0, 0], [0, 1]])

    p = _params("euler")
    p.solver.gravity = (0.0, 0.0, 0.0)
    a, b = _pair(obst, mesh, p)
    for k in range(30):
        d = min(1e-4 * (k + 1), 0.0034)
        T = [a.obstacles[0].V * 0 + box_obstacle([-0.01, -0.012 + d, -0.03], [0.01, -0.004 + d, 0.0], radius=1e-3).V,
             box_obstacle([-0.01, 0.004 - d, -0.03], [0.01, 0.012 - d, 0.0], radius=1e-3).V]
        ia, ib = a.step(obstacle_targets=T), b.step(obstacle_targets=T)
        assert ia.converged == ib.converged and ia.blocked == ib.blocked
    assert abs(ia.obstacle_force[0][1]) > 0.1
    assert np.allclose(np.array(ia.obstacle_force), np.array(ib.obstacle_force), rtol=1e-4, atol=1e-6)
    Sa, Sb = a.condensed_tangent([0, 1]), b.condensed_tangent([0, 1])
    assert np.allclose(Sa, Sb, rtol=1e-5, atol=1e-6 * np.abs(Sa).max())
    assert np.abs(Sa[1, 4]) > 0.3 * np.abs(Sa[1, 1])          # the cross term of a squeezed layer is as large as the direct one
