"""The VBD cloth step: the GPU engine (src/cloth/vbd_warp.py) against its Python reference (src/cloth/vbd.py), and the VBD
iterations against the converged IPC / Newton reference (same incremental potential, src/cloth/reference.py).

The GPU engine computes the membrane, drag and bending terms in float32 from float64 differences (vbd_warp.py), so it agrees
with the float64 Python reference to that round-off (about 1e-7 m per step in the squeezed contact stack below, a fraction of
the barrier gap), not to float64 round-off; with those terms switched to the same values the paths would be identical."""

import numpy as np
import pytest

from src.cloth.mesh import grid_sheet
from src.cloth.params import ClothParams
from src.cloth.reference import PAD, box_obstacle, box_vertices, capsule_obstacle
from src.cloth.vbd import ClothVBDPython, VBDSettings

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="no CUDA device for Warp")

PAD_LO, PAD_HI = (-0.006, -0.006, 0.0), (0.006, 0.006, 0.01)


def _scene():
    """A 7 x 7 sheet folded onto itself on a table (self-contact), a round bar on the single layer and a rounded pad box that
    presses the two layers down while sliding (moving obstacle, friction, edge-edge and corner pairs)."""
    p = ClothParams()
    p.solver.h = 2e-3
    p.solver.integrator = "euler"
    N, L = 7, 0.03
    m = grid_sheet(L, L, N, N)
    X = m.X.copy()
    u = m.uv[:, 0]
    fold = u > L / 2
    X[:, 2] = 1.3e-3
    X[fold, 0] = L - u[fold]
    X[fold, 2] = 3.0e-3
    X[:, 0] += 1e-4 * np.sin(37 * m.uv[:, 1])

    def obst():
        return [box_obstacle([-0.1, -0.1, -0.04], [0.2, 0.2, 0.0]),
                capsule_obstacle([0.025, -0.05, 0.0045], [0.025, 0.05, 0.0045], 0.0024),
                box_obstacle(PAD_LO, PAD_HI, "pad", 1.5e-3, np.eye(3), (0.008, 0.012, 3.75e-3), kind=PAD)]

    def target(k):
        return box_vertices(PAD_LO, PAD_HI, 1.5e-3, np.eye(3), (0.008 + 2e-4 * (k + 1), 0.012, 3.75e-3 - 1e-4 * (k + 1)))
    return p, m, X, obst, target


def test_warp_matches_python_reference():
    from src.cloth.vbd_warp import ClothVBD

    p, m, X, obst, target = _scene()
    a, b = ClothVBDPython(m, p, obst()), ClothVBD(m, p, obst())
    a.x = X
    b.x = X
    for k in range(6):
        tgt = [o.V.copy() for o in a.obstacles]
        tgt[2] = target(k)
        ia = a.step(None, [t.copy() for t in tgt])
        ib = b.step(None, [t.copy() for t in tgt])
        assert ia.n_contacts == ib.n_contacts
        assert np.abs(a.x - b.x).max() < 5e-5
        Fa, Fb = np.array(ia.obstacle_force), np.array(ib.obstacle_force)
        assert np.abs(Fa - Fb).max() < 1e-3 * max(1.0, np.abs(Fa).max())
    Sa, Sb = a.condensed_tangent([2]), b.condensed_tangent([2])
    assert np.abs(Sa - Sb).max() < 1e-3 * np.abs(Sa).max()


def test_finger_blocks_match_python_reference():
    """Two-way coupling: two pad boxes as rigid VBD blocks with an arm inertia Ginv (src/cloth/scene.py, _try_vbd)."""
    from src.cloth.vbd_warp import ClothVBD

    p = ClothParams()
    p.solver.h = 1e-3
    p.solver.integrator = "euler"
    m = grid_sheet(0.03, 0.03, 7, 7)
    X = m.X.copy()
    X[:, 2] = 1.3e-3

    def obst():
        return [box_obstacle([-0.1, -0.1, -0.04], [0.2, 0.2, 0.0]),
                box_obstacle(PAD_LO, PAD_HI, "padA", 1.5e-3, np.eye(3), (0.015, 0.015, 1.89e-3), kind=PAD),
                box_obstacle(PAD_LO, PAD_HI, "padB", 1.5e-3, np.eye(3), (0.035, 0.015, 3e-3), kind=PAD)]
    Ginv = np.diag([1.0, 1.0, 2.0, 1.0, 1.0, 1.0]) * 0.5 / 1e-6
    a, b = ClothVBDPython(m, p, obst()), ClothVBD(m, p, obst())
    for c in (a, b):
        c.x = X
        c.set_pads([1, 2], [0, 1])
    for k in range(6):
        tgt = [o.V.copy() for o in a.obstacles]
        tgt[1] = box_vertices(PAD_LO, PAD_HI, 1.5e-3, np.eye(3), (0.015, 0.015, 1.89e-3 - 2e-5 * (k + 1)))
        ia = a.step(None, [t.copy() for t in tgt], pad_Ginv=Ginv)
        ib = b.step(None, [t.copy() for t in tgt], pad_Ginv=Ginv)
        assert np.abs(a.x - b.x).max() < 2e-6
        assert np.abs(a.obstacles[1].V - b.obstacles[1].V).max() < 1e-8
        assert np.abs(ia.obstacle_force[1] - ib.obstacle_force[1]).max() < 1e-3


def test_vbd_converges_to_the_ipc_newton_reference():
    """One step from the same state: with more iterations the VBD state approaches the converged reference's minimiser."""
    from src.cloth.native import ClothNative, available
    from src.cloth.vbd_warp import ClothVBD

    if not available():
        pytest.skip("native IPC engine not built")
    p, m, X, obst, target = _scene()
    p.solver.tol_v, p.solver.tol_f = 1e-7, 1e-9
    p.contact.eps_v = VBDSettings().friction_epsilon     # the same friction smoothing as the VBD solver: the same potential
    r = ClothNative(m, p, obst())
    r.x = X
    tgt = [o.V.copy() for o in r.obstacles]
    tgt[2] = target(0)
    r.step(None, [t.copy() for t in tgt])
    err = []
    for K in (10, 300, 3000):
        # the reference's step moves a vertex by 0.55 mm: a query distance of 4 mm (radius cap 1.3 mm) so that the DAT cap does
        # not stop the iterations short of the minimum (with the scene's 2 mm, cap 0.43 mm, VBD stays 0.45 mm away: DAT damping)
        c = ClothVBD(m, p, obst(), settings=VBDSettings(iterations=K, friction_epsilon_pad=p.contact.eps_v, r_query=4e-3))
        c.x = X
        c.step(None, [t.copy() for t in tgt])
        err.append(np.abs(c.x - r.x).max())
    assert err[2] < err[0] and err[2] < 5e-5
