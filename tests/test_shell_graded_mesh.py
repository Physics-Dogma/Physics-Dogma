"""Graded can mesh (examples/d_can_crush/can_model.py, README 2026-11-21): default mesh unchanged, conforming 2:1 transition, profile
thickness and material, and the constant strain patch test of the Belytschko-Lin-Tsay element on the transition template."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "d_can_crush"))
sys.path.insert(0, str(ROOT))

import can_model as cm  # noqa: E402
from src.shell import ShellModel, elastic  # noqa: E402
from src.shell.model import element_geometry  # noqa: E402
from src.shell.reference import ReferenceEngine  # noqa: E402

MM = 1e-3


def test_identity_grading_is_the_default_mesh():
    x, q, t, mat, nc, nr = cm.build_can_mesh(1 * MM, 1 * MM, 10 * MM)
    xg, qg, tg, mg, info = cm.build_graded_can_mesh("0:161:1:1", 10 * MM)
    assert np.array_equal(x, xg) and np.array_equal(q, qg) and np.array_equal(t, tg) and np.array_equal(mat, mg)


def test_graded_mesh_is_conforming_and_on_the_reference_lattice():
    x, q, t, mat, nc, nr = cm.build_can_mesh(1 * MM, 1 * MM, 10 * MM)
    for spec in cm.GRADING_PRESETS:
        xg, qg, tg, mg, info = cm.build_graded_can_mesh(spec, 10 * MM)
        assert np.array_equal(xg, x[info["ref_node"]])                     # every node is a reference node
        Q = cm.mesh_quality(xg, qg)
        assert Q["nonmanifold_edges"] == 0 and Q["free_edges"] == 2 * nc   # only the two hole rings are free: no hanging nodes
        assert Q["angle_min"].min() > 39.0 and Q["angle_max"].max() < 141.0     # 45 to 135 degrees on the straight wall, 39.8 to 139.4 in the taper
        assert Q["size_jump"].max() < 2.0 and Q["edge_len_max"].max() < 2.0 * MM + 1e-9
        A = element_geometry(xg, qg)[6]
        A0 = element_geometry(x, q)[6]
        assert abs(A.sum() / A0.sum() - 1) < 1e-3                          # same surface (facets of 2 mm instead of 1 mm)
        assert abs((A * tg).sum() / (A0 * t).sum() - 1) < 1e-3             # same metal volume: thickness follows the profile
        xe = xg[qg]
        nrm = np.cross(xe[:, 2] - xe[:, 0], xe[:, 3] - xe[:, 1])
        c = xe.mean(1)
        wall = (c[:, 2] > 12 * MM) & (c[:, 2] < 100 * MM)
        assert np.all(np.sum(nrm[wall][:, :2] * c[wall][:, :2], 1) > 0)    # outward normals
        assert np.all(mg[c[:, 2] < 122.0 * MM] == 0)


def _transition_patch():
    """Planar patch: 2 fine rows, the 2:1 transition strip, 2 coarse rows (columns 0 to 12 of a 16 column lattice)."""
    cells = [((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)) for j in range(2) for i in range(12)]
    cells += [tuple((P[0], P[1] + 2) for P in c) for c in cm._transition(16, 0, 1, up=True) if max(P[0] for P in c) - min(P[0] for P in c) <= 4
              and max(P[0] for P in c) <= 12 and (max(P[0] for P in c) < 12 or min(P[0] for P in c) >= 8)]
    cells += [((i, j), (i + 2, j), (i + 2, j + 2), (i, j + 2)) for j in (4, 6) for i in range(0, 12, 2)]
    pts = sorted({P for c in cells for P in c})
    idx = {P: k for k, P in enumerate(pts)}
    h = 1e-3
    x = np.array([[P[0] * h, P[1] * h, 0.0] for P in pts])
    q = np.array([[idx[P] for P in c] for c in cells], np.int32)
    return x, q


def test_membrane_patch_test_through_the_transition():
    """Uniaxial tension along either direction: uniform stress in the fine, transition and coarse elements."""
    x, q = _transition_patch()
    assert len(q) == 24 + 18 + 12
    for ax in (0, 1):
        fixv = np.zeros((len(x), 3), bool)
        fixv[:, 2] = True
        lo = x[:, ax] < 1e-9
        fixv[lo, ax] = True
        fixv[np.argmin(x[:, 0] + x[:, 1]), 1 - ax] = True
        m = ShellModel.build(x, q, 1e-4, elastic(70e9, 0.3, 2700), fix_v=fixv, damping=1e5)
        hi = np.nonzero(x[:, ax] > x[:, ax].max() - 1e-9)[0]
        other = x[hi, 1 - ax]
        order = np.argsort(other)
        hi, other = hi[order], other[order]
        w = np.zeros(len(hi))                                               # consistent nodal loads of a uniform edge traction
        seg = np.diff(other)
        w[:-1] += 0.5 * seg
        w[1:] += 0.5 * seg
        sig = 50e6
        m.ext_f[hi, ax] = sig * 1e-4 * w
        e = ReferenceEngine(m)
        e.step(8000)
        e1, e2, _, _, _, _, _ = element_geometry(e.x, q)
        s = np.asarray(e.sig)[:, 2]
        G = (s[:, 0, None, None] * e1[:, :, None] * e1[:, None, :] + s[:, 1, None, None] * e2[:, :, None] * e2[:, None, :]
             + s[:, 2, None, None] * (e1[:, :, None] * e2[:, None, :] + e2[:, :, None] * e1[:, None, :]))
        assert np.allclose(G[:, ax, ax], sig, rtol=3e-3), (ax, G[:, ax, ax].min(), G[:, ax, ax].max())
        assert np.abs(G[:, 1 - ax, 1 - ax]).max() < 3e-3 * sig and np.abs(G[:, 0, 1]).max() < 3e-3 * sig
