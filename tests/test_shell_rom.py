"""Reduced shell model (src/shell/rom.py): the element block kernel equals the reference engine's element step."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples" / "d_can_crush"))


def _model():
    import can_model as cm
    import crush_run as cr

    m, _ = cr.build_can_model(8e-3, 8e-3, 1.0, 1e-6, 0.1, "random", 1, 0.2, 0.2, (0.02, 0.05, 0.05), foot_height=10e-3)
    return m


def _geo(m):
    return dict(quads=m.quads, thick=m.thick, mat=m.mat, matE=m.matE, matNu=m.matNu, tab=m.tab, dep=m.dep, xi=m.xi, wi=m.wi, nip=m.nip,
                kappa_s=m.kappa_s, eps=(m.eps_t, m.eps_w, m.eps_r))


def test_element_block_equals_reference_element_step():
    from src.shell.reference import ReferenceEngine
    from src.shell.rom import ElementBlock

    m = _model()
    eng = ReferenceEngine(m)
    rng = np.random.default_rng(1)
    blk = ElementBlock(_geo(m), x0=m.x0)
    sub = ElementBlock(_geo(m), elems=np.arange(0, m.n_elem, 7), x0=m.x0)
    dt = 1e-7
    for step in range(6):
        v = rng.normal(size=(m.n_nodes, 3)) * 0.5
        w = rng.normal(size=(m.n_nodes, 3)) * 20.0
        x = eng.x + dt * v
        fe_ref, me_ref = eng.element_step(x, v, w, dt)
        fe, me = blk.step(x[blk.nodes], v[blk.nodes], w[blk.nodes], dt)
        assert np.allclose(fe, fe_ref, rtol=1e-12, atol=1e-14) and np.allclose(me, me_ref, rtol=1e-12, atol=1e-14)
        fs, ms = sub.step(x[sub.nodes], v[sub.nodes], w[sub.nodes], dt)
        assert np.allclose(fs, fe_ref[sub.elems], rtol=1e-12, atol=1e-14)       # a subset keeps its own history identically
        eng.x = x
    assert np.allclose(blk.sig, eng.sig) and np.allclose(blk.hgr, eng.hgr) and np.allclose(sub.ep, eng.ep[sub.elems])
