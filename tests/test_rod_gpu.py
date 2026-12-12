"""GPU hair solver (src/rod/hair_gpu.py) against the CPU reference (src/rod/system.py, cpp/rod).

* the residual (inertia, gravity, stretching, bending with natural curvature, twisting, Sucker-Brauer drag, IMC
  fibre-fibre contact and regularised friction) against RodSystem.residual at the same perturbed state with contacts:
  float32 round-off of the largest term;
* the bending and twisting blocks (gradient, full and Gauss-Newton Hessian) against der.grad_hess_bend / grad_hess_twist;
* a run of clamped fibres without contact and one with fibres in contact against the native reference with the same
  substeps: the sweeps converge to its solution (the error falls with the number of sweeps);
* the vectorised bending strain of the hair scene against its per-fibre function.
"""

import numpy as np
import pytest

from src.native.warp_util import available as warp_available
from src.rod import der as Dm
from src.rod.forces import ContactParams
from src.rod.native import NativeRodSystem, available as native_available
from src.rod.system import Clamp, NewtonSettings, RodParams, RodSystem

pytestmark = pytest.mark.skipif(not warp_available(), reason="no CUDA device for Warp")

HAIR = RodParams(radius=35e-6, E=3.5e9, G=1.0e9, rho=1300.0)
AIR = (1.204, 1.81e-5)


def _fibres(n_f=3, n=20, L=0.08, gap=60e-6, kappa=5.0, tilt=0.0):
    """n_f hanging fibres, roots `gap` apart along y (70 um fibres), natural curvature in different planes (released
    straight, they bend towards their arcs and touch when the gap is small)."""
    rods = []
    for f in range(n_f):
        s = np.linspace(0.0, L, n + 1)
        x = np.stack([tilt * s * (f - 1), f * gap + 0.0 * s, -s], 1)
        a = 2.0 * np.pi * f / n_f
        nrm = np.array([np.cos(a), np.sin(a), 0.0])
        rest = ((1 - np.cos(kappa * s))[:, None] / kappa * nrm + (np.sin(kappa * s) / kappa)[:, None] * np.array([0, 0, -1.0]), nrm)
        rods.append((x, HAIR, nrm, rest))
    return rods


def _make(cls, rods, contact=True, mu=0.2, **kw):
    cp = ContactParams(n_quad=4, delta_s=5e-7, nu=1e-3, k_rod=2.0 if contact else 0.0, mu_rod=mu, self_skip=1, skin=3e-4)
    S = cls(rods, air=AIR, contact=cp, **kw)
    for k, (x, par, d1, rest) in enumerate(rods):
        S.add_clamp(Clamp(k, x[:2], d1, np.eye(3), np.zeros(3)))
    return S


def test_residual_matches_reference():
    from src.rod.hair_gpu import GpuHairRods

    rods = _fibres(gap=55e-6)
    G = _make(GpuHairRods, rods)
    P = _make(RodSystem, rods)
    rng = np.random.default_rng(3)
    dt = 1.25e-4
    q0 = P.q.copy()
    v0 = rng.normal(0.0, 0.05, q0.shape)
    v0[P.fixed] = 0.0
    q = q0 + dt * v0 + rng.normal(0.0, 3e-7, q0.shape)
    q[P.fixed] = q0[P.fixed]
    Rref, _, scale, aux = P.residual(q, q0, v0, dt, jacobian=False)
    Rg, n_act = G.residual_at(q, q0, v0, dt)
    assert aux["stats"]["n_rr"] > 0 and n_act == aux["stats"]["n_rr"]      # contacts were evaluated, the same pairs
    free = ~P.fixed
    err = np.abs(Rg - Rref)[free].max()
    print("residual: max |R_gpu - R_ref|", err, "largest term", np.abs(Rref[free]).max(), "contacts", n_act)
    assert err < 3e-7 * np.abs(Rref[free]).max()


def test_bend_twist_blocks_match_reference():
    import warp as wp

    from src.rod import hair_gpu as H

    @wp.kernel
    def k(inp: wp.array(dtype=wp.vec3), sc: wp.array(dtype=float), hm: int, outg: wp.array(dtype=H.vec4), outh: wp.array(dtype=H.mat44)):
        Ga, Gb, Gc, Haa, Hab, Hbb, Hbc, Hcc, E = H.bend_twist_blocks(inp[0], inp[1], inp[2], inp[3], inp[4], inp[5], sc[0], sc[1],
                                                                   sc[2], sc[3], sc[4], sc[5], sc[6], hm)
        outg[0] = Ga
        outg[1] = Gb
        outg[2] = Gc
        outh[0] = Haa
        outh[1] = Hab
        outh[2] = Hbb
        outh[3] = Hbc
        outh[4] = Hcc

    rng = np.random.default_rng(0)
    x = np.array([[0, 0, 0.0], [0.004, 0.001, -0.003], [0.007, -0.001, -0.007]]) + rng.normal(0, 1e-4, (3, 3))
    t = Dm.tangents(x)
    d1 = np.zeros((2, 3))
    for j in range(2):
        a = np.cross(t[j], [0.3, 1.0, 0.2])
        d1[j] = a / np.linalg.norm(a)
    th = np.array([0.3, -0.2])
    m1, m2 = Dm.material_frames(d1, t, th)
    kbar, l_i, EI, GJ, mbar, ref = np.array([0.02, -0.01]), 4.7e-3, 4.1e-9, 2.4e-9, 0.01, 0.05
    Gb_, Hb_, _ = Dm.grad_hess_bend(x[0], x[1], x[2], m1[0], m2[0], m1[1], m2[1], kbar, l_i, EI)
    Gt_, Ht_, _ = Dm.grad_hess_twist(x[0], x[1], x[2], th[0], th[1], ref, mbar, l_i, GJ)
    Gref, Href = Gb_ + Gt_, Hb_ + Ht_
    inp = wp.array(np.stack([x[1] - x[0], x[2] - x[1], m1[0], m2[0], m1[1], m2[1]]).astype(np.float32), dtype=wp.vec3)
    mtw = th[1] - th[0] + ref
    sc = wp.array(np.array([kbar[0], kbar[1], l_i, EI, mtw, mbar, GJ], np.float32))
    for hm in (2, 1):
        og = wp.zeros(3, dtype=H.vec4)
        oh = wp.zeros(5, dtype=H.mat44)
        wp.launch(k, 1, inputs=[inp, sc, hm, og, oh])
        g = og.numpy()
        G11 = np.concatenate([g[0], g[1], g[2][:3]])
        assert np.abs(G11 - Gref).max() < 2e-5 * np.abs(Gref).max()
        h = oh.numpy()
        blocks = {(0, 0): h[0], (0, 4): h[1], (4, 4): h[2], (4, 8): h[3][:, :3], (8, 8): h[4][:3, :3]}
        if hm == 2:            # the full Hessian, block by block (the (a, c) block is not formed)
            for (r0, c0), B in blocks.items():
                ref_b = Href[r0:r0 + B.shape[0], c0:c0 + B.shape[1]]
                assert np.abs(B - ref_b).max() < 2e-4 * np.abs(Href).max(), (r0, c0)
        else:                  # Gauss-Newton: symmetric positive semi-definite, close to the full one here
            for B in (h[0], h[2]):
                assert np.allclose(B, B.T, atol=1e-6 * np.abs(B).max())
                assert np.linalg.eigvalsh(0.5 * (B + B.T)).min() > -1e-6 * np.abs(B).max()


@pytest.mark.skipif(not native_available(), reason="src/rod/_rod_native not built")
@pytest.mark.parametrize("contact", [False, True])
def test_steps_converge_to_reference(contact):
    """Clamped fibres released from their straight start and swung sideways; the reference: native engine, implicit
    Euler with the same substeps (Newton to its tolerance). The GPU sweeps converge to it: the error falls with the
    sweeps. Contact with friction off: under block Jacobi, sticking friction between fibres (stiff against the nodes'
    inertia) converges slowly at violent contact onsets (research.md 8.4); friction is checked by the residual test and
    the scene validation (validate_gpu.py)."""
    from src.rod.hair_gpu import GpuHairRods

    nsub, nsteps = 8, 6 if contact else 40
    rods = _fibres(gap=80e-6 if contact else 2e-3)
    kw = {"mu": 0.0} if contact else {}
    ref = _make(NativeRodSystem, rods, contact=contact, newton=NewtonSettings(min_cut=3), **kw)
    gpus = {sw: _make(GpuHairRods, rods, contact=contact, substeps=nsub, sweeps=sw, max_cut=0, res_tol=1e30, **kw)
            for sw in (1, 8, 32)}
    pos = np.ones(ref.ndof, bool)
    for r in ref.rods:
        pos[r["off"] + 3:r["off"] + r["ndof"]:4] = False
    n_rr = 0
    for k in range(nsteps):
        p = np.array([0.0, 0.004 * np.sin(2 * np.pi * 3.0 * (k + 1) * 1e-3), 0.0])
        ref.set_all_clamp_poses(np.eye(3), p)
        n_rr = max(n_rr, ref.step(1e-3)["stats"]["n_rr"])
        for G in gpus.values():
            G.set_all_clamp_poses(np.eye(3), p)
            G.step(1e-3)
    errs = {sw: np.abs(G.q_vector() - ref.q)[pos].max() for sw, G in gpus.items()}
    print("contact", contact, "pairs", n_rr, "position error after", nsteps, "steps:", errs)
    if contact:
        assert n_rr > 0
    assert errs[32] < errs[8] < errs[1]
    assert errs[32] < (1e-6 if contact else 1e-9)


def test_deformation_all_matches_per_fibre():
    from src.rod.hair_scene import HairScene, HairSettings

    sc = HairScene(HairSettings(variant="long", n_fibres=4, native=None))
    from src.robot.coupling import DynamicPanda  # noqa: F401  (the scene builds without planning the arm)

    R = np.eye(3)
    sc.build(R, np.array([0.45, 0.0, 0.5]))
    for _ in range(20):
        sc.rods.step(1e-3)
    a = sc.deformation_all()
    b = np.stack([sc.deformation(k) for k in range(4)])
    assert np.allclose(a, b, rtol=1e-9, atol=1e-15)
