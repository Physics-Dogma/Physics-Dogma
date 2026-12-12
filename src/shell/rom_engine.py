"""Reduced (POD-Galerkin) engine of the shell solver on Warp: the nodal state lives in a POD space, the element stresses are the full model's.

State ``q`` (displacement coefficients) and ``qd`` (their half step rate). Per step: nodal ``x, v, w`` from the modes (``x = x0 + Pt q``, ``v = Pt qd``,
``w = Pr qd``), the element kernel of :mod:`.warp_engine` (rate form stresses, plasticity, hourglass states, unchanged), the nodal internal force
and moment, penalty contact of a node set with the planes and the rigid bodies, the projection of the nodal forces on the modes, and the explicit
update of ``q`` with the reduced mass matrix. The time step is not limited by the element size (the high frequency modes are not in the basis),
only by the largest reduced frequency and the contact penalty.

The interface is that of :class:`WarpEngine` (a subclass), so ``examples/d_can_crush/can_crush.py`` runs unchanged with ``--backend rom``.
"""

from __future__ import annotations

import copy

import numpy as np

from ..native.warp_util import warp
from .warp_engine import WarpEngine, body_sdf, element_kernel, pre_step, pre_step_bodies

wp = warp()

NCH = 128   # node chunks of the projection reduction


@wp.kernel
def recon_kernel(pt: wp.array2d(dtype=float), pr: wp.array2d(dtype=float), q: wp.array(dtype=float), qd: wp.array(dtype=float), r: int,
                 x0: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    sx = wp.vec3(0.0, 0.0, 0.0)
    sv = wp.vec3(0.0, 0.0, 0.0)
    sw = wp.vec3(0.0, 0.0, 0.0)
    for j in range(r):
        qj = q[j]
        dj = qd[j]
        for c in range(3):
            a = pt[3 * i + c, j]
            sx[c] = sx[c] + a * qj
            sv[c] = sv[c] + a * dj
            sw[c] = sw[c] + pr[3 * i + c, j] * dj
    x[i] = x0[i] + sx
    v[i] = sv
    w[i] = sw


@wp.kernel
def node_force_kernel(fe: wp.array(dtype=wp.vec3), me: wp.array(dtype=wp.vec3), node_ptr: wp.array(dtype=wp.int32), node_list: wp.array(dtype=wp.int32),
                      fc: wp.array(dtype=wp.vec3), fn: wp.array(dtype=wp.vec3), mn: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    fi = wp.vec3(0.0, 0.0, 0.0)
    mi = wp.vec3(0.0, 0.0, 0.0)
    for jj in range(node_ptr[i], node_ptr[i + 1]):
        c = node_list[jj]
        fi = fi + fe[c]
        mi = mi + me[c]
    fn[i] = fc[i] - fi
    mn[i] = -mi
    fc[i] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def contact_kernel(cnodes: wp.array(dtype=wp.int32), x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                   mass: wp.array(dtype=float), node_thick: wp.array(dtype=float), clamp: wp.array(dtype=float), dt_arr: wp.array(dtype=float),
                   kn: float, zeta: float, vreg: float, npl: int, pp: wp.array(dtype=wp.vec3), pn: wp.array(dtype=wp.vec3), pv: wp.array(dtype=wp.vec3),
                   pmu: wp.array(dtype=float), plast: wp.array(dtype=wp.vec3), nb: int, bp: wp.array(dtype=wp.vec3), bR: wp.array(dtype=wp.mat33),
                   bh: wp.array(dtype=wp.vec3), br: wp.array(dtype=float), bv: wp.array(dtype=wp.vec3), bmu: wp.array(dtype=float),
                   blf: wp.array(dtype=wp.vec3), blm: wp.array(dtype=wp.vec3), fc: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    i = cnodes[t]
    dt = dt_arr[0]
    xi = x[i] + dt * v[i]
    vi = v[i]
    m = mass[i]
    f = wp.vec3(0.0, 0.0, 0.0)
    if clamp[i] > 0.0:
        f = f - kn * (x[i] - x0[i]) - 2.0 * zeta * wp.sqrt(kn * m) * vi
    c_n = 2.0 * zeta * wp.sqrt(kn * m)
    for p in range(npl):
        nrm = pn[p]
        g = wp.dot(xi - pp[p], nrm) - 0.5 * node_thick[i]
        if g < 0.0:
            vrel = vi - pv[p]
            vn = wp.dot(vrel, nrm)
            fn_ = wp.max(kn * (-g) - c_n * wp.min(vn, 0.0), 0.0)
            vt = vrel - vn * nrm
            vtn = wp.length(vt)
            ft = -pmu[p] * fn_ * wp.tanh(vtn / vreg) / wp.max(vtn, 1.0e-30) * vt
            fp = fn_ * nrm + ft
            f = f + fp
            wp.atomic_add(plast, p, -fp)
    for b in range(nb):
        sd, nrm = body_sdf(xi, bp[b], bR[b], bh[b], br[b])
        g = sd - 0.5 * node_thick[i]
        if g < 0.0:
            vrel = vi - bv[b]
            vn = wp.dot(vrel, nrm)
            fn_ = wp.max(kn * (-g) - c_n * wp.min(vn, 0.0), 0.0)
            vt = vrel - vn * nrm
            vtn = wp.length(vt)
            ft = -bmu[b] * fn_ * wp.tanh(vtn / vreg) / wp.max(vtn, 1.0e-30) * vt
            fp = fn_ * nrm + ft
            f = f + fp
            wp.atomic_add(blf, b, -fp)
            wp.atomic_add(blm, b, wp.cross(x[i] - bp[b], -fp))
    fc[i] = f


@wp.kernel
def project_partial(pt: wp.array2d(dtype=float), pr: wp.array2d(dtype=float), fn: wp.array(dtype=wp.vec3), mn: wp.array(dtype=wp.vec3), r: int, nn: int,
                    per: int, part: wp.array2d(dtype=float)):
    tid = wp.tid()
    j = tid % r
    ch = tid // r
    s = float(0.0)
    for k in range(per):
        i = ch * per + k
        if i < nn:
            a = fn[i]
            b = mn[i]
            for c in range(3):
                s += pt[3 * i + c, j] * a[c] + pr[3 * i + c, j] * b[c]
    part[ch, j] = s


@wp.kernel
def reduce_partial(part: wp.array2d(dtype=float), nch: int, fr: wp.array(dtype=float)):
    j = wp.tid()
    s = float(0.0)
    for c in range(nch):
        s += part[c, j]
    fr[j] = s


@wp.kernel
def integrate_reduced(minv: wp.array2d(dtype=float), fr: wp.array(dtype=float), r: int, dt_arr: wp.array(dtype=float), q: wp.array(dtype=float),
                      qd: wp.array(dtype=float)):
    j = wp.tid()
    dt = dt_arr[0]
    a = float(0.0)
    for k in range(r):
        a += minv[j, k] * fr[k]
    d = qd[j] + dt * a
    qd[j] = d
    q[j] = q[j] + dt * d


class RomEngine(WarpEngine):
    name = "rom"

    def __init__(self, model, rom_path, dt: float = 5.0e-6, kappa: float = 0.25, zeta: float = 0.5, use_graph: bool = True, safety_dt: float = 1.6, kappa_s=None, eps_scale=None):
        m = copy.copy(model)
        m.self_contact = False
        if kappa_s is not None:
            m.kappa_s = float(kappa_s)
        if eps_scale is not None:
            m.eps_t, m.eps_w, m.eps_r = [e * float(eps_scale) for e in (m.eps_t, m.eps_w, m.eps_r)]
        super().__init__(m, use_graph, pair_capacity=1)
        self.sc = False
        z = np.load(rom_path)
        self.r = r = int(z["modes"])
        d = self.dev
        self.pt = wp.array(np.ascontiguousarray(z["Pt"], np.float32), dtype=float, device=d)
        self.pr = wp.array(np.ascontiguousarray(z["Pr"], np.float32), dtype=float, device=d)
        # modal mass scaling: the modes whose elastic frequency exceeds the stability limit of the step are made heavier (their dynamics is quasi static
        # for the loading rates of the scenarios), like the selective mass scaling of the full model but in the reduced space
        self.rom_dt = float(dt)
        Mr, Kr = np.asarray(z["Mr"], np.float64), np.asarray(z["Kr"], np.float64)
        Lc = np.linalg.cholesky(Mr)
        Li = np.linalg.inv(Lc)
        w2, U = np.linalg.eigh(Li @ Kr @ Li.T)
        V = Li.T @ U                                     # V^T Mr V = I, V^T Kr V = diag(w2)
        wc2 = (safety_dt / self.rom_dt) ** 2
        ms = np.maximum(1.0, np.maximum(w2, 0.0) / wc2)
        self.mode_freq_hz = np.sqrt(np.maximum(w2, 0.0)) / (2 * np.pi)
        self.n_scaled_modes = int((ms > 1.0).sum())
        self.mass_added_reduced = float(np.sum(ms - 1.0) / len(ms))
        Minv = (V * (1.0 / ms)[None, :]) @ V.T
        Mih = (V * (ms ** -0.5)[None, :]) @ V.T
        self.minv = wp.array(np.ascontiguousarray(Minv, np.float32), dtype=float, device=d)
        self.x0d = wp.array(np.ascontiguousarray(m.x0, np.float32), dtype=wp.vec3, device=d)
        assert np.allclose(z["x0"], m.x0, atol=1e-9), "the reduced model belongs to another undeformed can (placement differs)"
        self.cnodes_np = np.asarray(z["cnodes"], np.int32)
        self.cnodes = wp.array(self.cnodes_np, dtype=wp.int32, device=d)
        self.nc = len(self.cnodes_np)
        self.q = wp.zeros(r, dtype=float, device=d)
        self.qd = wp.zeros(r, dtype=float, device=d)
        self.fr = wp.zeros(r, dtype=float, device=d)
        self.fnode = wp.zeros(self.N, dtype=wp.vec3, device=d)
        self.mnode = wp.zeros(self.N, dtype=wp.vec3, device=d)
        self.per = -(-self.N // NCH)
        self.part = wp.zeros((NCH, r), dtype=float, device=d)
        self.clamp = wp.zeros(self.N, dtype=float, device=d)
        self.zeta = float(zeta)
        self.kappa = float(kappa)
        # penalty stiffness from the stability of the contact oscillator in the reduced space (largest eigenvalue of Minv^1/2 Pt_C^T Pt_C Minv^1/2)
        Pt = np.asarray(z["Pt"], np.float64).reshape(self.N, 3, r)[self.cnodes_np]
        Kc = np.einsum("ncj,nck->jk", Pt, Pt)
        self.lambda_c = float(np.linalg.eigvalsh(Mih @ Kc @ Mih).max())
        self.set_dt(dt)
        self.kn = float(self.kappa * 4.0 / (self.rom_dt**2 * self.lambda_c))
        self.vreg = float(getattr(m, "contact_vreg", 0.01))

    # ------------------------------------------------------------------ steps
    def _recon(self):
        wp.launch(recon_kernel, dim=self.N, inputs=[self.pt, self.pr, self.q, self.qd, self.r, self.x0d, self.x, self.v, self.w], device=self.dev)

    def _one_step(self):
        m = self.m
        d = self.dev
        wp.launch(pre_step, dim=max(self.P, 1), inputs=[self.pp, self.pv, self.dt_arr, self.plast, self.pimp, self.dtl, self.P, self.cpot], device=d)
        if self.NB:
            wp.launch(pre_step_bodies, dim=self.NB, inputs=[self.bp, self.bpd, self.bv, self.dt_arr, self.blf, self.blm, self.bimp, self.bimpm, self.bdtl], device=d)
        self._recon()
        wp.launch(element_kernel, dim=self.E, inputs=[
            self.x, self.v, self.w, self.quads, self.thick, self.mat, self.matE, self.matNu, self.tab, self.dep, self.ntab,
            self.xi, self.wi, self.nip, float(m.kappa_s), float(m.eps_t), float(m.eps_w), float(m.eps_r), self.dt_arr, self.sig,
            self.ep, self.qs, self.hgt, self.hgz, self.hgr, self.e1p, self.fe, self.me, self.eel], device=d)
        wp.launch(contact_kernel, dim=self.nc, inputs=[
            self.cnodes, self.x, self.x0d, self.v, self.mass, self.node_thick, self.clamp, self.dt_arr, self.kn, self.zeta, self.vreg, self.P,
            self.pp, self.pn, self.pv, self.pmu, self.plast, self.NB, self.bp, self.bR, self.bh, self.br, self.bv, self.bmu, self.blf, self.blm, self.fc], device=d)
        wp.launch(node_force_kernel, dim=self.N, inputs=[self.fe, self.me, self.node_ptr, self.node_list, self.fc, self.fnode, self.mnode], device=d)
        wp.launch(project_partial, dim=NCH * self.r, inputs=[self.pt, self.pr, self.fnode, self.mnode, self.r, self.N, self.per, self.part], device=d)
        wp.launch(reduce_partial, dim=self.r, inputs=[self.part, NCH, self.fr], device=d)
        wp.launch(integrate_reduced, dim=self.r, inputs=[self.minv, self.fr, self.r, self.dt_arr, self.q, self.qd], device=d)

    def _block(self):
        for _ in range(self.block):
            self._one_step()

    # ------------------------------------------------------------------ interface
    def positions(self):
        self._recon()
        return self._np(self.x)

    def velocities(self):
        self._recon()
        return self._np(self.v)

    def stable_dt(self, safety=0.8):
        return self.rom_dt

    def set_free(self, free_v, free_w):
        """Clamped nodes (zero translational freedom) are held by a penalty spring (the clamp of the base ring in the poke scenario)."""
        c = (np.asarray(free_v)[:, 0] == 0.0).astype(np.float32)
        self.clamp.assign(c)
        if c.any():
            missing = np.setdiff1d(np.flatnonzero(c > 0), self.cnodes_np)
            assert len(missing) == 0, "clamped nodes outside the contact set"

    def energies(self):
        self._recon()
        return super().energies()
