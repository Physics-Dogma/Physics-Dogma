"""Reduced model of a shell structure: element block kernel, POD basis, ECSW hyper-reduction and the reduced engine.

Stage 3 and 4 of the reduced can model (``examples/d_can_crush/README.md``, section "Reduced model"). The reduced model keeps the explicit
central difference algorithm of the full shell solver (:mod:`src.shell.reference`), but

* the nodal state (translational and rotational velocities) lives in a POD space: ``[v; w] = Phi qdot``, ``u = Phi_t q``;
* the internal force is evaluated only on a weighted sample of elements (ECSW, Farhat et al. 2014; the elements keep their own stress,
  plastic strain and hourglass history, integrated with the same rate form element kernel as the full model);
* contact with the rigid hand bodies and the table acts on a small set of nodes reconstructed from the modes.

``ElementBlock`` is a subset of the elements of the full model with their state, the numpy element kernel of
:meth:`ReferenceEngine.element_step` (same equations, same results to round-off, tested in ``tests/test_shell_rom.py``).
"""

from __future__ import annotations

import numpy as np

from .model import element_geometry
from .reference import HGV, plane_stress_return


class ElementBlock:
    """A set of elements of a shell model with their stress state. ``geo`` is a dict of the model arrays (``quads, thick, mat, matE, matNu, tab, dep,
    xi, wi, nip, kappa_s, eps`` with ``eps = (eps_t, eps_w, eps_r)``), ``elems`` the element indices (default: all)."""

    def __init__(self, geo: dict, elems: np.ndarray | None = None, x0: np.ndarray | None = None):
        self.elems = np.arange(len(geo["quads"])) if elems is None else np.asarray(elems, np.int64)
        q = np.asarray(geo["quads"])[self.elems]
        self.nodes = np.unique(q)                         # global node indices used by the block (sorted)
        self.quads = np.searchsorted(self.nodes, q)       # local connectivity
        self.thick = np.asarray(geo["thick"], float)[self.elems]
        mat = np.asarray(geo["mat"])[self.elems]
        matE, matNu = np.asarray(geo["matE"], float), np.asarray(geo["matNu"], float)
        self.E = matE[mat]
        self.nu = matNu[mat]
        self.tab = np.asarray(geo["tab"], float)[mat]
        self.dep = np.asarray(geo["dep"], float)[mat]
        self.xi, self.wi, self.nip = np.asarray(geo["xi"], float), np.asarray(geo["wi"], float), int(geo["nip"])
        self.kappa_s = float(geo["kappa_s"])
        self.eps_t, self.eps_w, self.eps_r = [float(a) for a in geo["eps"]]
        M = len(self.elems)
        self.sig = np.zeros((M, self.nip, 3))
        self.ep = np.zeros((M, self.nip))
        self.qs = np.zeros((M, 2))
        self.hgt = np.zeros((M, 2))
        self.hgz = np.zeros(M)
        self.hgr = np.zeros((M, 2))
        self.e1p = np.zeros((M, 3))
        if x0 is not None:
            self.e1p = element_geometry(np.asarray(x0, float)[self.nodes], self.quads)[0]

    def set_state(self, sig, ep, qs, hgt, hgz, hgr, e1p):
        """Load the state of the full model (arrays over all elements of the model); only this block's elements are kept."""
        ix = self.elems
        self.sig, self.ep, self.qs = np.asarray(sig, float)[ix].copy(), np.asarray(ep, float)[ix].copy(), np.asarray(qs, float)[ix].copy()
        self.hgt, self.hgz, self.hgr = np.asarray(hgt, float)[ix].copy(), np.asarray(hgz, float)[ix].copy(), np.asarray(hgr, float)[ix].copy()
        self.e1p = np.asarray(e1p, float)[ix].copy()

    def get_state(self):
        return dict(sig=self.sig.copy(), ep=self.ep.copy(), qs=self.qs.copy(), hgt=self.hgt.copy(), hgz=self.hgz.copy(), hgr=self.hgr.copy(), e1p=self.e1p.copy())

    def step(self, x, v, w, dt, commit: bool = True):
        """Element forces and moments (M, 4, 3) from the block node arrays ``x, v, w`` (``len(self.nodes)`` rows each) for a step of ``dt``;
        with ``commit`` the stress state of the elements advances."""
        q = self.quads
        t = self.thick
        nip = self.nip
        e1, e2, n, xl, bx, by, A = element_geometry(x, q)
        ve, we = v[q], w[q]
        vl = np.stack([np.sum(ve * e1[:, None], 2), np.sum(ve * e2[:, None], 2), np.sum(ve * n[:, None], 2)], 2)
        wl = np.stack([np.sum(we * e1[:, None], 2), np.sum(we * e2[:, None], 2), np.sum(we * n[:, None], 2)], 2)
        c0 = np.sum(self.e1p * e1, 1)
        s0 = np.sum(self.e1p * e2, 1)
        h = np.hypot(c0, s0)
        c0, s0 = c0 / h, s0 / h
        spin = 0.5 * (np.sum(bx * vl[:, :, 1], 1) - np.sum(by * vl[:, :, 0], 1)) * dt
        cm, sm = np.cos(spin), np.sin(spin)
        c = c0 * cm - s0 * sm
        s = s0 * cm + c0 * sm
        cc, ss, cs = c * c, s * s, c * s
        sg = self.sig
        sxx, syy, sxy = sg[..., 0], sg[..., 1], sg[..., 2]
        C, S, CS = cc[:, None], ss[:, None], cs[:, None]
        sg = np.stack([C * sxx - 2 * CS * sxy + S * syy, S * sxx + 2 * CS * sxy + C * syy, CS * (sxx - syy) + (C - S) * sxy], 2)

        def rot2(vv):
            return np.stack([c * vv[:, 0] - s * vv[:, 1], s * vv[:, 0] + c * vv[:, 1]], 1)

        qs, hgt, hgr, hgz = rot2(self.qs), rot2(self.hgt), rot2(self.hgr), self.hgz
        dmx = np.sum(bx * vl[:, :, 0], 1)
        dmy = np.sum(by * vl[:, :, 1], 1)
        dmxy = np.sum(by * vl[:, :, 0], 1) + np.sum(bx * vl[:, :, 1], 1)
        kx = np.sum(bx * wl[:, :, 1], 1)
        ky = -np.sum(by * wl[:, :, 0], 1)
        kxy = np.sum(by * wl[:, :, 1], 1) - np.sum(bx * wl[:, :, 0], 1)
        gx = np.sum(bx * vl[:, :, 2], 1) + wl[:, :, 1].mean(1)
        gy = np.sum(by * vl[:, :, 2], 1) - wl[:, :, 0].mean(1)
        z = 0.5 * t[:, None] * self.xi[None, :]
        de = np.stack([dmx[:, None] + z * kx[:, None], dmy[:, None] + z * ky[:, None], dmxy[:, None] + z * kxy[:, None]], 2) * dt
        E_, nu_ = self.E[:, None], self.nu[:, None]
        G_ = E_ / (2 * (1 + nu_))
        f = E_ / (1 - nu_**2)
        trial = np.stack([sg[..., 0] + f * (de[..., 0] + nu_ * de[..., 1]), sg[..., 1] + f * (de[..., 1] + nu_ * de[..., 0]), sg[..., 2] + G_ * de[..., 2]], 2)
        tab = np.broadcast_to(self.tab[:, None, :], (len(t), nip, self.tab.shape[1]))
        dep = np.broadcast_to(self.dep[:, None], (len(t), nip))
        sig_new, ep_new, _ = plane_stress_return(trial, self.ep, tab, dep, np.broadcast_to(E_, self.ep.shape), np.broadcast_to(nu_, self.ep.shape))
        wt = t[:, None] * self.wi[None, :]
        N3 = np.einsum("ek,ekc->ec", wt, sig_new)
        M3 = np.einsum("ek,ekc->ec", wt * z, sig_new)
        ks = self.kappa_s * (self.E / (2 * (1 + self.nu))) * t
        qs = qs + dt * ks[:, None] * np.stack([gx, gy], 1)
        sx = HGV @ xl[:, :, 0].T
        sy_ = HGV @ xl[:, :, 1].T
        gam = HGV[None, :] - bx * sx[:, None] - by * sy_[:, None]
        Em = self.E / (1 - self.nu**2)
        D = Em * t**3 / 12.0
        kt = self.eps_t * Em * t
        kz = self.eps_w * D / A
        kr = self.eps_r * D
        qt = np.stack([np.sum(gam * vl[:, :, 0], 1), np.sum(gam * vl[:, :, 1], 1)], 1)
        qz = np.sum(gam * vl[:, :, 2], 1)
        qr = np.stack([np.sum(gam * wl[:, :, 0], 1), np.sum(gam * wl[:, :, 1], 1)], 1)
        hgt = hgt + dt * kt[:, None] * qt
        hgz = hgz + dt * kz * qz
        hgr = hgr + dt * kr[:, None] * qr
        fx = A[:, None] * (bx * N3[:, 0:1] + by * N3[:, 2:3]) + gam * hgt[:, 0:1]
        fy = A[:, None] * (by * N3[:, 1:2] + bx * N3[:, 2:3]) + gam * hgt[:, 1:2]
        fz = A[:, None] * (bx * qs[:, 0:1] + by * qs[:, 1:2]) + gam * hgz[:, None]
        my = A[:, None] * (bx * M3[:, 0:1] + by * M3[:, 2:3] + 0.25 * qs[:, 0:1]) + gam * hgr[:, 1:2]
        mx = -A[:, None] * (by * M3[:, 1:2] + bx * M3[:, 2:3] + 0.25 * qs[:, 1:2]) + gam * hgr[:, 0:1]
        fe = fx[:, :, None] * e1[:, None] + fy[:, :, None] * e2[:, None] + fz[:, :, None] * n[:, None]
        me = mx[:, :, None] * e1[:, None] + my[:, :, None] * e2[:, None]
        if commit:
            self.sig, self.ep, self.qs, self.hgt, self.hgz, self.hgr, self.e1p = sig_new, ep_new, qs, hgt, hgz, hgr, e1
        return fe, me
