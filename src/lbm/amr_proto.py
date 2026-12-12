"""Numpy prototype of the volumetric 2:1 grid refinement (Rohde et al. 2006, in the form of
Schornbaum and Ruede 2016) on a periodic single-phase D3Q19 TRT lattice. Research code: it fixes the
transfer rules that the C++ and Warp engines implement, and measures mass conservation and the
difference to a uniform fine lattice. float64, no free surface.

State convention: f are post-collision populations (shifted by the weights), pull streaming.
Fine array ff covers the whole domain; fine cells inside a coarse block are "ghost" cells that
only receive exploded coarse values (and stream in the first coarse layer A next to the fine region).
"""
from __future__ import annotations

import numpy as np

CX = np.array([0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0])
CY = np.array([0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1])
CZ = np.array([0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1])
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)
Q = 19


def feq_shifted(rho, ux, uy, uz):
    cu = CX[:, None, None, None] * ux + CY[:, None, None, None] * uy + CZ[:, None, None, None] * uz
    usq = 1.5 * (ux**2 + uy**2 + uz**2)
    w = W[:, None, None, None]
    return w * (rho - 1.0) + w * rho * (3.0 * cu + 4.5 * cu**2 - usq)


def moments(f):
    rho = 1.0 + f.sum(0)
    ux = (CX[:, None, None, None] * f).sum(0)
    uy = (CY[:, None, None, None] * f).sum(0)
    uz = (CZ[:, None, None, None] * f).sum(0)
    return rho, ux, uy, uz


def collide(f, tau0, cs, lam, g, boost=None):
    """TRT + Smagorinsky + Guo force; g = lattice acceleration (3,). Returns post-collision f."""
    rho, jx, jy, jz = moments(f)
    Fx, Fy, Fz = rho * g[0], rho * g[1], rho * g[2]
    ux, uy, uz = (jx + 0.5 * Fx) / rho, (jy + 0.5 * Fy) / rho, (jz + 0.5 * Fz) / rho
    feq = feq_shifted(rho, ux, uy, uz)
    tau = tau0 * np.ones_like(rho)
    if cs > 0:
        d = f - feq
        c = lambda a, b: (CX[:, None, None, None] ** a * CY[:, None, None, None] ** b)
        pxx = (CX[:, None, None, None] ** 2 * d).sum(0)
        pyy = (CY[:, None, None, None] ** 2 * d).sum(0)
        pzz = (CZ[:, None, None, None] ** 2 * d).sum(0)
        pxy = (CX[:, None, None, None] * CY[:, None, None, None] * d).sum(0)
        pxz = (CX[:, None, None, None] * CZ[:, None, None, None] * d).sum(0)
        pyz = (CY[:, None, None, None] * CZ[:, None, None, None] * d).sum(0)
        Qn = np.sqrt(pxx**2 + pyy**2 + pzz**2 + 2 * (pxy**2 + pxz**2 + pyz**2))
        tau = 0.5 * (tau0 + np.sqrt(tau0**2 + 18 * np.sqrt(2) * cs**2 * Qn / rho))
    if boost is not None:  # (floor, mask): relaxation time floor in masked cells
        tau = np.where(boost[1], np.maximum(tau, boost[0]), tau)
    wp = 1.0 / tau
    wm = 1.0 / (0.5 + lam / (tau - 0.5))
    uF = ux * Fx + uy * Fy + uz * Fz
    out = np.empty_like(f)
    opp = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17])
    for i in range(Q):
        o = opp[i]
        cu = CX[i] * ux + CY[i] * uy + CZ[i] * uz
        cF = CX[i] * Fx + CY[i] * Fy + CZ[i] * Fz
        fp, fm = 0.5 * (f[i] + f[o]), 0.5 * (f[i] - f[o])
        ep, em = 0.5 * (feq[i] + feq[o]), 0.5 * (feq[i] - feq[o])
        Sp = (1 - 0.5 * wp) * W[i] * (-3 * uF + 9 * cu * cF)
        Sm = (1 - 0.5 * wm) * W[i] * 3 * cF
        out[i] = f[i] - wp * (fp - ep) + Sp - wm * (fm - em) + Sm
    return out


def stream(f):
    return np.stack([np.roll(f[i], (CX[i], CY[i], CZ[i]), axis=(0, 1, 2)) for i in range(Q)])


def up2(a):
    """Replicate a coarse (nx,ny,nz) array to the fine lattice (children)."""
    return a.repeat(2, 0).repeat(2, 1).repeat(2, 2)


def dilate(mask, links=True):
    """Cells with a neighbour (D3Q19 link) in mask (periodic)."""
    out = np.zeros_like(mask)
    for i in range(1, Q):
        out |= np.roll(mask, (CX[i], CY[i], CZ[i]), axis=(0, 1, 2))
    return out


class Uniform:
    def __init__(self, n, tau0, cs, lam, g, f0):
        self.f, self.tau0, self.cs, self.lam, self.g = f0, tau0, cs, lam, g

    def step(self):
        self.f = collide(stream(self.f), self.tau0, self.cs, self.lam, self.g)

    def mass(self):
        return self.f.sum()


class Refined:
    """Coarse blocks given by mask rc (n/2)^3 bool. Fine lattice n^3, coarse lattice (n/2)^3."""

    def __init__(self, rc, tau0, cs, lam, g, f0):
        self.rc = rc.astype(bool)
        self.tau0, self.cs, self.lam, self.g = tau0, cs, lam, g
        self.tau0c = 0.5 + 0.5 * (tau0 - 0.5)
        self.gc = 2.0 * np.asarray(g)
        self.ff = f0.copy()
        # coarse state: average of children (volumetric)
        n = f0.shape[1]
        self.fc = f0.reshape(Q, n // 2, 2, n // 2, 2, n // 2, 2).mean((2, 4, 6))
        self.fine = ~up2(self.rc)  # active fine cells
        # layer A: coarse cells with a D3Q19 neighbour not coarse
        A = self.rc & dilate(~self.rc)
        E = A | (self.rc & dilate(A))  # exploded
        self.A, self.E = A, E
        self.child_A = up2(A)
        self.child_E = up2(E)
        self.stream_mask = self.fine | self.child_A
        self.tau_boost = 0.0
        self.near = self.fine & dilate(~self.fine)
        import os
        if int(os.environ.get('NEAR','1')) == 2:
            self.near = self.fine & dilate(dilate(~self.fine))

    def mass(self):
        # lattice mass in fine-cell volumes; the shift by the weights adds a constant per cell
        return self.ff[:, self.fine].sum() + 8.0 * self.fc[:, self.rc].sum()

    def substep(self):
        s = stream(self.ff)
        c = collide(s, self.tau0, self.cs, self.lam, self.g, boost=((self.tau_boost, self.near) if self.tau_boost else None))
        new = self.ff.copy()
        new[:, self.fine] = c[:, self.fine]
        gs = s[:, self.child_A]
        if self.ghost_force:
            inc = np.zeros_like(s)
            covered = ~self.fine
            for i in range(1, Q):
                srcg = np.roll(covered, (CX[i], CY[i], CZ[i]), axis=(0, 1, 2))
                rate = np.roll(up2(self.rate[i]), (CX[i], CY[i], CZ[i]), axis=(0, 1, 2))
                inc[i] = np.where(srcg, rate, 0.0)
            gs = gs + self.ghost_force * inc[:, self.child_A]
        new[:, self.child_A] = gs
        self.ff = new

    linear = False
    ghost_force = 0.0   # multiple of the first-order force increment 3 w_i c_i . g added to the streamed covered cells

    def _slopes_up(self, a):
        """Linear profile of a coarse field over the children (offsets +-1/4 coarse cell), slope from the
        coarse neighbours: centred, one-sided at the region edge, zero when isolated."""
        add = 0.0
        rc = self.rc
        for ax in range(3):
            hp = np.roll(rc, -1, ax)
            hm = np.roll(rc, 1, ax)
            ap = np.roll(a, -1, ax)
            am = np.roll(a, 1, ax)
            sl = np.where(hp & hm, 0.5 * (ap - am), np.where(hp, ap - a, np.where(hm, a - am, 0.0)))
            off = np.tile(np.array([-0.25, 0.25]), a.shape[ax])
            shape = [1, 1, 1]
            shape[ax] = -1
            add = add + up2(sl) * off.reshape(shape)
        return add

    alpha_e = None   # f_neq rescaling at the explosion (None: plain copy)
    alpha_c = None   # f_neq rescaling at the coalescence (None: plain mean)

    rate = None

    def step(self):
        if self.ghost_force:
            if self.rate is None:
                self.rate = np.zeros_like(self.fc)
            self.fc_prev = self.fc.copy()
        # explosion
        fe = self.fc
        if self.alpha_e is not None:
            rho, jx, jy, jz = moments(self.fc)
            Fx, Fy, Fz = rho * self.gc[0], rho * self.gc[1], rho * self.gc[2]
            eq = feq_shifted(rho, (jx + 0.5 * Fx) / rho, (jy + 0.5 * Fy) / rho, (jz + 0.5 * Fz) / rho)
            fe = eq + self.alpha_e * (self.fc - eq)
        for i in range(Q):
            up = up2(fe[i])
            if self.linear:
                up = up + self._slopes_up(fe[i])
            self.ff[i][self.child_E] = up[self.child_E]
        self.substep()
        self.substep()
        # coarse stream with coalescence
        sc = stream(self.fc)
        n2 = self.fc.shape[1]
        co = self.ff.reshape(Q, n2, 2, n2, 2, n2, 2).mean((2, 4, 6))
        for i in range(1, Q):
            src_coarse = np.roll(self.rc, (CX[i], CY[i], CZ[i]), axis=(0, 1, 2))
            use = self.rc & ~src_coarse
            sc[i][use] = co[i][use]
        cc = collide(sc, self.tau0c, self.cs, self.lam, self.gc)
        self.fc = np.where(self.rc[None], cc, self.fc)
        if self.ghost_force:
            self.rate = np.where(self.rc[None], 0.5 * (self.fc - self.fc_prev), 0.0)

    def to_fine_density(self):
        rf, _, _, _ = moments(self.ff)
        rc, _, _, _ = moments(self.fc)
        return np.where(self.fine, rf, up2(rc))


def admissible(rc):
    """Remove coarse cells until every pair of coarse cells joined by a D3Q19 face-diagonal link has the
    two other cells of their 2x2 rectangle coarse as well. This closure is what makes the fine-to-coarse
    transfer of the diagonal populations consistent (otherwise a fine child pulls from a fine cell whose
    coarse position is not the coarse source and mass leaks at concave corners)."""
    rc = rc.copy()
    while True:
        bad = np.zeros_like(rc)
        for i in range(1, Q):
            if abs(CX[i]) + abs(CY[i]) + abs(CZ[i]) != 2:
                continue
            ax = [a for a, c in enumerate((CX[i], CY[i], CZ[i])) if c != 0]
            s = lambda m, a: np.roll(m, int((CX[i], CY[i], CZ[i])[a]), axis=a)  # value at C - c_a... (roll shifts forward)
            # S = C - c_i  <=> np.roll(rc, c_i)[C] ; partners: C - c_a e_a for the two axes
            S = np.roll(rc, (CX[i], CY[i], CZ[i]), axis=(0, 1, 2))
            P1 = s(rc, ax[0])
            P2 = s(rc, ax[1])
            viol = rc & S & ~(P1 & P2)
            bad |= viol | np.roll(viol, (-CX[i], -CY[i], -CZ[i]), axis=(0, 1, 2))
        if not bad.any():
            return rc
        rc &= ~bad


# ---- variant with bounce-back walls on the z faces (hydrostatic tests), periodic in x and y
OPP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17])


def stream_wz(f):
    """Pull streaming, half-way bounce-back at z = 0 and z = nz - 1 (cell faces), periodic in x, y."""
    out = np.stack([np.roll(f[i], (CX[i], CY[i], CZ[i]), axis=(0, 1, 2)) for i in range(Q)])
    for i in range(Q):
        if CZ[i] > 0:  # came from below z = 0
            out[i][:, :, 0] = f[OPP[i]][:, :, 0]
        elif CZ[i] < 0:
            out[i][:, :, -1] = f[OPP[i]][:, :, -1]
    return out


class RefinedW(Refined):
    """Refined lattice with z walls; coarse streaming keeps away from the walls by construction (rc margin)."""

    def substep(self):
        s = stream_wz(self.ff)
        c = collide(s, self.tau0, self.cs, self.lam, self.g, boost=((self.tau_boost, self.near) if self.tau_boost else None))
        new = self.ff.copy()
        new[:, self.fine] = c[:, self.fine]
        gs = s[:, self.child_A]
        if self.ghost_force:
            inc = np.zeros_like(s)
            covered = ~self.fine
            for i in range(1, Q):
                srcg = np.roll(covered, (CX[i], CY[i], CZ[i]), axis=(0, 1, 2))
                rate = np.roll(up2(self.rate[i]), (CX[i], CY[i], CZ[i]), axis=(0, 1, 2))
                inc[i] = np.where(srcg, rate, 0.0)
            gs = gs + self.ghost_force * inc[:, self.child_A]
        new[:, self.child_A] = gs
        self.ff = new
