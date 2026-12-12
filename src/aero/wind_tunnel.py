"""Single-phase LBM wind tunnel (Warp GPU, NumPy reference) and robust voxelisation of PX4 vehicle meshes.

Used offline to train the force / moment tables of :mod:`src.aero.airframe`; it is far slower than real time
(minutes per flow condition) and is not meant to run inside the flight simulation.

Lattice Boltzmann method
------------------------
* D3Q19 lattice, populations stored shifted by their weights (``g_i = f_i - w_i``, so that float32 keeps the
  small density and velocity perturbations), pull streaming between two arrays (one fused kernel per step).
* Collision: recursive regularised BGK (Malaspinas 2015, arXiv:1505.06900; Coreixas et al. 2017, Phys. Rev. E
  96: 033306) with a Smagorinsky eddy viscosity computed locally from the non-equilibrium stress (Hou et al.
  1996, Fields Inst. Commun. 6: 151; Malaspinas and Sagaut 2012, J. Fluid Mech. 700: 514). The non-equilibrium
  part is projected on the second-order Hermite moments, the third-order moments the D3Q19 lattice supports
  (``H_xxy +- H_yzz`` and permutations) are rebuilt from it by the recursion
  ``a3_neq = u a2_neq + perm.`` and the equilibrium carries the matching ``rho u u u`` terms. The projection
  removes the non-hydrodynamic (ghost) modes that make plain BGK unstable as ``tau -> 1/2``; the third-order
  terms remove the Galilean-invariance error that still makes the second-order (projected) regularisation
  linearly unstable in a uniform flow at Mach 0.1 and ``nu_lat ~ 1e-5`` (checked: perturbations grow tenfold
  every 400 steps with the projected scheme and decay with the recursive one). The trace of the
  non-equilibrium stress relaxes with its own time ``tau_bulk`` (default 1, a large bulk viscosity) so that the
  pressure waves of the start and of the unsteady wake die out instead of ringing between the walls; the
  deviatoric part relaxes with ``tau = tau0 + 3 nu_t``. The eddy viscosity ``nu_t = (C_s dx)^2 |S|`` dissipates
  the unresolved scales, which keeps the scheme stable at the (nominal) flight Reynolds numbers ``1e5 .. 3e5``
  on coarse grids, where the molecular viscosity is far below what the grid resolves (LES). Plain BGK, TRT or
  MRT with the same eddy viscosity were not chosen: their ghost and third-order moments are not controlled;
  a cumulant or D3Q27 scheme would be somewhat more isotropic but needs 42 % more memory and bandwidth.
* Boundaries (wind along +x): equilibrium velocity inlet at ``x = 0`` (density 1, velocity ``(u, 0, 0)``),
  zero-gradient outflow at ``x = nx - 1``, free-slip (specular reflection) side walls in y and z, i.e. a closed
  inviscid-wall test section; the classical closed-tunnel blockage and lift-interference corrections
  (Barlow, Rae and Pope, Low-Speed Wind Tunnel Testing, 3rd ed., 1999, ch. 9-10) apply and are reported by
  :func:`blockage_corrections`. Absorbing sponge layers (relaxation of the populations towards the free-stream
  equilibrium, quadratic ramp; Xu and Sagaut 2013, J. Comput. Phys. 245: 14) at both ends damp the starting
  pressure waves and the wake before it reaches the outlet.
* Body: linearly interpolated bounce-back (Bouzidi, Firdaouss and Lallemand 2001, Phys. Fluids 13: 3452) with
  the wall distance of every link from an orientation-free ray cast against the mesh (:func:`link_geometry`;
  half-way bounce-back where the ray misses), so the wall sits at the true surface instead of on the
  staircase (sphere at Re = 100, D = 16 cells, 12 D x 6 D x 6 D tunnel: C_D +12 % with half-way, +6 % with
  interpolated bounce-back against Schiller and Naumann, part of it blockage). Forces and
  moments by momentum exchange (Ladd 1994, J. Fluid Mech. 271: 285; Mei et al. 2002 for curved walls): every
  link from fluid cell ``x`` towards the solid at ``x - c_i`` gives the body ``-c_i (g_opp^*(x) + g_i(x))``
  at the wall point ``x - q c_i``; with the shifted populations this is the force relative to the ambient
  pressure, so a part whose wetted surface is not closed (a control surface touching the wing) still gets the
  right force. Forces are accumulated per part (up to 16 parts) in float64.
* Not included: wall functions. A slip-velocity wall model (Werner-Wengle law) was tried for the
  under-resolved wing boundary layers and dropped: unstable with the interpolated bounce-back and noisy with
  the staircase (lift scatter +-50 % between neighbouring angles).
* Time averaging: :meth:`WindTunnel.run` samples the accumulated momentum exchange, discards a transient and
  stops when the means of the last two averaging windows agree within a tolerance (or at a step limit).

Voxelisation (non-watertight, inconsistently oriented meshes)
-------------------------------------------------------------
The PX4 Collada meshes are open, partly duplicated and inconsistently wound (``body.dae`` of the RC Cessna has
234 components, 33 of them closed, 8 of those inside out), so signed tests (generalised winding number, ray
parity) are unreliable. :func:`voxelize` therefore uses orientation-free geometry on a grid ``refine`` times
finer than the lattice:

1. conservative surface rasterisation (exact triangle / box separating-axis test, Akenine-Moeller 2001,
   J. Graph. Tools 6: 29): every fine cell the surface touches is marked; this layer is 26-separating, so no
   lattice link can cross it;
2. the exterior is the 26-connected background component reached from the box boundary, the solid is the
   rest (hole filling); a morphological closing of the surface layer (``close`` fine cells) before filling
   seals cracks and holes up to ``2 close`` fine cells, the erosion afterwards removes the dilation again;
3. lattice cell volume fractions (surface fine cells count one half, they straddle the surface) give the
   solid cells (fraction >= 1/2, unbiased for resolved bodies);
4. thin-sheet guard: a lattice cell crossed by the surface that is not solid and has no solid face or edge
   neighbour is made solid, so sheets thinner than a lattice cell (control surfaces, thin plates) stay closed (one to two
   cells thick) instead of disappearing.

The solid volume is checked against the mesh volume (closed test meshes, :func:`voxelize` returns both fine and
lattice volumes).

Units: lattice units inside the tunnel; :class:`WindTunnel` reports raw lattice forces, the callers form the
dimensionless coefficients ``C_F = F / (1/2 rho u^2 A)`` with ``rho = 1`` and ``A`` in cells squared.
"""

from __future__ import annotations

import math
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PX4_MODELS = ROOT / "third_party" / "px4_models"

# ----------------------------------------------------------------------------------------------------------
# D3Q19 lattice (same ordering as src/lbm: opposite directions are consecutive)
# ----------------------------------------------------------------------------------------------------------
Q = 19
CX = np.array((0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0), dtype=np.int32)
CY = np.array((0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1), dtype=np.int32)
CZ = np.array((0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1), dtype=np.int32)
W = np.array((1 / 3,) + (1 / 18,) * 6 + (1 / 36,) * 12)
C = np.stack([CX, CY, CZ], axis=1)


def _find_dir(cx, cy, cz):
    return int(np.flatnonzero((CX == cx) & (CY == cy) & (CZ == cz))[0])


OPP = np.array([_find_dir(-CX[i], -CY[i], -CZ[i]) for i in range(Q)], dtype=np.int32)
MIRY = np.array([_find_dir(CX[i], -CY[i], CZ[i]) for i in range(Q)], dtype=np.int32)
MIRZ = np.array([_find_dir(CX[i], CY[i], -CZ[i]) for i in range(Q)], dtype=np.int32)
MAX_PARTS = 16


def _hermite3_basis():
    """The six third-order Hermite combinations supported by D3Q19, mutually orthogonal for the lattice weights:
    ``H_xxy +- H_yzz``, ``H_xzz +- H_xyy``, ``H_yyz +- H_xxz`` (Coreixas et al. 2017, Phys. Rev. E 96: 033306);
    their weighted norms are ``2 c_s^6`` (sums) and ``6 c_s^6`` (differences)."""
    c = C.astype(np.float64)
    cs2 = 1.0 / 3.0

    def h(a, b):  # H_aab = c_a^2 c_b - c_s^2 c_b (a != b)
        return c[:, a] ** 2 * c[:, b] - cs2 * c[:, b]

    x, y, z = 0, 1, 2
    return np.stack([h(x, y) + h(z, y), h(x, y) - h(z, y), h(z, x) + h(y, x), h(z, x) - h(y, x),
                     h(y, z) + h(x, z), h(y, z) - h(x, z)])


H3 = _hermite3_basis()  # (6, Q): A1, B1, A2, B2, A3, B3
H3_COEF = np.array([13.5, 4.5, 13.5, 4.5, 13.5, 4.5])  # 1 / norm


def third_order_moments(rho, u, P):
    """Third-order Hermite coefficients (a_xxy, a_yzz, a_xzz, a_xyy, a_yyz, a_xxz) of ``rho u u u`` plus the
    recursive non-equilibrium part ``a_abg = u_a P_bg + u_b P_ag + u_g P_ab`` (Malaspinas 2015, arXiv:1505.06900)
    for a non-equilibrium second moment ``P`` (3, 3, ...)."""
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    return (rho * ux * ux * uy + 2 * ux * P[0, 1] + uy * P[0, 0], rho * uy * uz * uz + 2 * uz * P[1, 2] + uy * P[2, 2],
            rho * ux * uz * uz + 2 * uz * P[0, 2] + ux * P[2, 2], rho * ux * uy * uy + 2 * uy * P[0, 1] + ux * P[1, 1],
            rho * uy * uy * uz + 2 * uy * P[1, 2] + uz * P[1, 1], rho * ux * ux * uz + 2 * ux * P[0, 2] + uz * P[0, 0])


def third_order_term(a3):
    """``sum_k a_k V_k,i / n_k`` over the D3Q19 third-order basis for the moments of
    :func:`third_order_moments`; returns (Q, ...) (to be multiplied by the weights)."""
    axxy, ayzz, axzz, axyy, ayyz, axxz = a3
    m = [axxy + ayzz, axxy - ayzz, axzz + axyy, axzz - axyy, ayyz + axxz, ayyz - axxz]
    return sum(H3_COEF[k] * np.multiply.outer(H3[k], np.asarray(m[k])) for k in range(6))


def equilibrium_shifted(rho, u):
    """Equilibrium minus the weights, ``f_i^eq(rho, u) - w_i`` (D3Q19), for arrays ``rho`` (...), ``u`` (..., 3);
    returns (Q, ...). Second-order Hermite equilibrium plus the third-order terms ``rho u u u`` the lattice
    supports (the equilibrium of the recursive regularisation)."""
    rho = np.asarray(rho, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    cu = np.einsum("qa,...a->q...", C.astype(np.float64), u)
    usq = np.sum(u * u, axis=-1)
    w = W.reshape((Q,) + (1,) * rho.ndim)
    zero = np.zeros((3, 3) + rho.shape)
    return w * (rho - 1.0) + w * rho * (3.0 * cu + 4.5 * cu * cu - 1.5 * usq) + w * third_order_term(
        third_order_moments(rho, u, zero))


def smagorinsky_term(cs: float) -> float:
    """``18 sqrt(2) C_s^2`` of the closed-form eddy-viscosity relaxation time (Hou et al. 1996):
    ``tau = (tau0 + sqrt(tau0^2 + 18 sqrt(2) C_s^2 |Pi_neq| / rho)) / 2``."""
    return 18.0 * math.sqrt(2.0) * cs * cs


def sponge_profile(nx: int, n_in: int, n_out: int, strength: float) -> np.ndarray:
    """Relaxation rate of the absorbing layers per x column: quadratic ramp from 0 to ``strength`` over the
    first ``n_in`` and the last ``n_out`` columns."""
    s = np.zeros(nx, dtype=np.float32)
    x = np.arange(nx, dtype=np.float64)
    if n_in > 0:
        m = x < n_in
        s[m] = strength * ((n_in - x[m]) / n_in) ** 2
    if n_out > 0:
        m = x >= nx - n_out
        s[m] = np.maximum(s[m], strength * ((x[m] - (nx - n_out - 1)) / n_out) ** 2)
    return s


# ----------------------------------------------------------------------------------------------------------
# Warp kernels
# ----------------------------------------------------------------------------------------------------------
_wp = None
_K = {}


def warp_available() -> bool:
    try:
        from ..native.warp_util import available  # noqa: PLC0415

        return bool(available())
    except Exception:
        return False


def _warp_kernels():
    """Build (once) the Warp kernels; returns the module and a dict of kernels."""
    global _wp
    if _K:
        return _wp, _K
    from ..native.warp_util import warp  # noqa: PLC0415

    wp = warp()
    _wp = wp
    wp.set_module_options({"max_unroll": 20, "fast_math": False})
    vec19 = wp.types.vector(length=Q, dtype=wp.float32)
    ivec19 = wp.types.vector(length=Q, dtype=wp.int32)
    KCX = wp.constant(ivec19(*CX.tolist()))
    KCY = wp.constant(ivec19(*CY.tolist()))
    KCZ = wp.constant(ivec19(*CZ.tolist()))
    KW = wp.constant(vec19(*W.tolist()))
    KOPP = wp.constant(ivec19(*OPP.tolist()))
    KMY = wp.constant(ivec19(*MIRY.tolist()))
    KMZ = wp.constant(ivec19(*MIRZ.tolist()))
    KA1 = wp.constant(vec19(*H3[0].tolist()))
    KB1 = wp.constant(vec19(*H3[1].tolist()))
    KA2 = wp.constant(vec19(*H3[2].tolist()))
    KB2 = wp.constant(vec19(*H3[3].tolist()))
    KA3 = wp.constant(vec19(*H3[4].tolist()))
    KB3 = wp.constant(vec19(*H3[5].tolist()))

    @wp.kernel
    def k_step(gi: wp.array(dtype=wp.float32), go: wp.array(dtype=wp.float32), part: wp.array(dtype=wp.uint8),
               sponge: wp.array(dtype=wp.float32), geq_in: wp.array(dtype=wp.float32), nx: int, ny: int, nz: int,
               tau0: float, cs_term: float, om_b: float, ref: wp.vec3, facc: wp.array2d(dtype=wp.float64),
               nlanes: int, ibb_on: int, widx: wp.array(dtype=wp.int32), qtab: wp.array(dtype=wp.float32)):
        tid = wp.tid()
        N = nx * ny * nz
        nyz = ny * nz
        x = tid // nyz
        rr = tid - x * nyz
        y = rr // nz
        z = rr - y * nz
        if part[tid] != wp.uint8(0):
            return
        g = vec19()
        lp = ivec19()
        qv = vec19()
        bbm = int(0)
        pid = int(0)
        wi = int(-1)
        if ibb_on != 0:
            wi = widx[tid]
        for i in range(Q):
            cx = KCX[i]
            cy = KCY[i]
            cz = KCZ[i]
            sx = x - cx
            sy = y - cy
            sz = z - cz
            j = i
            mir = int(0)
            if sy < 0 or sy >= ny:
                sy = y
                j = KMY[j]
                mir = 1
            if sz < 0 or sz >= nz:
                sz = z
                j = KMZ[j]
                mir = 1
            val = float(0.0)
            if sx < 0:
                val = geq_in[i]
            elif sx >= nx:
                val = gi[j * N + ((nx - 1) * ny + sy) * nz + sz]
            else:
                s = (sx * ny + sy) * nz + sz
                ps = int(part[s])
                if ps != 0 and mir == 0:
                    # bounce-back: the population that left x towards the solid comes back; half-way
                    # (q = 1/2) or linearly interpolated with the wall at the fraction q of the link (Bouzidi
                    # et al. 2001, Phys. Fluids 13: 3452)
                    fo = gi[KOPP[i] * N + tid]
                    val = fo
                    q = float(0.5)
                    if ibb_on != 0 and wi >= 0:
                        qq = qtab[wi * Q + i]
                        if qq >= 0.0:
                            q = qq
                            if q < 0.5:
                                ax = x + cx
                                ay = y + cy
                                az = z + cz
                                if ax >= 0 and ax < nx and ay >= 0 and ay < ny and az >= 0 and az < nz:
                                    a2 = (ax * ny + ay) * nz + az
                                    if part[a2] == wp.uint8(0):
                                        val = 2.0 * q * fo + (1.0 - 2.0 * q) * gi[KOPP[i] * N + a2]
                                    else:
                                        q = 0.5
                                else:
                                    q = 0.5
                            else:
                                val = fo / (2.0 * q) + (2.0 * q - 1.0) / (2.0 * q) * gi[i * N + tid]
                    qv[i] = q
                    bbm = bbm | (1 << i)
                    lp[i] = ps
                    if pid == 0:
                        pid = ps
                else:
                    val = gi[j * N + s]
            g[i] = val
        if bbm != 0:
            lane = tid % nlanes
            fx = float(0.0)
            fy = float(0.0)
            fz = float(0.0)
            mx = float(0.0)
            my = float(0.0)
            mz = float(0.0)
            for i in range(Q):
                if (bbm & (1 << i)) != 0:
                    cx = KCX[i]
                    cy = KCY[i]
                    cz = KCZ[i]
                    # momentum given to the body by the link x -> x - c_i: c_opp (f_opp + f_i), relative to the
                    # ambient pressure (shifted populations)
                    gs = gi[KOPP[i] * N + tid] + g[i]
                    ffx = -float(cx) * gs
                    ffy = -float(cy) * gs
                    ffz = -float(cz) * gs
                    rx = float(x) - qv[i] * float(cx) - ref[0]
                    ry = float(y) - qv[i] * float(cy) - ref[1]
                    rz = float(z) - qv[i] * float(cz) - ref[2]
                    if lp[i] == pid:
                        fx += ffx
                        fy += ffy
                        fz += ffz
                        mx += ry * ffz - rz * ffy
                        my += rz * ffx - rx * ffz
                        mz += rx * ffy - ry * ffx
                    else:
                        b = (lp[i] - 1) * 6
                        wp.atomic_add(facc, lane, b + 0, wp.float64(ffx))
                        wp.atomic_add(facc, lane, b + 1, wp.float64(ffy))
                        wp.atomic_add(facc, lane, b + 2, wp.float64(ffz))
                        wp.atomic_add(facc, lane, b + 3, wp.float64(ry * ffz - rz * ffy))
                        wp.atomic_add(facc, lane, b + 4, wp.float64(rz * ffx - rx * ffz))
                        wp.atomic_add(facc, lane, b + 5, wp.float64(rx * ffy - ry * ffx))
            b = (pid - 1) * 6
            wp.atomic_add(facc, lane, b + 0, wp.float64(fx))
            wp.atomic_add(facc, lane, b + 1, wp.float64(fy))
            wp.atomic_add(facc, lane, b + 2, wp.float64(fz))
            wp.atomic_add(facc, lane, b + 3, wp.float64(mx))
            wp.atomic_add(facc, lane, b + 4, wp.float64(my))
            wp.atomic_add(facc, lane, b + 5, wp.float64(mz))
        # moments
        drho = float(0.0)
        jx = float(0.0)
        jy = float(0.0)
        jz = float(0.0)
        for i in range(Q):
            drho += g[i]
            jx += float(KCX[i]) * g[i]
            jy += float(KCY[i]) * g[i]
            jz += float(KCZ[i]) * g[i]
        rho = 1.0 + drho
        ux = jx / rho
        uy = jy / rho
        uz = jz / rho
        usq = ux * ux + uy * uy + uz * uz
        geq = vec19()
        pxx = float(0.0)
        pyy = float(0.0)
        pzz = float(0.0)
        pxy = float(0.0)
        pxz = float(0.0)
        pyz = float(0.0)
        for i in range(Q):
            cxf = float(KCX[i])
            cyf = float(KCY[i])
            czf = float(KCZ[i])
            cu = cxf * ux + cyf * uy + czf * uz
            e = KW[i] * drho + KW[i] * rho * (3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
            geq[i] = e
            d = g[i] - e
            pxx += cxf * cxf * d
            pyy += cyf * cyf * d
            pzz += czf * czf * d
            pxy += cxf * cyf * d
            pxz += cxf * czf * d
            pyz += cyf * czf * d
        # deviatoric / bulk split of the non-equilibrium stress
        third = 1.0 / 3.0
        tr3 = (pxx + pyy + pzz) * third
        dxx = pxx - tr3
        dyy = pyy - tr3
        dzz = pzz - tr3
        tau = tau0
        if cs_term > 0.0:
            qn = wp.sqrt(dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
            tau = 0.5 * (tau0 + wp.sqrt(tau0 * tau0 + cs_term * qn / rho))
        om = 1.0 - 1.0 / tau
        omb = 1.0 - om_b
        # post-collision non-equilibrium second moment P' (shear part with tau, bulk part with tau_bulk)
        qxx = om * dxx + omb * tr3
        qyy = om * dyy + omb * tr3
        qzz = om * dzz + omb * tr3
        qxy = om * pxy
        qxz = om * pxz
        qyz = om * pyz
        # third-order moments: equilibrium rho u u u plus the recursive non-equilibrium part from P'
        axxy = rho * ux * ux * uy + 2.0 * ux * qxy + uy * qxx
        ayzz = rho * uy * uz * uz + 2.0 * uz * qyz + uy * qzz
        axzz = rho * ux * uz * uz + 2.0 * uz * qxz + ux * qzz
        axyy = rho * ux * uy * uy + 2.0 * uy * qxy + ux * qyy
        ayyz = rho * uy * uy * uz + 2.0 * uy * qyz + uz * qyy
        axxz = rho * ux * ux * uz + 2.0 * ux * qxz + uz * qxx
        s1 = 13.5 * (axxy + ayzz)
        d1 = 4.5 * (axxy - ayzz)
        s2 = 13.5 * (axzz + axyy)
        d2 = 4.5 * (axzz - axyy)
        s3 = 13.5 * (ayyz + axxz)
        d3 = 4.5 * (ayyz - axxz)
        sg = sponge[x]
        for i in range(Q):
            cxf = float(KCX[i])
            cyf = float(KCY[i])
            czf = float(KCZ[i])
            qp = ((cxf * cxf - third) * qxx + (cyf * cyf - third) * qyy + (czf * czf - third) * qzz
                  + 2.0 * (cxf * cyf * qxy + cxf * czf * qxz + cyf * czf * qyz))
            t3 = (s1 * KA1[i] + d1 * KB1[i] + s2 * KA2[i] + d2 * KB2[i] + s3 * KA3[i] + d3 * KB3[i])
            v = geq[i] + KW[i] * (4.5 * qp + t3)
            if sg > 0.0:
                v = v + sg * (geq_in[i] - v)
            go[i * N + tid] = v

    @wp.kernel
    def k_macro(g: wp.array(dtype=wp.float32), part: wp.array(dtype=wp.uint8), N: int,
                out: wp.array2d(dtype=wp.float32)):
        tid = wp.tid()
        if part[tid] != wp.uint8(0):
            out[tid, 0] = 1.0
            out[tid, 1] = 0.0
            out[tid, 2] = 0.0
            out[tid, 3] = 0.0
            return
        drho = float(0.0)
        jx = float(0.0)
        jy = float(0.0)
        jz = float(0.0)
        for i in range(Q):
            v = g[i * N + tid]
            drho += v
            jx += float(KCX[i]) * v
            jy += float(KCY[i]) * v
            jz += float(KCZ[i]) * v
        rho = 1.0 + drho
        out[tid, 0] = rho
        out[tid, 1] = jx / rho
        out[tid, 2] = jy / rho
        out[tid, 3] = jz / rho

    @wp.kernel
    def k_init(g: wp.array(dtype=wp.float32), geq_in: wp.array(dtype=wp.float32), N: int):
        tid = wp.tid()
        for i in range(Q):
            g[i * N + tid] = geq_in[i]

    @wp.func
    def sep_axis(ax: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, hh: float) -> int:
        pa = wp.dot(ax, a)
        pb = wp.dot(ax, b)
        pc = wp.dot(ax, c)
        r = hh * (wp.abs(ax[0]) + wp.abs(ax[1]) + wp.abs(ax[2]))
        if wp.min(pa, wp.min(pb, pc)) > r or wp.max(pa, wp.max(pb, pc)) < -r:
            return 1
        return 0

    @wp.func
    def tri_box(c: wp.vec3, hh: float, v0: wp.vec3, v1: wp.vec3, v2: wp.vec3) -> int:
        a = v0 - c
        b = v1 - c
        d = v2 - c
        for k in range(3):
            if wp.min(a[k], wp.min(b[k], d[k])) > hh or wp.max(a[k], wp.max(b[k], d[k])) < -hh:
                return 0
        e0 = b - a
        e1 = d - b
        e2 = a - d
        if sep_axis(wp.cross(e0, e1), a, b, d, hh) == 1:
            return 0
        if sep_axis(wp.vec3(0.0, -e0[2], e0[1]), a, b, d, hh) == 1:
            return 0
        if sep_axis(wp.vec3(0.0, -e1[2], e1[1]), a, b, d, hh) == 1:
            return 0
        if sep_axis(wp.vec3(0.0, -e2[2], e2[1]), a, b, d, hh) == 1:
            return 0
        if sep_axis(wp.vec3(e0[2], 0.0, -e0[0]), a, b, d, hh) == 1:
            return 0
        if sep_axis(wp.vec3(e1[2], 0.0, -e1[0]), a, b, d, hh) == 1:
            return 0
        if sep_axis(wp.vec3(e2[2], 0.0, -e2[0]), a, b, d, hh) == 1:
            return 0
        if sep_axis(wp.vec3(-e0[1], e0[0], 0.0), a, b, d, hh) == 1:
            return 0
        if sep_axis(wp.vec3(-e1[1], e1[0], 0.0), a, b, d, hh) == 1:
            return 0
        if sep_axis(wp.vec3(-e2[1], e2[0], 0.0), a, b, d, hh) == 1:
            return 0
        return 1

    @wp.kernel
    def k_raster(v: wp.array(dtype=wp.vec3), f: wp.array(dtype=wp.vec3i), h: float, nx: int, ny: int, nz: int,
                 out: wp.array(dtype=wp.uint8)):
        # vertices in fine-cell units relative to the fine box corner: cell (i, j, k) is [i, i+1] x ...
        t = wp.tid()
        a = v[f[t][0]]
        b = v[f[t][1]]
        c = v[f[t][2]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        i0 = wp.max(int(wp.floor(lo[0] - 1.0e-4)), 0)
        j0 = wp.max(int(wp.floor(lo[1] - 1.0e-4)), 0)
        k0 = wp.max(int(wp.floor(lo[2] - 1.0e-4)), 0)
        i1 = wp.min(int(wp.floor(hi[0] + 1.0e-4)), nx - 1)
        j1 = wp.min(int(wp.floor(hi[1] + 1.0e-4)), ny - 1)
        k1 = wp.min(int(wp.floor(hi[2] + 1.0e-4)), nz - 1)
        hh = 0.5 * (1.0 + 1.0e-4)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                for k in range(k0, k1 + 1):
                    cc = wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
                    if tri_box(cc, hh, a, b, c) == 1:
                        out[(i * ny + j) * nz + k] = wp.uint8(1)

    @wp.kernel
    def k_links(mesh: wp.uint64, cells: wp.array(dtype=wp.vec3i), bbm: wp.array(dtype=wp.int32),
                qout: wp.array(dtype=wp.float32)):
        t = wp.tid()
        w = t // Q
        i = t - w * Q
        qout[t] = -1.0
        if (bbm[w] & (1 << i)) == 0:
            return
        c = cells[w]
        start = wp.vec3(float(c[0]), float(c[1]), float(c[2]))
        d = wp.vec3(-float(KCX[i]), -float(KCY[i]), -float(KCZ[i]))
        L = wp.length(d)
        dn = d / L
        hit = wp.mesh_query_ray(mesh, start, dn, 1.5 * L)
        if hit.result:
            qout[t] = wp.min(hit.t / L, 1.0)

    _K.update(step=k_step, macro=k_macro, init=k_init, raster=k_raster, links=k_links)
    return wp, _K


# ----------------------------------------------------------------------------------------------------------
# Wind tunnel
# ----------------------------------------------------------------------------------------------------------
def wall_links(part: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fluid cells with bounce-back links: flat indices (n_wall,), coordinates (n_wall, 3) and the bit mask of
    the directions ``i`` whose source ``x - c_i`` is solid (inside the domain)."""
    solid = part > 0
    nx, ny, nz = part.shape
    mask = np.zeros(part.shape, dtype=np.int32)
    pad = np.pad(solid, 1, constant_values=False)
    for i in range(1, Q):
        src = pad[1 - CX[i]:1 - CX[i] + nx, 1 - CY[i]:1 - CY[i] + ny, 1 - CZ[i]:1 - CZ[i] + nz]
        mask |= np.where(src, np.int32(1 << i), np.int32(0))
    mask[solid] = 0
    cells = np.argwhere(mask != 0).astype(np.int32)
    flat = np.ravel_multi_index(cells.T, part.shape).astype(np.int64) if len(cells) else np.zeros(0, np.int64)
    return flat, cells, mask.reshape(-1)[flat]


def _links_numpy(V: np.ndarray, F: np.ndarray, cells: np.ndarray, bbm: np.ndarray) -> np.ndarray:
    """Brute-force Moeller-Trumbore ray casts (NumPy reference of the ``links`` kernel, small meshes)."""
    q = np.full((len(cells), Q), -1.0)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = b - a, c - a
    for i in range(1, Q):
        d = -C[i].astype(np.float64)
        L = np.linalg.norm(d)
        d = d / L
        p = np.cross(d, e2)
        det = np.sum(e1 * p, axis=1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        for w in np.flatnonzero(bbm & (1 << i)):
            tv = cells[w].astype(np.float64) - a
            u = np.sum(tv * p, axis=1) * inv
            qv = np.cross(tv, e1)
            v = (qv @ d) * inv
            t = np.sum(e2 * qv, axis=1) * inv
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1.5 * L)
            if hit.any():
                q[w, i] = min(t[hit].min() / L, 1.0)
    return q


def link_geometry(parts: list, R: np.ndarray, origin, dx: float, part: np.ndarray,
                  use_gpu: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Wall distances of the bounce-back links from the meshes (orientation-free ray casts) for the
    interpolated bounce-back.

    For every link from a fluid cell ``x`` towards a solid neighbour ``x - c_i`` the first mesh hit along
    ``-c_i`` gives ``q = t / |c_i|`` (clamped to 1; -1 when the ray misses within 1.5 links, e.g. at cells the
    thin-sheet guard or the closing added, then the kernel falls back to half-way bounce-back). GPU: Warp BVH
    ray queries; CPU: brute force. Returns ``(widx (N,) int32 index of the wall cell or -1, qtab (n_wall, Q)
    float32)``."""
    if use_gpu is None:
        use_gpu = warp_available()
    flat, cells, bbm = wall_links(part)
    verts, faces, off = [], [], 0
    for p in parts:
        v = (R @ p.vertices.T).T + np.asarray(origin)
        verts.append(v / dx - 0.5)  # lattice coordinates, cell centres at integers
        faces.append(p.faces + off)
        off += len(v)
    V = np.concatenate(verts).astype(np.float64)
    F = np.concatenate(faces).astype(np.int64)
    nw = len(flat)
    widx = np.full(part.size, -1, np.int32)
    if nw == 0:
        return widx, np.zeros((0, Q), np.float32)
    if use_gpu:
        wp, K = _warp_kernels()
        mesh = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3),
                       indices=wp.array(F.reshape(-1).astype(np.int32), dtype=wp.int32))
        qo = wp.zeros(nw * Q, dtype=wp.float32)
        wp.launch(K["links"], nw * Q, inputs=[mesh.id, wp.array(cells, dtype=wp.vec3i),
                                              wp.array(bbm.astype(np.int32), dtype=wp.int32), qo])
        q = qo.numpy().reshape(nw, Q)
    else:
        q = _links_numpy(V, F, cells, bbm)
    widx[flat] = np.arange(nw, dtype=np.int32)
    return widx, q.astype(np.float32)


@dataclass
class RunResult:
    """Time-averaged forces of a :meth:`WindTunnel.run`.

    ``force`` (P, 6): mean (Fx, Fy, Fz, Mx, My, Mz) per part in lattice units over the averaging interval
    (tunnel axes, moments about the reference point); ``window_change`` (6,): difference of the totals between
    the last two averaging windows (a convergence / unsteadiness measure, same units); ``history`` (n, P, 6):
    interval means every ``sample_every`` steps; ``steps``, ``wall_s``, ``converged``."""

    force: np.ndarray
    window_change: np.ndarray
    std: np.ndarray
    history: np.ndarray
    steps: int
    avg_steps: int
    wall_s: float
    converged: bool
    mlups: float


class WindTunnel:
    """D3Q19 recursive-regularised / Smagorinsky LES wind tunnel (see the module docstring).

    Parameters
    ----------
    shape : (nx, ny, nz) lattice cells; wind along +x.
    nu_lat : molecular lattice viscosity ``u_lat L_lat / Re``.
    u_lat : inflow velocity in lattice units (Mach ``u_lat sqrt(3)``).
    smagorinsky : Smagorinsky constant ``C_s`` (0 switches the eddy viscosity off).
    tau_bulk : relaxation time of the trace of the non-equilibrium stress (bulk viscosity
        ``(2/9)(tau_bulk - 1/2)``).
    ramp_steps : start from rest and ramp the inflow over this many steps (0: impulsive start).
    sponge_in, sponge_out : thickness of the absorbing layers [cells]; ``sponge_strength`` their maximum
        relaxation rate per step.
    backend : "warp" (GPU), "numpy" (reference, small grids) or "auto".
    """

    def __init__(self, shape, nu_lat: float, u_lat: float = 0.06, smagorinsky: float = 0.1, sponge_in: int = 8,
                 sponge_out: int | None = None, sponge_strength: float = 0.05, tau_bulk: float = 1.0,
                 ramp_steps: int = 0, backend: str = "auto", lanes: int = 64):
        self.shape = tuple(int(s) for s in shape)
        self.N = int(np.prod(self.shape))
        if Q * self.N >= 2**31:
            raise ValueError("lattice too large for 32-bit indexing")
        self.u_lat = float(u_lat)
        self.nu_lat = float(nu_lat)
        self.tau0 = 3.0 * self.nu_lat + 0.5
        self.smagorinsky = float(smagorinsky)
        self.cs_term = smagorinsky_term(self.smagorinsky)
        self.tau_bulk = float(tau_bulk)
        self.omega_bulk = 1.0 / self.tau_bulk
        self.ramp_steps = int(ramp_steps)
        nx = self.shape[0]
        if sponge_out is None:
            sponge_out = max(8, nx // 10)
        self.sponge = sponge_profile(nx, sponge_in, sponge_out, sponge_strength)
        self.geq_in = equilibrium_shifted(1.0, np.array([self.u_lat, 0.0, 0.0])).astype(np.float32)
        if backend == "auto":
            backend = "warp" if warp_available() else "numpy"
        self.backend = backend
        self.lanes = int(lanes)
        self.ibb = False
        self.links = (np.full(1, -1, np.int32), np.full((1, Q), -1.0, np.float32))
        self.ref = np.zeros(3)
        self.part = np.zeros(self.shape, dtype=np.uint8)
        self.n_parts = 1
        self.steps_done = 0
        if backend == "warp":
            wp, K = _warp_kernels()
            self._wp, self._k = wp, K
            self._g = [wp.zeros(Q * self.N, dtype=wp.float32), wp.zeros(Q * self.N, dtype=wp.float32)]
            self._part = wp.zeros(self.N, dtype=wp.uint8)
            self._sponge = wp.array(self.sponge, dtype=wp.float32)
            self._geq = wp.array(self.geq_in, dtype=wp.float32)
            self._geq_host = None
            self._facc = wp.zeros((self.lanes, MAX_PARTS * 6), dtype=wp.float64)
            self._widx = wp.full(1, -1, dtype=wp.int32)
            self._qtab = wp.full(Q, -1.0, dtype=wp.float32)
        elif backend == "numpy":
            self._g = [np.zeros((Q, self.N), dtype=np.float32), None]
            self._facc_np = np.zeros(MAX_PARTS * 6)
            self._np_tables = None
        else:
            raise ValueError(f"unknown backend {backend!r}")
        self.reset()

    # ------------------------------------------------------------------ setup
    def set_body(self, part: np.ndarray, ref, links=None) -> None:
        """Solid cells (``part`` (nx, ny, nz) uint8: 0 fluid, k = 1..16 solid of part k), the moment
        reference point ``ref`` in lattice coordinates (cell centres at integer positions) and optionally the
        link wall distances ``(widx, qtab)`` of :func:`link_geometry` (interpolated bounce-back; without them
        half-way bounce-back)."""
        part = np.ascontiguousarray(part, dtype=np.uint8)
        if part.shape != self.shape:
            raise ValueError(f"part shape {part.shape} != tunnel shape {self.shape}")
        if part.max() > MAX_PARTS:
            raise ValueError(f"at most {MAX_PARTS} parts")
        self.part = part
        self.n_parts = max(1, int(part.max()))
        self.ref = np.asarray(ref, dtype=np.float64).copy()
        self.ibb = links is not None and bool(np.any(links[1] >= 0))
        if not self.ibb:
            links = (np.full(1, -1, np.int32), np.full((1, Q), -1.0, np.float32))
        self.links = links
        if self.backend == "warp":
            wp = self._wp
            self._part = wp.array(part.reshape(-1), dtype=wp.uint8)
            self._widx = wp.array(links[0].astype(np.int32), dtype=wp.int32)
            self._qtab = wp.array(np.ascontiguousarray(links[1], dtype=np.float32).reshape(-1), dtype=wp.float32)
        else:
            self._np_tables = None
        self.reset()

    def reset(self) -> None:
        """Initial state (uniform inflow, or rest with a ramp), force accumulators cleared."""
        self.steps_done = 0
        g0 = self._inflow_equilibrium(0)
        if self.backend == "warp":
            wp = self._wp
            self._set_geq(g0)
            wp.launch(self._k["init"], self.N, inputs=[self._g[0], self._geq, self.N])
            self._facc.zero_()
        else:
            self._geq_now = g0
            self._g[0] = np.repeat(g0[:, None], self.N, axis=1).astype(np.float32)
            self._facc_np[:] = 0.0

    def _inflow_equilibrium(self, step: int) -> np.ndarray:
        """Inflow equilibrium at a step: with ``ramp_steps`` > 0 the fluid starts at rest and the inflow
        velocity rises as ``u (1 - cos(pi t / T)) / 2`` over ``T = ramp_steps``, which avoids the strong pressure
        pulse of an impulsive start (it rings for a long time between the reflecting walls at high Re)."""
        if self.ramp_steps <= 0 or step >= self.ramp_steps:
            return self.geq_in
        s = 0.5 * (1.0 - math.cos(math.pi * step / self.ramp_steps))
        return equilibrium_shifted(1.0, np.array([s * self.u_lat, 0.0, 0.0])).astype(np.float32)

    def _set_geq(self, g: np.ndarray) -> None:
        if self._geq_host is None or not np.array_equal(self._geq_host, g):
            self._geq.assign(g)
            self._geq_host = g.copy()

    # ------------------------------------------------------------------ stepping
    def step(self, n: int = 1) -> None:
        if self.backend == "warp":
            wp = self._wp
            nx, ny, nz = self.shape
            ref = wp.vec3(*[float(r) for r in self.ref])
            for k in range(int(n)):
                if self.steps_done + k <= self.ramp_steps:
                    self._set_geq(self._inflow_equilibrium(self.steps_done + k))
                wp.launch(self._k["step"], self.N,
                          inputs=[self._g[0], self._g[1], self._part, self._sponge, self._geq, nx, ny, nz,
                                  float(self.tau0), float(self.cs_term), float(self.omega_bulk), ref, self._facc,
                                  self.lanes, int(self.ibb), self._widx, self._qtab])
                self._g.reverse()
            self.steps_done += int(n)
        else:
            for _ in range(int(n)):
                self._geq_now = self._inflow_equilibrium(self.steps_done)
                self._step_numpy()
                self.steps_done += 1

    def accumulated(self) -> np.ndarray:
        """Momentum exchange summed since the last reset, (n_parts, 6) float64 (lattice units, per step)."""
        if self.backend == "warp":
            a = self._facc.numpy().sum(axis=0)
        else:
            a = self._facc_np.copy()
        return a.reshape(MAX_PARTS, 6)[: self.n_parts].copy()

    def macroscopic(self):
        """Density (nx, ny, nz) and velocity (nx, ny, nz, 3) snapshots (lattice units)."""
        if self.backend == "warp":
            wp = self._wp
            out = wp.zeros((self.N, 4), dtype=wp.float32)
            wp.launch(self._k["macro"], self.N, inputs=[self._g[0], self._part, self.N, out])
            m = out.numpy()
        else:
            g = self._g[0].astype(np.float64)
            rho = 1.0 + g.sum(axis=0)
            j = C.T.astype(np.float64) @ g
            m = np.concatenate([rho[:, None], (j / rho).T], axis=1)
            m[self.part.reshape(-1) != 0] = (1.0, 0.0, 0.0, 0.0)
        return m[:, 0].reshape(self.shape), m[:, 1:].reshape(self.shape + (3,))

    def run(self, *, t_min: int, t_max: int, window: int, tol: np.ndarray | float, sample_every: int = 50,
            verbose: bool = False) -> RunResult:
        """Step until the means over the last two windows of ``window`` steps agree within ``tol`` (per
        component of the total force / moment, lattice units; a scalar applies to all six), but at least
        ``t_min`` and at most ``t_max`` steps; returns the mean over the last two windows."""
        tol = np.broadcast_to(np.asarray(tol, dtype=np.float64), (6,))
        sample_every = int(sample_every)
        wsamp = max(1, window // sample_every)
        hist = []
        prev = self.accumulated()
        t0 = time.time()
        converged = False
        while self.steps_done < t_max:
            self.step(sample_every)
            acc = self.accumulated()
            d = (acc - prev) / sample_every
            prev = acc
            if not np.all(np.isfinite(d)):
                raise FloatingPointError(f"wind tunnel diverged after {self.steps_done} steps")
            hist.append(d)
            if self.steps_done >= t_min and len(hist) >= 2 * wsamp:
                h = np.asarray(hist)
                tot = h.sum(axis=1)
                m1 = tot[-wsamp:].mean(axis=0)
                m0 = tot[-2 * wsamp:-wsamp].mean(axis=0)
                if verbose:
                    print(f"  step {self.steps_done}: F = {m1[:3]}, change {np.abs(m1 - m0)[:3]}", flush=True)
                if np.all(np.abs(m1 - m0) <= tol):
                    converged = True
                    break
        if self.backend == "warp":
            self._wp.synchronize()
        wall = time.time() - t0
        h = np.asarray(hist)
        n_avg = min(len(h), 2 * wsamp)
        tot = h.sum(axis=1)
        change = tot[-wsamp:].mean(axis=0) - tot[-2 * wsamp:-wsamp].mean(axis=0) if len(h) >= 2 * wsamp else \
            np.full(6, np.nan)
        return RunResult(force=h[-n_avg:].mean(axis=0), window_change=change, std=tot[-n_avg:].std(axis=0),
                         history=h, steps=self.steps_done, avg_steps=n_avg * sample_every, wall_s=wall,
                         converged=converged, mlups=self.N * len(h) * sample_every / max(wall, 1e-9) / 1e6)

    # ------------------------------------------------------------------ NumPy reference
    def _numpy_tables(self):
        """Gather tables of the pull step: for every direction the flat source index and read direction, and
        masks for inlet and bounce-back links (same rules as the Warp kernel)."""
        nx, ny, nz = self.shape
        x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        x, y, z = x.reshape(-1), y.reshape(-1), z.reshape(-1)
        part = self.part.reshape(-1)
        tabs = []
        for i in range(Q):
            sx, sy, sz = x - CX[i], y - CY[i], z - CZ[i]
            j = np.full(self.N, i)
            mir = np.zeros(self.N, bool)
            m = (sy < 0) | (sy >= ny)
            sy = np.where(m, y, sy)
            j = np.where(m, MIRY[j], j)
            mir |= m
            m = (sz < 0) | (sz >= nz)
            sz = np.where(m, z, sz)
            j = np.where(m, MIRZ[j], j)
            mir |= m
            inlet = sx < 0
            sx_c = np.clip(sx, 0, nx - 1)
            s = (sx_c * ny + sy) * nz + sz
            bb = (~inlet) & (sx < nx) & (part[s] != 0) & (~mir)
            tabs.append((j, s, inlet, bb))
        return tabs, x, y, z

    def _step_numpy(self):
        if self._np_tables is None:
            self._np_tables = self._numpy_tables()
        tabs, x, y, z = self._np_tables
        gi = self._g[0]
        part = self.part.reshape(-1)
        fluid = part == 0
        g = np.empty_like(gi)
        cell = np.arange(self.N)
        bbs = []
        qs = np.full((Q, self.N), 0.5)
        widx = self.links[0]
        nx, ny, nz = self.shape
        for i, (j, s, inlet, bb) in enumerate(tabs):
            v = gi[j, s]
            v = np.where(inlet, self._geq_now[i], v)
            m = bb & fluid
            fo = gi[OPP[i], cell]
            v = np.where(m, fo, v)
            if self.ibb and m.any():
                c = np.flatnonzero(m)
                qq = self.links[1][widx[c], i].astype(np.float32)
                has = qq >= 0
                q = np.where(has, qq, np.float32(0.5))
                ax, ay, az = x[c] + CX[i], y[c] + CY[i], z[c] + CZ[i]
                ind = (ax >= 0) & (ax < nx) & (ay >= 0) & (ay < ny) & (az >= 0) & (az < nz)
                a2 = np.where(ind, (np.clip(ax, 0, nx - 1) * ny + np.clip(ay, 0, ny - 1)) * nz
                              + np.clip(az, 0, nz - 1), 0)
                lo = has & (q < 0.5)
                lo_ok = lo & ind & (part[a2] == 0)
                q = np.where(lo & ~lo_ok, np.float32(0.5), q)
                fo_c = fo[c]
                val = fo_c.copy()
                val = np.where(lo_ok, np.float32(2.0) * q * fo_c + (np.float32(1.0) - np.float32(2.0) * q)
                               * gi[OPP[i], a2], val)
                hi = has & (q >= 0.5)
                val = np.where(hi, fo_c / (np.float32(2.0) * q) + (np.float32(2.0) * q - np.float32(1.0))
                               / (np.float32(2.0) * q) * gi[i, c], val)
                v[c] = val.astype(np.float32)
                qs[i, c] = q
            g[i] = v
            bbs.append(m)
        for i, (j, s, inlet, bb) in enumerate(tabs):
            m = bbs[i]
            if m.any():
                val = (gi[OPP[i], cell[m]].astype(np.float64) + g[i, m].astype(np.float64))
                F = -np.outer(val, C[i].astype(np.float64))
                qq = qs[i, m]
                r = np.stack([x[m] - qq * CX[i], y[m] - qq * CY[i], z[m] - qq * CZ[i]], axis=1) - self.ref
                M = np.cross(r, F)
                for p in np.unique(part[s[m]]):
                    sel = part[s[m]] == p
                    b = (int(p) - 1) * 6
                    self._facc_np[b:b + 3] += F[sel].sum(axis=0)
                    self._facc_np[b + 3:b + 6] += M[sel].sum(axis=0)
        g64 = g.astype(np.float64)
        drho = g64.sum(axis=0)
        rho = 1.0 + drho
        u = (C.T.astype(np.float64) @ g64) / rho
        geq = equilibrium_shifted(rho, u.T)
        d = g64 - geq
        P = np.einsum("qa,qb,qn->abn", C.astype(np.float64), C.astype(np.float64), d)
        tr3 = np.trace(P) / 3.0
        Pd = P - np.eye(3)[:, :, None] * tr3
        tau = np.full(self.N, self.tau0)
        if self.cs_term > 0:
            qn = np.sqrt(np.einsum("abn,abn->n", Pd, Pd))
            tau = 0.5 * (self.tau0 + np.sqrt(self.tau0**2 + self.cs_term * qn / rho))
        om = 1.0 - 1.0 / tau
        Pp = om * Pd + (1.0 - self.omega_bulk) * np.eye(3)[:, :, None] * tr3
        Qi = np.einsum("qa,qb->qab", C.astype(np.float64), C.astype(np.float64)) - np.eye(3) / 3.0
        qp = np.einsum("qab,abn->qn", Qi, Pp)
        geq2 = geq - W[:, None] * third_order_term(third_order_moments(rho, u.T, np.zeros_like(Pp)))
        post = geq2 + W[:, None] * (4.5 * qp + third_order_term(third_order_moments(rho, u.T, Pp)))
        sg = self.sponge[x].astype(np.float64)
        post = post + sg * (self._geq_now[:, None].astype(np.float64) - post)
        post[:, ~fluid] = gi[:, ~fluid]
        self._g[0] = post.astype(np.float32)


def blockage_corrections(frontal_area: float, body_volume: float, test_section: tuple[float, float]) -> dict:
    """Closed-tunnel blockage estimates (Barlow, Rae and Pope 1999, ch. 9-10), lengths in one unit.

    Solid blockage velocity increment ``eps_sb = K tau V / C^1.5`` (Herriot's form with ``K tau ~ 0.9``), wake
    blockage ``eps_wb = S_f / (4 C)`` (Maskell-type estimate for a bluff body with ``C_D ~ 1`` per frontal area)
    and the resulting dynamic-pressure factor ``(1 + eps)^2`` by which the measured forces are too large."""
    Cs = test_section[0] * test_section[1]
    eps_sb = 0.9 * body_volume / Cs**1.5
    eps_wb = frontal_area / (4.0 * Cs)
    eps = eps_sb + eps_wb
    return {"area_ratio": frontal_area / Cs, "eps_solid": eps_sb, "eps_wake": eps_wb, "q_factor": (1.0 + eps) ** 2}


def wall_interference_delta(vortex_span: float, width: float, height: float, y0: float | None = None,
                            z0: float | None = None, n_images: int = 40) -> float:
    """Glauert lift-interference factor ``delta`` of a closed rectangular test section with inviscid walls,
    by summing the image system of a horseshoe vortex (trailing legs at ``y0 +- vortex_span / 2``, height
    ``z0``; default the section centre) at the wing centre: the walls add an upwash ``Delta alpha = delta (S / C)
    C_L`` [rad] and an induced-drag correction ``Delta C_D = delta (S / C) C_L^2`` (Barlow, Rae and Pope 1999,
    sec. 10.3). Free-slip walls reflect the trailing vortices with opposite circulation, as in the classical
    theory; a small wing in a square section gives the classical ``delta = 0.137``."""
    y0 = 0.5 * width if y0 is None else y0
    z0 = 0.5 * height if z0 is None else z0
    s = 0.5 * vortex_span
    legs = [(y0 + s, z0, 1.0), (y0 - s, z0, -1.0)]
    w = 0.0
    for m in range(-n_images, n_images + 1):
        for n in range(-n_images, n_images + 1):
            for (yl, zl, g) in legs:
                for sy in (1, -1):
                    for sz in (1, -1):
                        if m == 0 and n == 0 and sy == 1 and sz == 1:
                            continue  # the real vortex
                        yi = 2 * m * width + sy * yl
                        zi = 2 * n * height + sz * zl
                        gi = g * sy * sz
                        dy, dz = y0 - yi, z0 - zi
                        w += gi * dy / (4.0 * math.pi * (dy * dy + dz * dz))
    # real legs: downwash -1 / (4 pi s) each with these signs; delta = w1 C / (2 b_v) for circulation 1
    return float(w * width * height / (2.0 * vortex_span))


# ----------------------------------------------------------------------------------------------------------
# Geometry: PX4 vehicles in their base_link frame (SDF: x forward, y left, z up; metres)
# ----------------------------------------------------------------------------------------------------------
@dataclass
class MeshPart:
    name: str
    vertices: np.ndarray  # (n, 3) float64, body frame [m]
    faces: np.ndarray  # (m, 3) int64
    hinge: tuple | None = None  # (point (3,), unit axis (3,)) of a control surface


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """SDF rotation ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle_matrix(axis, angle: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * K @ K


def _pose(el) -> tuple[np.ndarray, np.ndarray]:
    if el is None or not (el.text or "").strip():
        return np.zeros(3), np.eye(3)
    v = [float(t) for t in el.text.split()]
    return np.array(v[:3]), rpy_matrix(*v[3:6])


def _collada_unit(path: Path) -> float:
    head = path.read_text(errors="ignore")[:4000]
    m = re.search(r"<unit[^>]*meter=\"([0-9.eE+-]+)\"", head)
    return float(m.group(1)) if m else 1.0


def _load_mesh(path: Path):
    import trimesh  # noqa: PLC0415

    m = trimesh.load(str(path), force="mesh")
    unit = _collada_unit(path) if path.suffix.lower() == ".dae" else 1.0
    return np.asarray(m.vertices, dtype=np.float64) * unit, np.asarray(m.faces, dtype=np.int64)


def _primitive(geom) -> tuple[np.ndarray, np.ndarray] | None:
    import trimesh  # noqa: PLC0415

    b = geom.find("box")
    if b is not None:
        size = [float(t) for t in b.find("size").text.split()]
        m = trimesh.creation.box(extents=size)
        return np.asarray(m.vertices), np.asarray(m.faces)
    c = geom.find("cylinder")
    if c is not None:
        m = trimesh.creation.cylinder(radius=float(c.find("radius").text), height=float(c.find("length").text),
                                      sections=24)
        return np.asarray(m.vertices), np.asarray(m.faces)
    return None


CESSNA_SURFACES = {"left_aileron": "y", "right_aileron": "y", "left_flap": "y", "right_flap": "y",
                   "elevators": "y", "rudder": "z"}


def _hinge_line(v: np.ndarray, span_axis: str) -> tuple[np.ndarray, np.ndarray]:
    """Hinge of a control surface: the line through the mid-thickness points of its leading (largest x)
    edge at both span ends (15 % of the span at each end), oriented along +span axis."""
    s = 1 if span_axis == "y" else 2
    t = 2 if span_axis == "y" else 1
    lo, hi = v[:, s].min(), v[:, s].max()
    pts = []
    for m in (v[:, s] <= lo + 0.15 * (hi - lo), v[:, s] >= hi - 0.15 * (hi - lo)):
        w = v[m]
        f = w[w[:, 0] >= w[:, 0].max() - 1.5e-3]
        p = np.zeros(3)
        p[0] = f[:, 0].mean()
        p[s] = f[:, s].mean()
        p[t] = 0.5 * (f[:, t].min() + f[:, t].max())
        pts.append(p)
    axis = pts[1] - pts[0]
    return pts[0], axis / np.linalg.norm(axis)


#: Commit of PX4/PX4-gazebo-models the files of third_party/px4_models come from (third_party/README.md).
PX4_MODELS_COMMIT = "e5997f455e33ec071c7c677fc59a65781de496a4"


def fetch_px4_file(path: Path) -> Path:
    """Download a file of third_party/px4_models that is not kept in git (the 22 MB x500 frame mesh) from the
    pinned PX4 commit."""
    import urllib.request

    path = Path(path)
    rel = path.resolve().relative_to(PX4_MODELS.resolve()).as_posix()
    url = f"https://raw.githubusercontent.com/PX4/PX4-gazebo-models/{PX4_MODELS_COMMIT}/models/{rel}"
    print(f"downloading {rel} from PX4/PX4-gazebo-models ({PX4_MODELS_COMMIT[:7]}) ...", flush=True)
    tmp = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


def load_vehicle_parts(vehicle: str) -> list[MeshPart]:
    """Airframe meshes of a PX4 vehicle (``"x500"`` or ``"rc_cessna"``) in the base_link frame, propellers
    excluded. Poses and ``<scale>`` from ``model.sdf`` and the Collada ``<unit>`` are applied (the RC Cessna
    meshes are in inches with scale 0.1). The x500 keeps the frame, the motor bases and the motor bells; the RC
    Cessna keeps the body (fuselage, wing, tail surfaces), the control surfaces (with their hinge lines,
    taken from the mesh leading edges) and the three wheels."""
    if vehicle == "x500":
        sdf_dir = PX4_MODELS / "x500_base"
    elif vehicle == "rc_cessna":
        sdf_dir = PX4_MODELS / "rc_cessna"
    else:
        raise ValueError(f"unknown vehicle {vehicle!r}")
    tree = ET.parse(sdf_dir / "model.sdf")
    model = tree.getroot().find("model")
    joints = {j.get("name"): j for j in model.findall("joint")}
    parts: list[MeshPart] = []
    for link in model.findall("link"):
        lname = link.get("name")
        if lname in ("rotor_puller", "airspeed"):
            continue
        lpe = link.find("pose")
        if lpe is not None and lpe.get("relative_to") in joints:
            lp, lR = _pose(joints[lpe.get("relative_to")].find("pose"))
        else:
            lp, lR = _pose(lpe)
        for vis in link.findall("visual"):
            geom = vis.find("geometry")
            vp, vR = _pose(vis.find("pose"))
            mesh = geom.find("mesh")
            if mesh is not None:
                uri = mesh.find("uri").text.strip()
                if "prop" in Path(uri).name:
                    continue
                rel = uri.split("://", 1)[1].split("/", 1)[1]
                path = sdf_dir / rel
                if not path.exists():
                    fetch_px4_file(path)
                v, f = _load_mesh(path)
                sc = mesh.find("scale")
                if sc is not None:
                    v = v * np.array([float(t) for t in sc.text.split()])
                name = Path(rel).stem
            else:
                pr = _primitive(geom)
                if pr is None:
                    continue
                v, f = pr
                name = vis.get("name")
            v = (lR @ (vR @ v.T + vp[:, None]) + lp[:, None]).T
            parts.append(MeshPart(name=name, vertices=v, faces=f))
    if vehicle == "rc_cessna":
        for p in parts:
            if p.name in CESSNA_SURFACES:
                p.hinge = _hinge_line(p.vertices, CESSNA_SURFACES[p.name])
    return parts


def deflect_cessna(parts: list[MeshPart], aileron: float = 0.0, elevator: float = 0.0, rudder: float = 0.0,
                   flap: float = 0.0) -> list[MeshPart]:
    """Copy of the RC Cessna parts with control surfaces rotated about their hinge lines [rad].

    Sign conventions: ``elevator`` > 0 trailing edge down; ``aileron`` > 0 left aileron trailing edge down and
    right aileron trailing edge up (rolls the right wing down); ``rudder`` > 0 trailing edge to the left (+y,
    nose-left yawing moment); ``flap`` > 0 both flaps trailing edge down."""
    te_down = {"left_aileron": aileron, "right_aileron": -aileron, "left_flap": flap, "right_flap": flap,
               "elevators": elevator, "rudder": rudder}
    out = []
    for p in parts:
        d = te_down.get(p.name, 0.0)
        if p.hinge is None or d == 0.0:
            out.append(p)
            continue
        p0, k = p.hinge
        # hinge axes point along +y (horizontal surfaces) or +z (rudder): a rotation by -d about them moves the
        # trailing edge (at -x) down, respectively to +y
        R = axis_angle_matrix(k, -d)
        out.append(MeshPart(name=p.name, vertices=(R @ (p.vertices - p0).T).T + p0, faces=p.faces, hinge=p.hinge))
    return out


def tunnel_rotation(d_body, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Rotation body -> tunnel axes for a vehicle moving relative to the air along the body-frame unit vector
    ``d_body`` (the wind blows along tunnel +x, i.e. ``R d_body = -x``). Tunnel z is the body ``up`` vector made
    orthogonal to the wind (the lift direction for an aircraft), tunnel y completes the right-handed frame."""
    d = np.asarray(d_body, dtype=np.float64)
    d = d / np.linalg.norm(d)
    ex = -d
    up = np.asarray(up, dtype=np.float64)
    ez = up - np.dot(up, ex) * ex
    if np.linalg.norm(ez) < 1e-6:
        alt = np.array([1.0, 0.0, 0.0])
        ez = alt - np.dot(alt, ex) * ex
    ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    return np.stack([ex, ey, ez])


def aircraft_direction(alpha: float, beta: float) -> np.ndarray:
    """Body-frame (FLU) direction of the airspeed vector for angle of attack ``alpha`` and sideslip ``beta``
    [rad]: ``alpha = atan2(-v_z, v_x)``, ``beta = asin(-v_y / V)`` (the aeronautical definitions in FRD)."""
    return np.array([math.cos(alpha) * math.cos(beta), -math.sin(beta), -math.sin(alpha) * math.cos(beta)])


# ----------------------------------------------------------------------------------------------------------
# Voxelisation
# ----------------------------------------------------------------------------------------------------------
def _raster_numpy(v: np.ndarray, f: np.ndarray, shape) -> np.ndarray:
    """Conservative triangle rasterisation (NumPy reference of the Warp kernel); ``v`` in fine-cell units."""
    out = np.zeros(shape, dtype=bool)
    hh = 0.5 * (1.0 + 1e-4)
    for tri in v[f]:
        lo = np.maximum(np.floor(tri.min(axis=0) - 1e-4).astype(int), 0)
        hi = np.minimum(np.floor(tri.max(axis=0) + 1e-4).astype(int), np.array(shape) - 1)
        if np.any(hi < lo):
            continue
        g = np.stack(np.meshgrid(*[np.arange(lo[k], hi[k] + 1) for k in range(3)], indexing="ij"), axis=-1)
        g = g.reshape(-1, 3)
        c = g + 0.5
        a, b, d = tri[0] - c, tri[1] - c, tri[2] - c
        ok = np.ones(len(c), bool)
        pts = np.stack([a, b, d])  # (3, n, 3)
        ok &= ~np.any((pts.min(axis=0) > hh) | (pts.max(axis=0) < -hh), axis=1)
        e = [tri[1] - tri[0], tri[2] - tri[1], tri[0] - tri[2]]
        axes = [np.cross(e[0], e[1])]
        for ek in e:
            axes += [np.array([0.0, -ek[2], ek[1]]), np.array([ek[2], 0.0, -ek[0]]), np.array([-ek[1], ek[0], 0.0])]
        for ax in axes:
            p = pts @ ax
            r = hh * np.abs(ax).sum()
            ok &= ~((p.min(axis=0) > r) | (p.max(axis=0) < -r))
        gi = g[ok]
        out[gi[:, 0], gi[:, 1], gi[:, 2]] = True
    return out


def raster_surface(v_fine: np.ndarray, faces: np.ndarray, shape, use_gpu: bool | None = None) -> np.ndarray:
    """Fine cells touched by the triangles (``v_fine`` in fine-cell units, cell (i, j, k) = [i, i+1] x ...)."""
    if use_gpu is None:
        use_gpu = warp_available()
    if not use_gpu:
        return _raster_numpy(v_fine, faces, shape)
    wp, K = _warp_kernels()
    nx, ny, nz = (int(s) for s in shape)
    out = wp.zeros(nx * ny * nz, dtype=wp.uint8)
    vv = wp.array(v_fine.astype(np.float32), dtype=wp.vec3)
    ff = wp.array(faces.astype(np.int32), dtype=wp.vec3i)
    wp.launch(K["raster"], len(faces), inputs=[vv, ff, 1.0, nx, ny, nz, out])
    return out.numpy().reshape(nx, ny, nz).astype(bool)


@dataclass
class Voxelization:
    part: np.ndarray  # (nx, ny, nz) uint8 part labels (0 fluid)
    fine_volume: dict = field(default_factory=dict)  # per part [m^3], from the fine grid
    lattice_volume: dict = field(default_factory=dict)  # per part [m^3], solid lattice cells
    thin_cells: int = 0
    wall_s: float = 0.0


def voxelize(parts: list[MeshPart], R: np.ndarray, origin, dx: float, shape, refine: int = 4, close: int = 2,
             labels: list[int] | None = None, use_gpu: bool | None = None) -> Voxelization:
    """Solid lattice cells of mesh parts placed in the tunnel (see the module docstring for the method).

    A body-frame point ``p`` sits at tunnel position ``R p + origin`` [m]; lattice cell (i, j, k) has its
    centre at ``((i + 1/2) dx, (j + 1/2) dx, (k + 1/2) dx)``. ``labels[k]`` is the part label of ``parts[k]``
    (default k + 1); parts sharing a label are filled together (use that for a body made of several meshes
    that only close together)."""
    from scipy import ndimage  # noqa: PLC0415

    t0 = time.time()
    shape = tuple(int(s) for s in shape)
    r = int(refine)
    if labels is None:
        labels = list(range(1, len(parts) + 1))
    groups: dict[int, list[MeshPart]] = {}
    for p, lab in zip(parts, labels):
        groups.setdefault(int(lab), []).append(p)
    phi_best = np.zeros(shape, dtype=np.float32)
    phi_tot = np.zeros(shape, dtype=np.float32)
    lab_best = np.zeros(shape, dtype=np.uint8)
    surf_lab = np.zeros(shape, dtype=np.uint8)
    out = Voxelization(part=np.zeros(shape, dtype=np.uint8))
    s26 = np.ones((3, 3, 3), bool)
    for lab, plist in groups.items():
        vt = [(R @ p.vertices.T).T + np.asarray(origin) for p in plist]
        allv = np.concatenate(vt)
        lo = np.floor(allv.min(axis=0) / dx).astype(int) - 1
        hi = np.floor(allv.max(axis=0) / dx).astype(int) + 1
        if np.any(lo < 0) or np.any(hi >= np.array(shape)):
            raise ValueError(f"part {plist[0].name} leaves the tunnel: cells {lo} .. {hi}, shape {shape}")
        nc = hi - lo + 1
        fshape = tuple(nc * r)
        surf = np.zeros(fshape, dtype=bool)
        for v, p in zip(vt, plist):
            vf = (v / dx - lo) * r
            surf |= raster_surface(vf, p.faces, fshape, use_gpu)
        solid = ndimage.binary_fill_holes(surf, structure=s26)
        if close > 0:
            dil = ndimage.binary_dilation(surf, structure=s26, iterations=close)
            filled = ndimage.binary_fill_holes(dil, structure=s26)
            solid |= ndimage.binary_erosion(filled, structure=s26, iterations=close)
        interior = solid & ~surf
        h3 = (dx / r) ** 3
        out.fine_volume[lab] = float((interior.sum() + 0.5 * surf.sum()) * h3)
        blk = (nc[0], r, nc[1], r, nc[2], r)
        phi = (interior.reshape(blk).sum(axis=(1, 3, 5)) + 0.5 * surf.reshape(blk).sum(axis=(1, 3, 5))) / r**3
        sc = surf.reshape(blk).any(axis=(1, 3, 5))
        sl = tuple(slice(lo[k], hi[k] + 1) for k in range(3))
        pb = phi_best[sl]
        better = phi > pb
        phi_best[sl] = np.where(better, phi, pb)
        lab_best[sl] = np.where(better, lab, lab_best[sl])
        phi_tot[sl] += phi
        surf_lab[sl] = np.where(sc, lab, surf_lab[sl])
    V = phi_tot >= 0.5
    part = np.where(V, lab_best, 0).astype(np.uint8)
    near = ndimage.binary_dilation(V, structure=ndimage.generate_binary_structure(3, 2))
    thin = (surf_lab > 0) & ~near
    part[thin] = surf_lab[thin]
    out.part = part
    out.thin_cells = int(thin.sum())
    for lab in groups:
        out.lattice_volume[lab] = float((part == lab).sum() * dx**3)
    out.wall_s = time.time() - t0
    return out


def reference_point_lattice(origin, dx: float) -> np.ndarray:
    """Lattice coordinates (cell centres at integers) of a tunnel position [m]."""
    return np.asarray(origin, dtype=np.float64) / dx - 0.5


# ----------------------------------------------------------------------------------------------------------
# One flow condition
# ----------------------------------------------------------------------------------------------------------
def measure(parts: list[MeshPart], R: np.ndarray, origin, dx: float, shape, *, nu_lat: float, area: float,
            length: float, u_lat: float = 0.06, smagorinsky: float = 0.1, t_min: int = 4000, t_max: int = 30000,
            window: int = 1000, tol: float = 0.005, labels: list[int] | None = None, refine: int = 4,
            tunnel: WindTunnel | None = None, sponge_in: int = 8, sponge_out: int | None = None,
            ramp_steps: int = 0, tau_bulk: float = 1.0, interpolated: bool = True,
            verbose: bool = False) -> tuple[dict, WindTunnel]:
    """Voxelise ``parts`` (body frame, rotation ``R`` body -> tunnel, body origin at tunnel position ``origin``
    [m]), run the tunnel to a converged time average and return the force and moment coefficients
    ``C_F = F / (q A)``, ``C_M = M / (q A L)`` (``A = area`` [m^2], ``L = length`` [m], moments about the body
    origin) in tunnel axes (``CF_t``, ``CM_t``) and body axes (``CF_b``, ``CM_b``), per part (``parts_b``, body
    axes, (P, 6)), with the convergence measure (``change``: window-to-window change of the six body-axis
    coefficients), steps, wall time and voxel statistics. ``tol`` is the convergence tolerance on the
    coefficients. Pass ``tunnel`` to reuse a tunnel of the same shape and settings."""
    shape = tuple(int(s) for s in shape)
    if tunnel is None or tunnel.shape != shape or tunnel.nu_lat != nu_lat or tunnel.u_lat != u_lat or \
            tunnel.smagorinsky != smagorinsky or tunnel.ramp_steps != ramp_steps or tunnel.tau_bulk != tau_bulk:
        tunnel = None
        tunnel = WindTunnel(shape, nu_lat=nu_lat, u_lat=u_lat, smagorinsky=smagorinsky, sponge_in=sponge_in,
                            sponge_out=sponge_out, ramp_steps=ramp_steps, tau_bulk=tau_bulk)
    vox = voxelize(parts, R, origin, dx, shape, refine=refine, labels=labels)
    ref = reference_point_lattice(origin, dx)
    links = link_geometry(parts, R, origin, dx, vox.part) if interpolated else None
    tunnel.set_body(vox.part, ref, links=links)
    qa = 0.5 * u_lat**2 * area / dx**2
    ql = qa * length / dx
    scale = np.array([qa, qa, qa, ql, ql, ql])
    res = tunnel.run(t_min=t_min, t_max=t_max, window=window, tol=tol * scale, verbose=verbose)
    c = res.force / scale  # (P, 6) tunnel axes
    tot = c.sum(axis=0)
    rot = lambda a: np.concatenate([R.T @ a[:3], R.T @ a[3:]])  # noqa: E731
    out = {
        "CF_t": tot[:3], "CM_t": tot[3:], "CF_b": R.T @ tot[:3], "CM_b": R.T @ tot[3:],
        "parts_b": np.array([rot(ci) for ci in c]), "change_b": rot(res.window_change / scale),
        "std_t": res.std / scale, "steps": res.steps, "avg_steps": res.avg_steps, "wall_s": res.wall_s,
        "converged": res.converged, "mlups": res.mlups, "vox_s": vox.wall_s, "solid_cells": int((vox.part > 0).sum()),
        "thin_cells": vox.thin_cells, "fine_volume": vox.fine_volume, "lattice_volume": vox.lattice_volume,
        "history_t": res.history.sum(axis=1) / scale,
    }
    return out, tunnel
