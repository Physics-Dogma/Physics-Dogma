"""Pure numpy reference engine of the shell solver (all other engines must reproduce it).

One explicit step (central difference) does, in this order:

1. corotational frame, strain rates and stress update of every element from the half step velocities
   (Belytschko-Lin-Tsay kinematics, plane-stress J2 radial return at each through-thickness point);
2. nodal internal forces / moments, hourglass resistance;
3. self-contact penalty forces (node to triangle, pair list refreshed every ``contact_rebuild`` steps);
4. acceleration and velocity update (mass proportional damping optional);
5. kinematic rigid-plane contact: a node that would end a step behind a plane is brought onto the offset
   surface, its normal velocity set to the plane's, tangential velocity reduced by Coulomb friction;
6. position update.
"""

from __future__ import annotations

import numpy as np

from .model import ShellModel, element_geometry

FOUR = np.arange(4)
HGV = np.array([1.0, -1.0, 1.0, -1.0])
# energy accumulator slots
E_INT, E_PLASTIC, E_HG, E_DAMP, E_PLATE, E_CDISS, E_EXT, E_SFRIC = range(8)


def body_sdf(x, p, R, h, r):
    """Signed distance and outward unit normal of the rounded oriented box (centre p, axes R columns, half extents h,
    radius r) at points x (N, 3). Outside the core box the gradient points away from the closest core point; inside it
    points along the axis of the smallest penetration."""
    q = (x - p) @ R
    a = np.abs(q) - h
    am = np.maximum(a, 0.0)
    out = np.linalg.norm(am, axis=1)
    sgn = np.where(q >= 0.0, 1.0, -1.0)
    inside = out <= 1e-300
    ax = np.argmax(a, axis=1)
    nl = sgn * am / np.maximum(out, 1e-300)[:, None]
    e = np.zeros_like(q)
    e[np.arange(len(q)), ax] = 1.0
    nl = np.where(inside[:, None], sgn * e, nl)
    sd = out + np.where(inside, np.max(a, axis=1), 0.0) - r
    return sd, nl @ R.T


def tri_closest(p, a, b, c):
    """Closest point of triangles (a, b, c) to points p: barycentric weights (P, 3) (Ericson, branch order kept)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.sum(ab * ap, 1)
    d2 = np.sum(ac * ap, 1)
    bp = p - b
    d3 = np.sum(ab * bp, 1)
    d4 = np.sum(ac * bp, 1)
    cp = p - c
    d5 = np.sum(ab * cp, 1)
    d6 = np.sum(ac * cp, 1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    P = len(p)
    with np.errstate(all="ignore"):
        den = va + vb + vc
        den = np.where(np.abs(den) < 1e-300, 1e-300, den)
        v_in = vb / den
        w_in = vc / den
        w = np.stack([1 - v_in - w_in, v_in, w_in], 1)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        w = np.where(((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0))[:, None], np.stack([np.zeros(P), 1 - t, t], 1), w)
        t = d2 / (d2 - d6)
        w = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None], np.stack([1 - t, np.zeros(P), t], 1), w)
        w = np.where(((d6 >= 0) & (d5 <= d6))[:, None], np.tile([0.0, 0.0, 1.0], (P, 1)), w)
        t = d1 / (d1 - d3)
        w = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None], np.stack([1 - t, t, np.zeros(P)], 1), w)
        w = np.where(((d3 >= 0) & (d4 <= d3))[:, None], np.tile([0.0, 1.0, 0.0], (P, 1)), w)
        w = np.where(((d1 <= 0) & (d2 <= 0))[:, None], np.tile([1.0, 0.0, 0.0], (P, 1)), w)
    return w


def plane_stress_return(sig, ep, tab, dep, E, nu):
    """Radial return of plane-stress J2. sig (...,3) trial stress, ep (...), tab (...,n) hardening tables.

    Returns new stress, new ep, plastic work density increment. Arrays are flattened internally.
    """
    shp = ep.shape
    sig = sig.reshape(-1, 3).copy()
    ep = ep.reshape(-1).copy()
    tab = tab.reshape(-1, tab.shape[-1])
    dep = dep.reshape(-1)
    E = E.reshape(-1)
    nu = nu.reshape(-1)
    G = E / (2 * (1 + nu))
    a = E / (1 - nu)
    s6 = 6 * G
    n = tab.shape[1]
    idx_all = np.arange(len(ep))
    p = 0.5 * (sig[:, 0] + sig[:, 1])
    q = 0.5 * (sig[:, 0] - sig[:, 1])
    r = sig[:, 2]
    seq2 = p * p + 3 * (q * q + r * r)
    seq = np.sqrt(seq2)
    x = ep / dep
    i = np.clip(np.floor(x).astype(np.int64), 0, n - 2)
    sy0 = tab[idx_all, i] + (x - i) * (tab[idx_all, i + 1] - tab[idx_all, i])
    yld = seq > sy0 * (1 + 1e-12)
    wp = np.zeros(len(ep))
    if yld.any():
        k = np.nonzero(yld)[0]
        pk, qk, rk = p[k], q[k], r[k]
        ak, s6k, tk, dk, epk = a[k], s6[k], tab[k], dep[k], ep[k]
        g = np.zeros(len(k))
        for _ in range(40):
            dp_ = 1 + ak * g
            dq_ = 1 + s6k * g
            pp = pk / dp_
            qq = qk / dq_
            rr = rk / dq_
            sq = pp * pp + 3 * (qq * qq + rr * rr)
            se = np.sqrt(sq)
            epn = epk + 2 * g * se
            xx = epn / dk
            ii = np.clip(np.floor(xx).astype(np.int64), 0, n - 2)
            lo = tk[np.arange(len(k)), ii]
            hi = tk[np.arange(len(k)), ii + 1]
            sy = lo + (xx - ii) * (hi - lo)
            H = (hi - lo) / dk
            F = se - sy
            dsq = -2 * pp * pp * ak / dp_ - 6 * (qq * qq + rr * rr) * s6k / dq_
            dse = dsq / (2 * se)
            dF = dse * (1 - 2 * g * H) - 2 * H * se
            step = F / dF
            gn = np.maximum(g - step, 0.0)
            done = np.abs(F) <= 1e-13 * np.maximum(sy, 1.0)
            g = np.where(done, g, gn)
            if done.all():
                break
        dp_ = 1 + ak * g
        dq_ = 1 + s6k * g
        pp = pk / dp_
        qq = qk / dq_
        rr = rk / dq_
        se = np.sqrt(pp * pp + 3 * (qq * qq + rr * rr))
        sig[k, 0] = pp + qq
        sig[k, 1] = pp - qq
        sig[k, 2] = rr
        dep_k = 2 * g * se
        ep[k] = epk + dep_k
        wp[k] = dep_k * se
    return sig.reshape(shp + (3,)), ep.reshape(shp), wp.reshape(shp)


class ReferenceEngine:
    name = "python"

    def __init__(self, model: ShellModel):
        self.m = model
        m = model
        N, E = m.n_nodes, m.n_elem
        self.x = m.x0.copy()
        self.v = np.zeros((N, 3))
        self.w = np.zeros((N, 3))
        self.dt = m.dt
        self.sig = np.zeros((E, m.nip, 3))
        self.ep = np.zeros((E, m.nip))
        self.qs = np.zeros((E, 2))
        self.hgt = np.zeros((E, 2))
        self.hgz = np.zeros(E)
        self.hgr = np.zeros((E, 2))
        e1, e2, _, _, _, _, _ = element_geometry(self.x, m.quads)
        self.e1p, self.e2p = e1, e2
        self.eng = np.zeros(8)
        self.steps = 0
        self.time = 0.0
        self.load = 1.0
        self.planes = [(p.point.astype(float).copy(), p.normal / np.linalg.norm(p.normal), p.velocity.astype(float).copy(),
                        float(p.friction)) for p in m.planes]
        self.plane_p = np.array([p[0] for p in self.planes]).reshape(-1, 3)
        self.plane_impulse = np.zeros((len(self.planes), 3))
        self.plane_force_last = np.zeros((len(self.planes), 3))
        B = len(m.bodies)
        self.body_p = np.array([b.center for b in m.bodies], float).reshape(B, 3)
        self.body_R = np.array([b.R for b in m.bodies], float).reshape(B, 3, 3)
        self.body_h = np.array([b.half for b in m.bodies], float).reshape(B, 3)
        self.body_r = np.array([b.radius for b in m.bodies], float)
        self.body_v = np.array([b.velocity for b in m.bodies], float).reshape(B, 3)
        self.body_mu = np.array([b.friction for b in m.bodies], float)
        self.body_force_last = np.zeros((B, 3))
        self.body_moment_last = np.zeros((B, 3))
        self.body_impulse = np.zeros((B, 3))
        self.body_moment_impulse = np.zeros((B, 3))
        self.pairs = np.zeros((0, 2), np.int64)
        self.n_pairs = 0
        self.ctc_pot = 0.0
        self.mat_E = m.matE[m.mat]
        self.mat_nu = m.matNu[m.mat]
        self.elem_tab = m.tab[m.mat]
        self.elem_dep = m.dep[m.mat]
        self.tri = np.concatenate([m.quads[:, [0, 1, 2]], m.quads[:, [0, 2, 3]]])
        self.tri_elem = np.concatenate([np.arange(E), np.arange(E)])
        self.gas_work, self.gas_volume, self.gas_pressure, self.gas_f = 0.0, 0.0, 0.0, np.zeros((N, 3))
        self.eng_visc = 0.0
        self.prony = None if m.prony_tau is None else (np.array(m.prony_g, float), np.array(m.prony_tau, float))
        self.vis = np.zeros((E, m.nip, 0 if m.prony_tau is None else len(m.prony_tau), 3))
        if m.gas is not None:
            self.gas_force(self.x)

    # ---------------------------------------------------------------- elements
    def element_step(self, x, v, w, dt):
        m = self.m
        q = m.quads
        e1, e2, n, xl, bx, by, A = element_geometry(x, q)
        ve, we = v[q], w[q]  # (E,4,3)
        vl = np.stack([np.sum(ve * e1[:, None], 2), np.sum(ve * e2[:, None], 2), np.sum(ve * n[:, None], 2)], 2)
        wl = np.stack([np.sum(we * e1[:, None], 2), np.sum(we * e2[:, None], 2), np.sum(we * n[:, None], 2)], 2)
        # frame rotation of the stored state
        c0 = np.sum(self.e1p * e1, 1)
        s0 = np.sum(self.e1p * e2, 1)
        h = np.hypot(c0, s0)
        c0, s0 = c0 / h, s0 / h
        # Jaumann: material spin from the local velocity gradient, combined with the change of frame
        spin = 0.5 * (np.sum(bx * vl[:, :, 1], 1) - np.sum(by * vl[:, :, 0], 1)) * dt
        cm, sm = np.cos(spin), np.sin(spin)
        c = c0 * cm - s0 * sm
        s = s0 * cm + c0 * sm
        cc, ss, cs = c * c, s * s, c * s
        if m.projection:
            # rigid-body projection (Belytschko and Leviathan 1994): r = local node position about the element centre including the
            # warp height; rigid modes v = a + theta x r, w = theta; the rotational degrees of freedom are weighted by the element area
            # (length^2) so the inner product is dimensionally consistent. The material spin above keeps the full velocity.
            xe = x[q]
            zl = np.sum((xe - xe.mean(1, keepdims=True)) * n[:, None], 2)
            r = np.concatenate([xl, zl[:, :, None]], 2)                                     # (E,4,3)
            Jp = (np.einsum("eia,eia->e", r, r)[:, None, None] * np.eye(3) - np.einsum("eia,eib->eab", r, r)
                  + 4.0 * A[:, None, None] * np.eye(3))
            Jinv = np.linalg.inv(Jp)
            cT = vl.mean(1)
            cR = np.einsum("eab,eb->ea", Jinv, np.cross(r, vl).sum(1) + A[:, None] * wl.sum(1))
            vl = vl - cT[:, None] - np.cross(cR[:, None], r)
            wl = wl - cR[:, None]
        sg = self.sig
        sxx, syy, sxy = sg[..., 0], sg[..., 1], sg[..., 2]
        C, S, CS = cc[:, None], ss[:, None], cs[:, None]
        nxx = C * sxx - 2 * CS * sxy + S * syy
        nyy = S * sxx + 2 * CS * sxy + C * syy
        nxy = CS * (sxx - syy) + (C - S) * sxy
        sg = np.stack([nxx, nyy, nxy], 2)

        def rot2(vv):
            return np.stack([c * vv[:, 0] - s * vv[:, 1], s * vv[:, 0] + c * vv[:, 1]], 1)

        qs = rot2(self.qs)
        hgt = rot2(self.hgt)
        hgr = rot2(self.hgr)
        hgz = self.hgz
        qs_old, hgt_old, hgr_old, hgz_old = qs, hgt, hgr, hgz
        # rates
        dmx = np.sum(bx * vl[:, :, 0], 1)
        dmy = np.sum(by * vl[:, :, 1], 1)
        dmxy = np.sum(by * vl[:, :, 0], 1) + np.sum(bx * vl[:, :, 1], 1)
        kx = np.sum(bx * wl[:, :, 1], 1)
        ky = -np.sum(by * wl[:, :, 0], 1)
        kxy = np.sum(by * wl[:, :, 1], 1) - np.sum(bx * wl[:, :, 0], 1)
        gx = np.sum(bx * vl[:, :, 2], 1) + wl[:, :, 1].mean(1)
        gy = np.sum(by * vl[:, :, 2], 1) - wl[:, :, 0].mean(1)
        t = m.thick
        z = 0.5 * t[:, None] * m.xi[None, :]  # (E,nip)
        de = np.stack([dmx[:, None] + z * kx[:, None], dmy[:, None] + z * ky[:, None], dmxy[:, None] + z * kxy[:, None]], 2) * dt
        E_, nu_ = self.mat_E[:, None], self.mat_nu[:, None]
        G_ = E_ / (2 * (1 + nu_))
        f = E_ / (1 - nu_**2)
        trial = np.stack([sg[..., 0] + f * (de[..., 0] + nu_ * de[..., 1]),
                          sg[..., 1] + f * (de[..., 1] + nu_ * de[..., 0]),
                          sg[..., 2] + G_ * de[..., 2]], 2)
        if self.prony is not None:                                    # viscoelastic branches: rotated with the frame, exact update
            Cde = np.stack([f * (de[..., 0] + nu_ * de[..., 1]), f * (de[..., 1] + nu_ * de[..., 0]), G_ * de[..., 2]], 2)   # (E,nip,3)
            vr = self.vis
            vr = np.stack([C[..., None] * vr[..., 0] - 2 * CS[..., None] * vr[..., 2] + S[..., None] * vr[..., 1],
                           S[..., None] * vr[..., 0] + 2 * CS[..., None] * vr[..., 2] + C[..., None] * vr[..., 1],
                           CS[..., None] * (vr[..., 0] - vr[..., 1]) + (C - S)[..., None] * vr[..., 2]], 3)        # (E,nip,B,3)
            pg, ptau = self.prony
            a = np.exp(-dt / ptau)                                                                                # (B,)
            gb = pg[m.mat]                                                                                        # (E,B)
            vn = a[None, None, :, None] * vr + (gb[:, None, :, None] * Cde[:, :, None, :]) * ((1 - a) * ptau / dt)[None, None, :, None]
            vm = 0.5 * (vr + vn)
            Ew, nw = self.mat_E[:, None, None], self.mat_nu[:, None, None]
            Gw = Ew / (2 * (1 + nw))
            q = (vm[..., 0] ** 2 + vm[..., 1] ** 2 - 2 * nw * vm[..., 0] * vm[..., 1]) / Ew + vm[..., 2] ** 2 / Gw     # s . C^-1 s
            wt_v = t[:, None] * m.wi[None, :]
            self.eng_visc += dt * float(np.sum(A[:, None, None] * wt_v[:, :, None] * q / (gb[:, None, :] * ptau[None, None, :])))
            sv_old, sv_new = vr.sum(2), vn.sum(2)
            self.vis = vn
        else:
            sv_old = sv_new = 0.0
        tab = np.broadcast_to(self.elem_tab[:, None, :], (len(t), m.nip, self.elem_tab.shape[1]))
        dep = np.broadcast_to(self.elem_dep[:, None], (len(t), m.nip))
        sig_new, ep_new, wp = plane_stress_return(trial, self.ep, tab, dep, np.broadcast_to(E_, self.ep.shape), np.broadcast_to(nu_, self.ep.shape))
        w_i = (0.5 * t[:, None] * m.wi[None, :])  # thickness weight (E,nip), sums to t/2*... see below
        wt = t[:, None] * m.wi[None, :]           # integral weights (sum = t)
        sig_tot = sig_new + sv_new
        N3 = np.einsum("ek,ekc->ec", wt, sig_tot)
        M3 = np.einsum("ek,ekc->ec", wt * z, sig_tot)
        G0 = self.mat_E / (2 * (1 + self.mat_nu))
        ks = m.kappa_s * G0 * t
        qs = qs + dt * ks[:, None] * np.stack([gx, gy], 1)
        # hourglass
        sx = HGV @ xl[:, :, 0].T
        sy_ = HGV @ xl[:, :, 1].T
        gam = HGV[None, :] - bx * sx[:, None] - by * sy_[:, None]  # (E,4)
        Em = self.mat_E / (1 - self.mat_nu**2)
        D = Em * t**3 / 12.0
        kt = m.eps_t * Em * t
        kz = m.eps_w * D / A
        kr = m.eps_r * D
        qt = np.stack([np.sum(gam * vl[:, :, 0], 1), np.sum(gam * vl[:, :, 1], 1)], 1)
        qz = np.sum(gam * vl[:, :, 2], 1)
        qr = np.stack([np.sum(gam * wl[:, :, 0], 1), np.sum(gam * wl[:, :, 1], 1)], 1)
        hgt = hgt + dt * kt[:, None] * qt
        hgz = hgz + dt * kz * qz
        hgr = hgr + dt * kr[:, None] * qr
        # nodal forces (local)
        fx = A[:, None] * (bx * N3[:, 0:1] + by * N3[:, 2:3]) + gam * hgt[:, 0:1]
        fy = A[:, None] * (by * N3[:, 1:2] + bx * N3[:, 2:3]) + gam * hgt[:, 1:2]
        fz = A[:, None] * (bx * qs[:, 0:1] + by * qs[:, 1:2]) + gam * hgz[:, None]
        my = A[:, None] * (bx * M3[:, 0:1] + by * M3[:, 2:3] + 0.25 * qs[:, 0:1]) + gam * hgr[:, 1:2]
        mx = -A[:, None] * (by * M3[:, 1:2] + bx * M3[:, 2:3] + 0.25 * qs[:, 1:2]) + gam * hgr[:, 0:1]
        if m.projection:
            # force projection: zero resultant force and zero resultant moment (the dual of the velocity projection above)
            fl = np.stack([fx, fy, fz], 2)
            ml = np.stack([mx, my, np.zeros_like(mx)], 2)
            dR = np.einsum("eab,eb->ea", Jinv, np.cross(r, fl).sum(1) + ml.sum(1))
            fl = fl - fl.mean(1, keepdims=True) - np.cross(dR[:, None], r)
            ml = ml - A[:, None, None] * dR[:, None]
            fe = fl[:, :, 0:1] * e1[:, None] + fl[:, :, 1:2] * e2[:, None] + fl[:, :, 2:3] * n[:, None]
            me = ml[:, :, 0:1] * e1[:, None] + ml[:, :, 1:2] * e2[:, None] + ml[:, :, 2:3] * n[:, None]
        else:
            fe = fx[:, :, None] * e1[:, None] + fy[:, :, None] * e2[:, None] + fz[:, :, None] * n[:, None]
            me = mx[:, :, None] * e1[:, None] + my[:, :, None] * e2[:, None]
        # energies (rates times dt)
        # internal work by the trapezoidal rule (mean of old rotated and new stress): the end point rule would add
        # 0.5 C de de every step and accumulate noise
        pe = A * np.einsum("ek,ekc,ekc->e", wt, 0.5 * (sg + sv_old + sig_tot), de) / dt
        pe = pe + A * (0.5 * (qs_old[:, 0] + qs[:, 0]) * gx + 0.5 * (qs_old[:, 1] + qs[:, 1]) * gy)
        ph = (np.sum(0.5 * (hgt_old + hgt) * qt, 1) + 0.5 * (hgz_old + hgz) * qz + np.sum(0.5 * (hgr_old + hgr) * qr, 1))
        wpl = np.sum(A[:, None] * wt * wp, 1)
        self.eng[E_INT] += dt * pe.sum()
        self.eng[E_HG] += dt * ph.sum()
        self.eng[E_PLASTIC] += wpl.sum()
        self.sig, self.ep, self.qs, self.hgt, self.hgz, self.hgr = sig_new, ep_new, qs, hgt, hgz, hgr
        self.e1p, self.e2p = e1, e2
        return fe, me

    # ---------------------------------------------------------------- enclosed gas
    def enclosed_volume(self, x):
        """Volume enclosed by the triangulated mid-surface (two triangles per quad) and its gradient dV/dx (N,3)."""
        a, b, c = x[self.tri[:, 0]], x[self.tri[:, 1]], x[self.tri[:, 2]]
        V = float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6.0
        g = np.zeros_like(x)
        np.add.at(g, self.tri[:, 0], np.cross(b, c) / 6.0)
        np.add.at(g, self.tri[:, 1], np.cross(c, a) / 6.0)
        np.add.at(g, self.tri[:, 2], np.cross(a, b) / 6.0)
        return V, g

    def gas_force(self, x):
        gs = self.m.gas
        V, g = self.enclosed_volume(x)
        self.gas_volume = V - gs["V_off"]
        self.gas_pressure = gs["p0"] * (gs["V0"] / self.gas_volume) ** gs["gamma"]
        self.gas_f = (self.gas_pressure - gs["p_amb"]) * g
        return self.gas_f

    # ---------------------------------------------------------------- self contact
    def build_pairs(self, x):
        from scipy.spatial import cKDTree

        m = self.m
        tri = self.tri
        a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
        cen = (a + b + c) / 3.0
        rad = np.max([np.linalg.norm(a - cen, axis=1), np.linalg.norm(b - cen, axis=1), np.linalg.norm(c - cen, axis=1)], axis=0)
        thr_max = 0.5 * (m.node_thick.max() + m.thick.max()) + m.contact_skin
        tree = cKDTree(x)
        lists = tree.query_ball_point(cen, rad + thr_max)
        ti = np.repeat(np.arange(len(tri)), [len(l) for l in lists])
        ni = np.fromiter((i for l in lists for i in l), dtype=np.int64, count=len(ti))
        own = m.quads[self.tri_elem[ti]]
        keep = ~np.any(own == ni[:, None], axis=1)
        ti, ni = ti[keep], ni[keep]
        w = tri_closest(x[ni], a[ti], b[ti], c[ti])
        cp = w[:, 0:1] * a[ti] + w[:, 1:2] * b[ti] + w[:, 2:3] * c[ti]
        d = np.linalg.norm(x[ni] - cp, axis=1)
        thr = 0.5 * (m.node_thick[ni] + m.thick[self.tri_elem[ti]]) + m.contact_skin
        ok = d < thr
        self.pairs = np.stack([ni[ok], ti[ok]], 1)
        self.n_pairs = len(self.pairs)

    def contact_forces(self, x, v, dt):
        m = self.m
        f = np.zeros_like(x)
        self.ctc_pot = 0.0
        if self.n_pairs == 0:
            return f
        ni, ti = self.pairs[:, 0], self.pairs[:, 1]
        tri = self.tri[ti]
        a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
        w = tri_closest(x[ni], a, b, c)
        cp = w[:, 0:1] * a + w[:, 1:2] * b + w[:, 2:3] * c
        dv = x[ni] - cp
        d = np.linalg.norm(dv, axis=1)
        thr = 0.5 * (m.node_thick[ni] + m.thick[self.tri_elem[ti]])
        pen = thr - d
        act = (pen > 0) & (d > 1e-14)
        if not act.any():
            return f
        ni, tri, w, dv, d, pen = ni[act], tri[act], w[act], dv[act], d[act], pen[act]
        nh = dv / d[:, None]
        mi = m.mass[ni]
        ms = 1.0 / np.sum(w**2 / m.mass[tri], 1)
        mu_ = mi * ms / (mi + ms)
        k = m.contact_alpha * mu_ / (dt * dt)
        Fn = k * pen
        self.ctc_pot = float(0.5 * np.sum(k * pen * pen))
        F = Fn[:, None] * nh
        if m.contact_friction > 0:
            vs = w[:, 0:1] * v[tri[:, 0]] + w[:, 1:2] * v[tri[:, 1]] + w[:, 2:3] * v[tri[:, 2]]
            vr = v[ni] - vs
            vt = vr - np.sum(vr * nh, 1, keepdims=True) * nh
            vtn = np.linalg.norm(vt, axis=1)
            sc = np.tanh(vtn / m.contact_vreg) / np.maximum(vtn, 1e-30)
            Ft = -(m.contact_friction * Fn * sc)[:, None] * vt
            self.eng[E_SFRIC] += dt * float(np.sum(-Ft * vt))
            F = F + Ft
        np.add.at(f, ni, F)
        for k_ in range(3):
            np.add.at(f, tri[:, k_], -w[:, k_:k_ + 1] * F)
        return f

    # ---------------------------------------------------------------- step
    def step(self, n=1):
        m = self.m
        dt = self.dt
        N = m.n_nodes
        q = m.quads.ravel()
        for _ in range(n):
            fe, me = self.element_step(self.x, self.v, self.w, dt)
            fint = np.stack([np.bincount(q, weights=fe[:, :, a].ravel(), minlength=N) for a in range(3)], 1)
            mint = np.stack([np.bincount(q, weights=me[:, :, a].ravel(), minlength=N) for a in range(3)], 1)
            if m.self_contact:
                if self.steps % m.contact_rebuild == 0:
                    self.build_pairs(self.x)
                fc = self.contact_forces(self.x, self.v, dt)
            else:
                fc = 0.0
            fext = m.ext_f * self.load
            mext = m.ext_m * self.load
            if m.gas is not None:
                fext = fext + self.gas_force(self.x)
                self.gas_work += dt * float(np.sum(self.gas_f * self.v))
            ftot = -fint + fc + fext - m.damping * m.mass[:, None] * self.v
            mtot = -mint + mext - m.damping * m.inertia[:, None] * self.w
            self.eng[E_DAMP] += dt * m.damping * float(np.sum(m.mass[:, None] * self.v**2) + np.sum(m.inertia[:, None] * self.w**2))
            self.eng[E_EXT] += dt * float(np.sum((fext - (self.gas_f if m.gas is not None else 0.0)) * self.v) + np.sum(mext * self.w))
            vfree = self.v + dt * ftot / m.mass[:, None] * m.free_v
            self.w = self.w + dt * mtot / m.inertia[:, None] * m.free_w
            self.plane_force_last[:] = 0.0
            for pi, (pt, nrm, vel, mu) in enumerate(self.planes):
                self.plane_p[pi] = self.plane_p[pi] + dt * vel
                pn = self.plane_p[pi]
                g = (self.x + dt * vfree - pn) @ nrm - 0.5 * m.node_thick
                hit = g < 0
                if not hit.any():
                    continue
                k = np.nonzero(hit)[0]
                dvn = -g[k] / dt
                vc = vfree[k] + dvn[:, None] * nrm
                vrel = vc - vel
                vt = vrel - (vrel @ nrm)[:, None] * nrm
                vtn = np.linalg.norm(vt, axis=1)
                dvt = np.minimum(vtn, mu * dvn)
                vnew = vc - (dvt / np.maximum(vtn, 1e-300))[:, None] * vt
                dv = vnew - vfree[k]
                mk = m.mass[k][:, None]
                fplane = -(mk * dv).sum(0) / dt  # force on the plane
                self.plane_force_last[pi] += fplane
                self.plane_impulse[pi] += fplane * dt
                vmid = 0.5 * (self.v[k] + vnew)
                self.eng[E_PLATE] += float(np.sum(mk * dv * vel))
                self.eng[E_CDISS] += float(np.sum(mk * dv * (vel - vmid)))
                vfree[k] = vnew
            self.body_force_last[:] = 0.0
            self.body_moment_last[:] = 0.0
            for bi in range(len(self.body_p)):
                self.body_p[bi] = self.body_p[bi] + dt * self.body_v[bi]
                vel, mu = self.body_v[bi], self.body_mu[bi]
                sd, nrm = body_sdf(self.x + dt * vfree, self.body_p[bi], self.body_R[bi], self.body_h[bi], self.body_r[bi])
                g = sd - 0.5 * m.node_thick
                hit = g < 0
                if not hit.any():
                    continue
                k = np.nonzero(hit)[0]
                nk = nrm[k]
                dvn = -g[k] / dt
                vc = vfree[k] + dvn[:, None] * nk
                vrel = vc - vel
                vt = vrel - np.sum(vrel * nk, 1)[:, None] * nk
                vtn = np.linalg.norm(vt, axis=1)
                dvt = np.minimum(vtn, mu * dvn)
                vnew = vc - (dvt / np.maximum(vtn, 1e-300))[:, None] * vt
                dv = vnew - vfree[k]
                mk = m.mass[k][:, None]
                fb = -(mk * dv) / dt  # force on the body
                self.body_force_last[bi] += fb.sum(0)
                self.body_moment_last[bi] += np.cross(self.x[k] - self.body_p[bi], fb).sum(0)
                vmid = 0.5 * (self.v[k] + vnew)
                self.eng[E_PLATE] += float(np.sum(mk * dv * vel))
                self.eng[E_CDISS] += float(np.sum(mk * dv * (vel - vmid)))
                vfree[k] = vnew
            self.body_impulse += self.body_force_last * dt
            self.body_moment_impulse += self.body_moment_last * dt
            self.v = vfree
            self.x = self.x + dt * self.v
            self.steps += 1
            self.time += dt

    # ---------------------------------------------------------------- outputs
    def energies(self):
        m = self.m
        ke_t = 0.5 * float(np.sum(m.mass[:, None] * self.v**2))
        ke_r = 0.5 * float(np.sum(m.inertia[:, None] * self.w**2))
        return dict(kinetic=ke_t + ke_r, kinetic_trans=ke_t, kinetic_rot=ke_r, internal=self.eng[E_INT], plastic=self.eng[E_PLASTIC],
                    hourglass=self.eng[E_HG], damping=self.eng[E_DAMP], plate_work=self.eng[E_PLATE],
                    contact_dissipation=self.eng[E_CDISS] + self.eng[E_SFRIC], plane_dissipation=self.eng[E_CDISS], self_friction=self.eng[E_SFRIC], contact_potential=self.ctc_pot, external=self.eng[E_EXT] + self.eng[E_PLATE],
                    gas_work=self.gas_work, viscous=self.eng_visc)

    def positions(self):
        return self.x.copy()

    def velocities(self):
        return self.v.copy()

    def stable_dt(self, safety=0.8):
        return self.m.refresh_dt(self.x, safety)

    def set_dt(self, dt):
        self.dt = float(dt)

    def set_load(self, s):
        self.load = float(s)

    def set_gas(self, p0, V0, gamma, p_amb, V_off):
        """Enclosed gas from now on (see :class:`~.model.ShellModel`, field ``gas``)."""
        self.m.gas = dict(p0=float(p0), V0=float(V0), gamma=float(gamma), p_amb=float(p_amb), V_off=float(V_off))
        self.gas_force(self.x)

    _STATE = ("x", "v", "w", "sig", "ep", "qs", "hgt", "hgz", "hgr", "e1p", "e2p", "eng", "vis")

    def export_state(self):
        """Full solver state (nodes, element state, energy accumulators), see :meth:`import_state`."""
        return {k: np.array(getattr(self, k), copy=True) for k in self._STATE} | {"gas_work": self.gas_work, "ctc_pot": self.ctc_pot,
                                                                                    "eng_visc": self.eng_visc}

    def import_state(self, a):
        for k in self._STATE:
            setattr(self, k, np.array(a[k], copy=True))
        self.gas_work, self.ctc_pot, self.eng_visc = a["gas_work"], a["ctc_pot"], a["eng_visc"]

    def enable_prony(self, model):
        """Switch on the viscoelastic branches of ``model`` now, with zero branch stress (a relaxed state)."""
        self.prony = (np.array(model.prony_g, float), np.array(model.prony_tau, float))
        self.vis = np.zeros((self.m.n_elem, self.m.nip, len(model.prony_tau), 3))

    def set_damping(self, d):
        """Mass proportional damping coefficient [1/s] from now on (dynamic relaxation of a preload, then 0)."""
        self.m.damping = float(d)

    def set_state(self, v=None, w=None):
        """Overwrite the nodal velocities (N,3) and/or angular velocities (N,3) (initial conditions)."""
        if v is not None:
            self.v = np.array(v, float).reshape(-1, 3)
        if w is not None:
            self.w = np.array(w, float).reshape(-1, 3)

    def set_plane_velocity(self, i, vel):
        pt, nrm, _, mu = self.planes[i]
        self.planes[i] = (pt, nrm, np.asarray(vel, float).copy(), mu)

    def set_body_pose(self, i, p, R):
        self.body_p[i] = np.asarray(p, float)
        self.body_R[i] = np.asarray(R, float)

    def set_body_velocity(self, i, vel):
        self.body_v[i] = np.asarray(vel, float)

    def body_positions(self):
        return self.body_p.copy()

    def body_impulse_total(self):
        """(force impulse, moment impulse about the body centre) on each body since the last reset, (B, 3) each."""
        return self.body_impulse.copy(), self.body_moment_impulse.copy()

    def reset_body_impulse(self):
        self.body_impulse[:] = 0
        self.body_moment_impulse[:] = 0

    def set_free(self, free_v, free_w):
        """Fix (0) or free (1) the translations / rotations of the nodes (N, 3)."""
        self.m.free_v = np.asarray(free_v, float).copy()
        self.m.free_w = np.asarray(free_w, float).copy()

    def plane_positions(self):
        return self.plane_p.copy()

    def plane_impulse_total(self):
        return self.plane_impulse.copy()

    def reset_plane_impulse(self):
        self.plane_impulse[:] = 0

    def plane_force(self):
        return self.plane_force_last.copy()

    def synchronize(self):
        pass
