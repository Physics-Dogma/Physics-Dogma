"""Compiled sub-stepping of the rigid glass with Hertz / Flores contact and the squeeze film (numba; the same code runs as plain Python without it).

``advance`` of :class:`src.grasp.soju_scene.GlassBody` calls :func:`substeps`; the physics and the sources are documented there."""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - numba is a dependency of the project, the fallback only keeps the module importable
    def njit(*a, **k):
        if len(a) == 1 and callable(a[0]):
            return a[0]
        return lambda f: f


@njit(cache=True)
def _mat_vec(A, b):
    out = np.zeros(3)
    for i in range(3):
        for j in range(3):
            out[i] += A[i, j] * b[j]
    return out


@njit(cache=True)
def _rotate(R, w, h):
    """R <- Rodrigues(w h) R, columns re-orthonormalised (Gram-Schmidt)."""
    wn = np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    th = wn * h
    if th < 1e-14:
        return R
    a = w / wn
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    Rm = np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)
    Rn = Rm @ R
    c0 = Rn[:, 0] / np.sqrt(np.sum(Rn[:, 0] ** 2))
    c1 = Rn[:, 1] - np.sum(Rn[:, 1] * c0) * c0
    c1 = c1 / np.sqrt(np.sum(c1 ** 2))
    c2 = np.cross(c0, c1)
    out = np.empty((3, 3))
    out[:, 0] = c0
    out[:, 1] = c1
    out[:, 2] = c2
    return out


@njit(cache=True)
def _interp(z, xs, ys):
    n = len(xs)
    if z <= xs[0]:
        return ys[0]
    if z >= xs[n - 1]:
        return ys[n - 1]
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= z:
            lo = mid
        else:
            hi = mid
    f = (z - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + f * (ys[hi] - ys[lo])


@njit(cache=True)
def _contact(x, R, v, w, com, pts, K, chi, kt_c, x_gt, mu, v0min, act, v0, xi, h, floor_z, infl, jx, jy, jz_tab, jr_tab):
    """Hertz / Flores normal force and Hertz-Mindlin tangential force with the Coulomb limit of all points on the floor and the wall: force and torque about the COM.

    Tangential (2026-11-11b, the ``mindlin`` tangential model of LAMMPS ``pair granular``): per contact point a history of the tangential displacement ``xi`` (zero when the contact
    starts), rotated onto the tangent plane with its length kept and advanced by the tangential velocity of the point over the sub-step ``h``; elastic force -k_t xi with the Mindlin
    no-slip stiffness k_t = 8 G* a, a = sqrt(R d) the contact radius (``kt_c`` = 8 G* sqrt(R)); damping -eta_t v_t with eta_t = ``x_gt`` eta_n, eta_n = K chi d^1.5 / d'_0 the damping
    coefficient of the Flores normal force; Coulomb limit |F_t| <= mu F_n: beyond it the force is mu F_n along the trial force and the history is reset to the displacement that carries
    it (Cundall & Strack 1979, as in LAMMPS). Updates ``act``, ``v0`` and ``xi``; returns F, tau, active count, largest penetration and the number of sticking points."""
    npt = pts.shape[0]
    ox = x[0] - (R[0, 0] * com[0] + R[0, 1] * com[1] + R[0, 2] * com[2])
    oy = x[1] - (R[1, 0] * com[0] + R[1, 1] * com[1] + R[1, 2] * com[2])
    oz = x[2] - (R[2, 0] * com[0] + R[2, 1] * com[1] + R[2, 2] * com[2])
    F = np.zeros(3)
    tau = np.zeros(3)
    cnt = 0
    nstick = 0
    pmax = 0.0
    for i in range(npt):
        px = ox + R[0, 0] * pts[i, 0] + R[0, 1] * pts[i, 1] + R[0, 2] * pts[i, 2]
        py = oy + R[1, 0] * pts[i, 0] + R[1, 1] * pts[i, 1] + R[1, 2] * pts[i, 2]
        pz = oz + R[2, 0] * pts[i, 0] + R[2, 1] * pts[i, 1] + R[2, 2] * pts[i, 2]
        ax = px - x[0]
        ay = py - x[1]
        az = pz - x[2]
        penf = (floor_z + infl) - pz
        dxp = px - jx
        dyp = py - jy
        rad = np.sqrt(dxp * dxp + dyp * dyp)
        if pz <= floor_z:
            penw = -1.0
        else:
            penw = rad - (_interp(pz, jz_tab, jr_tab) - infl)
        if penf <= 0.0 and penw <= 0.0:
            for kind in range(2):
                idx = i + kind * npt
                act[idx] = False
                xi[idx, 0] = 0.0
                xi[idx, 1] = 0.0
                xi[idx, 2] = 0.0
            continue
        vx = v[0] + w[1] * az - w[2] * ay
        vy = v[1] + w[2] * ax - w[0] * az
        vz = v[2] + w[0] * ay - w[1] * ax
        for kind in range(2):
            idx = i + kind * npt
            if kind == 0:
                pen = penf
                nx = 0.0
                ny = 0.0
                nz = 1.0
            else:
                pen = penw
                nx = -dxp / max(rad, 1e-9)
                ny = -dyp / max(rad, 1e-9)
                nz = 0.0
            if pen > 0.0:
                vn = vx * nx + vy * ny + vz * nz
                dd = -vn
                if not act[idx]:
                    v0[idx] = max(dd, v0min)
                    xi[idx, 0] = 0.0
                    xi[idx, 1] = 0.0
                    xi[idx, 2] = 0.0
                act[idx] = True
                pe15 = pen ** 1.5
                fn = K * pe15 * (1.0 + chi * dd / v0[idx])
                if fn < 0.0:
                    fn = 0.0
                tx = vx - vn * nx
                ty = vy - vn * ny
                tz = vz - vn * nz
                # history: onto the tangent plane (length kept), then advanced by the tangential velocity
                hx = xi[idx, 0]
                hy = xi[idx, 1]
                hz = xi[idx, 2]
                hl = np.sqrt(hx * hx + hy * hy + hz * hz)
                hn = hx * nx + hy * ny + hz * nz
                hx -= hn * nx
                hy -= hn * ny
                hz -= hn * nz
                hl2 = np.sqrt(hx * hx + hy * hy + hz * hz)
                if hl2 > 0.0:
                    hx *= hl / hl2
                    hy *= hl / hl2
                    hz *= hl / hl2
                hx += h * tx
                hy += h * ty
                hz += h * tz
                kt = kt_c * np.sqrt(pen)
                eta_t = x_gt * K * chi * pe15 / v0[idx]
                fdx = -eta_t * tx
                fdy = -eta_t * ty
                fdz = -eta_t * tz
                ftx = -kt * hx + fdx
                fty = -kt * hy + fdy
                ftz = -kt * hz + fdz
                ftn = np.sqrt(ftx * ftx + fty * fty + ftz * ftz)
                lim = mu * fn
                if ftn > lim:
                    sc_ = lim / ftn
                    ftx *= sc_
                    fty *= sc_
                    ftz *= sc_
                    if kt > 0.0:
                        hx = -(ftx - fdx) / kt
                        hy = -(fty - fdy) / kt
                        hz = -(ftz - fdz) / kt
                else:
                    nstick += 1
                xi[idx, 0] = hx
                xi[idx, 1] = hy
                xi[idx, 2] = hz
                fx = fn * nx + ftx
                fy = fn * ny + fty
                fz = fn * nz + ftz
                F[0] += fx
                F[1] += fy
                F[2] += fz
                tau[0] += ay * fz - az * fy
                tau[1] += az * fx - ax * fz
                tau[2] += ax * fy - ay * fx
                cnt += 1
                if pen > pmax:
                    pmax = pen
            else:
                act[idx] = False
                xi[idx, 0] = 0.0
                xi[idx, 1] = 0.0
                xi[idx, 2] = 0.0
    return F, tau, cnt, pmax, nstick


@njit(cache=True)
def _nearest(x, R, v, w, com, pts, floor_z, infl, jx, jy, jz_tab, jr_tab):
    npt = pts.shape[0]
    ox = x[0] - (R[0, 0] * com[0] + R[0, 1] * com[1] + R[0, 2] * com[2])
    oy = x[1] - (R[1, 0] * com[0] + R[1, 1] * com[1] + R[1, 2] * com[2])
    oz = x[2] - (R[2, 0] * com[0] + R[2, 1] * com[1] + R[2, 2] * com[2])
    gap = 1e9
    closing = 0.0
    for i in range(npt):
        px = ox + R[0, 0] * pts[i, 0] + R[0, 1] * pts[i, 1] + R[0, 2] * pts[i, 2]
        py = oy + R[1, 0] * pts[i, 0] + R[1, 1] * pts[i, 1] + R[1, 2] * pts[i, 2]
        pz = oz + R[2, 0] * pts[i, 0] + R[2, 1] * pts[i, 1] + R[2, 2] * pts[i, 2]
        ax = px - x[0]
        ay = py - x[1]
        az = pz - x[2]
        g = pz - (floor_z + infl)
        if g < gap:
            gap = g
        vx = v[0] + w[1] * az - w[2] * ay
        vy = v[1] + w[2] * ax - w[0] * az
        vz = v[2] + w[0] * ay - w[1] * ax
        if -vz > closing:
            closing = -vz
        if pz > floor_z:
            dxp = px - jx
            dyp = py - jy
            rad = np.sqrt(dxp * dxp + dyp * dyp)
            gw = _interp(pz, jz_tab, jr_tab) - infl - rad
            if gw < gap:
                gap = gw
            vw = (vx * dxp + vy * dyp) / max(rad, 1e-9)
            if vw > closing:
                closing = vw
    return gap, closing


@njit(cache=True)
def substeps(T, x, R, v, w, I_body, com, pts, m, F_fl, tau_fl, g, floor_z, infl, jx, jy, jz_tab, jr_tab,
             K, chi, kt_c, x_gt, mu, v0min, act, v0, xi, n_ring, rec_c0, film_hc, film_gs, sealed, h_max, sub_om, sub_d, use_film):
    """Integrate the glass over ``T``: gravity, the constant fluid force and torque, the squeeze film of the dish under the foot, Hertz / Flores / Mindlin contact, on the real mass and inertia.

    Squeeze film (``use_film``): the dish under the foot is closed by the flat ring of the foot (a recessed pad): the liquid it displaces leaves through the gap under the ring. Reynolds
    equation for the ring Ri < r < Ro with the recess at a uniform pressure: F = c q, c = 3 pi mu (Ro^4 - Ri^4) / (2 h^3) = ``rec_c0`` / h^3 against the closing speed q of the foot
    (derivation in the README, 2026-11-11b). The gap h: h^3 = mean over the ``n_ring`` points of the ring of max(h_i, ``film_gs``)^3 (the conductance of the ring), h_i above the contact
    plane. ``sealed`` (the lattice has no liquid path between the dish and the jar, its pocket force is replaced by the scene): the whole film; else the part the lattice does not
    resolve, c(h) - c(h_c) below the cut-off ``film_hc`` (Nguyen & Ladd 2002; Costa et al. 2015 eq. 34). The film acts at the centre of the ring along the vertical and is integrated
    implicitly (backward Euler of the damper on the velocity of that point), so its stiffness does not limit the sub-step.

    Returns x, R, v, w, the velocity changes made by the contact (dv_c, dw_c), the largest contact count, the largest penetration, the number of sub-steps, the time-mean film force
    (vertical) and the smallest number of sticking contact points of the last sub-step."""
    x = x.copy()
    R = R.copy()
    v = v.copy()
    w = w.copy()
    dv_c = np.zeros(3)
    dw_c = np.zeros(3)
    cmax = 0
    pen_max = 0.0
    nsub = 0
    stick_last = 0
    J_film = 0.0
    t = 0.0
    K_tot = n_ring * K
    c_hc = rec_c0 / film_hc ** 3
    # constant acceleration (gravity and the fluid force held over the step): in a free-flight step the position update
    # x += h v_new - h^2 a_c / 2 = h v_old + h^2 a_c / 2 is exact (symplectic Euler alone loses m g^2 h^2 / 2 per step,
    # 3.5 % of the energy per 0.4 s flight at 1/240 s, 2026-11-12); a_max bounds the time of impact
    a_c = F_fl / m
    a_c[2] -= g
    a_max = np.sqrt(a_c[0] * a_c[0] + a_c[1] * a_c[1] + a_c[2] * a_c[2])
    while t < T - 1e-15:
        gap_min, closing = _nearest(x, R, v, w, com, pts, floor_z, infl, jx, jy, jz_tab, jr_tab)
        anyact = False
        for i in range(act.shape[0]):
            if act[i]:
                anyact = True
                break
        free = gap_min > 3e-3 and not anyact
        if free:
            # free flight: one step, but never past the contact (time of impact from the closing speed and the
            # largest constant acceleration over the step, so the contact is always entered by the sub-stepped branch)
            h = T - t
            if closing > 0.0 or gap_min < 3e-3 + 0.5 * a_max * h * h:
                reach = closing * h + 0.5 * a_max * h * h
                if reach > gap_min - 1.5e-3:
                    h_hit = (gap_min - 1.5e-3) / (closing + np.sqrt(closing * closing + 2.0 * a_max * (gap_min - 1.5e-3)))
                    h = min(h, max(2.0 * h_hit, 1e-9))
        else:
            vref = max(closing, 0.01)
            d_ref = (5.0 * m * vref ** 2 / (4.0 * K_tot)) ** 0.4
            om = np.sqrt(1.5 * K_tot * max(d_ref, 1e-7) ** 0.5 / m)
            h = min(sub_om * 0.2 / om, h_max)
            if closing > 0.02:
                h = min(h, sub_d * 0.03 * d_ref / closing)
            if closing > 0.0 and gap_min > 0.0 and gap_min / closing < h:
                h = max(gap_min / closing, 1e-9)
            h = min(h, T - t)
        Fc, tc, cnt, pmax, nst = _contact(x, R, v, w, com, pts, K, chi, kt_c, x_gt, mu, v0min, act, v0, xi, h, floor_z, infl, jx, jy, jz_tab, jr_tab)
        stick_last = nst
        if cnt > cmax:
            cmax = cnt
        if pmax > pen_max:
            pen_max = pmax
        Fz = F_fl.copy()
        tz_ = tau_fl.copy()
        Fz[2] -= m * g
        Ib = R @ I_body @ R.T
        acc = Fz / m + Fc / m
        v = v + h * acc
        dv_c += h * Fc / m
        rhs = tz_ - np.cross(w, Ib @ w)
        dw = np.linalg.solve(Ib, rhs + tc)
        w = w + h * dw
        dw_c += h * np.linalg.solve(Ib, tc)
        if use_film:
            # recessed-pad squeeze film, implicit: impulse J e_z at the centre of the ring (origin of the glass frame)
            ox = -(R[0, 0] * com[0] + R[0, 1] * com[1] + R[0, 2] * com[2])
            oy = -(R[1, 0] * com[0] + R[1, 1] * com[1] + R[1, 2] * com[2])
            oz = x[2] - (R[2, 0] * com[0] + R[2, 1] * com[1] + R[2, 2] * com[2])
            s3 = 0.0
            for i in range(n_ring):
                rz = R[2, 0] * pts[i, 0] + R[2, 1] * pts[i, 1] + R[2, 2] * pts[i, 2]
                gi = max(oz + rz - (floor_z + infl), film_gs)
                s3 += gi * gi * gi
            heff3 = s3 / n_ring
            c = rec_c0 / heff3
            if not sealed:
                c = c - c_hc if heff3 < film_hc ** 3 else 0.0
            if c > 0.0:
                sx = oy                      # s = r_o x e_z, r_o = (ox, oy, oz - x_z)
                sy = -ox
                Is = np.linalg.solve(Ib, np.array([sx, sy, 0.0]))
                inv_m = 1.0 / m + sx * Is[0] + sy * Is[1]
                u = v[2] + (w[0] * oy - w[1] * ox)
                u_new = u / (1.0 + h * c * inv_m)
                J = (u_new - u) / inv_m
                v[2] += J / m
                w[0] += J * Is[0]
                w[1] += J * Is[1]
                w[2] += J * Is[2]
                J_film += J
        if free:
            x = x + h * v - 0.5 * h * h * a_c       # exact for the constant acceleration of the flight (no contact force in this step)
        else:
            x = x + h * v                            # symplectic Euler in contact (h of microseconds: the h^2 term is below 1e-9 m)
        R = _rotate(R, w, h)
        t += h
        nsub += 1
    return x, R, v, w, dv_c, dw_c, cmax, pen_max, nsub, J_film / T, stick_last
