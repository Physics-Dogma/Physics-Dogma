"""Cubic tensor-product GLL Reissner–Mindlin shell for the recorded can pinch.

Six nodal velocities, current-surface gradient, plane-stress J2 return at five
thickness points. The quadrature and the mass matrix are collocated. Tool and
self-contact use the existing Warp engine and the subfacets between GLL nodes.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import warp as wp
from dent_method_bench import prep, save, scene
from dent_displacement_replay import can
from src.shell import warp_engine as sh
from src.shell.model import characteristic_length, element_geometry

G = np.array([-1.0, -1 / np.sqrt(5.0), 1 / np.sqrt(5.0), 1.0])
W = np.array([1.0, 5.0, 5.0, 1.0]) / 6
L = [
    np.poly1d(np.poly(np.delete(G, i))) / np.prod(G[i] - np.delete(G, i))
    for i in range(4)
]
D = np.stack([p.deriv()(G) for p in L], axis=1)


@wp.kernel
def response(
    conn: wp.array(dtype=int),
    d: wp.array2d(dtype=float),
    wt: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    omega: wp.array(dtype=wp.vec3),
    thick: wp.array(dtype=float),
    material: wp.array(dtype=int),
    young: wp.array(dtype=float),
    poisson: wp.array(dtype=float),
    table: wp.array(dtype=float),
    dep: wp.array(dtype=float),
    ntab: int,
    xi: wp.array(dtype=float),
    wi: wp.array(dtype=float),
    nip: int,
    shear_factor: float,
    dtv: wp.array(dtype=float),
    prev: wp.array(dtype=wp.vec3),
    stress: wp.array(dtype=wp.vec3),
    plastic: wp.array(dtype=float),
    shear: wp.array(dtype=wp.vec2),
    flux: wp.array2d(dtype=wp.vec3),
):
    k = wp.tid()
    start = k - k % 16
    i = k % 4
    j = (k % 16) // 4
    n = conn[k]
    a = wp.vec3(0.0)
    b = wp.vec3(0.0)
    u = wp.vec3(0.0)
    s = wp.vec3(0.0)
    r = wp.vec3(0.0)
    p = wp.vec3(0.0)
    for h in range(4):
        ix = conn[start + 4 * j + h]
        iy = conn[start + 4 * h + i]
        a += d[i, h] * (x[ix] - x[n])
        b += d[j, h] * (x[iy] - x[n])
        u += d[i, h] * (v[ix] - v[n])
        s += d[j, h] * (v[iy] - v[n])
        r += d[i, h] * (omega[ix] - omega[n])
        p += d[j, h] * (omega[iy] - omega[n])
    aa = wp.length(a)
    normal = wp.normalize(wp.cross(a, b))
    e1 = a / aa
    e2 = wp.cross(normal, e1)
    ba = wp.dot(b, e1)
    bb = wp.dot(b, e2)
    area = aa * bb * wt[i] * wt[j]
    vx = u / aa
    vy = (s - ba * vx) / bb
    rx = r / aa
    ry = (p - ba * rx) / bb
    dt = dtv[0]
    t = thick[k]
    m = material[k]
    E = young[m]
    nu = poisson[m]
    mu = E / (2.0 * (1.0 + nu))
    C = E / (1.0 - nu * nu)
    spin = 0.5 * (wp.dot(vx, e2) - wp.dot(vy, e1)) * dt
    ca = wp.dot(prev[k], e1)
    sa = wp.dot(prev[k], e2)
    mag = wp.sqrt(ca * ca + sa * sa)
    cs = (ca * wp.cos(spin) - sa * wp.sin(spin)) / mag
    sn = (sa * wp.cos(spin) + ca * wp.sin(spin)) / mag
    N = wp.vec3(0.0)
    M = wp.vec3(0.0)
    for h in range(nip):
        z = 0.5 * t * xi[h]
        q = k * nip + h
        old = stress[q]
        ex = (wp.dot(vx, e1) + z * wp.dot(rx, e2)) * dt
        ey = (wp.dot(vy, e2) - z * wp.dot(ry, e1)) * dt
        xy = (
            wp.dot(vx, e2) + wp.dot(vy, e1) + z * (wp.dot(ry, e2) - wp.dot(rx, e1))
        ) * dt
        sx = (
            cs * cs * old[0]
            - 2.0 * cs * sn * old[2]
            + sn * sn * old[1]
            + C * (ex + nu * ey)
        )
        sy = (
            sn * sn * old[0]
            + 2.0 * cs * sn * old[2]
            + cs * cs * old[1]
            + C * (ey + nu * ex)
        )
        tau = cs * sn * (old[0] - old[1]) + (cs * cs - sn * sn) * old[2] + mu * xy
        sx, sy, tau, ep, work = sh.return_map(
            sx, sy, tau, plastic[q], table, m * ntab, ntab, dep[m], E, nu
        )
        sig = wp.vec3(sx, sy, tau)
        stress[q] = sig
        plastic[q] = ep
        N += t * wi[h] * sig
        M += z * t * wi[h] * sig
    oldq = shear[k]
    # Angular velocity convention matches the existing shell force/moment kernel.
    qx = (
        cs * oldq[0]
        - sn * oldq[1]
        + dt * shear_factor * mu * t * (wp.dot(vx, normal) + wp.dot(omega[n], e2))
    )
    qy = (
        sn * oldq[0]
        + cs * oldq[1]
        + dt * shear_factor * mu * t * (wp.dot(vy, normal) - wp.dot(omega[n], e1))
    )
    shear[k] = wp.vec2(qx, qy)
    prev[k] = e1
    fx = N[0] * e1 + N[2] * e2 + qx * normal
    fy = N[2] * e1 + N[1] * e2 + qy * normal
    mx = -M[2] * e1 + M[0] * e2
    my = -M[1] * e1 + M[2] * e2
    flux[k, 0] = area * (fx / aa - fy * ba / (aa * bb))
    flux[k, 1] = area * fy / bb
    flux[k, 2] = area * (mx / aa - my * ba / (aa * bb))
    flux[k, 3] = area * my / bb
    flux[k, 4] = area * (qx * e2 - qy * e1)


@wp.kernel
def assemble(
    ptr: wp.array(dtype=int),
    ids: wp.array(dtype=int),
    store: wp.array(dtype=int),
    d: wp.array2d(dtype=float),
    flux: wp.array2d(dtype=wp.vec3),
    fem: wp.array2d(dtype=float),
):
    n = wp.tid()
    f = wp.vec3(0.0)
    m = wp.vec3(0.0)
    for h in range(ptr[n], ptr[n + 1]):
        k = ids[h]
        start = k - k % 16
        i = k % 4
        j = (k % 16) // 4
        for l in range(4):
            ka = start + 4 * j + l
            kb = start + 4 * l + i
            f += d[l, i] * flux[ka, 0] + d[l, j] * flux[kb, 1]
            m += d[l, i] * flux[ka, 2] + d[l, j] * flux[kb, 3]
        m += flux[k, 4]
    slot = store[n]
    a = 6 * (slot % 4)
    el = slot // 4
    for i in range(3):
        fem[a + i, el] = f[i]
        fem[a + 3 + i, el] = m[i]


def divide(start, end):
    return np.rint(
        np.linspace(start, end, max(1, round((end - start) / 3)) + 1)
    ).astype(int)


def mesh(w):
    m = w.m
    c = w.n_circ
    rows = m.x0.reshape(-1, c, 3)
    nr = len(rows) - 1
    profile = np.stack(
        (np.linalg.norm(rows[:, :, :2], axis=2).mean(1), rows[:, :, 2].mean(1)), axis=1
    )
    tangent = np.diff(profile, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    breaks = np.unique(
        np.r_[
            0,
            np.flatnonzero((tangent[:-1] * tangent[1:]).sum(1) < np.cos(np.deg2rad(15)))
            + 1,
            np.flatnonzero(np.diff(m.mat.reshape(nr, c)[:, 0])) + 1,
            nr,
        ]
    )
    zb = np.unique(
        np.concatenate([divide(a, b) for a, b in zip(breaks[:-1], breaks[1:])])
    )
    cb = np.rint(np.linspace(0, c, round(c / 4) + 1)).astype(int)

    def coords(edges):
        return np.r_[
            ((edges[:-1, None] + np.diff(edges)[:, None] * (1 + G[:3]) / 2)).ravel(),
            edges[-1],
        ]

    z = coords(zb)
    col = coords(cb)[:-1]
    nc = len(col)

    def sample(grid):
        iz = np.minimum(z.astype(int), nr - 1)
        ic = col.astype(int) % c
        dz = (z - iz)[:, None, None]
        dc = (col - ic)[None, :, None]
        lower = (1 - dc) * grid[iz[:, None], ic] + dc * grid[iz[:, None], (ic + 1) % c]
        upper = (1 - dc) * grid[iz[:, None] + 1, ic] + dc * grid[
            iz[:, None] + 1, (ic + 1) % c
        ]
        return ((1 - dz) * lower + dz * upper).reshape(-1, 3)

    x = sample(rows)
    node = np.arange(len(x)).reshape(len(z), nc)
    q = np.stack(
        (
            node[:-1],
            np.roll(node[:-1], -1, axis=1),
            np.roll(node[1:], -1, axis=1),
            node[1:],
        ),
        axis=-1,
    ).reshape(-1, 4)
    iz, ic = np.meshgrid(np.arange(len(zb) - 1), np.arange(len(cb) - 1), indexing="ij")
    ij = np.arange(4)
    conn = node[
        (3 * iz.ravel()[:, None, None] + ij[None, :, None]),
        (3 * ic.ravel()[:, None, None] + ij) % nc,
    ]
    X = x[conn]
    a = np.einsum("ij,ebjk->ebik", D, X)
    b = np.einsum("ij,ejbk->eibk", D, X)
    area = np.linalg.norm(np.cross(a, b), axis=-1) * W[None, :, None] * W
    refarea = element_geometry(m.x0, m.quads)[-1]
    length = characteristic_length(m.x0, m.quads, refarea)
    cm = m.matRho[m.mat] * refarea * m.thick * m.elem_scale

    # Recover rotary inertia factor used by this model from its nodal inertia.
    def isum(beta):
        return (cm * np.maximum(m.thick**2, beta * length**2) / 12).sum()

    from scipy.optimize import brentq

    beta = (
        brentq(lambda q: isum(q) - m.inertia.sum(), 0.0, 1.0e4)
        if isum(0) < m.inertia.sum()
        else 0.0
    )
    inertia = cm * np.maximum(m.thick**2, beta * length**2) / 12
    rz = np.minimum(
        (zb[:-1, None] + np.diff(zb)[:, None] * (1 + G) / 2).astype(int),
        zb[1:, None] - 1,
    )
    rc = np.minimum(
        (cb[:-1, None] + np.diff(cb)[:, None] * (1 + G) / 2).astype(int),
        cb[1:, None] - 1,
    )
    ref = rz[iz.ravel(), :, None] * c + rc[ic.ravel(), None, :]

    def lump(field):
        # Preserve each reference patch's effective mass or rotary inertia.
        total = np.add.reduceat(
            np.add.reduceat(field.reshape(nr, c), zb[:-1], axis=0), cb[:-1], axis=1
        ).ravel()
        val = area * (field / refarea)[ref]
        val *= (total / val.sum((1, 2)))[:, None, None]
        return np.bincount(conn.ravel(), weights=val.ravel(), minlength=len(x))

    mass = lump(cm)
    rot = lump(inertia)
    cz = np.minimum(((z[:-1] + z[1:]) / 2).astype(int), nr - 1)
    cc = ((col + np.r_[col[1:], c]) / 2).astype(int) % c
    sub = cz[:, None] * c + cc
    th = m.thick[sub.ravel()]
    nth = np.bincount(q.ravel(), weights=np.repeat(th, 4)) / np.bincount(q.ravel())
    assert np.all(m.free_v == 1) and np.all(m.free_w == 1) and not np.any(m.ext_m)
    accel = sample((m.ext_f / m.mass[:, None]).reshape(rows.shape))
    model = replace(
        m,
        x0=x,
        quads=q,
        thick=th,
        mat=m.mat[sub.ravel()],
        mass=mass,
        inertia=rot,
        free_v=np.ones_like(x),
        free_w=np.ones_like(x),
        ext_f=accel * mass[:, None],
        ext_m=np.zeros_like(x),
        node_thick=nth,
        elem_scale=m.elem_scale[sub.ravel()],
    )
    assert np.allclose(
        [mass.sum(), rot.sum()], [m.mass.sum(), m.inertia.sum()], rtol=1e-12, atol=1e-20
    )
    return model, conn, ref, a, zb, cb


class Spectral(sh.WarpEngine):
    def __init__(self, w):
        model, conn, ref, a, self.zb, self.cb = mesh(w)
        super().__init__(model)
        self.conn_cpu = conn

        def arr(a, kind):
            return wp.array(np.ascontiguousarray(a), dtype=kind, device=self.dev)

        self.scn = arr(conn.ravel(), int)
        self.sd = arr(D, float)
        self.sw = arr(W, float)
        self.st = arr(w.m.thick[ref.ravel()], float)
        self.sm = arr(w.m.mat[ref.ravel()], int)
        self.frame = arr(
            (a / np.linalg.norm(a, axis=-1, keepdims=True)).reshape(-1, 3), wp.vec3
        )
        self.nq = conn.size
        self.stress = wp.zeros(conn.size * self.nip, wp.vec3, device=self.dev)
        self.plastic = wp.zeros(conn.size * self.nip, float, device=self.dev)
        self.shear = wp.zeros(conn.size, wp.vec2, device=self.dev)
        self.flux = wp.zeros((conn.size, 5), wp.vec3, device=self.dev)
        self.ptr = arr(np.r_[0, np.cumsum(np.bincount(conn.ravel()))], int)
        self.ids = arr(np.argsort(conn.ravel(), kind="stable"), int)
        self.store = arr(np.unique(model.quads.ravel(), return_index=True)[1], int)
        for key in ("bp", "bpd", "bR", "pp", "bv", "pv"):
            wp.copy(getattr(self, key), getattr(w.eng, key))

    def internal(self):
        wp.launch(
            response,
            self.nq,
            [
                self.scn,
                self.sd,
                self.sw,
                self.x,
                self.v,
                self.w,
                self.st,
                self.sm,
                self.matE,
                self.matNu,
                self.tab,
                self.dep,
                self.ntab,
                self.xi,
                self.wi,
                self.nip,
                float(self.m.kappa_s),
                self.dt_arr,
                self.frame,
                self.stress,
                self.plastic,
                self.shear,
                self.flux,
            ],
            device=self.dev,
        )
        wp.launch(
            assemble,
            self.N,
            [self.ptr, self.ids, self.store, self.sd, self.flux, self.fem],
            device=self.dev,
        )

    def _element_step(self):
        wp.launch(
            sh.pre_step,
            max(self.P, 1),
            [
                self.pp,
                self.pv,
                self.dt_arr,
                self.plast,
                self.pimp,
                self.dtl,
                self.P,
                self.cpot,
            ],
            device=self.dev,
        )
        wp.launch(
            sh.pre_step_bodies,
            self.NB,
            [
                self.bp,
                self.bpd,
                self.bv,
                self.dt_arr,
                self.blf,
                self.blm,
                self.bimp,
                self.bimpm,
                self.bdtl,
            ],
            device=self.dev,
        )
        self.internal()


def on_reference(w, conn, zb, cb, field, cubic=True):
    """Evaluate the computed field at the material coordinates of the Q4 reference."""

    def lookup(edges, n):
        v = np.arange(n)
        cells = np.minimum(np.searchsorted(edges, v, side="right") - 1, len(edges) - 2)
        xx = 2 * (v - edges[cells]) / np.diff(edges)[cells] - 1
        if cubic:
            weights = np.stack([p(xx) for p in L], axis=1)
        else:
            weights = np.stack([np.interp(xx, G, row) for row in np.eye(4)], axis=1)
        return cells, weights

    r, rz = lookup(zb, len(w.x_init) // w.n_circ)
    c, cc = lookup(cb, w.n_circ)
    grid = conn.reshape(len(zb) - 1, len(cb) - 1, 4, 4)
    return np.einsum(
        "ri,cj,rcijk->rck", rz, cc, field[grid[r[:, None], c]], optimize=True
    ).reshape(-1, 3)


def patch_checks(e):
    errors = {}
    for power in range(4):
        exact = power * G ** (max(0, power - 1))
        assert np.max(np.abs(D @ G**power - exact)) < 1e-13
    x = e.positions()
    for name, v, omega in [
        ("translation", np.tile([0.2, -0.3, 0.1], (e.N, 1)), np.zeros_like(x)),
        (
            "rotation",
            np.cross(np.array([0.0, 0.0, 1.0]), x),
            np.tile([0.0, 0.0, 1.0], (e.N, 1)),
        ),
        ("dilation", x, np.zeros_like(x)),
    ]:
        e.v.assign(v.astype("f"))
        e.w.assign(omega.astype("f"))
        e.internal()
        stress = e.stress.numpy().reshape(e.nq, e.nip, 3)
        if name == "dilation":
            expect = (
                e.matE.numpy()[e.sm.numpy()] / (1 - e.matNu.numpy()[e.sm.numpy()])
            ) * e.dt_arr.numpy()[0]
            error = np.max(
                np.abs(stress[:, :, :2] - expect[:, None, None]) / expect[:, None, None]
            )
            errors["affine_stress_rel"] = float(error)
            assert error < 0.003, errors
        else:
            errors[name + "_max_stress_Pa"] = float(abs(stress).max())
            errors[name + "_max_shear_N_m"] = float(abs(e.shear.numpy()).max())
            assert (
                abs(stress).max() < 0.1 and abs(e.shear.numpy()).max() < 1.0e-4
            ), errors
        e.stress.zero_()
        e.plastic.zero_()
        e.shear.zero_()
    e.v.zero_()
    e.w.zero_()
    return errors


def perform(opt):
    w, dirs, t, s = scene()
    if opt.matched_q4:
        model, conn, _, _, zb, cb = mesh(w)
        e = sh.WarpEngine(model)
        for key in ("bp", "bpd", "bR", "pp", "bv", "pv"):
            wp.copy(getattr(e, key), getattr(w.eng, key))
    else:
        e = w.eng if opt.q4 else Spectral(w)
        if not opt.q4:
            conn, zb, cb = e.conn_cpu, e.zb, e.cb
    low_order = opt.q4 or opt.matched_q4
    checks = {} if low_order else patch_checks(e)
    print("checks", checks, flush=True)
    n = opt.substeps
    h = np.diff(t, prepend=0.0)
    count = len(t)

    def arr(x, dt):
        return wp.array(np.ascontiguousarray(x), dt, device=e.dev)

    index = wp.zeros(1, int, device=e.dev)
    dur = arr(h, wp.float64)
    speed = arr(np.diff(s, prepend=0) / h, wp.float64)
    dirs = arr(dirs, wp.vec3d)
    f = wp.zeros(count, wp.float64, device=e.dev)
    ratio = wp.zeros(count, float, device=e.dev)
    # Same physical broad-phase refresh cadence (10 refreshes per controller interval).
    with wp.ScopedCapture(device=e.dev) as graph:
        wp.launch(
            prep,
            e.NB,
            [
                index,
                dur,
                dirs,
                speed,
                e.bv,
                e.dt_arr,
                e.bimp,
                e.bimpm,
                e.bdtl,
                e.dtmin,
                len(dirs),
                n,
            ],
            device=e.dev,
        )
        for j in range(n):
            if j == 0 or (10 * j) // n != (10 * (j - 1)) // n:
                e._rebuild()
            e._one_step()
        wp.launch(
            save,
            1,
            [index, dur, dirs, e.bimp, e.blf, e.bdtl, e.dt_arr, e.dtmin, f, ratio],
            device=e.dev,
        )
    e.synchronize()
    wall = 0.0
    last = 0
    maxs = 0
    dest = opt.output
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / "x0.npy", w.x_init)
    if not opt.q4:
        np.save(
            dest / "initial_bias.npy",
            on_reference(w, conn, zb, cb, e.m.x0, not low_order) - w.x_init,
        )
    stops = sorted(
        set(
            [
                1,
                4,
                12,
                40,
                150,
                163,
                164,
                165,
                170,
                180,
                200,
                *range(300, count, 100),
                count,
            ]
        )
    )
    stop = min(count, opt.intervals)
    for k in sorted({i for i in stops if i <= stop} | {stop}):
        ts = time.perf_counter()
        for it in range(last, k):
            wp.capture_launch(graph.graph)
        e.synchronize()
        wall += time.perf_counter() - ts
        x = e.positions()
        ep = (e.ep if low_order else e.plastic).numpy()
        sn = (e.sig if low_order else e.stress).numpy()
        raw = f.numpy()[:k]
        vmax = float(np.linalg.norm(e.v.numpy(), axis=1).max())
        maxs = max(maxs, vmax)
        if (
            not np.isfinite(x).all()
            or not np.isfinite(sn).all()
            or not np.isfinite(ep).all()
            or not np.isfinite(raw).all()
            or ep.max() > 5
            or vmax > 50
            or np.max(abs(x - e.m.x0)) > 0.15
        ):
            print("FAILED", k, t[k - 1], vmax, float(ep.max()), flush=True)
            (dest / "failed.json").write_text(
                json.dumps(
                    dict(
                        interval=k, time_s=t[k - 1], peak_speed=vmax, ep=float(ep.max())
                    )
                )
            )
            return
        if k == 1 or k % 1000 == 0 or k == stop:
            print("progress", k, round(wall, 2), float(raw[-1]), flush=True)
        current_shape = (
            (x - w.x_init)
            if opt.q4
            else on_reference(w, conn, zb, cb, x - e.m.x0, not low_order)
        )
        if last <= np.argmax(s) < k or k == stop:
            np.save(dest / f"shape_{k}.npy", current_shape)
        last = k
    filt = 0.0
    filtered = []
    for a, dh in zip(raw, h):
        filt += (a - filt) * -np.expm1(-dh / can.DEFAULTS["tau_filter"])
        filtered.append(filt)
    report = dict(
        intervals=last,
        substeps=n,
        complete=last == count,
        wall_s=wall,
        dt_initial_s=h[0] / n,
        dt_min_s=h[:last].min() / n,
        dt_max_s=h[:last].max() / n,
        rtf_shell=t[last - 1] / wall,
        rtf_robot=t[last - 1] * 25 / wall,
        elements=e.E if low_order else len(e.conn_cpu),
        nodes=e.N,
        peak_N=max(filtered),
        end_N=filtered[-1],
        max_sampled_speed=maxs,
        max_final_plastic_strain=float(ep.max()),
        checks=checks,
        mass=float(e.m.mass.sum()),
        rotary_inertia_sum=float(e.m.inertia.sum()),
    )
    np.savez_compressed(
        dest / "trace.npz",
        force=np.column_stack((t[:last], s[:last], raw, filtered)),
        displacement=current_shape,
    )
    (dest / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--substeps", type=int, required=True)
    parser.add_argument("--intervals", type=int, default=99999)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--q4", action="store_true")
    group.add_argument("--matched-q4", action="store_true")
    perform(parser.parse_args())
