"""One-level local Q4 refinement for the recorded can pinch.

Run this file explicitly to simulate both meshes and write the comparison.
The contact sampling lattice stays fixed. Active quadrilaterals alone carry
shell stresses. P interpolates contact-node motion and P.T transfers loads.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import warp as wp
from scipy import sparse
from dent_method_bench import scene
from dent_displacement_replay import can
from dent_replay_compare import align
from src.shell.model import element_geometry
from src.shell import warp_engine as sh


class Grid:
    def __init__(self, world):
        self.m = world.m
        self.cols = c = world.n_circ
        self.rows = r = self.m.n_elem // c
        q = self.m.quads
        fine = np.arange(r * c).reshape(r, c)
        if c % 2 or not np.array_equal(q[:, 0], fine.ravel()):
            raise ValueError(
                "Expected periodic circumferential order and an even number of columns"
            )
        expected = np.column_stack(
            (
                fine.ravel(),
                np.roll(fine, -1, axis=1).ravel(),
                np.roll(fine, -1, axis=1).ravel() + c,
                fine.ravel() + c,
            )
        )
        np.testing.assert_array_equal(q, expected)
        # Pair rows within each material. An unmatched row stays at native resolution.
        mat = self.m.mat.reshape(r, c)
        if np.any(mat != mat[:, :1]):
            raise ValueError("Material layout is not axisymmetric")
        bounds = np.r_[0, np.flatnonzero(np.diff(mat[:, 0])) + 1, r]
        tops = [
            fine[j, ::2]
            for a, b in zip(bounds[:-1], bounds[1:])
            for j in range(a, b - 1, 2)
        ]
        self.top = np.concatenate(tops)
        i = self.top
        self.children = np.column_stack((i, i + 1, i + c, i + c + 1))
        self.fine_parent = np.full(r * c, -1, int)
        self.fine_parent[self.children] = np.arange(len(i))[:, None]
        self.refined = np.zeros(len(i), bool)
        self.area = element_geometry(self.m.x0, q)[-1]

    def layout(self):
        c = self.cols
        q = self.m.quads
        n = self.m.n_nodes
        coarse = np.flatnonzero(~self.refined)
        kids = self.children[coarse]
        fine = np.flatnonzero(~np.isin(self.fine_parent, coarse))
        corners = np.column_stack(
            (q[kids[:, 0], 0], q[kids[:, 1], 1], q[kids[:, 3], 2], q[kids[:, 2], 3])
        )
        cells = np.vstack((corners, q[fine]))
        owner = np.empty(len(q), int)
        owner[kids] = np.arange(len(kids))[:, None]
        owner[fine] = len(kids) + np.arange(len(fine))
        first = np.r_[kids[:, 0], fine]
        # Up to four master nodes per fine contact point. Midpoints shared
        # with a coarse neighbor remain enslaved even after the other side splits.
        support = np.repeat(np.arange(n)[:, None], 4, axis=1)
        weight = np.zeros((n, 4))
        weight[:, 0] = 1
        for mids, a, b in [
            (q[kids[:, 0], 1], 0, 1),
            (q[kids[:, 1], 2], 1, 2),
            (q[kids[:, 2], 2], 2, 3),
            (q[kids[:, 0], 3], 3, 0),
        ]:
            support[mids, :2] = corners[:, [a, b]]
            weight[mids] = [0.5, 0.5, 0, 0]
        centers = q[kids[:, 0], 2]
        support[centers] = corners
        weight[centers] = 0.25
        masters = np.unique(support[weight > 0])
        assert np.all(weight[masters, 0] == 1) and np.all(
            support[masters, 0] == masters
        )
        p = sparse.coo_matrix(
            (weight.ravel(), (np.repeat(np.arange(n), 4), support.ravel())),
            shape=(n, n),
        ).tocsr()
        p.eliminate_zeros()
        area = np.bincount(owner, weights=self.area)
        thick = np.bincount(owner, weights=self.area * self.m.thick) / area
        return dict(
            q=cells,
            owner=owner,
            first=first,
            area=area,
            thick=thick,
            support=support,
            weight=weight,
            masters=masters,
            p=p,
            coarse=coarse,
        )


def colors(layout):
    # In a color no two contact points write the same generalized velocity.
    used = [0] * len(layout["support"])
    batches = []
    for i, (nodes, weights) in enumerate(zip(layout["support"], layout["weight"])):
        ids = nodes[weights > 0]
        mask = 0
        for n in ids:
            mask |= used[n]
        bit = (~mask) & (mask + 1)
        group = bit.bit_length() - 1
        if group == len(batches):
            batches.append([])
        batches[group].append(i)
        for n in ids:
            used[n] |= bit
    return batches


@wp.func
def gather_node(
    i: int,
    ptr: wp.array(dtype=int),
    idx: wp.array(dtype=int),
    wt: wp.array(dtype=float),
    cp: wp.array(dtype=int),
    ci: wp.array(dtype=int),
    cw: wp.array(dtype=float),
    fem: wp.array2d(dtype=float),
    fc: wp.array(dtype=wp.vec3),
    ext: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    inertia: wp.array(dtype=float),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    dt: wp.array(dtype=float),
    damp: float,
    load: wp.array(dtype=float),
):
    f = wp.vec3(0.0)
    m = wp.vec3(0.0)
    for j in range(ptr[i], ptr[i + 1]):
        n = idx[j]
        f += wt[j] * (fc[n] + load[0] * ext[n])
        m += wt[j] * load[0] * torque[n]
    for j in range(cp[i], cp[i + 1]):
        k = ci[j]
        a = (k % 4) * 6
        e = k // 4
        f -= cw[j] * wp.vec3(fem[a, e], fem[a + 1, e], fem[a + 2, e])
        m -= cw[j] * wp.vec3(fem[a + 3, e], fem[a + 4, e], fem[a + 5, e])
    v[i] += dt[0] * (f / mass[i] - damp * v[i])
    w[i] += dt[0] * (m / inertia[i] - damp * w[i])


@wp.kernel
def gather(
    acc: wp.array(dtype=int),
    ptr: wp.array(dtype=int),
    idx: wp.array(dtype=int),
    wt: wp.array(dtype=float),
    cp: wp.array(dtype=int),
    ci: wp.array(dtype=int),
    cw: wp.array(dtype=float),
    fem: wp.array2d(dtype=float),
    fc: wp.array(dtype=wp.vec3),
    ext: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    inertia: wp.array(dtype=float),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    dt: wp.array(dtype=float),
    damp: float,
    load: wp.array(dtype=float),
):
    gather_node(
        acc[wp.tid()],
        ptr,
        idx,
        wt,
        cp,
        ci,
        cw,
        fem,
        fc,
        ext,
        torque,
        mass,
        inertia,
        v,
        w,
        dt,
        damp,
        load,
    )


@wp.func
def correction(
    vel: wp.vec3, body: wp.vec3, normal: wp.vec3, gap: float, dt: float, mu: float
):
    vn = -gap / dt
    rel = vel + vn * normal - body
    vt = rel - wp.dot(rel, normal) * normal
    return vn * normal - wp.min(1.0, mu * vn / wp.max(wp.length(vt), 1.0e-30)) * vt


@wp.func
def apply_rigid_contact(
    i: int,
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    mass: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    thick: wp.array(dtype=float),
    dtv: wp.array(dtype=float),
    pp: wp.array(dtype=wp.vec3),
    pn: wp.array(dtype=wp.vec3),
    pv: wp.array(dtype=wp.vec3),
    pmu: wp.array(dtype=float),
    pf: wp.array(dtype=wp.vec3),
    planes: int,
    bp: wp.array(dtype=wp.vec3),
    bR: wp.array(dtype=wp.mat33),
    bh: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=float),
    bv: wp.array(dtype=wp.vec3),
    bmu: wp.array(dtype=float),
    bf: wp.array(dtype=wp.vec3),
    bm: wp.array(dtype=wp.vec3),
    bodies: int,
    updated: wp.array(dtype=wp.vec3),
    simultaneous: bool,
    obstacle_mask: int = -1,
    reach: float = 0.0,
):
    if obstacle_mask == 0:
        return False
    allowed = obstacle_mask
    velocity = wp.vec3(0.0)
    inv = float(0.0)
    for j in range(4):
        a = weights[i, j]
        if a > 0.0:
            n = support[i, j]
            velocity += a * v[n]
            inv += a * a / mass[n]
    dt = dtv[0]
    impulse = wp.vec3(0.0)
    for p in range(planes):
        if allowed != -1 and (allowed & (1 << p)) == 0:
            continue
        gap = wp.dot(x[i] + dt * velocity - pp[p], pn[p]) - 0.5 * thick[i]
        if gap < 0.0:
            dv = correction(velocity, pv[p], pn[p], gap, dt, pmu[p])
            velocity += dv
            if allowed != -1 and wp.length(velocity) * dt >= reach:
                allowed = (
                    -1
                )  # Check every remaining obstacle at the corrected prediction.
            impulse += dv / inv
            wp.atomic_add(pf, p, -dv / (inv * dt))
    for b in range(bodies):
        if allowed != -1 and (allowed & (1 << (planes + b))) == 0:
            continue
        test = x[i] + dt * velocity
        dist, normal = sh.body_sdf(test, bp[b], bR[b], bh[b], br[b])
        gap = dist - 0.5 * thick[i]
        if gap < 0.0:
            dv = correction(velocity, bv[b], normal, gap, dt, bmu[b])
            velocity += dv
            if allowed != -1 and wp.length(velocity) * dt >= reach:
                allowed = (
                    -1
                )  # Check every remaining obstacle at the corrected prediction.
            impulse += dv / inv
            force = -dv / (inv * dt)
            wp.atomic_add(bf, b, force)
            wp.atomic_add(bm, b, wp.cross(test - bp[b], force))
    if (
        obstacle_mask != -1
        and impulse[0] == 0.0
        and impulse[1] == 0.0
        and impulse[2] == 0.0
    ):
        return False
    for j in range(4):
        a = weights[i, j]
        if a > 0.0:
            n = support[i, j]
            if simultaneous:
                if wp.dot(impulse, impulse) > 0.0:
                    wp.atomic_add(updated, n, a * impulse / mass[n])
            else:
                updated[n] += a * impulse / mass[n]
    return True


@wp.kernel
def rigid_contacts(
    order: wp.array(dtype=int),
    offset: int,
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    mass: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    thick: wp.array(dtype=float),
    dtv: wp.array(dtype=float),
    pp: wp.array(dtype=wp.vec3),
    pn: wp.array(dtype=wp.vec3),
    pv: wp.array(dtype=wp.vec3),
    pmu: wp.array(dtype=float),
    pf: wp.array(dtype=wp.vec3),
    planes: int,
    bp: wp.array(dtype=wp.vec3),
    bR: wp.array(dtype=wp.mat33),
    bh: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=float),
    bv: wp.array(dtype=wp.vec3),
    bmu: wp.array(dtype=float),
    bf: wp.array(dtype=wp.vec3),
    bm: wp.array(dtype=wp.vec3),
    bodies: int,
):
    i = order[offset + wp.tid()]
    apply_rigid_contact(
        i,
        support,
        weights,
        mass,
        x,
        v,
        thick,
        dtv,
        pp,
        pn,
        pv,
        pmu,
        pf,
        planes,
        bp,
        bR,
        bh,
        br,
        bv,
        bmu,
        bf,
        bm,
        bodies,
        v,
        False,
    )


@wp.kernel
def parallel_contacts(
    updated: wp.array(dtype=wp.vec3),
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    mass: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    thick: wp.array(dtype=float),
    dtv: wp.array(dtype=float),
    pp: wp.array(dtype=wp.vec3),
    pn: wp.array(dtype=wp.vec3),
    pv: wp.array(dtype=wp.vec3),
    pmu: wp.array(dtype=float),
    pf: wp.array(dtype=wp.vec3),
    planes: int,
    bp: wp.array(dtype=wp.vec3),
    bR: wp.array(dtype=wp.mat33),
    bh: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=float),
    bv: wp.array(dtype=wp.vec3),
    bmu: wp.array(dtype=float),
    bf: wp.array(dtype=wp.vec3),
    bm: wp.array(dtype=wp.vec3),
    bodies: int,
):
    i = wp.tid()
    apply_rigid_contact(
        i,
        support,
        weights,
        mass,
        x,
        v,
        thick,
        dtv,
        pp,
        pn,
        pv,
        pmu,
        pf,
        planes,
        bp,
        bR,
        bh,
        br,
        bv,
        bmu,
        bf,
        bm,
        bodies,
        updated,
        True,
    )


@wp.kernel
def move(
    master: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    dt: wp.array(dtype=float),
):
    n = master[wp.tid()]
    x[n] += dt[0] * v[n]


@wp.func
def interpolate_node(
    i: int,
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
):
    xx = wp.vec3(0.0)
    vv = wp.vec3(0.0)
    ww = wp.vec3(0.0)
    for j in range(4):
        a = weights[i, j]
        if a > 0.0:
            n = support[i, j]
            xx += a * x[n]
            vv += a * v[n]
            ww += a * w[n]
    x[i] = xx
    v[i] = vv
    w[i] = ww


@wp.kernel
def interpolate(
    slaves: wp.array(dtype=int),
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
):
    interpolate_node(slaves[wp.tid()], support, weights, x, v, w)


def dihedrals(x, layout, grid):
    q = layout["q"]
    owner = layout["owner"].reshape(grid.rows, grid.cols)
    points = x[q]
    normals = np.cross(points[:, 2] - points[:, 0], points[:, 3] - points[:, 1])
    norms = np.linalg.norm(normals, axis=1)
    if np.any(norms < 1.0e-14):
        raise ArithmeticError("Degenerate active shell")
    normals /= norms[:, None]
    original = grid.m.quads.reshape(grid.rows, grid.cols, 4)

    def angle(a, b, edge):
        direction = edge / np.maximum(
            np.linalg.norm(edge, axis=-1, keepdims=True), 1.0e-15
        )
        return np.arctan2(
            (np.cross(normals[a], normals[b]) * direction).sum(-1),
            (normals[a] * normals[b]).sum(-1),
        )

    ax = angle(owner[:-1], owner[1:], x[original[:-1, :, 2]] - x[original[:-1, :, 3]])
    circ = angle(
        owner, np.roll(owner, -1, axis=1), x[original[:, :, 2]] - x[original[:, :, 1]]
    )
    return ax, circ


class CellShell:
    def __init__(self, world, sweeps, contact_method="adaptive"):
        self.contact_method = contact_method
        self.grid = Grid(world)
        self.e = e = world.eng
        self.sweeps = sweeps
        if e.x64_on or not (
            np.all(world.m.free_v == 1) and np.all(world.m.free_w == 1)
        ):
            raise ValueError(
                "This comparison uses free shell nodes and the reference float32 engine"
            )
        self.layout = None
        self.events = []
        if contact_method == "parallel":
            self.frozen_velocity = wp.empty_like(e.v)
        self.rebuild()
        if self.contact_method in (
            "islands",
            "compact",
            "masked",
            "active",
            "hybrid",
            "fused",
            "fused_inline",
            "fused_all",
        ):
            from dent_contact_islands import IslandSchedule

            self.islands = IslandSchedule(self)
            self.islands.update(self)
        e._one_step = self.one_step

    def array(self, v, dtype):
        return wp.array(np.ascontiguousarray(v), dtype=dtype, device=self.e.dev)

    def rebuild(self):
        e = self.e
        g = self.grid
        previous = self.layout
        new = g.layout()
        q = new["q"]
        E = len(q)
        # The same nested bilinear geometry is used on both sides of a split.
        if previous is None:
            self.rest = new["p"] @ g.m.x0
            e.x.assign(self.rest.astype("f"))
        skin = copy.copy(e)
        skin._graph = skin._graph_big = None
        skin.E = E
        skin.quads = self.array(q.ravel(), int)
        skin.thick = self.array(new["thick"], float)
        skin.mat = self.array(g.m.mat[new["first"]], int)
        fastest = np.zeros(E)
        np.maximum.at(fastest, new["owner"], g.m.wave_eff())
        skin.wave = self.array(fastest, float)
        tangent = element_geometry(self.rest, q)[0]
        skin.e1p = self.array(tangent, wp.vec3)
        for name, shape, dtype in [
            ("sig", E * e.nip, wp.vec3),
            ("ep", E * e.nip, float),
            ("qs", E, wp.vec2),
            ("hgt", E, wp.vec2),
            ("hgz", E, float),
            ("hgr", E, wp.vec2),
            ("eel", (E, 3), wp.float64),
            ("fem", (24, E), float),
        ]:
            setattr(skin, name, wp.zeros(shape, dtype=dtype, device=e.dev))
        if previous is not None:
            parent = previous["owner"][new["first"]]
            retained = (previous["q"][parent] == q).all(1)
            for name in ("sig", "ep", "qs", "e1p", "hgt", "hgz", "hgr", "eel"):
                dst = getattr(skin, name)
                data = (
                    getattr(self.skin, name)
                    .numpy()
                    .reshape(len(previous["q"]), -1)[parent]
                )
                if name in ("hgt", "hgz", "hgr"):
                    # Parent hourglass modes are not physical child stresses.
                    data[~retained] = 0
                if name == "eel":
                    data *= (new["area"] / previous["area"][parent])[:, None]
                target_shape = dst.shape
                if dst.dtype in (wp.vec2, wp.vec3):
                    target_shape = (*target_shape, 2 if dst.dtype == wp.vec2 else 3)
                dst.assign(np.ascontiguousarray(data.reshape(target_shape)))

        def view(a, shape, dtype):
            return wp.array(
                ptr=a.ptr, shape=shape, dtype=dtype, device=e.dev, copy=False
            )

        skin._sig3 = view(skin.sig, (E, e.nip), wp.vec3)
        skin._sig2 = view(skin.sig, (E, e.nip * 3), float)
        skin._ep2 = view(skin.ep, (E, e.nip), float)
        self.skin = skin
        self.layout = new
        self.angles0 = dihedrals(self.rest, new, g)
        self.masters = self.array(new["masters"], int)
        self.slaves = self.array(np.setdiff1d(np.arange(e.N), new["masters"]), int)
        self.support = self.array(new["support"], int)
        self.weight = self.array(new["weight"], float)
        P = new["p"]
        mass = P.T @ g.m.mass
        inertia = P.T @ g.m.inertia
        assert np.isclose(mass.sum(), g.m.mass.sum()) and np.isclose(
            inertia.sum(), g.m.inertia.sum(), atol=1.0e-20
        )
        self.mass = self.array(mass, float)
        self.inertia = self.array(inertia, float)

        def csr(A):
            A = A.tocsr()
            return [
                self.array(A.indptr, int),
                self.array(A.indices, int),
                self.array(A.data, float),
            ]

        self.proj = csr(P.T)
        self.corner = csr(P[q.ravel()].T)
        groups = colors(new)
        self.order = self.array(np.concatenate(groups), int)
        self.sizes = list(map(len, groups))
        if self.contact_method == "cooperative":
            from dent_cooperative_contact import ContactLaunch

            self.contact_launch = ContactLaunch(self, self.contact_inputs())
        # Cached CUDA graphs contain pointers to the old layout.
        e._graph = None
        e._graph_big = None
        if e._since_rebuild != 0:
            raise RuntimeError("Refine only at complete broad-phase block boundaries")

    def mark(self, angle_deg, t):
        current = dihedrals(self.e.positions(), self.layout, self.grid)
        ax, ci = [
            np.abs(np.angle(np.exp(1j * (b - a)))) > np.deg2rad(angle_deg)
            for a, b in zip(self.angles0, current)
        ]
        flag = ci | np.roll(ci, 1, axis=1)
        flag[:-1] |= ax
        flag[1:] |= ax
        ids = np.unique(self.grid.fine_parent[flag.ravel()])
        ids = ids[ids >= 0]
        ids = ids[~self.grid.refined[ids]]
        if not len(ids):
            return
        before = len(self.layout["q"])
        self.grid.refined[ids] = True
        self.rebuild()
        assert len(self.layout["q"]) == before + 3 * len(ids)
        self.events.append(
            dict(
                shell_s=float(t),
                split_parent_ids=ids.tolist(),
                elements=len(self.layout["q"]),
            )
        )

    def contact_inputs(self):
        e = self.e
        return [
            self.support,
            self.weight,
            self.mass,
            e.x,
            e.v,
            e.node_thick,
            e.dt_arr,
            e.pp,
            e.pn,
            e.pv,
            e.pmu,
            e.plast,
            e.P,
            e.bp,
            e.bR,
            e.bh,
            e.br,
            e.bv,
            e.bmu,
            e.blf,
            e.blm,
            e.NB,
        ]

    def gather_step(self):
        e = self.e
        m = e.m
        wp.launch(
            gather,
            len(self.masters),
            [
                self.masters,
                *self.proj,
                *self.corner,
                self.skin.fem,
                e.fc,
                e.ext_f,
                e.ext_m,
                self.mass,
                self.inertia,
                e.v,
                e.w,
                e.dt_arr,
                float(m.damping),
                e.load_arr,
            ],
            device=e.dev,
        )

    def one_step(self):
        e = self.e
        m = e.m
        self.skin._element_step()
        # Fine contact tractions act on the independent DOFs through P.T.
        e.fc.zero_()
        wp.launch(
            sh.contact_pairs,
            e.pair_threads,
            [
                e.x,
                e.v,
                e.tri,
                e.E,
                e.thick,
                e.node_thick,
                e.mass,
                e.pnode,
                e.ptri,
                e.pcnt,
                e.cap,
                e.pair_threads,
                float(m.contact_alpha),
                float(m.contact_friction),
                float(m.contact_vreg),
                e.dt_arr,
                e.fc,
                e.cpot,
                e.sfric,
            ],
            device=e.dev,
        )
        if self.contact_method in ("fused", "fused_inline", "fused_all"):
            from dent_fused_nodes import advance

            advance(self)
            return
        self.gather_step()
        if self.contact_method == "cooperative":
            self.contact_launch.run()
        elif self.contact_method in (
            "islands",
            "compact",
            "masked",
            "active",
            "hybrid",
        ):
            self.islands.run(self)
        elif self.contact_method == "parallel":
            inputs = self.contact_inputs()
            inputs[4] = self.frozen_velocity
            for _ in range(self.sweeps):
                wp.copy(self.frozen_velocity, e.v)
                wp.launch(parallel_contacts, e.N, [e.v, *inputs], device=e.dev)
        else:
            for _ in range(self.sweeps):
                offset = 0
                for count in self.sizes:
                    wp.launch(
                        rigid_contacts,
                        count,
                        [self.order, offset, *self.contact_inputs()],
                        device=e.dev,
                    )
                    offset += count
        wp.launch(
            move, len(self.masters), [self.masters, e.x, e.v, e.dt_arr], device=e.dev
        )
        if len(self.slaves):
            wp.launch(
                interpolate,
                len(self.slaves),
                [self.slaves, self.support, self.weight, e.x, e.v, e.w],
                device=e.dev,
            )


def replay(kind, options):
    start = time.perf_counter()
    world, dirs, t, travel = scene()
    e = world.eng
    e.graph_blocks = 1
    if not e.sc or len(t) == 0 or travel[-1] >= travel.max():
        raise ValueError(
            "Expected recorded squeeze and release with self-contact enabled"
        )
    adaptive = CellShell(world, options.sweeps, kind) if kind != "uniform" else None
    init_count = adaptive.skin.E if adaptive else e.E
    initial = e.positions()
    initial_error = np.linalg.norm(initial - world.x_init, axis=1)
    # Capture with no integration. Initial setup is separate; every later
    # topology change, CUDA graph recapture and synchronization is timed.
    with wp.ScopedCapture(device=e.dev) as cap:
        e._block()
    e._graph = cap.graph
    e.synchronize()
    setup = time.perf_counter() - start
    force = []
    filtered = 0.0
    steps = 0
    next_check = options.check_ms * 0.001
    worst = 0.0
    dtmin = np.inf
    dtmax = 0.0
    build_time = 0.0
    integrate_time = 0.0
    checks = []
    interval_us = []
    start = time.perf_counter()
    for i, (end, h, ds) in enumerate(
        zip(t, np.diff(t, prepend=0.0), np.diff(travel, prepend=0.0))
    ):
        e.set_body_velocities(dirs * (ds / h))
        limit = e.stable_dt(1.0)
        if adaptive:
            limit = min(limit, adaptive.skin.stable_dt(1.0))
        if not np.isfinite(limit) or limit <= 1.0e-9:
            raise RuntimeError(f"Collapsed cell at interval {i}")
        # Match recorded substeps unless the current geometry requires subdivision.
        n = 100 * max(1, int(np.ceil(h / (100 * 0.90 * limit) - 1.0e-10)))
        dt = h / n
        dtmin = min(dt, dtmin)
        dtmax = max(dt, dtmax)
        e.set_dt(dt)
        e.reset_body_impulse()
        tic = time.perf_counter()
        e.step(n)
        e.synchronize()
        elapsed = time.perf_counter() - tic
        integrate_time += elapsed
        interval_us.append((n, elapsed * 1.0e6))
        impulse = e.body_linear_impulse()
        measured = -sum(impulse[j] @ dirs[j] for j in range(4)) / (2 * h)
        filtered += (measured - filtered) * -np.expm1(-h / can.DEFAULTS["tau_filter"])
        if not np.isfinite(filtered):
            raise ArithmeticError(f"Nonfinite reaction at interval {i}")
        force.append((end, travel[i], measured, filtered))
        steps += n
        if end >= next_check or i == len(t) - 1:
            x = e.positions()
            state = adaptive.skin if adaptive else e
            ep = state.ep.numpy()
            stress = state.sig.numpy()
            if (
                not all(np.isfinite(a).all() for a in (x, ep, stress))
                or e.pcnt.numpy()[0] > e.cap
            ):
                raise ArithmeticError(
                    f"Invalid shell state or contact list at interval {i}"
                )
            depth = world.penetration(x) * 1000
            worst = max(worst, depth)
            if adaptive and i < len(t) - 1:
                tic = time.perf_counter()
                adaptive.mark(options.angle_deg, end)
                if kind in (
                    "islands",
                    "compact",
                    "masked",
                    "active",
                    "hybrid",
                    "fused",
                    "fused_inline",
                    "fused_all",
                ):
                    adaptive.islands.verify()
                    adaptive.islands.update(adaptive)
                e.synchronize()
                build_time += time.perf_counter() - tic
            checks.append(
                (
                    float(end),
                    float(travel[i]),
                    adaptive.skin.E if adaptive else e.E,
                    float(depth),
                )
            )
            next_check += options.check_ms * 0.001
    e.synchronize()
    wall = time.perf_counter() - start
    if kind in (
        "islands",
        "compact",
        "masked",
        "active",
        "hybrid",
        "fused",
        "fused_inline",
        "fused_all",
    ):
        adaptive.islands.verify()
    final = e.positions()
    info = dict(
        case=kind,
        complete=True,
        initial_cells=init_count,
        final_cells=adaptive.skin.E if adaptive else e.E,
        steps=steps,
        dt_range_us=[dtmin * 1.0e6, dtmax * 1.0e6],
        setup_s=setup,
        replay_wall_s=wall,
        integration_s=integrate_time,
        refinement_check_and_rebuild_s=build_time,
        shell_rtf=t[-1] / wall,
        robot_rtf=(can.DEFAULTS["v_sim"] / can.DEFAULTS["v_real"]) * t[-1] / wall,
        columns=world.n_circ,
        angle_deg=options.angle_deg,
        check_ms=options.check_ms,
        contact_implementation=kind,
        rigid_contact_sweeps=options.sweeps if adaptive else 1,
        sampled_max_hand_penetration_mm=worst,
        initial_shape_rms_mm=1000 * np.sqrt(np.mean(initial_error**2)),
        refinement_events=adaptive.events if adaptive else [],
    )
    if kind in (
        "islands",
        "compact",
        "masked",
        "active",
        "hybrid",
        "fused",
        "fused_inline",
        "fused_all",
    ):
        info["contact_schedule"] = adaptive.islands.samples
        info["contact_coverage_and_velocity_bounds_verified"] = True
    if kind in ("hybrid", "fused", "fused_inline", "fused_all"):
        counts = adaptive.islands.routes.numpy()
        info["independent_steps"], info["grouped_steps"] = map(int, counts[:2])
        info["route_changes"] = int(counts[2])
        assert int(counts[:2].sum()) == steps
        if counts[2] == 1:
            # Exclude the single controller interval that straddles the transition.
            first = 1 - int(counts[3])
            intervals = np.asarray(interval_us)
            stop = intervals[:, 0].cumsum()
            for label, route in [("independent", 0), ("grouped", 1)]:
                pure = (
                    stop <= counts[first]
                    if route == first
                    else stop - intervals[:, 0] >= counts[first]
                )
                info[label + "_us_per_step"] = (
                    intervals[pure, 1].sum() / intervals[pure, 0].sum()
                )
    dest = options.output / kind
    dest.mkdir()
    np.savez_compressed(
        dest / "trace.npz",
        force=np.array(force),
        final=final,
        initial=initial,
        checks=checks,
    )
    (dest / "summary.json").write_text(json.dumps(info, indent=2))
    print(
        f"{kind}: {init_count} -> {info['final_cells']} elements, {wall:.3f} s",
        flush=True,
    )
    return info


def compare(options):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = options.output
    with (
        np.load(out / "uniform/trace.npz") as ref,
        np.load(out / "adaptive/trace.npz") as test,
    ):
        a = ref["force"]
        b = test["force"]
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        xyz = ref["final"]
        fitted = align(test["final"], xyz)
        error = 1000 * np.linalg.norm(fitted - xyz, axis=1)
        t, s = a[:, :2].T
        dt = np.diff(t, prepend=0.0)
        uniform, adaptive = [
            json.loads((out / name / "summary.json").read_text())
            for name in ("uniform", "adaptive")
        ]
        metrics = dict(
            force_rmse_N=np.sqrt(np.average((a[:, 3] - b[:, 3]) ** 2, weights=dt)),
            uniform_peak_N=a[:, 3].max(),
            adaptive_peak_N=b[:, 3].max(),
            final_shape_rms_mm=np.sqrt(np.mean(error**2)),
            final_shape_p95_mm=np.percentile(error, 95),
            final_shape_max_mm=error.max(),
            wall_speedup=uniform["replay_wall_s"] / adaptive["replay_wall_s"],
            uniform_robot_rtf=uniform["robot_rtf"],
            adaptive_robot_rtf=adaptive["robot_rtf"],
            uniform_shell_rtf=uniform["shell_rtf"],
            adaptive_shell_rtf=adaptive["shell_rtf"],
        )
        (out / "comparison.json").write_text(json.dumps(metrics, indent=2))
        np.savetxt(
            out / "force_displacement.csv",
            np.column_stack((t, s * 1000, a[:, 3], b[:, 3])),
            delimiter=",",
            header="shell_s,finger_travel_mm,uniform_N,adaptive_N",
            comments="",
        )
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
        for data, label in [(a, "Uniform 1 mm"), (b, "Local 2 → 1 mm")]:
            ax[0].plot(1000 * data[:, 1], data[:, 3], label=label)
        ax[0].set(
            xlabel="Finger travel (mm)", ylabel="Filtered reaction per finger (N)"
        )
        ax[0].legend(frameon=False)
        c = int(uniform["columns"])
        center_z = (ref["initial"][:, 2].min() + ref["initial"][:, 2].max()) / 2
        mid = np.argmin(
            abs(ref["initial"].reshape(-1, c, 3)[:, :, 2].mean(1) - center_z)
        )
        for pos, label in [(xyz, "Uniform"), (fitted, "Adaptive")]:
            ring = pos.reshape(-1, c, 3)[mid]
            ax[1].plot(*np.vstack([ring, ring[0]])[:, :2].T * 1000, label=label)
        ax[1].set(
            xlabel="x (mm)",
            ylabel="y (mm)",
            aspect="equal",
            title="Unloaded mid-height section",
        )
        checks = test["checks"]
        ax[2].step(checks[:, 0] * 1000, checks[:, 2], where="post")
        ax[2].axhline(uniform["final_cells"], ls="--", color="k")
        ax[2].set(xlabel="Shell time (ms)", ylabel="Active shell elements")
        fig.savefig(out / "comparison.png", dpi=180)
        plt.close(fig)
        np.savez_compressed(
            out / "unloaded_shapes.npz",
            uniform=xyz,
            adaptive=test["final"],
            aligned_adaptive=fitted,
            aligned_distance_mm=error,
        )
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for this comparison"
    )
    parser.add_argument(
        "--angle-deg",
        type=float,
        default=1.0,
        help="Change in signed neighboring-shell angle since rest",
    )
    parser.add_argument(
        "--check-ms",
        type=float,
        default=0.5,
        help="Shell time between refinement inspections",
    )
    parser.add_argument(
        "--sweeps",
        type=int,
        default=2,
        help="Colored rigid-contact constraint sweeps per microstep",
    )
    parser.add_argument(
        "--case",
        choices=[
            "uniform",
            "adaptive",
            "cooperative",
            "parallel",
            "islands",
            "compact",
            "masked",
            "active",
            "hybrid",
            "fused",
            "fused_inline",
            "fused_all",
        ],
        help="Run a single variant in a new output directory",
    )
    opts = parser.parse_args()
    if not (0 < opts.angle_deg < 180 and opts.check_ms > 0 and opts.sweeps >= 1):
        parser.error("Invalid refinement/contact settings")
    opts.output.mkdir(parents=True, exist_ok=False)
    if opts.case:
        replay(opts.case, opts)
        return
    for case in ("uniform", "adaptive"):
        replay(case, opts)
    compare(opts)


if __name__ == "__main__":
    main()
