"""Schedule nearby 1 mm constraints on disjoint CUDA thread blocks.

Candidate membership is cached for one refinement interval. Device guards
certify the omissions at every step. A failed guard rejects the replay.
"""

import numpy as np
import warp as wp
from scipy.sparse.csgraph import connected_components

from dent_cell_refinement import apply_rigid_contact
from src.shell.warp_engine import body_sdf


@wp.kernel
def check_candidates(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    dt: wp.array(dtype=float),
    thick: wp.array(dtype=float),
    included: wp.array(dtype=int),
    master: wp.array(dtype=int),
    pp: wp.array(dtype=wp.vec3),
    pn: wp.array(dtype=wp.vec3),
    bp: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=float),
    rot: wp.array(dtype=wp.mat33),
    half: wp.array(dtype=wp.vec3),
    planes: int,
    bodies: int,
    reach: float,
    failed: wp.array(dtype=int),
    masked: bool,
    masks: wp.array(dtype=int),
    hybrid: bool,
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    state: wp.array(dtype=int),
    active_ids: wp.array(dtype=int),
    check_sharing: bool = True,
    before_gather: bool = False,
):
    i = wp.tid()
    if not before_gather and master[i] != 0 and wp.length(v[i]) * dt[0] >= reach:
        wp.atomic_max(failed, 0, 1)
    if not masked and included[i] != 0:
        return
    envelope = reach + thick[i] * 0.5
    mask = int(0)
    if masked:
        envelope += 1.0e-7  # Allow for float32 distance evaluation.
    for p in range(planes):
        if wp.dot(x[i] - pp[p], pn[p]) <= envelope:
            if masked:
                mask |= 1 << p
            else:
                mask = 1
    for b in range(bodies):
        gap, normal = body_sdf(x[i], bp[b], rot[b], half[b], br[b])
        if gap <= envelope:
            if masked:
                mask |= 1 << (planes + b)
            else:
                mask = 1
    if included[i] == 0 and mask != 0:
        wp.atomic_max(failed, 1, 1)
    if masked:
        masks[i] = mask
    if hybrid and mask != 0 and included[i] != 0:
        active_ids[wp.atomic_add(state, 0, 1)] = i
        if not check_sharing:
            return
        for slot in range(4):
            if weights[i, slot] > 0.0:
                node = support[i, slot]
                if wp.atomic_exch(state, 2 + node, i + 1) != 0:
                    wp.atomic_max(state, 1, 1)


@wp.func_native("__syncthreads();")
def block_barrier(): ...


@wp.kernel(enable_backward=False)
def solve_islands(
    order: wp.array(dtype=int),
    offsets: wp.array2d(dtype=int),
    groups: int,
    sweeps: int,
    lanes: int,
    reach: float,
    failed: wp.array(dtype=int),
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    mass: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    thick: wp.array(dtype=float),
    dt: wp.array(dtype=float),
    pp: wp.array(dtype=wp.vec3),
    pn: wp.array(dtype=wp.vec3),
    pv: wp.array(dtype=wp.vec3),
    pmu: wp.array(dtype=float),
    pf: wp.array(dtype=wp.vec3),
    planes: int,
    bp: wp.array(dtype=wp.vec3),
    rot: wp.array(dtype=wp.mat33),
    half: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=float),
    bv: wp.array(dtype=wp.vec3),
    bmu: wp.array(dtype=float),
    bf: wp.array(dtype=wp.vec3),
    bm: wp.array(dtype=wp.vec3),
    bodies: int,
):
    block = wp.tid() // lanes
    lane = wp.tid() % lanes
    for sweep in range(sweeps):
        for color in range(groups):
            start = offsets[block, color]
            end = offsets[block, color + 1]
            if end > start:
                for k in range(start + lane, end, lanes):
                    i = order[k]
                    apply_rigid_contact(
                        i,
                        support,
                        weights,
                        mass,
                        x,
                        v,
                        thick,
                        dt,
                        pp,
                        pn,
                        pv,
                        pmu,
                        pf,
                        planes,
                        bp,
                        rot,
                        half,
                        br,
                        bv,
                        bmu,
                        bf,
                        bm,
                        bodies,
                        v,
                        False,
                    )
                    for j in range(4):
                        if (
                            weights[i, j] > 0.0
                            and wp.length(v[support[i, j]]) * dt[0] >= reach
                        ):
                            wp.atomic_max(failed, 0, 1)
                block_barrier()


class IslandSchedule:
    reach = 0.00025  # distance any master may travel during one microstep

    def __init__(self, shell):
        self.failed = wp.zeros(2, dtype=int, device=shell.e.dev)
        self.samples = []
        self.hybrid = shell.contact_method in (
            "hybrid",
            "fused",
            "fused_inline",
            "fused_all",
        )
        if self.hybrid:
            self.state = wp.zeros(shell.e.N + 2, dtype=int, device=shell.e.dev)
            self.active_ids = wp.empty(shell.e.N, dtype=int, device=shell.e.dev)
            self.routes = wp.zeros(4, dtype=int, device=shell.e.dev)
        else:
            self.state = self.active_ids = self.failed
        self.masked = shell.contact_method in (
            "masked",
            "active",
            "hybrid",
            "fused",
            "fused_inline",
            "fused_all",
        )
        if self.masked and shell.e.NB + shell.e.P > 31:
            raise ValueError("The masked contact variant supports up to 31 obstacles")
        self.masks = wp.empty(
            shell.e.N if self.masked else 1, dtype=int, device=shell.e.dev
        )

    def update(self, shell):
        e = shell.e
        x = e.positions()
        # The cache pad affects scheduling only. The GPU checks the tighter
        # per-step bound against the instantaneous tool geometry on every step.
        pad = 0.003 + e.node_thick.numpy() * 0.5
        keep = np.zeros(len(x), bool)
        for p, n in zip(e.pp.numpy()[: e.P], e.pn.numpy()[: e.P]):
            keep |= (x - p) @ n < pad
        for p, R, h, r in zip(
            e.bp.numpy()[: e.NB],
            e.bR.numpy()[: e.NB],
            e.bh.numpy()[: e.NB],
            e.br.numpy()[: e.NB],
        ):
            a = np.abs((x - p) @ R) - h
            gap = (
                np.linalg.norm(np.maximum(a, 0), axis=1)
                + np.minimum(a.max(axis=1), 0)
                - r
            )
            keep |= gap < pad
        ids = np.flatnonzero(keep)
        self.included = shell.array(keep, int)
        self.master = shell.array(np.isin(np.arange(e.N), shell.layout["masters"]), int)
        if shell.contact_method == "active":
            from dent_active_contacts import ActiveSchedule

            order = shell.order.numpy()
            self.active = ActiveSchedule(shell, order[keep[order]])
            self.samples.append(dict(candidates=len(ids)))
            e._graph = e._graph_big = None
            return
        if shell.contact_method in (
            "compact",
            "masked",
            "hybrid",
            "fused",
            "fused_inline",
            "fused_all",
        ):
            from dent_cooperative_contact import ContactLaunch

            original = shell.order.numpy()
            by_color = np.split(original, np.cumsum(shell.sizes)[:-1])
            by_color = [a[keep[a]] for a in by_color]
            sizes = [len(a) for a in by_color if len(a)]
            self.compact = ContactLaunch(
                shell,
                shell.contact_inputs(),
                shell.array(np.concatenate(by_color), int),
                sizes,
                self.reach,
                self.failed,
                masks=self.masks if self.masked else None,
                fused_inline=shell.contact_method in ("fused_inline", "fused_all"),
                route=(self.state, self.active_ids, self.routes)
                if self.hybrid
                else None,
            )
            if shell.contact_method == "fused_all":
                from dent_fused_nodes import cooperative_update

                self.full_update = cooperative_update(shell)
            self.samples.append(dict(candidates=len(ids), groups=len(sizes)))
            e._graph = e._graph_big = None
            return
        P = shell.layout["p"][ids]
        nc, component = connected_components(P @ P.T, directed=False)
        groups = len(shell.sizes)
        color = np.empty(e.N, int)
        color[shell.order.numpy()] = np.repeat(np.arange(groups), shell.sizes)
        counts = np.bincount(component, minlength=nc)
        blocks = min(max(1, nc), 256)
        loads = np.zeros(blocks, int)
        assigned = np.empty(nc, int)
        for j in np.argsort(-counts, kind="stable"):
            target = loads.argmin()
            assigned[j] = target
            loads[target] += counts[j]
        slots = assigned[component] * groups + color[ids]
        bins = np.bincount(slots, minlength=blocks * groups)
        starts = np.r_[0, np.cumsum(bins)].reshape(-1)
        offsets = starts[np.arange(blocks)[:, None] * groups + np.arange(groups + 1)]
        self.offsets = shell.array(offsets, int)
        self.order = shell.array(ids[np.argsort(slots, kind="stable")], int)
        self.blocks = blocks
        self.samples.append(
            dict(candidates=len(ids), components=nc, largest=int(counts.max(initial=0)))
        )
        e._graph = e._graph_big = None

    def classify(self, shell, before_gather=False):
        e = shell.e
        if self.hybrid:
            self.state.zero_()
        wp.launch(
            check_candidates,
            e.N,
            [
                e.x,
                e.v,
                e.dt_arr,
                e.node_thick,
                self.included,
                self.master,
                e.pp,
                e.pn,
                e.bp,
                e.br,
                e.bR,
                e.bh,
                e.P,
                e.NB,
                self.reach,
                self.failed,
                self.masked,
                self.masks,
                self.hybrid,
                shell.support,
                shell.weight,
                self.state,
                self.active_ids,
                True,
                before_gather,
            ],
            device=e.dev,
        )

    def run(self, shell):
        e = shell.e
        self.classify(shell)
        if shell.contact_method in (
            "compact",
            "masked",
            "hybrid",
            "fused",
            "fused_inline",
            "fused_all",
        ):
            self.compact.run()
            return
        if shell.contact_method == "active":
            self.active.run(shell, self.masks, self.reach, self.failed)
            return
        lanes = 128
        wp.launch(
            solve_islands,
            self.blocks * lanes,
            [
                self.order,
                self.offsets,
                len(shell.sizes),
                shell.sweeps,
                lanes,
                self.reach,
                self.failed,
                *shell.contact_inputs(),
            ],
            block_dim=lanes,
            device=e.dev,
        )

    def verify(self):
        speed, coverage = self.failed.numpy()
        if speed or coverage:
            raise RuntimeError(
                f"Contact certificate failed: step bound={speed}, candidate coverage={coverage}"
            )
