"""Two ordered sweeps with per-master dependencies on the current nonzero masks."""

import numpy as np
import warp as wp

from dent_cell_refinement import apply_rigid_contact


@wp.kernel
def prepare(
    order: wp.array(dtype=int),
    supports: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    ptr: wp.array(dtype=int),
    incident: wp.array(dtype=int),
    masks: wp.array(dtype=int),
    next_on_master: wp.array2d(dtype=int),
    indegree: wp.array(dtype=int),
    roots: wp.array(dtype=int),
    nroots: wp.array(dtype=int),
    n: int,
):
    k = wp.tid()
    i = order[k]
    if masks[i] == 0:
        return
    earlier = int(0)
    shared = int(0)
    for slot in range(4):
        successor = int(-1)
        if weights[i, slot] > 0.0:
            master = supports[i, slot]
            first = int(-1)
            for a in range(ptr[master], ptr[master + 1]):
                other = incident[a]
                if other != k and masks[order[other]] != 0:
                    if first < 0:
                        first = other
                    if other > k:
                        successor = other
                        break
            if first >= 0:
                shared += 1
                if first < k:
                    earlier += 1
                if successor < 0:
                    successor = first
        next_on_master[k, slot] = successor
    indegree[k] = earlier
    indegree[k + n] = shared
    if earlier == 0:
        roots[wp.atomic_add(nroots, 0, 1)] = k


@wp.func_native("""
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
             : "=r"(old) : "l"(&wp::index(count, task)), "r"(-1) : "memory");
return old;
""")
def finish_predecessor(count: wp.array(dtype=int), task: int) -> int: ...


@wp.kernel(enable_backward=False)
def solve(
    order: wp.array(dtype=int),
    next_on_master: wp.array2d(dtype=int),
    indegree: wp.array(dtype=int),
    roots: wp.array(dtype=int),
    nroots: wp.array(dtype=int),
    stack_link: wp.array(dtype=int),
    n: int,
    masks: wp.array(dtype=int),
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
    tid = wp.tid()
    if tid >= nroots[0]:
        return
    task = roots[tid]
    pending = int(-1)
    while task >= 0:
        second = task >= n
        k = task % n
        i = order[k]
        changed = apply_rigid_contact(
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
            masks[i],
            reach,
        )
        if changed:
            for j in range(4):
                if weights[i, j] > 0.0 and wp.length(v[support[i, j]]) * dt[0] >= reach:
                    wp.atomic_max(failed, 0, 1)
        isolated = bool(True)
        for j in range(4):
            other = next_on_master[k, j]
            if other >= 0:
                isolated = False
                # On each shared master, wrap to its first user for sweep two.
                if not second or other > k:
                    target = other
                    if second or other < k:
                        target += n
                    if finish_predecessor(indegree, target) == 1:
                        stack_link[target] = pending
                        pending = target
        if isolated and not second:
            task = k + n
        else:
            task = pending
            if pending >= 0:
                pending = stack_link[pending]


class ActiveSchedule:
    def __init__(self, shell, ids):
        if shell.sweeps != 2:
            raise ValueError("The active schedule implements exactly two sweeps")
        self.n = len(ids)
        self.order = shell.array(ids, int)
        # Row IDs follow the original color order. Within a color all supports are disjoint.
        incidence = shell.layout["p"][ids].tocsc()
        incidence.sort_indices()
        self.ptr = shell.array(incidence.indptr, int)
        self.incident = shell.array(incidence.indices, int)

        def buffer(shape):
            return wp.empty(shape, dtype=int, device=shell.e.dev)

        self.next = buffer((self.n, 4))
        self.degree = buffer(2 * self.n)
        self.link = buffer(2 * self.n)
        self.roots = buffer(self.n)
        self.count = buffer(1)

    def run(self, shell, masks, reach, failed):
        self.count.zero_()
        if not self.n:
            return
        wp.launch(
            prepare,
            self.n,
            [
                self.order,
                shell.support,
                shell.weight,
                self.ptr,
                self.incident,
                masks,
                self.next,
                self.degree,
                self.roots,
                self.count,
                self.n,
            ],
            device=shell.e.dev,
        )
        wp.launch(
            solve,
            self.n,
            [
                self.order,
                self.next,
                self.degree,
                self.roots,
                self.count,
                self.link,
                self.n,
                masks,
                reach,
                failed,
                *shell.contact_inputs(),
            ],
            block_dim=32,
            device=shell.e.dev,
        )
