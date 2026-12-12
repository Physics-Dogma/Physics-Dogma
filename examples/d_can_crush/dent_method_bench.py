"""Recorded can pinch: GPU-resident displacement trace and GPU hierarchy contact."""

import argparse
import copy
import json
import time

import numpy as np
import warp as wp

from dent_displacement_replay import OUT, TRACE, can
from src.shell.warp_engine import stable_dt_kernel, tri_weights

DEST = OUT / "method_comparison"


def scene():
    sim = can.Sim("dent", dict(can.DEFAULTS))
    inputs = {}

    def intercept(name, direction, rotation, contact, **kwargs):
        inputs.update(kwargs["grasp"])
        yield None

    sim.contact_phase = intercept
    for _ in sim.gen:
        if inputs:
            break
    w = sim.world
    w.place_hand(sim.arm.arm, sim.arm.q, inputs["d0"])
    with np.load(TRACE) as tr:
        return w, np.asarray(inputs["dirs"]), tr["t"], tr["s"]


@wp.kernel
def prep(
    index: wp.array(dtype=int),
    durations: wp.array(dtype=wp.float64),
    directions: wp.array(dtype=wp.vec3d),
    speeds: wp.array(dtype=wp.float64),
    vel: wp.array(dtype=wp.vec3),
    dt: wp.array(dtype=float),
    impulse: wp.array(dtype=wp.vec3d),
    torque: wp.array(dtype=wp.vec3d),
    last_dt: wp.array(dtype=float),
    min_dt: wp.array(dtype=float),
    count: int,
    steps: int,
):
    b = wp.tid()
    k = index[0]
    if b < count:
        vel[b] = wp.vec3(directions[b] * speeds[k])
    impulse[b] = wp.vec3d(0.0)
    torque[b] = wp.vec3d(0.0)
    last_dt[b] = 0.0
    if b == 0:
        dt[0] = float(durations[k] / wp.float64(steps))
        min_dt[0] = 1.0e30


@wp.kernel
def save(
    index: wp.array(dtype=int),
    durations: wp.array(dtype=wp.float64),
    directions: wp.array(dtype=wp.vec3d),
    impulse: wp.array(dtype=wp.vec3d),
    last: wp.array(dtype=wp.vec3),
    last_dt: wp.array(dtype=float),
    dt: wp.array(dtype=float),
    limit: wp.array(dtype=float),
    force: wp.array(dtype=wp.float64),
    stability: wp.array(dtype=float),
):
    k = index[0]
    ratio = float(0.0)
    f = wp.float64(0.0)
    for b in range(4):
        j = 0 if b < 2 else 2
        f -= wp.dot(impulse[b] + wp.vec3d(last[b]) * wp.float64(last_dt[b]), directions[j])
    force[k] = f / (wp.float64(2.0) * durations[k])
    ratio = dt[0] / limit[0]
    stability[k] = ratio
    index[0] = k + 1


@wp.kernel
def leaf_bounds(x: wp.array(dtype=wp.vec3), lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    g = wp.tid()
    a = x[g * 8]
    b = a
    for j in range(1, 8):
        p = x[g * 8 + j]
        a = wp.min(p, a)
        b = wp.max(p, b)
    lo[g] = a
    hi[g] = b


@wp.kernel
def hierarchy_pairs(
    tree: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    tri: wp.array(dtype=int),
    q: wp.array(dtype=int),
    ne: int,
    th: wp.array(dtype=float),
    nt: wp.array(dtype=float),
    margin: float,
    skin: float,
    nodes: wp.array(dtype=int),
    tris: wp.array(dtype=int),
    count: wp.array(dtype=int),
    cap: int,
):
    t = wp.tid()
    el = t % ne
    a = x[tri[3 * t]]
    b = x[tri[3 * t + 1]]
    c = x[tri[3 * t + 2]]
    pad = wp.vec3(margin)
    query = wp.bvh_query_aabb(tree, wp.min(wp.min(a, b), c) - pad, wp.max(wp.max(a, b), c) + pad)
    g = int(0)
    while wp.bvh_query_next(query, g):
        for j in range(8):
            n = g * 8 + j
            if n != q[4 * el] and n != q[4 * el + 1] and n != q[4 * el + 2] and n != q[4 * el + 3]:
                p = x[n]
                wt = tri_weights(p, a, b, c)
                d = wp.length(p - (wt[0] * a + wt[1] * b + wt[2] * c))
                if d < 0.5 * (nt[n] + th[el]) + skin:
                    i = wp.atomic_add(count, 0, 1)
                    if i < cap:
                        nodes[i] = n
                        tris[i] = t


def add_bvh(e):
    assert e.N % 8 == 0
    lo = wp.empty(e.N // 8, wp.vec3, device=e.dev)
    hi = wp.empty_like(lo)

    def update_bounds():
        wp.launch(leaf_bounds, len(lo), [e.x, lo, hi], device=e.dev)

    update_bounds()
    tree = wp.Bvh(lo, hi)

    def rebuild():
        update_bounds()
        tree.refit()
        e.pcnt.zero_()
        wp.launch(
            hierarchy_pairs,
            2 * e.E,
            [
                tree.id,
                e.x,
                e.tri,
                e.quads,
                e.E,
                e.thick,
                e.node_thick,
                e.thr_max,
                float(e.m.contact_skin),
                e.pnode,
                e.ptri,
                e.pcnt,
                e.cap,
            ],
            device=e.dev,
        )

    e._rebuild = rebuild


def add_modal_penalty(e):
    """Full FEM control with the same tool/floor contact law as global POD."""
    from src.shell.rom_engine import contact_kernel

    ids = wp.array(np.arange(e.N, dtype=np.int32), dtype=wp.int32, device=e.dev)
    clamp = wp.zeros(e.N, device=e.dev)
    x0 = wp.clone(e.x)
    nodes = copy.copy(e)
    nodes.P = 0
    nodes.NB = 0

    def contact_and_nodes():
        wp.launch(
            contact_kernel,
            e.N,
            [
                ids,
                e.x,
                x0,
                e.v,
                e.mass,
                e.node_thick,
                clamp,
                e.dt_arr,
                1e5,
                0.25,
                float(e.m.contact_vreg),
                e.P,
                e.pp,
                e.pn,
                e.pv,
                e.pmu,
                e.plast,
                e.NB,
                e.bp,
                e.bR,
                e.bh,
                e.br,
                e.bv,
                e.bmu,
                e.blf,
                e.blm,
                e.fc,
            ],
            device=e.dev,
        )
        nodes._contact_node_step()

    e._contact_node_step = contact_and_nodes


def resident(method, rep, steps=100, *, screen=None):
    w, dirs, t, s = scene()
    e = w.eng
    if method in ("resident50", "resident100"):
        e.block = int(method.removeprefix("resident"))
    if method == "bvh":
        add_bvh(e)
    if method == "penalty":
        add_modal_penalty(e)
    if method.startswith("mitc4"):
        from dent_mitc4 import install

        install(e)
    h = np.diff(t, prepend=0.0)
    speed = np.diff(s, prepend=0.0) / h
    index = wp.zeros(1, wp.int32, device=e.dev)
    durations = wp.array(h, wp.float64, device=e.dev)
    speeds = wp.array(speed, wp.float64, device=e.dev)
    directions = wp.array(dirs, wp.vec3d, device=e.dev)
    force = wp.empty(len(t), wp.float64, device=e.dev)
    stability = wp.empty(len(t), wp.float32, device=e.dev)
    assert steps % e.block == 0
    with wp.ScopedCapture(device=e.dev) as capture:
        wp.launch(
            prep,
            e.NB,
            [
                index,
                durations,
                directions,
                speeds,
                e.bv,
                e.dt_arr,
                e.bimp,
                e.bimpm,
                e.bdtl,
                e.dtmin,
                len(dirs),
                steps,
            ],
            device=e.dev,
        )
        wp.launch(stable_dt_kernel, e.E, [e.x, e.quads, e.wave, e.dtmin], device=e.dev)
        for _ in range(steps // e.block):
            e._block()
        wp.launch(
            save,
            1,
            [index, durations, directions, e.bimp, e.blf, e.bdtl, e.dt_arr, e.dtmin, force, stability],
            device=e.dev,
        )
    e.synchronize()
    if screen is not None:
        selected = np.arange(e.E)
        weights = np.ones(e.E)
        screen.stability = stability
        return screen.replay(capture.graph, e, force, t, s, selected, weights, None, None, steps)
    start = time.perf_counter()
    for _ in t:
        wp.capture_launch(capture.graph)
    e.synchronize()
    raw = force.numpy()
    filt = 0.0
    filtered = []
    for a, b in zip(raw, h):
        filt += (a - filt) * -np.expm1(-b / can.DEFAULTS["tau_filter"])
        filtered.append(filt)
    elapsed = time.perf_counter() - start
    ratios = stability.numpy()
    x = e.positions()
    if (
        not np.isfinite(x).all()
        or not np.isfinite(raw).all()
        or not np.isfinite(ratios).all()
        or ratios.max() > 0.90
    ):
        raise RuntimeError(f"nonfinite response or step exceeds stability limit; max ratio {ratios.max()}")
    dest = DEST / f"{method}_{rep}"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest / "trace.npz", force=np.column_stack([t, s, raw, filtered]), displacement=x - w.x_init
    )
    info = dict(
        method=method,
        elapsed_s=elapsed,
        max_force_N=max(filtered),
        final_force_N=filt,
        steps=len(t) * steps,
        max_dt_to_critical=float(ratios.max()),
    )
    (dest / "summary.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "method", choices=["resident", "resident50", "resident100", "bvh", "mitc4", "mitc4_halfstep", "penalty"]
    )
    p.add_argument("rep", type=int)
    p.add_argument("--steps", type=int, default=100)
    a = p.parse_args()
    resident(a.method, a.rep, a.steps)
