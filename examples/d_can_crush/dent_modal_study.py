"""Global mass-orthogonal Galerkin modes of two displaced training grips.
Positive cubature is fitted to modal internal forces on training snapshots.
The nominal grip is reserved for the replay.
"""

import argparse
import copy
import json
import time

import numpy as np
import warp as wp
from scipy.optimize import nnls

from dent_displacement_replay import run
from dent_local_study import STUDY
from dent_method_bench import DEST, scene
from src.shell.rom_engine import (
    recon_kernel,
    contact_kernel,
    project_partial,
    reduce_partial,
    integrate_reduced,
    NCH,
)
from src.shell.warp_engine import contact_pairs


@wp.kernel
def spin_integral(q: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3), dt: wp.array(dtype=float)):
    i = wp.tid()
    q[i] = q[i] + dt[0] * w[i]


def collect(name, offset):
    data = []
    angles = None

    def configure(world, e):
        nonlocal angles
        angles = wp.zeros(e.N, wp.vec3, device=e.dev)
        integrate = e._one_step

        def step():
            integrate()
            wp.launch(spin_integral, e.N, [angles, e.w, e.dt_arr], device=e.dev)

        e._one_step = step

    schedule = np.load(STUDY / name / "activity.npz")["time"]

    def observe(world, e, t, s):
        if len(data) < len(schedule) and t >= schedule[len(data)] - 1e-12:
            data.append(np.column_stack([e.positions() - world.x_init, angles.numpy()]).astype("f"))

    run(
        "fine",
        1,
        True,
        options={"offset_mm": (0.0, 0.0, offset)},
        configure=configure,
        observe=observe,
        output=DEST / name,
    )
    assert len(data) == len(schedule)
    np.save(DEST / name / "u.npy", data)


def build(rank=24):
    world, dirs, t, s = scene()
    m = world.m
    names = ["train_low", "train_high"]
    mass = np.repeat(np.column_stack([m.mass, m.inertia]), 3, axis=1)
    root = np.sqrt(mass)
    us = np.concatenate([np.load(DEST / n / "u.npy")[::2] for n in names])
    Y = (us * root).reshape(len(us), -1)
    # Constant translations are retained explicitly for gravity and rigid recoil.
    T = np.eye(6)[:3, None, :] * np.ones((3, len(root), 1)) * root
    T = T.reshape(3, -1)
    T /= np.linalg.norm(T, axis=1)[:, None]
    Y -= (Y @ T.T) @ T
    eig, V = np.linalg.eigh(Y @ Y.T)
    modes = (V[:, -(rank - 3) :].T @ Y) / np.sqrt(eig[-(rank - 3) :])[:, None]
    modes = np.vstack([T, modes]).reshape(rank, len(root), 6).transpose(1, 2, 0) / root[:, :, None]
    archive_basis(m, modes, DEST / "global_basis.npz", names)


def archive_basis(m, modes, path, names=()):
    rank = modes.shape[-1]
    weights_per_element = np.ones(m.n_elem)
    relative_residual = 0.0
    if names:
        # Compute virtual work of groups of 16 neighboring elements; online only
        # positive-weight groups retain constitutive state. The full contact mesh stays.
        group = 16
        train = []
        for name in names:
            forces = np.load(STUDY / name / "fem.npy", mmap_mode="r")
            for i in range(4, 156, 12):
                f = forces[i].reshape(4, 6, m.n_elem)
                cc = np.zeros((m.n_elem, rank))
                for k in range(4):
                    cc += np.einsum("ec,ecr->er", f[k].T, modes[m.quads[:, k]], optimize=True)
                train.append(cc.reshape(-1, group, rank).sum(1).T)
        A = np.vstack(train)
        norms = np.maximum(np.linalg.norm(A, axis=1), 1e-12)
        A = A / norms[:, None]
        A = np.vstack([A, np.ones((1, A.shape[1])) / np.sqrt(A.shape[1])])
        target = A.sum(1)
        norms = np.maximum(np.linalg.norm(A, axis=0), 1e-12)
        chosen = []
        residual = target.copy()
        for _ in range(min(300, A.shape[1])):
            score = A.T @ residual / norms
            score[chosen] = -np.inf
            chosen.append(int(np.argmax(score)))
            weights = nnls(A[:, chosen], target)[0]
            residual = target - A[:, chosen] @ weights
            if np.linalg.norm(residual) < 0.025 * np.linalg.norm(target):
                break
        sampled = np.zeros(A.shape[1])
        sampled[chosen] = weights
        weights_per_element = np.repeat(sampled, group)
        relative_residual = np.linalg.norm(residual) / np.linalg.norm(target)
    # Full elastic tangent applied to each trial mode, via the shell constitutive routine.
    from src.shell.rom import ElementBlock

    geo = {
        k: getattr(m, k)
        for k in ("quads", "thick", "mat", "matE", "matNu", "tab", "dep", "xi", "wi", "nip", "kappa_s")
    }
    geo["eps"] = (m.eps_t, m.eps_w, m.eps_r)
    block = ElementBlock(geo, x0=m.x0)
    ks = []
    dt = 1.0e-11
    for j in range(rank):
        f, torque = block.step(m.x0, modes[:, :3, j], modes[:, 3:, j], dt, commit=False)
        ks.append(
            sum(
                np.einsum("ec,ecr->r", ff[:, k], phi[m.quads[:, k]])
                for ff, phi in [(f, modes[:, :3]), (torque, modes[:, 3:])]
                for k in range(4)
            )
            / dt
        )
    ks = np.asarray(ks)
    print("modal critical step", 2 / np.sqrt(np.linalg.eigvalsh((ks + ks.T) * 0.5).max()), flush=True)
    np.savez(
        path,
        modes=modes.astype("f"),
        weight=weights_per_element,
        stiffness=(ks + ks.T) * 0.5,
        train_residual=relative_residual,
    )


@wp.kernel
def generalized_load(
    fem: wp.array2d(dtype=float),
    ptr: wp.array(dtype=int),
    ids: wp.array(dtype=int),
    weights: wp.array(dtype=float),
    contact: wp.array(dtype=wp.vec3),
    ext: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    inertia: wp.array(dtype=float),
    damp: float,
    fn: wp.array(dtype=wp.vec3),
    mn: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    F = contact[i] + ext[i] - damp * mass[i] * v[i]
    M = torque[i] - damp * inertia[i] * w[i]
    for j in range(ptr[i], ptr[i + 1]):
        corner = ids[j]
        e = corner // 4
        r = 6 * (corner % 4)
        F -= weights[e] * wp.vec3(fem[r, e], fem[r + 1, e], fem[r + 2, e])
        M -= weights[e] * wp.vec3(fem[r + 3, e], fem[r + 4, e], fem[r + 5, e])
    contact[i] = wp.vec3(0.0)
    fn[i] = F
    mn[i] = M


def global_run(sampled, rep, *, screen=None):
    from dent_method_bench import prep, save

    w, directions, t, s = scene()
    e = w.eng
    z = np.load(DEST / "global_basis.npz") if screen is None else screen.archive
    phi = z["modes"]
    weights = z["weight"] if sampled else np.ones(e.E)

    def gpu(x, dtype):
        return wp.array(np.ascontiguousarray(x), dtype=dtype, device=e.dev)

    h = np.diff(t, prepend=0.0)
    kmax = float(np.linalg.eigvalsh(z["stiffness"]).max())
    # Fixed tool penalty, bounded reduced contact stiffness even if all nodes touch.
    kn = 1e5
    r = phi.shape[-1]
    pt = phi[:, :3].reshape(-1, r)
    contact_bound = kn * np.linalg.eigvalsh(pt.T.astype(float) @ pt.astype(float)).max()
    critical = 2.0 / np.sqrt(kmax + contact_bound)
    nsub = max(2, int(np.ceil(h.max() / (0.65 * critical))))
    if screen is not None:
        nsub = max(nsub, screen.min_steps)
    rank = r
    pt, pr = [gpu(phi[:, k : k + 3].reshape(-1, r), wp.float32) for k in (0, 3)]
    q = wp.zeros(r, device=e.dev)
    qd = wp.zeros_like(q)
    x0 = gpu(w.x_init, wp.vec3)
    all_nodes = gpu(np.arange(e.N), wp.int32)
    clamp = wp.zeros(e.N, wp.float32, device=e.dev)
    fn = wp.zeros_like(e.v)
    mn = wp.zeros_like(e.w)
    part = wp.empty((NCH, r), wp.float32, device=e.dev)
    fr = wp.empty(r, wp.float32, device=e.dev)
    inv = gpu(np.eye(r), wp.float32)
    sel = np.flatnonzero(weights > 1e-9)
    weights_gpu = gpu(weights[sel], wp.float32)
    skin = copy.copy(e)
    skin.E = len(sel)
    conn = w.m.quads[sel]
    skin.quads = gpu(conn.ravel(), wp.int32)
    skin.thick = gpu(w.m.thick[sel], wp.float32)
    skin.mat = gpu(w.m.mat[sel], wp.int32)
    skin.e1p = gpu(e.e1p.numpy()[sel], wp.vec3)
    ptr = gpu(np.r_[0, np.cumsum(np.bincount(conn.ravel(), minlength=e.N))], wp.int32)
    ids = gpu(np.argsort(conn.ravel(), kind="stable"), wp.int32)
    index = wp.zeros(1, wp.int32, device=e.dev)
    durations = gpu(h, wp.float64)
    speeds = gpu(np.diff(s, prepend=0.0) / h, wp.float64)
    dirs = gpu(directions, wp.vec3d)
    forces = wp.empty(len(t), wp.float64, device=e.dev)
    ratios = wp.empty(len(t), device=e.dev)

    def reconstruct():
        wp.launch(recon_kernel, e.N, [pt, pr, q, qd, r, x0, e.x, e.v, e.w], device=e.dev)

    with wp.ScopedCapture(device=e.dev) as cap:
        wp.launch(
            prep,
            e.NB,
            [
                index,
                durations,
                dirs,
                speeds,
                e.bv,
                e.dt_arr,
                e.bimp,
                e.bimpm,
                e.bdtl,
                e.dtmin,
                len(directions),
                nsub,
            ],
            device=e.dev,
        )
        for j in range(nsub):
            reconstruct()
            if j % max(1, int(1e-6 / (h.max() / nsub))) == 0:
                e._rebuild()
            skin._element_step()
            # Tool contact initializes the nodal forces; self-contact adds to them.
            wp.launch(
                contact_kernel,
                e.N,
                [
                    all_nodes,
                    e.x,
                    x0,
                    e.v,
                    e.mass,
                    e.node_thick,
                    clamp,
                    e.dt_arr,
                    kn,
                    0.25,
                    float(w.m.contact_vreg),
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
            wp.launch(
                contact_pairs,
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
                    float(w.m.contact_alpha),
                    float(w.m.contact_friction),
                    float(w.m.contact_vreg),
                    e.dt_arr,
                    e.fc,
                    e.cpot,
                    e.sfric,
                ],
                device=e.dev,
            )
            wp.launch(
                generalized_load,
                e.N,
                [
                    skin.fem,
                    ptr,
                    ids,
                    weights_gpu,
                    e.fc,
                    e.ext_f,
                    e.ext_m,
                    e.v,
                    e.w,
                    e.mass,
                    e.inertia,
                    float(w.m.damping),
                    fn,
                    mn,
                ],
                device=e.dev,
            )
            wp.launch(
                project_partial, NCH * r, [pt, pr, fn, mn, r, e.N, (e.N + NCH - 1) // NCH, part], device=e.dev
            )
            wp.launch(reduce_partial, r, [part, NCH, fr], device=e.dev)
            wp.launch(integrate_reduced, r, [inv, fr, r, e.dt_arr, q, qd], device=e.dev)
        wp.launch(
            save,
            1,
            [index, durations, dirs, e.bimp, e.blf, e.bdtl, e.dt_arr, e.dtmin, forces, ratios],
            device=e.dev,
        )
    e.synchronize()
    if screen is not None:

        def switch(new_phi):
            reconstruct()
            position = e.x.numpy()
            velocity = np.column_stack([e.v.numpy(), e.w.numpy()])
            mass = np.repeat(np.column_stack([w.m.mass, w.m.inertia]), 3, axis=1)
            rate = np.einsum("ncr,nc->r", new_phi, mass * velocity)
            pt.assign(np.ascontiguousarray(new_phi[:, :3].reshape(-1, r)))
            pr.assign(np.ascontiguousarray(new_phi[:, 3:].reshape(-1, r)))
            x0.assign(position)
            q.zero_()
            qd.assign(rate.astype("f"))

        return screen.replay(cap.graph, e, forces, t, s, sel, weights[sel], switch, reconstruct, nsub)
    start = time.perf_counter()
    for _ in t:
        wp.capture_launch(cap.graph)
    reconstruct()
    e.synchronize()
    raw = forces.numpy()
    filtered = []
    filt = 0.0
    from dent_displacement_replay import can

    for f, hh in zip(raw, h):
        filt += (f - filt) * -np.expm1(-hh / can.DEFAULTS["tau_filter"])
        filtered.append(filt)
    elapsed = time.perf_counter() - start
    x = e.positions()
    if not np.isfinite(raw).all() or not np.isfinite(x).all():
        raise RuntimeError("Nonfinite reduced trajectory")
    name = "global_ecsw" if sampled else "global_pod"
    dest = DEST / f"{name}_{rep}"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        dest / "trace.npz", force=np.column_stack([t, s, raw, filtered]), displacement=x - w.x_init
    )
    info = dict(
        method=name,
        elapsed_s=elapsed,
        steps=len(t) * nsub,
        max_force_N=max(filtered),
        final_force_N=filt,
        rank=rank,
        elements=len(sel),
        sample_training_residual=float(z["train_residual"]),
        tool_penalty_N_m=kn,
    )
    (dest / "summary.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["train_low", "train_high", "build", "global_pod", "global_ecsw"])
    p.add_argument("--rep", type=int, default=1)
    a = p.parse_args()
    if a.case.startswith("train"):
        collect(a.case, 1.0 if a.case == "train_high" else -1.0)
    elif a.case == "build":
        build()
    else:
        global_run(a.case == "global_ecsw", a.rep)
