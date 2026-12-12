"""Contact-to-peak can pinch screening. Offline data and approach are outside the 60 s budget."""

import argparse
import json
import time

import numpy as np
import warp as wp
from dent_displacement_replay import TRACE, run, can
from dent_method_bench import DEST, scene
from dent_modal_study import spin_integral

OUT = DEST.parent / "contact_minute"
OUT.mkdir(exist_ok=True)
with np.load(DEST / "full" / "trace.npz") as trace:
    TIMES, TRAVEL, RAW, _ = trace["force"].T
CONTACT = np.flatnonzero(RAW > 0)[0]
PEAK = np.argmax(TRAVEL)
EARLY = np.searchsorted(TRAVEL[: PEAK + 1], TRAVEL[CONTACT] + 0.002)
BUDGET = 60.0


def write_result(name, metrics):
    (OUT / (name + ".json")).write_text(json.dumps(metrics, indent=2))
    print(name, metrics, flush=True)


def plastic(ep, weights=None):
    peak = np.asarray(ep).reshape(len(ep), -1).max(axis=1)
    if not np.isfinite(peak).all():
        raise ArithmeticError("nonfinite plastic strain")
    return dict(
        yielded_pct=float(100 * np.average(peak > 0.002, weights=weights)),
        peak_plastic_strain=float(peak.max()),
    )


def collect(offset, matched=False):
    snapshots, times = [], []
    angles = None

    def configure(w, e):
        nonlocal angles
        if matched:
            from dent_method_bench import add_modal_penalty

            add_modal_penalty(e)
        angles = wp.zeros(e.N, wp.vec3, device=e.dev)
        step = e._one_step

        def step_spin():
            step()
            wp.launch(spin_integral, e.N, [angles, e.w, e.dt_arr], device=e.dev)

        e._one_step = step_spin

    class Collected(Exception):
        pass

    def observe(w, e, t, travel):
        i = int(np.searchsorted(TIMES, t))
        if i == CONTACT or i % 6 == 0 or i == EARLY:
            u = np.column_stack([e.positions() - w.x_init, angles.numpy()]).astype("f")
            snapshots.append(u)
            times.append(t)
            if offset == 0 and not matched and i == CONTACT:
                state = {k: getattr(e, k).numpy() for k in ("ep", "sig", "qs", "hgt", "hgz", "hgr", "e1p")}
                np.savez(OUT / "touch.npz", y=u, v=np.column_stack([e.v.numpy(), e.w.numpy()]), **state)
        if i >= EARLY:
            raise Collected

    try:
        run(
            "fine",
            1,
            True,
            options={
                "offset_mm": (0.0, 0.0, float(offset)),
                "chunk": 200 if matched else can.DEFAULTS["chunk"],
            },
            configure=configure,
            observe=observe,
        )
    except Collected:
        np.save(OUT / ("matched.npy" if matched else f"early_{offset}.npy"), snapshots)
        if not matched:
            np.save(OUT / f"times_{offset}.npy", times)


def bathe(gpu):
    import signal
    from dent_bathe import ImplicitCan

    sim = ImplicitCan(gpu)
    with np.load(OUT / "touch.npz") as snap:
        y, v = snap["y"].astype(float), snap["v"].astype(float)
        sim.block.set_state(**{k: snap[k].reshape(getattr(sim.block, k).shape) for k in sim.block.get_state()})
    t = TIMES[CONTACT]
    a = sim.forces(y, y, v, t)[0] / sim.mass
    dt0 = TIMES[-1] / 450
    h = dt0 / 8
    initial = plastic(sim.block.ep)
    last = dict(travel_mm=0.0, shell_ms=0.0, accepted=0, **initial)

    class Deadline(Exception):
        pass

    def alarm(*_):
        raise Deadline

    signal.signal(signal.SIGALRM, alarm)
    start = time.perf_counter()
    signal.setitimer(signal.ITIMER_REAL, BUDGET)
    try:
        while t < TIMES[PEAK]:
            h = min(h, TIMES[PEAK] - t)
            state = sim.block.get_state()
            try:
                yh, vh, ah, _, _ = sim.stage(t + h / 2, h / 4, y + h * v / 4, v + h * a / 4, y)
                yn, vn, an, force, _ = sim.stage(t + h, h / 3, (4 * yh - y) / 3, (4 * vh - v) / 3, yh)
            except ArithmeticError:
                sim.block.set_state(**state)
                h /= 2
                if h < dt0 / 4096:
                    break
                continue
            now = time.perf_counter() - start
            if now > BUDGET:
                break
            y, v, a = yn, vn, an
            t += h
            last = dict(
                travel_mm=float((np.interp(t, TIMES, TRAVEL) - TRAVEL[CONTACT]) * 1e3),
                shell_ms=float((t - TIMES[CONTACT]) * 1e3),
                accepted=last["accepted"] + 1,
                last_accepted_s=now,
                raw_N=float(force),
                **plastic(sim.block.ep),
            )
            h = min(dt0, 1.25 * h)
    except Deadline:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        sim.close()
    elapsed = time.perf_counter() - start
    write_result(
        "bathe_gpu" if gpu else "bathe_cpu",
        dict(last, wall_s=min(elapsed, BUDGET), process_wall_s=elapsed, initial=initial),
    )


def modes_from(u, mass, rank=24, split=False):
    # Use relative snapshots for the affine, stage-local bases (subtract outside).
    root = np.sqrt(mass)

    def pod(first, last, number, translations):
        part = (u[:, :, first:last] * root[None, :, first:last]).reshape(len(u), -1)
        fixed = []
        if translations:
            rigid = (np.eye(last - first)[:3, None, :] * root[None, :, first:last]).reshape(3, -1)
            rigid /= np.linalg.norm(rigid, axis=1)[:, None]
            part -= (part @ rigid.T) @ rigid
            fixed = list(rigid)
        values, vectors = np.linalg.eigh(part @ part.T)
        n = number - len(fixed)
        if values[-n] <= 1e-18 * values[-1]:
            raise ValueError("insufficient independent training shapes")
        basis = np.vstack([*fixed, (vectors[:, -n:].T @ part) / np.sqrt(values[-n:, None])])
        return (
            basis.reshape(number, len(root), last - first).transpose(1, 2, 0) / root[:, first:last, None]
        ).astype("f")

    if not split:
        return pod(0, 6, rank, True)
    phi = np.zeros((len(root), 6, rank), "f")
    phi[:, :3, : rank // 2] = pod(0, 3, rank // 2, True)
    phi[:, 3:, rank // 2 :] = pod(3, 6, rank // 2, False)
    return phi


def build_all():
    from dent_modal_study import archive_basis
    from dent_local_study import STUDY
    from scipy.cluster.vq import kmeans2

    w, _, _, _ = scene()
    mass = np.repeat(np.c_[w.m.mass, w.m.inertia], 3, axis=1)

    def archive(name, u, rank=24, split=False, cubature=False):
        path = OUT / (name + ".npz")
        if not path.exists():
            archive_basis(
                w.m, modes_from(u, mass, rank, split), path, ["train_low", "train_high"] if cubature else ()
            )

    nominal = np.load(OUT / "early_0.npy")
    archive("early_in", nominal)
    dense = np.concatenate([np.load(OUT / f"early_{i}.npy") for i in (-1, 1)])
    archive("early_out", dense)
    sets = ["train_low", "train_high"]
    full = [np.load(DEST / n / "u.npy", mmap_mode="r") for n in sets]
    archive("split", np.concatenate([d[::2] for d in full]), 40, True, True)
    # Cluster loading states by actual shape; subsample uniformly over the mesh for distances.
    ids = np.arange(0, w.m.n_nodes, 23)
    load = []
    for n, u in zip(sets, full):
        times = np.load(STUDY / n / "activity.npz")["time"]
        load.append(u[(times >= TIMES[EARLY]) & (times <= TIMES[PEAK])])
    snaps = np.concatenate(load)
    features = snaps[:, ids, :3].reshape(len(snaps), -1)
    centroids, labels = kmeans2(features, 5, iter=75, minit="++", seed=14)
    groups = np.argsort(np.linalg.norm(centroids, axis=1))
    centers = [dense[:, ids, :3].mean(axis=0)]
    for i, g in enumerate(groups, 1):
        center = centroids[g]
        near = np.argsort(np.linalg.norm(features - center, axis=1))[
            : max(40, np.count_nonzero(labels == g) + 12)
        ]
        sample = snaps[near]
        archive(f"state_{i}", sample - sample.mean(axis=0))
        centers.append(center.reshape(-1, 3))
    np.savez(OUT / "centers.npz", ids=ids, centers=centers)


class Screen:
    def __init__(self, name):
        self.name = name
        self.min_steps = 0
        self.bases = []
        self.current = 0
        self.switches = []
        self.stop = EARLY if name in ("early_in", "early_out", "matched24", "matched48") else PEAK
        if name in ("global", "ecsw"):
            self.archive = np.load(DEST / "global_basis.npz")
        elif name in ("split", "split_ecsw", "early_in", "early_out", "states", "matched24", "matched48"):
            keys = (
                ["early_out"] + [f"state_{j}" for j in range(1, 6)]
                if name == "states"
                else [name.removesuffix("_ecsw")]
            )
            packs = [np.load(OUT / (k + ".npz")) for k in keys]
            self.archive = packs[0]
            if name == "states":
                self.bases = [z["modes"] for z in packs]
                cluster = np.load(OUT / "centers.npz")
                self.ids = cluster["ids"]
                self.centers = cluster["centers"]
                for z, b in zip(packs, self.bases):
                    p = b[:, :3].reshape(-1, b.shape[-1]).astype(float)
                    lam = np.linalg.eigvalsh(z["stiffness"]).max() + 1.0e5 * np.linalg.eigvalsh(p.T @ p).max()
                    self.min_steps = max(
                        self.min_steps, int(np.ceil(np.diff(TIMES, prepend=0.0).max() * np.sqrt(lam) / 1.3))
                    )

    def replay(self, graph, e, force, t, s, sel, weights, switch, reconstruct, nsub):
        wp.synchronize()
        for _ in range(CONTACT + 1):
            wp.capture_launch(graph)
        e.synchronize()
        xref = e.m.x0
        n = len(sel)
        name = self.name

        def get_ep():
            if name.startswith("mitc4"):
                return e.screen_plastic_state.numpy().reshape(n, -1)
            return e.ep.numpy().reshape(-1, e.nip)[:n]

        initial = plastic(get_ep(), weights)
        # Exact evaluation stops, including the earlier 2 mm absolute-force comparison.
        two_absolute = int(np.searchsorted(s[: PEAK + 1], 0.002))
        stops = sorted({*range(CONTACT + 12, self.stop, 12), self.stop, two_absolute, EARLY})
        stops = [j for j in stops if CONTACT < j <= self.stop]
        last = CONTACT
        wall = 0.0
        rows = []
        shapes = {}
        filtered = np.zeros(len(t))
        h = np.diff(t, prepend=0.0)
        tau = can.DEFAULTS["tau_filter"]
        raw = force.numpy()[: CONTACT + 1]
        for j in range(CONTACT + 1):
            filtered[j] = filtered[j - 1] + (raw[j] - filtered[j - 1]) * (-np.expm1(-h[j] / tau))
        disp0 = e.positions().copy()
        start = time.perf_counter()
        for stop in stops:
            for j in range(last + 1, stop + 1):
                wp.capture_launch(graph)
            if reconstruct:
                reconstruct()
            e.synchronize()
            if time.perf_counter() - start >= BUDGET:
                break
            # Store complete batches only. GPU downloads and all diagnostics are timed.
            raw = force.numpy()[last + 1 : stop + 1]
            if not np.isfinite(raw).all():
                raise ArithmeticError("nonfinite force")
            for j, value in enumerate(raw, last + 1):
                filtered[j] = filtered[j - 1] + (value - filtered[j - 1]) * (-np.expm1(-h[j] / tau))
            if hasattr(self, "stability") and np.max(self.stability.numpy()[last + 1 : stop + 1]) > 0.90:
                raise RuntimeError("Explicit stability bound exceeded")
            ep = get_ep()
            metrics = plastic(ep, weights)
            if self.bases or stop in (EARLY, PEAK, two_absolute):
                pos = e.positions()
                if not np.isfinite(pos).all():
                    raise ArithmeticError("nonfinite geometry")
            if self.bases and stop >= EARLY and stop != self.stop:
                shape = pos[self.ids] - xref[self.ids]
                distances = np.sum((self.centers - shape) ** 2, axis=(1, 2))
                nxt = int(np.argmin(distances))
                if nxt != self.current and distances[nxt] < 0.98 * distances[self.current]:
                    switch(self.bases[nxt])
                    e.synchronize()
                    self.current = nxt
                    self.switches.append([int(stop), nxt])
            valid = time.perf_counter() - start
            if valid > BUDGET:
                break
            if stop in (EARLY, PEAK, two_absolute):
                shapes[str(stop)] = pos - disp0
            wall = valid
            last = stop
            rows.append(
                dict(
                    i=int(stop),
                    wall_s=wall,
                    travel_mm=float((s[stop] - s[CONTACT]) * 1e3),
                    force_N=float(filtered[stop]),
                    **metrics,
                )
            )
        if not rows:
            raise RuntimeError("no timed checkpoints")
        if shapes:
            np.savez_compressed(OUT / (name + "_shape.npz"), **shapes)
        (OUT / (name + "_history.json")).write_text(json.dumps(rows))
        np.savez(OUT / (name + "_force.npz"), force=filtered[: last + 1], travel=s[: last + 1])
        result = dict(
            rows[-1],
            finished=bool(last == self.stop),
            wall_limit_s=BUDGET,
            steps_per_interval=nsub,
            reference_contact_s=float(t[CONTACT]),
            initial=initial,
            switches=self.switches,
            at_2mm_from_touch=next((r for r in rows if r["i"] == EARLY), None),
            at_2mm_absolute=next((r for r in rows if r["i"] == two_absolute), None),
            first_yield_checkpoint=next((r for r in rows if r["yielded_pct"] > 0.0), None),
        )
        write_result(name, result)


def screen_many(names):
    from dent_modal_study import global_run
    from dent_method_bench import resident

    for name in names:
        if name in ("patch", "patch_ecm"):
            adaptive_sampled(name)
            continue
        sc = Screen(name)
        if name in ("resident100", "penalty", "bvh", "mitc4"):
            resident(name, 0, 200 if name == "penalty" else 100, screen=sc)
        else:
            global_run(name in ("ecsw", "split_ecsw"), 0, screen=sc)


def matched():
    from dent_modal_study import archive_basis, global_run

    collect(0, True)
    w, _, _, _ = scene()
    mass = np.repeat(np.c_[w.m.mass, w.m.inertia], 3, axis=1)
    for rank in (24, 48):
        name = f"matched{rank}"
        archive_basis(w.m, modes_from(np.load(OUT / "matched.npy"), mass, rank), OUT / (name + ".npz"))
        global_run(False, 0, screen=Screen(name))


def adaptive_sampled(name="adaptive_qc"):
    element_weights = None
    start = None
    rows, all_forces, shapes = [], [], {}
    first_shape = None

    class End(Exception):
        pass

    def observe(w, e, i, force):
        nonlocal start, first_shape
        all_forces.append(float(force))
        if i < CONTACT:
            return

        def displacements():
            if hasattr(e, "xx"):
                e.project_nodes()
                x = e.xx.numpy()
                # Reference mesh is identical to the full run.
            else:
                x = e.positions()
            return x

        if i == CONTACT:
            first_shape = displacements()
            start = time.perf_counter()
            return
        if (i - CONTACT) % 12 and i not in (EARLY, PEAK):
            return
        ep = e.ep.numpy().reshape(e.E, e.nip)
        weights = np.bincount(e.parent_element) if hasattr(e, "parent_element") else None
        if element_weights is not None:
            ep = ep[: len(element_weights)]
            weights = element_weights
        metrics = plastic(ep, weights)
        if i in (EARLY, PEAK):
            shapes[str(i)] = displacements() - first_shape
        elapsed = time.perf_counter() - start
        if elapsed > BUDGET:
            raise End
        rows.append(
            dict(
                i=int(i),
                wall_s=elapsed,
                travel_mm=float(1000 * (TRAVEL[i] - TRAVEL[CONTACT])),
                force_N=float(force),
                **metrics,
            )
        )
        if i == PEAK:
            raise End

    try:
        if name == "adaptive_qc":
            run("adaptive", 1, True, observe_force=observe)
        else:
            from dent_patch_pod import install
            from dent_local_study import STUDY

            if name == "patch_ecm":
                with np.load(STUDY / "patch_basis_21.npz") as basis:
                    weights = basis["weights"]
                    element_weights = weights[weights > 1e-9]
            run(
                "fine",
                1,
                True,
                configure=lambda w, e: install(w, e, name == "patch_ecm", 21),
                observe_force=observe,
            )
    except End:
        pass
    last = rows[-1]["i"]
    np.savez_compressed(OUT / (name + "_shape.npz"), **shapes)
    np.savez(OUT / (name + "_force.npz"), force=all_forces[: last + 1], travel=TRAVEL[: last + 1])
    (OUT / (name + "_history.json")).write_text(json.dumps(rows))
    write_result(
        name,
        dict(
            rows[-1],
            finished=bool(last == PEAK),
            wall_limit_s=BUDGET,
            at_2mm_from_touch=next((r for r in rows if r["i"] == EARLY), None),
        ),
    )


def report():
    import csv

    with np.load(OUT / "resident100_force.npz") as ref:
        reference = ref["force"].copy()
    rows = []
    for path in OUT.glob("*.json"):
        if path.stem.endswith("_history"):
            continue
        with path.open() as file:
            metrics = json.load(file)
        force_file = OUT / (path.stem + "_force.npz")
        force_rmse = None
        shape_rms = None
        six_mm_force = None
        if force_file.exists():
            with np.load(force_file) as run:
                f = run["force"][CONTACT:]
                depth = run["travel"][CONTACT:] - TRAVEL[CONTACT]
                if depth[-1] >= 0.006:
                    six_mm_force = float(np.interp(0.006, depth, f))
                force_rmse = float(
                    np.sqrt(
                        np.average(
                            (f - reference[CONTACT : CONTACT + len(f)]) ** 2,
                            weights=np.diff(TIMES, prepend=0.0)[CONTACT : CONTACT + len(f)],
                        )
                    )
                )
            shapes = OUT / (path.stem + "_shape.npz")
            if shapes.exists():
                with np.load(shapes) as current, np.load(OUT / "resident100_shape.npz") as full:
                    i = str(metrics["i"])
                    if i in current and i in full:
                        shape_rms = float(1000 * np.sqrt(np.mean(np.sum((current[i] - full[i]) ** 2, axis=1))))
        early = metrics.get("at_2mm_from_touch") or {}
        rows.append(
            dict(
                method=path.stem,
                wall_s=metrics["wall_s"],
                travel_mm=metrics["travel_mm"],
                force_N=metrics.get("force_N"),
                yielded_pct=metrics["yielded_pct"],
                peak_plastic_strain=metrics["peak_plastic_strain"],
                reached_test_endpoint=metrics.get("finished",False),
                accepted_implicit_steps=metrics.get("accepted"),
                implicit_raw_N=metrics.get("raw_N"),
                early_wall_s=early.get("wall_s"),
                early_force_N=early.get("force_N"),
                force_at_6mm_N=six_mm_force,
                force_rmse_N=force_rmse,
                shape_rms_mm=shape_rms,
                early_only=path.stem in ("early_in", "early_out", "matched24", "matched48"),
                sampled_plastic=path.stem in ("ecsw", "split_ecsw", "patch_ecm"),
            )
        )
    with (OUT / "summary.csv").open("w") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(sorted(rows, key=lambda row: row["method"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("collect", "build", "matched", "adaptive", "report"):
        commands.add_parser(command)
    commands.add_parser("bathe").add_argument("backend", choices=["cpu", "gpu"])
    commands.add_parser("screen").add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.command == "collect":
        for offset in (0, -1, 1):
            collect(offset)
    elif args.command == "build":
        build_all()
    elif args.command == "bathe":
        bathe(args.backend == "gpu")
    elif args.command == "matched":
        matched()
    elif args.command == "adaptive":
        adaptive_sampled()
    elif args.command == "report":
        report()
    else:
        screen_many(args.names)
