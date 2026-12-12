"""Newton initialization benchmark. Run with native cloth_mj and OPENBLAS_NUM_THREADS=1."""
import json
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix, diags

from compare_self_repulsion import H, pad_markers, restore
from src.cloth.check import edge_triangle_intersections

OUT = Path(__file__).resolve().parent / "results" / "newton_warm_start"
TRAIN = [6800, 11200, 11600]
TEST = 12000
NTRAIN = 128
NTEST = 200


def checked_step(scene):
    info = scene.step()
    if not info.converged or not np.isfinite(info.cost):
        raise ArithmeticError(f"Newton did not converge at {scene.t:.3f} s")
    return info


def scene_at(start, changed=False):
    scene = restore(start - 16)
    if changed:
        nominal = scene.ref

        def ref(t):
            q, v, a = nominal(t)
            # A new, C2-continuous 0.025 rad base-joint offset during the test fold.
            u = np.clip((t - start * H) / .18, 0., 1.)
            q, v, a = q.copy(), v.copy(), a.copy()
            q[0] += .025 * u**3 * (10 - 15*u + 6*u**2)
            v[0] += .025 / .18 * 30*u**2*(1-u)**2
            a[0] += .025 / .18**2 * 60*u*(1-u)*(1-2*u)
            return q, v, a

        scene.ref = ref
    history = deque(maxlen=4)
    for _ in range(16):
        checked_step(scene)
        history.appendleft(scene.cloth.qacc_warm)
    return scene, history


def state(scene):
    return (scene.cloth.x, scene.cloth.v, scene._arm_state(), scene.tick,
            scene.t, scene.cloth.qacc_warm)


def load_state(scene, snapshot):
    x, v, arm, tick, t, acc = snapshot
    scene.cloth.x, scene.cloth.v = x, v
    scene._arm_restore(arm)
    scene.tick, scene.t, scene.cloth.t = tick, t, t
    scene.cloth.qacc_warm = acc


def neighbor_average(mesh):
    i, j = mesh.edges.T
    i, j = np.r_[i, j], np.r_[j, i]
    adj = csr_matrix((np.ones(len(i)), (i, j)), shape=(mesh.n, mesh.n))
    return diags(1 / np.asarray(adj.sum(axis=1)).ravel()) @ adj


def contact_groups(scene):
    pairs = scene.cloth.contacts_array()
    groups = np.zeros(scene.mesh.n, dtype=np.int8)
    # 0 = free, 1 = self contact, 2 = rigid surface. Use only the preceding step's pairs.
    for group, rows in ((1, pairs[pairs[:, 4] < 0, 5:7]), (2, pairs[pairs[:, 4] >= 0, 6:7])):
        tris = rows[rows >= 0].astype(int)
        groups[scene.mesh.tris[tris].ravel()] = group
    return np.r_[np.repeat(groups, 3), np.full(8, 3, dtype=np.int8)]


def features(history, adj):
    d = [history[i] - history[i+1] for i in range(3)]
    neighbors = adj @ d[0][:-8].reshape(-1, 3)
    return np.column_stack([*d, np.r_[neighbors.ravel(), np.zeros(8)]])


def fit():
    gram = np.zeros((4, 4, 4))
    rhs = np.zeros((4, 4))
    for start in TRAIN:
        scene, hist = scene_at(start)
        adj = neighbor_average(scene.mesh)
        for _ in range(NTRAIN):
            X = features(hist, adj)
            group = contact_groups(scene)
            checked_step(scene)
            acc = scene.cloth.qacc_warm
            target = acc - hist[0]
            for j in range(4):
                rows = group == j
                x = X[rows]
                gram[j] += x.T @ x
                rhs[j] += x.T @ target[rows]
            hist.appendleft(acc)
    coeff = []
    for j in range(4):
        ridge = max(1e-12, np.trace(gram[j]) * 1e-4 / 4)
        coeff.append(np.linalg.solve(gram[j] + ridge*np.eye(4), rhs[j]))
    return np.array(coeff)


def propose(kind, hist, adj, groups, model, oracle=None):
    if kind == "oracle":
        return oracle
    if kind == "linear":
        return 2*hist[0] - hist[1]
    return hist[0] + np.einsum("ij,ij->i", features(hist, adj), model[groups])


def stats(rows):
    a = np.array(rows)
    return dict(ms_step=float(a[:, 0].mean()), iterations=float(a[:, 1].mean()),
                candidate_fraction=float(np.mean(a[:, 2] == 2)), factor_ms=float(a[:, 3].mean()),
                inference_and_submission_ms=float(a[:, 4].mean()), max_position_delta_m=float(a[:, 5].max()),
                max_pinch_delta_N=float(a[:, 6].max()), rtf=float(1000*H / a[:, 0].mean()))


def paired(kinds, steps, changed, model=None):
    ref, hist = scene_at(TEST, changed)
    adj = neighbor_average(ref.mesh)
    # Independent factorization caches, identical contact history. Rotate the timed order.
    sims = {k: scene_at(TEST, changed)[0] for k in kinds}
    rows = {k: [] for k in kinds}
    for step in range(steps):
        before = state(ref)
        checked_step(ref)
        target, final_x = ref.cloth.qacc_warm, ref.cloth.x
        order = kinds[step % len(kinds):] + kinds[:step % len(kinds)]
        for k in order:
            sc = sims[k]
            load_state(sc, before)
            tic = perf_counter()
            if k != "previous":
                group = contact_groups(sc) if k == "learned" else None
                candidate = propose(k, hist, adj, group, model, target)
                sc.cloth.e.set_warm_candidate(candidate)
            mid = perf_counter()
            info = checked_step(sc)
            elapsed = perf_counter() - tic
            rows[k].append([1e3*elapsed, info.newton, info.prof["warm_used"], 1e3*info.prof["factor"],
                            1e3*(mid-tic), np.linalg.norm(sc.cloth.x-final_x, axis=1).max(),
                            np.abs(sc.F[:, 0]-ref.F[:, 0]).max()])
        hist.appendleft(target)
    return {k: stats(v) for k, v in rows.items()}


def save(data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "benchmark.json").write_text(json.dumps(data, indent=2) + "\n")


def main():
    result = dict(h=H, threads=8, training_start_ms=TRAIN, training_steps_per_window=NTRAIN,
                  held_out_start_ms=TEST, held_out_steps=NTEST, fold_offset_rad=.025)
    result["oracle_screen_nominal"] = paired(["previous", "oracle"], 48, False)
    print("oracle", result["oracle_screen_nominal"], flush=True)
    save(result)
    model = fit()
    result["ridge_coefficients"] = model.tolist()
    save(result)
    result["held_out_paired"] = paired(["previous", "linear", "learned", "oracle"], NTEST, True, model)
    print("paired", result["held_out_paired"], flush=True)
    save(result)
    result["held_out_rollout"] = rollout(model)
    save(result)
    print("rollout", result["held_out_rollout"], flush=True)
    result["interleaved_rollout_timing"] = interleaved_timing(model)
    save(result)


def rollout(model):
    result = {}
    reference_frames = []
    for kind in ("previous", "linear", "learned"):
        sc, hist = scene_at(TEST, True)
        adj = neighbor_average(sc.mesh)
        ids, initial = pad_markers(sc)
        wall, iters, selected, infer, max_slip, max_delta = 0., 0, 0, 0., 0., 0.
        checks, forces = [], []
        for step in range(NTEST):
            begin = perf_counter()
            if kind != "previous":
                g = contact_groups(sc) if kind == "learned" else None
                sc.cloth.e.set_warm_candidate(propose(kind, hist, adj, g, model))
            mid = perf_counter()
            info = checked_step(sc)
            if kind != "previous":
                hist.appendleft(sc.cloth.qacc_warm)
            wall += perf_counter() - begin
            infer += mid - begin
            iters += info.newton
            selected += info.prof["warm_used"] == 2
            forces.append(float(np.abs(sc.F[:, 0]).mean()))
            if (step + 1) % 10 == 0:
                x = sc.cloth.x
                checks.append(edge_triangle_intersections(x, sc.mesh.tris, sc.mesh.edges))
                _, pos = pad_markers(sc, ids)
                max_slip = max(max_slip, np.mean(np.linalg.norm(pos - initial, axis=1)))
                if kind == "previous":
                    reference_frames.append(x)
                ref = reference_frames[step // 10]
                max_delta = max(max_delta, np.sqrt(np.mean(np.sum((x-ref)**2, axis=1))))
        result[kind] = dict(ms_step=1000*wall/NTEST, rtf=NTEST*H/wall, iterations=iters/NTEST,
                            candidate_fraction=selected/NTEST, inference_ms=1000*infer/NTEST,
                            min_pinch_N=min(forces), mean_pinch_N=float(np.mean(forces)),
                            peak_mean_pad_slip_mm=1000*max_slip, max_sampled_rms_vs_previous_mm=1000*max_delta,
                            max_crossing_pairs=max(checks), sampled_frames=len(checks))
    return result


def interleaved_timing(model):
    """Repeat the two deployed trajectories, alternating timed order each step."""
    kinds = ["previous", "learned"]
    runs = {k: scene_at(TEST, True) for k in kinds}
    adj = neighbor_average(runs["previous"][0].mesh)
    ms = {k: [] for k in kinds}
    for step in range(NTEST):
        for kind in (kinds if step % 2 == 0 else reversed(kinds)):
            sc, hist = runs[kind]
            start = perf_counter()
            if kind == "learned":
                guess = propose(kind, hist, adj, contact_groups(sc), model)
                sc.cloth.e.set_warm_candidate(guess)
            checked_step(sc)
            if kind == "learned":
                hist.appendleft(sc.cloth.qacc_warm)
            ms[kind].append(1000 * (perf_counter() - start))
    return {k: dict(ms_step=float(np.mean(times)),
                    block_means_ms=np.mean(np.reshape(times, (10, -1)), axis=1).tolist())
            for k, times in ms.items()}


if __name__ == "__main__":
    main()
