"""Report measured complete-replay timings separately from implicit screening."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dent_method_bench import DEST, scene
from dent_replay_compare import align

world, _, _, _ = scene()
cases = [
    ("full", "Full FEM"),
    ("resident", "GPU-resident FEM"),
    ("resident50", "GPU-resident FEM, refresh 50"),
    ("resident100", "GPU-resident FEM, refresh 100"),
    ("adaptive_qc", "Adaptive sampled shell (QC-style)"),
    ("bvh", "GPU hierarchy"),
    ("mitc4", "GPU MITC4"),
    ("global_pod", "Global POD"),
    ("global_ecsw", "Global POD + ECSW"),
    ("pod", "Local POD"),
    ("ecm", "Local POD + cubature"),
    ("penalty", "Full FEM + modal contact"),
    ("mitc4_halfstep", "GPU MITC4 (half step)"),
]


def folders(key):
    if key == "adaptive_qc":
        return sorted(p for p in (DEST.parent / "recorded_grid").glob("adaptive_[0-9]*") if (p / "trace.npz").is_file())
    runs = [DEST / key] + sorted(DEST.glob(key + "_[0-9]*"))
    return [p for p in runs if (p / "trace.npz").exists()]


refs = [np.load(p / "trace.npz") for p in folders("full")]
x = world.x_init
fref = np.stack([r["force"][:, 3] for r in refs])
xref = np.stack([x + r["displacement"] for r in refs])
t, travel = refs[0]["force"][:, :2].T
h = np.diff(t, prepend=0.0)
results = {}
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
for k, label in cases:
    group = []
    for i, p in enumerate(folders(k)):
        with np.load(p / "trace.npz") as z:
            f = z["force"]
            np.testing.assert_array_equal(f[:, :2], refs[0]["force"][:, :2])
            if "ref_node" in z:
                np.testing.assert_array_equal(z["ref_node"], np.arange(len(x)))
            pos = x + z["displacement"]
        compare = [j for j in range(len(refs)) if k != "full" or j != i] or [0]
        rmse = np.sqrt(np.average((f[:, 3] - fref[compare].mean(0)) ** 2, weights=h))
        shape = np.mean(
            [np.sqrt(np.mean(((align(pos, xref[j]) - xref[j]) ** 2).sum(1))) * 1000 for j in compare]
        )
        info = json.loads((p / "summary.json").read_text())
        group.append(
            dict(
                wall_s=info["elapsed_s"],
                peak_N=info["max_force_N"],
                force_rmse_N=rmse,
                shape_mm=shape,
                final_N=info["final_force_N"],
            )
        )
        if i == 0 and k in ("full", "resident100", "mitc4", "global_pod", "global_ecsw", "pod"):
            stop = np.argmax(travel) + 1
            ax[1].plot(
                travel[:stop] * 1000,
                f[:stop, 3],
                label=label,
                lw=1.4,
                linestyle="--" if k == "resident100" else "-",
            )
    if group:
        row = {n: float(np.median([a[n] for a in group])) for n in group[0]}
        row["samples"] = len(group)
        row["wall_range_s"] = [min(a["wall_s"] for a in group), max(a["wall_s"] for a in group)]
        results[k] = row
        ax[0].barh(label, row["wall_s"], color="#25579a" if k == "resident100" else "#89a1b8")
ax[0].set_xlabel("Wall time per complete replay (s)")
ax[0].invert_yaxis()
ax[1].set(xlabel="Finger travel (mm)", ylabel="Reaction per finger (N)", yscale="symlog", ylim=(0, None))
ax[1].legend(frameon=False, fontsize=8)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(DEST / "comparison.png", dpi=180)
for backend in ["implicit_bathe", "implicit_cudss"]:
    if (DEST / backend / "summary.json").exists():
        results[backend] = json.loads((DEST / backend / "summary.json").read_text())
(DEST / "comparison.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
