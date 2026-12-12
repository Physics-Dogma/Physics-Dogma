"""Compare measured cubic and four-node shell replays on common material coordinates."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dent_replay_compare import align


def report(source, output):
    output.mkdir(exist_ok=True, parents=True)
    ref = np.load(source / "quad100/trace.npz")
    x0 = np.load(source / "quad100/x0.npy")
    refpos = x0 + ref["displacement"]
    t, s, _, force = ref["force"].T
    h = np.diff(t, prepend=0.0)
    rows = []
    forces = {}
    geometry = {}
    fail = []
    for path in sorted(source.iterdir()):
        if not path.is_dir() or not path.name.startswith(("quad", "cubic", "matched")):
            continue
        n = int("".join(c for c in path.name if c.isdigit()))
        if (path / "failed.json").exists():
            fail.append(
                dict(
                    case=path.name,
                    dt_start_us=1e6 * h[0] / n,
                    interval=json.loads((path / "failed.json").read_text())["interval"],
                )
            )
            continue
        if not (path / "summary.json").exists():
            continue
        info = json.loads((path / "summary.json").read_text())
        data = np.load(path / "trace.npz")
        np.testing.assert_array_equal(ref["force"][:, :2], data["force"][:, :2])
        bias = np.zeros_like(x0)
        if not path.name.startswith("quad"):
            # All cubic runs use the identical undeformed spectral mesh.
            bp = (
                path / "initial_bias.npy"
                if (path / "initial_bias.npy").exists()
                else next(source.glob("cubic*/initial_bias.npy"))
            )
            bias = np.load(bp)
        cur = align(x0 + bias + data["displacement"], refpos)
        err = np.linalg.norm(cur - refpos, axis=1) * 1e3
        y = data["force"][:, 3]
        rows.append(
            dict(
                case=path.name,
                dt0_us=1e6 * info["dt_initial_s"],
                dt_min_us=1e6 * info["dt_min_s"],
                time_s=info["wall_s"],
                shell_rtf=info["rtf_shell"],
                robot_rtf=info["rtf_robot"],
                peak_N=max(y),
                final_N=y[-1],
                force_rmse_N=np.sqrt(np.average((force - y) ** 2, weights=h)),
                final_shape_rms_mm=np.sqrt(np.mean(err**2)),
                final_shape_p95_mm=np.percentile(err, 95),
                final_shape_max_mm=max(err),
                initial_shape_rms_mm=1e3
                * np.sqrt(np.mean(np.sum(bias * bias, axis=1))),
                mass_kg=info["mass"],
                elements=info["elements"],
                nodes=info["nodes"],
            )
        )
        forces[path.name] = y
        geometry[path.name] = cur
    for name, r in [("comparison", rows), ("instability", fail)]:
        if r:
            with (output / (name + ".csv")).open("w") as f:
                wr = csv.DictWriter(f, r[0].keys())
                wr.writeheader()
                wr.writerows(r)
    with (output / "force_displacement_N.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(["shell_time_s", "finger_travel_mm", *forces])
        wr.writerows(zip(t, s * 1e3, *forces.values()))
    np.savez_compressed(
        output / "unloaded_shapes_m.npz", reference_geometry=x0, **geometry
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    labels = {
        "quad100": "Q4 reference",
        "cubic125": "Cubic GLL, 0.096 µs",
        "cubic150": "Cubic GLL, 0.080 µs",
        "matched125": "Q4 on GLL contact mesh, 0.096 µs",
        "quad125": "Q4 reference mesh, 0.096 µs",
    }
    for key in labels:
        if key in forces:
            lw = 2.2 if key in ("quad100", "cubic125") else 1.15
            ax.plot(s * 1e3, forces[key], lw=lw, label=labels[key], alpha=0.95)
    ax.set(
        xlabel="Finger travel (mm)",
        ylabel="Filtered reaction per finger (N)",
        title="Can squeeze, hold and release",
    )
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.savefig(output / "force.png", dpi=180)
    plt.close(fig)
    fig = plt.figure(figsize=(9, 4.4), layout="constrained")
    # Common camera, common millimetre axes, actual aligned 3D surfaces.
    for j, (key, title) in enumerate(
        [("quad100", "Four-node FEM"), ("cubic125", "Cubic spectral element")]
    ):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        grid = (geometry[key] * 1e3).reshape(-1, 208, 3)
        grid = np.concatenate([grid, grid[:, :1]], axis=1)
        ax.plot_surface(
            *grid.transpose(2, 0, 1),
            rstride=1,
            cstride=2,
            color="#81afc8",
            lw=0,
            antialiased=True,
            shade=True,
        )
        ax.set(
            xlim=(-45, 45),
            ylim=(-45, 45),
            zlim=(-3, 123),
            xlabel="x (mm)",
            ylabel="y (mm)",
            zlabel="z (mm)",
            title=title,
        )
        ax.set_box_aspect((90, 90, 126))
        ax.view_init(19, -62)
        ax.set_xticks([-40, 0, 40])
        ax.set_yticks([-40, 0, 40])
        ax.set_zticks([0, 30, 60, 90, 120])
    fig.savefig(output / "unloaded.png", dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report(a.source, a.output)
