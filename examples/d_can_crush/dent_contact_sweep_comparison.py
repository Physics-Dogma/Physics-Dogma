"""Compare completed runs against the original two-sweep adaptive replay."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dent_replay_compare import align


def compare(reference, variants, output):
    paths = [reference] + [Path(path) for label, path in variants]
    labels = ["Existing, 2 sweeps"] + [label for label, path in variants]
    output.mkdir(parents=True, exist_ok=True)
    data = {}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    with np.load(reference / "trace.npz") as ref:
        original_force = ref["force"]
        original_shape = ref["final"].astype(float)
        initial = ref["initial"]
    t = original_force[:, 0]
    travel = 1000 * original_force[:, 1]
    reversal = np.argmax(travel)
    dt = np.diff(t, prepend=0)
    for index, (label, path) in enumerate(zip(labels, paths)):
        summary = json.loads((path / "summary.json").read_text())
        assert summary["complete"]
        with np.load(path / "trace.npz") as trace:
            np.testing.assert_array_equal(trace["initial"], initial)
            np.testing.assert_array_equal(trace["force"][:, :2], original_force[:, :2])
            force = trace["force"]
            final = trace["final"].astype(float)
        xyz = align(final, original_shape)
        error = np.linalg.norm(xyz - original_shape, axis=1) * 1000
        row = {
            key: summary[key]
            for key in (
                "steps",
                "dt_range_us",
                "shell_rtf",
                "robot_rtf",
                "integration_s",
                "replay_wall_s",
                "initial_cells",
                "final_cells",
                "sampled_max_hand_penetration_mm",
                "rigid_contact_sweeps",
            )
        }
        row.update(
            integration_us_per_step=1e6 * row["integration_s"] / row["steps"],
            shape_rms_mm=np.sqrt(np.mean(error**2)),
            shape_p95_mm=np.percentile(error, 95),
            shape_max_mm=error.max(),
            world_shape_rms_mm=1000
            * np.sqrt(np.mean(np.sum((final - original_shape) ** 2, axis=1))),
        )
        for k, key in [(2, "raw"), (3, "filtered")]:
            delta = force[:, k] - original_force[:, k]

            def rms(s):
                return np.sqrt(np.average(delta[s] ** 2, weights=dt[s]))

            row[key] = dict(
                peak_N=force[:, k].max(),
                rms_N=rms(slice(None)),
                max_abs_N=np.abs(delta).max(),
                loading_rms_N=rms(slice(None, reversal + 1)),
                release_rms_N=rms(slice(reversal + 1, None)),
            )
        data[label] = row
        style = ["-", "--", "-.", ":"][index % 4]
        (line,) = ax[0].plot(travel, force[:, 3], style, lw=1.6, label=label)
        if index:
            ax[1].plot(
                1000 * t,
                force[:, 3] - original_force[:, 3],
                style,
                color=line.get_color(),
                lw=1,
            )
        columns = summary["columns"]
        z = initial[:, 2].reshape(-1, columns).mean(axis=1)
        mid = np.argmin(abs(z - (z.min() + z.max()) / 2))
        ring = xyz.reshape(-1, columns, 3)[mid]
        ax[2].plot(
            *np.vstack([ring, ring[0]])[:, :2].T * 1000,
            style,
            color=line.get_color(),
            lw=1.6,
        )
    ax[0].set(
        xlabel="Finger travel (mm)",
        ylabel="Filtered reaction per finger (N)",
        title="Loading and release",
    )
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].axvline(1000 * t[reversal], ls=":", color="gray")
    ax[1].set(
        xlabel="Shell time (ms)",
        ylabel="Difference from existing (N)",
        title="Reaction difference",
    )
    ax[2].set(
        xlabel="x (mm)",
        ylabel="y (mm)",
        aspect="equal",
        title="Final mid-height section",
    )
    fig.savefig(output / "comparison.png", dpi=180)
    (output / "comparison.json").write_text(json.dumps(data, indent=2))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--variant", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.reference, args.variant, args.output)
