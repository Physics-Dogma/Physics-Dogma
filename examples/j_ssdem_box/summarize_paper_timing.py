"""Recompute Table IV(j) statistics from the two full CUDA pour timing logs."""
import argparse
import csv
import json
import math
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "results/cuda_grid_1960/paper_timing"
# Prescribed motion boundaries in units of 20 ms, matching pour.cpp.
PHASES = [("hold upright", 0, 20), ("tip", 20, 100), ("hold tipped", 100, 120),
          ("return upright", 120, 180), ("hold upright after return", 180, 210)]
BLOCK = .02


def load_run(directory):
    summary = dict(line.split() for line in (directory / "summary.txt").read_text().splitlines())
    with (directory / "block_timing.csv").open() as f:
        rows = list(csv.DictReader(f))
    wall = [float(row["wall_s"]) for row in rows]
    assert len(wall) == 210 and all(t > 0 and math.isfinite(t) for t in wall)
    for i, row in enumerate(rows):
        assert math.isclose(float(row["begin_s"]), i * BLOCK, abs_tol=1e-12)
        assert math.isclose(float(row["end_s"]), (i + 1) * BLOCK, abs_tol=1e-12)
    assert math.isclose(sum(wall), float(summary["wall_physics_s"]), rel_tol=1e-8)
    assert (int(summary["final_outside"]), int(summary["landed"]), int(summary["lost"])) == (1960, 1960, 0)
    return wall


def aggregate(directory):
    times = [load_run(directory / f"run{k}") for k in (1, 2)]
    phase_rtf = {name: len(times) * (stop - start) * BLOCK /
                 sum(sum(run[start:stop]) for run in times) for name, start, stop in PHASES}
    late_count = sum(t > BLOCK for run in times for t in run)
    n = sum(len(run) for run in times)
    measured = [len(run) * BLOCK / sum(run) for run in times]
    return dict(block_sim_s=BLOCK, dem_dt_s=.0002, blocks=n,
                wall_seconds_per_run=[sum(run) for run in times], rtf_per_run=measured,
                avg_rtf=n * BLOCK / sum(map(sum, times)), phase_rtf=phase_rtf,
                min_phase_rtf=min(phase_rtf.values()), slowest_block_wall_s=max(map(max,times)),
                late_blocks=late_count, late_percent=100 * late_count / n,
                relative_run_difference_percent=100 * (max(measured) - min(measured)) / min(measured))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT)
    print(json.dumps(aggregate(parser.parse_args().directory), indent=2))
