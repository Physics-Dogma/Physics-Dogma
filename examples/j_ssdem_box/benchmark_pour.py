"""Repeat the complete pour in serial and record the solver time and physical checks."""
import argparse
import csv
import random
import subprocess
import tempfile
from pathlib import Path

from ssdem_box import Q_START, HERE, build_solver, CAPACITY
from src.robot.panda import PandaKinematics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", nargs="+", type=int)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", type=Path, default=HERE / "results/benchmark_runs.csv")
    parser.add_argument("--backend", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--packing", choices=CAPACITY, default="grid")
    parser.add_argument("--diameter-mm", type=float)
    parser.add_argument("--substeps", type=int)
    args = parser.parse_args()
    diameter = args.diameter_mm if args.diameter_mm is not None else (5.0 if args.packing in ("fine","small","small_dense") else 13.6)
    if not 3 <= diameter <= 13.6 or (args.packing not in ("fine","small","small_dense") and diameter!=13.6):
        parser.error("use --packing fine for smaller diameters (3..13.6 mm)")
    sub = args.substeps if args.substeps is not None else (round((850 if args.packing=="small_dense" else 875)/diameter) if args.packing in ("fine","small","small_dense") else 100)
    if sub<1: parser.error("substeps must be positive")
    if any(not 1 <= n <= CAPACITY[args.packing] for n in args.counts) or args.repeat < 1:
        parser.error(f"use counts in 1..{CAPACITY[args.packing]} and positive repeats")
    binary = build_solver(args.backend,args.packing)
    pivot = PandaKinematics().hand(Q_START)[1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch, args.out.open("w") as f:
        w = csv.writer(f)
        w.writerow(["particles","rtf","final_outside","landed","lost","max_overlap_m"])
        for rep in range(args.repeat):
            counts = args.counts.copy()
            random.Random(33+rep).shuffle(counts)
            for n in counts:
                sfile = Path(scratch) / "summary.txt"
                sfile.unlink(missing_ok=True)
                run = subprocess.run([str(binary),scratch,str(n),*map(str,pivot),str(sub),args.packing,str(diameter)])
                if not sfile.exists() or run.returncode not in (0,1):
                    raise RuntimeError(f"Solver failed for {n} particles")
                result = dict(line.split() for line in sfile.read_text().splitlines())
                w.writerow([result[k] for k in ("particles","rtf","final_outside","landed","lost","max_overlap_m")])
                f.flush()


if __name__ == "__main__":
    main()
