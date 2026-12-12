"""Body-force driven plane Poiseuille flow with the native LBM engine vs the analytic parabola.

Channel of width H between two no-slip (half-way bounce-back) walls normal to y, periodic in x and
z, driven by a uniform body force g along x. Steady solution u(y) = g / (2 nu) y (H - y). The
relaxation time is kept fixed while refining (diffusive scaling), so the BGK wall-slip error
should converge at second order; TRT with the magic parameter Lambda = 3/16 reproduces the
parabola exactly (up to float round-off) at any resolution.

Output: results/validation/lbm_poiseuille/{summary.json, poiseuille.png}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.lbm import LBMSimulation, LBMUnits  # noqa: E402

OUT = ROOT / "results" / "validation" / "lbm_poiseuille"


def run(collision, N, tau, threads):
    nu_lat = (tau - 0.5) / 3.0
    dx = 1.0 / N
    nu = 1e-3
    dt = nu_lat * dx * dx / nu
    u_max_lat = 0.02 * 16 / N  # keeps the Mach number small; in diffusive scaling u_lat ~ 1/N
    gl = 8.0 * nu_lat * u_max_lat / N**2
    units = LBMUnits(dx=dx, dt=dt, nu=nu, rho=1.0, gravity=np.array([gl * dx / dt**2, 0.0, 0.0]), u_char=1.0)
    sim = LBMSimulation((0, 0, 0), (2 * dx, 1.0, 2 * dx), units=units, smagorinsky=0.0, collision=collision,
                        free_surface=False, periodic=(True, False, True), num_threads=threads)
    sim.set_fluid(phi=np.ones(sim.shape), hydrostatic=False)
    steps = int(10 * N * N / nu_lat)  # ~ 10 viscous times H^2 / nu
    t0 = time.time()
    sim.step(steps)
    wall = time.time() - t0
    ux = sim.velocity_lattice[0, :, 0, 0].astype(np.float64)
    y = np.arange(N) + 0.5
    ua = gl / (2 * nu_lat) * y * (N - y)
    err = float(np.sqrt(np.sum((ux - ua) ** 2) / np.sum(ua**2)))
    return {"collision": collision, "N": N, "tau": tau, "steps": steps, "l2_rel_error": err, "wall_s": wall,
            "y": (y / N).tolist(), "u_sim": (ux / ua.max()).tolist(), "u_exact": (ua / ua.max()).tolist()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--tau", type=float, nargs="+", default=[0.6, 0.8, 1.2])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = []
    for collision in ("bgk", "trt"):
        for tau in args.tau:
            for N in args.N:
                r = run(collision, N, tau, args.threads)
                runs.append(r)
                print(f"{collision} tau = {tau}: N = {N:3d}  L2 rel error = {r['l2_rel_error']:.3e}  ({r['wall_s']:.1f} s)", flush=True)
    orders = {}
    for collision in ("bgk", "trt"):
        for tau in args.tau:
            e = np.array([r["l2_rel_error"] for r in runs if r["collision"] == collision and r["tau"] == tau])
            n = np.array([r["N"] for r in runs if r["collision"] == collision and r["tau"] == tau])
            orders[f"{collision}_tau{tau}"] = {
                "pairwise_order": (np.log(e[:-1] / e[1:]) / np.log(n[1:] / n[:-1])).tolist(),
                "fit_order": float(-np.polyfit(np.log(n), np.log(e), 1)[0]),
                "errors": e.tolist(),
            }
            print(f"{collision} tau = {tau}: observed order {orders[f'{collision}_tau{tau}']['fit_order']:.2f}", flush=True)
    (args.out / "summary.json").write_text(json.dumps({"orders": orders, "runs": runs}, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    colors = {0.6: "#00AA00", 0.8: "#0000FF", 1.2: "#AA00AA"}
    for key, o in orders.items():
        coll, tau = key.split("_tau")
        tau = float(tau)
        ax[0].loglog(args.N, o["errors"], "o-" if coll == "bgk" else "s--", color=colors.get(tau, "#00AAAA"),
                     label=f"{coll.upper()} tau = {tau:g}")
    n = np.array(args.N, dtype=float)
    ax[0].loglog(n, 0.5 * (n / n[0]) ** -2 * orders[f"bgk_tau{args.tau[-1]}"]["errors"][0] * 2, ":", color="k", label="slope -2")
    ax[0].set_xlabel("cells across the channel N")
    ax[0].set_ylabel("relative L2 error")
    ax[0].legend(frameon=False, fontsize=7)
    r = [x for x in runs if x["collision"] == "bgk" and x["N"] == args.N[0] and x["tau"] == args.tau[-1]][0]
    yy = np.linspace(0, 1, 100)
    ax[1].plot(yy, 4 * yy * (1 - yy), color="k", label="analytic")
    ax[1].plot(r["y"], r["u_sim"], "o", color="#FF0000", label=f"BGK tau = {r['tau']:g}, N = {r['N']}")
    r2 = [x for x in runs if x["collision"] == "trt" and x["N"] == args.N[0] and x["tau"] == args.tau[-1]][0]
    ax[1].plot(r2["y"], r2["u_sim"], "x", color="#0000FF", label=f"TRT tau = {r2['tau']:g}, N = {r2['N']}")
    ax[1].set_xlabel("y / H")
    ax[1].set_ylabel("u / u_max (analytic)")
    ax[1].legend(frameon=False, fontsize=7)
    for a in ax:
        for s in a.spines.values():
            s.set_color("0.6")
    fig.tight_layout()
    fig.savefig(args.out / "poiseuille.png", dpi=150)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
