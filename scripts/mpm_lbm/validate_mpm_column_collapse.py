"""Planar granular column collapse with the native MPM engine vs the Lube et al. (2005) scaling.

A column of sand of initial length ``d_i`` (along the channel) and height ``h_i = a d_i`` rests
against the back wall ``x = 0`` and is released at t = 0 (instant gate removal). The channel is
quasi-2D: a few cells thick in y between frictionless side walls; Coulomb floor.

Reference (planar collapses between walls, Lube, Huppert, Sparks & Freundt, Phys. Rev. E 72,
041301, 2005, as quoted by Szewc 2016, arXiv:1602.07881, eq. 24)::

    (L_inf - d_i) / d_i = 1.2 a           for a < 2.3
                        = 1.9 a^(2/3)     for a >= 2.3

Final height: for small a the top of the column is not reached by the failure surface and stays
at h_i (h_inf / d_i = a; regime boundary a ~ 1.8 in Lube et al. 2005); for a > 2 Balmforth &
Kerswell (J. Fluid Mech. 538, 2005) find h_i / h_inf ~ a^0.6 (wide channels) to a^0.5 (narrow
slots) with a material-dependent prefactor, i.e. h_inf / d_i ~ a^0.4 .. a^0.5. Only the exponent
is compared for the final height.

Output: results/validation/mpm_column_collapse/{summary.json, collapse.png}.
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

from src.mpm import MPMSimulation, SAND  # noqa: E402

OUT = ROOT / "results" / "validation" / "mpm_column_collapse"


def lube2005_runout(a):
    a = np.asarray(a, dtype=float)
    return np.where(a < 2.3, 1.2 * a, 1.9 * a ** (2.0 / 3.0))


def deposit_profile(x, m, dx, width, rho, xmax):
    """Mass-based deposit thickness per x column of width dx."""
    nb = int(np.ceil(xmax / dx)) + 2
    idx = np.clip((x / dx).astype(int), 0, nb - 1)
    mass = np.bincount(idx, weights=m, minlength=nb)
    thick = mass / (rho * dx * width)
    xc = (np.arange(nb) + 0.5) * dx
    return xc, thick


def run_case(a, di, dx, floor_mu, threads, t_max, log, mat=SAND, backend=None, jitter=1.0, seed=0, integrator="explicit",
             cfl=0.3, max_dt=1e-3, implicit_options=None):
    hi_col = a * di
    runout_guess = (1.0 + 1.3 * float(lube2005_runout(a))) * di
    L = max(runout_guess, 2.5 * di) + 4 * dx
    W = 4 * dx
    H = hi_col + 4 * dx
    sim = MPMSimulation((0.0, 0.0, 0.0), (L, W, H), dx, num_threads=threads, cfl=cfl, max_dt=max_dt, backend=backend,
                        integrator=integrator, implicit_options=implicit_options)
    sim.set_wall("-z", "separate", floor_mu)
    for f in ("-y", "+y"):
        sim.set_wall(f, "separate", 0.0)
    sim.set_wall("-x", "separate", 0.0)
    sim.set_wall("+x", "separate", 0.0)
    sim.set_wall("+z", "separate", 0.0)
    mid = sim.add_material(mat)
    sim.add_block((0.0, 0.0, 0.0), (di, W, hi_col), mid, ppc=2, jitter=jitter, seed=seed)
    m = np.array(sim.masses, dtype=np.float64)
    E0 = float(np.sum(m * 9.81 * sim.positions[:, 2]))
    t_settle = 2.0 * np.sqrt(2 * hi_col / 9.81)
    t0 = time.time()
    frame = 0.01
    hist = []
    while sim.time < t_max:
        sim.advance(frame)
        ke = sim.kinetic_energy()
        hist.append((sim.time, ke))
        if sim.time > t_settle and ke < 1e-5 * E0:
            break
    wall = time.time() - t0
    x = np.array(sim.positions, dtype=np.float64)
    xc, thick = deposit_profile(x[:, 0], m, dx, W, mat.density, L)
    # runout: last column (contiguous from the wall) with a deposit thicker than half a cell
    ok = thick >= 0.5 * dx
    last = 0
    while last + 1 < len(ok) and ok[last + 1]:
        last += 1
    L_inf = xc[last] + 0.5 * dx
    h_inf = float(thick.max())
    res = {
        "a": a,
        "d_i": di,
        "h_i": hi_col,
        "dx": dx,
        "particles": sim.num_particles,
        "steps": sim.steps,
        "t_end": sim.time,
        "wall_time_s": wall,
        "L_inf": float(L_inf),
        "runout_norm": float((L_inf - di) / di),
        "runout_lube2005": float(lube2005_runout(a)),
        "h_inf": h_inf,
        "h_inf_norm": h_inf / di,
        "x_front_max_particle": float(x[:, 0].max()),
        "final_ke_over_E0": hist[-1][1] / E0,
        "profile_x": xc[: last + 3].tolist(),
        "profile_h": thick[: last + 3].tolist(),
    }
    res["runout_dev_rel"] = (res["runout_norm"] - res["runout_lube2005"]) / res["runout_lube2005"]
    log(
        f"a={a:4.2f}: (L-d)/d = {res['runout_norm']:.3f} vs Lube {res['runout_lube2005']:.3f} "
        f"({100 * res['runout_dev_rel']:+.1f} %), h_inf/d = {res['h_inf_norm']:.3f}, N = {sim.num_particles}, "
        f"steps = {sim.steps}, t = {sim.time:.2f} s, wall = {wall:.0f} s"
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aspects", type=float, nargs="+", default=[0.5, 1.0, 2.0, 3.0, 5.0, 7.0])
    ap.add_argument("--di", type=float, default=0.03, help="initial column length [m]")
    ap.add_argument("--dx", type=float, default=2e-3)
    ap.add_argument("--floor-mu", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--t-max", type=float, default=2.5)
    ap.add_argument("--dp-fit", default="compression", choices=["compression", "plane_strain", "inscribed"],
                    help="Drucker-Prager / Mohr-Coulomb matching of the sand preset (default: Klar et al.)")
    ap.add_argument("--backend", default=None, choices=["auto", "warp", "taichi", "cpu"])
    ap.add_argument("--jitter", type=float, default=1.0,
                    help="particle seeding: random offset in the sub-cell (1: anywhere, the add_block default; 0: lattice)")
    ap.add_argument("--out", type=Path, default=None, help="default results/validation/mpm_column_collapse/<dp-fit>")
    args = ap.parse_args()
    mat = SAND.with_(dp_fit=args.dp_fit)
    if args.out is None:
        args.out = OUT / args.dp_fit
    args.out.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(s, flush=True)

    log(f"sand preset: E = {mat.E:.3g} Pa, nu = {mat.nu}, rho = {mat.density}, phi = {mat.friction_angle} deg, "
        f"cone fit {mat.dp_fit}; floor mu = {args.floor_mu}, d_i = {args.di} m, dx = {args.dx} m")
    cases = [run_case(a, args.di, args.dx, args.floor_mu, args.threads, args.t_max, log, mat, backend=args.backend,
                      jitter=args.jitter) for a in args.aspects]

    a = np.array([c["a"] for c in cases])
    r = np.array([c["runout_norm"] for c in cases])
    h = np.array([c["h_inf_norm"] for c in cases])
    big = a >= 2.0
    h_exp = float(np.polyfit(np.log(a[big]), np.log(h[big]), 1)[0]) if big.sum() >= 2 else float("nan")
    r_big = a >= 2.3
    r_exp = float(np.polyfit(np.log(a[r_big]), np.log(r[r_big]), 1)[0]) if r_big.sum() >= 2 else float("nan")
    small = a < 1.8
    summary = {
        "setup": {
            "material": mat.as_dict(),
            "floor_friction": args.floor_mu,
            "side_walls": "frictionless",
            "d_i": args.di,
            "dx": args.dx,
            "particles_per_cell": 8,
            "seeding_jitter": args.jitter,
            "backend": args.backend,
            "reference": "Lube et al. 2005 PRE 72 041301: (L-d)/d = 1.2 a (a<2.3), 1.9 a^(2/3) (a>=2.3)",
        },
        "cases": cases,
        "runout_mean_abs_dev_rel": float(np.mean(np.abs([c["runout_dev_rel"] for c in cases]))),
        "runout_exponent_a>=2.3": r_exp,
        "runout_exponent_lube2005": 2.0 / 3.0,
        "h_inf_exponent_a>=2": h_exp,
        "h_inf_exponent_reference": "0.4 (Balmforth & Kerswell wide channel) to 0.5 (narrow slot)",
        "h_inf_over_h_i_small_a": [float(h[i] / a[i]) for i in np.where(small)[0]],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(f"runout: mean |dev| = {100 * summary['runout_mean_abs_dev_rel']:.1f} %, exponent (a>=2.3) = {r_exp:.3f} (Lube 0.667)")
    log(f"final height exponent (a>=2) = {h_exp:.3f} (reference 0.4 to 0.5); h_inf/h_i for a<1.8: {summary['h_inf_over_h_i_small_a']}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    aa = np.linspace(0.3, max(a) * 1.1, 200)
    ax[0].plot(aa, lube2005_runout(aa), color="k", lw=1.5, label="Lube et al. 2005")
    ax[0].plot(a, r, "o", color="#0000FF", label="MPM (this work)")
    ax[0].set_xlabel("aspect ratio a = h_i / d_i")
    ax[0].set_ylabel("(L_inf - d_i) / d_i")
    ax[0].legend(frameon=False)
    ax[1].loglog(a, h, "o", color="#0000FF", label="MPM (this work)")
    ax[1].loglog(aa[aa < 1.8], aa[aa < 1.8], color="k", lw=1.5, label="h_inf = h_i")
    if big.sum() >= 2:
        c0 = h[big][0] / a[big][0] ** 0.4
        ab = aa[aa >= 2]
        ax[1].loglog(ab, c0 * ab**0.4, "--", color="k", lw=1, label="slope 0.4")
        ax[1].loglog(ab, c0 * (ab / ab[0]) ** 0.5 * ab[0] ** 0.4, ":", color="k", lw=1, label="slope 0.5")
    ax[1].set_xlabel("a")
    ax[1].set_ylabel("h_inf / d_i")
    ax[1].legend(frameon=False, fontsize=8)
    for c in cases:
        ax[2].plot(np.array(c["profile_x"]) / c["d_i"], np.array(c["profile_h"]) / c["d_i"], label=f"a = {c['a']:g}")
    ax[2].set_xlabel("x / d_i")
    ax[2].set_ylabel("deposit thickness / d_i")
    ax[2].legend(frameon=False, fontsize=8)
    for axi in ax:
        for s in axi.spines.values():
            s.set_color("0.6")
    fig.tight_layout()
    fig.savefig(args.out / "collapse.png", dpi=150)
    log(f"wrote {args.out / 'summary.json'} and collapse.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
