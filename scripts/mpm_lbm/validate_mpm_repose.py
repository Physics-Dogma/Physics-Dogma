"""Angle of repose of a poured granular pile with the native MPM engine vs the set friction angle.

Sand is poured slowly from a spout that rises with the pile onto a rough (sticky) floor; after
the pour the pile settles and the slope of its flank is fitted (cone fit of the surface between 20 % and 80 %
of the pile height, :func:`src.mpm.analysis.heap_shape`; the flat top where the stream lands and the
thin toe are left out; the earlier fit over 25 % to 75 % of the base radius, which includes the flat
top, is kept as ``repose_angle_radial_fit_deg``). For a cohesionless Mohr-Coulomb
material the angle of repose equals the friction angle; the Drucker-Prager cone of the engine
equals Mohr-Coulomb only in one stress state (see ``GranularMaterial.dp_fit``), so the measured
angle tells which effective friction angle the model produces in a conical pile.

Cases: the product of ``--materials``, ``--dp-fits``, ``--E-scales`` (Young's modulus / preset) and
``--phis`` (friction angle override; default the preset's). ``--backend warp`` runs on the GPU.

    python scripts/mpm_lbm/validate_mpm_repose.py --backend warp                      # sand and gravel presets
    python scripts/mpm_lbm/validate_mpm_repose.py --backend warp --materials sand --dx 0.0015 --E-scales 1 0.142857

Output: results/validation/mpm_repose/{summary.json, repose.png} (``--out``).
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

from src.mpm import PRESETS, MPMSimulation  # noqa: E402
from src.mpm.analysis import heap_shape  # noqa: E402

OUT = ROOT / "results" / "validation" / "mpm_repose"


def surface_profile(x, dx, center):
    r = np.hypot(x[:, 0] - center[0], x[:, 1] - center[1])
    nb = int(np.ceil(r.max() / dx)) + 1
    idx = (r / dx).astype(int)
    top = np.full(nb, np.nan)
    for b in range(nb):
        z = x[idx == b, 2]
        if len(z) >= 3:
            top[b] = np.percentile(z, 95)
    rc = (np.arange(nb) + 0.5) * dx
    return rc, top


def run_case(name, mat, dx, volume, pour_time, settle_time, threads, log, backend=None, v_in=0.3, seed=0):
    tanp = np.tan(np.radians(mat.friction_angle))
    R_guess = (3 * volume / (np.pi * 0.8 * tanp)) ** (1 / 3)
    L = 1.5 * R_guess + 4 * dx
    H = 1.6 * R_guess * tanp + 0.03
    sim = MPMSimulation((-L, -L, 0.0), (L, L, H), dx, num_threads=threads, cfl=0.3, backend=backend)
    sim.set_wall("-z", "sticky", 0.0)
    mid = sim.add_material(mat)
    hp = dx / 2  # particle spacing
    t_emit = hp / v_in
    n_emit = int(round(pour_time / t_emit))
    q = volume / n_emit  # volume per emitted layer
    r_s = np.sqrt(q / hp / np.pi)
    g = np.arange(-r_s, r_s + 1e-12, hp)
    X, Y = np.meshgrid(g, g, indexing="ij")
    disk = np.stack([X.ravel(), Y.ravel()], 1)
    disk = disk[np.hypot(disk[:, 0], disk[:, 1]) <= r_s]
    rng = np.random.default_rng(seed)
    t0 = time.time()
    top = 0.0
    for k in range(n_emit):
        z_s = top + 0.012
        pts = np.column_stack([disk + rng.uniform(-0.2, 0.2, disk.shape) * hp, np.full(len(disk), z_s)])
        sim.add_particles(pts, mid, volumes=hp**3, velocities=np.tile([0.0, 0.0, -v_in], (len(pts), 1)))
        sim.advance(t_emit)
        if k % 20 == 0:
            x = sim.positions
            near = np.hypot(x[:, 0], x[:, 1]) < 2 * dx
            slow = np.linalg.norm(sim.velocities, axis=1) < 0.05
            sel = near & slow
            top = float(x[sel, 2].max()) if sel.any() else top
    while sim.time < pour_time + settle_time:
        sim.advance(0.01)
    wall = time.time() - t0
    x = np.array(sim.positions, dtype=np.float64)
    rc, h = surface_profile(x, dx, (0.0, 0.0))
    ok = np.isfinite(h) & (h > 1.5 * dx)
    R_base = rc[ok].max() if ok.any() else np.nan
    fit = ok & (rc > 0.25 * R_base) & (rc < 0.75 * R_base)
    slope = np.polyfit(rc[fit], h[fit], 1)[0]
    angle_radial = float(np.degrees(np.arctan(-slope)))
    shape = heap_shape(x, dx)
    angle = shape["angle_deg"]
    res = {
        "name": name,
        "friction_angle": mat.friction_angle,
        "dp_fit": mat.dp_fit,
        "E": mat.E,
        "backend": sim.backend,
        "dx": dx,
        "volume": volume,
        "particles": sim.num_particles,
        "steps": sim.steps,
        "wall_time_s": wall,
        "pile_height": float(np.nanmax(h)),
        "base_radius": float(R_base),
        "repose_angle_deg": angle,
        "deviation_deg": angle - mat.friction_angle,
        "repose_angle_radial_fit_deg": angle_radial,
        "repose_simple_deg": shape["angle_simple_deg"],
        "repose_gradient_deg": shape["angle_gradient_deg"],
        "cone_radius": shape["radius"],
        "cone_fit_h0": shape["fit_h0"],
        "cone_height": shape["height"],
        "final_ke": sim.kinetic_energy(),
        "profile_r": rc.tolist(),
        "profile_h": np.nan_to_num(h).tolist(),
    }
    log(
        f"{name}: phi = {mat.friction_angle:.1f} deg ({mat.dp_fit}), E {mat.E:.3g} Pa, dx {dx * 1e3:g} mm: "
        f"repose = {angle:.1f} deg ({angle - mat.friction_angle:+.1f}; local slope {shape['angle_gradient_deg']:.1f}, "
        f"radial fit {angle_radial:.1f}), height {res['pile_height'] * 1e3:.1f} mm, base radius {R_base * 1e3:.1f} mm, "
        f"N = {sim.num_particles}, steps = {sim.steps}, wall = {wall:.0f} s"
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dx", type=float, default=2e-3, help="grid spacing of the sand cases [m]")
    ap.add_argument("--dx-gravel", type=float, default=None, help="grid spacing of the gravel cases (default max(dx, 2.5 mm))")
    ap.add_argument("--volume", type=float, default=40e-6, help="poured volume [m^3]")
    ap.add_argument("--pour-time", type=float, default=1.5)
    ap.add_argument("--settle-time", type=float, default=0.5)
    ap.add_argument("--v-in", type=float, default=0.3, help="speed of the poured stream at the spout [m/s]")
    ap.add_argument("--materials", nargs="+", default=["sand", "gravel"], choices=sorted(PRESETS))
    ap.add_argument("--dp-fits", nargs="+", default=["compression"], choices=["compression", "plane_strain", "inscribed"])
    ap.add_argument("--E-scales", type=float, nargs="+", default=[1.0], help="Young's modulus / preset")
    ap.add_argument("--phis", type=float, nargs="+", default=None, help="friction angles [deg] (default the preset's)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="seeds of the jitter of the poured particles")
    ap.add_argument("--backend", default=None, choices=["auto", "warp", "taichi", "cpu"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(s, flush=True)

    results = []
    for mname in args.materials:
        base = PRESETS[mname]
        dx = args.dx if mname != "gravel" else (args.dx_gravel or max(args.dx, base.recommended_dx))
        for fit in args.dp_fits:
            for es in args.E_scales:
                for phi in (args.phis or [base.friction_angle]):
                    for seed in args.seeds:
                        mat = base.with_(dp_fit=fit, E=base.E * es, friction_angle=phi)
                        name = f"{mname} {phi:g} deg ({fit}, E x{es:.3g})" + (f" seed {seed}" if len(args.seeds) > 1 else "")
                        results.append(run_case(name, mat, dx, args.volume, args.pour_time, args.settle_time, args.threads,
                                                log, backend=args.backend, v_in=args.v_in, seed=seed))
    (args.out / "summary.json").write_text(json.dumps({"cases": results, "setup": vars(args) | {"out": str(args.out)}}, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, len(results), figsize=(3.6 * len(results), 3.2), sharey=True, squeeze=False)
    ax = ax[0]
    for a, r in zip(ax, results):
        rc = np.array(r["profile_r"]) * 1e3
        h = np.array(r["profile_h"]) * 1e3
        a.plot(rc, h, color="#0000FF", label=f"MPM: {r['repose_angle_deg']:.1f} deg")
        # fitted cone over the flank (20 % to 80 % of the height) and the set friction angle through its middle
        H, h0, ta = r["cone_height"] * 1e3, r["cone_fit_h0"] * 1e3, np.tan(np.radians(r["repose_angle_deg"]))
        rr = np.linspace((h0 - 0.8 * H) / ta, (h0 - 0.2 * H) / ta, 10)
        a.plot(rr, h0 - rr * ta, "--", color="#0000FF", lw=1)
        rm = (h0 - 0.5 * H) / ta
        a.plot(rr, 0.5 * H - (rr - rm) * np.tan(np.radians(r["friction_angle"])), "--", color="k",
               label=f"phi = {r['friction_angle']:.0f} deg")
        a.set_title(r["name"], fontsize=9)
        a.set_xlabel("r [mm]")
        a.set_aspect("equal")
        a.legend(frameon=False, fontsize=8)
        for s in a.spines.values():
            s.set_color("0.6")
    ax[0].set_ylabel("surface height [mm]")
    fig.tight_layout()
    fig.savefig(args.out / "repose.png", dpi=150)
    log(f"wrote {args.out / 'summary.json'} and repose.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
