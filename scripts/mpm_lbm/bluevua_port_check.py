#!/usr/bin/env python
"""Negative interface mass next to the ports of the bluevua purifier example (tank sink, carafe source).

Runs ``examples/b_bluevua/bluevua.py`` physics unchanged (same ``make_sim``, same arguments as the paper run
``fill_3mm_dyn1116``: ``--dx 0.003 --arm dynamic``) without states or video, and after every ``--every`` control steps
reads both lattices back and records, per lattice (volumes in mL, lattice mass x dx^3):

* ``neg``: sum over interface cells of min(mass, 0); ``neg_nb``: the same over interface cells next to a port cell
  (D3Q19 neighbour); ``min_mass``: the most negative interface cell mass (lattice units, a full cell holds rho ~ 1) and
  ``min_mass_nb`` next to a port; ``n_neg``: number of interface cells with mass < 0;
* ``exc``: sum over interface cells of max(mass - rho, 0) (overfull cells, clamped away by the fill fraction);
* ``dens``: sum over liquid cells of (rho - 1) (compression: the fill fraction counts a liquid cell as 1);
* ``V_phi``: sum of the fill fraction (the clamped [0, 1] field the example sums), ``V_mass``: liquid cells' rho plus
  interface cells' mass (the engine's lattice mass), ``V_mass_pos``: the same with negative interface mass set to 0;
* port neighbour cells by flag (liquid / interface / gas counts).

The example's own log (``V_carafe`` = fill fraction sum + droplets, ``Q_src`` ...) is saved too.

    python scripts/mpm_lbm/bluevua_port_check.py --out results/studies/lbm_port_check/run_3mm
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
sys.path.insert(0, str(ROOT / "examples" / "b_bluevua"))
sys.path.insert(0, str(ROOT / "examples"))

import bluevua  # noqa: E402

FL, IF, GS, PT = 1, 2, 4, 128
# D3Q19 velocities
C = [(0, 0, 0)] + [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                   (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 0, 1), (-1, 0, -1),
                   (1, 0, -1), (-1, 0, 1), (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1)]


def port_neighbours(raw_flags: np.ndarray) -> np.ndarray:
    """Interior mask (z, y, x order, ghosts cut) of the cells with a port cell among their D3Q19 neighbours."""
    pt = (raw_flags & PT) != 0
    nb = np.zeros_like(pt)
    for cx, cy, cz in C[1:]:
        nb |= np.roll(pt, (cz, cy, cx), axis=(0, 1, 2))
    return nb[1:-1, 1:-1, 1:-1]


def measure(lat, dx3_ml: float, cache: dict, key: str) -> dict:
    s = lat._s
    rawf = np.asarray(s.flags())
    if cache.get(key + "_id") is not id(lat):
        cache[key + "_id"] = id(lat)
        cache[key + "_nb"] = port_neighbours(rawf)
        cache[key + "_shape"] = rawf.shape
    nb = cache[key + "_nb"]
    f = rawf[1:-1, 1:-1, 1:-1]
    m = np.asarray(s.mass(), np.float64)[1:-1, 1:-1, 1:-1]
    r = np.asarray(s.rho(), np.float64)[1:-1, 1:-1, 1:-1]
    ph = np.asarray(s.phi(), np.float64)[1:-1, 1:-1, 1:-1]
    fl = (f & FL) != 0
    it = (f & IF) != 0
    mi = np.where(it, m, 0.0)
    neg = np.minimum(mi, 0.0)
    out = {
        "neg": float(neg.sum()) * dx3_ml,
        "neg_nb": float(neg[nb].sum()) * dx3_ml,
        "min_mass": float(mi[it].min()) if it.any() else 0.0,
        "min_mass_nb": float(mi[it & nb].min()) if (it & nb).any() else 0.0,
        "n_neg": int(np.count_nonzero(it & (m < 0))),
        "n_neg_nb": int(np.count_nonzero(it & nb & (m < 0))),
        "exc": float(np.where(it, np.maximum(m - r, 0.0), 0.0).sum()) * dx3_ml,
        "dens": float(np.where(fl, r - 1.0, 0.0).sum()) * dx3_ml,
        "V_phi": float(ph.sum()) * dx3_ml,
        "V_mass": float(np.where(fl, r, 0.0).sum() + mi.sum()) * dx3_ml,
        "V_mass_pos": float(np.where(fl, r, 0.0).sum() + np.maximum(mi, 0.0).sum()) * dx3_ml,
        "nb_fl": int(np.count_nonzero(nb & fl)), "nb_if": int(np.count_nonzero(nb & it)),
        "nb_gs": int(np.count_nonzero(nb & ((f & GS) != 0))),
        "total_ml": lat.total_mass() / lat.units.rho * 1e6,
        "port_ml": float(lat.port_volume[0]) * 1e6,
    }
    if out["n_neg"]:
        k = np.unravel_index(np.argmin(np.where(it, m, np.inf)), m.shape)
        out["min_at_zyx"] = [int(v) for v in k]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dx", type=float, default=0.003)
    p.add_argument("--arm", default="dynamic")
    p.add_argument("--every", type=int, default=1, help="diagnostic every this many control steps")
    p.add_argument("--t-max", type=float, default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bargs = bluevua.build_parser().parse_args(["--dx", str(a.dx), "--arm", a.arm])
    sim = bluevua.make_sim(bargs)
    t_max = a.t_max or sim.expected_end() + 5.0
    dxt3 = sim.settings.dx_tank ** 3 * 1e6
    cache: dict = {}
    rows = []
    t0 = time.perf_counter()
    wall_diag = 0.0
    k = 0
    with open(out / "progress.txt", "w") as prog:
        while not sim.done and sim.t < t_max:
            sim.step()
            k += 1
            if k % a.every == 0 or sim.done:
                tw = time.perf_counter()
                row = {"t": sim.t, "phase": sim.phase, "nz_carafe": int(sim.carafe.shape[2])}
                for key, lat, d3 in (("tank", sim.tank, dxt3), ("carafe", sim.carafe, sim.settings.dx ** 3 * 1e6)):
                    for kk, v in measure(lat, d3, cache, key).items():
                        row[f"{key}_{kk}"] = v
                row["carafe_src_ml"] = sim.src_volume * 1e6
                row["V_carafe_log_ml"] = sim.log["V_carafe"][-1] * 1e6
                rows.append(row)
                wall_diag += time.perf_counter() - tw
                if k % 240 == 0:
                    prog.write(f"t {sim.t:7.2f} wall {time.perf_counter() - t0:7.1f}  tank neg {row['tank_neg']:.4f} min {row['tank_min_mass']:.3f}  "
                               f"carafe neg {row['carafe_neg']:.4f} min {row['carafe_min_mass']:.3f} nb(fl/if/gs) {row['carafe_nb_fl']}/"
                               f"{row['carafe_nb_if']}/{row['carafe_nb_gs']}  V {row['V_carafe_log_ml']:.1f} src {row['carafe_src_ml']:.1f}\n")
                    prog.flush()
    wall = time.perf_counter() - t0
    keys = [k_ for k_ in rows[0] if k_ not in ("phase", "tank_min_at_zyx", "carafe_min_at_zyx")]
    np.savez_compressed(out / "diag.npz", **{k_: np.array([r.get(k_, np.nan) for r in rows]) for k_ in keys},
                        phase=np.array([r["phase"] for r in rows]))
    np.savez_compressed(out / "log.npz", **{k_: np.asarray(v) for k_, v in sim.log.items() if k_ != "phase"})
    mins = [(r["t"], r.get("carafe_min_at_zyx"), r.get("tank_min_at_zyx")) for r in rows]
    meta = {"argv": sys.argv[1:], "bluevua_args": vars(bargs), "sim_t": sim.t, "wall_s": wall, "wall_diag_s": wall_diag,
            "rebuilds": sim.rebuilds, "describe": sim.describe(), "min_locations_every_240": mins[::max(1, 240 // a.every)]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"done: sim {sim.t:.2f} s, wall {wall:.1f} s (diagnostics {wall_diag:.1f} s) -> {out}")


if __name__ == "__main__":
    main()
