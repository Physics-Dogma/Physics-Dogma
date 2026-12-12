"""Ports next to interface cells: the small Torricelli rig of attempts 6 and 7 (results/studies/torricelli/notes.md)
with a sink port in the catch box, before and after the port fix (results/studies/lbm_port_fix/notes.md).

Rig: ``Rig`` of ``results/studies/torricelli/superseded/validate_lbm_torricelli_small_rig.py`` (tank 30 x 30 mm on a
9 mm block, plate with a 6 mm square orifice, catch box with a 3 mm pool, source port in the tank wall with the
refill controller), d/dx = 8 (dx = 0.75 mm), plus one of these catch box ports:

* ``endwall``: closed orifice, the catch box end wall (x = Lx) from the floor to 21 mm draws at 0.89 m/s
  (attempt 6: the 3 mm pool is drawn through interface cells next to the port).
* ``floor``: open orifice, h = 4 cm, a sink in the catch box floor (the last 15 mm of the box, whole width) with a
  P controller holding the catch liquid at its start value (attempt 7).
* ``floor0``: as ``floor`` with the floor port at zero velocity all the time (attempt 7, "sink velocity zero").
* ``floor0_pool10``: as ``floor0`` with a 10 mm pool (attempt 7, "10 mm deep pool over the sink").
* ``noport``: open orifice, h = 4 cm, no catch box port (the reference level of negative interface mass).

Every ``--sample`` seconds: the sum of negative interface mass (whole lattice and the cells one link from a catch box
port), the most negative cell mass, the catch box liquid, the port volumes and the bookkeeping (lattice liquid -
liquid at the start - port volumes). Output: ``<out>/<case>_<backend>.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.lbm import INTERFACE  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "small_rig", ROOT / "results/studies/torricelli/superseded/validate_lbm_torricelli_small_rig.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

RHO = 1000.0


def build(case, backend, dx):
    if case == "floor0_pool10":
        R.POOL = 10.0e-3
    closed = case == "endwall"
    rig = R.Rig(dx, 0.04, 0.1, backend, closed=closed)
    sim = rig.sim
    nx, ny, nz = sim.shape
    Lx = nx * dx
    src = ((-dx, 0.0, R.PORT_Z0), (0.0, R.W, R.Z_O + rig.h - R.PORT_GAP), (max(rig.q_ff, 1e-6), 0.0, 0.0))
    ports = [src]
    v_sink = 0.0
    if case == "endwall":
        ports.append(((Lx, 0.0, 0.0), (Lx + dx, R.W, 21.0e-3), (0.89, 0.0, 0.0)))
        v_sink = 0.89
    elif case.startswith("floor"):
        ports.append(((Lx - 15.0e-3, 0.0, -dx), (Lx, R.W, 0.0), (0.0, 0.0, -1e-6)))
    counts = sim.set_ports(ports)
    rig.A_in = counts[0] * dx * dx
    rig.v_in = rig.q_ff / rig.A_in
    rig.A_sink = counts[1] * dx * dx if len(counts) > 1 else 0.0
    rig.v_sink = v_sink
    rig.nports = len(ports)
    rig.case_endwall = case == "endwall"
    _apply(rig)
    # cells one link away from a catch box port (padded engine order z, y, x)
    rig.pmask = None
    if len(ports) > 1:
        fl = np.asarray(sim._s.flags())
        ids = np.full(fl.shape, -1, np.int16)
        axes = [sim.lo[a] + dx * (np.arange(sim.shape[a] + 2) - 0.5) for a in range(3)]
        blo, bhi = ports[1][0], ports[1][1]
        m = [(axes[a] >= blo[a]) & (axes[a] <= bhi[a]) for a in range(3)]
        isp = m[2][:, None, None] & m[1][None, :, None] & m[0][None, None, :]
        near = np.zeros_like(isp)
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dxx in (-1, 0, 1):
                    if abs(dz) + abs(dy) + abs(dxx) in (1, 2):
                        near |= np.roll(isp, (dz, dy, dxx), axis=(0, 1, 2))
        rig.pmask = near[1:-1, 1:-1, 1:-1] & ~isp[1:-1, 1:-1, 1:-1]
    return rig


def _apply(rig):
    v = [(rig.v_in, 0.0, 0.0)]
    if rig.nports > 1:
        if rig.A_sink and rig.v_sink and rig.case_endwall:
            v.append((rig.v_sink, 0.0, 0.0))
        else:
            v.append((0.0, 0.0, -rig.v_sink))
    rig.sim.set_port_velocity(v)


def measure(rig, M0):
    sim = rig.sim
    s = sim._s
    fl = np.asarray(s.flags())[1:-1, 1:-1, 1:-1]
    ms = np.asarray(s.mass())[1:-1, 1:-1, 1:-1].astype(np.float64)
    rho = np.asarray(s.rho())[1:-1, 1:-1, 1:-1].astype(np.float64)
    itf = (fl & INTERFACE) != 0
    liq = (fl & 1) != 0
    neg = itf & (ms < 0)
    sc = rig.dx**3 * 1e6  # lattice mass -> mL
    pv = sim.port_volume * 1e6
    M = sim.total_mass() / RHO * 1e6
    cat = np.s_[:, :, rig.ie:]
    Mc = (np.where(liq[cat], rho[cat], 0.0) + np.where(itf[cat], ms[cat], 0.0)).sum() * sc
    r = {"t": sim.time, "M_neg_mL": float(ms[neg].sum()) * sc, "min_cell": float(ms[itf].min()) if itf.any() else 0.0,
         "M_catch_mL": float(Mc), "V_ports_mL": [float(x) for x in pv], "M_total_mL": M,
         "balance_mL": M - M0 - float(pv.sum())}
    if rig.pmask is not None:
        pn = neg & rig.pmask
        r["M_neg_port_mL"] = float(ms[pn].sum()) * sc
        r["n_if_port"] = int((itf & rig.pmask).sum())
        r["min_cell_port"] = float(ms[itf & rig.pmask].min()) if (itf & rig.pmask).any() else 0.0
    return r


def run(case, backend, dx, t_end, sample, out):
    rig = build(case, backend, dx)
    sim = rig.sim
    M0 = sim.total_mass() / RHO * 1e6
    q_jet = 0.0 if case == "endwall" else R.CD_FF * R.A_ORIF * math.sqrt(2 * R.G * 0.04)
    rows = []
    r = measure(rig, M0)
    rows.append(r)
    Mc0 = r["M_catch_mL"]
    t0 = time.perf_counter()
    while sim.time < t_end - 0.5 * sample:
        sim.advance(sample)
        r = measure(rig, M0)
        rows.append(r)
        # tank refill controller (tank port, keeps the head), as Rig.control
        if case != "endwall":
            fl = sim.flags
            mf = np.asarray(sim._s.mass())[1:-1, 1:-1, 1:-1].transpose(2, 1, 0)
            Mt = rig._mass(fl, sim.density_lattice, mf, np.s_[: rig.ip0]) * rig.m_scale
            if rig.M_tank0 is None:
                rig.M_tank0 = Mt
            err = rig.M_tank0 - Mt
            rig.integ += err * sample
            q_in = max(0.0, rig.q_ff + err / 0.05 + rig.integ / (0.05 * 0.2))
            rig.v_in = q_in / rig.A_in
        if case == "floor":  # P controller of the catch box sink on the catch liquid
            q_out = max(0.0, q_jet + (r["M_catch_mL"] - Mc0) * 1e-6 / 0.02)
            rig.v_sink = q_out / rig.A_sink
        _apply(rig)
    wall = time.perf_counter() - t0
    res = {"case": case, "backend": sim.backend_label, "dx": dx, "shape": list(sim.shape), "steps": sim.steps,
           "wall_s": wall, "M0_mL": M0, "rows": rows}
    out.mkdir(parents=True, exist_ok=True)
    tag = backend or "auto"
    (out / f"{case}_{tag}.json").write_text(json.dumps(res, indent=1))
    last = rows[-1]
    negs = [x["M_neg_mL"] for x in rows]
    print(f"{case} [{sim.backend_label}] t={last['t']:.3f} s wall {wall:.0f} s: M_neg min {min(negs):.4f} mL "
          f"(last {last['M_neg_mL']:.4f}), min cell {min(x['min_cell'] for x in rows):.3f}, catch {last['M_catch_mL']:.3f} mL "
          f"(start {rows[0]['M_catch_mL']:.3f}), ports {last['V_ports_mL']}, balance max "
          f"{max(abs(x['balance_mL']) for x in rows):.2e} mL of {M0:.1f} mL"
          + (f", port nb: M_neg {min(x['M_neg_port_mL'] for x in rows):.4f} mL, min cell {min(x['min_cell_port'] for x in rows):.3f}"
             if rig.pmask is not None else ""), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", default=["endwall", "floor", "floor0", "floor0_pool10", "noport"])
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--dx", type=float, default=0.75e-3)
    ap.add_argument("--t-end", type=float, default=0.3)
    ap.add_argument("--sample", type=float, default=0.01)
    ap.add_argument("--out", default=str(ROOT / "results/studies/lbm_port_fix/rig"))
    a = ap.parse_args()
    for c in a.cases:
        R.POOL = 3.0e-3
        run(c, a.backend, a.dx, 0.15 if c == "endwall" else a.t_end, a.sample, Path(a.out))


if __name__ == "__main__":
    main()
