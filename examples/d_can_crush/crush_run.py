"""Headless axial crush of the US 355 ml can between two rigid platens (bottom fixed, top moving down).

    python examples/d_can_crush/crush_run.py --backend warp --h-circ 2.0 --travel 30 --speed 3.0 --out results/run_2mm

Writes ``<out>.npz`` (platen displacement, force, time, kinetic / internal ratio, energies, snapshots of the node
positions, quads) and prints a one line summary. Units on the command line: mm, m/s. See README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import can_model as cm  # noqa: E402
from src.shell import Plane, ShellModel, ShellSim, voce  # noqa: E402
from src.shell.diagnostics import max_interpenetration, mean_load  # noqa: E402
from src.shell.imperfection import add_imperfection  # noqa: E402

MM = 1e-3


def can_materials():
    """3004-H19 body (baked yield 254 MPa, Voce fit of the references file) and 5182-H19 lid (our estimate)."""
    body = voce(69e9, 0.33, 2720.0, 254e6, 25e6, 60.0, name="3004-H19 body")
    lid = voce(70e9, 0.33, 2650.0, 393e6, 60e6, 30.0, name="5182-H19 lid")
    return [body, lid]


def build_can_model(h_circ=2.0 * MM, h_ax=None, mass_factor=1.0, target_dt=None, imperfection=0.1, imp_kind="random", seed=1,
                    friction=0.0, self_friction=0.0, eps=(0.02, 0.05, 0.05), dt_safety=0.8, damping=0.0, nip=5, foot_height=cm.Z_FOOT_TOP,
                    grading=None):
    """Mesh, material, platens (bottom at the standing ring, top above the lid) and imperfection (fraction of 0.103 mm).

    ``grading`` (default None: the uniform mesh, unchanged): a graded mesh of ``can_model.build_graded_can_mesh`` (2026-11-21),
    only with h_circ = h_ax = 1 mm. Its nodes are nodes of the 1 x 1 mm mesh and take that mesh's imperfect positions (same seed,
    the same imperfection field); the self contact search skin is that of the 1 x 1 mm mesh (a search margin, not a contact
    parameter: the pair force uses the thickness offset only)."""
    if grading is not None:
        if abs(h_circ - 1.0 * MM) > 1e-12 or (h_ax is not None and abs(h_ax - 1.0 * MM) > 1e-12):
            raise ValueError("a graded mesh is defined on the 1 x 1 mm lattice (h_circ = h_ax = 1 mm)")
        xr, qr, tr, _, n_circ, n_rows = cm.build_can_mesh(1.0 * MM, 1.0 * MM, foot_height)
        if imperfection > 0:
            xr = _imperfect(xr, qr, tr, imperfection, imp_kind, seed, foot_height)
        _, q, t, mat, ginfo = cm.build_graded_can_mesh(grading, foot_height)
        x = xr[ginfo["ref_node"]]
        from src.shell.model import element_geometry

        skin = float(0.25 * np.sqrt(element_geometry(xr, qr)[6].mean()))
        m = ShellModel.build(x, q, t, can_materials(), mat_ids=mat, nip=nip, dt_safety=dt_safety, mass_factor=mass_factor,
                             target_dt=target_dt, damping=damping, eps_t=eps[0], eps_w=eps[1], eps_r=eps[2], self_contact=True,
                             contact_friction=self_friction, contact_skin=skin)
        m.grading = dict(spec=grading, ref_node=ginfo["ref_node"], elem_kind=ginfo["elem_kind"], bands=ginfo["bands"])
    else:
        x, q, t, mat, n_circ, n_rows = cm.build_can_mesh(h_circ, h_ax, foot_height)
        if imperfection > 0:
            x = _imperfect(x, q, t, imperfection, imp_kind, seed, foot_height)
        m = ShellModel.build(x, q, t, can_materials(), mat_ids=mat, nip=nip, dt_safety=dt_safety, mass_factor=mass_factor,
                             target_dt=target_dt, damping=damping, eps_t=eps[0], eps_w=eps[1], eps_r=eps[2], self_contact=True,
                             contact_friction=self_friction)
    nt = m.node_thick
    zb = x[:, 2].min()
    zt = x[:, 2].max()
    bot = x[:, 2] < zb + 1e-9
    top = x[:, 2] > zt - 1e-9
    m.planes = [Plane(np.array([0.0, 0.0, zb - 0.5 * nt[bot].max()]), np.array([0.0, 0.0, 1.0]), np.zeros(3), friction),
                Plane(np.array([0.0, 0.0, zt + 0.5 * nt[top].max()]), np.array([0.0, 0.0, -1.0]), np.zeros(3), friction)]
    return m, dict(n_circ=n_circ, n_rows=n_rows)


def _imperfect(x, q, t, amp, kind, seed, foot_height=cm.Z_FOOT_TOP):
    """Normal imperfection of standard deviation ``amp`` times the thin wall thickness, applied to the sidewall and neck
    only (not to the dome, foot and lid, whose shapes are not what triggers the first fold)."""
    from src.shell.imperfection import node_normals

    rng = np.random.default_rng(seed)
    nrm = node_normals(x, q)
    if kind == "random":
        d = np.clip(rng.standard_normal(len(x)), -3, 3) * amp * cm.T_THIN
    elif kind == "modal":  # axisymmetric ripple of half wavelength 3.2 mm plus 12 circumferential waves
        phi = np.arctan2(x[:, 1], x[:, 0])
        d = amp * cm.T_THIN * np.cos(12 * phi) * np.sin(np.pi * (x[:, 2] - foot_height) / 3.2e-3)
    else:
        raise ValueError(kind)
    wall = (x[:, 2] > foot_height + 2e-3) & (x[:, 2] < cm.Z_TAPER0)
    d = np.where(wall, d, 0.0)
    return x + d[:, None] * nrm


def run(m: ShellModel, backend="auto", speed=3.0, travel=30.0 * MM, ramp=None, chunk=None, snapshots=(5, 10, 15, 20, 25, 30, 35, 40),
        verbose=True, max_wall=None, snap_every=None, on_snapshot=None, snaps_out=None):
    """``snap_every`` [m]: also store a snapshot each time the platen has moved this much more (video); ``on_snapshot(sim, rec)``
    is called with each of them (e.g. a contact check). Defaults change nothing."""
    sim = ShellSim(m, backend)
    ramp = 0.05 * travel / speed if ramp is None else ramp
    chunk = 100 if chunk is None else chunk
    snap_at = [s * MM for s in snapshots if s * MM <= travel]
    snaps = [] if snaps_out is None else snaps_out
    next_snap = [0.0]

    def log(s, rec):
        if snap_every is not None and rec["disp"][-1] >= next_snap[0]:
            snaps.append((rec["disp"][-1], s.engine.positions().astype(np.float32)))
            next_snap[0] = rec["disp"][-1] + snap_every
            if on_snapshot is not None:
                on_snapshot(s, rec)
        if snap_at and rec["disp"][-1] >= snap_at[0]:
            snaps.append((rec["disp"][-1], s.engine.positions().astype(np.float32)))
            snap_at.pop(0)
        if verbose and len(rec["disp"]) % 200 == 0:
            print(f"  disp {rec['disp'][-1] * 1e3:6.2f} mm  F {rec['force'][-1]:8.1f} N  KE/int {rec['kin_over_int'][-1]:.3f}  dt {rec['dt'][-1]:.2e}", flush=True)

    r = sim.crush(1, speed, travel, ramp_time=ramp, chunk=chunk, log=log, max_wall=max_wall)
    r["sim"] = sim
    r["snapshots"] = snaps
    return r


def summarize(r, m: ShellModel, travel):
    d, F = r["disp"], r["force"]
    # peak: the first major peak (largest force before the platen has moved 3 mm)
    sel = d < 3e-3
    ipk = int(np.argmax(np.where(sel, F, -1)))
    post = (d > d[ipk] + 1e-3) & (d < 6e-3)
    en = r["sim"].history[-1]
    bal = r["sim"].energy_balance()
    out = dict(peak_N=float(F[ipk]), peak_disp_mm=float(d[ipk] * 1e3), min_after_peak_N=float(F[post].min()) if post.any() else None,
               mean_N=mean_load(d, F, 5e-3, travel), mean_10_30_N=mean_load(d, F, 10e-3, min(30e-3, travel)),
               kin_over_int_max=float(r["kin_over_int"][len(d) // 20:].max()), balance_error=float(bal["error"]),
               hourglass_over_internal=float(en["hourglass"] / max(en["internal"], 1e-30)),
               steps=int(r["steps"]), wall_s=float(r["sim"].wall), sim_time_s=float(r["time"][-1]),
               elements=int(m.n_elem), nodes=int(m.n_nodes), dt_initial=float(m.dt), dt_final=float(r["dt"][-1]),
               mass_added_fraction=float(m.mass_added_fraction), rtf=float(r["time"][-1] / max(r["sim"].wall, 1e-12)),
               steps_per_s=float(r["steps"] / max(r["sim"].wall, 1e-12)),
               element_updates_per_s=float(r["steps"] * m.n_elem / max(r["sim"].wall, 1e-12)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="auto", help="auto, warp, cpp or python")
    ap.add_argument("--h-circ", type=float, default=2.0, help="circumferential element size [mm]")
    ap.add_argument("--h-ax", type=float, default=None, help="axial element size [mm] (default = h-circ)")
    ap.add_argument("--speed", type=float, default=3.0, help="platen speed [m/s]")
    ap.add_argument("--travel", type=float, default=30.0, help="platen travel [mm]")
    ap.add_argument("--mass-factor", type=float, default=1.0, help="uniform mass scaling factor")
    ap.add_argument("--target-dt", type=float, default=None, help="selective mass scaling to this element time step [s]")
    ap.add_argument("--imperfection", type=float, default=0.1, help="imperfection amplitude [fraction of the thin wall thickness]")
    ap.add_argument("--imp-kind", default="random", choices=["random", "modal"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--foot-height", type=float, default=10.0, help="height of the quarter ellipse foot between ring and wall [mm]")
    ap.add_argument("--friction", type=float, default=0.0, help="platen friction coefficient")
    ap.add_argument("--self-friction", type=float, default=0.0, help="can wall self-contact friction coefficient")
    ap.add_argument("--eps", type=float, nargs=3, default=(0.02, 0.05, 0.05), help="hourglass coefficients (membrane, transverse, rotation)")
    ap.add_argument("--dt-safety", type=float, default=0.8)
    ap.add_argument("--max-wall", type=float, default=None)
    ap.add_argument("--out", default=None, help="output prefix (npz and json)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    m, info = build_can_model(a.h_circ * MM, None if a.h_ax is None else a.h_ax * MM, a.mass_factor, a.target_dt, a.imperfection,
                              a.imp_kind, a.seed, a.friction, a.self_friction, tuple(a.eps), a.dt_safety, foot_height=a.foot_height * MM)
    t0 = time.time()
    r = run(m, a.backend, a.speed, a.travel * MM, verbose=not a.quiet, max_wall=a.max_wall)
    s = summarize(r, m, a.travel * MM)
    s.update(backend=r["sim"].backend, h_circ_mm=a.h_circ, h_ax_mm=a.h_ax or a.h_circ, speed=a.speed, mass_factor=a.mass_factor,
             target_dt=a.target_dt, imperfection=a.imperfection, imp_kind=a.imp_kind, seed=a.seed, friction=a.friction, self_friction=a.self_friction,
             travel_mm=a.travel, eps=list(a.eps), interpenetration=max_interpenetration(r["sim"].engine.positions(), m),
             total_wall_s=time.time() - t0)
    print(json.dumps(s))
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        hist = r["sim"].history
        np.savez_compressed(
            Path(str(out) + ".npz"), disp=r["disp"], force=r["force"], time=r["time"], kin_over_int=r["kin_over_int"], dt=r["dt"],
            quads=m.quads, x0=m.x0.astype(np.float32), thick=m.thick, snap_disp=np.array([d for d, _ in r["snapshots"]]),
            snap_x=np.array([x for _, x in r["snapshots"]]),
            energies=np.array([[h[k] for k in ("time", "kinetic", "internal", "plastic", "hourglass", "plate_work", "contact_dissipation",
                                                 "contact_potential", "external")] for h in hist]),
            x_final=r["sim"].engine.positions().astype(np.float32))
        Path(str(out) + ".json").write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    main()
