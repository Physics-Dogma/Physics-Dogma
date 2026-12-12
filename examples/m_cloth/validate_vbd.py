#!/usr/bin/env python
"""Validation of the VBD cloth solver (src/cloth/vbd_warp.py) against the converged IPC / Newton reference (the same incremental
potential minimised to tolerance) and against measurements; results in examples/m_cloth/results/validation/vbd_*.json.

    python examples/m_cloth/validate_vbd.py cantilever   # clamp-free cantilever, 25 mm overhang (scene scale) and Peirce l = 2c
    python examples/m_cloth/validate_vbd.py drape        # Cusick drape, 30 cm disc on an 18 cm support
    python examples/m_cloth/validate_vbd.py windows      # windows of the scene: VBD at 10 / 30 / 100 iterations against the reference
    python examples/m_cloth/validate_vbd.py all

Both solvers here: implicit Euler, h = 1 ms (the scene's step), air drag on, the friction smoothing of the VBD solver (1 cm/s,
Newton's default) also in the reference, so that both minimise the same potential. The reference is the C++ IPC engine
(cpp/cloth) with Newton iterations to its tolerance (tightened here: |p|/h < 1e-5 m/s and the node force below 5 % of a node's
weight)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from src.cloth.check import edge_triangle_intersections  # noqa: E402
from src.cloth.mesh import disc_sheet, grid_sheet  # noqa: E402
from src.cloth.native import ClothNative  # noqa: E402
from src.cloth.params import ClothParams  # noqa: E402
from src.cloth.vbd import VBDSettings  # noqa: E402

OUT = HERE / "results" / "validation"
G = 9.80665
H = 1e-3


def _save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1, default=float))


def _params():
    p = ClothParams()
    p.solver.h = H
    p.solver.integrator = "euler"
    p.solver.tol_v = 1e-5
    p.solver.tol_f_weight = 0.05
    p.solver.max_newton = 400
    p.contact.eps_v = VBDSettings().friction_epsilon
    return p


def _vbd(mesh, p, obst, K, self_contact=True):
    from src.cloth.vbd_warp import ClothVBD
    return ClothVBD(mesh, p, obst, self_contact, VBDSettings(iterations=K))


# ------------------------------------------------------------------------------------------------ cantilever
def cantilever_case(l, hm, width, T, Ks):
    """Strip of length 2 l clamped on its centre row (validate.py), released flat under gravity at t = 0 with air drag; the tip
    is followed for T seconds. Reference: the IPC Newton engine at the same step. Measurement: the exact heavy elastica of
    the measured bending length (validate.elastica)."""
    import validate as V

    n = int(round(l / hm))
    nv = max(int(round(width / hm)) + 1, 3)
    m = grid_sheet(2 * n * hm, width, 2 * n + 1, nv, origin=(-n * hm, 0.0, 0.0))
    tip = np.isclose(m.X[:, 0], m.X[:, 0].max())
    fixed = np.nonzero(np.abs(m.X[:, 0]) < 1e-12)[0]
    p = _params()
    c_len = p.fabric.bending_length(G)
    ex = V.elastica(l, c_len)
    steps = int(round(T / H))
    runs = {}
    t0 = time.perf_counter()
    ref = ClothNative(m, _params(), [], self_contact=False)
    ref.set_fixed(fixed)
    zr = []
    for k in range(steps):
        info = ref.step()
        if not info.converged:
            raise RuntimeError("reference not converged")
        zr.append(ref.x[tip].mean(axis=0))
    zr = np.array(zr)
    runs["reference"] = dict(wall_s=time.perf_counter() - t0)
    for K in Ks:
        c = _vbd(m, _params(), [], K, self_contact=False)
        c.set_fixed(fixed)
        zt, res = [], []
        for k in range(steps):
            info = c.step()
            zt.append(c.x[tip].mean(axis=0))
            res.append(info.force_residual)
        zt = np.array(zt)
        e = np.linalg.norm(zt - zr, axis=1)
        tipv = zt[-1]
        runs[f"vbd_K{K}"] = dict(tip_error_max_mm=1e3 * float(e.max()), tip_error_end_mm=1e3 * float(e[-1]),
                                 chord_angle_end_deg=float(np.degrees(np.arctan2(-tipv[2], tipv[0]))),
                                 force_residual_end_N=float(res[-1]), node_weight_N=float(p.fabric.rho_A * G * hm * hm))
        print(f"  cantilever l {l * 1e3:.1f} mm K {K}: {runs[f'vbd_K{K}']}", flush=True)
    rv = zr[-1]
    runs["reference"].update(chord_angle_end_deg=float(np.degrees(np.arctan2(-rv[2], rv[0]))), v_end=float(np.abs(ref.v).max()))
    return dict(overhang_mm=1e3 * l, element_mm=1e3 * hm, width_mm=1e3 * width, T_s=T, nodes=m.n,
                elastica_chord_angle_deg=ex[2], runs=runs)


def cantilever():
    p = ClothParams()
    c = p.fabric.bending_length(G)
    res = dict(cases=[cantilever_case(0.025, 0.003125, 0.05, 3.0, (10, 30, 100)),
                      cantilever_case(2 * c, 2 * c / 8, 0.05, 3.0, (10, 30, 100))])
    _save("vbd_cantilever", res)


# ------------------------------------------------------------------------------------------------ drape
def drape(hm=0.00625, T=4.0, Ks=(10, 30)):
    import validate as V

    res = dict(specimen_diameter_m=0.30, disc_diameter_m=0.18, measured_drape_coefficient=0.475,
               reference_static_runs="results/validation/drape.json (IPC Newton, implicit Euler 5 ms, relaxed to rest)", runs=[])
    R, Rd = 0.15, 0.09
    for K in Ks:
        p = _params()
        m = disc_sheet(R, hm)
        m.X[:, 2] = p.contact.xi_obst + p.contact.dhat + 2e-4
        c = _vbd(m, p, [V.disc_obstacle(Rd, 0.0)], K)
        c.x = m.X
        rng = np.random.default_rng(0)
        c.v = np.c_[np.zeros((m.n, 2)), 1e-3 * rng.normal(size=m.n)]
        t0 = time.perf_counter()
        resid = []
        while c.t < T - 1e-9:
            info = c.step()
            resid.append(info.force_residual)
        A = V.projected_area(c.x, m.tris)
        dc = (A - np.pi * Rd ** 2) / (np.pi * R ** 2 - np.pi * Rd ** 2)
        r = dict(K=K, h_mm=1e3 * hm, nodes=m.n, drape_coefficient=dc, v_max_end=float(np.abs(c.v).max()),
                 force_residual_end_N=float(resid[-1]), intersections=edge_triangle_intersections(c.x, m.tris, m.edges),
                 wall_s=time.perf_counter() - t0)
        res["runs"].append(r)
        print("  drape", r, flush=True)
        np.save(OUT / f"vbd_drape_x_K{K}.npy", c.x)
        _save("vbd_drape", res)


# ------------------------------------------------------------------------------------------------ scene windows
def _copy_scene_state(src, dst):
    dst.robot.z, dst.robot.zd, dst.robot.tau = src.robot.z.copy(), src.robot.zd.copy(), src.robot.tau.copy()
    a, b = src.robot.ctrl, dst.robot.ctrl
    for k in ("tau_prev", "grip_mode", "grasp_state", "_reached", "_slow", "v_grip", "F_grip"):
        if hasattr(a, k):
            v = getattr(a, k)
            setattr(b, k, v.copy() if isinstance(v, np.ndarray) else v)
    for k in vars(a):
        if k not in ("tau_prev",) and not callable(getattr(a, k)):
            v = getattr(a, k)
            try:
                setattr(b, k, v.copy() if isinstance(v, np.ndarray) else v)
            except Exception:  # noqa: BLE001
                pass
    dst.cloth.x, dst.cloth.v = src.cloth.x, src.cloth.v
    for k, o in enumerate(src.cloth.obstacles):
        if hasattr(dst.cloth, "set_obstacle"):
            dst.cloth.set_obstacle(k, o.V.copy())
        else:
            dst.cloth.obstacles[k].V = o.V.copy()
    dst.cloth.t = src.cloth.t
    dst.tick, dst.t, dst._hold = src.tick, src.t, None if src._hold is None else src._hold.copy()
    dst.F, dst.Mo, dst.c = src.F.copy(), src.Mo.copy(), src.c.copy()
    dst.phases, dst.segs, dst.s_open = src.phases, src.segs, src.s_open


def windows(T_w=0.1, starts=(4.85, 7.6, 9.5), Ks=(10, 30, 100)):
    """From the VBD scene (10 iterations) at each start time, the window is run with the VBD solver at 10, 30, 100 iterations
    and with the converged IPC / Newton reference (implicit Euler, the same 1 ms step, the same friction smoothing, its
    interface iteration with the arm); compared at the end of the window: node positions, finger forces."""
    import cloth as ex
    from src.cloth.scene import ClothScene, SceneSettings

    s = SceneSettings()
    s.solver, s.N, s.h = "vbd", 81, 1.0e-3          # explicit (the scene's defaults changed to the MuJoCo algorithm, 2026-11-22)
    s.books = False
    base = ex.make_scene(s)
    out = dict(T_window_s=T_w, runs=[])
    for t0 in starts:
        while base.t < t0 - 1e-9:
            base.step()
        res = dict(t0=t0, phase=base.phase_at(t0).name)
        finals = {}
        for name in ["ipc-newton"] + [f"vbd{K}" for K in Ks]:
            s2 = SceneSettings()
            s2.solver, s2.N, s2.h = "vbd", 81, 1.0e-3
            s2.books = False
            if name == "ipc-newton":
                s2.solver, s2.integrator, s2.tol_v, s2.tol_f = "ipc-newton", "euler", 1e-5, None
            else:
                s2.iterations = int(name[3:])
            sc = ClothScene(s2, settled=base.cloth.x)
            sc.params.contact.eps_v = VBDSettings().friction_epsilon
            if name == "ipc-newton":
                sc.cloth = ClothNative(sc.mesh, sc.params, sc.cloth.obstacles)
                sc.cloth.e.threads = 8
            _copy_scene_state(base, sc)
            tw = time.perf_counter()
            Fh = []
            while sc.t < t0 + T_w - 1e-9:
                sc.step()
                Fh.append(sc.F.copy())
            finals[name] = (sc.cloth.x.copy(), np.array(Fh), time.perf_counter() - tw, np.mean(sc.log["newton"]))
            print(f"  window {t0} {name}: wall {finals[name][2]:.1f} s", flush=True)
        xr, Fr = finals["ipc-newton"][0], finals["ipc-newton"][1]
        res["reference_newton_mean"] = float(finals["ipc-newton"][3])
        for K in Ks:
            x, F = finals[f"vbd{K}"][0], finals[f"vbd{K}"][1]
            d = np.linalg.norm(x - xr, axis=1)
            res[f"vbd{K}"] = dict(node_dist_max_mm=1e3 * float(d.max()), node_dist_mean_mm=1e3 * float(d.mean()),
                                  pinch_force_rms_diff_N=float(np.sqrt(np.mean((F[:, :, 0] - Fr[:, :, 0]) ** 2))),
                                  vertical_force_rms_diff_N=float(np.sqrt(np.mean((F[:, :, 2].sum(1) - Fr[:, :, 2].sum(1)) ** 2))),
                                  vertical_force_mean=(float(F[:, :, 2].sum(1).mean()), float(Fr[:, :, 2].sum(1).mean())))
        out["runs"].append(res)
        print(json.dumps(res, indent=1, default=float), flush=True)
        _save("vbd_windows", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cantilever", "drape", "windows", "all"])
    a = ap.parse_args(argv)
    for w in (["cantilever", "drape", "windows"] if a.what == "all" else [a.what]):
        print(f"[validate_vbd] {w}", flush=True)
        globals()[w]()


if __name__ == "__main__":
    main()
