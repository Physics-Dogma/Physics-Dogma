"""Parameter studies of the can crush (all on the Warp engine unless --backend says otherwise).

    python examples/d_can_crush/studies.py mesh speed scaling hourglass imperfection friction

Every run is cached in results/studies/<name>.json / .npz; delete the file to rerun. Baseline: mesh 2.0 mm
circumferential x 1.0 mm axial, platen 1 m/s, 20 mm travel, no mass scaling, random imperfection 0.1 t (seed 1).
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
import crush_run as cr  # noqa: E402
from src.shell.diagnostics import max_interpenetration  # noqa: E402

MM = 1e-3
OUT = HERE / "results" / "studies"

BASE = dict(h_circ=2.0, h_ax=1.0, speed=1.0, travel=20.0, mass_factor=1.0, target_dt=None, imperfection=0.1, imp_kind="random",
            seed=1, friction=0.2, eps=(0.02, 0.05, 0.05), foot=10.0, backend="warp")


def name_of(cfg):
    return "_".join(f"{k}{v}" for k, v in sorted(cfg.items()) if BASE.get(k) != v or k in ("h_circ", "h_ax")).replace(" ", "").replace("(", "").replace(")", "").replace(",", "-")


def run_cfg(cfg, force=False):
    cfg = {**BASE, **cfg}
    name = name_of(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    jf = OUT / f"{name}.json"
    if jf.exists() and not force:
        return json.loads(jf.read_text())
    m, info = cr.build_can_model(cfg["h_circ"] * MM, cfg["h_ax"] * MM, cfg["mass_factor"], cfg["target_dt"], cfg["imperfection"],
                                 cfg["imp_kind"], cfg["seed"], cfg["friction"], 0.2, tuple(cfg["eps"]), foot_height=cfg["foot"] * MM)
    r = cr.run(m, cfg["backend"], cfg["speed"], cfg["travel"] * MM, verbose=False, snapshots=(5, 10, 15, 20, 25, 30))
    s = cr.summarize(r, m, cfg["travel"] * MM)
    s.update({k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()})
    s["backend"] = r["sim"].backend
    s["name"] = name
    s["interpenetration"] = max(0.0, max_interpenetration(r["sim"].engine.positions(), m))
    hist = r["sim"].history
    np.savez_compressed(OUT / f"{name}.npz", disp=r["disp"], force=r["force"], time=r["time"], kin_over_int=r["kin_over_int"],
                        quads=m.quads, x0=m.x0.astype(np.float32), snap_disp=np.array([d for d, _ in r["snapshots"]]),
                        snap_x=np.array([x for _, x in r["snapshots"]]),
                        energies=np.array([[h[k] for k in ("time", "kinetic", "internal", "plastic", "hourglass", "plate_work",
                                                             "contact_dissipation", "contact_potential", "external")] for h in hist]))
    jf.write_text(json.dumps(s, indent=1))
    print(f"{name}: peak {s['peak_N']:.0f} N at {s['peak_disp_mm']:.2f} mm, mean {s['mean_N']:.0f} N, KE/int {s['kin_over_int_max']:.3f}, "
          f"hg/int {s['hourglass_over_internal']:.2f}, bal {s['balance_error']:+.3f}, {s['steps_per_s']:.0f} steps/s, wall {s['wall_s']:.0f} s", flush=True)
    return s


STUDIES = {
    "mesh": [dict(h_circ=2.0, h_ax=2.0), dict(h_circ=2.0, h_ax=1.0), dict(h_circ=2.0, h_ax=0.5), dict(h_circ=1.5, h_ax=0.75),
             dict(h_circ=1.0, h_ax=1.0), dict(h_circ=1.0, h_ax=0.5)],
    "speed": [dict(speed=2.0), dict(speed=1.0), dict(speed=0.5), dict(speed=0.25)],
    "scaling": [dict(mass_factor=1.0), dict(mass_factor=4.0), dict(mass_factor=16.0), dict(mass_factor=64.0), dict(target_dt=1.5e-7),
                dict(target_dt=3e-7)],
    "hourglass": [dict(eps=(0.005, 0.0125, 0.0125)), dict(eps=(0.02, 0.05, 0.05)), dict(eps=(0.08, 0.2, 0.2))],
    "imperfection": [dict(imperfection=0.0), dict(imperfection=0.03), dict(imperfection=0.1), dict(imperfection=0.3),
                     dict(imperfection=0.1, seed=2), dict(imperfection=0.1, seed=3), dict(imperfection=0.1, imp_kind="modal")],
    "foot": [dict(foot=5.0), dict(foot=10.0), dict(foot=15.0)],
    "hourglass_fine": [dict(h_circ=1.0, h_ax=0.5, eps=(0.005, 0.0125, 0.0125)), dict(h_circ=1.0, h_ax=0.5), dict(h_circ=1.0, h_ax=0.5, eps=(0.08, 0.2, 0.2))],
    "production": [dict(speed=0.5, target_dt=1.5e-7), dict(speed=0.25, target_dt=1.5e-7), dict(speed=0.5, target_dt=7.5e-8), dict(speed=0.5, target_dt=3e-7)],
    "realtime": [dict(h_circ=2.0, h_ax=2.0, speed=1.0), dict(h_circ=2.0, h_ax=2.0, speed=0.5, target_dt=3e-7),
                 dict(h_circ=2.0, h_ax=2.0, speed=0.25, target_dt=6e-7), dict(h_circ=2.0, h_ax=2.0, speed=0.125, target_dt=1.2e-6),
                 dict(h_circ=2.0, h_ax=2.0, speed=0.5), dict(h_circ=2.0, h_ax=2.0, speed=0.25)],
    "friction": [dict(friction=0.0), dict(friction=0.2), dict(friction=0.4)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("studies", nargs="*", default=list(STUDIES))
    ap.add_argument("--backend", default="warp")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for st in a.studies:
        print("== study", st, flush=True)
        for cfg in STUDIES[st]:
            run_cfg({**cfg, "backend": a.backend}, a.force)


if __name__ == "__main__":
    main()
