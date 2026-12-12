#!/usr/bin/env python
"""How much of the hair's damping is physical (air drag, friction) and how much is the integrator's (implicit Euler)?

    python examples/p_hair/dissipation_study.py [--hair straight|curly|both] [--substeps 1 2 4] [--scheme euler|bdf2]

Runs the hair scene (arm at its 1 ms torque period) with the hair stepped at dt = 1 ms / substeps, and books every
arm period: the hair's energy E = kinetic + gravitational + elastic, the work done on it by the air drag, the friction and
normal forces of fibre-fibre contact and the clamp (reactions times the root increments), all evaluated as the implicit
step uses them (forces at the end of the step). The remainder ``W_total - dE`` is the numerical dissipation of the
integrator (``>= 0``). Phases summed: the swing (2.5 to 5.83 s) and the settle (5.83 to 9.5 s). Also the tip's sideways
amplitude relative to the clamp and the hair's force on the clamp during the settle. Results:
``results/dissipation/<variant>_<scheme>_<substeps>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.rod.hair_scene import HairScene, HairSettings  # noqa: E402

KEYS = ("W_drag", "W_body_n", "W_body_f", "W_rr_n", "W_rr_f", "W_clamp")
WINDOWS = {"swing": (2.5, 2.5 + 4 / 1.2), "settle": (2.5 + 4 / 1.2, 9.5)}


def run(variant: str, substeps: int, scheme: str, t_end: float = 9.5) -> dict:
    s = HairSettings(variant=variant, n_fibres=32 if variant == "straight" else 16, t_end=t_end, scheme=scheme,
                     substeps=substeps)
    sc = HairScene(s)
    sc.plan()
    sc.settle()
    rows = []
    E0 = sc.rods.energies()
    while sc.t < t_end - 1e-9:
        info = sc.step()
        E1 = sc.rods.energies()
        tips = np.array([sc.rods.x_of(k)[-1] for k in range(len(sc.rods.rods))]) if (len(rows) % 10 == 0) else None
        Rc, pc = sc.clamp_pose()
        rows.append({"t": sc.t, "dE": E1["total"] - E0["total"], "Ek": E1["kinetic"], **{k: float(info[k]) for k in KEYS},
                     "F": sc.W[0].tolist(), "tip_y": None if tips is None else float(tips[:, 1].mean() - pc[1])})
        E0 = E1
    out = {"variant": variant, "substeps": substeps, "dt_hair_s": s.dt / substeps, "scheme": scheme}
    t = np.array([r["t"] for r in rows])
    for name, (a, b) in WINDOWS.items():
        m = (t > a) & (t <= b)
        W = {k: float(sum(r[k] for r, mm in zip(rows, m) if mm)) for k in KEYS}
        dE = float(sum(r["dE"] for r, mm in zip(rows, m) if mm))
        Wtot = sum(W.values())
        D_num = Wtot - dE
        D_drag, D_fric = -W["W_drag"], -(W["W_body_f"] + W["W_rr_f"])
        tot = D_drag + D_fric + D_num
        out[name] = {"W": W, "dE": dE, "D_drag": D_drag, "D_friction": D_fric, "D_numerical": D_num,
                     "numerical_fraction": D_num / tot if tot > 0 else None}
    # settle: kinetic energy decay rate (log-linear fit of the kinetic energy) and tip amplitude envelope
    a, b = WINDOWS["settle"]
    m = (t > a) & (t <= b)
    Ek = np.array([r["Ek"] for r in rows])
    tt, ee = t[m], Ek[m]
    k = ee > 0
    out["settle"]["Ek_rate_per_s"] = float(-np.polyfit(tt[k], np.log(ee[k]), 1)[0])
    out["settle"]["Ek_at"] = {f"{x:.1f}": float(np.interp(x, t, Ek)) for x in (6.0, 6.5, 7.0, 8.0, 9.0)}
    ty = [(r["t"], r["tip_y"]) for r in rows if r["tip_y"] is not None]
    env = {}
    for w0 in np.arange(5.85, 9.5, 0.5):
        v = [abs(y) for tq, y in ty if w0 <= tq < w0 + 0.5]
        env[f"{w0:.2f}"] = float(max(v)) if v else None
    out["settle"]["tip_y_envelope_m"] = env
    F = np.array([r["F"] for r in rows])
    out["settle"]["clamp_F_lateral_rms_N"] = float(np.sqrt(np.mean(F[m, 1] ** 2)))
    out["settle"]["clamp_F_z_mean_N"] = float(F[m, 2].mean())
    out["swing"]["clamp_F_lateral_rms_N"] = float(np.sqrt(np.mean(F[(t > WINDOWS['swing'][0]) & (t <= WINDOWS['swing'][1]), 1] ** 2)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hair", default="both")
    ap.add_argument("--substeps", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--scheme", default="euler")
    a = ap.parse_args()
    out_dir = HERE / "results" / "dissipation"
    out_dir.mkdir(parents=True, exist_ok=True)
    for v in (["straight", "curly"] if a.hair == "both" else [a.hair]):
        for n in a.substeps:
            res = run(v, n, a.scheme)
            (out_dir / f"{v}_{a.scheme}_{n}.json").write_text(json.dumps(res, indent=1))
            st, sw = res["settle"], res["swing"]
            print(f"[{v} {a.scheme} dt {1e3 * res['dt_hair_s']:.2f} ms] swing: drag {sw['D_drag']:.3e} fric {sw['D_friction']:.3e} "
                  f"num {sw['D_numerical']:.3e} J ({100 * (sw['numerical_fraction'] or 0):.1f} %); settle: drag {st['D_drag']:.3e} "
                  f"fric {st['D_friction']:.3e} num {st['D_numerical']:.3e} J ({100 * (st['numerical_fraction'] or 0):.1f} %), "
                  f"Ek rate {st['Ek_rate_per_s']:.2f}/s, F_lat rms {st['clamp_F_lateral_rms_N']:.3e} N", flush=True)


if __name__ == "__main__":
    main()
