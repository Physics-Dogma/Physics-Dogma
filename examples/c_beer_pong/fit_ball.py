#!/usr/bin/env python
"""Fit of the shell ball's yield stress to the video's rebound, and the throw design with the shell's bounce.

    python examples/c_beer_pong/fit_ball.py            # writes ball_fit.json and throw_plan.json (about 10 minutes)

The video fixes the apex of the ball after the table bounce (``video_analysis/apex_after_bounce.py``: 0.51 +- 0.04 m above the table). The
shell ball (``src/grasp/shell_ball.py``) has one free parameter, the yield stress (the plastic work of the flattened patch is the loss of the
bounce). For a yield stress the throw is designed so that the ball bounces 0.45 m before the goblet and lands on its axis with the bounce
of the shell. Every trial uses the shell's outgoing momentum and angular momentum directly.
The ITTF drop test (305 mm onto steel, rebound 240 to 260 mm, Technical Leaflet T3 B.7) is reported as a check, not as a target.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from functools import partial
from scipy.optimize import brentq  # noqa: E402

from src.grasp.beer_pong_ball import BallSpec  # noqa: E402
from src.grasp.beer_pong_throw import check_throw, design_throw  # noqa: E402
from src.grasp.shell_ball import ShellBall, shell_glass_impact, shell_table_impact  # noqa: E402

D, DB, T = 1.0, 0.45, 0.9


def planning_model(yield_stress, backend="cpp", n=10):
    spec = BallSpec()
    ball = ShellBall(yield_stress, backend=backend, n=n, projection=True, mu_table=spec.mu_table)
    glass = ShellBall(yield_stress, backend=backend, n=n, projection=True, mu_table=spec.mu_glass)
    spec.table_impact = shell_table_impact(ball)
    spec.glass_impact = partial(shell_glass_impact, glass)
    return spec, ball


def design_with_shell(sigma_y, q_r, guess, backend="cpp", n=10):
    spec, ball = planning_model(sigma_y, backend, n)
    plan = design_throw(spec, D=D, db=DB, T=T, q_r=q_r, guess=guess)
    rec = ball.bounce(plan["v_impact"], omega=np.array(plan["omega_impact"]))
    return plan, rec, ball


def main():
    target = json.loads((HERE / "video_analysis" / "bounce_apex.json").read_text())
    spec, _ = planning_model(25e6)
    first = design_throw(spec, D=D, db=DB, T=T, vr0=1.7, d0=(1.5, 0.0, -0.7), z_range=(0.68, 1.1), margin=0.88, guess=(1.5, -0.7))
    q_r = np.array(first["q_r"])
    guess = (first["v_release"][0], first["v_release"][2])
    log = []

    def f(sy):
        plan, res, _ = design_with_shell(sy, q_r, guess)
        log.append(dict(sigma_y=sy, apex=plan["apex_after_bounce_m"], e=res["e"], v_release=plan["v_release"]))
        print(f"  sigma_y {sy / 1e6:.2f} MPa: apex {plan['apex_after_bounce_m']:.4f} m (target {target['target_m']:.4f})", flush=True)
        return plan["apex_after_bounce_m"] - target["target_m"]

    t0 = time.perf_counter()
    sy = brentq(f, 15e6, 35e6, xtol=2e5, rtol=1e-3)
    plan, rec, ball = design_with_shell(sy, q_r, guess)
    ittf = ball.ittf_check()
    lim = check_throw(plan, dt=5e-3)
    # mesh dependence of the bounce at the fitted state
    mesh = {n: ShellBall(sy, n=n, projection=True).bounce(plan["v_impact"], omega=np.array(plan["omega_impact"])) for n in (6, 8, 14)}
    fit = dict(sigma_y_Pa=sy, target_apex_m=target["target_m"], target_uncertainty_m=target["uncertainty_m"], apex_m=plan["apex_after_bounce_m"],
               E=ball.E, nu=ball.nu, rho=ball.rho, H=ball.H, thickness_m=ball.thickness, mass_kg=ball.shell_mass(), n_elements=len(ball.Q),
               impact=dict(v=plan["v_impact"], omega_y=plan["omega_impact"][1], e=rec["e"], kt=rec["kt"], omega_out_y=float(rec["omega_out"][1]),
                           t_contact_s=rec["t_contact"], peak_force_N=rec["peak_force"], strain_max=rec["strain_max"], wall_s=rec["wall"]),
               ittf=ittf, mesh={str(n): dict(e=r["e"], kt=r["kt"], strain_max=r["strain_max"]) for n, r in mesh.items()},
               evaluations=log, wall_s=time.perf_counter() - t0, panda_limits=lim)
    (HERE / "ball_fit.json").write_text(json.dumps(fit, indent=1))
    (HERE / "throw_plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps({k: fit[k] for k in ("sigma_y_Pa", "apex_m", "impact", "ittf", "mesh")}, indent=1))


if __name__ == "__main__":
    main()
