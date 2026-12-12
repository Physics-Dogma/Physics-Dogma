#!/usr/bin/env python
"""Consistency checks of the reduced shell ball (run after a change of ``src/shell/ball_rom*.py``; about 30 s).

    python examples/c_beer_pong/ball_rom_check.py [--model examples/c_beer_pong/ball_rom_model.npz]

1. The compiled element kernel (``ball_rom_native.element_forces``) equals the numpy element block (``src/shell/rom.py``, which equals the full
   model's element step) on random elastic-plastic states.
2. The inertia shape integrals equal the direct sums over all nodes (body inertia, rotation / elastic coupling, centrifugal and Coriolis force).
3. The compiled reduced bounce equals the numpy reference (``BallROM.bounce_reference``) at the throw's impact state.
4. The half element set with weight 2 (mirror symmetry about y = 0) equals the full near element set.
5. The recorded snapshots for the close-up: undeformed before the contact, times on the record grid, the ball frame.
Exit status 1 if a check fails.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.grasp.shell_ball import ShellBall  # noqa: E402
from src.shell import ball_rom_native as nat  # noqa: E402
from src.shell.ball_rom import BallROM, element_geo  # noqa: E402
from src.shell.rom import ElementBlock  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "ball_rom_model.npz"))
    a = ap.parse_args()
    fit = json.loads((HERE / "ball_fit.json").read_text())
    ball = ShellBall(fit["sigma_y_Pa"])
    rom = BallROM.load(ball, a.model)
    imp = fit["impact"]
    ok = True

    def report(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {name}: {detail}")

    # 1. element kernel
    m = ball.model()
    blk = ElementBlock(element_geo(m), x0=m.x0)
    M, N = m.n_elem, m.n_nodes
    st = [np.zeros((M, m.nip, 3)), np.zeros((M, m.nip)), np.zeros((M, 2)), np.zeros((M, 2)), np.zeros(M), np.zeros((M, 2)), blk.e1p.copy()]
    fe, me = np.zeros((M, 4, 3)), np.zeros((M, 4, 3))
    rng = np.random.default_rng(0)
    x, dt, err = m.x0.copy(), 1e-6, 0.0
    for _ in range(20):
        v, w = rng.normal(size=(N, 3)) * 3.0, rng.normal(size=(N, 3)) * 300.0
        f0, m0 = blk.step(x, v, w, dt)
        nat.element_forces(x, v, w, m.quads.astype(np.int64), m.thick, m.matE[m.mat], m.matNu[m.mat], m.tab[m.mat], m.dep[m.mat], m.xi, m.wi,
                           m.kappa_s, m.eps_t, m.eps_w, m.eps_r, dt, *st, fe, me)
        err = max(err, np.abs(fe - f0).max() / np.abs(f0).max(), np.abs(me - m0).max() / np.abs(m0).max())
        x = x + dt * v
    report("element kernel vs ElementBlock", err < 1e-12 and blk.ep.max() > 0, f"largest relative force difference {err:.1e}, plastic strain up to {blk.ep.max():.3f}")
    # 2. inertia shape integrals
    q, qd, Om = rng.normal(size=rom.r) * 1e-4, rng.normal(size=rom.r) * 0.1, np.array([3.0, 40.0, -5.0])
    rom.second_order_inertia = True
    J, Mwq, Qi = rom.inertia_terms(q, qd, Om)
    J0, Mwq0 = rom.mass_blocks(q)
    Qi0 = rom.inertia_force_direct(q, qd, Om)
    e2 = max(np.abs(J - J0).max() / np.abs(J0).max(), np.abs(Mwq - Mwq0).max() / np.abs(Mwq0).max(), np.abs(Qi - Qi0).max() / np.abs(Qi0).max())
    report("inertia shape integrals vs direct sums", e2 < 1e-10, f"largest relative difference {e2:.1e}")
    # 3. native vs reference, both inertia variants
    for so in (False, True):
        rom.second_order_inertia = so
        o1 = rom.bounce(imp["v"], imp["omega_y"])
        o2 = rom.bounce_reference(imp["v"], imp["omega_y"])
        d = max(abs(o1["e"] - o2["e"]), abs(o1["kt"] - o2["kt"]), abs(o1["omega_out"][1] - o2["omega_out"][1]) / 100, abs(o1["plastic"] / o2["plastic"] - 1))
        report(f"compiled vs numpy reference bounce (second-order inertia {so})", d < 1e-8 and o1["steps"] == o2["steps"],
               f"e {o1['e']:.10f} / {o2['e']:.10f}, kt {o1['kt']:.10f} / {o2['kt']:.10f}, spin {o1['omega_out'][1]:.8f} / {o2['omega_out'][1]:.8f}")
    rom.second_order_inertia = False
    # 4. symmetry
    if rom.symmetric:
        full = BallROM(ball, rom.P, rom.near, rom.cand, rom.Kfar, rom.dt, dict(rom.info, symmetric=False))
        full.cmir = rom.cmir                      # the same mirror-symmetric contact impulses, all near elements
        o1, o2 = rom.bounce(imp["v"], imp["omega_y"]), full.bounce(imp["v"], imp["omega_y"])
        d = max(abs(o1["e"] - o2["e"]), abs(o1["kt"] - o2["kt"]), abs(o1["omega_out"][1] - o2["omega_out"][1]) / 100)
        report("half element set (mirror) vs full near set", d < 1e-6 and abs(o1["v_out"][1]) < 1e-9 and abs(o1["omega_out"][0]) < 1e-9, f"e {o1['e']:.8f} / {o2['e']:.8f}, spin {o1['omega_out'][1]:.6f} / {o2['omega_out'][1]:.6f}, v_y out {o1['v_out'][1]:.1e} m/s, spin x {o1['omega_out'][0]:.1e} rad/s")
    # 5. snapshots
    rec_dt = 1.0 / 30000.0
    o = rom.bounce(imp["v"], imp["omega_y"], record_dt=rec_dt, lead=0.25e-3, tail=0.25e-3)
    S, t = o["snapshots"], o["times"]
    first = int(np.searchsorted(t, o["t_first_contact"]))
    still = np.abs(S[:max(first - 1, 1)] - ball.X0[None]).max()
    report("close-up snapshots", S.shape[1:] == ball.X0.shape and np.all(np.diff(t) > 0) and still < 1e-7 and t[-1] > o["t_first_contact"] + o["t_contact"] + 0.25e-3,
           f"{len(S)} snapshots over {1e3 * t[-1]:.3f} ms, undeformed before the contact to {still:.1e} m, plane {o['plane_z'][0]:.5f} to {o['plane_z'][-1]:.5f} m")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
