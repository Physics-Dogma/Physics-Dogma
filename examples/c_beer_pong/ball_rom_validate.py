#!/usr/bin/env python
"""Validation of the reduced shell ball (``src/shell/ball_rom.py``) against the full shell model on the held-out impact states.

    python examples/c_beer_pong/ball_rom_validate.py [--model examples/c_beer_pong/ball_rom_model.npz] [--out DIR] [--angmom] [--replay]

For every held-out state of ``ball_rom_collect.py`` (the throw's impact state, the ITTF drop and eight others): normal restitution e, tangential
ratio kt (and the outgoing tangential speed), outgoing spin, contact time, peak force (the full model's 10-step mean, the reduced model's
step value, and both as the largest mean over 40 microseconds), largest edge strain, flattening (largest approach of the centre of mass to
the table), plastic work, the post-bounce flight (apex height and the distance to the rim height of the goblet, drag and Magnus as the
example) and the wall time of the reduced bounce (best of 7, after a warm-up).

``--angmom``: the full model's angular momentum balance with the Python reference engine (the same algorithm as the C++ engine): the
moment of its element forces is not zero (the Belytschko-Lin-Tsay element without the warping correction is not in exact rotational
equilibrium on a warped mesh), so its outgoing spin contains a spurious part; the spin of its contact impulses alone is reported too.
``--replay``: the projected full trajectory of the throw through the element kernel (the locking check of the can crush study).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.grasp.beer_pong_ball import Ball, BallSpec, rk4  # noqa: E402
from src.grasp.shell_ball import ShellBall  # noqa: E402
from src.shell.ball_rom import BallROM  # noqa: E402

DATA = Path("/tmp/claude-1000/-home-jinu/81e73d5b-b232-410a-be0a-2734f28d619f/scratchpad/ballrom/data")
OUT = HERE / "results" / "ball_rom_2026-11-12"


def peak_window(t, f, win=40e-6):
    """Largest mean force over a window ``win`` (impulse over the window divided by its length)."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    dt = np.diff(np.concatenate([[0.0], t]))
    imp = np.concatenate([[0.0], np.cumsum(f * dt)])
    T = np.concatenate([[0.0], np.cumsum(dt)])
    j = np.searchsorted(T, T + win)
    ok = j < len(T)
    return float(np.max((imp[j[ok]] - imp[:len(T)][ok]) / (T[j[ok]] - T[:len(T)][ok])))


def flight(v_out, omega_out, z_rim=0.140, h=5e-4):
    """Flight after the bounce from the table (drag and Magnus of the example): apex height and the horizontal distance to the descent through
    the goblet's rim height."""
    spec = BallSpec()
    b = Ball([0.0, 0.0, spec.radius], np.asarray(v_out, float), np.asarray(omega_out, float))
    apex, x_rim = b.pos[2], None
    for _ in range(20000):
        z0, x0 = b.pos[2], b.pos[0]
        rk4(spec, b, h)
        apex = max(apex, b.pos[2])
        if b.vel[2] < 0 and z0 >= z_rim > b.pos[2]:
            x_rim = x0 + (b.pos[0] - x0) * (z0 - z_rim) / (z0 - b.pos[2])
            break
    return apex, x_rim


def angular_momentum_balance(ball, vn, vt, om):
    """Full model (Python reference engine, as ShellBall.bounce): Lt / I (its output), the rotary part, the time integral of the net moment of
    the element forces about the centre of mass (zero for an exact element), and the spin of the contact impulses alone."""
    from src.shell import Plane
    from src.shell.reference import ReferenceEngine

    m = ball.model()
    v = np.array([vt, 0.0, -vn])
    pv = -v.copy()
    pv[0] += om * ball.R
    m.planes = [Plane(np.array([0.0, 0.0, -(ball.R + 1e-4)]), np.array([0.0, 0.0, 1.0]), pv, ball.mu)]
    eng = ReferenceEngine(m)
    M = m.mass
    acc = np.zeros(3)
    orig = eng.element_step

    def es(x, vv, w, dt):
        nonlocal acc
        fe, me = orig(x, vv, w, dt)
        xc = (M[:, None] * x).sum(0) / M.sum()
        acc = acc + dt * (-(np.cross(x[m.quads] - xc, fe).sum((0, 1)) + me.sum((0, 1))))
        return fe, me

    eng.element_step = es
    state, peak, n_zero = "pre", 0.0, 0
    for _ in range(6000):
        eng.set_dt(min(eng.stable_dt(m.dt_safety), m.dt))
        eng.reset_plane_impulse()
        eng.step(10)
        fz = -eng.plane_impulse_total()[0][2] / (10 * eng.dt)
        peak = max(peak, fz)
        if state == "pre" and fz > 0:
            state = "in"
        if state == "in" and fz <= 1e-9 * max(peak, 1e-9):
            n_zero += 1
            if n_zero >= 6 and (M[:, None] * eng.v).sum(0)[2] > 0:
                break
        elif state == "in":
            n_zero = 0
    x, vv, w = eng.x, eng.v, eng.w
    xc = (M[:, None] * x).sum(0) / M.sum()
    vc = (M[:, None] * vv).sum(0) / M.sum()
    Lt = (M[:, None] * np.cross(x - xc, vv - vc)).sum(0)
    Lr = (m.inertia[:, None] * w).sum(0)
    I = ball.inertia
    return dict(spin_output=float(Lt[1] / I), spin_rotary=float(Lr[1] / I), spin_spurious=float(acc[1] / I), spin_contact=float((Lt[1] + Lr[1] - acc[1]) / I))


def replay(ball, rom, z):
    """Drive the reduced kinematics with the projection of a stored full trajectory (every stored step) and let the element kernel integrate
    its own stress history; compare the plastic strain and the generalised elastic force with the replay of the unprojected trajectory."""
    from src.shell.ball_rom import decompose, element_geo, rigid_modes
    from src.shell.rom import ElementBlock

    m = ball.model()
    N = m.n_nodes
    mass = m.mass
    Md = np.stack([mass] * 3 + [m.inertia] * 3, 1).reshape(-1)
    Xb = rom.Xb
    G = rigid_modes(Xb)
    A = G.T @ (Md[:, None] * G)
    c, R, d = decompose(z["x"], z["th"], m.x0, mass)
    P, PM = rom.P, rom.P * Md[:, None]
    ts = z["t"]
    dts = np.diff(np.concatenate([[0.0], ts]))

    def run(project):
        blk = ElementBlock(element_geo(m), x0=m.x0)
        gen = []
        for s in range(len(ts)):
            if project:
                dd = d[s] - G @ np.linalg.solve(A, G.T @ (Md * d[s]))
                y = Xb + (P @ (PM.T @ dd)).reshape(N, 6)[:, :3]
                x = c[s] + y @ R[s].T
                vc = (mass[:, None] * z["v"][s]).sum(0) / mass.sum()
                vb = np.concatenate([(z["v"][s] - vc) @ R[s], z["w"][s] @ R[s]], 1).reshape(-1)
                a = np.linalg.solve(A, G.T @ (Md * vb))
                vr = (G @ a + P @ (PM.T @ (vb - G @ a))).reshape(N, 6)
                v, w = vc + vr[:, :3] @ R[s].T, vr[:, 3:] @ R[s].T
            else:
                x, v, w = z["x"][s], z["v"][s], z["w"][s]
            fe, me = blk.step(x, v, w, dts[s])
            f = np.zeros((N, 6))
            for k in range(4):
                np.add.at(f[:, :3], m.quads[:, k], fe[:, k])
                np.add.at(f[:, 3:], m.quads[:, k], me[:, k])
            fb = np.concatenate([f[:, :3] @ R[s], f[:, 3:] @ R[s]], 1).reshape(-1)
            gen.append(P.T @ fb)
        return np.array(gen), blk.ep

    g0, ep0 = run(False)
    g1, ep1 = run(True)
    return dict(gen_force_rel_error=float(np.linalg.norm(g1 - g0) / np.linalg.norm(g0)), ep_max_full=float(ep0.max()), ep_max_projected=float(ep1.max()),
                ep_sum_full=float(ep0.sum()), ep_sum_projected=float(ep1.sum()), stored_every=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "ball_rom_model.npz"))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--angmom", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fit = json.loads((HERE / "ball_fit.json").read_text())
    ball = ShellBall(fit["sigma_y_Pa"])
    rom = BallROM.load(ball, a.model)
    meta = json.loads((Path(a.data) / "states.json").read_text())
    am_file = out / "full_angular_momentum.json"
    am = json.loads(am_file.read_text()) if am_file.exists() else {}
    mass = ball.model().mass
    rows = {}
    for name, mt in meta.items():
        if not name.startswith("hold_"):
            continue
        vin = [mt["vt"], 0.0, -mt["vn"]]
        z = np.load(Path(a.data) / f"{name}.npz")
        xc = (mass[:, None] * z["x"]).sum(1) / mass.sum()
        full = dict(e=mt["e"], kt=mt["kt"], vx_out=mt["v_out"][0], spin=mt["omega_out"][1], t_contact=mt["t_contact"], peak_force=mt["peak_force"],
                    peak_force_40us=peak_window(z["t"], z["fz"]), strain_max=mt["strain_max"], flattening=float((ball.R - (xc[:, 2] - z["plane_z"])).max()),
                    plastic=mt["plastic"])
        full["apex"], full["x_rim"] = flight(mt["v_out"], mt["omega_out"])
        if a.angmom and name not in am:
            am[name] = angular_momentum_balance(ball, mt["vn"], mt["vt"], mt["omega_y"])
            am_file.write_text(json.dumps(am, indent=1))
        if name in am:
            full["spin_contact"] = am[name]["spin_contact"]
        rom.bounce(vin, mt["omega_y"])
        walls = []
        for _ in range(7):
            o = rom.bounce(vin, mt["omega_y"])
            walls.append(o["wall"])
        red = dict(e=o["e"], kt=o["kt"], vx_out=float(o["v_out"][0]), spin=float(o["omega_out"][1]), t_contact=o["t_contact"], peak_force=o["peak_force"],
                   peak_force_40us=peak_window(o["force_t"], o["force"]), strain_max=o["strain_max"], flattening=o["flattening"], plastic=o["plastic"],
                   steps=o["steps"], wall_ms=1e3 * min(walls), wall_ms_median=1e3 * float(np.median(walls)))
        red["apex"], red["x_rim"] = flight(o["v_out"], o["omega_out"])
        rows[name] = dict(state=dict(vn=mt["vn"], vt=mt["vt"], omega_y=mt["omega_y"], vs=mt["vs"]), full=full, rom=red)
        print(f"{name}: e {red['e']:.4f}/{full['e']:.4f} kt {red['kt']:.4f}/{full['kt']:.4f} spin {red['spin']:+.2f}/{full['spin']:+.2f}"
              f" (contact {full.get('spin_contact', float('nan')):+.2f}) apex {red['apex']:.4f}/{full['apex']:.4f} wall {red['wall_ms']:.2f} ms", flush=True)
    res = dict(model=a.model, info=rom.info, dt=rom.dt, r=rom.r, n_eval_elements=int(len(rom.ev)), n_candidates=int(len(rom.cand)),
               pgs=dict(maxit=rom.pgs_maxit, tol=rom.pgs_tol, k_contact=rom.k_contact), rows=rows, load=open("/proc/loadavg").read().split()[:3])
    if a.replay:
        res["replay_throw"] = replay(ball, rom, np.load(Path(a.data) / "hold_throw.npz"))
        print("replay", res["replay_throw"])
    (out / f"validation{a.tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
