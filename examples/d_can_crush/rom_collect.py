"""Stage 1 of the reduced model of the can: snapshots of the full shell FEM (1.5 x 1.5 mm, Warp) for the Panda scenarios and variations.

    python examples/d_can_crush/rom_collect.py --list                  # the training and validation runs
    python examples/d_can_crush/rom_collect.py --run dent_base         # one run  -> results/rom_data/<name>.npz
    python examples/d_can_crush/rom_collect.py --all                   # all runs (about 15 s to 80 s of physics each)

Every ``EVERY`` control chunks (100 shell steps each) the run stores the displacement of all nodes from the undeformed can, the accumulated
rotation (the time integral of the nodal angular velocity), the shell time, the hand force and travel, the body poses; every ``FULL``-th snapshot also
the nodal velocities and angular velocities and the whole element state (stresses, plastic strains, shear and hourglass states, element frame) that the
element kernel needs to evaluate the internal force (ECSW training). The runs are the unchanged scenarios of ``can_crush.py`` with a shifted first contact
point, a force limit, or a small tilt of the hand.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import can_crush as cc  # noqa: E402

EVERY, FULL = 4, 6      # snapshot every 4th chunk (400 steps), full state every 6th snapshot
OUT = HERE / "results" / "rom_data"

# name -> (scenario, overrides). Training runs first, then the held-out validation runs (a finger height, offset and force limit not in the training set).
TRAIN = {
    "dent_base": ("dent", {}),
    "dent_zp10": ("dent", {"offset_mm": (0, 0, 10)}),
    "dent_zm10": ("dent", {"offset_mm": (0, 0, -10)}),
    "dent_lim100": ("dent", {"grasp_limit": 100.0}),
    "dent_tilt2": ("dent", {"tilt_deg": 2.0}),
    "upright_base": ("upright", {}),
    "upright_xp5": ("upright", {"offset_mm": (5, 0, 0)}),
    "upright_ym5": ("upright", {"offset_mm": (0, -5, 0)}),
    "upright_lim06": ("upright", {"limit_scale": 0.6}),
    "upright_tilt2": ("upright", {"tilt_deg": 2.0}),
    "side_base": ("side", {}),
    "side_xp8": ("side", {"offset_mm": (8, 0, 0)}),
    "side_ym8": ("side", {"offset_mm": (0, -8, 0)}),
    "poke_base": ("dent_poke", {}),
    "poke_zp10": ("dent_poke", {"offset_mm": (0, 0, 10)}),
    "poke_zm10": ("dent_poke", {"offset_mm": (0, 0, -10)}),
    "poke_lim07": ("dent_poke", {"limit_scale": 0.7}),
    # second round (denser variations; the held-out runs below are unchanged)
    "dent_zm5": ("dent", {"offset_mm": (0, 0, -5)}),
    "dent_zp7": ("dent", {"offset_mm": (0, 0, 7.5)}),
    "dent_lim80": ("dent", {"grasp_limit": 80.0}),
    "dent_tiltm2": ("dent", {"tilt_deg": -2.0}),
    "upright_xm5": ("upright", {"offset_mm": (-5, 0, 0)}),
    "upright_yp5": ("upright", {"offset_mm": (0, 5, 0)}),
    "upright_lim04": ("upright", {"limit_scale": 0.4}),
    "upright_tiltm2": ("upright", {"tilt_deg": -2.0}),
    "side_xm8": ("side", {"offset_mm": (-8, 0, 0)}),
    "side_yp8": ("side", {"offset_mm": (0, 8, 0)}),
    "poke_zp5": ("dent_poke", {"offset_mm": (0, 0, 5)}),
    "poke_zm7": ("dent_poke", {"offset_mm": (0, 0, -7)}),
    "poke_lim05": ("dent_poke", {"limit_scale": 0.5}),
    "poke_tiltm2": ("dent_poke", {"tilt_deg": -2.0}),
}
VALID = {
    "val_dent": ("dent", {"offset_mm": (0, 0, 4), "grasp_limit": 120.0}),
    "val_upright": ("upright", {"offset_mm": (3, -3, 0), "limit_scale": 0.8}),
    "val_side": ("side", {"offset_mm": (4, 4, 0)}),
    "val_poke": ("dent_poke", {"offset_mm": (0, 0, -4), "limit_scale": 0.85}),
}


def run(name: str, scn: str, over: dict, out_dir: Path = OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    o = dict(cc.DEFAULTS)
    o["backend"] = "warp"
    o.update(over)
    sim = cc.Sim(scn, o)
    w = sim.world
    eng = w.eng
    m = w.m
    N, E = m.n_nodes, m.n_elem
    x0 = np.asarray(m.x0, np.float32)
    th = np.zeros((N, 3))
    rec = {k: [] for k in ("u", "th", "t", "F", "s", "phase", "step", "body_p", "body_R", "full_idx")}
    full = {k: [] for k in ("v", "w", "sig", "ep", "qs", "hgt", "hgz", "hgr", "e1p", "idx")}
    state = dict(chunk=0, t=0.0)

    def hook(sim_, eng_, T, name_, s):
        state["chunk"] += 1
        state["t"] += T
        wv = eng_._np(eng_.w)
        th[:] += wv * T                            # accumulated rotation (first order in the chunk)
        if state["chunk"] % EVERY:
            return
        x = eng_.positions()
        rec["u"].append((x - x0).astype(np.float32))
        rec["th"].append(th.astype(np.float32))
        rec["t"].append(state["t"])
        rec["s"].append(s)
        rec["phase"].append(len(sim_.phases) - 1)
        rec["step"].append(eng_.steps)
        rec["body_p"].append(eng_.body_positions())
        rec["body_R"].append(eng_.bR.numpy().astype(np.float32)[: eng_.NB])
        if len(rec["u"]) % FULL == 1:
            full["v"].append(eng_.velocities().astype(np.float32))
            full["w"].append(wv.astype(np.float32))
            full["sig"].append(eng_.sig_np.astype(np.float32))
            full["ep"].append(eng_._np(eng_.ep).reshape(E, -1).astype(np.float32))
            full["qs"].append(eng_._np(eng_.qs).astype(np.float32))
            full["hgt"].append(eng_._np(eng_.hgt).astype(np.float32))
            full["hgz"].append(eng_._np(eng_.hgz).astype(np.float32))
            full["hgr"].append(eng_._np(eng_.hgr).astype(np.float32))
            full["e1p"].append(eng_._np(eng_.e1p).astype(np.float32))
            full["idx"].append(len(rec["u"]) - 1)

    sim.hook = hook
    t0 = time.perf_counter()
    frames = []
    for fr in sim.gen:
        if fr["shell_t"] is not None:
            frames.append((fr["F"], fr["F_lim"], fr["s"], fr["shell_t"], fr["phase"]))
    wall = time.perf_counter() - t0
    # force history of the run (every snapshot of the hook has the matching log entry by the shell time)
    log_t, log_F = np.array(sim.log["t"]), np.array(sim.log["F"])
    t_rec = np.array(rec["t"])
    # the hook time starts at 0 in every run, the log time is the cumulative shell time of the contact phases: same clock
    F_rec = np.interp(t_rec, log_t, log_F)
    data = dict(u=np.array(rec["u"]), th=np.array(rec["th"]), t=t_rec, F=F_rec, s=np.array(rec["s"]), phase=np.array(rec["phase"]), step=np.array(rec["step"]),
                body_p=np.array(rec["body_p"]), body_R=np.array(rec["body_R"]), full_idx=np.array(full["idx"]),
                v=np.array(full["v"]), w=np.array(full["w"]), sig=np.array(full["sig"]), ep=np.array(full["ep"]), qs=np.array(full["qs"]),
                hgt=np.array(full["hgt"]), hgz=np.array(full["hgz"]), hgr=np.array(full["hgr"]), e1p=np.array(full["e1p"]),
                log_t=log_t, log_F=log_F, log_Flim=np.array(sim.log["F_lim"]), log_s=np.array(sim.log["s"]), log_phase=np.array(sim.log["phase"]))
    ph = sim.phases
    summ = dict(name=name, scenario=scn, overrides={k: (list(v) if isinstance(v, tuple) else v) for k, v in over.items()}, wall_s=wall, n_snap=len(rec["u"]),
                n_full=len(full["idx"]), phases=[dict(name=p["name"], Fmax=p.get("Fmax_N"), outcome=p.get("outcome")) for p in ph], steps=int(eng.steps))
    import json
    np.savez_compressed(out_dir / f"{name}.npz", **data, info=json.dumps(summ))
    return summ


def static_file(out_dir: Path = OUT):
    """The model arrays that every run shares (the default scenario's model: the can is the same in all runs, only its world placement differs by a shift)."""
    o = dict(cc.DEFAULTS)
    o["backend"] = "warp"
    sim = cc.Sim("dent", o)
    m = sim.world.m
    np.savez_compressed(out_dir / "static_dent.npz", x0=m.x0, quads=m.quads, thick=m.thick, mat=m.mat, mass=m.mass, inertia=m.inertia, node_thick=m.node_thick,
                        matE=m.matE, matNu=m.matNu, tab=m.tab, dep=m.dep, xi=m.xi, wi=m.wi, nip=m.nip, kappa_s=m.kappa_s, eps=np.array([m.eps_t, m.eps_w, m.eps_r]),
                        dt=m.dt, ring=sim.world.ring, top_ring=sim.world.top_ring, is_wall=sim.world.is_wall)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--val", action="store_true", help="the held-out validation runs only")
    a = ap.parse_args()
    runs = {**TRAIN, **VALID}
    if a.list:
        for k, (s, o) in runs.items():
            print(k, s, o)
        return
    names = list(runs) if a.all else (list(VALID) if a.val else a.run)
    for n in names:
        scn, over = runs[n]
        t = time.perf_counter()
        r = run(n, scn, over)
        print(f"{n}: {r['n_snap']} snapshots ({r['n_full']} full), physics+hook {r['wall_s']:.0f} s, {r['phases']}", flush=True)


if __name__ == "__main__":
    main()
