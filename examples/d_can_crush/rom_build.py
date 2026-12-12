"""Assemble the reduced model file of a scenario group: basis, reduced mass matrix, contact node set (and the ECSW weights if given).

    python examples/d_can_crush/rom_build.py --group dent --modes 80       # -> results/rom_data/rom_<group>_<modes>.npz
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import rom_pod as rp  # noqa: E402
from rom_ecsw import split_basis  # noqa: E402

SCENARIO_OF_GROUP = {"upright": "upright", "dent": "dent", "side": "side", "poke": "dent_poke"}
CONTACT_MARGIN = 8e-3     # nodes that came within this distance of a hand body or the table in any training snapshot form the contact set


def contact_set(group: str, st, names, stride=4):
    import can_crush as cc
    from src.shell.reference import body_sdf

    scn = SCENARIO_OF_GROUP[group]
    o = dict(cc.DEFAULTS)
    o["backend"] = "warp"
    sim = cc.Sim(scn, o)
    m = sim.world.m
    x0 = rp.x0_of(scn)
    N = len(x0)
    near_b = np.zeros(N, bool)
    near_p = np.zeros(N, bool)
    pl = [(np.asarray(p.point, float), np.asarray(p.normal, float) / np.linalg.norm(p.normal)) for p in m.planes]
    for n in names:
        d = rp.load_run(n)
        for k in range(0, len(d["u"]), stride):
            x = x0 + d["u"][k].astype(np.float64)
            for b, bd in enumerate(m.bodies):
                if b >= d["body_p"].shape[1]:
                    break
                sd, _ = body_sdf(x, d["body_p"][k][b], d["body_R"][k][b].astype(np.float64), np.asarray(bd.half, float), float(bd.radius))
                near_b |= sd < CONTACT_MARGIN
            for p, nn in pl:
                near_p |= (x - p) @ nn < CONTACT_MARGIN
    return np.flatnonzero(near_b | near_p), near_b, near_p


def reduced_stiffness(st, Pt, Pr, dt=1e-9):
    """Elastic reduced stiffness ``K_r`` at the undeformed state: the reduced internal force of the element kernel for a unit mode rate over a tiny step
    (the elements are linear elastic there), divided by the step. Used for the modal mass scaling of the reduced engine."""
    from rom_ecsw import geo_of
    from src.shell.rom import ElementBlock

    x0 = rp.x0_of("dent")
    blk = ElementBlock(geo_of(st), x0=x0)
    N, _, r = Pt.shape
    K = np.zeros((r, r))
    q = blk.quads
    for j in range(r):
        blk.set_state(np.zeros_like(blk.sig), np.zeros_like(blk.ep), np.zeros_like(blk.qs), np.zeros_like(blk.hgt), np.zeros_like(blk.hgz), np.zeros_like(blk.hgr),
                      blk.e1p)
        fe, me = blk.step(x0, Pt[:, :, j].copy(), Pr[:, :, j].copy(), dt, commit=False)
        f = np.zeros(r)
        for c in range(4):
            f += np.einsum("ek,ekr->r", fe[:, c], Pt[q[:, c]]) + np.einsum("ek,ekr->r", me[:, c], Pr[q[:, c]])
        K[:, j] = f / dt
    return 0.5 * (K + K.T), np.abs(K - K.T).max() / np.abs(K).max()


def build(group: str, r: int, ecsw: str | None = None, tag: str = ""):
    from rom_collect import TRAIN

    st = rp.load_static()
    z = np.load(rp.DATA / f"pod_{group}{tag}.npz")
    Phi = z["Phi"].astype(np.float64)
    Pt, Pr = split_basis(Phi, r)
    N = Pt.shape[0]
    mass, inertia = st["mass"], st["inertia"]
    Mr = np.einsum("i,icj,ick->jk", mass, Pt, Pt) + np.einsum("i,icj,ick->jk", inertia, Pr, Pr)
    names = [n for n in TRAIN if n.split("_")[0] in rp.GROUPS[group] and (rp.DATA / f"{n}.npz").exists()]
    cn, nb, npl = contact_set(group, st, names)
    Kr, asym = reduced_stiffness(st, Pt, Pr)
    print(f'reduced stiffness: asymmetry {asym:.2e}, largest frequency {np.sqrt(np.linalg.eigvalsh(np.linalg.solve(Mr, Kr)).max()) / (2 * np.pi):.0f} Hz')
    out = dict(Pt=Pt.reshape(3 * N, r).astype(np.float32), Pr=Pr.reshape(3 * N, r).astype(np.float32), Mr=Mr, Minv=np.linalg.inv(Mr), Kr=Kr, cnodes=cn.astype(np.int32),
               x0=rp.x0_of(SCENARIO_OF_GROUP[group]), modes=r, group=group, n_body_nodes=int(nb.sum()), n_plane_nodes=int(npl.sum()))
    if ecsw:
        e = np.load(rp.DATA / ecsw)
        out["xi"] = e["xi"]
    path = rp.DATA / f"rom_{group}{tag}_{r}.npz"
    np.savez_compressed(path, **out)
    print(f"{path.name}: {r} modes, contact set {len(cn)} nodes ({nb.sum()} near bodies, {npl.sum()} near the table), M_r condition {np.linalg.cond(Mr):.2g}")
    return path


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="dent")
    ap.add_argument("--modes", type=int, default=80)
    ap.add_argument("--ecsw", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    build(a.group, a.modes, a.ecsw, a.tag)


if __name__ == "__main__":
    main()
