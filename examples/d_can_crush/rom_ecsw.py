"""Stage 3 of the reduced can model: ECSW hyper-reduction (element selection and weights) against the full shell FEM.

    python examples/d_can_crush/rom_ecsw.py --group dent --modes 80        # NNLS for one scenario group, writes results/rom_data/ecsw_<group>.npz

For every full snapshot of the training runs (nodal state and the element state of the full model) the element kernel gives the force and moment of
every element; their projection on the POD modes is the column ``c_e`` of the training matrix (one block of ``r`` rows per snapshot). The weights ``xi >= 0``
with ``sum_e xi_e c_e = b`` (the full reduced internal force) are found by a non negative least squares problem (Lawson and Hanson), whose solution is
sparse: the sampled elements. The weights are checked on the held-out run (reduced internal force with the element states of the full model).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import rom_pod as rp  # noqa: E402
from src.shell.rom import ElementBlock  # noqa: E402


def geo_of(st):
    return dict(quads=st["quads"], thick=st["thick"], mat=st["mat"], matE=st["matE"], matNu=st["matNu"], tab=st["tab"], dep=st["dep"], xi=st["xi"], wi=st["wi"],
                nip=int(st["nip"]), kappa_s=float(st["kappa_s"]), eps=tuple(st["eps"]))


def split_basis(Phi, r):
    """Translational modes (N, 3, r) and angle modes (N, 3, r) (the stored rotation rows are L theta)."""
    N = Phi.shape[0] // 6
    P = Phi[:, :r]
    return P[:3 * N].reshape(N, 3, r), P[3 * N:].reshape(N, 3, r) / rp.LENGTH


def element_contrib(blk, Pt, Pr, x0, d, i, dt=1e-9):
    """c_e (E, r): projection of the element forces / moments of the full snapshot ``i`` of the run data ``d`` on the modes."""
    k = int(np.flatnonzero(d["full_idx"] == d["full_idx"][i])[0])
    blk.set_state(d["sig"][i], d["ep"][i], d["qs"][i], d["hgt"][i], d["hgz"][i], d["hgr"][i], d["e1p"][i])
    x = x0 + d["u"][d["full_idx"][i]].astype(np.float64)
    fe, me = blk.step(x, d["v"][i].astype(np.float64), d["w"][i].astype(np.float64), dt, commit=False)
    q = blk.quads
    C = np.zeros((len(q), Pt.shape[2]))
    for c in range(4):
        C += np.einsum("ek,ekr->er", fe[:, c], Pt[q[:, c]]) + np.einsum("ek,ekr->er", me[:, c], Pr[q[:, c]])
    return C


def build_system(names, Pt, Pr, st, max_snap, rng):
    """Training matrix (rows = snapshots x modes, columns = elements) and the right hand side from the runs ``names``."""
    blk = ElementBlock(geo_of(st))
    cols, rhs = [], []
    allsn = []
    for n in names:
        d = rp.load_run(n, full=True)
        for i in range(len(d["full_idx"])):
            allsn.append((n, i))
    if len(allsn) > max_snap:
        sel = np.sort(rng.choice(len(allsn), max_snap, replace=False))
        allsn = [allsn[j] for j in sel]
    cache = {}
    for n, i in allsn:
        if n not in cache:
            cache = {n: rp.load_run(n, full=True)}
        d = cache[n]
        x0 = rp.x0_of(rp.scenario_of(n))
        C = element_contrib(blk, Pt, Pr, x0, d, i)
        cols.append(C.T.astype(np.float32))       # (r, E)
        rhs.append(C.sum(0))
    return np.concatenate(cols, axis=0), np.concatenate(rhs), allsn


def solve_nnls(A, b, n_cand=4000, tol=1e-2, rng=None):
    """Sparse non negative weights ``xi`` with ``A xi ~ b`` (Lawson-Hanson on a candidate set of the columns)."""
    from scipy.optimize import nnls

    E = A.shape[1]
    nrm = np.linalg.norm(A, axis=0)
    cand = np.argsort(nrm)[::-1][:n_cand]
    Ac = A[:, cand].astype(np.float64)
    scale = 1.0 / np.maximum(np.linalg.norm(b), 1e-30)
    t0 = time.time()
    xi_c, rn = nnls(Ac * scale, b * scale, maxiter=20 * len(cand))
    xi = np.zeros(E)
    xi[cand] = xi_c
    res = np.linalg.norm(A @ xi - b) / np.linalg.norm(b)
    return xi, res, time.time() - t0


def main():
    import argparse
    from rom_collect import TRAIN

    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="dent")
    ap.add_argument("--modes", type=int, default=80)
    ap.add_argument("--snap", type=int, default=200)
    ap.add_argument("--cand", type=int, default=4000)
    a = ap.parse_args()
    st = rp.load_static()
    z = np.load(rp.DATA / f"pod_{a.group}.npz")
    Phi = z["Phi"].astype(np.float64)
    Pt, Pr = split_basis(Phi, a.modes)
    prefixes = rp.GROUPS[a.group]
    names = [n for n in TRAIN if n.split("_")[0] in prefixes and (rp.DATA / f"{n}.npz").exists()]
    rng = np.random.default_rng(0)
    t0 = time.time()
    A, b, sn = build_system(names, Pt, Pr, st, a.snap, rng)
    print(f"system {A.shape} from {len(sn)} snapshots in {time.time() - t0:.0f} s; |b| {np.linalg.norm(b):.3g}", flush=True)
    xi, res, tt = solve_nnls(A, b, a.cand)
    nz = np.flatnonzero(xi > 0)
    print(f"ECSW: {len(nz)} elements, training residual {100 * res:.2f} % ({tt:.0f} s), weight sum {xi.sum():.0f} of {A.shape[1]} elements", flush=True)
    np.savez_compressed(rp.DATA / f"ecsw_{a.group}_{a.modes}.npz", xi=xi, elems=nz, modes=a.modes, residual=res)


if __name__ == "__main__":
    main()
