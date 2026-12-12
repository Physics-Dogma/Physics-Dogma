"""Stage 2 of the reduced can model: POD basis of the displacement and rotation snapshots and its projection error on held-out runs.

    python examples/d_can_crush/rom_pod.py --study          # basis from the training runs, energy table, projection error on the held-out runs

The generalised displacement of a snapshot is ``[u; L theta]`` (3N translations of the nodes from the undeformed can, 3N accumulated rotations times
a length L = 1.5 mm), weighted with the lumped nodal masses, so the POD is the optimal basis in the kinetic energy norm. Rigid motion of the can on the
table (a few mm of slide, a degree of tilt) stays in the data and is spanned by the first modes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

DATA = HERE / "results" / "rom_data"
LENGTH = 1.5e-3      # length that scales the rotations to the units of the displacements


SCN = {"dent": "dent", "upright": "upright", "side": "side", "poke": "dent_poke", "val_dent": "dent", "val_upright": "upright", "val_side": "side", "val_poke": "dent_poke"}


def scenario_of(name: str) -> str:
    return SCN[name.split("_")[0] if name.startswith("val") is False else name]


def x0_of(scn: str):
    """Undeformed node positions (shell frame) of a scenario (cached in results/rom_data/x0_<scenario>.npy)."""
    p = DATA / f"x0_{scn}.npy"
    if not p.exists():
        import can_crush as cc

        o = dict(cc.DEFAULTS)
        o["backend"] = "warp"
        np.save(p, cc.Sim(scn, o).world.m.x0)
    return np.load(p)


def nodal_normals(x, quads):
    """Area weighted unit normals of the nodes (from the element diagonals, as the element frame)."""
    xe = x[quads]
    n = np.cross(xe[:, 2] - xe[:, 0], xe[:, 3] - xe[:, 1])
    out = np.zeros_like(x)
    for k in range(4):
        np.add.at(out, quads[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


def rotation_field(x0, x, quads):
    """Tangential rotation vector (N, 3) that turns the nodal normal of the undeformed can into the one of the deformed can (no drilling part)."""
    n0, n1 = nodal_normals(x0, quads), nodal_normals(x, quads)
    ax = np.cross(n0, n1)
    s = np.linalg.norm(ax, axis=1)
    ang = np.arctan2(s, np.sum(n0 * n1, axis=1))
    return ax / np.maximum(s, 1e-30)[:, None] * ang[:, None]


def load_static():
    s = np.load(DATA / "static_dent.npz", allow_pickle=False)
    return {k: s[k] for k in s.files}


def load_run(name: str, full: bool = False):
    z = np.load(DATA / f"{name}.npz", allow_pickle=False)
    keys = z.files if full else ("u", "th", "t", "F", "s", "phase", "body_p", "body_R", "full_idx")
    return {k: z[k] for k in keys}


def weights(st):
    """sqrt of the nodal mass for the 6N generalised coordinates [u; L theta]."""
    sm = np.sqrt(st["mass"])
    return np.concatenate([np.repeat(sm, 3), np.repeat(sm, 3)])


def generalized(name, st, stride=1):
    """[u; L theta] (K, 6N) of a run: the displacements and the geometric rotation field of every snapshot."""
    d = load_run(name)
    x0 = x0_of(scenario_of(name))
    U = d["u"][::stride].astype(np.float64)
    TH = np.array([rotation_field(x0, x0 + u, st["quads"]) for u in U]) * LENGTH
    return np.concatenate([U.reshape(len(U), -1), TH.reshape(len(U), -1)], axis=1).astype(np.float32)


def snapshot_matrix(names, st, stride=1):
    return np.concatenate([generalized(n, st, stride) for n in names], axis=0)       # (K, 6N)


def build_basis(names, st, stride=2, n_max=300, normalize=False):
    """POD (method of snapshots on the mass weighted data). Returns Phi (6N, r) orthonormal in the mass norm (columns are in physical units, ``Phi.T @ M
    @ Phi = I``), the singular values, and the number of snapshots."""
    W = weights(st)
    S = snapshot_matrix(names, st, stride) * W[None, :].astype(np.float32)      # (K, 6N) weighted
    K = len(S)
    if normalize:      # every snapshot has unit norm: the small, local deformations of the first contact enter the basis as much as the large final shapes
        S = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)
    G = (S.astype(np.float64) @ S.T.astype(np.float64))
    lam, V = np.linalg.eigh(G)
    order = np.argsort(lam)[::-1][:n_max]
    lam, V = np.maximum(lam[order], 0.0), V[:, order]
    sv = np.sqrt(lam)
    keep = sv > 1e-10 * sv[0]
    Phi_w = (S.T.astype(np.float64) @ V[:, keep]) / sv[keep][None, :]            # (6N, r) orthonormal (weighted)
    return Phi_w / W[:, None], sv, K


def energy_modes(sv, fracs=(0.99, 0.999, 0.9999)):
    e = np.cumsum(sv**2) / np.sum(sv**2)
    return {f: int(np.searchsorted(e, f) + 1) for f in fracs}


def project(Phi, st, S_run):
    """Mass weighted projection of the generalised displacements ``S_run`` (K, 6N) on the basis."""
    W = weights(st)
    q = (S_run * W[None, :]) @ (Phi * W[:, None])
    return q, q @ Phi.T


def projection_error(Phi, st, name, n):
    S = generalized(name, st).astype(np.float64)
    u = S[:, :S.shape[1] // 2]
    q, Sh = project(Phi[:, :n], st, S)
    N = u.shape[1] // 3
    du = (S[:, :3 * N] - Sh[:, :3 * N]).reshape(-1, N, 3)
    um = u.reshape(-1, N, 3)
    err_node = np.linalg.norm(du, axis=2).max(axis=1)           # per snapshot: largest nodal displacement error
    umax = np.linalg.norm(um, axis=2).max()                      # largest displacement of the run
    return dict(max_err_over_max_u=float(err_node.max() / umax), final_err_over_max_u=float(err_node[-1] / umax), umax_mm=float(umax * 1e3),
                rot_err=float(np.abs(S[:, 3 * N:] - Sh[:, 3 * N:]).max() / max(np.abs(S[:, 3 * N:]).max(), 1e-30)))


GROUPS = {"upright": ["upright"], "dent": ["dent"], "side": ["side"], "poke": ["poke"], "can3": ["upright", "dent", "poke"]}


def main():
    import argparse
    from rom_collect import TRAIN

    ap = argparse.ArgumentParser()
    ap.add_argument("--study", action="store_true")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--groups", nargs="*", default=list(GROUPS))
    ap.add_argument("--normalize", action="store_true")
    a = ap.parse_args()
    st = load_static()
    for g in a.groups:
        prefixes = GROUPS[g]
        train = [n for n in TRAIN if n.split("_")[0] in prefixes and (DATA / f"{n}.npz").exists()]
        Phi, sv, K = build_basis(train, st, a.stride, normalize=a.normalize)
        print(f"== basis {g}: runs {train}, snapshots {K}, modes {Phi.shape[1]}, energy modes {energy_modes(sv)}", flush=True)
        np.savez_compressed(DATA / (f"pod_{g}_norm.npz" if a.normalize else f"pod_{g}.npz"), Phi=Phi.astype(np.float32), sv=sv)
        for p in prefixes:
            v = f"val_{p}"
            for nm in (10, 20, 40, 80, 160):
                if nm <= Phi.shape[1]:
                    e = projection_error(Phi, st, v, nm)
                    print(f"   {v} {nm:3d} modes: max error {100 * e['max_err_over_max_u']:.1f} % of max |u| ({e['umax_mm']:.1f} mm), end {100 * e['final_err_over_max_u']:.1f} %, rotation {100 * e['rot_err']:.0f} %", flush=True)


if __name__ == "__main__":
    main()
