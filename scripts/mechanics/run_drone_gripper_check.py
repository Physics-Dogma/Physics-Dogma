"""Checks of the reduced models of examples/k_drone_delivery/drone_delivery.py (Fin Ray finger, parcel).

    python scripts/mechanics/run_drone_gripper_check.py            # → results/studies/drone_gripper/
    python scripts/mechanics/run_drone_gripper_check.py --no-parcel  # finger checks only (seconds)

1. Fin Ray finger (src/aero/gripper.py): face compliance ``C`` and the residual of the rigid-face fit.
2. Rigid face vs the full finger FEM pressed on a flat, frictionless: (a) a rigid box face pushed in by ``d``
   (active set on the strip nodes), the rigid face must stay parallel, ``N = d / (C_nn - C_nθ² / C_θθ)``;
   (b) a Winkler foundation as stiff as the parcel's contact (``K_n`` 10 to 100 N/mm over the strip): full FEM
   finger + springs against the rigid face with compliance ``C`` on the same springs, and against the model the
   example runs (the finger as a series layer in the contact plus the explicit rigid-face remainder, which at
   steady state is the rigid-face solution).
3. Parcel: CMS-POD reduced model (as the example) against the full linear FEM over the same prescribed hold
   (drone finger faces squeezed in, the parcel's weight taken from a support onto the faces, then the robot
   pads squeezed in): face forces and the deformation.
4. Figure: the finger profile undeformed and under 6 N spread over the strip (full FEM), the rigid face.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

from src.aero.gripper import build_finger, rigid_face_fit  # noqa: E402


def finger_checks(out: dict, log) -> tuple:
    fm, model, w = build_finger(0.005, cache=False, full=True)
    C = fm.C
    P = model.mesh.nodes
    xc = fm.strip[2]
    log(f"finger: {model.mesh.summary()}, {model.mesh.n_dofs} DOF, mass {1e3 * fm.mass:.1f} g, strip "
        f"x = {1e3 * fm.strip[0]:.0f} to {1e3 * fm.strip[1]:.0f} mm, area {1e6 * fm.info['face_area']:.0f} mm²")
    log(f"C (δn, θ, δt per N, M, T):\n{np.array2string(C, precision=5)}")
    log(f"symmetry error {fm.info['symmetry_error']:.1e}; rigid-fit residual (relative RMS) {np.round(fm.fit_residual, 3)}")
    out["finger"] = {"C": C.tolist(), "fit_residual": fm.fit_residual, "mass_kg": fm.mass, "n_dof": fm.n_dof,
                     "face_area_m2": fm.info["face_area"]}
    fem = model.fem
    free = fem.partition.free_dofs
    idx = np.flatnonzero(w)
    ydof = 3 * idx + 1
    loc = -np.ones(fem.n_dof, np.int64)
    loc[free] = np.arange(free.size)
    yl = loc[ydof]
    Kff = fem.K_ff.tocsr()

    # (a) rigid box face, frictionless, pushed in by d over the strip
    d = 1e-3
    act = np.ones(idx.size, bool)
    for _ in range(30):
        c = yl[act]
        rest = np.setdiff1d(np.arange(free.size), c)
        u = np.zeros(free.size)
        u[c] = -d
        rhs = -Kff[rest][:, c] @ u[c]
        u[rest] = spla.spsolve(Kff[rest][:, rest].tocsc(), rhs)
        r = Kff @ u
        fn = -r[yl]  # force of the plane on the node towards -y: compressive positive
        new = (act & (fn >= 0.0)) | (~act & (u[yl] < -d - 1e-12))
        if (new == act).all():
            break
        act = new
    N_full = float(fn[act].sum())
    N_red = d / (C[0, 0] - C[0, 1] ** 2 / C[1, 1])
    log(f"(a) rigid flat pushed in {1e3 * d:.1f} mm: full FEM N = {N_full:.3f} N on {act.mean():.0%} of the strip "
        f"nodes, rigid face N = {N_red:.3f} N ({100 * (N_red / N_full - 1):+.1f} %)")
    out["rigid_flat"] = {"d_m": d, "N_full": N_full, "N_rigid_face": N_red, "contact_fraction": float(act.mean())}

    # (b) Winkler foundation (the parcel's contact) under the strip, pushed in by d
    A = fm.info["face_area"]
    I2 = fm.info["face_I2"]
    out["winkler"] = []
    for Kn in (1.0e4, 2.85e4, 1.0e5):
        kw = Kn / A
        Kw = sp.csr_matrix((kw * w[idx], (yl, yl)), shape=Kff.shape)
        f = np.zeros(free.size)
        f[yl] = -kw * w[idx] * d
        u = spla.spsolve((Kff + Kw).tocsc(), f)
        Nf = float((kw * w[idx] * (d + u[yl])).sum())
        Uf = np.zeros(fem.n_dof)
        Uf[free] = u
        q_full, _ = rigid_face_fit(Uf.reshape(-1, 3), P, w, xc)
        # rigid face with compliance C on the same foundation: N = Kn (d - δn), M = -kw I2 θ, q = C g
        Ar = np.array([[1.0 + Kn * C[0, 0], Kn * C[0, 1]], [kw * I2 * C[1, 0], 1.0 + kw * I2 * C[1, 1]]])
        g = np.linalg.solve(Ar, np.array([Kn * d, 0.0]))
        N_r = float(Kn * (d - (C[0, 0] * g[0] + C[0, 1] * g[1])))
        log(f"(b) Winkler K_n = {Kn / 1e3:.1f} N/mm: full FEM N = {Nf:.3f} N (face δn {1e3 * q_full[0]:.3f} mm, "
            f"θ {q_full[1]:.4f}), rigid face N = {N_r:.3f} N ({100 * (N_r / Nf - 1):+.1f} %)")
        out["winkler"].append({"K_n": Kn, "N_full": Nf, "N_rigid_face": N_r, "q_full": q_full.tolist()})
    return fm, model, w


def parcel_check(out: dict, log, rom=None, n_fixed=None, full=True) -> None:
    from src.aero.delivery_scene import DeliverySettings, ParcelFEM, parcel_material
    from src.grasp.panda_pads import plane_face

    s = DeliverySettings()
    L = np.asarray(s.parcel_size)
    c = np.array([0.5, 0.0, 0.3])
    W = L[1]
    zf = c[2] + 0.5 * L[2] - 0.0325

    def face(name, y, sign, z, half, mu):
        return plane_face([c[0], y, z], [0, -sign, 0.0], mu=mu, name=name, half=half, band=1e-3, e1=[0, 0, 1])

    def faces(gd, gp):
        return [face("drone_left", 0.5 * gd, 1, zf, (0.0325, 0.01), 0.8),
                face("drone_right", -0.5 * gd, -1, zf, (0.0325, 0.01), 0.8),
                face("left", 0.5 * gp, 1, c[2] - s.pad_offset, (0.0089, 0.0089), 0.5),
                face("right", -0.5 * gp, -1, c[2] - s.pad_offset, (0.0089, 0.0089), 0.5)]

    rom = s.rom if rom is None else rom
    n_fixed = s.n_fixed if n_fixed is None else n_fixed
    res = {}
    cases = (("reduced", rom), ("full", None)) if full else (("reduced", rom),)
    for label, rom_k in cases:
        sup = plane_face([c[0], c[1], c[2] - 0.5 * L[2]], [0, 0, 1], mu=0.5, name="support", half=(0.06, 0.06),
                         band=1e-3, e1=[1, 0, 0])
        t0 = time.perf_counter()
        obj = ParcelFEM("box", parcel_material(s), rom=rom_k, n_fixed=n_fixed, dt=0.005,
                        mesh={"size": L.tolist(), "n": list(s.parcel_mesh)}, finger_patch=(0.01, 0.065),
                        pad_z=-s.pad_offset)
        obj.place(sup, faces(W + 0.02, W + 0.02), (c[0], c[1]), np.eye(3))
        t_setup = time.perf_counter() - t0
        rows, walls = [], []
        for k in range(500):
            gd = W + 0.002 - 0.0032 * min(k, 80) / 80          # 1.6 mm per side
            gp = W + 0.02 if k < 250 else max(W - 0.0016, W + 0.02 - 0.0001 * (k - 250))
            sk = sup if k < 100 else sup.moved(sup.center - [0, 0, min(0.003, 2e-6 * 2 ** (k - 100))], sup.R)
            t1 = time.perf_counter()
            st = obj.step(faces(gd, gp), sk)
            walls.append(time.perf_counter() - t1)
            f = st.forces
            rows.append([f["drone_left"].normal, f["drone_right"].normal, f["left"].normal, f["right"].normal,
                         f["drone_left"].force[2] + f["drone_right"].force[2], f["left"].force[2] + f["right"].force[2],
                         f["support"].normal, st.deformation_max])
        res[label] = {"rows": np.array(rows), "X": obj.world_positions() - obj.to_world(obj.X), "setup_s": t_setup,
                      "step_ms": 1e3 * float(np.mean(walls)), "model": obj.describe()["model"]}
        log(f"parcel {label}: {res[label]['model']}, setup {t_setup:.1f} s, {res[label]['step_ms']:.1f} ms per 5 ms step")
    if not full:
        cache = Path(__file__).resolve().parents[2] / "results" / "studies" / "drone_gripper" / "parcel_full.npz"
        with np.load(cache) as d:
            res["full"] = {"rows": d["rows"], "X": d["X"], "step_ms": float(d["step_ms"]), "model": "full"}
    else:
        np.savez(Path(__file__).resolve().parents[2] / "results" / "studies" / "drone_gripper" / "parcel_full.npz",
                 rows=res["full"]["rows"], X=res["full"]["X"], step_ms=res["full"]["step_ms"])
    a, b = res["reduced"]["rows"], res["full"]["rows"]
    names = ["finger N left", "finger N right", "pad N left", "pad N right", "fingers Fz", "pads Fz", "support N",
             "max deformation"]
    out["parcel"] = {"reduced_model": res["reduced"]["model"], "step_ms": {k: v["step_ms"] for k, v in res.items()}}
    for k in (240, 499):
        log(f"  step {k}: " + ", ".join(f"{n} {a[k, i]:.3f} / {b[k, i]:.3f}" for i, n in enumerate(names)))
        out["parcel"][f"step_{k}"] = {n: [float(a[k, i]), float(b[k, i])] for i, n in enumerate(names)}
    du = np.linalg.norm(res["reduced"]["X"] - res["full"]["X"], axis=1)
    um = np.linalg.norm(res["full"]["X"], axis=1).max()
    log(f"  node displacement at the end: max difference {1e3 * du.max():.3f} mm ({du.max() / um:.1%} of the largest)")
    out["parcel"]["displacement_diff_max_mm"] = 1e3 * float(du.max())
    out["parcel"]["displacement_diff_rel"] = float(du.max() / um)


def figure(path: Path, fm, model, w) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = model.mesh.nodes
    g = model.geometry
    A = w.sum()
    f = np.zeros((len(P), 3))
    f[:, 1] = -6.0 * w / A
    U = model.fem.solve(f.reshape(-1)).u.reshape(-1, 3)
    mid = np.abs(P[:, 2] - 0.5 * g.height) < 1e-9
    E = model.mesh.surface_edges
    fig, ax = plt.subplots(1, 1, figsize=(4.4, 6.0), constrained_layout=True)
    s = 10.0
    for e in E:
        if mid[e].all():
            ax.plot(1e3 * P[e, 1], -1e3 * P[e, 0], color="0.75", lw=0.6)
            ax.plot(1e3 * (P[e, 1] + s * U[e, 1]), -1e3 * (P[e, 0] + s * U[e, 0]), color="r", lw=0.8)
    q = fm.C @ np.array([6.0, 0.0, 0.0])
    x = np.linspace(fm.strip[0], fm.strip[1], 2)
    ax.plot(1e3 * (g.width - s * (q[0] + q[1] * (x - fm.strip[2]))), -1e3 * x, color="#0000FF", lw=1.5)
    ax.set_xlabel("y [mm] (front face at right)")
    ax.set_ylabel("x [mm] (root at 0)")
    ax.set_title("Fin Ray finger under 6 N over the strip\n(full FEM red, rigid face blue, ×10)", fontsize=10)
    ax.set_aspect("equal")
    for sp_ in ax.spines.values():
        sp_.set_color("0.6")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/studies/drone_gripper")
    ap.add_argument("--no-parcel", action="store_true")
    ap.add_argument("--rom", type=int, default=None, help="static CMS-POD modes of the parcel (default: the example's)")
    ap.add_argument("--n-fixed", type=int, default=None, help="interior modes of the parcel (default: the example's)")
    ap.add_argument("--no-full", action="store_true", help="compare with the stored full-model run (parcel_full.npz)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines, out = [], {}

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    fm, model, w = finger_checks(out, log)
    figure(out_dir / "finger_deflection.png", fm, model, w)
    if not args.no_parcel:
        parcel_check(out, log, args.rom, args.n_fixed, not args.no_full)
    (out_dir / "summary.json").write_text(json.dumps(out, indent=1))
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
