"""Fin Ray finger: mesh, exterior condensation (exactness) and wrapping vs a solid bar.

    python scripts/mechanics/run_finray_check.py                # → results/studies/finray/

1. Mesh summary; volume against the analytic profile area × H (untilted ribs only).
2. Condensation onto the exterior nodes (front, back, tip faces), production mesh:
   the full-FEM field must satisfy the condensed equations, ``K̂ u_m = f̂``, and the
   condensed DOFs rebuilt from ``u_m`` must equal the full field (inner-face contacts and
   self-weight). Coarse mesh: the dense ``K̂`` solved directly against the full FEM.
3. Wrapping: 1 N push (−y) on the front face at x = L/2. Ratio of the front-face tip
   displacement to the contact-point displacement, Fin Ray vs the solid bar of
   configs/fem.yaml (a cantilever under a mid-span load has tip/contact = 2.5).
4. Figure: mid-thickness profile, undeformed and deformed, kept vs condensed nodes.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.fem.condensation import ExteriorCondensation  # noqa: E402
from src.fem.finger_model import FingerFEMModel  # noqa: E402
from src.geometry.finray import exterior_nodes  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def profile_area(g) -> float:
    """Analytic x–y area of the untilted Fin Ray profile (walls + base + ribs + tip cap)."""
    L, W = g.length, g.width
    outer = W * L - (W - g.tip_width) * L / 2  # ∫ (W − y_b(x)) dx

    def gap_h(x):  # open-gap height, linear in x
        return W - g.front_wall - g.back_wall - g.back_outer_y(x)

    gap = sum(0.5 * (gap_h(a) + gap_h(b)) * (b - a) for a, b, solid in g.solid_segments() if not solid)
    return outer - gap


def front_node(model, x) -> int:
    p, g = model.mesh.nodes, model.geometry
    return int(np.argmin(np.linalg.norm(p - np.array([x, g.width, 0.5 * g.height]), axis=1)))


def push(model, xr: float, magnitude: float = 1.0):
    g = model.geometry
    return model.contact.normal_load_vector(np.array([xr * g.length, g.width, 0.5 * g.height]), magnitude)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/fem_finray.yaml")
    ap.add_argument("--out", default="results/studies/finray")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    t0 = time.perf_counter()
    model = FingerFEMModel.from_config(cfg)
    g, mesh = model.geometry, model.mesh
    log(f"Fin Ray finger: L={g.length*1e3:.0f} mm, base W={g.width*1e3:.0f} mm, H={g.height*1e3:.0f} mm, "
        f"tip {g.tip_width*1e3:.0f} mm, walls {g.front_wall*1e3:.1f}/{g.back_wall*1e3:.1f} mm, "
        f"{g.n_ribs} ribs × {g.rib_thickness*1e3:.1f} mm at {g.rib_angle_deg:g}°; "
        f"E={model.material.youngs_modulus:.2e} Pa, nu={model.material.poisson_ratio}, root clamped")
    log(f"mesh: {mesh.summary()}, {mesh.n_dofs} DOF (built + factorised in {time.perf_counter()-t0:.1f} s), "
        f"min element volume {mesh.volumes().min():.2e} m^3")
    if not g.rib_angle_deg:
        v_ana = profile_area(g) * g.height
        log(f"volume: mesh {mesh.total_volume()*1e6:.4f} cm^3, analytic {v_ana*1e6:.4f} cm^3, "
            f"rel diff {abs(mesh.total_volume()/v_ana-1):.1e}")

    # ---- condensation, production mesh (operator form)
    t0 = time.perf_counter()
    cond = ExteriorCondensation.build(model.fem, exterior_nodes(mesh, g))
    log(f"condensation: kept {len(cond.kept_nodes)} exterior nodes ({cond.n_kept} DOF), condensed "
        f"{cond.n_condensed} DOF ({100*cond.n_condensed/(cond.n_kept+cond.n_condensed):.0f} % of free DOF), "
        f"built in {time.perf_counter()-t0:.1f} s")
    model.restrict_contact_surface("side_pos_y")
    log("")
    log("1 N normal push on the front face (−y), mid-height. Condensed equations on the full-FEM field:")
    log(f"{'x/L':>6} {'|K̂u_m−f̂|/|f̂|':>15} {'recover err':>12} {'|u|max [mm]':>12} {'contact [mm]':>13} {'tip u_y [mm]':>13}")
    itip = front_node(model, g.length)
    worst = 0.0
    for xr in (0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
        f, c = push(model, xr)
        u = model.fem.solve(f).u.reshape(-1)
        fh = cond.condense_load(f)
        e_eq = np.linalg.norm(cond.apply(u[cond.m]) - fh) / np.linalg.norm(fh)
        e_rec = np.linalg.norm(cond.recover(u[cond.m], f) - u) / np.linalg.norm(u)
        worst = max(worst, e_eq, e_rec)
        U = u.reshape(-1, 3)
        log(f"{xr:6.2f} {e_eq:15.1e} {e_rec:12.1e} {1e3*np.abs(U).max():12.3f} "
            f"{1e3*(c.barycentric@U[c.node_indices])[1]:+13.3f} {1e3*U[itip,1]:+13.3f}")
    fg = model.fem.body_force_vector(np.array([0.0, 0.0, -9.80665]))
    ug = model.fem.solve(fg).u.reshape(-1)
    fh = cond.condense_load(fg)
    e_eq = np.linalg.norm(cond.apply(ug[cond.m]) - fh) / np.linalg.norm(fh)
    e_rec = np.linalg.norm(cond.recover(ug[cond.m], fg) - ug) / np.linalg.norm(ug)
    worst = max(worst, e_eq, e_rec)
    log(f"self-weight (−z): {e_eq:.1e} / {e_rec:.1e}, max sag {1e3*np.abs(ug).max():.3f} mm, "
        f"mass {model.material.density*mesh.total_volume()*1e3:.1f} g")

    # ---- condensation, coarse mesh (dense K̂ solved directly)
    cc = copy.deepcopy(cfg)
    cc["mesh"].update(element_size=0.003, nz=2, n_cavity=4)
    coarse = FingerFEMModel.from_config(cc)
    coarse.restrict_contact_surface("side_pos_y")
    t0 = time.perf_counter()
    ccond = ExteriorCondensation.build(coarse.fem, exterior_nodes(coarse.mesh, coarse.geometry))
    ccond.dense()
    tc = time.perf_counter() - t0
    e_dense = 0.0
    for xr in (0.3, 0.6, 0.9):
        f, _ = push(coarse, xr)
        e_dense = max(e_dense, np.linalg.norm(ccond.solve(f).reshape(-1) - coarse.fem.solve(f).u.reshape(-1))
                      / np.linalg.norm(coarse.fem.solve(f).u))
    worst = max(worst, e_dense)
    log(f"coarse mesh ({coarse.mesh.n_dofs} DOF, {ccond.n_kept} kept): dense K̂ ({tc:.1f} s) solve vs full FEM, "
        f"max rel err {e_dense:.1e}")
    log(f"worst relative error, all condensation checks: {worst:.1e}")

    # ---- wrapping vs solid bar
    log("")
    rect = FingerFEMModel.from_config(load_config("configs/fem.yaml"))
    rect.restrict_contact_surface("side_pos_y")
    fr, cr = push(rect, 0.5)
    ur = rect.fem.solve(fr).u
    f5, c5 = push(model, 0.5)
    u5 = model.fem.solve(f5).u
    log("1 N push (−y) at x = L/2, front-face displacement u_y (+ = toward the object):")
    for name, mdl, u, c in (("Fin Ray", model, u5, c5), ("solid bar 100×20×10 mm", rect, ur, cr)):
        uc = float((c.barycentric @ u[c.node_indices])[1])
        ut = float(u[front_node(mdl, mdl.geometry.length), 1])
        log(f"  {name:24s}: contact {1e3*uc:+.3f} mm, tip {1e3*ut:+.3f} mm, tip/contact {ut/uc:.2f}")

    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    plot(model, cond, u5, c5, rect, ur, out / "finray_profile.png")
    print(f"→ {out}")


def plot(model, cond, u, c, rect, ur, path: Path, scale: float = 5.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mesh, g = model.mesh, model.geometry
    p = mesh.nodes
    zmid = np.isclose(p[:, 2], p[np.argmin(np.abs(p[:, 2] - 0.5 * g.height)), 2])
    kept = np.zeros(mesh.n_nodes, bool)
    kept[cond.kept_nodes] = True
    E = mesh.element_edges
    on = zmid[E[:, 0]] & zmid[E[:, 1]]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for ax, (title, P) in zip(axes[:2], [("Fin Ray mesh (mid-thickness)", p),
                                          (f"1 N push at x = L/2, displacement ×{scale:g}", p + scale * u)]):
        for a, b in E[on]:
            ax.plot(1e3 * P[[a, b], 0], 1e3 * P[[a, b], 1], color="0.8", lw=0.5)
        ax.scatter(1e3 * P[zmid & ~kept, 0], 1e3 * P[zmid & ~kept, 1], s=2, color="0.55",
                   label="condensed (ribs, base, wall interior)")
        ax.scatter(1e3 * P[zmid & kept, 0], 1e3 * P[zmid & kept, 1], s=3, color="#0000FF", label="kept (exterior)")
        ax.set_title(title)
        ax.set_xlabel("length x [mm]")
        ax.set_ylabel("grasp direction y [mm]")
        ax.set_aspect("equal")
    xc = 1e3 * c.position
    axes[1].annotate("", xy=(xc[0], xc[1] + 1e3 * scale * u[c.nearest_node, 1]), xytext=(xc[0], xc[1] + 10),
                     arrowprops=dict(arrowstyle="->", color="#000000"))
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)

    ax = axes[2]
    for mdl, U, label, col in ((model, u, "Fin Ray", "#0000FF"), (rect, ur, "solid bar", "#C62828")):
        q, gg = mdl.mesh.nodes, mdl.geometry
        line = np.nonzero((np.abs(q[:, 1] - gg.width) < 1e-9) & np.isclose(q[:, 2], q[np.argmin(np.abs(q[:, 2] - 0.5 * gg.height)), 2]))[0]
        line = line[np.argsort(q[line, 0])]
        ax.plot(1e3 * q[line, 0], 1e3 * U[line, 1], color=col, lw=1.8, ls="-" if label == "Fin Ray" else "--", label=label)
    ax.axhline(0.0, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel("length x [mm]")
    ax.set_ylabel("front-face displacement u_y [mm]")
    ax.set_title("front face under a 1 N push at x = L/2")
    ax.legend(frameon=False, fontsize=8)
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
