#!/usr/bin/env python
"""Sandwich cantilever: 3D quadratic FEM (H20) against sandwich beam theory (Allen 1969), core shear included.

Aluminium face sheets on a foam core, clamped at x = 0, tip shear load P as a uniform traction on the end face. Three
spans give a core-shear share of the tip deflection from about 20 to 70 %, so the check tests the shear deformation of
the core, which a plain Timoshenko check of a homogeneous beam does not.

Theory (H. G. Allen, *Analysis and Design of Structural Sandwich Panels*, Pergamon 1969, ch. 2 and 3):

* thin faces:  delta = P L^3 / (3 D) + P L / S,  D = E_f b t d^2 / 2 + E_c b c^3 / 12,  S = G_c b d^2 / c,  d = c + t;
* thick faces (the faces' own bending stiffness D_f = 2 E_f b t^3 / 12 resists the core shear near the clamp; derived
  below for the cantilever, reduces to the thin-face formula when D_f -> 0):
      w = w_b + w_s,  D_0 w_b'' + D_f w'' = P (L - x),  S w_s' = -D_0 w_b''',
      clamp: w_b = w_b' = w_s = 0, w' = 0 (faces clamped);  tip: moments of the sandwich and of the faces zero.
  With y = w_b'' and alpha^2 = S (D_0 + D_f) / (D_f D_0):  y = P (L - x) / D + A cosh(alpha x) + B sinh(alpha x),
  B = P / (D alpha), A = -B tanh(alpha L), D = D_0 + D_f;
  delta = int_0^L (L - x) y dx + (D_0 / S) y(0).
  The thick-face form is the reference; the thin-face value is reported too.

FEM: the package's H20 elements (``src/fem``), structured mesh with the z levels graded so that each face sheet has
its own element layers; per-element material (face or core) by assembling the two element sets separately. Three
mesh levels per span; Richardson extrapolation of the two finest gives the converged FEM value.

Run:  python scripts/mechanics/run_sandwich_beam_verification.py      -> results/studies/sandwich_beam/
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fem.assembly import assemble_global_stiffness  # noqa: E402
from src.fem.boundary import clamp_nodes  # noqa: E402
from src.fem.loads import total_force_on_plane  # noqa: E402
from src.fem.material import LinearElasticMaterial  # noqa: E402
from src.geometry.finger import FingerGeometry, make_rectangular_finger_mesh  # noqa: E402

OUT = ROOT / "results/studies/sandwich_beam"

FACE = LinearElasticMaterial(70e9, 0.33, name="aluminium")         # handbook aluminium alloy
CORE = LinearElasticMaterial(100e6, 0.30, name="foam core")        # isotropic stand-in near a 100 kg/m3 PVC foam
B, C, T = 0.050, 0.020, 0.001     # [m] width, core thickness, face thickness
P_LOAD = 100.0                    # [N] tip load
SPANS = [0.15, 0.25, 0.50]        # [m]


def theory(L, P=P_LOAD):
    Ef, Ec = FACE.E, CORE.E
    Gc = Ec / (2 * (1 + CORE.poisson_ratio))
    d = C + T
    D0 = Ef * B * T * d**2 / 2 + Ec * B * C**3 / 12
    Df = 2 * Ef * B * T**3 / 12
    S = Gc * B * d**2 / C
    thin = P * L**3 / (3 * D0) + P * L / S
    D = D0 + Df
    alpha = np.sqrt(S * D / (Df * D0))
    Bc = P / (D * alpha)
    x = np.linspace(0, L, 200001)
    # A cosh + B sinh with A = -B tanh(alpha L) equals -B sinh(alpha (L - x)) / cosh(alpha L), written with decaying
    # exponentials (alpha L is large; the direct form cancels catastrophically)
    yh = -Bc * (np.exp(-alpha * x) - np.exp(-alpha * (2 * L - x))) / (1 + np.exp(-2 * alpha * L))
    y = P * (L - x) / D + yh
    wb = np.trapezoid((L - x) * y, x)
    ws = D0 / S * y[0]
    thick = wb + ws
    return dict(L=L, thin=thin, thick=thick, bending_thin=P * L**3 / (3 * D0), shear_thin=P * L / S,
                shear_share_thin=(P * L / S) / thin, D0=D0, Df=Df, S=S, alpha_L=alpha * L, Gc=Gc)


def graded_mesh(L, nx, ny, nf, nc):
    """H20 mesh, nf element layers per face sheet and nc in the core (z levels mapped piecewise linearly)."""
    nz = 2 * nf + nc
    H = C + 2 * T
    mesh = make_rectangular_finger_mesh(FingerGeometry(L, B, H), nx, ny, nz, tet_fraction=0.0)
    levels_u = np.linspace(0, H, nz + 1)
    levels = np.concatenate([np.linspace(0, T, nf + 1), np.linspace(T, T + C, nc + 1)[1:],
                             np.linspace(T + C, H, nf + 1)[1:]])
    mesh.nodes[:, 2] = np.interp(mesh.nodes[:, 2], levels_u, levels)
    assert mesh.n_ties == 0 and mesh.n_tets == 0
    return mesh


def solve(L, nx, ny, nf, nc):
    t0 = time.time()
    mesh = graded_mesh(L, nx, ny, nf, nc)
    hexes = mesh.hexes
    zc = mesh.nodes[hexes, 2].mean(axis=1)
    core = (zc > T) & (zc < T + C)
    K = assemble_global_stiffness(mesh.nodes, [hexes[~core]], FACE) + \
        assemble_global_stiffness(mesh.nodes, [hexes[core]], CORE)
    part = clamp_nodes(mesh.n_nodes, mesh.nodes_on_plane(0, 0.0))
    f = total_force_on_plane(mesh, 0, L, [0.0, 0.0, -P_LOAD])
    free = np.setdiff1d(np.arange(3 * mesh.n_nodes), part.fixed_dofs)
    u = np.zeros(3 * mesh.n_nodes)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    tip = mesh.nodes_on_plane(0, L)
    delta = -float(u.reshape(-1, 3)[tip, 2].mean())
    reaction = (K @ u - f).reshape(-1, 3)[part.fixed_dofs[::3] // 3].sum(axis=0)
    h = (L / nx * B / ny * (C / nc)) ** (1 / 3)
    return dict(L=L, mesh=[nx, ny, nf, nc], n_dofs=int(3 * mesh.n_nodes), delta=delta, h_char=h,
                reaction_z=float(reaction[2]), time_s=time.time() - t0)


def theory_profiles(L, xs, zeta, P=P_LOAD):
    """Sandwich beam theory at section x = xs (zeta: height above the mid-plane): strain, axial stress, shear stress.
    M = P (L - xs) (top in tension), shear force -P; flexural rigidity D = sum of E I of the layers (Allen eq. 2.1, faces'
    own bending included); sigma = M E zeta / D; tau = -(P / D) int_zeta^{H/2} E z dz (Allen eq. 2.4, exact for layers)."""
    Ef, Ec = FACE.E, CORE.E
    d, H = C + T, C + 2 * T
    D = Ef * B * T**3 / 6 + Ef * B * T * d**2 / 2 + Ec * B * C**3 / 12
    M = P * (L - xs)
    E = np.where(np.abs(zeta) > C / 2, Ef, Ec)
    eps = M * zeta / D
    in_face = np.abs(zeta) > C / 2
    tau = np.where(in_face, Ef / 2 * (H**2 / 4 - zeta**2),
                   Ef / 2 * (H**2 / 4 - C**2 / 4) + Ec / 2 * (C**2 / 4 - zeta**2))
    return dict(eps=eps, sigma=E * eps, tau=-P / D * tau)


def stress_field(L=0.25, nx=100, ny=6, nf=4, nc=12):
    """Element-mean strain and stress of the cantilever (one fine mesh) for the stress figure."""
    mesh = graded_mesh(L, nx, ny, nf, nc)
    hexes = mesh.hexes
    zc = mesh.nodes[hexes, 2].mean(axis=1)
    core = (zc > T) & (zc < T + C)
    Kf, Ef_data = assemble_global_stiffness(mesh.nodes, [hexes[~core]], FACE, return_element_data=True)
    Kc, Ec_data = assemble_global_stiffness(mesh.nodes, [hexes[core]], CORE, return_element_data=True)
    part = clamp_nodes(mesh.n_nodes, mesh.nodes_on_plane(0, 0.0))
    f = total_force_on_plane(mesh, 0, L, [0.0, 0.0, -P_LOAD])
    free = np.setdiff1d(np.arange(3 * mesh.n_nodes), part.fixed_dofs)
    u = np.zeros(3 * mesh.n_nodes)
    u[free] = spla.spsolve((Kf + Kc)[free][:, free].tocsc(), f[free])
    from src.fem.stress import element_strains
    out = []
    for sel, data, mat in [(~core, Ef_data, FACE), (core, Ec_data, CORE)]:
        eps = element_strains(data.B[0], hexes[sel], u)
        sig = eps @ mat.stiffness_matrix().T
        cen = mesh.nodes[hexes[sel]].mean(axis=1)
        out.append(np.column_stack([cen, eps, sig]))
    a = np.concatenate(out)              # columns: x y z | eps(6) | sig(6), Voigt xx yy zz xy yz xz
    tip = -float(u.reshape(-1, 3)[mesh.nodes_on_plane(0, L), 2].mean())
    return dict(L=L, cen=a[:, :3], eps=a[:, 3:9], sig=a[:, 9:15], tip=tip, mesh=[nx, ny, nf, nc],
                n_dofs=int(3 * mesh.n_nodes))


def plot_stress(fs):
    """Von Mises stress: (a) side-face map with the mesh, log colour scale; (b) through the thickness at mid-span;
    (c) along the span in the top face and at the core mid-height. Theory: sandwich beam theory, where only sigma_xx
    and tau_xz exist, so von Mises = sqrt(sigma^2 + 3 tau^2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from src.fem.stress import von_mises
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    L, cen, sig = fs["L"], fs["cen"], fs["sig"]
    vm = von_mises(sig)
    H = C + 2 * T
    nx, ny, nf, nc = fs["mesh"]
    ys = np.unique(np.round(cen[:, 1], 9))
    ymid = ys[np.argmin(np.abs(ys - B / 2))]
    side = np.isclose(cen[:, 1], ymid)
    xs_u, zs_u = np.unique(np.round(cen[side, 0], 9)), np.unique(np.round(cen[side, 2], 9))
    zl = np.concatenate([np.linspace(0, T, nf + 1), np.linspace(T, T + C, nc + 1)[1:], np.linspace(T + C, H, nf + 1)[1:]])
    xl = np.linspace(0, L, nx + 1)

    def theory_vm(x, zeta):
        t = theory_profiles(L, x, zeta)
        return np.sqrt(t["sigma"] ** 2 + 3 * t["tau"] ** 2)

    fig = plt.figure(figsize=(12.0, 8.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    grid = np.full((len(zs_u), len(xs_u)), np.nan)
    grid[np.searchsorted(zs_u, np.round(cen[side, 2], 9)), np.searchsorted(xs_u, np.round(cen[side, 0], 9))] = 1e-6 * vm[side]
    # log scale from 1/10 of the core level to the 99th percentile: the core (about 100x below the faces) sits in
    # the middle of the scale; a multi-hue sequential map so that low values are coloured too, not near white
    core_level = np.nanmedian(grid[(zs_u > T) & (zs_u < T + C)])
    lo, hi = 0.1 * core_level, np.nanpercentile(grid, 99)
    m = ax.pcolormesh(1e3 * xl, 1e3 * (zl - H / 2), grid, cmap="YlOrRd", norm=LogNorm(lo, hi), shading="flat",
                      edgecolors="#9A9A9A", linewidth=0.08)
    ax.set_xlabel("Distance from the clamp (mm)")
    ax.set_ylabel("Height (mm)")
    ax.set_title(f"(a) FEM von Mises stress, side face at mid-width, with the mesh (H20, {nx} x {ny} x "
                 f"({nf} + {nc} + {nf}) elements)\nclamp at left, {P_LOAD:.0f} N down at the tip; height drawn 3x",
                 loc="left", fontsize=9.5)
    ax.set_aspect(3.0)
    fig.colorbar(m, ax=ax, fraction=0.025, pad=0.01, extend="both",
                 label="MPa, log scale")
    # (b) through the thickness at mid-span
    xsec = xs_u[np.argmin(np.abs(xs_u - L / 2))]
    sec = np.isclose(cen[:, 0], xsec)
    zz = np.unique(np.round(cen[sec, 2], 9))
    fem_z = np.array([vm[sec][np.isclose(cen[sec, 2], z)].mean() for z in zz])
    zt = np.linspace(-H / 2, H / 2, 4001)
    ax = fig.add_subplot(gs[1, 0])
    for zb in [-C / 2, C / 2]:
        ax.axhline(1e3 * zb, color="#B0B0B0", lw=0.6, ls=":")
    ax.plot(1e-6 * theory_vm(xsec, zt), 1e3 * zt, color="#000000", lw=1.3, label="Sandwich beam theory")
    ax.plot(1e-6 * fem_z, 1e3 * (zz - H / 2), "o", color="#0000FF", ms=4, mfc="none", mew=1.1,
            label="FEM, element means over the width")
    ax.set_xscale("log")
    ax.set_xlabel("Von Mises stress (MPa, log scale)")
    ax.set_ylabel("Height above mid-plane (mm)")
    ax.set_title(f"(b) Through the thickness at x = {1e3 * xsec:.0f} mm", loc="left", fontsize=9.5)
    ax.text(0.97, 0.5, "core", transform=ax.transAxes, ha="right", va="center", color="#555555", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.08))
    # (c) along the span: top face mid-thickness and core mid-height, FEM averaged over the width
    ax = fig.add_subplot(gs[1, 1])
    out = {}
    for name, zf, mk in [("top face", T + C + T / 2, "o"), ("core mid-height", T + C / 2, "s")]:
        zsel = zs_u[np.argmin(np.abs(zs_u - zf))]
        rows = np.isclose(cen[:, 2], zsel)
        xx = np.unique(np.round(cen[rows, 0], 9))
        fem_x = np.array([vm[rows][np.isclose(cen[rows, 0], x)].mean() for x in xx])
        xt = np.linspace(0, L, 1001)
        ax.plot(1e3 * xt, 1e-6 * theory_vm(xt, np.full_like(xt, zsel - H / 2)), color="#000000", lw=1.3)
        ax.plot(1e3 * xx[::3], 1e-6 * fem_x[::3], mk, color="#0000FF", ms=4, mfc="none", mew=1.0)
        ax.text(1e3 * L * 0.55, 1e-6 * theory_vm(np.array([0.5 * L]), np.array([zsel - H / 2]))[0] * 1.35, name,
                fontsize=9, color="#555555")
        th = theory_vm(xx, np.full_like(xx, zsel - H / 2))
        mid = (xx > 0.2 * L) & (xx < 0.8 * L)
        out[name] = float(np.max(np.abs(fem_x[mid] / th[mid] - 1)))
    ax.set_yscale("log")
    ax.set_xlabel("Distance from the clamp (mm)")
    ax.set_ylabel("Von Mises stress (MPa, log scale)")
    ax.set_title("(c) Along the span (black: theory, blue: FEM)", loc="left", fontsize=9.5)
    fig.savefig(OUT / "sandwich_stress.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "sandwich_stress.pdf", bbox_inches="tight")
    plt.close(fig)
    zc = np.abs(zz - H / 2)
    th_z = theory_vm(xsec, zz - H / 2)
    return dict(section_x=float(xsec),
                vm_faces_max_rel_err=float(np.max(np.abs(fem_z[zc > C / 2] / th_z[zc > C / 2] - 1))),
                vm_core_max_rel_err=float(np.max(np.abs(fem_z[zc < C / 2] / th_z[zc < C / 2] - 1))),
                vm_along_span_max_rel_err_20_to_80pct=out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--stress" in sys.argv:
        fs = stress_field()
        e = plot_stress(fs)
        e.update(tip_mm=1e3 * fs["tip"], mesh=fs["mesh"], n_dofs=fs["n_dofs"])
        (OUT / "stress_metrics.json").write_text(json.dumps(e, indent=1))
        print(json.dumps(e, indent=1))
        return
    if "--plot-only" in sys.argv:
        plot(json.loads((OUT / "metrics.json").read_text())["cases"])
        return
    rows = []
    for L in SPANS:
        th = theory(L)
        lv = []
        for k in [1, 2, 3]:
            nx = int(round(20 * k * L / 0.15))
            r = solve(L, nx, 2 * k, k, 2 * k)
            lv.append(r)
            print(f"L={L} mesh {r['mesh']} dofs {r['n_dofs']} delta {1e3 * r['delta']:.5f} mm  "
                  f"vs thick {100 * (r['delta'] / th['thick'] - 1):+.2f} %  thin {100 * (r['delta'] / th['thin'] - 1):+.2f} %  "
                  f"Rz {r['reaction_z']:.3f}  {r['time_s']:.1f} s", flush=True)
        # Richardson with the observed order of the three levels (refinement ratio 1.5 then 1.33 in h: use h_char)
        h = np.array([x["h_char"] for x in lv]); dl = np.array([x["delta"] for x in lv])
        p = 2.0
        r21 = (h[1] / h[2]) ** p
        rich = (r21 * dl[2] - dl[1]) / (r21 - 1)
        rows.append(dict(theory=th, levels=lv, richardson_p2=rich,
                         err_finest_thick=dl[2] / th["thick"] - 1, err_richardson_thick=rich / th["thick"] - 1,
                         err_finest_thin=dl[2] / th["thin"] - 1))
        print(f"  theory thin {1e3 * th['thin']:.5f} mm thick {1e3 * th['thick']:.5f} mm (shear share "
              f"{100 * th['shear_share_thin']:.0f} %, alpha L {th['alpha_L']:.0f}); Richardson {1e3 * rich:.5f} mm "
              f"-> {100 * rows[-1]['err_richardson_thick']:+.2f} % vs thick", flush=True)
    (OUT / "metrics.json").write_text(json.dumps(dict(
        face=dict(E=FACE.E, nu=FACE.poisson_ratio), core=dict(E=CORE.E, nu=CORE.poisson_ratio),
        b=B, c=C, t=T, P=P_LOAD, cases=rows), indent=1))
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    x = np.arange(len(rows))
    th = np.array([r["theory"]["thick"] for r in rows]) * 1e3
    thin = np.array([r["theory"]["thin"] for r in rows]) * 1e3
    bend = np.array([r["theory"]["bending_thin"] for r in rows]) * 1e3
    fem = np.array([r["levels"][-1]["delta"] for r in rows]) * 1e3
    ax.bar(x - 0.2, bend, 0.36, color="#BDBDBD", label="Theory, bending part")
    ax.bar(x - 0.2, thin - bend, 0.36, bottom=bend, color="#000000", label="Theory, core-shear part")
    ax.bar(x + 0.2, fem, 0.36, color="#0000FF", label="FEM (finest mesh)")
    for i, r in enumerate(rows):
        ax.text(x[i] + 0.2, fem[i] * 1.02, f"{100 * r['err_finest_thick']:+.1f} %", ha="center", fontsize=8)
    ax.set_xticks(x, [f"Span {r['theory']['L'] * 1e3:.0f} mm\nshear {100 * r['theory']['shear_share_thin']:.0f} %"
                      for r in rows])
    ax.plot(x - 0.2, th, "_", color="#C0C0C0", ms=26, mew=1.6, label="Theory with thick faces (reference)")
    ax.set_ylabel("Tip deflection (mm)")
    ax.set_title("FEM vs Allen sandwich theory; % = FEM vs thick-face theory", fontsize=8.5, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "sandwich_beam.png", dpi=200)
    fig.savefig(OUT / "sandwich_beam.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
