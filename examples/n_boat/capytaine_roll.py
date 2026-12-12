#!/usr/bin/env python
"""Roll radiation of the boat (Wigley III form, L = 1 m, KG = 0.5 d, depth 0.5 m) in linear potential flow: mesh
convergence and irregular-frequency check of the Capytaine coefficients the reduced model uses, and the 2-D midship section
(a long prism) for the strip-theory and LBM-resolution comparison (research.md, "Roll of the reduced model").

Outputs, per mesh: A, B (sway, roll, yaw about the CoG) at the chosen frequencies; the hinged roll (about the CoG, roll only)
natural frequency with A44(omega) and its radiation damping ratio; the free roll (sway and yaw free, no restoring in them):
the peak of the roll response to a roll moment and its half-power width (an equivalent damping ratio).

    /home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_roll.py hull --nx 50 100 160 --nz 10 20 32
    /home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_roll.py section --nz 10 20 40
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import capytaine as cpt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.marine.hull import Wigley  # noqa: E402

RHO, G = 1000.0, 9.81
OUT = Path(__file__).resolve().parent / "results" / "capytaine"
DOFS = ["Sway", "Roll", "Yaw"]


def half_hull_mesh(w: Wigley, nx: int, nz: int, cosine: bool = True):
    """Port half (y >= 0) of the wetted surface; cosine spacing in x (finer panels at the fine ends) and in z (finer at the
    water line and the keel) if ``cosine``."""
    s = np.linspace(0.0, np.pi, nx + 1)
    xs = -0.5 * w.L * np.cos(s) if cosine else np.linspace(-w.L / 2, w.L / 2, nx + 1)
    zs = -w.d * 0.5 * (1 + np.cos(np.linspace(0, np.pi, nz + 1))) if cosine else np.linspace(-w.d, 0.0, nz + 1)
    zs = np.sort(zs)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    Y = w.half_breadth(X, Z)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = lambda i, j: i * (nz + 1) + j  # noqa: E731
    F = [[idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)] for i in range(nx) for j in range(nz)]
    return cpt.Mesh(vertices=V, faces=np.array(F), name="half")


def section_half_mesh(B, d, Lp, nz, nx):
    """Port half of a prism of length Lp (along x) with the Wigley midship section y = B/2 (1 - (z/d)^2), closed ends."""
    zs = np.sort(-d * 0.5 * (1 + np.cos(np.linspace(0, np.pi, nz + 1))))
    xs = np.linspace(-Lp / 2, Lp / 2, nx + 1)
    hb = lambda z: 0.5 * B * (1 - (z / d) ** 2)  # noqa: E731
    V, F = [], []
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    V += list(np.stack([X, hb(Z), Z], -1).reshape(-1, 3))
    idx = lambda i, j: i * (nz + 1) + j  # noqa: E731
    F += [[idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)] for i in range(nx) for j in range(nz)]
    # end caps (half): quads between y = 0 and y = hb(z), 3 panels across
    ny = 3
    for xe, sgn in ((-Lp / 2, -1), (Lp / 2, 1)):
        base = len(V)
        for j in range(nz + 1):
            for q in range(ny + 1):
                V.append([xe, hb(zs[j]) * q / ny, zs[j]])
        id2 = lambda j, q: base + j * (ny + 1) + q  # noqa: E731
        for j in range(nz):
            for q in range(ny):
                f = [id2(j, q), id2(j, q + 1), id2(j + 1, q + 1), id2(j + 1, q)]
                F.append(f if sgn > 0 else f[::-1])
    return cpt.Mesh(vertices=np.array(V), faces=np.array(F), name="section_half")


def half_lid(half_breadth, xs, z, ny):
    """Structured lid (port half) on the interior water plane at height z: quads between y = 0 and the hull, ``ny`` across.
    (Capytaine's ``generate_lid`` returned an empty lid for these slender meshes with its default face size, and a lid on a
    half mesh missed the strip next to the symmetry plane; the runs of capytaine_boat.py before this check had no lid.)"""
    V, F = [], []
    for i, x in enumerate(xs):
        for q in range(ny + 1):
            V.append([x, half_breadth(x) * q / ny, z])
    idx = lambda i, q: i * (ny + 1) + q  # noqa: E731
    for i in range(len(xs) - 1):
        for q in range(ny):
            F.append([idx(i, q), idx(i + 1, q), idx(i + 1, q + 1), idx(i, q + 1)])
    return cpt.Mesh(vertices=np.array(V), faces=np.array(F), name="lid_half").with_normal_vector_going_down()


def make_body(half, zG, lid, name):
    """``lid``: None (no irregular-frequency removal) or the port half of the lid mesh."""
    mesh = cpt.ReflectionSymmetricMesh(half=half, plane="xOz")
    lid_mesh = None
    if lid is not None:
        lid_mesh = cpt.ReflectionSymmetricMesh(half=lid, plane="xOz")
    body = cpt.FloatingBody(mesh=mesh, lid_mesh=lid_mesh, dofs=cpt.rigid_body_dofs(rotation_center=(0, 0, zG)),
                            center_of_mass=(0, 0, zG), name=name)
    # check the normals point out of the body (the volume from the divergence theorem is positive then)
    return body.with_only_dofs(DOFS)


def solve(body, omegas, depth):
    solver = cpt.BEMSolver()
    probs = [cpt.RadiationProblem(body=body, radiating_dof=d, omega=float(o), water_depth=depth, rho=RHO, g=G) for o in omegas for d in DOFS]
    ds = cpt.assemble_dataset(solver.solve_all(probs, keep_details=False))
    A = ds["added_mass"].sel(radiating_dof=DOFS, influenced_dof=DOFS).values
    B = ds["radiation_damping"].sel(radiating_dof=DOFS, influenced_dof=DOFS).values
    return ds["omega"].values, A, B


def roll_measures(om, A, B, I44, C44, m, Izz):
    """Hinged roll about the CoG (roll only): omega_n with A44(omega_n), zeta = B44 / (2 omega_n (I + A44)). Free roll (sway,
    roll, yaw; restoring in roll only): the roll response to a unit roll moment on a fine frequency grid (A, B interpolated),
    its peak frequency and half-power width (zeta_eq = width / (2 omega_peak))."""
    a44 = lambda w: np.interp(w, om, A[:, 1, 1])  # noqa: E731
    w = math.sqrt(C44 / I44)
    for _ in range(200):
        w = 0.5 * w + 0.5 * math.sqrt(C44 / (I44 + a44(w)))
    hinged = {"omega_n": w, "T_n": 2 * math.pi / w, "A44": float(a44(w)), "B44": float(np.interp(w, om, B[:, 1, 1])),
              "zeta": float(np.interp(w, om, B[:, 1, 1]) / (2 * w * (I44 + a44(w))))}
    wf = np.linspace(om.min(), om.max(), 4000)
    M = np.diag([m, I44, Izz])
    C = np.diag([0.0, C44, 0.0])
    out = {}
    for name, sel in (("hinged", [1]), ("free", [0, 1, 2])):
        H = []
        for x in wf:
            Ai = np.array([[np.interp(x, om, A[:, i, j]) for j in range(3)] for i in range(3)])
            Bi = np.array([[np.interp(x, om, B[:, i, j]) for j in range(3)] for i in range(3)])
            Z = (-x * x * (M + Ai) - 1j * x * Bi + C)[np.ix_(sel, sel)]
            f = np.zeros(len(sel)); f[sel.index(1)] = 1.0
            H.append(abs(np.linalg.solve(Z, f)[sel.index(1)]))
        H = np.array(H)
        k = int(np.argmax(H))
        half = H >= H[k] / math.sqrt(2)
        lo, hi = np.where(half)[0][[0, -1]]
        out[name] = {"omega_peak": float(wf[k]), "T_peak": float(2 * math.pi / wf[k]), "zeta_halfpower": float((wf[hi] - wf[lo]) / (2 * wf[k])),
                     "peak_static_ratio": float(H[k] * C44), "edge_of_range": bool(lo == 0 or hi == len(wf) - 1)}
    out["hinged_undamped"] = hinged
    return out


def hull(a):
    w = Wigley.model("III", L=1.0)
    w.KG = 0.5 * w.d
    hs = w.hydrostatics()
    m = RHO * hs["V"]
    I44 = m * (0.40 * w.B) ** 2
    Izz = m * w.kyy ** 2
    C44 = RHO * G * hs["V"] * hs["GM_T"]
    zG = w.KG - w.d
    om = np.array(a.omegas) if a.omegas else np.linspace(5.0, 16.0, 23)
    res = []
    for nx, nz in zip(a.nx, a.nz):
        for lid in ([True, False] if a.both_lids else [True]):
            t0 = time.perf_counter()
            xs = -0.5 * w.L * np.cos(np.linspace(0.0, np.pi, nx + 1))
            zl = -0.01 * w.d
            lm = half_lid(lambda x: float(w.half_breadth(x, zl)), xs, zl, max(2, nz // 3)) if lid else None
            body = make_body(half_hull_mesh(w, nx, nz, cosine=not a.uniform), zG, lm, f"wigley_{nx}x{nz}")
            o, A, B = solve(body, om, a.depth)
            r = {"nx": nx, "nz": nz, "panels": 2 * nx * nz, "lid": lid, "spacing": "uniform" if a.uniform else "cosine",
                 "omega": o.tolist(), "A": A.tolist(), "B": B.tolist(), "wall_s": time.perf_counter() - t0}
            r.update(roll_measures(o, A, B, I44, C44, m, Izz))
            res.append(r)
            print(f"{nx}x{nz} lid {lid}: hinged T_n {r['hinged_undamped']['T_n']:.4f} s A44 {r['hinged_undamped']['A44']:.5f} "
                  f"B44 {r['hinged_undamped']['B44']:.5f} zeta {r['hinged_undamped']['zeta']:.4f} | hinged peak {r['hinged']['T_peak']:.4f} s "
                  f"zeta {r['hinged']['zeta_halfpower']:.4f} | free peak {r['free']['T_peak']:.4f} s zeta {r['free']['zeta_halfpower']:.4f} "
                  f"({r['wall_s']:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "uniform" if a.uniform else "cosine"
    (OUT / f"roll_convergence_{tag}.json").write_text(json.dumps({"I44": I44, "C44": C44, "mass": m, "Izz": Izz, "zG": zG, "depth": a.depth, "runs": res}, default=float))


def section(a):
    """2-D midship section (B = 0.1 m, d = 0.0625 m) as a prism of 30 B, roll about G (0.5 d below the water line), per metre."""
    B, d = 0.1, 0.0625
    Lp = a.length
    zG = -0.5 * d
    area = 2.0 / 3.0 * B * d
    m = RHO * area
    I44 = m * (0.40 * B) ** 2
    KB = d - 0.4 * d                   # centroid of a parabolic section: 2/5 d below the water line
    BM = (B ** 3 / 12.0) / area
    GM = KB + BM - 0.5 * d
    C44 = RHO * G * area * GM
    om = np.array(a.omegas) if a.omegas else np.linspace(5.0, 16.0, 23)
    res = []
    for nz in a.nz:
        nx = max(4, int(round(Lp / (2.0 * d / nz * 4))))   # panels along the prism about 4 times the girth panel
        nx = min(nx, a.max_nx)
        t0 = time.perf_counter()
        zl = -0.01 * d
        lm = half_lid(lambda x: 0.5 * B * (1 - (zl / d) ** 2), np.linspace(-Lp / 2, Lp / 2, nx + 1), zl, max(2, nz // 3))
        body = make_body(section_half_mesh(B, d, Lp, nz, nx), zG, lm, f"section_{nz}")
        o, A, Bd = solve(body, om, a.depth)
        A, Bd = A / Lp, Bd / Lp
        r = {"nz": nz, "nx": nx, "omega": o.tolist(), "A": A.tolist(), "B": Bd.tolist(), "wall_s": time.perf_counter() - t0}
        r.update(roll_measures(o, A, Bd, I44, C44, m, m))
        res.append(r)
        print(f"section nz {nz} nx {nx}: hinged T_n {r['hinged_undamped']['T_n']:.4f} s A44 {r['hinged_undamped']['A44']:.6f} "
              f"B44 {r['hinged_undamped']['B44']:.6f} zeta {r['hinged_undamped']['zeta']:.4f} | hinged peak {r['hinged']['T_peak']:.4f} "
              f"zeta {r['hinged']['zeta_halfpower']:.4f} ({r['wall_s']:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (f"section_midship_L{Lp:g}" + (f"_{a.tag}" if a.tag else "") + ".json")).write_text(json.dumps({"per_metre": True, "I44": I44, "C44": C44, "GM": GM, "mass": m, "zG": zG,
                                                                  "depth": a.depth, "runs": res}, default=float))


def strips(a):
    """2-D heave added mass and damping per metre (prisms of 3 m) of the Wigley III sections, y = B_s/2 (1 - (z/d)^2), for
    several section breadths B_s / B and frequencies: the sectional coefficients of the Gerritsma & Beukelman (1972)
    added-resistance formula (src/marine/added_resistance.py)."""
    B, d = 0.1, 0.0625
    Lp = a.length
    ratios = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0]
    om = np.array(a.omegas) if a.omegas else np.linspace(3.0, 22.0, 20)
    out = {"B": B, "d": d, "ratios": ratios, "omega": om.tolist(), "a33": [], "b33": [], "depth": a.depth}
    for r in ratios:
        Bs = r * B
        nz = a.nz[0] if a.nz else 10
        nx = 60
        zl = -0.01 * d
        lm = half_lid(lambda x: 0.5 * Bs * (1 - (zl / d) ** 2), np.linspace(-Lp / 2, Lp / 2, nx + 1), zl, 2)
        mesh = cpt.ReflectionSymmetricMesh(half=section_half_mesh(Bs, d, Lp, nz, nx), plane="xOz")
        body = cpt.FloatingBody(mesh=mesh, lid_mesh=cpt.ReflectionSymmetricMesh(half=lm, plane="xOz"),
                                dofs=cpt.rigid_body_dofs(rotation_center=(0, 0, 0)), name=f"strip_{r}").with_only_dofs(["Heave"])
        solver = cpt.BEMSolver()
        probs = [cpt.RadiationProblem(body=body, radiating_dof="Heave", omega=float(o), water_depth=a.depth, rho=RHO, g=G) for o in om]
        ds = cpt.assemble_dataset(solver.solve_all(probs, keep_details=False))
        A = ds["added_mass"].sel(radiating_dof="Heave", influenced_dof="Heave").values / Lp
        Bd = ds["radiation_damping"].sel(radiating_dof="Heave", influenced_dof="Heave").values / Lp
        o_sorted = ds["omega"].values
        out["a33"].append(np.interp(om, o_sorted, A).tolist())
        out["b33"].append(np.interp(om, o_sorted, Bd).tolist())
        print(f"B_s/B {r}: a33 {np.round(out['a33'][-1][::4], 3)} b33 {np.round(out['b33'][-1][::4], 3)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "strips_heave.json").write_text(json.dumps(out, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["hull", "section", "strips"])
    ap.add_argument("--nx", type=int, nargs="*", default=[25, 50, 100])
    ap.add_argument("--nz", type=int, nargs="*", default=[5, 10, 20])
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--omegas", type=float, nargs="*", default=None)
    ap.add_argument("--both-lids", action="store_true")
    ap.add_argument("--uniform", action="store_true")
    ap.add_argument("--length", type=float, default=3.0)
    ap.add_argument("--max-nx", type=int, default=120)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    {"hull": hull, "section": section, "strips": strips}[a.case](a)
