"""Stage (a) of the ROV validation: added mass of the real BlueROV2 Heavy geometry by the boundary element method
(Capytaine 3.0, linear potential flow) in an unbounded fluid (deep water: no free surface, no sea floor; the radiation
problem then has no frequency dependence and the added mass is the classical Kirchhoff one).

The CAD assembly is an open frame with overlapping parts (propellers inside their ducts, lights bolted to the frame), which a
panel method cannot take directly (interior panels). The wetted surface is therefore rebuilt as the boundary of the union of
the solids: every part is voxelised with hole filling (``src/aero/wind_tunnel.py:voxelize``, the voxeliser of the LBM, so the
BEM and the LBM see the same body), the occupancy is smoothed once (1-2-1) and its 0.5 iso-surface extracted (project
marching cubes, closed and outward oriented), then the surface is decimated (quadric error, fast_simplification) to the panel
counts of a convergence study. Three steps in three Python environments:

    python examples/o_rov/capytaine_rov.py surface --h 0.002                        # project env: voxels + marching cubes
    <cad venv>/bin/python -I examples/o_rov/capytaine_rov.py decimate --h 0.002 --n 4000 8000 16000   # fast_simplification
    /home/jinu/miniforge3/envs/capytaine/bin/python examples/o_rov/capytaine_rov.py solve --h 0.002 --n 4000 8000 16000
    /home/jinu/miniforge3/envs/capytaine/bin/python examples/o_rov/capytaine_rov.py sphere   # check against 1/2 rho V

(the cad venv: ``python -m venv cadenv; cadenv/bin/pip install numpy scipy fast-simplification``, research.md).
Results: examples/o_rov/results/capytaine/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "examples" / "o_rov" / "results" / "capytaine"
RHO = 1025.0
DOFS = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]


def surface(h: float):
    """Occupancy of the wetted solid on a grid with a cell-centre plane at y = 0, made exactly port-starboard symmetric (the
    starboard half mirrored; the CAD is symmetric to within the propeller handedness, which mirrors too, and a few
    penetrators), smoothed once (1-2-1) and contoured at 0.5 on the starboard half only: the half surface is open on the
    plane y = 0, the other half is its reflection (Capytaine's ``ReflectionSymmetricMesh``)."""
    sys.path.insert(0, str(ROOT))
    from src.aero import wind_tunnel as wt
    from src.rendering.iso_surface import marching_cubes, mesh_volume, smooth121
    from examples.o_rov.tow_lbm import rov_parts

    parts, labels, groups = rov_parts()
    pad = 4
    ext = np.array([0.46, 0.58, 0.26])
    shape = [int(np.ceil(e / h)) + 2 * pad for e in ext]
    shape[1] += 1 - shape[1] % 2                       # odd: the middle cell centre on y = 0
    shape = tuple(shape)
    origin = np.array([0.5 * shape[0] * h, (shape[1] // 2 + 0.5) * h, 0.5 * shape[2] * h])
    t0 = time.time()
    vox = wt.voxelize(parts, np.eye(3), origin, h, shape, refine=2, close=1, labels=labels, use_gpu=True)
    occ = (vox.part > 0).astype(np.float32)
    j0 = shape[1] // 2
    asym = float(np.abs(occ[:, j0 + 1:, :] - occ[:, :j0, :][:, ::-1, :]).sum() / occ.sum())
    occ[:, :j0, :] = occ[:, j0 + 1:, :][:, ::-1, :]
    print(f"voxels {shape}, solid {occ.sum():.0f} cells = {occ.sum() * h ** 3 * 1e3:.3f} L, fine volume "
          f"{sum(vox.fine_volume.values()) * 1e3:.3f} L, thin cells {vox.thin_cells}, port-starboard mismatch {100 * asym:.2f} % "
          f"of the solid cells, {time.time() - t0:.1f} s", flush=True)
    per = {g: vox.lattice_volume[k + 1] * 1e3 for k, g in enumerate(groups)}
    f = smooth121(occ)
    o = 0.5 * h - origin
    V, F = marching_cubes(f, 0.5, spacing=h, origin=tuple(o))[:2]
    vol = mesh_volume(V, F)
    Vh, Fh = marching_cubes(f[:, j0:, :], 0.5, spacing=h, origin=(o[0], o[1] + j0 * h, o[2]))[:2]
    print(f"marching cubes: full {len(F)} triangles, enclosed volume {vol * 1e3:.3f} L; starboard half {len(Fh)} triangles, "
          f"min y {Vh[:, 1].min():.2e}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"surface_h{h * 1e3:g}mm.npz", V=V, F=F, Vh=Vh, Fh=Fh)
    info = dict(h=h, shape=shape, solid_volume_L=float(occ.sum() * h ** 3 * 1e3), fine_volume_L=float(sum(vox.fine_volume.values()) * 1e3),
                surface_volume_L=float(vol * 1e3), per_group_L=per, triangles=int(len(F)), half_triangles=int(len(Fh)),
                port_starboard_mismatch=asym)
    (OUT / f"surface_h{h * 1e3:g}mm.json").write_text(json.dumps(info, indent=1))


def _vol_half(V, F):
    """Volume of a body from its starboard half surface (open on y = 0): twice the y-flux form int y n_y dA."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = 0.5 * np.cross(b - a, c - a)
    yc = (a[:, 1] + b[:, 1] + c[:, 1]) / 3.0
    return float(2.0 * np.sum(yc * n[:, 1]))


def decimate(h: float, ns):
    """Quadric decimation of the half surface to ``n`` panels on the half (the full body has twice as many); the vertices on
    the symmetry plane are snapped back to y = 0."""
    import fast_simplification as fs

    d = np.load(OUT / f"surface_h{h * 1e3:g}mm.npz")
    V, F = d["Vh"].astype(np.float32), d["Fh"].astype(np.int32)
    print(f"half surface: {len(F)} triangles, volume {_vol_half(V.astype(float), F) * 1e3:.3f} L")
    for n in ns:
        Vd, Fd = fs.simplify(V, F, target_count=n)
        Vd = Vd.astype(np.float64)
        off = np.abs(Vd[:, 1]) < 0.25 * h
        Vd[off, 1] = 0.0
        ar = 0.5 * np.linalg.norm(np.cross(Vd[Fd[:, 1]] - Vd[Fd[:, 0]], Vd[Fd[:, 2]] - Vd[Fd[:, 0]]), axis=1)
        Fd = Fd[ar > 1e-10]          # zero-area triangles (marching cubes through samples exactly at the level)
        print(f"n {n}: {len(Fd)} triangles (full body {2 * len(Fd)}), volume {_vol_half(Vd, Fd) * 1e3:.3f} L, min y {Vd[:, 1].min():.2e}")
        np.savez_compressed(OUT / f"bem_h{h * 1e3:g}mm_n{n}.npz", V=Vd, F=Fd.astype(np.int64))


def solve_mesh(V, F, name, rho=RHO, center=(0.0, 0.0, 0.0), half=False, linear_solver="lu_decomposition"):
    import capytaine as cpt

    mesh = cpt.Mesh(vertices=V, faces=F, name=name)
    if half:
        mesh = cpt.ReflectionSymmetricMesh(mesh, plane="xOz", name=name)
    body = cpt.FloatingBody(mesh=mesh, dofs=cpt.rigid_body_dofs(rotation_center=center), center_of_mass=center)
    solver = cpt.BEMSolver(engine=cpt.DefaultMatrixEngine(linear_solver=linear_solver))
    A = np.zeros((6, 6))
    t0 = time.time()
    for i, dof in enumerate(DOFS):
        p = cpt.RadiationProblem(body=body, radiating_dof=dof, omega=np.inf, free_surface=np.inf, water_depth=np.inf, rho=rho)
        r = solver.solve(p, keep_details=False)
        for j, d2 in enumerate(DOFS):
            A[j, i] = r.added_masses[d2]
    return A, time.time() - t0, mesh.nb_faces


def solve(h, ns, linear_solver="lu_decomposition"):
    out_path = OUT / f"added_mass_h{h * 1e3:g}mm.json"
    rows = json.loads(out_path.read_text())["runs"] if out_path.exists() else {}
    for n in ns:
        d = np.load(OUT / f"bem_h{h * 1e3:g}mm_n{n}.npz")
        A, wall, nf = solve_mesh(d["V"], d["F"], f"rov_n{n}", half=True, linear_solver=linear_solver)
        print(f"n {nf}: diag {np.round(np.diag(A), 4)}  ({wall:.0f} s)", flush=True)
        rows[str(n)] = dict(panels=int(nf), A=A.tolist(), wall_s=wall, linear_solver=linear_solver)
        out_path.write_text(json.dumps(dict(rho=RHO, frame="body (x fwd, y stbd, z down), about the origin", dofs=DOFS, runs=rows), indent=1))


def sphere():
    import capytaine as cpt

    out = {}
    for res in [(10, 20), (20, 40), (30, 60), (40, 80)]:
        m = cpt.mesh_sphere(radius=0.2, center=(0, 0, 0), resolution=res)
        A, wall, nf = solve_mesh(m.vertices, m.faces, "sphere", rho=1000.0)
        exact = 0.5 * 1000.0 * 4.0 / 3.0 * math.pi * 0.2 ** 3
        print(f"sphere {nf} panels: A11 {A[0, 0]:.3f} kg, exact {exact:.3f} kg ({100 * (A[0, 0] / exact - 1):+.2f} %), A44 {A[3, 3]:.2e}")
        out[str(nf)] = dict(A11=A[0, 0], exact=exact, err_pct=100 * (A[0, 0] / exact - 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sphere_check.json").write_text(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["surface", "decimate", "solve", "sphere"])
    ap.add_argument("--h", type=float, default=0.002)
    ap.add_argument("--n", type=int, nargs="+", default=[15000, 20000, 25000])
    ap.add_argument("--solver", default="lu_decomposition", help="lu_decomposition or gmres (less memory)")
    a = ap.parse_args(argv)
    if a.step == "surface":
        surface(a.h)
    elif a.step == "decimate":
        decimate(a.h, a.n)
    elif a.step == "solve":
        solve(a.h, a.n, a.solver)
    else:
        sphere()


if __name__ == "__main__":
    main()
