#!/usr/bin/env python
"""Linear potential-flow coefficients of the boat of boat.py (Wigley III form, L = 1 m, ballasted to KG = 0.5 d) for the
reduced model: added mass A(omega), radiation damping B(omega), the infinite-frequency added mass A_inf and the wave
excitation X(omega, beta) (Froude-Krylov + diffraction) per unit amplitude, 6 DoF about the centre of gravity, at zero speed,
water depth of the basin. Also the hull of Journee's tests (KG = 0.907 d) for the validation against the LBM runs of stage 3.

Run in the separate env:
    /home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_boat.py --kg 0.5 --depth 0.5
    /home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_boat.py --kg 0.9067 --depth 0.83
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import capytaine as cpt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.marine.hull import Wigley  # noqa: E402

RHO, G = 1000.0, 9.81
DOFS = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", type=float, default=0.5, help="KG / draught")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--nx", type=int, default=100)
    ap.add_argument("--nz", type=int, default=20)
    ap.add_argument("--nomega", type=int, default=57)
    ap.add_argument("--omin", type=float, default=2.0)
    ap.add_argument("--omax", type=float, default=30.0)
    ap.add_argument("--legacy-mesh", action="store_true", help="the first session's mesh (uniform 50 x 10, no lid), file without _v2")
    ap.add_argument("--headings", type=int, default=9, help="headings from 0 to 180 deg (symmetric hull)")
    a = ap.parse_args()
    w = Wigley.model("III", L=a.L)
    w.KG = a.kg * w.d
    hs = w.hydrostatics()
    cog = (0.0, 0.0, w.KG - w.d)
    if a.legacy_mesh:
        # the first session's mesh (uniform 50 x 10 a side); its generate_lid returned an empty lid, so it had no
        # irregular-frequency removal (capytaine_roll.py: the lid changes the roll coefficients by < 0.5 % at these frequencies)
        V, F = w.capytaine_mesh(nx=a.nx, nz=a.nz)
        mesh = cpt.Mesh(vertices=V, faces=F, name="wigley")
        lid = mesh.generate_lid(z=-0.01 * w.d) if hasattr(mesh, "generate_lid") else None
    else:
        # converged mesh of capytaine_roll.py (cosine spacing, port half and its mirror) with an explicit interior lid
        from capytaine_roll import half_hull_mesh, half_lid
        zl = -0.01 * w.d
        xs = -0.5 * w.L * np.cos(np.linspace(0.0, np.pi, a.nx + 1))
        mesh = cpt.ReflectionSymmetricMesh(half=half_hull_mesh(w, a.nx, a.nz), plane="xOz")
        lid = cpt.ReflectionSymmetricMesh(half=half_lid(lambda x: float(w.half_breadth(x, zl)), xs, zl, max(2, a.nz // 3)), plane="xOz")
    body = cpt.FloatingBody(mesh=mesh, lid_mesh=lid, dofs=cpt.rigid_body_dofs(rotation_center=cog), center_of_mass=cog, name="boat")
    omegas = np.linspace(a.omin, a.omax, a.nomega)  # (below 2 rad/s kh < 0.4 in 0.5 m: the finite-depth Green function fails; B is negligible there)
    betas = np.linspace(0.0, np.pi, a.headings)
    solver = cpt.BEMSolver()
    probs = [cpt.RadiationProblem(body=body, radiating_dof=d, omega=float(o), water_depth=a.depth, rho=RHO, g=G) for o in omegas for d in DOFS]
    probs += [cpt.RadiationProblem(body=body, radiating_dof=d, omega=np.inf, water_depth=np.inf, rho=RHO, g=G) for d in DOFS]
    probs += [cpt.DiffractionProblem(body=body, wave_direction=float(b), omega=float(o), water_depth=a.depth, rho=RHO, g=G) for o in omegas for b in betas]
    res = solver.solve_all(probs, keep_details=False)
    def finite(r):
        try:
            return bool(np.isfinite(float(r.problem.omega)))
        except (TypeError, ValueError):
            return False
    rad_f = [r for r in res if isinstance(r.problem, cpt.RadiationProblem) and finite(r)]
    rad_inf = [r for r in res if isinstance(r.problem, cpt.RadiationProblem) and not finite(r)]
    dif = [r for r in res if isinstance(r.problem, cpt.DiffractionProblem)]
    # (the ROM loader also handles files written before this fix, which put the infinite frequency into the dataset)
    ds = cpt.assemble_dataset(rad_f + dif)
    A = ds["added_mass"].sel(radiating_dof=DOFS, influenced_dof=DOFS).values
    B = ds["radiation_damping"].sel(radiating_dof=DOFS, influenced_dof=DOFS).values
    X = (ds["Froude_Krylov_force"] + ds["diffraction_force"]).sel(influenced_dof=DOFS).transpose("omega", "wave_direction", "influenced_dof").values
    XFK = ds["Froude_Krylov_force"].sel(influenced_dof=DOFS).transpose("omega", "wave_direction", "influenced_dof").values
    om_sorted = ds["omega"].values
    Ainf = np.zeros((6, 6))
    for r in rad_inf:
        i = DOFS.index(r.problem.radiating_dof)
        for j, d in enumerate(DOFS):
            Ainf[j, i] = r.added_mass[d] if hasattr(r, "added_mass") else r.forces[d]
    m = RHO * hs["V"]
    I = np.diag([m * (0.40 * w.B) ** 2, m * w.kyy ** 2, m * w.kyy ** 2])
    out = {"hull": {"L": w.L, "B": w.B, "d": w.d, "KG": w.KG, "kxx": 0.40 * w.B, "kyy": w.kyy, "kzz": w.kyy}, "depth": a.depth, "mass": m,
           "inertia_diag": np.diag(I).tolist(), "hydrostatics": hs, "omega": om_sorted.tolist(), "beta": ds["wave_direction"].values.tolist(),
           "A": A.tolist(), "B": B.tolist(), "A_inf": Ainf.tolist(), "X_re": X.real.tolist(), "X_im": X.imag.tolist(),
           "XFK_re": XFK.real.tolist(), "XFK_im": XFK.imag.tolist(), "mesh": {"nx": a.nx, "nz": a.nz, "legacy": a.legacy_mesh, "lid": lid is not None},
           "dofs": DOFS, "convention": "Capytaine: x forward, y port, z up; rotations about the CoG; beta = 0: waves towards +x (following), pi: head seas; eta = Re(A e^{-i omega t}) at the origin"}
    p = Path(__file__).resolve().parent / "results" / "capytaine" / (f"boat_kg{a.kg:g}_h{a.depth:g}" + ("" if a.legacy_mesh else "_v2") + ".json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, default=float))
    print("written", p, "A_inf diag", np.round(np.diag(Ainf), 4).tolist(), "mass", m)


if __name__ == "__main__":
    main()
