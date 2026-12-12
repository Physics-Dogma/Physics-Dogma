#!/usr/bin/env python
"""Linear potential-flow reference (Capytaine BEM) for the floating boxes and hulls of examples/boat.

Run in the separate conda env ``capytaine`` (Capytaine 3.0, conda-forge), not in the project env:

    /home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_box.py jung

``jung``: the box of Jung, Chang & Jo (2006): B = 0.3 m, draft 0.05 m, centre of gravity at the still-water level, water
depth 0.9 m. A 2-D section is approximated by a long box (length ``--length``, default 30 B) in beam seas; added mass,
radiation damping and wave excitation are divided by the length (per metre). Outputs: per metre added mass and damping
(sway, heave, roll about the centre of gravity), excitation, the roll RAO phi / (k A) of the hinged box (roll only, as in
the experiment) and of the free box (sway, heave, roll coupled), the natural periods (undamped, with the added mass at
that frequency) and the linear radiation damping ratios.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import capytaine as cpt

RHO, G = 1000.0, 9.81
OUT = Path(__file__).resolve().parent / "results" / "capytaine"


def box_mesh(B, T, Lb, dx_sec, dx_len):
    """Wetted surface of a box (x across, y along, z up; waterline at z = 0), no lid, with the two reflection symmetries."""
    return cpt.mesh_parallelepiped(size=(B, Lb, T), center=(0.0, 0.0, -T / 2),
                                   resolution=(max(2, int(round(B / dx_sec))), max(2, int(round(Lb / dx_len))), max(2, int(round(T / dx_sec)))),
                                   missing_sides={"top"}, reflection_symmetry=True)


def solve_jung(args):
    B, T, D = 0.3, 0.05, 0.1
    Lb = args.length
    h = 0.9
    mesh = box_mesh(B, T, Lb, args.dx_sec, args.dx_len)
    body = cpt.FloatingBody(mesh=mesh, dofs=cpt.rigid_body_dofs(rotation_center=(0.0, 0.0, 0.0)), center_of_mass=(0.0, 0.0, 0.0), name="box")
    # per metre values: the body is long, so divide by its length
    omegas = np.array(args.omegas) if args.omegas else np.linspace(3.5, 11.5, 33)
    solver = cpt.BEMSolver()
    probs = []
    for om in omegas:
        for dof in ("Surge", "Heave", "Pitch"):  # surge: across the box (x), the direction of the waves; pitch: about the long axis y
            probs.append(cpt.RadiationProblem(body=body, radiating_dof=dof, omega=float(om), water_depth=h, rho=RHO, g=G))
        probs.append(cpt.DiffractionProblem(body=body, wave_direction=0.0, omega=float(om), water_depth=h, rho=RHO, g=G))
    res = solver.solve_all(probs, keep_details=False)
    ds = cpt.assemble_dataset(res)
    dofs = ["Surge", "Heave", "Pitch"]  # x across the box, z, rotation about the long axis y (the roll of the section)
    A = ds["added_mass"].sel(radiating_dof=dofs, influenced_dof=dofs).values / Lb       # (om, 3, 3)
    Bd = ds["radiation_damping"].sel(radiating_dof=dofs, influenced_dof=dofs).values / Lb
    Fex = (ds["Froude_Krylov_force"] + ds["diffraction_force"]).sel(influenced_dof=dofs, wave_direction=0.0).values / Lb  # per unit amplitude
    # mass per metre and inertia: 13.5 kg and 0.236 kg m^2 for 0.9 m
    m = 13.5 / 0.9
    I = 0.236 / 0.9
    M = np.diag([m, m, I])
    # hydrostatic stiffness per metre about the CoG at the waterline: heave rho g B, roll rho g (I_wp + V (z_B - z_G))
    C = np.zeros((3, 3))
    C[1, 1] = RHO * G * B
    C[2, 2] = RHO * G * (B ** 3 / 12.0 + B * T * (-T / 2 - 0.0))
    out = {"omega": omegas.tolist(), "per_metre": True, "mass": m, "I_roll": I, "C_heave": C[1, 1], "C_roll": C[2, 2],
           "A": A.tolist(), "B": Bd.tolist(), "length_box": Lb}
    k = np.array([wavenumber(om, h) for om in omegas])
    rao_h, rao_f_roll, rao_f_heave, rao_f_surge = [], [], [], []
    for j, om in enumerate(omegas):
        # hinged: roll only
        z = -om ** 2 * (M[2, 2] + A[j, 2, 2]) - 1j * om * Bd[j, 2, 2] + C[2, 2]
        phi = Fex[j, 2] / z
        rao_h.append(abs(phi) / k[j])
        # free: sway, heave, roll
        Z = -om ** 2 * (M + A[j]) - 1j * om * Bd[j] + C
        xi = np.linalg.solve(Z, Fex[j])
        rao_f_roll.append(abs(xi[2]) / k[j])
        rao_f_heave.append(abs(xi[1]))
        rao_f_surge.append(abs(xi[0]))
    out.update({"k": k.tolist(), "RAO_roll_hinged_phi_over_kA": rao_h, "RAO_roll_free_phi_over_kA": rao_f_roll,
                "RAO_heave_free": rao_f_heave, "RAO_sway_free_x": rao_f_surge})
    # natural frequencies: solve om^2 (m + A(om)) = C by fixed point on the interpolated A
    def natural(i, mass):
        om = math.sqrt(C[i, i] / mass)
        for _ in range(50):
            a = np.interp(om, omegas, A[:, i, i])
            om_new = math.sqrt(C[i, i] / (mass + a))
            if abs(om_new - om) < 1e-10:
                break
            om = om_new
        b = np.interp(om, omegas, Bd[:, i, i])
        a = np.interp(om, omegas, A[:, i, i])
        zeta = b / (2.0 * om * (mass + a))
        return {"omega_n": om, "T_n": 2 * math.pi / om, "added": a, "damping": b, "zeta_radiation": zeta}

    out["heave_natural"] = natural(1, m)
    out["roll_natural"] = natural(2, I)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"jung_L{Lb:g}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"heave": out["heave_natural"], "roll": out["roll_natural"], "C_roll": C[2, 2],
                      "RAO_roll_hinged": list(zip(np.round(omegas / 6.78, 3).tolist(), np.round(rao_h, 3).tolist()))}, indent=1))


def solve_wigley(args):
    """Wigley hull (Journee 1992 model ``args.model`` scaled to ``args.L``) at zero forward speed in head waves: heave and pitch
    about the centre of gravity, free (as Journee's Table 10), water depth ``args.depth``."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.marine.hull import Wigley
    w = Wigley.model(args.model, L=args.L)
    hs = w.hydrostatics()
    verts, faces = w.capytaine_mesh(nx=args.nx, nz=args.nz)
    mesh = cpt.Mesh(vertices=verts, faces=faces, name="wigley")
    cog = (0.0, 0.0, w.KG - w.d)
    body = cpt.FloatingBody(mesh=mesh, dofs=cpt.rigid_body_dofs(rotation_center=cog), center_of_mass=cog, name="wigley")
    m = RHO * hs["V"]
    Iyy = m * w.kyy ** 2
    lam = np.array(args.lam) * w.L
    omegas = np.sqrt(2 * np.pi * G / lam * np.tanh(2 * np.pi / lam * args.depth))
    solver = cpt.BEMSolver()
    probs = []
    for om in omegas:
        for dof in ("Heave", "Pitch"):
            probs.append(cpt.RadiationProblem(body=body, radiating_dof=dof, omega=float(om), water_depth=args.depth, rho=RHO, g=G))
        probs.append(cpt.DiffractionProblem(body=body, wave_direction=np.pi, omega=float(om), water_depth=args.depth, rho=RHO, g=G))
    ds = cpt.assemble_dataset(solver.solve_all(probs, keep_details=False))
    dofs = ["Heave", "Pitch"]
    A = ds["added_mass"].sel(radiating_dof=dofs, influenced_dof=dofs).values
    Bd = ds["radiation_damping"].sel(radiating_dof=dofs, influenced_dof=dofs).values
    Fex = (ds["Froude_Krylov_force"] + ds["diffraction_force"]).sel(influenced_dof=dofs, wave_direction=np.pi).values
    omegas = ds["omega"].values  # the dataset is sorted by omega (ascending): take its order
    lam = np.array([2 * np.pi / wavenumber(o, args.depth) for o in omegas])
    # hydrostatics about the CoG: C33 = rho g Awp, C55 = rho g V GM_L, C35 = -rho g * first moment of the water plane (0 here)
    C = np.array([[RHO * G * hs["Awp"], 0.0], [0.0, RHO * G * hs["V"] * hs["GM_L"]]])
    M = np.diag([m, Iyy])
    out = {"model": args.model, "L": w.L, "depth": args.depth, "lambda_over_L": (lam / w.L).tolist(), "omega": omegas.tolist(), "mass": m,
           "Iyy": Iyy, "C": C.tolist(), "hydrostatics": hs}
    z_, t_ = [], []
    for j, om in enumerate(omegas):
        Z = -om ** 2 * (M + A[j]) - 1j * om * Bd[j] + C
        xi = np.linalg.solve(Z, Fex[j])
        k = 2 * np.pi / lam[j]
        z_.append(abs(xi[0]))                       # z_a / zeta_a
        t_.append(abs(xi[1]) * w.L / (2 * np.pi))   # theta_a L / (2 pi zeta_a), Journee's pitch measure
    out.update({"heave_rao": z_, "pitch_rao_journee": t_, "A": A.tolist(), "B": Bd.tolist()})
    # heave and pitch natural periods with A at that frequency
    for i, name in ((0, "heave"), (1, "pitch")):
        om = np.sqrt(C[i, i] / (M[i, i] + A[len(A) // 2, i, i]))
        for _ in range(50):
            a = np.interp(om, omegas, A[:, i, i])
            om = np.sqrt(C[i, i] / (M[i, i] + a))
        b = np.interp(om, omegas, Bd[:, i, i])
        out[name + "_natural"] = {"omega_n": float(om), "T_n": float(2 * np.pi / om), "zeta_radiation": float(b / (2 * om * (M[i, i] + a)))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"wigley{args.model}_L{args.L:g}_Fn0.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"lam/L": np.round(lam / w.L, 3).tolist(), "heave": np.round(z_, 3).tolist(), "pitch": np.round(t_, 3).tolist(),
                      "heave_nat": out["heave_natural"], "pitch_nat": out["pitch_natural"]}, indent=1))


def wavenumber(om, h):
    k = om * om / G
    for _ in range(100):
        t = math.tanh(k * h)
        f = G * k * t - om * om
        k -= f / (G * t + G * k * h * (1 - t * t))
    return k


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["jung", "wigley"])
    ap.add_argument("--model", default="III")
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--depth", type=float, default=0.83)
    ap.add_argument("--nx", type=int, default=60)
    ap.add_argument("--nz", type=int, default=12)
    ap.add_argument("--lam", type=float, nargs="*", default=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
    ap.add_argument("--length", type=float, default=9.0)
    ap.add_argument("--dx-sec", type=float, default=0.0125)
    ap.add_argument("--dx-len", type=float, default=0.1)
    ap.add_argument("--omegas", type=float, nargs="*", default=None)
    a = ap.parse_args()
    solve_jung(a) if a.case == "jung" else solve_wigley(a)
