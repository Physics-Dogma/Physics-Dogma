#!/usr/bin/env python
"""Linear potential-flow coefficients of the WAM-V 16 (both demihulls in one body, so their hydrodynamic interaction is
included): A(omega), B(omega), X(omega, beta) (Froude-Krylov + diffraction) per unit amplitude, 6 DoF about the centre of
gravity, zero speed, deep water, sea water. Hull from the VRX mesh (results/wamv/geometry.json, wamv_geometry.py); the
port demihull is meshed and mirrored (ReflectionSymmetricMesh), with an interior lid for the irregular frequencies and a
cap on the submerged stern end of each tube.

    /home/jinu/miniforge3/envs/capytaine/bin/python examples/n_boat/capytaine_wamv.py [--nx 100 --nth 14]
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
from src.marine.wamv import WamV  # noqa: E402

G = 9.81
DOFS = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]
OUT = Path(__file__).resolve().parent / "results" / "wamv"


def half_meshes(w: WamV, nx: int, nth: int, nlid: int = 4):
    """Port demihull (y > 0): wetted arcs at cosine-spaced stations, the stern cap, and the lid; frame: origin at the LCG on
    the water line, z up."""
    z_wl = w.z_wl
    yc, zc, r = w.section(w.x)
    wet = (zc - r) < z_wl - 1e-4
    xa, xb = w.x[wet][0], w.x[wet][-1]
    xs = 0.5 * (xa + xb) - 0.5 * (xb - xa) * np.cos(np.linspace(0, np.pi, nx + 1))
    V, F = [], []
    rings = []
    for x in xs:
        y0, z0, rr = [float(v) for v in w.section(x)]
        a = math.acos(float(np.clip((z_wl - z0) / rr, -1, 1)))
        t = np.linspace(-a, a, nth + 1)
        rings.append(np.stack([np.full_like(t, x), y0 + rr * np.sin(t), np.minimum(z0 - rr * np.cos(t), z_wl)], 1))
    for ring in rings:
        V.extend(ring.tolist())
    for i in range(nx):
        for j in range(nth):
            a0 = i * (nth + 1) + j
            F.append([a0, a0 + 1, a0 + nth + 2, a0 + nth + 1])
    # stern cap: the segment of the first station (a fan of quads from the chord centre)
    ring = rings[0]
    c = len(V)
    V.append([xs[0], float(w.section(xs[0])[0]), z_wl])
    for j in range(nth):
        F.append([c, j + 1, j, c])        # degenerate quad = triangle; normal towards -x
    off = np.array([w.LCG, 0.0, z_wl])
    hull = cpt.Mesh(vertices=np.array(V) - off, faces=np.array(F), name="wamv_half")
    # lid: the water-plane chord of every station
    LV, LF = [], []
    for x in xs:
        y0, z0, rr = [float(v) for v in w.section(x)]
        hw = math.sqrt(max(rr * rr - (z_wl - z0) ** 2, 0.0))
        for k in range(nlid + 1):
            LV.append([x, y0 - hw + 2 * hw * k / nlid, z_wl])
    for i in range(nx):
        for k in range(nlid):
            a0 = i * (nlid + 1) + k
            LF.append([a0, a0 + nlid + 1, a0 + nlid + 2, a0 + 1])
    lid = cpt.Mesh(vertices=np.array(LV) - off, faces=np.array(LF), name="lid_half").with_normal_vector_going_down()
    return hull, lid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=100)
    ap.add_argument("--nth", type=int, default=14)
    ap.add_argument("--nomega", type=int, default=64)
    ap.add_argument("--omin", type=float, default=0.25)
    ap.add_argument("--omax", type=float, default=16.0)
    ap.add_argument("--headings", type=int, default=13)
    ap.add_argument("--tag", default="")
    ap.add_argument("--jobs", type=int, default=1, help="parallel jobs (needs joblib, not in the capytaine env)")
    a = ap.parse_args()
    geo = json.loads((OUT / "geometry.json").read_text())["sections"]
    w = WamV(x=np.array(geo["x"]), yc=np.array(geo["yc"]), zc=np.array(geo["zc"]), r=np.array(geo["r"]))
    hs = w.summary()
    zG = w.KG - w.z_wl
    half, lid_half = half_meshes(w, a.nx, a.nth)
    mesh = cpt.ReflectionSymmetricMesh(half=half, plane="xOz")
    lid = cpt.ReflectionSymmetricMesh(half=lid_half, plane="xOz")
    body = cpt.FloatingBody(mesh=mesh, lid_mesh=lid, dofs=cpt.rigid_body_dofs(rotation_center=(0, 0, zG)), center_of_mass=(0, 0, zG),
                            name="wamv")
    vol = float(body.volume) if hasattr(body, "volume") else float("nan")
    print(f"panels {mesh.nb_faces}, lid {lid.nb_faces}, volume of the mesh {vol:.4f} m^3 (hydrostatics {hs['V']:.4f}), zG {zG:.3f}", flush=True)
    omegas = np.linspace(a.omin, a.omax, a.nomega)
    betas = np.linspace(0.0, np.pi, a.headings)
    solver = cpt.BEMSolver()
    t0 = time.time()
    probs = [cpt.RadiationProblem(body=body, radiating_dof=d, omega=float(o), water_depth=np.inf, rho=w.rho, g=G) for o in omegas for d in DOFS]
    probs += [cpt.DiffractionProblem(body=body, wave_direction=float(b), omega=float(o), water_depth=np.inf, rho=w.rho, g=G) for o in omegas for b in betas]
    res = solver.solve_all(probs, keep_details=False, **({"n_jobs": a.jobs} if a.jobs > 1 else {}))
    ds = cpt.assemble_dataset(res)
    A = ds["added_mass"].sel(radiating_dof=DOFS, influenced_dof=DOFS).values
    B = ds["radiation_damping"].sel(radiating_dof=DOFS, influenced_dof=DOFS).values
    X = (ds["Froude_Krylov_force"] + ds["diffraction_force"]).sel(influenced_dof=DOFS).transpose("omega", "wave_direction", "influenced_dof").values
    XFK = ds["Froude_Krylov_force"].sel(influenced_dof=DOFS).transpose("omega", "wave_direction", "influenced_dof").values
    I = np.array(w.inertia)
    out = {"vessel": "WAM-V 16 (VRX mesh)", "hull": {"L": hs["LWL"], "B": 2 * (hs["y_demihull"] + 0.5 * hs["BWL_demihull"]), "d": hs["draft"],
                                                      "KG": w.KG, "LCG_base": w.LCG, "z_wl_base": w.z_wl, "y_demihull": hs["y_demihull"],
                                                      "BWL_demihull": hs["BWL_demihull"]},
           "rho": w.rho, "depth": float("inf"), "mass": w.mass, "inertia_diag": I.tolist(),
           "hydrostatics": {"V": hs["V"], "Awp": hs["Awp"], "GM_T": hs["GM_T"], "GM_L": hs["GM_L"], "KB": hs["KB"], "S": hs["S"]},
           "omega": ds["omega"].values.tolist(), "beta": ds["wave_direction"].values.tolist(),
           "A": A.tolist(), "B": B.tolist(), "A_inf": np.zeros((6, 6)).tolist(), "X_re": X.real.tolist(), "X_im": X.imag.tolist(),
           "XFK_re": XFK.real.tolist(), "XFK_im": XFK.imag.tolist(),
           "mesh": {"nx": a.nx, "nth": a.nth, "panels": int(mesh.nb_faces), "lid_panels": int(lid.nb_faces), "volume": vol},
           "dofs": DOFS, "wall_s": time.time() - t0,
           "convention": "Capytaine: x forward, y port, z up; rotations about the CoG; beta = 0: waves towards +x (following), pi: head seas; eta = Re(A e^{-i omega t}) at the origin (the CoG's vertical, LCG)"}
    p = OUT / f"capytaine_wamv{a.tag}.json"
    p.write_text(json.dumps(out, default=float))
    print("written", p, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
