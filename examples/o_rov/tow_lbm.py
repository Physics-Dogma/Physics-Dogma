"""Stage (b) of the ROV validation: drag from lattice Boltzmann tow runs (the reference for the reduced model's damping).

Engine: the project's single-phase D3Q19 LBM tunnel (``src/aero/wind_tunnel.py``: recursive-regularised collision with a
Smagorinsky LES, linearly interpolated bounce-back on the exact mesh, momentum exchange, free-slip closed test section,
sponge layers; Warp GPU). The body is fixed and the water flows past it at the tow speed (Galilean equivalence of towing
in still water). Deep water: no free surface, the test section walls are the only boundaries (blockage corrected by
the closed-tunnel estimates of Barlow, Rae & Pope 1999, reported).

Cases:
  sphere  D = 0.2 m sphere at Re = 1e4 (standard drag curve, C_D 0.40 to 0.41: Achenbach 1972, Clift, Grace & Weber 1978)
  cube    face-on cube at Re = 1e5 (C_D 1.05: Hoerner 1965, Fluid-Dynamic Drag, 3-16; sharp edges as on the ROV)
  rov     BlueROV2 Heavy (CAD) towed along surge (+x), sway (+y), heave (down +z or up -z); Re from the speed and
          the kinematic viscosity of sea water at 10 deg C (ITTC 2011: 1.36e-6 m^2/s)

    python examples/o_rov/tow_lbm.py sphere --D-cells 40
    python examples/o_rov/tow_lbm.py rov --dir x --U 0.5 --dx 0.006
Results: examples/o_rov/results/tow/<case>.json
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
sys.path.insert(0, str(ROOT))

from src.aero import wind_tunnel as wt  # noqa: E402

OUT = ROOT / "examples" / "o_rov" / "results" / "tow"
NU_SEA = 1.36e-6     # [m^2/s] sea water, 10 deg C, 35 g/kg (ITTC 2011, 7.5-02-01-03)
RHO_SEA = 1025.0     # [kg/m^3] (the ROV simulator's "Offshore" environment)


def sphere_mesh(r: float, n: int = 48):
    th = np.linspace(0, math.pi, n + 1)
    ph = np.linspace(0, 2 * math.pi, 2 * n, endpoint=False)
    V = [[0, 0, r]]
    for t in th[1:-1]:
        for p in ph:
            V.append([r * math.sin(t) * math.cos(p), r * math.sin(t) * math.sin(p), r * math.cos(t)])
    V.append([0, 0, -r])
    V = np.array(V)
    m = 2 * n
    F = []
    for j in range(m):
        F.append([0, 1 + j, 1 + (j + 1) % m])
    for i in range(n - 2):
        a, b = 1 + i * m, 1 + (i + 1) * m
        for j in range(m):
            F += [[a + j, b + j, b + (j + 1) % m], [a + j, b + (j + 1) % m, a + (j + 1) % m]]
    last = len(V) - 1
    a = 1 + (n - 2) * m
    for j in range(m):
        F.append([a + j, last, a + (j + 1) % m])
    return V, np.array(F)


def box_mesh(h):
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
                  [1, 5, 7], [1, 7, 3]])
    return s, F


def rov_parts():
    """The wetted solid of the BlueROV2 Heavy (``src/rov/vehicle_mesh.py:hydro_parts``: CAD frame, thrusters with propellers and
    lights as they are; sealed enclosures and foam under the fairings as convex hulls) in 13 labelled groups (frame, two
    enclosures, foam, lights, eight thrusters)."""
    from src.rov.vehicle_mesh import hydro_parts

    hp = hydro_parts()
    groups = list(dict.fromkeys(g for g, _, _, _ in hp))
    parts = [wt.MeshPart(name=f"{g}:{n}", vertices=V, faces=F) for g, n, V, F in hp]
    labels = [groups.index(g) + 1 for g, _, _, _ in hp]
    return parts, labels, groups


# body direction of the tow -> rotation body -> tunnel (the water flows along tunnel +x, i.e. the body moves along -x
# of the tunnel; for a tow of the body along +d the water comes from +d: tunnel x = -d)
def tunnel_rotation(direction: str) -> np.ndarray:
    d = {"x": [1, 0, 0], "-x": [-1, 0, 0], "y": [0, 1, 0], "-y": [0, -1, 0], "z": [0, 0, 1], "-z": [0, 0, -1]}[direction]
    d = np.array(d, float)
    ex = -d                                   # tunnel x in body axes
    up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.5 else np.array([1.0, 0.0, 0.0])
    ey = np.cross(up, ex)
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    return np.stack([ex, ey, ez])             # rows: tunnel axes in body coordinates -> R (body -> tunnel)


def run_case(name, parts, labels, R, dx, shape, origin, Re, L_ref, area, u_lat, smag, t_min, t_max, window, tol, extra):
    nu_lat = u_lat * (L_ref / dx) / Re
    print(f"[{name}] shape {shape} ({np.prod(shape) / 1e6:.1f} M cells), dx {dx * 1e3:.2f} mm, Re {Re:.3g}, nu_lat {nu_lat:.3g}, "
          f"tau0 - 1/2 = {3 * nu_lat:.2e}", flush=True)
    t0 = time.time()
    res, tun = wt.measure(parts, R, origin, dx, shape, nu_lat=nu_lat, area=area, length=L_ref, u_lat=u_lat, smagorinsky=smag,
                          t_min=t_min, t_max=t_max, window=window, tol=tol, labels=labels, ramp_steps=2000, verbose=True)
    vol = sum(res["lattice_volume"].values())
    fvol = sum(res["fine_volume"].values())
    # frontal (projected) area of the solid cells seen by the flow (tunnel x)
    part = tun.part
    proj = float((part > 0).any(axis=0).sum() * dx * dx)
    ts = (shape[1] * dx, shape[2] * dx)
    bl = wt.blockage_corrections(proj, vol, ts)
    out = dict(case=name, dx=dx, shape=list(shape), Re=Re, nu_lat=nu_lat, u_lat=u_lat, smagorinsky=smag, L_ref=L_ref, area_ref=area,
               CF_t=res["CF_t"].tolist(), CM_t=res["CM_t"].tolist(), CF_b=res["CF_b"].tolist(), CM_b=res["CM_b"].tolist(),
               parts_b=res["parts_b"].tolist(), change_b=res["change_b"].tolist(), std_t=res["std_t"].tolist(),
               steps=res["steps"], avg_steps=res["avg_steps"], converged=bool(res["converged"]), mlups=res["mlups"],
               wall_s=time.time() - t0, solid_cells=res["solid_cells"], thin_cells=res["thin_cells"], lattice_volume=vol,
               fine_volume=fvol, projected_area=proj, blockage=bl, CD_corrected=res["CF_t"][0] / bl["q_factor"],
               history_CD=[float(h[0]) for h in res["history_t"]], **extra)
    print(f"[{name}] C_D (on A_ref {area:.4f} m^2) = {res['CF_t'][0]:.4f}, blockage-corrected {out['CD_corrected']:.4f} "
          f"(area ratio {bl['area_ratio']:.3f}), converged {res['converged']}, {res['steps']} steps, {out['wall_s'] / 60:.1f} min, "
          f"{res['mlups']:.0f} MLUPS", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=["sphere", "cube", "rov"])
    ap.add_argument("--D-cells", type=int, default=40)
    ap.add_argument("--Re", type=float, default=None)
    ap.add_argument("--dir", default="x", help="rov: tow direction in body axes (x, y, z = down, -z = up)")
    ap.add_argument("--U", type=float, default=0.5, help="rov: tow speed [m/s] (sets Re with the sea-water viscosity)")
    ap.add_argument("--dx", type=float, default=0.006, help="rov: lattice spacing [m]")
    ap.add_argument("--u-lat", type=float, default=0.06)
    ap.add_argument("--smag", type=float, default=0.1)
    ap.add_argument("--tmax", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    if a.case in ("sphere", "cube"):
        n = a.D_cells
        D = 0.2
        dx = D / n
        shape = (12 * n, 6 * n, 6 * n)
        origin = np.array([3.5 * n * dx, 3 * n * dx, 3 * n * dx])
        if a.case == "sphere":
            V, F = sphere_mesh(0.5 * D, 64)
            Re = a.Re or 1.0e4
            area = math.pi * D * D / 4
        else:
            V, F = box_mesh(0.5 * D)
            Re = a.Re or 1.0e5
            area = D * D
        parts = [wt.MeshPart(name=a.case, vertices=V, faces=F)]
        flow_steps = n / a.u_lat
        run_case(f"{a.case}_n{n}_Re{Re:.0e}{a.tag}", parts, None, np.eye(3), dx, shape, origin, Re, D, area, a.u_lat, a.smag,
                 t_min=int(20 * flow_steps), t_max=a.tmax or int(60 * flow_steps), window=int(5 * flow_steps), tol=0.01,
                 extra=dict(D=D))
        return
    parts, labels, groups = rov_parts()
    R = tunnel_rotation(a.dir)
    L = 0.457
    ext = np.array([0.457, 0.575, 0.254])        # body x, y, z extents
    ext_t = np.abs(R) @ ext                      # extents in tunnel axes
    A_ref = {"x": 0.0877, "-x": 0.0877, "y": 0.1131, "-y": 0.1131, "z": 0.2049, "-z": 0.2049}[a.dir]  # von Benzon Table 5
    dx = a.dx
    # test section: about 5 % blockage; 1.5 body lengths upstream, 4 downstream
    W = max(1.5, 2.6 * ext_t[1])
    H = max(1.2, 2.6 * ext_t[2], A_ref / 0.05 / W)
    Lx = 1.5 * max(ext_t[0], 0.46) + ext_t[0] + 4.0 * max(ext_t[0], 0.46)
    shape = (int(Lx / dx), int(W / dx), int(H / dx))
    origin = np.array([(1.5 * max(ext_t[0], 0.46) + 0.5 * ext_t[0]), 0.5 * shape[1] * dx, 0.5 * shape[2] * dx])
    Re = a.U * L / NU_SEA
    flow_steps = (ext_t[0] / dx) / a.u_lat
    out = run_case(f"rov_{a.dir.replace('-', 'm')}_U{a.U:g}_dx{dx * 1e3:g}mm{a.tag}", parts, labels, R, dx, shape, origin, Re, L, A_ref,
                   a.u_lat, a.smag, t_min=int(15 * flow_steps), t_max=a.tmax or int(40 * flow_steps), window=int(4 * flow_steps),
                   tol=0.01, extra=dict(direction=a.dir, U=a.U, groups=groups, R_body_to_tunnel=R.tolist()))
    # quadratic damping coefficient in the tow direction: F = -K |U| U, K = 1/2 rho C_D A
    K = 0.5 * RHO_SEA * out["CD_corrected"] * A_ref
    out["K_quadratic"] = K
    out["force_N"] = 0.5 * RHO_SEA * a.U ** 2 * out["CD_corrected"] * A_ref
    print(f"   -> quadratic damping {K:.1f} N s^2/m^2 (drag {out['force_N']:.2f} N at {a.U} m/s)")
    (OUT / f"{out['case']}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
