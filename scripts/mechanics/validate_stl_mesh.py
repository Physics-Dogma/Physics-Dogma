#!/usr/bin/env python
"""Validation of the STL object meshes (src/nonlinear/stl_mesher.py) on our solver, full models only.

    python scripts/mechanics/validate_stl_mesh.py squeeze  [--levels 3] [--mesh t10|hexdom|both]
    python scripts/mechanics/validate_stl_mesh.py quality

``squeeze``: sphere (R = 12 mm) and cylinder (R = 12 mm, L = 30 mm) squeezed between two rigid flat
frictionless plates (neo-Hookean silicone, ν = 0.49, mean dilatation, penalty α = 1000, floating frame),
force-displacement up to 10 % of the diameter, for the structured primitive meshes and the STL meshes at
2-3 refinement levels; sphere against Hertz. Results in results/stl_mesh/*.json (small).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nonlinear import analytic  # noqa: E402
from src.nonlinear.hyperelastic import SILICONE  # noqa: E402
from src.nonlinear.mesher import cylinder_mesh, sphere_mesh  # noqa: E402
from src.nonlinear.scenarios import SqueezeCase, mesh_size, plate_pair  # noqa: E402
from src.nonlinear.stl_mesher import primitive_surface, stl_tet_mesh, tet4_quality  # noqa: E402

OUT = ROOT / "results" / "stl_mesh"
STL_DIR = OUT / "stl"
R = 0.012
L = 0.030
FR = np.array([0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10])  # squeeze / diameter


def stl_path(shape: str, h: float) -> Path:
    STL_DIR.mkdir(parents=True, exist_ok=True)
    name = f"sphere_R12_h{h * 1e3:.1f}mm.stl" if shape == "sphere" else f"cylinder_R12_L30_h{h * 1e3:.1f}mm.stl"
    p = STL_DIR / name
    if not p.exists():
        kw = {"radius": R} if shape == "sphere" else {"radius": R, "length": L}
        primitive_surface(shape, h, **kw).export(p)
    return p


def squeeze(om, direction, label: str, solid=None, extra: dict | None = None) -> dict:
    n = np.asarray(direction, float)
    n /= np.linalg.norm(n)
    depth = FR[-1] * 2 * R
    t0 = time.perf_counter()
    case = SqueezeCase(om, SILICONE, plate_pair(om, n, depth), depth, "mean_dilatation", penalty_alpha=1000.0, solid=solid)
    res = case.run(t_targets=FR / FR[-1])
    d = np.array([s["squeeze"] for s in res["steps"]])
    out = {"label": label, "n_nodes": int(om.n_nodes), "n_dof": int(om.n_dofs), "h_median_edge": mesh_size(om),
           "ok": bool(res["ok"]), "squeeze": d.tolist(), "force": [s["force"] for s in res["steps"]],
           "force_other_plate": [s["force_planes"][1] for s in res["steps"]],
           "penetration": [s["max_penetration"] for s in res["steps"]],
           "newton_iterations": int(res["stats"]["newton_iterations"]), "cuts": int(res["stats"]["cuts"]),
           "wall_s_measured_under_load": round(time.perf_counter() - t0, 1), **(extra or {})}
    print(f"  {label}: {om.n_dofs} DOF, ok {res['ok']}, F(10 %) = {out['force'][-1]:.4f} N, "
          f"{out['wall_s_measured_under_load']} s", flush=True)
    return out


def side_direction(v: np.ndarray) -> np.ndarray:
    """Radial direction of the cylinder STL vertex line closest to +x (the plates touch along a vertex line)."""
    ang = np.arctan2(v[:, 1], v[:, 0])
    k = int(np.argmin(np.abs(ang)))
    return np.array([np.cos(ang[k]), np.sin(ang[k]), 0.0])


def run_squeeze(levels: int, which: str, shapes=("sphere", "cylinder"), tag: str = "") -> None:
    import trimesh

    from src.nonlinear.scenarios import symmetric_squeeze_case

    OUT.mkdir(parents=True, exist_ok=True)
    name = {"t10": "squeeze_t10", "hexdom": "squeeze_hexdom"}[which] + tag + ".json"
    path = OUT / name
    res = {"material": SILICONE.to_dict(), "formulation": "mean_dilatation", "penalty_alpha": 1000.0, "fr": FR.tolist(),
           "sphere": [], "cylinder": []}
    hs = [0.003, 0.0016, 0.0008][:levels]
    d_sq = FR * 2 * R
    res["hertz"] = analytic.hertz_sphere_force(SILICONE.youngs_modulus, SILICONE.poisson_ratio, R, d_sq).tolist()

    def save():
        path.write_text(json.dumps(res, indent=1))

    if which == "t10" and "sphere" in shapes:
        print("structured sphere (full) and octant references", flush=True)
        for n in (8,):  # full structured n_diam = 12 (48k DOF) is slow; the octant references below are exact
            om = sphere_mesh(R, n_diam=n)
            res["sphere"].append(squeeze(om, [0, 0, 1], f"structured full n_diam={n}", extra={
                "mesh": "structured", "level": n, "quality": tet4_quality(om.nodes, om.tets)}))
            save()
        for n in (8, 16, 24):
            om = sphere_mesh(R, n_diam=n, symmetry_axes=(0, 1, 2))
            t0 = time.perf_counter()
            case = symmetric_squeeze_case(om, SILICONE, 2, FR[-1] * 2 * R, "mean_dilatation", penalty_alpha=1000.0)
            r = case.run(t_targets=FR / FR[-1])
            res["sphere"].append({"label": f"structured octant n_diam={n} (reference)", "mesh": "structured_octant", "level": n,
                                  "n_dof": int(om.n_dofs), "ok": bool(r["ok"]), "squeeze": [x["squeeze"] for x in r["steps"]],
                                  "force": [x["force"] for x in r["steps"]],
                                  "wall_s_measured_under_load": round(time.perf_counter() - t0, 1)})
            print(f"  octant n_diam={n}: F(10 %) = {res['sphere'][-1]['force'][-1]:.4f} N", flush=True)
            save()
        print("STL sphere", flush=True)
        for h in hs:
            p = stl_path("sphere", h)
            surf = trimesh.load(p)
            v = np.asarray(surf.vertices)
            fc = v[surf.faces[0]].mean(axis=0)
            for curved in (False, True):
                om = stl_tet_mesh(p, h, curved=curved)
                for nm, dvec in (("vertex", v[0]), ("facet", fc)):
                    if h < 0.001 and (nm == "facet" or not curved):
                        continue  # finest level: the curved mesh through a vertex only (cost)
                    res["sphere"].append(squeeze(om, dvec, f"STL h={h * 1e3:.1f} mm {'curved' if curved else 'faceted'}, "
                                                 f"plates through a {nm}", extra={
                        "mesh": "stl_t10", "level": h, "curved": curved, "direction": nm,
                        "quality": om.meta["tet_quality"], "stl_edge": om.meta["surface"]["edge_length"],
                        "volume": om.meta["volume"]}))
                    save()
    if which == "t10" and "cylinder" in shapes:
        print("structured cylinder (full) and octant references", flush=True)
        for n in (8,):
            om = cylinder_mesh(R, L, n_diam=n, n_len=int(round(n * L / (2 * R))))
            res["cylinder"].append(squeeze(om, [1, 0, 0], f"structured full n_diam={n}", extra={
                "mesh": "structured", "level": n, "quality": tet4_quality(om.nodes, om.tets)}))
            save()
        for n in (8, 16, 24):
            om = cylinder_mesh(R, L, n_diam=n, n_len=int(round(n * L / (2 * R))), symmetry_axes=(0, 1, 2))
            t0 = time.perf_counter()
            case = symmetric_squeeze_case(om, SILICONE, 0, FR[-1] * 2 * R, "mean_dilatation", penalty_alpha=1000.0)
            r = case.run(t_targets=FR / FR[-1])
            res["cylinder"].append({"label": f"structured octant n_diam={n} (reference)", "mesh": "structured_octant",
                                    "level": n, "n_dof": int(om.n_dofs), "ok": bool(r["ok"]),
                                    "squeeze": [x["squeeze"] for x in r["steps"]], "force": [x["force"] for x in r["steps"]],
                                    "wall_s_measured_under_load": round(time.perf_counter() - t0, 1)})
            print(f"  octant n_diam={n}: F(10 %) = {res['cylinder'][-1]['force'][-1]:.4f} N", flush=True)
            save()
        print("STL cylinder", flush=True)
        for h in hs:
            p = stl_path("cylinder", h)
            v = np.asarray(trimesh.load(p).vertices)
            for curved in (False, True):
                if h < 0.001 and not curved:
                    continue
                om = stl_tet_mesh(p, h, curved=curved)
                res["cylinder"].append(squeeze(om, side_direction(v), f"STL h={h * 1e3:.1f} mm {'curved' if curved else 'faceted'}",
                                               extra={"mesh": "stl_t10", "level": h, "curved": curved,
                                                      "quality": om.meta["tet_quality"], "stl_edge": om.meta["surface"]["edge_length"],
                                                      "volume": om.meta["volume"]}))
                save()
    if which == "hexdom":
        from src.nonlinear.mixed_solid import solid_for_mesh
        from src.nonlinear.stl_mesher import stl_hex_dominant_mesh

        for shape in shapes:
            for h in hs:
                p = stl_path(shape, h)
                v = np.asarray(trimesh.load(p).vertices)
                for fac in (1.5, 2.0):
                  if h < 0.001 and fac != 2.0:
                    continue
                  try:
                      om = stl_hex_dominant_mesh(p, h, h_hex=fac * h, curved=True)
                  except ValueError as e:
                      print(f"  hex-dominant h={h * 1e3:.1f} mm, h_hex={fac:g} h: {e}", flush=True)
                      res[shape].append({"label": f"hex-dominant h={h * 1e3:.1f} mm, h_hex={fac:g} h", "mesh": "stl_hexdom",
                                         "ok": False, "error": str(e)})
                      continue
                  dvec = v[0] if shape == "sphere" else side_direction(v)
                  solid = solid_for_mesh(om, SILICONE, "mean_dilatation")
                  res[shape].append(squeeze(om, dvec, f"hex-dominant h={h * 1e3:.1f} mm, h_hex={fac:g} h, curved", solid=solid, extra={
                    "mesh": "stl_hexdom", "level": h, "h_hex": fac * h, "curved": True, "quality": om.meta.get("tet_quality"),
                    "hex": om.meta.get("hex_quality"), "n_hex": int(om.mesh.n_hexes), "n_tet": int(om.mesh.n_tets),
                    "n_ties": int(om.mesh.n_ties), "hex_volume_fraction": float(om.mesh.hex_volume_fraction()),
                    "volume": om.meta["volume"]}))
                save()
    save()
    print("wrote", path)


def pawn_stl() -> Path:
    """A non-primitive test object: a solid of revolution with a waist and a bulb (pawn-like, 30 mm tall,
    profile below), stretched by 1.15 along x (elliptic sections: no rotational symmetry); STL in mm."""
    import trimesh

    p = STL_DIR / "pawn_elliptic_mm.stl"
    if p.exists():
        return p
    STL_DIR.mkdir(parents=True, exist_ok=True)
    zs = np.linspace(0.0, 30.0, 61)
    # radius [mm]: foot 11, waist 7 at z = 10, bulb 12 at z = 20, rounded top at z = 30
    from scipy.interpolate import PchipInterpolator

    anchors = np.array([[0.0, 11.0], [3.0, 11.0], [10.0, 7.0], [20.0, 12.0], [26.0, 9.5], [29.0, 5.0], [30.0, 0.0]])
    rho = PchipInterpolator(anchors[:, 0], anchors[:, 1])(zs)
    prof = np.vstack([[0.0, 0.0], np.stack([rho, zs], axis=1)[:-1], [0.0, 30.0]])
    prof = prof[np.r_[True, np.any(np.diff(prof, axis=0) != 0, axis=1)]]
    m = trimesh.creation.revolve(prof, sections=56)
    m.vertices[:, 0] *= 1.15
    m.export(p)
    return p


def run_grasp(model: str, h: float, hexdom: bool, force: float, curved: bool, label: str, rom: int | None = None,
              dynamic: bool = False, h_hex_factor: float = 1.5) -> dict:
    """Grasp and lift of the pawn by the Panda (src/grasp/object_grasp.py), full model unless ``rom``."""
    from src.fem.material import LinearElasticMaterial
    from src.grasp.object_grasp import GraspSettings, ObjectGraspSim
    from src.grasp.stl_object import STLDynamicFEMObject, STLFEMObject
    from src.nonlinear.hyperelastic import RUBBER

    mesh = {"path": str(pawn_stl()), "h": h, "units": "mm", "curved": curved, "hex_dominant": hexdom, "center": "centroid"}
    if hexdom:
        mesh["h_hex"] = h_hex_factor * h
    t0 = time.perf_counter()
    if dynamic:
        mat = LinearElasticMaterial(1.0e6, 0.45, 1100.0, "rubber")
        obj = STLDynamicFEMObject(mat, mesh=mesh, rom=rom)
    else:
        mat = RUBBER if model == "nonlinear" else LinearElasticMaterial(1.0e6, 0.45, 1100.0, "rubber")
        obj = STLFEMObject(model, mat, mesh=mesh)
    st = GraspSettings(force_target=force, idle_s=0.02, approach_s=0.3, hold_s=0.3, lift_height=0.005, lift_speed=0.01,
                       settle_s=0.05, release_s=0.0)
    sim = ObjectGraspSim(obj, st)
    t_build = time.perf_counter() - t0
    err = None
    max_strain = 0.0
    steps = 0
    try:
        while not sim.done and sim.t < 20.0:
            sim.step()
            steps += 1
            if sim.grip_force() > 0 and steps % 5 == 0:
                max_strain = max(max_strain, obj.max_principal_strain())
    except Exception as e:  # report the failure (PhysicsStepError and others)
        err = f"{type(e).__name__}: {e}"
    max_strain = max(max_strain, obj.max_principal_strain())
    log = sim.log
    grip = 0.5 * (np.asarray(log["F_left"]) + np.asarray(log["F_right"]))
    out = {"label": label, "model": model, "dynamic": dynamic, "rom": rom, "h": h, "hex_dominant": hexdom, "curved": curved,
           "n_dof": int(obj.n_dof), "n_tet": int(obj.om.mesh.n_tets), "n_hex": int(obj.om.mesh.n_hexes),
           "n_ties": int(obj.om.mesh.n_ties), "mass_kg": float(obj.mass),
           "success": bool(sim.success()) if err is None else False, "phase": sim.phase, "message": sim.message,
           "error": err, "failed": None if sim.failed is None else str(sim.failed), "t_end": float(sim.t), "steps": steps,
           "force_target": force, "grip_force_final": float(sim.grip_force()), "grip_force_max": float(grip.max()),
           "lift_height": float(sim.lift_height()), "max_principal_green_strain": max_strain,
           "max_deformation_m": float(np.max(log["deformation"])) if len(log["deformation"]) else 0.0,
           "cuts": int(np.sum(log["cuts"])), "iterations": int(np.sum(log["iterations"])),
           "t": np.asarray(log["t"]).tolist(), "grip": grip.tolist(), "phase_log": list(log["phase"]),
           "center_z": np.asarray(log["center"])[:, 2].tolist() if len(log["center"]) else [],
           "setup_s_measured_under_load": round(t_build, 1),
           "wall_s_measured_under_load": round(time.perf_counter() - t0, 1)}
    if hasattr(obj, "rom_info"):
        out["rom_info"] = {k: v for k, v in obj.rom_info.items() if k != "fixed_interface_hz"}
    print(f"  {label}: {out['n_dof']} DOF, success {out['success']}, phase {out['phase']}, grip {out['grip_force_final']:.3f} N, "
          f"strain {max_strain:.4f}, err {err}, {out['wall_s_measured_under_load']} s", flush=True)
    return out


def plot_squeeze() -> None:
    """Force-squeeze curves (sphere with Hertz, cylinder) and the error at 10 % squeeze against the finest
    structured reference versus the number of DOF: results/stl_mesh/squeeze.png, squeeze_summary.json."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {}
    for pth in sorted(OUT.glob("squeeze_t10*.json")) + sorted(OUT.glob("squeeze_hexdom*.json")):
        if True:
            d = json.loads(pth.read_text())
            for k in ("sphere", "cylinder"):
                runs.setdefault(k, []).extend(d[k])
            runs["hertz"] = d["hertz"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    summ = {}
    for col, shape in enumerate(("sphere", "cylinder")):
        rs = [r for r in runs.get(shape, []) if r.get("ok")]
        ref = [r for r in rs if r["mesh"] == "structured_octant"]
        ref = max(ref, key=lambda r: r["level"]) if ref else None
        a0, a1 = ax[0, col], ax[1, col]
        for r in rs:
            d = np.asarray(r["squeeze"]) * 1e3
            ls = {"structured": "-", "structured_octant": "-", "stl_t10": "--", "stl_hexdom": ":"}[r["mesh"]]
            a0.plot(d, r["force"], ls, marker="o", ms=2, lw=1, label=r["label"])
        if shape == "sphere":
            a0.plot(np.asarray(rs[0]["squeeze"]) * 1e3, runs["hertz"], "k-", lw=2, alpha=0.4, label="Hertz")
        a0.set_xlabel("squeeze [mm]")
        a0.set_ylabel("plate force [N]")
        a0.set_title(f"{shape}: silicone, frictionless plates")
        a0.legend(fontsize=5)
        if ref is None:
            continue
        Fr = np.asarray(ref["force"])
        rows = []
        for r in rs:
            if r is ref:
                continue
            F = np.asarray(r["force"])
            e10 = float(F[-1] / Fr[-1] - 1)
            e2 = float(F[3] / Fr[3] - 1)  # 2 % squeeze
            rows.append({"label": r["label"], "mesh": r["mesh"], "n_dof": r["n_dof"], "err_10pct": e10, "err_2pct": e2,
                         "min_dihedral_deg": (r.get("quality") or {}).get("min_dihedral_deg")})
            mk = {"structured": "s", "structured_octant": "D", "stl_t10": "o", "stl_hexdom": "^"}[r["mesh"]]
            dof = r["n_dof"] * (8 if r["mesh"] == "structured_octant" else 1)
            a1.loglog(dof, max(abs(e10), 1e-5), mk, label=r["label"])
        a1.set_xlabel("DOF of the full model (octant: x 8)")
        a1.set_ylabel("|F / F_ref - 1| at 10 % squeeze")
        a1.set_title(f"reference: {ref['label']}")
        a1.legend(fontsize=5)
        summ[shape] = {"reference": ref["label"], "F_ref_10pct": float(Fr[-1]), "rows": rows}
        if shape == "sphere":
            H = np.asarray(runs["hertz"])
            summ[shape]["hertz_ratio_reference"] = (Fr / H).tolist()
    fig.tight_layout()
    fig.savefig(OUT / "squeeze.png", dpi=110)
    (OUT / "squeeze_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["squeeze", "grasp", "rom", "plot"])
    ap.add_argument("--h", type=float, default=0.003)
    ap.add_argument("--hexdom", action="store_true")
    ap.add_argument("--h-hex-factor", type=float, default=1.5)
    ap.add_argument("--model", default="nonlinear")
    ap.add_argument("--force", type=float, default=1.0)
    ap.add_argument("--rom-r", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--levels", type=int, default=2)  # level 3 (h = 0.8 mm, 82k-122k DOF) needs > 50 GB (OOM)
    ap.add_argument("--shapes", default="sphere,cylinder")
    ap.add_argument("--tag", default="")
    ap.add_argument("--mesh", choices=["t10", "hexdom"], default="t10")
    a = ap.parse_args()
    if a.part == "squeeze":
        run_squeeze(a.levels, a.mesh, tuple(a.shapes.split(",")), a.tag)
    elif a.part == "plot":
        plot_squeeze()
    elif a.part == "grasp":
        lab = f"pawn {a.model} full, {'hex-dominant' if a.hexdom else 'T10'}, h = {a.h * 1e3:.1f} mm"
        r = run_grasp(a.model, a.h, a.hexdom, a.force, True, lab, h_hex_factor=a.h_hex_factor)
        name = a.out or f"grasp_{a.model}_{'hexdom' if a.hexdom else 't10'}_h{a.h * 1e3:.1f}.json"
        (OUT / name).write_text(json.dumps(r, indent=1))
    elif a.part == "rom":
        res = {}
        res["full"] = run_grasp("linear", a.h, False, a.force, True, "pawn linear dynamic full", dynamic=True)
        res["rom"] = run_grasp("linear", a.h, False, a.force, True, f"pawn linear dynamic CMS-POD r={a.rom_r}", rom=a.rom_r,
                               dynamic=True)
        f, r = np.asarray(res["full"]["grip"]), np.asarray(res["rom"]["grip"])
        n = min(len(f), len(r))
        res["grip_max_abs_diff"] = float(np.abs(f[:n] - r[:n]).max())
        res["grip_rel_diff_at_end"] = float(abs(f[n - 1] - r[n - 1]) / max(abs(f[n - 1]), 1e-12))
        cz_f, cz_r = np.asarray(res["full"]["center_z"]), np.asarray(res["rom"]["center_z"])
        m = min(len(cz_f), len(cz_r))
        res["center_z_max_abs_diff_m"] = float(np.abs(cz_f[:m] - cz_r[:m]).max())
        (OUT / (a.out or f"rom_linear_h{a.h * 1e3:.1f}.json")).write_text(json.dumps(res, indent=1))
        print({k: v for k, v in res.items() if k not in ("full", "rom")})


if __name__ == "__main__":
    main()
