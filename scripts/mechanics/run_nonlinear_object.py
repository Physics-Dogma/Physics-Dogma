#!/usr/bin/env python
"""Verification and offline products of the nonlinear (neo-Hookean, Total Lagrangian) object model.

    python scripts/mechanics/run_nonlinear_object.py --stage 1          # element / material verification (≈ 50 min on 7 procs)
    python scripts/mechanics/run_nonlinear_object.py --stage 2          # plate contact, Hertz, line contact, friction (≈ 2 h)
    python scripts/mechanics/run_nonlinear_object.py --stage 3          # snapshots, POD-Galerkin, ECSW, offline products
                                                              # (≈ 40 CPU hours of full solves, cached)
    python scripts/mechanics/run_nonlinear_object.py --stage 3 --snapshots-only [--which general|canonical|ctest|family]
    python scripts/mechanics/run_nonlinear_object.py --stage 3 --family-only    # grasp-family study, merged into stage3.json
    python scripts/mechanics/run_nonlinear_object.py --stage 3 --timing-only    # clean timing (run on an idle machine)
    python scripts/mechanics/run_nonlinear_object.py --stage 1 --quick          # coarse smoke run (results/studies/nonlinear_object/quick/)

Writes tables (JSON), figures (PNG) and ``summary.md`` into ``results/studies/nonlinear_object/stage<k>/``
(gitignored). Stage 3 caches the full-order snapshots in ``results/studies/nonlinear_object/stage3/snapshots/``, stores
the POD bases in ``results/studies/nonlinear_object/rom/`` and the small ECSW sets (elements, weights, mesh and model
parameters) in ``data/nonlinear_object/`` (``--rom-dir``) for the grasp loop.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.nonlinear import analytic  # noqa: E402
from src.nonlinear.contact import PenaltyContact, RigidPlane  # noqa: E402
from src.nonlinear.hyperelastic import FOAM, MATERIALS, RUBBER, SILICONE, NeoHookeanMaterial  # noqa: E402
from src.nonlinear.mesher import box_mesh, cylinder_mesh, sphere_mesh  # noqa: E402
from src.nonlinear.scenarios import SqueezeCase, plate_pair, symmetric_squeeze_case  # noqa: E402
from src.nonlinear.solid import HyperelasticSolid  # noqa: E402
from src.nonlinear.static import StaticProblem  # noqa: E402

OUT = ROOT / "results" / "studies" / "nonlinear_object"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "legend.fontsize": 9, "figure.dpi": 130})

# Object sizes (parameterised; ~24 mm across so the 32 → 16 mm jaw opening of the grasp configs covers
# a 33 % squeeze)
R_SPHERE = 0.012
R_CYL, L_CYL = 0.012, 0.030
BOX = (0.030, 0.024, 0.020)
SQUEEZE_AXIS = {"sphere": 2, "cylinder": 0, "box": 1}  # grasp direction in the object frame
WIDTH = {"sphere": 2 * R_SPHERE, "cylinder": 2 * R_CYL, "box": BOX[1]}
COL = {"silicone": "#0000FF", "rubber": "#009E73", "foam": "#CC79A7"}
PROCS = 6


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


PRODUCTION_MESH = {
    "sphere": {"radius": R_SPHERE, "n_diam": 8},
    "cylinder": {"radius": R_CYL, "length": L_CYL, "n_diam": 8, "n_len": 10},
    "box": {"size": list(BOX), "n": [10, 8, 6]},
}


def production_mesh(shape: str, symmetry_axes=()):
    """Meshes used for the stage 2 curves and the reduced model (≈ 15k DOFs for the full object)."""
    from src.nonlinear.mesher import make_object_mesh

    return make_object_mesh(shape, symmetry_axes=symmetry_axes, **PRODUCTION_MESH[shape])


# =============================================================================================
# Stage 1: element / material verification
# =============================================================================================
def s1_consistency() -> list[dict]:
    rng = np.random.default_rng(0)
    om = box_mesh(size=(0.01, 0.01, 0.01), n=(2, 2, 2))
    from scipy.spatial.transform import Rotation

    rows = []
    for mat in (SILICONE, RUBBER, FOAM, SILICONE.with_form("decoupled")):
        for form in ("displacement", "mean_dilatation"):
            s = HyperelasticSolid(om.nodes, om.tets, mat, form)
            u = 3e-4 * rng.standard_normal(s.n_dof)  # strains of O(10 %)
            E, f, K = s.assemble(u)
            v = rng.standard_normal(s.n_dof)
            h = 1e-7
            fd = (s.internal_force(u + h * v) - s.internal_force(u - h * v)) / (2 * h)
            Ed = (s.energy(u + h * v) - s.energy(u - h * v)) / (2 * h)
            Rm = Rotation.from_rotvec([0.3, -0.5, 1.1]).as_matrix()
            X = s.nodes
            f_rot = s.internal_force(((X @ Rm.T) - X).reshape(-1))
            x = X + u.reshape(-1, 3)
            E2, f2, _ = s.assemble((x @ Rm.T - X).reshape(-1), tangent=False)
            rows.append({
                "material": mat.name, "law": mat.form, "formulation": form,
                "tangent_vs_fd": float(np.linalg.norm(K @ v - fd) / np.linalg.norm(fd)),
                "force_vs_energy_fd": float(abs(Ed - f @ v) / abs(f @ v)),
                "tangent_symmetry": float(abs(K - K.T).max() / abs(K).max()),
                "rest_force_max": float(np.abs(s.internal_force(np.zeros(s.n_dof))).max()),
                "rigid_rotation_force_rel": float(np.abs(f_rot).max() / np.abs(f).max()),
                "objectivity_energy_rel": float(abs(E2 - E) / abs(E)),
                "objectivity_force_rel": float(np.linalg.norm(f2.reshape(-1, 3) @ Rm - f.reshape(-1, 3)) / np.linalg.norm(f)),
            })
    return rows


def _cantilever(n, mat, form, F, linear=False):
    """Clamped 30 × 10 × 10 mm beam, tip load F (−z) + 0.3 F (+y) spread over the tip-face nodes."""
    import scipy.sparse.linalg as spla

    from src.fem.assembly import assemble_global_stiffness
    from src.fem.material import LinearElasticMaterial

    om = box_mesh(size=(0.03, 0.01, 0.01), n=n)
    X = om.nodes
    clamp = np.flatnonzero(np.isclose(X[:, 0], X[:, 0].min()))
    cd = (3 * clamp[:, None] + np.arange(3)).ravel()
    tip = np.flatnonzero(np.isclose(X[:, 0], X[:, 0].max()))
    f = np.zeros(3 * len(X))
    f[3 * tip + 2] = -F / len(tip)
    f[3 * tip + 1] = 0.3 * F / len(tip)
    free = np.setdiff1d(np.arange(3 * len(X)), cd)
    if linear:
        K = assemble_global_stiffness(X, om.tets, LinearElasticMaterial(mat.youngs_modulus, mat.poisson_ratio))
        u = np.zeros_like(f)
        u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
        return u, tip
    s = HyperelasticSolid(X, om.tets, mat, form)
    if linear is None:  # small-strain limit of the same element: K(0) u = f
        _, _, K = s.assemble(np.zeros(s.n_dof))
        u = np.zeros_like(f)
        u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
        return u, tip
    pb = StaticProblem(s, dirichlet_dofs=cd, f_ext=f)
    u, _, ok = pb.solve_path([0.25, 0.5, 0.75, 1.0])
    assert ok
    return u, tip


def s1_small_strain() -> dict:
    """Nonlinear solution at small load vs the linear FEM of ``src.fem`` (same T10 mesh)."""
    rows = []
    n = (6, 2, 2)
    for F in (1e-6, 1e-4, 1e-3, 1e-2, 1e-1):
        ul, _ = _cantilever(n, SILICONE, None, F, linear=True)
        for form in ("displacement", "mean_dilatation"):
            un, tip = _cantilever(n, SILICONE, form, F)
            u0, _ = _cantilever(n, SILICONE, form, F, linear=None)
            rows.append({"F": F, "formulation": form, "tip_uz_linear_fem": float(ul[3 * tip + 2].mean()),
                         "tip_uz_nonlinear": float(un[3 * tip + 2].mean()),
                         "rel_diff_vs_src_fem": float(np.linalg.norm(un - ul) / np.linalg.norm(ul)),
                         "rel_diff_vs_own_linearisation": float(np.linalg.norm(un - u0) / np.linalg.norm(u0)),
                         "max_strain_proxy": float(np.abs(ul).max() / 0.01)})
    # locking study of the same beam (linear limit), vs Timoshenko
    lock = []
    for nu in (0.49, 0.4999):
        mat = NeoHookeanMaterial(SILICONE.youngs_modulus, nu)
        E, G = mat.youngs_modulus, mat.mu
        L, b = 0.03, 0.01
        I = b**4 / 12
        F = 1e-4
        timo = F * L**3 / (3 * E * I) + F * L / (5 / 6 * G * b * b)
        for n in ((6, 2, 2), (12, 4, 4), (24, 8, 8)):
            rec = {"nu": nu, "mesh": list(n), "timoshenko_uz": timo}
            for form in ("displacement", "mean_dilatation"):
                u0, tip = _cantilever(n, mat, form, F, linear=None)
                rec[form] = float(-u0[3 * tip + 2].mean())
            lock.append(rec)
    return {"small_strain": rows, "cantilever_locking": lock}


def s1_uniaxial() -> dict:
    """Homogeneous compression of a block between frictionless plates vs the analytic curve."""
    a = 0.01
    out = {}
    om = box_mesh(size=(a, a, a), n=(2, 2, 2))
    X = om.nodes
    lo, hi = X.min(0), X.max(0)
    top = np.flatnonzero(np.isclose(X[:, 2], hi[2]))
    bot = np.flatnonzero(np.isclose(X[:, 2], lo[2]))
    for mat in (SILICONE, RUBBER, FOAM):
        for form in ("displacement", "mean_dilatation"):
            # (i) frictionless plates as roller supports (exact homogeneous state)
            s = HyperelasticSolid(X, om.tets, mat, form)
            dx = 3 * np.flatnonzero(np.isclose(X[:, 0], lo[0]))
            dy = 3 * np.flatnonzero(np.isclose(X[:, 1], lo[1])) + 1
            dz0 = 3 * bot + 2
            dz1 = 3 * top + 2
            dofs = np.concatenate([dx, dy, dz0, dz1])
            vals = np.concatenate([0 * dx, 0 * dy, 0 * dz0, np.full(len(dz1), -0.5 * a)])
            pb = StaticProblem(s, dirichlet_dofs=dofs, dirichlet_values=vals)
            ts = np.linspace(0.05, 1.0, 20)

            def cb(t, u, p):
                R, _, _ = p.residual(u, t, tangent=False)
                lam = 1 - 0.5 * t
                P, lt = analytic.uniaxial_nominal_stress(mat, lam)
                return {"stretch": lam, "P_fem": float(R[dz1].sum() / a**2), "P_analytic": P,
                        "lateral_fem": float(1 + u[3 * top[np.argmax(X[top, 0])]] / (hi[0] - lo[0])), "lateral_analytic": lt}

            _, rows, ok = pb.solve_path(ts, callback=cb)
            # (ii) the same block between two penalty plates (floating frame, frictionless)
            case = SqueezeCase(om, mat, plate_pair(om, [0, 0, 1], 0.5 * a), 0.5 * a, form)
            res = case.run(10, keep_states=True)
            prow = []
            for st in res["steps"]:
                x = X + st["u"].reshape(-1, 3)
                lam = (x[top, 2].mean() - x[bot, 2].mean()) / a
                P, _ = analytic.uniaxial_nominal_stress(mat, lam)
                prow.append({"stretch": float(lam), "plate_squeeze": st["squeeze"], "P_fem": -st["force"] / a**2,
                             "P_analytic": P, "penetration": st["max_penetration"]})
            out[f"{mat.name}/{form}"] = {
                "rollers": rows, "rollers_ok": ok,
                "rollers_max_rel_err": max(abs(r["P_fem"] - r["P_analytic"]) / abs(r["P_analytic"]) for r in rows),
                "plates": prow, "plates_ok": res["ok"],
                "plates_max_rel_err_at_measured_stretch": max(abs(r["P_fem"] - r["P_analytic"]) / abs(r["P_analytic"]) for r in prow),
                "plates_max_penetration_over_squeeze": max(r["penetration"] / r["plate_squeeze"] for r in prow),
            }
    return out


def _sym_squeeze(args):
    shape, n, mat_name, nu, form, frac, nsteps = args
    mat = MATERIALS[mat_name]
    if nu is not None:
        mat = NeoHookeanMaterial(mat.youngs_modulus, nu, mat.density, f"{mat.name}_nu{nu}")
    if shape == "sphere":
        om = sphere_mesh(R_SPHERE, n_diam=n, symmetry_axes=(0, 1, 2))
        axis, width = 2, 2 * R_SPHERE
    else:
        om = cylinder_mesh(R_CYL, L_CYL, n_diam=n, n_len=int(round(n * L_CYL / (2 * R_CYL))), symmetry_axes=(0, 1, 2))
        axis, width = 0, 2 * R_CYL
    t0 = time.time()
    case = symmetric_squeeze_case(om, mat, axis, frac * width, form)
    res = case.run(nsteps)
    return {"shape": shape, "n_diam": n, "material": mat.name, "nu": mat.poisson_ratio, "formulation": form,
            "n_dof_part": om.n_dofs, "n_el_part": om.n_elements, "h": case.h, "ok": res["ok"],
            "squeeze": [s["squeeze"] for s in res["steps"]], "force": [s["force"] for s in res["steps"]],
            "u_max": [s["u_max"] for s in res["steps"]], "penetration": [s["max_penetration"] for s in res["steps"]],
            "time_s": time.time() - t0, "stats": res["stats"]}


def s1_convergence(quick: bool) -> list[dict]:
    ns = (8, 12) if quick else (8, 12, 16, 20, 24)
    jobs = []
    for shape in ("sphere", "cylinder"):
        for mat, form in (("silicone", "displacement"), ("silicone", "mean_dilatation"), ("foam", "displacement")):
            for n in ns:
                if shape == "cylinder" and n > 20:
                    continue  # the finite cylinder has 25 % more cells along its length
                jobs.append((shape, n, mat, None, form, 0.30, 6))
    # near-incompressible stress test of the formulations (ν = 0.4999)
    for form in ("displacement", "mean_dilatation"):
        for n in ns[:3]:
            jobs.append(("sphere", n, "silicone", 0.4999, form, 0.30, 6))
    jobs.sort(key=lambda j: -j[1])
    with ProcessPoolExecutor(PROCS) as ex:
        return list(ex.map(_sym_squeeze, jobs))


def stage1(quick: bool) -> None:
    d = OUT / "stage1"
    t0 = time.time()
    res = {"consistency": s1_consistency()}
    print("1a consistency done")
    res.update(s1_small_strain())
    print("1b small strain done")
    res["uniaxial"] = s1_uniaxial()
    print("1c uniaxial done")
    res["convergence"] = s1_convergence(quick)
    print("1d convergence done")
    res["time_s"] = time.time() - t0
    _dump(d / "stage1.json", res)
    plot_stage1(res, d)
    write_summary1(res, d)


def plot_stage1(res, d: Path) -> None:
    # uniaxial curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for mat in ("silicone", "rubber", "foam"):
        r = res["uniaxial"][f"{mat}/displacement"]
        lam = [x["stretch"] for x in r["rollers"]]
        ax[0].plot(lam, [-x["P_analytic"] / 1e3 for x in r["rollers"]], "-", color="k", lw=1)
        ax[0].plot(lam, [-x["P_fem"] / 1e3 for x in r["rollers"]], "o", color=COL[mat], ms=4, label=f"{mat} FEM")
        p = r["plates"]
        ax[0].plot([x["stretch"] for x in p], [-x["P_fem"] / 1e3 for x in p], "x", color=COL[mat], ms=6,
                   label=f"{mat} penalty plates")
        err = [abs(x["P_fem"] - x["P_analytic"]) / abs(x["P_analytic"]) + 1e-17 for x in r["rollers"]]
        ax[1].semilogy(lam, err, "o-", color=COL[mat], ms=3, label=mat)
    ax[0].plot([], [], "-", color="k", label="analytic")
    ax[0].set_xlabel("stretch λ")
    ax[0].set_ylabel("nominal compressive stress [kPa]")
    ax[0].set_yscale("log")
    ax[0].legend()
    ax[0].invert_xaxis()
    ax[1].set_xlabel("stretch λ")
    ax[1].set_ylabel("relative error vs analytic")
    ax[1].invert_xaxis()
    ax[1].legend()
    fig.suptitle("Homogeneous uniaxial compression between frictionless plates")
    fig.tight_layout()
    fig.savefig(d / "uniaxial.png")
    plt.close(fig)
    # convergence
    conv = res["convergence"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for k, shape in enumerate(("sphere", "cylinder")):
        ax = axs[k]
        for mat, form, mk in (("silicone", "displacement", "o-"), ("silicone", "mean_dilatation", "s--"), ("foam", "displacement", "^-")):
            rows = sorted([r for r in conv if r["shape"] == shape and r["material"] == mat and r["formulation"] == form], key=lambda r: r["n_diam"])
            if not rows:
                continue
            ref = rows[-1]["force"][-1]
            ax.plot([r["h"] * 1e3 for r in rows], [r["force"][-1] / ref for r in rows], mk, color=COL[mat], label=f"{mat}, {form}")
        ax.set_xlabel("element size h [mm]")
        ax.set_ylabel("F(30 %) / F(finest)")
        ax.set_title(f"{shape}: force at 30 % squeeze")
        ax.legend()
    ax = axs[2]
    for form, mk in (("displacement", "o-"), ("mean_dilatation", "s--")):
        rows = sorted([r for r in conv if r["nu"] == 0.4999 and r["formulation"] == form], key=lambda r: r["n_diam"])
        ax.plot([r["h"] * 1e3 for r in rows], [r["force"][-1] for r in rows], mk, color="#0000FF" if form == "mean_dilatation" else "#D55E00", label=f"ν = 0.4999, {form}")
    ax.set_xlabel("element size h [mm]")
    ax.set_ylabel("sphere force at 30 % squeeze [N]")
    ax.set_title("near-incompressible stress test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "convergence.png")
    plt.close(fig)


def write_summary1(res, d: Path) -> None:
    L = ["# Stage 1: nonlinear object FEM verification", ""]
    L.append("## 1a consistency (box 10 mm, 2x2x2 cells, random u with strains ~10 %)")
    L.append("| material | law | formulation | tangent vs FD | force vs energy FD | rest force [N] | rigid rotation force (rel) | objectivity (energy, force) |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|")
    for r in res["consistency"]:
        L.append(f"| {r['material']} | {r['law']} | {r['formulation']} | {r['tangent_vs_fd']:.1e} | {r['force_vs_energy_fd']:.1e} | "
                 f"{r['rest_force_max']:.1e} | {r['rigid_rotation_force_rel']:.1e} | {r['objectivity_energy_rel']:.1e}, {r['objectivity_force_rel']:.1e} |")
    L += ["", "## 1b small strain vs linear FEM (silicone cantilever 30x10x10 mm, 6x2x2 cells)",
          "| tip load [N] | formulation | rel. diff vs src.fem linear | rel. diff vs own linearisation |", "|---:|---|---:|---:|"]
    for r in res["small_strain"]:
        L.append(f"| {r['F']:.0e} | {r['formulation']} | {r['rel_diff_vs_src_fem']:.2e} | {r['rel_diff_vs_own_linearisation']:.2e} |")
    L += ["", "Cantilever tip deflection, linear limit, vs Timoshenko:", "| ν | cells | displacement / Timoshenko | mean dilatation / Timoshenko |", "|---:|---|---:|---:|"]
    for r in res["cantilever_locking"]:
        L.append(f"| {r['nu']} | {r['mesh']} | {r['displacement'] / r['timoshenko_uz']:.3f} | {r['mean_dilatation'] / r['timoshenko_uz']:.3f} |")
    L += ["", "## 1c homogeneous uniaxial compression to λ = 0.5", "| material/formulation | rollers max rel err | penalty plates max rel err (at measured λ) | max penetration / squeeze |", "|---|---:|---:|---:|"]
    for k, r in res["uniaxial"].items():
        L.append(f"| {k} | {r['rollers_max_rel_err']:.1e} | {r['plates_max_rel_err_at_measured_stretch']:.1e} | {r['plates_max_penetration_over_squeeze']:.2e} |")
    L += ["", "## 1d mesh convergence (octant models, 30 % squeeze between frictionless plates)",
          "| shape | material | ν | formulation | n_diam | h [mm] | DOFs (octant) | F(10 %) [N] | F(30 %) [N] | time [s] |", "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(res["convergence"], key=lambda r: (r["shape"], r["material"], r["formulation"], r["n_diam"])):
        i10 = int(np.argmin(np.abs(np.asarray(r["squeeze"]) / WIDTH[r["shape"]] - 0.10)))
        L.append(f"| {r['shape']} | {r['material']} | {r['nu']} | {r['formulation']} | {r['n_diam']} | {1e3 * r['h']:.2f} | {r['n_dof_part']} | "
                 f"{r['force'][i10]:.4f} | {r['force'][-1]:.4f} | {r['time_s']:.0f} |")
    (d / "summary.md").write_text("\n".join(L) + "\n")


# =============================================================================================
# Stage 2: contact with rigid plates
# =============================================================================================
def formulation_for(mat: NeoHookeanMaterial) -> str:
    """Production choice: mean dilatation for the nearly incompressible materials (ν ≥ 0.45)."""
    return "mean_dilatation" if mat.poisson_ratio >= 0.45 else "displacement"


def _curve(args):
    shape, mat_name, frac, nsteps, alpha = args
    mat = MATERIALS[mat_name]
    om = production_mesh(shape)
    n = np.zeros(3)
    n[SQUEEZE_AXIS[shape]] = 1.0
    depth = frac * WIDTH[shape]
    t0 = time.time()
    case = SqueezeCase(om, mat, plate_pair(om, n, depth), depth, formulation_for(mat), penalty_alpha=alpha)
    res = case.run(nsteps)
    return {"shape": shape, "material": mat_name, "formulation": formulation_for(mat), "alpha": alpha,
            "n_dof": om.n_dofs, "n_el": om.n_elements, "h": case.h, "eps_n": case.eps_n, "ok": res["ok"],
            "squeeze": [s["squeeze"] for s in res["steps"]], "force": [s["force"] for s in res["steps"]],
            "force_other_plate": [s["force_planes"][1] for s in res["steps"]],
            "penetration": [s["max_penetration"] for s in res["steps"]], "u_max": [s["u_max"] for s in res["steps"]],
            "lagrange_reaction": float(np.linalg.norm(case.problem.lam)),
            "time_s": time.time() - t0, "stats": res["stats"]}


def _hertz(args):
    n, mat_name, form = args
    mat = MATERIALS[mat_name]
    om = sphere_mesh(R_SPHERE, n_diam=n, symmetry_axes=(0, 1, 2))
    fr = np.array([0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10])
    depth = fr[-1] * 2 * R_SPHERE
    t0 = time.time()
    case = symmetric_squeeze_case(om, mat, 2, depth, form, penalty_alpha=1000.0)
    res = case.run(t_targets=fr / fr[-1])
    d = np.array([s["squeeze"] for s in res["steps"]])
    return {"n_diam": n, "material": mat_name, "formulation": form, "h": case.h, "n_dof_part": om.n_dofs, "ok": res["ok"],
            "squeeze": d.tolist(), "force": [s["force"] for s in res["steps"]],
            "penetration": [s["max_penetration"] for s in res["steps"]],
            "hertz": analytic.hertz_sphere_force(mat.youngs_modulus, mat.poisson_ratio, R_SPHERE, d).tolist(),
            "time_s": time.time() - t0}


def _line(args):
    n, mat_name, form = args
    mat = MATERIALS[mat_name]
    thick = 0.25 * 2 * R_CYL / n  # one element layer, thin slice
    om = cylinder_mesh(R_CYL, thick, n_diam=n, n_len=1, symmetry_axes=(0, 1))
    zf = np.all(np.abs(np.abs(om.grid[om.mesh.surface_tris, 2]) - 0.5 * thick) < 1e-12, axis=1)
    om.outer_tris = om.outer_tris & ~zf  # contact on the curved surface only
    fr = np.array([0.0025, 0.005, 0.01, 0.02, 0.03, 0.05])
    depth = fr[-1] * 2 * R_CYL
    t0 = time.time()
    case = symmetric_squeeze_case(om, mat, 1, depth, form, penalty_alpha=1000.0, extra_dirichlet_axes=(2,))
    res = case.run(t_targets=fr / fr[-1])
    d = np.array([s["squeeze"] for s in res["steps"]])
    P = np.array([s["force"] for s in res["steps"]]) / thick  # force per unit length of the full cylinder
    Pa = [analytic.cylinder_line_contact_force(mat.youngs_modulus, mat.poisson_ratio, R_CYL, x) for x in d]
    return {"n_diam": n, "material": mat_name, "formulation": form, "h": case.h, "n_dof_part": om.n_dofs, "ok": res["ok"],
            "squeeze": d.tolist(), "P_fem": P.tolist(), "P_analytic": Pa,
            "penetration": [s["max_penetration"] for s in res["steps"]], "time_s": time.time() - t0}


def s2_friction() -> dict:
    """Block (10 mm cube, silicone, bottom face clamped) pressed by a rough plate by 0.3 mm, then pulled
    sideways. The press is light so the shear needed to reach μN stays small (a deep press of the nearly
    incompressible block needs a large shear strain to slide and the block tips onto its leading edge)."""
    a = 0.01
    out = {}
    om = box_mesh(size=(a, a, a), n=(4, 4, 2))
    X = om.nodes
    bot = np.flatnonzero(np.isclose(X[:, 2], -a / 2))
    dofs = (3 * bot[:, None] + np.arange(3)).ravel()
    top_tris = om.contact_tris[np.all(np.isclose(X[om.contact_tris, 2], a / 2), axis=1)]
    for mu in (0.3, 0.6):
        press, slide = 0.03 * a, (0.15 if mu < 0.5 else 0.3) * a
        path = (lambda p, s_: (lambda t: np.array([s_ * max(t - 1, 0.0), 0.0, -p * min(t, 1.0)])))(press, slide)
        pl = RigidPlane([0, 0, a / 2], [0, 0, -1], mu=mu, path=path)
        s = HyperelasticSolid(X, om.tets, SILICONE, formulation_for(SILICONE))
        c = PenaltyContact(X, top_tris, [pl], 200 * SILICONE.youngs_modulus / (a / 4))
        pb = StaticProblem(s, [c], dirichlet_dofs=dofs)

        def cb(t, u, p):
            c.evaluate(u, t, tangent=False)
            f = c.last_info["force"][0]
            xq = np.einsum("qa,fai->fqi", c.N, c.X[c.tris_local] + u.reshape(-1, 3)[c.node_ids][c.tris_local])
            tau, _, g, state = c._traction(xq, pl, 0, t, False)
            act = state > 0
            tT = tau - (tau @ pl.normal)[..., None] * pl.normal
            ratio = np.linalg.norm(tT, axis=-1)[act] / (-c.eps_n * g[act]) if act.any() else np.zeros(1)
            return {"t": float(t), "slide": float(slide * max(t - 1, 0)), "N": float(f[2]), "T": float(f[0]),
                    "n_slip": c.last_info["n_slip"][0], "n_active": c.last_info["n_active"][0],
                    "max_traction_ratio": float(ratio.max())}

        tt = np.concatenate([np.linspace(0.5, 1, 2), 1 + np.linspace(0.025, 1, 40)])
        t0 = time.time()
        _, rows, ok = pb.solve_path(tt, callback=cb)
        out[f"mu={mu}"] = {"mu": mu, "ok": ok, "rows": rows, "T_over_N_final": rows[-1]["T"] / rows[-1]["N"] * -1,
                           "max_pointwise_ratio": max(r["max_traction_ratio"] for r in rows),
                           "eps_t": c.eps_t, "press": press, "time_s": time.time() - t0, "stats": dict(pb.stats)}
    return out


def stage2(quick: bool) -> None:
    d = OUT / "stage2"
    t0 = time.time()
    jobs = [("curve", (shape, m, 0.35, 14, 200.0)) for shape in ("sphere", "cylinder", "box") for m in ("silicone", "rubber", "foam")]
    jobs += [("curve", ("sphere", "silicone", 0.30, 6, a)) for a in (20.0, 50.0, 1000.0)]
    hn = (12, 16) if quick else (12, 16, 24, 28)
    jobs += [("hertz", (n, "silicone", "mean_dilatation")) for n in hn]
    jobs += [("hertz", (hn[2 if len(hn) > 2 else -1], "silicone", "displacement")), ("hertz", (hn[2 if len(hn) > 2 else -1], "foam", "displacement"))]
    ln = (32, 64) if quick else (32, 64, 96)
    jobs += [("line", (n, "silicone", "mean_dilatation")) for n in ln]
    jobs += [("line", (ln[-1], "foam", "displacement"))]
    fn = {"curve": _curve, "hertz": _hertz, "line": _line}
    res = {"curves": [], "penalty": [], "hertz": [], "line": []}
    with ProcessPoolExecutor(PROCS) as ex:
        futs = [(k, a, ex.submit(fn[k], a)) for k, a in sorted(jobs, key=lambda j: 0 if j[0] != "curve" else 1)]
        res["friction"] = s2_friction()
        print("friction done")
        for k, a, f in futs:
            r = f.result()
            if k == "curve":
                (res["curves"] if r["alpha"] == 200.0 and abs(r["squeeze"][-1] / WIDTH[r["shape"]] - 0.35) < 1e-9 else res["penalty"]).append(r)
            else:
                res[k].append(r)
            print("done", k, a)
    res["penalty"].append([r for r in res["curves"] if r["shape"] == "sphere" and r["material"] == "silicone"][0])
    res["time_s"] = time.time() - t0
    _dump(d / "stage2.json", res)
    plot_stage2(res, d)
    write_summary2(res, d)


def plot_stage2(res, d: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for k, shape in enumerate(("sphere", "cylinder", "box")):
        ax = axs[k]
        for r in res["curves"]:
            if r["shape"] != shape:
                continue
            x = 100 * np.asarray(r["squeeze"]) / WIDTH[shape]
            ax.plot(x, np.asarray(r["force"]), "o-", ms=3, color=COL[r["material"]], label=r["material"])
        ax.set_yscale("log")
        ax.set_xlabel("squeeze [% of width]")
        ax.set_ylabel("plate force [N]")
        ax.set_title(f"{shape} ({1e3 * WIDTH[shape]:.0f} mm wide)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(d / "force_squeeze.png")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    styles = {8: ":", 12: ":", 16: "-.", 24: "--", 28: "-"}
    for r in res["hertz"]:
        x = 100 * np.asarray(r["squeeze"]) / (2 * R_SPHERE)
        lab = f"{r['material']} {r['formulation']}, n = {r['n_diam']}"
        col = COL[r["material"]] if r["formulation"] == "mean_dilatation" or r["material"] == "foam" else "#009E73"
        ax.plot(x, np.asarray(r["force"]) / np.asarray(r["hertz"]), styles.get(r["n_diam"], "-"), marker="o", ms=3, color=col, label=lab)
    ax.axhline(1.0, color="k", lw=1)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 5, 10])
    ax.set_xticks([], minor=True)
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel("total squeeze d / D [%]")
    ax.set_ylabel("F_FEM / F_Hertz")
    ax.set_title("sphere between plates vs Hertz")
    ax.legend(fontsize=8)
    ax = axs[1]
    for r in res["line"]:
        x = 100 * np.asarray(r["squeeze"]) / (2 * R_CYL)
        col = COL[r["material"]]
        ax.plot(x, np.asarray(r["P_fem"]) / np.asarray(r["P_analytic"]), styles.get(r["n_diam"] // 4, "-"), marker="o", ms=3,
                color=col, label=f"{r['material']}, n = {r['n_diam']}")
    ax.axhline(1.0, color="k", lw=1)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 3, 5])
    ax.set_xticks([], minor=True)
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "3", "5"])
    ax.set_xlabel("diametral compression Δ / D [%]")
    ax.set_ylabel("P_FEM / P_analytic")
    ax.set_title("plane-strain cylinder vs line contact")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "hertz_line.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, r in res["friction"].items():
        rows = [x for x in r["rows"] if x["t"] > 1]
        ax.plot([1e3 * x["slide"] for x in rows], [-x["T"] / x["N"] for x in rows], "o-", ms=3, label=f"μ = {r['mu']}")
        ax.axhline(r["mu"], color="k", lw=0.8, ls="--")
    ax.set_xlabel("plate slide [mm]")
    ax.set_ylabel("tangential / normal force")
    ax.set_title("block pressed and pulled (regularised Coulomb)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "friction.png")
    plt.close(fig)


def write_summary2(res, d: Path) -> None:
    L = ["# Stage 2: contact with rigid plates", "",
         "## Force vs squeeze, full objects, floating frame, frictionless plates (production meshes)",
         "| shape | material | formulation | DOFs | F at 10 / 20 / 30 / 35 % [N] | max penetration / squeeze | other plate / plate | time [s] | Newton its |",
         "|---|---|---|---:|---|---:|---:|---:|---:|"]
    for r in res["curves"]:
        fr = np.asarray(r["squeeze"]) / WIDTH[r["shape"]]
        F = np.asarray(r["force"])
        vals = " / ".join(f"{np.interp(x, fr, F):.3g}" for x in (0.10, 0.20, 0.30, 0.35))
        pen = max(p / s for p, s in zip(r["penetration"], r["squeeze"]))
        L.append(f"| {r['shape']} | {r['material']} | {r['formulation']} | {r['n_dof']} | {vals} | {pen:.1e} | "
                 f"{r['force_other_plate'][-1] / r['force'][-1]:.4f} | {r['time_s']:.0f} | {r['stats']['newton_iterations']} |")
    L += ["", "## Penalty sensitivity (silicone sphere, 30 % squeeze)", "| α (ε_N = α E / h) | F(30 %) [N] | max penetration [mm] | Newton its |", "|---:|---:|---:|---:|"]
    for r in sorted(res["penalty"], key=lambda r: r["alpha"]):
        fr = np.asarray(r["squeeze"]) / WIDTH["sphere"]
        L.append(f"| {r['alpha']:.0f} | {np.interp(0.30, fr, r['force']):.4f} | {1e3 * np.interp(0.30, fr, r['penetration']):.4f} | {r['stats']['newton_iterations']} |")
    L += ["", "## Hertz (sphere R = 12 mm between rigid plates, octant model)", "| material | formulation | n_diam | h [mm] | F/F_Hertz at d/D = 0.25, 0.5, 1, 2, 3, 5, 7.5, 10 % |", "|---|---|---:|---:|---|"]
    for r in res["hertz"]:
        ratio = np.asarray(r["force"]) / np.asarray(r["hertz"])
        L.append(f"| {r['material']} | {r['formulation']} | {r['n_diam']} | {1e3 * r['h']:.2f} | {', '.join(f'{x:.3f}' for x in ratio)} |")
    L += ["", "## Line contact (plane-strain cylinder R = 12 mm, quarter slice)", "| material | n_diam | h [mm] | P/P_analytic at Δ/D = 0.25, 0.5, 1, 2, 3, 5 % |", "|---|---:|---:|---|"]
    for r in res["line"]:
        ratio = np.asarray(r["P_fem"]) / np.asarray(r["P_analytic"])
        L.append(f"| {r['material']} | {r['n_diam']} | {1e3 * r['h']:.3f} | {', '.join(f'{x:.3f}' for x in ratio)} |")
    L += ["", "## Friction (silicone 10 mm block pressed 0.3 mm, then pulled)",
          "| μ | T/N at the end of sliding | max pointwise abs(t_T)/p | active points at start / end | ε_T [Pa/m] | Newton its |",
          "|---:|---:|---:|---|---:|---:|"]
    for k, r in res["friction"].items():
        L.append(f"| {r['mu']} | {r['T_over_N_final']:.4f} | {r['max_pointwise_ratio']:.4f} | {r['rows'][1]['n_active']} / {r['rows'][-1]['n_active']} | "
                 f"{r['eps_t']:.2e} | {r['stats']['newton_iterations']} |")
    (d / "summary.md").write_text("\n".join(L) + "\n")


# =============================================================================================
# Stage 3: reduced-order model
# =============================================================================================
def _fib_hemisphere(n: int) -> np.ndarray:
    """``n`` roughly uniform unit vectors on the upper hemisphere (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    z = 1 - i / n  # (0, 1]
    phi = np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z**2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _random_unit_near(rng, axis, max_angle):
    """Unit vector within ``max_angle`` of ``axis`` (uniform in angle)."""
    from src.nonlinear.scenarios import orthonormal_tangents, rotate_about

    t1, t2 = orthonormal_tangents(axis)
    ang = rng.uniform(0, max_angle)
    psi = rng.uniform(0, 2 * np.pi)
    return rotate_about(np.asarray(axis, float), np.cos(psi) * t1 + np.sin(psi) * t2, ang)


def rom_configs(shape: str, n_dir: int = 30, n_tilt: int = 10, n_test: int = 6, seed: int = 0):
    """Training / test plate configurations ``{direction, tilt (2,), tilt_axis_angle}``.

    Sphere and cylinder: directions over the hemisphere (a plate pair is symmetric under n -> -n);
    box: directions within 20° of a face normal (the gripper squeezes across faces). ``n_tilt``
    extra training configurations and all test configurations have plate tilts up to ±10°, i.e.
    non-parallel plates that touch the object away from the antipodal points.
    """
    rng = np.random.default_rng(seed)
    tr, te = [], []
    deg = np.pi / 180

    def rand_dir():
        if shape == "box":
            return _random_unit_near(rng, np.eye(3)[rng.integers(3)], 20 * deg)
        v = rng.standard_normal(3)
        v /= np.linalg.norm(v)
        return v * np.sign(v[2] + 1e-12)

    if shape == "box":
        for k in range(n_dir):
            ax = np.eye(3)[k % 3]
            tr.append({"direction": ax if k < 3 else _random_unit_near(rng, ax, 20 * deg), "tilt": [0.0, 0.0], "tilt_axis_angle": 0.0})
    else:
        tr += [{"direction": d, "tilt": [0.0, 0.0], "tilt_axis_angle": 0.0} for d in _fib_hemisphere(n_dir)]
    for _ in range(n_tilt):
        tr.append({"direction": rand_dir(), "tilt": list(rng.uniform(-10, 10, 2) * deg), "tilt_axis_angle": float(rng.uniform(0, np.pi))})
    for _ in range(n_test):
        te.append({"direction": rand_dir(), "tilt": list(rng.uniform(-10, 10, 2) * deg), "tilt_axis_angle": float(rng.uniform(0, np.pi))})
    for c in tr + te:
        c["direction"] = [float(x) for x in np.asarray(c["direction"], float) / np.linalg.norm(c["direction"])]
        c["tilt"] = [float(x) for x in c["tilt"]]
        c["tilt_axis_angle"] = float(c["tilt_axis_angle"])
    return tr, te


ROM_FRAC, ROM_STEPS = 0.30, 6


def canonical_configs(shape: str, seed: int = 1) -> list[dict]:
    """Training configurations in the canonical frame of :func:`canonical_rotation`.

    Sphere: squeeze along z, tilts (a, b) ∈ {-10, -5, 0, 5, 10}² degrees about x (25 runs).
    Cylinder: n = (sin θ, 0, cos θ), θ = 0, 15, …, 90° (θ = angle to the axis), each untilted and
    with 3 random tilt pairs (±10°) about a random axis ⟂ n (28 runs).
    The box uses the mirror images of its general training runs instead (exact node map).
    """
    deg = np.pi / 180
    rng = np.random.default_rng(seed)
    out = []
    if shape == "sphere":
        for a in (-10, -5, 0, 5, 10):
            for b in (-10, -5, 0, 5, 10):
                out.append({"direction": [0.0, 0.0, 1.0], "tilt": [a * deg, b * deg], "tilt_axis": [1.0, 0.0, 0.0]})
    elif shape == "cylinder":
        for th in range(0, 91, 15):
            n = np.array([np.sin(th * deg), 0.0, np.cos(th * deg)])
            t1 = np.array([0.0, 1.0, 0.0])
            t2 = np.cross(n, t1)
            for k in range(4):
                tilt = [0.0, 0.0] if k == 0 else [float(x) for x in rng.uniform(-10, 10, 2) * deg]
                psi = 0.0 if k == 0 else float(rng.uniform(0, np.pi))
                out.append({"direction": n.tolist(), "tilt": tilt, "tilt_axis": (np.cos(psi) * t1 + np.sin(psi) * t2).tolist(),
                            "theta_deg": th})
    return out


def family_configs(shape: str, n_test: int = 6):
    """Grasp family of the parallel-jaw gripper (cylinder and box): parallel plates across the grasped
    width with per-plate tilts from finger bending about the two in-plane axes. Cylinder: n = e_x
    (across the diameter), tilt axes z (along the cylinder axis) and y; box: n = e_y (across the 24 mm
    side), tilt axes x and z.

    Returns ``(train, test_in, test_out)``: training tilts (a, b) ∈ {-10, -5, 0, 5, 10}² degrees about
    each axis (50 runs); held-out tests inside the family (random a, b in ±10° about one of the two
    axes); held-out tests outside it (random a, b about a random in-plane axis, i.e. a third parameter
    the training set does not sample)."""
    deg = np.pi / 180
    n = np.array([1.0, 0.0, 0.0]) if shape == "cylinder" else np.array([0.0, 1.0, 0.0])
    axes = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])] if shape == "cylinder" else \
        [np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    train = [{"direction": n.tolist(), "tilt": [a * deg, b * deg], "tilt_axis": ax.tolist()}
             for ax in axes for a in (-10, -5, 0, 5, 10) for b in (-10, -5, 0, 5, 10)]
    rng = np.random.default_rng(2)
    test_out = []
    for _ in range(n_test):
        psi = rng.uniform(0, np.pi)
        ax = np.cos(psi) * axes[0] + np.sin(psi) * axes[1]
        test_out.append({"direction": n.tolist(), "tilt": [float(x) for x in rng.uniform(-10, 10, 2) * deg], "tilt_axis": ax.tolist()})
    rng = np.random.default_rng(3)
    test_in = []
    for k in range(n_test):
        test_in.append({"direction": n.tolist(), "tilt": [float(x) for x in rng.uniform(-10, 10, 2) * deg],
                        "tilt_axis": axes[k % 2].tolist()})
    return train, test_in, test_out


def _rom_case(om, mat, cfg, solid=None):
    n = np.asarray(cfg["direction"])
    lo, hi = om.extent(n)
    depth = ROM_FRAC * (hi - lo)
    planes = plate_pair(om, n, depth, tilt=tuple(cfg["tilt"]), tilt_axis_angle=cfg.get("tilt_axis_angle", 0.0),
                        tilt_axis=cfg.get("tilt_axis"))
    return SqueezeCase(om, mat, planes, depth, formulation_for(mat), solid=solid)


def _snap(args):
    shape, mat_name, k, cfg = args
    om = production_mesh(shape)
    mat = MATERIALS[mat_name]
    t0 = time.time()
    case = _rom_case(om, mat, cfg)
    res = case.run(ROM_STEPS, keep_states=True)
    st = res["stats"]
    return {"shape": shape, "material": mat_name, "k": k, "cfg": cfg, "ok": res["ok"], "depth": case.depth,
            "U": np.stack([s["u"] for s in res["steps"]], axis=1) if res["steps"] else None,
            "force": [s["force_planes"] for s in res["steps"]], "penetration": [s["max_penetration"] for s in res["steps"]],
            "time_s": time.time() - t0, "newton_iterations": st["newton_iterations"],
            "time_per_newton_s": (st["time_assembly"] + st["time_solve"]) / max(1, st["newton_iterations"]),
            "time_solve_per_newton_s": st["time_solve"] / max(1, st["newton_iterations"]),
            "lagrange_reaction_final": float(np.linalg.norm(case.problem.lam))}


def generate_snapshots(quick: bool, which=("general", "canonical", "ctest", "family")) -> dict:
    """Full-order runs for every (shape, material, configuration); cached in results/.

    ``general``: plate pairs in general directions (training and held-out tests, all shapes);
    ``canonical``: the canonical training sets of the sphere and the cylinder; ``ctest``: the held-out
    tests of the sphere and the cylinder solved in the canonical frame; ``family``: the grasp families of
    the cylinder and the box (:func:`family_configs`), training and held-out tests inside (``ftest``) and
    outside (``fxtest``) the family."""
    d = OUT / "stage3" / "snapshots"
    d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for shape in ("sphere", "cylinder", "box"):
        tr, te = rom_configs(shape, *((6, 2, 2) if quick else (30, 10, 6)))
        can = canonical_configs(shape)
        if quick:
            can = can[::6]
        for mat in ("silicone", "foam", "rubber"):
            cfgs = []
            if "general" in which:
                cfgs += [("train", k, c) for k, c in enumerate(tr)] + [("test", k, c) for k, c in enumerate(te)]
            if "canonical" in which:
                cfgs += [("canon", k, c) for k, c in enumerate(can)]
            if "ctest" in which and shape != "box":  # held-out tests mapped into the canonical frame (pure ROM error)
                cfgs += [("ctest", k, canonical_test_config(shape, c)) for k, c in enumerate(te)]
            if "family" in which and shape != "sphere":  # grasp family of the parallel-jaw gripper
                ftr, fte, fxt = family_configs(shape)
                if quick:
                    ftr, fte, fxt = ftr[::8], fte[:2], fxt[:2]
                cfgs += [("family", k, c) for k, c in enumerate(ftr)] + [("ftest", k, c) for k, c in enumerate(fte)]
                cfgs += [("fxtest", k, c) for k, c in enumerate(fxt)]
            if mat == "rubber":  # same ν as silicone: displacement fields identical, forces × 10; test only
                cfgs = [x for x in cfgs if x[0] in ("test", "ftest", "fxtest")]
            for split, k, c in cfgs:
                f = d / f"{shape}_{mat}_{split}{k:02d}.npz"
                if not f.exists():
                    jobs.append((f, (shape, mat, f"{split}{k:02d}", c)))
    print(f"snapshot runs to do: {len(jobs)}", flush=True)
    if jobs:
        with ProcessPoolExecutor(PROCS) as ex:
            for (f, a), r in zip(jobs, ex.map(_snap, [j[1] for j in jobs])):
                meta = {k: v for k, v in r.items() if k != "U"}
                np.savez(f, U=r["U"] if r["U"] is not None else np.zeros((0, 0)), meta=np.array(json.dumps(meta, default=float)))
                print(f"  {f.name}: ok={r['ok']} {r['time_s']:.0f} s", flush=True)
    out = {}
    for f in sorted(d.glob("*.npz")):
        shape, mat, tag = f.stem.split("_")
        split = next(p for p in ("train", "test", "canon", "ctest", "family", "ftest", "fxtest") if tag.startswith(p))
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            out.setdefault((shape, mat), {k: [] for k in ("train", "test", "canon", "ctest", "family", "ftest", "fxtest")})[split].append((z["U"], meta))
    return out


# ------------------------------------------------------------------ canonical frame
def grasp_rotation(shape, cfg):
    """Symmetry map of a general configuration into the canonical frame."""
    from src.nonlinear.scenarios import canonical_rotation, tilt_axis_vector

    n = np.asarray(cfg["direction"], float)
    a = cfg.get("tilt_axis")
    if a is None:
        a = tilt_axis_vector(n, cfg.get("tilt_axis_angle", 0.0))
    return canonical_rotation(shape, n, a)


def canonical_test_config(shape, cfg):
    """The configuration ``cfg`` mapped into the canonical frame (direction Q n, tilt axis Q a)."""
    from src.nonlinear.scenarios import tilt_axis_vector

    n = np.asarray(cfg["direction"], float)
    a = cfg.get("tilt_axis")
    a = tilt_axis_vector(n, cfg.get("tilt_axis_angle", 0.0)) if a is None else np.asarray(a, float)
    Q = grasp_rotation(shape, cfg)
    return {"direction": (Q @ n).tolist(), "tilt": list(cfg["tilt"]), "tilt_axis": (Q @ a).tolist()}


def map_snapshot(om, U, Q):
    """Mirror image ``u'(X_π(i)) = Q u(X_i)`` of snapshots ``U`` (3N × S) under a node-preserving symmetry."""
    from src.nonlinear.scenarios import symmetry_node_map

    pi = symmetry_node_map(om, Q)
    if pi is None:
        raise ValueError("Q does not map the mesh onto itself")
    S = U.shape[1]
    Ur = U.reshape(-1, 3, S)
    out = np.empty_like(Ur)
    out[pi] = np.einsum("ij,njs->nis", Q, Ur)
    return out.reshape(-1, S)


def _surface_distance(om, x_a, x_b):
    """Symmetric max distance between two deformed outer surfaces given by node positions ``x_a``,
    ``x_b`` (N, 3) on the display triangulation (point to triangle, nearest 12 candidates)."""
    from scipy.spatial import cKDTree

    tri = om.mesh.surface_faces
    sn = np.unique(tri)

    def one_way(p, x):
        T = x[tri]
        tree = cKDTree(T.mean(axis=1))
        _, cand = tree.query(p, k=12)
        A, B, C = T[cand, 0], T[cand, 1], T[cand, 2]
        P = p[:, None, :]
        d = _point_triangle_distance(P, A, B, C)
        return d.min(axis=1).max()

    return max(one_way(x_a[sn], x_b), one_way(x_b[sn], x_a))


def _point_triangle_distance(P, A, B, C):
    """Distance from points P (..., 3) to triangles ABC (..., 3) (Ericson's closest-point test)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = np.where(np.abs(va + vb + vc) > 0, va + vb + vc, 1e-300)
    v = vb / denom
    w = vc / denom
    Q = A + v[..., None] * ab + w[..., None] * ac  # interior
    # edge / vertex regions
    regions = [
        ((d1 <= 0) & (d2 <= 0), A),
        ((d3 >= 0) & (d4 <= d3), B),
        ((d6 >= 0) & (d5 <= d6), C),
    ]
    t_ab = np.clip(d1 / np.where(d1 - d3 != 0, d1 - d3, 1e-300), 0, 1)
    t_ac = np.clip(d2 / np.where(d2 - d6 != 0, d2 - d6, 1e-300), 0, 1)
    t_bc = np.clip((d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), 1e-300), 0, 1)
    edge = [
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + t_ab[..., None] * ab),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + t_ac[..., None] * ac),
        ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), B + t_bc[..., None] * (C - B)),
    ]
    for m, X in edge[::-1] + regions[::-1]:
        Q = np.where(m[..., None], X, Q)
    return np.linalg.norm(P - Q, axis=-1)


def _rom_run(model, om, mat, cfg, solid, Q=None, margin_frac=0.25):
    """Reduced solve of one configuration (in the canonical frame if ``Q`` is given): plate forces per
    step, final q, candidate faces, timings."""
    from src.nonlinear.rom import ReducedContact, ReducedStaticProblem, candidate_faces
    from src.nonlinear.scenarios import transform_planes

    case = _rom_case(om, mat, cfg, solid=solid)
    planes = case.planes if Q is None else transform_planes(case.planes, Q, om)
    travel = 0.5 * case.depth
    cand = candidate_faces(om.nodes, om.contact_tris, planes, 1.0, margin_frac * travel + case.h)
    contact = PenaltyContact(om.nodes, om.contact_tris[cand], planes, case.eps_n)
    rc = ReducedContact(contact, model.Phi)
    rp = ReducedStaticProblem(model, [rc])
    qs = []

    def cb(t, q, p):
        contact.evaluate_local(rc.Phi_c @ q, t, tangent=False)
        qs.append(q.copy())
        return [float(f @ pl.normal) for f, pl in zip(contact.last_info["force"], planes)]

    t0 = time.perf_counter()
    q, F, ok = rp.solve_path(np.linspace(1.0 / ROM_STEPS, 1.0, ROM_STEPS), callback=cb)
    wall = time.perf_counter() - t0
    st = rp.stats
    return {"ok": ok, "force": F, "q": qs, "n_candidate_faces": int(len(cand)), "n_faces": int(len(om.contact_tris)),
            "wall_s": wall, "newton_iterations": st["newton_iterations"], "residual_evaluations": st["residual_evaluations"],
            "time_internal_s": st["time_internal"], "time_contact_s": st["time_contact"], "time_solve_s": st["time_solve"]}


def _errors(run, U_full, F_full, Phi, om=None, Q=None):
    """Errors of a reduced run against the full solution (original frame).

    force_err: max over steps and both plates of |F_rom - F_full| / F_full(final, same plate);
    disp_err: max nodal |u_rom - u_full| / max |u_full| at the final step (nodal map needed: identity
    or a mirror symmetry); surf_err: symmetric max distance between the deformed surfaces / max |u_full|
    (no node correspondence needed, used for the rotated round shapes)."""
    if not run["ok"] or len(run["force"]) < len(F_full):
        return {"ok": False, "force_err": float("nan"), "force_err_final": float("nan"), "disp_err": float("nan"),
                "surf_err": float("nan")}
    F = np.asarray(run["force"])
    Ff = np.asarray(F_full)
    fe = float(np.max(np.abs(F - Ff) / np.abs(Ff[-1])[None, :]))
    fef = float(np.max(np.abs(F[-1] - Ff[-1]) / np.abs(Ff[-1])))
    uf = U_full[:, -1].reshape(-1, 3)
    ucan = (Phi @ run["q"][-1]).reshape(-1, 3)
    umax = np.linalg.norm(uf, axis=1).max()
    out = {"ok": True, "force_err": fe, "force_err_final": fef, "disp_err": float("nan"), "surf_err": float("nan")}
    if Q is None:
        ur = ucan
    else:
        from src.nonlinear.scenarios import symmetry_node_map

        pi = symmetry_node_map(om, Q)
        ur = None if pi is None else ucan[pi] @ Q  # u(X_i) = Qᵀ u'(X_π(i))
    if ur is not None:
        out["disp_err"] = float(np.linalg.norm(ur - uf, axis=1).max() / umax)
    if om is not None:
        X = om.nodes
        x_full = X + uf
        x_rom = (X + ucan) @ Q if Q is not None else X + ucan  # map the canonical surface back: Qᵀ x'
        out["surf_err"] = float(_surface_distance(om, x_full, x_rom) / umax)
    return out


def _model_errors(model, om, mat, solid, tests, shape, canonical: bool, Phi, can_refs=None):
    """Reduced runs of ``tests`` and their errors against the full runs; with ``can_refs`` (full runs of
    the same tests solved in the canonical frame) each error dict also gets ``rom_*`` entries, the pure
    reduction error without the mesh-orientation difference of the round shapes."""
    runs, errs = [], []
    for i, (U, m) in enumerate(tests):
        Q = grasp_rotation(shape, m["cfg"]) if canonical else None
        rr = _rom_run(model, om, mat, m["cfg"], solid, Q)
        runs.append({k: v for k, v in rr.items() if k != "q"})
        e = _errors(rr, U, m["force"], Phi, om, Q)
        if can_refs is not None and can_refs[i] is not None:
            Uc, mc = can_refs[i]
            ec = _errors(rr, Uc, mc["force"], Phi, om, None)
            e.update({"rom_force_err": ec["force_err"], "rom_disp_err": ec["disp_err"], "rom_surf_err": ec["surf_err"]})
        errs.append(e)
    return runs, errs


def _nanmax(errs, key):
    v = [e[key] for e in errs if e["ok"] and key in e and np.isfinite(e[key])]
    return float(max(v)) if v else float("nan")


def _training_set(shape, om, data):
    """Canonical training snapshots ``(U, list of cfg)``: the canonical runs (sphere, cylinder) or the
    mirror images of the general training runs (box)."""
    if shape == "box":
        Us, cfgs = [], []
        for U, m in data["train"]:
            if not m["ok"]:
                continue
            Q = grasp_rotation(shape, m["cfg"])
            Us.append(map_snapshot(om, U, Q))
            c = dict(m["cfg"])
            c["direction"] = (Q @ np.asarray(c["direction"])).tolist()
            cfgs.append(c)
        return Us, cfgs
    runs = [(U, m) for U, m in data["canon"] if m["ok"]]
    return [U for U, _ in runs], [m["cfg"] for _, m in runs]


def _analyse(args):
    """POD / Galerkin / ECSW study for one (shape, material); runs in a worker."""
    from src.nonlinear.rom import ReducedObjectModel, ecsw_reduce, save_offline
    from src.rom.pod import compute_pod

    shape, mat_name, data, rom_dir, quick = args
    mat = MATERIALS[mat_name]
    om = production_mesh(shape)
    solid = HyperelasticSolid(om.nodes, om.tets, mat, formulation_for(mat))
    tests = [(u, m) for u, m in data["test"] if m["ok"]]
    ct = {m["k"].replace("ctest", "test"): (u, m) for u, m in data.get("ctest", []) if m["ok"]}
    can_refs = [ct.get(m["k"]) for _, m in tests] if shape != "box" else None
    # held-out set for the canonical model: tests + (sphere, cylinder) the general training runs
    extra = [(u, m) for u, m in data["train"] if m["ok"]] if shape != "box" else []
    C = solid.rigid_body_constraints()
    out = {"shape": shape, "material": mat_name, "n_dof": om.n_dofs, "n_elements": om.n_elements,
           "n_test_runs": len(tests), "n_extra_tests": len(extra),
           "failed_full_runs": [m["k"] for split in ("train", "test", "canon") for _, m in data[split] if not m["ok"]],
           "full_time_per_newton_s": float(np.median([m["time_per_newton_s"] for _, m in data["train"]])),
           "full_newton_per_step": float(np.median([m["newton_iterations"] for _, m in data["train"]]) / ROM_STEPS),
           "full_wall_per_run_s": float(np.median([m["time_s"] for _, m in data["train"]]))}
    # ---- (A) baseline: one POD basis over general directions, no symmetry
    Ug = np.concatenate([u for u, m in data["train"] if m["ok"]], axis=1)
    bg = compute_pod(Ug, rel_tol=1e-10)
    rg = [r for r in ((20, 80) if quick else (20, 80, 160)) if r <= bg.r]
    base = {}
    for r in rg:
        runs, errs = _model_errors(ReducedObjectModel(solid, bg.Phi[:, :r]), om, mat, solid, tests, shape, False, bg.Phi[:, :r])
        base[str(r)] = {"errors": errs}
        print(f"  {shape}/{mat_name} general POD-G r={r}: force err {_nanmax(errs, 'force_err'):.3e}, disp err {_nanmax(errs, 'disp_err'):.3e}", flush=True)
    out["general"] = {"n_snapshots": int(Ug.shape[1]), "singular_values": bg.singular_values[:200].tolist(), "galerkin": base}
    # ---- (B) canonical frame (symmetry-reduced) basis
    Us, cfgs = _training_set(shape, om, data)
    Utr = np.concatenate(Us, axis=1)
    basis = compute_pod(Utr, rel_tol=1e-10)
    Phi_all = basis.Phi
    out.update({"n_train_runs": len(Us), "n_train_snapshots": int(Utr.shape[1]), "rank": basis.meta["numerical_rank"],
                "singular_values": basis.singular_values[:200].tolist(), "basis_rigid_leak": float(np.abs(C @ Phi_all).max())})
    rs = [r for r in ((5, 10, 20) if quick else (5, 10, 20, 30, 40, 60, 80, 120)) if r <= Phi_all.shape[1]]
    proj, galerkin = {}, {}
    for r in rs:
        P = Phi_all[:, :r]
        runs, errs = _model_errors(ReducedObjectModel(solid, P), om, mat, solid, tests, shape, True, P, can_refs)
        galerkin[str(r)] = {"errors": errs, "runs": runs}
        print(f"  {shape}/{mat_name} canonical POD-G r={r}: force err {_nanmax(errs, 'force_err'):.3e}, "
              f"disp err {_nanmax(errs, 'disp_err'):.3e}, surf err {_nanmax(errs, 'surf_err'):.3e}, "
              f"vs canonical full: force {_nanmax(errs, 'rom_force_err'):.3e}, disp {_nanmax(errs, 'rom_disp_err'):.3e}", flush=True)
    out["galerkin"] = galerkin
    r_sel = rs[-1]
    key = "rom_force_err" if can_refs is not None and any(c is not None for c in can_refs) else "force_err"
    for r in rs:
        e = galerkin[str(r)]["errors"]
        if all(x["ok"] for x in e) and _nanmax(e, key) < 0.02:
            r_sel = r
            break
    out["r_selected"] = r_sel
    Phi = Phi_all[:, :r_sel]
    if extra:
        runs, errs = _model_errors(ReducedObjectModel(solid, Phi), om, mat, solid, extra, shape, True, Phi)
        out["galerkin_extra"] = {"errors": errs, "runs": runs}
        print(f"  {shape}/{mat_name} canonical POD-G r={r_sel} on {len(extra)} more held-out runs: force err "
              f"{_nanmax(errs, 'force_err'):.3e}, surf err {_nanmax(errs, 'surf_err'):.3e}", flush=True)
    Qtr = Phi.T @ Utr
    ecsw = {}
    for tol in ((1e-2, 3e-3) if quick else (1e-2, 3e-3, 1e-3)):
        E, w, info = ecsw_reduce(solid, Phi, Qtr, tol)
        model = ReducedObjectModel(solid, Phi, E, w)
        runs, errs = _model_errors(model, om, mat, solid, tests, shape, True, Phi, can_refs)
        ecsw[str(tol)] = {"info": info, "n_elements": int(len(E)), "errors": errs, "runs": runs,
                          "elements": E.tolist(), "weights": w.tolist()}
        print(f"  {shape}/{mat_name} ECSW tol={tol}: |E|={len(E)}, force err {_nanmax(errs, 'force_err'):.3e}", flush=True)
    out["ecsw"] = ecsw
    tol_keep = "0.003" if "0.003" in ecsw else sorted(ecsw)[0]
    if extra:
        model = ReducedObjectModel(solid, Phi, np.asarray(ecsw[tol_keep]["elements"]), np.asarray(ecsw[tol_keep]["weights"]))
        runs, errs = _model_errors(model, om, mat, solid, extra, shape, True, Phi)
        out["ecsw_extra"] = {"tol": tol_keep, "errors": errs, "runs": runs}
    if shape != "sphere":
        out["local"] = _local_bases(shape, mat, om, solid, Us, cfgs, tests, rom_dir, quick)
    out["timing"] = _timing(solid, om, mat, Phi, ecsw, tests[0][1]["cfg"], tests[0][0][:, -1], shape)
    meta = {"shape": shape, "material": mat.to_dict(), "formulation": formulation_for(mat), "mesh": PRODUCTION_MESH[shape],
            "mesh_builder": "src.nonlinear.mesher.make_object_mesh(shape, **mesh)", "n_nodes": om.n_nodes,
            "n_elements": om.n_elements, "r": r_sel, "ecsw_tol": float(tol_keep), "penalty_alpha": 200.0,
            "squeeze_frac": ROM_FRAC, "frame": "canonical frame of src.nonlinear.scenarios.canonical_rotation",
            "rigid_body": "floating frame: C u = 0 (zero mean translation and mean linearised rotation)"}
    save_offline(OUT / "rom" / f"{shape}_{mat_name}_basis.npz", Path(rom_dir) / f"{shape}_{mat_name}_ecsw.json",
                 Phi_all[:, : min(Phi_all.shape[1], 2 * r_sel)], basis.singular_values, ecsw[tol_keep]["elements"],
                 ecsw[tol_keep]["weights"], meta)
    return out


def _line_angle(a, b) -> float:
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    return float(np.arccos(min(1.0, abs(a @ b))))


def local_centers(shape: str) -> np.ndarray:
    """Canonical directions keying the local bases: box face normals; cylinder θ = 0, 30, 60, 90°."""
    if shape == "box":
        return np.eye(3)
    th = np.radians([0.0, 30.0, 60.0, 90.0])
    return np.stack([np.sin(th), 0 * th, np.cos(th)], axis=1)


def _local_bases(shape, mat, om, solid, Us, cfgs, tests, rom_dir, quick, r_loc=30, tol=3e-3):
    """Direction-local bases in the canonical frame: one basis per centre from the training runs
    nearest to it (box: runs around that face normal; cylinder: |θ - θ_c| ≤ 20°); a test uses the basis
    of its nearest centre. Offline products: the bases (results/) and their ECSW sets (rom_dir)."""
    from src.nonlinear.rom import ReducedObjectModel, ecsw_reduce

    centers = local_centers(shape)
    dirs = np.array([c["direction"] for c in cfgs])
    bases, ecsws, info = [], [], []
    for c in centers:
        ang = np.array([_line_angle(c, d) for d in dirs])
        near = np.flatnonzero(ang <= np.radians(25.0 if shape == "box" else 20.0))
        U = np.concatenate([Us[i] for i in near], axis=1)
        Ph, sv, _ = np.linalg.svd(U, full_matrices=False)
        r = min(r_loc, int(np.sum(sv > 1e-10 * sv[0])))
        Ph = Ph[:, :r]
        E, w, ei = ecsw_reduce(solid, Ph, Ph.T @ U, tol)
        bases.append(Ph)
        ecsws.append((E, w))
        info.append({"center": c.tolist(), "n_runs": int(len(near)), "r": r, "n_elements": int(len(E)), "ecsw": ei})
    res = {"centers": info, "tests": []}
    for U, m in tests:
        Q = grasp_rotation(shape, m["cfg"])
        nc = Q @ np.asarray(m["cfg"]["direction"])
        k = int(np.argmin([_line_angle(c, nc) for c in centers]))
        Ph = bases[k]
        row = {"center": k, "angle_to_center_deg": float(np.degrees(_line_angle(centers[k], nc)))}
        for name, model in (("pod_galerkin", ReducedObjectModel(solid, Ph)), ("ecsw", ReducedObjectModel(solid, Ph, *ecsws[k]))):
            rr = _rom_run(model, om, mat, m["cfg"], solid, Q)
            row[name] = {**_errors(rr, U, m["force"], Ph, om, Q), **{kk: v for kk, v in rr.items() if kk != "q"}}
        res["tests"].append(row)
        print(f"  {shape}/{mat.name} local basis {k}: POD-G force err {row['pod_galerkin']['force_err']:.3e}, "
              f"ECSW force err {row['ecsw']['force_err']:.3e}", flush=True)
    rmax = max(b.shape[1] for b in bases)
    stack = np.zeros((len(bases), bases[0].shape[0], rmax), dtype=np.float32)
    for k, b in enumerate(bases):
        stack[k, :, : b.shape[1]] = b
    (OUT / "rom").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "rom" / f"{shape}_{mat.name}_local_bases.npz", Phi=stack, r=np.array([b.shape[1] for b in bases]),
                        centers=centers)
    Path(rom_dir).mkdir(parents=True, exist_ok=True)
    (Path(rom_dir) / f"{shape}_{mat.name}_local_ecsw.json").write_text(json.dumps({
        "shape": shape, "material": mat.name, "mesh": PRODUCTION_MESH[shape], "formulation": formulation_for(mat),
        "ecsw_tol": tol, "frame": "canonical frame of src.nonlinear.scenarios.canonical_rotation",
        "selection": "nearest centre direction by line angle (n and -n equivalent)",
        "centers": centers.tolist(), "r": [b.shape[1] for b in bases],
        "ecsw_elements": [e.tolist() for e, _ in ecsws], "ecsw_weights": [w.tolist() for _, w in ecsws]}))
    return res


def _timing(solid, om, mat, Phi, ecsw, cfg, u_state, shape, reps: int = 5):
    """Cost of one Newton step (residual + tangent + solve) for full, POD-Galerkin and ECSW models.

    ``u_state`` is the full solution of ``cfg`` (original frame, timing of the full model); the reduced
    models are timed at the final state of their own reduced solve of ``cfg`` in the canonical frame."""
    from src.nonlinear.rom import ReducedContact, ReducedObjectModel, candidate_faces
    from src.nonlinear.scenarios import transform_planes
    from src.nonlinear.static import solve_bordered

    case = _rom_case(om, mat, cfg, solid=solid)
    t = 1.0
    res = {}
    pb = case.problem
    tt = []
    for _ in range(max(2, reps // 2)):
        t0 = time.perf_counter()
        R, K, _ = pb.residual(u_state, t)
        t1 = time.perf_counter()
        solve_bordered(K, pb.C, -R, np.zeros(6), pb._pins())
        tt.append((t1 - t0, time.perf_counter() - t1))
    a = np.median(np.asarray(tt), axis=0)
    res["full"] = {"assembly_s": float(a[0]), "solve_s": float(a[1]), "total_s": float(a.sum())}
    tc = []
    for _ in range(reps):
        t0 = time.perf_counter()
        case.contact.evaluate(u_state, t)
        tc.append(time.perf_counter() - t0)
    res["full"]["contact_all_faces_s"] = float(np.median(tc))
    Q = grasp_rotation(shape, cfg) if shape is not None else np.eye(3)
    planes = transform_planes(case.planes, Q, om)
    q = _rom_run(ReducedObjectModel(solid, Phi), om, mat, cfg, solid, Q if shape is not None else None)["q"][-1]
    cand = candidate_faces(om.nodes, om.contact_tris, planes, 1.0, 0.25 * 0.5 * case.depth + case.h)
    rc = ReducedContact(PenaltyContact(om.nodes, om.contact_tris[cand], planes, case.eps_n), Phi)
    for name, model in [("pod_galerkin", ReducedObjectModel(solid, Phi))] + [
            (f"ecsw_{k}", ReducedObjectModel(solid, Phi, np.asarray(v["elements"]), np.asarray(v["weights"]))) for k, v in ecsw.items()]:
        ti = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _, fr, Kr = model.internal(q)
            t1 = time.perf_counter()
            fc, Kc, _ = rc.evaluate(q, t)
            t2 = time.perf_counter()
            np.linalg.solve(Kr - Kc, -(fr - fc))
            ti.append((t1 - t0, t2 - t1, time.perf_counter() - t2))
        a = np.median(np.asarray(ti), axis=0)
        res[name] = {"internal_s": float(a[0]), "contact_s": float(a[1]), "solve_s": float(a[2]), "total_s": float(a.sum()),
                     "n_candidate_faces": int(len(cand))}
    return res


def _rubber_check(shape, data_rubber, rom_dir):
    """Rubber with the silicone basis and ECSW set (same ν): ROM vs full rubber test runs."""
    from src.nonlinear.rom import ReducedObjectModel, load_offline

    om = production_mesh(shape)
    Phi, _, meta, E, w = load_offline(OUT / "rom" / f"{shape}_silicone_basis.npz", Path(rom_dir) / f"{shape}_silicone_ecsw.json")
    Phi = Phi[:, : meta["r"]]
    solid = HyperelasticSolid(om.nodes, om.tets, RUBBER, formulation_for(RUBBER))
    runs, errs = _model_errors(ReducedObjectModel(solid, Phi, E, w), om, RUBBER, solid,
                               [(u, m) for u, m in data_rubber["test"] if m["ok"]], shape, True, Phi)
    return errs


def stage3(quick: bool, rom_dir: Path) -> None:
    d = OUT / "stage3"
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = generate_snapshots(quick)
    print(f"snapshots ready ({time.time() - t0:.0f} s)", flush=True)
    jobs = [(shape, mat, data[(shape, mat)], str(rom_dir), quick) for shape in ("sphere", "cylinder", "box") for mat in ("silicone", "foam")]
    with ProcessPoolExecutor(min(PROCS, len(jobs))) as ex:
        res = list(ex.map(_analyse, jobs))
    rubber = {shape: _rubber_check(shape, data[(shape, "rubber")], rom_dir) for shape in ("sphere", "cylinder", "box")}
    full_rows = {f"{s}/{m}": [dict(meta) for split in ("train", "test", "canon") for _, meta in data[(s, m)][split]] for (s, m) in data}
    out = {"analysis": res, "rubber_with_silicone_rom": rubber, "full_runs": full_rows, "time_s": time.time() - t0}
    out["family"] = stage3_family(quick, rom_dir, data)
    _dump(d / "stage3.json", out)
    plot_stage3(out, d)
    write_summary3(out, d)
    write_family_summary(out["family"], d)
    plot_family(out["family"], d)
    write_timing_summary(stage3_timing(rom_dir, data), d)


def _analyse_family(args):
    """POD / Galerkin / ECSW study on the grasp family (cylinder, box); held-out family tests."""
    from src.nonlinear.rom import ReducedObjectModel, ecsw_reduce, save_offline
    from src.rom.pod import compute_pod

    shape, mat_name, data, rom_dir, quick = args
    mat = MATERIALS[mat_name]
    om = production_mesh(shape)
    solid = HyperelasticSolid(om.nodes, om.tets, mat, formulation_for(mat))
    train = [(u, m) for u, m in data["family"] if m["ok"]]
    tests = [(u, m) for u, m in data["ftest"] if m["ok"]]
    Utr = np.concatenate([u for u, _ in train], axis=1)
    basis = compute_pod(Utr, rel_tol=1e-10)
    Phi_all = basis.Phi
    out = {"shape": shape, "material": mat_name, "n_train_runs": len(train), "n_train_snapshots": int(Utr.shape[1]),
           "n_test_runs": len(tests), "rank": basis.meta["numerical_rank"], "n_elements": om.n_elements,
           "failed_full_runs": [m["k"] for split in ("family", "ftest") for _, m in data[split] if not m["ok"]],
           "singular_values": basis.singular_values[:200].tolist()}
    rs = [r for r in ((5, 10, 20) if quick else (5, 10, 20, 30, 40, 60, 80, 120)) if r <= Phi_all.shape[1]]
    galerkin = {}
    for r in rs:
        P = Phi_all[:, :r]
        runs, errs = _model_errors(ReducedObjectModel(solid, P), om, mat, solid, tests, shape, False, P)
        galerkin[str(r)] = {"errors": errs, "runs": runs}
        print(f"  {shape}/{mat_name} family POD-G r={r}: force err {_nanmax(errs, 'force_err'):.3e}, "
              f"disp err {_nanmax(errs, 'disp_err'):.3e}", flush=True)
    out["galerkin"] = galerkin
    r_sel = rs[-1]
    for r in rs:
        e = galerkin[str(r)]["errors"]
        if all(x["ok"] for x in e) and _nanmax(e, "force_err") < 0.02:
            r_sel = r
            break
    out["r_selected"] = r_sel
    Phi = Phi_all[:, :r_sel]
    ecsw = {}
    for tol in ((1e-2, 3e-3) if quick else (1e-2, 3e-3, 1e-3)):
        E, w, info = ecsw_reduce(solid, Phi, Phi.T @ Utr, tol)
        runs, errs = _model_errors(ReducedObjectModel(solid, Phi, E, w), om, mat, solid, tests, shape, False, Phi)
        ecsw[str(tol)] = {"info": info, "n_elements": int(len(E)), "errors": errs, "runs": runs,
                          "elements": E.tolist(), "weights": w.tolist()}
        print(f"  {shape}/{mat_name} family ECSW tol={tol}: |E|={len(E)}, force err {_nanmax(errs, 'force_err'):.3e}, "
              f"disp err {_nanmax(errs, 'disp_err'):.3e}", flush=True)
    out["ecsw"] = ecsw
    tol_keep = "0.003" if "0.003" in ecsw else sorted(ecsw)[0]
    xt = [(u, m) for u, m in data["fxtest"] if m["ok"]]
    if xt:
        _, ex = _model_errors(ReducedObjectModel(solid, Phi), om, mat, solid, xt, shape, False, Phi)
        out["out_of_family"] = {"n_tests": len(xt), "errors": ex}
        print(f"  {shape}/{mat_name} family POD-G r={r_sel} out of family: force err {_nanmax(ex, 'force_err'):.3e}, "
              f"disp err {_nanmax(ex, 'disp_err'):.3e}", flush=True)
    meta = {"shape": shape, "material": mat.to_dict(), "formulation": formulation_for(mat), "mesh": PRODUCTION_MESH[shape],
            "mesh_builder": "src.nonlinear.mesher.make_object_mesh(shape, **mesh)", "n_nodes": om.n_nodes,
            "n_elements": om.n_elements, "r": r_sel, "ecsw_tol": float(tol_keep), "penalty_alpha": 200.0,
            "squeeze_frac": ROM_FRAC, "frame": "object frame; grasp family of run_nonlinear_object.family_configs",
            "family": "cylinder: plates across the diameter (n = e_x); box: across the 24 mm side (n = e_y); tilts up to 10 deg",
            "rigid_body": "floating frame: C u = 0 (zero mean translation and mean linearised rotation)"}
    save_offline(OUT / "rom" / f"{shape}_{mat_name}_family_basis.npz", Path(rom_dir) / f"{shape}_{mat_name}_family_ecsw.json",
                 Phi_all[:, : min(Phi_all.shape[1], 2 * r_sel)], basis.singular_values, ecsw[tol_keep]["elements"],
                 ecsw[tol_keep]["weights"], meta)
    return out


def _rubber_family_check(shape, data_rubber, rom_dir):
    from src.nonlinear.rom import ReducedObjectModel, load_offline

    om = production_mesh(shape)
    Phi, _, meta, E, w = load_offline(OUT / "rom" / f"{shape}_silicone_family_basis.npz",
                                      Path(rom_dir) / f"{shape}_silicone_family_ecsw.json")
    Phi = Phi[:, : meta["r"]]
    solid = HyperelasticSolid(om.nodes, om.tets, RUBBER, formulation_for(RUBBER))
    _, errs = _model_errors(ReducedObjectModel(solid, Phi, E, w), om, RUBBER, solid,
                            [(u, m) for u, m in data_rubber["ftest"] if m["ok"]], shape, False, Phi)
    return errs


def stage3_family(quick: bool, rom_dir: Path, data=None) -> dict:
    data = generate_snapshots(quick) if data is None else data
    jobs = [(shape, mat, data[(shape, mat)], str(rom_dir), quick) for shape in ("cylinder", "box") for mat in ("silicone", "foam")]
    with ProcessPoolExecutor(min(PROCS, len(jobs))) as ex:
        res = list(ex.map(_analyse_family, jobs))
    rubber = {shape: _rubber_family_check(shape, data[(shape, "rubber")], rom_dir) for shape in ("cylinder", "box")}
    return {"analysis": res, "rubber_with_silicone_rom": rubber}


def write_family_summary(fam: dict, d: Path) -> None:
    L = ["", "## Grasp-family reduced models (cylinder across the diameter, box across the 24 mm side; tilts up to 10°)",
         "Held-out family tests, object frame (nodal displacement error available).", "",
         "| shape/material | train runs / snapshots | rank | r: force err / disp err |", "|---|---|---:|---|"]
    for r in fam["analysis"]:
        parts = []
        for k in sorted(map(int, r["galerkin"])):
            e = r["galerkin"][str(k)]["errors"]
            nf = sum(not x["ok"] for x in e)
            parts.append(f"{k}: {_nanmax(e, 'force_err'):.1e} / {_nanmax(e, 'disp_err'):.1e}" + (f" ({nf} failed)" if nf else ""))
        L.append(f"| {r['shape']}/{r['material']} | {r['n_train_runs']} / {r['n_train_snapshots']} | {r['rank']} | " + "; ".join(parts) + " |")
    L += ["", "| shape/material | r | POD-G force / disp err | ECSW tol | |E| of M | ECSW force / disp / surf err |", "|---|---:|---|---:|---|---|"]
    for r in fam["analysis"]:
        g = r["galerkin"][str(r["r_selected"])]["errors"]
        for tol, e in r["ecsw"].items():
            ee = e["errors"]
            L.append(f"| {r['shape']}/{r['material']} | {r['r_selected']} | {_nanmax(g, 'force_err'):.2e} / {_nanmax(g, 'disp_err'):.2e} | {tol} | "
                     f"{e['n_elements']} of {r['n_elements']} | {_nanmax(ee, 'force_err'):.2e} / {_nanmax(ee, 'disp_err'):.2e} / {_nanmax(ee, 'surf_err'):.2e} |")
    L += ["", "| shape/material | out-of-family tests (random tilt axis), POD-G at the selected r: force / disp err |", "|---|---|"]
    for r in fam["analysis"]:
        o = r.get("out_of_family")
        if o:
            L.append(f"| {r['shape']}/{r['material']} | {_nanmax(o['errors'], 'force_err'):.2e} / {_nanmax(o['errors'], 'disp_err'):.2e} |")
    L += ["", "| rubber with the silicone family ROM | max force err | max disp err |", "|---|---:|---:|"]
    for shape, errs in fam["rubber_with_silicone_rom"].items():
        L.append(f"| {shape} | {_nanmax(errs, 'force_err'):.2e} | {_nanmax(errs, 'disp_err'):.2e} |")
    f = d / "summary.md"
    text = f.read_text() if f.exists() else ""
    head, sep, tail = text.partition("\n\n## Clean timing")
    head = head.split("\n\n## Grasp-family reduced models")[0].rstrip("\n") + "\n"
    f.write_text(head + "\n".join(L) + "\n" + (sep + tail if sep else ""))


def plot_family(fam: dict, d: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for r in fam["analysis"]:
        col = COL[r["material"]]
        ls = "--" if r["shape"] == "cylinder" else ":"
        lab = f"{r['shape']}/{r['material']}"
        rs = sorted(map(int, r["galerkin"]))
        axs[0].semilogy(rs, [_nanmax(r["galerkin"][str(k)]["errors"], "force_err") for k in rs], ls, marker="o", ms=3, color=col, label=lab)
        axs[1].semilogy(rs, [_nanmax(r["galerkin"][str(k)]["errors"], "disp_err") for k in rs], ls, marker="o", ms=3, color=col, label=lab)
        tols = sorted(r["ecsw"], key=float)
        axs[2].loglog([r["ecsw"][t]["n_elements"] for t in tols], [_nanmax(r["ecsw"][t]["errors"], "force_err") for t in tols], ls,
                      marker="s", ms=4, color=col, label=f"{lab} (r = {r['r_selected']})")
    axs[0].set_xlabel("modes r")
    axs[0].set_ylabel("max plate force error")
    axs[1].set_xlabel("modes r")
    axs[1].set_ylabel("max nodal displacement error / max |u|")
    axs[2].set_xlabel("ECSW elements")
    axs[2].set_ylabel("max plate force error")
    axs[0].set_title("grasp family, POD-Galerkin (held-out)")
    axs[1].set_title("grasp family, POD-Galerkin (held-out)")
    axs[2].set_title("ECSW, tol = 1e-2, 3e-3, 1e-3")
    for ax in axs:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "family_rom.png")
    plt.close(fig)


def stage3_timing(rom_dir: Path, data=None) -> dict:
    """Clean single-process timing (run on an otherwise idle machine) of the full model, POD-Galerkin
    and ECSW (stored tolerance) for held-out test 0 of every (shape, material): one Newton step at the
    final state and the whole 6-step squeeze."""
    from src.nonlinear.rom import ReducedObjectModel, load_offline

    data = generate_snapshots(False) if data is None else data
    out = {}
    for shape in ("sphere", "cylinder", "box"):
        for mat_name in ("silicone", "foam"):
            mat = MATERIALS[mat_name]
            om = production_mesh(shape)
            solid = HyperelasticSolid(om.nodes, om.tets, mat, formulation_for(mat))
            tag, split = ("", "test") if shape == "sphere" else ("_family", "ftest")  # production ROM of each shape
            Phi, _, meta, E, w = load_offline(OUT / "rom" / f"{shape}_{mat_name}{tag}_basis.npz",
                                              Path(rom_dir) / f"{shape}_{mat_name}{tag}_ecsw.json")
            Phi = Phi[:, : meta["r"]]
            U, m = [(u, mm) for u, mm in data[(shape, mat_name)][split] if mm["ok"]][0]
            step = _timing(solid, om, mat, Phi, {str(meta["ecsw_tol"]): {"elements": E, "weights": w}}, m["cfg"], U[:, -1],
                           shape if shape == "sphere" else None)
            t0 = time.perf_counter()
            case = _rom_case(om, mat, m["cfg"], solid=solid)
            res = case.run(ROM_STEPS)
            full_wall = time.perf_counter() - t0
            paths = {}
            for name, model in (("pod_galerkin", ReducedObjectModel(solid, Phi)), ("ecsw", ReducedObjectModel(solid, Phi, E, w))):
                rr = _rom_run(model, om, mat, m["cfg"], solid, grasp_rotation(shape, m["cfg"]) if shape == "sphere" else None)
                paths[name] = {"wall_s": rr["wall_s"], "newton_iterations": rr["newton_iterations"], "ok": rr["ok"]}
            out[f"{shape}/{mat_name}"] = {"r": meta["r"], "n_ecsw_elements": int(len(E)), "n_elements": om.n_elements,
                                          "newton_step": step, "full_path_wall_s": full_wall,
                                          "full_newton_iterations": res["stats"]["newton_iterations"], "paths": paths}
            print(f"  timing {shape}/{mat_name}: full {full_wall:.1f} s, POD-G {paths['pod_galerkin']['wall_s']:.2f} s, "
                  f"ECSW {paths['ecsw']['wall_s']:.3f} s per 6-step squeeze", flush=True)
    _dump(OUT / "stage3" / "timing.json", out)
    return out


def write_timing_summary(T: dict, d: Path) -> None:
    L = ["", "## Clean timing (single process, idle machine; held-out test 0)",
         "| shape/material | r | ECSW elements | full Newton step: assembly + solve [ms] | POD-G step [ms] | ECSW step: internal + contact + solve [ms] | "
         "speed-up per Newton step | 6-step squeeze: full / POD-G / ECSW [s] (Newton its) | speed-up per load step |",
         "|---|---:|---|---|---:|---|---:|---|---:|"]
    for k, v in T.items():
        st = v["newton_step"]
        f = st["full"]
        pg = st["pod_galerkin"]
        ek = [x for x in st if x.startswith("ecsw_")][0]
        e = st[ek]
        p = v["paths"]
        L.append(f"| {k} | {v['r']} | {v['n_ecsw_elements']} of {v['n_elements']} | {1e3 * f['assembly_s']:.0f} + {1e3 * f['solve_s']:.0f} | "
                 f"{1e3 * pg['total_s']:.1f} | {1e3 * e['internal_s']:.2f} + {1e3 * e['contact_s']:.2f} + {1e3 * e['solve_s']:.2f} | "
                 f"{f['total_s'] / e['total_s']:.0f}x | {v['full_path_wall_s']:.1f} ({v['full_newton_iterations']}) / "
                 f"{p['pod_galerkin']['wall_s']:.2f} ({p['pod_galerkin']['newton_iterations']}) / {p['ecsw']['wall_s']:.3f} "
                 f"({p['ecsw']['newton_iterations']}) | {v['full_path_wall_s'] / p['ecsw']['wall_s']:.0f}x |")
    f = d / "summary.md"
    text = f.read_text() if f.exists() else ""
    text = text.split("\n\n## Clean timing")[0].rstrip("\n") + "\n"
    f.write_text(text + "\n".join(L) + "\n")


def plot_stage3(out, d: Path) -> None:
    res = out["analysis"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for r in res:
        col = COL[r["material"]]
        ls = {"sphere": "-", "cylinder": "--", "box": ":"}[r["shape"]]
        lab = f"{r['shape']}/{r['material']}"
        s = np.asarray(r["singular_values"])
        axs[0].semilogy(s / s[0], ls, color=col, label=lab)
        rs = sorted(map(int, r["galerkin"]))
        fe = [_nanmax(r["galerkin"][str(k)]["errors"], "force_err") for k in rs]
        se = [_nanmax(r["galerkin"][str(k)]["errors"], "disp_err" if r["shape"] == "box" else "rom_disp_err") for k in rs]
        axs[1].semilogy(rs, fe, ls, marker="o", ms=3, color=col, label=lab)
        axs[2].semilogy(rs, se, ls, marker="o", ms=3, color=col, label=lab)
        gr = sorted(map(int, r["general"]["galerkin"]))
        axs[1].semilogy(gr, [_nanmax(r["general"]["galerkin"][str(k)]["errors"], "force_err") for k in gr], ls, marker="x",
                        ms=5, color=col, lw=0.8, alpha=0.6)
    axs[0].set_xlabel("mode index")
    axs[0].set_ylabel("σ_i / σ_1")
    axs[0].set_title("POD singular values (canonical training sets)")
    axs[1].set_xlabel("modes r")
    axs[1].set_ylabel("max plate force error (held-out tests)")
    axs[1].set_title("POD-Galerkin: canonical (o) vs general basis (x)")
    axs[2].set_xlabel("modes r")
    axs[2].set_ylabel("max nodal displacement error / max |u|")
    axs[2].set_title("displacement (round shapes: vs canonical full runs)")
    for ax in axs:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "pod_galerkin.png")
    plt.close(fig)
    # force vs squeeze of held-out test 0 with the production model of each shape (sphere: canonical
    # basis on a general test; cylinder, box: grasp-family basis on a family test)
    fam = {(r["shape"], r["material"]): r for r in out.get("family", {}).get("analysis", [])}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for k, shape in enumerate(("sphere", "cylinder", "box")):
        ax = axs[k]
        for r in res:
            if r["shape"] != shape:
                continue
            rr = fam.get((shape, r["material"]), r)
            split = "test" if rr is r else "ftest"
            with np.load(OUT / "stage3" / "snapshots" / f"{shape}_{r['material']}_{split}00.npz") as z:
                Ff = [f[0] for f in json.loads(str(z["meta"]))["force"]]
            x = np.arange(1, len(Ff) + 1) / len(Ff) * 100 * ROM_FRAC
            ax.plot(x, Ff, "-", color="k", lw=1.5, label="full" if r["material"] == "silicone" else None)
            g = rr["galerkin"][str(rr["r_selected"])]["runs"][0]
            if g["ok"]:
                ax.plot(x, [f[0] for f in g["force"]], "s", color=COL[r["material"]], ms=6, mfc="none",
                        label=f"{r['material']} POD-G r={rr['r_selected']}")
            tol = "0.003" if "0.003" in rr["ecsw"] else sorted(rr["ecsw"])[0]
            e = rr["ecsw"][tol]["runs"][0]
            if e["ok"]:
                ax.plot(x, [f[0] for f in e["force"]], "x", color=COL[r["material"]], ms=7,
                        label=f"{r['material']} ECSW |E|={rr['ecsw'][tol]['n_elements']}")
        ax.set_yscale("log")
        ax.set_xlabel("squeeze [% of extent]")
        ax.set_ylabel("plate force [N]")
        ax.set_title(f"{shape}: {'canonical basis, general test' if shape == 'sphere' else 'grasp-family basis, family test'} 0")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "rom_force_squeeze.png")
    plt.close(fig)


def write_summary3(out, d: Path) -> None:
    L = ["# Stage 3: reduced-order model of the object", "",
         "Errors are maxima over the held-out tests: plate force error relative to the final full force (both plates, all steps); "
         "nodal displacement error / max |u| (box, exact mirror map); deformed-surface distance / max |u| (all shapes).", "",
         "## General-direction basis (no symmetry reduction), POD-Galerkin", "| shape/material | snapshots | r: force err / disp err |", "|---|---:|---|"]
    for r in out["analysis"]:
        g = r["general"]
        parts = [f"{k}: {_nanmax(v['errors'], 'force_err'):.2e} / {_nanmax(v['errors'], 'disp_err'):.2e}" for k, v in g["galerkin"].items()]
        L.append(f"| {r['shape']}/{r['material']} | {g['n_snapshots']} | " + "; ".join(parts) + " |")
    L += ["", "## Canonical-frame basis (symmetry reduced): POD-Galerkin vs number of modes",
          "Against the full runs in the original frame: force / disp (box) / surf error. Round shapes, in brackets: against the same "
          "tests solved by the full model in the canonical frame (pure reduction error, force / disp).", "",
          "| shape/material | train runs / snapshots | rank | r: errors |", "|---|---|---:|---|"]
    for r in out["analysis"]:
        parts = []
        for k in sorted(map(int, r["galerkin"])):
            e = r["galerkin"][str(k)]["errors"]
            nf = sum(not x["ok"] for x in e)
            pure = f" [{_nanmax(e, 'rom_force_err'):.1e} / {_nanmax(e, 'rom_disp_err'):.1e}]" if any("rom_force_err" in x for x in e) else ""
            parts.append(f"{k}: {_nanmax(e, 'force_err'):.1e} / {_nanmax(e, 'disp_err'):.1e} / {_nanmax(e, 'surf_err'):.1e}{pure}"
                         + (f" ({nf} failed)" if nf else ""))
        L.append(f"| {r['shape']}/{r['material']} | {r['n_train_runs']} / {r['n_train_snapshots']} | {r['rank']} | " + "; ".join(parts) + " |")
    L += ["", "## Selected r, ECSW (in brackets: pure reduction error vs the canonical-frame full runs, force / disp)",
          "| shape/material | r | POD-G force / surf err | more held-out runs: POD-G force / surf err | "
          "ECSW tol | |E| of M | ECSW force / disp / surf err | ECSW on more held-out: force / surf err |", "|---|---:|---|---|---:|---|---|---|"]
    for r in out["analysis"]:
        g = r["galerkin"][str(r["r_selected"])]["errors"]
        ge = r.get("galerkin_extra", {}).get("errors")
        gx = f"{_nanmax(ge, 'force_err'):.2e} / {_nanmax(ge, 'surf_err'):.2e} ({len(ge)} runs)" if ge else "n/a"
        for tol, e in r["ecsw"].items():
            ee = e["errors"]
            ex = r.get("ecsw_extra") if r.get("ecsw_extra", {}).get("tol") == tol else None
            exs = f"{_nanmax(ex['errors'], 'force_err'):.2e} / {_nanmax(ex['errors'], 'surf_err'):.2e}" if ex else ""
            pg = f" [{_nanmax(g, 'rom_force_err'):.2e} / {_nanmax(g, 'rom_disp_err'):.2e}]" if any("rom_force_err" in x for x in g) else ""
            pe = f" [{_nanmax(ee, 'rom_force_err'):.2e} / {_nanmax(ee, 'rom_disp_err'):.2e}]" if any("rom_force_err" in x for x in ee) else ""
            L.append(f"| {r['shape']}/{r['material']} | {r['r_selected']} | {_nanmax(g, 'force_err'):.2e} / {_nanmax(g, 'surf_err'):.2e}{pg} | {gx} | "
                     f"{tol} | {e['n_elements']} of {r['n_elements']} | {_nanmax(ee, 'force_err'):.2e} / {_nanmax(ee, 'disp_err'):.2e} / "
                     f"{_nanmax(ee, 'surf_err'):.2e}{pe} | {exs} |")
    L += ["", "## Cost of one Newton step at the final state of test 0 [ms] (measured while the analyses ran in parallel; "
          "the clean timing table at the end supersedes these numbers)",
          "| shape/material | full: assembly + solve | full contact (all faces) | POD-G: internal + contact + solve | ECSW: internal + contact + solve | speed-up ECSW vs full |",
          "|---|---|---:|---|---|---|"]
    for r in out["analysis"]:
        T = r["timing"]
        f = T["full"]
        pg = T["pod_galerkin"]
        es = [(k[5:], v) for k, v in T.items() if k.startswith("ecsw_")]
        L.append(f"| {r['shape']}/{r['material']} | {1e3 * f['assembly_s']:.0f} + {1e3 * f['solve_s']:.0f} | {1e3 * f['contact_all_faces_s']:.1f} | "
                 f"{1e3 * pg['internal_s']:.1f} + {1e3 * pg['contact_s']:.2f} + {1e3 * pg['solve_s']:.2f} | "
                 + "; ".join(f"{k}: {1e3 * v['internal_s']:.2f} + {1e3 * v['contact_s']:.2f} + {1e3 * v['solve_s']:.2f}" for k, v in es) + " | "
                 + "; ".join(f"{k}: {f['total_s'] / v['total_s']:.0f}x" for k, v in es) + " |")
    L += ["", "## Per load step (held-out tests, median; parallel analyses running, see the clean timing table)",
          "| shape/material | full: Newton its/step, s/step | POD-G: its/step, ms/step | ECSW (3e-3): its/step, ms/step | speed-up per load step |", "|---|---|---|---|---:|"]
    for r in out["analysis"]:
        g = [x for x in r["galerkin"][str(r["r_selected"])]["runs"] if x["ok"]]
        tol = "0.003" if "0.003" in r["ecsw"] else sorted(r["ecsw"])[0]
        e = [x for x in r["ecsw"][tol]["runs"] if x["ok"]]
        fs = r["full_newton_per_step"] * r["full_time_per_newton_s"]
        gs = np.median([x["wall_s"] / ROM_STEPS for x in g]) if g else float("nan")
        es = np.median([x["wall_s"] / ROM_STEPS for x in e]) if e else float("nan")
        L.append(f"| {r['shape']}/{r['material']} | {r['full_newton_per_step']:.1f}, {fs:.2f} | "
                 f"{np.median([x['newton_iterations'] / ROM_STEPS for x in g]):.1f}, {1e3 * gs:.0f} | "
                 f"{np.median([x['newton_iterations'] / ROM_STEPS for x in e]):.1f}, {1e3 * es:.1f} | {fs / es:.0f}x |")
    L += ["", "## Reduced contact (candidate faces / outer faces per held-out test)", "| shape/material | faces |", "|---|---|"]
    for r in out["analysis"]:
        g = r["galerkin"][str(r["r_selected"])]["runs"]
        L.append(f"| {r['shape']}/{r['material']} | " + ", ".join(f"{x['n_candidate_faces']}/{x['n_faces']}" for x in g) + " |")
    L += ["", "## Direction-local bases in the canonical frame (cylinder, box)",
          "| shape/material | centres | runs per basis | r | ECSW |E| | POD-G force / disp / surf err | ECSW force / disp / surf err | ECSW ms per load step |",
          "|---|---:|---|---|---|---|---|---:|"]
    for r in out["analysis"]:
        lo = r.get("local")
        if not lo:
            continue
        t = lo["tests"]
        pg = [x["pod_galerkin"] for x in t]
        ec = [x["ecsw"] for x in t]
        L.append(f"| {r['shape']}/{r['material']} | {len(lo['centers'])} | {[c['n_runs'] for c in lo['centers']]} | "
                 f"{[c['r'] for c in lo['centers']]} | {[c['n_elements'] for c in lo['centers']]} | "
                 f"{_nanmax(pg, 'force_err'):.2e} / {_nanmax(pg, 'disp_err'):.2e} / {_nanmax(pg, 'surf_err'):.2e} | "
                 f"{_nanmax(ec, 'force_err'):.2e} / {_nanmax(ec, 'disp_err'):.2e} / {_nanmax(ec, 'surf_err'):.2e} | "
                 f"{1e3 * np.median([x['wall_s'] / ROM_STEPS for x in ec if x['ok']]):.1f} |")
    L += ["", "## Rubber with the silicone basis and ECSW set (held-out tests)", "| shape | max force err | max disp err | max surf err |", "|---|---:|---:|---:|"]
    for shape, errs in out["rubber_with_silicone_rom"].items():
        L.append(f"| {shape} | {_nanmax(errs, 'force_err'):.2e} | {_nanmax(errs, 'disp_err'):.2e} | {_nanmax(errs, 'surf_err'):.2e} |")
    (d / "summary.md").write_text("\n".join(L) + "\n")


# =============================================================================================
# main
# =============================================================================================
def main() -> None:
    global PROCS, OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--quick", action="store_true", help="coarse meshes only")
    ap.add_argument("--procs", type=int, default=PROCS)
    ap.add_argument("--rom-dir", default=str(ROOT / "data" / "nonlinear_object"))
    ap.add_argument("--snapshots-only", action="store_true", help="stage 3: only run (and cache) the full-order snapshots")
    ap.add_argument("--family-only", action="store_true", help="stage 3: run only the grasp-family study and merge it")
    ap.add_argument("--timing-only", action="store_true", help="stage 3: redo only the clean timing (needs the offline products)")
    ap.add_argument("--which", choices=("all", "general", "canonical", "ctest", "family"), default="all", help="with --snapshots-only")
    args = ap.parse_args()
    PROCS = args.procs
    if args.quick:  # smoke runs never overwrite the real outputs
        OUT = OUT / "quick"
        args.rom_dir = str(OUT / "rom_data")
    if args.stage == 1:
        stage1(args.quick)
    elif args.stage == 2:
        stage2(args.quick)
    elif args.timing_only:
        write_timing_summary(stage3_timing(Path(args.rom_dir)), OUT / "stage3")
    elif args.family_only:  # add the grasp-family study to an existing stage 3 result
        fam = stage3_family(args.quick, Path(args.rom_dir))
        out = json.loads((OUT / "stage3" / "stage3.json").read_text())
        out["family"] = fam
        _dump(OUT / "stage3" / "stage3.json", out)
        write_family_summary(fam, OUT / "stage3")
        plot_family(fam, OUT / "stage3")
    elif args.snapshots_only:
        generate_snapshots(args.quick, ("general", "canonical", "ctest", "family") if args.which == "all" else (args.which,))
    else:
        stage3(args.quick, Path(args.rom_dir))


if __name__ == "__main__":
    main()
