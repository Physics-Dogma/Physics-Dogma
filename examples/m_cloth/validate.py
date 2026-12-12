#!/usr/bin/env python
"""Validation of the cloth model (examples/m_cloth/README.md, "Validation"); results in examples/m_cloth/results/validation/.

    python examples/m_cloth/validate.py cantilever     # Peirce cantilever (ASTM D1388) against the exact heavy elastica, mesh study
    python examples/m_cloth/validate.py linear_cantilever  # small-deflection cantilever against Euler-Bernoulli q l^4 / (8 B)
    python examples/m_cloth/validate.py drape          # Cusick drape coefficient (30 cm specimen on an 18 cm disc), two meshes
    python examples/m_cloth/validate.py energy         # energy of the integrator without air drag (pendulum and free sheet), h study
    python examples/m_cloth/validate.py selfcontact    # sheet dropped over a vertical rod: folds onto itself, no crossing
    python examples/m_cloth/validate.py scene          # scene at a finer mesh, a smaller step and a tighter Newton tolerance
    python examples/m_cloth/validate.py all

All runs use the native engine (it equals the Python reference to solver tolerance, tests/test_cloth_native.py) and the
parameters of src/cloth/params.py.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.cloth.check import edge_triangle_intersections, layered_fraction  # noqa: E402
from src.cloth.mesh import disc_sheet, grid_sheet  # noqa: E402
from src.cloth.native import ClothNative  # noqa: E402
from src.cloth.params import ClothParams  # noqa: E402
from src.cloth.reference import TABLE, Obstacle, box_obstacle, capsule_obstacle  # noqa: E402

OUT = HERE / "results" / "validation"
G = 9.80665


def _save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1, default=float))
    print(json.dumps(data, indent=1, default=float)[:3000])


# ------------------------------------------------------------------------------------------------ 1. cantilever
def elastica(l: float, c: float, n: int = 400):
    """Exact inextensible heavy cantilever, horizontal clamp: c^3 theta'' = -(l - s) cos(theta), theta(0) = 0, theta'(l) = 0
    (c = (B / (rho_A g))^(1/3) the bending length). Returns tip (x, z) and the chord angle below the horizontal [deg]."""
    from scipy.integrate import solve_bvp

    s = np.linspace(0.0, l, n)

    def f(s_, y):
        return np.vstack([y[1], -(l - s_) * np.cos(y[0]) / c ** 3])

    def bc(ya, yb):
        return np.array([ya[0], yb[1]])

    y0 = np.zeros((2, n))
    sol = solve_bvp(f, bc, s, y0, tol=1e-10, max_nodes=200000)
    th = sol.sol(s)[0]
    x = np.trapezoid(np.cos(th), s)
    z = -np.trapezoid(np.sin(th), s)
    return x, z, float(np.degrees(np.arctan2(-z, x)))


def peirce_c(l: float, theta_deg: float) -> float:
    """Peirce's (1930) bending length from the overhang l and the chord angle theta (ASTM D1388): c = l (cos(theta/2) / (8 tan theta))^(1/3)."""
    t = np.radians(theta_deg)
    return l * (np.cos(t / 2) / (8 * np.tan(t))) ** (1 / 3)


def _static(c, K: int = 40, max_steps: int = 3000):
    """Static equilibrium by load continuation: gravity ramped from 0 over K quasi-static implicit Euler steps (it follows the
    stable branch from the flat state; a sudden full load can overshoot into another equilibrium), then held until at rest."""
    h0 = c.p.solver.h
    for k in range(max_steps):
        pp = c.e.params
        pp.set_gravity(0.0, 0.0, -G * min(1.0, (k + 1) / K))
        c.e.params = pp
        state = (c.x.copy(), c.v.copy(), c.t)
        for cut in range(6):                   # a pseudo-time step that does not converge is repeated with half the step
            info = c.step(h0 / 2 ** cut)
            if info.converged:
                break
            c.x, c.v, c.t = state
            c.hist = None
        else:
            raise RuntimeError("static: Newton not converged at the smallest step")
        if k > K and np.abs(c.v).max() < 1e-7:
            return k + 1
    return max_steps


def _static_params():
    p = ClothParams()
    p.drag = False
    p.solver.integrator = "euler"         # a static state is a fixed point of either scheme
    p.solver.h = 0.05
    p.solver.tol_v = 1e-4
    p.solver.tol_f_weight = 0.3
    p.solver.max_newton = 400
    return p


def cantilever_run(l: float, h_mesh: float, width: float = 0.25):
    """Clamped heavy cantilever without a clamp artefact: a strip of length 2 l with only its centre row of nodes fixed; by
    symmetry the slope at the centre is zero (the clamp), each half is a cantilever of overhang l. (Fixing several rows instead
    puts the zero slope half an element into the clamp and leaves a curvature kink at the clamp node: first-order error, the
    test of the first version.)"""
    n = int(round(l / h_mesh))
    nv = max(int(round(width / h_mesh)) + 1, 3)
    m = grid_sheet(2 * n * h_mesh, width, 2 * n + 1, nv, origin=(-n * h_mesh, 0.0, 0.0))
    c = ClothNative(m, _static_params(), [], self_contact=False)
    c.set_fixed(np.nonzero(np.abs(m.X[:, 0]) < 1e-12)[0])
    steps = _static(c)
    tip = c.x[np.isclose(m.X[:, 0], m.X[:, 0].max())].mean(axis=0)
    ang = float(np.degrees(np.arctan2(-tip[2], tip[0])))
    return dict(l_mm=1e3 * l, h_mm=1e3 * h_mesh, width_mm=1e3 * width, nodes=m.n, dof=3 * m.n, tip_x_mm=1e3 * tip[0],
                tip_z_mm=1e3 * tip[2], chord_angle_deg=ang, steps=steps)


def cantilever():
    p = ClothParams()
    c = p.fabric.bending_length(G)
    res = dict(bending_length_mm=1e3 * c, peirce_nominal_deg=41.5, cases=[])
    for name, l, divs in (("Peirce, l = 2c", 2.0 * c, (4, 8, 16)), ("scene scale, l = 25 mm", 0.025, (2, 4, 6, 8))):
        ex = elastica(l, c)
        case = dict(name=name, overhang_mm=1e3 * l, exact_chord_angle_deg=ex[2], runs=[])
        for dv in divs:
            r = cantilever_run(l, l / dv)
            r["error_deg"] = r["chord_angle_deg"] - ex[2]
            r["peirce_c_mm"] = 1e3 * peirce_c(l, r["chord_angle_deg"]) if 0 < r["chord_angle_deg"] < 89 else None
            case["runs"].append(r)
            print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        e = [abs(r["error_deg"]) for r in case["runs"]]
        case["observed_order"] = [float(np.log2(e[i] / e[i + 1]) * (np.log(2) / np.log(divs[i + 1] / divs[i])))
                                  for i in range(len(e) - 1) if e[i + 1] > 0]
        res["cases"].append(case)
        _save("cantilever", res)


def linear_cantilever():
    """Second benchmark with a closed form, in the small-deflection regime: the clamp-free cantilever of cantilever_run with a
    short overhang l = 0.7 c; Euler-Bernoulli tip deflection q l^4 / (8 B) per unit width (q = rho_A g), here 4.3 % of l (the
    elastica differs from it by less than 0.1 % there; both are given). (A strip on two node rows fixed in position is not a
    simply supported beam: it cannot shorten its span, sags only by stretching, about ten times too stiff; rejected.)"""
    p = ClothParams()
    c = p.fabric.bending_length(G)
    l = 0.7 * c
    w_eb = p.fabric.rho_A * G * l ** 4 / (8.0 * p.fabric.B)
    ex = elastica(l, c)
    res = dict(overhang_mm=1e3 * l, euler_bernoulli_tip_deflection_mm=1e3 * w_eb, elastica_tip_deflection_mm=-1e3 * ex[1], runs=[])
    for dv in (2, 4, 8, 16):
        r = cantilever_run(l, l / dv)
        r["tip_deflection_mm"] = -r["tip_z_mm"]
        r["error_rel_to_elastica"] = -r["tip_z_mm"] / (-1e3 * ex[1]) - 1.0
        res["runs"].append(r)
        print(r, flush=True)
        _save("linear_cantilever", res)


# ------------------------------------------------------------------------------------------------ 2. drape
def disc_obstacle(R: float, z_top: float, n: int = 64, thick: float = 0.01, radius: float = 1e-3) -> Obstacle:
    """Support disc: an n-gon prism (rounded by ``radius``), rim and side edges only (no edges inside the faces)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    Rc = R - radius
    top = np.c_[Rc * np.cos(a), Rc * np.sin(a), np.full(n, z_top - radius)]
    bot = top - np.array([0, 0, thick - 2 * radius])
    V = np.vstack([top, bot, [[0, 0, z_top - radius]], [[0, 0, z_top - thick + radius]]])
    ct, cb = 2 * n, 2 * n + 1
    tris, edges = [], []
    for i in range(n):
        j = (i + 1) % n
        tris += [(ct, i, j), (cb, n + j, n + i), (i, n + i, n + j), (i, n + j, j)]
        edges += [(i, j), (n + i, n + j), (i, n + i)]
    return Obstacle(V, np.array(tris, np.int64), np.array(edges, np.int64), TABLE, "disc", radius)


def projected_area(x, tris, res=5e-4):
    """Area of the union of the triangles projected on the horizontal plane (raster of ``res``)."""
    lo, hi = x[:, :2].min(axis=0), x[:, :2].max(axis=0)
    gx = np.arange(lo[0], hi[0] + res, res)
    gy = np.arange(lo[1], hi[1] + res, res)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    cov = np.zeros(X.shape, bool)
    P = x[:, :2]
    for t in tris:
        a, b, c = P[t[0]], P[t[1]], P[t[2]]
        i0, i1 = np.searchsorted(gx, min(a[0], b[0], c[0])), np.searchsorted(gx, max(a[0], b[0], c[0]))
        j0, j1 = np.searchsorted(gy, min(a[1], b[1], c[1])), np.searchsorted(gy, max(a[1], b[1], c[1]))
        if i1 <= i0 or j1 <= j0:
            continue
        xs, ys = X[i0:i1, j0:j1], Y[i0:i1, j0:j1]
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-18:
            continue
        l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
        l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
        cov[i0:i1, j0:j1] |= (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
    return float(cov.sum()) * res * res


def drape_run(h_mesh: float, t_end: float = 4.0, R=0.15, Rd=0.09, p: ClothParams | None = None):
    p = p or ClothParams()
    p.solver.integrator = "euler"         # the drape coefficient is a static measurement; implicit Euler relaxes to rest faster
    m = disc_sheet(R, h_mesh)
    m.X[:, 2] = p.contact.xi_obst + p.contact.dhat + 2e-4      # just above the barrier zone: it settles onto the disc
    disc = disc_obstacle(Rd, 0.0)
    c = ClothNative(m, p, [disc])
    c.x = m.X
    rng = np.random.default_rng(0)        # a tiny random vertical velocity breaks the symmetry of the flat start (the real
    c.v = np.c_[np.zeros((m.n, 2)), 1e-3 * rng.normal(size=m.n)]   # specimen is never perfectly symmetric either)
    t0 = time.perf_counter()
    n_it = []
    while c.t < t_end - 1e-9:
        info = c.step()
        if not info.converged:
            raise RuntimeError(f"drape: Newton not converged at {c.t:.3f} s")
        n_it.append(info.newton + 1)
        if len(n_it) % 100 == 0:
            print(f"  drape h {1e3 * h_mesh:.2f} mm  t {c.t:.2f} s  newton {np.mean(n_it[-100:]):.1f}  |v|max {np.abs(c.v).max():.3f}  "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
    A = projected_area(c.x, m.tris)
    A_spec = np.pi * R ** 2
    A_disc = np.pi * Rd ** 2
    dc = (A - A_disc) / (A_spec - A_disc)
    # node count of folds: sign changes of the radial height profile on a circle of 0.12 m around the centre
    return dict(h_mm=1e3 * h_mesh, nodes=m.n, t_end=t_end, projected_area_m2=A, drape_coefficient=dc, newton_mean=float(np.mean(n_it)),
                v_max_end=float(np.abs(c.v).max()), intersections=edge_triangle_intersections(c.x, m.tris, m.edges),
                wall_s=time.perf_counter() - t0), c.x, m


def drape():
    res = dict(specimen_diameter_m=0.30, disc_diameter_m=0.18,
               reference=dict(drape_coefficient=0.475, source="Ozdil et al. 2014, Tekstil ve Konfeksiyon 24(2), Table 2: Ne 50/1, twist 4.0, "
                              "56 x 31 plain, 6 specimens; specimen and disc diameters not stated (the standard Cusick 30 / 18 cm assumed); "
                              "areal density not stated"), runs=[])
    for h in (0.0125, 0.00625):
        r, x, m = drape_run(h)
        res["runs"].append(r)
        np.save(OUT / f"drape_x_{int(round(h * 1e5))}.npy", x)
        print(r, flush=True)
        _save("drape", res)


# ------------------------------------------------------------------------------------------------ 3. energy
def energy_run(h: float, drag: bool, T: float = 1.0, N: int = 21, integrator: str = "bdf2"):
    """Sheet 0.25 m clamped at one corner, released horizontal: total mechanical energy (kinetic + gravity + membrane + bending)."""
    p = ClothParams()
    p.drag = drag
    p.solver.h = h
    p.solver.integrator = integrator
    m = grid_sheet(0.25, 0.25, N, N, origin=(0.0, 0.0, 1.0))
    c = ClothNative(m, p, [], self_contact=False)
    c.set_fixed([0])
    E, K, t = [], [], []
    while c.t < T - 1e-9:
        info = c.step()
        if not info.converged:
            raise RuntimeError("energy: Newton not converged")
        e = c.energies()
        E.append(e["kinetic"] + e["gravity"] + e["membrane"] + e["bending"])
        K.append(e["kinetic"])
        t.append(c.t)
    e0 = float(np.sum(c.m * G * 1.0))            # energy of the start (at rest, flat, unstrained): gravity m g z only
    E = np.array(E)
    return dict(h_ms=1e3 * h, drag=drag, integrator=integrator, E0=e0, E_end=float(E[-1]), lost_J=float(e0 - E[-1]), kinetic_max_J=float(max(K)),
                lost_over_kinetic_max=float((e0 - E[-1]) / max(K)), t=t, E=E.tolist())


def energy():
    res = dict(runs=[])
    for integrator in ("euler", "bdf2"):
        for drag in (False, True):
            for h in ((0.005, 0.0025, 0.00125) if not drag else (0.005,)):
                r = energy_run(h, drag, integrator=integrator)
                print({k: v for k, v in r.items() if k not in ("t", "E")}, flush=True)
                res["runs"].append(r)
    # the gravity energy released by the fall from the start to the hanging rest state: reference for the losses
    p = ClothParams()
    m = grid_sheet(0.25, 0.25, 21, 21)
    mass = m.masses(p.fabric.rho_A)
    res["note"] = "lost_J: start energy minus the total mechanical energy after 1 s (implicit Euler dissipation, plus the air drag when on)"
    res["cloth_mass_kg"] = float(mass.sum())
    _save("energy", res)


# ------------------------------------------------------------------------------------------------ 4. self-contact
def selfcontact(T: float = 2.0):
    """A 0.25 m sheet dropped centred over a vertical rod (radius 1 cm, 0.12 m tall) standing on the table: it drapes around the rod
    and its folds lie on each other. Checked: Newton converged every step, no edge crosses a triangle (independent test) in any saved
    frame, layered fraction at the end."""
    p = ClothParams()
    m = grid_sheet(0.25, 0.25, 21, 21, origin=(-0.125, -0.125, 0.12 + 0.01 + 1.2e-3))
    obst = [box_obstacle([-0.4, -0.4, -0.04], [0.4, 0.4, 0.0]), capsule_obstacle([0, 0, 0.0], [0, 0, 0.12], 0.01, "rod")]
    c = ClothNative(m, p, obst)
    out = dict(frames=[], newton=[], contacts=[])
    t0 = time.perf_counter()
    k = 0
    xs = []
    while c.t < T - 1e-9:
        info = c.step()
        if not info.converged:
            raise RuntimeError(f"selfcontact: Newton not converged at {c.t:.3f} s")
        out["newton"].append(info.newton + 1)
        out["contacts"].append(info.n_contacts)
        if k % 10 == 0:
            xs.append(c.x.copy())
        k += 1
    inter = [edge_triangle_intersections(x, m.tris, m.edges) for x in xs]
    res = dict(T=T, steps=k, frames_checked=len(xs), intersections=int(sum(inter)), newton_mean=float(np.mean(out["newton"])),
               newton_max=int(np.max(out["newton"])), contacts_max=int(np.max(out["contacts"])), layered_fraction_end=layered_fraction(c.x, m.X),
               lowest_node_m=float(c.x[:, 2].min()), wall_s=time.perf_counter() - t0)
    np.save(OUT / "selfcontact_x.npy", c.x)
    _save("selfcontact", res)


# ------------------------------------------------------------------------------------------------ 5. scene studies
def scene():
    runs = {"N31": ["--N", "31"], "N41": ["--N", "41"], "h2.5ms": ["--h", "0.0025"], "tol_tight": ["--tol-v", "1e-5", "--tol-f", "3e-6"]}
    res = {}
    base = HERE / "results" / "handkerchief"
    for name, args in runs.items():
        out = OUT / f"scene_{name}"
        if not (out / "summary.json").exists():
            r = subprocess.run([sys.executable, str(HERE / "cloth.py"), "--out", str(out), "--states"] + args)
            if r.returncode:
                res[name] = dict(failed=True, returncode=r.returncode)
                print(name, "failed", flush=True)
                continue
        res[name] = compare(base, out)
        print(name, res[name], flush=True)
    _save("scene_studies", res)


def compare(a: Path, b: Path) -> dict:
    """Differences of the scene outputs between two runs: pinch force, vertical pad load, centroid path of the cloth, final shape."""
    from src.utils.video_pipeline import StateReader

    ra, rb = StateReader(a / "states"), StateReader(b / "states")
    ta, tb = np.asarray(ra.index["times"]), np.asarray(rb.index["times"])
    Xa, Xb = ra.array("x"), rb.array("x")
    Fa, Fb = ra.array("F"), rb.array("F")
    ca, cb = Xa.mean(axis=1), Xb.mean(axis=1)
    cbi = np.stack([np.interp(ta, tb, cb[:, d]) for d in range(3)], axis=1)
    Fza = -Fa[:, :, 2].sum(axis=1)
    Fzb = np.interp(ta, tb, -Fb[:, :, 2].sum(axis=1))
    Sa, Sb = json.loads((a / "summary.json").read_text()), json.loads((b / "summary.json").read_text())
    return dict(centroid_diff_max_mm=1e3 * float(np.linalg.norm(ca - cbi, axis=1).max()),
                centroid_diff_end_mm=1e3 * float(np.linalg.norm(ca[-1] - cb[-1])),
                pad_vertical_load_rms_diff_N=float(np.sqrt(np.mean((Fza - Fzb) ** 2))),
                final_extent_a_m=(Xa[-1].max(0) - Xa[-1].min(0)).tolist(), final_extent_b_m=(Xb[-1].max(0) - Xb[-1].min(0)).tolist(),
                layered_end=(Sa["layered_fraction_end"], Sb["layered_fraction_end"]),
                edge_strain_max=(Sa["edge_strain_max"], Sb["edge_strain_max"]), newton_mean=(Sa["newton_mean"], Sb["newton_mean"]),
                intersections=(Sa["intersections_found"], Sb["intersections_found"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cantilever", "linear_cantilever", "drape", "energy", "selfcontact", "scene", "all"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = ["cantilever", "linear_cantilever", "energy", "selfcontact", "drape", "scene"] if a.what == "all" else [a.what]
    for w in todo:
        print(f"[validate] {w}", flush=True)
        globals()[w]()


if __name__ == "__main__":
    main()
