#!/usr/bin/env python
"""Validation of the MuJoCo-algorithm cloth solver (src/cloth/mj_reference.py, cpp/cloth_mj) -> results/validation/mj_*.json.

    python examples/m_cloth/validate_mj.py mujoco        # our implementation against MuJoCo 3.16 itself (needs the mujoco package)
    python examples/m_cloth/validate_mj.py pinch         # MuJoCo itself: the 30 N pinch of the measured cotton with its defaults
    python examples/m_cloth/validate_mj.py rail          # MuJoCo itself and ours: creep of the cloth on the rail, cones and meshes
    python examples/m_cloth/validate_mj.py cantilever    # heavy cantilever against the exact elastica (Peirce, ASTM D1388)
    python examples/m_cloth/validate_mj.py drape         # Cusick drape against the measured 47.5 % (clamped, seeds, fold branches)
    python examples/m_cloth/validate_mj.py ipc RUN_DIR [IPC_DIR]   # scene: difference from the converged IPC reference

MuJoCo is used only as a reference here (and in tests/test_cloth_mj_vs_mujoco.py); the simulator does not call it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from src.cloth.check import edge_triangle_intersections  # noqa: E402
from src.cloth.mesh import disc_sheet, grid_sheet  # noqa: E402
from src.cloth.mj_model import model_from_mesh  # noqa: E402
from src.cloth.mj_native import make_mj_cloth  # noqa: E402
from src.cloth.mj_reference import CAPSULE, CYLINDER, ContactSpec, Geom, MJOptions  # noqa: E402
from src.cloth.params import ClothParams  # noqa: E402

OUT = HERE / "results" / "validation"
G = 9.80665


def _save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1, default=float))
    print(json.dumps(data, indent=1, default=float)[:4000], flush=True)


# ------------------------------------------------------------------------------------------------ against MuJoCo
def mujoco_match():
    """Runs the comparisons of tests/test_cloth_mj_vs_mujoco.py and records the numbers."""
    import mujoco

    import importlib
    t = importlib.import_module("tests.test_cloth_mj_vs_mujoco")
    from src.cloth.mj_reference import BOX, SPHERE
    res = {}

    def run(name, xml, geoms_fn, steps, r, synced=False, opt_kw=None):
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        opt = MJOptions(timestep=m.opt.timestep, gravity=tuple(m.opt.gravity), **(opt_kw or {}))
        eng, _ = t._ours(m, d, r, geoms_fn(m, d), opt=opt)
        worst, same_con, same_it, ncon = 0.0, 0, 0, 0
        for k in range(steps):
            if synced:
                mujoco.mj_forward(m, d)
                eng.x, eng.v = d.flexvert_xpos.copy(), d.qvel.reshape(-1, 3).copy()
                eng.qacc_warm = d.qacc_warmstart.copy()
            mujoco.mj_step(m, d)
            info = eng.step()
            worst = max(worst, float(np.abs(t._positions(m, d) - eng.x).max()))
            same_con += info.n_contacts == d.ncon
            same_it += info.newton == d.solver_niter[0]
            ncon = max(ncon, d.ncon)
        res[name] = dict(steps=steps, max_position_difference_m=worst, steps_same_contacts=same_con, steps_same_newton=same_it,
                         max_contacts=ncon, synced_each_step=synced)
        print(name, res[name], flush=True)

    run("hanging_9x9", t._xml(t._flex(9, "0 0 0.3", 0.001, extra='<pin id="0 72"/>')), lambda m, d: [], 200, 0.001)
    run("cantilever_9x9", t._xml(t._flex(9, "0 0 0.3", 0.001, extra='<pin gridrange="0 0 0 8"/>', L=0.05)), lambda m, d: [], 300, 0.001)
    for kind, g in (("sphere", '<geom type="sphere" size="0.06" pos="0.01 0.005 0.1"/>'),
                    ("box", '<geom type="box" size="0.05 0.04 0.03" pos="0.01 0.005 0.13" euler="10 5 20"/>')):
        def geo(m, d):
            gt = {2: SPHERE, 6: BOX}[int(m.geom_type[0])]
            size = (m.geom_size[0][0],) if gt == SPHERE else tuple(m.geom_size[0])
            return [Geom(gt, size, d.geom_xpos[0].copy(), d.geom_xmat[0].reshape(3, 3).copy())]
        run(f"drop_on_{kind}_pyramidal", t._xml(g + t._flex(9, "0 0 0.2", 0.003)), geo, 250, 0.003)
        run(f"drop_on_{kind}_elliptic_impratio10",
            t._xml(g + t._flex(9, "0 0 0.2", 0.003), 'timestep="0.002" iterations="5000" cone="elliptic" impratio="10"'), geo, 250, 0.003,
            opt_kw=dict(cone="elliptic", impratio=10.0))
    _save("mj_vs_mujoco", res)


def mujoco_pinch():
    """MuJoCo 3.16 itself: two 0.1 kg boxes pushed together with 30 N pinch the corner of the hanging 21 x 21 cotton cloth
    (6.5 g, flex radius = half the thickness). With MuJoCo's default solref / solimp the boxes pass through the cloth and it
    falls; the outcome for stiffer settings and a thicker collision shell."""
    import mujoco
    res = []
    for solref, solimp, radius, flag in (("0.02 1", "0.9 0.95 0.001 0.5 2", 0.09e-3, "enable"),
                                         ("0.0001 1", "0.9 0.95 0.001 0.5 2", 0.09e-3, "enable"),
                                         ("0.0001 1", ".95 .99 .0001 0.5 2", 1e-3, "enable"),
                                         ("1e-6 1", "0.9 0.95 0.001 0.5 2", 0.09e-3, "disable")):
        n, L = 21, 0.25
        sp = L / (n - 1)
        pads = "".join(f'<body name="pad{s}" pos="0 {sg * (0.002 + radius + 1e-5)} 0"><joint type="slide" axis="0 1 0"/>'
                       f'<geom type="box" size="0.009 0.002 0.009" mass="0.1" solref="{solref}" solimp="{solimp}" friction="0.5"/></body>'
                       for s, sg in (("L", -1), ("R", 1)))
        xml = (f'<mujoco><option timestep="0.002" iterations="1000" integrator="discrete" gravity="0 0 -9.81"><flag refsafe="{flag}"/>'
               f'</option><worldbody>{pads}<flexcomp name="c" type="grid" count="{n} {n} 1" spacing="{sp} {sp} {sp}" '
               f'pos="{L / 2 - 0.005} 0 {-L / 2 + 0.005}" euler="90 0 0" radius="{radius}" dim="2" mass="{0.1036 * L * L}">'
               f'<elasticity young="2.08e8" poisson="0" thickness="3.5e-5" elastic2d="both"/><contact selfcollide="none" '
               f'solref="{solref}" solimp="{solimp}" friction="0.5"/></flexcomp></worldbody><contact><exclude body1="padL" '
               f'body2="padR"/></contact></mujoco>')
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        gaps, zmax = [], []
        for k in range(500):
            F = 30.0 * min(1.0, d.time / 0.05)
            d.qfrc_applied[0], d.qfrc_applied[1] = F, -F
            mujoco.mj_step(m, d)
            gaps.append(d.xpos[2][1] - d.xpos[1][1] - 0.004)
            zmax.append(float(d.flexvert_xpos[:, 2].max()))
        r = dict(solref=solref, solimp=solimp, flex_radius_mm=1e3 * radius, refsafe=flag,
                 pad_gap_at_0p1s_mm=1e3 * gaps[49], pad_gap_end_mm=1e3 * gaps[-1], cloth_top_end_mm=1e3 * zmax[-1],
                 held=bool(zmax[-1] > -0.01))
        res.append(r)
        print(r, flush=True)
    _save("mj_mujoco_pinch", dict(t_end_s=1.0, cases=res))


def rail_creep(T: float = 1.0):
    """The settled drape on the rail (fold line at 0.14 of 0.25 m): sliding speed of the hanging edges, our solver with the
    scene's parameters, pyramidal (MuJoCo's default) and elliptic cones, three meshes."""
    from src.cloth.scene import ClothScene, SceneSettings
    res = []
    cases = [(N, "default", "pyramidal", 1.0) for N in (21, 41, 61)] + [(N, "default", "elliptic", 10.0) for N in (41, 61, 81)] + \
        [(N, "step", "pyramidal", 1.0) for N in (41,)] + [(N, "step", "elliptic", 10.0) for N in (41, 61, 81)] + \
        [(41, "resolved", "elliptic", 10.0), (41, "hard", "elliptic", 10.0), (41, "pads-rigid", "elliptic", 10.0)]
    for N, mode, cone, imp in cases:
        s = SceneSettings()
        s.N, s.solver, s.h, s.mj_cone, s.mj_impratio, s.mj_contact = N, "mujoco", 1e-3, cone, imp, mode
        sc = ClothScene(s)
        u = sc.mesh.uv[:, 0]
        near = np.abs(u - u.min()) < 1e-9
        z = []
        pen = 0.0
        nit = []
        t0 = time.perf_counter()
        for k in range(int(T / 1e-3)):
            info = sc.cloth.step(1e-3)
            pen = min(pen, info.min_dist)
            nit.append(info.newton)
            if k == 199 or k == int(T / 1e-3) - 1:
                z.append(float(sc.cloth.x[near, 2].mean()))
        r = dict(N=N, contact=mode, cone=cone, impratio=imp, slide_speed_mm_s=1e3 * (z[0] - z[1]) / (T - 0.2),
                 deepest_contact_um=1e6 * pen, newton_mean=float(np.mean(nit)), wall_s=time.perf_counter() - t0)
        res.append(r)
        print(r, flush=True)
        _save("mj_rail_creep", dict(t_s=T, note="sliding speed of the near (longer) hanging edge between 0.2 s and T", runs=res))


# ------------------------------------------------------------------------------------------------ cantilever
def _engine(mesh, pinned=None, geoms=None, drag=True, h=1e-3, radius=0.5e-3, self_collide=False, cone="elliptic", imp=10.0):
    """The scene's MuJoCo parameters ("step" rows: solref timeconst = timestep on the support and self-contact, refsafe off;
    elliptic cone, impratio 10; flex radius 0.5 mm)."""
    p = ClothParams()
    mdl = model_from_mesh(mesh, p, radius=radius)
    opt = MJOptions(timestep=h, refsafe=False, gravity=(0.0, 0.0, -G), cone=cone, impratio=imp)
    e = make_mj_cloth(mdl, geoms or [], opt, ContactSpec(friction=p.contact.mu_self, solref=(h, 1.0)), self_collide,
                      (p.air.rho, p.air.Cd) if drag else None, pinned)
    if hasattr(e, "threads"):
        e.threads = 8
    return e


def _set_gravity(e, g):
    if hasattr(e, "e"):
        o = e.e.opt
        o.set_gravity(0.0, 0.0, g)
        e.e.opt = o
    else:
        e.opt.gravity = (0.0, 0.0, g)


def mj_cantilever_run(l, h_mesh, width=0.05, K=40, hs=0.02, max_steps=20000):
    """Clamp-free cantilever (validate.py: a strip of length 2 l with its centre row pinned), static equilibrium by load
    continuation: gravity ramped over K pseudo-time steps of the discrete integrator (h = hs), then held until at rest (the
    rest state of the discrete step is the exact static equilibrium: a = 0 and v = 0 need f(x) = 0)."""
    n = int(round(l / h_mesh))
    nv = max(int(round(width / h_mesh)) + 1, 3)
    m = grid_sheet(2 * n * h_mesh, width, 2 * n + 1, nv, origin=(-n * h_mesh, 0.0, 0.0))
    e = _engine(m, pinned=np.nonzero(np.abs(m.X[:, 0]) < 1e-12)[0], drag=False, h=hs)
    for k in range(max_steps):
        _set_gravity(e, -G * min(1.0, (k + 1) / K))
        e.step(hs)
        if k > K and np.abs(e.v).max() < 1e-7:
            break
    tip = e.x[np.isclose(m.X[:, 0], m.X[:, 0].max())].mean(axis=0)
    return dict(l_mm=1e3 * l, h_mm=1e3 * h_mesh, nodes=m.n, chord_angle_deg=float(np.degrees(np.arctan2(-tip[2], tip[0]))),
                steps=k + 1)


def cantilever():
    from validate import elastica, peirce_c
    p = ClothParams()
    c = p.fabric.bending_length(G)
    res = dict(bending_length_mm=1e3 * c, cases=[])
    for name, l, divs in (("Peirce, l = 2c", 2.0 * c, (4, 8)), ("scene scale, l = 25 mm", 0.025, (2, 4, 6, 8))):
        ex = elastica(l, c)
        case = dict(name=name, overhang_mm=1e3 * l, exact_chord_angle_deg=ex[2], runs=[])
        for dv in divs:
            r = mj_cantilever_run(l, l / dv)
            r["error_deg"] = r["chord_angle_deg"] - ex[2]
            r["peirce_c_mm"] = 1e3 * peirce_c(l, r["chord_angle_deg"]) if 0 < r["chord_angle_deg"] < 89 else None
            case["runs"].append(r)
            print(name, r, flush=True)
        res["cases"].append(case)
        _save("mj_cantilever", res)


# ------------------------------------------------------------------------------------------------ drape
def drape_run(h_mesh, t_end=5.0, R=0.15, Rd=0.09, re=1e-3, radius=0.5e-3, clamp=True, perturb="modes", seed=0, threads=8):
    """Cusick drape (BS 5058 / ISO 9073-9 geometry): a 30 cm disc of the fabric settles on an 18 cm support disc (a cylinder whose
    top edge is rounded by ``re`` with a ring of capsules, as the rounded prism of the IPC test), air drag on, the discrete
    integrator; drape coefficient from the projected area (shadow, the part on the support included).
    ``clamp``: the upper disc of the tester (same diameter) on the specimen (the standard clamps the specimen between two discs;
    without it the folds lift the cloth off the support rim). ``perturb``: the symmetry-breaking initial vertical velocity of
    the overhang, 1 mm/s rms: "modes" (angular modes 1 to 16 with random amplitudes and phases, the same field on every mesh),
    "mode:N" (cos N theta, 3 mm/s: selects the N-node branch) or "nodes" (white noise per node, the first version: not the same
    perturbation on different meshes). Returns the result, the final positions and the mesh."""
    from validate import projected_area
    m = disc_sheet(R, h_mesh)
    m.X[:, 2] = radius + 2e-4
    rigid = ContactSpec(friction=ClothParams().contact.mu_table, priority=1, solref=(1e-3, 1.0))
    geoms = [Geom(CYLINDER, (Rd - re, 0.005), np.array([0.0, 0.0, -0.005]), np.eye(3), rigid, name="disc_top"),
             Geom(CYLINDER, (Rd, 0.005), np.array([0.0, 0.0, -re - 0.005]), np.eye(3), rigid, name="disc_side")]
    nseg = 96
    for k in range(nseg):
        a0, a1 = 2 * np.pi * k / nseg, 2 * np.pi * (k + 1) / nseg
        p0 = (Rd - re) * np.array([np.cos(a0), np.sin(a0), 0.0])
        p1 = (Rd - re) * np.array([np.cos(a1), np.sin(a1), 0.0])
        ax = p1 - p0
        L = np.linalg.norm(ax)
        zax = ax / L
        xax = np.cross([0.0, 0.0, 1.0], zax)
        xax /= np.linalg.norm(xax)
        Rm = np.column_stack([xax, np.cross(zax, xax), zax])
        geoms.append(Geom(CAPSULE, (re, 0.5 * L), 0.5 * (p0 + p1) + np.array([0.0, 0.0, -re]), Rm, rigid, name=f"rim{k}"))
    if clamp:
        geoms.append(Geom(CYLINDER, (Rd, 0.005), np.array([0.0, 0.0, m.X[0, 2] + radius + 0.005]), np.eye(3), rigid, name="clamp"))
    e = _engine(m, geoms=geoms, self_collide=True)
    if hasattr(e, "threads"):
        e.threads = threads
    e.x = m.X.copy()
    rng = np.random.default_rng(seed)
    r = np.hypot(m.X[:, 0], m.X[:, 1])
    th = np.arctan2(m.X[:, 1], m.X[:, 0])
    w = np.clip((r - Rd) / (R - Rd), 0.0, 1.0)
    if perturb == "nodes":
        e.v = np.c_[np.zeros((m.n, 2)), 1e-3 * rng.normal(size=m.n)]
    elif perturb == "modes":
        ks = np.arange(1, 17)
        amp, ph = rng.normal(size=len(ks)), rng.uniform(0, 2 * np.pi, len(ks))
        f = sum(a * np.cos(k * th + p) for a, k, p in zip(amp, ks, ph)) / np.sqrt(0.5 * np.sum(amp ** 2))
        e.v = np.c_[np.zeros((m.n, 2)), 1e-3 * f * w]
    elif perturb.startswith("mode:"):
        e.v = np.c_[np.zeros((m.n, 2)), 3e-3 * np.cos(int(perturb[5:]) * th) * w]
    else:
        raise ValueError(perturb)
    mass = m.masses(ClothParams().fabric.rho_A)
    t0 = time.perf_counter()
    nit, hist = [], []
    while e.t < t_end - 1e-9:
        info = e.step(1e-3)
        nit.append(info.newton)
        if len(nit) % 100 == 0:
            A = projected_area(e.x, m.tris, 1e-3)
            hist.append((e.t, 0.5 * float(np.sum(mass[:, None] * e.v ** 2)), float(np.abs(e.v).max()),
                         (A - np.pi * Rd ** 2) / (np.pi * R ** 2 - np.pi * Rd ** 2)))
        if len(nit) % 500 == 0:
            print(f"  drape h {1e3 * h_mesh:.2f} mm t {e.t:.2f} s newton {np.mean(nit[-500:]):.1f} |v|max {np.abs(e.v).max():.3f} "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
    x = e.x
    A = projected_area(x, m.tris)
    dc = (A - np.pi * Rd ** 2) / (np.pi * R ** 2 - np.pi * Rd ** 2)
    ring = m.boundary_nodes()
    o = np.argsort(np.arctan2(x[ring, 1], x[ring, 0]))
    rr = np.hypot(x[ring, 0], x[ring, 1])[o]
    k = max(1, int(round(0.015 / h_mesh)))
    rs = np.convolve(np.r_[rr[-k:], rr, rr[:k]], np.ones(2 * k + 1) / (2 * k + 1), "valid")
    nodes = int(np.sum((rs > np.roll(rs, 1)) & (rs > np.roll(rs, -1)) & (rs > rs.mean())))
    Ug = float(np.sum(mass * G * x[:, 2]))
    Um, Ub = e.membrane_energy(), e.bending_energy()
    return dict(h_mm=1e3 * h_mesh, nodes=m.n, t_end=t_end, clamp=clamp, perturb=perturb, seed=seed, drape_coefficient=dc,
                fold_nodes=nodes, hem_radius_mm=(1e3 * rr.min(), 1e3 * rr.max()), v_max_end=float(np.abs(e.v).max()),
                kinetic_energy_end=hist[-1][1], potential_energy=dict(gravity=Ug, membrane=Um, bending=Ub, total=Ug + Um + Ub),
                history=hist, newton_mean=float(np.mean(nit)), intersections=edge_triangle_intersections(x, m.tris, m.edges),
                deepest_contact_um=1e6 * info.min_dist, wall_s=time.perf_counter() - t0), x, m


DRAPE_CASES = [(h, "modes", s) for h in (0.0125, 0.00625) for s in (0, 1, 2)] + [(0.003125, "modes", 0), (0.0020833333, "modes", 0)] \
    + [(h, f"mode:{N}", 0) for h in (0.0125, 0.00625) for N in (5, 6, 7, 8, 9, 10, 11)] + [(0.003125, "mode:6", 0), (0.003125, "mode:9", 0)]


def drape(cases=None):
    """The Cusick drape study (research.md 17.1): the standard's clamp, mesh-independent perturbations, several seeds and
    seeded fold-node branches per mesh. -> results/validation/mj_drape.json (the first, unclamped study with per-node noise is
    kept as mj_drape.json.bak_2026-11-22fix)."""
    f = OUT / "mj_drape.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if "cases" not in res:
        res = dict(reference=dict(drape_coefficient=0.475, source="Ozdil et al. 2014, Tekstil ve Konfeksiyon 24(2), Fig. 5, fabric 3 "
                                  "(Ne 50/1, twist 4.0, 56 x 31 plain); drape meter, specimen and disc radii and areal density not stated"),
                   cases=[])
    for h, pert, seed in (cases or DRAPE_CASES):
        r, x, m = drape_run(h, perturb=pert, seed=seed)
        res["cases"] = [c for c in res["cases"] if not (abs(c["h_mm"] - r["h_mm"]) < 1e-6 and c["perturb"] == pert and c["seed"] == seed)]
        res["cases"].append(r)
        np.save(OUT / f"mj_drape_x_{int(round(h * 1e6))}_{pert.replace(':', '')}_{seed}.npy", x)
        print({k: v for k, v in r.items() if k != "history"}, flush=True)
        _save("mj_drape", res)


# ------------------------------------------------------------------------------------------------ against the IPC reference
def ipc_compare(run: Path, ipc: Path):
    """Node positions of the MuJoCo-algorithm scene against the converged IPC / Newton scene (same mesh, or the common nodes
    every 12.5 mm), per phase window: mean and largest distance; pad load; layering at the end."""
    from src.utils.video_pipeline import StateReader
    ra, rb = StateReader(run / "states"), StateReader(ipc / "states")
    ta, tb = np.asarray(ra.index["times"]), np.asarray(rb.index["times"])
    Xa, Xb = ra.array("x"), rb.array("x")
    Na, Nb = int(round(np.sqrt(Xa.shape[1]))), int(round(np.sqrt(Xb.shape[1])))
    g = np.gcd(Na - 1, Nb - 1)
    ia = np.arange(Na * Na).reshape(Na, Na)[::(Na - 1) // g, ::(Na - 1) // g].ravel()
    ib = np.arange(Nb * Nb).reshape(Nb, Nb)[::(Nb - 1) // g, ::(Nb - 1) // g].ravel()
    phases = [("hanging, approach (0 to 3.4 s)", 0.0, 3.4), ("close and hold (3.4 to 5.3 s)", 3.4, 5.3), ("lift (5.3 to 7.5 s)", 5.3, 7.5),
              ("carry (7.5 to 8.7 s)", 7.5, 8.7), ("lay out and fold (8.7 to 12.6 s)", 8.7, 12.6), ("release, retreat (12.6 to 14.5 s)", 12.6, 14.5)]
    out = dict(run=str(run), ipc=str(ipc), common_nodes=int(len(ia)), windows=[])
    Fa, Fb = ra.array("F"), rb.array("F")
    for name, t0, t1 in phases:
        ka = np.nonzero((ta >= t0) & (ta < t1))[0]
        kb = np.searchsorted(tb, ta[ka]).clip(0, len(tb) - 1)
        d = np.linalg.norm(Xa[ka][:, ia] - Xb[kb][:, ib], axis=2)
        Fza, Fzb = -Fa[ka][:, :, 2].sum(axis=1), -Fb[kb][:, :, 2].sum(axis=1)
        out["windows"].append(dict(window=name, node_distance_mean_mm=1e3 * float(d.mean()), node_distance_max_mm=1e3 * float(d.max()),
                                   pad_vertical_load_mean_N=(float(Fza.mean()), float(Fzb.mean())),
                                   pinch_mean_N=(float(np.abs(Fa[ka][:, :, 0]).mean()), float(np.abs(Fb[kb][:, :, 0]).mean()))))
    _save("mj_vs_ipc_scene", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["mujoco", "pinch", "rail", "cantilever", "drape", "ipc"])
    ap.add_argument("run", nargs="?", default=str(HERE / "results" / "handkerchief"))
    ap.add_argument("ipc", nargs="?", default=str(HERE / "results" / "validation" / "scene_N41"))
    a = ap.parse_args(argv)
    if a.what == "mujoco":
        mujoco_match()
    elif a.what == "pinch":
        mujoco_pinch()
    elif a.what == "rail":
        rail_creep()
    elif a.what == "cantilever":
        cantilever()
    elif a.what == "drape":
        drape()
    else:
        ipc_compare(Path(a.run), Path(a.ipc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
