#!/usr/bin/env python
"""Graded mesh of the Panda can scenarios (README "2026-11-21, graded mesh (and subcycling bound)").

    python examples/d_can_crush/mesh_grading.py zone                      # zone maps (row x angle) from the nonlinear_zone outputs
    python examples/d_can_crush/mesh_grading.py mesh                      # element counts and quality of the graded meshes
    python examples/d_can_crush/mesh_grading.py run --scenario upright --grading upright_2x2 --tag g2x2_1
    python examples/d_can_crush/mesh_grading.py compare --scenario upright --tags ref_1,ref_2,g2x2_1
    python examples/d_can_crush/mesh_grading.py cost                      # step cost of meshes and the subcycling bound (idle, lock)
    python examples/d_can_crush/mesh_grading.py time --cases upright_ref,upright_2x2 --repeat 3   # idle timing (lock, gate)

``run``: the unchanged scenario (``can_crush.Sim``, default settings, Warp) with an optional ``--grading``; after every control chunk
a hook reads the energies (outside the timed engine steps), so the energy balance and kinetic / internal ratio over the whole run
are recorded (``energy.npz``). Validation runs only; the timed runs are plain ``can_crush.py --no-states`` subprocesses (``time``).
``time`` and ``cost`` hold the machine lock ``results/MACHINE_LOCK`` and wait for the idle gate of
``scripts/robot/time_coupling.py`` (1 min load < 0.5, GPU 0 %, no GPU compute process, no other process above 20 % CPU) before
every measurement, as ``results/timing_1116r/time_1116r.py`` does; a sampler records the load during each timed run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "scripts" / "robot"))

OUT = HERE / "results" / "mesh_grading_2026-11-21"
ZONE_OLD = HERE / "results" / "speed_2026-11-12"
LOCK = ROOT / "results" / "MACHINE_LOCK"
PY = sys.executable
MM = 1e-3
NC = 208


# ----------------------------------------------------------------------------------------------- zone maps
def zone_file(scn):
    for d in (OUT, ZONE_OLD):
        f = d / f"nonlinear_zone_{scn}.npz"
        if f.exists():
            return f
    return None


def cmd_zone(a):
    import can_model as cm

    rows, t_seg, m_seg = cm.profile(1.0 * MM, 10.0 * MM)
    seg = 0.5 * (rows[1:] + rows[:-1])
    region = np.array(["dome"] * 16 + ["foot"] * 15 + ["wall"] * 94 + ["taper"] * 19 + ["neck"] * 1 + ["lid"] * 16)
    # region of each element row from the profile (rows 0-15 dome, 16-30 foot, 31-124 straight wall, 125-143 taper, 144 neck, 145-160 lid)
    res = {}
    for scn in ("upright", "dent", "side", "dent_poke"):
        f = zone_file(scn)
        if f is None:
            continue
        d = np.load(f)
        M = {k: np.isfinite(d[f"first_{k}"]).reshape(161, NC) for k in ("plastic", "rot_0.05", "rot_0.10", "defl_1t", "defl_1mm")}
        union = M["plastic"] | M["rot_0.10"] | M["defl_1t"]
        fold = M["plastic"] | M["rot_0.10"]          # yields or folds (rotation > 0.1 rad), deflection alone not counted
        # elastic and nearly linear: never plastic, rotation below 0.05 rad, normal deflection below 1 mm
        lin = ~(M["plastic"] | M["rot_0.05"] | M["defl_1mm"])
        sec = 26                                         # sectors of 8 columns (13.8 degrees)
        r = dict(source=str(f.relative_to(HERE)), fractions={k: float(v.mean()) for k, v in M.items()},
                 union_plastic_rot010_defl1t=float(union.mean()), plastic_or_rot010=float(fold.mean()),
                 elastic_rot005_defl1mm_free=float(lin.mean()))
        # per region fractions
        r["by_region"] = {}
        for reg in ("dome", "foot", "wall", "taper", "neck", "lid"):
            s = region == reg
            r["by_region"][reg] = dict(rows=int(s.sum()), plastic=float(M["plastic"][s].mean()), plastic_or_rot010=float(fold[s].mean()),
                                       union=float(union[s].mean()), elastic_linear=float(lin[s].mean()))
        # rows whose whole circumference stays elastic and nearly linear / never plastic
        r["rows_never_plastic"] = [int(k) for k in range(161) if not M["plastic"][k].any()]
        r["rows_elastic_linear_whole_ring"] = [int(k) for k in range(161) if lin[k].all()]
        # columns (angles) of the straight wall that never yield in any wall row
        wall = region == "wall"
        col_plastic = M["plastic"][wall].any(0)
        col_fold = fold[wall].any(0)
        r["wall_columns_never_plastic_fraction"] = float((~col_plastic).mean())
        r["wall_columns_never_plastic_or_rot010_fraction"] = float((~col_fold).mean())
        maps = {}
        for k, A in (("plastic", M["plastic"]), ("plastic_or_rot010", fold), ("union", union), ("elastic_linear", lin)):
            lines = []
            for k0 in range(0, 161, 5):
                b = A[k0:k0 + 5].reshape(A[k0:k0 + 5].shape[0], sec, NC // sec).mean((0, 2))
                lines.append(f"{k0:3d} " + "".join(str(min(9, int(v * 10))) if v > 0 else "." for v in b))
            maps[k] = lines
        r["maps_rows5_x_sectors26_tenths"] = maps
        res[scn] = r
        print(f"== {scn} ({r['source']}): plastic {r['fractions']['plastic']:.3f}, plastic or rot>0.1 {r['plastic_or_rot010']:.3f}, "
              f"union {r['union_plastic_rot010_defl1t']:.3f}, elastic & linear (no yield, rot<0.05, defl<1 mm) {r['elastic_rot005_defl1mm_free']:.3f}")
        for reg, v in r["by_region"].items():
            print(f"   {reg:6s} rows {v['rows']:3d}  plastic {v['plastic']:.2f}  plastic|rot {v['plastic_or_rot010']:.2f}  union {v['union']:.2f}  "
                  f"elastic-linear {v['elastic_linear']:.2f}")
        print(f"   wall columns never plastic: {r['wall_columns_never_plastic_fraction']:.2f}; never plastic or rotated: "
              f"{r['wall_columns_never_plastic_or_rot010_fraction']:.2f}; whole rings elastic-linear: {len(r['rows_elastic_linear_whole_ring'])}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "zone_maps.json").write_text(json.dumps(res, indent=1))
    print(f"-> {OUT / 'zone_maps.json'}")


# ----------------------------------------------------------------------------------------------- meshes
def cmd_mesh(a):
    import can_model as cm
    import crush_run as cr

    res = {}
    specs = [None] + list(cm.GRADING_PRESETS) + (a.extra.split(";") if a.extra else [])
    for spec in specs:
        kw = {} if spec is None else dict(grading=spec)
        m, _ = cr.build_can_model(1 * MM, 1 * MM, 1.0, 1.5e-7, 0.1, "random", 1, 0.2, 0.2, (0.02, 0.05, 0.05), foot_height=10 * MM, **kw)
        Q = cm.mesh_quality(m.x0, m.quads)
        kind = m.grading["elem_kind"] if spec is not None else np.zeros(m.n_elem, np.int8)
        r = dict(elements=int(m.n_elem), nodes=int(m.n_nodes), dt=float(m.dt), mass_added_fraction=float(m.mass_added_fraction),
                 mass_g=float(m.mass.sum() * 1e3), contact_skin_m=float(m.contact_skin), kinds={})
        for k, nm in ((0, "fine 1 x 1"), (1, "coarse band"), (2, "transition")):
            s = kind == k
            if s.any():
                r["kinds"][nm] = dict(n=int(s.sum()), edge_ratio_max=float(Q["edge_ratio"][s].max()), angle_min=float(Q["angle_min"][s].min()),
                                      angle_max=float(Q["angle_max"][s].max()), warp_deg_max=float(Q["warp_deg"][s].max()),
                                      size_jump_max=float(Q["size_jump"][s].max()), edge_max_mm=float(Q["edge_len_max"][s].max() / MM),
                                      mass_scale_mean=float(m.elem_scale[s].mean()))
        r["nonmanifold_edges"], r["free_edges"] = Q["nonmanifold_edges"], Q["free_edges"]
        res[str(spec)] = r
        print(json.dumps({str(spec): r}, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meshes.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- validation run
def cmd_run(a):
    import can_crush as cc

    o = dict(cc.DEFAULTS)
    o["backend"] = "warp"
    o["mesh_grading"] = a.grading
    d = OUT / "runs" / f"{a.scenario}_{a.tag}"
    d.mkdir(parents=True, exist_ok=True)
    from src.utils import machine_state as ms

    m0 = ms.snapshot()
    g0 = cc.gpu_state()
    t0 = time.perf_counter()
    sim = cc.make_sim(a.scenario, o)
    E = {k: [] for k in ("t", "phase", "s", "kinetic", "internal", "hourglass", "plastic", "damping", "contact_dissipation", "contact_potential", "external")}

    def hook(sim_, eng, T, name, s):
        en = eng.energies()
        E["t"].append(sim_.world.t)
        E["phase"].append(len(sim_.phases) - 1)
        E["s"].append(s)
        for k in list(E)[3:]:
            E[k].append(en[k])

    sim.hook = hook
    for _ in sim.gen:
        pass
    S = cc.summarize(sim, time.perf_counter() - t0, g0, cc.gpu_state())
    ms.save(d, m0, ms.snapshot())
    En = {k: np.array(v) for k, v in E.items()}
    sinks = En["kinetic"] + En["internal"] + En["hourglass"] + En["damping"] + En["contact_dissipation"] + En["contact_potential"]
    err = (En["external"] - sinks) / np.maximum(np.maximum(np.abs(En["external"]), np.abs(sinks)), 1e-30)
    big = En["external"] > 0.05 * En["external"].max()
    S["energy"] = dict(balance_error_end=float(err[-1]), balance_error_max_abs=float(np.abs(err[big]).max()), external_end_J=float(En["external"][-1]),
                       internal_end_J=float(En["internal"][-1]), plastic_end_J=float(En["plastic"][-1]), hourglass_end_J=float(En["hourglass"][-1]),
                       kinetic_max_J=float(En["kinetic"].max()), internal_max_J=float(En["internal"].max()),
                       hourglass_over_internal_end=float(En["hourglass"][-1] / max(En["internal"][-1], 1e-30)))
    np.savez_compressed(d / "energy.npz", **En, balance_error=err)
    np.savez(d / "log.npz", **{k: np.array(v) for k, v in sim.log.items()})
    (d / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    print(f"[{a.scenario} {a.tag}] elements {S['elements']}, steps {S['steps']}, max force {S['max_force_N']:.2f} N, energy balance end {err[-1]:.2e} "
          f"(max {S['energy']['balance_error_max_abs']:.2e}), -> {d}", flush=True)


# ----------------------------------------------------------------------------------------------- comparison
GRID = {"dent": [5, 10, 15, 20, 25, 30], "dent_poke": [3, 6, 10, 14], "side": [5, 10, 20, 30, 38, 45], "upright": [1.0, 1.5, 2.0, 2.5, 2.8]}


def load_run(scn, tag):
    d = OUT / "runs" / f"{scn}_{tag}"
    if not (d / "summary.json").exists():
        d = Path(tag)
    return json.loads((d / "summary.json").read_text()), dict(np.load(d / "log.npz"))


def F_at(L, ph, smm):
    sel = L["phase"] == ph
    s_ = L["s"][sel] * 1e3
    F = L["F"][sel]
    i = int(np.argmax(s_))
    return float(np.interp(smm, s_[: i + 1], F[: i + 1])) if smm <= s_[i] else None


def run_row(scn, S, L):
    p = S["phases"][0]
    r = dict(elements=S["elements"], steps=S["steps"], us_per_step=S["wall_physics_s"] / S["steps"] * 1e6, rtf_robot=S["rtf_robot_time"],
             Fmax=p["Fmax_N"], travel_at_max=p["travel_at_max_mm"], kin_int=p["kin_over_int_max"], outcome=p["outcome"],
             F_at={str(g): F_at(L, 0, g) for g in GRID[scn]})
    ld, fn = p.get("loaded", {}), p["final"]
    if scn == "dent":
        r.update(loaded=[ld.get("inward_max_mid_plus_mm"), ld.get("inward_max_mid_minus_mm")], final=[fn["inward_max_mid_plus_mm"], fn["inward_max_mid_minus_mm"]],
                 shortening_loaded=-ld.get("height_change_mm", 0.0), shortening_final=-fn["height_change_mm"])
    elif scn == "upright":
        r.update(loaded=[ld.get("lid_dish_max_mm")], final=[fn["lid_dish_max_mm"]], shortening_loaded=-ld.get("height_change_mm", 0.0),
                 shortening_final=-fn["height_change_mm"])
    else:
        r.update(loaded=[ld.get("inward_max_mid_mm")], final=[fn["inward_max_mid_mm"]], shortening_loaded=-ld.get("height_change_mm", 0.0),
                 shortening_final=-fn["height_change_mm"])
    if len(S["phases"]) > 1:
        r["Fmax_phase2"] = S["phases"][1]["Fmax_N"]
        r["final_phase2"] = S["phases"][1]["final"].get("height_change_mm")
    if "energy" in S:
        r.update(balance_end=S["energy"]["balance_error_end"], balance_max=S["energy"]["balance_error_max_abs"], hg_int=S["energy"]["hourglass_over_internal_end"],
                 internal_end=S["energy"]["internal_end_J"], plastic_end=S["energy"]["plastic_end_J"], kinetic_max=S["energy"]["kinetic_max_J"])
    return r


def cmd_compare(a):
    tags = a.tags.split(",")
    res = {}
    for t in tags:
        S, L = load_run(a.scenario, t)
        res[t] = run_row(a.scenario, S, L)
    keys = ["elements", "steps", "Fmax", "travel_at_max", "kin_int", "loaded", "final", "shortening_loaded", "shortening_final", "balance_end", "balance_max", "hg_int",
            "internal_end", "plastic_end", "Fmax_phase2"]
    print(f"{'tag':14s} " + " ".join(f"{k:>14s}" for k in keys) + "  F at " + ",".join(str(g) for g in GRID[a.scenario]))
    for t, r in res.items():
        def f(v):
            if v is None:
                return "-"
            if isinstance(v, list):
                return "/".join(f"{x:.3f}" if x is not None else "-" for x in v)
            if isinstance(v, float):
                return f"{v:.4g}"
            return str(v)
        print(f"{t:14s} " + " ".join(f"{f(r.get(k)):>14s}" for k in keys) + "  " + ", ".join("-" if v is None else f"{v:.2f}" for v in r["F_at"].values()))
    out = OUT / f"compare_{a.scenario}{('_' + a.name) if a.name else ''}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"-> {out}")


# ----------------------------------------------------------------------------------------------- machine lock and idle gate
def lock_holder():
    try:
        pid = int(LOCK.read_text().split()[0])
    except Exception:
        return None
    try:
        os.kill(pid, 0)
        return pid
    except ProcessLookupError:
        return None
    except PermissionError:
        return pid


def acquire(what: str, max_wait: float = 6 * 3600.0):
    from time_coupling import wait_idle

    t0 = time.time()
    while time.time() - t0 < max_wait:
        if lock_holder() is not None:
            time.sleep(15.0)
            continue
        before = wait_idle(max(60.0, max_wait - (time.time() - t0)))
        if before is None:
            return None
        if lock_holder() is not None:
            continue
        try:
            if LOCK.exists():
                LOCK.unlink()
            fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as f:
            f.write(f"{os.getpid()} mesh grading {what} (Robotics_simulator examples/d_can_crush/results/mesh_grading_2026-11-21) {time.ctime()}\n")
        return before
    return None


def release():
    try:
        if LOCK.exists() and LOCK.read_text().split()[0] == str(os.getpid()):
            LOCK.unlink()
    except Exception:
        pass


# ----------------------------------------------------------------------------------------------- timing of whole scenarios
CASES = {
    "upright_ref": ["--scenario", "upright"],
    "upright_1x2": ["--scenario", "upright", "--mesh-grading", "upright_1x2"],
    "upright_2x2": ["--scenario", "upright", "--mesh-grading", "upright_2x2"],
    "upright_2x2_taper": ["--scenario", "upright", "--mesh-grading", "upright_2x2_taper"],
    "upright_2x2_foot_taper": ["--scenario", "upright", "--mesh-grading", "upright_2x2_foot_taper"],
    "dent_ref": ["--scenario", "dent"],
}


def cmd_time(a):
    from time_coupling import busy_processes, machine

    names = a.cases.split(",")
    out = OUT / "timing"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "progress.jsonl"
    plan = [(n, k) for k in range(a.repeat) for n in names]       # interleaved: ref and graded back to back
    try:
        for name, k in plan:
            d = out / f"{name}_{k}"
            if (d / "machine.json").exists():
                continue
            before = acquire(f"timing {name}")
            if before is None:
                print("machine not idle within 6 h: not measured", flush=True)
                return
            d.mkdir(parents=True, exist_ok=True)
            stop = threading.Event()
            samples, child = [], {}

            def sampler():
                while not stop.wait(5.0):
                    mm = machine()
                    pid = child.get("pid")
                    mm["busy_other"] = [b for b in busy_processes() if pid is None or b.split()[0] != str(pid)]
                    samples.append(mm)

            th = threading.Thread(target=sampler, daemon=True)
            try:
                args = [PY, str(HERE / "can_crush.py")] + CASES[name] + ["--no-states", "--out", str(d)]
                th.start()
                p = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                child["pid"] = p.pid
                so, se = p.communicate()
                after = machine()
            finally:
                stop.set()
                release()
            th.join(timeout=30)
            (d / "run.log").write_text(" ".join(args) + "\n" + so[-40000:] + "\n" + se[-40000:])
            (d / "monitor.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
            (d / "machine.json").write_text(json.dumps({"before": before, "after": after, "exit": p.returncode, "argv": args}, indent=1))
            S = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
            loads = [s["load"][0] for s in samples]
            rec = dict(case=name, run=k, exit=p.returncode, load_before=before["load"][0], load_after=after["load"][0],
                       load_during_max=max(loads) if loads else None, gpu_procs_during_max=max([s["gpu_procs"] for s in samples] or [0]),
                       busy_other_samples=sum(1 for s in samples if s["busy_other"]), samples=len(samples),
                       elements=S.get("elements"), steps=S.get("steps"), wall_physics_s=S.get("wall_physics_s"),
                       us_per_step=(S["wall_physics_s"] / S["steps"] * 1e6) if S else None, rtf_robot=S.get("rtf_robot_time"),
                       max_force=S.get("max_force_N"), t=time.ctime())
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
    finally:
        release()


# ----------------------------------------------------------------------------------------------- step cost and subcycling bound
def _model(spec=None, rows_keep=None):
    """Can model of the scenarios (default mesh or graded), the table plane and 5 hand bodies away from the can (patch_cost.py)."""
    import crush_run as cr
    from src.shell import Body, Plane, ShellModel

    kw = {} if spec is None else dict(grading=spec)
    m, _ = cr.build_can_model(1 * MM, 1 * MM, 1.0, 1.5e-7, 0.1, "random", 1, 0.2, 0.2, (0.02, 0.05, 0.05), foot_height=10 * MM, **kw)
    if rows_keep is not None:      # element subset (fine elements of a graded mesh): same element data, nodes renumbered
        sel = rows_keep
        qs = m.quads[sel]
        used = np.unique(qs)
        ren = -np.ones(m.n_nodes, np.int64)
        ren[used] = np.arange(len(used))
        m2 = ShellModel.build(m.x0[used], ren[qs], m.thick[sel], cr.can_materials(), mat_ids=m.mat[sel], nip=5, target_dt=1.5e-7, eps_t=0.02,
                              eps_w=0.05, eps_r=0.05, self_contact=True, contact_friction=0.2, contact_skin=m.contact_skin)
        m = m2
    x = m.x0
    m.planes = [Plane(np.array([0.0, 0.0, x[:, 2].min() - 1e-3]), np.array([0.0, 0.0, 1.0]), np.zeros(3), 0.3)]
    m.bodies = [Body(center=np.array([0.2 + 0.05 * k, 0.0, 0.06]), R=np.eye(3), half=np.array([0.01, 0.01, 0.01]), radius=0.001, friction=0.5)
                for k in range(5)]
    return m


def _time_engine(m, n, reps):
    from src.shell.warp_engine import WarpEngine

    e = WarpEngine(m)
    e.step(1000)
    e.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        e.step(n)
        e.synchronize()
        ts.append((time.perf_counter() - t0) / n * 1e6)
    return ts, e


def cmd_cost(a):
    from time_coupling import machine

    specs = [None] + a.specs.split(",") if a.specs else [None, "upright_1x2", "upright_2x2"]
    res = dict(cases=[])
    before = acquire("step cost")
    if before is None:
        print("machine not idle: not measured")
        return
    try:
        res["machine_before"] = before
        for spec in specs:
            m = _model(spec)
            ts, e = _time_engine(m, a.n, a.reps)
            c = dict(spec=str(spec), elements=int(m.n_elem), nodes=int(m.n_nodes), dt=float(m.dt), us_per_step=ts, us_median=float(np.median(ts)),
                     pairs=int(e.n_pairs))
            del e
            if spec is not None:
                # subcycling bound: a step that updates only the fine elements (and their nodes): the fine part of the mesh as its own model
                import can_model  # noqa: F401
                kind = m.grading["elem_kind"]
                fine = np.where(kind != 1)[0]           # fine and transition elements (dt of the 1 mm size); coarse band elements: kind 1
                mf = _model(spec, rows_keep=fine)
                tf, ef = _time_engine(mf, a.n, a.reps)
                c.update(fine_elements=int(mf.n_elem), fine_nodes=int(mf.n_nodes), fine_us_per_step=tf, fine_us_median=float(np.median(tf)))
                full, fn = c["us_median"], c["fine_us_median"]
                c["subcycle_bound_saving_fraction"] = float((full - fn) / (2.0 * full))    # alternate steps at the fine-only cost
                del ef
            res["cases"].append(c)
            print(json.dumps(c), flush=True)
        res["machine_after"] = machine()
    finally:
        release()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (a.name or "step_cost.json")).write_text(json.dumps(res, indent=1, default=float))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("zone")
    q = sp.add_parser("mesh")
    q.add_argument("--extra", default=None, help="further grading specs, separated by ';'")
    q = sp.add_parser("run")
    q.add_argument("--scenario", required=True)
    q.add_argument("--grading", default=None)
    q.add_argument("--tag", required=True)
    q = sp.add_parser("compare")
    q.add_argument("--scenario", required=True)
    q.add_argument("--tags", required=True)
    q.add_argument("--name", default="")
    q = sp.add_parser("time")
    q.add_argument("--cases", required=True)
    q.add_argument("--repeat", type=int, default=3)
    q = sp.add_parser("cost")
    q.add_argument("--specs", default=None)
    q.add_argument("--n", type=int, default=20000)
    q.add_argument("--reps", type=int, default=5)
    q.add_argument("--name", default=None)
    a = p.parse_args()
    {"zone": cmd_zone, "mesh": cmd_mesh, "run": cmd_run, "compare": cmd_compare, "time": cmd_time, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    main()
