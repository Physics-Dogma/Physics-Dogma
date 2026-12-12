#!/usr/bin/env python
"""Cost of the ROM control step of the self-verifying dynamic ROM, split into basis size and recording for the check.

1. ``basis``: the pure ROM (no check) runs the scene once and keeps, every ``--every`` steps of the contact phases
   (squeeze, lift, hold, release), the start state of a step and the pad targets of it and of the ``--run`` following
   steps. Then, with the offline basis and with the offline basis plus the first k online directions of an adaptive
   run (``--online``, the ``online`` array saved by validate_async.py), for several k: from the same physical state
   (the online directions are M-orthogonal to the offline basis, so the reduced state is padded with zeros) one step
   is taken untimed (it relaxes the new directions: the state comes from the offline-basis run and is not in
   equilibrium in the enriched basis), then the next ``--run`` steps are timed (native step) with their Newton
   iterations. Per state the median of ``--reps`` repeats of that sequence.
2. ``record``: on the same states, with the largest basis: the start-state snapshot of the check record
   (``AdaptiveDynamicROM._start_state``), the one-substep record, and the Python re-run with recorded substeps
   (what the self-verifying step does after a native step that took several substeps).

    python scripts/mechanics/profile_rom_step.py --shape cylinder --online A.npz --out prof.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

import numpy as np  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", default="cylinder")
    p.add_argument("--online", required=True)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--run", type=int, default=3)
    p.add_argument("--ks", default="0,6,12,24,all")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from _common import argument_parser, build_sim
    from linear_fem.linear_fem import BASE_FORCE, MATERIALS, make_physics
    from src.grasp.adaptive_dynamic import AdaptiveSettings, _base_step

    args = argument_parser("linear_fem", MATERIALS, "rubber", "").parse_args(["--rom", "--shape", a.shape])
    phys = make_physics(args)
    phys.adaptive_settings = AdaptiveSettings(force_ref=1.0, adapt=False)  # the check object, never stepped here
    sim = build_sim(phys, args, BASE_FORCE[args.material], 1e-3)
    ad = phys._adaptive
    phys._adaptive = None  # pure ROM while the states are collected
    captured, orig = {}, type(phys).step

    states = []
    n = 0
    t0 = time.perf_counter()
    open_runs = []  # captures still collecting the pads of their following steps
    while not sim.done:
        cap = None
        if sim.phase in ("squeeze", "lift", "hold", "release") and n % a.every == 0:
            cap = {"seq": []}
        listeners = [c for c in open_runs] + ([cap] if cap is not None else [])

        def grab(self, pads, support=None, _ls=listeners, _new=cap):
            if _new is not None:
                _new["s0"] = ad._start_state(pads, support)
            for c in _ls:
                c["seq"].append((pads, support))
            return orig(self, pads, support)

        type(phys).step = grab
        ph = sim.phase
        sim.step()
        type(phys).step = orig
        if cap is not None and "s0" in cap:
            cap["phase"] = ph
            open_runs.append(cap)
        for c in list(open_runs):
            if len(c["seq"]) >= a.run + 1:
                open_runs.remove(c)
                states.append((c["phase"], c))
        n += 1
    print(f"pure run {time.perf_counter() - t0:.1f} s, {n} steps, {len(states)} states kept", flush=True)
    online = np.load(a.online)["online"]
    nz0 = 6 + ad.Phi0.shape[1]
    ks = [online.shape[1] if k == "all" else min(int(k), online.shape[1]) for k in a.ks.split(",")]
    out = {"shape": a.shape, "n_dof": int(phys.n_dof), "r_offline": int(ad.Phi0.shape[1]), "states": len(states),
           "phases": {ph: sum(1 for s in states if s[0] == ph) for ph in ("squeeze", "lift", "hold", "release")},
           "basis": {}, "record": {}}

    def restore(s0, nz):
        s = dict(s0)
        for key in ("z", "vr", "ar"):
            v = np.zeros(nz)
            v[:nz0] = s0[key]
            s[key] = v
        ad._restore(s, stats=True)

    for k in ks:
        ad.online = online[:, :k].copy()
        ad._set_basis(np.concatenate([ad.Phi0, ad.online], axis=1), appended=None)
        nz = 6 + ad.Phi0.shape[1] + k
        per, sub, its = [], [], []
        for ph, c in states:
            ts, it_, sb = [], [], []
            for _ in range(a.reps):
                restore(c["s0"], nz)
                _base_step(phys, *c["seq"][0])  # relaxation step, untimed
                tt = 0.0
                for pads, support in c["seq"][1:]:
                    t = time.perf_counter()
                    st = _base_step(phys, pads, support)
                    tt += time.perf_counter() - t
                    it_.append(int(st.info.get("iterations", 0)))
                    sb.append(int(st.info.get("substeps", 1)))
                ts.append(tt / (len(c["seq"]) - 1))
            per.append(float(np.median(ts)))
            sub.append(max(sb))
            its.append(float(np.mean(it_)))
        per, sub, its = np.asarray(per), np.asarray(sub), np.asarray(its)
        one = sub == 1
        out["basis"][str(ad.Phi0.shape[1] + k)] = {
            "r": int(ad.Phi0.shape[1] + k), "ms_median": 1e3 * float(np.median(per)), "ms_mean": 1e3 * float(per.mean()),
            "ms_median_one_substep": 1e3 * float(np.median(per[one])) if one.any() else None,
            "multi_substep_states": int((~one).sum()), "newton_per_step_mean": float(its.mean()),
            "by_phase_ms_median": {ph: 1e3 * float(np.median([t for (p_, _), t in zip(states, per) if p_ == ph]))
                                   for ph in out["phases"] if out["phases"][ph]}}
        print(k, out["basis"][str(ad.Phi0.shape[1] + k)], flush=True)
    # recording, with the largest basis
    nz = 6 + ad.Phi0.shape[1] + ks[-1]
    t_ss, t_rec, t_py, n_py = [], [], [], 0
    for ph, c in states:
        restore(c["s0"], nz)
        t = time.perf_counter()
        s0 = ad._start_state(*c["seq"][0])
        t_ss.append(time.perf_counter() - t)
        st = _base_step(phys, *c["seq"][0])
        if int(st.info.get("substeps", 1)) == 1:
            t = time.perf_counter()
            ad._single_substep_record(s0)
            t_rec.append(time.perf_counter() - t)
        restore(c["s0"], nz)
        nat = phys._native
        phys._native, phys._substep_record = None, []
        t = time.perf_counter()
        try:
            _base_step(phys, *c["seq"][0])
        finally:
            phys._native, phys._substep_record = nat, None
        t_py.append(time.perf_counter() - t)
        n_py += 1
    out["record"] = {"r": int(ad.Phi0.shape[1] + ks[-1]), "start_state_ms_median": 1e3 * float(np.median(t_ss)),
                     "one_substep_record_ms_median": 1e3 * float(np.median(t_rec)) if t_rec else None,
                     "python_rerun_ms_median": 1e3 * float(np.median(t_py)), "python_rerun_n": n_py}
    print(out["record"], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
