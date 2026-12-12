"""Compare alternative contact algorithms in the paper's dynamic robot folding task."""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path[:0] = [str(EXAMPLE.parents[1]), str(EXAMPLE)]
from cloth import SceneSettings, make_scene
from compare_self_repulsion import pad_markers, restore
from shell_fold.report import crossings, layered_fraction

RESULTS = EXAMPLE / "results" / "alternative_contacts"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def verify_installation(scene, name):
    with np.load(EXAMPLE / "results/shell_fold/fem/initial.npz") as baseline:
        if scene.t == 0:
            for field in ("x", "v"):
                np.testing.assert_array_equal(getattr(scene.cloth, field), baseline[field])
            reference = np.stack([scene.ref(k * scene.s.h)[0] for k in range(14500)])
            np.testing.assert_allclose(reference, baseline["refs"], atol=1e-12, rtol=0)
    assert scene.mesh.n == 3721 and len(scene.mesh.tris) == 7200
    assert scene.s.h == .001 and scene.s.grip_force == 30.
    if name != "fem":
        old = scene.cloth
        initial = (old.x.copy(), old.v.copy(), old.t)
        if name == "impulse_trace":
            importlib.import_module("alternative_contacts.impulse").install(scene, variant="trace")
        else:
            importlib.import_module(f"alternative_contacts.{name}").install(scene)
        assert old is not scene.cloth
        np.testing.assert_array_equal(scene.cloth.x, initial[0])
        np.testing.assert_array_equal(scene.cloth.v, initial[1])
        assert abs(scene.cloth.t - initial[2]) < 1e-10


def run(method, start, steps, label, resume=False):
    target = RESULTS / method / label
    target.mkdir(parents=True, exist_ok=True)
    scene = restore(start) if start else make_scene(SceneSettings(books=False))
    verify_installation(scene, method)
    marker_ids = [np.asarray(group) for group in json.loads(
        (EXAMPLE / "results/fold_7200_gpu/cpu.json").read_text())["marker_ids"]]
    marker_origin = pad_markers(scene, marker_ids)[1] if start >= 4700 else None
    times, forces, self_pairs, slips, frames, frame_steps = [], [], [], [], [], []
    status = {"method":method, "start_step":start, "requested_steps":steps, "state":"running"}
    factors, iterations = [], []
    history = dict(times=times,forces=forces,self_pairs=self_pairs,slips=slips,frames=frames,
                   frame_steps=frame_steps,factors=factors,iterations=iterations)
    from alternative_contacts import checkpoint
    if resume:
        marker_origin=checkpoint.restore(target/"checkpoint.npz",scene,history)
        status["resumed_at_step"]=start+len(times)
    failure = None
    previous = time.monotonic()
    write_json(target / "status.json", status)
    try:
        for step in range(start+len(times)+1, start+steps+1):
            before = time.perf_counter()
            info = scene.step()
            elapsed = time.perf_counter() - before
            if not info.converged:
                raise ArithmeticError(f"solver reported nonconvergence at step {step}, gradient={info.gradient}")
            if not np.isfinite(scene.F).all() or not np.isfinite(scene.robot.z).all() or not np.isfinite(scene.cloth.x).all():
                raise ArithmeticError(f"nonfinite state at step {step}")
            times.append(elapsed)
            forces.append(np.abs(scene.F[:, 0]).copy())
            self_pairs.append(info.n_self)
            factors.append((getattr(info, "prof", {}) or {}).get("n_factor", 0))
            iterations.append(info.newton)
            if 4700 <= step <= 12600 and step % 10 == 0:
                _, local = pad_markers(scene, marker_ids)
                if marker_origin is None:
                    marker_origin = local.copy()
                slips.append((step, np.linalg.norm(local-marker_origin, axis=1).mean()*1000))
            if step % 20 == 0 or step == start+steps:
                frames.append(scene.cloth.x.astype(np.float32))
                frame_steps.append(step)
            if steps==14500 and step%250==0:
                checkpoint.save(target/"checkpoint.npz",scene,history,marker_origin)
            if time.monotonic()-previous > 20:
                status.update(steps=len(times), physics_s=sum(times), phase=scene.log["phase"][-1])
                write_json(target / "status.json", status)
                previous = time.monotonic()
        status["state"] = "complete"
    except Exception as exc:
        status.update(state="failed", error=repr(exc), failed_step=start+len(times)+1)
        failure = exc
    finally:
        status.update(steps=len(times), physics_s=sum(times))
        if times:
            status.update(window_RTF=.001*len(times)/sum(times), mean_pad_N=np.mean(forces,axis=0).tolist(),
                          max_self_pairs=int(max(self_pairs)), steps_with_self_contact=int(np.count_nonzero(self_pairs)),
                          mean_iterations=float(np.mean(iterations)), mean_factors_reported=float(np.mean(factors)))
        if slips:
            status.update(peak_mean_slip_mm=max(s[1] for s in slips), last_mean_slip_mm=slips[-1][1])
        write_json(target/"status.json", status)
        np.savez(target/"observables.npz", seconds=times, finger_forces_N=forces, self_pairs=self_pairs,
                 drift=slips, frames=frames, frame_steps=frame_steps, final=scene.cloth.x, robot=scene.robot.z)
    if failure:
        raise failure
    status["end_crossings"] = crossings(scene.cloth.x)
    status["end_layered_percent"] = 100 * layered_fraction(scene.cloth.x,scene.mesh.X)
    with np.load(EXAMPLE/"results/shell_fold/fem/run.npz") as ref:
        end=start+len(times)
        if end % 20 == 0:
            delta=scene.cloth.x-ref["frames"][end//20-1]
            status["end_material_RMS_mm_vs_FEM"] = 1000*np.sqrt(np.mean(np.sum(delta*delta,axis=1)))
    if start==0 and steps==14500:
        held=np.isin([scene.phase_at((k+.5)*.001).name for k in range(steps)],["Hold","Lift","Carry"])
        status["mean_held_pad_N"]=np.mean(np.array(forces)[held],axis=0).tolist()
        cross_counts=[crossings(frame) for frame in frames]
        status.update(crossing_frames=int(np.count_nonzero(cross_counts)),checked_frames=len(frames))
    write_json(target/"status.json", status)
    print(json.dumps(status,indent=2))

if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method",choices=("impulse","impulse_trace","penalty","pd","fem"))
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--steps",type=int,default=14500)
    cli.add_argument("--label",default="full")
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    if args.steps<1 or args.start<0 or args.start+args.steps>14500:
        cli.error("step interval must be contained in [0, 14500]")
    run(args.method,args.start,args.steps,args.label,args.resume)
