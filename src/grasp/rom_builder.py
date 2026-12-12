"""Offline products of the reduced models of the example objects, built in full or on demand.

The reduced model of an example object (``examples/nonlinear_fem/nonlinear_fem.py --rom``, ``examples/linear_fem/linear_fem.py
--rom --quasi-static``) is trained on its own grasp family: the full-model example is run headless at
force targets ``factors`` × the default target (default 0.6 and 1.4, so the default target itself is
a held-out test), the deformation of every solved control step is stored, and :func:`build` makes the
POD basis (nonlinear model: plus an ECSW element set) and saves it with
:func:`~src.grasp.fem_object.save_rom`. ``scripts/build/build_example_rom.py`` runs these steps for any set
of objects (:func:`run_training`, :func:`build`).

:class:`RomPreparation` does the same for one object when an example is started with ``--rom`` and
the basis is missing: the training runs are child processes running in parallel, each writing its sim
time and phase to a progress file (``--progress-file``), then POD + ECSW run in this process; the
products are the same as the script's. The linear dynamic model (``examples/linear_fem/linear_fem.py --rom``)
builds its CMS-POD basis at the first placement instead (:class:`~src.grasp.fem_dynamic.DynamicFEMObject`);
for the live window that build runs in a child process too (``--prepare-only``), reporting its stages.
:meth:`RomPreparation.snapshot` gives the state of every run (fraction done, sim time, phase, ETA) for
a command-line progress line (:func:`status_line`) or the status panel of the live window.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ..utils.config import PROJECT_ROOT
from ..utils.progress import ProgressFile, fmt_duration, read_progress, text_bar

ROOT = PROJECT_ROOT
TRAIN_DIR = ROOT / "results" / "rom_training"
MATERIALS = {"linear": ("rubber", "foam", "plastic"), "nonlinear": ("silicone", "rubber", "foam")}
FACTORS = (0.6, 1.4)   # training force targets × the default target
ENERGY = 1e-8          # discarded snapshot energy fraction
R_MAX = 40             # at most this many POD modes
ECSW_TOL = 3e-3        # ECSW tolerance (nonlinear model)
ECSW_SNAPSHOTS = 200   # at most this many training states for ECSW (evenly spaced over the snapshots)


def example_module(model: str):
    """The example script of ``model`` (``examples/<model>_fem/<model>_fem.py``) as a module (materials, force targets)."""
    for ex in (str(ROOT / "examples"), str(ROOT / "examples" / f"{model}_fem")):
        if ex not in sys.path:
            sys.path.insert(0, ex)
    return importlib.import_module(f"{model}_fem")


def default_target(model: str, shape: str, material: str) -> float:
    from _common import SHAPE_FACTOR  # examples/_common.py (on the path through example_module)

    mod = example_module(model)
    return mod.BASE_FORCE[material] * SHAPE_FACTOR[shape]


def train_dir(model, shape, material, factor) -> Path:
    return TRAIN_DIR / model / f"{shape}_{material}_x{factor:g}"


def training_command(model: str, shape: str, material: str, factor: float, progress_file=None) -> list[str]:
    """Command line of one training run: the full-model example at ``factor`` × the default target,
    storing the state of every solved step."""
    F = factor * default_target(model, shape, material)
    cmd = [sys.executable, str(ROOT / "examples" / f"{model}_fem" / f"{model}_fem.py"), "--shape", shape, "--material", material,
           "--force", f"{F:.6g}", "--release-s", "0", "--save-states", "--out", str(train_dir(model, shape, material, factor))]
    return cmd + (["--progress-file", str(progress_file)] if progress_file is not None else [])


def run_training(job) -> dict:
    model, shape, material, factor = job
    out = train_dir(model, shape, material, factor)
    t0 = time.time()
    r = subprocess.run(training_command(model, shape, material, factor), capture_output=True, text=True)
    (out / "train.log").parent.mkdir(parents=True, exist_ok=True)
    (out / "train.log").write_text(r.stdout + r.stderr)
    return {"job": job, "ok": r.returncode == 0 and (out / "states.npz").exists(), "time_s": time.time() - t0}


def build(model, shape, material, factors, energy, r_max, ecsw_tol) -> dict:
    from ..nonlinear.mesher import make_object_mesh
    from ..nonlinear.rom import ecsw_reduce
    from ..nonlinear.solid import HyperelasticSolid
    from .fem_object import MESHES, save_rom

    U = []
    for f in factors:
        p = train_dir(model, shape, material, f) / "states.npz"
        with np.load(p) as z:
            U.append(z["U"].astype(float))
    U = np.concatenate(U).T  # (3N, S)
    t0 = time.time()
    Phi, s, _ = np.linalg.svd(U, full_matrices=False)
    e = np.cumsum(s**2) / np.sum(s**2)
    r = int(min(r_max, np.searchsorted(e, 1.0 - energy) + 1))
    Phi = Phi[:, :r]
    meta = {"model": model, "shape": shape, "material": material, "mesh": MESHES[shape], "training_factors": list(factors),
            "n_snapshots": int(U.shape[1]), "energy_tol": energy, "captured_energy": float(e[r - 1]),
            "frame": "object mesh frame (rotated to the placed pose at load time)"}
    E = w = None
    if model == "nonlinear":
        mat = example_module("nonlinear").MATERIALS[material]
        om = make_object_mesh(shape, **MESHES[shape])
        form = "mean_dilatation" if mat.poisson_ratio >= 0.45 else "displacement"
        solid = HyperelasticSolid(om.nodes, om.tets, mat, form)
        # ECSW training states: at most ECSW_SNAPSHOTS evenly spaced snapshots (the dynamic runs store
        # every control step, and consecutive steps add little but cost NNLS time)
        cols = np.unique(np.linspace(0, U.shape[1] - 1, min(U.shape[1], ECSW_SNAPSHOTS)).round().astype(int))
        E, w, info = ecsw_reduce(solid, Phi, Phi.T @ U[:, cols], ecsw_tol)
        meta.update({"formulation": form, "ecsw_tol": ecsw_tol, "ecsw": info, "ecsw_snapshots": int(cols.size)})
    pb, pj = save_rom(model, shape, material, Phi, s, meta, E, w)
    return {"model": model, "shape": shape, "material": material, "r": r, "snapshots": int(U.shape[1]),
            "ecsw_elements": None if E is None else int(len(E)), "time_s": time.time() - t0, "basis": str(pb), "json": str(pj)}


def build_line(res: dict) -> str:
    """The script's report line of one built object."""
    o = (res["model"], res["shape"], res["material"])
    return (f"[rom] {o}: r = {res['r']} from {res['snapshots']} snapshots"
            + (f", ECSW {res['ecsw_elements']} elements" if res["ecsw_elements"] else "") + f" ({res['time_s']:.0f} s)")


def update_build_summary(results: list[dict]) -> None:
    """Add (or replace) the entries of ``results`` in ``build_summary.json``, keeping the other objects."""
    path = TRAIN_DIR / "build_summary.json"
    try:
        old = json.loads(path.read_text())
    except (OSError, ValueError):
        old = []
    key = lambda d: (d["model"], d["shape"], d["material"])  # noqa: E731
    new = {key(d) for d in results}
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([d for d in old if key(d) not in new] + list(results), indent=1))


def missing_rom(physics, R_grasp) -> str | None:
    """What a ``--rom`` example still has to build before it can run with ``physics`` (unplaced):
    ``"snapshots"`` (stored POD basis missing: training runs + POD / ECSW), ``"cms"`` (the linear dynamic
    model's CMS-POD basis is not cached yet: built at the first placement), or None."""
    from .fem_dynamic import DynamicFEMObject
    from .fem_object import FEMObject, rom_paths

    if isinstance(physics, DynamicFEMObject) and (physics.rom_method == "substructured" or physics.model == "linear"):
        built_at_placement = physics.rom_method == "substructured" or physics.rom_modes
        return "cms" if built_at_placement and not physics.basis_path(R_grasp).exists() else None
    if isinstance(physics, FEMObject) and isinstance(physics.rom_spec, str) and physics.rom_spec == "auto":
        pb, pj = rom_paths(physics.model, physics.shape, physics.material.name)
        return None if pb.exists() and pj.exists() else "snapshots"
    return None


# ------------------------------------------------------------------ progress reported by the child runs
def follow_parent() -> None:
    """Linux: SIGTERM to this process when its parent dies, so the child runs of a preparation never
    outlive it (even when it crashes or is killed); elsewhere nothing (the parent stops them itself)."""
    if not sys.platform.startswith("linux"):
        return
    import ctypes
    import os
    import signal

    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGTERM), 0, 0, 0)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        return
    if os.getppid() == 1:  # the parent was gone already
        os.kill(os.getpid(), signal.SIGTERM)


def grasp_progress(path):
    """Progress writer of a grasp run (``--progress-file``): returns ``report(sim, final=False)``, to be
    called after every control step. Writes the sim time, the phase, the expected end time
    (:meth:`~src.grasp.object_grasp.ObjectGraspSim.expected_end`) and a rough ETA: the remaining control
    steps × the mean wall time of the last solved steps (steps without contact cost almost nothing and
    are left out; later phases may be slower, so the ETA tends to be low)."""
    pf = ProgressFile(path)
    pf.write(phase="setup", force=True)
    t_wall0 = time.monotonic()

    def report(sim, final: bool = False) -> None:
        L = sim.log
        n = len(L["wall_s"])
        recent = [w for w, ok in zip(L["wall_s"][max(1, n - 400):], L["solved"][max(1, n - 400):]) if ok][-20:]
        t_end = float(sim.expected_end())
        eta = (t_end - sim.t) / sim.dt * float(np.mean(recent)) if len(recent) >= 3 else None
        changed = pf.data.get("phase") != sim.phase
        pf.write(t=float(sim.t), t_end=t_end, phase=sim.phase, eta=eta, wall=time.monotonic() - t_wall0,
                 force=changed or final, **({"final": True, "failed": sim.failed or ""} if final else {}))

    return report


class BasisProgress:
    """``progress(stage, fraction)`` callback of :class:`~src.grasp.fem_dynamic.DynamicFEMObject` (stages
    :data:`~src.grasp.fem_dynamic.BASIS_STAGES`): keeps the stage, its index and the largest fraction so far
    (the condensation reports from several threads), writes them to a progress file and / or calls
    ``on_update(self)``."""

    def __init__(self, progress_file=None, on_update=None, stages=None, label: str = "CMS-POD basis") -> None:
        from .fem_dynamic import BASIS_STAGES

        self.stages = tuple(stages) if stages is not None else BASIS_STAGES
        self.label = label
        self.file = None if progress_file is None else ProgressFile(progress_file)
        self.on_update = on_update
        self.stage, self.index, self.fraction = "setup", 0, None
        self.t0 = time.monotonic()
        self._lock = threading.Lock()
        if self.file is not None:
            self.file.write(stage="setup", index=0, of=len(self.stages), fraction=None, force=True)

    def __call__(self, stage: str, fraction: float | None = None) -> None:
        with self._lock:
            new = stage != self.stage
            if new:
                self.stage, self.fraction = stage, None
                self.index = self.stages.index(stage) + 1 if stage in self.stages else self.index
            if fraction is not None:
                self.fraction = max(float(fraction), self.fraction or 0.0)
            if self.file is not None:
                self.file.write(stage=self.stage, index=self.index, of=len(self.stages), fraction=self.fraction, force=new)
            if self.on_update is not None:
                self.on_update(self)

    def line(self) -> str:
        return basis_line(self.stage, self.index, len(self.stages), self.fraction, time.monotonic() - self.t0, self.label)


def basis_line(stage, index, of, fraction, elapsed, label: str = "CMS-POD basis") -> str:
    """Command-line status of a basis build at the placement: stage, its fraction when known, elapsed time."""
    where = f" (stage {index}/{of})" if index else ""
    bar = f" {text_bar(fraction, 16)}" if fraction is not None else ""
    return f"[rom] {label}: {stage}{where}{bar} | {fmt_duration(elapsed)} elapsed"


# ------------------------------------------------------------------ preparation on demand
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def child_threads(n_children: int) -> int:
    """Threads per child run so that the parallel runs share the cores and leave two for this process
    (the live window): each run would otherwise start one BLAS thread per core, and the oversubscribed
    machine slows every run and the window down."""
    return max(1, ((os.cpu_count() or 2) - 2) // max(1, n_children))


class ChildRun:
    """One child process of a preparation: output to ``log``, status in the progress file ``progress``."""

    def __init__(self, label: str, cmd: list[str], progress: Path, log: Path, product: Path | None = None) -> None:
        self.label, self.cmd, self.progress, self.log, self.product = label, cmd, Path(progress), Path(log), product
        self.proc: subprocess.Popen | None = None
        self.t0 = self.t1 = None
        self.returncode = None

    def start(self, threads: int | None = None) -> None:
        """Start the child; ``threads``: its BLAS / OpenMP / Numba thread count (None: the defaults)."""
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.progress.unlink(missing_ok=True)
        env = os.environ.copy()
        if threads is not None:
            for k in THREAD_VARS:
                env[k] = str(threads)
        with open(self.log, "w") as fh:  # the child keeps its own handle
            self.proc = subprocess.Popen(self.cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         cwd=str(ROOT), env=env)
        self.t0 = time.time()

    @property
    def finished(self) -> bool:
        if self.returncode is None and self.proc is not None:
            rc = self.proc.poll()
            if rc is not None:
                self.returncode, self.t1 = rc, time.time()
        return self.returncode is not None

    @property
    def ok(self) -> bool:
        """Finished with exit code 0 and, if the run has a product file, a new one."""
        if not self.finished or self.returncode != 0:
            return False
        return self.product is None or (self.product.exists() and self.product.stat().st_mtime >= self.t0 - 1.0)

    def stop(self) -> None:
        """Terminate the child (SIGTERM, then SIGKILL after 5 s) and wait for it."""
        p = self.proc
        if p is None or p.poll() is not None:
            return
        p.terminate()
        try:
            p.wait(5.0)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()

    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else (self.t1 or time.time()) - self.t0

    def view(self) -> dict:
        """Display state: ``frac`` (None: unknown), ``left`` / ``right`` texts, ``note``, ``eta`` [s], ``state``."""
        raise NotImplementedError


class GraspRun(ChildRun):
    """A training run (full-model grasp at the force target ``force``); progress = sim time over the
    expected end time."""

    def __init__(self, *args, force: float = float("nan"), **kw) -> None:
        super().__init__(*args, **kw)
        self.force = float(force)

    def view(self) -> dict:
        p = read_progress(self.progress)
        t, t_end, phase = p.get("t"), p.get("t_end"), p.get("phase", "starting")
        if self.finished:
            ok = self.ok
            return {"frac": 1.0 if ok else (t / t_end if t and t_end else 0.0), "state": "done" if ok else "failed",
                    "left": f"ended at t {t:.2f} s" if t is not None else "ended",
                    "right": "done" if ok else "FAILED", "note": None, "eta": 0.0}
        if t is None or phase == "setup":
            return {"frac": 0.0, "state": "running", "left": "setting up the full model", "right": "", "note": None,
                    "eta": None}
        age = max(time.time() - p.get("written", time.time()), 0.0)
        eta = p.get("eta")
        return {"frac": min(t / max(t_end, 1e-9), 1.0), "state": "running", "left": f"t {t:.2f} / ≈ {t_end:.1f} s",
                "right": phase, "note": f"one step running for {fmt_duration(age)}" if age >= 10.0 else None,
                "eta": None if eta is None or eta <= age else eta - age}

    def result(self) -> str:
        """The run's outcome from its summary (lifted, not lifted, or where it stopped)."""
        try:
            s = json.loads((self.product.parent / "summary.json").read_text())
        except (OSError, ValueError, AttributeError):
            return "no summary"
        if s.get("lifted"):
            return "lifted"
        f = s.get("failure") or ""
        return f"stopped ({f[:90]}{'…' if len(f) > 90 else ''})" if f else "not lifted"


class BasisRun(ChildRun):
    """The linear dynamic model's CMS-POD basis built in a child (``--prepare-only``); progress by stage."""

    def view(self) -> dict:
        p = read_progress(self.progress)
        if self.finished:
            ok = self.ok
            return {"frac": 1.0, "state": "done" if ok else "failed", "left": "", "right": "done" if ok else "FAILED",
                    "note": None, "eta": 0.0, "stage": "done", "index": 0, "of": 0}
        stage, k, n = p.get("stage", "setting up the object"), int(p.get("index", 0)), int(p.get("of", 0))
        if stage == "setup":
            stage = "setting up the object"
        return {"frac": p.get("fraction"), "state": "running", "left": stage, "right": f"stage {k}/{n}" if k else "",
                "note": None, "eta": None, "stage": stage, "index": k, "of": n}


class RomPreparation:
    """Builds the missing reduced model of one example object (see the module docstring).

    ``kind="snapshots"``: one :class:`GraspRun` per training factor (parallel child processes), then
    :func:`build` (POD + ECSW) in the calling thread and the build summary updated, exactly the
    products of ``scripts/build/build_example_rom.py`` for this object. ``kind="cms"``: one :class:`BasisRun`
    (``examples/linear_fem/linear_fem.py ... --rom --prepare-only``), which builds and saves the CMS-POD basis.

    :meth:`run` blocks until done (from a worker thread for the live window); :meth:`cancel` (any thread)
    stops the child processes started here and makes :meth:`run` return False. ``stage`` is the current
    step for display; :meth:`snapshot` the full state."""

    def __init__(self, model: str, shape: str, material: str, kind: str, *, extra_args: tuple = (),
                 factors=FACTORS, energy: float = ENERGY, r_max: int = R_MAX, ecsw_tol: float = ECSW_TOL) -> None:
        self.model, self.shape, self.material, self.kind = model, shape, material, kind
        self.substructured = False
        self.factors, self.energy, self.r_max, self.ecsw_tol = tuple(factors), energy, r_max, ecsw_tol
        if kind == "snapshots":
            self.runs: list[ChildRun] = []
            for f in self.factors:
                d = train_dir(model, shape, material, f)
                F = f * default_target(model, shape, material)
                self.runs.append(GraspRun(f"×{f:g}", training_command(model, shape, material, f, d / "progress.json"),
                                          d / "progress.json", d / "train.log", d / "states.npz", force=F))
            self.stages = ("gathering snapshots", "building POD + ECSW" if model == "nonlinear" else "building POD")
        elif kind == "cms":  # a basis built at the placement: CMS-POD (linear) or substructured POD
            self.substructured = "substructured" in extra_args
            label = "substructured POD basis" if self.substructured else "CMS-POD basis"
            d = TRAIN_DIR / (f"{model}_substructured" if self.substructured else f"{model}_dynamic") / f"{shape}_{material}"
            cmd = [sys.executable, str(ROOT / "examples" / f"{model}_fem" / f"{model}_fem.py"), "--shape", shape, "--material", material,
                   "--rom", *extra_args, "--prepare-only", "--progress-file", str(d / "progress.json")]
            self.runs = [BasisRun(label, cmd, d / "progress.json", d / "build.log")]
            self.stages = (f"building {label}",)
        else:
            raise ValueError(f"kind must be 'snapshots' or 'cms', got {kind!r}")
        self.stage = "starting"
        self.stage_index = 0
        self.error: str | None = None
        self.result: dict | None = None
        self.t0 = self.t_build = None
        self._cancel = threading.Event()
        self._reported: set[int] = set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def describe(self) -> str:
        if self.kind == "snapshots":
            return (f"{len(self.runs)} full-model grasp runs in parallel (force target "
                    + ", ".join(f"{r.label}" for r in self.runs) + " the default), then "
                    + ("POD + ECSW" if self.model == "nonlinear" else "POD"))
        if self.substructured:
            return ("substructured POD basis (METIS subdomains trained in parallel, global compression"
                    + (", ECSW)" if self.model == "nonlinear" else ")"))
        return "CMS-POD basis of the linear dynamic model (condensation, snapshots, POD, fixed-interface modes)"

    def describe_short(self) -> str:
        if self.kind == "snapshots":
            return f"{len(self.runs)} full-model grasp runs (" + ", ".join(r.label for r in self.runs) + " target)"
        return "in a child process"

    def start(self) -> None:
        if self.t0 is not None:
            return
        self.t0 = time.time()
        self.stage, self.stage_index = self.stages[0], 1
        threads = child_threads(len(self.runs))
        for r in self.runs:
            r.start(threads)

    def run(self, on_update=None, on_event=None, every: float = 0.25) -> bool:
        """Start (if not yet), wait for the child runs, then build; ``on_update(self)`` every ``every``
        seconds, ``on_event(text)`` for each finished run. Returns True when the basis is saved, False
        when cancelled or failed (``error``). Any exception (e.g. Ctrl+C) stops the children first."""
        self.start()
        try:
            while True:
                if self.cancelled:
                    self._stop_children()
                    self.stage = "cancelled"
                    return False
                for i, r in enumerate(self.runs):
                    if r.finished and i not in self._reported:
                        self._reported.add(i)
                        if on_event is not None:
                            on_event(self._event(r))
                if all(r.finished for r in self.runs):
                    break
                if on_update is not None:
                    on_update(self)
                self._cancel.wait(every)
            bad = [r for r in self.runs if not r.ok]
            if bad:
                self.stage = "failed"
                self.error = "; ".join(f"{r.label} exited with code {r.returncode} (log: {r.log})" for r in bad)
                if on_update is not None:
                    on_update(self)
                return False
            if self.kind == "snapshots":
                self.stage, self.stage_index, self.t_build = self.stages[1], 2, time.time()
                if on_update is not None:
                    on_update(self)
                box: dict = {}

                def work():  # on a helper thread, so that on_update keeps showing the elapsed time
                    try:
                        box["res"] = build(self.model, self.shape, self.material, self.factors, self.energy,
                                           self.r_max, self.ecsw_tol)
                    except BaseException as e:
                        box["err"] = e

                th = threading.Thread(target=work, name="rom-build")
                th.start()
                while th.is_alive():  # not interruptible: a half-written basis would be worse
                    if on_update is not None:
                        on_update(self)
                    th.join(every)
                if "err" in box:
                    raise box["err"]
                self.result = box["res"]
                update_build_summary([self.result])
                if on_event is not None:
                    on_event(build_line(self.result))
            self.stage = "done"
            if on_update is not None:
                on_update(self)
            return True
        except BaseException:
            self._stop_children()
            self.stage = "failed"
            raise

    def _event(self, r: ChildRun) -> str:
        took = fmt_duration(r.elapsed())
        if not r.ok:
            return f"[rom] {r.label}: FAILED, exit code {r.returncode} ({took}); see {r.log}"
        if isinstance(r, GraspRun):
            return f"[rom] {r.label} ({r.force:.3g} N): ok, {r.result()} ({took})"
        return f"[rom] {r.label}: saved ({took})"

    def cancel(self) -> None:
        """Stop: terminate the child processes started here (and wait for them); :meth:`run` returns False."""
        self._cancel.set()
        self._stop_children()

    def _stop_children(self) -> None:
        for r in self.runs:
            r.stop()

    def snapshot(self) -> dict:
        """State for display: stage (name, index, count), elapsed wall time, ETA (None if unknown) and
        the view of every run (:meth:`ChildRun.view`)."""
        now = time.time()
        runs = [dict(r.view(), label=r.label) for r in self.runs]
        etas = [v["eta"] for v in runs if v["state"] == "running"]
        eta = max(etas) if etas and all(e is not None for e in etas) else None
        if self.stage in ("done", "cancelled", "failed") or self.stage_index > 1:
            eta = None
        return {"stage": self.stage, "index": self.stage_index, "of": len(self.stages), "runs": runs,
                "elapsed": 0.0 if self.t0 is None else now - self.t0, "eta": eta,
                "build_elapsed": None if self.t_build is None else now - self.t_build, "error": self.error,
                "kind": self.kind}


def status_line(snap: dict, width: int | None = None) -> str:
    """One command-line status line of a :meth:`RomPreparation.snapshot`: stage, elapsed time and ETA,
    then every run (bar, sim time over the expected end, phase). Longer than ``width`` (the terminal):
    the runs as percentages."""
    head = f"[rom] {snap['stage']}" + (f" ({snap['index']}/{snap['of']})" if snap["index"] and snap["of"] > 1 else "")
    if snap["build_elapsed"] is not None:
        return f"{head}: {fmt_duration(snap['build_elapsed'])} | total {fmt_duration(snap['elapsed'])}"
    head += f" | {fmt_duration(snap['elapsed'])}" + (f", ETA ≈ {fmt_duration(snap['eta'])}" if snap["eta"] is not None else "")
    if snap["kind"] == "cms":
        v = snap["runs"][0]
        frac = f" {text_bar(v['frac'], 16)}" if v["frac"] is not None else ""
        return f"{head} | {v['left']}" + (f" ({v['right']})" if v["right"] else "") + frac
    full, short = [], []
    for v in snap["runs"]:
        note = f" ({v['note']})" if v["note"] else ""
        full.append(f"{v['label']} {text_bar(v['frac'], 12)} {v['left']}" + (f" {v['right']}" if v["right"] else "") + note)
        short.append(f"{v['label']} {100 * (v['frac'] or 0.0):.0f}% {v['right'] or v['left']}"
                     + (" (long step)" if v["note"] else ""))
    line = head + " | " + " | ".join(full)
    return line if width is None or len(line) < width else head + " | " + " | ".join(short)
