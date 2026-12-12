"""Asynchronous verification of the self-verifying dynamic ROM (:mod:`src.grasp.adaptive_dynamic`).

The inline self-verifying ROM checks every control step before the next one starts. Here the main process runs the
ROM forward without waiting, and worker processes check the past steps in parallel:

* **Main process.** For step ``k`` it takes the start state ``s0_k`` (ROM state, contact history, impact control,
  with the target face poses of the step set) and a checkpoint of the scene (arm, controller, phase, logs), runs the
  ROM step exactly as the inline path does (native step, the Python re-run with recorded substeps when the native
  step took several substeps), and hands the substep records to a worker. The check of a step needs only that step:
  the ROM state before and after (the record), the pad targets and the face selection (in the record's contact
  snapshot), the substep scheme and the basis version.
* **Workers.** Forked from the main process after the placement, so each holds a bitwise copy of the ROM, of the
  FOM and of the check data; each keeps its own FOM factorisations. A worker runs
  :meth:`AdaptiveDynamicROM.check_substep` on the records of a step and returns the check dicts.
* **Decision, in step order.** The main process turns the checks into the decision of step ``k`` with the same code
  as the inline path (:meth:`AdaptiveDynamicROM._assemble_record`: tolerance, consistent active set, onset /
  release / impact triggers, which need the active faces of step ``k - 1``), so the decisions are taken strictly in
  step order, each on the state the inline path would have had.
* **A failed step ``k``.** Every step before it has passed. The scene and the ROM go back to the checkpoint at the
  start of step ``k``, everything computed after it is discarded (the in-flight checks of the old basis version are
  ignored), and the scene replays step ``k``: the controller gives the same pad targets (checked, a mismatch is an
  error), and the step is solved by the FOM and enriches the basis exactly as the inline fallback does
  (:meth:`AdaptiveDynamicROM._fallback`). The new basis is sent to every worker (shared memory), and the run resumes.
  Impact substeps and failed ROM steps go to the FOM in the inline path without a check; here they are a
  synchronisation point: the main process waits until every earlier step is verified, then calls the FOM.
* **Output.** Only verified steps are emitted (:attr:`AsyncVerifier.emitted`, the scene's log after the run), at
  most ``window`` control steps behind the main process (the main process waits when it is that far ahead).

So the accepted trajectory is the inline one: the same ROM steps from the same states with the same basis, the
same check (one per step, none skipped), the same decision rule, the same fallbacks. The checks of a worker can
differ from the inline ones by round-off (its cached operator data were built in another order).

Cores: the main process is pinned to its own physical core(s) (``os.sched_setaffinity``); each worker gets its
own physical cores (both hardware threads of each) and ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` /
``MKL_NUM_THREADS`` (and the live OpenBLAS / OpenMP thread counts) equal to its number of cores, so the main
process and the workers never use more than the physical cores.

Use: :func:`run_grasp_async` (the grasp scenes of linear_fem / nonlinear_fem), or :class:`AsyncVerifier` with a
scene adapter (checkpoint, restore, output) for another scene.
"""

from __future__ import annotations

import copy
import ctypes
import multiprocessing as mp
import os
import time
from multiprocessing import shared_memory
from multiprocessing.connection import wait as mp_wait

import numpy as np

from ..nonlinear.solid import InvertedElementError
from .object_physics import PhysicsStepError

_AFFINITY0 = frozenset(os.sched_getaffinity(0))  # the CPUs of this process before any verifier pinned it
SHM_MIN_BYTES = 4096        # arrays at least this large travel through the shared-memory ring, smaller ones pickled
MAX_OUTSTANDING = 2         # jobs sent to one worker and not answered yet (one computing, one waiting)


class Rollback(Exception):
    """The check of step ``k`` failed: roll the scene and the ROM back to the start of step ``k``."""

    def __init__(self, k: int, rec: dict) -> None:
        super().__init__(f"rollback to step {k}")
        self.k, self.rec = int(k), rec


class ReplayMismatch(RuntimeError):
    """The replay of a step after a rollback did not give the same pad targets (a checkpoint is incomplete)."""


# ------------------------------------------------------------------ cores and threads
def physical_cores() -> dict:
    """Physical core -> its logical CPUs (from sysfs; falls back to one CPU per core)."""
    out: dict = {}
    for cpu in sorted(_AFFINITY0):
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id") as f:
                core = int(f.read())
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id") as f:
                core = (int(f.read()), core)
        except OSError:
            core = (0, cpu)
        out.setdefault(core, []).append(cpu)
    return {k: out[k] for k in sorted(out)}


def _loaded(name: str):
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                p = line.split()[-1]
                b = os.path.basename(p)
                if name in b and ".so" in b:
                    return p
    except OSError:
        pass
    return None


def limit_threads(n: int) -> dict:
    """Thread count ``n`` for this process: the environment variables (for any child) and the live OpenBLAS and
    OpenMP runtimes already loaded (their thread pools were sized at load time)."""
    n = max(1, int(n))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(n)
    done = {}
    p = _loaded("openblas")
    if p:
        try:
            ctypes.CDLL(p).openblas_set_num_threads(ctypes.c_int(n))
            done["openblas"] = n
        except (OSError, AttributeError):
            pass
    p = _loaded("libgomp")
    if p:
        try:
            ctypes.CDLL(p).omp_set_num_threads(ctypes.c_int(n))
            done["omp"] = n
        except (OSError, AttributeError):
            pass
    return done


def core_plan(n_workers: int, threads: int | None = None) -> dict:
    """Main process on the first physical core; worker ``i`` on the next ``threads`` physical cores (all their
    logical CPUs). ``threads`` None: the free physical cores shared equally. The total never exceeds the cores."""
    cores = list(physical_cores().values())
    free = len(cores) - 1
    if n_workers < 1 or n_workers > free:
        raise ValueError(f"{n_workers} workers: 1 to {free} on this machine ({len(cores)} physical cores)")
    t = max(1, free // n_workers) if threads is None else int(threads)
    if 1 + n_workers * t > len(cores):
        raise ValueError(f"{n_workers} workers x {t} threads + main exceed {len(cores)} physical cores")
    plan = {"main": sorted(cores[0]), "workers": [], "threads": t, "physical_cores": len(cores)}
    for i in range(n_workers):
        cpus = sorted(c for core in cores[1 + i * t: 1 + (i + 1) * t] for c in core)
        plan["workers"].append(cpus)
    return plan


# ------------------------------------------------------------------ shared-memory packing of the step records
def _pack(obj, buf, state, refs):
    if isinstance(obj, np.ndarray) and obj.nbytes >= SHM_MIN_BYTES:
        a = np.ascontiguousarray(obj)
        off = state[0]
        end = off + a.nbytes
        if end > len(buf):
            return obj  # slot full: pickled with the message
        np.frombuffer(buf, np.uint8, a.nbytes, off)[:] = a.view(np.uint8).reshape(-1)
        state[0] = (end + 63) // 64 * 64
        refs[0] += 1
        return ("__shm__", off, a.dtype.str, a.shape)
    if isinstance(obj, dict):
        return {k: _pack(v, buf, state, refs) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_pack(v, buf, state, refs) for v in obj]
    return obj


def _unpack(obj, buf, copy_: bool = True):
    """The packed structure with its arrays read back; ``copy_`` False: views on the shared memory (the step
    records: the check copies what it keeps, ``FaceContact.restore`` copies the contact history)."""
    if isinstance(obj, tuple) and len(obj) == 4 and obj[0] == "__shm__":
        _, off, dt, shape = obj
        dt = np.dtype(dt)
        cnt = int(np.prod(shape)) if len(shape) else 1
        a = np.frombuffer(buf, dt, cnt, off).reshape(shape)
        return a.copy() if copy_ else a
    if isinstance(obj, dict):
        return {k: _unpack(v, buf, copy_) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unpack(v, buf, copy_) for v in obj]
    return obj


# ------------------------------------------------------------------ worker
_FORK_AD = None  # the AdaptiveDynamicROM the workers inherit at the fork


def _apply_basis(ad, msg: dict, shm_buf) -> None:
    """Worker: the basis (and nonlinear reference operator) of the main process after a fallback."""
    if msg.get("online") is not None:
        cols = _unpack(msg["online"], shm_buf)
        if msg["appended"]:
            ad.online = np.concatenate([ad.online, cols], axis=1)
            ad._set_basis(np.concatenate([ad.Phi0, ad.online], axis=1), appended=int(msg["appended"]))
        else:
            ad.online = cols
            ad._set_basis(np.concatenate([ad.Phi0, ad.online], axis=1), appended=None)
    if msg.get("K_ref") is not None:  # nonlinear: the FOM refactorised in the fallback; the check operator follows
        fom = ad.fom
        Kd = _unpack(msg["K_ref"], shm_buf)
        import scipy.sparse as sp

        ns = fom._native.nsolid if fom._native is not None else None
        if ns is not None:
            fom.K_ref = sp.csr_matrix((Kd, ns.indices, ns.indptr), shape=(fom.solid.n_dof,) * 2)
            fom._native.stepper.set_K_ref(np.ascontiguousarray(fom._native._pattern_data(fom.K_ref), float))
        else:
            fom.K_ref = sp.csr_matrix((Kd, msg["K_indices"], msg["K_indptr"]), shape=(fom.solid.n_dof,) * 2)
        fom._ops = {}
        fom.n_refactor = int(msg["n_refactor"])


def _prev_sets(ad, prev: dict):
    """Active and slipping faces of a recorded substep, as :meth:`AdaptiveDynamicROM._dual_due` remembers them
    (the contact evaluation of :meth:`check_substep`, without the rest of the check)."""
    rom, c = ad.rom, ad.ind_contact
    if prev["x0"].size != rom.B.shape[1]:  # recorded in another basis: a fallback since (the full dual norm is due)
        return None
    sch = prev["sch"]
    h, ce = sch["h"], sch["ce"]
    ad._sync_options(c)
    c.restore(prev["contact"])
    c.sel = None if prev["sel"] is None else np.array(prev["sel"])
    ul = rom.Bc @ (prev["x0"] + ce * prev["D"])
    c.evaluate_local(ul, ce * prev["tl"], False, h=ce * h)
    info = c.last_info
    return (tuple(int(a) > 0 for a in info.get("n_active", [])), tuple(int(s) > 0 for s in info.get("n_slip", [])))


def _worker_main(conn, idx: int, cpus: list, threads: int, ring_bufs: list, basis_buf_holder: dict) -> None:
    try:
        os.sched_setaffinity(0, set(cpus))
    except OSError:
        pass
    limit_threads(threads)
    ad = _FORK_AD
    ad.rom._native = None  # the worker never steps the ROM
    ad.async_verifier = None
    if not ad.linear:  # the check of the nonlinear model does not use the ECSW quadrature of the ROM
        ad._set_basis_nonlinear = lambda Phi: None
    gen = 0
    shms: dict = {}
    while True:
        msgs = [conn.recv()]
        while conn.poll():
            msgs.append(conn.recv())
        newest = max([m[1] for m in msgs if m[0] == "basis"], default=gen)
        for m in msgs:
            kind = m[0]
            if kind == "stop":
                for s in shms.values():
                    s.close()
                conn.send(("stopped", idx, dict(ad.stats)))
                return
            if kind == "basis":
                _, g, msg = m
                buf = None
                if msg.get("shm"):
                    s = shared_memory.SharedMemory(name=msg["shm"])  # the main process unlinks it (the
                    shms[msg["shm"]] = s                                 # forked workers share its resource tracker)
                    buf = s.buf
                t0 = time.perf_counter()
                _apply_basis(ad, msg, buf)
                if msg.get("shm"):
                    shms.pop(msg["shm"]).close()
                gen = g
                conn.send(("basis_ok", g, idx, time.perf_counter() - t0))
                continue
            _, g, k, slot, packed, ctx = m
            if g < max(gen, newest):  # discarded by a rollback: not checked
                conn.send(("skip", g, k, idx))
                continue
            t0 = time.perf_counter()
            try:
                recs = _unpack(packed, ring_bufs[slot], copy_=False)
                ad.s.force_ref, ad.s.force_tol_rel = ctx["force_ref"], ctx["force_tol_rel"]
                rc = ad.rom.contact
                rc.eps_n, rc.eps_t = ctx["eps_n"], ctx["eps_t"]
                rc.tangential_damping_time = ctx["tau_t"]
                ad.rom.dt, ad.rom.beta, ad.rom.beta_auto = ctx["dt"], ctx["beta"], ctx["beta_auto"]
                ad.stats["steps"], ad._last_fallback = k, ctx["last_fallback"]
                if not ad.linear:
                    ad._nl_prev_sets = None if recs.get("prev") is None else _prev_sets(ad, recs["prev"])
                es0, sc0 = ad.stats["exact_solves"], ad.stats["substeps_checked"]
                checks = [ad.check_substep(rc_) for rc_ in recs["recs"]]
                out = ("res", g, k, idx, checks, time.perf_counter() - t0,
                       {"exact_solves": ad.stats["exact_solves"] - es0,
                        "substeps_checked": ad.stats["substeps_checked"] - sc0})
            except Exception as e:  # noqa: BLE001 - reported to the main process (an error there if not stale)
                out = ("error", g, k, idx, repr(e), time.perf_counter() - t0)
            conn.send(out)


# ------------------------------------------------------------------ the verifier (main process)
class AsyncVerifier:
    """Asynchronous verification of the steps of ``ad`` (an :class:`AdaptiveDynamicROM`; module docstring).

    ``n_workers`` worker processes with ``threads`` threads each (None: the free physical cores shared equally),
    ``window`` the largest number of control steps the main process runs ahead of the verified ones (the output
    delay). ``pin`` pins the main process and the workers to their cores."""

    def __init__(self, ad, n_workers: int = 3, threads: int | None = None, window: int = 32, pin: bool = True,
                 slot_bytes: int | None = None) -> None:
        s = ad.s
        if not s.adapt or s.decision != "linearised" or s.reference_local:
            raise ValueError("asynchronous verification needs adapt=True, decision='linearised', no reference_local")
        self.ad, self.rom = ad, ad.rom
        self.n_workers, self.window, self.pin = int(n_workers), max(1, int(window)), bool(pin)
        self.plan = core_plan(self.n_workers, threads)
        self.slot_bytes = slot_bytes
        self.started = False
        self.gen = 0
        self.k_next = 0          # next step the main process computes
        self.verified = 0        # every step before this one is verified
        self.emitted_upto = 0
        self.slots: dict = {}    # step -> data of the step (start state, records, pads, ...)
        self.results: dict = {}  # step -> checks (current generation)
        self.queue: list = []    # jobs not yet sent to a worker
        self.forced = None       # step to replay with the FOM after a rollback
        self.emitted: list = []  # verified outputs, in order: (step, wall time, output row)
        self.outs: dict = {}     # step -> output row of the scene after the step (speculative until verified)
        self.on_emit = None
        self.stats = {"steps_main": 0, "main_step_s": 0.0, "main_compute_s": 0.0, "wait_s": 0.0, "rollbacks": 0,
                      "discarded_steps": 0, "discarded_main_s": 0.0, "discarded_check_s": 0.0, "fom_sync": 0,
                      "drain_wait_s": 0.0, "fallback_s": 0.0, "broadcast_s": 0.0, "checks_received": 0,
                      "check_s": 0.0, "stale_results": 0, "skipped_jobs": 0, "python_reruns": 0, "start_state_s": 0.0,
                      "rom_step_s": 0.0,
                      "pack_s": 0.0, "decide_s": 0.0, "rollback_lost": [], "delay_steps": [], "delay_wall_s": [],
                      "main_step_times": [], "replay_mismatch": 0}
        self._last_nref = int(getattr(ad.fom, "n_refactor", 0))
        self._rb_t0 = None
        self._rb_info = None
        self._verified_last_k, self._verified_last_rec = None, None
        self._basis_gen: dict = {}
        self._pending_basis: dict = {}  # shm name -> (SharedMemory, workers that have not acknowledged)
        self.loop_compute: list = []  # driver: wall time of each speculative iteration without waits [s]
        self.check_log: list = []     # (step, generation, worker, check wall time [s], new column solves) per result
        self.step_log: list = []      # (step, main time, ROM step time [s], reduced size) per speculative step

    # -------------------------------------------------------------- processes
    def start(self) -> None:
        global _FORK_AD
        if self.started:
            return
        ctx = mp.get_context("fork")
        nslot = self.window + 2
        sb = int(self.slot_bytes or 0)
        if sb <= 0:  # room for a step with several substeps (each record carries a contact snapshot)
            s0 = self.ad._state()
            sb = max(8 << 20, 6 * sum(a.nbytes for v in s0["contact"].values() if isinstance(v, list)
                                      for a in v if isinstance(a, np.ndarray)))
        self.ring = [shared_memory.SharedMemory(create=True, size=sb) for _ in range(nslot)]
        self.ring_bufs = [r.buf for r in self.ring]
        self.conns, self.procs = [], []
        self.outstanding = [0] * self.n_workers
        _FORK_AD = self.ad
        self._r_sent = self.ad.Phi0.shape[1] + self.ad.online.shape[1]  # the basis the forked workers hold
        self._last_nref = int(getattr(self.ad.fom, "n_refactor", 0))
        for i, cpus in enumerate(self.plan["workers"]):
            a, b = ctx.Pipe(duplex=True)
            p = ctx.Process(target=_worker_main, args=(b, i, cpus, self.plan["threads"], self.ring_bufs, {}),
                            daemon=True)
            p.start()
            b.close()
            self.conns.append(a)
            self.procs.append(p)
        _FORK_AD = None
        self._affinity_before = os.sched_getaffinity(0)
        if self.pin:
            try:
                os.sched_setaffinity(0, set(self.plan["main"]))
            except OSError:
                pass
        self.started = True

    def close(self) -> None:
        if not getattr(self, "started", False):
            return
        for c in self.conns:
            try:
                c.send(("stop",))
            except (BrokenPipeError, OSError):
                pass
        self.worker_stats = []
        for c, p in zip(self.conns, self.procs):
            try:
                while True:
                    if not c.poll(30):
                        break
                    m = c.recv()
                    if m[0] == "stopped":
                        self.worker_stats.append(m[2])
                        break
            except (EOFError, OSError):
                pass
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        for r in self.ring:
            r.close()
            r.unlink()
        for s, _ in self._pending_basis.values():
            s.close()
            s.unlink()
        self._pending_basis = {}
        try:  # the main process gets its CPUs back
            os.sched_setaffinity(0, self._affinity_before)
        except (OSError, AttributeError):
            pass
        self.started = False

    # -------------------------------------------------------------- messages
    def _ctx(self, k: int) -> dict:
        ad, rom = self.ad, self.rom
        rc = rom.contact
        return {"force_ref": ad.s.force_ref, "force_tol_rel": ad.s.force_tol_rel, "eps_n": rc.eps_n.copy(),
                "eps_t": rc.eps_t.copy(), "tau_t": rc.tangential_damping_time, "dt": rom.dt, "beta": rom.beta,
                "beta_auto": rom.beta_auto, "last_fallback": ad._last_fallback}

    def _dispatch(self) -> None:
        while self.queue:
            w = int(np.argmin(self.outstanding))
            if self.outstanding[w] >= MAX_OUTSTANDING:
                return
            job = self.queue.pop(0)
            self.conns[w].send(job)
            self.outstanding[w] += 1

    def _receive(self, timeout: float | None) -> int:
        """Receive what the workers sent (wait up to ``timeout``; None: until something arrives)."""
        t0 = time.perf_counter()
        ready = mp_wait(self.conns, timeout)
        n = 0
        for c in ready:
            while c.poll():
                m = c.recv()
                n += 1
                kind = m[0]
                if kind == "res":
                    _, g, k, w, checks, dt, st = m
                    self.outstanding[w] -= 1
                    self.check_log.append((k, g, w, dt, st.get("exact_solves", 0)))
                    self.stats["check_s"] += dt
                    self.ad.stats["exact_solves"] += st["exact_solves"]
                    if g == self.gen and k in self.slots and k >= self.verified:
                        self.results[k] = checks
                        self.slots[k]["check_s"] = dt
                        self.slots[k]["t_checked"] = time.perf_counter()
                        self.stats["checks_received"] += 1
                    else:
                        self.stats["stale_results"] += 1
                        self.stats["discarded_check_s"] += dt
                elif kind == "skip":
                    self.outstanding[m[3]] -= 1
                    self.stats["skipped_jobs"] += 1
                elif kind == "error":
                    _, g, k, w, err, dt = m
                    self.outstanding[w] -= 1
                    if g == self.gen and k in self.slots:
                        raise RuntimeError(f"check of step {k} failed in worker {w}: {err}")
                    self.stats["stale_results"] += 1
                elif kind == "basis_ok":
                    _, g, w, dt = m
                    for name, (s, left) in list(self._pending_basis.items()):
                        if g >= self._basis_gen.get(name, 0):
                            left.discard(w)
                            if not left:
                                s.close()
                                s.unlink()
                                del self._pending_basis[name]
        self._dispatch()
        return n

    # -------------------------------------------------------------- decisions in step order
    def _process(self) -> None:
        ad, rom = self.ad, self.rom
        while self.verified in self.results:
            k = self.verified
            checks = self.results.pop(k)
            sl = self.slots[k]
            assert ad.stats["steps"] == k, (ad.stats["steps"], k)
            t0 = time.perf_counter()
            accept, rec = ad._assemble_record(checks, sl["s0"])
            self.stats["decide_s"] += time.perf_counter() - t0
            ad.stats["check_s"] += sum(c["check_s"] for c in checks)
            ad.stats["substeps_checked"] += len(checks)
            if not accept:
                sl["rec"] = rec
                raise Rollback(k, rec)
            if not ad.linear and ad.stats["steps"] % 10 == 0:  # ECSW training sample (accepted ROM state)
                from .adaptive_dynamic import ECSW_WINDOW

                ad.ecsw_states.append(rom.B @ sl["z1"])
                ad.ecsw_states = ad.ecsw_states[-ECSW_WINDOW:]
            ad.records.append(rec)
            ad.stats["steps"] += 1
            self._verify(k)

    def _verify(self, k: int) -> None:
        sl = self.slots.pop(k)
        self.verified = k + 1
        self._verified_last_k, self._verified_last_rec = k, sl.get("last_rec")
        self.stats["delay_steps"].append(self.k_next - 1 - k)
        self.stats["delay_wall_s"].append(time.perf_counter() - sl["t_done"])

    def flush_emit(self) -> None:
        """Emit the verified outputs not emitted yet (in step order)."""
        while self.emitted_upto < self.verified and self.emitted_upto in self.outs:
            k = self.emitted_upto
            row = self.outs.pop(k)
            self.emitted.append((k, time.perf_counter(), row))
            if self.on_emit is not None:
                self.on_emit(k, row)
            self.emitted_upto += 1

    def poll(self) -> None:
        """Non-blocking: take the results that arrived, decide in order, wait while the window is full."""
        self._receive(0.0)
        self._process()
        while self.k_next - self.verified >= self.window:
            t0 = time.perf_counter()
            self._receive(None)
            self.stats["wait_s"] += time.perf_counter() - t0
            self._process()

    def drain(self, upto: int | None = None) -> None:
        """Wait until every step before ``upto`` (default: all computed steps) is verified."""
        upto = self.k_next if upto is None else upto
        self._receive(0.0)
        self._process()
        while self.verified < upto:
            t0 = time.perf_counter()
            self._receive(None)
            dt = time.perf_counter() - t0
            self.stats["wait_s"] += dt
            self.stats["drain_wait_s"] += dt
            self._process()

    # -------------------------------------------------------------- rollback
    def rollback(self, k: int, rec: dict) -> None:
        """Discard every step from ``k`` on (their checks in flight are ignored); step ``k`` is replayed by the FOM."""
        self._rb_t0 = time.perf_counter()
        lost_main = sum(sl.get("t_main", 0.0) for j, sl in self.slots.items() if j > k)
        n_disc = self.k_next - 1 - k
        self.gen += 1
        self.queue = []
        for j in [j for j in self.slots if j > k]:
            del self.slots[j]
        for j in [j for j in self.results if j >= k]:
            del self.results[j]
        for j in [j for j in self.outs if j >= k]:
            del self.outs[j]
        self.slots[k]["rec"] = rec
        self.forced = k
        self.k_next = k
        self._restore_start(k)  # the scene may read the object before it steps (e.g. its force scale)
        for c in self.conns:  # the workers drop the queued checks of the discarded steps
            c.send(("basis", self.gen, {"online": None}))
        self.stats["rollbacks"] += 1
        self.stats["discarded_steps"] += n_disc
        self.stats["discarded_main_s"] += lost_main
        self._rb_info = {"k": k, "discarded": n_disc, "discarded_main_s": lost_main,
                         "wait_before_s": time.perf_counter() - self.slots[k]["t_done"]}

    # -------------------------------------------------------------- the step (called through ad.step)
    def step(self, pads, support=None):
        if not self.started:
            self.start()
        t0 = time.perf_counter()
        ad, rom = self.ad, self.rom
        k = self.k_next
        if self.forced is not None:
            st = self._replay(pads, support)
        else:
            st = self._speculative(pads, support, k)
        dt = time.perf_counter() - t0
        info = getattr(st, "info", None)
        if isinstance(info, dict):
            info["wall_rom_s"] = info.get("wall_s", 0.0)
            info["wall_s"] = dt
        return st

    def _same_faces(self, a, b) -> bool:
        if (a is None) != (b is None):
            return False
        if a is None:
            return True
        fa = a if isinstance(a, (list, tuple)) else [a]
        fb = b if isinstance(b, (list, tuple)) else [b]
        if len(fa) != len(fb):
            return False
        for x, y in zip(fa, fb):
            if not (np.array_equal(np.asarray(x.center), np.asarray(y.center)) and np.array_equal(np.asarray(x.R), np.asarray(y.R))):
                return False
        return True

    def _restore_start(self, k: int) -> None:
        """The ROM at the start of step ``k`` (the counters as after its ROM step, as the inline fallback has them)."""
        sl, rom = self.slots[k], self.rom
        self.ad._restore(sl["s0"])
        rom.contact.missed = sl["post"]["missed"]
        rom.stats, rom.dyn_stats = copy.deepcopy(sl["post"]["stats"]), copy.deepcopy(sl["post"]["dyn_stats"])

    def _replay(self, pads, support):
        """Step ``k`` after the rollback: the FOM step from the start state of step ``k`` and the enrichment, exactly
        the inline fallback of a step whose check failed."""
        ad, rom = self.ad, self.rom
        k = self.forced
        self.forced = None
        sl = self.slots[k]
        if not (self._same_faces(pads, sl["pads"]) and self._same_faces(support, sl["support"])):
            self.stats["replay_mismatch"] += 1
            raise ReplayMismatch(f"step {k}: the replayed controller gave other pad targets than the first pass")
        self._restore_start(k)
        assert ad.stats["steps"] == k
        t0 = time.perf_counter()
        ad.inside = True
        try:
            st = ad._fallback(sl["s0"], pads, support, sl["rec"])
        finally:
            ad.inside = False
        ad.records.append(sl["rec"])
        ad.stats["steps"] += 1
        tf = time.perf_counter() - t0
        self.stats["fallback_s"] += tf
        self.k_next = k + 1
        sl["t_done"] = time.perf_counter()
        sl.pop("last_rec", None)  # step k is the FOM's now: no checked record (the next steps take the full dual norm)
        self._verify(k)
        tb = self._broadcast()
        if self._rb_info is not None:
            info = dict(self._rb_info, fom_s=tf, broadcast_s=tb, total_s=time.perf_counter() - self._rb_t0)
            self.stats["rollback_lost"].append(info)
            self._rb_info = None
        return st

    def _speculative(self, pads, support, k: int):
        ad, rom = self.ad, self.rom
        from .adaptive_dynamic import _base_step

        t_start = time.perf_counter()
        ad.inside = True
        try:
            s0 = ad._start_state(pads, support)
            t0 = time.perf_counter()
            native = rom._native
            st, recs, rom_failed = None, None, None
            try:
                if native is not None:
                    st = _base_step(rom, pads, support)
                    n_sub = int(st.info.get("substeps", 1))
                    recs = [ad._single_substep_record(s0)] if n_sub == 1 else None
                if recs is None:
                    if st is not None:
                        ad._restore(s0, stats=True)
                        ad.stats["python_reruns"] += 1
                        self.stats["python_reruns"] += 1
                    rom._native, rom._substep_record = None, []
                    try:
                        st = _base_step(rom, pads, support)
                    finally:
                        recs, rom._substep_record, rom._native = rom._substep_record, None, native
            except (PhysicsStepError, InvertedElementError) as e:
                rom_failed = str(e)
                rom._native, rom._substep_record = native, None
                ad._restore(s0, stats=True)
            ad.stats["rom_s"] += time.perf_counter() - t0
            ga = rom_failed is None and any(rc["sch"]["ga"] for rc in recs)
            if rom_failed is not None or ga:  # the FOM in any case: wait for every earlier step, then the FOM
                return self._sync_fallback(s0, pads, support, k, rom_failed, len(recs or []), t_start)
            t1 = time.perf_counter()
            self.stats["start_state_s"] += t0 - t_start
            self.stats["rom_step_s"] += t1 - t0
            post = {"missed": rom.contact.missed, "stats": copy.deepcopy(rom.stats),
                    "dyn_stats": copy.deepcopy(rom.dyn_stats)}
            sl = {"s0": s0, "pads": pads, "support": support, "post": post, "z1": rom.z.copy(), "t_done": 0.0}
            payload = {"recs": recs}
            if not ad.linear:  # the active / slipping faces of the previous checked substep (_dual_due)
                prev = self.slots.get(k - 1)
                payload["prev"] = prev["last_rec"] if prev is not None else self._last_rec_verified(k)
            sl["last_rec"] = recs[-1]
            slot = k % len(self.ring)
            packed = _pack(payload, self.ring_bufs[slot], [0], [0])
            t2 = time.perf_counter()
            self.stats["pack_s"] += t2 - t1
            self.slots[k] = sl
            self.queue.append(("job", self.gen, k, slot, packed, self._ctx(k)))
            self._dispatch()
            self.k_next = k + 1
            sl["t_done"] = time.perf_counter()
            sl["t_main"] = sl["t_done"] - t_start
            self.stats["steps_main"] += 1
            self.stats["main_compute_s"] += sl["t_main"]
            self.stats["main_step_times"].append(sl["t_main"])
            self.step_log.append((k, sl["t_main"], t1 - t0, int(rom.B.shape[1])))
            return st
        finally:
            ad.inside = False

    def _last_rec_verified(self, k: int):
        """The last substep record of step ``k - 1`` when it is no longer in the slots (verified): kept aside."""
        return self._verified_last_rec if getattr(self, "_verified_last_k", None) == k - 1 else None

    def _sync_fallback(self, s0, pads, support, k, rom_failed, n_sub, t_start):
        """Impact substeps and failed ROM steps: as the inline path, after every earlier step is verified."""
        ad, rom = self.ad, self.rom
        t0 = time.perf_counter()
        self.drain(k)  # may raise Rollback for an earlier step
        self.stats["fom_sync"] += 1
        if rom_failed is not None:
            rec = {"t_step": ad.stats["steps"], "substeps": 0, "accept": False, "fom_called": False,
                   "eta_E": np.inf, "bound_F": np.inf, "bound_F_energy": np.inf,
                   "tol_F": ad.s.force_tol_rel * ad.force_ref(), "monotone": False, "rigorous": False,
                   "n_slip": 0, "exact": False, "check_s": 0.0, "r": int(rom.Phi.shape[1]),
                   "global_bound": ad.global_bound, "rom_failed": rom_failed, "regime": "rom_failed"}
            ad.stats["rom_failures"] = ad.stats.get("rom_failures", 0) + 1
        else:
            rec = {"t_step": ad.stats["steps"], "substeps": n_sub, "accept": False, "fom_called": False,
                   "eta_E": np.nan, "bound_F": np.inf, "bound_F_energy": np.nan, "tol_F": ad.s.force_tol_rel
                   * ad.force_ref(), "monotone": False, "rigorous": False, "solves_fom": False, "n_slip": 0,
                   "exact": False, "check_s": 0.0, "r": int(rom.Phi.shape[1]), "global_bound": ad.global_bound,
                   "ga": True, "regime": "impact", "trigger_fallback": "impact"}
        tf = time.perf_counter()
        st = ad._fallback(s0, pads, support, rec)
        ad.records.append(rec)
        ad.stats["steps"] += 1
        self.stats["fallback_s"] += time.perf_counter() - tf
        self.k_next = k + 1
        self.slots[k] = {"t_done": time.perf_counter()}
        self._verify(k)
        self._broadcast()
        return st

    def _broadcast(self) -> float:
        """Send the basis after a fallback (and the nonlinear FOM's reference operator if it changed) to every
        worker, through a shared-memory block; a new generation (in-flight checks of the old one are ignored)."""
        t0 = time.perf_counter()
        ad = self.ad
        self.gen += 1
        info = ad.records[-1] if ad.records else {}
        compressed = bool(info.get("compressed", False))
        arrays: dict = {}
        msg = {"appended": 0, "online": None}
        r_sent = self._r_sent
        r_now = ad.Phi0.shape[1] + ad.online.shape[1]
        if compressed or r_now < r_sent:
            arrays["online"] = np.ascontiguousarray(ad.online)
        elif r_now > r_sent:
            arrays["online"] = np.ascontiguousarray(ad.online[:, r_sent - ad.Phi0.shape[1]:])
            msg["appended"] = r_now - r_sent
        self._r_sent = r_now
        nref = int(getattr(ad.fom, "n_refactor", 0))
        if not ad.linear and nref != self._last_nref:
            import scipy.sparse as sp

            K = sp.csr_matrix(ad.fom.K_ref)
            arrays["K_ref"] = np.ascontiguousarray(K.data)
            msg["K_indices"], msg["K_indptr"] = K.indices, K.indptr
            msg["n_refactor"] = nref
            self._last_nref = nref
        if arrays:
            size = sum(a.nbytes for a in arrays.values()) + 64 * (len(arrays) + 1)
            shm = shared_memory.SharedMemory(create=True, size=max(size, 64))
            st = [0]
            for key, a in arrays.items():
                msg[key] = _pack(a, shm.buf, st, [0]) if a.nbytes >= SHM_MIN_BYTES else a
            msg["shm"] = shm.name
            self._basis_gen[shm.name] = self.gen
            self._pending_basis[shm.name] = (shm, set(range(self.n_workers)))
        for c in self.conns:
            c.send(("basis", self.gen, msg))
        dt = time.perf_counter() - t0
        self.stats["broadcast_s"] += dt
        return dt

    # -------------------------------------------------------------- summary
    def summary(self) -> dict:
        s = dict(self.stats)
        mt = np.asarray(s.pop("main_step_times"), float)
        lc = np.asarray(self.loop_compute, float)
        ds = np.asarray(s.pop("delay_steps"), float)
        dw = np.asarray(s.pop("delay_wall_s"), float)
        q = lambda a, p: float(np.percentile(a, p)) if a.size else float("nan")
        s.update({"n_workers": self.n_workers, "threads_per_worker": self.plan["threads"], "window": self.window,
                  "cpus_main": self.plan["main"], "cpus_workers": self.plan["workers"],
                  "main_step_ms_median": 1e3 * q(mt, 50), "main_step_ms_mean": 1e3 * float(mt.mean()) if mt.size else None,
                  "main_step_ms_p90": 1e3 * q(mt, 90),
                  "loop_ms_median": 1e3 * q(lc, 50), "loop_ms_mean": 1e3 * float(lc.mean()) if lc.size else None,
                  "loop_s_total": float(lc.sum()), "loop_steps": int(lc.size),
                  "delay_steps_median": q(ds, 50), "delay_steps_max": float(ds.max()) if ds.size else None,
                  "delay_wall_s_median": q(dw, 50), "delay_wall_s_max": float(dw.max()) if dw.size else None,
                  "check_ms_per_check": 1e3 * s["check_s"] / max(1, s["checks_received"] + s["stale_results"])})
        lost = s["rollback_lost"]
        if lost:
            s["rollback_lost_total_s_median"] = float(np.median([x["total_s"] for x in lost]))
            s["rollback_lost_waste_s_median"] = float(np.median([x["discarded_main_s"] + x["wait_before_s"]
                                                                 for x in lost]))
            s["rollback_fom_s_median"] = float(np.median([x["fom_s"] for x in lost]))
        if hasattr(self, "worker_stats"):
            s["worker_stats"] = self.worker_stats
        # per speculative step: step, main time [ms], ROM step [ms], reduced size; per check: step, worker, wall [ms]
        s["step_log"] = [[int(k), round(1e3 * a, 4), round(1e3 * b, 4), int(n)] for k, a, b, n in self.step_log]
        s["check_log"] = [[int(k), int(w), round(1e3 * dt, 3)] for k, g, w, dt, _ in self.check_log]
        return s


# ------------------------------------------------------------------ scene adapter: ObjectGraspSim
_SCENE_SKIP = {"physics", "log", "arm", "pads", "settings", "_path", "_path_s"}


def scene_checkpoint(sim) -> dict:
    """Controller state of an :class:`~src.grasp.object_grasp.ObjectGraspSim` (everything but the physics, the
    constant robot model and the logs, whose lengths are kept)."""
    d = {}
    for k, v in sim.__dict__.items():
        if k in _SCENE_SKIP:
            continue
        if isinstance(v, np.ndarray):
            d[k] = v.copy()
        elif isinstance(v, (list, dict, set)):
            d[k] = copy.deepcopy(v)
        else:
            d[k] = v
    return {"attrs": d, "log_len": {k: len(v) for k, v in sim.log.items()}}


def scene_restore(sim, ck: dict) -> None:
    for k, v in ck["attrs"].items():
        setattr(sim, k, v.copy() if isinstance(v, np.ndarray) else (copy.deepcopy(v) if isinstance(v, (list, dict, set)) else v))
    for k, n in ck["log_len"].items():
        del sim.log[k][n:]


def grasp_output(sim) -> dict:
    """Output row of a grasp step (the controller outputs and the object state the scene emits)."""
    st = sim.state
    rom = sim.physics
    return {"t": sim.t, "phase": sim.phase, "q": np.array(sim.q), "gap": sim.gap,
            "F": {k: float(b.normal) for k, b in st.forces.items()}, "center": np.array(st.center),
            "z": np.array(rom.z), "frame_Q": np.array(rom.frame_Q), "frame_p": np.array(rom.frame_p)}


def run_async(sim, verifier: AsyncVerifier, t_max: float = 30.0, checkpoint=scene_checkpoint,
              restore=scene_restore, output=grasp_output, callback=None) -> dict:
    """Run a scene with the asynchronous verification (``sim.step()`` steps the physics once, ``sim.done``, ``sim.t``).
    Returns the timing of the run."""
    ad = verifier.ad
    ad.async_verifier = verifier
    verifier.start()
    ckpts: dict = {}
    t0 = time.perf_counter()
    try:
        while True:
            try:
                if sim.done or not sim.t < t_max:  # the end condition of ObjectGraspSim.run
                    verifier.drain()
                    verifier.flush_emit()
                    if sim.done or not sim.t < t_max:
                        break
                    continue
                k = verifier.k_next
                ti = time.perf_counter()
                st0 = verifier.stats
                w0 = st0["wait_s"] + st0["fallback_s"] + st0["broadcast_s"]
                n0 = st0["steps_main"]
                ckpts[k] = (checkpoint(sim), ad.s.force_ref, ad.s.force_tol_rel)
                for j in [j for j in ckpts if j < verifier.verified]:
                    del ckpts[j]
                sim.step()
                if verifier.k_next == k + 1:
                    verifier.outs[k] = output(sim)
                verifier.poll()
                verifier.flush_emit()
                if st0["steps_main"] == n0 + 1:  # a speculative step: the main loop's own time, waits excluded
                    verifier.loop_compute.append(time.perf_counter() - ti
                                                 - (st0["wait_s"] + st0["fallback_s"] + st0["broadcast_s"] - w0))
                if callback is not None:
                    callback(sim)
            except Rollback as rb:
                ck, ad.s.force_ref, ad.s.force_tol_rel = ckpts[rb.k]
                restore(sim, ck)
                for j in [j for j in ckpts if j > rb.k]:
                    del ckpts[j]
                verifier.rollback(rb.k, rb.rec)
    finally:
        wall = time.perf_counter() - t0
        ad.async_verifier = None
        verifier.close()
    return {"wall_s": wall, "sim_t": float(sim.t)}
