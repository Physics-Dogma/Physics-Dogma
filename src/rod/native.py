"""Native path of the rod engine: :class:`NativeRodSystem` runs the step of :class:`~src.rod.system.RodSystem` in C++
(``cpp/rod``, module ``src/rod/_rod_native*.so``, built by ``python scripts/build/build_rod_native.py``).

The setup (rest lengths, natural strains, masses, initial frames) is the Python reference's; the per-step physics
(frames, energies, forces, Newton, line search, step cutting, band LU, GMRES with rod-rod coupling, condensed
stiffness) is the C++ engine. Results match the Python reference to the Newton tolerance (``tests/test_rod_native.py``).
``RSIM_ROD_NATIVE=0`` selects the Python reference in :func:`make_rod_system`.
"""

from __future__ import annotations

import os

import numpy as np

from .system import Clamp, NewtonSettings, RodStepError, RodSystem

try:
    from . import _rod_native as _N
except ImportError:  # pragma: no cover
    _N = None


def available() -> bool:
    return _N is not None


class NativeRodSystem(RodSystem):
    """:class:`RodSystem` with the step in C++ (same constructor and interface)."""

    def __init__(self, rods, *, threads: int = 0, **kw) -> None:
        if _N is None:
            raise ImportError("src/rod/_rod_native is not built (python scripts/build/build_rod_native.py)")
        super().__init__(rods, **kw)
        self.threads = int(threads)
        self._group_pose = None
        self.eng = _N.Engine()
        for k, r in enumerate(self.rods):
            x = self.x_of(k)
            self.eng.add_rod(np.ascontiguousarray(x), np.ascontiguousarray(self.d1[k]), np.ascontiguousarray(r["l_bar"]),
                             np.ascontiguousarray(r["kbar"].ravel()), np.ascontiguousarray(r["mbar"]), r["EA"], r["EI"],
                             r["GJ"], r["rhoA"], r["radius"], r["rot_inertia"])
        self._push_params()

    def _push_params(self) -> None:
        cp, ns = self.cp, self.ns
        air = self.air is not None
        rho_a, mu_a = (self.air if air else (1.2, 1.8e-5))
        self.eng.set_params(np.asarray(self.gravity, float), air, float(rho_a), float(mu_a), int(cp.n_quad), float(cp.delta_s),
                            float(cp.nu), float(cp.k_rod), float(cp.mu_rod), int(cp.self_skip), float(cp.reach), float(ns.rtol),
                            int(ns.max_iter), int(ns.max_cut), int(ns.ls_max), self.threads,
                            float(getattr(cp, 'skin', 2e-4)), int(ns.min_cut))

    def add_body(self, box) -> int:
        b = super().add_body(box)
        self.eng.add_box(box.c, np.ascontiguousarray(box.R), box.half, float(box.rounding), float(box.k_line), float(box.mu))
        return b

    def add_clamp(self, cl: Clamp) -> int:
        c = super().add_clamp(cl)
        self.eng.add_clamp(cl.rod, cl.X_local[0], cl.X_local[1], cl.m1_local, np.ascontiguousarray(cl.R), cl.p, int(cl.end))
        if cl.ref is not None:
            self.eng.set_clamp_ref(c, np.asarray(cl.ref, float))
        return c

    def step(self, dt: float) -> dict:
        self._push_params()
        for b, box in enumerate(self.bodies):
            self.eng.set_box_start(b, box.c0, np.ascontiguousarray(box.R0))
            self.eng.set_box_pose(b, box.c, np.ascontiguousarray(box.R))
            self.eng.set_box_active(b, bool(box.active))
            self.eng.set_box_material(b, float(box.k_line), float(box.mu), float(box.nu))
        grouped = self._group_pose is not None
        if grouped:
            self.eng.set_all_clamps_pose(np.ascontiguousarray(self._group_pose[0]), np.asarray(self._group_pose[1], float))
            self._group_pose = None
        else:
            for c, cl in enumerate(self.clamps):
                self.eng.set_clamp_pose(c, np.ascontiguousarray(cl.R), cl.p)
                if cl.ref is not None:
                    self.eng.set_clamp_ref(c, np.asarray(cl.ref, float))
        try:
            d = self.eng.step(float(dt))
        except RuntimeError as e:
            dump = os.environ.get("RSIM_ROD_DUMP")
            if dump:                       # debugging: the state before the failed step, to replay it with the reference
                import pickle

                self.sync_frames_force()
                pickle.dump({"q": self.eng.get_q(), "v": self.eng.get_v(), "d1": self.d1, "tang": self.tang, "ref": self.ref,
                             "bodies": [(b.c0, b.R0, b.c, b.R) for b in self.bodies], "dt": dt}, open(dump, "wb"))
            raise RodStepError(str(e)) from None
        self.q = self.eng.get_q()
        self.v = self.eng.get_v()
        self.t = self.eng.t
        for b in self.bodies:
            b.commit()
        if not grouped:
            for c in self.clamps:
                c.commit()
        info = dict(d)
        info["body_F"] = list(d["body_F"])
        info["body_T"] = list(d["body_T"])
        info["clamp_wrench"] = list(zip(d["clamp_F"], d["clamp_T"]))
        info["stats"] = {"pen_max": d["pen_max"], "n_contact": d["n_contact"], "pen_rr": d["pen_rr"], "n_rr": d["n_rr"]}
        self.last = info
        self._frames_synced = False
        return info

    def set_all_clamp_poses(self, R, p) -> None:
        # the engine holds the clamp poses (and saves them in its state); the Python clamp objects are not updated
        self._group_pose = (np.asarray(R, float), np.asarray(p, float))

    def sync_frames_force(self) -> None:
        self._frames_synced = False
        self.sync_frames()

    def sync_frames(self) -> None:
        if getattr(self, "_frames_synced", True):
            return
        for k in range(len(self.rods)):
            d1, t, ref = self.eng.frames(k)
            self.d1[k], self.tang[k], self.ref[k] = d1, t, ref
        self._frames_synced = True

    def get_state(self) -> dict:
        return {"eng": self.eng.get_state(), "q": self.eng.get_q(), "v": self.eng.get_v(), "t": self.eng.t,
                "bodies": [(b.c0.copy(), b.R0.copy(), b.c.copy(), b.R.copy()) for b in self.bodies],
                "clamps": [(c.R0.copy(), c.p0.copy(), c.R.copy(), c.p.copy()) for c in self.clamps]}

    def set_state(self, s: dict) -> None:
        self.eng.set_state(s["eng"])
        self.q, self.v, self.t = s["q"].copy(), s["v"].copy(), s["t"]
        for b, (c0, R0, c, R) in zip(self.bodies, s["bodies"]):
            b.c0, b.R0, b.c, b.R = c0.copy(), R0.copy(), c.copy(), R.copy()
        for cl, (R0, p0, R, p) in zip(self.clamps, s["clamps"]):
            cl.R0, cl.p0, cl.R, cl.p = R0.copy(), p0.copy(), R.copy(), p.copy()
        self._frames_synced = False

    def set_qv(self, q, v) -> None:
        """Overwrite positions and velocities (setup only: the frames are the current ones)."""
        self.eng.set_q(np.ascontiguousarray(q, float))
        self.eng.set_v(np.ascontiguousarray(v, float))
        self.q, self.v = np.asarray(q, float).copy(), np.asarray(v, float).copy()

    def condensed_stiffness(self, bodies, info=None) -> np.ndarray:
        return self.eng.condensed_stiffness([int(b) for b in bodies])

    def energies(self) -> dict:
        Ek, Eg, Ee, Et = self.eng.energies()
        return {"kinetic": Ek, "gravity": Eg, "elastic": Ee, "total": Et}


def default_threads() -> int:
    """Physical cores (half the logical CPUs, at most 8): hyperthreads and oversubscription slow the band solves down."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def make_rod_system(rods, *, native: bool | None = None, threads: int = 0, **kw) -> RodSystem:
    """The native system when built and not disabled (``RSIM_ROD_NATIVE=0``), else the Python reference."""
    threads = threads or default_threads()
    if native is None:
        native = available() and os.environ.get("RSIM_ROD_NATIVE", "1") != "0"
    return NativeRodSystem(rods, threads=threads, **kw) if native else RodSystem(rods, **kw)
