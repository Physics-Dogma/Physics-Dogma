"""Native (C++) Moreau-Jean step of :class:`src.robot.nonsmooth.RigidWorld` (optional).

The extension module ``src/robot/_robot_native`` (``cpp/robot``, built by ``scripts/build/build_robot_native.py``) runs
the whole one-step problem of :meth:`RigidWorld.step` after the arm's free step: the bodies' free velocities, the broad
phase with its temporal coherence, the narrow phase of :mod:`src.robot.collision` (planes, spheres, capsules, boxes,
the sphere-swept hull cores of the Panda links with GJK and the separating-axis fallback, :mod:`src.robot.gjk`), the
contact and joint-limit rows, the Delassus operator, the warm start, the projected Gauss-Seidel / Alart-Curnier Newton /
fallback sequence of :mod:`src.robot.nonsmooth_kernels`, the new velocities and poses, and the post-stabilising
projection. Same algorithm, tolerances, iteration limits and order of operations as the Python reference; where the
reference calls LAPACK / BLAS (``inv``, ``cholesky`` + ``solve``, ``lstsq``, ``svd``, ``det``, matrix products) the
results agree to round-off (``tests/test_robot_native.py``).

The arm's free step (:meth:`~src.robot.dynamics.ArticulatedBody.step`) and its matrix ``W = M + h (D + B) + h^2 K`` of
the step stay the Python calls of the reference, so a step without an active contact is the Phase 2 step bit for bit.
The state of the free bodies stays in the Python :class:`~src.robot.nonsmooth.FreeBody` objects; the broad phase's
coherence data and the warm-start forces live in the native object (committed by :meth:`RigidWorld.commit`).

Use: ``RSIM_ROBOT_NATIVE=0`` in the environment (or no compiled module) runs the Python reference.
"""

from __future__ import annotations

import os

import numpy as np

try:  # the compiled module is optional
    from . import _robot_native as _ext
except ImportError:  # pragma: no cover - depends on the build
    _ext = None

ENV = "RSIM_ROBOT_NATIVE"


def _lapack_dgelsd() -> int:
    """Address of LAPACK ``dgelsd`` of scipy's ``cython_lapack`` (the routine numba's ``np.linalg.lstsq`` calls in the
    Newton polish of :func:`~src.robot.nonsmooth_kernels.newton_ac`); 0 if not found."""
    try:
        import ctypes

        import scipy.linalg.cython_lapack as cl

        cap = cl.__pyx_capi__["dgelsd"]
        api = ctypes.pythonapi
        api.PyCapsule_GetName.restype, api.PyCapsule_GetName.argtypes = ctypes.c_char_p, [ctypes.py_object]
        api.PyCapsule_GetPointer.restype = ctypes.c_void_p
        api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        return int(api.PyCapsule_GetPointer(cap, api.PyCapsule_GetName(cap)) or 0)
    except Exception:  # pragma: no cover
        return 0


if _ext is not None:
    _ext.set_lapack_dgelsd(_lapack_dgelsd())
KINDS = {"sphere": 0, "capsule": 1, "box": 2, "plane": 3, "hull": 4}


def available() -> bool:
    return _ext is not None


def enabled() -> bool:
    """Module available and not switched off by ``RSIM_ROBOT_NATIVE=0``."""
    return _ext is not None and os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def native_geom(g):
    """The native copy of a :class:`~src.robot.collision.Geom` (pose in its owner's frame)."""
    verts = np.zeros((0, 3)) if g.verts is None else np.ascontiguousarray(g.verts, float)
    normals = np.zeros((0, 3)) if g.normals is None else np.ascontiguousarray(g.normals, float)
    box_c = getattr(g, "box_c", np.zeros(3))
    box_h = getattr(g, "box_h", np.zeros(3))
    return _ext.Geom(KINDS[g.kind], [float(s) for s in g.size], np.ascontiguousarray(g.R, float),
                     np.ascontiguousarray(g.p, float), verts, normals, np.asarray(box_c, float), np.asarray(box_h, float),
                     float(g.bound) if g.kind != "plane" else np.inf)


def set_arm(nat, arm) -> None:
    t = arm.tree
    nat.set_arm(int(arm.n), [int(x) for x in t.parent], [int(x) for x in t.jtype], np.ascontiguousarray(t.axis, float),
                np.ascontiguousarray(np.asarray(t.R_tree, float).reshape(t.n, 9)), np.ascontiguousarray(t.p_tree, float),
                np.ascontiguousarray(t.base_R, float), np.ascontiguousarray(t.base_p, float),
                np.ascontiguousarray(arm.G, float))


def params(world) -> tuple:
    w = world
    return (tuple(float(g) for g in w.gravity), float(w.margin), float(w.margin0), float(w.tol), int(w.max_iter),
            int(w.local_iter), bool(w.project), float(w.vtol), int(w.newton_iter), int(w.max_iter_fallback),
            float(w.proj_tol), bool(w.warm_start), float(w.warm_radius), bool(w.warm_tangent), float(w.limit_margin))


def _param_args(prm: tuple) -> tuple:
    return (np.asarray(prm[0], float),) + prm[1:]


def build(world):
    """The native world of a :class:`~src.robot.nonsmooth.RigidWorld` (after its ``__init__``)."""
    nat = _ext.World()
    if world.arm is not None:
        set_arm(nat, world.arm)
    if world.limits is not None:
        nat.set_limits(np.asarray(world.limits[0], float), np.asarray(world.limits[1], float))
    kind_code = {"s": 0, "a": 1, "b": 2}
    for kind, owner, g in world.gtab:
        nat.add_geom(native_geom(g), kind_code[kind], int(owner))
    nat.set_table(len(world.static), len(world.arm_geoms), [int(b) for b, _ in world.arm_geoms])
    i = len(world.static) + len(world.arm_geoms)
    for b in world.bodies:
        nat.add_body(float(b.mass), np.ascontiguousarray(b.I_com, float), np.asarray(b.com, float), bool(b.gravity), i,
                     len(b.geoms))
        i += len(b.geoms)
    mu, e, k = [], [], []
    for pr in world.pairs:
        m_, e_, k_ = world.materials(pr[2].material, pr[5].material)
        mu.append(float(m_))
        e.append(float(e_))
        k.append(-1.0 if k_ is None else float(k_))
    nat.set_pairs([int(x) for x in world.pA], [int(x) for x in world.pB], "".join(pr[0] for pr in world.pairs),
                  "".join(pr[3] for pr in world.pairs), [int(pr[1]) for pr in world.pairs],
                  [int(pr[4]) for pr in world.pairs], mu, e, k, [int(x) for x in world._eligible])
    nat.set_params(*_param_args(params(world)))
    Lz = getattr(world, "_Lz", None)
    nat.set_coherence(bool(world.coherent), np.zeros((len(world.gtab), max(world.n_arm, 0))) if Lz is None
                      else np.ascontiguousarray(Lz, float))
    nat.finalize()
    return nat


class NativeStepResult:
    """The result of a native step, with the attributes of :class:`~src.robot.nonsmooth.StepResult`; ``contacts`` and
    ``limits`` (lists of dicts) are formed from the packed arrays (``packed``) on first use."""

    __slots__ = ("z1", "zd1", "bodies", "n_active", "iterations", "newton", "residual", "hist", "vhist", "proj_before",
                 "proj_after", "impulse_gen", "warm", "packed", "serial", "_contacts", "_limits")

    def __init__(self, out: dict, serial: int, arm: bool) -> None:
        self.packed = out
        self.serial = serial
        self.z1 = out["z1"] if arm else None
        self.zd1 = out["zd1"] if arm else None
        bx, bR, bv, bw = out["bx"], out["bR"], out["bv"], out["bw"]
        self.bodies = [(bx[k], bR[k], bv[k], bw[k]) for k in range(len(bx))]
        self.n_active, self.iterations, self.newton = out["n_active"], out["iterations"], out["newton"]
        self.residual = out["residual"]
        imp = out["impulse"]
        self.hist = out["hist"] if imp else None
        self.vhist = out["vhist"] if imp else None
        self.proj_before, self.proj_after = out["proj_before"], out["proj_after"]
        self.impulse_gen = out["impulse_gen"]
        self.warm = True if out["warm_nonempty"] else {}
        self._contacts = self._limits = None

    @property
    def contacts(self) -> list:
        if self._contacts is None:
            o = self.packed
            self._contacts = [{"pair": int(o["c_pair"][k]), "p": o["c_p"][k], "n": o["c_n"][k], "g0": float(o["c_g0"][k]),
                               "P": o["c_P"][k], "u1": o["c_u1"][k], "u0n": float(o["c_u0n"][k]), "e": float(o["c_e"][k]),
                               "mu": float(o["c_mu"][k]), "index_set": bool(o["c_index_set"][k])}
                              for k in range(len(o["c_pair"]))]
        return self._contacts

    @property
    def limits(self) -> list:
        if self._limits is None:
            o = self.packed
            self._limits = [{"coord": int(o["l_coord"][k]), "side": int(o["l_side"][k]), "g0": float(o["l_g0"][k]),
                             "P": float(o["l_P"][k]), "u1": float(o["l_u1"][k]), "index_set": bool(o["l_index_set"][k])}
                            for k in range(len(o["l_coord"]))]
        return self._limits


def body_loads_array(loads) -> np.ndarray:
    """(L, 9) = force, point, torque of the ``(force, point[, torque])`` loads of one body (a missing torque: zero)."""
    if not loads:
        return np.zeros((0, 9))
    out = np.zeros((len(loads), 9))
    for i, ld in enumerate(loads):
        out[i, 0:3] = ld[0]
        out[i, 3:6] = ld[1]
        if len(ld) > 2 and ld[2] is not None:
            out[i, 6:9] = ld[2]
    return out
