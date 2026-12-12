"""The C++ engine of MuJoCo's cloth step (``cpp/cloth_mj``) with the interface of :class:`src.cloth.mj_reference.ClothMJPython`.

``make_mj_cloth(..., native=None)`` picks the C++ engine when the module ``_cloth_mj_native`` is built
(``python scripts/build/build_cloth_mj_native.py``) and ``RSIM_CLOTH_MJ_NATIVE`` is not ``0``, else the Python reference.
tests/test_cloth_mj.py checks that both agree to round-off / solver tolerance.
"""

from __future__ import annotations

import os

import numpy as np

from .mj_model import MJClothModel
from .mj_reference import BOX, CAPSULE, CYLINDER, MESH, PLANE, SPHERE, ArmTerms, ClothMJPython, ContactSpec, MJOptions, MJStepInfo

try:
    from . import _cloth_mj_native as _cm
except ImportError:          # module not built
    _cm = None

KIND = {BOX: 0, CAPSULE: 1, SPHERE: 2, PLANE: 3, CYLINDER: 4, MESH: 5}


def available() -> bool:
    return _cm is not None and os.environ.get("RSIM_CLOTH_MJ_NATIVE", "1") != "0"


def _spec(s: ContactSpec):
    c = _cm.Spec()
    c.friction, c.condim, c.priority, c.solmix, c.margin, c.gap = s.friction, s.condim, s.priority, s.solmix, s.margin, s.gap
    c.set_solref(*s.solref)
    c.set_solimp(*s.solimp)
    return c


class ClothMJ:
    def __init__(self, model: MJClothModel, geoms: list | None = None, opt: MJOptions | None = None,
                 flex_spec: ContactSpec | None = None, self_collide: bool = True, drag=None, pinned=None,
                 arm_inertia_diag: np.ndarray | None = None) -> None:
        if _cm is None:
            raise ImportError("the native cloth_mj module is not built (python scripts/build/build_cloth_mj_native.py)")
        self.mdl = model
        self.m = model.m
        self.geoms = list(geoms or [])
        self.opt = opt or MJOptions()
        self.flex_spec = flex_spec or ContactSpec()
        self.n = model.n
        o = _cm.Options()
        o.tolerance, o.iterations, o.impratio, o.refsafe = self.opt.tolerance, self.opt.iterations, self.opt.impratio, self.opt.refsafe
        o.warmstart, o.self_collide = self.opt.warmstart, bool(self_collide)
        o.set_gravity(*self.opt.gravity)
        o.elliptic = self.opt.cone == "elliptic"
        if hasattr(o, "incremental"):
            o.incremental, o.fold_ratio = bool(getattr(self.opt, "incremental", False)), float(getattr(self.opt, "fold_ratio", 10.0 / 3.0))
        if drag is not None:
            o.drag, o.rho_air, o.Cd = True, float(drag[0]), float(drag[1])
        Q = model.Q.tocsc()
        Q.sort_indices()
        pin = np.zeros(0, np.int64) if pinned is None else np.asarray(pinned, np.int64)
        arm = np.zeros(0) if arm_inertia_diag is None else np.asarray(arm_inertia_diag, float)
        self.e = _cm.Engine(np.ascontiguousarray(model.X, float), np.ascontiguousarray(model.tris, np.int64),
                            np.ascontiguousarray(model.m, float), np.ascontiguousarray(model.K.reshape(-1), float),
                            Q.indptr.astype(np.int32), Q.indices.astype(np.int32), np.ascontiguousarray(Q.data, float),
                            float(model.radius), _spec(self.flex_spec), o, pin, arm)
        self.meaninertia = self.e.meaninertia
        self._body_index: dict = {}
        self._push_geoms()
        self.last = MJStepInfo()

    def _push_geoms(self) -> None:
        names = sorted({g.body for g in self.geoms if g.body is not None})
        self._body_index = {nm: i for i, nm in enumerate(names)}
        size = np.zeros((len(self.geoms), 3))
        for i, g in enumerate(self.geoms):
            size[i, :len(g.size)] = g.size
        self.e.set_geoms([KIND[g.kind] for g in self.geoms], np.ascontiguousarray(size),
                         np.ascontiguousarray([np.asarray(g.pos, float) for g in self.geoms]).reshape(-1, 3),
                         np.ascontiguousarray([np.asarray(g.R, float) for g in self.geoms]).reshape(-1, 9),
                         [_spec(g.spec) for g in self.geoms], [self._body_index.get(g.body, -1) for g in self.geoms])
        for i, g in enumerate(self.geoms):
            if g.kind == MESH:
                self.e.set_geom_mesh(i, np.ascontiguousarray(g.verts, float).reshape(-1, 3))

    def update_geoms(self) -> None:
        """Send the current poses of the geoms (``geom.pos``, ``geom.R``) to the engine."""
        self.e.set_geom_poses(np.ascontiguousarray([np.asarray(g.pos, float) for g in self.geoms]).reshape(-1, 3),
                              np.ascontiguousarray([np.asarray(g.R, float) for g in self.geoms]).reshape(-1, 9))

    @property
    def threads(self) -> int:
        return self.e.threads

    @threads.setter
    def threads(self, k) -> None:
        self.e.threads = int(k)

    @property
    def x(self) -> np.ndarray:
        return self.e.get_x()

    @x.setter
    def x(self, a) -> None:
        self.e.set_x(np.ascontiguousarray(a, float))

    @property
    def v(self) -> np.ndarray:
        return self.e.get_v()

    @v.setter
    def v(self, a) -> None:
        self.e.set_v(np.ascontiguousarray(a, float))

    @property
    def t(self) -> float:
        return self.e.t

    @t.setter
    def t(self, val) -> None:
        self.e.t = float(val)

    @property
    def qacc_warm(self):
        w = self.e.get_warm()
        return None if len(w) == 0 else w

    @qacc_warm.setter
    def qacc_warm(self, w) -> None:
        if w is None:
            self.e.clear_warm()
        else:
            self.e.set_warm(np.ascontiguousarray(w, float))

    def contacts_array(self) -> np.ndarray:
        """(ncon, 7) of the last step: dist, pos (3), geom (-1 self), element of side 0, element of side 1."""
        return self.e.contacts()

    def step(self, h: float | None = None, arm: ArmTerms | None = None) -> MJStepInfo:
        h = self.opt.timestep if h is None else float(h)
        self.update_geoms()
        if arm is None:
            r = self.e.step(h)
        else:
            names = sorted(self._body_index, key=self._body_index.get)
            na = len(arm.rhs)
            if names:
                O = np.array([arm.bodies[nm].o for nm in names], float)
                Jv = np.array([arm.bodies[nm].Jv for nm in names], float)
                Jw = np.array([arm.bodies[nm].Jw for nm in names], float)
                iw = np.array([arm.bodies[nm].invweight for nm in names], float)
            else:
                O, Jv, Jw, iw = np.zeros((0, 3)), np.zeros((0, 3, na)), np.zeros((0, 3, na)), np.zeros(0)
            r = self.e.step_arm(h, np.ascontiguousarray(arm.Mhat, float), np.ascontiguousarray(arm.rhs, float),
                                np.ascontiguousarray(arm.qvel, float), np.ascontiguousarray(O), np.ascontiguousarray(Jv),
                                np.ascontiguousarray(Jw), np.ascontiguousarray(iw))
        info = MJStepInfo(newton=r.newton, converged=r.converged, n_contacts=r.n_contacts, n_rows=r.n_rows, n_active=r.n_active,
                          min_dist=r.min_dist, geom_force=list(r.gforce), geom_moment=list(r.gmoment), cost=r.cost,
                          gradient=r.gradient)
        info.n_self = r.n_self
        info.trace = np.asarray(r.trace).reshape(-1, 5)
        if arm is not None:
            info.a_arm = np.asarray(r.a_arm)
        info.prof = dict(collide=r.t_collide, smooth=r.t_smooth, rows=r.t_rows, factor=r.t_factor, solve=r.t_solve, ls=r.t_ls,
                         n_factor=r.n_factor, n_analyze=r.n_analyze, n_update=getattr(r, "n_update", 0),
                         n_fold=getattr(r, "n_fold", 0), n_cone_update=getattr(r, "n_cone_update", 0),
                         n_update_fail=getattr(r, "n_update_fail", 0), n_hess=getattr(r, "n_hess", 0),
                         n_cones_sum=getattr(r, "n_cones_sum", 0), warm_used=getattr(r, "warm_used", 0),
                         cost_warm=getattr(r, "cost_warm", 0.0), cost_smooth=getattr(r, "cost_smooth", 0.0))
        self.last = info
        return info

    def membrane_energy(self) -> float:
        return self.e.membrane_energy()

    def bending_energy(self) -> float:
        return self.e.bending_energy()


def make_mj_cloth(model: MJClothModel, geoms=None, opt=None, flex_spec=None, self_collide=True, drag=None, pinned=None,
                  arm_inertia_diag=None, native: bool | None = None):
    use = available() if native is None else bool(native)
    cls = ClothMJ if use else ClothMJPython
    return cls(model, geoms, opt, flex_spec, self_collide, drag, pinned, arm_inertia_diag)
