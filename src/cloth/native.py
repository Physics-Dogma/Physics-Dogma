"""The native (C++) cloth step with the interface of :class:`src.cloth.reference.ClothReference`.

``make_cloth(..., native=None)`` picks the native engine when the compiled module ``_cloth_native`` is present
(``python scripts/build/build_cloth_native.py``) and ``RSIM_CLOTH_NATIVE`` is not ``0``, else the Python reference.
Both take the same mesh operators (masses, rest matrices, bending matrix built once in Python) and follow the same
algorithm; ``tests/test_cloth_native.py`` checks that they agree to solver tolerance.
"""

from __future__ import annotations

import os

import numpy as np

from .mesh import ClothMesh
from .params import ClothParams, force_tolerance
from .reference import ClothReference, Obstacle, StepInfo

try:
    from . import _cloth_native as _cn
except ImportError:          # module not built
    _cn = None


def available() -> bool:
    return _cn is not None and os.environ.get("RSIM_CLOTH_NATIVE", "1") != "0"


class ClothNative:
    def __init__(self, mesh: ClothMesh, params: ClothParams | None = None, obstacles: list | None = None,
                 self_contact: bool = True) -> None:
        if _cn is None:
            raise ImportError("the native cloth module is not built (python scripts/build/build_cloth_native.py)")
        self.mesh = mesh
        self.p = params or ClothParams()
        f, c, s = self.p.fabric, self.p.contact, self.p.solver
        self.n = mesh.n
        self.m = mesh.masses(f.rho_A)
        Q = mesh.bending_matrix(f.B).tocsr()
        Q.sort_indices()
        P = _cn.Params()
        P.C11, P.C22, P.C12, P.C33 = f.C()
        P.rho_air, P.Cd, P.drag = self.p.air.rho, self.p.air.Cd, bool(self.p.drag)
        P.dhat, P.xi_self, P.xi_obst, P.eps_v = c.dhat, c.xi_self, c.xi_obst, c.eps_v
        P.set_kappa(c.kappa_self, c.kappa_table, c.kappa_pad)
        P.set_mu(c.mu_self, c.mu_table, c.mu_pad)
        P.tol_v, P.tol_f, P.max_newton = s.tol_v, force_tolerance(self.p, mesh), s.max_newton
        P.set_gravity(*s.gravity)
        P.bdf2 = s.integrator == "bdf2"
        P.books = bool(s.books)
        P.self_contact = bool(self_contact)
        self.e = _cn.Engine(np.ascontiguousarray(mesh.X, float), np.ascontiguousarray(mesh.tris, np.int64),
                            np.ascontiguousarray(mesh.edges, np.int64), self.m, np.ascontiguousarray(mesh.Dm_inv(), float).ravel(),
                            mesh.tri_areas(), Q.indptr.astype(np.int32), Q.indices.astype(np.int32), Q.data.astype(float), P)
        self.obstacles = list(obstacles or [])
        for o in self.obstacles:
            self.e.add_obstacle(np.ascontiguousarray(o.V, float), np.ascontiguousarray(np.asarray(o.tris).reshape(-1, 3), np.int64),
                                np.ascontiguousarray(o.edges, np.int64), int(o.kind), float(o.radius))
        self.last = StepInfo()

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
    def hist(self):
        xp, vp, XOp, hp, has = self.e.get_history()
        return (xp, vp, list(XOp), hp) if has else None

    @hist.setter
    def hist(self, h) -> None:
        if h is None:
            self.e.set_history(np.zeros((0, 3)), np.zeros((0, 3)), [], 0.0, False)
        else:
            self.e.set_history(np.ascontiguousarray(h[0], float), np.ascontiguousarray(h[1], float),
                               [np.ascontiguousarray(V, float) for V in h[2]], float(h[3]), True)

    def set_fixed(self, idx) -> None:
        """Clamp the nodes ``idx`` (their positions are held; the validation tests use it)."""
        self.e.set_fixed([int(i) for i in np.atleast_1d(idx)])

    def set_obstacle(self, k: int, V) -> None:
        """Place obstacle ``k`` (no motion inside a step; use the step targets for that)."""
        self.e.set_obstacle_vertices(k, np.ascontiguousarray(V, float))
        self.obstacles[k].V = np.asarray(V, float).copy()

    def step(self, h: float | None = None, obstacle_targets: list | None = None, ref_points: list | None = None) -> StepInfo:
        h = self.p.solver.h if h is None else float(h)
        T = [np.ascontiguousarray(t, float) for t in obstacle_targets] if obstacle_targets is not None else \
            [np.ascontiguousarray(self.e.obstacle_vertices(k)) for k in range(len(self.obstacles))]
        R = np.ascontiguousarray(np.asarray(ref_points, float).reshape(-1, 3)) if ref_points is not None else np.zeros((0, 3))
        r = self.e.step(h, T, R)
        for k, o in enumerate(self.obstacles):
            o.V = self.e.obstacle_vertices(k)
        info = StepInfo(newton=r.newton, converged=r.converged, blocked=r.blocked, roundoff=r.roundoff, residual=r.residual, force_residual=r.force_residual, bdf2=r.bdf2, E_start=r.E_start, E_end=r.E_end, W_drag=r.W_drag, W_slip=r.W_slip, W_obst=r.W_obst, n_contacts=r.n_contacts,
                        alpha_min=r.alpha_min, obstacle_force=list(r.force), obstacle_moment=list(r.moment))
        info.prof = dict(contact=r.t_contact, assemble=r.t_assemble, solve=r.t_solve, ccd=r.t_ccd, line_search=r.t_ls,
                         n_energy=r.n_energy, n_shift=r.n_shift)
        self.last = info
        return info

    def condensed_tangent(self, ks) -> np.ndarray:
        """(3m, 3m) joint stiffness of the forces of the cloth on the obstacles ``ks`` (list) against rigid translations of each."""
        return self.e.condensed_tangent([int(k) for k in np.atleast_1d(ks)])

    def energies(self) -> dict:
        return dict(self.e.energies())


def make_cloth(mesh: ClothMesh, params: ClothParams | None = None, obstacles: list[Obstacle] | None = None,
               self_contact: bool = True, native: bool | None = None, solver: str = "ipc-newton", vbd_settings=None):
    """The cloth solver. ``solver="ipc-newton"``: the converged reference (IPC barrier, Newton to tolerance; the native C++
    engine if available or ``native=True``, else the Python reference). ``solver="vbd"``: Vertex Block Descent
    (:mod:`src.cloth.vbd`; the GPU engine of :mod:`src.cloth.vbd_warp`, or its Python reference with ``native=False``)."""
    if solver == "vbd":
        from .vbd import ClothVBDPython
        if native is False:
            return ClothVBDPython(mesh, params, obstacles, self_contact, vbd_settings)
        from .vbd_warp import ClothVBD
        return ClothVBD(mesh, params, obstacles, self_contact, vbd_settings)
    if solver != "ipc-newton":
        raise ValueError(f"unknown cloth solver {solver!r}")
    use = available() if native is None else bool(native)
    cls = ClothNative if use else ClothReference
    return cls(mesh, params, obstacles, self_contact)
