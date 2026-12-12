"""Native control step of the full (unreduced) dynamic FEM model (see :mod:`.accelerate`).

Same algorithm as :class:`~src.grasp.fem_dynamic.DynamicFEMObject` on the full model: backward Euler,
Newton with backtracking, the operator ``A = (1/h² + α/h) M + (β/h) K₀ + K_ref`` factorised once per
substep size with a low-rank correction on the active contact DOFs (``FactorizedLowRank``); nonlinear
model: GMRES (restart 40, one cycle) preconditioned by it, inexact Newton, refactorisation when the
reference tangent has drifted (``_solve_nonlinear``). The factorisation is a supernodal Cholesky of the
native module instead of SuperLU, and the columns of ``A⁻¹`` on the contact DOFs are kept whole, so a
preconditioner application takes one solve instead of two (same result to round-off).
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from . import native
from .accelerate import _Accelerator
from .solid import NativeSolid


def _csr32(K: sp.spmatrix):
    K = sp.csr_matrix(K)
    if not K.has_sorted_indices:
        K = K.sorted_indices()
    return np.ascontiguousarray(K.data, float), np.ascontiguousarray(K.indices, np.int32), \
        np.ascontiguousarray(K.indptr, np.int32)


class FullAccelerator(_Accelerator):
    """Native step of the full dynamic model (linear or nonlinear)."""

    def __init__(self, obj) -> None:
        super().__init__(obj)
        linear = obj.model == "linear"
        kernel = assembler = Kref = None
        if not linear:
            self.nsolid = NativeSolid(obj.solid)
            kernel, assembler = self.nsolid.kernel, self.nsolid.assembler
            Kref = self._pattern_data(obj.K_ref)
        data, indices, indptr = _csr32(obj.K)
        c = self.contact
        self.stepper = native.FullStepper(c.surface, np.ascontiguousarray(c.node_ids, np.int64),
                                          np.ascontiguousarray(obj.m3, float), np.ascontiguousarray(obj.f_g, float),
                                          data, indices, indptr, linear, float(obj.alpha), float(obj.beta),
                                          kernel, assembler, Kref)
        self._set_drag()
        self._configure(obj.X.reshape(-1))
        if getattr(obj, "floating", False):
            from ..grasp.fem_dynamic import FRAME_THETA_MAX

            self.stepper.set_frame(np.ascontiguousarray(obj.Xc, float), np.ascontiguousarray(obj.gravity, float),
                                   float(FRAME_THETA_MAX), np.ascontiguousarray(obj.R6, float),
                                   np.ascontiguousarray(obj._P6, float))

    def _prev_args(self) -> dict:
        D, h = getattr(self.obj, "_D_prev", None), getattr(self.obj, "_h_prev", None)
        if D is None or h is None:
            return {}
        return {"D_prev": np.ascontiguousarray(D, float), "h_prev": float(h)}

    def _pattern_data(self, K: sp.spmatrix) -> np.ndarray:
        """Data of ``K`` in the assembly pattern of the solid (K₀ and the tangents are assembled in it)."""
        K = sp.csr_matrix(K)
        ns = self.nsolid
        if K.nnz == ns.indices.size and np.array_equal(K.indptr, ns.indptr) and np.array_equal(K.indices, ns.indices):
            return np.ascontiguousarray(K.data, float)
        P = sp.csr_matrix((np.zeros(ns.indices.size), ns.indices, ns.indptr), shape=K.shape)
        return np.ascontiguousarray((P + K).tocsr().sorted_indices().data, float)

    def step(self, pads, support=None):
        t_start = time.perf_counter()
        obj = self.obj
        c = self._targets(pads, support)
        anchors, states, gap0, vimp, sprev = c.buffers()
        o = obj.options
        out = self.stepper.step(np.ascontiguousarray(obj.z, float), np.ascontiguousarray(obj.v, float),
                                np.ascontiguousarray(obj.a, float), c.packed(), anchors, states, gap0, vimp, sprev,
                                float(obj.dt), float(obj.h), float(o.rtol), float(obj._atol), int(obj.max_iter),
                                int(obj.max_substep_depth), float(o.time_budget_s) - (time.perf_counter() - t_start),
                                **self._impact_args(), **self._prev_args(), **self._frame_args(),
                                **self._plan_args())
        self._plan_out(out)
        if out["substeps"] > 0:  # last accepted increment (predictor of the rigid projection)
            obj._D_prev, obj._h_prev = out["D_prev"], float(out["h_prev"])
        if out["refactor"]:  # the reference tangent of the Python object follows (Python operators rebuilt lazily)
            obj.n_refactor += int(out["refactor"])
            ns = self.nsolid
            obj.K_ref = sp.csr_matrix((out["K_ref"], ns.indices, ns.indptr), shape=(obj.solid.n_dof,) * 2)
            obj._ops = {}
        return self._finish(out, t_start, full=True)
