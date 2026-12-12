"""Native control step of a placed :class:`~src.grasp.fem_dynamic.DynamicFEMObject`.

:func:`accelerator` returns an object whose :meth:`step` replaces ``DynamicFEMObject.step``: one call
into C++ per control step (selection of the contact faces, substepping with the impact control,
backward Euler or generalized-alpha substeps, Newton with line search, air drag, commit of the contact
history: friction anchors and the damping history gap0 / vimp / sprev), then the Python bookkeeping of the reference (statistics,
:meth:`~src.grasp.fem_object.FEMObject._finish_step`). The object's contact is replaced by a
:class:`~.contact.NativeFaceContact` that shares its history state, so the rest of the Python code
(rendering, forces, snapshots) sees the same attributes.

* reduced models (``obj.reduced``): CMS-POD linear (``Kr``) and POD + ECSW nonlinear (``rint`` with
  ECSW elements, ``Kd``) - :class:`ReducedAccelerator`;
* full models: linear (``K``) and nonlinear (element assembly, GMRES preconditioned by the factorised
  reference operator) - :class:`FullAccelerator`.

Unsupported configurations (an unreduced POD-Galerkin ``rint``, a quasi-static :class:`FEMObject`)
return None, and the Python step runs.
"""

from __future__ import annotations

import time

import numpy as np

from ..grasp.object_physics import PhysicsStepError
from ..nonlinear.solid import InvertedElementError
from . import enabled, native
from .contact import NativeFaceContact
from .solid import kernel


def accelerator(obj):
    """Native step for the placed dynamic FEM object ``obj``, or None (not available / not supported)."""
    if not enabled() or not getattr(obj, "placed", False) or not hasattr(obj, "dt"):
        return None
    if obj.reduced:
        if obj.model != "linear":
            rint = getattr(obj, "rint", None)
            if rint is None or not rint.hyper_reduced or not hasattr(obj, "Kd"):
                return None
        elif getattr(obj, "Kr", None) is None or obj.Kr.shape != obj.Mr.shape:
            return None
        return ReducedAccelerator(obj)
    from .full import FullAccelerator

    return FullAccelerator(obj)


def native_contact(obj) -> NativeFaceContact:
    """The object's contact as a :class:`NativeFaceContact` (replaced in place, history shared)."""
    if not isinstance(obj.contact, NativeFaceContact):
        obj.contact = NativeFaceContact.from_contact(obj.contact)
    return obj.contact


class _Accelerator:
    def __init__(self, obj) -> None:
        self.obj = obj
        self.contact = native_contact(obj)
        self.profile: dict = {}  # accumulated native profile of the steps [s] (see StepResult in cpp/fem)

    def set_monitor(self, on: bool) -> None:
        """Substep monitor of the native step (``DynamicFEMObject.set_substep_monitor``, ``SubstepMonitor`` in
        ``cpp/fem``): the deformation operator is passed once, at the first switch-on."""
        obj = self.obj
        if on and not getattr(self, "_monitor_ready", False):
            if obj.reduced:
                self.stepper.set_monitor(True, np.ascontiguousarray(obj.Phi, float))
            else:
                R6 = obj.R6.toarray() if hasattr(obj.R6, "toarray") else np.asarray(obj.R6)
                self.stepper.set_monitor(True, np.ascontiguousarray(R6, float), np.ascontiguousarray(obj._P6, float))
            self._monitor_ready = True
        else:
            self.stepper.set_monitor(bool(on))

    def _set_drag(self, Tm=None) -> None:
        """Air drag of the object (``DynamicFEMObject._drag_force``), if it has one."""
        obj = self.obj
        cd = float(getattr(obj, "drag_coefficient", 0.0) or 0.0)
        if cd <= 0.0:
            return
        area = getattr(obj, "drag_area", None)
        args = (cd, float(obj.air_density), 0.0 if area is None else float(area), float(obj.mass_total),
                np.ascontiguousarray(obj.extents, float))
        if Tm is None:
            self.stepper.set_drag(*args)
        else:
            self.stepper.set_drag(*args, np.ascontiguousarray(Tm, float))

    def _configure(self, extra) -> None:
        """Dynamics options of the object: β = h/2 per substep, generalized-α impact substeps, N_c, mass."""
        obj = self.obj
        self.stepper.configure(bool(getattr(obj, "beta_auto", False)),
                               getattr(obj, "impact_integrator", "backward-euler") == "generalized-alpha",
                               float(getattr(obj, "rho_inf", 0.8)), int(getattr(obj, "impact_substeps", 20)),
                               float(obj.mass_total), np.ascontiguousarray(extra, float))

    def _impact_args(self) -> dict:
        obj = self.obj
        h_cap, h_ref = getattr(obj, "_h_cap", None), getattr(obj, "_h_ref", None)
        return {"in_impact": bool(getattr(obj, "_in_impact", False)), "h_cap": -1.0 if h_cap is None else float(h_cap),
                "h_ref": -1.0 if h_ref is None else float(h_ref)}

    def _plan_args(self) -> dict:
        """The substep plan to follow (``obj.substep_plan``, see :meth:`DynamicFEMObject.step`), if any."""
        p = getattr(self.obj, "substep_plan", None)
        if p is None:
            return {}
        return {"plan_h": np.ascontiguousarray(p[0], float), "plan_ga": np.ascontiguousarray(p[1], float)}

    def _plan_out(self, out: dict) -> None:
        """The plan the step took (``obj.last_plan``) and its refinements (``dyn_stats['plan_splits']``)."""
        obj = self.obj
        if "plan_h" in out:
            obj.last_plan = (np.array(out["plan_h"], float), np.array(out["plan_ga"], float))
            obj.dyn_stats["plan_splits"] = obj.dyn_stats.get("plan_splits", 0) + int(out.get("plan_splits", 0))

    def _targets(self, pads, support):
        c = self.obj.contact
        c.set_targets(self.obj.body_faces(pads, support))
        return c

    def _frame_args(self) -> dict:
        """Floating frame of the object (DynamicFEMObject._rebase) at the start of the step."""
        obj = self.obj
        if not getattr(obj, "floating", False):
            return {}
        return {"frame_Q": np.ascontiguousarray(obj.frame_Q, float), "frame_p": np.ascontiguousarray(obj.frame_p, float)}

    def _finish(self, out: dict, t_start: float, full: bool):
        """Write the step result back into the Python object (also after a failure: the substeps
        committed before it stay committed, as in the reference) and do its bookkeeping."""
        obj, c = self.obj, self.obj.contact
        if getattr(obj, "substep_monitor", False):
            obj.last_substep_log = np.array(out["substep_log"], float) if "substep_log" in out else None
        for k, v in out.get("profile", {}).items():
            self.profile[k] = self.profile.get(k, 0) + v
        obj.z = out["z"]
        if full:
            obj.v, obj.a = out["v"], out["a"]
        else:
            obj.vr, obj.ar = out["v"], out["a"]
        if "frame_Q" in out:  # the frame moved with the rebased substeps
            obj.frame_Q, obj.frame_p = np.asarray(out["frame_Q"], float).reshape(3, 3), np.asarray(out["frame_p"], float)
            obj._set_gravity()
        obj._in_impact = bool(out["in_impact"])
        obj._h_cap = None if out["h_cap"] < 0.0 else float(out["h_cap"])
        obj._h_ref = None if out["h_ref"] < 0.0 else float(out["h_ref"])
        for key in ("impact_cuts", "impact_substeps"):
            obj.dyn_stats[key] = obj.dyn_stats.get(key, 0) + int(out.get(key, 0))
        if out["substeps"] > 0:
            c.set_poses(*out["poses"])
            if "frame_Q" in out and out["status"] == 0:  # step completed: the targets are reached (and rebased)
                c.targets = list(c.faces)
        c.sel = out["sel"]
        c.missed += int(out["missed"])
        obj.dyn_stats["newton"] += int(out["newton"])
        obj.dyn_stats["gmres"] += int(out.get("gmres", 0))
        if out["status"] == 1:
            raise PhysicsStepError(out["message"])
        if out["status"] == 2:
            raise InvertedElementError(out["message"])
        wall = time.perf_counter() - t_start
        sub, its = int(out["substeps"]), int(out["iterations"])
        obj.dyn_stats["steps"] += 1
        obj.dyn_stats["substeps"] += sub
        obj.dyn_stats["wall_s"] += wall
        obj.stats["steps"] += 1
        obj.stats["solved_steps"] += 1
        obj.stats["newton_iterations"] += its
        return obj._finish_step({"solved": True, "iterations": its, "cuts": sub - 1, "substeps": sub, "wall_s": wall})


def native_finish_enabled() -> bool:
    """The reported state of a reduced object after a step formed in one native call (:meth:`ReducedAccelerator.finish`);
    ``FEM_NATIVE_FINISH=0``: the Python finish (the reference)."""
    import os

    return os.environ.get("FEM_NATIVE_FINISH", "1").strip().lower() not in ("0", "false", "no", "off")


class ReducedAccelerator(_Accelerator):
    """Native step of the reduced dynamic model ``u = B z`` (see the module docstring)."""

    def __init__(self, obj) -> None:
        super().__init__(obj)
        linear = obj.model == "linear"
        ecsw = Phi_e = w = None
        if linear:
            K = obj.Kr
        else:
            K = obj.Kd
            rint = obj.rint
            ecsw = kernel(obj.solid, rint.elements)
            Phi_e = np.ascontiguousarray(rint.Phi_e, float)
            w = np.ascontiguousarray(rint.weights, float)
        self.stepper = native.ReducedStepper(self.contact.surface, np.ascontiguousarray(obj.Mr, float),
                                             np.ascontiguousarray(K, float), np.ascontiguousarray(obj.Bc, float),
                                             np.ascontiguousarray(obj.Bg, float), linear, float(obj.alpha),
                                             float(obj.beta), ecsw, Phi_e, w)
        self._set_drag(getattr(obj, "drag_T", None))
        self._configure(obj.drag_T)
        if getattr(obj, "floating", False):
            from ..grasp.fem_dynamic import FRAME_THETA_MAX

            self.stepper.set_frame(np.ascontiguousarray(obj.Xc, float), np.ascontiguousarray(obj.gravity, float),
                                   float(FRAME_THETA_MAX), np.ascontiguousarray(obj._G3, float))

    # ------------------------------------------------------------ reported state (finish)
    def finish(self, dmax: bool = False) -> float:
        """The contact at the committed state (``FaceContact.evaluate_local(B_c z, 0, tangent=False)``, the evaluation of
        :meth:`~src.grasp.fem_object.FEMObject._finish_step`) in one native call (``ReducedStepper.finish``), its per-face
        result in ``contact.last_info`` as ``NativeFaceContact.evaluate_local`` leaves it; with ``dmax`` returns the largest
        nodal deformation ``|Phi z[6:]|`` (else NaN). Equal to the Python finish to round-off (the products ``B_c z`` and
        ``Phi q``)."""
        obj = self.obj
        c = obj.contact
        if dmax and not getattr(self, "_monitor_ready", False):   # the deformation basis, once (monitor state kept)
            self.stepper.set_monitor(bool(getattr(obj, "substep_monitor", False)), np.ascontiguousarray(obj.Phi, float))
            self._monitor_ready = True
        anchors, _, gap0, vimp, sprev = c.buffers()
        (force, normal, mp, na, ns, kn, ni, th), d, _ = self.stepper.finish(
            np.ascontiguousarray(obj.z, float), c.packed(), anchors, gap0, vimp, sprev, c._sel_arg(), bool(dmax))
        K = len(c.faces)
        c.last_info = {"force": [force[k] for k in range(K)], "normal": [normal[k] for k in range(K)],
                       "max_penetration": [float(x) for x in mp], "n_active": [int(x) for x in na],
                       "n_slip": [int(x) for x in ns], "names": c.names,
                       "k_n": [float(x) for x in kn], "n_impact": [int(x) for x in ni], "t_hit": [float(x) for x in th]}
        return float(d)

    # ------------------------------------------------------------ deferred step (native coupling of the dynamic arm)
    def step_pending(self, pads, support=None, n_pads: int = 2, tangent: bool = False) -> dict:
        """The step with the commit of its last substep deferred (``ReducedStepper.step(defer=True)``): nothing of the
        object changes until :meth:`accept`; :meth:`discard` drops it. The result has ``pending``, ``single`` and, for
        one backward-Euler substep, the pads' world wrench ``W``, ``M`` over the step (as
        :func:`~src.grasp.fem_coupling.pad_interface`) and with ``tangent`` the condensed interface tangent ``S``."""
        t_start = time.perf_counter()
        obj = self.obj
        c = obj.contact
        self._targets_prev = c.targets
        c = self._targets(pads, support)
        anchors, states, gap0, vimp, sprev = c.buffers()
        o = obj.options
        self._pfaces = c.packed()
        out = self.stepper.step(np.ascontiguousarray(obj.z, float), np.ascontiguousarray(obj.vr, float),
                                np.ascontiguousarray(obj.ar, float), self._pfaces, anchors, states, gap0, vimp, sprev,
                                float(obj.dt), float(obj.h), float(o.rtol), float(obj._atol), int(obj.max_iter),
                                int(obj.max_substep_depth), float(o.time_budget_s) - (time.perf_counter() - t_start),
                                **self._impact_args(), **self._frame_args(), defer=True, n_pads=int(n_pads),
                                tangent=bool(tangent), **self._plan_args())
        self._plan_out(out)
        self._pending = (out, t_start)
        return out

    def accept(self):
        """Commit the pending step and do the bookkeeping of :meth:`step` (returns the object's state)."""
        out, t_start = self._pending
        self._pending = None
        acc = self.stepper.accept(self._pfaces, *self.obj.contact.buffers())
        out = dict(out)
        out["profile"] = dict(out.get("profile", {}))
        out["profile"]["commit"] = out["profile"].get("commit", 0.0) + acc.pop("commit")
        out["missed"] = int(out.get("missed", 0)) + int(acc.pop("missed"))
        out.update(acc)
        return self._finish(out, t_start, full=False)

    def discard(self) -> None:
        """Drop the pending (or failed) step: the object is as before :meth:`step_pending`."""
        c = self.obj.contact
        self.stepper.discard(self._pfaces, *c.buffers())
        c.targets = self._targets_prev
        self._pending = None

    def interface_tangent(self, n_pads: int = 2):
        """The condensed interface tangent ``S`` of the pending step (world, 3 n_pads square)."""
        return self.stepper.interface_tangent(int(n_pads))

    def start_history(self) -> dict:
        """Copies of the contact history at the start of the pending step (the layout of ``FaceContact.snapshot``)."""
        c = self.obj.contact
        bufs = c.buffers()
        cop = [[np.array(a) for a in b] for b in bufs]
        self.stepper.start_history(self._pfaces, *bufs, *cop)
        return dict(zip(("anchor", "state", "gap0", "vimp", "sprev"), cop))

    def step(self, pads, support=None):
        t_start = time.perf_counter()
        obj = self.obj
        c = self._targets(pads, support)
        anchors, states, gap0, vimp, sprev = c.buffers()
        o = obj.options
        out = self.stepper.step(np.ascontiguousarray(obj.z, float), np.ascontiguousarray(obj.vr, float),
                                np.ascontiguousarray(obj.ar, float), c.packed(), anchors, states, gap0, vimp, sprev,
                                float(obj.dt), float(obj.h), float(o.rtol), float(obj._atol), int(obj.max_iter),
                                int(obj.max_substep_depth), float(o.time_budget_s) - (time.perf_counter() - t_start),
                                **self._impact_args(), **self._frame_args(), **self._plan_args())
        self._plan_out(out)
        return self._finish(out, t_start, full=False)
