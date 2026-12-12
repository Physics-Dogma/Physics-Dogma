"""One control step of a rigid body floating in the wave tank, with the force from the pressure integrated over the exact
surface (:class:`src.marine.lbm_tools.WallPressure`) and optional extra forces (propeller, rudder).

Coupling: ``explicit`` (Soding's artificial added mass, see :mod:`src.marine.rigid`) or ``implicit``: the step is sub-iterated
(the lattice rolled back to the start of the step before every run), a fixed point of the body velocity with Aitken's dynamic
relaxation (Kuttler & Wall 2008, Comput. Mech. 43, 61, eq. 44), the first relaxation factor m / (m + A) from the added-mass
estimate; the same scheme as the soju bomb glass (src/grasp/soju_scene.py). Needed when the added mass exceeds the body's mass
(the free box in heave, A33 / m = 2.1): the explicit scheme then pumps energy into the coupled body-acoustic oscillation of
the weakly compressible lattice (research.md)."""

from __future__ import annotations

import numpy as np

from .rigid import RigidBody, rotvec


class FloatingBody:
    def __init__(self, tank, body: RigidBody, wpres, extra_forces=None):
        self.tank, self.body, self.wpres = tank, body, wpres
        self.F = np.zeros(3)
        self.T = np.zeros(3)
        self.F_extra = np.zeros(3)
        self.T_extra = np.zeros(3)
        self.extra = list(extra_forces or [])   # callables(fb) -> (F, T about the CoG) added to the fluid force
        self.v_prescribed = None                 # (3,) world velocity of the constrained translations (e.g. towing)
        self.w_prescribed = None                 # (3,) world angular velocity of the constrained rotations (captive yaw tests)
        self.k_obst = None

    def obstacles(self):
        return self.body.box_arrays() if len(self.body.parts) > 8 else self.body.boxes()

    implicit = False
    tol = 2.0e-4          # [m/s] velocity change between iterations (angular velocity times ``ref_len``)
    ref_len = 0.15        # [m]
    kmax = 12
    iters = 0

    def _run(self, v, w, x0, R0, t0):
        """Lattice run over one interval with the body moving from (x0, R0) at (v, w); returns the force at the end pose."""
        tank, body = self.tank, self.body
        dt = tank.dt_ctrl
        body.x, body.R, body.v, body.w = x0.copy(), R0.copy(), v.copy(), w.copy()
        tank.t = t0
        tank.s.extra_obstacles = self.obstacles()
        tank.step()
        body.x = x0 + dt * v
        body.R = rotvec(dt * w) @ R0
        return self.wpres.compute(body.x, body.R, body.v, body.w, body.a[:3], body.a[3:])

    def step(self) -> None:
        if self.implicit:
            return self._step_implicit()
        tank, body = self.tank, self.body
        dt = tank.dt_ctrl
        R_before = body.R.copy()
        body.step(dt, self.F + self.F_extra, self.T + self.T_extra)
        if self.w_prescribed is not None:
            mr = body.dof[3:] == 0
            body.w[mr] = self.w_prescribed[mr]
            body.R = rotvec(dt * body.w) @ R_before
        if self.v_prescribed is not None:
            m = body.dof[:3] == 0
            body.v[m] = self.v_prescribed[m]
            # the masked translation moves with the prescribed velocity: correct the position update of body.step
            body.x[m] += dt * self.v_prescribed[m]
        x_end, R_end = body.x.copy(), body.R.copy()
        # pose at the start of the interval for the engine (it advances the boxes with v_{n+1}, w_{n+1})
        body.x = body.x - dt * body.v
        body.R = rotvec(-dt * body.w) @ body.R
        tank.s.extra_obstacles = self.obstacles()
        tank.step()
        body.x, body.R = x_end, R_end
        self.F, self.T = self.wpres.compute(body.x, body.R, body.v, body.w, body.a[:3], body.a[3:])
        Fe = np.zeros(3)
        Te = np.zeros(3)
        for fn in self.extra:
            f, t = fn(self)
            Fe += f
            Te += t
        self.F_extra, self.T_extra = Fe, Te

    def _step_implicit(self) -> None:
        tank, body = self.tank, self.body
        eng = tank.eng
        dt = tank.dt_ctrl
        x0, R0, v0, w0, a0 = body.x.copy(), body.R.copy(), body.v.copy(), body.w.copy(), body.a.copy()
        t0 = tank.t
        snap = eng.snapshot()
        Iw = R0 @ body.Ib @ R0.T
        M = np.zeros((6, 6)); M[:3, :3] = body.m * np.eye(3); M[3:, 3:] = Iw
        free = body.dof > 0
        F_ext, T_ext = self.F_extra.copy(), self.T_extra.copy()

        def dynamics(F, T):
            Ff = F + body.m * body.g + F_ext + body.F_ext
            Tf = T - np.cross(w0, Iw @ w0) + T_ext + body.T_ext
            a = np.zeros(6)
            a[free] = np.linalg.solve(M[np.ix_(free, free)], np.concatenate([Ff, Tf])[free])
            return a

        # predictor: the explicit step with the added-mass estimate
        U = np.concatenate([v0 + dt * a0[:3], w0 + dt * a0[3:]]) * body.dof
        if self.v_prescribed is not None:
            m = body.dof[:3] == 0
            U[:3][m] = self.v_prescribed[m]
        A = body.A
        om0 = np.array([body.m / (body.m + max(A[2, 2], A[0, 0], A[1, 1])), 1.0])
        if Iw[1, 1] > 0:
            om0[1] = Iw[1, 1] / (Iw[1, 1] + max(A[3, 3], A[4, 4], A[5, 5]))
        omega = om0.copy()
        scl = np.array([1, 1, 1, self.ref_len, self.ref_len, self.ref_len])
        r_prev = None
        for k in range(self.kmax):
            if k > 0:
                eng.restore(snap)
            body.a = a0
            F, T = self._run(U[:3], U[3:], x0, R0, t0)
            a = dynamics(F, T)
            Unew = np.concatenate([v0 + dt * a[:3], w0 + dt * a[3:]]) * body.dof
            if self.v_prescribed is not None:
                m = body.dof[:3] == 0
                Unew[:3][m] = self.v_prescribed[m]
            r = (Unew - U) * scl
            self.iters = k + 1
            if np.abs(r).max() < self.tol:
                U = Unew
                break
            if k == self.kmax - 1:  # not converged: keep the velocity the lattice ran with
                break
            if r_prev is not None:
                for q, sl in enumerate((slice(0, 3), slice(3, 6))):
                    dr = r[sl] - r_prev[sl]
                    den = float(dr @ dr)
                    if den > 1e-30:
                        omega[q] = float(np.clip(-omega[q] * (r_prev[sl] @ dr) / den, 0.02, 1.0))
            r_prev = r
            U = U + np.concatenate([omega[0] * r[:3], omega[1] * r[3:]]) / scl
        body.v, body.w = U[:3].copy(), U[3:].copy()
        body.a = np.concatenate([(U[:3] - v0) / dt, (U[3:] - w0) / dt])
        body.x = x0 + dt * body.v
        body.R = rotvec(dt * body.w) @ R0
        self.F, self.T = F, T
        Fe = np.zeros(3)
        Te = np.zeros(3)
        for fn in self.extra:
            f, t = fn(self)
            Fe += f
            Te += t
        self.F_extra, self.T_extra = Fe, Te
