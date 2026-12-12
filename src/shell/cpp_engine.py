"""C++ / OpenMP engine (``cpp/src/shell.cpp``): same algorithm and arrays as :mod:`.reference`, in double."""

from __future__ import annotations

import numpy as np

from .model import ShellModel


def planes_arrays(model: ShellModel):
    P = len(model.planes)
    p = np.array([pl.point for pl in model.planes], float).reshape(P, 3)
    n = np.array([np.asarray(pl.normal, float) / np.linalg.norm(pl.normal) for pl in model.planes]).reshape(P, 3)
    v = np.array([pl.velocity for pl in model.planes], float).reshape(P, 3)
    mu = np.array([pl.friction for pl in model.planes], float)
    return p, n, v, mu


class CppEngine:
    name = "cpp"

    def __init__(self, model: ShellModel):
        from ..native import load_native

        nat = load_native()
        m = self.m = model
        c = np.ascontiguousarray
        self.s = nat.ShellSolver(c(m.x0), c(m.quads, np.int32), c(m.thick), c(m.mat, np.int32), c(m.matE), c(m.matNu), c(m.tab),
                                 c(m.dep), c(m.xi), c(m.wi), c(m.mass), c(m.inertia), c(m.node_thick), c(m.free_v), c(m.free_w),
                                 m.nip, m.eps_t, m.eps_w, m.eps_r, m.kappa_s, m.damping, m.self_contact, m.contact_alpha,
                                 m.contact_friction, m.contact_vreg, m.contact_skin, m.contact_rebuild)
        self.s.set_ext(c(m.ext_f), c(m.ext_m))
        if m.planes:
            self.s.set_planes(*planes_arrays(m))
        if m.bodies:
            B = len(m.bodies)
            self.s.set_bodies(c(np.array([b.center for b in m.bodies], float).reshape(B, 3)),
                              c(np.array([b.R for b in m.bodies], float).reshape(B, 9)),
                              c(np.array([b.half for b in m.bodies], float).reshape(B, 3)),
                              c(np.array([b.radius for b in m.bodies], float)),
                              c(np.array([b.velocity for b in m.bodies], float).reshape(B, 3)),
                              c(np.array([b.friction for b in m.bodies], float)))
        self.s.set_wave(np.ascontiguousarray(m.wave_eff()))
        if m.projection:
            self.s.set_projection(True)
        if m.prony_tau is not None:
            self.s.set_prony(np.ascontiguousarray(m.prony_g, float).ravel(), np.ascontiguousarray(m.prony_tau, float))
        if m.gas is not None:
            g = m.gas
            self.s.set_gas(float(g["p0"]), float(g["V0"]), float(g["gamma"]), float(g["p_amb"]), float(g["V_off"]))
        self.dt = m.dt
        self.load = 1.0
        self.time = 0.0

    @property
    def steps(self):
        return self.s.steps

    def step(self, n=1):
        self.s.step(int(n), self.dt, self.load)
        self.time += n * self.dt

    @property
    def x(self):
        return self.s.x()

    @property
    def v(self):
        return self.s.v()

    @property
    def w(self):
        return self.s.w()

    @property
    def sig(self):
        return self.s.sig()

    @property
    def ep(self):
        return self.s.ep()

    def positions(self):
        return self.s.x().copy()

    def velocities(self):
        return self.s.v().copy()

    def stable_dt(self, safety=0.8):
        return self.s.stable_dt(float(safety))

    def set_dt(self, dt):
        self.dt = float(dt)

    def set_load(self, s):
        self.load = float(s)

    def set_gas(self, p0, V0, gamma, p_amb, V_off):
        """Enclosed gas from now on (see :class:`~.model.ShellModel`, field ``gas``)."""
        self.s.set_gas(float(p0), float(V0), float(gamma), float(p_amb), float(V_off))

    def export_state(self):
        """Full solver state (nodes, element state, energy accumulators) as one array, see :meth:`import_state`."""
        return np.array(self.s.export_state())

    def import_state(self, a):
        self.s.import_state(np.ascontiguousarray(a, float))

    def enable_prony(self, model):
        """Switch on the viscoelastic branches of ``model`` now, with zero branch stress (a relaxed state), and its stable time step."""
        self.s.set_prony(np.ascontiguousarray(model.prony_g, float).ravel(), np.ascontiguousarray(model.prony_tau, float))
        self.s.set_wave(np.ascontiguousarray(model.wave_eff()))

    def set_damping(self, d):
        """Mass proportional damping coefficient [1/s] from now on (dynamic relaxation of a preload, then 0)."""
        self.s.set_damping(float(d))

    def set_state(self, v=None, w=None):
        """Overwrite the nodal velocities (N,3) and/or angular velocities (N,3) (initial conditions)."""
        if v is not None:
            self.s.v()[:] = np.asarray(v, float).reshape(-1, 3)
        if w is not None:
            self.s.w()[:] = np.asarray(w, float).reshape(-1, 3)

    @property
    def gas_volume(self):
        return self.s.gas_state()[0]

    @property
    def gas_pressure(self):
        return self.s.gas_state()[1]

    def set_ext(self, f, mm):
        self.s.set_ext(np.ascontiguousarray(f, float), np.ascontiguousarray(mm, float))

    def plane_force(self):
        return self.s.plane_force()

    def plane_impulse_total(self):
        return self.s.plane_impulse()

    def reset_plane_impulse(self):
        self.s.reset_plane_impulse()

    def set_plane_velocity(self, i, vel):
        self.s.set_plane_velocity(int(i), *map(float, vel))

    def plane_positions(self):
        return self.s.plane_positions()

    def set_body_pose(self, i, p, R):
        self.s.set_body_pose(int(i), np.ascontiguousarray(p, float).reshape(3), np.ascontiguousarray(R, float).reshape(9))

    def set_body_velocity(self, i, vel):
        self.s.set_body_velocity(int(i), *map(float, vel))

    def body_positions(self):
        return self.s.body_positions()

    def body_impulse_total(self):
        return self.s.body_impulse(), self.s.body_moment_impulse()

    def reset_body_impulse(self):
        self.s.reset_body_impulse()

    def set_free(self, free_v, free_w):
        self.s.set_free(np.ascontiguousarray(free_v, float), np.ascontiguousarray(free_w, float))

    @property
    def n_pairs(self):
        return self.s.n_pairs

    def energies(self):
        a = self.s.energy_accumulators()
        ke_t, ke_r = self.s.kinetic()
        return dict(kinetic=ke_t + ke_r, kinetic_trans=ke_t, kinetic_rot=ke_r, internal=a[0], plastic=a[1], hourglass=a[2], damping=a[3],
                    plate_work=a[4], contact_dissipation=a[5] + a[7], plane_dissipation=a[5], self_friction=a[7], contact_potential=self.s.contact_potential, external=a[6] + a[4],
                    gas_work=self.s.gas_state()[2], viscous=self.s.visc_work())

    def synchronize(self):
        pass
