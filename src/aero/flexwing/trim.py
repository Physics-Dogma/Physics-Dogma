"""Static aeroelastic trim: the elastic wing's equilibrium in steady flight at a load factor.

Unknowns: angle of attack ``alpha``, elevator ``delta_e`` and the generalised elastic coordinates ``eta``;
equations: vertical body force and pitching moment of aerodynamics plus ``n`` times gravity equal to zero (a
steady pull-up or level flight at load factor ``n``, wings level, the flight path horizontal at that instant),
and the elastic equilibrium ``K eta = Q_aero(alpha, delta_e, eta) + M_et (n g)_body``. Quasi-steady aerodynamics
(the lag states at rest, so the lattice is the steady one), Newton iteration with a finite-difference Jacobian.
The thrust balances the drag (reported, not iterated).
"""

from __future__ import annotations

import math

import numpy as np

from .aircraft import FlexibleAircraft, FlexState, GliderControls


def trim(config, V: float, n: float = 1.0, *, aero_mode: str = "vlm", rigid: bool = False, iters: int = 12,
         tol: float = 1e-9) -> dict:
    ac = FlexibleAircraft(config, aero_mode=aero_mode, unsteady=False, clamped=True)
    ac.g_scale = float(n)
    ne = 0 if rigid else ac.ne
    nA = ac.aero.n

    def residual(x):
        al, de = x[0], x[1]
        eta = np.zeros(ac.ne)
        if ne:
            eta[:] = x[2:]
        ac.v_clamped = V * np.array([math.cos(al), 0.0, -math.sin(al)])
        c, s_ = math.cos(al), math.sin(al)
        ac.R_clamped = np.array([[c, 0.0, -s_], [0.0, 1.0, 0.0], [s_, 0.0, c]])  # pitched up by alpha
        st = FlexState(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), eta, np.zeros(ac.ne),
                       np.zeros(ac.ne), np.zeros((2, nA)))
        rhs, out, _, _, _ = ac.loads(st, GliderControls(elevator=de), np.zeros((nA, 3)))
        # vertical (world) force and pitching moment
        Fw = ac.R_clamped @ rhs[:3]
        r = [Fw[2], rhs[4]]
        if ne:
            r = np.concatenate([r, rhs[6:] - ac.K @ eta])
        return np.asarray(r, float), out, Fw

    x = np.zeros(2 + ne)
    x[0] = math.radians(3.0)
    for _ in range(iters):
        r, _, _ = residual(x)
        J = np.zeros((len(x), len(x)))
        for i in range(len(x)):
            h = 1e-6 if i < 2 else 1e-7
            e = np.zeros(len(x))
            e[i] = h
            J[:, i] = (residual(x + e)[0] - residual(x - e)[0]) / (2 * h)
        dx = np.linalg.solve(J, -r)
        x = x + dx
        if np.max(np.abs(dx)) < tol:
            break
    r, out, Fw = residual(x)
    eta = np.zeros(ac.ne)
    if ne:
        eta[:] = x[2:]
    res = {"V": V, "n": n, "alpha_deg": math.degrees(x[0]), "elevator_deg": math.degrees(x[1]), "eta": eta,
           "drag_N": float(-Fw[0]), "cl_max_strip": float(np.max(out.cl[ac.aero.groups == "wing"])),
           "residual": float(np.max(np.abs(r)))}
    if config.wing is not None:
        w, tw = config.wing.tip(0, eta)
        res["tip_deflection_m"] = w
        res["tip_twist_deg"] = math.degrees(tw)
        res["root_bending_moment_Nm"] = abs(config.wing.root_moment(0, eta)[0])
    return res


def aileron_effectiveness(config, V: float, *, aero_mode: str = "vlm", delta: float = math.radians(1.0)) -> float:
    """Rolling moment of an aileron deflection on the elastic wing over that on the rigid wing, body held at
    ``V`` (zero roll rate, steady aerodynamics, gravity off): 1 for a rigid wing, 0 at aileron reversal."""
    from .aircraft import GliderControls

    ac = FlexibleAircraft(config, aero_mode=aero_mode, unsteady=False, clamped=True, gravity=False)
    ac.v_clamped = np.array([V, 0.0, 0.0])
    nA = ac.aero.n

    def rhs(eta, d):
        st = FlexState(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), eta, np.zeros(ac.ne),
                       np.zeros(ac.ne), np.zeros((2, nA)))
        return ac.loads(st, GliderControls(aileron=d), np.zeros((nA, 3)))[0]

    z = np.zeros(ac.ne)
    d0 = rhs(z, delta) - rhs(z, -delta)     # antisymmetric increment (removes the symmetric lift)
    J = np.zeros((ac.ne, ac.ne))
    for i in range(ac.ne):
        e = np.zeros(ac.ne)
        e[i] = 1e-6
        J[:, i] = (rhs(e, 0.0)[6:] - rhs(-e, 0.0)[6:]) / 2e-6
    eta = np.linalg.solve(ac.K - J, d0[6:])
    Mx_el = d0[3] + (rhs(eta, 0.0) - rhs(z, 0.0))[3]
    return float(Mx_el / d0[3])
