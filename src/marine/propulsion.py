"""Propeller and rudder of a self-propelled model as body forces in the lattice (the standard practice of ship-manoeuvring
CFD when the blades are not resolved, e.g. Carrica, Ismail, Hyman, Bhushan & Stern 2013, "Turn and zigzag maneuvers of a
surface combatant using a URANS approach with dynamic overset grids", J. Mar. Sci. Technol. 18, 166, who use a body-force
propeller and resolve the rudder; here the rudder is a body-force lifting surface as well).

* Propeller: actuator disk with the radial thrust distribution of Hough & Ordway (1965, "The generalized actuator disk",
  Dev. Theor. Appl. Mech. 2, 317), f(r*) ~ r* sqrt(1 - r*), r* = (r/R - r_h)/(1 - r_h), uniform over a disk of thickness
  ``thick``; the thrust T acts on the hull along its x axis at the disk centre and -T on the water (no swirl: the torque is
  left out). T is the control input (throttle).
* Rudder: normal force of the MMG standard method (Yasukawa & Yoshimura 2015, "Introduction of MMG standard method for
  ship maneuvering predictions", J. Mar. Sci. Technol. 20, 37, eqs. 39-41): F_N = 1/2 rho A_R U_R^2 f_alpha sin(alpha_R),
  with Fujii's lift slope f_alpha = 6.13 Lambda / (Lambda + 2.25) (Lambda: aspect ratio), and the effective inflow
  velocity U_R and angle alpha_R = delta - beta_R taken from the lattice velocity one chord ahead of the rudder
  (relative to the rudder), so the hull wake and the propeller slipstream enter directly instead of through the MMG
  flow-straightening and wake coefficients. F_N acts on the hull at the rudder centre and -F_N on the water in the
  rudder's cells.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RHO = 1000.0


def _cells_in(eng, centre, half_ext, R):
    """Cell centres (world) within the oriented box (centre, half extents, rotation) and their padded indices."""
    dx = eng._dx
    lo = np.asarray(eng._lo)
    e = np.abs(R) @ half_ext
    i0 = np.floor((centre - e - lo) / dx - 0.5).astype(int)
    i1 = np.ceil((centre + e - lo) / dx - 0.5).astype(int)
    dims = np.array([eng._nx, eng._ny, eng._nz])
    i0 = np.clip(i0, 0, dims - 1)
    i1 = np.clip(i1, 0, dims - 1)
    ax = [np.arange(i0[a], i1[a] + 1) for a in range(3)]
    I, J, K = np.meshgrid(*ax, indexing="ij")
    ijk = np.stack([I.ravel(), J.ravel(), K.ravel()], 1)
    P = lo + (ijk + 0.5) * dx
    q = (P - centre) @ R
    return P, q, ijk


@dataclass
class ActuatorDisk:
    centre_b: np.ndarray       # body frame (from the CoG) [m]
    diameter: float
    hub: float = 0.2           # hub radius / tip radius
    thick: float | None = None # axial thickness [m] (default: 2 cells)
    thrust: float = 0.0        # [N], along the body x axis

    def apply(self, ops, body, dt: float, units):
        """Momentum source on the water for the interval ``dt``; returns the force and torque about the CoG on the hull."""
        eng = ops.eng
        R = body.R
        c = body.x + R @ self.centre_b
        th = self.thick or 2.0 * eng._dx
        Rt = 0.5 * self.diameter
        P, q, ijk = _cells_in(eng, c, np.array([0.5 * th, Rt, Rt]), R)
        r = np.hypot(q[:, 1], q[:, 2]) / Rt
        inside = (np.abs(q[:, 0]) <= 0.5 * th) & (r <= 1.0) & (r >= self.hub)
        F_hull = self.thrust * R[:, 0]
        if not inside.any() or self.thrust == 0.0:
            return F_hull, np.cross(R @ self.centre_b, F_hull), 0
        rs = (r[inside] - self.hub) / (1.0 - self.hub)
        w = rs * np.sqrt(np.clip(1.0 - rs, 0.0, None)) + 1e-6
        w /= w.sum()
        Fc = -self.thrust * w[:, None] * R[:, 0][None, :]         # on the water [N per cell]
        du = Fc * dt / (RHO * eng._dx ** 3) / units.velocity_scale  # lattice velocity increment
        cells = (ijk[inside, 0] + 1) + eng.NX * ((ijk[inside, 1] + 1) + eng.NY * (ijk[inside, 2] + 1))
        ops.add_momentum(cells, du)
        return F_hull, np.cross(R @ self.centre_b, F_hull), int(inside.sum())


@dataclass
class Rudder:
    centre_b: np.ndarray       # body frame [m] (centre of the rudder plate)
    span: float                # vertical [m]
    chord: float               # [m]
    delta: float = 0.0         # rudder angle [rad], positive: trailing edge to port (turns the ship to port)
    rate: float = math.radians(20.0)   # rudder rate [rad/s]
    command: float = 0.0
    # last values (for the panel)
    U_R: float = 0.0
    alpha_R: float = 0.0
    F_N: float = 0.0

    @property
    def aspect(self) -> float:
        return self.span / self.chord

    @property
    def f_alpha(self) -> float:
        L = self.aspect
        return 6.13 * L / (L + 2.25)

    def update_angle(self, dt: float) -> None:
        d = np.clip(self.command - self.delta, -self.rate * dt, self.rate * dt)
        self.delta += float(d)

    def apply(self, ops, body, dt: float, units):
        eng = ops.eng
        R = body.R
        # rudder frame: x along the chord towards the leading edge; delta > 0 puts the trailing edge to port (body +y), so the
        # chord is the body x axis turned by -delta about body z; z = body z
        cd, sd = math.cos(-self.delta), math.sin(-self.delta)
        Rr = R @ np.array([[cd, -sd, 0.0], [sd, cd, 0.0], [0.0, 0.0, 1.0]])
        c = body.x + R @ self.centre_b
        # inflow sampled one chord ahead of the rudder (in the propeller slipstream), several points over the span
        zs = np.linspace(-0.35 * self.span, 0.35 * self.span, 3)
        Ps = np.array([body.x + R @ (self.centre_b + np.array([self.chord, 0.0, z])) for z in zs])
        cells_s = ops.cell_index(Ps)
        uv = ops.velocity(cells_s)
        live = uv[:, 3] > 0
        u_f = (uv[live, :3].mean(axis=0) if live.any() else np.zeros(3)) * units.velocity_scale
        r_c = R @ self.centre_b
        v_pt = body.v + np.cross(body.w, r_c)
        rel = u_f - v_pt                       # water relative to the rudder (world)
        ub = R.T @ rel                         # in the body frame; the inflow comes from ahead: -ub[0] > 0
        u_long = -ub[0]                        # from ahead
        u_lat = ub[1]                          # towards port
        self.U_R = float(math.hypot(u_long, u_lat))
        beta_R = math.atan2(u_lat, max(u_long, 1e-9))  # direction of the relative flow, measured as delta (towards port)
        self.alpha_R = self.delta - beta_R
        A_R = self.span * self.chord
        self.F_N = 0.5 * RHO * A_R * self.U_R ** 2 * self.f_alpha * math.sin(self.alpha_R)
        # normal force on the rudder (hull): along the rudder's normal; a positive alpha (trailing edge to port against the
        # flow) deflects the water to port, so the rudder is pushed to starboard (-y body): the bow turns to port
        n_r = Rr[:, 1]
        F_hull = -self.F_N * n_r
        # -F on the water in the rudder's cells
        P, q, ijk = _cells_in(eng, c, np.array([0.5 * self.chord, 0.75 * eng._dx, 0.5 * self.span]), Rr)
        inside = (np.abs(q[:, 0]) <= 0.5 * self.chord) & (np.abs(q[:, 1]) <= 0.75 * eng._dx) & (np.abs(q[:, 2]) <= 0.5 * self.span)
        n = int(inside.sum())
        if n > 0 and self.F_N != 0.0:
            du = np.broadcast_to(-F_hull / n * dt / (RHO * eng._dx ** 3) / units.velocity_scale, (n, 3))
            cells = (ijk[inside, 0] + 1) + eng.NX * ((ijk[inside, 1] + 1) + eng.NY * (ijk[inside, 2] + 1))
            ops.add_momentum(cells, np.array(du))
        return F_hull, np.cross(r_c, F_hull), n
