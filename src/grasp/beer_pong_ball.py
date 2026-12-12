"""Ping-pong ball in air: gravity, quadratic drag, Magnus lift, bounce on the table and contact with the goblet glass.

Reference model of ``examples/c_beer_pong`` (pure Python, RK4, events found by bisection). The ball in the beer is handled by
:mod:`src.grasp.beer_pong_scene` (lattice Boltzmann force), this module supplies the air part and the rigid contacts.

* Ball: ITTF ping-pong ball, diameter 40 mm, mass 2.7 g, hollow thin shell (moment of inertia 2/3 m r^2).
* Drag: ``F = -1/2 rho_air Cd A |v| v`` with ``Cd = 0.45``. A smooth sphere has Cd about 0.4 to 0.5 for Re = 5e3 to 2e5
  (Clift, Grace and Weber, Bubbles, Drops and Particles, 1978; Hoerner, Fluid-Dynamic Drag, 1965); the ball flies at
  Re = rho v d / mu = 3e3 to 1e4 (v 2 to 8 m/s).
* Magnus: ``F = 1/2 rho_air A C_L |v|^2 (omega x v) / |omega x v|`` with ``C_L = 1 / (2.022 + 0.981 / S)``, spin parameter
  ``S = omega r / |v|`` (the fit Sawicki, Hubbard and Stronge, Am. J. Phys. 71, 1152 (2003) give for baseballs; used here
  as an estimate for the ping-pong ball). The spin comes from the friction at the bounces (the Panda releases without spin).
* Table (rigid reference ball): the ITTF bounce test of Technical Leaflet T3, B.7: dropped from 305 mm onto a steel block a ball rebounds to 240 to 260 mm
  (celluloid; 240 to 265 mm for non-celluloid balls in the 2018 text), the middle 250 mm gives ``e = sqrt(250/305) = 0.905``; Coulomb friction
  ``mu = 0.25`` (estimate; sliding or rolling as the impulse allows).
* Glass: ``e = 0.70``, ``mu = 0.20`` (estimates, glass is less elastic than the table at ball speeds).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .goblet import GobletSpec

G = 9.81


@dataclass
class BallSpec:
    radius: float = 0.020
    mass: float = 0.0027
    cd: float = 0.45
    magnus: bool = True
    rho_air: float = 1.2
    e_table: float = float(np.sqrt(0.250 / 0.305))
    mu_table: float = 0.25
    e_glass: float = 0.70
    mu_glass: float = 0.20
    e_ball: float = 0.70
    inertia_factor: float = 2.0 / 3.0          # I = k m r^2 (thin spherical shell)
    table_impact: object = None                # callable(spec, ball): the table bounce of a deformable ball (shell model), else the rigid rule below
    glass_impact: object = None                # optional FEM contact against the local glass tangent plane

    @property
    def area(self) -> float:
        return np.pi * self.radius ** 2

    @property
    def volume(self) -> float:
        return 4.0 / 3.0 * np.pi * self.radius ** 3

    def terminal_speed(self) -> float:
        return float(np.sqrt(2.0 * self.mass * G / (self.rho_air * self.cd * self.area)))


@dataclass
class Ball:
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.pos = np.asarray(self.pos, float).copy()
        self.vel = np.asarray(self.vel, float).copy()
        self.omega = np.asarray(self.omega, float).copy()

    def copy(self) -> "Ball":
        return Ball(self.pos, self.vel, self.omega)


@dataclass
class World:
    """Table (plane z = 0) and the goblet standing on it at (xc, yc)."""

    goblet: GobletSpec = field(default_factory=GobletSpec)
    xy: tuple = (1.4, 0.0)
    table: bool = True

    def to_local(self, p):
        return float(np.hypot(p[0] - self.xy[0], p[1] - self.xy[1])), float(p[2])

    def glass_gap(self, p, r: float):
        """(distance of the ball surface to the glass, normal pointing to the ball) in the world frame."""
        rho, z = self.to_local(p)
        if z > self.goblet.height + r + 0.01 or rho > 0.06 + r:
            return np.inf, np.array([0.0, 0.0, 1.0])
        d, n = self.goblet.contact(rho, z)
        phi = np.arctan2(p[1] - self.xy[1], p[0] - self.xy[0])
        return d - r, np.array([n[0] * np.cos(phi), n[0] * np.sin(phi), n[1]])


def acceleration(spec: BallSpec, vel, omega, wind=None) -> np.ndarray:
    v = np.asarray(vel, float) - (0.0 if wind is None else np.asarray(wind, float))
    sp = np.linalg.norm(v)
    a = np.array([0.0, 0.0, -G])
    if sp > 1e-9:
        a = a - 0.5 * spec.rho_air * spec.cd * spec.area * sp * v / spec.mass
        if spec.magnus:
            w = np.linalg.norm(omega)
            c = np.cross(omega, v)
            nc = np.linalg.norm(c)
            if w > 1e-9 and nc > 1e-12:
                S = w * spec.radius / sp
                cl = 1.0 / (2.022 + 0.981 / S)
                a = a + 0.5 * spec.rho_air * spec.area * cl * sp * sp * c / nc / spec.mass
    return a


def rk4(spec: BallSpec, b: Ball, h: float) -> None:
    def f(x, v):
        return v, acceleration(spec, v, b.omega)

    k1x, k1v = f(b.pos, b.vel)
    k2x, k2v = f(b.pos + 0.5 * h * k1x, b.vel + 0.5 * h * k1v)
    k3x, k3v = f(b.pos + 0.5 * h * k2x, b.vel + 0.5 * h * k2v)
    k4x, k4v = f(b.pos + h * k3x, b.vel + h * k3v)
    b.pos = b.pos + h / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
    b.vel = b.vel + h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)


def impact(spec: BallSpec, b: Ball, n, e: float, mu: float, rest_speed: float = 0.15) -> float:
    """Impulsive contact with a fixed surface of outward normal ``n`` (towards the ball): normal restitution ``e`` (0 below
    ``rest_speed``), Coulomb friction ``mu`` with the stick limit of a hollow sphere. Returns the normal impulse / m."""
    n = np.asarray(n, float)
    vn = float(b.vel @ n)
    if vn >= 0.0:
        return 0.0
    ee = e if -vn > rest_speed else 0.0
    jn = -(1.0 + ee) * vn                                  # impulse / m along n
    rc = -spec.radius * n                                  # contact point relative to the centre
    u = b.vel + np.cross(b.omega, rc)
    ut = u - (u @ n) * n
    nu = np.linalg.norm(ut)
    k = spec.inertia_factor
    if nu > 1e-9:
        jt = min(mu * jn, nu / (1.0 + 1.0 / k))            # per unit mass
        t = ut / nu
        b.vel = b.vel - jt * t
        b.omega = b.omega + np.cross(rc, -jt * t) / (k * spec.radius ** 2)
    b.vel = b.vel + jn * n
    return jn


def glass_impact(spec, ball, normal):
    if ball.vel @ normal >= 0.0:
        return False
    if spec.glass_impact is None:
        return impact(spec, ball, normal, spec.e_glass, spec.mu_glass) > 0
    spec.glass_impact(ball, normal)
    return True


def contacts(spec: BallSpec, b: Ball, w: World, glass: bool = True) -> list[str]:
    """Resolve contacts of the ball at its current position (positions pushed out, impulses applied); the names hit."""
    hit = []
    if w.table and b.pos[2] < spec.radius:
        b.pos[2] = spec.radius
        if spec.table_impact is not None:
            if b.vel[2] < 0.0:
                spec.table_impact(spec, b)
                hit.append("table")
        elif impact(spec, b, (0, 0, 1.0), spec.e_table, spec.mu_table) > 0:
            hit.append("table")
    if glass:
        gap, n = w.glass_gap(b.pos, spec.radius)
        if gap < 0.0:
            b.pos = b.pos - gap * n
            if glass_impact(spec, b, n):
                hit.append("glass")
    return hit


def propagate(spec: BallSpec, b: Ball, T: float, w: World, h: float = 5e-4, glass: bool = True) -> list[tuple[float, str]]:
    """Free flight + contacts for ``T`` seconds (steps of at most ``h``, contact time found by bisection). Returns (t, name) events."""
    events = []
    t = 0.0
    while t < T - 1e-12:
        dt = min(h, T - t)
        b0 = b.copy()
        rk4(spec, b, dt)
        pen = (w.table and b.pos[2] < spec.radius) or (glass and w.glass_gap(b.pos, spec.radius)[0] < 0.0)
        if pen:
            lo, hi = 0.0, dt
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                bb = b0.copy()
                rk4(spec, bb, mid)
                p = (w.table and bb.pos[2] < spec.radius) or (glass and w.glass_gap(bb.pos, spec.radius)[0] < 0.0)
                lo, hi = (lo, mid) if p else (mid, hi)
            b.pos, b.vel, b.omega = b0.pos, b0.vel, b0.omega
            rk4(spec, b, hi)
            for name in contacts(spec, b, w, glass):
                events.append((t + hi, name))
            rk4(spec, b, dt - hi)           # remaining part of the step
            contacts(spec, b, w, glass)
        t += dt
    return events


def simulate(spec: BallSpec, b0: Ball, w: World, t_end: float = 3.0, h: float = 5e-4, stop_in_beer: bool = True,
             level_extra: float = 0.0):
    """Flight of a released ball until it touches the beer surface in the goblet (stop) or ``t_end``.

    Returns dict: t, pos, vel (arrays), events [(t, name)], entry (t, pos, vel) or None."""
    b = b0.copy()
    ts, ps, vs, ev = [0.0], [b.pos.copy()], [b.vel.copy()], []
    t, entry = 0.0, None
    zl = w.goblet.level_z + level_extra
    while t < t_end:
        ev += [(t + te, n) for te, n in propagate(spec, b, h, w, h)]
        t += h
        ts.append(t)
        ps.append(b.pos.copy())
        vs.append(b.vel.copy())
        rho, z = w.to_local(b.pos)
        if stop_in_beer and z - spec.radius <= zl and rho < w.goblet.rho_inner(max(z, w.goblet.floor)):
            entry = (t, b.pos.copy(), b.vel.copy())
            break
    return {"t": np.array(ts), "pos": np.array(ps), "vel": np.array(vs), "events": ev, "entry": entry}


def plan_release(spec: BallSpec, w: World, p_release, x_bounce: float, guess=(1.4, -0.5), h: float = 2e-3, omega=(0.0, 0.0, 0.0)):
    """Release velocity (vx, 0, vz) at ``p_release`` for a throw in the x-z plane that bounces once on the table at ``x = x_bounce``
    and crosses the beer level (ball centre at level + radius) over the goblet axis: two unknowns, two conditions, solved with the
    full flight model without the glass (drag, Magnus from the bounce spin; smooth in the unknowns), then checked with the glass
    contacts. Returns (velocity, simulate() result with the glass, residuals (x_bounce error, x_entry error) of the glass-free solve)."""
    from scipy.optimize import fsolve

    p = np.asarray(p_release, float)
    zc = w.goblet.level_z + spec.radius

    def run(v):
        b = Ball(p, [v[0], 0.0, v[1]], omega)
        xb = xe = None
        t = 0.0
        while t < 3.0:
            start = b.copy()
            ev = propagate(spec, b, h, w, h, glass=False)
            t += h
            if ev and xb is None:
                at_table = start.copy()
                rk4(spec, at_table, ev[0][0])
                xb = at_table.pos[0]
            if xb is not None and start.pos[2] > zc >= b.pos[2] and b.vel[2] < 0:
                frac = (start.pos[2] - zc) / (start.pos[2] - b.pos[2])
                xe = start.pos[0] + frac * (b.pos[0] - start.pos[0])
                break
        return xb, xe

    def res(v):
        xb, xe = run(v)
        return [10.0 if xb is None else xb - x_bounce, 10.0 if xe is None else xe - w.xy[0]]

    sol = fsolve(res, np.asarray(guess, float), xtol=1e-8, epsfcn=1e-8)
    r = simulate(spec, Ball(p, [sol[0], 0.0, sol[1]], omega), w, t_end=3.0, h=h)
    return sol, r, res(sol)
