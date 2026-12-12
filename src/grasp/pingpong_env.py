"""Ping-pong ball in four environments (Earth, Mars, Moon, orbit): presets, ball material and gas fill at the ball temperature,
aerodynamics as a function of the Reynolds number, and the rigid flight of the ball between impacts.

Every number of the presets is a cited value or a stated scenario assumption (see ``ENVIRONMENTS`` and ``examples/g_space_pingpong/README.md``).
Ranges are written "A to B".

Aerodynamics (relative velocity ``v``, speed ``U``, diameter ``d``, ``Re = rho U d / mu``):

* Drag ``F_D = 1/2 rho C_D(Re) A U v``, ``C_D`` of a smooth sphere by Clift and Gauvin (1970), as given in Clift, Grace and Weber, Bubbles, Drops
  and Particles (1978), Table 5.2: ``C_D = 24/Re (1 + 0.15 Re^0.687) + 0.42 / (1 + 4.25e4 Re^-1.16)``, within 6 % of the standard drag curve for
  Re below 3e5 (subcritical); it tends to Stokes drag 24/Re for Re -> 0.
* Magnus lift ``F_L = 1/2 rho C_L A U^2 (omega x v) / |omega x v|`` with Loth (2008), AIAA J. 46, 801 (doi 10.2514/1.29159):
  ``C_L = W (1 - (0.675 + 0.15 (1 + tanh(0.28 (W - 2)))) tanh(0.18 Re^0.5))``, ``W = omega d / (2 U)`` (the spin parameter S), a fit of the data
  for Re up to about 2000 and W up to about 10 (Re -> 0: the Rubinow and Keller limit C_L = W). Above Re = 2000 there is no smooth-sphere data in
  that fit; the correlation is used there with its Re dependence saturated (tanh(0.18 Re^0.5) = 1 to 7 digits beyond Re = 300), which is FLAGGED as
  beyond its fitted range (Earth only; Mars stays below Re 300).
* Buoyancy ``-rho V g`` and added mass ``C_A rho V`` with ``C_A = 1/2`` (potential flow sphere). No Basset history force (ball density / gas density
  above 60, Re above 10 in flight), no aerodynamic spin-down torque (estimated 1 to 2 % of the spin per second on Earth, laminar rotating sphere,
  FLAGGED as neglected).
* Compressibility: Mach number ``U / c``, ``c = sqrt(gamma R T / M)``; below 0.02 in every case (reported, not modelled).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

R_GAS = 8.314462618            # J/(mol K)
M_AIR = 0.0289647              # kg/mol, dry air (US Standard Atmosphere 1976)
M_MARS = 0.04334               # kg/mol, mean molecular weight of the Martian atmosphere (NASA Mars Fact Sheet: 43.34 g/mol)
P_SEAL = 101325.0              # Pa: the ball is sealed at 1 atm (assumption: made and sealed at sea-level pressure)
T_SEAL = 293.15                # K: sealing temperature, ASSUMED room temperature (20 C); the ball is then at rest at that state
T_REF_E = 296.15               # K: 23 C, the standard laboratory temperature of the ISO 527 modulus E = 2.3 GPa of the ball's ABS
GAMMA_AIR = 1.4                # air inside the ball (diatomic ideal gas)
DATA = Path(__file__).resolve().parents[2] / "examples" / "g_space_pingpong" / "data"

# Sutherland's law mu = mu0 (T/T0)^1.5 (T0 + S) / (T + S): White, Viscous Fluid Flow, 3rd ed. (2006), Table 1-2 (air: mu0 1.716e-5 Pa s,
# T0 273 K, S 111 K; CO2: 1.370e-5 Pa s, 273 K, 222 K; within 2 % over the table's range, which includes 200 to 300 K).
SUTHERLAND = {"air": (1.716e-5, 273.0, 111.0), "co2": (1.370e-5, 273.0, 222.0)}

# ABS thermal expansion: 72e-6 to 108e-6 1/K (Engineering ToolBox, "Coefficients of Linear Thermal Expansion", ABS); the middle 9.0e-5 is used.
ABS_CTE = 9.0e-5


def sutherland(gas: str, T: float) -> float:
    mu0, T0, S = SUTHERLAND[gas]
    return mu0 * (T / T0) ** 1.5 * (T0 + S) / (T + S)


# ------------------------------------------------------------------------------------------------------------- ABS modulus vs temperature
def _dma():
    d = json.loads((DATA / "abs_dma_madison.json").read_text())
    return np.array(d["T_C"], float), np.array(d["E_storage_MPa"], float)


def abs_modulus_ratio(T: float) -> float:
    """E(T) / E(23 C) of ABS from the storage modulus of a published DMA run (Jansen, The Madison Group, 2019, TA Q800, -50 to 120 C;
    digitized, ``examples/g_space_pingpong/data/abs_dma_madison.json``). Raises outside the measured -50 to 100 C (no extrapolation; above
    100 C the glass transition starts, Tg 104.6 C)."""
    Tc, E = _dma()
    tc = T - 273.15
    if not Tc[0] - 1e-9 <= tc <= Tc[-1] + 1e-9:
        raise ValueError(f"ball temperature {tc:.1f} C outside the measured ABS DMA range {Tc[0]:.0f} to {Tc[-1]:.0f} C (no extrapolation)")
    return float(np.interp(tc, Tc, E) / np.interp(T_REF_E - 273.15, Tc, E))


def abs_tan_delta(T: float) -> float:
    """Loss factor tan delta of the same ABS DMA run at 1 Hz (slide 48, digitized), -50 to 60 C (above 60 C the glass transition starts)."""
    d = json.loads((DATA / "abs_dma_madison.json").read_text())["tan_delta"]
    tc = T - 273.15
    if not -50.0 - 1e-9 <= tc <= 60.0 + 1e-9:
        raise ValueError(f"ball temperature {tc:.1f} C outside the tan delta data used (-50 to 60 C)")
    return float(np.interp(tc, d["T_C"], d["tan_delta"]))


PRONY_TAU = 10.0 ** -np.arange(2, 7)        # s: one Maxwell branch per decade, 1e-2 to 1e-6 s (16 Hz to 160 kHz)


def prony_for(T: float) -> dict:
    """Generalized Maxwell branches for a loss factor that is constant over frequency, equal to the DMA tan delta at T (ASSUMPTION: the 1 Hz
    value holds from 16 Hz to 160 kHz; no frequency sweep of this ABS is available). A relaxation spectrum H per unit ln(tau) gives
    E'' = (pi / 2) H, so one branch per decade has g = 2 ln(10) / pi tan delta (Ferry, Viscoelastic Properties of Polymers, 3rd ed., ch. 4,
    approximations of the spectrum). The long-term modulus is the 1 Hz storage modulus (DMA) = E(T); the modulus at the impact frequencies is
    higher by the branches faster than the impact (Kramers-Kronig consistent)."""
    td = abs_tan_delta(T)
    return dict(g=np.full(len(PRONY_TAU), 2.0 * np.log(10.0) / np.pi * td), tau=PRONY_TAU.copy(), tan_delta=td)


# ------------------------------------------------------------------------------------------------------------- environments
@dataclass(frozen=True)
class Environment:
    """``g`` [m/s^2] (downwards -z), ambient gas (``p`` [Pa], ``T_air`` [K], molar mass ``M`` [kg/mol], ``gamma``, Sutherland key; ``p = 0``:
    vacuum), the ball temperature ``T_ball`` [K] (scenario), and the geometry of the task (``wall``: a fixed rigid wall above the paddle, orbit)."""

    name: str
    label: str
    g: float
    p: float
    T_air: float
    M: float
    gamma: float
    gas: str
    T_ball: float
    wall: bool = False
    notes: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def vacuum(self) -> bool:
        return self.p <= 0.0

    @property
    def rho(self) -> float:
        return 0.0 if self.vacuum else self.p * self.M / (R_GAS * self.T_air)

    @property
    def mu(self) -> float:
        return 0.0 if self.vacuum else sutherland(self.gas, self.T_air)

    @property
    def sound_speed(self) -> float:
        return 0.0 if self.vacuum else float(np.sqrt(self.gamma * R_GAS * self.T_air / self.M))


ENVIRONMENTS = {
    "earth": Environment(
        "earth", "Earth", g=9.81, p=101325.0, T_air=293.15, M=M_AIR, gamma=1.4, gas="air", T_ball=293.15,
        notes={"g": "9.81 m/s^2 (standard 9.80665)", "air": "1 atm, 20 C dry air: rho 1.204 kg/m^3, mu 1.81e-5 Pa s (Sutherland)",
               "T_ball": "20 C, room temperature; reference and validation case (ITTF T3 B.7 drop)"}),
    "mars": Environment(
        "mars", "Mars", g=3.71, p=600.0, T_air=223.15, M=M_MARS, gamma=1.31, gas="co2", T_ball=223.15,
        notes={"g": "3.71 m/s^2 (NASA Mars Fact Sheet)",
               "air": "600 Pa (NASA fact sheet mean surface pressure 636 Pa, range 400 to 870 Pa), 95 % CO2, M 43.34 g/mol; ideal gas at 223 K gives "
                      "rho 0.0140 kg/m^3 (the fact sheet's 'about 0.020' is not consistent with its own 636 Pa and 210 K, which give 0.016); "
                      "viscosity of CO2 by Sutherland (White 2006): 1.11e-5 Pa s at 223 K; gamma 1.31 (CO2 ideal gas near 250 K, cp/cv 0.791/0.602)",
               "T_ball": "SCENARIO: ball and air at 223 K (-50 C), a daytime near-surface value (the global mean is about 210 K); -50 C is the lowest "
                         "temperature of the ABS DMA data, so E(T) needs no extrapolation (210 K would)"}),
    "moon": Environment(
        "moon", "Moon surface", g=1.62, p=0.0, T_air=0.0, M=M_AIR, gamma=1.4, gas="air", T_ball=293.15,
        notes={"g": "1.62 m/s^2 (NASA Moon Fact Sheet)", "air": "vacuum: no aerodynamic force",
               "T_ball": "SCENARIO: ball at 20 C, conditioned in a habitat and played in the shade; radiative cooling (emissivity 0.9, 3 K sky) "
                         "lowers it by about 0.5 K/s at the start (computed in the run's summary), below 2 % change of E over a 12 s run"}),
    "orbit": Environment(
        "orbit", "Orbit (free fall)", g=0.0, p=0.0, T_air=0.0, M=M_AIR, gamma=1.4, gas="air", T_ball=293.15, wall=True,
        notes={"g": "0: free fall in orbit, the Panda's base and the wall are fixed to the station",
               "air": "vacuum outside the station (no aerodynamic force)",
               "T_ball": "SCENARIO: as the Moon, a habitat-conditioned ball at 20 C in the shade",
               "task": "with g = 0 a single paddle cannot bounce the ball back to itself; a fixed rigid wall at the apex height returns it (the same "
                       "rigid-plane impact as the paddle and the ITTF steel block; one controlled robot, the wall is a known boundary)"}),
}


# ------------------------------------------------------------------------------------------------------------- ball at temperature
@dataclass
class BallState:
    """Ball properties at temperature ``T``: outer radius, ABS density, shell and gas mass, gas pressure in the undeformed cavity, E, yield stress."""

    T: float
    radius: float
    rho_abs: float
    mass_shell: float
    mass_gas: float
    p_gas: float           # absolute gas pressure in the undeformed cavity [Pa]
    E: float
    sigma_y: float
    E_ratio: float         # E(T) / E(23 C)

    @property
    def mass(self) -> float:
        return self.mass_shell + self.mass_gas


def ball_at(env: Environment, sigma_y_cal: float, *, T_cal: float = T_SEAL, radius0: float = 0.020, mass: float = 2.7e-3,
            E_ref: float = 2.3e9, rho0: float = 1040.0, wall0: float = 5.3342e-4) -> BallState:
    """The ball at ``env.T_ball``. Geometry: isotropic thermal strain of ABS from the sealing state (ABS_CTE), the mass unchanged (density
    rho0 / s^3). Gas: the air sealed at P_SEAL, T_SEAL in the cavity of radius radius0 - wall0 (``wall0``: the wall of the 600 element shell ball
    at 2.7 g, 1040 kg/m^3), fixed amount, ideal gas: p = P_SEAL (T / T_SEAL) / s^3. Modulus: E = E_ref E'(T) / E'(23 C) (DMA ratio, E_ref the
    ISO 527 value at 23 C). Yield stress: the calibrated ``sigma_y_cal`` at ``T_cal`` scaled with the modulus, sigma_y(T) = sigma_y_cal
    E(T) / E(T_cal): ASSUMPTION of a constant yield strain (Brown, Mater. Sci. Eng. 8 (1971) 69-73: the yield stress of glassy polymers is
    about proportional to their modulus as the temperature changes)."""
    s = 1.0 + ABS_CTE * (env.T_ball - T_SEAL)
    V_seal = 4.0 / 3.0 * np.pi * (radius0 - wall0) ** 3
    n = P_SEAL * V_seal / (R_GAS * T_SEAL)
    p = n * R_GAS * env.T_ball / (V_seal * s ** 3)
    ratio = abs_modulus_ratio(env.T_ball)
    return BallState(T=env.T_ball, radius=radius0 * s, rho_abs=rho0 / s ** 3, mass_shell=mass, mass_gas=n * M_AIR, p_gas=p,
                     E=E_ref * ratio, sigma_y=sigma_y_cal * ratio / abs_modulus_ratio(T_cal), E_ratio=ratio)


def shell_ball(env: Environment, ball: BallState, viscoelastic: bool = True, **kw):
    """The shell FEM ball (:class:`~src.grasp.shell_ball.ShellBall`) of ``ball`` in ``env``: rigid-body projection, real initial spin, the
    sealed air as an enclosed gas (adiabatic, gamma 1.4, during the impact; ambient pressure ``env.p``), ABS viscoelasticity (:func:`prony_for`
    at the ball temperature) in parallel with the J2 plasticity."""
    from .shell_ball import ShellBall

    pr = prony_for(ball.T) if viscoelastic else None
    return ShellBall(ball.sigma_y, E=ball.E, rho=ball.rho_abs, radius=ball.radius, mass=ball.mass_shell, projection=True,
                     gas=dict(p_ref=ball.p_gas, p_amb=env.p, gamma=GAMMA_AIR), prony=pr, **kw)


def hoop_stress(dp: float, R_mid: float, t: float) -> float:
    """Membrane stress of a thin sphere under the pressure difference dp: dp R / (2 t)."""
    return dp * R_mid / (2.0 * t)


def radiative_cooling_rate(T: float, mass: float = 2.7e-3, radius: float = 0.020, emissivity: float = 0.9, cp: float = 1400.0,
                           T_sink: float = 3.0) -> float:
    """dT/dt [K/s] of a ball radiating to a sink at ``T_sink`` (shade, no sunlight, no regolith view): lumped capacitance, ABS cp about
    1.3 to 1.5 kJ/(kg K) (1400 used), emissivity 0.9 (ASSUMED for a matte white polymer). Used only to bound the constant-temperature scenario."""
    s = 5.670374419e-8
    return -emissivity * s * 4.0 * np.pi * radius ** 2 * (T ** 4 - T_sink ** 4) / (mass * cp)


# ------------------------------------------------------------------------------------------------------------- aerodynamics
def cd_sphere(Re: float) -> float:
    """Smooth sphere drag coefficient, Clift and Gauvin (1970) (Clift, Grace and Weber 1978, Table 5.2), Re below 3e5."""
    if Re <= 0.0:
        return np.inf
    if Re > 3.0e5:
        raise ValueError(f"Re {Re:.3g} above the subcritical range of the Clift-Gauvin drag correlation")
    return 24.0 / Re * (1.0 + 0.15 * Re ** 0.687) + 0.42 / (1.0 + 4.25e4 * Re ** -1.16)


LOTH_RE_MAX = 2000.0


def cl_spin(Re: float, W: float) -> float:
    """Magnus lift coefficient of a spinning sphere, Loth (2008); W = omega d / (2 U). Fitted for Re up to about 2000 (see the module doc)."""
    return W * (1.0 - (0.675 + 0.15 * (1.0 + np.tanh(0.28 * (W - 2.0)))) * np.tanh(0.18 * np.sqrt(max(Re, 0.0))))


@dataclass
class Aero:
    """Air forces on the ball in ``env``; ``magnus``: on/off."""

    env: Environment
    radius: float = 0.020
    magnus: bool = True

    @property
    def area(self) -> float:
        return np.pi * self.radius ** 2

    @property
    def volume(self) -> float:
        return 4.0 / 3.0 * np.pi * self.radius ** 3

    def reynolds(self, U: float) -> float:
        e = self.env
        return 0.0 if e.vacuum else e.rho * U * 2.0 * self.radius / e.mu

    def forces(self, v, omega) -> tuple[np.ndarray, np.ndarray, float]:
        """(drag, lift, Re) on a ball moving at ``v`` with spin ``omega`` in still gas."""
        e = self.env
        z = np.zeros(3)
        if e.vacuum:
            return z, z, 0.0
        v = np.asarray(v, float)
        U = float(np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
        if U < 1e-12:
            return z, z, 0.0
        Re = self.reynolds(U)
        D = -0.5 * e.rho * cd_sphere(Re) * self.area * U * v
        L = z
        if self.magnus:
            w = omega
            c = np.array([w[1] * v[2] - w[2] * v[1], w[2] * v[0] - w[0] * v[2], w[0] * v[1] - w[1] * v[0]])
            nc = float(np.linalg.norm(c))
            if nc > 1e-15:
                W = float(np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])) * self.radius / U
                L = 0.5 * e.rho * cl_spin(Re, W) * self.area * U * U * c / nc
        return D, L, Re


class Flight:
    """Rigid ball between impacts: m_eff dv/dt = (m - rho V) g + F_D + F_L, m_eff = m + C_A rho V (the gas inside moves with the ball;
    its spin and the aerodynamic spin-down torque are not modelled, so omega is constant between impacts)."""

    C_A = 0.5

    def __init__(self, env: Environment, ball: BallState, magnus: bool = True) -> None:
        self.env, self.ball = env, ball
        self.aero = Aero(env, ball.radius, magnus)
        V = self.aero.volume
        self.m = ball.mass
        self.m_eff = ball.mass + self.C_A * env.rho * V
        self.f_grav = np.array([0.0, 0.0, -(ball.mass - env.rho * V) * env.g])

    def accel(self, v, omega) -> np.ndarray:
        D, L, _ = self.aero.forces(v, omega)
        return (self.f_grav + D + L) / self.m_eff

    def rk4(self, x, v, omega, h):
        a1 = self.accel(v, omega)
        v2 = v + 0.5 * h * a1
        a2 = self.accel(v2, omega)
        v3 = v + 0.5 * h * a2
        a3 = self.accel(v3, omega)
        v4 = v + h * a3
        a4 = self.accel(v4, omega)
        return x + h / 6.0 * (v + 2 * v2 + 2 * v3 + v4), v + h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)

    def terminal_speed(self) -> float:
        """Fall speed where drag balances the apparent weight (Cd at that Re, fixed point)."""
        e, a = self.env, self.aero
        W = (self.ball.mass - e.rho * a.volume) * e.g
        U = 5.0
        for _ in range(200):
            U = np.sqrt(2.0 * W / (e.rho * cd_sphere(a.reynolds(U)) * a.area))
        return float(U)


def describe(env: Environment, U: float, radius: float = 0.020) -> dict:
    """Reynolds and Mach numbers and the drag coefficient at the speed ``U``."""
    if env.vacuum:
        return dict(Re=0.0, Mach=0.0, Cd=None)
    Re = env.rho * U * 2 * radius / env.mu
    return dict(Re=Re, Mach=U / env.sound_speed, Cd=cd_sphere(Re))
