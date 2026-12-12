"""Thrusters of the BlueROV2 Heavy: layout, static thrust curves of the Blue Robotics T200 and the thruster dynamics.

Layout (``heavy_layout``): eight T200. Directions of positive thrust from the thrust configuration matrix of von Benzon et al.
(2022) (simulator file TAM.mat; four horizontal thrusters at +-45 deg in the vectored arrangement, four vertical ones);
positions of the propeller centres from the CAD assembly (``src/rov/vehicle_mesh.py``), which differ by 1 to 8 cm from the
published arms (research.md): the published horizontal thrusters sit 85 mm below the CG (Wu 2018 Table 4.2, a value the
ROV Simulator's matrix drops: its roll and pitch rows are zero for them), the CAD puts the propeller axes 5 mm below the centre
of the bounding box.

Propeller and motor (``PropellerBank``, the default since 2026-11-23): the shared model of src/marine/propeller.py with the
T200 identified by examples/o_rov/t200_propeller.py (results/rom/t200_propulsion.json): the commanded static force sets, through
the model's own bollard curve at the battery voltage, the armature voltage of the motor (averaged PWM drive of the ESC); that
voltage goes through the thruster dynamics K(s) below (the ESC's response); the shaft speed of each motor is a state (DC
motor with k_e, R from Blue Robotics' rpm and current data, rotor inertia); thrust and torque from the four-quadrant
open-water table (BEMT of the CAD blade outline with Blue Robotics' pitch, its bollard level matched to the data: the duct)
at the advance speed V_A = (v_r + omega x r) . e of each propeller (velocity relative to the water). The thrust acts along e
at the propeller, the motor's reaction torque -h Q_m e about it (h: the hand of the CAD propeller). J = 0 reproduces the
bollard data within 4 to 5 % in thrust and 2 to 5 % in rpm at 10 to 20 V.

Static thrust (the previous model, ``ThrusterBank``; and the source of the bollard data):
* ``T200Table``: Blue Robotics' public bollard data (PWM 1100 to 1900 us at 10 to 20 V), bilinear in PWM and voltage; the
  dead band of the ESC (1476 to 1524 us) gives zero thrust. ``force(pwm, volt)`` and its inverse ``pwm(F, volt)`` (each
  branch is monotonic). Bollard values at every speed.
* ``vonbenzon_force(V)``: the regression of von Benzon et al. (2022, eq. 18) of the force against the normalised input
  ``V in [-1, 1]`` (their pool tests, prior work Pedersen et al. 2019), max +-30.4 N.

Dynamics: von Benzon et al. (2022, eq. 19), identified from MathWorks' thruster data: unity-DC-gain third-order transfer
function from the commanded static force to the force,

    K(s) = (6136 s + 108700) / (s^3 + 89 s^2 + 9258 s + 108700),

as a controllable canonical state-space system per thruster (poles -12.5 and -38.3 +- 86.4 i rad/s).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
T200_DIR = ROOT / "examples" / "o_rov" / "assets" / "t200"
T200_PROP = ROOT / "examples" / "o_rov" / "results" / "rom" / "t200_propulsion.json"
KGF = 9.80665

# von Benzon et al. 2022 eq. 19
K_NUM = (6136.0, 108700.0)                 # b1, b0
K_DEN = (89.0, 9258.0, 108700.0)           # a2, a1, a0
NAMES = ["FR", "FL", "BR", "BL", "TFL", "TFR", "TBL", "TBR"]   # columns of the published TAM (research.md: column mapping)


ESC_DEADBAND = 25.0       # [us] each side of 1500 us (Blue Robotics: 1475 to 1525 us)


def esc_duty(pwm):
    """Duty cycle of the T200's speed controller against the PWM input (averaged drive model): linear from the end of the dead
    band to +-1 at 1900 / 1100 us (examples/o_rov/t200_propeller.py)."""
    pwm = np.asarray(pwm, float)
    return np.sign(pwm - 1500.0) * np.clip((np.abs(pwm - 1500.0) - ESC_DEADBAND) / (400.0 - ESC_DEADBAND), 0.0, 1.0)


def vonbenzon_force(V):
    V = np.clip(np.asarray(V, float), -1.0, 1.0)
    return -140.3 * V ** 9 + 389.9 * V ** 7 - 404.1 * V ** 5 + 176.0 * V ** 3 + 8.9 * V


def vonbenzon_input(F, n: int = 2001):
    """Inverse of :func:`vonbenzon_force` (monotonic on [-1, 1]) by table interpolation."""
    v = np.linspace(-1.0, 1.0, n)
    f = vonbenzon_force(v)
    return np.interp(np.asarray(F, float), f, v)


class T200Table:
    def __init__(self, directory: Path = T200_DIR):
        volts, rows = [], []
        for v in (10, 12, 14, 16, 18, 20):
            d = np.loadtxt(directory / f"T200_{v}V.csv", delimiter=",", skiprows=1)
            volts.append(float(v))
            rows.append(d)
        self.volts = np.array(volts)
        self.pwm = rows[0][:, 0]
        self.force = np.stack([r[:, 5] * KGF for r in rows])          # (nV, nPWM) [N]
        self.current = np.stack([r[:, 2] for r in rows])
        self.rpm = np.stack([r[:, 1] for r in rows])

    def _at_volt(self, a, volt):
        volt = float(np.clip(volt, self.volts[0], self.volts[-1]))
        i = int(np.clip(np.searchsorted(self.volts, volt) - 1, 0, len(self.volts) - 2))
        s = (volt - self.volts[i]) / (self.volts[i + 1] - self.volts[i])
        return (1 - s) * a[i] + s * a[i + 1]

    def curve(self, volt: float):
        return self.pwm, self._at_volt(self.force, volt)

    def force_of(self, pwm, volt: float):
        p, f = self.curve(volt)
        return np.interp(pwm, p, f)

    def limits(self, volt: float):
        p, f = self.curve(volt)
        return float(f.min()), float(f.max())

    def pwm_of(self, F, volt: float):
        """PWM for a thrust (the nearest achievable; zero thrust maps to 1500 us)."""
        p, f = self.curve(volt)
        F = np.asarray(F, float)
        lo = p < 1476
        hi = p > 1524
        out = np.full(F.shape, 1500.0)
        pos = F > 0
        neg = F < 0
        # forward branch: increasing in pwm; reverse branch: f increases with pwm too (from -max to 0)
        out[pos] = np.interp(F[pos], f[hi], p[hi])
        out[neg] = np.interp(F[neg], f[lo], p[lo])
        return out


@dataclass
class Layout:
    names: list
    r: np.ndarray      # (8, 3) propeller centres, body frame [m]
    e: np.ndarray      # (8, 3) unit direction of positive thrust, body frame

    def tam(self) -> np.ndarray:
        """6 x 8 thrust configuration matrix: column i = [e_i; r_i x e_i]."""
        return np.concatenate([self.e.T, np.cross(self.r, self.e).T], axis=0)


def published_tam() -> np.ndarray:
    import scipy.io as sio

    d = sio.loadmat(ROOT / "examples" / "o_rov" / "assets" / "bluerov2_heavy" / "raw" / "rovsim_parameters" / "TAM.mat")
    return np.asarray(d["T"], float)


def heavy_layout(source: str = "cad") -> Layout:
    """``cad``: propeller centres from the CAD, directions from the published TAM; ``published``: the published arms
    (von Benzon 2022 Table A1, horizontal thrusters at z = 0 as in their TAM)."""
    T = published_tam()
    e = T[:3].T.copy()
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    if source == "published":
        a = np.array([[0.156, 0.111, 0.0], [0.156, -0.111, 0.0], [-0.156, 0.111, 0.0], [-0.156, -0.111, 0.0],
                      [0.120, -0.218, 0.0], [0.120, 0.218, 0.0], [-0.120, -0.218, 0.0], [-0.120, 0.218, 0.0]])
        return Layout(list(NAMES), a, e)
    from .vehicle_mesh import VehicleMesh, part_centroid

    m = VehicleMesh.load()
    r = np.array([part_centroid(m, f"Prop_{n}") for n in NAMES])
    return Layout(list(NAMES), r, e)


class ThrusterBank:
    """Eight thrusters: commanded static forces -> forces through K(s) (state x (8, 3))."""

    def __init__(self, layout: Layout, f_min, f_max):
        self.layout = layout
        self.T = layout.tam()
        self.f_min = np.broadcast_to(np.asarray(f_min, float), (8,)).copy()
        self.f_max = np.broadcast_to(np.asarray(f_max, float), (8,)).copy()
        self.x = np.zeros((8, 3))
        self.cmd = np.zeros(8)

    def output(self, x=None) -> np.ndarray:
        x = self.x if x is None else x
        return K_NUM[1] * x[:, 0] + K_NUM[0] * x[:, 1]

    def deriv(self, x, cmd):
        a2, a1, a0 = K_DEN
        return np.stack([x[:, 1], x[:, 2], -a0 * x[:, 0] - a1 * x[:, 1] - a2 * x[:, 2] + cmd], axis=1)

    def set_command(self, f):
        self.cmd = np.clip(f, self.f_min, self.f_max)

    def tau(self, x=None) -> np.ndarray:
        return self.T @ self.output(x)


class PropellerBank(ThrusterBank):
    """Eight T200 with motor and propeller (module docstring). The input (``set_command``) is the commanded static force, as
    for ``ThrusterBank``; it is turned into the armature voltage of the bollard curve of the model at ``volt`` and filtered by
    K(s) (state ``x``, now in volts); ``prop`` (src/marine/propeller.Propulsor) holds the shaft speeds."""

    def __init__(self, layout: Layout, volt: float, rho: float = 1025.0, path: Path = T200_PROP, wake: float = 0.0,
                 thrust_deduction: float = 0.0):
        from ..marine.propeller import Propulsor, load_propulsion

        ow, mo, d = load_propulsion(path)
        self.prop = Propulsor(ow, mo, 8, rho)
        self.info = d
        self.volt = float(volt)
        # bollard thrust of the model against the armature voltage (monotonic): the static map of the allocation
        Vt = np.linspace(-self.volt, self.volt, 401)
        tab = Propulsor(ow, mo, len(Vt), rho)
        tab.steady(Vt, np.zeros(len(Vt)))
        self.V_tab, self.F_tab = Vt, tab.T.copy()
        super().__init__(layout, float(self.F_tab[0]), float(self.F_tab[-1]))
        order = [d["names"].index(n) for n in layout.names]
        self.hand = np.array([d["hands"][i] for i in order], float)
        self.react = -(self.hand[:, None] * layout.e).T          # (3, 8): torque on the body per unit motor torque
        self.w, self.t = float(wake), float(thrust_deduction)
        self._TAMt_w = (1.0 - self.w) * self.T.T
        self.Vcmd = np.zeros(8)
        self.Va = np.zeros(8)

    def set_command(self, f):
        self.cmd = np.clip(f, self.f_min, self.f_max)
        self.Vcmd = np.interp(self.cmd, self.F_tab, self.V_tab)

    def advance_speed(self, nu_r: np.ndarray) -> np.ndarray:
        """V_A of each propeller from the body velocity relative to the water nu_r (6,)."""
        # e . (v + w x r) = e . v + w . (r x e): the transposed thrust configuration matrix times nu_r
        return self._TAMt_w @ nu_r

    def tau_from(self, T: np.ndarray, Qm: np.ndarray) -> np.ndarray:
        tau = self.T @ ((1.0 - self.t) * T)
        tau[3:] += self.react @ Qm
        return tau
