"""Propeller and rotor aerodynamics by blade element momentum theory (BEMT), with a precomputed table for
real time.

Method
------
Each blade is split into ``n_elements`` radial elements (sine spacing, finer toward the tip). An element
at radius ``r`` and azimuth ``psi`` sees the axial velocity ``U_P = V_ax + v(r) (1 + k_x (r/R) cos psi)``
through the disk and the tangential velocity ``U_T = Omega r + V_ip sin psi - v_t(r)``, where ``V_ax``
is the free-stream component along the rotor axis (positive when the air enters the disk from the front,
i.e. climb or forward flight of a propeller), ``V_ip`` the in-plane component (edgewise or oblique flow),
``v`` the induced axial velocity and ``v_t`` the swirl at the disk. The inflow angle is
``phi = atan2(U_P, U_T)``, the angle of attack ``alpha = beta(r) - phi`` with the blade pitch angle
``beta`` (chord line to rotation plane), and the section lift and drag come from a 2-D polar
``c_l(alpha, Re), c_d(alpha, Re)`` defined over the full circle (``AirfoilPolar``).

The induced velocity of every annulus is found from the balance between the blade-element thrust,
averaged over ``n_azimuth`` azimuth stations, and the momentum thrust of the annulus (Glauert's
formula for oblique flow), ``dT = 2 rho dA F v sqrt((V_ax + v)^2 + V_ip^2)``, with the Prandtl tip and
hub loss factor ``F`` (Glauert 1935; e.g. Leishman 2006, ch. 3). The momentum relation is made
monotone in ``v`` over every working state so that a bracketed root finder (Illinois / regula falsi,
vectorised over all annuli and operating points) always converges:

* propeller and helicopter normal working state, ``V_ax >= 0``: Glauert's formula; for a windmilling
  propeller (``v < -0.4 V_ax``, the turbulent-wake state) Buhl's empirical correction (Buhl 2005,
  NREL/TP-500-36834) continued linearly beyond ``v = -V_ax``;
* descent, ``V_ax < 0``: windmill-brake branch for ``0 <= v <= -V_ax / 2``, then the thrust is held
  at the windmill-brake maximum until the normal-working-state branch (``V_ax + v > 0``) exceeds it.
  This joins the two valid momentum branches continuously through the vortex ring state (VRS); it
  is NOT a VRS model (see Limitations).

The swirl is taken from the annulus angular momentum, ``dQ = 2 rho dA F U v_t r``, updated in an
outer fixed-point loop (``n_outer`` passes). In oblique flow the induced velocity varies linearly fore
and aft with the Pitt and Peters skewed-wake factor ``k_x = 15 pi / 32 tan(chi / 2)``, ``chi`` the wake
skew angle (Pitt and Peters 1981); this produces the hub rolling and pitching moments.

Outputs per rotor: thrust ``T`` (along the rotor axis), drag torque ``Q`` (opposing the rotation) and
shaft power ``P = Q Omega``, the in-plane H force (and side force) and the hub moments from the
azimuthal thrust asymmetry, all in a wind-aligned frame and, through ``forces``, in the rotor frame.
UIUC conventions: ``J = V / (n D)``, ``C_T = T / (rho n^2 D^4)``, ``C_P = P / (rho n^3 D^5)``,
``n`` in rev/s.

Airfoil polars
--------------
``AirfoilPolar.from_neuralfoil`` evaluates NeuralFoil (Sharpe and Hansman 2025, MIT licence,
github.com/peterdsharpe/NeuralFoil, a neural network trained on XFoil; transition with ``n_crit = 9``)
for ``-20 deg <= alpha <= 25 deg`` at Reynolds numbers 1e4 to 2e6 and keeps it between the negative and
positive stall angles (minimum and maximum ``c_l``); beyond stall the Viterna and Corrigan (1982)
extrapolation with ``c_d,max = 1.11 + 0.018 AR`` (as in NREL AirfoilPrep, Hansen 2004) gives the
polar over the whole circle, so reverse flow and any angle of attack are handled. Polars are cached
as ``.npz`` (``save`` / ``load``) so that NeuralFoil is needed only to build them.
``AirfoilPolar.thin_airfoil`` is a dependency-free thin-airfoil / flat-plate polar (``c_l = 2 pi
(alpha - alpha_0)``, quadratic drag, Viterna post-stall), used in tests and as a fallback.

Real time
---------
A direct BEMT call costs about 3 ms for one rotor (4.6 ms for four rotors in one call, 0.9 ms per point
in batches of 1000; numpy on one core, 2026-10-26, machine shared with other jobs), too slow for several
rotors at a 1 kHz physics rate. ``RotorTable`` stores the six force and moment coefficients,
normalised by ``rho A V_tot^2`` with ``V_tot^2 = (Omega R)^2 + V^2``, over the advance angle
``xi = atan2(V, Omega R)`` (0 hover, pi/2 stopped rotor; 33 nodes, 0.02 rad up to 0.4), the inflow
angle ``theta`` between the air velocity and the rotor axis (0 axial inflow from the front, pi/2
edgewise, pi pure descent; 7.5 deg) and the Reynolds velocity ``V_tot rho / rho_0`` (7 log-spaced
values, 5 to 320 m/s), and interpolates them trilinearly: about 0.07 ms per call for one to four
rotors. Built in about 7 s. Error against the direct BEMT (``RotorTable.check``, PX4 propellers,
normalised by the static load at the same speed): thrust p95 1.3 %, max 3.8 % in climb and forward /
edgewise flight; p95 3 to 5 %, max 10 % in descent, where the BEMT itself is not smooth.

Validation (``scripts/flight/validate_propeller_uiuc.py``, ``results/validation/propeller``)
----------------------------------------------------------------------------------------
Against the UIUC wind-tunnel data of APC 10x4.7SF and 11x4.7SF (held out; the section, NACA 6409 with
``n_crit = 5``, was selected on the APC 11x3.8SF data): static ``C_T`` -4 %, ``C_P`` -9 to -10 %;
over the measured advance ratios RMS errors of 9 % (``C_T``) and 14 % (``C_P``) of the static values;
zero-thrust advance ratio 8 to 9 % low. A generic NACA 4412 (``n_crit = 9``) underpredicts static
``C_T`` and ``C_P`` by 25 to 29 %.

Valid range and limitations
---------------------------
* Valid: hover, climb, propeller forward flight up to and beyond the zero-thrust advance ratio
  (windmilling with the Buhl correction), edgewise and oblique flow up to advance ratios
  ``mu = V_ip / (Omega R)`` of about 0.3 to 0.4 (beyond that reverse flow on the retreating side and
  the uniform-in-azimuth momentum balance make it increasingly approximate), and fast descent in the
  windmill-brake state (``V_ax < -2 v_h``, ``v_h`` the hover induced velocity).
* Not modelled: the vortex ring state (``-2 v_h < V_ax < 0`` at low ``mu``; ``solve`` flags it with
  ``vrs``; the thrust loss and fluctuation are absent), ground effect, rotor-rotor and rotor-airframe
  interaction (wake impingement, blockage), blade flapping and elasticity (rigid blades: the hub
  moments are those of a rigid rotor), unsteady aerodynamics and dynamic inflow (the inflow is
  quasi-steady), rotational stall delay (3-D augmentation near the root), compressibility (tip Mach
  numbers here stay below 0.5), and radial flow.
* The polar is 2-D and of one section shape for the whole blade.

References
----------
Glauert, H. (1935), Airplane propellers, in Aerodynamic Theory vol. IV, Springer.
Leishman, J.G. (2006), Principles of Helicopter Aerodynamics, 2nd ed., Cambridge University Press.
Buhl, M.L. (2005), A new empirical relationship between thrust coefficient and induction factor for
the turbulent windmill state, NREL/TP-500-36834.
Pitt, D.M. and Peters, D.A. (1981), Theoretical prediction of dynamic-inflow derivatives, Vertica 5.
Viterna, L.A. and Corrigan, R.D. (1982), Fixed pitch rotor performance of large horizontal axis wind
turbines, NASA CP-2230.
Sharpe, P. and Hansman, R.J. (2025), NeuralFoil: an airfoil aerodynamics analysis tool using physics-
informed machine learning, arXiv:2503.16323.
Brandt, J.B. and Selig, M.S. (2011), Propeller performance data at low Reynolds numbers, AIAA 2011-1255
(UIUC Propeller Data Site, m-selig.ae.illinois.edu/props).

    from src.aero.propeller import AirfoilPolar, BladeGeometry, Propeller
    polar = AirfoilPolar.from_neuralfoil("naca4412")
    prop = Propeller(BladeGeometry.from_uiuc("data/propellers/uiuc/apcsf_10x4.7_geom.txt", 0.254), polar)
    out = prop.solve(omega=600.0, v_axial=5.0)          # thrust, torque, power, ...
    table = prop.build_table()                           # real-time path
    force, moment = table.forces(600.0, [[0.0, 0.0, -5.0]], direction="ccw")
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "propellers"

AIR_DENSITY = 1.225  # kg/m^3, ISA sea level
AIR_VISCOSITY = 1.81e-5  # Pa s, dynamic viscosity at 15 C
TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------------------------------------
# Airfoil polars
# --------------------------------------------------------------------------------------------------------

def _viterna_branch(a, a_s, cl_s, cd_s, cd_max, cd_floor):
    """Post-stall lift and drag for ``a_s <= a <= pi`` (radians) from the stall point ``(a_s, cl_s, cd_s)``.

    Viterna and Corrigan (1982) up to 90 deg; 90 to 180 deg - a_s by reflection with lift scaled by 0.7;
    the last a_s degrees before 180 deg a linear lift ramp to zero (NREL AirfoilPrep, Hansen 2004)."""
    a = np.asarray(a, np.float64)
    B1 = cd_max
    B2 = (cd_s - cd_max * np.sin(a_s) ** 2) / np.cos(a_s)
    A1 = 0.5 * B1
    A2 = (cl_s - cd_max * np.sin(a_s) * np.cos(a_s)) * np.sin(a_s) / np.cos(a_s) ** 2

    def vit(x):
        s = np.maximum(np.sin(x), 1e-9)
        return A1 * np.sin(2 * x) + A2 * np.cos(x) ** 2 / s, B1 * np.sin(x) ** 2 + B2 * np.cos(x)

    cl = np.empty_like(a)
    cd = np.empty_like(a)
    m1 = a <= 0.5 * np.pi
    cl[m1], cd[m1] = vit(a[m1])
    m2 = (a > 0.5 * np.pi) & (a <= np.pi - a_s)
    c2, d2 = vit(np.pi - a[m2])
    cl[m2], cd[m2] = -0.7 * c2, d2
    m3 = a > np.pi - a_s
    _, d3 = vit(np.pi - a[m3])
    cl[m3] = 0.7 * cl_s * (a[m3] - np.pi) / a_s
    cd[m3] = d3
    return cl, np.maximum(cd, cd_floor)


@dataclass
class AirfoilPolar:
    """Section lift and drag coefficients over the full circle of angle of attack and a range of Reynolds
    numbers, on a uniform grid in ``alpha`` (radians, -pi to pi) and in ``log10(Re)``.

    ``cl`` and ``cd`` have shape ``(n_re, n_alpha)``. Outside the Reynolds range the nearest polar is used
    (clamped). ``alpha_stall`` holds the (negative, positive) stall angles per Reynolds number."""

    alpha: np.ndarray
    log_re: np.ndarray
    cl: np.ndarray
    cd: np.ndarray
    name: str = ""
    source: str = ""
    alpha_stall: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.alpha = np.asarray(self.alpha, np.float64)
        self.log_re = np.asarray(self.log_re, np.float64)
        self.cl = np.ascontiguousarray(self.cl, np.float64)
        self.cd = np.ascontiguousarray(self.cd, np.float64)
        self._a0 = float(self.alpha[0])
        self._da = float(self.alpha[1] - self.alpha[0])
        self._na = len(self.alpha)
        self._lr0 = float(self.log_re[0])
        self._dlr = float(self.log_re[1] - self.log_re[0]) if len(self.log_re) > 1 else 1.0
        self._nre = len(self.log_re)
        self._clf = self.cl.ravel()
        self._cdf = self.cd.ravel()

    @property
    def re_range(self) -> tuple[float, float]:
        return float(10 ** self.log_re[0]), float(10 ** self.log_re[-1])

    def __call__(self, alpha, re):
        """``(c_l, c_d)`` at angle of attack ``alpha`` [rad] (any value, wrapped to [-pi, pi)) and Reynolds
        number ``re`` (bilinear in alpha and log10 Re)."""
        a = np.mod(np.asarray(alpha, np.float64) - self._a0, TWO_PI) / self._da
        i = np.minimum(a.astype(np.int64), self._na - 2)
        t = a - i
        if self._nre > 1:
            lr = (np.log10(np.maximum(re, 1.0)) - self._lr0) / self._dlr
            lr = np.clip(lr, 0.0, self._nre - 1.000001)
            j = lr.astype(np.int64)
            s = lr - j
            k0 = j * self._na + i
            k1 = k0 + self._na
            cl0 = self._clf[k0] + t * (self._clf[k0 + 1] - self._clf[k0])
            cl1 = self._clf[k1] + t * (self._clf[k1 + 1] - self._clf[k1])
            cd0 = self._cdf[k0] + t * (self._cdf[k0 + 1] - self._cdf[k0])
            cd1 = self._cdf[k1] + t * (self._cdf[k1 + 1] - self._cdf[k1])
            return cl0 + s * (cl1 - cl0), cd0 + s * (cd1 - cd0)
        cl = self._clf[i] + t * (self._clf[i + 1] - self._clf[i])
        cd = self._cdf[i] + t * (self._cdf[i + 1] - self._cdf[i])
        return cl, cd

    # ---- construction -------------------------------------------------------------------------------
    @staticmethod
    def _full_circle(alpha_grid, a_att, cl_att, cd_att, aspect_ratio):
        """Extend an attached-flow polar sampled at ``a_att`` (rad) to the full circle (Viterna both sides).

        The stall angles are where ``c_l`` is maximal on [2, 22] deg and minimal on [-18, -1] deg."""
        cd_max = 1.11 + 0.018 * min(aspect_ratio, 50.0)
        deg = np.degrees(a_att)
        pos = np.flatnonzero((deg >= 2.0) & (deg <= 22.0))
        neg = np.flatnonzero((deg >= -18.0) & (deg <= -1.0))
        ip = pos[np.argmax(cl_att[pos])]
        ineg = neg[np.argmin(cl_att[neg])]
        a_p, a_n = a_att[ip], a_att[ineg]
        cd_floor = float(np.min(cd_att))
        cl = np.empty_like(alpha_grid)
        cd = np.empty_like(alpha_grid)
        mid = (alpha_grid >= a_n) & (alpha_grid <= a_p)
        cl[mid] = np.interp(alpha_grid[mid], a_att, cl_att)
        cd[mid] = np.interp(alpha_grid[mid], a_att, cd_att)
        hi = alpha_grid > a_p
        cl[hi], cd[hi] = _viterna_branch(alpha_grid[hi], a_p, cl_att[ip], cd_att[ip], cd_max, cd_floor)
        lo = alpha_grid < a_n
        c, d = _viterna_branch(-alpha_grid[lo], -a_n, -cl_att[ineg], cd_att[ineg], cd_max, cd_floor)
        cl[lo], cd[lo] = -c, d
        return cl, cd, (a_n, a_p)

    @classmethod
    def from_neuralfoil(cls, airfoil="naca4412", *, re_values=None, aspect_ratio: float = 6.0,
                        n_crit: float = 9.0, model_size: str = "xlarge", name: str | None = None,
                        n_alpha: int = 1441) -> "AirfoilPolar":
        """Polar from NeuralFoil (attached flow and stall) plus Viterna post-stall (module docstring).

        Args:
            airfoil: an aerosandbox airfoil name (e.g. ``"naca4412"``) or ``(N, 2)`` coordinates in Selig
                order (upper trailing edge, around the leading edge, lower trailing edge), chord 1.
            re_values: Reynolds numbers of the table (default 13 values log-spaced from 1e4 to 2e6).
            aspect_ratio: blade aspect ratio for the Viterna ``c_d,max`` (radius over mean chord).
        """
        import aerosandbox as asb  # noqa: PLC0415 (optional dependency, only to build polars)
        import neuralfoil as nf  # noqa: PLC0415

        if re_values is None:
            re_values = np.geomspace(1e4, 2e6, 13)
        re_values = np.asarray(re_values, np.float64)
        if isinstance(airfoil, str):
            af = asb.Airfoil(airfoil)
            label = name or airfoil
        else:
            af = asb.Airfoil(coordinates=np.asarray(airfoil, np.float64))
            label = name or "custom"
        a_att = np.radians(np.arange(-20.0, 25.0001, 0.25))
        alpha = np.linspace(-np.pi, np.pi, n_alpha)
        cl = np.zeros((len(re_values), n_alpha))
        cd = np.zeros_like(cl)
        stall = np.zeros((len(re_values), 2))
        conf = []
        for k, re in enumerate(re_values):
            r = nf.get_aero_from_airfoil(af, alpha=np.degrees(a_att), Re=float(re), n_crit=n_crit,
                                         model_size=model_size)
            c_l, c_d = np.asarray(r["CL"], np.float64), np.asarray(r["CD"], np.float64)
            cl[k], cd[k], stall[k] = cls._full_circle(alpha, a_att, c_l, c_d, aspect_ratio)
            inside = (a_att >= stall[k, 0]) & (a_att <= stall[k, 1])
            conf.append(float(np.mean(np.asarray(r["analysis_confidence"])[inside])))
        src = (f"NeuralFoil {getattr(nf, '__version__', '')} ({model_size}, n_crit={n_crit}) between the stall "
               f"angles, Viterna-Corrigan beyond (AR={aspect_ratio:.1f})")
        return cls(alpha, np.log10(re_values), cl, cd, name=label, source=src, alpha_stall=stall,
                   meta={"neuralfoil_confidence_attached": conf, "n_crit": n_crit, "aspect_ratio": aspect_ratio})

    @classmethod
    def thin_airfoil(cls, camber: float = 0.04, cd0: float = 0.015, k_drag: float = 1.0,
                     alpha_stall_deg: float = 12.0, aspect_ratio: float = 6.0, n_alpha: int = 1441,
                     name: str = "thin-airfoil") -> "AirfoilPolar":
        """Dependency-free polar: thin-airfoil lift ``c_l = 2 pi (alpha - alpha_0)``, ``alpha_0 = -2 camber``
        (parabolic camber line), drag ``c_d = cd0 + k_drag (alpha - alpha_0)^2``, symmetric stall at
        ``alpha_0 +- alpha_stall`` and Viterna beyond; independent of Reynolds number."""
        a0 = -2.0 * camber
        a_s = np.radians(alpha_stall_deg)
        a_att = np.linspace(a0 - a_s, a0 + a_s, 201)
        a_att = np.concatenate([a_att, [np.radians(-18.5), np.radians(22.5)]])
        a_att.sort()
        x = np.clip(a_att, a0 - a_s, a0 + a_s) - a0
        cl_att = TWO_PI * x
        cd_att = cd0 + k_drag * x**2
        alpha = np.linspace(-np.pi, np.pi, n_alpha)
        cl, cd, st = cls._full_circle(alpha, a_att, cl_att, cd_att, aspect_ratio)
        return cls(alpha, np.array([5.0]), cl[None], cd[None], name=name,
                   source=f"thin airfoil, camber {camber}, cd0 {cd0}, Viterna post-stall",
                   alpha_stall=np.array([st]))

    # ---- persistence --------------------------------------------------------------------------------
    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, alpha=self.alpha, log_re=self.log_re, cl=self.cl, cd=self.cd,
                            alpha_stall=self.alpha_stall if self.alpha_stall is not None else np.zeros((0, 2)),
                            info=json.dumps({"name": self.name, "source": self.source, "meta": self.meta}))

    @classmethod
    def load(cls, path) -> "AirfoilPolar":
        d = np.load(path, allow_pickle=False)
        info = json.loads(str(d["info"]))
        st = d["alpha_stall"]
        return cls(d["alpha"], d["log_re"], d["cl"], d["cd"], name=info["name"], source=info["source"],
                   alpha_stall=st if len(st) else None, meta=info.get("meta", {}))

    @classmethod
    def cached(cls, airfoil="naca4412", *, aspect_ratio: float = 6.0, name: str | None = None,
               cache_dir=None, **kw) -> "AirfoilPolar":
        """Load ``<cache_dir>/<name>_ar<AR>.npz`` or build it with NeuralFoil and save it."""
        label = name or (airfoil if isinstance(airfoil, str) else "custom")
        cache_dir = Path(cache_dir) if cache_dir is not None else DATA_DIR / "polars"
        path = cache_dir / f"{label}_ar{aspect_ratio:.1f}.npz"
        if path.exists():
            return cls.load(path)
        polar = cls.from_neuralfoil(airfoil, aspect_ratio=aspect_ratio, name=label, **kw)
        polar.save(path)
        return polar


# --------------------------------------------------------------------------------------------------------
# Blade geometry
# --------------------------------------------------------------------------------------------------------

@dataclass
class BladeGeometry:
    """Radial distribution of chord and pitch angle of a propeller blade.

    ``r`` [m] stations from root to tip, ``chord`` [m], ``twist`` [rad] the angle between the chord line
    and the rotation plane (positive with the leading edge toward the thrust side). ``hub_radius``
    defaults to the first station (the blade elements start there)."""

    radius: float
    r: np.ndarray
    chord: np.ndarray
    twist: np.ndarray
    n_blades: int = 2
    hub_radius: float | None = None
    name: str = ""
    source: str = ""

    def __post_init__(self):
        self.r = np.asarray(self.r, np.float64)
        self.chord = np.asarray(self.chord, np.float64)
        self.twist = np.asarray(self.twist, np.float64)
        if self.hub_radius is None:
            self.hub_radius = float(self.r[0])

    @property
    def diameter(self) -> float:
        return 2.0 * self.radius

    def chord_at(self, r):
        return np.interp(r, self.r, self.chord)

    def twist_at(self, r):
        return np.interp(r, self.r, self.twist)

    def pitch(self, r=None):
        """Geometric pitch ``2 pi r tan(beta)`` [m] at ``r`` (default all stations)."""
        r = self.r if r is None else np.asarray(r, np.float64)
        return TWO_PI * r * np.tan(self.twist_at(r))

    def mean_chord(self) -> float:
        rr = np.linspace(self.hub_radius, self.radius, 200)
        return float(np.mean(self.chord_at(rr)))

    def aspect_ratio(self) -> float:
        return float((self.radius - self.hub_radius) / self.mean_chord())

    def solidity(self) -> float:
        """Thrust-weighted solidity ``3 B / (pi R^3) int c r^2 dr`` (Leishman 2006)."""
        rr = np.linspace(self.hub_radius, self.radius, 400)
        return float(3 * self.n_blades / (np.pi * self.radius**3) * np.trapezoid(self.chord_at(rr) * rr**2, rr))

    def scaled(self, factor: float, name: str | None = None) -> "BladeGeometry":
        """Geometrically similar blade scaled by ``factor`` (same twist)."""
        return BladeGeometry(self.radius * factor, self.r * factor, self.chord * factor, self.twist.copy(),
                             self.n_blades, self.hub_radius * factor, name or self.name,
                             self.source + (f", scaled by {factor:.4g}" if factor != 1 else ""))

    def to_dict(self) -> dict:
        return {"name": self.name, "source": self.source, "radius": self.radius, "n_blades": self.n_blades,
                "hub_radius": self.hub_radius, "r": self.r.tolist(), "chord": self.chord.tolist(),
                "twist_deg": np.degrees(self.twist).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "BladeGeometry":
        return cls(d["radius"], d["r"], d["chord"], np.radians(d["twist_deg"]), d.get("n_blades", 2),
                   d.get("hub_radius"), d.get("name", ""), d.get("source", ""))

    @classmethod
    def from_uiuc(cls, path, diameter: float, n_blades: int = 2, name: str | None = None) -> "BladeGeometry":
        """UIUC Propeller Data Site geometry file (columns ``r/R``, ``c/R``, ``beta`` [deg])."""
        d = np.loadtxt(path, skiprows=1)
        R = 0.5 * diameter
        return cls(R, d[:, 0] * R, d[:, 1] * R, np.radians(d[:, 2]), n_blades,
                   name=name or Path(path).stem.replace("_geom", ""), source=f"UIUC propeller data site, {Path(path).name}")


def blade_sections_from_mesh(path, *, scale: float = 1.0, hub_center=None, axis: int = 2, span_axis: int = 1,
                             rotation: str = "ccw", r_fractions=None, n_bins: int = 60) -> dict:
    """Chord, pitch angle, thickness and camber of a two-bladed propeller mesh at radial stations.

    The mesh (any trimesh-readable file; triangle soups are fine) is cut by planes normal to the blade
    span axis at ``r = f R`` for each blade (``R`` the tip radius of that blade). In each section the two
    points farthest apart are the leading and trailing edge; the leading edge is the one ahead in the
    direction of motion for the given rotation sense (``"ccw"``: positive about ``+axis``). The pitch
    angle is the chord-line angle to the rotation plane, positive with the leading edge toward
    ``+axis`` (the thrust side), so a mesh spun in its design sense yields positive angles. The mesh
    vertices are merged first so that each section is a closed outline (the largest one is the blade);
    its two arcs between the edges, resampled along the chord, give the thickness and the mean line,
    and its shoelace area the section area. Both blades are averaged.

    Args:
        path: mesh file. scale: factor applied to the vertices (as the SDF ``<scale>``).
        hub_center: rotation-axis position in the mesh frame (3,) before scaling; default the bounding-box
            centre. axis: index of the rotation axis; span_axis: index of the blade span direction.
        rotation: design sense of rotation about ``+axis``, ``"ccw"`` or ``"cw"``.
        r_fractions: stations as fractions of the tip radius (default 0.15 to 0.97).

    Returns a dict with ``radius`` (mean tip radius), per-station arrays ``r``, ``chord``, ``twist`` [rad],
    ``thickness_ratio``, ``camber_ratio``, ``camber_position``, ``area`` [m^2] and, per station, the
    normalised mean line and thickness on the chord bins (``x_bins``, ``mean_line``, ``thickness``),
    plus ``tip_radii`` (each blade) and ``blade_twist_spread`` (difference between the blades).
    """
    import trimesh  # noqa: PLC0415

    m = trimesh.load(str(path), force="mesh")
    v = np.asarray(m.vertices, np.float64) * scale
    m = trimesh.Trimesh(vertices=v, faces=m.faces, process=False)
    m.merge_vertices()  # join triangle soups so that the section outlines close
    c = (0.5 * (v.min(0) + v.max(0))) if hub_center is None else np.asarray(hub_center, np.float64) * scale
    c = c.copy()
    c[axis] = 0.0
    sigma = 1.0 if rotation == "ccw" else -1.0
    if r_fractions is None:
        r_fractions = np.concatenate([np.linspace(0.15, 0.9, 16), [0.93, 0.95, 0.97]])
    r_fractions = np.asarray(r_fractions, np.float64)
    e_a = np.zeros(3)
    e_a[axis] = 1.0
    xb = 0.5 * (1 - np.cos(np.pi * (np.arange(n_bins) + 0.5) / n_bins))  # cosine-spaced chord stations
    per_blade = []
    tips = []
    for s in (1.0, -1.0):
        d = np.zeros(3)
        d[span_axis] = s
        e_m = np.cross(e_a, d)  # direction of motion of this blade for ccw rotation
        R = float(np.max((v - c) @ d))
        tips.append(R)
        rows = []
        for f in r_fractions:
            sec = m.section(plane_origin=c + f * R * d, plane_normal=d)
            if sec is None:
                rows.append(None)
                continue
            best, area = None, 0.0
            for loop in sec.discrete:  # largest closed outline = the blade section
                q = np.column_stack([sigma * ((loop - c) @ e_m), (loop - c) @ e_a])
                if len(q) < 4 or np.linalg.norm(q[0] - q[-1]) > 1e-9:
                    continue
                A = 0.5 * abs(np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]))
                if A > area:
                    best, area = q[:-1], A
            if best is None:
                rows.append(None)
                continue
            uz = best
            dd = ((uz[:, None, :] - uz[None, :, :]) ** 2).sum(-1)
            i, j = np.unravel_index(np.argmax(dd), dd.shape)
            if uz[i, 0] < uz[j, 0]:
                i, j = j, i  # i: leading edge (ahead in the direction of motion)
            le, te = uz[i], uz[j]
            chord = float(np.linalg.norm(le - te))
            beta = float(np.arctan2(le[1] - te[1], le[0] - te[0]))
            e = (te - le) / chord
            n = np.array([-e[1], e[0]])
            if n[1] < 0:
                n = -n  # normal toward the thrust side
            xc = (uz - le) @ e / chord
            yc = (uz - le) @ n / chord
            k = len(uz)
            arc1 = np.arange(i, i + ((j - i) % k) + 1) % k  # the two arcs of the outline from LE to TE
            arc2 = np.arange(j, j + ((i - j) % k) + 1) % k
            ys = []
            for arc in (arc1, arc2):
                o = np.argsort(xc[arc])
                ys.append(np.interp(xb, xc[arc][o], yc[arc][o]))
            up, lo = (ys[0], ys[1]) if ys[0].mean() > ys[1].mean() else (ys[1], ys[0])
            th = np.maximum(up - lo, 0.0)
            cam = 0.5 * (up + lo)
            rows.append({"r": f * R, "chord": chord, "twist": beta, "thickness": th, "mean_line": cam,
                         "area": float(area)})
        per_blade.append(rows)
    R = float(np.mean(tips))
    keys = ["chord", "twist", "area"]
    out = {k: [] for k in keys + ["r", "thickness", "mean_line"]}
    spread = []
    for f, a, b in zip(r_fractions, *per_blade):
        rows = [x for x in (a, b) if x is not None]
        if not rows:
            continue
        out["r"].append(f * R)
        for k in keys:
            out[k].append(float(np.mean([x[k] for x in rows])))
        out["thickness"].append(np.mean([x["thickness"] for x in rows], axis=0))
        out["mean_line"].append(np.mean([x["mean_line"] for x in rows], axis=0))
        if len(rows) == 2:
            spread.append(abs(a["twist"] - b["twist"]))
    res = {k: np.asarray(val) for k, val in out.items()}
    res["radius"] = R
    res["tip_radii"] = tips
    res["x_bins"] = xb
    res["thickness_ratio"] = res["thickness"].max(1)
    res["camber_ratio"] = res["mean_line"].max(1)
    res["camber_position"] = xb[np.argmax(res["mean_line"], 1)]
    res["blade_twist_spread"] = np.asarray(spread)
    return res


def section_coordinates(x_stations, mean_line, thickness, n: int = 81) -> np.ndarray:
    """Airfoil coordinates (Selig order, chord 1) from a mean line and thickness distribution sampled at
    chord stations ``x_stations`` (e.g. those of ``blade_sections_from_mesh``).

    The mean line is put through (0, 0) and (1, 0), the thickness is closed at the leading edge with a
    ``sqrt(x)`` growth (round nose) and kept as sampled elsewhere; the result is resampled on cosine
    spacing."""
    x = np.concatenate([[0.0], np.asarray(x_stations), [1.0]])
    cam = np.concatenate([[mean_line[0]], mean_line, [mean_line[-1]]])
    cam = cam - (cam[0] + (cam[-1] - cam[0]) * x)
    th = np.concatenate([[0.0], thickness, [thickness[-1]]])
    xs = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    c = np.interp(xs, x, cam)
    t = np.interp(xs, x, th)
    x1 = x[1]
    t = np.where(xs < x1, th[1] * np.sqrt(xs / x1), t)
    upper = np.column_stack([xs, c + 0.5 * t])[::-1]
    lower = np.column_stack([xs, c - 0.5 * t])[1:]
    return np.vstack([upper, lower])


# --------------------------------------------------------------------------------------------------------
# BEMT rotor
# --------------------------------------------------------------------------------------------------------

def _as_points(*arrays):
    arrs = np.broadcast_arrays(*[np.asarray(a, np.float64) for a in arrays])
    shape = arrs[0].shape
    return shape, [a.reshape(-1) for a in arrs]


@dataclass
class Propeller:
    """BEMT model of a rotor or propeller (module docstring for the method and its limits).

    Args:
        geometry: blade chord and pitch distribution.
        polar: section polar (one section shape for the whole blade).
        n_elements, n_azimuth: radial elements and azimuth stations (azimuth only used in oblique flow).
        tip_loss, hub_loss: Prandtl loss factors. skewed_wake: Pitt-Peters fore-aft inflow variation.
        swirl: include the swirl (tangential induction). n_outer: swirl fixed-point passes.
        n_iter: maximum root-finder iterations, tol: induced-velocity tolerance [m/s].
        viscosity: air dynamic viscosity [Pa s].
    """

    geometry: BladeGeometry
    polar: AirfoilPolar
    n_elements: int = 24
    n_azimuth: int = 16
    tip_loss: bool = True
    hub_loss: bool = True
    skewed_wake: bool = True
    swirl: bool = True
    n_outer: int = 3
    n_iter: int = 40
    tol: float = 1e-5
    viscosity: float = AIR_VISCOSITY

    def __post_init__(self):
        g = self.geometry
        s = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, self.n_elements + 1))
        nodes = g.hub_radius + (g.radius - g.hub_radius) * s
        self.r_e = 0.5 * (nodes[1:] + nodes[:-1])
        self.dr = np.diff(nodes)
        self.c_e = g.chord_at(self.r_e)
        self.beta_e = g.twist_at(self.r_e)
        self.R = float(g.radius)
        self.B = int(g.n_blades)
        self.area = np.pi * self.R**2
        self.dA = TWO_PI * self.r_e * self.dr
        psi = TWO_PI * np.arange(self.n_azimuth) / self.n_azimuth
        self._cos = np.cos(psi)
        self._sin = np.sin(psi)

    # ---- pieces -------------------------------------------------------------------------------------
    def _loss(self, up, ut):
        """Prandtl tip and hub loss factor for annulus axial / tangential velocities ``up``, ``ut``."""
        sphi = np.abs(up) / np.maximum(np.hypot(up, ut), 1e-12)
        sphi = np.maximum(sphi, 1e-6)
        F = np.ones_like(sphi)
        if self.tip_loss:
            f = 0.5 * self.B * (self.R - self.r_e) / (self.r_e * sphi)
            F = F * (2 / np.pi) * np.arccos(np.exp(-np.minimum(f, 50.0)))
        if self.hub_loss and self.geometry.hub_radius > 0:
            rh = self.geometry.hub_radius
            f = 0.5 * self.B * (self.r_e - rh) / (rh * sphi)
            F = F * (2 / np.pi) * np.arccos(np.exp(-np.minimum(f, 50.0)))
        return np.maximum(F, 1e-3)

    def _momentum(self, v, Vax, Vip, ut, rho):
        """Momentum thrust of each annulus (monotone in ``v``; module docstring). Shapes (P, Nr)."""
        dA = self.dA
        F = self._loss(Vax + v, ut)
        T = 2 * rho * dA * F * v * np.sqrt((Vax + v) ** 2 + Vip**2)
        # windmilling propeller (V_ax > 0, v < -0.4 V_ax): Buhl's turbulent-wake correction
        pos = Vax > 0
        if np.any(pos):
            Vs = np.where(pos, Vax, 1.0)
            a = -v / Vs
            m = pos & (a > 0.4)
            if np.any(m):
                v04 = -0.4 * Vs
                F04 = self._loss(Vax + v04, ut)
                T04 = 2 * rho * dA * F04 * v04 * np.sqrt((Vax + v04) ** 2 + Vip**2)
                qd = 0.5 * rho * dA * Vs**2

                def cb(x):
                    return 8 / 9 + (4 * F04 - 40 / 9) * x + (50 / 9 - 4 * F04) * x**2

                am = np.minimum(a, 1.0)
                TB = T04 - qd * (cb(am) - cb(0.4))
                slope = qd * ((4 * F04 - 40 / 9) + 2 * (50 / 9 - 4 * F04)) / Vs
                TB = TB + np.where(a > 1.0, slope * (v + Vs), 0.0)
                T = np.where(m, TB, T)
        # descent (V_ax < 0): windmill-brake branch, then hold its maximum until the normal branch exceeds it
        neg = Vax < 0
        if np.any(neg):
            vh = np.where(neg, -0.5 * Vax, 0.0)
            F1 = self._loss(Vax + vh, ut)
            T1 = 2 * rho * dA * F1 * vh * np.sqrt((Vax + vh) ** 2 + Vip**2)
            T = np.where(neg & (v > vh), np.maximum(T1, T), T)
        return T

    def _elements(self, v, vt, Om, Vax, Vip, rho, kx, full: bool):
        """Blade-element loads per unit span, (P, Nr, Na): returns dT' (and dFt' if ``full``)."""
        r = self.r_e[None, :, None]
        up = Vax[:, :, None] + v[:, :, None] * (1.0 + kx[:, :, None] * (r / self.R) * self._cos)
        ut = Om[:, :, None] * r + Vip[:, :, None] * self._sin - vt[:, :, None]
        W = np.sqrt(up * up + ut * ut)
        phi = np.arctan2(up, ut)
        alpha = self.beta_e[None, :, None] - phi
        re = rho[:, :, None] * W * self.c_e[None, :, None] / self.viscosity
        cl, cd = self.polar(alpha, re)
        q = 0.5 * rho[:, :, None] * W * self.c_e[None, :, None]  # times W: 0.5 rho W^2 c, using cos = ut / W
        dT = q * (cl * ut - cd * up)
        if not full:
            return dT
        dFt = q * (cl * up + cd * ut)
        return dT, dFt

    def _skew(self, v, Vax, Vip):
        if not self.skewed_wake:
            return np.zeros_like(v)
        chi = np.arctan2(Vip, np.maximum(Vax + v, 0.0))
        return (15 * np.pi / 32) * np.tan(0.5 * np.minimum(chi, 0.5 * np.pi))

    # ---- solver -------------------------------------------------------------------------------------
    def solve(self, omega, v_axial=0.0, v_inplane=0.0, rho=AIR_DENSITY) -> dict:
        """BEMT solution for arrays (broadcast together) of operating points.

        Args:
            omega: rotation speed [rad/s], >= 0, in the blade's design sense.
            v_axial: free-stream velocity through the disk from the front [m/s] (climb / flight speed
                of a propeller; negative in descent).
            v_inplane: magnitude of the in-plane (edgewise) free-stream component [m/s], >= 0.
            rho: air density [kg/m^3].

        Returns a dict of arrays with the broadcast shape: ``thrust`` [N] along the rotor axis, ``torque``
        [N m] (drag torque magnitude, opposing rotation), ``power`` [W], ``h_force`` [N] (in-plane, along
        the in-plane air velocity), ``side_force`` [N], ``roll_moment`` and ``pitch_moment`` [N m] (hub
        moments about the wind-frame x axis (along the in-plane air velocity) and y axis), ``vrs`` (True
        in the vortex ring state, outside the valid range), ``v_induced_mean`` [m/s] (area-weighted), and
        ``induced_velocity`` / ``swirl`` per element (shape + (n_elements,)).
        """
        shape, (Om, Vax, Vip, rho) = _as_points(omega, v_axial, v_inplane, rho)
        if np.any(Om < 0):
            raise ValueError("omega must be >= 0 (rotation in the blade's design sense)")
        Vip = np.abs(Vip)
        P, Nr = len(Om), self.n_elements
        oblique = bool(np.any(Vip > 0))
        if not oblique:
            saved = (self._cos, self._sin)
            self._cos, self._sin = np.ones(1), np.zeros(1)
        try:
            Om2, Vax2, Vip2, rho2 = (x[:, None] * np.ones((1, Nr)) for x in (Om, Vax, Vip, rho))
            ut0 = Om2 * self.r_e
            vt = np.zeros((P, Nr))
            L = 2.0 * (Om2 * self.R + np.abs(Vax2) + Vip2) + 1.0
            v = np.zeros((P, Nr))
            dr = self.dr

            def resid(vv, vt_):
                kx = self._skew(vv, Vax2, Vip2)
                dT = self._elements(vv, vt_, Om2, Vax2, Vip2, rho2, kx, full=False)
                Tbe = self.B * dT.mean(-1) * dr
                return Tbe - self._momentum(vv, Vax2, Vip2, ut0 - vt_, rho2)

            for outer in range(max(1, self.n_outer if self.swirl else 1)):
                lo, hi = -L.copy(), L.copy()
                if outer > 0:  # warm start: narrow bracket around the previous root where it brackets
                    d = 0.25 * np.abs(v) + 0.5
                    lo_w, hi_w = v - d, v + d
                    flo_w, fhi_w = resid(lo_w, vt), resid(hi_w, vt)
                    ok = (flo_w > 0) & (fhi_w < 0)
                    lo, hi = np.where(ok, lo_w, lo), np.where(ok, hi_w, hi)
                    flo = np.where(ok, flo_w, resid(lo, vt) if not np.all(ok) else flo_w)
                    fhi = np.where(ok, fhi_w, resid(hi, vt) if not np.all(ok) else fhi_w)
                else:
                    flo, fhi = resid(lo, vt), resid(hi, vt)
                side_arr = np.zeros((P, Nr), np.int8)
                v_prev = np.full((P, Nr), np.inf)
                for _it in range(self.n_iter):
                    denom = flo - fhi
                    vm = np.where(np.abs(denom) > 1e-300, (flo * hi - fhi * lo) / np.where(denom == 0, 1, denom),
                                  0.5 * (lo + hi))
                    vm = np.clip(vm, np.minimum(lo, hi), np.maximum(lo, hi))
                    fm = resid(vm, vt)
                    up = fm > 0  # root above vm
                    # Illinois: halve the retained end's function value when the same side is kept twice
                    lo_new = np.where(up, vm, lo)
                    hi_new = np.where(up, hi, vm)
                    flo_new = np.where(up, fm, np.where(side_arr == -1, 0.5 * flo, flo))
                    fhi_new = np.where(up, np.where(side_arr == 1, 0.5 * fhi, fhi), fm)
                    side_arr = np.where(up, 1, -1).astype(np.int8)
                    lo, hi, flo, fhi = lo_new, hi_new, flo_new, fhi_new
                    v = vm
                    if np.max(np.abs(vm - v_prev)) < self.tol or np.max(hi - lo) < self.tol:
                        break
                    v_prev = vm
                if not self.swirl or self.n_outer <= 1:
                    break
                kx = self._skew(v, Vax2, Vip2)
                _, dFt = self._elements(v, vt, Om2, Vax2, Vip2, rho2, kx, full=True)
                Q_ann = self.B * dFt.mean(-1) * dr * self.r_e
                F = self._loss(Vax2 + v, ut0 - vt)
                U = np.sqrt((Vax2 + v) ** 2 + Vip2**2)
                vt_new = Q_ann / np.maximum(2 * rho2 * self.dA * F * U * self.r_e, 1e-12)
                vt_new = np.clip(vt_new, -0.3 * ut0, 0.3 * ut0)
                vt = vt_new

            kx = self._skew(v, Vax2, Vip2)
            dT, dFt = self._elements(v, vt, Om2, Vax2, Vip2, rho2, kx, full=True)
            B, drr, r = self.B, dr[None, :, None], self.r_e[None, :, None]
            T = B * np.sum(dT.mean(-1) * dr, -1)
            Q = B * np.sum(dFt.mean(-1) * dr * self.r_e, -1)
            H = B * np.sum((dFt * self._sin).mean(-1) * dr, -1)
            S = -B * np.sum((dFt * self._cos).mean(-1) * dr, -1)
            Mx = B * np.sum((dT * r * self._sin).mean(-1) * drr[..., 0], -1)
            My = -B * np.sum((dT * r * self._cos).mean(-1) * drr[..., 0], -1)
        finally:
            if not oblique:
                self._cos, self._sin = saved
        vmean = np.sum(v * self.dA, -1) / np.sum(self.dA)
        vh = np.sqrt(np.maximum(T, 0.0) / (2 * rho * self.area))
        vrs = (Vax < 0) & (Vax > -2 * vh) & (Vip < vh)
        res = {"thrust": T, "torque": Q, "power": Q * Om, "h_force": H, "side_force": S, "roll_moment": Mx,
               "pitch_moment": My, "vrs": vrs, "v_induced_mean": vmean}
        out = {k: val.reshape(shape) for k, val in res.items()}
        out["induced_velocity"] = v.reshape(shape + (Nr,))
        out["swirl"] = vt.reshape(shape + (Nr,))
        return out

    # ---- convenience --------------------------------------------------------------------------------
    def coefficients(self, J, rpm, rho=AIR_DENSITY) -> dict:
        """UIUC-style ``C_T``, ``C_P``, ``eta`` at advance ratio ``J = V / (n D)`` and rotation speed ``rpm``."""
        J, rpm = np.broadcast_arrays(np.asarray(J, np.float64), np.asarray(rpm, np.float64))
        n = rpm / 60.0
        D = self.geometry.diameter
        out = self.solve(TWO_PI * n, J * n * D, 0.0, rho)
        CT = out["thrust"] / (rho * n**2 * D**4)
        CP = out["power"] / (rho * n**3 * D**5)
        eta = np.where(CP > 0, CT * J / np.where(CP > 0, CP, 1), np.nan)
        return {"CT": CT, "CP": CP, "eta": eta}

    def forces(self, omega, v_air, rho=AIR_DENSITY, direction: str = "ccw"):
        """Force and moment on the rotor in its own frame (direct BEMT).

        Args:
            omega: rotation speed magnitude [rad/s] (P,) or scalar.
            v_air: air velocity relative to the hub in the rotor frame (P, 3) [m/s]; the rotor axis is +z
                and the thrust points along +z.
            direction: ``"ccw"`` (spinning positively about +z) or ``"cw"``; a cw rotor is the mirror image
                of a ccw one (the blade geometry is that of its design sense).

        Returns ``(force (P, 3), moment (P, 3))``: thrust along +z, H and side forces in plane, the drag
        torque about z opposing the rotation and the hub moments."""
        return _rotor_frame(lambda Om, Vax, Vip, rho_: self.solve(Om, Vax, Vip, rho_), omega, v_air, rho, direction)

    def build_table(self, **kw) -> "RotorTable":
        return RotorTable.build(self, **kw)


def _rotor_frame(solver, omega, v_air, rho, direction):
    """Map a wind-frame solver (thrust, torque, h/side force, roll/pitch moment) to rotor-frame vectors."""
    v = np.atleast_2d(np.asarray(v_air, np.float64)).copy()
    P = v.shape[0]
    Om = np.broadcast_to(np.asarray(omega, np.float64), (P,)).copy()
    rho = np.broadcast_to(np.asarray(rho, np.float64), (P,)).copy()
    sgn = 1.0 if direction in ("ccw", 1, +1) else -1.0
    v[:, 1] *= sgn  # mirror y for cw
    Vax = -v[:, 2]
    Vip = np.hypot(v[:, 0], v[:, 1])
    psi = np.arctan2(v[:, 1], v[:, 0])
    c, s = np.cos(psi), np.sin(psi)
    out = solver(Om, Vax, Vip, rho)
    H, S, T, Q = out["h_force"], out["side_force"], out["thrust"], out["torque"]
    Mx, My = out["roll_moment"], out["pitch_moment"]
    force = np.column_stack([H * c - S * s, sgn * (H * s + S * c), T])
    moment = np.column_stack([sgn * (Mx * c - My * s), Mx * s + My * c, -sgn * Q])
    return force, moment


# --------------------------------------------------------------------------------------------------------
# Real-time table
# --------------------------------------------------------------------------------------------------------

_TABLE_KEYS = ("h_force", "side_force", "thrust", "roll_moment", "pitch_moment", "torque")


def _default_xi():
    return np.concatenate([np.linspace(0.0, 0.40, 21), np.linspace(0.45, 0.5 * np.pi, 12)])


@dataclass
class RotorTable:
    """Precomputed BEMT coefficients for real-time evaluation (module docstring).

    ``coef`` has shape ``(n_xi, n_theta, n_v, 6)`` with, in order, ``C_H, C_S, C_T, C_Mx, C_My, C_Q``:
    forces divided by ``rho A V_tot^2`` and moments by ``rho A V_tot^2 R``."""

    xi: np.ndarray
    theta: np.ndarray
    v_ref: np.ndarray
    coef: np.ndarray
    radius: float
    rho_ref: float = AIR_DENSITY
    name: str = ""

    def __post_init__(self):
        self.area = np.pi * self.radius**2
        self._lv = np.log(self.v_ref)

    @classmethod
    def build(cls, prop: Propeller, xi=None, theta=None, v_ref=None, chunk: int = 400,
              rho: float = AIR_DENSITY) -> "RotorTable":
        """Evaluate the BEMT on the grid (advance angle ``xi``, inflow angle ``theta``, ``V_tot``)."""
        xi = _default_xi() if xi is None else np.asarray(xi, np.float64)
        theta = np.radians(np.arange(0.0, 180.01, 7.5)) if theta is None else np.asarray(theta, np.float64)
        v_ref = np.geomspace(5.0, 320.0, 7) if v_ref is None else np.asarray(v_ref, np.float64)
        X, TH, VR = np.meshgrid(xi, theta, v_ref, indexing="ij")
        Om = VR * np.cos(X) / prop.R
        V = VR * np.sin(X)
        Vax = V * np.cos(TH)
        Vip = np.abs(V * np.sin(TH))
        flat = [a.ravel() for a in (Om, Vax, Vip)]
        res = {k: np.zeros(flat[0].size) for k in _TABLE_KEYS}
        for i in range(0, flat[0].size, chunk):
            sl = slice(i, i + chunk)
            o = prop.solve(flat[0][sl], flat[1][sl], flat[2][sl], rho)
            for k in _TABLE_KEYS:
                res[k][sl] = o[k]
        norm = rho * prop.area * VR.ravel() ** 2
        coef = np.stack([res[k] / norm / (prop.R if "moment" in k or k == "torque" else 1.0) for k in _TABLE_KEYS], -1)
        return cls(xi, theta, v_ref, coef.reshape(X.shape + (6,)), prop.R, rho, prop.geometry.name)

    @staticmethod
    def _locate(grid, x):
        i = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
        t = np.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)
        return i, t

    def lookup(self, omega, v_axial, v_inplane, rho=AIR_DENSITY) -> dict:
        """Same outputs as ``Propeller.solve`` (wind frame, without per-element data), by interpolation."""
        shape, (Om, Vax, Vip, rho) = _as_points(omega, v_axial, v_inplane, rho)
        Vip = np.abs(Vip)
        V = np.hypot(Vax, Vip)
        ut = Om * self.radius
        vt2 = ut * ut + V * V
        vtot = np.sqrt(vt2)
        xi = np.arctan2(V, ut)
        th = np.arctan2(Vip, Vax)
        lv = np.log(np.maximum(vtot * rho / self.rho_ref, 1e-9))
        i, a = self._locate(self.xi, xi)
        j, b = self._locate(self.theta, th)
        k, c = self._locate(self._lv, lv)
        C = self.coef
        acc = 0.0
        for di, wa in ((0, 1 - a), (1, a)):
            for dj, wb in ((0, 1 - b), (1, b)):
                for dk, wc in ((0, 1 - c), (1, c)):
                    acc = acc + (wa * wb * wc)[:, None] * C[i + di, j + dj, k + dk]
        q = rho * self.area * vt2
        out = {}
        for n, key in enumerate(_TABLE_KEYS):
            scale = q * (self.radius if "moment" in key or key == "torque" else 1.0)
            out[key] = (acc[:, n] * scale).reshape(shape)
        out["power"] = out["torque"] * Om.reshape(shape)
        return out

    def forces(self, omega, v_air, rho=AIR_DENSITY, direction: str = "ccw"):
        """Rotor-frame force and moment, as ``Propeller.forces``, by table interpolation."""
        return _rotor_frame(self.lookup, omega, v_air, rho, direction)

    def check(self, prop: Propeller, n: int = 600, seed: int = 0, xi_max: float = 0.6, mu_max: float = 0.4,
              v_range=(20.0, 250.0)) -> dict:
        """Error of the table against the direct BEMT at ``n`` random operating points.

        Points: ``V_tot`` log-uniform in ``v_range``, advance angle ``xi`` uniform up to ``xi_max`` (J up
        to about 2), inflow angle uniform on [0, pi], kept if ``mu = V_ip / (Omega R) <= mu_max``. Each
        error is normalised by the direct-BEMT static load at the same rotation speed (thrust ``T_0``,
        torque ``Q_0``; H force by ``T_0``, hub moments by ``T_0 R``), the scale that matters for flight.
        Reported separately for ``climb_forward`` (``V_ax >= 0``), ``descent`` (``V_ax < 0`` outside the
        VRS; the BEMT itself is not smooth where annuli switch momentum branch, see module docstring)
        and ``vrs`` points."""
        rng = np.random.default_rng(seed)
        vt = np.exp(rng.uniform(*np.log(v_range), n))
        xi = rng.uniform(0, xi_max, n)
        th = rng.uniform(0, np.pi, n)
        Om = vt * np.cos(xi) / prop.R
        V = vt * np.sin(xi)
        Vax, Vip = V * np.cos(th), V * np.sin(th)
        keep = Vip <= mu_max * Om * prop.R
        Om, Vax, Vip = Om[keep], Vax[keep], Vip[keep]
        d = prop.solve(Om, Vax, Vip)
        t = self.lookup(Om, Vax, Vip)
        s0 = prop.solve(Om, 0.0, 0.0)
        T0, Q0 = np.abs(s0["thrust"]), np.abs(s0["torque"])
        errs = {"thrust": np.abs(t["thrust"] - d["thrust"]) / T0, "torque": np.abs(t["torque"] - d["torque"]) / Q0,
                "h_force": np.abs(t["h_force"] - d["h_force"]) / T0,
                "roll_moment": np.abs(t["roll_moment"] - d["roll_moment"]) / (T0 * prop.R),
                "pitch_moment": np.abs(t["pitch_moment"] - d["pitch_moment"]) / (T0 * prop.R)}
        groups = {"climb_forward": Vax >= 0, "descent": (Vax < 0) & ~d["vrs"], "vrs": d["vrs"]}
        out = {"n_points": int(keep.sum()), "normalisation": "static load at same omega"}
        for g, m in groups.items():
            out[g] = {"n": int(m.sum())}
            if not np.any(m):
                continue
            for k, e in errs.items():
                out[g][k] = {"median": float(np.median(e[m])), "p95": float(np.percentile(e[m], 95)),
                             "max": float(np.max(e[m]))}
        return out

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, xi=self.xi, theta=self.theta, v_ref=self.v_ref, coef=self.coef,
                            radius=self.radius, rho_ref=self.rho_ref, name=self.name)

    @classmethod
    def load(cls, path) -> "RotorTable":
        d = np.load(path, allow_pickle=False)
        return cls(d["xi"], d["theta"], d["v_ref"], d["coef"], float(d["radius"]), float(d["rho_ref"]), str(d["name"]))


# --------------------------------------------------------------------------------------------------------
# PX4 propellers (third_party/px4_models)
# --------------------------------------------------------------------------------------------------------

PX4_DIR = ROOT / "third_party" / "px4_models"

#: Mesh files, hub centre (mesh frame), axes and SDF scale of the PX4 propellers. ``sdf_scale`` is the
#: ``<scale>`` of the visual in ``model.sdf`` (the x500 draws the 0.346 m 1345 mesh at 0.846, i.e. 0.293 m).
PX4_PROPELLERS = {
    "x500_1345_ccw": {"mesh": "x500_base/meshes/1345_prop_ccw.stl", "hub_center": (0.026, 0.173, 0.0),
                      "axis": 2, "span_axis": 1, "rotation": "ccw", "sdf_scale": 0.8461538461538461},
    "x500_1345_cw": {"mesh": "x500_base/meshes/1345_prop_cw.stl", "hub_center": (0.026, 0.173, 0.0),
                     "axis": 2, "span_axis": 1, "rotation": "cw", "sdf_scale": 0.8461538461538461},
    # the x500 physics: the 1345 mesh is an untwisted visual blade (constant 19.5 deg pitch), so the BEMT uses
    # the measured APC 11x3.8SF geometry (UIUC; same pitch-to-diameter ratio as a 13x4.5) scaled to 13 in
    "x500_13x4.5_ccw": {"uiuc": "apcsf_11x3.8_geom.txt", "diameter": 13 * 0.0254, "rotation": "ccw", "sdf_scale": 1.0},
    "x500_13x4.5_cw": {"uiuc": "apcsf_11x3.8_geom.txt", "diameter": 13 * 0.0254, "rotation": "cw", "sdf_scale": 1.0},
    "rc_cessna_iris_ccw": {"mesh": "rc_cessna/meshes/iris_prop_ccw.dae", "hub_center": (0.0, 0.0, 0.0),
                           "axis": 2, "span_axis": 0, "rotation": "ccw", "sdf_scale": 1.0},
    "rc_cessna_iris_cw": {"mesh": "rc_cessna/meshes/iris_prop_cw.dae", "hub_center": (0.0, 0.0, 0.0),
                          "axis": 2, "span_axis": 0, "rotation": "cw", "sdf_scale": 1.0},
}


def px4_blade_geometry(name: str, scale: float | None = None, cache: bool = True) -> BladeGeometry:
    """Blade geometry of a PX4 propeller mesh (``PX4_PROPELLERS``), extracted with
    ``blade_sections_from_mesh`` at mesh scale 1 and cached in ``data/propellers/geometry/<name>.json``;
    ``scale`` (default the SDF scale) scales it geometrically. The hub radius is the first station
    (0.15 R), as for the UIUC geometries."""
    spec = PX4_PROPELLERS[name]
    path = DATA_DIR / "geometry" / f"{name}.json"
    if cache and path.exists():
        g = BladeGeometry.from_dict(json.loads(path.read_text()))
    elif "uiuc" in spec:  # measured geometry (UIUC file, git-ignored: data/propellers/README.md), scaled
        g = BladeGeometry.from_uiuc(DATA_DIR / "uiuc" / spec["uiuc"], spec["diameter"], name=name)
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(g.to_dict(), indent=1))
    else:
        s = blade_sections_from_mesh(PX4_DIR / spec["mesh"], hub_center=spec["hub_center"], axis=spec["axis"],
                                     span_axis=spec["span_axis"], rotation=spec["rotation"])
        g = BladeGeometry(s["radius"], s["r"], s["chord"], s["twist"], 2, name=name,
                          source=f"extracted from third_party/px4_models/{spec['mesh']} (scale 1)")
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            d = g.to_dict()
            d.update({"thickness_ratio": s["thickness_ratio"].tolist(), "camber_ratio": s["camber_ratio"].tolist(),
                      "section_area": s["area"].tolist(), "x_bins": s["x_bins"].tolist(),
                      "mean_line": s["mean_line"].tolist(), "thickness": s["thickness"].tolist(),
                      "tip_radii": list(s["tip_radii"])})
            path.write_text(json.dumps(d, indent=1))
    scale = spec["sdf_scale"] if scale is None else scale
    return g.scaled(scale) if scale != 1.0 else g


#: Default section polar of each PX4 propeller (``scripts/flight/validate_propeller_uiuc.py``): the x500 1345
#: mesh has a usable section outline (8 % thick, 10 % camber), so NeuralFoil runs on it; the iris mesh
#: section is a ~2 % plate (low-poly), so it takes the section selected on the UIUC APC 11x3.8SF data
#: (NACA 6409, n_crit 5). Both with n_crit 5, the transition setting selected on the same data.
PX4_POLARS = {"x500_1345": "px4_1345_section_ncrit5", "x500_13x4.5": "naca6409_ncrit5",
              "rc_cessna_iris": "naca6409_ncrit5"}

#: Propeller of each vehicle's flight physics (the visual meshes stay the PX4 ones).
VEHICLE_PROPELLERS = {"x500": "x500_13x4.5", "rc_cessna": "rc_cessna_iris"}


def _px4_family(name: str) -> str:
    return name.rsplit("_", 1)[0]


def px4_propeller(name: str, scale: float | None = None, **kw) -> Propeller:
    """BEMT model of a PX4 propeller (``PX4_PROPELLERS`` key) with its default polar from
    ``data/propellers/polars`` (built by ``scripts/flight/validate_propeller_uiuc.py``)."""
    polar = AirfoilPolar.load(DATA_DIR / "polars" / f"{PX4_POLARS[_px4_family(name)]}_ar5.0.npz")
    return Propeller(px4_blade_geometry(name, scale), polar, **kw)


def px4_rotor_table(name: str, rebuild: bool = False) -> RotorTable:
    """Real-time table of a PX4 propeller at its SDF scale, loaded from ``data/propellers/tables`` or built
    (about 7 s) and saved. The cw meshes are mirror images of the ccw ones (pitch angles agree within
    0.2 deg), so both use the ccw table; pass ``direction="cw"`` to ``RotorTable.forces``."""
    ccw = _px4_family(name) + "_ccw"
    path = DATA_DIR / "tables" / f"{ccw}_{PX4_POLARS[_px4_family(name)]}.npz"
    if path.exists() and not rebuild:
        return RotorTable.load(path)
    table = RotorTable.build(px4_propeller(ccw))
    table.save(path)
    return table
