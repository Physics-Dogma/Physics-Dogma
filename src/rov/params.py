"""Parameter sets of the BlueROV2 Heavy for :class:`src.rov.fossen.ROVParams`, each value with its source.

* ``von_benzon_2022``: Table A1 of von Benzon et al. (2022) and the simulator file Robots.mat (BlueROV2_Heavy): mass and
  volume measured, inertia from CAD, added mass from Eidsvik's empirical method (DNV data), damping identified in a pool.
* ``wu_2018``: Tables 5.1 to 5.3 of Wu (2018) (values taken over from Sandoy's BlueROV study, not measured on the Heavy).
* ``identified``: this project: added mass from Capytaine on the CAD geometry (examples/o_rov/capytaine_rov.py), translational
  quadratic damping from the LBM tow runs (examples/o_rov/tow_lbm.py), everything else (mass, volume, inertia, centre of
  buoyancy, linear damping, rotational damping) from von Benzon et al. (2022); read from
  ``examples/o_rov/results/rom/coefficients.json`` written by ``examples/o_rov/identify.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .fossen import ROVParams

ROOT = Path(__file__).resolve().parents[2]
COEFFS = ROOT / "examples" / "o_rov" / "results" / "rom" / "coefficients.json"


def von_benzon_2022(rho: float = 1025.0, g: float = 9.81, volume: float | None = None) -> ROVParams:
    """``volume``: 0.0135 m^3 of the simulator file by default (the paper's Table A1 gives 0.0134 m^3)."""
    return ROVParams(
        name="von Benzon et al. 2022",
        m=13.5, I_c=np.diag([0.26, 0.23, 0.37]), volume=0.0135 if volume is None else volume, r_b=np.array([0.0, 0.0, -0.01]),
        MA=np.diag([6.36, 7.12, 18.68, 0.189, 0.135, 0.222]),
        D_lin=np.array([13.7, 0.0, 33.0, 0.0, 0.8, 0.0]),
        D_quad=np.array([141.0, 217.0, 190.0, 1.19, 0.47, 1.5]),
        rho=rho, g=g,
        sources={"all": "von Benzon et al. 2022, J. Mar. Sci. Eng. 10, 1898, Table A1; ROV Simulator Robots.mat"})


def wu_2018(rho: float = 1025.0, g: float = 9.81) -> ROVParams:
    """Wu (2018): body origin at the CB with the CG 0.02 m below it; here the origin is the CG, so r_b = (0, 0, -0.02).
    W = 112.8 N (11.5 kg), B = 114.8 N: the volume follows from B at the given density."""
    return ROVParams(
        name="Wu 2018", m=11.5, I_c=np.diag([0.16, 0.16, 0.16]), volume=114.8 / (rho * g), r_b=np.array([0.0, 0.0, -0.02]),
        MA=np.diag([5.5, 12.7, 14.57, 0.12, 0.12, 0.12]),
        D_lin=np.array([4.03, 6.22, 5.18, 0.07, 0.07, 0.07]),
        D_quad=np.array([18.18, 21.66, 36.99, 1.55, 1.55, 1.55]),
        rho=rho, g=g, sources={"all": "Wu 2018, Flinders University thesis, Tables 5.1 to 5.3"})


def identified(rho: float = 1025.0, g: float = 9.81, path: Path = COEFFS) -> ROVParams:
    d = json.loads(Path(path).read_text())
    base = von_benzon_2022(rho, g)
    MA = np.asarray(d["MA"], float)
    Dq = np.asarray(d["D_quad"], float)
    Dl = np.asarray(d["D_lin"], float)
    Dqn = np.asarray(d.get("D_quad_neg", d["D_quad"]), float)
    return ROVParams(name="this project (Capytaine + LBM)", m=base.m, I_c=base.I_c, volume=base.volume, r_b=base.r_b, MA=MA, D_lin=Dl,
                     D_quad=Dq, rho=rho, g=g, sources=d.get("sources", {}), D_quad_neg=Dqn)
