"""Material and environment parameters of the rod examples, each with its source (or marked as an assumption).

THREAD: Madeira "Monofil" nylon sewing thread (a transparent monofilament sewing thread), the yarn of the model knits of
L. Michel, A. Faulconnier, A. Steinberger, S. Poincloux, J. Crassous, "Mechanics of a model frictional knitted fabric",
arXiv:2610.07372 (2026), Sec. 3: diameter d = 0.140 +- 0.002 mm, linear density 15.8 +- 0.7 mg/m, Young's modulus
E = 1.88 +- 0.20 GPa, bending modulus B = E pi d^4 / 64 = (3.55 +- 0.40) x 10^-8 N m^2, thread-on-thread friction
coefficient 0.37 +- 0.05 (all measured there).
Poisson's ratio 0.4 (ASSUMPTION: a typical value for nylon; it only sets the twisting modulus G J = E I / (1 + nu)).

HAIR: human scalp hair fibre (cosmetic-science tress).
* diameter 70 um: the value of the task brief, inside the range 40 to 120 um of scalp hair (C. R. Robbins, Chemical and
  Physical Behavior of Human Hair, 5th ed., Springer 2012, ch. 9; not re-checked page by page).
* Young's modulus 3.5 GPa: middle of 3 to 4 GPa (task brief; Robbins 2012 ch. 9 for dry hair at about 65 % RH, not
  re-checked).
* torsional (shear) modulus 1.0 GPa: Wolfram and Albrecht, "Torsional behavior of human hair", J. Soc. Cosmet. Chem.
  36, 87-99 (1985), at 65 % RH, as quoted in "Characterizing viscoelastic properties of synthetic and natural fibers and
  their coatings with a torsional pendulum", Soft Matter 17, 4578 (2021).
* density 1300 kg/m^3 (task brief; keratin fibre density about 1.3 g/cm^3, Robbins 2012 ch. 9, not re-checked).
* hair-on-hair friction coefficient 0.2: ASSUMPTION. No single-fibre dry hair-on-hair value could be verified for this
  work (searched: Mizuno, Luengo, Rutland, Langmuir 26, 18909 (2010) measure crossed-fibre friction by AFM, the number
  was not accessible; the 2025 review "Understanding and controlling the friction of human hair", Adv. Colloid Interface
  Sci., collects values). 0.2 is inside the 0.1 to 0.3 usually quoted for dry hair on hair; it is not a measurement.
* natural curvature of the curly variant: curl diameter 20 mm (kappa_n = 100 1/m), no natural twist: ASSUMPTION (a
  scene choice of a curly fibre, as the planar natural curvature of Miller, Lazarus, Audoly and Reis, PRL 112, 068103,
  2014).

AIR at 20 C and 101.325 kPa: density 1.204 kg/m^3, dynamic viscosity 1.81e-5 Pa s (standard property tables, e.g.
F. M. White, Fluid Mechanics, Table A.2).

PADS: the Panda finger pads' friction coefficient 0.5 is the repo's grasp value (:class:`src.grasp.panda_pads.PandaPads`,
an estimate, not identified). Grasp force 30 N per finger: the low end of the Franka Hand's adjustable continuous
grasping force 30 to 70 N (Franka Hand product manual 1.2, as :data:`src.grasp.beer_pong_dynamic.GRIP_FORCE`).

TABLE: friction coefficient of the nylon thread on the table 0.37: ASSUMPTION (the measured nylon-on-nylon value of
the thread used as a stand-in; no value for nylon on the table's laminate is available). Table edge radius 3 mm:
ASSUMPTION (a rounded table edge).

Penalty stiffnesses (``k_line`` of the rigid bodies, ``k_rod`` of rod-rod contact) are numerical parameters of the
penalty method; each is chosen for a stated penetration and the largest penetration of every run is reported.
"""

from __future__ import annotations

import numpy as np

from .system import RodParams

AIR = (1.204, 1.81e-5)                     # [kg/m^3], [Pa s]
G_STD = 9.80665


def thread_params() -> RodParams:
    d, rho_l, E, nu = 0.140e-3, 15.8e-6, 1.88e9, 0.4
    r = 0.5 * d
    I = np.pi * r ** 4 / 4.0
    return RodParams(radius=r, E=E, G=E / (2.0 * (1.0 + nu)), rho_line=rho_l, EI=E * I, GJ=E / (2 * (1 + nu)) * 2 * I)


THREAD_MU_SELF = 0.37
THREAD_MU_TABLE = 0.37
PAD_MU = 0.5
GRIP_FORCE = 30.0


def hair_params() -> RodParams:
    d, E, G, rho = 70e-6, 3.5e9, 1.0e9, 1300.0
    return RodParams(radius=0.5 * d, E=E, G=G, rho=rho)


HAIR_MU = 0.2
HAIR_CURL_KAPPA = 100.0                    # [1/m] curl diameter 20 mm
