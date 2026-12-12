"""Physical and numerical parameters of the cotton cloth (every physical number with its source; see examples/m_cloth/README.md).

Fabric: a 100 % cotton plain weave (poplin), the fabric measured by Clyde, Teran, Tamstorf 2017 ("Modeling and data-driven
parameter estimation for woven fabrics", Proc. SCA 2017, Art. 17):

* areal density 103.6 g/m^2 (ASTM D3776) and thickness 0.18 mm (ASTM D1777): their Table 2;
* tensile stiffness per unit width, warp and weft: secants of their Fig. 2 (uniaxial strip tests, 50 mm wide, 75 mm gauge,
  Instron 5569, modified ASTM D5035), digitised by us (about +-10 %) between 0.6 % and 2 % strain:
  warp (5.3 - 0.9) N / 0.014 / 0.05 m = 6.3e3 N/m, weft (7.0 - 1.2) N / 0.014 / 0.05 m = 8.3e3 N/m;
* in-plane shear stiffness: no shear measurement of the poplin exists (their 75 x 50 mm bias strips, aspect ratio 1.5, are not
  a valid shear test; a value derived from them, 2.0e2 N/m, was used before 2026-11-21 and is replaced). Used: the measured
  KES-FB1 shear rigidity of a 100 % cotton plain weave (desized, scoured, bleached; 123.9 g/m2, 0.38 mm, 31.1 x 29.1
  threads/cm), Patil, Mahapatra, Gotmare, Patil, Bharimalla, Arputharaj 2019, "Effect of different mercerization techniques
  on tactile comfort of cotton fabric", Indian J. Fibre Text. Res. 44:217-222, Table 3, control: G = 0.91 gf/(cm deg) =
  0.91 * 9.80665e-3 N / 0.01 m / (pi / 180) = 51.1 N/m. A heavier, more open fabric than the poplin (a denser poplin is likely
  stiffer in shear: 25 to 150 N/m for cotton plain weaves of 83 to 173 g/m2 in Alam, Majumdar, Ghosh 2019, IJFTR 44:9-15);
* Poisson ratio: no small-strain value is measured for cotton (Clyde et al. say their data cannot identify it); nu = 0.

Bending: Clyde et al. ran ASTM D1388 on the poplin but do not print the bending lengths. We take the bending rigidity of the
construction-matched 100 % cotton plain weave of Ozdil, Ozguney, Supuren Mengue, Sertsoz 2014 ("Influence of yarn and fabric
construction parameters on drape and bending behaviour of cotton woven fabrics", Tekstil ve Konfeksiyon 24(2):169-179):
Ne 50/1 yarn, twist 4.0, 56 x 31 threads/cm (poplin: 55.1 x 33.9), Shirley cantilever ASTM D1388, their Fig. 11:
G = 14.0 mg cm (warp), 4.2 mg cm (weft), 7.7 mg cm overall (the geometric mean, their formula). 1 mg cm (per cm width) =
1e-6 kg * 9.80665 m/s^2 * 1e-4 m^2 / 1e-2 m = 9.80665e-8 N m. The model is isotropic in bending with the overall value
B = 7.7 * 9.80665e-8 = 7.55e-7 N m (the 3.3 : 1 warp / weft ratio is left out). Their areal density is not given; with
the poplin's 103.6 g/m^2 the bending length is c = (G / W)^(1/3) = (7.7 / 10.36)^(1/3) cm = 0.906 cm.

Air: rho = 1.204 kg/m^3 (dry air, 20 C, 101.325 kPa, ISO 2533 standard atmosphere value at 20 C), drag on each face normal
to it with the flat-plate coefficient Cd = 1.17 of a square plate (Hoerner 1965, "Fluid-dynamic drag", ch. 3, as quoted by
Marchand, Ramananarivo, Duprat, Josserand 2024, J. Fluid Mech. 987 A20). Flow through the fabric is neglected (air
permeability of cotton plain weaves 0.2 to 0.45 m/s at 100 Pa, Rogina-Car et al. 2020, Polymers 12:1570, Table 5: at
1 m/s the through-flow is about 0.1 % of the approach speed).

Friction (regularised Coulomb, one coefficient, no static / kinetic distinction):
* cotton on cotton 0.39: kinetic, tight 100 % cotton plain weave, face to face (Suelar, Oener, Okur 2013, Indian J. Fibre
  Text. Res. 38:349-356, Table 1; static 0.74);
* cotton on the table 0.161: KES-F MIU of a cotton staple fabric against the steel-wire contactor (Inoue 2011, InTech
  "New tribological ways", ch. 13, Table 4): the table is taken as steel; no value for cotton on wood or laminate found;
* cotton on the Panda finger pads 0.5: ESTIMATE (no measurement of cotton on the pad material found; the project's pad
  value of src/grasp/panda_pads.py). The pinch holds the cloth for any mu above 0.003 at the grip force used.

Gripper: Franka Hand, force-limited grasp with 30 N per finger (lower end of the continuous 30 to 70 N of the Franka Hand
product manual, src/robot/control.py).

Numerical parameters (not physical, chosen and stated): contact barrier width ``dhat``, barrier stiffnesses ``kappa``,
friction smoothing velocity ``eps_v``, Newton tolerance, time step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MG_CM = 9.80665e-8          # 1 mg cm (Peirce flexural rigidity, per unit width) in N m


@dataclass
class Fabric:
    name: str = "100 % cotton poplin (Clyde et al. 2017) with the bending of a matched cotton plain weave (Ozdil et al. 2014)"
    rho_A: float = 0.1036           # [kg/m^2]
    thickness: float = 0.18e-3      # [m]
    E1: float = 6.3e3               # [N/m] warp tensile stiffness per unit width
    E2: float = 8.3e3               # [N/m] weft
    G12: float = 51.1               # [N/m] in-plane shear stiffness per unit width (KES-FB1 of a cotton plain weave, Patil 2019)
    nu12: float = 0.0
    B: float = 7.7 * MG_CM          # [N m] bending rigidity per unit width (isotropic, overall value)
    B_warp: float = 14.0 * MG_CM    # measured, for reference (not used by the isotropic model)
    B_weft: float = 4.2 * MG_CM

    def C(self):
        """Plane-stress orthotropic stiffness (N/m) in Voigt form (E11, E22, 2 E12): C11, C22, C12, C33."""
        nu21 = self.nu12 * self.E2 / self.E1
        d = 1.0 - self.nu12 * nu21
        return self.E1 / d, self.E2 / d, self.nu12 * self.E2 / d, self.G12

    def bending_length(self, g: float = 9.80665) -> float:
        return (self.B / (self.rho_A * g)) ** (1.0 / 3.0)


@dataclass
class Air:
    rho: float = 1.204
    Cd: float = 1.17


@dataclass
class ContactParams:
    """Barrier contact (log barrier of Li et al. 2020, "Incremental potential contact", ACM TOG 39(4)) on the unsigned
    distance minus the thickness offset ``xi``; activation width ``dhat``; ``kappa`` stiffness [N/m]; friction ``mu`` with
    the smoothing velocity ``eps_v`` [m/s] (lagged normal force and tangent basis, Li et al. 2020)."""

    dhat: float = 1.0e-3
    xi_self: float = 0.18e-3        # two half-thicknesses between the mid-surfaces of two layers
    xi_obst: float = 0.09e-3        # half the thickness between the mid-surface and a rigid surface
    kappa_self: float = 100.0       # [N/m]
    kappa_table: float = 100.0
    kappa_pad: float = 400.0
    mu_self: float = 0.39
    mu_table: float = 0.161
    mu_pad: float = 0.5
    eps_v: float = 1.0e-3


@dataclass
class SolverParams:
    h: float = 5.0e-3               # time step [s]
    tol_v: float = 1.0e-3           # Newton stop: |p|_inf / h below this [m/s] ...
    tol_f: float | None = None      # ... and the force residual of every node below this [N]; None: tol_f_weight x the mean weight of a node
    tol_f_weight: float = 0.2
    max_newton: int = 200
    gravity: tuple = (0.0, 0.0, -9.80665)
    books: bool = True              # energy books of every step (diagnostics only; the physics is the same without)
    integrator: str = "bdf2"        # "bdf2": variable-step BDF2 (implicit Euler on the first step); "euler": implicit Euler


def force_tolerance(p, mesh) -> float:
    """Newton force tolerance [N]: ``solver.tol_f`` or ``tol_f_weight`` times the mean weight of a node of ``mesh``."""
    if p.solver.tol_f is not None:
        return float(p.solver.tol_f)
    return float(p.solver.tol_f_weight * p.fabric.rho_A * 9.80665 * mesh.tri_areas().sum() / mesh.n)


@dataclass
class ClothParams:
    fabric: Fabric = field(default_factory=Fabric)
    air: Air = field(default_factory=Air)
    contact: ContactParams = field(default_factory=ContactParams)
    solver: SolverParams = field(default_factory=SolverParams)
    drag: bool = True
