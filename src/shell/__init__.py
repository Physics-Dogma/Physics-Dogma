"""Explicit-dynamics shell finite elements with J2 plasticity and self-contact (crash / crush solver).

Model
-----
* Element: Belytschko-Lin-Tsay 4-node quadrilateral, six degrees of freedom per node (three velocities, three
  angular velocities), one-point in-plane integration, ``nip`` Gauss points through the thickness (default 5),
  Reissner-Mindlin kinematics with a transverse shear factor 5/6, corotational frame built from the element
  diagonals (Belytschko, Lin, Tsay 1984; Hallquist, LS-DYNA Theory Manual, shell chapter). The drilling
  rotation has no stiffness. Warping of the element is not corrected (the Belytschko-Wong-Chiang correction is
  not included), so meshes must be fine enough that elements stay nearly flat.
* Stresses are stored in the element frame and updated in rate form (Hughes-Winget / Jaumann): at every step
  they are rotated by the material spin plus the change of the element frame, then the strain increment
  ``dt * (membrane rate + z * curvature rate)`` is added. The thickness is not updated.
* Hourglass control: Flanagan-Belytschko hourglass vectors with stiffness type resistance (the generalised
  hourglass force is integrated in time like a stress) for the in-plane, transverse and rotational hourglass
  modes (Flanagan and Belytschko 1981; Belytschko and Bindeman 1993 for the stiffness form).
* Material: plane-stress J2 plasticity with isotropic hardening and radial return, solved with a Newton
  iteration on the plastic multiplier in the (mean, deviatoric, shear) stress basis (Simo and Hughes 1998,
  section 3.3; Hallquist), accumulated plastic strain per through-thickness point. Hardening is a table on a
  uniform plastic strain grid, generated from Voce, Swift, linear or user data (:mod:`.materials`).
* Time integration: explicit central difference with lumped masses. Rotary inertia of a node is
  ``m max(t^2 / 12, beta l^2 / 12)`` (beta = 1) which keeps the rotational and transverse shear modes below the
  membrane limit. Stable step ``dt = safety * min(l / c)`` with ``l = A / longest diagonal or side`` and
  ``c = sqrt(E / (rho (1 - nu^2)))``. Mass scaling: uniform factor and/or selective scaling to a target dt.
  Optional mass proportional damping.
* Contact: (a) rigid planes treated kinematically (a node that would end a step behind a plane is put on the
  plane offset by half the nodal thickness, its normal velocity is set to the plane's, Coulomb friction acts on
  the tangential impulse); the reaction force on every plane is reported. (b) Self contact: node to triangle
  penalty with the shell thickness offset, spatial grid broad phase with a Verlet skin (pair list refreshed
  every ``contact_rebuild`` steps), regularised Coulomb friction. Edge-to-edge crossings are not detected.
  (c) Finite rigid bodies (:class:`~.model.Body`, rounded oriented boxes: boxes, capsules, spheres) with a prescribed
  linear velocity, treated like the planes with the signed distance of the rounded box instead of the plane
  distance; force and moment on each body (about its centre) are reported.
* Energy bookkeeping: kinetic (translational and rotational), internal (elastic plus plastic), plastic
  dissipation, hourglass, damping, contact dissipation, contact potential and external work (platen and point
  loads); see :meth:`ShellSim.energy_balance`.
* Imperfections: :func:`imperfection.add_imperfection` (seeded random or modal, amplitude in thickness).

Engines (same algorithm, same arrays): ``reference.py`` numpy (reference, double), ``cpp_engine.py`` +
``cpp/src/shell.cpp`` (OpenMP, double, matches the reference to round-off), ``warp_engine.py`` (CUDA, float32,
CUDA graphs). There is no Taichi engine for shells.

Sources: Belytschko, Lin, Tsay (1984) Comput. Methods Appl. Mech. Engrg. 42, 225-251; Belytschko, Wong,
Chiang (1992) CMAME 96, 93-107; Flanagan, Belytschko (1981) IJNME 17, 679-706; Hallquist (2006) LS-DYNA
Theory Manual; Simo, Hughes (1998) Computational Inelasticity; Sze, Liu, Lo (2004) Finite Elem. Anal. Des. 40,
1551-1569 (benchmarks); Alexander (1960), Abramowicz, Jones (1984) (crush loads).
"""

from .materials import ShellMaterial, elastic, linear_hardening, swift, tabulated, voce
from .model import Body, Plane, ShellModel
from .simulation import ShellSim, available_backends, make_engine, select_backend

__all__ = ["Body", "Plane", "ShellMaterial", "ShellModel", "ShellSim", "available_backends", "elastic", "linear_hardening",
           "make_engine", "select_backend", "swift", "tabulated", "voce"]
