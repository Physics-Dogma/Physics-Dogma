"""Granular material parameters and presets for the native MPM engine.

The constitutive model is elastoplastic Drucker-Prager sand (Klar et al. 2016): Hencky strain,
linear elasticity in log strain with Young's modulus ``E`` and Poisson ratio ``nu``, return
mapping onto the Drucker-Prager cone of friction angle ``friction_angle``. Gravel is the same
model with a higher friction angle and density and coarser resolution.

The Young's moduli of the presets are far below those of real grains (tens of MPa and more):
they set the elastic wave speed and therefore the explicit time step, and only need to be large
enough that the elastic strain under self weight stays small (``rho g h / E`` ~ 0.2 % for a 5 cm
pile of the sand preset). The frictional flow and the angle of repose are set by the friction
angle, not by ``E``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

MODELS = {"sand": 0, "elastic": 1}
#: matching of the Drucker-Prager cone sqrt(J2) <= A p to the Mohr-Coulomb friction angle phi
DP_FITS = {
    "compression": 0,   # outer cone through the compression meridian, A = 6 sin(phi) / (sqrt(3) (3 - sin(phi))), Klar et al.
    "plane_strain": 1,  # same limit as Mohr-Coulomb in plane strain with isochoric plastic flow, A = sin(phi)
    "inscribed": 2,     # inscribed in the Mohr-Coulomb pyramid, A = 3 sin(phi) / sqrt(9 + 3 sin(phi)^2)
}


@dataclass(frozen=True)
class GranularMaterial:
    """Parameters of one MPM material.

    Attributes:
        E: Young's modulus [Pa].
        nu: Poisson ratio.
        density: bulk density of the granular medium [kg/m^3] (grain density x solid fraction).
        friction_angle: Drucker-Prager friction angle [deg].
        cohesion: tensile strength of the cone apex as a mean Kirchhoff stress [Pa]; 0 = dry.
        hardening: if True the friction angle follows Klar's hardening law
            ``phi = h0 + (h1 q - h3) exp(-h2 q)`` [deg] with the accumulated plastic strain ``q``
            (then ``friction_angle`` is unused).
        h: hardening parameters (h0, h1, h2, h3), Klar et al. defaults.
        volume_correction: remember the volume gained when particles separate (projection to the
            cone apex) and keep them stress free while they are compressed back.
        model: ``"sand"`` (Drucker-Prager) or ``"elastic"`` (Hencky elasticity, no plasticity;
            for tests).
        dp_fit: how the Drucker-Prager cone is matched to ``friction_angle``: ``"compression"``
            (Klar et al. 2016; equals Mohr-Coulomb in triaxial compression but is much stronger in
            plane strain: phi = 33 deg behaves like ~50 deg there), ``"plane_strain"`` (equals
            Mohr-Coulomb in plane strain; weaker than it in triaxial compression) or
            ``"inscribed"`` (never stronger than Mohr-Coulomb).
        recommended_dx: grid spacing suggested for this material [m] (gravel: coarser).
        particles_per_cell_axis: particles per grid cell along each axis suggested for seeding.
    """

    E: float = 3.5e5
    nu: float = 0.3
    density: float = 1600.0
    friction_angle: float = 33.0
    cohesion: float = 0.0
    hardening: bool = False
    h: tuple[float, float, float, float] = (35.0, 9.0, 0.2, 10.0)
    volume_correction: bool = True
    model: str = "sand"
    dp_fit: str = "compression"
    recommended_dx: float = 1e-3
    particles_per_cell_axis: int = 2

    def with_(self, **kw) -> "GranularMaterial":
        """Copy with some fields changed."""
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def wave_speed(self) -> float:
        """P-wave speed sqrt((lambda + 2 mu) / rho) [m/s], which sets the explicit time step."""
        lam = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        mu = self.E / (2 * (1 + self.nu))
        return ((lam + 2 * mu) / self.density) ** 0.5


#: Dry quartz sand: 33 deg friction angle, 1600 kg/m^3 bulk density, 1 mm grid.
SAND = GranularMaterial()
#: Gravel: same model, 40 deg friction angle, 1750 kg/m^3, stiffer, coarser grid (2.5 mm).
GRAVEL = GranularMaterial(E=7.0e5, nu=0.3, density=1750.0, friction_angle=40.0, recommended_dx=2.5e-3)

PRESETS: dict[str, GranularMaterial] = {"sand": SAND, "gravel": GRAVEL}


def get_material(m: "GranularMaterial | str | dict") -> GranularMaterial:
    """Resolve a preset name, a dict of fields or a :class:`GranularMaterial`."""
    if isinstance(m, GranularMaterial):
        return m
    if isinstance(m, str):
        try:
            return PRESETS[m]
        except KeyError:
            raise ValueError(f"unknown material preset {m!r}; presets: {sorted(PRESETS)}") from None
    if isinstance(m, dict):
        return GranularMaterial(**m)
    raise TypeError(f"cannot make a GranularMaterial from {type(m).__name__}")
