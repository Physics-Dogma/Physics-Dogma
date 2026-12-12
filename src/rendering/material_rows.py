"""Status-panel rows of the granular and liquid materials (:class:`~src.rendering.status_panel.Row`).

Building blocks for an example's ``rows_fn`` / ``status_rows``: the renderer draws whatever rows it is
given, these only format the usual quantities of a :class:`~src.rendering.particles.ParticleSet`
and a :class:`~src.rendering.iso_surface.FluidSurface`. Quantities the frame data does not carry
(reference volume or mass, density) are passed in by the caller.

    rows = status_rows(...) + particle_rows(sand) + fluid_rows(water, reference_volume=V0)
"""

from __future__ import annotations

import numpy as np

from .iso_surface import FluidSurface
from .particles import ParticleSet
from .status_panel import DIM_RGB, Cell, Row


def _count(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def _length(x: float) -> str:
    return f"{1e3 * x:.3g} mm" if x < 0.1 else f"{x:.3g} m"


def _volume(v: float) -> str:
    """Volume with a readable unit (m³ is SI; litres and millilitres read better at bench scale)."""
    if not np.isfinite(v):
        return "n/a"
    if abs(v) >= 1e-3:
        return f"{v * 1e3:.3g} L"
    return f"{v * 1e6:.3g} mL"


def _mass(m: float) -> str:
    return f"{m:.3g} kg" if abs(m) >= 1.0 else f"{1e3 * m:.3g} g"


def particle_rows(ps: ParticleSet, *, label: str | None = None, mass: float | None = None,
                  scalar_label: str | None = None, scalar_unit: str = "", rule: bool = True) -> list[Row]:
    """Rows of a particle set: ``label`` (default ``ps.name``) with the particle count and radius
    (a range for per-particle radii), the total ``mass`` [kg] if given, and a colour bar of the
    scalar colouring when ``scalar_label`` is given (e.g. ``"Speed"``, unit ``"m/s"``)."""
    r = np.asarray(ps.radius, float)
    rad = f"r {_length(float(r))}" if r.ndim == 0 else f"r {_length(float(r.min()))} … {_length(float(r.max()))}"
    rows = [Row(label or ps.name, [Cell(f"{_count(len(ps))} particles"), Cell(rad, DIM_RGB, font="small")],
                rule=rule)]
    if mass is not None:
        rows.append(Row("Mass", [Cell(_mass(float(mass)))]))
    if scalar_label is not None and ps.scalar is not None:
        u = f" {scalar_unit}" if scalar_unit else ""
        rows.append(Row(scalar_label, [Cell(f"{ps.scalar_min:.3g}{u}"), Cell(f"≥ {ps.scalar_max:.3g}{u}")],
                        colorbar=ps.colormap))
    return rows


def fluid_rows(fl: FluidSurface, *, label: str | None = None, reference_volume: float | None = None,
               mass_error: float | None = None, density: float | None = None, speed_label: str | None = None,
               rule: bool = True) -> list[Row]:
    """Rows of a free-surface liquid: ``label`` (default ``fl.name``) with the liquid volume from the
    fill field (or the volume enclosed by the surface for a mesh-only one), the mass error relative to
    ``reference_volume`` (or ``mass_error`` given directly, a fraction), the mass for a ``density``
    [kg/m³], and a colour bar of the speed colouring when ``speed_label`` is given."""
    v = fl.volume if fl.fill is not None else fl.mesh_volume()
    cells = [Cell(_volume(v))]
    if density is not None and np.isfinite(v):
        cells.append(Cell(_mass(float(density) * v), DIM_RGB, font="small"))
    rows = [Row(label or fl.name, cells, rule=rule)]
    if mass_error is None and reference_volume is not None and reference_volume > 0 and np.isfinite(v):
        mass_error = v / float(reference_volume) - 1.0
    if mass_error is not None:
        rows.append(Row("Mass error", [Cell(f"{100.0 * float(mass_error):+.3f} %")]))
    if speed_label is not None and (fl.speed is not None or fl.mesh_speed is not None):
        rows.append(Row(speed_label, [Cell("0 m/s"), Cell(f"≥ {fl.speed_max:.3g} m/s")], colorbar=fl.colormap))
    return rows
