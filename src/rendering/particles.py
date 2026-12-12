"""Particle sets of the renderer (granular material such as sand or gravel from an MPM engine):
frame data and the per-particle colours, shared by both backends.

A :class:`ParticleSet` is drawn as lit spheres (OpenGL: instanced camera-facing quads ray-cast per
pixel into exact spheres with correct depth; Taichi: the same spheres splatted into the visibility
buffer), with the scene's lights and shadow map: they cast and receive shadows.

Colour of a particle, in this order: ``scalar`` through ``colormap`` (figure styles only), else
``colors`` (per particle), else the material colour ``rgb``; then a fixed per-particle brightness
variation of ± ``color_jitter`` (a hash of the particle index, so it stays with the particle as long
as the engine keeps its ordering), which makes a pile of equal grains read as a granular material.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..visualization.colormap import colormap

SAND_RGB = (0.86, 0.75, 0.55)
GRAVEL_RGB = (0.50, 0.50, 0.49)

# material presets: colour, typical grain radius [m], brightness jitter, specular, shininess
MATERIALS = {
    "sand": dict(rgb=SAND_RGB, radius=0.5e-3, color_jitter=0.12, specular=0.05, shininess=8.0),
    "gravel": dict(rgb=GRAVEL_RGB, radius=3e-3, color_jitter=0.30, specular=0.15, shininess=16.0),
}


@dataclass
class ParticleSet:
    """Particles drawn in one frame (world frame, SI units).

    ``positions`` (N, 3) centres; ``radius`` one radius or (N,) per particle; ``rgb`` the material
    colour; ``colors`` optional (N, 3) per-particle RGB in [0, 1]; ``scalar`` optional (N,) value
    shown with ``colormap`` from ``scalar_min`` to ``scalar_max`` in figure styles (camera frames
    use ``colors`` / ``rgb``); ``color_jitter`` brightness variation (module docstring);
    ``specular``, ``shininess`` Blinn-Phong material; ``min_pixels``: drawn radius at least this many
    pixels (distant fine grains stay visible instead of flickering, 0: exact size); ``name``: shown by
    :func:`~src.rendering.material_rows.particle_rows`. Use :meth:`sand` / :meth:`gravel` (or
    :meth:`material`) for the presets of :data:`MATERIALS`."""

    positions: np.ndarray
    radius: float | np.ndarray = 0.5e-3
    rgb: tuple[float, float, float] = SAND_RGB
    colors: np.ndarray | None = None
    scalar: np.ndarray | None = None
    scalar_min: float = 0.0
    scalar_max: float = 1.0
    colormap: str = "viridis"
    color_jitter: float = 0.0
    specular: float = 0.1
    shininess: float = 16.0
    min_pixels: float = 0.6
    cast_shadows: bool = True
    name: str = "Particles"

    @classmethod
    def material(cls, kind: str, positions: np.ndarray, **kw) -> "ParticleSet":
        """A particle set with the preset ``kind`` of :data:`MATERIALS` (keywords override it)."""
        if kind not in MATERIALS:
            raise KeyError(f"unknown particle material {kind!r}; known: {sorted(MATERIALS)}")
        d = dict(MATERIALS[kind], name=kind.capitalize())
        d.update(kw)
        return cls(positions, **d)

    @classmethod
    def sand(cls, positions: np.ndarray, **kw) -> "ParticleSet":
        return cls.material("sand", positions, **kw)

    @classmethod
    def gravel(cls, positions: np.ndarray, **kw) -> "ParticleSet":
        return cls.material("gravel", positions, **kw)

    def __len__(self) -> int:
        return int(np.asarray(self.positions).shape[0])

    def radii(self) -> np.ndarray:
        """(N,) float32 radii."""
        return np.ascontiguousarray(np.broadcast_to(np.asarray(self.radius, np.float32), (len(self),)))

    @property
    def radius_is_uniform(self) -> bool:
        return np.ndim(self.radius) == 0

    @property
    def volume(self) -> float:
        """Total sphere volume [m³] (packing not counted)."""
        r = np.asarray(self.radius, float)
        return float(4.0 / 3.0 * np.pi * (np.sum(r ** 3) if r.ndim else len(self) * float(r) ** 3))

    def color_mode(self, plain: bool) -> str:
        """``"scalar"``, ``"rgb"`` (per particle) or ``"uniform"`` for a frame style
        (``plain``: camera frames, no colour map)."""
        if self.scalar is not None and not plain:
            return "scalar"
        return "rgb" if self.colors is not None else "uniform"

    def scalar01(self) -> np.ndarray:
        """``scalar`` mapped to [0, 1] by ``scalar_min`` … ``scalar_max`` (float32)."""
        s = np.asarray(self.scalar, np.float32).reshape(-1)
        lo, hi = float(self.scalar_min), float(self.scalar_max)
        return np.clip((s - lo) / max(hi - lo, 1e-30), 0.0, 1.0).astype(np.float32)


@lru_cache(maxsize=16)
def colormap_lut(name: str, n: int = 256) -> np.ndarray:
    """(n, 3) float32 lookup table of a colour map of :mod:`src.visualization.colormap`."""
    lut = colormap(np.linspace(0.0, 1.0, n), name, 0.0, 1.0).astype(np.float32)
    lut.setflags(write=False)
    return lut


def jitter_factor(n: int, amount: float) -> np.ndarray:
    """(n,) float32 brightness factors ``1 + amount * (2 h - 1)`` with ``h`` in [0, 1) a hash of the
    particle index (the formula of the shaders, so both backends agree)."""
    if amount == 0.0:
        return np.ones(n, np.float32)
    return (1.0 + float(amount) * (2.0 * index_hash(np.arange(n, dtype=np.uint32)) - 1.0)).astype(np.float32)


def index_hash(i: np.ndarray) -> np.ndarray:
    """Hash of unsigned 32-bit indices to [0, 1) (integer mix of the GLSL particle shader)."""
    with np.errstate(over="ignore"):
        x = np.asarray(i, np.uint32).copy()
        x ^= x >> np.uint32(16)
        x *= np.uint32(0x7FEB352D)
        x ^= x >> np.uint32(15)
        x *= np.uint32(0x846CA68B)
        x ^= x >> np.uint32(16)
    return (x >> np.uint32(8)).astype(np.float32) / np.float32(1 << 24)


def particle_colors(ps: ParticleSet, plain: bool) -> np.ndarray:
    """(N, 3) float32 colours of the particles for a frame style (module docstring)."""
    n = len(ps)
    mode = ps.color_mode(plain)
    if mode == "scalar":
        lut = colormap_lut(ps.colormap)
        idx = np.rint(ps.scalar01() * (len(lut) - 1)).astype(np.intp)
        c = lut[idx]
    elif mode == "rgb":
        c = np.asarray(ps.colors, np.float32).reshape(n, 3)
    else:
        c = np.broadcast_to(np.asarray(ps.rgb, np.float32), (n, 3))
    if ps.color_jitter:
        c = np.clip(c * jitter_factor(n, ps.color_jitter)[:, None], 0.0, 1.0)
    return np.ascontiguousarray(c, np.float32)


# ---------------------------------------------------------------------------------------- grain display

#: grain palettes for :class:`GrainUpsampler`: (RGB, share) per grain kind. Quartz sand is mostly
#: light tan grains with some paler and darker ones and a few dark mineral grains; gravel mixes greys
#: and browns.
GRAIN_PALETTES = {
    "sand": (((0.88, 0.78, 0.59), 0.46), ((0.82, 0.71, 0.52), 0.22), ((0.95, 0.89, 0.76), 0.18),
             ((0.70, 0.57, 0.40), 0.11), ((0.38, 0.35, 0.32), 0.03)),
    "gravel": (((0.52, 0.52, 0.50), 0.30), ((0.62, 0.60, 0.56), 0.22), ((0.42, 0.41, 0.40), 0.20),
               ((0.55, 0.47, 0.38), 0.18), ((0.70, 0.66, 0.60), 0.10)),
}
#: display grain radius [m] and relative spread (log-normal sigma) of the presets
GRAIN_SIZES = {"sand": (0.32e-3, 0.22), "gravel": (1.4e-3, 0.30)}


class GrainUpsampler:
    """Display-only grains for continuum (MPM) particles: physics unchanged, drawing realistic.

    An MPM particle stands for a small volume of material (``spacing``\\ ³, e.g. 1 mm³ for a 2 mm grid
    with 8 particles per cell), which holds many real grains. Drawing it as one bead of the particle
    spacing looks like beadwork; this class draws ``k`` grains per particle instead, each at a fixed
    random offset inside the particle's cube (they move with the particle), with a log-normal size
    spread and a colour drawn from a palette (:data:`GRAIN_PALETTES`). The number of grains per
    particle follows from the grain size: ``fill x spacing³ / grain volume`` (rounded, at most
    ``max_per_particle``); below one (grains larger than the particle volume, e.g. gravel on a fine
    grid) a fixed random subset of the particles is drawn, one grain each. Offsets, radii and colours
    are drawn once (``seed``) and reused every frame, so the grains keep their identity.

    Args:
        n: number of particles (fixed for the life of the upsampler).
        spacing: particle spacing [m] (``dx / ppc``).
        kind: preset of :data:`GRAIN_SIZES` / :data:`GRAIN_PALETTES` (``"sand"``, ``"gravel"``).
        grain_radius, spread: mean display radius [m] and log-normal sigma (default: the preset's).
        fill: grain volume per particle volume (overlaps and gaps between the spheres roughly balance at 1).
        max_per_particle: upper bound of grains per particle.
        seed: random seed.
    """

    def __init__(self, n: int, spacing: float, kind: str = "sand", *, grain_radius: float | None = None,
                 spread: float | None = None, fill: float = 1.0, max_per_particle: int = 64, seed: int = 0) -> None:
        if kind not in GRAIN_PALETTES:
            raise KeyError(f"unknown grain kind {kind!r}; known: {sorted(GRAIN_PALETTES)}")
        r0, sg = GRAIN_SIZES[kind]
        self.kind = kind
        self.n = int(n)
        self.spacing = float(spacing)
        self.grain_radius = float(grain_radius if grain_radius is not None else r0)
        sg = float(spread if spread is not None else sg)
        rng = np.random.default_rng(seed)
        lam = fill * self.spacing ** 3 / (4.0 / 3.0 * np.pi * self.grain_radius ** 3)
        if lam >= 1.0:
            self.per_particle = int(min(max(round(lam), 1), max_per_particle))
            self.index = np.repeat(np.arange(self.n), self.per_particle)
            # stratified offsets in the particle's cube (fewer overlapping grains than independent ones)
            off = rng.uniform(-0.5, 0.5, (len(self.index), 3))
            k = self.per_particle
            if k > 1:
                cells = rng.permuted(np.tile(np.arange(8), (self.n, (k + 7) // 8)), axis=1)[:, :k].reshape(-1)
                octant = np.stack([(cells >> b) & 1 for b in range(3)], 1) - 0.5
                off = 0.5 * off + 0.5 * octant if k >= 4 else off
        else:
            self.per_particle = 1
            self.index = np.flatnonzero(rng.random(self.n) < lam)
            off = rng.uniform(-0.25, 0.25, (len(self.index), 3))
        self.offsets = (off * self.spacing).astype(np.float32)
        m = len(self.index)
        self.radii = (self.grain_radius * np.exp(sg * rng.standard_normal(m) - 0.5 * sg * sg)).astype(np.float32)
        np.clip(self.radii, 0.4 * self.grain_radius, 2.5 * self.grain_radius, out=self.radii)
        pal = GRAIN_PALETTES[kind]
        rgb = np.asarray([c for c, _ in pal], np.float32)
        share = np.asarray([w for _, w in pal], float)
        c = rgb[rng.choice(len(pal), size=m, p=share / share.sum())]
        c *= rng.uniform(0.92, 1.08, (m, 1)).astype(np.float32)          # brightness per grain
        c *= rng.uniform(0.97, 1.03, (m, 3)).astype(np.float32)          # slight hue per grain
        self.colors = np.clip(c, 0.0, 1.0).astype(np.float32)
        self.radii.setflags(write=False)
        self.colors.setflags(write=False)

    def __len__(self) -> int:
        return len(self.index)

    def positions(self, x: np.ndarray, F: np.ndarray | None = None) -> np.ndarray:
        """(M, 3) float32 grain centres for particle positions ``x`` (N, 3); with the particles'
        deformation gradients ``F`` (N, 3, 3) the offsets are deformed with their particle."""
        x = np.asarray(x, np.float32).reshape(-1, 3)
        if len(x) != self.n:
            raise ValueError(f"expected {self.n} particles, got {len(x)}")
        if F is None:
            return x[self.index] + self.offsets
        Fi = np.asarray(F, np.float32).reshape(-1, 3, 3)[self.index]
        return x[self.index] + np.einsum("nij,nj->ni", Fi, self.offsets)

    def particle_set(self, x: np.ndarray, F: np.ndarray | None = None, **kw) -> ParticleSet:
        """A :class:`ParticleSet` of the grains (material preset ``kind``, per-grain radii and colours;
        keywords override the preset)."""
        d = dict(colors=self.colors, radius=self.radii, color_jitter=0.0, min_pixels=0.35)
        d.update(kw)
        return ParticleSet.material(self.kind, self.positions(x, F), **d)
