"""Small dependency-free colormaps returning float32 RGB in [0, 1]."""

from __future__ import annotations

import numpy as np

_VIRIDIS = np.array(
    [
        [0.267004, 0.004874, 0.329415],
        [0.282656, 0.140926, 0.457517],
        [0.253935, 0.265254, 0.529983],
        [0.206756, 0.371758, 0.553117],
        [0.163625, 0.471133, 0.558148],
        [0.127568, 0.566949, 0.550556],
        [0.134692, 0.658636, 0.517649],
        [0.266941, 0.748751, 0.440573],
        [0.477504, 0.821444, 0.318195],
        [0.741388, 0.873449, 0.149561],
        [0.993248, 0.906157, 0.143936],
    ]
)

_JET = np.array(
    [
        [0.0, 0.0, 0.5],
        [0.0, 0.0, 1.0],
        [0.0, 0.5, 1.0],
        [0.0, 1.0, 1.0],
        [0.5, 1.0, 0.5],
        [1.0, 1.0, 0.0],
        [1.0, 0.5, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
    ]
)

_COOLWARM = np.array(
    [
        [0.230, 0.299, 0.754],
        [0.552, 0.690, 0.996],
        [0.865, 0.865, 0.865],
        [0.958, 0.603, 0.482],
        [0.706, 0.016, 0.150],
    ]
)

# white (no deformation) → red (large deformation)
_WHITE_RED = np.array(
    [
        [1.000, 1.000, 1.000],
        [0.988, 0.800, 0.780],
        [0.957, 0.520, 0.480],
        [0.870, 0.200, 0.170],
        [0.700, 0.020, 0.030],
    ]
)

# white to vivid red #FF0000 (the face heat map of the deformation close-ups, CLAUDE.md): the colour bar of the status panel matches the drawing
_WHITE_REDFF = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])

# ColorBrewer YlOrRd (9 classes), the same table as matplotlib's "YlOrRd" (linear between the entries): von Mises maps on a log
# scale (sandwich beam stress figure and video)
_YLORRD = np.array(
    [
        [1.000000, 1.000000, 0.800000],
        [1.000000, 0.929412, 0.627451],
        [0.996078, 0.850980, 0.462745],
        [0.996078, 0.698039, 0.298039],
        [0.992157, 0.552941, 0.235294],
        [0.988235, 0.305882, 0.164706],
        [0.890196, 0.101961, 0.109804],
        [0.741176, 0.000000, 0.149020],
        [0.501961, 0.000000, 0.149020],
    ]
)

_TABLES = {"viridis": _VIRIDIS, "jet": _JET, "coolwarm": _COOLWARM, "white_red": _WHITE_RED, "white_redff": _WHITE_REDFF,
           "ylorrd": _YLORRD}


def available_colormaps() -> list[str]:
    return sorted(_TABLES) + ["grey"]


def colormap(values: np.ndarray, name: str = "viridis", vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Map scalars to RGB.

    ``vmin``/``vmax`` default to the data range; a degenerate range maps
    everything to the lowest color (so an undeformed mesh is uniformly dark).
    """
    v = np.asarray(values, dtype=float).reshape(-1)
    lo = float(np.min(v)) if vmin is None else float(vmin)
    hi = float(np.max(v)) if vmax is None else float(vmax)
    if hi - lo <= 1e-300:
        t = np.zeros_like(v)
    else:
        t = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    if name == "grey":
        g = 0.25 + 0.7 * t
        return np.stack([g, g, g], axis=1).astype(np.float32)
    table = _TABLES.get(name)
    if table is None:
        raise KeyError(f"unknown colormap {name!r}; available: {available_colormaps()}")
    x = np.linspace(0.0, 1.0, len(table))
    rgb = np.stack([np.interp(t, x, table[:, c]) for c in range(3)], axis=1)
    return rgb.astype(np.float32)
