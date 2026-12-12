"""Shape of a granular heap from MPM particle positions: surface height map and a cone fit of the flank.

The angle of repose of a pile is the slope of its flank. A poured MPM pile is a cone with a rounded or
flattened top (where the stream lands) and a thin toe at its foot (grains that ran out), so the slope
is fitted only where the surface lies between ``band[0]`` and ``band[1]`` of the pile height
(default 20 % to 80 %): the top height of every occupied column of an ``x``-``y`` grid is regressed
on its distance from the apex, ``h = h0 - r tan(theta)``, over all columns in the band (a cone fit;
it suits a round heap). ``angle_gradient_deg`` is the median local slope over the same band (steepness
of the least-squares plane through the column tops within 2.5 cells of each column), which needs no
apex and also measures an elongated heap or a ridge (a heap poured from a moving or wide stream); on
round poured piles it reads about 2 degrees above the cone fit (the flank is slightly S-shaped).

    from src.mpm.analysis import heap_shape
    shape = heap_shape(sim.positions, cell=sim.dx)
    shape["angle_deg"], shape["height"], shape["radius"]
"""

from __future__ import annotations

import numpy as np


def height_map(x: np.ndarray, cell: float, min_count: int = 2):
    """Top height of the particles in each column of an ``x``-``y`` grid of spacing ``cell``.

    Returns ``(xc, yc, top)``: column centres (M,) and top height (M,) of the columns holding at least
    ``min_count`` particles (single stray grains are ignored)."""
    x = np.asarray(x, np.float64).reshape(-1, 3)
    lo = x[:, :2].min(0)
    ij = np.floor((x[:, :2] - lo) / cell).astype(np.int64)
    nx = int(ij[:, 0].max()) + 1
    key = ij[:, 0] + nx * ij[:, 1]
    order = np.argsort(key, kind="stable")
    k, z = key[order], x[order, 2]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    counts = np.diff(np.r_[starts, len(k)])
    top = np.maximum.reduceat(z, starts)
    keep = counts >= min_count
    kk = k[starts][keep]
    return lo[0] + (kk % nx + 0.5) * cell, lo[1] + (kk // nx + 0.5) * cell, top[keep]


def heap_shape(x: np.ndarray, cell: float, *, floor: float = 0.0, band: tuple[float, float] = (0.2, 0.8),
               center=None, min_count: int = 2) -> dict:
    """Height, footprint and flank slope of a heap (module docstring).

    Args:
        x: (N, 3) particle positions of the heap [m] (select them beforehand, e.g. ``z < 5 cm``).
        cell: column size of the height map [m] (about the grid spacing).
        floor: height of the surface the heap stands on [m].
        band: fraction of the pile height between which the flank is fitted.
        center: ``(x, y)`` of the apex; default the centroid of the columns above 70 % of the height.

    Returns a dict: ``height`` (tallest column above ``floor``), ``center`` (x, y), ``radius`` (radius
    of the circle with the area of the columns taller than 1.5 ``cell``), ``angle_deg`` (cone fit of
    the flank, ``h = fit_h0 - r tan(angle)``), ``angle_gradient_deg`` (median local slope of the flank), ``angle_simple_deg``
    (``atan(height / radius)``), ``fit_columns`` (columns used),
    ``profile_r`` / ``profile_h`` (mean column height in rings of width ``cell``)."""
    xc, yc, top = height_map(x, cell, min_count)
    h = top - floor
    H = float(h.max()) if len(h) else 0.0
    if center is None:
        hi = h >= 0.7 * H
        w = h[hi] - 0.7 * H + 1e-12
        center = (float(np.sum(w * xc[hi]) / w.sum()), float(np.sum(w * yc[hi]) / w.sum()))
    r = np.hypot(xc - center[0], yc - center[1])
    occupied = h > 1.5 * cell
    radius = float(np.sqrt(occupied.sum() * cell * cell / np.pi))
    fit = (h >= band[0] * H) & (h <= band[1] * H)
    angle = h0 = float("nan")
    if fit.sum() >= 3 and np.ptp(r[fit]) > 0:
        slope, h0 = np.polyfit(r[fit], h[fit], 1)
        angle = float(np.degrees(np.arctan(-slope)))
    angle_grad = float("nan")
    if fit.sum() >= 3:
        R2 = (2.5 * cell) ** 2
        g = []
        for i in np.flatnonzero(fit):  # least-squares plane through the columns within 2.5 cells
            nb = (xc - xc[i]) ** 2 + (yc - yc[i]) ** 2 <= R2
            A = np.column_stack([xc[nb] - xc[i], yc[nb] - yc[i], np.ones(int(nb.sum()))])
            c = np.linalg.lstsq(A, h[nb], rcond=None)[0]
            g.append(np.hypot(c[0], c[1]))
        angle_grad = float(np.degrees(np.arctan(np.median(g))))
    nb = int(np.ceil(r.max() / cell)) + 1 if len(r) else 0
    ring = np.minimum((r / cell).astype(int), max(nb - 1, 0))
    cnt = np.bincount(ring, minlength=nb)
    prof = np.where(cnt > 0, np.bincount(ring, weights=h, minlength=nb) / np.maximum(cnt, 1), np.nan)
    return {"height": H, "center": center, "radius": radius, "angle_deg": angle, "angle_gradient_deg": angle_grad,
            "angle_simple_deg": float(np.degrees(np.arctan2(H, radius))) if radius > 0 else float("nan"),
            "fit_h0": float(h0), "fit_columns": int(fit.sum()), "profile_r": (np.arange(nb) + 0.5) * cell, "profile_h": prof}
