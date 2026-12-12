"""Figure helpers for the can crush example (style rules: DejaVu Sans, left and bottom axes only, no grid, frameless
legend, axis labels in words; experiment black, this work pure blue, variants green, cyan, magenta)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

BLACK, BLUE, GREEN, CYAN, MAGENTA = "#000000", "#0000FF", "#5DBB46", "#0E9AA7", "#F032E6"
VARIANTS = [GREEN, CYAN, MAGENTA]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": False, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 200,
                         "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})


def smooth(y, n=15):
    if n <= 1 or len(y) < n:
        return y
    k = np.ones(n) / n
    return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def render_can(ax, x, quads, view_axis=1, light=(0.35, -0.5, 0.8), cut=True, color=(0.62, 0.64, 0.68)):
    """Orthographic side view of the shell (projected quads, painter's algorithm, flat shading). ``cut`` removes the half
    of the can that faces away from the viewer along ``view_axis`` so the inside of the folds shows through."""
    x = np.asarray(x, float)
    v = np.zeros(3)
    v[view_axis] = 1.0  # we look from -view_axis towards +view_axis; the visible side is the one with smaller coordinate
    q = quads
    P = x[q]
    cen = P.mean(1)
    if cut:
        keep = cen[:, view_axis] <= 0.0
        q, P, cen = q[keep], P[keep], cen[keep]
    nrm = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    shade = 0.45 + 0.55 * np.abs(nrm @ L)
    order = np.argsort(-cen[:, view_axis])  # far first
    ax_h = [0, 1, 2]
    ax_h.remove(view_axis)
    h_ax = 0 if view_axis != 0 else 1
    pts = P[order][:, :, [h_ax, 2]] * 1e3
    col = np.clip(np.array(color)[None, :] * shade[order, None] * 1.25, 0, 1)
    ax.add_collection(PolyCollection(pts, facecolors=col, edgecolors="none", linewidths=0))
    ax.set_xlim(pts[..., 0].min() - 2, pts[..., 0].max() + 2)
    ax.set_ylim(pts[..., 1].min() - 2, pts[..., 1].max() + 2)
    ax.set_aspect("equal")
    ax.axis("off")
