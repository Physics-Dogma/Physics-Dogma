"""Post-processing helpers: interpenetration check, crush load statistics."""

from __future__ import annotations

import numpy as np

from .model import ShellModel
from .reference import tri_closest


def contact_gaps(x, model: ShellModel, search: float | None = None):
    """Distances of every node to every triangle of the shell surface it is not part of (within ``search``).

    Returns ``(node, tri, dist, thr)`` arrays; ``thr`` is the contact distance (half the sum of the node and
    element thicknesses). Uses a k-d tree of the nodes; fine for post-processing (not for the time loop).
    """
    from scipy.spatial import cKDTree

    q = model.quads
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    te = np.concatenate([np.arange(len(q)), np.arange(len(q))])
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    cen = (a + b + c) / 3
    rad = np.max([np.linalg.norm(a - cen, axis=1), np.linalg.norm(b - cen, axis=1), np.linalg.norm(c - cen, axis=1)], axis=0)
    thr_max = 0.5 * (model.node_thick.max() + model.thick.max()) if search is None else search
    lists = cKDTree(x).query_ball_point(cen, rad + thr_max)
    ti = np.repeat(np.arange(len(tri)), [len(l) for l in lists])
    ni = np.fromiter((i for l in lists for i in l), dtype=np.int64, count=len(ti))
    keep = ~np.any(q[te[ti]] == ni[:, None], axis=1)
    ti, ni = ti[keep], ni[keep]
    w = tri_closest(x[ni], a[ti], b[ti], c[ti])
    cp = w[:, 0:1] * a[ti] + w[:, 1:2] * b[ti] + w[:, 2:3] * c[ti]
    d = np.linalg.norm(x[ni] - cp, axis=1)
    thr = 0.5 * (model.node_thick[ni] + model.thick[te[ti]])
    return ni, ti, d, thr


def max_interpenetration(x, model: ShellModel):
    """Deepest penetration as a fraction of the contact distance: ``max (thr - d) / thr`` over node-triangle pairs
    (0 = no node closer than the offset surface, 1 = a node on the mid-surface of another element).

    A node that already crossed a surface cannot be told from one that is close on the right side by distance
    alone, so this is a lower bound of the real penetration; it is the quantity the penalty keeps small.
    """
    ni, ti, d, thr = contact_gaps(x, model)
    if len(d) == 0:
        return 0.0
    return float(np.max((thr - d) / thr))


def mean_load(disp, force, start: float, stop: float | None = None):
    disp, force = np.asarray(disp), np.asarray(force)
    stop = disp.max() if stop is None else stop
    sel = (disp >= start) & (disp <= stop)
    if sel.sum() < 2:
        return float("nan")
    return float(np.trapezoid(force[sel], disp[sel]) / (disp[sel][-1] - disp[sel][0]))
