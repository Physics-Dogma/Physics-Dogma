"""Static equilibria with the dynamic rod solver (validation helpers).

:func:`solve_static`: repeated implicit Euler steps of a long ``dt`` with the velocity set to zero before each step, i.e.
Newton's method on the static equations ``dE/dq = F`` regularised by the small inertia term ``M / dt^2`` (pseudo-transient
continuation); stops when a step moves no node by more than ``tol``. The equilibrium does not depend on ``dt``.
"""

from __future__ import annotations

import numpy as np


def solve_static(S, *, dt: float = 0.05, tol: float = 1e-12, max_steps: int = 2000, ramp=None) -> dict:
    """``ramp``: optional list of gravity vectors applied in sequence (load continuation) before the final one."""
    steps = 0
    if ramp is not None:
        g_final = S.gravity.copy()
        for g in ramp:
            S.gravity = np.asarray(g, float)
            S.set_qv(S.q, np.zeros_like(S.v))
            S.step(dt)
            steps += 1
        S.gravity = g_final
    dmax = np.inf
    for _ in range(max_steps):
        q0 = S.q.copy()
        S.set_qv(S.q, np.zeros_like(S.v))
        S.step(dt)
        steps += 1
        dmax = float(np.max(np.abs(S.q - q0)))
        if dmax < tol:
            break
    S.set_qv(S.q, np.zeros_like(S.v))
    return {"steps": steps, "last_change": dmax}
