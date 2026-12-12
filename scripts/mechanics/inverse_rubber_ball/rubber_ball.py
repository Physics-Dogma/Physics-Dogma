"""Frictionless vertical drop and force-controlled plate compression of a solid T10 ball.

SI units. The two unknowns are Young's modulus and the Kelvin-Voigt time in
C = tau*K. Fixed Poisson ratio and density come from the repository rubber preset.
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.fem.assembly import assemble_mesh
from src.fem.material import LinearElasticMaterial
from src.grasp.fem_dynamic import lumped_mass_t10
from src.nonlinear.hyperelastic import RUBBER
from src.nonlinear.mesher import sphere_mesh

RADIUS = 0.012
REFERENCE_E = RUBBER.youngs_modulus
GRAVITY = 9.81
FOUNDATION = 1e10  # Frictionless nodal floor penalty per area [N/m^3]


@lru_cache(maxsize=8)
def model(n_diam, static):
    axes = (0, 1, 2) if static else (0, 1)
    sphere = sphere_mesh(RADIUS, n_diam, symmetry_axes=axes)
    mat = LinearElasticMaterial(REFERENCE_E, RUBBER.poisson_ratio, RUBBER.density)
    stiffness, elements = assemble_mesh(sphere.mesh, mat, return_element_data=True)
    mass = lumped_mass_t10(sphere.nodes, sphere.tets, mat.density, elements.volumes)
    free = np.ones_like(sphere.nodes, dtype=bool)
    for axis in axes:
        free[sphere.nodes_on_symmetry_plane(axis), axis] = False
    free_dofs = np.flatnonzero(free.ravel())
    contact = np.unique(sphere.contact_tris)
    sign = 1 if static else -1
    contact = contact[sign * sphere.nodes[contact, 2] > 1e-12]
    dofs = np.searchsorted(free_dofs, 3 * contact + 2)
    gaps = RADIUS - sign * sphere.nodes[contact, 2]
    # Projected nodal tributary areas on a four-triangle subdivision of each tri6.
    areas = np.zeros(sphere.n_nodes)
    for local_face in ([0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]):
        tri = sphere.contact_tris[:, local_face]
        p = sphere.nodes[tri, :2]
        ab, ac = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        share = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) / 6
        np.add.at(areas, tri.ravel(), np.repeat(share, 3))
    return (stiffness[free_dofs][:, free_dofs].tocsc(), np.repeat(mass, 3)[free_dofs],
            (free_dofs % 3 == 2).astype(float), dofs, gaps, areas[contact])


@lru_cache(maxsize=4)
def static_compliance(n_diam):
    stiffness, _, _, nodes, gaps, _ = model(n_diam, True)
    selector = np.zeros((stiffness.shape[0], len(nodes)))
    selector[nodes, np.arange(len(nodes))] = 1
    return splu(stiffness).solve(selector)[nodes], gaps


def indentation(young_pa, plate_load_n, n_diam=4):
    """Hard plates, zero gravity, octant symmetry. Return diameter loss and log-E derivative."""
    if not np.isfinite([young_pa, plate_load_n]).all() or min(young_pa, plate_load_n) <= 0:
        raise ValueError("Young modulus and load must be positive and finite.")
    compliance, gaps = static_compliance(n_diam)
    compliance = compliance * (REFERENCE_E / young_pa)
    active = [int(np.argmin(gaps))]
    for _ in range(2 * len(gaps)):
        block = compliance[np.ix_(active, active)]
        system = np.block([[block, -np.ones((len(active), 1))],
                           [np.ones((1, len(active))), np.zeros((1, 1))]])
        solution = np.linalg.solve(system, np.r_[-gaps[active], plate_load_n / 4])
        force, depth = solution[:-1], solution[-1]
        if min(force) < -1e-12:
            active.pop(int(np.argmin(force)))
            continue
        gap = gaps + compliance[:, active] @ force - depth
        if min(gap) < -1e-12:
            active.append(int(np.argmin(gap)))
            continue
        slope = np.linalg.solve(system, np.r_[block @ force, 0])[-1]
        return 2 * depth, 2 * slope
    raise RuntimeError("Static contact failed to converge.")


def drop(young_pa, damping_s, release_height_m, *, n_diam=4, dt=0.00005, tangent=False):
    """Newmark average acceleration with active-set contact. Optionally propagate d/d(log E,log tau)."""
    if not np.isfinite([young_pa, damping_s, release_height_m, dt]).all() or min(
            young_pa, damping_s, release_height_m, dt) <= 0:
        raise ValueError("Young modulus, damping time, release height and step must be positive and finite.")
    K0, mass, vertical, nodes, gap0, area = model(n_diam, False)
    K = K0 * (young_pa / REFERENCE_E)
    k = FOUNDATION * area
    half_dt, b = dt / 2, dt**2 / 4
    gravity = -GRAVITY * vertical
    force_g = mass * gravity
    mean_z = mass * vertical / (mass @ vertical)
    A = sparse.diags(mass, format="csc") + (b + half_dt * damping_s) * K

    @lru_cache(maxsize=32)
    def factor(active):
        diag = np.zeros(len(mass))
        ids = np.array(active, dtype=int)
        diag[nodes[ids]] = b * k[ids]
        return splu(A + sparse.diags(diag, format="csc"))

    impact = np.sqrt(2 * release_height_m / GRAVITY)
    # One observation per millisecond, with the same clock for every parameter trial.
    stride = int(round(0.001 / dt))
    if stride < 1 or not np.isclose(stride * dt, 0.001, atol=1e-12, rtol=0):
        raise ValueError("dt must evenly divide the 1 ms observation period.")
    times = np.arange(int(np.ceil((1.95 * impact + 0.004) / 0.001)) + 1) * 0.001
    heights = RADIUS + release_height_m - 0.5 * GRAVITY * times**2
    jac = np.zeros((len(times), 2)) if tangent else None
    start = int(np.floor(impact / dt))
    t = start * dt
    q = vertical * (release_height_m - GRAVITY * t**2 / 2)
    v, a = gravity * t, gravity.copy()
    if tangent:
        dq, dv, da = (np.zeros((len(q), 2)) for _ in range(3))
    active = ()
    for step in range(start + 1, (len(times) - 1) * stride + 1):
        qp, vp = q + dt * v + b * a, v + half_dt * a
        rhs = force_g - K @ (qp + damping_s * vp)
        for _ in range(20):
            ids = np.array(active, dtype=int)
            chosen = nodes[ids]
            load = rhs.copy()
            load[chosen] -= k[ids] * (gap0[ids] + qp[chosen])
            lu = factor(active)
            a = lu.solve(load)
            q = qp + b * a
            updated = tuple(np.flatnonzero(gap0 + q[nodes] < 0))
            if updated == active:
                break
            active = updated
        else:
            raise RuntimeError("Dynamic contact failed to converge.")
        v = vp + half_dt * a
        if tangent:
            # Implicit differentiation at the converged contact set.
            dqp, dvp = dq + dt * dv + b * da, dv + half_dt * da
            load = -K @ (dqp + damping_s * dvp)
            load[:, 0] -= K @ (q + damping_s * v)
            load[:, 1] -= K @ (damping_s * v)
            load[chosen] -= k[ids, None] * dqp[chosen]
            da = lu.solve(load)
            dq, dv = dqp + b * da, dvp + half_dt * da
        if step % stride == 0:
            i = step // stride
            heights[i] = RADIUS + mean_z @ q
            if tangent:
                jac[i] = mean_z @ dq
    return times, heights, jac


def simulate(young_pa, damping_s, release_height_m=0.010, plate_load_n=1.0):
    """Return time [s], center-of-mass height above floor [m], and static diameter loss [m]."""
    t, z, _ = drop(young_pa, damping_s, release_height_m)
    depth, _ = indentation(young_pa, plate_load_n)
    return t, z, depth
