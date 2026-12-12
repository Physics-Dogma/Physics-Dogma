"""One-second transient cylinder closure. Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 python dynamic_grasp.py."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from full_runs import run as static_training_run
from mechanics import Finger, GAPS, HEX20
from reduced import Reduced, cms_basis, fill_constitutive_tangent


def mass_operators(finger, basis):
    # Consistent H20 inertia integrated on the original mesh, including the moving support.
    nodal_modes = np.zeros((finger.ndof, basis.shape[1]))
    nodal_modes[finger.free] = basis
    shape, _ = HEX20.evaluate()
    modes = np.einsum('qn,encr->eqcr', shape, nodal_modes.reshape(-1, 3, basis.shape[1])[finger.conn], optimize=True)
    weights = finger.model.material.density * finger.weight
    weighted = (np.sqrt(weights)[:, :, None, None] * modes).reshape(-1, basis.shape[1])
    mass = weighted.T @ weighted
    np.linalg.cholesky(mass)
    base_y = np.einsum('eq,eqr->r', weights, modes[:, :, 1])
    return mass, base_y


@njit(cache=True)
def material_state(deformation_gradients, weights, mu, lam):
    """Energy, weighted stress and the two state variables needed for its exact tangent."""
    count = len(weights)
    stress = np.empty((count, 3, 3))
    inv_transpose = np.empty_like(stress)
    coefficient = np.empty(count)
    energy = 0.
    for point in range(count):
        F = deformation_gradients[point]
        H = inv_transpose[point]
        # The rows of the cofactor matrix are cross products of the other two rows.
        for row in range(3):
            u, v = F[(row + 1) % 3], F[(row + 2) % 3]
            H[row, 0] = u[1]*v[2] - u[2]*v[1]
            H[row, 1] = u[2]*v[0] - u[0]*v[2]
            H[row, 2] = u[0]*v[1] - u[1]*v[0]
        det = F[0, 0]*H[0, 0] + F[0, 1]*H[0, 1] + F[0, 2]*H[0, 2]
        if not np.isfinite(det) or det <= 0:
            raise ArithmeticError('Inverted element')
        log_det = np.log(det)
        a = lam * log_det - mu
        coefficient[point] = a
        norm_squared = 0.
        for row in range(3):
            for col in range(3):
                H[row, col] /= det
                stress[point, row, col] = weights[point] * (mu*F[row, col] + a*H[row, col])
                norm_squared += F[row, col]**2
        energy += weights[point] * (0.5*mu*(norm_squared - 3) - mu*log_det + 0.5*lam*log_det**2)
    return energy, stress, inv_transpose, coefficient


@njit(cache=True)
def point_tangents(H, coefficient, mu, lam):
    tangents = np.empty((len(H), 9, 9))
    for point in range(len(H)):
        fill_constitutive_tangent(tangents[point], H[point], coefficient[point], mu, lam)
    return tangents


def close_grasp(rom, mass, base_y, steps):
    duration = 1.0
    dt = duration / steps
    q = np.zeros(len(mass))
    vel = q.copy()
    previous_q = q.copy()
    previous_vel = vel.copy()
    bdf_step = 2 * dt / 3
    forces = np.zeros(steps + 1)
    # Store the reconstructed displacement at each step, as in the static benchmark.
    field = np.empty((steps + 1, rom.V.shape[0]))
    field[0] = 0
    modes = rom.D.reshape(-1, len(q))
    weighted_modes = (rom.w[:, None, None] * rom.D).reshape(modes.shape)
    mu, lam = rom.m.mu, rom.m.lam

    def evaluate_material(coords):
        gradients = (modes @ coords).reshape(-1, 3, 3)
        gradients += np.eye(3)
        energy, stress, H, coefficient = material_state(gradients, rom.w, mu, lam)
        return energy, modes.T @ stress.ravel(), H, coefficient

    # The converged displacement is the initial Newton guess of the next step.
    energy, elastic_force, H, coefficient = evaluate_material(q)
    for k in range(1, steps + 1):
        t = k / steps
        travel = GAPS[0] - GAPS[-1]
        gap = GAPS[0] - travel * t**3 * (10 - 15*t + 6*t*t)
        gap_accel = -travel * 60*t*(1-t)*(1-2*t) / duration**2
        # World root position is -(width + gap) e_y. Relative coordinates
        # therefore receive +base_y * gap_accel on the right-hand side.
        load = base_y * gap_accel
        # Backward Euler starts the two-step formula from rest. BDF2 damps unresolved
        # high-frequency contact oscillations without adding a material damping law.
        if k == 1:
            h, q_history, v_history = dt, q, vel
        else:
            h = bdf_step
            q_history = (4*q - previous_q)/3
            v_history = (4*vel - previous_vel)/3
        pred = q_history + h*v_history
        effective_mass = mass / h**2
        trial = q.copy()
        for _ in range(20):
            contact_energy, contact_force, C, kc, force, _ = rom.contact_response(trial, .071, gap)
            residual = effective_mass @ (trial - pred) + (elastic_force + contact_force) - load
            if not np.isfinite(energy + contact_energy):
                raise ArithmeticError('Inverted element')
            if np.linalg.norm(residual, np.inf) <= 2e-7:
                break
            # Sum w D.T A D over all cubature points with a single final projection.
            derivatives = point_tangents(H, coefficient, mu, lam) @ rom.D
            tangent = weighted_modes.T @ derivatives.reshape(modes.shape)
            if len(C):
                tangent += np.sum(C.transpose(0, 2, 1) @ (kc @ C), axis=0)
            trial -= np.linalg.solve(effective_mass + tangent, residual)
            energy, elastic_force, H, coefficient = evaluate_material(trial)
        else:
            raise ArithmeticError(f'Newton did not converge at step {k}')
        previous_q, previous_vel = q, vel
        q = trial
        vel = (q - q_history) / h
        forces[k] = force
        field[k] = rom.V @ q
    return forces, field


def main():
    if os.environ.get('OPENBLAS_NUM_THREADS') != '1' or len(os.sched_getaffinity(0)) != 1:
        raise ValueError('Pin one CPU and set OPENBLAS_NUM_THREADS=1')
    finger = Finger()
    samples = np.hstack([np.asarray(static_training_run(finger, center, GAPS)['u']).T for center in (.067, .075)])
    basis = cms_basis(finger, samples, 8, 6)
    rom = Reduced(finger, basis)
    rom.compress(samples)
    assert (len(rom.w), basis.shape[1]) == (400, 26)
    mass, base_y = mass_operators(finger, basis)
    close_grasp(rom, mass, base_y, 1000)  # warm-up, excluded from measured runs
    times = []
    for _ in range(5):
        start = perf_counter()
        forces, field = close_grasp(rom, mass, base_y, 1000)
        times.append(perf_counter() - start)
        print('1 ms run:', times[-1], 's', flush=True)
    fine, fine_field = close_grasp(rom, mass, base_y, 2000)
    # Compare aligned times, with constrained nodes identically zero.
    err = np.zeros((len(finger.X), 3))
    max_err = 0.
    for a,b in zip(field, fine_field[::2]):
        err.ravel()[finger.free] = a - b
        max_err = max(max_err, np.linalg.norm(err, axis=1).max())
    result = dict(duration_s=1., full_jaw_gap_mm=[72.,16.], dt_s=.001, num_steps=1000,
                  integrator='BDF2 with backward Euler startup', trajectory='quintic smoothstep, zero endpoint velocity and acceleration',
                  damping='none', density_kg_m3=finger.model.material.density, gravity='none, as in the static comparison',
                  coordinates=basis.shape[1], cubature_points=len(rom.w), cylinder_center_mm=71,
                  cpu=next(x.split(':')[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in x),
                  cpu_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=times,
                  median_wall_seconds=float(np.median(times)),rtf=1/float(np.median(times)),
                  peak_force_per_finger_N=float(max(forces)), final_force_per_finger_N=float(forces[-1]),
                  refinement=dict(dt_s=.0005, peak_force_per_finger_N=float(max(fine)), final_force_per_finger_N=float(fine[-1]),
                                  max_force_difference_N=float(max(abs(forces-fine[::2]))),
                                  max_nodal_difference_mm=float(1000*max_err)))
    Path(__file__).with_name('dynamic_grasp_results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
