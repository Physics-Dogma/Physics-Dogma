"""First-touch hold and displacement increment on the full can. Compare equilibrium solvers."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse.linalg import gmres, LinearOperator

from dent_bathe import ImplicitCan
from dent_contact_minute import CONTACT, OUT, TIMES


def numerical_tangent(sim, z, old, evaluate):
    # Each element has independent committed history. Number its corners locally
    # so the same finite-difference column can be evaluated in every element at once.
    b = copy.copy(sim.block)
    q = sim.m.quads
    b.quads = np.arange(q.size).reshape(q.shape)
    ze = z[q].reshape(-1, 6).copy()
    olde = old[q].reshape(-1, 6)
    x0 = sim.m.x0[q].reshape(-1, 3)

    def internal(state):
        inc = state - olde
        f, m = b.step(x0 + state[:, :3], inc[:, :3], inc[:, 3:], 1., commit=False)
        return np.concatenate((f, m), axis=2).reshape(len(q), 24)

    ke = np.empty((len(q), 24, 24))
    base = internal(ze)
    for j in range(24):
        perturbed = ze.copy()
        eps = 1.e-10 if j % 6 < 3 else 1.e-7
        perturbed[j // 6::4, j % 6] += eps
        ke[:, :, j] = (internal(perturbed) - base) / eps
    dof = (6*q[:, :, None] + np.arange(6)).reshape(len(q), 24)
    size = z.size
    shell = sparse.coo_matrix((ke.ravel(), (np.broadcast_to(dof[:, :, None], ke.shape).ravel(),
                                            np.broadcast_to(dof[:, None, :], ke.shape).ravel())),
                              shape=(size, size)).tocsr()
    del ke
    # Reuse the complete contact law, including changing normals, friction and
    # self-contact. The broad-phase skin includes neighbors of the perturbed state.
    class NoShell:
        def step(self, *args, **kwargs):
            return zeros, zeros

    zeros = np.zeros((len(q), 4, 3))
    orig = sim.block
    sim.block = NoShell()
    try:
        def external(x):
            trial = z.copy()
            trial[:, :3] = x.reshape(-1, 3)
            return evaluate(trial)[0][:, :3].ravel()
        x = z[:, :3].ravel()
        f0 = external(x)
        e = sim.engine
        count = int(e.pcnt.numpy()[0])
        neighbors = sparse.eye(len(z), format="csr")
        if count:
            group = np.column_stack((e.pnode.numpy()[:count], sim.tri[e.ptri.numpy()[:count]]))
            rows = np.repeat(group, 4, axis=1).ravel()
            cols = np.tile(group, (1, 4)).ravel()
            neighbors += sparse.coo_matrix((np.ones(len(cols)), (rows, cols)), shape=neighbors.shape).tocsr()
        pattern = sparse.kron(neighbors, np.ones((3, 3)), format="csr")
        contact = approx_derivative(external, x, method="2-point", abs_step=1.e-10,
                                    f0=f0, sparsity=pattern).tocoo()
        indices = np.arange(size).reshape(-1, 6)[:, :3].ravel()
        return shell - sparse.coo_matrix((contact.data, (indices[contact.row], indices[contact.col])),
                                         shape=shell.shape).tocsr()
    finally:
        sim.block = orig


def solve(sim, method, old, target, h, budget):
    z = old.copy()
    sc = sim.scale.ravel()
    diag = np.maximum(np.abs(sim.K.diagonal()), 1.)*1.e-7
    reg = sparse.diags(diag, format="csr")
    scales = np.tile([1., 1., 1., .001, .001, .001], len(z))
    count = 0
    def evaluate(trial, jac=False):
        nonlocal count
        count += 1
        return sim.forces(trial, old, (trial-old)/h, target, coef=h if jac else None)
    t0 = time.perf_counter()
    history = []
    m = v = 0.
    for it in range(1000):
        f, blocks, load = evaluate(z, True)
        raw = f.ravel()
        residual = np.linalg.norm(sc*raw)
        tol = .0002*(1+abs(load))
        row = dict(it=it, residual=residual, tol=tol, reaction=float(load),
                   seconds=time.perf_counter()-t0, evaluations=count)
        history.append(row)
        if residual <= tol:
            return z, history, "converged"
        if row["seconds"] >= budget:
            return z, history, "time_limit"
        if method in ("tangent", "adam"):
            K = numerical_tangent(sim, z, old, evaluate)
        else:
            K = sim.K.copy()
            for ids, jac in blocks:
                ix = sim.dof[ids]
                rr, cc = np.broadcast_arrays(ix[:, :, None], ix[:, None, :])
                K += sparse.coo_matrix((jac.ravel(), (rr.ravel(), cc.ravel())), shape=K.shape).tocsc()
        if method == "adam":
            # Adam on 0.5 ||S f||^2 in diagonally rescaled coordinates.
            # Use the column norms at the first iterate for a fixed change of variables.
            if it == 0:
                norms = np.sqrt(np.asarray(K.power(2).T @ (sc**2)).ravel())
                unit = 1./np.maximum(norms, 1.)
                rate = residual / np.sqrt(len(sc))
            g = -unit*(K.T @ (sc**2*raw))
            if it == 0:
                direction = unit*g
                eps = 1.e-10 / np.max(np.abs(scales*direction))
                vals = [np.linalg.norm(sc*evaluate(z+sign*eps*direction.reshape(z.shape))[0].ravel())**2/2
                        for sign in (1., -1.)]
                actual = (vals[0]-vals[1])/(2*eps)
                predicted = np.dot(g, g)
                row["adam_gradient_check_rel"] = abs(actual-predicted)/max(abs(actual),1.e-30)
            m = .9*m + .1*g
            v = .999*v + .001*g*g
            d = -rate*unit*(m/(1-.9**(it+1)))/(np.sqrt(v/(1-.999**(it+1)))+1e-14)
        else:
            lu = sim._factor_gpu(K+reg, raw)
            def precondition(b):
                lu.reset_operands(b=np.ascontiguousarray(b))
                return lu.solve().ravel().copy()
            if method == "jfnk":
                def action(b):
                    step = precondition(b/sc)
                    length = np.max(np.abs(scales*step))
                    if length == 0.: return np.zeros_like(b)
                    eps = 3.e-10 / length
                    trial = z + (eps*step).reshape(z.shape)
                    return sc*((raw-evaluate(trial)[0].ravel())/eps + diag*step)
                operator = LinearOperator(K.shape, matvec=action, dtype=float)
                sol, info = gmres(operator, sc*raw, rtol=.03, atol=0., restart=16, maxiter=2)
                row["gmres_info"] = int(info)
                d = precondition(sol/sc)
            else:
                d = lu.solve().ravel().copy()
        for power in range(16):
            alpha = 2.**(-power)
            trial = z+alpha*d.reshape(z.shape)
            if np.linalg.norm(sc*evaluate(trial)[0].ravel()) < residual:
                z = trial
                row["step_fraction"] = alpha
                break
        else:
            return z, history, "line_search_stalled"
    return z, history, "iteration_limit"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("modified", "jfnk", "tangent", "adam"))
    p.add_argument("output", type=Path)
    p.add_argument("--seconds", type=float, default=90.)
    args = p.parse_args()
    sim = ImplicitCan(True)
    report = []
    try:
        with np.load(OUT/"touch.npz") as s:
            y = s["y"].astype(float)
            sim.block.set_state(**{k:s[k].reshape(a.shape) for k,a in sim.block.get_state().items()})
        sim.m.damping = 0.
        t = TIMES[CONTACT]
        travel = sim.travel.copy()
        for phase in ("hold", "advance_0.1mm"):
            h = .0002
            sim.travel = np.full_like(travel, np.interp(t,sim.t,travel)) if phase=="hold" else travel
            end = t if phase=="hold" else t+h
            begin = time.perf_counter()
            z, trace, status = solve(sim, args.method, y, end, h, args.seconds)
            report.append(dict(phase=phase,status=status,wall_s=time.perf_counter()-begin,trace=trace))
            args.output.write_text(json.dumps(report,indent=2))
            print(phase,status,trace[-1],flush=True)
            if status != "converged": break
            inc=z-y
            sim.block.step(sim.m.x0+z[:,:3],inc[:,:3],inc[:,3:],1.,commit=True)
            y=z
    finally:
        sim.close()

if __name__=="__main__":
    main()
