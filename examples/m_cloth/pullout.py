"""Symmetric, force-controlled cotton pull-out coupon. No speed measurements."""

from pathlib import Path
import argparse
import sys
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.cloth.mesh import grid_sheet
from src.cloth.mj_model import model_from_mesh
from src.cloth.mj_reference import (
    BOX,
    ArmBody,
    ArmTerms,
    ClothMJPython,
    ContactSpec,
    Geom,
    MJOptions,
)
from src.cloth.params import ClothParams

OUT = Path(__file__).parent / "results" / "pullout"
DT = 0.001
NX, NY = 5, 9


def prolongation(free):
    """Bilinear coarse-to-fine interpolation, respecting the driven edge; inject jaw DOFs."""

    def interpolate(n):
        fine = np.arange(n)
        coarse = fine[::2]
        return np.maximum(0, 1 - np.abs(fine[:, None] - coarse) / 2)

    p = np.kron(interpolate(NX), interpolate(NY))
    coarse_free = free.reshape(NX, NY)[::2, ::2].ravel()
    return sparse.block_diag(
        (np.kron(p[free][:, coarse_free], np.eye(3)), np.eye(2))
    ).toarray()


class TwoGrid:
    """GPU PCG with additive two-grid preconditioning; no fine or coarse matrix factorization."""

    def __init__(self, matrix, p):
        import torch

        self.a = torch.as_tensor(
            matrix.toarray() if sparse.issparse(matrix) else matrix,
            dtype=torch.float64,
            device=p.device,
        )
        self.di = self.a.diag().reciprocal()
        ac = p.T @ self.a @ p
        scale = ac.diag().rsqrt()
        ac = scale[:, None] * ac * scale
        # Symmetric positive polynomial approximate inverse, using a spectral upper bound.
        eye = torch.eye(len(ac), device=p.device, dtype=p.dtype)
        omega = 1 / ac.abs().sum(1).max()
        iteration = eye - omega * ac
        inverse = omega * eye
        # Each doubling accumulates the next terms of the damped Jacobi polynomial.
        for _ in range(6):
            inverse = inverse + iteration @ inverse
            iteration = iteration @ iteration
        ps = p * scale
        self.pc = ps @ inverse @ ps.T
        self.pc.diagonal().add_(self.di)

    def solve(self, rhs):
        return self.solve_device(rhs).cpu().numpy()

    def solve_device(self, rhs):
        import torch

        b = torch.as_tensor(rhs, dtype=torch.float64, device=self.a.device)
        x = torch.zeros_like(b)
        r = b.clone()
        tol = 2e-11 * float(b.norm()) + 1e-15
        if float(r.norm()) <= tol:
            return x
        z = self.pc @ r
        d = z.clone()
        rz = r @ z
        for i in range(5 * len(b)):
            ad = self.a @ d
            alpha = rz / (d @ ad)
            x += alpha * d
            r -= alpha * ad
            if i % 5 == 4 and float(r.norm()) <= tol:
                if float((b - self.a @ x).norm()) <= 5 * tol:
                    return x
                r = b - self.a @ x
                z = self.pc @ r
                d = z.clone()
                rz = r @ z
                continue
            z = self.pc @ r
            next_rz = r @ z
            d = z + (next_rz / rz) * d
            rz = next_rz
        raise ArithmeticError("GPU linear residual above tolerance")


def cone_update(gap, resistance, friction):
    """Regularized Coulomb cone minimizer, force and negative force derivative per contact."""
    import torch

    normal, tangent = gap[:, 0], gap[:, 1:]
    rn, rt = resistance[:, 0], resistance[:, 1]
    mag = tangent.norm(dim=1)
    unit = tangent / mag.clamp_min(1e-30)[:, None]
    unconstrained = -gap / resistance
    stick = unconstrained[:, 1:].norm(dim=1) <= friction * unconstrained[:, 0]
    stiffness = 1 / (rn + friction.square() * rt)
    fn = ((friction * mag - normal) * stiffness).clamp_min(0)
    direction = torch.cat(
        (torch.ones_like(fn[:, None]), -friction[:, None] * unit), dim=1
    )
    force = torch.where(stick[:, None], unconstrained, fn[:, None] * direction)
    hessian = (
        (stiffness * (fn > 0))[:, None, None]
        * direction[:, :, None]
        * direction[:, None, :]
    )
    lateral = torch.eye(2, device=gap.device) - unit[:, :, None] * unit[:, None, :]
    hessian[:, 1:, 1:] += (friction * fn / mag.clamp_min(1e-30))[
        :, None, None
    ] * lateral
    hessian = torch.where(
        stick[:, None, None], torch.diag_embed(1 / resistance), hessian
    )
    return force, hessian


class ContactGPU(ClothMJPython):
    """Proximal augmented-Lagrangian force updates with a two-grid GPU primal solve."""

    def set_grid(self):
        import torch

        self.p = torch.as_tensor(
            prolongation(self.free), device="cuda", dtype=torch.float64
        )

    def linear_solver(self, matrix):
        return TwoGrid(matrix, self.p)

    def solve(self, Mhat, rhs, J, aref, D, a0):
        import torch

        def tensor(v):
            return torch.as_tensor(v, dtype=torch.float64, device=self.p.device)

        if not len(D):
            return a0, 0, dict(cost=0.0, gradient=0.0)
        if len(D) != 3 * len(self._groups):
            raise ValueError("Coupon expects three rows per elliptic contact")
        m, rhs, jac = tensor(Mhat.toarray()), tensor(rhs), tensor(J.toarray())
        jac3 = jac.reshape(-1, 3, len(rhs))
        target, r = tensor(aref).reshape(-1, 3), 1 / tensor(D).reshape(-1, 3)
        mu = tensor([fr for _, _, fr in self._groups])
        a = tensor(a0).clone()
        previous = torch.zeros_like(r)
        # Dual proximal penalty in units of the physical regularization.
        penalty = 0.1 * r
        for outer in range(25):
            reg = r + penalty

            def evaluate(x):
                gap = (jac @ x).reshape(-1, 3) - target - penalty * previous
                f, h = cone_update(gap, reg, mu)
                cost = 0.5 * x @ (m @ x) - rhs @ x + 0.5 * (reg * f.square()).sum()
                grad = m @ x - rhs - jac.T @ f.flatten()
                return cost, grad, f, h

            for _ in range(40):
                cost, grad, f, h = evaluate(a)
                if float(grad.abs().max()) < 1e-7:
                    break
                tangent = m + jac.T @ (h @ jac3).reshape_as(jac)
                d = TwoGrid(tangent, self.p).solve_device(-grad)
                for halves in range(25):
                    z = a + (0.5**halves) * d
                    cz, gz, _, _ = evaluate(z)
                    if cz < cost or gz.norm() < 0.5 * grad.norm():
                        a = z
                        break
                else:
                    raise ArithmeticError("GPU contact line search stalled")
            else:
                raise ArithmeticError("GPU contact inner iteration limit")
            physical, _ = cone_update((jac @ a).reshape(-1, 3) - target, r, mu)
            equilibrium = m @ a - rhs - jac.T @ physical.flatten()
            if (
                float(equilibrium.abs().max()) < 2e-6
                and float((physical - f).abs().max()) < 1e-6
            ):
                return (
                    a.cpu().numpy(),
                    outer + 1,
                    dict(cost=float(cost), gradient=float(equilibrium.norm())),
                )
            previous = f
        raise ArithmeticError("GPU contact multipliers did not converge")


def run(backend, *, timings=None, output=None):
    mesh = grid_sheet(
        0.020, 0.040, NX, NY, origin=(-0.010, 0, 0.005), axes=[[1, 0], [0, 0], [0, -1]]
    )
    model = model_from_mesh(mesh, ClothParams(), radius=0.0005)
    spec = ContactSpec(friction=0.5, solref=(0.0002, 1), priority=1)
    pads = [
        Geom(
            BOX,
            (0.012, 0.002, 0.006),
            np.array([0.0, sign * 0.00251, 0.0]),
            np.eye(3),
            spec,
            body=name,
        )
        for sign, name in zip((-1, 1), "LR")
    ]
    end = np.isclose(mesh.uv[:, 1], 0.040)
    marker = np.isclose(mesh.uv[:, 1], 0.005)
    opt = MJOptions(
        timestep=DT,
        gravity=(0, 0, 0),
        cone="elliptic",
        impratio=10.0,
        refsafe=False,
        iterations=100,
    )
    mass = np.full(2, 0.05)
    solver = ContactGPU if backend == "gpu" else ClothMJPython
    e = solver(
        model,
        pads,
        opt,
        ContactSpec(friction=0.5),
        False,
        pinned=np.flatnonzero(end),
        arm_inertia_diag=mass,
    )
    if backend == "gpu":
        e.set_grid()
    vel = np.zeros(2)
    log = []
    if timings is not None:
        from time import perf_counter
        if backend == "gpu":
            import torch
            torch.cuda.synchronize()
        physics_seconds = 0.0
        start = perf_counter()
    for k in range(320):
        clamp = 30 * min(1.0, (k + 1) / 40)
        bodies = {}
        for j, pad in enumerate(pads):
            jac = np.zeros((3, 2))
            jac[1, j] = 1.0
            bodies[pad.body] = ArmBody(
                pad.pos.copy(), jac, np.zeros_like(jac), 1 / mass[j]
            )
        arm = ArmTerms(np.diag(mass), clamp * np.array([1.0, -1.0]), vel.copy(), bodies)
        # Smooth ramp to a prescribed end velocity. End nodes are kinematic.
        speed = 0.060 * np.clip((k - 79) / 20, 0, 1)
        e.v[end, 2] = -speed
        old_x, old_v = e.x.copy(), e.v.copy()
        if timings is not None:
            before_step = perf_counter()
        info = e.step(arm=arm)
        if timings is not None:
            physics_seconds += perf_counter() - before_step
        if not info.converged:
            raise ArithmeticError(f"Newton limit at step {k}")
        # Driven-edge reaction from the unreduced cloth momentum balance.
        matrix, rhs = e.smooth(old_x, old_v, DT)
        acceleration = (e.v - old_v).ravel() / DT
        J, _, _, _ = e.rows(old_x, old_v, e.contacts, DT, arm)
        edge_res = matrix @ acceleration - rhs - (J.T @ e.efc_force)[: 3 * e.n]
        pull = -edge_res.reshape(-1, 3)[end, 2].sum()
        vel += DT * info.a_arm
        for j, pad in enumerate(pads):
            pad.pos[1] += DT * vel[j]
        f = np.array(info.geom_force)
        mark = np.mean(mesh.X[marker, 2] - e.x[marker, 2])
        end_mm = 1000 * np.mean(mesh.X[end, 2] - e.x[end, 2])
        # Fraction of compressive contact load carried by points on the friction-cone boundary.
        triplets = e.efc_force.reshape(-1, 3)
        fn = triplets[:, 0]
        tangent = np.linalg.norm(triplets[:, 1:], axis=1)
        at_limit = (fn > 1e-8) & (tangent >= (0.5 - 1e-7) * fn)
        fraction = fn[at_limit].sum() / fn.sum() if fn.sum() > 1e-8 else 0.0
        log.append(
            [
                (k + 1) * DT,
                clamp,
                -f[0, 1],
                f[1, 1],
                pull,
                -f[:, 2].sum(),
                end_mm,
                1000 * mark,
                fraction,
            ]
        )
        if k > 80 and mark > 0.0045:
            break
    if timings is not None:
        if backend == "gpu":
            torch.cuda.synchronize()
        timings.update(steps=len(log), simulated_s=len(log)*DT, loop_s=perf_counter()-start, physics_s=physics_seconds)
    output = OUT if output is None else output
    output.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        output / f"{backend}.csv",
        log,
        delimiter=",",
        header="time_s,command_per_pad_N,left_N,right_N,pull_N,pad_shear_N,end_mm,marker_mm,sliding_load_fraction",
        comments="",
    )
    print(backend, log[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["cpu", "gpu"])
    run(parser.parse_args().backend)
