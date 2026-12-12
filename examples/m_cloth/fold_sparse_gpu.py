"""Sparse geometric multigrid PCG and coupled friction-cone iterations for the full handkerchief."""

import numpy as np
from scipy import sparse
import torch
from pullout import ContactGPU, TwoGrid, cone_update


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cuda")


def csr(a):
    a = a.tocsr()
    a.sum_duplicates()
    return torch.sparse_csr_tensor(
        torch.as_tensor(a.indptr, device="cuda"),
        torch.as_tensor(a.indices, device="cuda"),
        tensor(a.data),
        size=a.shape,
        device="cuda",
    )


def interpolation(n):
    ids = np.unique(np.r_[np.arange(0, n, 2), n - 1])
    u = np.arange(n)
    dense = np.stack([np.interp(u, ids, col) for col in np.eye(len(ids))], axis=1)
    return sparse.csr_matrix(dense)


class SparseGrid(TwoGrid):
    def __init__(self, a, transfers):
        self.a = csr(a)
        self.levels = []
        matrices = [a]
        for p in transfers:
            matrices.append((p.T @ matrices[-1] @ p).tocsr())
        for i, h in enumerate(matrices):
            diagonal = h.diagonal()
            scale = 1 / np.sqrt(diagonal)
            bound = np.max(scale * (abs(h) @ scale))
            omega = tensor((1.6 / bound) / diagonal)
            dev = self.a if i == 0 else csr(h)
            self.levels.append(
                (
                    dev,
                    omega,
                    csr(transfers[i]) if i < len(transfers) else None,
                    csr(transfers[i].T) if i < len(transfers) else None,
                )
            )
        # Only the 2 x 2 coarse cloth grid and robot coordinates use a dense polynomial.
        h = tensor(matrices[-1].toarray())
        scale = h.diag().rsqrt()
        normalized = scale[:, None] * h * scale
        eye = torch.eye(len(h), device="cuda", dtype=h.dtype)
        damp = 1 / normalized.abs().sum(1).max()
        prop = eye - damp * normalized
        inv = damp * eye
        for _ in range(10):
            inv = inv + prop @ inv
            prop = prop @ prop
        self.bottom = scale[:, None] * inv * scale
        self.pc = self

    def __matmul__(self, r):
        # Symmetric V cycle with one weighted Jacobi pre- and post-smoothing sweep.
        def cycle(i, b):
            a, w, p, pt = self.levels[i]
            if p is None:
                return self.bottom @ b
            z = w * b
            z = z + p @ cycle(i + 1, pt @ (b - a @ z))
            return z + w * (b - a @ z)

        return cycle(0, r)


class FoldGPU(ContactGPU):
    def set_levels(self, n, arm_dofs):
        self.transfers = []
        while n > 2:
            u = interpolation(n)
            self.transfers.append(
                sparse.block_diag(
                    (
                        sparse.kron(sparse.kron(u, u), sparse.eye(3)),
                        sparse.eye(arm_dofs),
                    ),
                    format="csr",
                )
            )
            n = u.shape[1]

    def linear_solver(self, a):
        return SparseGrid(a, self.transfers)

    def solve(self, Mhat, rhs, J, aref, D, a0):
        if not len(D):
            return a0, 0, dict(cost=0.0, gradient=0.0)
        if len(D) != 3 * len(self._groups):
            raise ValueError("expected elliptic three-row contacts")
        m, j, jt = csr(Mhat), csr(J), csr(J.T)
        target, r = tensor(aref).reshape(-1, 3), tensor(1 / D).reshape(-1, 3)
        mu = tensor([g[2] for g in self._groups])
        b = tensor(rhs)
        a = tensor(a0).clone()
        previous = torch.zeros_like(r)
        penalty = 0.1 * r
        reg = r + penalty
        ptr = np.arange(len(mu) + 1, dtype=np.int32)

        def evaluate(x):
            gap = (j @ x).reshape(-1, 3) - target - penalty * previous
            f, h = cone_update(gap, reg, mu)
            mx = m @ x
            return (
                0.5 * x @ mx - b @ x + 0.5 * (reg * f.square()).sum(),
                mx - b - jt @ f.flatten(),
                f,
                h,
            )

        for outer in range(25):
            for _ in range(40):
                cost, grad, f, h = evaluate(a)
                if float(grad.abs().max()) < 1e-7:
                    break
                ch = sparse.bsr_matrix(
                    (h.cpu().numpy(), ptr[:-1], ptr), shape=(len(D), len(D))
                )
                tangent = Mhat + J.T @ (ch @ J)
                d = self.linear_solver(tangent).solve_device(-grad)
                for k in range(25):
                    z = a + (0.5**k) * d
                    cz, gz, _, _ = evaluate(z)
                    if cz < cost or gz.norm() < 0.5 * grad.norm():
                        a = z
                        break
                else:
                    raise ArithmeticError("GPU contact line search stalled")
            else:
                raise ArithmeticError("GPU contact inner iteration limit")
            physical, _ = cone_update((j @ a).reshape(-1, 3) - target, r, mu)
            equilibrium = m @ a - b - jt @ physical.flatten()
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
        raise ArithmeticError("GPU contact multiplier limit")
