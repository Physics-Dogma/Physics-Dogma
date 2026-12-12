"""Two-stage Bathe integrator on the unmodified can mesh and J2 shell law.
The stage solve uses an elastic modified-Newton tangent and penalty contact.
--screen-seconds stops slower candidates after recording actual solve time.
"""

import argparse
from dataclasses import replace
import json
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from dent_method_bench import DEST, scene
from src.shell.linear import assemble, element_matrices
from src.shell.reference import body_sdf, tri_closest
from src.shell.rom import ElementBlock


class ImplicitCan:
    def __init__(self, gpu_linear=False):
        self.gpu_linear = gpu_linear
        self._direct = None
        self._direct_pattern = None
        w, dirs, self.t, self.travel = scene()
        self.world = w
        self.dirs = dirs
        self.engine = w.eng
        self.m = m = w.m
        self.body0 = w.eng.body_positions().copy()
        self.rot = w._R
        assert np.all(m.free_v == 1) and np.all(m.free_w == 1)
        self.mass = np.repeat(np.column_stack([m.mass, m.inertia]), 3, axis=1)
        self.dof = (6 * np.arange(m.n_nodes)[:, None] + np.arange(3)).astype(np.int32)
        self.quads = m.quads
        self.tri = w.eng.tri.numpy().reshape(-1, 3)
        geo = {
            k: getattr(m, k)
            for k in ("quads", "thick", "mat", "matE", "matNu", "tab", "dep", "xi", "wi", "nip", "kappa_s")
        }
        geo["eps"] = (m.eps_t, m.eps_w, m.eps_r)
        self.block = ElementBlock(geo, x0=m.x0)
        self.geo = geo
        # A constant positive elastic tangent is used only in the linear solver;
        # return mapping is active in every physical residual evaluation.
        ke = element_matrices(replace(m, tab=np.full_like(m.tab, 1.0e26)), drill=0.0)
        self.K = assemble(m, ke).tocsc()
        self.body_k = 1.0e5  # N/m per node, also used for the modal hand penalty
        self.scale = np.tile([1.0, 1.0, 1.0, 1.0e3, 1.0e3, 1.0e3], (m.n_nodes, 1))

    def forces(self, y, yold, vel, t, commit=False, coef=None):
        m = self.m
        x = m.x0 + y[:, :3]
        inc = y - yold
        f, mom = self.block.step(x, inc[:, :3], inc[:, 3:], 1.0, commit=commit)
        g = np.column_stack([m.ext_f, m.ext_m]) - m.damping * self.mass * vel
        corners = self.quads.ravel()
        for k in range(3):
            g[:, k] -= np.bincount(corners, f[:, :, k].ravel(), minlength=len(x))
            g[:, k + 3] -= np.bincount(corners, mom[:, :, k].ravel(), minlength=len(x))
        u = np.interp(t, np.r_[0.0, self.t], np.r_[0.0, self.travel])
        j = np.searchsorted(self.t, t)
        j = min(j, len(self.t) - 1)
        h = self.t[j] - (self.t[j - 1] if j else 0.0)
        speed = (self.travel[j] - (self.travel[j - 1] if j else 0.0)) / h
        centers = self.body0.copy()
        centers[: len(self.dirs)] += self.dirs * u
        reaction = np.zeros((len(m.bodies), 3))
        contacts = []

        def apply(gap, normal, body_v, mu):
            ids = np.where(gap < 0)[0]
            n = normal[ids]
            load = -self.body_k * gap[ids]
            f = load[:, None] * n
            if mu:
                relative_v = vel[ids, :3] - body_v
                vt = relative_v - n * np.sum(relative_v * n, axis=1)[:, None]
                mag = np.linalg.norm(vt, axis=1)
                alpha = np.tanh(mag / m.contact_vreg) / np.maximum(mag, 1.0e-30)
                alpha = np.where(mag < 1e-10, 1 / m.contact_vreg, alpha)
                f -= (load * mu * alpha)[:, None] * vt
            g[ids, :3] += f
            if coef is not None:
                nn = n[:, :, None] * n[:, None, :]
                jac = self.body_k * nn
                if mu:
                    uv = vt / np.maximum(mag, 1e-30)[:, None]
                    slope = (1.0 - np.tanh(mag / m.contact_vreg) ** 2) / m.contact_vreg
                    deriv = (np.eye(3) - nn) * alpha[:, None, None] + (slope - alpha)[:, None, None] * uv[
                        :, :, None
                    ] * uv[:, None, :]
                    jac += mu * (load / coef)[:, None, None] * deriv
                    jac -= self.body_k * mu * (alpha[:, None] * vt)[:, :, None] * n[:, None, :]
                contacts.append((ids, jac))
            return -f.sum(0)

        for p in m.planes:
            gap = (x - p.point) @ p.normal - 0.5 * m.node_thick
            apply(gap, np.broadcast_to(p.normal, x.shape), p.velocity, p.friction)
        for b, body in enumerate(m.bodies):
            gap, n = body_sdf(x, centers[b], self.rot[b], body.half, body.radius)
            bv = self.dirs[b] * speed if b < len(self.dirs) else np.zeros(3)
            reaction[b] = apply(gap - 0.5 * m.node_thick, n, bv, body.friction)
        self.engine.x.assign(x.astype("f"))
        self.engine._rebuild()
        n = int(self.engine.pcnt.numpy()[0])
        if n > self.engine.cap:
            raise ArithmeticError("self-contact pair buffer overflow")
        if n:
            ni = self.engine.pnode.numpy()[:n]
            it = self.engine.ptri.numpy()[:n]
            tri = self.tri[it]
            a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
            wt = tri_closest(x[ni], a, b, c)
            sep = x[ni] - np.einsum("pq,pqc->pc", wt, x[tri])
            dist = np.linalg.norm(sep, axis=1)
            pen = 0.5 * (m.node_thick[ni] + m.thick[it % m.n_elem]) - dist
            ok = (pen > 0) & (dist > 1e-14)
            ni, tri, wt = ni[ok], tri[ok], wt[ok]
            nh = sep[ok] / dist[ok, None]
            mr = 1.0 / (1.0 / m.mass[ni] + (wt**2 / m.mass[tri]).sum(1))
            fn = m.contact_alpha * mr / m.dt**2 * pen[ok]
            fc = fn[:, None] * nh
            if m.contact_friction:
                vr = vel[ni, :3] - np.einsum("pq,pqc->pc", wt, vel[tri, :3])
                vt = vr - nh * (vr * nh).sum(1)[:, None]
                mag = np.linalg.norm(vt, axis=1)
                alpha = np.tanh(mag / m.contact_vreg) / np.maximum(mag, 1.0e-30)
                fc -= (fn * m.contact_friction * alpha)[:, None] * vt
            np.add.at(g, ni, np.pad(fc, ((0, 0), (0, 3))))
            for k in range(3):
                np.add.at(g, tri[:, k], np.pad(-wt[:, k, None] * fc, ((0, 0), (0, 3))))
        force = -0.5 * ((reaction[0] + reaction[1]) @ self.dirs[0] + (reaction[2] + reaction[3]) @ self.dirs[2])
        return g, contacts, force

    def close(self):
        if self._direct is not None:
            self._direct.free()
            self._direct = None
            self._direct_pattern = None

    def _factor_gpu(self, matrix, rhs):
        from nvmath.sparse.advanced import DirectSolver

        csr = matrix.tocsr()
        csr.sort_indices()
        prev = self._direct_pattern
        same = (prev is not None and csr.shape == prev.shape
                and np.array_equal(csr.indptr, prev.indptr)
                and np.array_equal(csr.indices, prev.indices))
        try:
            if same:
                self._direct.reset_operands(a=csr, b=rhs)
            else:
                self.close()
                self._direct = DirectSolver(csr, rhs)
                self._direct.plan()
            self._direct_pattern = csr
            self._direct.factorize()
        except Exception:
            self.close()
            raise
        return self._direct

    def stage(self, end, coef, predict_y, predict_v, yold):
        y = predict_y + coef * predict_v
        lu = None
        v = (y - predict_y) / coef
        f, contact, force = self.forces(y, yold, v, end, coef=coef)
        for it in range(20):
            res = self.mass * (v - predict_v) / coef - f
            err = float(np.linalg.norm(self.scale * res))
            tol = 2.0e-4 + 2.0e-4 * np.linalg.norm(self.scale * f)
            if err <= tol:
                # The accepted configuration already has its contact forces. Only
                # the constitutive history must be committed at convergence.
                inc = y - yold
                self.block.step(self.m.x0 + y[:, :3], inc[:, :3], inc[:, 3:], 1.0, commit=True)
                return y, v, (v - predict_v) / coef, force, it + 1
            if lu is None or it % 5 == 0:
                cs = [(ids, n) for ids, n in contact if len(ids)]
                K = self.K + sparse.diags(self.mass.ravel() / coef**2, format="csc")
                if cs:
                    ids = np.concatenate([a for a, _ in cs])
                    kc = np.concatenate([a for _, a in cs])
                    idx = self.dof[ids]
                    rr = np.broadcast_to(idx[:, :, None], (len(ids), 3, 3))
                    cc = np.broadcast_to(idx[:, None, :], (len(ids), 3, 3))
                    K += sparse.coo_matrix((kc.ravel(), (rr.ravel(), cc.ravel())), shape=K.shape).tocsc()
                if self.gpu_linear:
                    lu = self._factor_gpu(K, -res.ravel())
                else:
                    lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
            if self.gpu_linear:
                lu.reset_operands(b=-res.ravel())
                dy = lu.solve().reshape(y.shape)
            else:
                dy = lu.solve(-res.ravel()).reshape(y.shape)
            # The accepted trial supplies the next iteration's residual.
            # Build contact tangents only when the factorization will be refreshed.
            next_coef = coef if (it + 1) % 5 == 0 else None
            for power in range(9):
                z = y + dy / 2**power
                vz = (z - predict_y) / coef
                fz, trial_contact, trial_force = self.forces(z, yold, vz, end, coef=next_coef)
                if np.linalg.norm(self.scale * (self.mass * (vz - predict_v) / coef - fz)) < err:
                    y, v = z, vz
                    f, contact, force = fz, trial_contact, trial_force
                    break
            else:
                raise ArithmeticError("stage line search stalled")
        raise ArithmeticError("stage residual exceeded tolerance")


def study(nominal, screen, gpu_linear=False):
    prep = time.perf_counter()
    sim = ImplicitCan(gpu_linear)
    setup = time.perf_counter() - prep
    start = time.perf_counter()
    y = np.zeros_like(sim.mass)
    v = y.copy()
    f, _, _ = sim.forces(y, y, v, 0.0)
    a = f / sim.mass
    t = 0.0
    dt0 = sim.t[-1] / nominal
    dt = dt0
    hist = []
    failures = []
    status = "complete"
    while t < sim.t[-1] - 1e-12:
        h = min(dt, sim.t[-1] - t)
        state = sim.block.get_state()
        try:
            yh, vh, ah, fh, i = sim.stage(t + h / 2, h / 4, y + h * v / 4, v + h * a / 4, y)
            yn, vn, an, fn, j = sim.stage(t + h, h / 3, (4 * yh - y) / 3, (4 * vh - v) / 3, yh)
        except ArithmeticError as ex:
            sim.block.set_state(**state)
            failures.append(dict(t=t, h=h, reason=str(ex)))
            dt = h / 2
            if dt < dt0 / 4096:
                status = "nonconvergence"
                break
        else:
            y, v, a = yn, vn, an
            t += h
            hist.append([t, np.interp(t, sim.t, sim.travel), fn, i + j])
            print("accepted", hist[-1], flush=True)
            dt = min(dt0, dt * 1.25)
        if screen is not None and time.perf_counter() - start >= screen:
            status = "slower_than_completed_replays"
            break
    elapsed = time.perf_counter() - start
    sim.close()
    folder = DEST / ("implicit_cudss" if gpu_linear else "implicit_bathe")
    folder.mkdir(exist_ok=True)
    res = dict(
        method=folder.name,
        status=status,
        elapsed_s=elapsed,
        setup_s=setup,
        accepted_steps=len(hist),
        target_steps=nominal,
        last_shell_time_s=t,
        full_shell_time_s=sim.t[-1],
        failed_attempts=failures,
        last_force_N=hist[-1][2] if hist else None,
    )
    np.savez_compressed(folder / "partial.npz", accepted=np.array(hist), displacement=y[:, :3])
    (folder / "summary.json").write_text(json.dumps(res, indent=2))
    print(res, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=450)
    p.add_argument("--screen-seconds", type=float)
    p.add_argument("--gpu-linear", action="store_true")
    args = p.parse_args()
    study(args.steps, args.screen_seconds, args.gpu_linear)
