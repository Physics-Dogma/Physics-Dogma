"""Passive scalar carried by the free-surface LBM flow (a second liquid that mixes: soju in beer).

The scalar is the concentration ``c`` in [0, 1] of the tracer liquid in the liquid and interface cells (0 elsewhere). It is advanced between engine calls
with the engine's velocity field (frozen over the interval, first-order splitting):

* advection in the advective form ``c_new = c - sum_faces v_out (c_face - c)`` with the face velocity ``v`` (mean of the two cells, in cells per
  sub-step, positive out of the cell) and ``c_face`` a MUSCL reconstruction with the minmod limiter. With the sub-steps chosen so that the Courant
  numbers of the six faces of a cell sum to less than 0.9 the update never leaves [0, 1] (it is also clipped). Faces are open only between two liquid cells
  (liquid or interface flag): the free surface and the walls (also the moving glass) are closed to the tracer. The advective form (rather than the
  conservative flux form) keeps ``c`` bounded where the weakly compressible flow has a divergence (a flux form let the tracer pile up to several times
  the cell volume in the first milliseconds of a fall and left it behind in the cells the surface left);
* turbulent diffusion ``D = (c_s dx)^2 |S| / Sc_t``: the Smagorinsky eddy viscosity of the flow over the turbulent Schmidt number (the molecular
  diffusion of ethanol in water, 1e-9 m^2/s, is negligible);
* a cell that becomes liquid takes the mean concentration of its liquid face neighbours that have one (three passes, so that a film of new cells, such
  as spray or a splash sheet, gets the concentration of the liquid it came from); a cell that stops being liquid forgets its concentration.

The tracer volume ``sum(phi c) dx^3`` is not conserved exactly by this: the engine moves liquid between cells by its own mass bookkeeping (interface
cells that fill or drain, the displacement pool that a moving wall feeds and that is spread over the free surface), which the advective update cannot
follow. After every call the sum is restored by one global correction at the free surface, the place where the engine spreads its pool: ``c`` of the
interface cells is raised by ``x (1 - c)`` (or lowered by ``x c``) with ``x`` chosen to restore the total. The relative size of what the correction had to
restore is recorded (:attr:`drift`); the tracer in droplets (which the engine moves as particles) is lost to the drift in the same way.

Two implementations of the same algorithm: :class:`NumpyScalar` (reference, float64, works with any engine backend through host copies of the fields) and
:class:`WarpScalar` (float32, reads the Warp engine's device arrays; kernels in ``scalar_warp.py``). They agree to float32 round-off
(``tests/test_soju_bomb.py``). The fields use the engine's padded layout ``(nz + 2, ny + 2, nx + 2)`` (the outer layer is wall).
"""

from __future__ import annotations

import numpy as np

LIVE = 3          # FLUID | INTERFACE flag bits
IFACE = 2
CFL_SUM = 0.9     # largest sum of the Courant numbers of the faces of a cell per sub-step


def _minmod(a, b):
    return np.where(a * b > 0.0, np.where(np.abs(a) < np.abs(b), a, b), 0.0)


class _Base:
    def _init_common(self, sim, cs, schmidt):
        self.sim = sim
        self.cs, self.sc = float(cs), float(schmidt)
        self.dx3 = sim.dx ** 3
        self.substeps = 0
        self.target = 0.0                    # tracer volume to keep [cells]
        self.drift: list[float] = []         # (target - sum(phi c)) / target before the correction, per call

    @property
    def total_volume(self) -> float:
        """Tracer volume sum(phi c) dx^3 [m^3] now."""
        return self._sum() * self.dx3

    @property
    def target_volume(self) -> float:
        return self.target * self.dx3


class NumpyScalar(_Base):
    """Reference implementation (float64) on host copies of the engine's fields."""

    def __init__(self, sim, cs: float = 0.15, schmidt: float = 0.7):
        self._init_common(sim, cs, schmidt)
        self.shape = (sim.shape[2] + 2, sim.shape[1] + 2, sim.shape[0] + 2)
        self.c = np.zeros(self.shape)
        self.prev = np.zeros(self.shape, bool)

    def _fields(self):
        s = self.sim._s
        return np.asarray(s.phi(), np.float64), np.asarray(s.flags()), np.asarray(s.u(), np.float64)

    def set_concentration(self, c) -> None:
        """Concentration field (nx, ny, nz) of the liquid now in the lattice; fixes the tracer volume to keep."""
        phi, fl, _ = self._fields()
        live = (fl & LIVE) != 0
        self.c[:] = 0.0
        self.c[1:-1, 1:-1, 1:-1] = np.asarray(c, np.float64).transpose(2, 1, 0)
        self.c *= live
        self.prev = live.copy()
        self.target = self._sum()

    def _sum(self):
        phi, fl, _ = self._fields()
        return float((phi * self.c)[(fl & LIVE) != 0].sum())

    def concentration(self) -> np.ndarray:
        return self.c[1:-1, 1:-1, 1:-1].transpose(2, 1, 0)

    def tracer_array(self) -> np.ndarray:
        """(nx, ny, nz) tracer volume per cell volume phi c."""
        phi, _, _ = self._fields()
        return (phi * self.c)[1:-1, 1:-1, 1:-1].transpose(2, 1, 0)

    def advance(self, n_steps: float) -> int:
        """Advance the tracer by ``n_steps`` lattice steps of the engine with the engine's present velocity; returns the number of sub-steps."""
        phi, fl, u = self._fields()
        live = (fl & LIVE) != 0
        c = self.c
        known = live & self.prev
        for _ in range(3):                                  # fill rule for the cells that became liquid
            new = live & ~known
            if not new.any():
                break
            s = np.zeros(c.shape)
            k = np.zeros(c.shape)
            for ax in range(3):
                for d in (1, -1):
                    ok = np.roll(known, d, axis=ax)
                    s += np.where(ok, np.roll(c, d, axis=ax), 0.0)
                    k += ok
            got = new & (k > 0)
            c = np.where(got, s / np.maximum(k, 1), c)
            known = known | got
        c = np.where(live & known, c, 0.0)
        uu = np.where(live[None], u, 0.0)
        umax = float(np.abs(uu).max())
        D = self._diffusivity(uu, live)
        dmax = float(D.max())
        m = max(1, int(np.ceil(umax * n_steps * 3.0 / CFL_SUM)), int(np.ceil(dmax * n_steps * 6.0 / 0.5)))
        dtau = n_steps / m
        for _ in range(m):
            c = self._substep(c, live, uu, D, dtau)
        # restore the tracer volume at the free surface
        w = phi * c
        S = float(w[live].sum())
        iface = (fl & IFACE) != 0
        D_ = self.target - S
        if D_ > 0:
            Wp = float((phi * (1.0 - c))[iface].sum())
            x = D_ / Wp if Wp > 1e-9 else 0.0
            c = np.where(iface, np.minimum(c + x * (1.0 - c), 1.0), c)
        else:
            Wm = float(w[iface].sum())
            x = D_ / Wm if Wm > 1e-9 else 0.0
            c = np.where(iface, np.maximum(c + x * c, 0.0), c)
        self.drift.append(D_ / self.target if self.target > 0 else 0.0)
        self.c = np.where(live, c, 0.0)
        self.prev = live
        self.substeps += m
        return m

    def _diffusivity(self, uu, live):
        g = [[np.gradient(uu[c], axis=ax) for ax in (2, 1, 0)] for c in range(3)]   # g[c][a] = d u_c / d x_a
        S2 = np.zeros(live.shape)
        for c in range(3):
            S2 += 2.0 * g[c][c] ** 2
            for a in range(c + 1, 3):
                S2 += (g[c][a] + g[a][c]) ** 2
        return np.where(live, self.cs ** 2 * np.sqrt(S2) / self.sc, 0.0)

    def _substep(self, c, live, uu, D, dtau):
        inc = np.zeros_like(c)
        for ax in range(3):          # array axis 0 = z, 1 = y, 2 = x; velocity component = 2 - ax
            comp = 2 - ax
            n = c.shape[ax]

            def sl(i0, i1):
                return tuple(slice(i0, i1) if k == ax else slice(None) for k in range(3))

            P, Q = sl(0, n - 1), sl(1, n)                 # faces between cell i (P) and i + 1 (Q)
            v = 0.5 * (uu[comp][P] + uu[comp][Q]) * dtau  # positive: from P to Q
            open_ = live[P] & live[Q]
            cP, cQ = c[P], c[Q]
            cm = np.zeros_like(cP)   # c of cell i - 1
            lm = np.zeros(cP.shape, bool)
            cp = np.zeros_like(cP)   # c of cell i + 2
            lp = np.zeros(cP.shape, bool)
            if n > 2:
                cm[sl(1, n - 1)] = c[sl(0, n - 2)]
                lm[sl(1, n - 1)] = live[sl(0, n - 2)]
                cp[sl(0, n - 2)] = c[sl(2, n)]
                lp[sl(0, n - 2)] = live[sl(2, n)]
            pos = v > 0.0
            c_up = np.where(pos, cP, cQ)
            c_dn = np.where(pos, cQ, cP)
            c_uu = np.where(pos, cm, cp)
            l_uu = np.where(pos, lm, lp)
            slope = np.where(l_uu, _minmod(c_up - c_uu, c_dn - c_up), 0.0)
            cf = c_up + 0.5 * (1.0 - np.abs(v)) * slope
            Df = 0.5 * (D[P] + D[Q])
            inc[P] += np.where(open_, -v * (cf - cP) + Df * (cQ - cP) * dtau, 0.0)    # leaves P with v
            inc[Q] += np.where(open_, v * (cf - cQ) + Df * (cP - cQ) * dtau, 0.0)
        return np.where(live, np.clip(c + inc, 0.0, 1.0), 0.0)


class WarpScalar(_Base):
    """The same algorithm on the Warp engine's device arrays (float32)."""

    def __init__(self, sim, cs: float = 0.15, schmidt: float = 0.7):
        import warp as wp

        from . import scalar_warp as k

        if sim.backend != "warp":
            raise ValueError("WarpScalar needs the Warp engine")
        self._init_common(sim, cs, schmidt)
        self.wp, self.k = wp, k
        self.s = sim._s
        self.dev = self.s._dev
        N = self.s.N
        self.c = wp.zeros(N, dtype=float, device=self.dev)
        self.c2 = wp.zeros(N, dtype=float, device=self.dev)
        self.dD = wp.zeros(N, dtype=float, device=self.dev)
        self.stat = wp.zeros(2, dtype=float, device=self.dev)
        self.acc = wp.zeros(3, dtype=wp.float64, device=self.dev)
        self.prev = wp.zeros(N, dtype=wp.uint8, device=self.dev)
        self.kn = wp.zeros(N, dtype=wp.uint8, device=self.dev)
        self.kn2 = wp.zeros(N, dtype=wp.uint8, device=self.dev)
        self.dims = (self.s._nz, self.s._ny, self.s._nx)
        self.target_dev = wp.zeros(1, dtype=wp.float64, device=self.dev)
        self.dlog = wp.zeros(16384, dtype=float, device=self.dev)
        self._dev_calls = 0

    def _store_live(self, kw):
        self.wp.launch(self.k.k_store_live, self.s.N, inputs=[self.s._flags, self.prev, self.s.N], **kw)

    def set_concentration(self, c) -> None:
        wp = self.wp
        s = self.s
        s._wait()
        fl = np.asarray(s.flags())
        a = np.zeros((s.NZ, s.NY, s.NX), np.float32)
        a[1:-1, 1:-1, 1:-1] = np.asarray(c, np.float32).transpose(2, 1, 0)
        a *= ((fl & LIVE) != 0)
        self.c.assign(a.ravel())
        wp.synchronize_device(self.dev)
        self._store_live({"device": self.dev})
        wp.synchronize_device(self.dev)
        self.target = self._sum()
        self.target_dev.assign(np.array([self.target]))
        wp.synchronize_device(self.dev)

    def _sums(self):
        wp, k, s = self.wp, self.k, self.s
        s._wait()
        wp.launch(k.k_zero_acc, 1, inputs=[self.acc], device=self.dev)
        wp.launch(k.k_sums, self.dims, inputs=[self.c, s._phi, s._flags, s.NX, s.NY, self.acc], device=self.dev)
        wp.synchronize_device(self.dev)
        return self.acc.numpy()

    def _sum(self):
        return float(self._sums()[0])

    def concentration(self) -> np.ndarray:
        self.s._wait()
        c = np.asarray(self.c.numpy(), np.float64).reshape(self.s.NZ, self.s.NY, self.s.NX)
        return c[1:-1, 1:-1, 1:-1].transpose(2, 1, 0)

    def tracer_array(self) -> np.ndarray:
        phi = np.asarray(self.s.phi(), np.float64)
        self.s._wait()
        c = np.asarray(self.c.numpy(), np.float64).reshape(self.s.NZ, self.s.NY, self.s.NX)
        return (phi * c)[1:-1, 1:-1, 1:-1].transpose(2, 1, 0)

    def advance(self, n_steps: float, stream=None, m_fixed: int | None = None) -> int:
        """Advance by ``n_steps`` lattice steps. Default: wait for the engine and choose the number of sub-steps from the largest speed (reads back
        the speed and the sums). With ``stream`` (the engine's stream) and ``m_fixed`` (sub-steps; the Courant limit then rests on the caller's bound of
        the speed, a larger speed only costs accuracy: the update is clipped to [0, 1]): everything is queued on the stream with no readback, the
        correction included (:meth:`collect` reads :attr:`drift`)."""
        wp, k, s = self.wp, self.k, self.s
        queued = m_fixed is not None
        if not queued:
            s._wait()                           # the engine's stream is non-blocking: wait for its steps
        kw = {"stream": stream} if stream is not None else {"device": self.dev}
        # fill rule: three passes from the cells that were liquid at the last call
        wp.copy(self.kn, self.prev, **({"stream": stream} if stream is not None else {}))
        for _ in range(3):
            wp.launch(k.k_fill, self.dims, inputs=[self.c, self.c2, s._flags, self.kn, self.kn2, s.NX, s.NY], **kw)
            self.c, self.c2 = self.c2, self.c
            self.kn, self.kn2 = self.kn2, self.kn
        if not queued:
            self.stat.zero_()
        wp.launch(k.k_diffusivity, self.dims, inputs=[s._u, s._flags, self.dD, self.stat, s.NX, s.NY, s.N, float(self.cs ** 2 / self.sc)], **kw)
        if queued:
            m = int(m_fixed)
        else:
            st = self.stat.numpy()
            umax, dmax = float(st[0]), float(st[1])
            m = max(1, int(np.ceil(umax * n_steps * 3.0 / CFL_SUM)), int(np.ceil(dmax * n_steps * 6.0 / 0.5)))
        dtau = float(n_steps) / m
        for _ in range(m):
            wp.launch(k.k_substep, self.dims, inputs=[self.c, self.c2, s._flags, s._u, self.dD, s.NX, s.NY, s.N, dtau], **kw)
            self.c, self.c2 = self.c2, self.c
        idx = self._dev_calls
        self._dev_calls += 1
        if idx >= len(self.dlog) // 2:
            self._grow_log()
        wp.launch(k.k_zero_acc, 1, inputs=[self.acc], **kw)
        wp.launch(k.k_sums, self.dims, inputs=[self.c, s._phi, s._flags, s.NX, s.NY, self.acc], **kw)
        wp.launch(k.k_delta, 1, inputs=[self.acc, self.target_dev, self.dlog, idx], **kw)
        wp.launch(k.k_correct, self.dims, inputs=[self.c, s._flags, s.NX, s.NY, self.dlog, idx], **kw)
        self._store_live(kw)
        if not queued:
            wp.synchronize_device(self.dev)
            self.collect()
        self.substeps += m
        return m

    def snapshot(self):
        from . import state_snapshot as ss

        return ss.take(self, self.s._stream, skip=("s", "sim", "wp", "k", "dev"))

    def restore(self, snap) -> None:
        from . import state_snapshot as ss

        ss.put(self, snap, self.s._stream)

    def _grow_log(self):
        wp = self.wp
        self.s._wait()
        old = self.dlog.numpy()
        new = wp.zeros(2 * len(old), dtype=float, device=self.dev)
        new.assign(np.concatenate([old, np.zeros(len(old), np.float32)]))
        self.dlog = new
        wp.synchronize_device(self.dev)

    def collect(self) -> None:
        """Read the relative size of the corrections of the calls so far (after the engine stream has finished)."""
        self.s._wait()
        self.drift = [float(x) for x in self.dlog.numpy()[: 2 * self._dev_calls][1::2]]


def make_scalar(sim, **kw):
    """The Warp scalar on the Warp engine, else the NumPy reference."""
    return WarpScalar(sim, **kw) if sim.backend == "warp" else NumpyScalar(sim, **kw)
