"""Taichi engine of the MLS-MPM granular solver (GPU: Metal on Apple Silicon, Vulkan, CUDA; also CPU).

Drop-in engine for :class:`src.mpm.MPMSimulation` (interface: :class:`src.native.engine_api.MPMEngine`),
a float32 port of the C++ engine ``cpp/src/mpm.cpp`` with the same physics: MLS-MPM with APIC
transfers and quadratic B-splines, explicit time stepping, Drucker-Prager sand in Hencky strain
(Klar et al. 2016) with the ``dp_fit`` cone matching, cohesion, hardening and volume correction,
domain walls and moving oriented-box colliders with Coulomb friction, and the force of every
collider (and of the walls together) measured from the grid momentum change at the nodes it touches.

Execution: one fused kernel per step (clear, P2G, grid update, G2P, force reduction, collider pose
update as top-level loops, run in order). ``advance`` evaluates the CFL time step and the remainder
rule of ``MPMSolver::advance`` on the device, so the host launches steps in chunks without waiting and
reads back once per chunk (a wait for the device costs 0.5 to 1 ms on Vulkan, also an upload). Host
copies: time (``+= T`` per advance) and collider poses in float64 as the C++ engine; the device
advances its float32 copy of the poses, re-uploaded from the host when the colliders are set or after
32 steps of motion. Forces live on the device (two float32 levels) and are read on demand.

Differences to the C++ engine (all at round-off level):

* All arithmetic is float32 (the C++ engine stores float32 and computes locally in double).
* P2G scatters with float atomics (the C++ engine colours blocks), so results are reproducible only
  to round-off and not bitwise between runs.
* SVD: the warm-started cyclic Jacobi SVD of the C++ engine in float32, run on the shifted matrix
  ``F^T F - I = G + G^T + G^T G`` (``G = F - I``, exact in float32) with the Hencky strains from
  ``log1p`` of its eigenvalues, so small elastic strains keep their relative precision (``ti.svd`` or
  plain float32 ``F^T F`` lose about 1e-7 absolute strain, a percent of the stress near a free
  surface; the C++ Jacobi stops at about 1e-9 absolute strain).
* Collider / wall forces: per step float32 binned atomics with a two-level reduction, accumulated in
  two float32 levels and returned as float64.
* Ties: a grid node exactly on a collider face (signed distance 0 in exact arithmetic) is decided by
  double rounding in the C++ engine. For a box axis along a world axis that the box neither moves
  along nor turns away from, the host evaluates |q| - h in double (same expression) and the kernel
  uses that table, so such ties come out as in the C++ engine; other axes are float32. Domain walls
  are decided on integer node indices computed in double.

Device kernels avoid everything the Taichi Metal backend lacks: no float64 and no 64-bit integers in
kernels, only 32-bit atomics (float atomic add, int atomic add / max), ndarray arguments only (no
fields, so engines can be created and dropped freely), 12 buffers per kernel (Metal allows 31).

Taichi initialisation rule (shared with the renderer, which also uses Taichi): Taichi is initialised
once per process and never re-initialised by these engines (a second ``ti.init`` would destroy every
Taichi buffer of the renderer and of other engines). :func:`ensure_taichi`:

1. If Taichi is already initialised (by the renderer, the viewer, another engine or the user), the
   engines reuse that arch (a different requested arch only gives a warning) and record it in
   :func:`src.visualization.taichi_viewer.init_taichi`'s registry, so that the renderer does not
   initialise again.
2. Otherwise it initialises through :func:`src.visualization.taichi_viewer.init_taichi` (the same
   entry point as the renderer) with the arch from ``set_arch`` / ``$SIM_TAICHI_ARCH`` / ``"auto"``
   (``auto``: cuda, vulkan, metal, then cpu), with Taichi's default float32 / int32 types (and, on
   Taichi's CPU arch, ``$OMP_NUM_THREADS`` threads when that is set).

Code that wants a specific arch for both the renderer and the engines should call
``ensure_taichi("metal")`` (or the viewer's ``init_taichi``) before creating either.
"""

import math
import os
import sys
import time
import warnings

import numpy as np

try:
    import taichi as ti

    _TI_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - taichi not installed
    ti = None
    _TI_IMPORT_ERROR = exc

ARCH_ENV = "SIM_TAICHI_ARCH"
_GPU_ARCHS = ("cuda", "vulkan", "metal")
_state: dict = {"arch": None, "requested": None}

PAD = 3     # grid nodes outside the domain on every side (as the C++ engine)
LVL_FLUSH = 64  # impulses: float32 accumulator flushed into a second level every this many steps
NBINS = 256  # bins of the float32 force reductions (fewer atomics on one address)


# ------------------------------------------------------------------------------------------- Taichi init

def _arch_name(arch) -> str:
    name = getattr(arch, "name", str(arch))
    return {"x64": "cpu", "arm64": "cpu"}.get(name, name)


def _initialized() -> bool:
    try:
        return ti.lang.impl.get_runtime().prog is not None
    except Exception:  # pragma: no cover
        return False


def set_arch(arch: str | None) -> None:
    """Arch used when the engines initialise Taichi: ``auto``, ``cuda``, ``vulkan``, ``metal``, ``cpu``
    (default ``$SIM_TAICHI_ARCH`` or ``auto``). No effect once Taichi is initialised."""
    _state["requested"] = arch


def _requested_arch() -> str:
    return (_state["requested"] or os.environ.get(ARCH_ENV) or "auto").lower()


def _record_in_viewer(name: str) -> None:
    mod = sys.modules.get("src.visualization.taichi_viewer")
    if mod is None:
        try:
            from ..visualization import taichi_viewer as mod  # noqa: PLC0415
        except Exception:
            return
    reg = getattr(mod, "_TAICHI_INITIALIZED", None)
    if isinstance(reg, dict) and reg.get("arch") is None:
        reg["arch"] = name


def ensure_taichi(arch: str | None = None) -> str:
    """Initialise Taichi once (or reuse the existing initialisation); returns the arch name."""
    if ti is None:
        raise ImportError(f"taichi is not installed: {_TI_IMPORT_ERROR}")
    want = (arch or _requested_arch()).lower()
    if _initialized():
        name = _arch_name(ti.lang.impl.current_cfg().arch)
        if want not in ("auto", "gpu", name):
            warnings.warn(f"Taichi already runs on {name!r}; the requested arch {want!r} is ignored "
                          "(re-initialising would destroy the renderer's buffers)", RuntimeWarning, stacklevel=2)
        _state["arch"] = name
        _record_in_viewer(name)
        return name
    try:
        from ..visualization.taichi_viewer import init_taichi  # noqa: PLC0415
    except Exception:
        init_taichi = None
    kw = {}
    nth = os.environ.get("OMP_NUM_THREADS", "")
    if nth.isdigit() and int(nth) > 0:  # Taichi's CPU arch: as many threads as the C++ engine
        kw["cpu_max_num_threads"] = int(nth)
    if init_taichi is not None:
        name = init_taichi(want, **kw)
    else:  # pragma: no cover - viewer module not importable
        archs = {"cpu": ti.cpu, "cuda": ti.cuda, "vulkan": ti.vulkan, "metal": ti.metal, "gpu": ti.gpu}
        order = ["cuda", "vulkan", "metal", "cpu"] if want == "auto" else [want]
        name, err = None, None
        for a in order:
            try:
                if a != "cpu" and not ti.lang.misc.is_arch_supported(archs[a]):
                    continue
                ti.init(arch=archs[a], log_level=ti.WARN, **kw)
                name = a
                break
            except Exception as exc:
                err = exc
        if name is None:
            raise RuntimeError(f"could not initialise Taichi on {order}: {err}")
    name = _arch_name(ti.lang.impl.current_cfg().arch) if _initialized() else name
    _state["arch"] = name
    return name


def available() -> bool:
    """Taichi importable (cheap, never raises). Whether a GPU arch exists is decided by the selection
    layer (:func:`src.native.backends.taichi_gpu_available`, which probes in a subprocess); a backend
    requested explicitly also runs on Taichi's CPU arch."""
    return ti is not None


def device_name() -> str:
    """Taichi arch in use (or that would be used), e.g. ``"taichi cuda"``."""
    if ti is None:
        return "taichi unavailable"
    if _initialized():
        return f"taichi {_arch_name(ti.lang.impl.current_cfg().arch)}"
    return f"taichi {_requested_arch()} (not initialised)"


# ------------------------------------------------------------------------------------------- kinematic boxes (host, float64)

def rotvec_to_matrix(r: np.ndarray) -> np.ndarray:
    """Rodrigues rotation of the rotation vector r (as ``rsim::rotvec_to_matrix``)."""
    th = float(np.sqrt(r @ r))
    R = np.eye(3)
    if th < 1e-14:
        return R
    k = r / th
    c, s, C = math.cos(th), math.sin(th), 1.0 - math.cos(th)
    return np.array([[c + k[0] * k[0] * C, k[0] * k[1] * C - k[2] * s, k[0] * k[2] * C + k[1] * s],
                     [k[1] * k[0] * C + k[2] * s, c + k[1] * k[1] * C, k[1] * k[2] * C - k[0] * s],
                     [k[2] * k[0] * C - k[1] * s, k[2] * k[1] * C + k[0] * s, c + k[2] * k[2] * C]])


def orthonormalize(R: np.ndarray) -> np.ndarray:
    """Gram-Schmidt on the columns (as ``rsim::orthonormalize``)."""
    c0 = R[:, 0] / np.sqrt(R[:, 0] @ R[:, 0])
    c1 = R[:, 1] - (c0 @ R[:, 1]) * c0
    c1 = c1 / np.sqrt(c1 @ c1)
    return np.stack([c0, c1, np.cross(c0, c1)], axis=1)


class Boxes:
    """Kinematic oriented boxes kept in float64 on the host (MPM colliders, LBM obstacles)."""

    def __init__(self):
        z = np.zeros((0, 3))
        self.c, self.R, self.h, self.v, self.w = z.copy(), np.zeros((0, 3, 3)), z.copy(), z.copy(), z.copy()
        self.friction, self.type, self.padding = np.zeros(0), np.zeros(0, np.int32), np.zeros(0)

    @property
    def K(self) -> int:
        return len(self.c)

    def set(self, centers, rotations, half_extents, velocity, omega, friction=None, type=None, padding=None) -> int:
        c = np.array(centers, dtype=np.float64)
        if c.ndim != 2 or c.shape[1] != 3:
            raise ValueError("boxes: centers must be (K, 3)")
        K = len(c)

        def rows(name, a, shape):
            a = np.array(a, dtype=np.float64)
            if a.shape != (K,) + shape:
                if a.ndim >= 1 and a.shape[0] != K:
                    raise ValueError(f"boxes: '{name}' has a different number of rows")
                raise ValueError(f"boxes: {name} must be (K, {', '.join(map(str, shape))})")
            return a

        R = rows("rotations", rotations, (3, 3))
        h = rows("half_extents", half_extents, (3,))
        v = rows("velocity", velocity, (3,))
        w = rows("omega", omega, (3,))
        fr = np.zeros(K) if friction is None else np.asarray(friction, dtype=np.float64).reshape(-1)
        ty = np.zeros(K, np.int32) if type is None else np.asarray(type, dtype=np.int32).reshape(-1)
        pd = np.zeros(K) if padding is None else np.asarray(padding, dtype=np.float64).reshape(-1)
        for name, a in (("friction", fr), ("type", ty), ("padding", pd)):
            if len(a) != K:
                raise ValueError(f"boxes: '{name}' has a different number of rows")
        self.c, self.R, self.h, self.v, self.w = c, R.copy(), h, v, w
        self.friction, self.type, self.padding = fr, ty, pd
        return K

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.c.copy(), self.R.copy()

    def moving(self) -> bool:
        return bool(np.any(self.v != 0.0) or np.any(self.w != 0.0))

    def integrate(self, dt: float) -> None:
        for k in range(self.K):
            self.c[k] = self.c[k] + dt * self.v[k]
            if np.any(self.w[k] != 0.0):
                self.R[k] = orthonormalize(rotvec_to_matrix(dt * self.w[k]) @ self.R[k])

    def velocity_at(self, k: int, p: np.ndarray) -> np.ndarray:
        return self.v[k] + np.cross(self.w[k], p - self.c[k])

    def aabb(self, k: int, grow: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        e = np.abs(self.R[k]) @ self.h[k] + grow
        return self.c[k] - e, self.c[k] + e

    def axis_map(self, k: int) -> list:
        """For each box axis b: (world axis a, sign R[a, b]) when the box axis is a world axis (column b of
        R is a signed unit vector, so the C++ engine computes q_b = R[a, b] (p_a - c_a) exactly), else None."""
        out = []
        for b in range(3):
            col = self.R[k][:, b]
            nz = np.nonzero(col)[0]
            out.append((int(nz[0]), float(col[nz[0]])) if len(nz) == 1 and abs(col[nz[0]]) == 1.0 else None)
        return out

    def table_axes(self, k: int, allow_translation: bool = False) -> list:
        """axis_map entries for which a host table in double stays exact while the device advances the pose:
        ("static", a, s) when the box neither moves along world axis a nor turns about another axis (and the
        box axis is not the third one, whose column is a cross product in rsim::orthonormalize); with
        allow_translation, ("moving", a, s) for an axis it translates along without turning. None otherwise."""
        out = []
        w = self.w[k]
        for b, m in enumerate(self.axis_map(k)):
            if m is None:
                out.append(None)
                continue
            a, sgn = m
            still = self.v[k][a] == 0.0
            if not np.any(w != 0.0):
                out.append(("static", a, sgn) if still else (("moving", a, sgn) if allow_translation else None))
            elif still and not np.any(np.delete(w, a) != 0.0) and b < 2:
                out.append(("static", a, sgn))
            else:
                out.append(None)
        return out

    def integrate_steps(self, dt: float, m: int) -> None:
        """m steps of dt: centres by sequential float64 additions as the C++ engine, rotations in one go"""
        for k in range(self.K):
            dv = dt * self.v[k]
            c = self.c[k]
            for _ in range(m):
                c = c + dv
            self.c[k] = c
            if np.any(self.w[k] != 0.0):
                self.R[k] = orthonormalize(rotvec_to_matrix(m * dt * self.w[k]) @ self.R[k])

    def packed(self, origin=(0.0, 0.0, 0.0), scale: float = 1.0, vscale: float = 1.0, wscale: float = 1.0,
               extra: int = 0) -> np.ndarray:
        """(max(K, 1), 32 + extra) float32: centre ((c - origin) * scale), R (row-major), h * scale,
        v * vscale, w * wscale, friction, type, padding * scale; columns 25..27: world axis of each box
        axis that is a world axis, else -1 (the engines put exact per-axis tables in the extra columns)."""
        K = self.K
        out = np.zeros((max(K, 1), 32 + extra), np.float32)
        if K:
            out[:K, 0:3] = (self.c - np.asarray(origin, np.float64)) * scale
            out[:K, 3:12] = self.R.reshape(K, 9)
            out[:K, 12:15] = self.h * scale
            out[:K, 15:18] = self.v * vscale
            out[:K, 18:21] = self.w * wscale
            out[:K, 21] = self.friction
            out[:K, 22] = self.type
            out[:K, 23] = self.padding * scale
            out[K:, 25:28] = -1.0
            for k in range(K):
                for b, m in enumerate(self.axis_map(k)):
                    out[k, 25 + b] = -1.0 if m is None else m[0]
        else:
            out[:, 25:28] = -1.0
        return out


# ------------------------------------------------------------------------------------------- kernels

_BOXF: dict = {}


def box_funcs() -> dict:
    """Taichi functions shared by the MPM and LBM kernels: kinematic integration of a box pose stored in a
    row of a float32 table (centre at columns 0-2, R row-major at 3-11, v at 15-17, w at 18-20, all in the
    units of that table), as ``rsim::OrientedBox::integrate``: c += dt v; R = rotvec(dt w) R, Gram-Schmidt."""
    if _BOXF:
        return _BOXF
    f32 = ti.f32
    vec3, mat3 = ti.math.vec3, ti.math.mat3

    @ti.func
    def rotvec_to_matrix(r):
        th = r.norm()
        R = ti.Matrix.identity(f32, 3)
        if th >= 1e-14:
            k = r / th
            c, s = ti.cos(th), ti.sin(th)
            C = 1.0 - c
            R = mat3(c + k[0] * k[0] * C, k[0] * k[1] * C - k[2] * s, k[0] * k[2] * C + k[1] * s,
                     k[1] * k[0] * C + k[2] * s, c + k[1] * k[1] * C, k[1] * k[2] * C - k[0] * s,
                     k[2] * k[0] * C - k[1] * s, k[2] * k[1] * C + k[0] * s, c + k[2] * k[2] * C)
        return R

    @ti.func
    def integrate_box(tab: ti.template(), k, dt):
        for a in ti.static(range(3)):
            tab[k, a] += dt * tab[k, 15 + a]
        w = vec3(tab[k, 18], tab[k, 19], tab[k, 20])
        if w[0] != 0.0 or w[1] != 0.0 or w[2] != 0.0:
            R = mat3(tab[k, 3], tab[k, 4], tab[k, 5], tab[k, 6], tab[k, 7], tab[k, 8], tab[k, 9], tab[k, 10], tab[k, 11])
            R = rotvec_to_matrix(dt * w) @ R
            c0 = vec3(R[0, 0], R[1, 0], R[2, 0])
            c1 = vec3(R[0, 1], R[1, 1], R[2, 1])
            c0 = c0 / c0.norm()
            c1 = c1 - c0.dot(c1) * c0
            c1 = c1 / c1.norm()
            c2 = c0.cross(c1)
            for rr in ti.static(range(3)):
                tab[k, 3 + 3 * rr + 0] = c0[rr]
                tab[k, 3 + 3 * rr + 1] = c1[rr]
                tab[k, 3 + 3 * rr + 2] = c2[rr]

    _BOXF.update(rotvec_to_matrix=rotvec_to_matrix, integrate_box=integrate_box)
    return _BOXF


_K: dict = {}


def _kernels() -> dict:
    """Compile-on-first-use kernels (defined after Taichi is initialised; shared by all engines)."""
    if _K:
        return _K
    f32, i32 = ti.f32, ti.i32
    vec3, vec4, mat3 = ti.math.vec3, ti.math.vec4, ti.math.mat3
    vec6 = ti.types.vector(6, f32)
    NV3 = ti.types.ndarray(dtype=vec3, ndim=1)
    NM3 = ti.types.ndarray(dtype=mat3, ndim=1)
    NV6 = ti.types.ndarray(dtype=vec6, ndim=1)
    NF1 = ti.types.ndarray(dtype=f32, ndim=1)
    NI1 = ti.types.ndarray(dtype=i32, ndim=1)
    NF2 = ti.types.ndarray(dtype=f32, ndim=2)
    NG = ti.types.ndarray(dtype=vec4, ndim=3)
    NV4 = ti.types.ndarray(dtype=vec4, ndim=1)
    ivec3 = ti.math.ivec3
    vec6i = ti.types.vector(6, i32)

    @ti.func
    def bspline(fx):
        return (0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2)

    @ti.func
    def apply_bc(v, n, vb, typ, mu):
        res = vb
        if typ != 0:
            vr = v - vb
            vn = vr.dot(n)
            if typ == 2 and vn >= 0.0:
                res = v
            else:
                vt = vr - vn * n
                if vn < 0.0 and mu > 0.0:
                    nt = vt.norm()
                    if nt > 1e-30:
                        vt *= ti.max(0.0, 1.0 + mu * vn / nt)
                res = vb + vt
        return res

    @ti.func
    def box_row(col: ti.template(), c):
        cen = vec3(col[c, 0], col[c, 1], col[c, 2])
        R = mat3(col[c, 3], col[c, 4], col[c, 5], col[c, 6], col[c, 7], col[c, 8], col[c, 9], col[c, 10], col[c, 11])
        h = vec3(col[c, 12], col[c, 13], col[c, 14])
        return cen, R, h

    @ti.func
    def sdf_from(d, sg, R):
        """signed distance and outward world normal from the per-box-axis distances d = |q| - h and the
        signs of q (as rsim::OrientedBox::sdf); returns (s, n)"""
        s = 0.0
        nl = vec3(0.0)
        if d[0] > 0.0 or d[1] > 0.0 or d[2] > 0.0:
            o = ti.max(d, 0.0)
            s = o.norm()
            nl = o * sg / ti.max(s, 1e-30)
        else:
            if d[0] >= d[1] and d[0] >= d[2]:
                s = d[0]
                nl[0] = sg[0]
            elif d[1] >= d[2]:
                s = d[1]
                nl[1] = sg[1]
            else:
                s = d[2]
                nl[2] = sg[2]
        n = R @ nl
        return vec4(s, n[0], n[1], n[2])

    @ti.func
    def box_sdf(col: ti.template(), c, p, i, j, k, cen, R, h):
        """signed distance and normal of node (i, j, k) at p; a box axis that is a world axis takes |q| - h
        and the sign of q from the double precision tables of the host (as the C++ engine decides a node
        exactly on a face), the other axes are computed here in float32"""
        q = R.transpose() @ (p - cen)
        d = ti.abs(q) - h
        sg = vec3(1.0 if q[0] >= 0.0 else -1.0, 1.0 if q[1] >= 0.0 else -1.0, 1.0 if q[2] >= 0.0 else -1.0)
        nm = (col.shape[1] - 32) // 6
        for b in ti.static(range(3)):
            a = ti.cast(col[c, 25 + b], i32)
            if a >= 0:
                ia = k
                if a == 0:
                    ia = i
                elif a == 1:
                    ia = j
                d[b] = col[c, 32 + b * nm + ia]
                sg[b] = col[c, 32 + (3 + b) * nm + ia]
        return sdf_from(d, sg, R)

    @ti.func
    def jrot(S, V, p: ti.template(), q: ti.template()):
        """one Jacobi rotation zeroing S[p, q] of the symmetric S, accumulated into the columns of V
        (rsim::detail::jacobi_rotate)"""
        r = 3 - p - q
        apq = S[p, q]
        if apq != 0.0:
            theta = (S[q, q] - S[p, p]) / (2.0 * apq)
            t = (1.0 if theta >= 0.0 else -1.0) / (ti.abs(theta) + ti.sqrt(theta * theta + 1.0))
            c = 1.0 / ti.sqrt(t * t + 1.0)
            sn = t * c
            app = S[p, p] - t * apq
            aqq = S[q, q] + t * apq
            arp = S[r, p]
            arq = S[r, q]
            nrp = c * arp - sn * arq
            nrq = sn * arp + c * arq
            S[p, p] = app
            S[q, q] = aqq
            S[p, q] = 0.0
            S[q, p] = 0.0
            S[r, p] = nrp
            S[p, r] = nrp
            S[r, q] = nrq
            S[q, r] = nrq
            for kk in ti.static(range(3)):
                vp = V[kk, p]
                vq = V[kk, q]
                V[kk, p] = c * vp - sn * vq
                V[kk, q] = sn * vp + c * vq
        return S, V

    @ti.func
    def quat_to_matrix(qv):
        w, x, y, z = qv[0], qv[1], qv[2], qv[3]
        nq = w * w + x * x + y * y + z * z
        sc = 2.0 / nq if nq > 0.0 else 0.0
        return mat3(1.0 - sc * (y * y + z * z), sc * (x * y - w * z), sc * (x * z + w * y),
                    sc * (x * y + w * z), 1.0 - sc * (x * x + z * z), sc * (y * z - w * x),
                    sc * (x * z - w * y), sc * (y * z + w * x), 1.0 - sc * (x * x + y * y))

    @ti.func
    def matrix_to_quat(R):
        qv = vec4(1.0, 0.0, 0.0, 0.0)
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            sq = 0.5 / ti.sqrt(tr + 1.0)
            qv = vec4(0.25 / sq, (R[2, 1] - R[1, 2]) * sq, (R[0, 2] - R[2, 0]) * sq, (R[1, 0] - R[0, 1]) * sq)
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            sq = 2.0 * ti.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            qv = vec4((R[2, 1] - R[1, 2]) / sq, 0.25 * sq, (R[0, 1] + R[1, 0]) / sq, (R[0, 2] + R[2, 0]) / sq)
        elif R[1, 1] > R[2, 2]:
            sq = 2.0 * ti.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            qv = vec4((R[0, 2] - R[2, 0]) / sq, (R[0, 1] + R[1, 0]) / sq, 0.25 * sq, (R[1, 2] + R[2, 1]) / sq)
        else:
            sq = 2.0 * ti.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            qv = vec4((R[1, 0] - R[0, 1]) / sq, (R[0, 2] + R[2, 0]) / sq, (R[1, 2] + R[2, 1]) / sq, 0.25 * sq)
        return qv

    @ti.func
    def log1p(x):
        r = ti.log(1.0 + x)
        if ti.abs(x) < 1e-3:
            r = x * (1.0 - x * (0.5 - x * (1.0 / 3.0 - 0.25 * x)))
        return r

    @ti.func
    def hencky_svd(A, V0):
        """A = U diag(s) V^T as rsim::svd3_warm (warm start V0, cyclic Jacobi on V0^T A^T A V0, eigenpairs
        sorted descending, proper V, U by Gram-Schmidt), but on the shifted matrix A^T A - I = G + G^T +
        G^T G with G = A - I (exact in float32), so that small strains keep their relative precision.
        Returns U, V and the Hencky strains log|s| (from the shifted eigenvalues, log1p) with |s| >= 1e-6."""
        G = A - ti.Matrix.identity(f32, 3)
        E = G + G.transpose() + G.transpose() @ G
        S = V0.transpose() @ E @ V0
        S = 0.5 * (S + S.transpose())
        W = ti.Matrix.identity(f32, 3)
        for _sweep in range(10):
            off = S[0, 1] * S[0, 1] + S[0, 2] * S[0, 2] + S[1, 2] * S[1, 2]
            dg = S[0, 0] * S[0, 0] + S[1, 1] * S[1, 1] + S[2, 2] * S[2, 2]
            if off <= 1e-13 * dg + 1e-30:
                break
            S, W = jrot(S, W, 0, 1)
            S, W = jrot(S, W, 0, 2)
            S, W = jrot(S, W, 1, 2)
        V = V0 @ W
        lam = vec3(S[0, 0], S[1, 1], S[2, 2])
        # sort descending (as the C++ engine: three compare-swaps on an index list)
        i0, i1, i2 = 0, 1, 2
        if lam[i0] < lam[i1]:
            i0, i1 = i1, i0
        if lam[i1] < lam[i2]:
            i1, i2 = i2, i1
        if lam[i0] < lam[i1]:
            i0, i1 = i1, i0
        Vs = mat3(0.0)
        ls = vec3(0.0)
        for jj in ti.static(range(3)):
            src = i0 if jj == 0 else (i1 if jj == 1 else i2)
            for rr in ti.static(range(3)):
                Vs[rr, jj] = V[rr, 0] if src == 0 else (V[rr, 1] if src == 1 else V[rr, 2])
            ls[jj] = lam[0] if src == 0 else (lam[1] if src == 1 else lam[2])
        if Vs.determinant() < 0.0:
            for rr in ti.static(range(3)):
                Vs[rr, 2] = -Vs[rr, 2]
        v0 = vec3(Vs[0, 0], Vs[1, 0], Vs[2, 0])
        v1 = vec3(Vs[0, 1], Vs[1, 1], Vs[2, 1])
        a0 = A @ v0
        a1 = A @ v1
        n0 = a0.norm()
        u0 = vec3(1.0, 0.0, 0.0)
        if n0 > 1e-30:
            u0 = a0 / n0
        w1 = a1 - u0.dot(a1) * u0
        n1 = w1.norm()
        u1 = vec3(0.0)
        if n1 > 1e-12 * ti.max(n0, 1e-30):
            u1 = w1 / n1
        else:  # any_orthogonal(u0)
            bb = vec3(1.0, 0.0, 0.0) if ti.abs(u0[0]) < 0.9 else vec3(0.0, 1.0, 0.0)
            cc = u0.cross(bb)
            u1 = cc / cc.norm()
        u2 = u0.cross(u1)
        U = mat3(u0[0], u1[0], u2[0], u0[1], u1[1], u2[1], u0[2], u1[2], u2[2])
        eps = vec3(0.0)
        for jj in ti.static(range(3)):
            l1 = 1.0 + ls[jj]
            eps[jj] = ti.log(1e-6) if l1 < 1e-12 else 0.5 * log1p(ti.max(ls[jj], -1.0 + 1e-12))
        return U, Vs, eps

    @ti.func
    def alpha_of(phi_deg, dp_fit):
        sphi = ti.sin(ti.max(phi_deg, 0.0) * (math.pi / 180.0))
        A = 6.0 * sphi / (ti.sqrt(3.0) * (3.0 - sphi))
        if dp_fit == 1:
            A = sphi
        elif dp_fit == 2:
            A = 3.0 * sphi / ti.sqrt(9.0 + 3.0 * sphi * sphi)
        return ti.sqrt(2.0) * A / 3.0

    # particle state S (32, N), rows: C 0-8, F 9-17 (row-major), tau 18-23 (xx yy zz xy xz yz), vc 24, q 25,
    # SVD warm start quaternion 26-29, mass 30, vol0 31. Parameters par (32): origin 0-2, x clamp low 3-5 and
    # high 6-8, gravity 9-11, 1/dx 12, dx 13, wall friction 14-19, wall node index low 20-22 and high 23-25,
    # wall type 26-31 (few arguments per launch: every kernel argument costs host time in Taichi 1.7).
    @ti.func
    def ld_mat(S: ti.template(), r0: ti.template(), p):
        return mat3(S[r0, p], S[r0 + 1, p], S[r0 + 2, p], S[r0 + 3, p], S[r0 + 4, p], S[r0 + 5, p],
                    S[r0 + 6, p], S[r0 + 7, p], S[r0 + 8, p])

    @ti.func
    def st_mat(S: ti.template(), r0: ti.template(), p, M):
        for rr, cc in ti.static(ti.ndrange(3, 3)):
            S[r0 + 3 * rr + cc, p] = M[rr, cc]

    @ti.func
    def pv3(par: ti.template(), o: ti.template()):
        return vec3(par[o], par[o + 1], par[o + 2])

    @ti.func
    def p2g(n, x: ti.template(), v: ti.template(), S: ti.template(), grid: ti.template(), par: ti.template(), dt):
        for p in range(n):
            origin, clo, chi = pv3(par, 0), pv3(par, 3), pv3(par, 6)
            inv_dx, dx = par[12], par[13]
            xp = ti.min(ti.max(x[p], clo), chi)
            x[p] = xp
            X = (xp - origin) * inv_dx
            base = ti.cast(X - 0.5, i32)
            fx = X - ti.cast(base, f32)
            w = bspline(fx)
            s = -dt * 4.0 * inv_dx * inv_dx * S[31, p]
            mp = S[30, p]
            A = s * mat3(S[18, p], S[21, p], S[22, p], S[21, p], S[19, p], S[23, p], S[22, p], S[23, p], S[20, p]) \
                + mp * ld_mat(S, 0, p)
            mv = mp * v[p]
            for a, b, c in ti.static(ti.ndrange(3, 3, 3)):
                dpos = (vec3(a, b, c) - fx) * dx
                wt = w[a][0] * w[b][1] * w[c][2]
                mom = wt * (mv + A @ dpos)
                grid[base.z + c, base.y + b, base.x + a] += vec4(mom.x, mom.y, mom.z, wt * mp)

    @ti.func
    def grid_update_active(grid: ti.template(), col: ti.template(), acc: ti.template(), par: ti.template(), K, dt,
                           active):
        nx = grid.shape[2]
        ny = grid.shape[1]
        for k, j, i in grid:
            if active != 0:
                g4 = grid[k, j, i]
                mass = g4.w
                if mass <= 0.0:
                    grid[k, j, i] = vec4(0.0, 0.0, 0.0, mass)
                else:
                    vel = vec3(g4.x, g4.y, g4.z) / mass + dt * pv3(par, 9)
                    idx = ivec3(i, j, k)
                    v0 = vel
                    for a in ti.static(range(3)):
                        if idx[a] <= ti.cast(par[20 + a], i32):
                            nrm = vec3(0.0)
                            nrm[a] = 1.0
                            vel = apply_bc(vel, nrm, vec3(0.0), ti.cast(par[26 + 2 * a], i32), par[14 + 2 * a])
                        elif idx[a] >= ti.cast(par[23 + a], i32):
                            nrm = vec3(0.0)
                            nrm[a] = -1.0
                            vel = apply_bc(vel, nrm, vec3(0.0), ti.cast(par[27 + 2 * a], i32), par[15 + 2 * a])
                    b = (i + nx * (j + ny * k)) % acc.shape[0]
                    dw = mass * (vel - v0)
                    if dw.x != 0.0 or dw.y != 0.0 or dw.z != 0.0:
                        for a in ti.static(range(3)):
                            ti.atomic_add(acc[b, 6 * K + a], dw[a])
                    pos = pv3(par, 0) + par[13] * ti.cast(idx, f32)
                    for c in range(K):
                        cen, R, h = box_row(col, c)
                        sd = box_sdf(col, c, pos, i, j, k, cen, R, h)
                        d = sd[0]
                        nrm = vec3(sd[1], sd[2], sd[3])
                        if d < col[c, 23]:
                            r = pos - cen
                            vb = vec3(col[c, 15], col[c, 16], col[c, 17]) + vec3(col[c, 18], col[c, 19], col[c, 20]).cross(r)
                            vn = apply_bc(vel, nrm, vb, ti.cast(col[c, 22], i32), col[c, 21])
                            dp = mass * (vn - vel)
                            tq = r.cross(dp)
                            for a in ti.static(range(3)):
                                ti.atomic_add(acc[b, 6 * c + a], dp[a])
                                ti.atomic_add(acc[b, 6 * c + 3 + a], tq[a])
                            vel = vn
                    grid[k, j, i] = vec4(vel.x, vel.y, vel.z, mass)

    @ti.func
    def g2p(n, x: ti.template(), v: ti.template(), S: ti.template(), mat: ti.template(), mats: ti.template(),
            grid: ti.template(), vbits: ti.template(), par: ti.template(), dt):
        for p in range(n):
            origin, clo, chi = pv3(par, 0), pv3(par, 3), pv3(par, 6)
            inv_dx, dx = par[12], par[13]
            xp = x[p]
            X = (xp - origin) * inv_dx
            base = ti.cast(X - 0.5, i32)
            fx = X - ti.cast(base, f32)
            w = bspline(fx)
            nv = vec3(0.0)
            B = mat3(0.0)
            for a, b, c in ti.static(ti.ndrange(3, 3, 3)):
                dpos = (vec3(a, b, c) - fx) * dx
                wt = w[a][0] * w[b][1] * w[c][2]
                g4 = grid[base.z + c, base.y + b, base.x + a]
                gv = wt * vec3(g4.x, g4.y, g4.z)
                nv += gv
                B += gv.outer_product(dpos)
            cscale = 4.0 * inv_dx * inv_dx
            v[p] = nv
            st_mat(S, 0, p, cscale * B)
            ti.atomic_max(vbits[1], ti.bit_cast(nv.dot(nv), i32))
            x[p] = ti.min(ti.max(xp + dt * nv, clo), chi)
            Fn = (ti.Matrix.identity(f32, 3) + (dt * cscale) * B) @ ld_mat(S, 9, p)
            U, V, eps = hencky_svd(Fn, quat_to_matrix(vec4(S[26, p], S[27, p], S[28, p], S[29, p])))
            qv = matrix_to_quat(V)
            for a in ti.static(range(4)):
                S[26 + a, p] = qv[a]
            mid = mat[p]
            mu = mats[mid, 1]
            lam = mats[mid, 2]
            if mats[mid, 0] == 0.0:  # sand: Drucker-Prager return mapping
                alpha = mats[mid, 3]
                if mats[mid, 5] != 0.0:
                    qq = S[25, p]
                    phi = mats[mid, 6] + (mats[mid, 7] * qq - mats[mid, 9]) * ti.exp(-mats[mid, 8] * qq)
                    alpha = alpha_of(phi, ti.cast(mats[mid, 11], i32))
                ec = mats[mid, 4]
                es = eps - ec
                vcp = S[24, p]
                tr = es.sum() + vcp
                dq = 0.0
                if tr >= 0.0:
                    dq = es.norm()
                    vcp = tr if mats[mid, 10] != 0.0 else 0.0
                    eps = vec3(ec)
                else:
                    es += vcp / 3.0
                    vcp = 0.0
                    eh = es - tr / 3.0
                    nh = eh.norm()
                    dgamma = nh + (3.0 * lam + 2.0 * mu) / (2.0 * mu) * tr * alpha
                    if dgamma <= 0.0 or nh < 1e-30:
                        eps = es + ec
                    else:
                        eps = es - (dgamma / nh) * eh + ec
                        dq = dgamma
                S[24, p] = vcp
                S[25, p] += dq
                se = ti.exp(eps)
                Fn = U @ mat3(se.x, 0.0, 0.0, 0.0, se.y, 0.0, 0.0, 0.0, se.z) @ V.transpose()
            st_mat(S, 9, p, Fn)
            tre = eps.sum()
            dd = 2.0 * mu * eps + lam * tre
            T = U @ mat3(dd.x, 0.0, 0.0, 0.0, dd.y, 0.0, 0.0, 0.0, dd.z) @ U.transpose()
            S[18, p] = T[0, 0]
            S[19, p] = T[1, 1]
            S[20, p] = T[2, 2]
            S[21, p] = T[0, 1]
            S[22, p] = T[0, 2]
            S[23, p] = T[1, 2]

    integrate_box = box_funcs()["integrate_box"]

    @ti.func
    def reduce_out(acc: ti.template(), out: ti.template()):
        """two-level reduction of the force bins (chunks of 16 bins, then atomics into out[1:])"""
        nS = acc.shape[1]
        nchunk = (acc.shape[0] + 15) // 16
        for cc, ch in ti.ndrange(nS, nchunk):
            s = 0.0
            for bb in range(ch * 16, ti.min(ch * 16 + 16, acc.shape[0])):
                s += acc[bb, cc]
                acc[bb, cc] = 0.0
            if s != 0.0:
                ti.atomic_add(out[1 + cc], s)

    # device state st: 0 remaining time of the running advance, 1 vmax of the last G2P, 2 dt of the last step,
    # 3 impulse level counter, 4 last step active, 5-9 cfl, max_dt, largest P-wave speed, box speed bound
    # |v| + |w| |h|, stop threshold T 1e-12 (set by begin), 10 steps run in the current advance (float);
    # ist: 0 steps run in the current advance, 1 bits of the max
    # |v|^2 (atomic max); frc (K + 1, 18): per collider (row K: the walls) force and torque of the last step,
    # impulse and angular impulse in two float32 levels (6-11 flushed into 12-17 every LVL_FLUSH steps).
    @ti.kernel
    def step(n: i32, x: NV3, v: NV3, S: NF2, mat: NI1, mats: NF2, grid: NG, col: NF2, acc: NF2, out: NF1,
             frc: NF2, st: NF1, ist: NI1, par: NF1, K: i32, dt_in: f32):
        """one MPM step (top-level loops run in order). dt_in > 0: explicit step of dt_in; else a sub-step of the
        running advance with the CFL time step and the remainder rule of MPMSolver::advance computed here,
        skipped once the advance is complete (so the host can launch steps ahead without waiting)."""
        dt = dt_in
        active = 1
        if dt_in <= 0.0:
            rem = st[0]
            if rem <= st[9]:
                active = 0
                dt = 0.0
            else:
                vb = ti.max(st[1], st[8])
                dt = ti.min(st[5] * par[13] / (st[7] + vb + 1e-12), st[6])
                if dt >= rem:
                    dt = rem
                elif dt > 0.5 * rem:
                    dt = 0.5 * rem
                st[0] = rem - dt
        ne = n if active != 0 else 0
        st[2] = dt
        st[4] = ti.cast(active, f32)
        if active != 0:
            ist[0] += 1
            st[10] += 1.0
        for I in ti.grouped(grid):
            if active != 0:
                grid[I] = vec4(0.0)
        p2g(ne, x, v, S, grid, par, dt)
        for i in out:
            if active != 0:
                out[i] = 0.0
        grid_update_active(grid, col, acc, par, K, dt, active)
        g2p(ne, x, v, S, mat, mats, grid, ist, par, dt)
        reduce_out(acc, out)
        if active != 0:
            lvl = st[3] + 1.0
            flush = lvl >= LVL_FLUSH
            for c in range(K + 1):
                for a in ti.static(range(6)):
                    val = 0.0  # out: 6 per collider, then the 3 wall force components (no wall torque)
                    if ti.static(a < 3):
                        val = out[1 + 6 * c + a]
                    else:
                        if c < K:
                            val = out[1 + 6 * c + a]
                    frc[c, a] = val / dt
                    frc[c, 6 + a] += val
                    if flush:
                        frc[c, 12 + a] += frc[c, 6 + a]
                        frc[c, 6 + a] = 0.0
            st[3] = 0.0 if flush else lvl
            st[1] = ti.sqrt(ti.bit_cast(ist[1], f32)) if n > 0 else 0.0
            ist[1] = 0
            for c in range(K):
                integrate_box(col, c, dt)

    @ti.kernel
    def begin(st: NF1, ist: NI1, T: f32, vmax0: f32, set_vmax: i32, cfl: f32, max_dt: f32, cmax: f32, vbox: f32):
        st[0] = T
        st[5] = cfl
        st[6] = max_dt
        st[7] = cmax
        st[8] = vbox
        st[9] = T * 1e-12
        st[10] = 0.0
        ist[0] = 0
        if set_vmax != 0:
            st[1] = vmax0

    @ti.kernel
    def reset_impulse(frc: NF2, st: NF1):
        for c, a in ti.ndrange(frc.shape[0], 12):
            frc[c, 6 + a] = 0.0
        st[3] = 0.0

    _K.update(step=step, begin=begin, reset_impulse=reset_impulse)
    return _K


# ------------------------------------------------------------------------------------------- engine

class _Material:
    __slots__ = ("model", "E", "nu", "density", "friction_deg", "cohesion", "hardening", "h", "volume_correction",
                 "dp_fit", "mu", "lam", "alpha", "eps_c", "wave_speed")

    def alpha_of(self, friction_deg: float) -> float:
        s = math.sin(max(friction_deg, 0.0) * math.pi / 180.0)
        if self.dp_fit == 1:
            A = s
        elif self.dp_fit == 2:
            A = 3.0 * s / math.sqrt(9.0 + 3.0 * s * s)
        else:
            A = 6.0 * s / (math.sqrt(3.0) * (3.0 - s))
        return math.sqrt(2.0) * A / 3.0


_DEV_FIELDS = ("x", "v", "S", "mat")
#: rows of the packed particle state S (32, N) behind each accessor, and the accessor shape per particle
_S_ROWS = {"C": (0, 9, (3, 3)), "F": (9, 18, (3, 3)), "tau": (18, 24, (6,)), "vc": (24, 25, ()), "q": (25, 26, ()),
           "mass": (30, 31, ()), "vol0": (31, 32, ())}


class TaichiMPMSolver:
    """Taichi MLS-MPM engine; constructor and methods as ``src.native._native.MPMSolver``
    (see :class:`src.native.engine_api.MPMEngine`)."""

    backend = "taichi"

    def __init__(self, lo, hi, dx, gravity):
        self.arch = ensure_taichi()
        self.device = self.arch
        self._kern = _kernels()
        if not dx > 0:
            raise ValueError("MPM: dx must be > 0")
        lo = np.asarray(lo, np.float64).reshape(3)
        hi = np.asarray(hi, np.float64).reshape(3)
        if not np.all(hi > lo):
            raise ValueError("MPM: need hi > lo on every axis")
        self._lo, self._hi, self._dx = lo, hi, float(dx)
        self._origin = lo - PAD * self._dx
        n = [int(math.ceil((hi[a] - lo[a]) / self._dx - 1e-9)) + 1 + 2 * PAD for a in range(3)]
        if float(n[0]) * n[1] * n[2] > 2.0e9:
            raise ValueError("MPM: grid too large")
        self._n = tuple(n)
        # wall nodes decided on integer indices, in double exactly as the C++ engine compares positions
        eps = 1e-9 * self._dx
        ilo, ihi = [], []
        for a in range(3):
            i = np.arange(n[a])
            pos = self._origin[a] + i * self._dx
            on_lo = np.nonzero(pos <= lo[a] + eps)[0]
            on_hi = np.nonzero(pos >= hi[a] - eps)[0]
            ilo.append(int(on_lo.max()) if len(on_lo) else -1)
            ihi.append(int(on_hi.min()) if len(on_hi) else n[a] + 1)
        self._ilo, self._ihi = tuple(ilo), tuple(ihi)
        self._gravity = np.asarray(gravity, np.float64).reshape(3)
        self.materials: list[_Material] = []
        self._mats_dev = None
        self._N = 0
        self._dev: dict = {}
        self._grid = ti.Vector.ndarray(4, ti.f32, shape=(n[2], n[1], n[0]))
        self._grid_fresh = True  # zero grid before the first step
        self._boxes = Boxes()
        self._col_dev = ti.ndarray(ti.f32, shape=(1, 32))
        self._col_dirty = True
        self._wall_type = [2] * 6
        self._wall_mu = [0.5] * 6
        self._args = None
        self._par = ti.ndarray(ti.f32, shape=(40,))
        self._par_np = np.zeros(40, np.float32)
        self._cache: dict = {}
        self._frc = None
        self._alloc_forces(0)
        self._st = ti.ndarray(ti.f32, shape=(16,))
        self._st.fill(0.0)
        self._ist = ti.ndarray(ti.i32, shape=(4,))
        self._ist.fill(0)
        self._grid.fill(0.0)
        self._since_upload = 0
        self._last_vmax = 0.0
        self._time = 0.0
        self._steps = 0
        self._acc_time = 0.0
        self._t = (0.0, 0.0, 0.0, 0.0)
        self._mirror: dict[str, np.ndarray] = {}
        self._pristine: dict[str, np.ndarray] = {}  # mirrors as downloaded, to skip uploading unchanged ones
        self._handed: set[str] = set()
        self._grid_mirror = None

    # ------------------------------------------------------------------ setup
    def _alloc_forces(self, K: int) -> None:
        """per-step reduction bins and the device force accumulators (K colliders + the walls); the wall
        impulse is kept when the number of colliders changes (as the C++ engine)"""
        old = self._frc.to_numpy() if getattr(self, "_frc", None) is not None else None
        self._K = K
        self._acc = ti.ndarray(ti.f32, shape=(NBINS, 6 * K + 3))
        self._acc.fill(0.0)
        self._out = ti.ndarray(ti.f32, shape=(1 + 6 * K + 3,))
        frc = np.zeros((K + 1, 18), np.float32)
        if old is not None:
            frc[K] = old[-1]
        self._frc = ti.ndarray(ti.f32, shape=(K + 1, 18))
        self._frc.from_numpy(frc)
        self._cache.pop("frc", None)

    def add_material(self, model, E, nu, density, friction_deg, cohesion, hardening, h0, h1, h2, h3,
                     volume_correction, dp_fit=0) -> int:
        if E <= 0 or density <= 0 or nu <= -1.0 or nu >= 0.5:
            raise ValueError("MPM material: need E > 0, density > 0, -1 < nu < 0.5")
        if dp_fit < 0 or dp_fit > 2:
            raise ValueError("MPM material: dp_fit must be 0, 1 or 2")
        m = _Material()
        m.model, m.E, m.nu, m.density = int(model), float(E), float(nu), float(density)
        m.friction_deg, m.cohesion, m.hardening = float(friction_deg), float(cohesion), bool(hardening)
        m.h = (float(h0), float(h1), float(h2), float(h3))
        m.volume_correction, m.dp_fit = bool(volume_correction), int(dp_fit)
        m.mu = m.E / (2.0 * (1.0 + m.nu))
        m.lam = m.E * m.nu / ((1.0 + m.nu) * (1.0 - 2.0 * m.nu))
        m.alpha = m.alpha_of(m.friction_deg)
        m.eps_c = m.cohesion / (3.0 * m.lam + 2.0 * m.mu)
        m.wave_speed = math.sqrt((m.lam + 2.0 * m.mu) / m.density)
        self.materials.append(m)
        tab = np.zeros((len(self.materials), 16), np.float32)
        for i, mm in enumerate(self.materials):
            tab[i, :12] = (mm.model, mm.mu, mm.lam, mm.alpha, mm.eps_c, float(mm.hardening), *mm.h,
                           float(mm.volume_correction), mm.dp_fit)
        self._mats_dev = ti.ndarray(ti.f32, shape=tab.shape)
        self._mats_dev.from_numpy(tab)
        return len(self.materials) - 1

    def _new_arrays(self, N: int) -> dict:
        return {"x": ti.Vector.ndarray(3, ti.f32, shape=(N,)), "v": ti.Vector.ndarray(3, ti.f32, shape=(N,)),
                "S": ti.ndarray(ti.f32, shape=(32, N)), "mat": ti.ndarray(ti.i32, shape=(N,))}

    def _dummy(self) -> dict:
        if getattr(self, "_dummy_arrays", None) is None:
            self._dummy_arrays = self._new_arrays(1)
        return self._dummy_arrays

    def _dummy_mats(self):
        if getattr(self, "_dummy_mat_table", None) is None:
            self._dummy_mat_table = ti.ndarray(ti.f32, shape=(1, 16))
            self._dummy_mat_table.fill(0.0)
        return self._dummy_mat_table

    def add_particles(self, x, v, vol, mat) -> None:
        if mat < 0 or mat >= len(self.materials):
            raise ValueError("MPM: unknown material id")
        x = np.asarray(x, np.float32).reshape(-1, 3)
        n = len(x)
        vol = np.asarray(vol, np.float32).reshape(-1)
        if len(vol) != n:
            raise ValueError("vol must be (n,) float32")
        v = np.zeros((n, 3), np.float32) if v is None else np.asarray(v, np.float32).reshape(n, 3)
        if n == 0:
            return
        mm = self.materials[mat]
        S = np.zeros((32, n), np.float32)
        S[9] = S[13] = S[17] = 1.0                 # F = I
        S[26] = 1.0                                # SVD warm start: identity quaternion
        S[30] = (mm.density * vol.astype(np.float64)).astype(np.float32)
        S[31] = vol
        new = {"x": x, "v": v, "S": S, "mat": np.full(n, mat, np.int32)}
        self._upload_mirrors()
        N = self._N + n
        dev = self._new_arrays(N)
        for k in _DEV_FIELDS:
            arr = new[k]
            if self._N:
                old = self._dev[k].to_numpy()
                arr = np.concatenate([old, arr], axis=1 if k == "S" else 0)
            dev[k].from_numpy(np.ascontiguousarray(arr))
        self._dev = dev
        self._N = N
        self._invalidate()

    def set_colliders(self, centers, rotations, half_extents, velocity, omega, friction, type, padding) -> None:
        K_old = self._boxes.K
        K = self._boxes.set(centers, rotations, half_extents, velocity, omega, friction, type, padding)
        if K != K_old:
            self._alloc_forces(K)
        self._col_dirty = True

    def collider_state(self):
        return self._boxes.state()

    def _packed_colliders(self) -> np.ndarray:
        """collider rows for the kernels; for each box axis that is a world axis exact tables of |q| - h and
        of the sign of q at the grid nodes, evaluated in double as the C++ engine does (so a node exactly on
        a face is decided as there)"""
        b = self._boxes
        nm = max(self._n)
        pk = b.packed(extra=6 * nm)
        for k in range(b.K):
            for bb, m in enumerate(b.table_axes(k)):
                if m is None:  # float32 on the device (the box moves along this axis or turns)
                    pk[k, 25 + bb] = -1.0
                    continue
                _, a, sgn = m
                pos = self._origin[a] + np.arange(self._n[a]) * self._dx
                diff = pos - b.c[k][a]
                pk[k, 32 + bb * nm:32 + bb * nm + self._n[a]] = np.abs(diff) - b.h[k][bb]
                pk[k, 32 + (3 + bb) * nm:32 + (3 + bb) * nm + self._n[a]] = np.where(sgn * diff >= 0.0, 1.0, -1.0)
        return pk

    def set_wall(self, face, type, friction) -> None:
        if face < 0 or face > 5:
            raise ValueError("MPM: wall face must be 0..5")
        if type < 0 or type > 2:
            raise ValueError("MPM: wall type must be 0 (sticky), 1 (slip), 2 (separate)")
        self._wall_type[face] = int(type)
        self._wall_mu[face] = float(friction)
        self._args = None

    def set_gravity(self, g) -> None:
        self._gravity = np.asarray(g, np.float64).reshape(3)
        self._args = None

    # ------------------------------------------------------------------ mirrors
    def _upload_mirrors(self) -> None:
        """write-back of the mirrors handed out since the last step, only those that were changed (an
        upload waits for the device, 0.5 ms and more on Vulkan / Metal)"""
        if self._handed:
            for k in self._handed:
                if k in ("x", "v", "S") and k in self._mirror:
                    a = self._mirror[k]
                    if not np.array_equal(a, self._pristine.get(k)):
                        self._dev[k].from_numpy(np.ascontiguousarray(a))
                        self._pristine[k] = a.copy()
            self._handed.clear()

    def _invalidate(self) -> None:
        self._mirror.clear()
        self._pristine.clear()
        self._handed.clear()
        self._grid_mirror = None

    def _host(self, key: str) -> np.ndarray:
        a = self._mirror.get(key)
        if a is None:
            a = self._dev[key].to_numpy()
            self._mirror[key] = a
            if key in ("x", "v", "S"):
                self._pristine[key] = a.copy()
        return a

    def _field(self, name: str) -> np.ndarray:
        if name in ("x", "v", "mat"):
            if self._N == 0:
                return np.zeros((0, 3) if name != "mat" else (0,), np.int32 if name == "mat" else np.float32)
            a = self._host(name)
            if name != "mat":
                self._handed.add(name)
            return a
        r0, r1, shp = _S_ROWS[name]
        if self._N == 0:
            return np.zeros((0,) + shp, np.float32)
        view = self._mirror.get(name)
        if view is None:  # a view into the host copy of S, so writes reach the device at the next step
            S = self._host("S")
            view = S.T[:, r0] if r1 - r0 == 1 else S.T[:, r0:r1].reshape((self._N,) + shp)
            self._mirror[name] = view
        self._handed.add("S")
        return view

    def x(self):
        return self._field("x")

    def v(self):
        return self._field("v")

    def C(self):
        return self._field("C")

    def F(self):
        return self._field("F")

    def tau(self):
        return self._field("tau")

    def vc(self):
        return self._field("vc")

    def q(self):
        return self._field("q")

    def mass(self):
        return self._field("mass")

    def vol0(self):
        return self._field("vol0")

    def mat(self):
        return self._field("mat")

    def grid(self):
        if self._grid_mirror is None:
            self._grid_mirror = self._grid.to_numpy()
        return self._grid_mirror

    # ------------------------------------------------------------------ stepping
    def _state(self, key: str) -> np.ndarray:
        """device scalars / force accumulators, read on demand (waits for the device)"""
        a = self._cache.get(key)
        if a is None:
            a = {"st": self._st, "ist": self._ist, "frc": self._frc}[key].to_numpy()
            self._cache[key] = a
        return a

    def _box_speed_bound(self) -> float:
        b = self._boxes
        vb = 0.0
        for k in range(b.K):
            vb = max(vb, float(np.linalg.norm(b.v[k]) + np.linalg.norm(b.w[k]) * np.linalg.norm(b.h[k])))
        return vb

    def _host_vmax(self) -> float:
        if self._N == 0:
            return 0.0
        vv = self._host("v")
        return float(np.sqrt(np.max(np.sum(vv.astype(np.float64) ** 2, axis=1)))) if len(vv) else 0.0

    def suggest_dt(self, cfl) -> float:
        self._upload_mirrors()
        c = max((m.wave_speed for m in self.materials), default=0.0)
        vb = max(self.vmax, self._box_speed_bound())
        if self._steps == 0 and self._N:  # no G2P yet: the speed of the particle array
            vb = max(vb, self._host_vmax())
        return float(cfl) * self._dx / (c + vb + 1e-12)

    def _prepare(self) -> None:
        """upload what the host changed: write-back mirrors, colliders (also every 32 steps of moving
        colliders: the device integrates their poses in float32, the host in float64), parameters"""
        if not self.materials and self._N:
            raise RuntimeError("MPM: no material")
        self._upload_mirrors()
        K = self._boxes.K
        moving = K and self._boxes.moving()
        if self._col_dirty or (moving and self._since_upload >= 32):
            pk = self._packed_colliders()
            if tuple(self._col_dev.shape) != pk.shape:
                self._col_dev = ti.ndarray(ti.f32, shape=pk.shape)
            self._col_dev.from_numpy(pk)
            self._col_dirty = False
            self._since_upload = 0
        par = self._par_np.copy()
        par[0:3], par[3:6], par[6:9] = self._origin, self._lo - self._dx, self._hi + self._dx
        par[9:12], par[12], par[13] = self._gravity, 1.0 / self._dx, self._dx
        par[14:20], par[20:23], par[23:26], par[26:32] = self._wall_mu, self._ilo, self._ihi, self._wall_type
        if self._args is None or not np.array_equal(par, self._par_np):
            self._par.from_numpy(par)
            self._par_np = par
            self._args = True

    def _launch(self, dt_in: float) -> None:
        d = self._dev if self._N else self._dummy()
        self._kern["step"](self._N, d["x"], d["v"], d["S"], d["mat"],
                           self._mats_dev if self._mats_dev is not None else self._dummy_mats(), self._grid,
                           self._col_dev, self._acc, self._out, self._frc, self._st, self._ist, self._par,
                           self._boxes.K, dt_in)

    def _after_steps(self, T: float, n: int) -> None:
        self._boxes.integrate(T)  # constant velocities: the same pose as n float64 sub-steps (to round-off)
        if self._boxes.K and self._boxes.moving():
            self._since_upload += n
        self._time += T
        self._acc_time += T
        self._steps += n
        self._invalidate()
        self._cache.clear()

    def step(self, dt) -> None:
        dt = float(dt)
        if not dt > 0:
            raise ValueError("MPM: dt must be > 0")
        t0 = time.perf_counter()
        self._prepare()
        t1 = time.perf_counter()
        self._launch(dt)
        t2 = time.perf_counter()
        self._after_steps(dt, 1)
        self._t = (t1 - t0, t2 - t1, 0.0, 0.0)

    def advance(self, T, cfl, max_dt) -> int:
        """sub-steps as MPMSolver::advance; the time step and the remainder rule are evaluated on the device,
        the host launches steps in chunks (estimated from the last time step) and waits once per chunk"""
        T = float(T)
        if not T * (1.0 - 1e-12) > 0.0:
            return 0
        t0 = time.perf_counter()
        self._prepare()
        first = self._steps == 0 and self._N > 0
        c = max((m.wave_speed for m in self.materials), default=0.0)
        vbox = self._box_speed_bound()
        vmax0 = self._host_vmax() if first else 0.0
        self._kern["begin"](self._st, self._ist, T, vmax0, int(first), float(cfl), float(max_dt), c, vbox)
        vm = vmax0 if first else self._last_vmax  # no wait for the device: the vmax read with the last chunk
        dt_est = min(float(cfl) * self._dx / (c + max(vm, vbox) + 1e-12), float(max_dt))
        t1 = time.perf_counter()
        rem, n = T, 0
        while True:
            nl = int(min(512, max(1, math.ceil(rem / max(dt_est, 1e-30))) + 1))
            for _ in range(nl):
                self._launch(0.0)
            st = self._st.to_numpy()  # the one wait per chunk
            rem, n = float(st[0]), int(round(float(st[10])))
            if rem <= T * 1e-12:
                break
            dt_est = float(st[2]) if st[4] else dt_est
        t2 = time.perf_counter()
        self._after_steps(T, n)
        self._last_vmax = float(st[1])
        self._cache["st"] = st
        self._t = (t1 - t0, t2 - t1, 0.0, 0.0)
        return n

    def synchronize(self) -> None:
        """block until all launched work is done (optional engine API; accessors wait by themselves)"""
        ti.sync()

    def reset_force_accumulators(self) -> None:
        self._kern["reset_impulse"](self._frc, self._st)
        self._cache.pop("frc", None)
        self._acc_time = 0.0

    # ------------------------------------------------------------------ scalar state
    @property
    def num_particles(self) -> int:
        return self._N

    @property
    def time(self) -> float:
        return self._time

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def acc_time(self) -> float:
        return self._acc_time

    @property
    def dx(self) -> float:
        return self._dx

    @property
    def grid_shape(self):
        return self._n

    @property
    def origin(self):
        return tuple(float(a) for a in self._origin)

    @property
    def lo(self):
        return tuple(float(a) for a in self._lo)

    @property
    def hi(self):
        return tuple(float(a) for a in self._hi)

    @property
    def vmax(self) -> float:
        return float(self._state("st")[1])

    @property
    def timings(self):
        """host times of the last ``step`` / ``advance`` [s], as (bin, p2g, grid, g2p): "bin" uploads and
        set-up, "p2g" the launches of the fused step kernels including the waits for the device (advance:
        once per chunk of steps); "grid" and "g2p" are 0 (the device phases are not timed separately)."""
        return self._t

    def wave_speed(self, mat) -> float:
        return self.materials[mat].wave_speed

    def alpha(self, mat) -> float:
        return self.materials[mat].alpha

    # ------------------------------------------------------------------ forces (float64 copies)
    def collider_force_last(self):
        return self._state("frc")[:-1, 0:3].astype(np.float64)

    def collider_torque_last(self):
        return self._state("frc")[:-1, 3:6].astype(np.float64)

    def collider_impulse(self):
        f = self._state("frc").astype(np.float64)
        return f[:-1, 6:9] + f[:-1, 12:15]

    def collider_angular_impulse(self):
        f = self._state("frc").astype(np.float64)
        return f[:-1, 9:12] + f[:-1, 15:18]

    def wall_force_last(self):
        return tuple(float(a) for a in self._state("frc")[-1, 0:3])

    def wall_impulse(self):
        f = self._state("frc").astype(np.float64)
        return tuple(float(a) for a in f[-1, 6:9] + f[-1, 12:15])


__all__ = ["ARCH_ENV", "Boxes", "TaichiMPMSolver", "available", "device_name", "ensure_taichi", "set_arch"]
