"""Taichi drawables of the granular and liquid materials (:mod:`.raster`, the fallback backend).

* :class:`TiParticles`: particle spheres splatted straight into the visibility buffer of the
  rasteriser. One thread per particle covers the conservative screen box of its sphere, intersects
  each sample's camera ray with the sphere (closest-approach form, so sub-millimetre grains keep
  their precision in float32) and ``atomic_min``\\ s the hit depth with the particle's id, in the
  same 64-bit key as the triangles: particles and meshes occlude each other exactly. The shading
  kernel recomputes the hit of the winning particle per sample and lights it like the meshes (key
  light with the shadow map, fill, head light, ambient). Shadow pass: discs with the depth of the
  sphere's front cap splatted into the shadow map.
* :class:`TiFluid`: the free-surface mesh as an ordinary :class:`~.raster.GpuMesh` whose buffers
  have spare capacity (unused triangles are degenerate and skipped), so a changing triangle count
  does not reallocate every frame. Translucent water is drawn see-through with the screen-door
  stipple of the rasteriser (50 % after supersampling, no blending, no shadow); the clear-water look
  covers the even rows instead of the glass's checker squares, so water in a glass cup stays visible.

Colours are computed on the host (:func:`~src.rendering.particles.particle_colors`).
"""


import numpy as np
import taichi as ti

from .particles import ParticleSet, particle_colors
from .raster import (C2, F1, F2, I2, K2, KEY_EMPTY, V3, GpuMesh, _key, _mat3, _nd, _shadow_lit, _v3)
from .meshes import TriMesh
from .scene_params import (FLAG_STIPPLE, FLAG_STIPPLE_ROWS, P_AMB, P_CAM, P_CX, P_CY, P_FILLC, P_FILLD, P_FX, P_FY, P_HEADC,
                           P_HEADS, P_KEYC, P_KEYD, P_KEYS, P_L, P_LO, P_NEAR, P_R, P_T, Material)


@ti.func
def _light(P: ti.template(), smap: ti.template(), p, n0, a, spec, shin):
    """Shaded colour at ``p`` (unit normal ``n0``, albedo ``a``): the lighting of :func:`.raster.k_shade`."""
    cam = _v3(P, P_CAM)
    vdir = (cam - p).normalized(1e-20)
    n = n0
    if n.dot(vdir) < 0.0:
        n = -n
    kd = _v3(P, P_KEYD)
    fd = _v3(P, P_FILLD)
    lit = 0.0
    ndl = n.dot(kd)
    if ndl > 0.0:
        lit = _shadow_lit(P, smap, p, n)
    diff = _v3(P, P_AMB) + _v3(P, P_HEADC) * ti.max(n.dot(vdir), 0.0) \
        + _v3(P, P_KEYC) * ti.max(ndl, 0.0) * lit + _v3(P, P_FILLC) * ti.max(n.dot(fd), 0.0)
    h = (kd + vdir).normalized(1e-20)
    sp = P[P_KEYS] * spec * ti.pow(ti.max(n.dot(h), 0.0), shin) * lit * (1.0 if ndl > 0.0 else 0.0)
    sp += P[P_HEADS] * spec * ti.pow(ti.max(n.dot(vdir), 0.0), shin)
    return ti.math.clamp(a * diff + sp, 0.0, 1.0)


@ti.func
def _ray(x, y, fx, fy, cx, cy):
    return ti.math.vec3((x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, 1.0).normalized()


@ti.kernel
def k_splat(pos: V3, rad: F1, n: ti.i32, off: ti.i32, P: F1, W: ti.i32, H: ti.i32, minpx: ti.f32, key: K2):
    R, t = _mat3(P, P_R), _v3(P, P_T)
    fx, fy, cx, cy, near = P[P_FX], P[P_FY], P[P_CX], P[P_CY], P[P_NEAR]
    for i in range(n):
        c = R @ pos[i] + t
        r = ti.max(rad[i], minpx * c.z / fy)
        if c.z - r < near:
            continue
        za, zb = c.z - r, c.z + r
        u0 = fx * ti.min((c.x - r) / za, (c.x - r) / zb) + cx
        u1 = fx * ti.max((c.x + r) / za, (c.x + r) / zb) + cx
        v0 = fy * ti.min((c.y - r) / za, (c.y - r) / zb) + cy
        v1 = fy * ti.max((c.y + r) / za, (c.y + r) / zb) + cy
        x0 = ti.max(0, ti.cast(ti.ceil(ti.max(u0, -2.0) - 0.5), ti.i32))
        x1 = ti.min(W - 1, ti.cast(ti.floor(ti.min(u1, W + 2.0) - 0.5), ti.i32))
        y0 = ti.max(0, ti.cast(ti.ceil(ti.max(v0, -2.0) - 0.5), ti.i32))
        y1 = ti.min(H - 1, ti.cast(ti.floor(ti.min(v1, H + 2.0) - 0.5), ti.i32))
        r2 = r * r
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                d = _ray(x, y, fx, fy, cx, cy)
                tc = d.dot(c)
                e = c - tc * d
                d2 = e.dot(e)
                if d2 <= r2:
                    z = (tc - ti.sqrt(r2 - d2)) * d.z
                    if z >= near:
                        ti.atomic_min(key[y, x], _key(z, off + i))


@ti.kernel
def k_shade_particles(key: K2, pos: V3, rad: F1, col: V3, n: ti.i32, off: ti.i32, minpx: ti.f32, spec: ti.f32,
                      shin: ti.f32, lab: ti.i32, smap: F2, P: F1, color: C2, label: I2):
    R, t = _mat3(P, P_R), _v3(P, P_T)
    fx, fy, cx, cy = P[P_FX], P[P_FY], P[P_CX], P[P_CY]
    Rt = R.transpose()
    for y, x in key:
        kk = key[y, x]
        if kk == ti.i64(KEY_EMPTY):
            continue
        i = ti.cast(kk & ti.i64(0xFFFFFFFF), ti.i32) - off
        if i < 0 or i >= n:
            continue
        c = R @ pos[i] + t
        r = ti.max(rad[i], minpx * c.z / fy)
        d = _ray(x, y, fx, fy, cx, cy)
        tc = d.dot(c)
        e = c - tc * d
        d2 = ti.min(e.dot(e), r * r)
        loc = -ti.sqrt(r * r - d2) * d - e  # hit point relative to the centre (camera axes)
        nw = Rt @ (loc / r)
        p = pos[i] + Rt @ loc
        color[y, x] = _light(P, smap, p, nw, col[i], spec, shin)
        label[y, x] = lab


@ti.kernel
def k_shadow_particles(pos: V3, rad: F1, n: ti.i32, P: F1, S: ti.i32, lscale: ti.f32, smap: F2):
    L, Lo = _mat3(P, P_L), _v3(P, P_LO)
    for i in range(n):
        s = L @ pos[i] - Lo
        r = rad[i]
        rt = r * lscale
        h = ti.max(rt, 0.75)
        x0 = ti.max(0, ti.cast(ti.ceil(s.x - h - 0.5), ti.i32))
        x1 = ti.min(S - 1, ti.cast(ti.floor(s.x + h - 0.5), ti.i32))
        y0 = ti.max(0, ti.cast(ti.ceil(s.y - h - 0.5), ti.i32))
        y1 = ti.min(S - 1, ti.cast(ti.floor(s.y + h - 0.5), ti.i32))
        rt2 = ti.max(rt * rt, 1e-12)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                qx, qy = x + 0.5 - s.x, y + 0.5 - s.y
                q2 = qx * qx + qy * qy
                if q2 <= ti.max(rt2, 0.5625):
                    ti.atomic_min(smap[y, x], s.z - r * ti.sqrt(ti.max(1.0 - q2 / rt2, 0.0)))


class TiParticles:
    """A :class:`~src.rendering.particles.ParticleSet` for the Taichi backend (module docstring)."""

    custom_ti = True
    translucent = False

    def __init__(self, label: int = 0) -> None:
        self.material = Material(specular=0.1, shininess=16.0, label=int(label))
        self.n = 0
        self.ps: ParticleSet | None = None
        self.plain = False
        self._ver = 0
        self._col_key = None
        self.pos = self.rad = self.col = None

    @property
    def nf(self) -> int:  # ids taken in the visibility buffer
        return self.n

    def _alloc(self, n: int) -> None:
        m = max(n, 1)
        self.pos = _nd(ti.math.vec3, m)
        self.rad = _nd(ti.f32, m)
        self.col = _nd(ti.math.vec3, m)
        self._cap = n
        self._rad_key = None

    def set(self, ps: ParticleSet) -> None:
        self.ps = ps
        n = len(ps)
        if self.pos is None or n != self._cap:
            self._alloc(n)
        self.n = n
        self._ver += 1
        if n:
            self.pos.from_numpy(np.ascontiguousarray(np.asarray(ps.positions, np.float32).reshape(n, 3)))
            rk = float(ps.radius) if ps.radius_is_uniform else None
            if rk is None or rk != self._rad_key:
                self.rad.from_numpy(ps.radii())
                self._rad_key = rk
        self.material.specular, self.material.shininess = float(ps.specular), float(ps.shininess)

    def set_style(self, plain: bool) -> None:
        self.plain = bool(plain)

    def _colors(self) -> None:
        ps = self.ps
        mode = ps.color_mode(self.plain)
        key = (mode, self.n, tuple(ps.rgb), float(ps.color_jitter)) if mode == "uniform" else (mode, self._ver)
        if key != self._col_key:
            self.col.from_numpy(particle_colors(ps, self.plain))
            self._col_key = key

    def raster_ti(self, rz, key, off: int, W: int, H: int, ss: int) -> None:
        if self.n:
            k_splat(self.pos, self.rad, self.n, off, rz.P, W, H, float(self.ps.min_pixels) * ss, key)
            self._ss = ss

    def shade_ti(self, rz, key, off: int, smap, color, label) -> None:
        if not self.n:
            return
        self._colors()
        mt = self.material
        k_shade_particles(key, self.pos, self.rad, self.col, self.n, off, float(self.ps.min_pixels) * self._ss,
                          mt.specular, mt.shininess, mt.label, smap, rz.P, color, label)

    def shadow_ti(self, rz, smap) -> None:
        if not self.n or not self.ps.cast_shadows:
            return
        L = rz.P.to_numpy()[P_L:P_L + 3]
        k_shadow_particles(self.pos, self.rad, self.n, rz.P, rz.shadow_res, float(np.linalg.norm(L)), smap)


class TiFluid(GpuMesh):
    """A free-surface mesh for the Taichi backend: a :class:`~.raster.GpuMesh` with spare capacity
    (module docstring)."""

    translucent = False  # screen-door see-through, drawn with the opaque meshes

    def __init__(self, label: int = 0) -> None:
        self._label = int(label)
        self._make(1024, 2048)
        self.nv_used = self.nf_used = 0

    def _make(self, cap_v: int, cap_f: int) -> None:
        z = np.zeros((cap_v, 3), np.float32)
        super().__init__(TriMesh(z, np.zeros((cap_f, 3), np.int64), z.copy()),
                         material=Material(specular=0.9, shininess=96.0, label=self._label))

    def set_mesh(self, V, F, N, colors, *, alpha: float, specular: float, shininess: float) -> None:
        V = np.asarray(V, np.float32).reshape(-1, 3)
        F = np.asarray(F, np.int32).reshape(-1, 3)
        nv, nf = len(V), len(F)
        if nv > self.nv or nf > self.nf:
            self._make(max(int(1.5 * nv), self.nv), max(int(1.5 * nf), self.nf))
        Vp = np.zeros((self.nv, 3), np.float32)
        Np = np.zeros((self.nv, 3), np.float32)
        Fp = np.zeros((self.nf, 3), np.int32)
        Vp[:nv], Np[:nv], Fp[:nf] = V, np.asarray(N, np.float32).reshape(-1, 3), F
        self.nv_used, self.nf_used = nv, nf
        self.set_vertices(Vp, Np)
        self.set_faces(Fp)
        self.set_colors(colors)
        mt = self.material
        mt.specular, mt.shininess = float(specular), float(shininess)
        mt.flags = (mt.flags | FLAG_STIPPLE) if alpha < 1.0 else (mt.flags & ~FLAG_STIPPLE)

    def set_look(self, look: str, *, absorption=None, field=None) -> None:
        """``"water"``: the screen door on the even rows instead of the checker squares of the glass
        containers, so water seen through glass still shows on a quarter of the samples
        (``absorption`` and ``field`` are for the OpenGL backend)."""
        del absorption, field
        mt = self.material
        mt.flags = (mt.flags | FLAG_STIPPLE_ROWS) if look == "water" else (mt.flags & ~FLAG_STIPPLE_ROWS)

    def set_colors(self, c) -> None:
        c = np.asarray(c, np.float32)
        if c.ndim == 2 and len(c) != self.nv:
            cp = np.ones((self.nv, 3), np.float32)
            cp[:len(c)] = c
            c = cp
        super().set_colors(c)
