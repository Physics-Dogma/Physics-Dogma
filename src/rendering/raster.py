"""GPU triangle rasteriser written as Taichi kernels (no external rendering engine).

Pipeline of one view (all on the GPU, Taichi ``ndarray`` buffers):

1. **Visibility.** Every triangle is intersected with the camera rays of the pixels inside its
   screen bounding box. Barycentric weights come from homogeneous edge functions in camera space
   (``w_i = (c_j × c_k) · d`` for the pixel ray ``d``), so they are perspective-correct and
   triangles crossing the near plane need no clipping (their bounding box is taken from the part
   in front of it). Depth and triangle id are packed into one 64-bit key, ``atomic_min`` gives the
   nearest triangle per sample (a visibility buffer). Triangles covering many samples are queued
   and drawn one image row per thread, so a large floor polygon does not stall a single thread.
2. **Shading.** Per sample: attributes interpolated with the barycentrics (position, normal,
   colour, texture coordinates, a colour-map scalar), Blinn–Phong with a key light (shadow map,
   percentage-closer filtering), a fill light, a head light and ambient; textures sampled
   bilinearly; a sky gradient behind everything.
3. **Resolve.** Supersampled image averaged down (anti-aliasing), labels from the centre sample.

Pixel convention: ``u`` right, ``v`` down, origin at the top-left image corner, pixel ``(i, j)``
covers ``[i, i+1) × [j, j+1)`` with its centre at ``(i + 0.5, j + 0.5)`` (as
:meth:`src.visualization.camera.ObservationCamera.project`).

The shadow map is an orthographic depth image along the key light direction, drawn with the
same two-level scheme.

Particle spheres (:mod:`.raster_particles`, ``custom_ti`` drawables) are splatted into the same
visibility buffer and shadow map, with their own id range.
"""


import numpy as np
import taichi as ti

from .meshes import TriMesh
from .scene_params import (FLAG_CHECKER, FLAG_CMAP, FLAG_FLAT, FLAG_STIPPLE, FLAG_STIPPLE_ROWS, FLAG_TEXTURE,  # noqa: F401
                           P_AMB, P_CAM, P_CHK, P_CHK1, P_CHK2, P_CX, P_CY, P_FILLC, P_FILLD, P_FX, P_FY,
                           P_HEADC, P_HEADS, P_KEYC, P_KEYD, P_KEYS, P_L, P_LO, P_NEAR, P_R, P_SBIAS,
                           P_SIZE, P_SKYB, P_SKYT, P_SOFF, P_SON, P_SPCF, P_SRES, P_T, Material)

KEY_EMPTY = 0x7FFFFFFFFFFFFFFF
BIG_AREA = 1024  # samples; larger triangles are drawn row-parallel

V3 = ti.types.ndarray(dtype=ti.math.vec3, ndim=1)
V2 = ti.types.ndarray(dtype=ti.math.vec2, ndim=1)
I3 = ti.types.ndarray(dtype=ti.math.ivec3, ndim=1)
I4 = ti.types.ndarray(dtype=ti.math.ivec4, ndim=1)
F1 = ti.types.ndarray(dtype=ti.f32, ndim=1)
I1 = ti.types.ndarray(dtype=ti.i32, ndim=1)
M4 = ti.types.ndarray(dtype=ti.math.mat4, ndim=1)
K2 = ti.types.ndarray(dtype=ti.i64, ndim=2)
F2 = ti.types.ndarray(dtype=ti.f32, ndim=2)
I2 = ti.types.ndarray(dtype=ti.i32, ndim=2)
C2 = ti.types.ndarray(dtype=ti.math.vec3, ndim=2)
U3 = ti.types.ndarray(dtype=ti.u8, ndim=3)



# ------------------------------------------------------------------ helpers
@ti.func
def _mat3(P: ti.template(), o):
    return ti.math.mat3(P[o], P[o + 1], P[o + 2], P[o + 3], P[o + 4], P[o + 5], P[o + 6], P[o + 7], P[o + 8])


@ti.func
def _v3(P: ti.template(), o):
    return ti.math.vec3(P[o], P[o + 1], P[o + 2])


@ti.func
def _grow(b, p, fx, fy, cx, cy):
    u = fx * p.x / p.z + cx
    v = fy * p.y / p.z + cy
    return ti.math.vec4(ti.min(b.x, u), ti.max(b.y, u), ti.min(b.z, v), ti.max(b.w, v))


@ti.func
def _clip_grow(b, a, c, near, fx, fy, cx, cy):
    """Grow the box by vertex ``a`` (if in front of the near plane) and by the crossing of edge a–c."""
    out = b
    if a.z >= near:
        out = _grow(out, a, fx, fy, cx, cy)
    if (a.z - near) * (c.z - near) < 0.0:
        s = (near - a.z) / (c.z - a.z)
        out = _grow(out, a + s * (c - a), fx, fy, cx, cy)
    return out


@ti.func
def _bbox(c0, c1, c2, near, fx, fy, cx, cy, W, H):
    b = ti.math.vec4(1e30, -1e30, 1e30, -1e30)
    b = _clip_grow(b, c0, c1, near, fx, fy, cx, cy)
    b = _clip_grow(b, c1, c2, near, fx, fy, cx, cy)
    b = _clip_grow(b, c2, c0, near, fx, fy, cx, cy)
    r = ti.math.ivec4(0, -1, 0, -1)
    if b.x <= b.y and b.z <= b.w:
        bx = ti.math.clamp(b.x, -2.0, W + 2.0)
        by = ti.math.clamp(b.y, -2.0, W + 2.0)
        bz = ti.math.clamp(b.z, -2.0, H + 2.0)
        bw = ti.math.clamp(b.w, -2.0, H + 2.0)
        r = ti.math.ivec4(ti.max(0, ti.cast(ti.ceil(bx - 0.5), ti.i32)), ti.min(W - 1, ti.cast(ti.floor(by - 0.5), ti.i32)),
                          ti.max(0, ti.cast(ti.ceil(bz - 0.5), ti.i32)), ti.min(H - 1, ti.cast(ti.floor(bw - 0.5), ti.i32)))
    return r


@ti.func
def _cam_tri(wpos: ti.template(), tri: ti.template(), f, R, t):
    i = tri[f]
    return R @ wpos[i.x] + t, R @ wpos[i.y] + t, R @ wpos[i.z] + t


@ti.func
def _bary(e0, e1, e2, vol, x, y, fx, fy, cx, cy, near):
    """Perspective-correct barycentrics and depth of pixel (x, y) on the triangle; ok = covered."""
    d = ti.math.vec3((x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, 1.0)
    w = ti.math.vec3(e0.dot(d), e1.dot(d), e2.dot(d))
    s = w.x + w.y + w.z
    ok = False
    z = 0.0
    b = ti.math.vec3(0.0)
    if s != 0.0:
        b = w / s
        z = vol / s
        ok = b.x >= 0.0 and b.y >= 0.0 and b.z >= 0.0 and z >= near
    return b, z, ok


@ti.func
def _key(z, gid):
    return (ti.cast(ti.bit_cast(z, ti.i32), ti.i64) << 32) | ti.cast(gid, ti.i64)


@ti.func
def _tri_setup(c0, c1, c2):
    e0, e1, e2 = c1.cross(c2), c2.cross(c0), c0.cross(c1)
    vol = c0.dot(e0)
    ok = ti.abs(vol) > 1e-12 * c0.norm() * c1.norm() * c2.norm() + 1e-30
    return e0, e1, e2, vol, ok


# ------------------------------------------------------------------ kernels
@ti.kernel
def k_transform(lpos: V3, lnrm: V3, body: I1, xf: M4, wpos: V3, wnrm: V3):
    for i in lpos:
        T = xf[body[i]]
        p = lpos[i]
        n = lnrm[i]
        wpos[i] = ti.math.vec3(T[0, 0] * p.x + T[0, 1] * p.y + T[0, 2] * p.z + T[0, 3],
                               T[1, 0] * p.x + T[1, 1] * p.y + T[1, 2] * p.z + T[1, 3],
                               T[2, 0] * p.x + T[2, 1] * p.y + T[2, 2] * p.z + T[2, 3])
        wnrm[i] = ti.math.vec3(T[0, 0] * n.x + T[0, 1] * n.y + T[0, 2] * n.z,
                               T[1, 0] * n.x + T[1, 1] * n.y + T[1, 2] * n.z,
                               T[2, 0] * n.x + T[2, 1] * n.y + T[2, 2] * n.z)


@ti.kernel
def k_clear_key(key: K2):
    for y, x in key:
        key[y, x] = ti.i64(KEY_EMPTY)


@ti.kernel
def k_clear_f(buf: F2, v: ti.f32):
    for y, x in buf:
        buf[y, x] = v


@ti.kernel
def k_copy_f(src: F2, dst: F2):
    for y, x in src:
        dst[y, x] = src[y, x]


@ti.kernel
def k_raster(wpos: V3, tri: I3, off: ti.i32, flags: ti.i32, P: F1, W: ti.i32, H: ti.i32, key: K2, big_tri: I1,
             big_box: I4, big_n: I1):
    R, t = _mat3(P, P_R), _v3(P, P_T)
    fx, fy, cx, cy, near = P[P_FX], P[P_FY], P[P_CX], P[P_CY], P[P_NEAR]
    zb = 0.004 if flags & FLAG_STIPPLE else 0.0  # see-through meshes win near-coincident surfaces
    rows = 1 if flags & FLAG_STIPPLE_ROWS else 0  # see-through mesh on the even rows, else the even checker squares
    for f in tri:
        c0, c1, c2 = _cam_tri(wpos, tri, f, R, t)
        if c0.z < near and c1.z < near and c2.z < near:
            continue
        bb = _bbox(c0, c1, c2, near, fx, fy, cx, cy, W, H)
        if bb.y < bb.x or bb.w < bb.z:
            continue
        e0, e1, e2, vol, ok = _tri_setup(c0, c1, c2)
        if not ok:
            continue
        if (bb.y - bb.x + 1) * (bb.w - bb.z + 1) > BIG_AREA:
            k = ti.atomic_add(big_n[0], 1)
            if k < big_tri.shape[0]:
                big_tri[k] = f
                big_box[k] = bb
            continue
        for y in range(bb.z, bb.w + 1):
            for x in range(bb.x, bb.y + 1):
                b, z, inside = _bary(e0, e1, e2, vol, x, y, fx, fy, cx, cy, near)
                if inside and not (flags & FLAG_STIPPLE and ((y if rows else x + y) & 1)):
                    ti.atomic_min(key[y, x], _key(z - zb, off + f))


@ti.kernel
def k_raster_big(wpos: V3, tri: I3, off: ti.i32, flags: ti.i32, P: F1, H: ti.i32, key: K2, big_tri: I1, big_box: I4,
                 n: ti.i32):
    R, t = _mat3(P, P_R), _v3(P, P_T)
    fx, fy, cx, cy, near = P[P_FX], P[P_FY], P[P_CX], P[P_CY], P[P_NEAR]
    zb = 0.004 if flags & FLAG_STIPPLE else 0.0
    rows = 1 if flags & FLAG_STIPPLE_ROWS else 0
    for k, y in ti.ndrange(n, H):
        bb = big_box[k]
        if y < bb.z or y > bb.w:
            continue
        f = big_tri[k]
        c0, c1, c2 = _cam_tri(wpos, tri, f, R, t)
        e0, e1, e2, vol, ok = _tri_setup(c0, c1, c2)
        for x in range(bb.x, bb.y + 1):
            b, z, inside = _bary(e0, e1, e2, vol, x, y, fx, fy, cx, cy, near)
            if inside and not (flags & FLAG_STIPPLE and ((y if rows else x + y) & 1)):
                ti.atomic_min(key[y, x], _key(z - zb, off + f))


# shadow map: orthographic along the key light; light-space coordinates s = L p − Lo (texels, texels, metres)
@ti.func
def _light_tri(wpos: ti.template(), tri: ti.template(), f, L, Lo):
    i = tri[f]
    return L @ wpos[i.x] - Lo, L @ wpos[i.y] - Lo, L @ wpos[i.z] - Lo


@ti.func
def _shadow_px(s0, s1, s2, area, x, y, smap: ti.template()):
    px, py = x + 0.5, y + 0.5
    w0 = (s1.x - px) * (s2.y - py) - (s2.x - px) * (s1.y - py)
    w1 = (s2.x - px) * (s0.y - py) - (s0.x - px) * (s2.y - py)
    w2 = (s0.x - px) * (s1.y - py) - (s1.x - px) * (s0.y - py)
    b0, b1, b2 = w0 / area, w1 / area, w2 / area
    if b0 >= 0.0 and b1 >= 0.0 and b2 >= 0.0:
        ti.atomic_min(smap[y, x], b0 * s0.z + b1 * s1.z + b2 * s2.z)


@ti.kernel
def k_shadow(wpos: V3, tri: I3, P: F1, S: ti.i32, smap: F2, big_tri: I1, big_box: I4, big_n: I1):
    L, Lo = _mat3(P, P_L), _v3(P, P_LO)
    for f in tri:
        s0, s1, s2 = _light_tri(wpos, tri, f, L, Lo)
        area = (s1.x - s0.x) * (s2.y - s0.y) - (s2.x - s0.x) * (s1.y - s0.y)
        if ti.abs(area) < 1e-12:
            continue
        x0 = ti.max(0, ti.cast(ti.ceil(ti.min(s0.x, s1.x, s2.x) - 0.5), ti.i32))
        x1 = ti.min(S - 1, ti.cast(ti.floor(ti.max(s0.x, s1.x, s2.x) - 0.5), ti.i32))
        y0 = ti.max(0, ti.cast(ti.ceil(ti.min(s0.y, s1.y, s2.y) - 0.5), ti.i32))
        y1 = ti.min(S - 1, ti.cast(ti.floor(ti.max(s0.y, s1.y, s2.y) - 0.5), ti.i32))
        if x1 < x0 or y1 < y0:
            continue
        if (x1 - x0 + 1) * (y1 - y0 + 1) > BIG_AREA:
            k = ti.atomic_add(big_n[0], 1)
            if k < big_tri.shape[0]:
                big_tri[k] = f
                big_box[k] = ti.math.ivec4(x0, x1, y0, y1)
            continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                _shadow_px(s0, s1, s2, area, x, y, smap)


@ti.kernel
def k_shadow_big(wpos: V3, tri: I3, P: F1, S: ti.i32, smap: F2, big_tri: I1, big_box: I4, n: ti.i32):
    L, Lo = _mat3(P, P_L), _v3(P, P_LO)
    for k, y in ti.ndrange(n, S):
        bb = big_box[k]
        if y < bb.z or y > bb.w:
            continue
        f = big_tri[k]
        s0, s1, s2 = _light_tri(wpos, tri, f, L, Lo)
        area = (s1.x - s0.x) * (s2.y - s0.y) - (s2.x - s0.x) * (s1.y - s0.y)
        for x in range(bb.x, bb.y + 1):
            _shadow_px(s0, s1, s2, area, x, y, smap)


@ti.func
def _shadow_lit(P: ti.template(), smap: ti.template(), p, n):
    """Fraction of the key light reaching ``p`` (5 × 5 percentage-closer filter)."""
    lit = 1.0
    if P[P_SON] > 0.5:
        S = smap.shape[0]
        L, Lo = _mat3(P, P_L), _v3(P, P_LO)
        s = L @ (p + P[P_SOFF] * n) - Lo
        r = P[P_SPCF]
        acc = 0.0
        for j, i in ti.static(ti.ndrange(5, 5)):
            x = ti.cast(ti.floor(s.x + r * (i - 2) * 0.5), ti.i32)
            y = ti.cast(ti.floor(s.y + r * (j - 2) * 0.5), ti.i32)
            v = 1.0
            if 0 <= x < S and 0 <= y < S:
                if s.z - P[P_SBIAS] > smap[y, x]:
                    v = 0.0
            acc += v
        lit = acc / 25.0
    return lit


@ti.func
def _sky(P: ti.template(), d):
    t = ti.math.clamp(0.5 + 0.9 * d.z, 0.0, 1.0)
    return t * _v3(P, P_SKYT) + (1.0 - t) * _v3(P, P_SKYB)


@ti.kernel
def k_background(key: K2, P: F1, color: C2, label: I2):
    R, fx, fy, cx, cy = _mat3(P, P_R), P[P_FX], P[P_FY], P[P_CX], P[P_CY]
    for y, x in key:
        if key[y, x] == ti.i64(KEY_EMPTY):
            d = R.transpose() @ ti.math.vec3((x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, 1.0)
            color[y, x] = _sky(P, d.normalized())
            label[y, x] = 0


@ti.func
def _tex(tex: ti.template(), uv):
    Ht, Wt = tex.shape[0], tex.shape[1]
    u = uv.x - ti.floor(uv.x)
    v = uv.y - ti.floor(uv.y)
    fx = u * Wt - 0.5
    fy = (1.0 - v) * Ht - 0.5
    x0 = ti.cast(ti.floor(fx), ti.i32)
    y0 = ti.cast(ti.floor(fy), ti.i32)
    ax, ay = fx - x0, fy - y0
    xa, xb = (x0 % Wt + Wt) % Wt, ((x0 + 1) % Wt + Wt) % Wt
    ya, yb = ti.math.clamp(y0, 0, Ht - 1), ti.math.clamp(y0 + 1, 0, Ht - 1)
    return ((1 - ax) * (1 - ay) * tex[ya, xa] + ax * (1 - ay) * tex[ya, xb]
            + (1 - ax) * ay * tex[yb, xa] + ax * ay * tex[yb, xb])


@ti.kernel
def k_shade(key: K2, wpos: V3, wnrm: V3, col: V3, uv: V2, scal: F1, tri: I3, off: ti.i32, flags: ti.i32,
            spec: ti.f32, shin: ti.f32, lab: ti.i32, tex: C2, cmap: V3, smap: F2, P: F1, color: C2, label: I2):
    R, t = _mat3(P, P_R), _v3(P, P_T)
    fx, fy, cx, cy, near = P[P_FX], P[P_FY], P[P_CX], P[P_CY], P[P_NEAR]
    cam = _v3(P, P_CAM)
    nf = tri.shape[0]
    for y, x in key:
        kk = key[y, x]
        if kk == ti.i64(KEY_EMPTY):
            continue
        f = ti.cast(kk & ti.i64(0xFFFFFFFF), ti.i32) - off
        if f < 0 or f >= nf:
            continue
        i = tri[f]
        c0, c1, c2 = _cam_tri(wpos, tri, f, R, t)
        e0, e1, e2, vol, ok = _tri_setup(c0, c1, c2)
        b, z, inside = _bary(e0, e1, e2, vol, x, y, fx, fy, cx, cy, near)
        b = ti.math.clamp(b, 0.0, 1.0)
        b = b / ti.max(b.x + b.y + b.z, 1e-12)
        p = b.x * wpos[i.x] + b.y * wpos[i.y] + b.z * wpos[i.z]
        n = ti.math.vec3(0.0)
        if flags & FLAG_FLAT:
            n = (wpos[i.y] - wpos[i.x]).cross(wpos[i.z] - wpos[i.x])
        else:
            n = b.x * wnrm[i.x] + b.y * wnrm[i.y] + b.z * wnrm[i.z]
        n = n.normalized(1e-20)
        vdir = (cam - p).normalized(1e-20)
        if n.dot(vdir) < 0.0:
            n = -n
        a = b.x * col[i.x] + b.y * col[i.y] + b.z * col[i.z]
        if flags & FLAG_TEXTURE:
            a = a * _tex(tex, b.x * uv[i.x] + b.y * uv[i.y] + b.z * uv[i.z])
        if flags & FLAG_CMAP:
            s = ti.math.clamp(b.x * scal[i.x] + b.y * scal[i.y] + b.z * scal[i.z], 0.0, 1.0) * (cmap.shape[0] - 1)
            j = ti.min(ti.cast(ti.floor(s), ti.i32), cmap.shape[0] - 2)
            a = (1.0 - (s - j)) * cmap[j] + (s - j) * cmap[j + 1]
        if flags & FLAG_CHECKER:
            q = ti.cast(ti.floor(p.x / P[P_CHK]), ti.i32) + ti.cast(ti.floor(p.y / P[P_CHK]), ti.i32)
            a = _v3(P, P_CHK1) if q % 2 == 0 else _v3(P, P_CHK2)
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
        color[y, x] = ti.math.clamp(a * diff + sp, 0.0, 1.0)
        label[y, x] = lab


@ti.kernel
def k_resolve(color: C2, label: I2, ss: ti.i32, out: U3, out_label: I2):
    for y, x in out_label:
        acc = ti.math.vec3(0.0)
        best, best_n = 0, -1
        for j, i in ti.ndrange(ss, ss):
            acc += color[y * ss + j, x * ss + i]
            lj = label[y * ss + j, x * ss + i]
            n = 0
            for jj, ii in ti.ndrange(ss, ss):
                if label[y * ss + jj, x * ss + ii] == lj:
                    n += 1
            if n > best_n:
                best, best_n = lj, n
        acc /= ss * ss
        for c in ti.static(range(3)):
            out[y, x, c] = ti.cast(ti.min(255.0, acc[c] * 255.0 + 0.5), ti.u8)
        out_label[y, x] = best  # label covering most of the pixel's samples


# ------------------------------------------------------------------ host side
def _nd(dtype, shape, data=None):
    a = ti.ndarray(dtype, shape)
    if data is not None:
        a.from_numpy(np.ascontiguousarray(data))
    return a


class GpuMesh:
    """A triangle batch on the GPU: local vertices with a body index each (posed per frame by
    4 × 4 body transforms), per-vertex normal, colour, uv and colour-map scalar.

    The local vertices are uploaded once; a new pose uploads only the (B, 4, 4) transforms, and the
    world-space vertices are recomputed on the GPU (:func:`k_transform`) when the mesh is next drawn
    (:meth:`update_world`), so a mesh that is not drawn (e.g. the collision robot) costs nothing."""

    def __init__(self, mesh: "TriMesh", *, body=None, n_bodies: int = 1,
                 material=None, texture=None) -> None:
        V = np.asarray(mesh.vertices, np.float32)
        nv = len(V)
        self.nv, self.nf = nv, len(mesh.faces)
        self.material = material or Material()
        if mesh.normals is None:
            self.material.flags |= FLAG_FLAT
        self.lpos = _nd(ti.math.vec3, nv, V)
        self.lnrm = _nd(ti.math.vec3, nv, np.zeros((nv, 3), np.float32) if mesh.normals is None else mesh.normals.astype(np.float32))
        self.col = _nd(ti.math.vec3, nv, np.ones((nv, 3), np.float32) if mesh.colors is None else mesh.colors.astype(np.float32))
        self.uv = _nd(ti.math.vec2, nv, np.zeros((nv, 2), np.float32) if mesh.uv is None else mesh.uv.astype(np.float32))
        self.scal = _nd(ti.f32, nv, np.zeros(nv, np.float32))
        self.body = _nd(ti.i32, nv, np.zeros(nv, np.int32) if body is None else np.asarray(body, np.int32))
        self.tri = _nd(ti.math.ivec3, self.nf, np.asarray(mesh.faces, np.int32))
        self.wpos = _nd(ti.math.vec3, nv)
        self.wnrm = _nd(ti.math.vec3, nv)
        self.xf = _nd(ti.math.mat4, int(n_bodies))
        tex = np.ones((1, 1, 3), np.float32) if texture is None else np.asarray(texture, np.float32)
        self.tex = _nd(ti.math.vec3, tex.shape[:2], tex)
        if texture is not None:
            self.material.flags |= FLAG_TEXTURE
        self._dirty = True
        self.set_transforms(np.eye(4)[None].repeat(int(n_bodies), 0))

    def set_transforms(self, T: np.ndarray) -> None:
        """World pose per body ((B, 4, 4)); the world-space vertices follow on the next draw."""
        self.xf.from_numpy(np.ascontiguousarray(np.asarray(T, np.float32).reshape(-1, 4, 4)))
        self._dirty = True

    def set_vertices(self, V, N=None) -> None:
        """New local vertices (same count; e.g. a deformed FEM surface in world coordinates)."""
        self.lpos.from_numpy(np.ascontiguousarray(np.asarray(V, np.float32)))
        if N is not None:
            self.lnrm.from_numpy(np.ascontiguousarray(np.asarray(N, np.float32)))
        self._dirty = True

    def update_world(self) -> None:
        """World-space vertices and normals from the local ones and the body transforms (GPU)."""
        if self._dirty:
            k_transform(self.lpos, self.lnrm, self.body, self.xf, self.wpos, self.wnrm)
            self._dirty = False

    def set_faces(self, F: np.ndarray) -> None:
        """New triangles (same count)."""
        self.tri.from_numpy(np.ascontiguousarray(np.asarray(F, np.int32)))

    def set_scalars(self, s: np.ndarray) -> None:
        self.scal.from_numpy(np.ascontiguousarray(np.asarray(s, np.float32)))

    def set_colors(self, c: np.ndarray) -> None:
        self.col.from_numpy(np.ascontiguousarray(np.broadcast_to(np.asarray(c, np.float32), (self.nv, 3))))


class Rasterizer:
    """Frame buffers, shadow map and the draw calls of one view (see the module docstring)."""

    name = "taichi"
    param_supersampled = True  # the view parameters carry the supersampled intrinsics

    def __init__(self, *, shadow_res: int = 4096, big_cap: int = 1 << 18, backend: str = "auto") -> None:
        from ..visualization.taichi_viewer import init_taichi

        self.backend = init_taichi(backend)
        self.shadow_res = int(shadow_res)
        self.smap = _nd(ti.f32, (self.shadow_res, self.shadow_res))
        self.smap_dummy = _nd(ti.f32, (1, 1))
        self.big_tri = _nd(ti.i32, big_cap)
        self.big_box = _nd(ti.math.ivec4, big_cap)
        self.big_n = _nd(ti.i32, 1)
        self._fb: dict[tuple[int, int, int], tuple] = {}
        self._cmap = _nd(ti.math.vec3, 2, np.ones((2, 3), np.float32))
        self.P = _nd(ti.f32, P_SIZE)

    def mesh(self, mesh: "TriMesh", **kw) -> GpuMesh:
        """A :class:`GpuMesh` for this backend (keywords as :class:`GpuMesh`)."""
        return GpuMesh(mesh, **kw)

    def particles(self, label: int = 0):
        """A particle-sphere drawable (:class:`.raster_particles.TiParticles`)."""
        from .raster_particles import TiParticles

        return TiParticles(label)

    def fluid(self, label: int = 0):
        """A free-surface mesh drawable (:class:`.raster_particles.TiFluid`)."""
        from .raster_particles import TiFluid

        return TiFluid(label)

    def set_colormap(self, lut: np.ndarray) -> None:
        lut = np.asarray(lut, np.float32).reshape(-1, 3)
        self._cmap = _nd(ti.math.vec3, len(lut), lut)

    def window_image(self, width: int, height: int):
        """Window compositor for frames of :meth:`draw` with ``to_numpy=False`` (Taichi GGUI canvas)."""
        from .window_image import WindowImage

        return WindowImage(width, height)

    def _buffers(self, W: int, H: int, ss: int):
        k = (W, H, ss)
        if k not in self._fb:
            if len(self._fb) > 4:
                self._fb.clear()
            sW, sH = W * ss, H * ss
            self._fb[k] = (_nd(ti.i64, (sH, sW)), _nd(ti.math.vec3, (sH, sW)), _nd(ti.i32, (sH, sW)),
                           _nd(ti.u8, (H, W, 3)), _nd(ti.i32, (H, W)))
        return self._fb[k]

    def _big_count(self) -> int:
        n = int(self.big_n.to_numpy()[0])
        if n > self.big_tri.shape[0]:
            raise RuntimeError(f"{n} large triangles exceed the queue ({self.big_tri.shape[0]})")
        return n

    def draw_shadow(self, meshes, P, *, static=(), static_key=None) -> None:
        """Depth image along the key light (``P``: light rows of the parameter vector); stippled
        (see-through) meshes cast no shadow. ``static`` meshes (that do not move between frames) are
        drawn once into a cached map while ``static_key`` stays the same; ``meshes`` every call."""
        self.P.from_numpy(P.astype(np.float32))
        S = self.shadow_res
        if static:
            if static_key is None or static_key != getattr(self, "_static_key", None):
                if not hasattr(self, "smap_static"):
                    self.smap_static = _nd(ti.f32, (S, S))
                k_clear_f(self.smap_static, 1e30)
                self._shadow_pass(static, self.smap_static)
                self._static_key = static_key
            k_copy_f(self.smap_static, self.smap)
        else:
            k_clear_f(self.smap, 1e30)
        self._shadow_pass(meshes, self.smap)

    def _shadow_pass(self, meshes, smap) -> None:
        S = self.shadow_res
        for m in meshes:
            if m.material.flags & FLAG_STIPPLE:
                continue
            if getattr(m, "custom_ti", False):  # particles (.raster_particles)
                m.shadow_ti(self, smap)
                continue
            m.update_world()
            self.big_n.from_numpy(np.zeros(1, np.int32))
            k_shadow(m.wpos, m.tri, self.P, S, smap, self.big_tri, self.big_box, self.big_n)
            n = self._big_count()
            if n:
                k_shadow_big(m.wpos, m.tri, self.P, S, smap, self.big_tri, self.big_box, n)

    def draw(self, meshes, P, W: int, H: int, ss: int, *, shadows: bool, to_numpy: bool = True, labels: bool = True):
        """Render ``meshes`` with the view / light parameters ``P`` at W × H (``ss`` × ``ss``
        samples per pixel). Returns (H, W, 3) uint8 and (H, W) int32 labels: numpy arrays, or with
        ``to_numpy=False`` the GPU buffers themselves (Taichi ndarrays, valid until the next draw
        at the same size). ``labels`` is accepted for the interface (labels are always computed)."""
        del labels
        key, color, label, out, out_label = self._buffers(W, H, ss)
        self.P.from_numpy(P.astype(np.float32))
        sW, sH = W * ss, H * ss
        k_clear_key(key)
        offs, off = [], 0
        for m in meshes:
            offs.append(off)
            if getattr(m, "custom_ti", False):  # particles (.raster_particles): ids off … off + nf - 1
                m.raster_ti(self, key, off, sW, sH, ss)
                off += m.nf
                continue
            m.update_world()
            self.big_n.from_numpy(np.zeros(1, np.int32))
            k_raster(m.wpos, m.tri, off, m.material.flags, self.P, sW, sH, key, self.big_tri, self.big_box, self.big_n)
            n = self._big_count()
            if n:
                k_raster_big(m.wpos, m.tri, off, m.material.flags, self.P, sH, key, self.big_tri, self.big_box, n)
            off += m.nf
        k_background(key, self.P, color, label)
        smap = self.smap if shadows else self.smap_dummy
        for m, o in zip(meshes, offs):
            if getattr(m, "custom_ti", False):
                m.shade_ti(self, key, o, smap, color, label)
                continue
            mt = m.material
            k_shade(key, m.wpos, m.wnrm, m.col, m.uv, m.scal, m.tri, o, mt.flags, mt.specular, mt.shininess,
                    mt.label, m.tex, self._cmap, smap, self.P, color, label)
        k_resolve(color, label, ss, out, out_label)
        if not to_numpy:
            return out, out_label
        return out.to_numpy(), out_label.to_numpy()
