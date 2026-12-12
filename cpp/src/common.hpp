// Shared helpers for the native MPM and LBM engines.
//
// Storage is float (structure of arrays, one flat array per field); local
// arithmetic that needs it (SVD, plasticity, reductions) is done in double.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rsim {

using real = float;  // storage precision of particle, grid and lattice fields

inline int num_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

inline int thread_id() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline void set_num_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
}

// ---------------------------------------------------------------- small 3-vectors and 3x3 matrices (double)

struct V3 {
    double x = 0, y = 0, z = 0;
    V3() = default;
    V3(double a, double b, double c) : x(a), y(b), z(c) {}
    double& operator[](int i) { return (&x)[i]; }
    double operator[](int i) const { return (&x)[i]; }
};
inline V3 operator+(const V3& a, const V3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(double s, const V3& a) { return {s * a.x, s * a.y, s * a.z}; }
inline double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(const V3& a, const V3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm(const V3& a) { return std::sqrt(dot(a, a)); }

// Row-major 3x3: m[3*r + c].
struct M3 {
    double m[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    double& operator()(int r, int c) { return m[3 * r + c]; }
    double operator()(int r, int c) const { return m[3 * r + c]; }
    static M3 identity() {
        M3 a;
        a.m[0] = a.m[4] = a.m[8] = 1.0;
        return a;
    }
};
inline M3 matmul(const M3& a, const M3& b) {
    M3 c;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0;
            for (int k = 0; k < 3; ++k) s += a(i, k) * b(k, j);
            c(i, j) = s;
        }
    return c;
}
inline M3 transpose(const M3& a) {
    M3 t;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) t(i, j) = a(j, i);
    return t;
}
inline V3 matvec(const M3& a, const V3& v) {
    return {a(0, 0) * v.x + a(0, 1) * v.y + a(0, 2) * v.z, a(1, 0) * v.x + a(1, 1) * v.y + a(1, 2) * v.z,
            a(2, 0) * v.x + a(2, 1) * v.y + a(2, 2) * v.z};
}
inline V3 matTvec(const M3& a, const V3& v) {
    return {a(0, 0) * v.x + a(1, 0) * v.y + a(2, 0) * v.z, a(0, 1) * v.x + a(1, 1) * v.y + a(2, 1) * v.z,
            a(0, 2) * v.x + a(1, 2) * v.y + a(2, 2) * v.z};
}
inline double det(const M3& a) {
    return a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0)) +
           a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
}

// Rotation matrix of the rotation vector w * dt (Rodrigues), used to advance kinematic bodies.
inline M3 rotvec_to_matrix(const V3& r) {
    double th = norm(r);
    M3 R = M3::identity();
    if (th < 1e-14) return R;
    V3 k = (1.0 / th) * r;
    double c = std::cos(th), s = std::sin(th), C = 1.0 - c;
    R(0, 0) = c + k.x * k.x * C;
    R(0, 1) = k.x * k.y * C - k.z * s;
    R(0, 2) = k.x * k.z * C + k.y * s;
    R(1, 0) = k.y * k.x * C + k.z * s;
    R(1, 1) = c + k.y * k.y * C;
    R(1, 2) = k.y * k.z * C - k.x * s;
    R(2, 0) = k.z * k.x * C - k.y * s;
    R(2, 1) = k.z * k.y * C + k.x * s;
    R(2, 2) = c + k.z * k.z * C;
    return R;
}

// Re-orthonormalise a rotation matrix (Gram-Schmidt on the columns) after many incremental updates.
inline void orthonormalize(M3& R) {
    V3 c0{R(0, 0), R(1, 0), R(2, 0)}, c1{R(0, 1), R(1, 1), R(2, 1)};
    c0 = (1.0 / norm(c0)) * c0;
    c1 = c1 - dot(c0, c1) * c0;
    c1 = (1.0 / norm(c1)) * c1;
    V3 c2 = cross(c0, c1);
    for (int r = 0; r < 3; ++r) {
        R(r, 0) = c0[r];
        R(r, 1) = c1[r];
        R(r, 2) = c2[r];
    }
}

// ---------------------------------------------------------------- oriented box (shared by MPM colliders and LBM obstacles)

// Kinematic oriented box: centre c, rotation R (columns = box axes in world), half extents h,
// linear velocity v and angular velocity w (world frame, about c).
struct OrientedBox {
    V3 c, h, v, w;
    M3 R = M3::identity();
    double friction = 0.0;   // Coulomb coefficient (MPM)
    int type = 0;            // boundary type (MPM: 0 sticky, 1 slip, 2 separate)
    double padding = 0.0;    // contact distance added to the box (MPM)

    // Signed distance of point p (negative inside) and the outward unit normal (world).
    double sdf(const V3& p, V3& n_out) const {
        V3 q = matTvec(R, p - c);
        V3 d{std::fabs(q.x) - h.x, std::fabs(q.y) - h.y, std::fabs(q.z) - h.z};
        V3 nl;
        double s;
        if (d.x > 0 || d.y > 0 || d.z > 0) {
            V3 o{std::max(d.x, 0.0), std::max(d.y, 0.0), std::max(d.z, 0.0)};
            s = norm(o);
            nl = {o.x * (q.x >= 0 ? 1 : -1), o.y * (q.y >= 0 ? 1 : -1), o.z * (q.z >= 0 ? 1 : -1)};
            nl = (1.0 / std::max(s, 1e-300)) * nl;
        } else {
            int a = 0;
            if (d.y > d[a]) a = 1;
            if (d.z > d[a]) a = 2;
            s = d[a];
            nl[a] = q[a] >= 0 ? 1.0 : -1.0;
        }
        n_out = matvec(R, nl);
        return s;
    }
    bool inside(const V3& p) const {
        V3 q = matTvec(R, p - c);
        return std::fabs(q.x) <= h.x && std::fabs(q.y) <= h.y && std::fabs(q.z) <= h.z;
    }
    V3 velocity_at(const V3& p) const { return v + cross(w, p - c); }
    // Axis-aligned bounding box of the box grown by `grow`.
    void aabb(double grow, V3& lo, V3& hi) const {
        for (int i = 0; i < 3; ++i) {
            double e = std::fabs(R(i, 0)) * h.x + std::fabs(R(i, 1)) * h.y + std::fabs(R(i, 2)) * h.z + grow;
            lo[i] = c[i] - e;
            hi[i] = c[i] + e;
        }
    }
    // Advance the pose by dt with the current velocities.
    void integrate(double dt) {
        c = c + dt * v;
        if (w.x != 0 || w.y != 0 || w.z != 0) {
            R = matmul(rotvec_to_matrix(dt * w), R);
            orthonormalize(R);
        }
    }
};

}  // namespace rsim
