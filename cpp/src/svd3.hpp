// 3x3 singular value decomposition A = U diag(s) V^T in double precision.
//
// V from a cyclic Jacobi eigen-decomposition of A^T A, U from A V by Gram-Schmidt.
// U and V are proper rotations; an inverted A (det < 0) gives a negative s[2].
// Singular values are sorted s[0] >= s[1] >= |s[2]|. Intended for deformation
// gradients near a rotation (MPM), where it is accurate to ~1e-12.
#pragma once

#include "common.hpp"

namespace rsim {

namespace detail {
// One Jacobi rotation zeroing a[p][q] of the symmetric matrix (app, aqq, apq, arp, arq: entries
// involving the third index r), accumulating the rotation into the columns p, q of V.
inline void jacobi_rotate(double& app, double& aqq, double& apq, double& arp, double& arq, double* V, int p, int q) {
    if (apq == 0.0) return;
    const double theta = (aqq - app) / (2.0 * apq);
    const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
    const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
    app -= t * apq;
    aqq += t * apq;
    apq = 0.0;
    const double rp = arp, rq = arq;
    arp = c * rp - s * rq;
    arq = s * rp + c * rq;
    for (int k = 0; k < 3; ++k) {
        const double vp = V[3 * k + p], vq = V[3 * k + q];
        V[3 * k + p] = c * vp - s * vq;
        V[3 * k + q] = s * vp + c * vq;
    }
}
}  // namespace detail

// Eigen-decomposition of the symmetric matrix S (cyclic Jacobi on the 6 independent entries).
// Stops when the off-diagonal part is below 1e-9 of the diagonal (ample for float storage).
inline void jacobi_eigen_sym3(const M3& S, double lam[3], M3& V) {
    double a00 = S(0, 0), a11 = S(1, 1), a22 = S(2, 2);
    double a01 = 0.5 * (S(0, 1) + S(1, 0)), a02 = 0.5 * (S(0, 2) + S(2, 0)), a12 = 0.5 * (S(1, 2) + S(2, 1));
    V = M3::identity();
    for (int sweep = 0; sweep < 10; ++sweep) {
        const double off = a01 * a01 + a02 * a02 + a12 * a12;
        const double diag = a00 * a00 + a11 * a11 + a22 * a22;
        if (off <= 1e-18 * diag) break;
        detail::jacobi_rotate(a00, a11, a01, a02, a12, V.m, 0, 1);  // r = 2: (a20, a21)
        detail::jacobi_rotate(a00, a22, a02, a01, a12, V.m, 0, 2);  // r = 1: (a10, a12)
        detail::jacobi_rotate(a11, a22, a12, a01, a02, V.m, 1, 2);  // r = 0: (a01, a02)
    }
    lam[0] = a00;
    lam[1] = a11;
    lam[2] = a22;
}

inline V3 any_orthogonal(const V3& a) {
    V3 b = std::fabs(a.x) < 0.9 ? V3{1, 0, 0} : V3{0, 1, 0};
    V3 c = cross(a, b);
    return (1.0 / norm(c)) * c;
}

// SVD with a warm start: V0 is a rotation close to the right singular vectors (e.g. those of the
// previous time step), so V0^T A^T A V0 is nearly diagonal and Jacobi needs about one sweep.
inline void svd3_warm(const M3& A, const M3& V0, M3& U, double s[3], M3& V) {
    M3 AtA = matmul(transpose(A), A);
    M3 S = matmul(transpose(V0), matmul(AtA, V0));
    double lam[3];
    M3 W;
    jacobi_eigen_sym3(S, lam, W);
    V = matmul(V0, W);
    // sort eigenpairs descending
    int idx[3] = {0, 1, 2};
    if (lam[idx[0]] < lam[idx[1]]) std::swap(idx[0], idx[1]);
    if (lam[idx[1]] < lam[idx[2]]) std::swap(idx[1], idx[2]);
    if (lam[idx[0]] < lam[idx[1]]) std::swap(idx[0], idx[1]);
    if (idx[0] != 0 || idx[1] != 1) {
        M3 Vs;
        for (int j = 0; j < 3; ++j)
            for (int r = 0; r < 3; ++r) Vs(r, j) = V(r, idx[j]);
        V = Vs;
    }
    if (det(V) < 0)
        for (int r = 0; r < 3; ++r) V(r, 2) = -V(r, 2);

    V3 v0{V(0, 0), V(1, 0), V(2, 0)}, v1{V(0, 1), V(1, 1), V(2, 1)}, v2{V(0, 2), V(1, 2), V(2, 2)};
    V3 a0 = matvec(A, v0), a1 = matvec(A, v1), a2 = matvec(A, v2);
    double n0 = norm(a0);
    V3 u0 = n0 > 1e-300 ? (1.0 / n0) * a0 : V3{1, 0, 0};
    V3 w1 = a1 - dot(u0, a1) * u0;
    double n1 = norm(w1);
    V3 u1 = n1 > 1e-12 * std::max(n0, 1e-300) ? (1.0 / n1) * w1 : any_orthogonal(u0);
    V3 u2 = cross(u0, u1);
    s[0] = n0;
    s[1] = dot(u1, a1);
    s[2] = dot(u2, a2);
    for (int r = 0; r < 3; ++r) {
        U(r, 0) = u0[r];
        U(r, 1) = u1[r];
        U(r, 2) = u2[r];
    }
}

inline void svd3(const M3& A, M3& U, double s[3], M3& V) { svd3_warm(A, M3::identity(), U, s, V); }

// Unit quaternion (w, x, y, z) <-> rotation matrix, for storing the warm start compactly.
inline M3 quat_to_matrix(const float* q) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    const double n = w * w + x * x + y * y + z * z;
    const double s = n > 0 ? 2.0 / n : 0.0;
    M3 R;
    R(0, 0) = 1 - s * (y * y + z * z);
    R(0, 1) = s * (x * y - w * z);
    R(0, 2) = s * (x * z + w * y);
    R(1, 0) = s * (x * y + w * z);
    R(1, 1) = 1 - s * (x * x + z * z);
    R(1, 2) = s * (y * z - w * x);
    R(2, 0) = s * (x * z - w * y);
    R(2, 1) = s * (y * z + w * x);
    R(2, 2) = 1 - s * (x * x + y * y);
    return R;
}

inline void matrix_to_quat(const M3& R, float* q) {
    double w, x, y, z;
    const double tr = R(0, 0) + R(1, 1) + R(2, 2);
    if (tr > 0) {
        double s = 0.5 / std::sqrt(tr + 1.0);
        w = 0.25 / s;
        x = (R(2, 1) - R(1, 2)) * s;
        y = (R(0, 2) - R(2, 0)) * s;
        z = (R(1, 0) - R(0, 1)) * s;
    } else if (R(0, 0) > R(1, 1) && R(0, 0) > R(2, 2)) {
        double s = 2.0 * std::sqrt(1.0 + R(0, 0) - R(1, 1) - R(2, 2));
        w = (R(2, 1) - R(1, 2)) / s;
        x = 0.25 * s;
        y = (R(0, 1) + R(1, 0)) / s;
        z = (R(0, 2) + R(2, 0)) / s;
    } else if (R(1, 1) > R(2, 2)) {
        double s = 2.0 * std::sqrt(1.0 + R(1, 1) - R(0, 0) - R(2, 2));
        w = (R(0, 2) - R(2, 0)) / s;
        x = (R(0, 1) + R(1, 0)) / s;
        y = 0.25 * s;
        z = (R(1, 2) + R(2, 1)) / s;
    } else {
        double s = 2.0 * std::sqrt(1.0 + R(2, 2) - R(0, 0) - R(1, 1));
        w = (R(1, 0) - R(0, 1)) / s;
        x = (R(0, 2) + R(2, 0)) / s;
        y = (R(1, 2) + R(2, 1)) / s;
        z = 0.25 * s;
    }
    q[0] = (float)w;
    q[1] = (float)x;
    q[2] = (float)y;
    q[3] = (float)z;
}

}  // namespace rsim
