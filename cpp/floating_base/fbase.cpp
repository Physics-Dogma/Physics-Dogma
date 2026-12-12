// Native floating-base kernels (module src.robot._fbase_native, nanobind + Eigen), round m (2026-11-16).
//
// What it runs (the Python code stays the reference and the fallback, src/robot/floating_base_native.py,
// switch RSIM_FBASE_NATIVE=0):
//   Model     src.robot.floating_base.FloatingBaseBody with the numba backend: fb_terms (floating RNEA bias + CRBA
//             with the base as a 6-DOF joint, src/robot/floating_base_kernels.py, mirrored loop by loop), the
//             reduction to the joint coordinates z (G_f^T H G_f), body poses (dynamics_kernels.body_poses), point
//             Jacobians, the robot momentum's base twist (space_pingpong_dynamic._base_twist), the generalised
//             Jacobian (_gen_jacobian), the planner's base prediction (_predict_base: RK2 on SE(3)), and the RK4
//             step of the plant (FloatingBaseBody.step_rk4 with forward_dynamics = CRBA + Cholesky).
//   Paddle    src.grasp.space_pingpong_scene.Paddle on src.robot.panda.PandaArm: the arm chain kinematics
//             (PandaKinematics.hand), fk, the face pose, the forward-difference Jacobian (PandaArm.jacobian) and the
//             5-DoF IK (Paddle.ik); segment_limits and the quintic coefficients of Quintic.candidate.
//   paddle_joints   the whole fixed-point / Gauss-Newton loop of DynamicSpacePingPong._paddle_joints (orbit, free base).
// Every expression follows the Python / numba order of operations; the dense solves use Eigen (PartialPivLU for
// np.linalg.solve, LLT for np.linalg.cholesky, JacobiSVD for np.linalg.pinv) where NumPy uses LAPACK, and NumPy's
// BLAS products and SIMD transcendental functions may round the last bit differently, so native and Python agree to
// round-off, not bit for bit (tests/test_floating_base_native.py).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

using CArr = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using CIArr = nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>;
using NpArr = nb::ndarray<nb::numpy, double>;
using MatX = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using VecX = Eigen::VectorXd;

namespace {

// ------------------------------------------------------------------------------------------------ helpers
NpArr to_np(const double* src, std::initializer_list<size_t> shape) {
    size_t n = 1;
    for (size_t s : shape) n *= s;
    double* buf = new double[n];
    std::copy(src, src + n, buf);
    nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    std::vector<size_t> sh(shape);
    return NpArr(buf, sh.size(), sh.data(), owner);
}

const double* ptr(const CArr& a, size_t n, const char* what) {
    if (a.size() != n) throw std::invalid_argument(std::string(what) + ": wrong size");
    return a.data();
}

inline void cross(const double* a, const double* b, double* out) {  // numpy.cross / dynamics_kernels._cross
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}
inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm3(const double* a) { return std::sqrt(dot3(a, a)); }
inline void mv3(const double* R, const double* v, double* out) {  // R @ v (R row-major 3x3)
    for (int a = 0; a < 3; ++a) {
        double acc = 0.0;
        for (int k = 0; k < 3; ++k) acc += R[3 * a + k] * v[k];
        out[a] = acc;
    }
}
inline void mtv3(const double* R, const double* v, double* out) {  // R.T @ v
    for (int a = 0; a < 3; ++a) {
        double acc = 0.0;
        for (int k = 0; k < 3; ++k) acc += R[3 * k + a] * v[k];
        out[a] = acc;
    }
}
inline void mm3(const double* A, const double* B, double* out) {  // A @ B
    double t[9];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            double acc = 0.0;
            for (int k = 0; k < 3; ++k) acc += A[3 * a + k] * B[3 * k + b];
            t[3 * a + b] = acc;
        }
    std::copy(t, t + 9, out);
}
inline void skew(const double* v, double* W) {  // dynamics.skew
    W[0] = 0.0; W[1] = -v[2]; W[2] = v[1];
    W[3] = v[2]; W[4] = 0.0; W[5] = -v[0];
    W[6] = -v[1]; W[7] = v[0]; W[8] = 0.0;
}

// np.linalg.pinv(A, rcond): SVD, singular values above rcond * max(s) inverted, V diag(1/s) U^T
MatX pinv(const MatX& A, double rcond) {
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(Eigen::MatrixXd(A), Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& s = svd.singularValues();
    const Eigen::MatrixXd& U = svd.matrixU();
    const Eigen::MatrixXd& V = svd.matrixV();
    const int k = int(s.size());
    double smax = 0.0;
    for (int i = 0; i < k; ++i) smax = std::max(smax, s[i]);
    const double cutoff = rcond * smax;
    std::vector<double> si(k);
    for (int i = 0; i < k; ++i) si[i] = s[i] > cutoff ? 1.0 / s[i] : 0.0;
    MatX W(k, A.rows());  // s[:, None] * u.T
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < A.rows(); ++j) W(i, j) = si[i] * U(j, i);
    MatX res(A.cols(), A.rows());  // vt.T @ W
    for (int a = 0; a < A.cols(); ++a)
        for (int b = 0; b < A.rows(); ++b) {
            double acc = 0.0;
            for (int i = 0; i < k; ++i) acc += V(a, i) * W(i, b);
            res(a, b) = acc;
        }
    return res;
}

// ------------------------------------------------------------------------------------------------ SO(3), SE(3)
void so3_exp(const double* phi, double* R) {  // floating_base.so3_exp
    const double t2 = dot3(phi, phi);
    double W[9], WW[9];
    skew(phi, W);
    double A, B;
    if (t2 < 1e-6) {
        A = 1.0 - t2 / 6.0 + t2 * t2 / 120.0;
        B = 0.5 - t2 / 24.0 + t2 * t2 / 720.0;
    } else {
        const double t = std::sqrt(t2);
        A = std::sin(t) / t;
        B = (1.0 - std::cos(t)) / t2;
    }
    mm3(W, W, WW);
    for (int i = 0; i < 9; ++i) R[i] = ((i % 4 == 0) ? 1.0 : 0.0) + A * W[i] + B * WW[i];
}

void so3_left_jacobian(const double* phi, double* J) {  // floating_base.so3_left_jacobian
    const double t2 = dot3(phi, phi);
    double W[9], WW[9];
    skew(phi, W);
    double B, C;
    if (t2 < 1e-6) {
        B = 0.5 - t2 / 24.0 + t2 * t2 / 720.0;
        C = 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0;
    } else {
        const double t = std::sqrt(t2);
        B = (1.0 - std::cos(t)) / t2;
        C = (t - std::sin(t)) / (t2 * t);
    }
    mm3(W, W, WW);
    for (int i = 0; i < 9; ++i) J[i] = ((i % 4 == 0) ? 1.0 : 0.0) + B * W[i] + C * WW[i];
}

void se3_exp_update(const double* R, const double* p, const double* V, double dt, double* R1, double* p1) {
    double phi[3], rho[3], E[9], J[9], Jr[3], RJr[3];
    for (int k = 0; k < 3; ++k) {
        phi[k] = dt * V[k];
        rho[k] = dt * V[3 + k];
    }
    so3_exp(phi, E);
    so3_left_jacobian(phi, J);
    mv3(J, rho, Jr);
    mv3(R, Jr, RJr);
    double Rn[9];
    mm3(R, E, Rn);
    for (int k = 0; k < 3; ++k) p1[k] = p[k] + RJr[k];
    std::copy(Rn, Rn + 9, R1);
}

void quat_to_R(const double* q, double* R) {  // mjcf.quat_to_R (normalised first)
    const double nq = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const double w = q[0] / nq, x = q[1] / nq, y = q[2] / nq, z = q[3] / nq;
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x); R[8] = 1 - 2 * (x * x + y * y);
}

void R_to_quat(const double* R, double* q) {  // floating_base.R_to_quat (Shepperd)
    const double tr = R[0] + R[4] + R[8];
    const double d[4] = {tr, R[0], R[4], R[8]};
    int k = 0;
    for (int i = 1; i < 4; ++i)
        if (d[i] > d[k]) k = i;
    double s;
    if (k == 0) {
        s = 2.0 * std::sqrt(1.0 + tr);
        q[0] = 0.25 * s; q[1] = (R[7] - R[5]) / s; q[2] = (R[2] - R[6]) / s; q[3] = (R[3] - R[1]) / s;
    } else if (k == 1) {
        s = 2.0 * std::sqrt(1.0 + R[0] - R[4] - R[8]);
        q[0] = (R[7] - R[5]) / s; q[1] = 0.25 * s; q[2] = (R[1] + R[3]) / s; q[3] = (R[2] + R[6]) / s;
    } else if (k == 2) {
        s = 2.0 * std::sqrt(1.0 - R[0] + R[4] - R[8]);
        q[0] = (R[2] - R[6]) / s; q[1] = (R[1] + R[3]) / s; q[2] = 0.25 * s; q[3] = (R[5] + R[7]) / s;
    } else {
        s = 2.0 * std::sqrt(1.0 - R[0] - R[4] + R[8]);
        q[0] = (R[3] - R[1]) / s; q[1] = (R[2] + R[6]) / s; q[2] = (R[5] + R[7]) / s; q[3] = 0.25 * s;
    }
    if (!(q[0] >= 0))
        for (int i = 0; i < 4; ++i) q[i] = -q[i];
}

void quat_rate(const double* qt, const double* om, double* out) {  // floating_base.quat_rate
    const double w = qt[0], x = qt[1], y = qt[2], z = qt[3], a = om[0], b = om[1], c = om[2];
    out[0] = 0.5 * (-x * a - y * b - z * c);
    out[1] = 0.5 * (w * a + y * c - z * b);
    out[2] = 0.5 * (w * b + z * a - x * c);
    out[3] = 0.5 * (w * c + x * b - y * a);
}

// ------------------------------------------------------------------------------------------------ spatial algebra (dynamics_kernels)
inline void xmot(const double* E, const double* r, const double* m, double* out) {
    double t[3];
    t[0] = m[3] - (r[1] * m[2] - r[2] * m[1]);
    t[1] = m[4] - (r[2] * m[0] - r[0] * m[2]);
    t[2] = m[5] - (r[0] * m[1] - r[1] * m[0]);
    for (int a = 0; a < 3; ++a) {
        out[a] = E[3 * a] * m[0] + E[3 * a + 1] * m[1] + E[3 * a + 2] * m[2];
        out[3 + a] = E[3 * a] * t[0] + E[3 * a + 1] * t[1] + E[3 * a + 2] * t[2];
    }
}

inline void xtforce_add(const double* E, const double* r, const double* f, double* out) {
    double fp[3], np_[3];
    for (int a = 0; a < 3; ++a) {
        fp[a] = E[a] * f[3] + E[3 + a] * f[4] + E[6 + a] * f[5];
        np_[a] = E[a] * f[0] + E[3 + a] * f[1] + E[6 + a] * f[2];
    }
    out[0] += np_[0] + r[1] * fp[2] - r[2] * fp[1];
    out[1] += np_[1] + r[2] * fp[0] - r[0] * fp[2];
    out[2] += np_[2] + r[0] * fp[1] - r[1] * fp[0];
    for (int a = 0; a < 3; ++a) out[3 + a] += fp[a];
}

inline void crm(const double* v, const double* u, double* out) {
    double t1[3], t2[3], t3[3];
    cross(v, u, t1);
    cross(v, u + 3, t2);
    cross(v + 3, u, t3);
    for (int a = 0; a < 3; ++a) {
        out[a] = t1[a];
        out[3 + a] = t2[a] + t3[a];
    }
}

inline void crf(const double* v, const double* f, double* out) {
    double t1[3], t2[3], t3[3];
    cross(v, f, t1);
    cross(v + 3, f + 3, t2);
    cross(v, f + 3, t3);
    for (int a = 0; a < 3; ++a) {
        out[a] = t1[a] + t2[a];
        out[3 + a] = t3[a];
    }
}

void xt_I_x_add(const double* E, const double* r, const double* Ic, double* out) {  // floating_base_kernels._xt_I_x_add
    double X[36] = {0};
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            X[6 * a + b] = E[3 * a + b];
            X[6 * (3 + a) + 3 + b] = E[3 * a + b];
        }
    for (int a = 0; a < 3; ++a) {
        X[6 * (3 + a) + 0] = -(E[3 * a + 1] * r[2] - E[3 * a + 2] * r[1]);
        X[6 * (3 + a) + 1] = -(E[3 * a + 2] * r[0] - E[3 * a + 0] * r[2]);
        X[6 * (3 + a) + 2] = -(E[3 * a + 0] * r[1] - E[3 * a + 1] * r[0]);
    }
    double T[36];
    for (int a = 0; a < 6; ++a)
        for (int b = 0; b < 6; ++b) {
            double acc = 0.0;
            for (int k = 0; k < 6; ++k) acc += Ic[6 * a + k] * X[6 * k + b];
            T[6 * a + b] = acc;
        }
    for (int a = 0; a < 6; ++a)
        for (int b = 0; b < 6; ++b) {
            double acc = 0.0;
            for (int k = 0; k < 6; ++k) acc += X[6 * k + a] * T[6 * k + b];
            out[6 * a + b] += acc;
        }
}

// ------------------------------------------------------------------------------------------------ the floating tree
struct Model {
    int nt = 0, n = 0, nv = 0;  // tree bodies, coordinates z, 6 + n
    std::vector<int> parent, jtype;
    std::vector<double> axis, Rt, pt, I6, armature, G, I0, gravity, D;  // G (nt, n), D (nv, nv)
    int host = -1;
    double Ra[9] = {0}, pa[3] = {0};

    Model(CIArr parent_, CIArr jtype_, CArr axis_, CArr Rt_, CArr pt_, CArr I6_, CArr arm_, CArr I0_, CArr G_,
          CArr grav_, CArr D_, int host_, CArr Ra_, CArr pa_) {
        nt = int(parent_.size());
        if (G_.ndim() != 2 || int(G_.shape(0)) != nt) throw std::invalid_argument("G must be (n_tree, n)");
        n = int(G_.shape(1));
        nv = 6 + n;
        parent.assign(parent_.data(), parent_.data() + nt);
        if (int(jtype_.size()) != nt) throw std::invalid_argument("jtype");
        jtype.assign(jtype_.data(), jtype_.data() + nt);
        auto cp = [](const CArr& a, size_t m, const char* w) { const double* d = ptr(a, m, w); return std::vector<double>(d, d + m); };
        axis = cp(axis_, 3 * nt, "axis");
        Rt = cp(Rt_, 9 * nt, "R_tree");
        pt = cp(pt_, 3 * nt, "p_tree");
        I6 = cp(I6_, 36 * nt, "I6");
        armature = cp(arm_, nt, "armature");
        G = cp(G_, size_t(nt) * n, "G");
        I0 = cp(I0_, 36, "I0");
        gravity = cp(grav_, 3, "gravity");
        D = cp(D_, size_t(nv) * nv, "D");
        host = host_;
        std::copy(ptr(Ra_, 9, "Ra"), Ra_.data() + 9, Ra);
        std::copy(ptr(pa_, 3, "pa"), pa_.data() + 3, pa);
    }

    void joint(int i, double qi, double* E, double* r) const {  // dynamics_kernels._joint
        const double ax = axis[3 * i], ay = axis[3 * i + 1], az = axis[3 * i + 2];
        const double* R = &Rt[9 * i];
        if (jtype[i] == 0) {
            const double c = std::cos(qi), s = std::sin(qi);
            const double C = 1.0 - c;
            const double Rj[9] = {c + ax * ax * C, ax * ay * C - az * s, ax * az * C + ay * s,
                                  ay * ax * C + az * s, c + ay * ay * C, ay * az * C - ax * s,
                                  az * ax * C - ay * s, az * ay * C + ax * s, c + az * az * C};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    double acc = 0.0;
                    for (int k = 0; k < 3; ++k) acc += R[3 * a + k] * Rj[3 * k + b];
                    E[3 * b + a] = acc;
                }
                r[a] = pt[3 * i + a];
            }
        } else {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) E[3 * b + a] = R[3 * a + b];
                r[a] = pt[3 * i + a] + (R[3 * a] * ax + R[3 * a + 1] * ay + R[3 * a + 2] * az) * qi;
            }
        }
    }

    // q = G z (zero coefficients skipped: exact)
    void full(const double* z, double* q) const {
        for (int i = 0; i < nt; ++i) {
            double acc = 0.0;
            for (int j = 0; j < n; ++j)
                if (G[size_t(i) * n + j] != 0.0) acc += G[size_t(i) * n + j] * z[j];
            q[i] = acc;
        }
    }

    // floating_base_kernels.fb_terms: H (N x N, N = 6 + nt, armature on the joint diagonal) and h (N); with_h false:
    // the CRBA alone (the same arithmetic for H)
    void fb_terms(const double* q, const double* qd, const double* V0, const double* fext, const double* fbase,
                  const double* g_base, double* H, double* h, bool with_h) const {
        const int N = 6 + nt;
        std::vector<double> E(9 * nt), r(3 * nt), S(6 * nt, 0.0);
        for (int i = 0; i < nt; ++i) {
            joint(i, q[i], &E[9 * i], &r[3 * i]);
            for (int k = 0; k < 3; ++k) S[6 * i + k + 3 * jtype[i]] = axis[3 * i + k];
        }
        double tmp[6], tmp2[6];
        if (with_h) {
            std::vector<double> v(6 * nt, 0.0), a(6 * nt, 0.0), f(6 * nt, 0.0);
            double a0[6] = {0, 0, 0, 0, 0, 0};
            for (int k = 0; k < 3; ++k) a0[3 + k] = -g_base[k];
            double Iv[6];
            for (int i = 0; i < nt; ++i) {
                const int p = parent[i];
                if (p >= 0) {
                    xmot(&E[9 * i], &r[3 * i], &v[6 * p], &v[6 * i]);
                    xmot(&E[9 * i], &r[3 * i], &a[6 * p], &a[6 * i]);
                } else {
                    xmot(&E[9 * i], &r[3 * i], V0, &v[6 * i]);
                    xmot(&E[9 * i], &r[3 * i], a0, &a[6 * i]);
                }
                for (int k = 0; k < 6; ++k) {
                    v[6 * i + k] += S[6 * i + k] * qd[i];
                    tmp[k] = S[6 * i + k] * qd[i];
                }
                crm(&v[6 * i], tmp, tmp2);
                for (int k = 0; k < 6; ++k) a[6 * i + k] += tmp2[k];
                for (int k = 0; k < 6; ++k) {
                    double acc_a = 0.0, acc_v = 0.0;
                    for (int l = 0; l < 6; ++l) {
                        acc_a += I6[36 * i + 6 * k + l] * a[6 * i + l];
                        acc_v += I6[36 * i + 6 * k + l] * v[6 * i + l];
                    }
                    f[6 * i + k] = acc_a - fext[6 * i + k];
                    Iv[k] = acc_v;
                }
                crf(&v[6 * i], Iv, tmp2);
                for (int k = 0; k < 6; ++k) f[6 * i + k] += tmp2[k];
            }
            double f0[6];
            for (int k = 0; k < 6; ++k) {
                double acc_a = 0.0, acc_v = 0.0;
                for (int l = 0; l < 6; ++l) {
                    acc_a += I0[6 * k + l] * a0[l];
                    acc_v += I0[6 * k + l] * V0[l];
                }
                f0[k] = acc_a - fbase[k];
                Iv[k] = acc_v;
            }
            crf(V0, Iv, tmp2);
            for (int k = 0; k < 6; ++k) f0[k] += tmp2[k];
            for (int k = 0; k < N; ++k) h[k] = 0.0;
            for (int i = nt - 1; i >= 0; --i) {
                double acc = 0.0;
                for (int k = 0; k < 6; ++k) acc += S[6 * i + k] * f[6 * i + k];
                h[6 + i] = acc;
                const int p = parent[i];
                if (p >= 0)
                    xtforce_add(&E[9 * i], &r[3 * i], &f[6 * i], &f[6 * p]);
                else
                    xtforce_add(&E[9 * i], &r[3 * i], &f[6 * i], f0);
            }
            for (int k = 0; k < 6; ++k) h[k] = f0[k];
        }
        // CRBA with the base as a 6-DOF joint
        std::vector<double> Ic(I6);
        double Ic0[36];
        std::copy(I0.begin(), I0.end(), Ic0);
        for (int i = nt - 1; i >= 0; --i) {
            const int p = parent[i];
            if (p >= 0)
                xt_I_x_add(&E[9 * i], &r[3 * i], &Ic[36 * i], &Ic[36 * p]);
            else
                xt_I_x_add(&E[9 * i], &r[3 * i], &Ic[36 * i], Ic0);
        }
        for (int k = 0; k < N * N; ++k) H[k] = 0.0;
        for (int aa = 0; aa < 6; ++aa)
            for (int bb = 0; bb < 6; ++bb) H[N * aa + bb] = 0.5 * (Ic0[6 * aa + bb] + Ic0[6 * bb + aa]);
        double F[6];
        for (int i = 0; i < nt; ++i) {
            for (int k = 0; k < 6; ++k) {
                double acc = 0.0;
                for (int l = 0; l < 6; ++l) acc += Ic[36 * i + 6 * k + l] * S[6 * i + l];
                F[k] = acc;
            }
            double acc = 0.0;
            for (int k = 0; k < 6; ++k) acc += S[6 * i + k] * F[k];
            H[N * (6 + i) + 6 + i] = acc + armature[i];
            int j = i;
            while (true) {
                for (int k = 0; k < 6; ++k) tmp[k] = 0.0;
                xtforce_add(&E[9 * j], &r[3 * j], F, tmp);
                for (int k = 0; k < 6; ++k) F[k] = tmp[k];
                j = parent[j];
                if (j < 0) {
                    for (int k = 0; k < 6; ++k) {
                        H[N * k + 6 + i] = F[k];
                        H[N * (6 + i) + k] = F[k];
                    }
                    break;
                }
                double ac = 0.0;
                for (int k = 0; k < 6; ++k) ac += F[k] * S[6 * j + k];
                H[N * (6 + i) + 6 + j] = ac;
                H[N * (6 + j) + 6 + i] = ac;
            }
        }
    }

    // Gf^T H Gf as (Gf^T H) Gf and Gf^T h (zero entries of Gf skipped: exact)
    inline double Gf(int k, int a) const {  // Gf (N x nv)
        if (k < 6 || a < 6) return (k == a) ? 1.0 : 0.0;
        return G[size_t(k - 6) * n + (a - 6)];
    }
    void reduce(const double* H, const double* h, double* M, double* hz) const {
        const int N = 6 + nt;
        std::vector<double> Y(size_t(nv) * N);
        for (int a = 0; a < nv; ++a)
            for (int l = 0; l < N; ++l) {
                double acc = 0.0;
                for (int k = 0; k < N; ++k) {
                    const double g = Gf(k, a);
                    if (g != 0.0) acc += g * H[N * k + l];
                }
                Y[size_t(N) * a + l] = acc;
            }
        for (int a = 0; a < nv; ++a)
            for (int b = 0; b < nv; ++b) {
                double acc = 0.0;
                for (int l = 0; l < N; ++l) {
                    const double g = Gf(l, b);
                    if (g != 0.0) acc += Y[size_t(N) * a + l] * g;
                }
                M[nv * a + b] = acc;
            }
        if (h != nullptr)
            for (int a = 0; a < nv; ++a) {
                double acc = 0.0;
                for (int k = 0; k < N; ++k) {
                    const double g = Gf(k, a);
                    if (g != 0.0) acc += g * h[k];
                }
                hz[a] = acc;
            }
    }

    // FloatingBaseBody.terms (numba backend): M (nv x nv), h (nv)
    void terms(const double* R, const double* z, const double* nu, const double* fext, const double* fbase, double* M,
               double* hz) const {
        const int N = 6 + nt;
        std::vector<double> q(nt), qd(nt), H(size_t(N) * N), h(N);
        full(z, q.data());
        full(nu + 6, qd.data());
        double gb[3];
        mtv3(R, gravity.data(), gb);
        fb_terms(q.data(), qd.data(), nu, fext, fbase, gb, H.data(), h.data(), true);
        reduce(H.data(), h.data(), M, hz);
    }

    // FloatingBaseBody.mass_matrix (terms with nu = 0; only H is used)
    void mass_matrix(const double* z, double* M) const {
        const int N = 6 + nt;
        std::vector<double> q(nt), H(size_t(N) * N);
        full(z, q.data());
        fb_terms(q.data(), nullptr, nullptr, nullptr, nullptr, nullptr, H.data(), nullptr, false);
        reduce(H.data(), nullptr, M, nullptr);
    }

    // dynamics_kernels.body_poses with the base pose (R, p)
    void poses(const double* R, const double* p, const double* z, double* Rw, double* pw) const {
        std::vector<double> q(nt);
        full(z, q.data());
        double E[9], r[3];
        for (int i = 0; i < nt; ++i) {
            joint(i, q[i], E, r);
            const int pp = parent[i];
            const double* Rp = pp < 0 ? R : &Rw[9 * pp];
            for (int a = 0; a < 3; ++a) {
                double acc = 0.0;
                for (int k = 0; k < 3; ++k) acc += Rp[3 * a + k] * r[k];
                pw[3 * i + a] = acc + (pp < 0 ? p[a] : pw[3 * pp + a]);
                for (int b = 0; b < 3; ++b) {
                    double s = 0.0;
                    for (int k = 0; k < 3; ++k) s += Rp[3 * a + k] * E[3 * b + k];
                    Rw[9 * i + 3 * a + b] = s;
                }
            }
        }
    }

    // _FloatingArm.hand_pose: Rw[host] @ Ra, Rw[host] @ pa + pw[host]
    void hand_pose(const double* R, const double* p, const double* z, double* Rh, double* ph) const {
        std::vector<double> Rw(9 * nt), pw(3 * nt);
        poses(R, p, z, Rw.data(), pw.data());
        mm3(&Rw[9 * host], Ra, Rh);
        double t[3];
        mv3(&Rw[9 * host], pa, t);
        for (int k = 0; k < 3; ++k) ph[k] = t[k] + pw[3 * host + k];
    }

    // FloatingBaseBody.point_jacobian of the world point x fixed to the tree body `body`: Jv, Jw (3 x nv)
    void point_jacobian(const double* R, const double* p, const double* z, int body, const double* x, double* Jv,
                        double* Jw) const {
        const int N = 6 + nt;
        std::vector<double> Rw(9 * nt), pw(3 * nt), Jvf(3 * N, 0.0), Jwf(3 * N, 0.0);
        poses(R, p, z, Rw.data(), pw.data());
        double d[3] = {x[0] - p[0], x[1] - p[1], x[2] - p[2]}, W[9], Wn[9], WR[9];
        skew(d, W);
        for (int k = 0; k < 9; ++k) Wn[k] = -W[k];
        mm3(Wn, R, WR);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                Jvf[N * a + b] = WR[3 * a + b];
                Jvf[N * a + 3 + b] = R[3 * a + b];
                Jwf[N * a + b] = R[3 * a + b];
            }
        int i = body;
        while (i >= 0) {
            double ax[3], dx[3], c[3];
            mv3(&Rw[9 * i], &axis[3 * i], ax);
            if (jtype[i] == 0) {
                for (int k = 0; k < 3; ++k) dx[k] = x[k] - pw[3 * i + k];
                cross(ax, dx, c);
                for (int k = 0; k < 3; ++k) {
                    Jvf[N * k + 6 + i] = c[k];
                    Jwf[N * k + 6 + i] = ax[k];
                }
            } else {
                for (int k = 0; k < 3; ++k) Jvf[N * k + 6 + i] = ax[k];
            }
            i = parent[i];
        }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < nv; ++b) {
                double av = 0.0, aw = 0.0;
                for (int k = 0; k < N; ++k) {
                    const double g = Gf(k, b);
                    if (g != 0.0) {
                        av += Jvf[N * a + k] * g;
                        aw += Jwf[N * a + k] * g;
                    }
                }
                Jv[nv * a + b] = av;
                Jw[nv * a + b] = aw;
            }
    }

    // The base rows of mass_matrix(z) alone: M_00 (6 x 6) and M_0j (6 x n), the same operations as fb_terms + reduce for
    // these entries (the joint block, unused by the base twist, is not formed); fixed-size buffers, no allocation.
    static constexpr int NT_MAX = 16;
    void base_rows(const double* z, Eigen::Matrix<double, 6, 6>& M00, double* M0j) const {
        if (nt > NT_MAX) throw std::invalid_argument("base_rows: too many tree bodies");
        double q[NT_MAX], E[9 * NT_MAX], r[3 * NT_MAX], S[6 * NT_MAX] = {0}, Ic[36 * NT_MAX], Ic0[36], Hb[6 * NT_MAX];
        full(z, q);
        for (int i = 0; i < nt; ++i) {
            joint(i, q[i], &E[9 * i], &r[3 * i]);
            for (int k = 0; k < 3; ++k) S[6 * i + k + 3 * jtype[i]] = axis[3 * i + k];
        }
        std::copy(I6.begin(), I6.end(), Ic);
        std::copy(I0.begin(), I0.end(), Ic0);
        for (int i = nt - 1; i >= 0; --i) {
            const int p = parent[i];
            if (p >= 0)
                xt_I_x_add(&E[9 * i], &r[3 * i], &Ic[36 * i], &Ic[36 * p]);
            else
                xt_I_x_add(&E[9 * i], &r[3 * i], &Ic[36 * i], Ic0);
        }
        for (int aa = 0; aa < 6; ++aa)
            for (int bb = 0; bb < 6; ++bb) M00(aa, bb) = 0.5 * (Ic0[6 * aa + bb] + Ic0[6 * bb + aa]);
        double F[6], tmp[6];
        for (int i = 0; i < nt; ++i) {
            for (int k = 0; k < 6; ++k) {
                double acc = 0.0;
                for (int l = 0; l < 6; ++l) acc += Ic[36 * i + 6 * k + l] * S[6 * i + l];
                F[k] = acc;
            }
            int j = i;
            while (j >= 0) {
                for (int k = 0; k < 6; ++k) tmp[k] = 0.0;
                xtforce_add(&E[9 * j], &r[3 * j], F, tmp);
                for (int k = 0; k < 6; ++k) F[k] = tmp[k];
                j = parent[j];
            }
            for (int k = 0; k < 6; ++k) Hb[nt * k + i] = F[k];
        }
        for (int a = 0; a < 6; ++a)
            for (int jj = 0; jj < n; ++jj) {
                double acc = 0.0;
                for (int k = 0; k < nt; ++k) {
                    const double g = G[size_t(k) * n + jj];
                    if (g != 0.0) acc += Hb[nt * a + k] * g;
                }
                M0j[n * a + jj] = acc;
            }
    }

    // space_pingpong_dynamic._base_twist: V_b = M_00^-1 (h_b - M_0j zd), h_b the momentum (H, L) in base coordinates.
    // Returns the LU of M_00 and M_0j for reuse (gen_jacobian).
    void base_twist(const double* R, const double* p, const double* z, const double* zd, const double* Hm,
                    const double* Lm, double* V, Eigen::Matrix<double, 6, 6>* M00_out = nullptr,
                    MatX* M0j_out = nullptr) const {
        double M0j[6 * NT_MAX];
        Eigen::Matrix<double, 6, 6> M00;
        base_rows(z, M00, M0j);
        double pL[3], HpL[3], hb[6];
        cross(p, Lm, pL);
        for (int k = 0; k < 3; ++k) HpL[k] = Hm[k] - pL[k];
        mtv3(R, HpL, hb);
        mtv3(R, Lm, hb + 3);
        Eigen::Matrix<double, 6, 1> rhs;
        for (int a = 0; a < 6; ++a) {
            double acc = 0.0;
            for (int j = 0; j < n; ++j) acc += M0j[n * a + j] * zd[j];
            rhs[a] = hb[a] - acc;
        }
        Eigen::Matrix<double, 6, 1> x = M00.partialPivLu().solve(rhs);
        for (int a = 0; a < 6; ++a) V[a] = x[a];
        if (M00_out) *M00_out = M00;
        if (M0j_out) {
            M0j_out->resize(6, n);
            for (int a = 0; a < 6; ++a)
                for (int j = 0; j < n; ++j) (*M0j_out)(a, j) = M0j[n * a + j];
        }
    }

    // space_pingpong_dynamic._gen_jacobian: Jg (6 x n_arm) and the drift (6) of the point x fixed to the hand
    void gen_jacobian(const double* R, const double* p, const double* z, const double* x, const double* Hm,
                      const double* Lm, int n_arm, double* Jg, double* drift) const {
        std::vector<double> Jv(3 * nv), Jw(3 * nv), zd0(n, 0.0);
        point_jacobian(R, p, z, host, x, Jv.data(), Jw.data());
        double V0[6];
        Eigen::Matrix<double, 6, 6> M00;
        MatX M0j;
        base_twist(R, p, z, zd0.data(), Hm, Lm, V0, &M00, &M0j);
        Eigen::MatrixXd Gs = M00.partialPivLu().solve(Eigen::MatrixXd(M0j));  // (6, n)
        for (int row = 0; row < 6; ++row) {
            const double* J = row < 3 ? &Jv[nv * row] : &Jw[nv * (row - 3)];
            for (int j = 0; j < n_arm; ++j) {
                double acc = 0.0;
                for (int k = 0; k < 6; ++k) acc += J[k] * Gs(k, j);
                Jg[n_arm * row + j] = J[6 + j] - acc;
            }
            double acc = 0.0;
            for (int k = 0; k < 6; ++k) acc += J[k] * V0[k];
            drift[row] = acc;
        }
    }

    // mass properties for the momentum (FloatingBaseBody.momentum): tree body masses and COMs (body frames), base mass and COM
    std::vector<double> mass, com;
    double m0 = 0.0, c0[3] = {0, 0, 0}, mass_total = 0.0;
    void set_mass_props(CArr mass_, CArr com_, double m0_, CArr c0_, double mt) {
        mass.assign(ptr(mass_, nt, "mass"), mass_.data() + nt);
        com.assign(ptr(com_, 3 * nt, "com"), com_.data() + 3 * nt);
        m0 = m0_;
        std::copy(ptr(c0_, 3, "c0"), c0_.data() + 3, c0);
        mass_total = mt;
    }

    // FloatingBaseBody.momentum: H_O, L (world, about the origin) and the system COM c
    void momentum(const double* R, const double* p, const double* z, const double* nu, double* HO, double* L,
                  double* c) const {
        if (mass.empty()) throw std::logic_error("momentum: set_mass_props first");
        if (nt > NT_MAX) throw std::invalid_argument("momentum: too many tree bodies");
        double q[NT_MAX], qd[NT_MAX], E[9], r[3], v[6 * NT_MAX], Rw[9 * NT_MAX], pw[3 * NT_MAX];
        full(z, q);
        full(nu + 6, qd);
        for (int i = 0; i < nt; ++i) {  // floating_base._forward (velocities)
            joint(i, q[i], E, r);
            const int pp = parent[i];
            xmot(E, r, pp < 0 ? nu : &v[6 * pp], &v[6 * i]);
            for (int k = 0; k < 6; ++k) v[6 * i + k] += S_(i, k) * qd[i];
        }
        poses(R, p, z, Rw, pw);
        double hb[6], F[3], N[3], t[3];
        for (int k = 0; k < 3; ++k) HO[k] = L[k] = 0.0;
        for (int i = -1; i < nt; ++i) {  // base first, then the tree bodies (_to_world)
            const double* I = i < 0 ? I0.data() : &I6[36 * i];
            const double* vv = i < 0 ? nu : &v[6 * i];
            for (int a = 0; a < 6; ++a) {
                double acc = 0.0;
                for (int l = 0; l < 6; ++l) acc += I[6 * a + l] * vv[l];
                hb[a] = acc;
            }
            const double* Ri = i < 0 ? R : &Rw[9 * i];
            const double* pi = i < 0 ? p : &pw[3 * i];
            mv3(Ri, hb + 3, F);
            mv3(Ri, hb, N);
            cross(pi, F, t);
            for (int k = 0; k < 3; ++k) {
                HO[k] += N[k] + t[k];
                L[k] += F[k];
            }
        }
        double cb[3], acc[3] = {0, 0, 0};
        mv3(R, c0, cb);
        for (int i = 0; i < nt; ++i) {
            double cs[3];
            mv3(&Rw[9 * i], &com[3 * i], cs);
            for (int k = 0; k < 3; ++k) acc[k] += mass[i] * (cs[k] + pw[3 * i + k]);
        }
        for (int k = 0; k < 3; ++k) c[k] = (m0 * (cb[k] + p[k]) + acc[k]) / mass_total;
    }
    inline double S_(int i, int k) const { return (k - 3 * jtype[i] >= 0 && k - 3 * jtype[i] < 3) ? axis[3 * i + k - 3 * jtype[i]] : 0.0; }

    // FloatingBaseBody.forward_dynamics: nudot = M^-1 ([0; tau] - h - D nu) (CRBA + Cholesky)
    void forward_dynamics(const double* R, const double* z, const double* nu, const double* tau, const double* fext,
                          const double* fbase, double* out) const {
        std::vector<double> M(size_t(nv) * nv), h(nv);
        terms(R, z, nu, fext, fbase, M.data(), h.data());
        Eigen::MatrixXd A(nv, nv);
        Eigen::VectorXd r(nv);
        for (int a = 0; a < nv; ++a) {
            for (int b = 0; b < nv; ++b) A(a, b) = M[nv * a + b];
            double acc = 0.0;
            for (int b = 0; b < nv; ++b) acc += D[size_t(nv) * a + b] * nu[b];
            r[a] = -h[a] - acc;
        }
        for (int j = 0; j < n; ++j) r[6 + j] += tau[j];
        Eigen::LLT<Eigen::MatrixXd> llt(A);
        if (llt.info() != Eigen::Success) throw std::runtime_error("mass matrix not positive definite");
        Eigen::VectorXd y = llt.matrixL().solve(r);
        Eigen::VectorXd x = llt.matrixU().solve(y);
        for (int a = 0; a < nv; ++a) out[a] = x[a];
    }

    // FloatingBaseBody.step_rk4: RK4 on (quaternion, p, z, nu), the quaternion renormalised at the end
    void step_rk4(const double* R, const double* p, const double* z, const double* nu, const double* tau, double dt,
                  const double* fext, const double* fbase, double* R1, double* p1, double* z1, double* nu1) const {
        const int L = 4 + 3 + n + nv;  // y = (qt, p, z, nu)
        std::vector<double> y0(L), k1(L), k2(L), k3(L), k4(L), yt(L);
        R_to_quat(R, &y0[0]);
        for (int k = 0; k < 3; ++k) y0[4 + k] = p[k];
        for (int k = 0; k < n; ++k) y0[7 + k] = z[k];
        for (int k = 0; k < nv; ++k) y0[7 + n + k] = nu[k];
        auto f = [&](const std::vector<double>& y, std::vector<double>& dy) {
            double Rq[9];
            quat_to_R(&y[0], Rq);
            const double* nuy = &y[7 + n];
            quat_rate(&y[0], nuy, &dy[0]);
            mv3(Rq, nuy + 3, &dy[4]);
            for (int k = 0; k < n; ++k) dy[7 + k] = nuy[6 + k];
            forward_dynamics(Rq, &y[7], nuy, tau, fext, fbase, &dy[7 + n]);
        };
        f(y0, k1);
        const double hdt = 0.5 * dt;
        for (int k = 0; k < L; ++k) yt[k] = y0[k] + hdt * k1[k];
        f(yt, k2);
        for (int k = 0; k < L; ++k) yt[k] = y0[k] + hdt * k2[k];
        f(yt, k3);
        for (int k = 0; k < L; ++k) yt[k] = y0[k] + dt * k3[k];
        f(yt, k4);
        const double c6 = dt / 6.0;
        std::vector<double> y1(L);
        for (int k = 0; k < L; ++k) y1[k] = y0[k] + c6 * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]);
        const double nq = std::sqrt(y1[0] * y1[0] + y1[1] * y1[1] + y1[2] * y1[2] + y1[3] * y1[3]);
        double qt[4];
        for (int k = 0; k < 4; ++k) qt[k] = y1[k] / nq;
        quat_to_R(qt, R1);
        for (int k = 0; k < 3; ++k) p1[k] = y1[4 + k];
        for (int k = 0; k < n; ++k) z1[k] = y1[7 + k];
        for (int k = 0; k < nv; ++k) nu1[k] = y1[7 + n + k];
    }
};

// ------------------------------------------------------------------------------------------------ quintic segments
struct Segs {  // Quintic.segs: (a, b, c (6, 7)) per segment
    std::vector<double> a, b, c;
    int size() const { return int(a.size()); }
    // Quintic.eval: the last segment with t >= a
    void eval(double t, double* q, double* qd, double* qdd) const {
        for (int i = size() - 1; i >= 0; --i) {
            if (t >= a[i]) {
                const double s = t - a[i];
                const double P[6] = {1.0, s, std::pow(s, 2.0), std::pow(s, 3.0), std::pow(s, 4.0), std::pow(s, 5.0)};
                const double Dd[6] = {0.0, 1.0, 2 * s, 3 * std::pow(s, 2.0), 4 * std::pow(s, 3.0), 5 * std::pow(s, 4.0)};
                const double DD[6] = {0.0, 0.0, 2.0, 6 * s, 12 * std::pow(s, 2.0), 20 * std::pow(s, 3.0)};
                const double* C = &c[42 * i];
                for (int j = 0; j < 7; ++j) {
                    double x = 0.0, y = 0.0, w = 0.0;
                    for (int k = 0; k < 6; ++k) {
                        x += P[k] * C[7 * k + j];
                        y += Dd[k] * C[7 * k + j];
                        w += DD[k] * C[7 * k + j];
                    }
                    q[j] = x;
                    if (qd) qd[j] = y;
                    if (qdd) qdd[j] = w;
                }
                return;
            }
        }
        for (int j = 0; j < 7; ++j) {
            q[j] = c[j];
            if (qd) qd[j] = 0.0;
            if (qdd) qdd[j] = 0.0;
        }
    }
};

Segs segs_from(const CArr& a, const CArr& b, const CArr& c) {
    Segs S;
    const size_t k = a.size();
    if (b.size() != k || c.size() != 42 * k) throw std::invalid_argument("segments: a (k,), b (k,), c (k, 6, 7)");
    S.a.assign(a.data(), a.data() + k);
    S.b.assign(b.data(), b.data() + k);
    S.c.assign(c.data(), c.data() + 42 * k);
    return S;
}

// Quintic._coef: coefficients (6, 7) of the quintic over [0, T]
void quintic_coef(double T, const double* q0, const double* v0, const double* a0, const double* q1, const double* v1,
                  const double* a1, double* C) {
    Eigen::Matrix3d M;
    M << std::pow(T, 3.0), std::pow(T, 4.0), std::pow(T, 5.0), 3 * std::pow(T, 2.0), 4 * std::pow(T, 3.0),
        5 * std::pow(T, 4.0), 6 * T, 12 * std::pow(T, 2.0), 20 * std::pow(T, 3.0);
    Eigen::Matrix<double, 3, 7> rhs;
    const double T2 = std::pow(T, 2.0);
    for (int j = 0; j < 7; ++j) {
        const double c0 = q0[j], c1 = v0[j], c2 = 0.5 * a0[j];
        rhs(0, j) = q1[j] - (c0 + c1 * T + c2 * T2);
        rhs(1, j) = v1[j] - (c1 + 2 * c2 * T);
        rhs(2, j) = a1[j] - 2 * c2;
        C[j] = c0;
        C[7 + j] = c1;
        C[14 + j] = c2;
    }
    Eigen::Matrix<double, 3, 7> c345 = M.partialPivLu().solve(rhs);
    for (int r = 0; r < 3; ++r)
        for (int j = 0; j < 7; ++j) C[7 * (3 + r) + j] = c345(r, j);
}

struct Limits {  // franka_limits: Q_MIN, Q_MAX, QD_MAX, QDD_MAX, QDDD_MAX
    double qmin[7], qmax[7], qd[7], qdd[7], qddd[7];
};

// segment_limits: (pos, vel, acc, jerk, worst, joint_acc_max)
void segment_limits(const Limits& Lm, const double* c, double T, double dt, double* out, int* jacc) {
    const int N = std::max(int(std::ceil(T / dt)) + 1, 3);
    const double step = T / double(N - 1);
    double fpos[7], fvel[7], facc[7], fjerk[7];
    double mp[7] = {0}, mv[7] = {0}, ma[7] = {0}, mj[7] = {0};
    double cen[7];
    for (int j = 0; j < 7; ++j) cen[j] = 0.5 * (Lm.qmax[j] + Lm.qmin[j]);
    for (int i = 0; i < N; ++i) {
        double s = double(i) * step + 0.0;
        if (i == N - 1) s = T;
        const double s2 = s * s, s3 = std::pow(s, 3.0), s4 = std::pow(s, 4.0), s5 = std::pow(s, 5.0);
        const double P[6] = {1.0, s, s2, s3, s4, s5};
        const double D1[6] = {0.0, 1.0, 2 * s, 3 * s2, 4 * s3, 5 * s4};
        const double D2[6] = {0.0, 0.0, 2.0, 6 * s, 12 * s2, 20 * s3};
        const double D3[6] = {0.0, 0.0, 0.0, 6.0, 24 * s, 60 * s2};
        for (int j = 0; j < 7; ++j) {
            double x = 0.0, y = 0.0, w = 0.0, u = 0.0;
            for (int k = 0; k < 6; ++k) {
                const double ck = c[7 * k + j];
                x += P[k] * ck;
                y += D1[k] * ck;
                w += D2[k] * ck;
                u += D3[k] * ck;
            }
            mp[j] = std::max(mp[j], std::fabs(x - cen[j]));
            mv[j] = std::max(mv[j], std::fabs(y));
            ma[j] = std::max(ma[j], std::fabs(w));
            mj[j] = std::max(mj[j], std::fabs(u));
        }
    }
    double best[4] = {-1.0, -1.0, -1.0, -1.0};
    int ja = 0;
    for (int j = 0; j < 7; ++j) {
        fpos[j] = mp[j] / (0.5 * (Lm.qmax[j] - Lm.qmin[j]));
        fvel[j] = mv[j] / Lm.qd[j];
        facc[j] = ma[j] / Lm.qdd[j];
        fjerk[j] = mj[j] / Lm.qddd[j];
        best[0] = std::max(best[0], fpos[j]);
        best[1] = std::max(best[1], fvel[j]);
        if (facc[j] > best[2]) {
            best[2] = facc[j];
            ja = j;
        }
        best[3] = std::max(best[3], fjerk[j]);
    }
    for (int k = 0; k < 4; ++k) out[k] = best[k];
    out[4] = std::max(std::max(best[0], best[1]), std::max(best[2], best[3]));
    *jacc = ja + 1;
}

// ------------------------------------------------------------------------------------------------ the paddle arm (PandaArm + Paddle)
struct Paddle {
    int nb = 0;
    std::vector<double> cR, cp, cax;  // chain bodies: R (3, 3), pos (+ base for the root), joint axis
    std::vector<int> slot;            // -100: no joint; else the q slot (< 0: value 0)
    double ee_offset = 0.0, blade_t = 0.0, qmin[7], qmax[7], qpref[7];
    double RHE[9];

    Paddle(CArr cR_, CArr cp_, CArr cax_, CIArr slot_, double ee, double bt, CArr qmin_, CArr qmax_, CArr qpref_,
           CArr RHE_) {
        nb = int(slot_.size());
        cR.assign(ptr(cR_, 9 * nb, "chain R"), cR_.data() + 9 * nb);
        cp.assign(ptr(cp_, 3 * nb, "chain p"), cp_.data() + 3 * nb);
        cax.assign(ptr(cax_, 3 * nb, "chain axis"), cax_.data() + 3 * nb);
        slot.assign(slot_.data(), slot_.data() + nb);
        ee_offset = ee;
        blade_t = bt;
        std::copy(ptr(qmin_, 7, "q_min"), qmin_.data() + 7, qmin);
        std::copy(ptr(qmax_, 7, "q_max"), qmax_.data() + 7, qmax);
        std::copy(ptr(qpref_, 7, "Q_PREF"), qpref_.data() + 7, qpref);
        std::copy(ptr(RHE_, 9, "R_HAND_EE"), RHE_.data() + 9, RHE);
    }

    // PandaKinematics.hand
    void hand(const double* q, double* R, double* p) const {
        double Rc[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, pc[3] = {0, 0, 0}, t[3];
        for (int b = 0; b < nb; ++b) {
            mv3(Rc, &cp[3 * b], t);
            for (int k = 0; k < 3; ++k) pc[k] = t[k] + pc[k];
            mm3(Rc, &cR[9 * b], Rc);
            if (slot[b] == -100) continue;
            const double v = slot[b] < 0 ? 0.0 : q[slot[b]];
            const double* ax = &cax[3 * b];
            if (ax[0] == 0.0 && ax[1] == 0.0) {
                const double sg = ax[2] > 0 ? 1.0 : (ax[2] < 0 ? -1.0 : 0.0);
                const double c = std::cos(v), s = std::sin(v) * sg;
                for (int a = 0; a < 3; ++a) {
                    const double r0 = Rc[3 * a], r1 = Rc[3 * a + 1];
                    Rc[3 * a] = c * r0 + s * r1;
                    Rc[3 * a + 1] = c * r1 - s * r0;
                }
            } else {  // mjcf.axis_angle_R
                const double x = ax[0], y = ax[1], z = ax[2], c = std::cos(v), s = std::sin(v), C = 1.0 - c;
                const double Rj[9] = {c + x * x * C, x * y * C - z * s, x * z * C + y * s,
                                      y * x * C + z * s, c + y * y * C, y * z * C - x * s,
                                      z * x * C - y * s, z * y * C + x * s, c + z * z * C};
                mm3(Rc, Rj, Rc);
            }
        }
        std::copy(Rc, Rc + 9, R);
        std::copy(pc, pc + 3, p);
    }

    // PandaArm.fk: (R_hand @ R_HAND_EE, p_hand + ee_offset * R_hand[:, 2])
    void fk(const double* q, double* TR, double* Tp) const {
        double R[9], p[3];
        hand(q, R, p);
        mm3(R, RHE, TR);
        for (int k = 0; k < 3; ++k) Tp[k] = p[k] + ee_offset * R[3 * k + 2];
    }

    // Paddle.pose: face centre and normal (frame columns: T[:, 2], T[:, 0], T[:, 1])
    void pose(const double* q, double* face, double* nn, double* TR = nullptr) const {
        double R[9], p[3];
        fk(q, R, p);
        for (int k = 0; k < 3; ++k) {
            nn[k] = R[3 * k + 1];
            face[k] = p[k] + 0.5 * blade_t * nn[k];
        }
        if (TR) std::copy(R, R + 9, TR);
    }

    // PandaArm.jacobian: 6 x 7 of [p; rotvec] by forward differences (eps 1e-6)
    void jacobian(const double* q, double* J, double eps = 1e-6) const {
        double R0[9], p0[3];
        fk(q, R0, p0);
        for (int i = 0; i < 7; ++i) {
            double qi[7];
            for (int j = 0; j < 7; ++j) qi[j] = q[j] + eps * (i == j ? 1.0 : 0.0);
            double Ri[9], pi[3], Rr[9];
            fk(qi, Ri, pi);
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    double acc = 0.0;
                    for (int k = 0; k < 3; ++k) acc += R0[3 * k + a] * Ri[3 * k + b];
                    Rr[3 * a + b] = acc;
                }
            const double dw[3] = {0.5 * (Rr[7] - Rr[5]), 0.5 * (Rr[2] - Rr[6]), 0.5 * (Rr[3] - Rr[1])};
            for (int k = 0; k < 3; ++k) {
                J[7 * k + i] = (pi[k] - p0[k]) / eps;
                J[7 * (3 + k) + i] = dw[k] / eps;
            }
        }
    }

    // Paddle.ik: (q, error norm)
    double ik(const double* p, const double* n, const double* q_seed, double* q, double tol = 1e-10, int n_iter = 80,
              double null_gain = 0.5) const {
        const double nrm = norm3(n);
        const double nd[3] = {n[0] / nrm, n[1] / nrm, n[2] / nrm};
        std::copy(q_seed, q_seed + 7, q);
        const double h = 0.5 * blade_t;
        double err = std::numeric_limits<double>::infinity();
        for (int it = 0; it < n_iter; ++it) {
            double pf[3], nn[3], TR[9];
            pose(q, pf, nn, TR);
            double c[3], axis[3];
            cross(nn, nd, c);
            const double sn = norm3(c), cs = dot3(nn, nd);
            if (sn < 1e-12) {
                if (cs > 0) {
                    axis[0] = axis[1] = axis[2] = 0.0;
                } else {
                    const double e1[3] = {1.0, 0.0, 0.0}, e2[3] = {0.0, 1.0, 0.0};
                    cross(nn, std::fabs(nn[0]) < 0.9 ? e1 : e2, axis);
                }
                const double na = std::max(norm3(axis), 1e-30);
                for (int k = 0; k < 3; ++k) axis[k] = axis[k] / na;
            } else {
                for (int k = 0; k < 3; ++k) axis[k] = c[k] / sn;
            }
            const double ang = std::atan2(sn, cs);
            double e[6];
            for (int k = 0; k < 3; ++k) {
                e[k] = p[k] - pf[k];
                e[3 + k] = axis[k] * ang;
            }
            double ee = 0.0;
            for (int k = 0; k < 6; ++k) ee += e[k] * e[k];
            err = std::sqrt(ee);
            if (err < tol) break;
            double J6[42];
            jacobian(q, J6);
            MatX A(6, 7);
            double hn[3] = {h * nn[0], h * nn[1], h * nn[2]};
            double Pn[9];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) Pn[3 * a + b] = ((a == b) ? 1.0 : 0.0) - nn[a] * nn[b];
            for (int i = 0; i < 7; ++i) {
                double jw[3], cr[3], w[3] = {J6[7 * 3 + i], J6[7 * 4 + i], J6[7 * 5 + i]};
                mv3(TR, w, jw);  // Jw = T[:3, :3] @ J6[3:]
                cross(jw, hn, cr);
                for (int k = 0; k < 3; ++k) A(k, i) = J6[7 * k + i] + cr[k];
                double pw[3];
                mv3(Pn, jw, pw);
                for (int k = 0; k < 3; ++k) A(3 + k, i) = pw[k];
            }
            MatX AAt(6, 6);
            for (int a = 0; a < 6; ++a)
                for (int b = 0; b < 6; ++b) {
                    double acc = 0.0;
                    for (int k = 0; k < 7; ++k) acc += A(a, k) * A(b, k);
                    AAt(a, b) = acc + 1e-10 * ((a == b) ? 1.0 : 0.0);
                }
            MatX Pi = pinv(AAt, 1e-9);
            MatX Ap(7, 6);
            for (int a = 0; a < 7; ++a)
                for (int b = 0; b < 6; ++b) {
                    double acc = 0.0;
                    for (int k = 0; k < 6; ++k) acc += A(k, a) * Pi(k, b);
                    Ap(a, b) = acc;
                }
            double dq[7], dqp[7];
            for (int j = 0; j < 7; ++j) dqp[j] = qpref[j] - q[j];
            for (int a = 0; a < 7; ++a) {
                double acc = 0.0;
                for (int k = 0; k < 6; ++k) acc += Ap(a, k) * e[k];
                double acc2 = 0.0;
                for (int b = 0; b < 7; ++b) {
                    double apa = 0.0;
                    for (int k = 0; k < 6; ++k) apa += Ap(a, k) * A(k, b);
                    const double Nab = null_gain * (((a == b) ? 1.0 : 0.0) - apa);
                    acc2 += Nab * dqp[b];
                }
                dq[a] = acc + acc2;
            }
            double nq = 0.0;
            for (int j = 0; j < 7; ++j) nq += dq[j] * dq[j];
            nq = std::sqrt(nq);
            if (nq > 0.3)
                for (int j = 0; j < 7; ++j) dq[j] *= 0.3 / nq;
            for (int j = 0; j < 7; ++j) q[j] = std::min(std::max(q[j] + dq[j], qmin[j]), qmax[j]);
        }
        return err;
    }
};

// ------------------------------------------------------------------------------------------------ the planner's base prediction
// DynamicSpacePingPong._predict_base: RK2 (midpoint) on SE(3) with the base twist of the momentum along the joint path
void predict_base(const Model& m, const Segs& S, double t0, double t1, const double* R, const double* p,
                  const double* Hm, const double* Lm, double h, double s_hold, double t_guard, double* Ro,
                  double* po) {
    const int n_arm = 7;
    int nst = std::max(int(std::ceil((t1 - t0) / h)), 1);
    const double hh = (t1 - t0) / nst;
    double Rc[9], pc[3];
    std::copy(R, R + 9, Rc);
    std::copy(p, p + 3, pc);
    if (m.n != n_arm + 1) throw std::invalid_argument("predict_base: the Panda with coupled fingers expected");
    double z[n_arm + 1], zd[n_arm + 1];
    double q[7], qd[7], V1[6], V2[6], Rm[9], pm[3];
    auto zz = [&](double t) {
        if (t >= t_guard) throw std::logic_error("predict_base: a time at or after the hit was evaluated");
        S.eval(t, q, qd, nullptr);
        for (int k = 0; k < n_arm; ++k) {
            z[k] = q[k];
            zd[k] = qd[k];
        }
        z[n_arm] = s_hold;  // [q, S_HOLD], [qd, 0]
        zd[n_arm] = 0.0;
    };
    double t = t0;
    for (int i = 0; i < nst; ++i) {
        zz(t);
        m.base_twist(Rc, pc, z, zd, Hm, Lm, V1);
        se3_exp_update(Rc, pc, V1, 0.5 * hh, Rm, pm);
        zz(t + 0.5 * hh);
        m.base_twist(Rm, pm, z, zd, Hm, Lm, V2);
        se3_exp_update(Rc, pc, V2, hh, Rc, pc);
        t += hh;
    }
    std::copy(Rc, Rc + 9, Ro);
    std::copy(pc, pc + 3, po);
}

// DynamicSpacePingPong._paddle_from_hand: face centre and normal from the hand pose
void paddle_from_hand(const Paddle& P, const double* Rh, const double* ph, double* face, double* nn) {
    double Te[9];
    mm3(Rh, P.RHE, Te);
    for (int k = 0; k < 3; ++k) {
        nn[k] = Te[3 * k + 1];
        const double p_end = ph[k] + P.ee_offset * Rh[3 * k + 2];
        face[k] = p_end + 0.5 * P.blade_t * nn[k];
    }
}

// ------------------------------------------------------------------------------------------------ rail vehicle
// The time loop of scripts/mechanics/run_rail_joint_vibration.py (simulate), mirrored step by step: body poses, Hertz
// contact at the lowest point of both wheels of every wheelset against the dipped rail profile (rail()), the wheelset
// wrenches, the explicit track masses, then FloatingBaseBody.step (semi-implicit Euler, implicit joint damping D and
// joint stiffness K = diag(kj), Cholesky as np.linalg.cholesky). Added 2026-11-19; touches nothing above.
struct RailParams {
    double a, r0, C_H, L, h, lq, k_t, c_t, m_t, P0, z_ref;
};

// numpy.mod for floats (result with the sign of the divisor)
inline double py_mod(double x, double y) {
    double m = std::fmod(x, y);
    if (m != 0.0) {
        if ((y < 0) != (m < 0)) m += y;
    } else {
        m = std::copysign(0.0, y);
    }
    return m;
}

// run_rail_joint_vibration.rail: rail-head height of Mandal et al. eq. (7) centred on every joint s = k L
inline double rail_height(double s, const RailParams& P) {
    const double u = std::fabs(py_mod(s + P.L / 2, P.L) - P.L / 2);
    const double lam = 4 * P.lq;
    return u <= P.lq ? -P.h * (1 - std::sin(2 * M_PI * u / lam)) : 0.0;
}

struct RailFrames {
    std::vector<double> t, R, p, Rw, pw, u, F, xi;
};

// nsteps steps from the global step index it0; the state (R, p, z, nu, u, ud, and the elastic coordinates xi, xid) is
// updated in place. rec gets one row (t, z - z_ref, pitch, world vx[, probe . xi]) after every step with
// it % log_every == 0; frames (capture_every > 0) the state at the start of every step with it % capture_every == 0.
// Fmin / Fmax: running extremes of the wheel forces.
//
// Flexible car body (2026-11-19, nm > 0): nm modal coordinates xi of the car body (mean axes, unit modal mass) are appended
// to the joint coordinates, x = [z; xi], velocities [nu; xid]. Kx, Bx (nx x nx, nx = n + nm, row major): stiffness and
// extra damping on x (the joint springs, the air springs acting on z_sec - phi_att xi, the modal stiffness and damping);
// the step is FloatingBaseBody.step on the augmented system (run_rail_joint_vibration.step_flex):
//   (blkdiag(M + dt D, I) + dt Bf + dt^2 Kf) dv = dt (-h - D nu + [0; -f0 - Kx x] - Bf v - dt Kf v).
// With nm = 0, Kx = diag(kj) and Bx = 0 this is the rigid car's step (rail_run).
void rail_run(const Model& m, const RailParams& P, const int* ws, int nm, const double* Kx, const double* Bx,
              const double* f0, const double* probe, double dt, long it0, long nsteps, long log_every, long capture_every,
              double* R, double* p, double* z, double* nu, double* xi, double* xid, double* u, double* ud,
              std::vector<double>& rec, RailFrames& fr, double& Fmin, double& Fmax) {
    const int nt = m.nt, n = m.n, nv = m.nv, nx = n + nm, nvx = nv + nm;
    if (n != nt) throw std::invalid_argument("rail_run: G must be the identity");
    std::vector<double> Rw(9 * nt), pw(3 * nt), fe(6 * nt), M(size_t(nv) * nv), hv(nv), Q(nx), r(nvx), xv(nx), vv(nvx);
    const double fb0[6] = {0, 0, 0, 0, 0, 0};
    const double side[2] = {P.a, -P.a};
    Eigen::MatrixXd A(nvx, nvx);
    Eigen::VectorXd rhs(nvx);
    double F[8];
    for (long it = it0; it < it0 + nsteps; ++it) {
        m.poses(R, p, z, Rw.data(), pw.data());
        std::fill(fe.begin(), fe.end(), 0.0);
        for (int k = 0; k < 4; ++k) {
            const int b = ws[k];
            const double* Rb = &Rw[9 * b];
            const double* c = &pw[3 * b];
            for (int sd = 0; sd < 2; ++sd) {
                double pc[3], d[3], e[3], nw[3], t1[3];
                for (int a = 0; a < 3; ++a) pc[a] = c[a] + Rb[3 * a + 1] * side[sd];
                pc[2] = pc[2] - P.r0;
                const double delta = u[2 * k + sd] + rail_height(pc[0], P) - pc[2];
                const double Fk = delta > 0 ? P.C_H * std::pow(delta, 1.5) : 0.0;
                F[2 * k + sd] = Fk;
                for (int a = 0; a < 3; ++a) d[a] = pc[a] - c[a];
                e[0] = 0.0; e[1] = 0.0; e[2] = Fk;
                cross(d, e, nw);
                mtv3(Rb, nw, t1);
                for (int a = 0; a < 3; ++a) fe[6 * b + a] += t1[a];
                mtv3(Rb, e, t1);
                for (int a = 0; a < 3; ++a) fe[6 * b + 3 + a] += t1[a];
            }
        }
        for (int k = 0; k < 8; ++k) {
            Fmin = std::min(Fmin, F[k]);
            Fmax = std::max(Fmax, F[k]);
        }
        if (capture_every > 0 && it % capture_every == 0) {
            fr.t.push_back(double(it) * dt);
            fr.R.insert(fr.R.end(), R, R + 9);
            fr.p.insert(fr.p.end(), p, p + 3);
            fr.Rw.insert(fr.Rw.end(), Rw.begin(), Rw.end());
            fr.pw.insert(fr.pw.end(), pw.begin(), pw.end());
            fr.u.insert(fr.u.end(), u, u + 8);
            fr.F.insert(fr.F.end(), F, F + 8);
            fr.xi.insert(fr.xi.end(), xi, xi + nm);
        }
        for (int k = 0; k < 8; ++k) {  // track masses (explicit)
            const double udd = (-P.k_t * u[k] - P.c_t * ud[k] - (F[k] - P.P0)) / P.m_t;
            ud[k] += dt * udd;
            u[k] += dt * ud[k];
        }
        // augmented FloatingBaseBody.step: generalised spring forces -f0 - Kx x explicit, Kx and Bx implicit
        for (int j = 0; j < n; ++j) xv[j] = z[j];
        for (int j = 0; j < nm; ++j) xv[n + j] = xi[j];
        for (int a = 0; a < nv; ++a) vv[a] = nu[a];
        for (int j = 0; j < nm; ++j) vv[nv + j] = xid[j];
        for (int j = 0; j < nx; ++j) {
            double acc = 0.0;
            for (int b = 0; b < nx; ++b) acc += Kx[size_t(nx) * j + b] * xv[b];
            Q[j] = (j < n ? -f0[j] : 0.0) - acc;
        }
        m.terms(R, z, nu, fe.data(), fb0, M.data(), hv.data());
        const double dt2 = dt * dt;
        A.setZero();
        for (int a = 0; a < nv; ++a) {
            double acc = 0.0;
            for (int b = 0; b < nv; ++b) {
                A(a, b) = M[size_t(nv) * a + b] + dt * m.D[size_t(nv) * a + b];
                acc += m.D[size_t(nv) * a + b] * nu[b];
            }
            r[a] = -hv[a] - acc;
        }
        for (int j = 0; j < nm; ++j) {
            A(nv + j, nv + j) = 1.0;
            r[nv + j] = 0.0;
        }
        for (int i = 0; i < nx; ++i) {
            r[6 + i] += Q[i];
            double accB = 0.0, accK = 0.0;
            for (int j = 0; j < nx; ++j) {
                A(6 + i, 6 + j) += dt * Bx[size_t(nx) * i + j] + dt2 * Kx[size_t(nx) * i + j];
                accB += Bx[size_t(nx) * i + j] * vv[6 + j];
                accK += Kx[size_t(nx) * i + j] * vv[6 + j];
            }
            r[6 + i] = r[6 + i] - (accB + dt * accK);
        }
        for (int a = 0; a < nvx; ++a) rhs[a] = dt * r[a];
        Eigen::LLT<Eigen::MatrixXd> llt(A);
        if (llt.info() != Eigen::Success) throw std::runtime_error("rail_run: step matrix not positive definite");
        Eigen::VectorXd y = llt.matrixL().solve(rhs);
        Eigen::VectorXd dnu = llt.matrixU().solve(y);
        for (int a = 0; a < nv; ++a) nu[a] += dnu[a];
        for (int j = 0; j < nm; ++j) xid[j] += dnu[nv + j];
        se3_exp_update(R, p, nu, dt, R, p);
        for (int j = 0; j < n; ++j) z[j] += dt * nu[6 + j];
        for (int j = 0; j < nm; ++j) xi[j] += dt * xid[j];
        if (it % log_every == 0) {
            double vw[3];
            mv3(R, nu + 3, vw);
            rec.push_back(double(it) * dt);
            rec.push_back(p[2] - P.z_ref);
            rec.push_back(std::atan2(R[2], R[0]));
            rec.push_back(vw[0]);
            if (nm > 0) {
                double w = 0.0;
                for (int j = 0; j < nm; ++j) w += probe[j] * xi[j];
                rec.push_back(w);
            }
        }
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------ bindings
NB_MODULE(_fbase_native, mod) {
    mod.doc() = "Native floating-base kernels of the orbit ping-pong (cpp/floating_base/fbase.cpp)";

    nb::class_<Model>(mod, "Model")
        .def(nb::init<CIArr, CIArr, CArr, CArr, CArr, CArr, CArr, CArr, CArr, CArr, CArr, int, CArr, CArr>(),
             "parent"_a, "jtype"_a, "axis"_a, "R_tree"_a, "p_tree"_a, "I6"_a, "armature"_a, "I0"_a, "G"_a,
             "gravity"_a, "D"_a, "host"_a, "Ra"_a, "pa"_a)
        .def_ro("n", &Model::n)
        .def_ro("nv", &Model::nv)
        .def("mass_matrix", [](const Model& m, CArr z) {
            std::vector<double> M(size_t(m.nv) * m.nv);
            m.mass_matrix(ptr(z, m.n, "z"), M.data());
            return to_np(M.data(), {size_t(m.nv), size_t(m.nv)});
        })
        .def("terms", [](const Model& m, CArr R, CArr z, CArr nu, CArr fe, CArr fb) {
            std::vector<double> M(size_t(m.nv) * m.nv), h(m.nv);
            m.terms(ptr(R, 9, "R"), ptr(z, m.n, "z"), ptr(nu, m.nv, "nu"), ptr(fe, 6 * m.nt, "f_ext"),
                    ptr(fb, 6, "f_base"), M.data(), h.data());
            return nb::make_tuple(to_np(M.data(), {size_t(m.nv), size_t(m.nv)}), to_np(h.data(), {size_t(m.nv)}));
        })
        .def("poses", [](const Model& m, CArr R, CArr p, CArr z) {
            std::vector<double> Rw(9 * m.nt), pw(3 * m.nt);
            m.poses(ptr(R, 9, "R"), ptr(p, 3, "p"), ptr(z, m.n, "z"), Rw.data(), pw.data());
            return nb::make_tuple(to_np(Rw.data(), {size_t(m.nt), 3, 3}), to_np(pw.data(), {size_t(m.nt), 3}));
        })
        .def("hand_pose", [](const Model& m, CArr R, CArr p, CArr z) {
            double Rh[9], ph[3];
            m.hand_pose(ptr(R, 9, "R"), ptr(p, 3, "p"), ptr(z, m.n, "z"), Rh, ph);
            return nb::make_tuple(to_np(Rh, {3, 3}), to_np(ph, {3}));
        })
        .def("point_jacobian", [](const Model& m, CArr R, CArr p, CArr z, int body, CArr x) {
            std::vector<double> Jv(3 * m.nv), Jw(3 * m.nv);
            m.point_jacobian(ptr(R, 9, "R"), ptr(p, 3, "p"), ptr(z, m.n, "z"), body, ptr(x, 3, "x"), Jv.data(),
                             Jw.data());
            return nb::make_tuple(to_np(Jv.data(), {3, size_t(m.nv)}), to_np(Jw.data(), {3, size_t(m.nv)}));
        })
        .def("base_twist", [](const Model& m, CArr R, CArr p, CArr z, CArr zd, CArr H, CArr L) {
            double V[6];
            m.base_twist(ptr(R, 9, "R"), ptr(p, 3, "p"), ptr(z, m.n, "z"), ptr(zd, m.n, "zd"), ptr(H, 3, "H"),
                         ptr(L, 3, "L"), V);
            return to_np(V, {6});
        })
        .def("gen_jacobian", [](const Model& m, CArr R, CArr p, CArr z, CArr x, CArr H, CArr L, int n_arm) {
            std::vector<double> Jg(6 * n_arm);
            double drift[6];
            m.gen_jacobian(ptr(R, 9, "R"), ptr(p, 3, "p"), ptr(z, m.n, "z"), ptr(x, 3, "x"), ptr(H, 3, "H"),
                           ptr(L, 3, "L"), n_arm, Jg.data(), drift);
            return nb::make_tuple(to_np(Jg.data(), {6, size_t(n_arm)}), to_np(drift, {6}));
        })
        .def("forward_dynamics", [](const Model& m, CArr R, CArr z, CArr nu, CArr tau, CArr fe, CArr fb) {
            std::vector<double> out(m.nv);
            m.forward_dynamics(ptr(R, 9, "R"), ptr(z, m.n, "z"), ptr(nu, m.nv, "nu"), ptr(tau, m.n, "tau"),
                               ptr(fe, 6 * m.nt, "f_ext"), ptr(fb, 6, "f_base"), out.data());
            return to_np(out.data(), {size_t(m.nv)});
        })
        .def("step_rk4", [](const Model& m, CArr R, CArr p, CArr z, CArr nu, CArr tau, double dt, CArr fe, CArr fb) {
            double R1[9], p1[3];
            std::vector<double> z1(m.n), nu1(m.nv);
            m.step_rk4(ptr(R, 9, "R"), ptr(p, 3, "p"), ptr(z, m.n, "z"), ptr(nu, m.nv, "nu"), ptr(tau, m.n, "tau"), dt,
                       ptr(fe, 6 * m.nt, "f_ext"), ptr(fb, 6, "f_base"), R1, p1, z1.data(), nu1.data());
            return nb::make_tuple(to_np(R1, {3, 3}), to_np(p1, {3}), to_np(z1.data(), {size_t(m.n)}),
                                  to_np(nu1.data(), {size_t(m.nv)}));
        })
        .def("set_mass_props", &Model::set_mass_props, "mass"_a, "com"_a, "m0"_a, "c0"_a, "mass_total"_a)
        .def("momentum", [](const Model& m, CArr R, CArr p, CArr z, CArr nu) {
            double HO[3], L[3], c[3];
            m.momentum(ptr(R, 9, "R"), ptr(p, 3, "p"), ptr(z, m.n, "z"), ptr(nu, m.nv, "nu"), HO, L, c);
            return nb::make_tuple(to_np(HO, {3}), to_np(L, {3}), to_np(c, {3}));
        })
        .def("predict_base", [](const Model& m, CArr sa, CArr sb, CArr sc, double t0, double t1, CArr R, CArr p,
                                CArr H, CArr L, double h, double s_hold) {
            Segs S = segs_from(sa, sb, sc);
            double Ro[9], po[3];
            predict_base(m, S, t0, t1, ptr(R, 9, "R"), ptr(p, 3, "p"), ptr(H, 3, "H"), ptr(L, 3, "L"), h, s_hold,
                         std::numeric_limits<double>::infinity(), Ro, po);
            return nb::make_tuple(to_np(Ro, {3, 3}), to_np(po, {3}));
        });

    nb::class_<Paddle>(mod, "Paddle")
        .def(nb::init<CArr, CArr, CArr, CIArr, double, double, CArr, CArr, CArr, CArr>(),
             "chain_R"_a, "chain_p"_a, "chain_axis"_a, "chain_slot"_a, "ee_offset"_a, "blade_t"_a, "q_min"_a,
             "q_max"_a, "q_pref"_a, "R_hand_ee"_a)
        .def("fk", [](const Paddle& P, CArr q) {
            double R[9], p[3];
            P.fk(ptr(q, 7, "q"), R, p);
            return nb::make_tuple(to_np(R, {3, 3}), to_np(p, {3}));
        })
        .def("jacobian", [](const Paddle& P, CArr q) {
            double J[42];
            P.jacobian(ptr(q, 7, "q"), J);
            return to_np(J, {6, 7});
        })
        .def("ik", [](const Paddle& P, CArr p, CArr n, CArr q_seed, double tol, int n_iter, double null_gain) {
            double q[7];
            const double err = P.ik(ptr(p, 3, "p"), ptr(n, 3, "n"), ptr(q_seed, 7, "q_seed"), q, tol, n_iter, null_gain);
            return nb::make_tuple(to_np(q, {7}), err);
        }, "p"_a, "n"_a, "q_seed"_a, "tol"_a = 1e-10, "n_iter"_a = 80, "null_gain"_a = 0.5);

    nb::class_<Limits>(mod, "Limits")
        .def("__init__", [](Limits* L, CArr q0, CArr q1, CArr qd, CArr qdd, CArr qddd) {
            new (L) Limits();
            std::copy(ptr(q0, 7, "Q_MIN"), q0.data() + 7, L->qmin);
            std::copy(ptr(q1, 7, "Q_MAX"), q1.data() + 7, L->qmax);
            std::copy(ptr(qd, 7, "QD_MAX"), qd.data() + 7, L->qd);
            std::copy(ptr(qdd, 7, "QDD_MAX"), qdd.data() + 7, L->qdd);
            std::copy(ptr(qddd, 7, "QDDD_MAX"), qddd.data() + 7, L->qddd);
        }, "q_min"_a, "q_max"_a, "qd_max"_a, "qdd_max"_a, "qddd_max"_a)
        .def("segment_limits", [](const Limits& Lm, CArr c, double T, double dt) {
            double out[5];
            int ja;
            segment_limits(Lm, ptr(c, 42, "c"), T, dt, out, &ja);
            return nb::make_tuple(out[0], out[1], out[2], out[3], out[4], ja);
        }, "c"_a, "T"_a, "dt"_a = 5e-4)
        .def("candidate", [](const Limits& Lm, double T, CArr q0, CArr v0, CArr a0, CArr q1, CArr v1, CArr a1,
                             CArr qh, double tr0) {
            // Quintic.candidate without the bookkeeping of the segment list: the move, the stop segment lengthened by
            // 25 % steps (up to 3 s) until it is within the limits, and the limit check of both
            double c_move[42], c_stop[42], out[5], so[5];
            const double zero[7] = {0, 0, 0, 0, 0, 0, 0};
            int ja, js;
            const double* pq1 = ptr(q1, 7, "q1");
            const double* pv1 = ptr(v1, 7, "v1");
            const double* pa1 = ptr(a1, 7, "a1");
            quintic_coef(T, ptr(q0, 7, "q0"), ptr(v0, 7, "v0"), ptr(a0, 7, "a0"), pq1, pv1, pa1, c_move);
            double tr = tr0;
            while (true) {
                quintic_coef(tr, pq1, pv1, pa1, ptr(qh, 7, "hold"), zero, zero, c_stop);
                segment_limits(Lm, c_stop, tr, 5e-4, so, &js);
                if (so[4] <= 1.0 || tr > 3.0) break;
                tr *= 1.25;
            }
            segment_limits(Lm, c_move, T, 5e-4, out, &ja);
            segment_limits(Lm, c_stop, tr, 5e-4, so, &js);
            return nb::make_tuple(to_np(c_move, {6, 7}), to_np(c_stop, {6, 7}), tr,
                                  nb::make_tuple(out[0], out[1], out[2], out[3], out[4], ja), so[4]);
        })
        .def("coef", [](const Limits&, double T, CArr q0, CArr v0, CArr a0, CArr q1, CArr v1, CArr a1) {
            double C[42];
            quintic_coef(T, ptr(q0, 7, "q0"), ptr(v0, 7, "v0"), ptr(a0, 7, "a0"), ptr(q1, 7, "q1"), ptr(v1, 7, "v1"),
                         ptr(a1, 7, "a1"), C);
            return to_np(C, {6, 7});
        });;

    // DynamicSpacePingPong._paddle_joints on the free base, the whole loop in one call
    mod.def("paddle_joints", [](const Model& m, const Paddle& P, double t_now, double ti, CArr p_, CArr n_, double un,
                                CArr sa, CArr sb, CArr sc, CArr R0_, CArr p0_, CArr H_, CArr L_, double t0, double h_pred,
                                int plan_iter, double plan_tol, double lat_allow, double s_hold) {
        const Segs S = segs_from(sa, sb, sc);
        const double* p = ptr(p_, 3, "p");
        const double* n = ptr(n_, 3, "n");
        const double* R0 = ptr(R0_, 9, "R0");
        const double* p0 = ptr(p0_, 3, "p0");
        const double* Hm = ptr(H_, 3, "H");
        const double* Lm = ptr(L_, 3, "L");
        const double inf = std::numeric_limits<double>::infinity();
        double Rb[9], pb[3];
        predict_base(m, S, t0, ti, R0, p0, Hm, Lm, h_pred, s_hold, inf, Rb, pb);
        // IK in the predicted base frame, seeded with the running plan at ti
        double pl[3], nl[3], dp[3], seed[7], q1[7], qd1[7] = {0};
        for (int k = 0; k < 3; ++k) dp[k] = p[k] - pb[k];
        mtv3(Rb, dp, pl);
        mtv3(Rb, n, nl);
        S.eval(ti, seed, nullptr, nullptr);
        P.ik(pl, nl, seed, q1);
        // the running segment and the history, as Quintic.candidate keeps them (a < t_now, ends clipped at t_now)
        Segs C;
        for (int i = 0; i < S.size(); ++i)
            if (S.a[i] < t_now) {
                C.a.push_back(S.a[i]);
                C.b.push_back(std::min(S.b[i], t_now));
                C.c.insert(C.c.end(), S.c.begin() + 42 * i, S.c.begin() + 42 * (i + 1));
            }
        double q0[7], v0[7], a0[7];
        S.eval(t_now, q0, v0, a0);
        const double zero7[7] = {0, 0, 0, 0, 0, 0, 0};
        double res = inf, lat = 0.0, face[3] = {0, 0, 0}, nn[3];
        int it = 0;
        std::vector<double> z1(m.n, 0.0);
        for (it = 1; it <= plan_iter; ++it) {
            for (int k = 0; k < 7; ++k) z1[k] = q1[k];
            z1[7] = s_hold;
            double Rh[9], ph[3];
            m.hand_pose(Rb, pb, z1.data(), Rh, ph);
            paddle_from_hand(P, Rh, ph, face, nn);
            double Jg[42], drift[6];
            m.gen_jacobian(Rb, pb, z1.data(), face, Hm, Lm, 7, Jg, drift);
            MatX Jm(6, 7);
            for (int a = 0; a < 6; ++a)
                for (int b = 0; b < 7; ++b) Jm(a, b) = Jg[7 * a + b];
            MatX Jp = pinv(Jm, 1e-15);
            double rhs[6];
            for (int k = 0; k < 3; ++k) {
                rhs[k] = un * n[k] - drift[k];
                rhs[3 + k] = 0.0 - drift[3 + k];
            }
            for (int a = 0; a < 7; ++a) {
                double acc = 0.0;
                for (int k = 0; k < 6; ++k) acc += Jp(a, k) * rhs[k];
                qd1[a] = acc;
            }
            // the candidate's move segment (its stop segment starts at ti and is never evaluated by the prediction)
            Segs W = C;
            double cm[42];
            quintic_coef(ti - t_now, q0, v0, a0, q1, qd1, zero7, cm);
            W.a.push_back(t_now);
            W.b.push_back(ti);
            W.c.insert(W.c.end(), cm, cm + 42);
            const int extra = 2;  // stop and rest segments of Quintic.candidate (start at or after ti)
            const int keep = 6 - extra;
            if (W.size() > keep) {
                const int drop = W.size() - keep;
                W.a.erase(W.a.begin(), W.a.begin() + drop);
                W.b.erase(W.b.begin(), W.b.begin() + drop);
                W.c.erase(W.c.begin(), W.c.begin() + 42 * drop);
            }
            predict_base(m, W, t0, ti, R0, p0, Hm, Lm, h_pred, s_hold, ti, Rb, pb);
            m.hand_pose(Rb, pb, z1.data(), Rh, ph);
            paddle_from_hand(P, Rh, ph, face, nn);
            double d[3], dl[3];
            for (int k = 0; k < 3; ++k) d[k] = face[k] - p[k];
            const double dn = dot3(d, n);
            for (int k = 0; k < 3; ++k) dl[k] = d[k] - dn * n[k];
            lat = norm3(dl);
            double c[3], rot[3];
            cross(nn, n, c);
            const double nc = norm3(c);
            const double ang = std::atan2(nc, dot3(nn, n));
            for (int k = 0; k < 3; ++k) rot[k] = c[k] / std::max(nc, 1e-30) * ang;
            const double exc = std::max(lat - lat_allow, 0.0);
            res = std::max(std::max(std::fabs(dn), norm3(rot)), exc);
            if (res < plan_tol) break;
            m.gen_jacobian(Rb, pb, z1.data(), face, Hm, Lm, 7, Jg, drift);
            double Pn[9];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) Pn[3 * a + b] = ((a == b) ? 1.0 : 0.0) - n[a] * n[b];
            const int nr = exc > 0.0 ? 5 : 4;
            MatX Ar(nr, 7);
            std::vector<double> rr(nr);
            for (int b = 0; b < 7; ++b) {
                double acc = 0.0;
                for (int k = 0; k < 3; ++k) acc += n[k] * Jg[7 * k + b];
                Ar(0, b) = acc;
                for (int a = 0; a < 3; ++a) {
                    double ac = 0.0;
                    for (int k = 0; k < 3; ++k) ac += Pn[3 * a + k] * Jg[7 * (3 + k) + b];
                    Ar(1 + a, b) = ac;
                }
            }
            rr[0] = -dn;
            mv3(Pn, rot, &rr[1]);
            if (exc > 0.0) {
                double u[3];
                for (int k = 0; k < 3; ++k) u[k] = dl[k] / lat;
                for (int b = 0; b < 7; ++b) {
                    double acc = 0.0;
                    for (int k = 0; k < 3; ++k) acc += u[k] * Jg[7 * k + b];
                    Ar(4, b) = acc;
                }
                rr[4] = -exc;
            }
            MatX Ai = pinv(Ar, 1e-9);
            double dq[7], nq = 0.0;
            for (int a = 0; a < 7; ++a) {
                double acc = 0.0;
                for (int k = 0; k < nr; ++k) acc += Ai(a, k) * rr[k];
                dq[a] = acc;
                nq += acc * acc;
            }
            nq = std::sqrt(nq);
            if (nq > 0.2)
                for (int a = 0; a < 7; ++a) dq[a] *= 0.2 / nq;
            for (int a = 0; a < 7; ++a) q1[a] = std::min(std::max(q1[a] + dq[a], P.qmin[a]), P.qmax[a]);
        }
        if (it > plan_iter) it = plan_iter;  // Python's loop variable after a loop without break
        return nb::make_tuple(to_np(q1, {7}), to_np(qd1, {7}), res, it, lat, to_np(Rb, {3, 3}), to_np(pb, {3}),
                              to_np(face, {3}));
    });

    // the rail vehicle's time loop (run_rail_joint_vibration.simulate); par = (a, r0, C_H, L, h, lq, k_t, c_t, m_t, P0,
    // z_ref); returns the new state, the log rows, the force extremes and the recorded frames. rail_run: rigid car body
    // (joint springs kj); rail_run_flex: flexible car body (nm modal coordinates, Kx, Bx on [z; xi], probe for the log)
    auto run = [](const Model& m, CArr R_, CArr p_, CArr z_, CArr nu_, CArr xi_, CArr xid_, CArr u_, CArr ud_, CIArr ws_,
                  CArr par, const std::vector<double>& Kx, const std::vector<double>& Bx, CArr f0_, CArr probe_, int nm,
                  double dt, long it0, long nsteps, long log_every, long capture_every) {
        const double* pp = ptr(par, 11, "params");
        RailParams P{pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], pp[6], pp[7], pp[8], pp[9], pp[10]};
        if (ws_.size() != 4) throw std::invalid_argument("ws: 4 wheelsets");
        int ws[4];
        for (int k = 0; k < 4; ++k) {
            ws[k] = int(ws_.data()[k]);
            if (ws[k] < 0 || ws[k] >= m.nt) throw std::invalid_argument("ws: body index");
        }
        if (log_every < 1) throw std::invalid_argument("log_every >= 1");
        double R[9], p[3], u[8], ud[8];
        std::copy(ptr(R_, 9, "R"), R_.data() + 9, R);
        std::copy(ptr(p_, 3, "p"), p_.data() + 3, p);
        std::copy(ptr(u_, 8, "u"), u_.data() + 8, u);
        std::copy(ptr(ud_, 8, "ud"), ud_.data() + 8, ud);
        std::vector<double> z(ptr(z_, m.n, "z"), z_.data() + m.n), nu(ptr(nu_, m.nv, "nu"), nu_.data() + m.nv);
        std::vector<double> xi(nm), xid(nm), probe(nm);
        if (nm > 0) {
            std::copy(ptr(xi_, nm, "xi"), xi_.data() + nm, xi.begin());
            std::copy(ptr(xid_, nm, "xid"), xid_.data() + nm, xid.begin());
            std::copy(ptr(probe_, nm, "probe"), probe_.data() + nm, probe.begin());
        }
        const double* f0 = ptr(f0_, m.n, "f0");
        const int rw = nm > 0 ? 5 : 4;
        std::vector<double> rec;
        rec.reserve(size_t(rw * (nsteps / log_every + 2)));
        RailFrames fr;
        double Fmin = std::numeric_limits<double>::infinity(), Fmax = 0.0;
        {
            nb::gil_scoped_release nogil;
            rail_run(m, P, ws, nm, Kx.data(), Bx.data(), f0, probe.data(), dt, it0, nsteps, log_every, capture_every, R, p,
                     z.data(), nu.data(), xi.data(), xid.data(), u, ud, rec, fr, Fmin, Fmax);
        }
        const size_t nf = fr.t.size(), nt = size_t(m.nt);
        nb::dict frames;
        if (capture_every > 0) {
            frames["t"] = to_np(fr.t.data(), {nf});
            frames["R"] = to_np(fr.R.data(), {nf, 3, 3});
            frames["p"] = to_np(fr.p.data(), {nf, 3});
            frames["Rw"] = to_np(fr.Rw.data(), {nf, nt, 3, 3});
            frames["pw"] = to_np(fr.pw.data(), {nf, nt, 3});
            frames["u"] = to_np(fr.u.data(), {nf, 4, 2});
            frames["F"] = to_np(fr.F.data(), {nf, 4, 2});
            if (nm > 0) frames["xi"] = to_np(fr.xi.data(), {nf, size_t(nm)});
        }
        return nb::make_tuple(to_np(R, {3, 3}), to_np(p, {3}), to_np(z.data(), {size_t(m.n)}),
                              to_np(nu.data(), {size_t(m.nv)}), to_np(xi.data(), {size_t(nm)}), to_np(xid.data(), {size_t(nm)}),
                              to_np(u, {4, 2}), to_np(ud, {4, 2}), to_np(rec.data(), {rec.size() / rw, size_t(rw)}), Fmin, Fmax,
                              frames);
    };
    mod.def("rail_run", [run](const Model& m, CArr R_, CArr p_, CArr z_, CArr nu_, CArr u_, CArr ud_, CIArr ws_, CArr par,
                              CArr kj_, CArr f0_, double dt, long it0, long nsteps, long log_every, long capture_every) {
        const double* kj = ptr(kj_, m.n, "kj");
        std::vector<double> Kx(size_t(m.n) * m.n, 0.0), Bx(size_t(m.n) * m.n, 0.0);
        for (int j = 0; j < m.n; ++j) Kx[size_t(m.n) * j + j] = kj[j];
        nb::tuple o = run(m, R_, p_, z_, nu_, f0_, f0_, u_, ud_, ws_, par, Kx, Bx, f0_, f0_, 0, dt, it0, nsteps, log_every,
                          capture_every);
        return nb::make_tuple(o[0], o[1], o[2], o[3], o[6], o[7], o[8], o[9], o[10], o[11]);
    });
    mod.def("rail_run_flex", [run](const Model& m, CArr R_, CArr p_, CArr z_, CArr nu_, CArr xi_, CArr xid_, CArr u_, CArr ud_,
                                   CIArr ws_, CArr par, CArr Kx_, CArr Bx_, CArr f0_, CArr probe_, double dt, long it0,
                                   long nsteps, long log_every, long capture_every) {
        const int nm = int(xi_.size());
        const size_t nx = size_t(m.n + nm);
        const double* K = ptr(Kx_, nx * nx, "Kx");
        const double* B = ptr(Bx_, nx * nx, "Bx");
        std::vector<double> Kx(K, K + nx * nx), Bx(B, B + nx * nx);
        return run(m, R_, p_, z_, nu_, xi_, xid_, u_, ud_, ws_, par, Kx, Bx, f0_, probe_, nm, dt, it0, nsteps, log_every,
                   capture_every);
    });

    mod.def("so3_exp", [](CArr phi) { double R[9]; so3_exp(ptr(phi, 3, "phi"), R); return to_np(R, {3, 3}); });
    mod.def("se3_exp_update", [](CArr R, CArr p, CArr V, double dt) {
        double R1[9], p1[3];
        se3_exp_update(ptr(R, 9, "R"), ptr(p, 3, "p"), ptr(V, 6, "V"), dt, R1, p1);
        return nb::make_tuple(to_np(R1, {3, 3}), to_np(p1, {3}));
    });
    mod.def("pinv", [](CArr A, double rcond) {
        if (A.ndim() != 2) throw std::invalid_argument("pinv: 2-D");
        MatX M(A.shape(0), A.shape(1));
        for (size_t a = 0; a < A.shape(0); ++a)
            for (size_t b = 0; b < A.shape(1); ++b) M(a, b) = A.data()[a * A.shape(1) + b];
        MatX P = pinv(M, rcond);
        return to_np(P.data(), {size_t(P.rows()), size_t(P.cols())});
    });
}
