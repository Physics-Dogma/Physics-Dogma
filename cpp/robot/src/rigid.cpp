// Native Moreau-Jean step: see rigid.hpp. Every function names the Python function it follows; the arithmetic is
// written out in the order of the Python / numba expressions (sums over an index in ascending order). Where the
// reference calls LAPACK / BLAS (np.linalg.inv, cholesky + solve, lstsq, svd, det, BLAS products) the result agrees to
// round-off, not bit for bit.
#include "rigid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rbn {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
const double GOLD = 0.5 * (std::sqrt(5.0) - 1.0);   // collision._GOLD
constexpr double EDGE_BIAS = 1e-5;                  // collision.EDGE_BIAS

inline double dot3(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return Vec3(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}
inline double norm3(const Vec3& a) { return std::sqrt(dot3(a, a)); }
inline Vec3 mv(const Mat3& R, const Vec3& v) {   // R @ v
    Vec3 o;
    for (int i = 0; i < 3; ++i) o[i] = R(i, 0) * v[0] + R(i, 1) * v[1] + R(i, 2) * v[2];
    return o;
}
inline Vec3 mtv(const Mat3& R, const Vec3& v) {   // R.T @ v
    Vec3 o;
    for (int i = 0; i < 3; ++i) o[i] = R(0, i) * v[0] + R(1, i) * v[1] + R(2, i) * v[2];
    return o;
}
inline Mat3 mm(const Mat3& A, const Mat3& B) {   // A @ B
    Mat3 C;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) C(i, j) = A(i, 0) * B(0, j) + A(i, 1) * B(1, j) + A(i, 2) * B(2, j);
    return C;
}
inline Mat3 mmt(const Mat3& A, const Mat3& B) {   // A @ B.T
    Mat3 C;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) C(i, j) = A(i, 0) * B(j, 0) + A(i, 1) * B(j, 1) + A(i, 2) * B(j, 2);
    return C;
}
inline double clip(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }
inline double sgn(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }   // np.sign

Mat3 orthonormalize(const Mat3& R1) {   // U @ Vt of the SVD (nonsmooth._integrate, _project)
    Eigen::JacobiSVD<Mat3> svd(R1, Eigen::ComputeFullU | Eigen::ComputeFullV);
    return mmt(svd.matrixU(), svd.matrixV());
}

Mat3 inv3(const Mat3& A) {   // np.linalg.inv of a 3 x 3 (LU with partial pivoting, as LAPACK gesv on the identity)
    Eigen::Matrix3d B = A;
    return B.partialPivLu().inverse();
}

// ----------------------------------------------------------------------------- collision helpers
void closest_segment_segment(const Vec3& p1, const Vec3& q1, const Vec3& p2, const Vec3& q2, Vec3& c1, Vec3& c2) {
    // collision.closest_segment_segment and gjk._seg_seg (Ericson 5.1.9)
    Vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    double a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r);
    const double eps = 1e-18;
    double s = 0.0, t = 0.0;
    if (a <= eps && e <= eps) {
        c1 = p1;
        c2 = p2;
        return;
    }
    if (a <= eps) {
        s = 0.0;
        t = clip(f / e, 0.0, 1.0);
    } else {
        double c = dot3(d1, r);
        if (e <= eps) {
            t = 0.0;
            s = clip(-c / a, 0.0, 1.0);
        } else {
            double b = dot3(d1, d2);
            double den = a * e - b * b;
            s = den > eps * a * e ? clip((b * f - c * e) / den, 0.0, 1.0) : 0.0;
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clip(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clip((b - c) / a, 0.0, 1.0);
            }
        }
    }
    c1 = p1 + s * d1;
    c2 = p2 + t * d2;
}

double point_box(const Vec3& x, const Vec3& c, const Mat3& R, const Vec3& h, Vec3& xs, Vec3& nb) {
    Vec3 q = mtv(R, x - c);
    Vec3 out(std::abs(q[0]) - h[0], std::abs(q[1]) - h[1], std::abs(q[2]) - h[2]);
    if (out[0] > 0.0 || out[1] > 0.0 || out[2] > 0.0) {
        Vec3 qc(clip(q[0], -h[0], h[0]), clip(q[1], -h[1], h[1]), clip(q[2], -h[2], h[2]));
        Vec3 d = q - qc;
        double dist = norm3(d);
        xs = c + mv(R, qc);
        nb = mv(R, Vec3(d[0] / dist, d[1] / dist, d[2] / dist));
        return dist;
    }
    int k = 0;
    for (int i = 1; i < 3; ++i)
        if (out[i] > out[k]) k = i;
    double s = q[k] >= 0.0 ? 1.0 : -1.0;
    Vec3 qc = q;
    qc[k] = s * h[k];
    Vec3 nl = Vec3::Zero();
    nl[k] = s;
    xs = c + mv(R, qc);
    nb = mv(R, nl);
    return out[k];
}

void capsule_ends(const Mat3& R, const Vec3& p, const double* size, Vec3& a, Vec3& b) {
    Vec3 ax(R(0, 2) * size[0], R(1, 2) * size[0], R(2, 2) * size[0]);
    a = p - ax;
    b = p + ax;
}

void box_corners(const Vec3& c, const Mat3& R, const Vec3& h, Vec3* V) {
    int k = 0;
    for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
            for (int sz = -1; sz <= 1; sz += 2) {
                Vec3 s(sx * h[0], sy * h[1], sz * h[2]);
                // c + (s * h) @ R.T: row = R @ (s h)
                V[k++] = c + mv(R, s);
            }
}

inline Vec3 col(const Mat3& R, int k) { return Vec3(R(0, k), R(1, k), R(2, k)); }

// ----------------------------------------------------------------------------- pair functions
void plane_sphere(const Mat3& Rp, const Vec3& pp, const Vec3& c, double r, double margin, std::vector<Contact>& out,
                  int feature = 0) {
    Vec3 n = col(Rp, 2);
    double d = dot3(n, c - pp) - r;
    if (d > margin) return;
    out.push_back({c - n * (r + 0.5 * d), n, d, feature});
}

void plane_capsule(const Mat3& Rp, const Vec3& pp, const Mat3& Rc, const Vec3& pc, const double* size, double margin,
                   std::vector<Contact>& out) {
    Vec3 a, b;
    capsule_ends(Rc, pc, size, a, b);
    plane_sphere(Rp, pp, a, size[1], margin, out, 0);
    plane_sphere(Rp, pp, b, size[1], margin, out, 1);
}

void plane_box(const Mat3& Rp, const Vec3& pp, const Vec3& c, const Mat3& R, const Vec3& h, double margin,
               std::vector<Contact>& out) {
    Vec3 n = col(Rp, 2);
    Vec3 V[8];
    box_corners(c, R, h, V);
    for (int k = 0; k < 8; ++k) {
        double d = dot3(V[k] - pp, n);
        if (d <= margin) out.push_back({V[k] - 0.5 * d * n, n, d, k});
    }
}

void sphere_sphere(const Vec3& c1, double r1, const Vec3& c2, double r2, double margin, std::vector<Contact>& out,
                   int feature = 0) {
    Vec3 d = c2 - c1;
    double L = norm3(d);
    double g = L - r1 - r2;
    if (g > margin) return;
    Vec3 n = L > 1e-15 ? Vec3(d[0] / L, d[1] / L, d[2] / L) : Vec3(0.0, 0.0, 1.0);
    out.push_back({c1 + n * (r1 + 0.5 * g), n, g, feature});
}

void sphere_capsule(const Vec3& c, double r, const Mat3& Rc, const Vec3& pc, const double* size, double margin, bool flip,
                    std::vector<Contact>& out) {
    Vec3 a, b;
    capsule_ends(Rc, pc, size, a, b);
    Vec3 ab = b - a;
    double t = clip(dot3(c - a, ab) / std::max(dot3(ab, ab), 1e-30), 0.0, 1.0);
    Vec3 x = a + t * ab;
    size_t n0 = out.size();
    sphere_sphere(c, r, x, size[1], margin, out);
    if (flip)
        for (size_t i = n0; i < out.size(); ++i) out[i].n = -out[i].n;
}

void capsule_capsule(const Mat3& R1, const Vec3& p1, const double* s1, const Mat3& R2, const Vec3& p2, const double* s2,
                     double margin, std::vector<Contact>& out) {
    Vec3 a1, b1, a2, b2;
    capsule_ends(R1, p1, s1, a1, b1);
    capsule_ends(R2, p2, s2, a2, b2);
    double r1 = s1[1], r2 = s2[1];
    Vec3 c1, c2;
    closest_segment_segment(a1, b1, a2, b2, c1, c2);
    std::vector<Contact> loc;
    sphere_sphere(c1, r1, c2, r2, margin, loc);
    Vec3 u1 = col(R1, 2), u2 = col(R2, 2);
    if (!loc.empty() && std::abs(dot3(u1, u2)) > 1.0 - 1e-6) {
        Vec3 ends[2] = {a1, b1};
        for (int k = 0; k < 2; ++k) {
            Vec3 e = ends[k];
            Vec3 d2 = b2 - a2;
            double t = clip(dot3(e - a2, d2) / std::max(dot3(d2, d2), 1e-30), 0.0, 1.0);
            std::vector<Contact> o2;
            sphere_sphere(e, r1, a2 + t * d2, r2, margin, o2);
            for (auto& ct : o2)
                if (norm3(ct.p - loc[0].p) > 1e-6) {
                    ct.feature = 1 + k;
                    loc.push_back(ct);
                }
        }
    }
    out.insert(out.end(), loc.begin(), loc.end());
}

void sphere_box(const Vec3& c, double r, const Vec3& cb, const Mat3& Rb, const Vec3& hb, double margin, bool flip,
                std::vector<Contact>& out) {
    Vec3 xs, nb;
    double d = point_box(c, cb, Rb, hb, xs, nb);
    double g = d - r;
    if (g > margin) return;
    Vec3 n = -nb;
    Contact ct{xs + nb * (0.5 * g), n, g, 0};
    if (flip) ct.n = -ct.n;
    out.push_back(ct);
}

void capsule_box(const Mat3& Rc, const Vec3& pc, const double* size, const Vec3& cb, const Mat3& Rb, const Vec3& hb,
                 double margin, bool flip, std::vector<Contact>& out) {
    Vec3 a, b;
    capsule_ends(Rc, pc, size, a, b);
    double r = size[1];
    Vec3 xs, nb;
    auto f = [&](double t) { return point_box(a + t * (b - a), cb, Rb, hb, xs, nb); };
    double lo = 0.0, hi = 1.0;
    double x1 = hi - GOLD * (hi - lo), x2 = lo + GOLD * (hi - lo);
    double f1 = f(x1), f2 = f(x2);
    while (hi - lo > 1e-9) {
        if (f1 <= f2) {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - GOLD * (hi - lo);
            f1 = f(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + GOLD * (hi - lo);
            f2 = f(x2);
        }
    }
    double ts[3] = {0.5 * (lo + hi), 0.0, 1.0};
    std::vector<Contact> loc;
    for (int k = 0; k < 3; ++k) {
        std::vector<Contact> o2;
        sphere_box(a + ts[k] * (b - a), r, cb, Rb, hb, margin, false, o2);
        for (auto& ct : o2) {
            bool far = true;
            for (auto& o : loc)
                if (!(norm3(ct.p - o.p) > 1e-6)) far = false;
            if (far) {
                ct.feature = k;
                loc.push_back(ct);
            }
        }
    }
    if (loc.size() > 1) {
        std::vector<Contact> keep{loc[0]};
        for (size_t i = 1; i < loc.size(); ++i)
            if (dot3(loc[i].n, loc[0].n) > 1.0 - 1e-3) keep.push_back(loc[i]);
        loc.swap(keep);
    }
    if (flip)
        for (auto& ct : loc) ct.n = -ct.n;
    out.insert(out.end(), loc.begin(), loc.end());
}

// gjk.box_box_nb (the compiled path of collision.box_box, USE_COMPILED)
void box_box(const Vec3& c1, const Mat3& R1, const Vec3& h1, const Vec3& c2, const Mat3& R2, const Vec3& h2,
             double margin, std::vector<Contact>& out) {
    Vec3 R1T[3], R2T[3];   // rows = the box axes
    for (int k = 0; k < 3; ++k) {
        R1T[k] = col(R1, k);
        R2T[k] = col(R2, k);
    }
    Vec3 d = c2 - c1;
    double best_s = -1e300;
    int bbox = 0, bk = 0;
    for (int box = 0; box < 2; ++box) {
        const Vec3* RT = box == 0 ? R1T : R2T;
        for (int k = 0; k < 3; ++k) {
            Vec3 a = RT[k];
            double rA = h1[0] * std::abs(dot3(R1T[0], a)) + h1[1] * std::abs(dot3(R1T[1], a)) + h1[2] * std::abs(dot3(R1T[2], a));
            double rB = h2[0] * std::abs(dot3(R2T[0], a)) + h2[1] * std::abs(dot3(R2T[1], a)) + h2[2] * std::abs(dot3(R2T[2], a));
            double s = std::abs(dot3(d, a)) - rA - rB;
            if (s > margin) return;
            if (s > best_s + 1e-12) {
                best_s = s;
                bbox = box;
                bk = k;
            }
        }
    }
    double se = -1e300;
    int ei = -1, ej = -1;
    Vec3 ea = Vec3::Zero();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Vec3 a = cross3(R1T[i], R2T[j]);
            double L = std::sqrt(dot3(a, a));
            if (L < 1e-6) continue;
            a = Vec3(a[0] / L, a[1] / L, a[2] / L);
            double rA = h1[0] * std::abs(dot3(R1T[0], a)) + h1[1] * std::abs(dot3(R1T[1], a)) + h1[2] * std::abs(dot3(R1T[2], a));
            double rB = h2[0] * std::abs(dot3(R2T[0], a)) + h2[1] * std::abs(dot3(R2T[1], a)) + h2[2] * std::abs(dot3(R2T[2], a));
            double s = std::abs(dot3(d, a)) - rA - rB;
            if (s > margin) return;
            if (s > se) {
                se = s;
                ei = i;
                ej = j;
                ea = a;
            }
        }
    if (ei >= 0 && se > best_s + EDGE_BIAS) {
        Vec3 n = dot3(d, ea) > 0.0 ? ea : Vec3(-ea);
        Vec3 e1 = c1, e2 = c2;
        for (int k = 0; k < 3; ++k) {
            if (k != ei) {
                double sg = sgn(dot3(n, R1T[k]));
                e1 += (sg != 0.0 ? sg : 1.0) * h1[k] * R1T[k];
            }
            if (k != ej) {
                double sg = sgn(dot3(n, R2T[k]));
                e2 -= (sg != 0.0 ? sg : 1.0) * h2[k] * R2T[k];
            }
        }
        Vec3 x1, x2;
        closest_segment_segment(e1 - h1[ei] * R1T[ei], e1 + h1[ei] * R1T[ei], e2 - h2[ej] * R2T[ej],
                                e2 + h2[ej] * R2T[ej], x1, x2);
        out.push_back({0.5 * (x1 + x2), n, se, 100});
        return;
    }
    Vec3 cr, ci, hr, hi;
    const Vec3 *RrT, *RiT;
    double sgn_out;
    if (bbox == 0) {
        cr = c1; RrT = R1T; hr = h1; ci = c2; RiT = R2T; hi = h2; sgn_out = 1.0;
    } else {
        cr = c2; RrT = R2T; hr = h2; ci = c1; RiT = R1T; hi = h1; sgn_out = -1.0;
    }
    int k = bk;
    double s_ref = dot3(ci - cr, RrT[k]) > 0.0 ? 1.0 : -1.0;
    Vec3 nr = s_ref * RrT[k];
    Vec3 fc = cr + nr * hr[k];
    double dots[3] = {dot3(RiT[0], nr), dot3(RiT[1], nr), dot3(RiT[2], nr)};
    int m = 0;
    for (int q = 1; q < 3; ++q)
        if (std::abs(dots[q]) > std::abs(dots[m])) m = q;
    double sm = -sgn(dots[m]);
    if (sm == 0.0) sm = -1.0;
    int i2 = (m + 1) % 3, j2 = (m + 2) % 3;
    Vec3 nI = sm * RiT[m];
    Vec3 fI = ci + nI * hi[m];
    Vec3 eI = RiT[i2] * hi[i2], eJ = RiT[j2] * hi[j2];
    Vec3 poly[16], buf[16];
    poly[0] = fI + eI + eJ;
    poly[1] = fI - eI + eJ;
    poly[2] = fI - eI - eJ;
    poly[3] = fI + eI - eJ;
    int npoly = 4;
    int axes[2] = {(k + 1) % 3, (k + 2) % 3};
    for (int ia = 0; ia < 2; ++ia) {
        int a = axes[ia];
        for (int is = 0; is < 2; ++is) {
            double sgn2 = is == 0 ? 1.0 : -1.0;
            Vec3 ax = sgn2 * RrT[a];
            double dd = dot3(ax, cr) + hr[a];
            int nb = 0;
            for (int q = 0; q < npoly; ++q) {
                const Vec3& P_ = poly[q];
                const Vec3& Q_ = poly[(q + 1) % npoly];
                double dp = dot3(ax, P_) - dd, dq = dot3(ax, Q_) - dd;
                if (dp <= 0.0) buf[nb++] = P_;
                if (dp * dq < 0.0) buf[nb++] = P_ + (dp / (dp - dq)) * (Q_ - P_);
            }
            npoly = nb;
            for (int q = 0; q < nb; ++q) poly[q] = buf[q];
            if (npoly == 0) return;
        }
    }
    Vec3 nout = sgn_out * nr;
    for (int q = 0; q < npoly; ++q) {
        double g = dot3(nr, poly[q] - fc);
        if (g <= margin) out.push_back({poly[q] - 0.5 * g * nr, nout, g, 10 * (bbox + 1) + q});
    }
}

bool boxes_separated(const Vec3& c1, const Mat3& R1, const Vec3& h1, const Vec3& c2, const Mat3& R2, const Vec3& h2,
                     double margin) {
    Vec3 R1T[3], R2T[3];
    for (int k = 0; k < 3; ++k) {
        R1T[k] = col(R1, k);
        R2T[k] = col(R2, k);
    }
    Vec3 d = c2 - c1;
    for (int box = 0; box < 2; ++box) {
        const Vec3* RT = box == 0 ? R1T : R2T;
        for (int k = 0; k < 3; ++k) {
            const Vec3& a = RT[k];
            double rA = h1[0] * std::abs(dot3(R1T[0], a)) + h1[1] * std::abs(dot3(R1T[1], a)) + h1[2] * std::abs(dot3(R1T[2], a));
            double rB = h2[0] * std::abs(dot3(R2T[0], a)) + h2[1] * std::abs(dot3(R2T[1], a)) + h2[2] * std::abs(dot3(R2T[2], a));
            if (std::abs(dot3(d, a)) - rA - rB > margin) return true;
        }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Vec3 a = cross3(R1T[i], R2T[j]);
            double L = std::sqrt(dot3(a, a));
            if (L < 1e-6) continue;
            a = Vec3(a[0] / L, a[1] / L, a[2] / L);
            double rA = h1[0] * std::abs(dot3(R1T[0], a)) + h1[1] * std::abs(dot3(R1T[1], a)) + h1[2] * std::abs(dot3(R1T[2], a));
            double rB = h2[0] * std::abs(dot3(R2T[0], a)) + h2[1] * std::abs(dot3(R2T[1], a)) + h2[2] * std::abs(dot3(R2T[2], a));
            if (std::abs(dot3(d, a)) - rA - rB > margin) return true;
        }
    return false;
}

// ----------------------------------------------------------------------------- GJK (gjk._closest, gjk.gjk)
bool small_solve(int n, double A[3][3], double b[3], double x[3], double& det) {
    // LU with partial pivoting (as LAPACK getrf / getrs); det from the pivots
    double M[3][3], r[3];
    for (int i = 0; i < n; ++i) {
        r[i] = b[i];
        for (int j = 0; j < n; ++j) M[i][j] = A[i][j];
    }
    det = 1.0;
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i)
            if (std::abs(M[i][k]) > std::abs(M[p][k])) p = i;
        if (p != k) {
            for (int j = 0; j < n; ++j) std::swap(M[k][j], M[p][j]);
            std::swap(r[k], r[p]);
            det = -det;
        }
        det *= M[k][k];
        if (M[k][k] == 0.0) return false;
        for (int i = k + 1; i < n; ++i) {
            double l = M[i][k] / M[k][k];
            for (int j = k; j < n; ++j) M[i][j] -= l * M[k][j];
            r[i] -= l * r[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = r[i];
        for (int j = i + 1; j < n; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return true;
}

double gjk_closest(const Vec3* W, int k, double* lam_out) {
    double best = 1e300;
    for (int mask = 1; mask < (1 << k); ++mask) {
        int idx[4], m = 0;
        for (int i = 0; i < k; ++i)
            if (mask & (1 << i)) idx[m++] = i;
        const Vec3& w0 = W[idx[0]];
        double lam[4] = {0.0, 0.0, 0.0, 0.0};
        Vec3 x;
        if (m == 1) {
            lam[idx[0]] = 1.0;
            x = w0;
        } else {
            Vec3 D[3];
            for (int j = 1; j < m; ++j) D[j - 1] = W[idx[j]] - w0;
            double A[3][3], b[3], mu[3];
            for (int i = 0; i < m - 1; ++i) {
                for (int j = 0; j < m - 1; ++j) A[i][j] = dot3(D[i], D[j]);
                b[i] = -dot3(D[i], w0);
            }
            // det first (as the reference: np.linalg.det, then the scale test, then solve)
            double Ac[3][3], bc[3], xc[3], det;
            for (int i = 0; i < m - 1; ++i) {
                bc[i] = b[i];
                for (int j = 0; j < m - 1; ++j) Ac[i][j] = A[i][j];
            }
            bool ok_lu = small_solve(m - 1, Ac, bc, xc, det);
            double scale = 1.0;
            for (int j = 0; j < m - 1; ++j) scale *= std::max(A[j][j], 1e-300);
            if (std::abs(det) <= 1e-12 * scale || !ok_lu) continue;
            for (int j = 0; j < m - 1; ++j) mu[j] = xc[j];
            bool ok = true;
            double s = 0.0;
            for (int j = 0; j < m - 1; ++j) {
                if (mu[j] < -1e-14) ok = false;
                s += mu[j];
            }
            if (!ok || 1.0 - s < -1e-14) continue;
            lam[idx[0]] = 1.0 - s;
            for (int j = 1; j < m; ++j) lam[idx[j]] = mu[j - 1];
            x = w0;
            // x = w0 + D.T @ mu
            Vec3 dm = Vec3::Zero();
            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (int j = 0; j < m - 1; ++j) acc += D[j][c] * mu[j];
                dm[c] = acc;
            }
            x = w0 + dm;
        }
        double d2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        if (d2 < best) {
            best = d2;
            for (int i = 0; i < 4; ++i) lam_out[i] = lam[i];
        }
    }
    return best;
}

int support(const std::vector<Vec3>& V, const Vec3& d) {
    double best = -1e300;
    int k = 0;
    for (size_t i = 0; i < V.size(); ++i) {
        double s = V[i][0] * d[0] + V[i][1] * d[1] + V[i][2] * d[2];
        if (s > best) {
            best = s;
            k = static_cast<int>(i);
        }
    }
    return k;
}

void core_points(const Geom& g, const Mat3& R, const Vec3& p, std::vector<Vec3>& V, double& delta) {
    V.clear();
    if (g.kind == HULL) {
        for (auto& v : g.verts) V.push_back(mv(R, v) + p);   // verts @ R.T + p
        delta = g.size[0];
    } else if (g.kind == SPHERE) {
        V.push_back(p);
        delta = g.size[0];
    } else if (g.kind == CAPSULE) {
        Vec3 a, b;
        capsule_ends(R, p, g.size, a, b);
        V.push_back(a);
        V.push_back(b);
        delta = g.size[1];
    } else {
        Vec3 C[8];
        box_corners(p, R, Vec3(g.size[0], g.size[1], g.size[2]), C);
        V.assign(C, C + 8);
        delta = 0.0;
    }
}

bool box_of(const Geom& g, const Mat3& R, const Vec3& p, Vec3& c, Vec3& h) {
    if (g.kind == HULL) {
        c = p + mv(R, g.box_c);
        h = g.box_h;
        return true;
    }
    if (g.kind == BOX) {
        c = p;
        h = Vec3(g.size[0], g.size[1], g.size[2]);
        return true;
    }
    return false;
}

void hull_any(const Geom& gA, const Mat3& RA, const Vec3& pA, const Geom& gB, const Mat3& RB, const Vec3& pB, double margin,
              std::vector<Contact>& out) {
    Vec3 cA_, hA_, cB_, hB_;
    if (box_of(gA, RA, pA, cA_, hA_) && box_of(gB, RB, pB, cB_, hB_)) {
        if (boxes_separated(cA_, RA, hA_, cB_, RB, hB_, margin)) return;
    }
    std::vector<Vec3> VA, VB;
    double dA, dB;
    core_points(gA, RA, pA, VA, dA);
    core_points(gB, RB, pB, VB, dB);
    double dist;
    Vec3 cA, cB;
    int status = gjk(VA, VB, dist, cA, cB);
    if (status != 1 && dist > 1e-9) {
        double g = dist - dA - dB;
        if (g > margin) return;
        Vec3 dv = cB - cA;
        Vec3 n(dv[0] / dist, dv[1] / dist, dv[2] / dist);
        out.push_back({cA + n * (dA + 0.5 * g), n, g, 200});
        return;
    }
    // sat_fallback over the face normals of both and the centre line
    std::vector<Vec3> axes;
    auto add_axes = [&](const Geom& g, const Mat3& R) {
        if (g.kind == HULL)
            for (auto& nn : g.normals) axes.push_back(mv(R, nn));   // normals @ R.T
        else if (g.kind == BOX)
            for (int k = 0; k < 3; ++k) axes.push_back(col(R, k));   // R.T rows
    };
    add_axes(gA, RA);
    add_axes(gB, RB);
    Vec3 dc = pB - pA;
    double L = std::max(norm3(dc), 1e-12);
    axes.push_back(Vec3(dc[0] / L, dc[1] / L, dc[2] / L));
    double best_o = INF;
    Vec3 best_n = Vec3::Zero(), best_x = Vec3::Zero();
    bool found = false;
    for (auto& a : axes)
        for (int is = 0; is < 2; ++is) {
            Vec3 n = (is == 0 ? 1.0 : -1.0) * a;
            double mx = -INF, mn = INF;
            int imx = 0, imn = 0;
            for (size_t i = 0; i < VA.size(); ++i) {
                double s = dot3(VA[i], n);
                if (s > mx) {
                    mx = s;
                    imx = static_cast<int>(i);
                }
            }
            for (size_t i = 0; i < VB.size(); ++i) {
                double s = dot3(VB[i], n);
                if (s < mn) {
                    mn = s;
                    imn = static_cast<int>(i);
                }
            }
            double o = mx - mn;
            if (o < best_o) {
                best_o = o;
                best_n = n;
                best_x = 0.5 * (VA[imx] + VB[imn]);
                found = true;
            }
        }
    if (!found) throw std::runtime_error("hull_any: no separating-axis candidate");
    out.push_back({best_x, best_n, -best_o - dA - dB, 201});
}

void plane_hull(const Mat3& Rp, const Vec3& pp, const Geom& g, const Mat3& R, const Vec3& p, double margin,
                std::vector<Contact>& out) {
    Vec3 n = col(Rp, 2);
    const size_t nv = g.verts.size();
    std::vector<Vec3> V(nv);
    std::vector<double> d(nv);
    std::vector<int64_t> idx;
    for (size_t k = 0; k < nv; ++k) {
        V[k] = mv(R, g.verts[k]) + p;
        d[k] = dot3(V[k] - pp, n) - g.size[0];
        if (d[k] <= margin) idx.push_back(static_cast<int64_t>(k));
    }
    if (idx.size() > 4) {
        const size_t m = idx.size();
        size_t k0 = 0;
        for (size_t i = 1; i < m; ++i)
            if (d[idx[i]] < d[idx[k0]]) k0 = i;
        size_t k1 = 0;
        double bestd = -1.0;
        for (size_t i = 0; i < m; ++i) {
            double L = norm3(V[idx[i]] - V[idx[k0]]);
            if (L > bestd) {
                bestd = L;
                k1 = i;
            }
        }
        Vec3 e = V[idx[k1]] - V[idx[k0]];
        e = e - dot3(e, n) * n;
        double ne = std::max(norm3(e), 1e-15);
        e = Vec3(e[0] / ne, e[1] / ne, e[2] / ne);
        Vec3 side = cross3(n, e);
        size_t k2 = 0, k3 = 0;
        double omx = -INF, omn = INF;
        for (size_t i = 0; i < m; ++i) {
            double off = dot3(V[idx[i]] - V[idx[k0]], side);
            if (off > omx) {
                omx = off;
                k2 = i;
            }
            if (off < omn) {
                omn = off;
                k3 = i;
            }
        }
        std::vector<int64_t> sel;
        for (size_t kk : {k0, k1, k2, k3}) {
            int64_t v = idx[kk];
            if (std::find(sel.begin(), sel.end(), v) == sel.end()) sel.push_back(v);
        }
        idx.swap(sel);
    }
    for (int64_t k : idx) out.push_back({V[k] - n * (g.size[0] + 0.5 * d[k]), n, d[k], static_cast<int>(k)});
}

}  // namespace

// ----------------------------------------------------------------------------- public kernels
int gjk(const std::vector<Vec3>& VA, const std::vector<Vec3>& VB, double& dist, Vec3& cA, Vec3& cB, int max_iter,
        double eps) {
    Vec3 W[4], SA[4], SB[4];
    double lam[4] = {0.0, 0.0, 0.0, 0.0};
    Vec3 d = VB[0] - VA[0];
    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1e-30) d = Vec3(1.0, 0.0, 0.0);
    int ia = support(VA, d), ib = support(VB, -d);
    SA[0] = VA[ia];
    SB[0] = VB[ib];
    W[0] = SA[0] - SB[0];
    int k = 1;
    Vec3 v = W[0];
    int status = 2;
    for (int it = 0; it < max_iter; ++it) {
        double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if (vv < 1e-24) {
            status = 1;
            break;
        }
        ia = support(VA, -v);
        ib = support(VB, v);
        Vec3 a = VA[ia], b = VB[ib];
        Vec3 w = a - b;
        if (vv - (v[0] * w[0] + v[1] * w[1] + v[2] * w[2]) <= eps * std::max(vv, 1e-18)) {
            status = 0;
            break;
        }
        bool dup = false;
        for (int i = 0; i < k; ++i) {
            Vec3 dx = W[i] - w;
            if (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] < 1e-28) dup = true;
        }
        if (dup) {
            status = 0;
            break;
        }
        W[k] = w;
        SA[k] = a;
        SB[k] = b;
        k += 1;
        gjk_closest(W, k, lam);
        int m = 0;
        for (int i = 0; i < k; ++i)
            if (lam[i] > 0.0) {
                W[m] = W[i];
                SA[m] = SA[i];
                SB[m] = SB[i];
                lam[m] = lam[i];
                m += 1;
            }
        k = m;
        v = Vec3::Zero();
        for (int i = 0; i < k; ++i) v += lam[i] * W[i];
        if (k == 4) {
            status = 1;
            break;
        }
    }
    cA = Vec3::Zero();
    cB = Vec3::Zero();
    if (k == 1) {
        cA = SA[0];
        cB = SB[0];
    } else {
        for (int i = 0; i < k; ++i) {
            cA += lam[i] * SA[i];
            cB += lam[i] * SB[i];
        }
    }
    dist = std::sqrt(std::max(v[0] * v[0] + v[1] * v[1] + v[2] * v[2], 0.0));
    if (status == 1) dist = 0.0;
    return status;
}

double boxes_gap_lower_bound(const Vec3& c1, const Mat3& R1, const Vec3& h1, const Vec3& c2, const Mat3& R2,
                             const Vec3& h2) {
    Vec3 R1T[3], R2T[3];
    for (int k = 0; k < 3; ++k) {
        R1T[k] = col(R1, k);
        R2T[k] = col(R2, k);
    }
    Vec3 d = c2 - c1;
    double best = -1e300;
    for (int box = 0; box < 2; ++box) {
        const Vec3* RT = box == 0 ? R1T : R2T;
        for (int k = 0; k < 3; ++k) {
            const Vec3& a = RT[k];
            double s = std::abs(dot3(d, a)) -
                       (h1[0] * std::abs(dot3(R1T[0], a)) + h1[1] * std::abs(dot3(R1T[1], a)) + h1[2] * std::abs(dot3(R1T[2], a))) -
                       (h2[0] * std::abs(dot3(R2T[0], a)) + h2[1] * std::abs(dot3(R2T[1], a)) + h2[2] * std::abs(dot3(R2T[2], a)));
            if (s > best) best = s;
        }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Vec3 a = cross3(R1T[i], R2T[j]);
            double L = std::sqrt(dot3(a, a));
            if (L < 1e-6) continue;
            a = Vec3(a[0] / L, a[1] / L, a[2] / L);
            double s = std::abs(dot3(d, a)) -
                       (h1[0] * std::abs(dot3(R1T[0], a)) + h1[1] * std::abs(dot3(R1T[1], a)) + h1[2] * std::abs(dot3(R1T[2], a))) -
                       (h2[0] * std::abs(dot3(R2T[0], a)) + h2[1] * std::abs(dot3(R2T[1], a)) + h2[2] * std::abs(dot3(R2T[2], a)));
            if (s > best) best = s;
        }
    return best;
}

void tangent_basis(const Vec3& n, Vec3& t1, Vec3& t2) {
    Vec3 a = std::abs(n[0]) < 0.6 ? Vec3(1.0, 0.0, 0.0) : Vec3(0.0, 1.0, 0.0);
    t1 = a - dot3(a, n) * n;
    double L = std::sqrt(dot3(t1, t1));
    t1 = Vec3(t1[0] / L, t1[1] / L, t1[2] / L);
    t2 = Vec3(n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]);
}

Mat3 expm_so3(const Vec3& w) {
    double th = norm3(w);
    if (th < 1e-14) return Mat3::Identity();
    Vec3 a(w[0] / th, w[1] / th, w[2] / th);
    Mat3 K;
    K << 0.0, -a[2], a[1], a[2], 0.0, -a[0], -a[1], a[0], 0.0;
    Mat3 KK = mm(K, K);
    double s = std::sin(th), c1 = 1.0 - std::cos(th);
    Mat3 out;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out(i, j) = (i == j ? 1.0 : 0.0) + s * K(i, j) + c1 * KK(i, j);
    return out;
}

std::vector<Contact> collide(const Geom& A, const Mat3& RA, const Vec3& pA, const Geom& B, const Mat3& RB, const Vec3& pB,
                             double margin) {
    std::vector<Contact> out;
    int ka = A.kind, kb = B.kind;
    if (kb == PLANE && ka != PLANE) {
        out = collide(B, RB, pB, A, RA, pA, margin);
        for (auto& ct : out) ct.n = -ct.n;
        return out;
    }
    if (ka == PLANE && kb == HULL) {
        plane_hull(RA, pA, B, RB, pB, margin, out);
        return out;
    }
    if (ka == HULL || kb == HULL) {
        hull_any(A, RA, pA, B, RB, pB, margin, out);
        return out;
    }
    Vec3 hA(A.size[0], A.size[1], A.size[2]), hB(B.size[0], B.size[1], B.size[2]);
    if (ka == PLANE) {
        if (kb == SPHERE) plane_sphere(RA, pA, pB, B.size[0], margin, out);
        else if (kb == CAPSULE) plane_capsule(RA, pA, RB, pB, B.size, margin, out);
        else if (kb == BOX) plane_box(RA, pA, pB, RB, hB, margin, out);
        return out;
    }
    if (ka == SPHERE) {
        if (kb == SPHERE) sphere_sphere(pA, A.size[0], pB, B.size[0], margin, out);
        else if (kb == CAPSULE) sphere_capsule(pA, A.size[0], RB, pB, B.size, margin, false, out);
        else sphere_box(pA, A.size[0], pB, RB, hB, margin, false, out);
        return out;
    }
    if (ka == CAPSULE) {
        if (kb == SPHERE) sphere_capsule(pB, B.size[0], RA, pA, A.size, margin, true, out);
        else if (kb == CAPSULE) capsule_capsule(RA, pA, A.size, RB, pB, B.size, margin, out);
        else capsule_box(RA, pA, A.size, pB, RB, hB, margin, false, out);
        return out;
    }
    if (kb == SPHERE) {
        sphere_box(pB, B.size[0], pA, RA, hA, margin, true, out);
        return out;
    }
    if (kb == CAPSULE) {
        capsule_box(RB, pB, B.size, pA, RA, hA, margin, true, out);
        return out;
    }
    box_box(pA, RA, hA, pB, RB, hB, margin, out);
    return out;
}

// ----------------------------------------------------------------------------- one-step solvers (nonsmooth_kernels)
namespace {

inline double row_u(const RowMat& G, const Vec& c, const Vec& P, int64_t i) {
    double s = c[i];
    const double* g = G.data() + i * G.cols();
    for (Eigen::Index j = 0; j < P.size(); ++j) s += g[j] * P[j];
    return s;
}

void disk(double a11, double a12, double a21, double a22, double b1, double b2, double r, double& o1, double& o2) {
    if (r <= 0.0) {
        o1 = 0.0;
        o2 = 0.0;
        return;
    }
    double det = a11 * a22 - a12 * a21;
    if (det > 1e-300) {
        double x1 = (-b1 * a22 + b2 * a12) / det;
        double x2 = (-a11 * b2 + a21 * b1) / det;
        if (x1 * x1 + x2 * x2 <= r * r) {
            o1 = x1;
            o2 = x2;
            return;
        }
    }
    double nb = std::sqrt(b1 * b1 + b2 * b2);
    double na = std::sqrt(a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22);
    double lo = 0.0, hi = nb / r + na;
    double x1 = 0.0, x2 = 0.0;
    for (int it = 0; it < 80; ++it) {
        double lam = 0.5 * (lo + hi);
        double d11 = a11 + lam, d22 = a22 + lam;
        double dt = d11 * d22 - a12 * a21;
        x1 = (-b1 * d22 + b2 * a12) / dt;
        x2 = (-d11 * b2 + a21 * b1) / dt;
        if (x1 * x1 + x2 * x2 > r * r) lo = lam;
        else hi = lam;
        if (hi - lo <= 1e-15 * (1.0 + hi)) break;
    }
    double s = r / std::max(std::sqrt(x1 * x1 + x2 * x2), 1e-300);
    o1 = x1 * s;
    o2 = x2 * s;
}

// _ac: Alart-Curnier function and (jac) its generalised Jacobian
void ac(const RowMat& G, const Vec& c, const IVec& bstart, const IVec& bsize, const Vec& mu, const Vec& P,
        const Vec& rho, bool jac, Vec& Phi, RowMat& Jf) {
    const Eigen::Index m = P.size();
    Vec u(m);
    for (Eigen::Index i = 0; i < m; ++i) {   // u = G @ P + c
        double s = 0.0;
        const double* g = G.data() + i * m;
        for (Eigen::Index j = 0; j < m; ++j) s += g[j] * P[j];
        u[i] = s + c[i];
    }
    Phi.setZero(m);
    if (jac) Jf.setZero(m, m);
    for (size_t k = 0; k < bstart.size(); ++k) {
        int64_t i = bstart[k];
        double r = rho[k];
        double xn = P[i] - r * u[i];
        if (xn > 0.0) {
            Phi[i] = r * u[i];
            if (jac)
                for (Eigen::Index j = 0; j < m; ++j) Jf(i, j) = r * G(i, j);
        } else {
            Phi[i] = P[i];
            if (jac) Jf(i, i) = 1.0;
        }
        if (bsize[k] == 1) continue;
        double xi = mu[k] * std::max(xn, 0.0);
        double y0 = P[i + 1] - r * u[i + 1];
        double y1 = P[i + 2] - r * u[i + 2];
        double ny = std::sqrt(y0 * y0 + y1 * y1);
        if (ny <= xi) {
            Phi[i + 1] = r * u[i + 1];
            Phi[i + 2] = r * u[i + 2];
            if (jac)
                for (Eigen::Index j = 0; j < m; ++j) {
                    Jf(i + 1, j) = r * G(i + 1, j);
                    Jf(i + 2, j) = r * G(i + 2, j);
                }
        } else {
            double yh0 = y0 / ny, yh1 = y1 / ny;
            Phi[i + 1] = P[i + 1] - xi * yh0;
            Phi[i + 2] = P[i + 2] - xi * yh1;
            if (jac) {
                Vec dy0(m), dy1(m), dxi = Vec::Zero(m);
                for (Eigen::Index j = 0; j < m; ++j) {
                    dy0[j] = -r * G(i + 1, j);
                    dy1[j] = -r * G(i + 2, j);
                }
                dy0[i + 1] += 1.0;
                dy1[i + 2] += 1.0;
                if (xn > 0.0) {
                    for (Eigen::Index j = 0; j < m; ++j) dxi[j] = mu[k] * (-r * G(i, j));
                    dxi[i] += mu[k];
                }
                double f = xi / ny;
                double p00 = 1.0 - yh0 * yh0, p01 = -yh0 * yh1, p11 = 1.0 - yh1 * yh1;
                for (Eigen::Index j = 0; j < m; ++j) {
                    Jf(i + 1, j) = -f * (p00 * dy0[j] + p01 * dy1[j]) - yh0 * dxi[j];
                    Jf(i + 2, j) = -f * (p01 * dy0[j] + p11 * dy1[j]) - yh1 * dxi[j];
                }
                Jf(i + 1, i + 1) += 1.0;
                Jf(i + 2, i + 2) += 1.0;
            }
        }
    }
}

using gelsd_t = void (*)(int*, int*, int*, double*, int*, double*, int*, double*, double*, int*, double*, int*, int*,
                         int*);
gelsd_t g_gelsd = nullptr;

Vec lstsq(const RowMat& A, const Vec& b, double rcond) {
    const int m = static_cast<int>(A.rows()), n = static_cast<int>(A.cols());
    if (g_gelsd != nullptr && m > 0 && n > 0) {
        // as numba's lstsq: A copied to Fortran order, b into a (max(m, n), 1) buffer, workspace query, then gelsd
        Eigen::MatrixXd a = A;   // column-major copy
        const int maxmn = std::max(m, n), minmn = std::min(m, n);
        std::vector<double> bb(maxmn, 0.0), sv(minmn);
        for (int i = 0; i < m; ++i) bb[i] = b[i];
        int nrhs = 1, lda = m, ldb = maxmn, rank = 0, info = 0, lwork = -1, iwq = 0;
        double rc = rcond, wq = 0.0;
        int mm_ = m, nn_ = n;
        g_gelsd(&mm_, &nn_, &nrhs, a.data(), &lda, bb.data(), &ldb, sv.data(), &rc, &rank, &wq, &lwork, &iwq, &info);
        if (info == 0) {
            lwork = static_cast<int>(wq);
            std::vector<double> work(std::max(lwork, 1));
            std::vector<int> iwork(std::max(iwq, 1));
            g_gelsd(&mm_, &nn_, &nrhs, a.data(), &lda, bb.data(), &ldb, sv.data(), &rc, &rank, work.data(), &lwork,
                    iwork.data(), &info);
            if (info == 0) {
                Vec x(n);
                for (int i = 0; i < n; ++i) x[i] = bb[i];
                return x;
            }
        }
        throw std::runtime_error("LAPACK dgelsd failed in the Newton polish");
    }
    Eigen::MatrixXd Am = A;
    Eigen::BDCSVD<Eigen::MatrixXd> svd(Am, Eigen::ComputeThinU | Eigen::ComputeThinV);
    svd.setThreshold(rcond);
    return svd.solve(b);
}

double dotv(const Vec& a) {
    double s = 0.0;
    for (Eigen::Index i = 0; i < a.size(); ++i) s += a[i] * a[i];
    return s;
}

}  // namespace

double velocity_residual(const RowMat& G, const Vec& c, const IVec& bstart, const IVec& bsize, const Vec& mu,
                         const Vec& P) {
    const size_t nb = bstart.size();
    Vec rho(nb);
    for (size_t k = 0; k < nb; ++k) rho[k] = 1.0 / G(bstart[k], bstart[k]);
    Vec Phi;
    RowMat Jf;
    ac(G, c, bstart, bsize, mu, P, rho, false, Phi, Jf);
    double out = 0.0;
    for (size_t k = 0; k < nb; ++k) {
        int64_t i = bstart[k];
        for (int64_t j = 0; j < bsize[k]; ++j) out = std::max(out, std::abs(Phi[i + j]) / rho[k]);
    }
    return out;
}

int pgs(const RowMat& G, const Vec& c, const IVec& bstart, const IVec& bsize, const Vec& mu, Vec& P, int max_iter,
        double tol, int local_iter, double* hist, double vtol, double* vhist) {
    const size_t nb = bstart.size();
    for (int it = 0; it < max_iter; ++it) {
        double dmax = 0.0;
        for (size_t k = 0; k < nb; ++k) {
            int64_t i = bstart[k];
            if (bsize[k] == 1) {
                double u = row_u(G, c, P, i);
                double p_new = P[i] - u / G(i, i);
                if (p_new < 0.0) p_new = 0.0;
                dmax = std::max(dmax, std::abs(p_new - P[i]));
                P[i] = p_new;
                continue;
            }
            double p0n = P[i], p0a = P[i + 1], p0b = P[i + 2];
            for (int l = 0; l < local_iter; ++l) {
                double un = row_u(G, c, P, i);
                double pn = P[i] - un / G(i, i);
                if (pn < 0.0) pn = 0.0;
                P[i] = pn;
                double ua = row_u(G, c, P, i + 1);
                double ub = row_u(G, c, P, i + 2);
                double a11 = G(i + 1, i + 1), a12 = G(i + 1, i + 2), a21 = G(i + 2, i + 1), a22 = G(i + 2, i + 2);
                double b1 = ua - a11 * P[i + 1] - a12 * P[i + 2];
                double b2 = ub - a21 * P[i + 1] - a22 * P[i + 2];
                double ta, tb;
                disk(a11, a12, a21, a22, b1, b2, mu[k] * pn, ta, tb);
                P[i + 1] = ta;
                P[i + 2] = tb;
            }
            dmax = std::max(dmax, std::max(std::abs(P[i] - p0n), std::max(std::abs(P[i + 1] - p0a), std::abs(P[i + 2] - p0b))));
        }
        double scale = 0.0;
        for (Eigen::Index j = 0; j < P.size(); ++j) scale = std::max(scale, std::abs(P[j]));
        double rel = dmax / std::max(scale, 1e-300);
        hist[it] = rel;
        if (rel <= tol || scale == 0.0) {
            if (vhist != nullptr) vhist[it] = velocity_residual(G, c, bstart, bsize, mu, P);
            return it + 1;
        }
        if (vtol > 0.0) {
            double vr = velocity_residual(G, c, bstart, bsize, mu, P);
            if (vhist != nullptr) vhist[it] = vr;
            if (vr <= vtol) return it + 1;
        }
    }
    return max_iter;
}

Vec newton_ac(const RowMat& G, const Vec& c, const IVec& bstart, const IVec& bsize, const Vec& mu, const Vec& P0,
              double tol, int max_iter, int& iters, double& res) {
    const size_t nb = bstart.size();
    Vec rho(nb);
    for (size_t k = 0; k < nb; ++k) rho[k] = 1.0 / G(bstart[k], bstart[k]);
    Vec P = P0;
    Vec Phi;
    RowMat Jf;
    ac(G, c, bstart, bsize, mu, P, rho, true, Phi, Jf);
    double f = 0.5 * dotv(Phi);
    int it = 0;
    for (it = 1; it <= max_iter; ++it) {
        if (velocity_residual(G, c, bstart, bsize, mu, P) <= tol) {
            iters = it - 1;
            res = velocity_residual(G, c, bstart, bsize, mu, P);
            return P;
        }
        // d = lstsq(Jf, -Phi, rcond=1e-12): minimum-norm least-squares solution, singular values below 1e-12 times the
        // largest treated as zero: LAPACK dgelsd, the routine numba's np.linalg.lstsq calls (scipy's cython_lapack,
        // pointer set by src/robot/robot_native.py); without it Eigen's BDCSVD with the same threshold
        Vec d = lstsq(Jf, Vec(-Phi), 1e-12);
        double a = 1.0;
        Vec Pn = P, Phin = Phi;
        RowMat Jn = Jf;
        double fn = f;
        while (a > 1e-12) {
            Pn = P + a * d;
            ac(G, c, bstart, bsize, mu, Pn, rho, true, Phin, Jn);
            fn = 0.5 * dotv(Phin);
            if (fn <= (1.0 - 1e-4 * a) * f) break;
            a *= 0.5;
        }
        if (a <= 1e-12) break;
        P = Pn;
        Phi = Phin;
        Jf = Jn;
        f = fn;
    }
    if (it > max_iter) it = max_iter;
    iters = it;
    res = velocity_residual(G, c, bstart, bsize, mu, P);
    return P;
}

void set_lapack_dgelsd(uintptr_t p) { g_gelsd = reinterpret_cast<gelsd_t>(p); }
bool have_lapack_dgelsd() { return g_gelsd != nullptr; }

// ----------------------------------------------------------------------------- the world
void World::finalize() {
    has_arm = n_arm > 0;
    chains_.assign(n_tree, {});
    for (int b = 0; b < n_tree; ++b) {
        int64_t i = b;
        while (i >= 0) {
            chains_[b].push_back(i);
            i = parent[i];
        }
    }
    const size_t P = pA.size();
    lb = Vec::Constant(P, -INF);
    zref = RowMat::Zero(P, std::max(n_arm, 0));
    has_limits = lim_lo.size() > 0;
}

void World::arm_poses(const Vec& z, std::vector<Mat3>& Rw, std::vector<Vec3>& pw) const {
    // q = G z (ArticulatedBody.full), then dynamics_kernels.body_poses
    std::vector<double> q(n_tree);
    for (int i = 0; i < n_tree; ++i) {
        double s = 0.0;
        for (int j = 0; j < n_arm; ++j) s += Gz(i, j) * z[j];
        q[i] = s;
    }
    Rw.resize(n_tree);
    pw.resize(n_tree);
    for (int i = 0; i < n_tree; ++i) {
        // dynamics_kernels._joint: E = (R_tree Rot(axis, q))^T, r
        double E[3][3], r[3];
        const Vec3& ax = axis[i];
        if (jtype[i] == 0) {
            double c = std::cos(q[i]), s = std::sin(q[i]);
            double C = 1.0 - c;
            double Rj[3][3] = {{c + ax[0] * ax[0] * C, ax[0] * ax[1] * C - ax[2] * s, ax[0] * ax[2] * C + ax[1] * s},
                               {ax[1] * ax[0] * C + ax[2] * s, c + ax[1] * ax[1] * C, ax[1] * ax[2] * C - ax[0] * s},
                               {ax[2] * ax[0] * C - ax[1] * s, ax[2] * ax[1] * C + ax[0] * s, c + ax[2] * ax[2] * C}};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    double acc = 0.0;
                    for (int k = 0; k < 3; ++k) acc += R_tree[i](a, k) * Rj[k][b];
                    E[b][a] = acc;
                }
                r[a] = p_tree[i][a];
            }
        } else {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) E[b][a] = R_tree[i](a, b);
                r[a] = p_tree[i][a] + (R_tree[i](a, 0) * ax[0] + R_tree[i](a, 1) * ax[1] + R_tree[i](a, 2) * ax[2]) * q[i];
            }
        }
        int64_t p = parent[i];
        const Mat3& Rp = p < 0 ? base_R : Rw[p];
        const Vec3& pp = p < 0 ? base_p : pw[p];
        for (int a = 0; a < 3; ++a) {
            double acc = 0.0;
            for (int k = 0; k < 3; ++k) acc += Rp(a, k) * r[k];
            pw[i][a] = acc + pp[a];
            for (int b = 0; b < 3; ++b) {
                double s = 0.0;
                for (int k = 0; k < 3; ++k) s += Rp(a, k) * E[b][k];
                Rw[i](a, b) = s;
            }
        }
    }
}

void World::geom_poses(const Vec& z, const std::vector<BodyState>& bs, const std::vector<Mat3>* Rw,
                       const std::vector<Vec3>* pw, std::vector<Mat3>& R, std::vector<Vec3>& p, bool only_arm) const {
    const size_t n = geoms.size();
    R.resize(n);
    p.resize(n);
    for (int i = 0; i < n_static; ++i) {
        R[i] = geoms[i].R;
        p[i] = geoms[i].p;
    }
    for (int j = 0; j < n_armg; ++j) {
        const Geom& g = geoms[n_static + j];
        int64_t host = arm_host[j];
        const Mat3& Rb = host < 0 ? base_R : (*Rw)[host];
        const Vec3& pb = host < 0 ? base_p : (*pw)[host];
        R[n_static + j] = mm(Rb, g.R);
        p[n_static + j] = mv(Rb, g.p) + pb;
    }
    if (only_arm) return;
    for (size_t k = 0; k < b_mass.size(); ++k) {
        const Mat3& Rk = bs[k].R;
        Vec3 o = bs[k].x - mv(Rk, b_com[k]);
        for (int64_t q = 0; q < b_gn[k]; ++q) {
            int64_t i = b_g0[k] + q;
            R[i] = mm(Rk, geoms[i].R);
            p[i] = mv(Rk, geoms[i].p) + o;
        }
    }
}

double World::pair_lower_bound(int64_t a, int64_t b, const std::vector<Mat3>& R, const std::vector<Vec3>& p) const {
    const Geom& ga = geoms[a];
    const Geom& gb = geoms[b];
    if (ga.kind == PLANE) {
        Vec3 n = col(R[a], 2);
        if (gb.kind == HULL) {
            double mn = INF;
            for (auto& v : gb.verts) mn = std::min(mn, dot3(mv(R[b], v) + p[b] - p[a], n));
            return mn - gb.size[0];
        }
        if (gb.kind == BOX) {
            Vec3 C[8];
            box_corners(p[b], R[b], Vec3(gb.size[0], gb.size[1], gb.size[2]), C);
            double mn = INF;
            for (int k = 0; k < 8; ++k) mn = std::min(mn, dot3(C[k] - p[a], n));
            return mn;
        }
        return -INF;
    }
    Vec3 cA, hA, cB, hB;
    if (!box_of(ga, R[a], p[a], cA, hA) || !box_of(gb, R[b], p[b], cB, hB)) return -INF;
    return boxes_gap_lower_bound(cA, R[a], hA, cB, R[b], hB);
}

void World::detect(const std::vector<Mat3>& R, const std::vector<Vec3>& p, const IVec& idx, const double* disp,
                   double const_margin, bool update_bounds, std::vector<Cand>& out) const {
    World* self = const_cast<World*>(this);   // the bounds are a cache of the broad phase
    for (int64_t ip : idx) {
        int64_t a = pA[ip], b = pB[ip];
        double mg = disp != nullptr ? margin0 + 2.0 * (disp[a] + disp[b]) : const_margin;
        bool plane = geoms[a].kind == PLANE;
        double d = plane ? dot3(col(R[a], 2), p[b] - p[a]) : norm3(p[b] - p[a]) - geoms[a].bound;
        if (update_bounds) {
            double lbq = d - geoms[b].bound;
            if (eligible[ip] && !(lbq > 0.05)) lbq = std::max(lbq, pair_lower_bound(a, b, R, p));
            self->lb[ip] = lbq;
        }
        if (!(d <= geoms[b].bound + mg)) continue;
        for (auto& ct : collide(geoms[a], R[a], p[a], geoms[b], R[b], p[b], mg)) out.push_back({ip, ct});
    }
}

void World::point_jac(int64_t body, const Vec3& x, const std::vector<Mat3>& Rw, const std::vector<Vec3>& pw,
                      Eigen::Matrix<double, 3, Eigen::Dynamic>& Jz) const {
    // ArticulatedBody.point_jacobian / RigidWorld._arm_point_jacobians: J_v (3, n_tree) @ G
    Eigen::Matrix<double, 3, Eigen::Dynamic> Jv = Eigen::Matrix<double, 3, Eigen::Dynamic>::Zero(3, n_tree);
    for (int64_t i : chains_[body]) {
        Vec3 a = mv(Rw[i], axis[i]);
        if (jtype[i] == 0) {
            Vec3 r = x - pw[i];
            Jv.col(i) = cross3(a, r);
        } else {
            Jv.col(i) = a;
        }
    }
    Jz.setZero(3, n_arm);
    for (int rr = 0; rr < 3; ++rr)
        for (int cc = 0; cc < n_arm; ++cc) {
            double s = 0.0;
            for (int k = 0; k < n_tree; ++k) s += Jv(rr, k) * Gz(k, cc);
            Jz(rr, cc) = s;
        }
}

void World::point_rows(char kind, int64_t own, const Vec3& x, const std::vector<Mat3>& Rw, const std::vector<Vec3>& pw,
                       const std::vector<BodyState>& bs, const Mat3& dirs, int ndir, RowMat& Jr, double sign,
                       int64_t row0) const {
    // RigidWorld._point_rows, added to Jr with the sign (B side +, A side -)
    if (kind == 's') return;
    if (kind == 'a') {
        int64_t b = arm_host[own];
        if (b < 0) return;
        Eigen::Matrix<double, 3, Eigen::Dynamic> Jz;
        point_jac(b, x, Rw, pw, Jz);
        for (int r = 0; r < ndir; ++r)
            for (int cc = 0; cc < n_arm; ++cc) {
                double v = dirs(r, 0) * Jz(0, cc) + dirs(r, 1) * Jz(1, cc) + dirs(r, 2) * Jz(2, cc);
                Jr(row0 + r, cc) = sign > 0 ? Jr(row0 + r, cc) + v : Jr(row0 + r, cc) - v;
            }
        return;
    }
    int64_t s = n_arm + 6 * own;
    Vec3 r = x - bs[own].x;
    // skew(r).T
    double ST[3][3] = {{0.0, r[2], -r[1]}, {-r[2], 0.0, r[0]}, {r[1], -r[0], 0.0}};
    for (int q = 0; q < ndir; ++q) {
        for (int j = 0; j < 3; ++j) {
            double v = dirs(q, j);
            Jr(row0 + q, s + j) = sign > 0 ? Jr(row0 + q, s + j) + v : Jr(row0 + q, s + j) - v;
            double w = dirs(q, 0) * ST[0][j] + dirs(q, 1) * ST[1][j] + dirs(q, 2) * ST[2][j];
            Jr(row0 + q, s + 3 + j) = sign > 0 ? Jr(row0 + q, s + 3 + j) + w : Jr(row0 + q, s + 3 + j) - w;
        }
    }
}

Vec3 World::local_point(int64_t ip, const Vec3& x, const std::vector<Mat3>& Rw, const std::vector<Vec3>& pw,
                        const std::vector<BodyState>& bs) const {
    char ka = pair_kind_a[ip];
    int64_t oa = pair_owner_a[ip];
    if (ka == 's') return x;
    if (ka == 'a') {
        int64_t b = arm_host[oa];
        const Mat3& Rb = b < 0 ? base_R : Rw[b];
        const Vec3& pb = b < 0 ? base_p : pw[b];
        return mtv(Rb, x - pb);
    }
    return mtv(bs[oa].R, x - bs[oa].x);
}

BodyState World::integrate(int k, const BodyState& b0, const Vec& v, double h) const {
    int64_t s = n_arm + 6 * k;
    BodyState o;
    o.v = Vec3(v[s], v[s + 1], v[s + 2]);
    o.w = Vec3(v[s + 3], v[s + 4], v[s + 5]);
    Mat3 R1 = mm(expm_so3(Vec3(h * o.w[0], h * o.w[1], h * o.w[2])), b0.R);
    o.R = orthonormalize(R1);
    o.x = b0.x + h * o.v;
    return o;
}

void World::solve_arm(const RowMat& W, bool sym, const RowMat& rhsT, RowMat& X) const {
    // RigidWorld._solve_arm: Cholesky if W is symmetric (exactly), else LU; X[:nA] = W^-1 rhs
    Eigen::MatrixXd Wm = W;
    Eigen::MatrixXd rhs = rhsT;
    Eigen::MatrixXd sol;
    if (sym) {
        Eigen::LLT<Eigen::MatrixXd> llt(Wm);
        if (llt.info() != Eigen::Success) throw std::runtime_error("arm matrix of the step not positive definite");
        sol = llt.solve(rhs);
    } else {
        sol = Wm.partialPivLu().solve(rhs);
    }
    X.topRows(n_arm) = sol;
}

StepOut World::step(const Vec& z, const Vec& zd, const Vec& z1f, const Vec& zd1f, const RowMat& W, bool W_sym, double h,
                    const std::vector<BodyState>& bs0, const std::vector<std::vector<Load>>& loads) {
    const int nA = n_arm;
    const int nbod = static_cast<int>(b_mass.size());
    const int N = nA + 6 * nbod;
    StepOut res;
    Vec vf = Vec::Zero(N), v0 = Vec::Zero(N);
    if (has_arm) {
        vf.head(nA) = zd1f;
        v0.head(nA) = zd;
    }
    std::vector<Mat3> Minv(nbod);
    for (int k = 0; k < nbod; ++k) {
        const BodyState& b = bs0[k];
        Mat3 Iw = mmt(mm(b.R, b_I[k]), b.R);
        Vec3 F = Vec3::Zero(), T = Vec3::Zero();
        if (k < static_cast<int>(loads.size()))
            for (auto& ld : loads[k]) {
                F = F + ld.F;
                T = T + cross3(ld.x - b.x, ld.F) + ld.T;
            }
        Vec3 gF = b_gravity[k] ? Vec3(b_mass[k] * gravity[0], b_mass[k] * gravity[1], b_mass[k] * gravity[2]) : Vec3::Zero();
        int s = nA + 6 * k;
        for (int i = 0; i < 3; ++i) vf[s + i] = b.v[i] + h * (gF[i] + F[i]) / b_mass[k];
        Mat3 Iinv = inv3(Iw);
        Vec3 tq = T - cross3(b.w, mv(Iw, b.w));
        Vec3 dw = mv(Iinv, tq);
        for (int i = 0; i < 3; ++i) vf[s + 3 + i] = b.w[i] + h * dw[i];
        for (int i = 0; i < 3; ++i) {
            v0[s + i] = b.v[i];
            v0[s + 3 + i] = b.w[i];
        }
        Minv[k] = Iinv;
    }
    // ---- broad phase with temporal coherence
    const size_t P = pA.size();
    IVec check;
    check.reserve(P);
    if (coherent) {
        const int ng = static_cast<int>(geoms.size());
        std::vector<double> dz1(nA), sb(ng);
        for (int k = 0; k < nA; ++k) dz1[k] = std::abs(z1f[k] - z[k]);
        for (int g = 0; g < ng; ++g) {
            double s = 0.0;
            for (int k = 0; k < nA; ++k) s += Lz(g, k) * dz1[k];
            sb[g] = s;
        }
        for (size_t q = 0; q < P; ++q) {
            bool far = false;
            if (eligible[q]) {
                double m1 = 0.0, m2 = 0.0;
                for (int k = 0; k < nA; ++k) {
                    double d = std::abs(z[k] - zref(q, k));
                    m1 += d * Lz(pA[q], k);
                    m2 += d * Lz(pB[q], k);
                }
                double mvv = m1 + m2;
                double sAB = sb[pA[q]] + sb[pB[q]];
                far = lb[q] - mvv - sAB > margin0 + 2.0 * sAB;
            }
            if (far) res.skipped += 1;
            else check.push_back(static_cast<int64_t>(q));
        }
    } else {
        for (size_t q = 0; q < P; ++q) check.push_back(static_cast<int64_t>(q));
    }
    std::vector<Cand> cands;
    std::vector<Mat3> Rw, R0;
    std::vector<Vec3> pw, p0;
    if (!check.empty()) {
        const int ng = static_cast<int>(geoms.size());
        std::vector<double> disp(ng, 0.0);
        if (has_arm) arm_poses(z, Rw, pw);
        geom_poses(z, bs0, &Rw, &pw, R0, p0, false);
        if (n_armg) {
            std::vector<Mat3> Rw1, R1;
            std::vector<Vec3> pw1, p1;
            arm_poses(z1f, Rw1, pw1);
            geom_poses(z1f, bs0, &Rw1, &pw1, R1, p1, true);
            for (int j = n_static; j < n_static + n_armg; ++j) {
                double tr = 0.0;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) tr += R0[j](a, b) * R1[j](a, b);
                double ang = std::acos(clip(0.5 * (tr - 1.0), -1.0, 1.0));
                disp[j] = norm3(p1[j] - p0[j]) + ang * geoms[j].bound;
            }
        }
        for (int k = 0; k < nbod; ++k) {
            int s0 = nA + 6 * k;
            double dk = 0.0;
            if (b_gn[k] > 0) {
                double ext = -INF;
                for (int64_t q = 0; q < b_gn[k]; ++q) {
                    const Geom& g = geoms[b_g0[k] + q];
                    ext = std::max(ext, norm3(g.p - b_com[k]) + g.bound);
                }
                Vec3 vl(vf[s0], vf[s0 + 1], vf[s0 + 2]), vw(vf[s0 + 3], vf[s0 + 4], vf[s0 + 5]);
                dk = h * (norm3(vl) + norm3(vw) * ext);
            }
            for (int64_t q = 0; q < b_gn[k]; ++q) disp[b_g0[k] + q] = dk;
        }
        detect(R0, p0, check, disp.data(), 0.0, coherent, cands);
        if (coherent)
            for (int64_t ip : check)
                if (eligible[ip])
                    for (int k = 0; k < nA; ++k) zref(ip, k) = z[k];
    }
    cand_pairs_.clear();
    for (auto& c : cands) cand_pairs_.push_back(c.ip);
    std::sort(cand_pairs_.begin(), cand_pairs_.end());
    cand_pairs_.erase(std::unique(cand_pairs_.begin(), cand_pairs_.end()), cand_pairs_.end());

    // ---- rows of the one-step problem
    struct Info {
        bool contact;
        int64_t ip, coord, side;
        Contact ct;
        Mat3 D;
        double e, un0, off, comp, g0;
        Vec3 lp;
        bool mj;
        int size;
        double mu;
    };
    std::vector<Info> info;
    std::vector<Eigen::Matrix<double, 1, Eigen::Dynamic>> rows;
    RowMat Jr3(3, N);
    for (auto& cd : cands) {
        int64_t ip = cd.ip;
        const Contact& ct = cd.ct;
        Vec3 t1, t2;
        tangent_basis(ct.n, t1, t2);
        Mat3 D;
        D.row(0) = ct.n.transpose();
        D.row(1) = t1.transpose();
        D.row(2) = t2.transpose();
        Jr3.setZero();
        // Jr = rows(B) - rows(A): the A side is subtracted from the B side's rows
        RowMat JB = RowMat::Zero(3, N), JA = RowMat::Zero(3, N);
        point_rows(pair_kind_b[ip], pair_owner_b[ip], ct.p, Rw, pw, bs0, D, 3, JB, 1.0, 0);
        point_rows(pair_kind_a[ip], pair_owner_a[ip], ct.p, Rw, pw, bs0, D, 3, JA, 1.0, 0);
        Jr3 = JB - JA;
        bool any = false;
        for (int i = 0; i < 3 && !any; ++i)
            for (int j = 0; j < N; ++j)
                if (Jr3(i, j) != 0.0) {
                    any = true;
                    break;
                }
        if (!any) continue;
        double unf = 0.0, un0 = 0.0;
        for (int j = 0; j < N; ++j) unf += Jr3(0, j) * vf[j];
        double mu = pmu[ip], e = pe[ip], kc = pk[ip];
        bool mj = ct.g + h * unf <= 0.0;
        for (int j = 0; j < N; ++j) un0 += Jr3(0, j) * v0[j];
        double off;
        if (kc >= 0.0) {
            e = 0.0;
            off = ct.g / h;
        } else {
            off = mj ? e * std::min(un0, 0.0) : std::max(ct.g, 0.0) / h;
        }
        for (int r = 0; r < 3; ++r) rows.push_back(Jr3.row(r));
        Info inf;
        inf.contact = true;
        inf.ip = ip;
        inf.coord = inf.side = 0;
        inf.ct = ct;
        inf.D = D;
        inf.e = mj ? e : 0.0;
        inf.un0 = un0;
        inf.lp = local_point(ip, ct.p, Rw, pw, bs0);
        inf.off = off;
        inf.mj = mj;
        inf.comp = kc >= 0.0 ? 1.0 / (h * h * kc) : 0.0;
        inf.size = 3;
        inf.mu = mu;
        inf.g0 = ct.g;
        info.push_back(inf);
    }
    if (has_limits && has_arm) {
        for (int i = 0; i < nA; ++i) {
            for (int sd = 0; sd < 2; ++sd) {
                int64_t side = sd == 0 ? -1 : 1;
                double g0 = sd == 0 ? z[i] - lim_lo[i] : lim_hi[i] - z[i];
                double sg = sd == 0 ? 1.0 : -1.0;
                if (!std::isfinite(g0) || g0 > limit_margin) continue;
                bool mj = g0 + h * sg * zd1f[i] <= 0.0;
                Eigen::Matrix<double, 1, Eigen::Dynamic> row = Eigen::Matrix<double, 1, Eigen::Dynamic>::Zero(N);
                row[i] = sg;
                rows.push_back(row);
                Info inf;
                inf.contact = false;
                inf.ip = -1;
                inf.coord = i;
                inf.side = side;
                inf.g0 = g0;
                inf.e = 0.0;
                inf.un0 = sg * zd[i];
                inf.off = mj ? 0.0 : std::max(g0, 0.0) / h;
                inf.mj = mj;
                inf.comp = 0.0;
                inf.size = 1;
                inf.mu = 0.0;
                info.push_back(inf);
            }
        }
    }
    pend_.clear();
    pend_l_.clear();
    if (rows.empty()) {
        res.active = false;
        res.z1 = z1f;
        res.zd1 = zd1f;
        for (int k = 0; k < nbod; ++k) res.bodies.push_back(integrate(k, bs0[k], vf, h));
        res.impulse_gen = Vec::Zero(nA);
        return res;
    }
    const int m = static_cast<int>(rows.size());
    RowMat J(m, N);
    for (int i = 0; i < m; ++i) J.row(i) = rows[i];
    // ---- Delassus operator G = J W^-1 J^T (blockwise W)
    RowMat X = RowMat::Zero(N, m);
    if (has_arm) {
        RowMat JaT = J.leftCols(nA).transpose();
        bool any = false;
        for (int i = 0; i < JaT.rows() && !any; ++i)
            for (int j = 0; j < m; ++j)
                if (JaT(i, j) != 0.0) {
                    any = true;
                    break;
                }
        if (any) solve_arm(W, W_sym, JaT, X);
    }
    for (int k = 0; k < nbod; ++k) {
        int s = nA + 6 * k;
        bool any = false;
        for (int i = 0; i < m && !any; ++i)
            for (int j = 0; j < 6; ++j)
                if (J(i, s + j) != 0.0) {
                    any = true;
                    break;
                }
        if (!any) continue;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < 3; ++j) X(s + j, i) = J(i, s + j) / b_mass[k];
            for (int a = 0; a < 3; ++a) X(s + 3 + a, i) = Minv[k](a, 0) * J(i, s + 3) + Minv[k](a, 1) * J(i, s + 4) + Minv[k](a, 2) * J(i, s + 5);
        }
    }
    RowMat G(m, m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int k = 0; k < N; ++k) s += J(i, k) * X(k, j);
            G(i, j) = s;
        }
    Vec c(m);
    for (int i = 0; i < m; ++i) {
        double s = 0.0;
        for (int k = 0; k < N; ++k) s += J(i, k) * vf[k];
        c[i] = s;
    }
    IVec bstart, bsize;
    Vec mus(info.size());
    {
        int64_t r = 0;
        for (size_t q = 0; q < info.size(); ++q) {
            G(r, r) += info[q].comp;
            c[r] += info[q].off;
            bstart.push_back(r);
            bsize.push_back(info[q].size);
            mus[q] = info[q].mu;
            r += info[q].size;
        }
    }
    // ---- warm start (RigidWorld._warm)
    Vec Pv = Vec::Zero(m);
    if (warm_start && !(warm_.empty() && warm_l_.empty())) {
        for (size_t q = 0; q < info.size(); ++q) {
            int64_t i0 = bstart[q];
            const Info& inf = info[q];
            if (!inf.contact) {
                auto it = warm_l_.find({inf.coord, inf.side});
                Pv[i0] = (it == warm_l_.end() ? 0.0 : it->second) * h;
                continue;
            }
            auto it = warm_.find(inf.ip);
            if (it == warm_.end() || it->second.empty()) continue;
            const Vec3* best = nullptr;
            double dbest = warm_radius;
            for (auto& wc : it->second) {
                double d = norm3(wc.xl - inf.lp);
                if (d < dbest) {
                    best = &wc.F;
                    dbest = d;
                }
            }
            if (best != nullptr) {
                Vec3 Pk = mv(inf.D, *best);
                Pk = Vec3(Pk[0] * h, Pk[1] * h, Pk[2] * h);
                Pk[0] = std::max(Pk[0], 0.0);
                if (!warm_tangent) {
                    Pk[1] = 0.0;
                    Pk[2] = 0.0;
                }
                Pv[i0] = Pk[0];
                Pv[i0 + 1] = Pk[1];
                Pv[i0 + 2] = Pk[2];
            }
        }
    }
    std::vector<double> hist(max_iter, 0.0), vhist(max_iter, 0.0);
    Vec P_ws = Pv;
    int it = pgs(G, c, bstart, bsize, mus, Pv, max_iter, tol, local_iter, hist.data(), vtol, vhist.data());
    double vres = velocity_residual(G, c, bstart, bsize, mus, Pv);
    int n_newton = 0;
    if (vres > vtol) {
        int nn = 0;
        double vn = 0.0;
        Vec Pn = newton_ac(G, c, bstart, bsize, mus, Pv, vtol, newton_iter, nn, vn);
        n_newton = nn;
        if (vn < vres) {
            Pv = Pn;
            vres = vn;
        }
        if (vres > vtol && max_iter_fallback > max_iter) {
            Vec P2 = Pv;
            std::vector<double> h2(max_iter_fallback, 0.0), v2(max_iter_fallback, 0.0);
            it += pgs(G, c, bstart, bsize, mus, P2, max_iter_fallback, tol, local_iter, h2.data(), vtol, v2.data());
            double r2 = velocity_residual(G, c, bstart, bsize, mus, P2);
            if (r2 > vtol) {
                int n2 = 0;
                double r3 = 0.0;
                Vec P3 = newton_ac(G, c, bstart, bsize, mus, P2, vtol, newton_iter, n2, r3);
                n_newton += n2;
                if (r3 < r2) {
                    P2 = P3;
                    r2 = r3;
                }
            }
            if (r2 < vres) {
                Pv = P2;
                vres = r2;
            }
            res.fallback = true;
        }
    }
    res.active = true;
    res.G = G;
    res.c = c;
    res.mus = mus;
    res.bstart = bstart;
    res.bsize = bsize;
    res.P_ws = P_ws;
    bool anyP = false;
    for (int i = 0; i < m; ++i)
        if (Pv[i] != 0.0) {
            anyP = true;
            break;
        }
    if (!anyP) {   // no impulse: the free step, unchanged
        res.impulse = false;
        res.z1 = z1f;
        res.zd1 = zd1f;
        for (int k = 0; k < nbod; ++k) res.bodies.push_back(integrate(k, bs0[k], vf, h));
        res.impulse_gen = Vec::Zero(nA);
        res.n_active = static_cast<int>(info.size());
        res.iterations = it;
        if (project) project_step(res, h, W, W_sym);
        return res;
    }
    res.impulse = true;
    Vec v1(N), u1(m);
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int j = 0; j < m; ++j) s += X(i, j) * Pv[j];
        v1[i] = vf[i] + s;
    }
    for (int i = 0; i < m; ++i) {
        double s = 0.0;
        for (int j = 0; j < m; ++j) s += G(i, j) * Pv[j];
        u1[i] = s + c[i];
    }
    res.n_active = static_cast<int>(info.size());
    res.iterations = it;
    int nh = std::min(it, max_iter);
    res.hist.assign(hist.begin(), hist.begin() + nh);
    res.vhist.assign(vhist.begin(), vhist.begin() + nh);
    res.residual = vres;
    res.newton = n_newton;
    for (size_t q = 0; q < info.size(); ++q) u1[bstart[q]] -= info[q].off + info[q].comp * Pv[bstart[q]];
    res.impulse_gen = Vec::Zero(nA);
    for (int a = 0; a < nA; ++a) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) s += J(i, a) * Pv[i];
        res.impulse_gen[a] = s;
    }
    if (has_arm) {
        res.zd1 = v1.head(nA);
        res.z1 = Vec(nA);
        for (int a = 0; a < nA; ++a) res.z1[a] = z[a] + h * res.zd1[a];
    }
    for (int k = 0; k < nbod; ++k) res.bodies.push_back(integrate(k, bs0[k], v1, h));
    for (size_t q = 0; q < info.size(); ++q) {
        int64_t i0 = bstart[q];
        const Info& inf = info[q];
        if (inf.contact) {
            Vec3 Pk(Pv[i0], Pv[i0 + 1], Pv[i0 + 2]);
            res.contacts.push_back({inf.ip, inf.ct.p, inf.ct.n, inf.ct.g, Pk, Vec3(u1[i0], u1[i0 + 1], u1[i0 + 2]), inf.un0, inf.e, inf.mu, inf.mj, inf.D.row(1).transpose(), inf.D.row(2).transpose()});
            Vec3 F = mtv(inf.D, Pk);
            pend_[inf.ip].push_back({inf.lp, Vec3(F[0] / h, F[1] / h, F[2] / h)});
        } else {
            res.limits.push_back({inf.coord, inf.side, inf.g0, Pv[i0], u1[i0], inf.mj});
            pend_l_[{inf.coord, inf.side}] = Pv[i0] / h;
        }
    }
    res.warm_nonempty = !(pend_.empty() && pend_l_.empty());
    if (project) project_step(res, h, W, W_sym);
    return res;
}

void World::project_step(StepOut& res, double h, const RowMat& W, bool W_sym) {
    (void)h;
    const int nA = n_arm;
    const int nbod = static_cast<int>(b_mass.size());
    const int N = nA + 6 * nbod;
    IVec rigid;
    for (int64_t ip : cand_pairs_)
        if (pk[ip] < 0.0) rigid.push_back(ip);
    if (rigid.empty() && !(has_limits && has_arm)) return;
    std::vector<Mat3> Rw, R1;
    std::vector<Vec3> pw, p1;
    if (has_arm) arm_poses(res.z1, Rw, pw);
    geom_poses(res.z1, res.bodies, &Rw, &pw, R1, p1, false);
    std::vector<Cand> cands;
    detect(R1, p1, rigid, nullptr, margin0, false, cands);
    std::vector<Eigen::Matrix<double, 1, Eigen::Dynamic>> rows;
    std::vector<double> gaps;
    for (auto& cd : cands) {
        Mat3 Dn = Mat3::Zero();
        Dn.row(0) = cd.ct.n.transpose();
        RowMat JB = RowMat::Zero(1, N), JA = RowMat::Zero(1, N);
        point_rows(pair_kind_b[cd.ip], pair_owner_b[cd.ip], cd.ct.p, Rw, pw, res.bodies, Dn, 1, JB, 1.0, 0);
        point_rows(pair_kind_a[cd.ip], pair_owner_a[cd.ip], cd.ct.p, Rw, pw, res.bodies, Dn, 1, JA, 1.0, 0);
        RowMat Jr = JB - JA;
        bool any = false;
        for (int j = 0; j < N; ++j)
            if (Jr(0, j) != 0.0) {
                any = true;
                break;
            }
        if (any) {
            rows.push_back(Jr.row(0));
            gaps.push_back(cd.ct.g);
        }
    }
    if (has_limits && has_arm) {
        for (int i = 0; i < nA; ++i)
            for (int sd = 0; sd < 2; ++sd) {
                double g = sd == 0 ? res.z1[i] - lim_lo[i] : lim_hi[i] - res.z1[i];
                double sg = sd == 0 ? 1.0 : -1.0;
                if (std::isfinite(g) && g < limit_margin) {
                    Eigen::Matrix<double, 1, Eigen::Dynamic> row = Eigen::Matrix<double, 1, Eigen::Dynamic>::Zero(N);
                    row[i] = sg;
                    rows.push_back(row);
                    gaps.push_back(g);
                }
            }
    }
    double mn = 0.0;
    for (double g : gaps) mn = std::min(mn, g);
    double pen = std::max(0.0, -mn);
    res.proj_before = res.proj_after = pen;
    if (pen <= proj_tol) return;
    const int m = static_cast<int>(rows.size());
    RowMat J(m, N);
    for (int i = 0; i < m; ++i) J.row(i) = rows[i];
    RowMat X = RowMat::Zero(N, m);
    if (has_arm) {
        bool any = false;
        for (int i = 0; i < m && !any; ++i)
            for (int j = 0; j < nA; ++j)
                if (J(i, j) != 0.0) {
                    any = true;
                    break;
                }
        if (any) {
            RowMat JaT = J.leftCols(nA).transpose();
            solve_arm(W, W_sym, JaT, X);
        }
    }
    for (int k = 0; k < nbod; ++k) {
        int s = nA + 6 * k;
        bool any = false;
        for (int i = 0; i < m && !any; ++i)
            for (int j = 0; j < 6; ++j)
                if (J(i, s + j) != 0.0) {
                    any = true;
                    break;
                }
        if (!any) continue;
        const Mat3& Rk = res.bodies[k].R;
        Mat3 Iinv = inv3(mmt(mm(Rk, b_I[k]), Rk));
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < 3; ++j) X(s + j, i) = J(i, s + j) / b_mass[k];
            for (int a = 0; a < 3; ++a) X(s + 3 + a, i) = Iinv(a, 0) * J(i, s + 3) + Iinv(a, 1) * J(i, s + 4) + Iinv(a, 2) * J(i, s + 5);
        }
    }
    RowMat Gn(m, m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int k = 0; k < N; ++k) s += J(i, k) * X(k, j);
            Gn(i, j) = s;
        }
    Vec g(m), muv = Vec::Zero(m), mus0 = Vec::Zero(m);
    for (int i = 0; i < m; ++i) g[i] = gaps[i];
    IVec bs(m), bz(m, 1);
    for (int i = 0; i < m; ++i) bs[i] = i;
    std::vector<double> hist(max_iter, 0.0);
    pgs(Gn, g, bs, bz, mus0, muv, max_iter, tol, 1, hist.data(), -1.0, nullptr);
    Vec dq(N);
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int j = 0; j < m; ++j) s += X(i, j) * muv[j];
        dq[i] = s;
    }
    if (has_arm)
        for (int a = 0; a < nA; ++a) res.z1[a] = res.z1[a] + dq[a];
    for (int k = 0; k < nbod; ++k) {
        int s = nA + 6 * k;
        BodyState& b = res.bodies[k];
        Mat3 R1k = mm(expm_so3(Vec3(dq[s + 3], dq[s + 4], dq[s + 5])), b.R);
        b.R = orthonormalize(R1k);
        b.x = b.x + Vec3(dq[s], dq[s + 1], dq[s + 2]);
    }
    std::vector<Mat3> Rw2, R2;
    std::vector<Vec3> pw2, p2;
    if (has_arm) arm_poses(res.z1, Rw2, pw2);
    geom_poses(res.z1, res.bodies, &Rw2, &pw2, R2, p2, false);
    std::vector<Cand> c2;
    detect(R2, p2, rigid, nullptr, 0.0, false, c2);
    double mn2 = 0.0;
    for (auto& cd : c2) mn2 = std::min(mn2, cd.ct.g);
    if (has_limits && has_arm) {
        for (int i = 0; i < nA; ++i) {
            double v = res.z1[i] - lim_lo[i];
            if (std::isfinite(v)) mn2 = std::min(mn2, v);
        }
        for (int i = 0; i < nA; ++i) {
            double v = lim_hi[i] - res.z1[i];
            if (std::isfinite(v)) mn2 = std::min(mn2, v);
        }
    }
    res.proj_after = std::max(0.0, -mn2);
}

void World::commit_warm() {
    warm_.swap(pend_);
    warm_l_.swap(pend_l_);
    pend_.clear();
    pend_l_.clear();
}

}  // namespace rbn
