// MuJoCo's cloth step in C++ (see mj.hpp and src/cloth/mj_reference.py).
#include "mj.hpp"
#include "ccd.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace mjc {

namespace {

constexpr double mjMINVAL = 1e-15;
constexpr double mjMAXIMP = 0.9999;
constexpr double mjMINIMP = 0.0001;
constexpr int MJ_EDGES[3][2] = {{1, 2}, {2, 0}, {0, 1}};

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

Mat3 make_frame(const Vec3& normal) {
    Vec3 a = normal.normalized();
    Vec3 y(0, 0, 0);
    if (a[1] < 0.5 && a[1] > -0.5) y[1] = 1.0; else y[2] = 1.0;
    y -= a * a.dot(y);
    y.normalize();
    Vec3 z = a.cross(y);
    Mat3 F;
    F.row(0) = a;
    F.row(1) = y;
    F.row(2) = z;
    return F;
}

Vec3 tri_weights(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 ab = b - a, ac = c - a, ap = p - a, bp = p - b, cp = p - c;
    double d1 = ab.dot(ap), d2 = ac.dot(ap), d3 = ab.dot(bp), d4 = ac.dot(bp), d5 = ab.dot(cp), d6 = ac.dot(cp);
    if (d1 <= 0 && d2 <= 0) return Vec3(1, 0, 0);
    if (d3 >= 0 && d4 <= d3) return Vec3(0, 1, 0);
    if (d6 >= 0 && d5 <= d6) return Vec3(0, 0, 1);
    double va = d3 * d6 - d5 * d4, vb = d5 * d2 - d1 * d6, vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { double v = d1 / (d1 - d3); return Vec3(1 - v, v, 0); }
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { double w = d2 / (d2 - d6); return Vec3(1 - w, 0, w); }
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) { double w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return Vec3(0, 1 - w, w); }
    double den = 1.0 / (va + vb + vc), v = vb * den, w = vc * den;
    return Vec3(1 - v - w, v, w);
}

struct Pre { double dist; Vec3 pos, nrm; };

void sphere_triangle(std::vector<Pre>& out, double margin, const Vec3& s, double rs, const Vec3& t1, const Vec3& t2, const Vec3& t3,
                     double rt) {
    Vec3 w = tri_weights(s, t1, t2, t3);
    Vec3 X = w[0] * t1 + w[1] * t2 + w[2] * t3;
    Vec3 nrm = X - s;
    double dst = nrm.norm();
    if (dst > margin + rs + rt) return;
    if (dst > mjMINVAL) nrm /= dst;
    double dist = dst - rs - rt;
    out.push_back({dist, s + nrm * (rs + dist / 2), nrm});
}

void box_triangle(std::vector<Pre>& out, double margin, const Vec3& pos, const Mat3& mat, const Vec3& size, const Vec3* T, double rt) {
    for (int i = 0; i < 3; ++i) {
        Vec3 local = mat.transpose() * (T[i] - pos);
        int ax = 0;
        double maxval = std::abs(local[0]) - size[0];
        for (int j = 1; j < 3; ++j) {
            double val = std::abs(local[j]) - size[j];
            if (val > maxval) { maxval = val; ax = j; }
        }
        if (maxval - rt > margin) continue;
        bool inside = true;
        for (int j = 0; j < 3; ++j)
            if (std::abs(local[j]) > size[j] + margin + rt) { inside = false; break; }
        if (!inside) continue;
        Vec3 nl = Vec3::Zero();
        nl[ax] = local[ax] > 0 ? 1.0 : -1.0;
        Vec3 n = mat * nl;
        double dist = maxval - rt;
        out.push_back({dist, T[i] - n * (rt + dist * 0.5), n});
    }
    for (int i = 0; i < 8; ++i) {
        Vec3 vec((i & 1) ? size[0] : -size[0], (i & 2) ? size[1] : -size[1], (i & 4) ? size[2] : -size[2]);
        sphere_triangle(out, margin, mat * vec + pos, 0.0, T[0], T[1], T[2], rt);
    }
}

void capsule_triangle(std::vector<Pre>& out, double margin, const Vec3& pos, const Mat3& mat, const Vec3& size, const Vec3* T, double rt) {
    double radius = size[0], len = size[1];
    Vec3 axis = mat.col(2);
    Vec3 p1 = pos - axis * len, p2 = pos + axis * len;
    sphere_triangle(out, margin, p1, radius, T[0], T[1], T[2], rt);
    sphere_triangle(out, margin, p2, radius, T[0], T[1], T[2], rt);
    Vec3 ab = p2 - p1;
    for (int i = 0; i < 3; ++i) {
        double t = (T[i] - p1).dot(ab) / (4 * len * len);
        if (t <= mjMINVAL || t >= 1 - mjMINVAL) continue;
        Vec3 closest = p1 + ab * t;
        Vec3 vec = T[i] - closest;
        double dist = vec.norm();
        if (dist > radius + rt + margin) continue;
        vec /= dist;
        out.push_back({dist - radius - rt, 0.5 * (closest + T[i] + vec * (radius - rt)), vec});
    }
}

void cylinder_triangle(std::vector<Pre>& out, double margin, const Vec3& pos, const Mat3& mat, const Vec3& size, const Vec3* T, double rt) {
    const double R = size[0], hh = size[1];
    for (int i = 0; i < 3; ++i) {
        Vec3 local = mat.transpose() * (T[i] - pos);
        double r = std::hypot(local[0], local[1]);
        double side = r - R, cap = std::abs(local[2]) - hh;
        double maxval = std::max(side, cap);
        if (maxval - rt > margin || r > R + margin + rt || std::abs(local[2]) > hh + margin + rt) continue;
        Vec3 nl = (cap >= side || r <= mjMINVAL) ? Vec3(0, 0, local[2] > 0 ? 1.0 : -1.0) : Vec3(local[0] / r, local[1] / r, 0.0);
        Vec3 n = mat * nl;
        double dist = maxval - rt;
        out.push_back({dist, T[i] - n * (rt + dist * 0.5), n});
    }
}

void seg_seg(const Vec3& p1, const Vec3& q1, const Vec3& p2, const Vec3& q2, Vec3& c1, Vec3& c2) {
    Vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    double a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r), c = d1.dot(r), b = d1.dot(d2);
    double den = a * e - b * b;
    double s = den > 1e-30 * a * e ? std::min(std::max((b * f - c * e) / den, 0.0), 1.0) : 0.0;
    double t = (b * s + f) / e;
    if (t < 0.0) { t = 0.0; s = std::min(std::max(-c / a, 0.0), 1.0); }
    else if (t > 1.0) { t = 1.0; s = std::min(std::max((b - c) / a, 0.0), 1.0); }
    c1 = p1 + s * d1;
    c2 = p2 + t * d2;
}

bool seg_tri_intersect(const Vec3& p, const Vec3& q, const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 n = (b - a).cross(c - a);
    double dp = (p - a).dot(n), dq = (q - a).dot(n);
    if (dp * dq > 0 || dp == dq) return false;
    double t = dp / (dp - dq);
    Vec3 x = p + t * (q - p);
    Vec3 w = tri_weights(x, a, b, c);
    return (w[0] * a + w[1] * b + w[2] * c - x).norm() <= 1e-14 * std::max(1.0, n.norm());
}

// exact pre-filter: true if a separating axis (the two normals, the in-plane normals of the six edges) shows a gap larger than
// gap between the two triangles (then their distance is larger than gap and they cannot be in contact)
bool tri_tri_separated(const Vec3* A, const Vec3* B, double gap) {
    Vec3 nA = (A[1] - A[0]).cross(A[2] - A[0]), nB = (B[1] - B[0]).cross(B[2] - B[0]);
    Vec3 axes[8];
    int na = 0;
    axes[na++] = nA;
    axes[na++] = nB;
    for (int i = 0; i < 3; ++i) axes[na++] = nA.cross(A[(i + 1) % 3] - A[i]);
    for (int i = 0; i < 3; ++i) axes[na++] = nB.cross(B[(i + 1) % 3] - B[i]);
    for (int k = 0; k < na; ++k) {
        double L = axes[k].norm();
        if (L < 1e-300) continue;
        Vec3 a = axes[k] / L;
        double p0 = A[0].dot(a), p1 = A[1].dot(a), p2 = A[2].dot(a), q0 = B[0].dot(a), q1 = B[1].dot(a), q2 = B[2].dot(a);
        double amin = std::min({p0, p1, p2}), amax = std::max({p0, p1, p2}), bmin = std::min({q0, q1, q2}), bmax = std::max({q0, q1, q2});
        if (bmin - amax > gap || amin - bmax > gap) return true;
    }
    return false;
}

// closest points of two triangle cores; returns whether they intersect
bool tri_tri(const Vec3* A, const Vec3* B, Vec3& c1, Vec3& c2) {
    double best = std::numeric_limits<double>::infinity();
    for (int s = 0; s < 2; ++s) {
        const Vec3* P = s ? B : A;
        const Vec3* Q = s ? A : B;
        for (int k = 0; k < 3; ++k) {
            Vec3 w = tri_weights(P[k], Q[0], Q[1], Q[2]);
            Vec3 y = w[0] * Q[0] + w[1] * Q[1] + w[2] * Q[2];
            double d = (y - P[k]).norm();
            if (d < best) {
                best = d;
                if (s) { c1 = y; c2 = P[k]; } else { c1 = P[k]; c2 = y; }
            }
        }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Vec3 a, b;
            seg_seg(A[i], A[(i + 1) % 3], B[j], B[(j + 1) % 3], a, b);
            double d = (b - a).norm();
            if (d < best) { best = d; c1 = a; c2 = b; }
        }
    if (best >= 1e-12) return false;
    for (int i = 0; i < 3; ++i)
        if (seg_tri_intersect(A[i], A[(i + 1) % 3], B[0], B[1], B[2]) || seg_tri_intersect(B[i], B[(i + 1) % 3], A[0], A[1], A[2]))
            return true;
    return false;
}

void tri_tri_penetration(const Vec3* A, const Vec3* B, double& depth, Vec3& nrm, Vec3& pos) {
    std::vector<Vec3> axes;
    axes.push_back((A[1] - A[0]).cross(A[2] - A[0]));
    axes.push_back((B[1] - B[0]).cross(B[2] - B[0]));
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) axes.push_back((A[(i + 1) % 3] - A[i]).cross(B[(j + 1) % 3] - B[j]));
    depth = std::numeric_limits<double>::infinity();
    for (Vec3 a : axes) {
        double na = a.norm();
        if (na < 1e-14) continue;
        a /= na;
        double p1min = 1e300, p1max = -1e300, p2min = 1e300, p2max = -1e300;
        for (int k = 0; k < 3; ++k) {
            double u = A[k].dot(a), w = B[k].dot(a);
            p1min = std::min(p1min, u); p1max = std::max(p1max, u);
            p2min = std::min(p2min, w); p2max = std::max(p2max, w);
        }
        double o1 = p1max - p2min, o2 = p2max - p1min;
        if (o1 < depth) { depth = o1; nrm = a; }
        if (o2 < depth) { depth = o2; nrm = -a; }
    }
    pos = 0.5 * ((A[0] + A[1] + A[2]) / 3.0 + (B[0] + B[1] + B[2]) / 3.0);
}

void contact_param(const Spec& a, const Spec& b, int& condim, double* solref, double* solimp, double& fr) {
    if (a.priority != b.priority) {
        const Spec& s = a.priority > b.priority ? a : b;
        condim = s.condim;
        for (int i = 0; i < 2; ++i) solref[i] = s.solref[i];
        for (int i = 0; i < 5; ++i) solimp[i] = s.solimp[i];
        fr = s.friction;
        return;
    }
    condim = std::max(a.condim, b.condim);
    double mix;
    if (a.solmix >= mjMINVAL && b.solmix >= mjMINVAL) mix = a.solmix / (a.solmix + b.solmix);
    else if (a.solmix < mjMINVAL && b.solmix < mjMINVAL) mix = 0.5;
    else if (a.solmix < mjMINVAL) mix = 0.0;
    else mix = 1.0;
    if (a.solref[0] > 0 && b.solref[0] > 0)
        for (int i = 0; i < 2; ++i) solref[i] = mix * a.solref[i] + (1 - mix) * b.solref[i];
    else
        for (int i = 0; i < 2; ++i) solref[i] = std::min(a.solref[i], b.solref[i]);
    for (int i = 0; i < 5; ++i) solimp[i] = mix * a.solimp[i] + (1 - mix) * b.solimp[i];
    fr = std::max(a.friction, b.friction);
}

double impedance(const double* s, double pos, double margin) {
    if (s[0] == s[1] || s[2] <= mjMINVAL) return 0.5 * (s[0] + s[1]);
    double x = std::abs((pos - margin) / s[2]);
    if (x >= 1 || x <= 0) return x >= 1 ? s[1] : s[0];
    double y;
    if (s[4] == 1) y = x;
    else if (x <= s[3]) y = std::pow(x, s[4]) / std::pow(s[3], s[4] - 1);
    else y = 1 - std::pow(1 - x, s[4]) / std::pow(1 - s[3], s[4] - 1);
    return s[0] + y * (s[1] - s[0]);
}

// mju_cholFactor (engine_util_solve.c) of a 3 x 3 cone Hessian with mindiag mjMINVAL: lower factor, deficient pivots set to
// sqrt(mjMINVAL) with their column cleared (the cone Hessian of a middle-zone contact is only positive semi-definite)
Mat3 chol3(const Mat3& H) {
    Mat3 L = Mat3::Zero();
    for (int j = 0; j < 3; ++j) {
        double tmp = H(j, j);
        for (int k = 0; k < j; ++k) tmp -= L(j, k) * L(j, k);
        bool deficient = tmp < mjMINVAL;
        if (deficient) tmp = mjMINVAL;
        L(j, j) = std::sqrt(tmp);
        if (deficient) continue;
        for (int i = j + 1; i < 3; ++i) {
            double s = H(i, j);
            for (int k = 0; k < j; ++k) s -= L(i, k) * L(j, k);
            L(i, j) = s / L(j, j);
        }
    }
    return L;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ setup
Engine::Engine(const std::vector<Vec3>& X, const std::vector<std::array<int, 3>>& tris, const std::vector<double>& mass,
               const std::vector<double>& K, const std::vector<int>& Qp, const std::vector<int>& Qi, const std::vector<double>& Qd,
               double radius_, const Spec& flex_, const Options& opt_, const std::vector<int>& pinned,
               const std::vector<double>& arm_inertia_diag)
    : x(X), v(X.size(), Vec3::Zero()), opt(opt_), flex(flex_), radius(radius_), n((int)X.size()), tris_(tris), m_(mass), K_(K) {
    const int T = (int)tris_.size();
    if ((int)K_.size() != 9 * T) throw std::invalid_argument("metric: expected T*9 numbers");
    L2_.resize(3 * T);
    for (int t = 0; t < T; ++t)
        for (int e = 0; e < 3; ++e) L2_[3 * t + e] = (X[tris_[t][MJ_EDGES[e][0]]] - X[tris_[t][MJ_EDGES[e][1]]]).squaredNorm();
    Q_.resize(n, n);
    {
        std::vector<Eigen::Triplet<double>> tr;
        for (int c = 0; c < n; ++c)
            for (int k = Qp[c]; k < Qp[c + 1]; ++k) tr.emplace_back(Qi[k], c, Qd[k]);
        Q_.setFromTriplets(tr.begin(), tr.end());   // Q is symmetric: CSR and CSC coincide
        Q_.makeCompressed();
    }
    free_.assign(n, 1);
    for (int i : pinned) free_[i] = 0;
    vert_tris_.assign(n, {});
    for (int t = 0; t < T; ++t)
        for (int a = 0; a < 3; ++a) vert_tris_[tris_[t][a]].push_back(t);
    double s = 0;
    int cnt = 0;
    for (int i = 0; i < n; ++i)
        if (free_[i]) { s += 3 * m_[i]; cnt += 3; }
    for (double d : arm_inertia_diag) { s += d; ++cnt; }
    meaninertia = s / std::max(1, cnt);
    rows_.assign(n, {});
    for (int i = 0; i < n; ++i) rows_[i].push_back(i);
    for (auto& t : tris_)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) rows_[t[b]].push_back(t[a]);
    for (int c = 0; c < n; ++c)
        for (SpMat::InnerIterator it(Q_, c); it; ++it) rows_[c].push_back((int)it.row());
    for (auto& r : rows_) { std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end()); }
    base_rows_ = rows_;
    for (auto& r : rows_) base_blocks_ += (long long)r.size();
    dirty_ = true;
}

int Engine::block_rank(int i, int j) {
    auto it = rank_.find((long long)i * n + j);
    if (it != rank_.end()) return it->second;
    missing_.emplace_back(i, j);
    return -1;
}

void Engine::rebuild_pattern() {
    for (auto& p : missing_) { rows_[p.second].push_back(p.first); rows_[p.first].push_back(p.second); }
    missing_.clear();
    for (auto& r : rows_) { std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end()); }
    rank_.clear();
    long long nnz = 0;
    for (int j = 0; j < n; ++j) {
        for (int k = 0; k < (int)rows_[j].size(); ++k) rank_[(long long)rows_[j][k] * n + j] = k;
        nnz += 9LL * rows_[j].size();
    }
    H_.resize(3 * n, 3 * n);
    H_.resizeNonZeros(nnz);
    int* op = H_.outerIndexPtr();
    int* ip = H_.innerIndexPtr();
    long long pos = 0;
    for (int j = 0; j < n; ++j)
        for (int c = 0; c < 3; ++c) {
            op[3 * j + c] = (int)pos;
            for (int i : rows_[j])
                for (int r = 0; r < 3; ++r) ip[pos++] = 3 * i + r;
        }
    op[3 * n] = (int)pos;
    std::fill(H_.valuePtr(), H_.valuePtr() + nnz, 0.0);
    // the outer index of column 3j+c starts at op[3j] + c * 3 |rows_[j]|: hv(j, rk) addresses (row 3i, col 3j) with stride
    tri_rank_.assign(9 * tris_.size(), 0);
    for (size_t t = 0; t < tris_.size(); ++t)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) tri_rank_[9 * t + 3 * a + b] = rank_.at((long long)tris_[t][a] * n + tris_[t][b]);
    q_rank_.clear();
    for (int c = 0; c < n; ++c)
        for (SpMat::InnerIterator it(Q_, c); it; ++it) q_rank_.push_back(rank_.at((long long)it.row() * n + c));
    llt_.set_threads(threads);
    llt_.set_ordering(opt.nested_dissection ? femn::SupernodalLLT::Ordering::NestedDissection : femn::SupernodalLLT::Ordering::AMD);
    llt_.analyze(H_, 3);
    dirty_ = false;
}

// block (row node i, col node j) entry (r, c): column 3j+c, offset rank*3 + r inside the column
#define HBLK(vals, j, rk, r, c) (vals)[H_.outerIndexPtr()[3 * (j) + (c)] + 3 * (rk) + (r)]

// ------------------------------------------------------------------------------------------------ energies (diagnostics)
double Engine::membrane_energy(const std::vector<Vec3>& xx) const {
    double W = 0;
    for (size_t t = 0; t < tris_.size(); ++t) {
        double s[3];
        for (int e = 0; e < 3; ++e) s[e] = (xx[tris_[t][MJ_EDGES[e][0]]] - xx[tris_[t][MJ_EDGES[e][1]]]).squaredNorm() - L2_[3 * t + e];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) W += 0.25 * s[a] * K_[9 * t + 3 * a + b] * s[b];
    }
    return W;
}

double Engine::bending_energy(const std::vector<Vec3>& xx) const {
    double W = 0;
    for (int c = 0; c < n; ++c)
        for (SpMat::InnerIterator it(Q_, c); it; ++it) W += 0.5 * it.value() * xx[it.row()].dot(xx[c]);
    return W;
}

// ------------------------------------------------------------------------------------------------ smooth dynamics
void Engine::smooth(double h, std::vector<double>& base, VecX& rhs) {
    const int T = (int)tris_.size();
    const long long nnz = H_.nonZeros();
    base.assign(nnz, 0.0);
    rhs.setZero(3 * n);
    // per-triangle membrane forces and metric blocks (parallel), scattered in triangle order (deterministic)
    std::vector<double> fb(9 * T), Hb(81 * T), Kv(9 * T);
    std::vector<double> dragD(T * 10, 0.0);    // per face: coefficient and normal (drag)
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int t = 0; t < T; ++t) {
        const auto& tr = tris_[t];
        Vec3 ev[3];
        double s[3], ten[3];
        for (int e = 0; e < 3; ++e) { ev[e] = x[tr[MJ_EDGES[e][0]]] - x[tr[MJ_EDGES[e][1]]]; s[e] = ev[e].squaredNorm() - L2_[3 * t + e]; }
        for (int e = 0; e < 3; ++e) { ten[e] = 0; for (int f = 0; f < 3; ++f) ten[e] += K_[9 * t + 3 * e + f] * s[f]; }
        Vec3 f[3] = {Vec3::Zero(), Vec3::Zero(), Vec3::Zero()};
        double sg[3][3] = {{0}};
        for (int e = 0; e < 3; ++e) {
            f[MJ_EDGES[e][0]] -= ten[e] * ev[e];
            f[MJ_EDGES[e][1]] += ten[e] * ev[e];
            sg[MJ_EDGES[e][0]][e] = 1.0;
            sg[MJ_EDGES[e][1]][e] = -1.0;
        }
        for (int a = 0; a < 3; ++a)
            for (int k = 0; k < 3; ++k) fb[9 * t + 3 * a + k] = f[a][k];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                Mat3 B = Mat3::Zero();
                double geo = 0;
                for (int e = 0; e < 3; ++e) {
                    if (!sg[a][e]) continue;
                    for (int g = 0; g < 3; ++g) {
                        if (!sg[b][g]) continue;
                        B += (2.0 * K_[9 * t + 3 * e + g] * sg[a][e] * sg[b][g]) * ev[e] * ev[g].transpose();
                    }
                    if (sg[b][e]) geo += std::max(ten[e], 0.0) * sg[a][e] * sg[b][e];
                }
                B.diagonal().array() += geo;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) Hb[81 * t + 27 * a + 9 * b + 3 * r + c] = B(r, c);
            }
        for (int a = 0; a < 3; ++a) {
            Vec3 kv = Vec3::Zero();
            for (int b = 0; b < 3; ++b) {
                Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> B(&Hb[81 * t + 27 * a + 9 * b]);
                kv += B * v[tr[b]];
            }
            for (int k = 0; k < 3; ++k) Kv[9 * t + 3 * a + k] = kv[k];
        }
        if (opt.drag) {
            Vec3 nn = (x[tr[1]] - x[tr[0]]).cross(x[tr[2]] - x[tr[0]]);
            double A = 0.5 * nn.norm();
            Vec3 nh = nn / (2 * A);
            Vec3 vb = (v[tr[0]] + v[tr[1]] + v[tr[2]]) / 3.0;
            double sv = vb.dot(nh);
            dragD[10 * t] = -0.5 * opt.rho_air * opt.Cd * A * sv * std::abs(sv);      // face force along nh
            dragD[10 * t + 1] = opt.rho_air * opt.Cd * A * std::abs(sv) / 9.0;       // D block coefficient
            for (int k = 0; k < 3; ++k) dragD[10 * t + 2 + k] = nh[k];
        }
    }
    // forces and K v
    VecX F = VecX::Zero(3 * n), KV = VecX::Zero(3 * n);
    for (int t = 0; t < T; ++t)
        for (int a = 0; a < 3; ++a)
            for (int k = 0; k < 3; ++k) {
                F[3 * tris_[t][a] + k] += fb[9 * t + 3 * a + k];
                KV[3 * tris_[t][a] + k] += Kv[9 * t + 3 * a + k];
            }
    for (int c = 0; c < n; ++c)
        for (SpMat::InnerIterator it(Q_, c); it; ++it)
            for (int k = 0; k < 3; ++k) {
                F[3 * it.row() + k] -= it.value() * x[c][k];
                KV[3 * it.row() + k] += it.value() * v[c][k];
            }
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) F[3 * i + k] += m_[i] * opt.gravity[k];
    if (opt.drag)
        for (int t = 0; t < T; ++t) {
            Vec3 nh(dragD[10 * t + 2], dragD[10 * t + 3], dragD[10 * t + 4]);
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < 3; ++k) F[3 * tris_[t][a] + k] += dragD[10 * t] * nh[k] / 3.0;
        }
    rhs = F - h * KV;
    // metric values: M + h D + h^2 K
    const double h2 = h * h;
    for (int t = 0; t < T; ++t) {
        const auto& tr = tris_[t];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                int i = tr[a], j = tr[b];
                if (!free_[i] || !free_[j]) continue;
                int rk = tri_rank_[9 * t + 3 * a + b];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) HBLK(base, j, rk, r, c) += h2 * Hb[81 * t + 27 * a + 9 * b + 3 * r + c];
                if (opt.drag) {
                    double cd = h * dragD[10 * t + 1];
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c) HBLK(base, j, rk, r, c) += cd * dragD[10 * t + 2 + r] * dragD[10 * t + 2 + c];
                }
            }
    }
    {
        int q = 0;
        for (int c = 0; c < n; ++c)
            for (SpMat::InnerIterator it(Q_, c); it; ++it, ++q) {
                int i = (int)it.row();
                if (!free_[i] || !free_[c]) continue;
                for (int k = 0; k < 3; ++k) HBLK(base, c, q_rank_[q], k, k) += h2 * it.value();
            }
    }
    for (int i = 0; i < n; ++i) {
        int rk = rank_.at((long long)i * n + i);
        for (int k = 0; k < 3; ++k) HBLK(base, i, rk, k, k) += free_[i] ? m_[i] : 1.0;
        if (!free_[i])
            for (int k = 0; k < 3; ++k) rhs[3 * i + k] = 0.0;
    }
}

// ------------------------------------------------------------------------------------------------ collision
void Engine::self_contacts(const std::vector<Vec3>& xx, std::vector<Contact>& out) const {
    const int T = (int)tris_.size();
    const double rt = radius;
    std::vector<Vec3> lo(T), hi(T);
    double ext = 0;
    for (int t = 0; t < T; ++t) {
        lo[t] = xx[tris_[t][0]].cwiseMin(xx[tris_[t][1]]).cwiseMin(xx[tris_[t][2]]);
        hi[t] = xx[tris_[t][0]].cwiseMax(xx[tris_[t][1]]).cwiseMax(xx[tris_[t][2]]);
        ext = std::max(ext, (hi[t] - lo[t]).maxCoeff());
    }
    double cell = std::max(ext + 2 * rt, 1e-9);
    std::unordered_map<long long, std::vector<int>> grid;
    auto key = [&](long long a, long long b, long long c) { return (a * 73856093LL) ^ (b * 19349663LL) ^ (c * 83492791LL); };
    std::vector<std::array<long long, 3>> kc(T);
    for (int t = 0; t < T; ++t) {
        Vec3 c = 0.5 * (lo[t] + hi[t]);
        kc[t] = {(long long)std::floor(c[0] / cell), (long long)std::floor(c[1] / cell), (long long)std::floor(c[2] / cell)};
        grid[key(kc[t][0], kc[t][1], kc[t][2])].push_back(t);
    }
    std::vector<std::vector<std::pair<int, int>>> cand(T);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
    for (int e1 = 0; e1 < T; ++e1) {
        const auto& a = tris_[e1];
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    auto it = grid.find(key(kc[e1][0] + dx, kc[e1][1] + dy, kc[e1][2] + dz));
                    if (it == grid.end()) continue;
                    for (int e2 : it->second) {
                        if (e2 <= e1) continue;
                        if (kc[e2][0] != kc[e1][0] + dx || kc[e2][1] != kc[e1][1] + dy || kc[e2][2] != kc[e1][2] + dz) continue;
                        if (((lo[e1].array() - rt) > (hi[e2].array() + rt)).any() || ((lo[e2].array() - rt) > (hi[e1].array() + rt)).any()) continue;
                        const auto& b = tris_[e2];
                        bool share = false;
                        for (int p = 0; p < 3 && !share; ++p)
                            for (int q = 0; q < 3; ++q)
                                if (a[p] == b[q]) { share = true; break; }
                        if (share) continue;
                        cand[e1].emplace_back(e1, e2);
                    }
                }
        std::sort(cand[e1].begin(), cand[e1].end());
    }
    std::vector<std::pair<int, int>> pairs;
    for (auto& c : cand) pairs.insert(pairs.end(), c.begin(), c.end());
    int condim;
    double solref[2], solimp[5], fr;
    contact_param(flex, flex, condim, solref, solimp, fr);
    std::vector<char> hit(pairs.size(), 0);
    std::vector<Contact> res(pairs.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
    for (int k = 0; k < (int)pairs.size(); ++k) {
        int e1 = pairs[k].first, e2 = pairs[k].second;
        Vec3 A[3] = {xx[tris_[e1][0]], xx[tris_[e1][1]], xx[tris_[e1][2]]};
        Vec3 B[3] = {xx[tris_[e2][0]], xx[tris_[e2][1]], xx[tris_[e2][2]]};
        if (tri_tri_separated(A, B, 2 * rt)) continue;
        Vec3 c1 = Vec3::Zero(), c2 = Vec3::Zero(), nrm, pos;
        double dist;
        if (!tri_tri(A, B, c1, c2)) {
            Vec3 dv = c2 - c1;
            double dc = dv.norm();
            dist = dc - 2 * rt;
            if (dist >= 0.0 || dc <= 0.0) continue;
            nrm = dv / dc;
            pos = 0.5 * (c1 + c2);
        } else {
            double depth;
            tri_tri_penetration(A, B, depth, nrm, pos);
            dist = -depth - 2 * rt;
        }
        Contact& c = res[k];
        c.dist = dist; c.pos = pos; c.frame = make_frame(nrm); c.geom = -1; c.e0 = e1; c.e1 = e2; c.vert = -1;
        c.condim = condim; c.solref[0] = solref[0]; c.solref[1] = solref[1];
        for (int i = 0; i < 5; ++i) c.solimp[i] = solimp[i];
        c.friction = fr; c.incl = 0.0;
        hit[k] = 1;
    }
    for (size_t k = 0; k < pairs.size(); ++k)
        if (hit[k]) out.push_back(res[k]);
}

std::vector<Contact> Engine::collide(const std::vector<Vec3>& xx) const {
    std::vector<Contact> cons;
    const int T = (int)tris_.size();
    const double rt = radius;
    std::vector<Vec3> lo(T), hi(T);
    for (int t = 0; t < T; ++t) {
        lo[t] = xx[tris_[t][0]].cwiseMin(xx[tris_[t][1]]).cwiseMin(xx[tris_[t][2]]);
        hi[t] = xx[tris_[t][0]].cwiseMax(xx[tris_[t][1]]).cwiseMax(xx[tris_[t][2]]);
    }
    for (int gi = 0; gi < (int)geoms_.size(); ++gi) {
        const Geom& g = geoms_[gi];
        int condim;
        double solref[2], solimp[5], fr;
        contact_param(g.spec, flex, condim, solref, solimp, fr);
        double margin = g.spec.margin + flex.margin, gap = g.spec.gap + flex.gap, incl = margin - gap;
        auto fill = [&](Contact& c, double dist, const Vec3& pos, const Vec3& nrm, int e, int vert) {
            c.dist = dist; c.pos = pos; c.frame = make_frame(nrm); c.geom = gi; c.e0 = -1; c.e1 = e; c.vert = vert;
            c.condim = condim; c.solref[0] = solref[0]; c.solref[1] = solref[1];
            for (int i = 0; i < 5; ++i) c.solimp[i] = solimp[i];
            c.friction = fr; c.incl = incl;
        };
        if (g.kind == PLANE) {
            Vec3 nrm = g.R.col(2);
            for (int i = 0; i < n; ++i) {
                double dist = (xx[i] - g.pos).dot(nrm);
                if (dist > margin + rt) continue;
                double d = dist - rt;
                if (d >= incl) continue;
                Contact c;
                fill(c, d, xx[i] - nrm * (d * 0.5 + rt), nrm, -1, i);
                cons.push_back(c);
            }
            continue;
        }
        Vec3 ext, gc = g.pos;
        double gmat[9];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) gmat[3 * a + b] = g.R(a, b);
        if (g.kind == MESH) {    // world box of the hull (the midphase is only a filter; GJK / EPA decide the contact)
            Vec3 mn = Vec3::Constant(1e300), mx = Vec3::Constant(-1e300);
            for (size_t k = 0; k + 2 < g.mverts.size(); k += 3) {
                Vec3 w = g.R * Vec3(g.mverts[k], g.mverts[k + 1], g.mverts[k + 2]) + g.pos;
                mn = mn.cwiseMin(w);
                mx = mx.cwiseMax(w);
            }
            gc = 0.5 * (mn + mx);
            ext = 0.5 * (mx - mn);
        }
        else if (g.kind == BOX) ext = g.R.cwiseAbs() * g.size;
        else if (g.kind == CAPSULE) ext = g.R.col(2).cwiseAbs() * g.size[1] + Vec3::Constant(g.size[0]);
        else if (g.kind == CYLINDER) {
            Vec3 az = g.R.col(2).cwiseAbs();
            ext = az * g.size[1] + (Vec3::Ones() - az.cwiseProduct(az)).cwiseMax(0.0).cwiseSqrt() * g.size[0];
        }
        else ext = Vec3::Constant(g.size[0]);
        const double bound = margin + rt;
        std::vector<std::vector<Contact>> per(T);
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int e = 0; e < T; ++e) {
            if (((lo[e].array() - bound) > (gc + ext).array()).any() || ((hi[e].array() + bound) < (gc - ext).array()).any()) continue;
            Vec3 Tv[3] = {xx[tris_[e][0]], xx[tris_[e][1]], xx[tris_[e][2]]};
            std::vector<Pre> pre;
            if (g.kind == MESH) {     // mjc_ConvexElem: GJK / EPA on the hull and the inflated triangle, one contact
                Pre p;
                double pos[3], nrm[3];
                if (ccd::mesh_triangle(g.mverts.data(), (int)(g.mverts.size() / 3), g.pos.data(), gmat, Tv[0].data(), Tv[1].data(),
                                       Tv[2].data(), rt, margin + gap, p.dist, pos, nrm)) {
                    p.pos = Vec3(pos[0], pos[1], pos[2]);
                    p.nrm = Vec3(nrm[0], nrm[1], nrm[2]);
                    pre.push_back(p);
                }
            }
            else if (g.kind == BOX) box_triangle(pre, margin + gap, g.pos, g.R, g.size, Tv, rt);
            else if (g.kind == CAPSULE) capsule_triangle(pre, margin + gap, g.pos, g.R, g.size, Tv, rt);
            else if (g.kind == CYLINDER) cylinder_triangle(pre, margin + gap, g.pos, g.R, g.size, Tv, rt);
            else sphere_triangle(pre, margin + gap, g.pos, g.size[0], Tv[0], Tv[1], Tv[2], rt);
            for (auto& p : pre) {
                if (p.dist >= incl) continue;
                Contact c;
                fill(c, p.dist, p.pos, p.nrm, e, -1);
                per[e].push_back(c);
            }
        }
        for (auto& p : per) cons.insert(cons.end(), p.begin(), p.end());
    }
    if (opt.self_collide) self_contacts(xx, cons);
    return cons;
}

// ------------------------------------------------------------------------------------------------ rows
std::vector<Engine::Row> Engine::rows(const std::vector<Contact>& cons, const ArmInput* arm, double h) const {
    const int na = arm ? (int)arm->rhs.size() : 0;
    std::vector<std::vector<Row>> per(cons.size());
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int ic = 0; ic < (int)cons.size(); ++ic) {
        const Contact& con = cons[ic];
        if (con.geom < 0 && self_repulsion_gain > 0.0) continue;
        int nvx = 0;
        std::array<int, 6> vtx;
        std::array<double, 6> cf;
        double tran = 0;
        int ab = -1;
        if (con.geom >= 0) {
            const Geom& g = geoms_[con.geom];
            if (g.body >= 0 && arm) { ab = g.body; tran += arm->bodies[ab].invweight; }
        }
        for (int side = 0; side < 2; ++side) {
            if (side == 0 && con.geom >= 0) continue;
            double sg = side == 0 ? -1.0 : 1.0;
            if (side == 1 && con.vert >= 0) {
                if (free_[con.vert]) { vtx[nvx] = con.vert; cf[nvx] = sg; ++nvx; tran += 1.0 / m_[con.vert]; }
                continue;
            }
            const auto& tri = tris_[side == 0 ? con.e0 : con.e1];
            double w[3], ws = 0;
            for (int k = 0; k < 3; ++k) { w[k] = 1.0 / std::max(mjMINVAL, (x[tri[k]] - con.pos).norm()); ws += w[k]; }
            for (int k = 0; k < 3; ++k) {
                double wk = w[k] / ws;
                if (!free_[tri[k]]) continue;
                tran += wk / m_[tri[k]];
                vtx[nvx] = tri[k]; cf[nvx] = sg * wk; ++nvx;
            }
        }
        MatX jarm;
        if (ab >= 0) {
            const ArmBody& B = arm->bodies[ab];
            Vec3 r = con.pos - B.o;
            Mat3 S;
            S << 0, -r[2], r[1], r[2], 0, -r[0], -r[1], r[0], 0;
            MatX Jp = B.Jv - S * B.Jw;                 // 3 x na
            jarm = -(con.frame * Jp);                  // 3 x na rows normal, t1, t2 (geom on side 0)
        }
        if (nvx == 0 && ab < 0) continue;
        const double fr = con.friction;
        const bool ell = con.condim == 3 && opt.elliptic;
        int nr = con.condim == 1 ? 1 : (ell ? 3 : 4);
        Vec3 nn = con.frame.row(0), t1 = con.frame.row(1), t2 = con.frame.row(2);
        Vec3 dirs[4] = {nn + fr * t1, nn - fr * t1, nn + fr * t2, nn - fr * t2};
        if (nr == 1) dirs[0] = nn;
        if (ell) { dirs[0] = nn; dirs[1] = t1; dirs[2] = t2; }
        double dA = (nr == 1 || ell) ? tran : tran + fr * fr * tran;
        double solimp[5];
        for (int i = 0; i < 5; ++i) solimp[i] = con.solimp[i];
        solimp[0] = std::min(mjMAXIMP, std::max(mjMINIMP, solimp[0]));
        solimp[1] = std::min(mjMAXIMP, std::max(mjMINIMP, solimp[1]));
        solimp[2] = std::max(0.0, solimp[2]);
        solimp[3] = std::min(mjMAXIMP, std::max(mjMINIMP, solimp[3]));
        solimp[4] = std::max(1.0, solimp[4]);
        const double* sr = con.solref;
        double imp = impedance(solimp, con.dist, con.incl);
        double Kr[4], Br[4], fr_[4], Rr[4];
        for (int j = 0; j < nr; ++j) {
            double R = std::max(mjMINVAL, (1 - imp) * dA / imp);
            double K = (ell && j > 0) ? 0.0
                     : (sr[0] > 0 ? 1 / std::max(mjMINVAL, solimp[1] * solimp[1] * sr[0] * sr[0] * sr[1] * sr[1])
                                  : -sr[0] / std::max(mjMINVAL, solimp[1] * solimp[1]));
            double B = sr[1] > 0 ? 2 / std::max(mjMINVAL, solimp[1] * sr[0]) : -sr[1] / std::max(mjMINVAL, solimp[1]);
            double I = imp;
            if (opt.refsafe && sr[0] > 0 && K > 0) {
                double excess = h * h * K * I;
                if (excess > 1) {
                    double fmax = mjMAXIMP * (1 - I) / std::max(mjMINVAL, I * (1 - mjMAXIMP));
                    K = 1 / (h * h * I);
                    B = std::min(B / std::sqrt(excess), std::max(0.0, fmax - 2) / h);
                }
            }
            double f = 1 + h * B + h * h * K * I;
            double Rmin = std::max(mjMINVAL, (1 - mjMAXIMP) * dA / mjMAXIMP);
            Kr[j] = K; Br[j] = B; fr_[j] = f; Rr[j] = std::max(R / f, Rmin);
        }
        double mu = 0;
        if (nr > 1) {
            double R0 = Rr[0], R1 = R0 / std::max(mjMINVAL, opt.impratio);
            mu = fr * std::sqrt(R1 / R0);
            if (ell) { Rr[1] = R1; Rr[2] = R1; }
            else for (int j = 0; j < nr; ++j) Rr[j] = 2 * mu * mu * R0;
        }
        for (int j = 0; j < nr; ++j) {
            Row row;
            row.dir = dirs[j];
            row.nvtx = nvx;
            row.vtx = vtx;
            row.c = cf;
            row.arm_body = ab;
            double vrow = 0;
            for (int k = 0; k < nvx; ++k) vrow += cf[k] * row.dir.dot(v[vtx[k]]);
            if (ab >= 0) {
                if (nr == 1) row.ja = jarm.row(0);
                else if (ell) row.ja = jarm.row(j);
                else {
                    int tk = j < 2 ? 1 : 2;
                    double sgn = (j % 2 == 0) ? fr : -fr;
                    row.ja = jarm.row(0) + sgn * jarm.row(tk);
                }
                vrow += row.ja.dot(arm->qvel);
            }
            double I = imp;
            double pos = (ell && j > 0) ? 0.0 : con.dist - con.incl;
            row.aref = (-Br[j] * vrow - Kr[j] * I * (pos + h * vrow)) / fr_[j];
            row.D = 1.0 / Rr[j];
            row.cid = ic;
            if (ell && j == 0) { row.ell = 1; row.mu = mu; row.fr = fr; }
            per[ic].push_back(row);
        }
    }
    std::vector<Row> out;
    for (auto& p : per) out.insert(out.end(), p.begin(), p.end());
    (void)na;
    return out;
}

// ------------------------------------------------------------------------------------------------ constraint update
double Engine::constraint_update(const std::vector<Row>& R, const std::vector<int>& groups, const VecX& jar, VecX& force, VecX& w,
                                 std::vector<Cone>& cones) const {
    const int nr = (int)R.size();
    force.setZero(nr);
    w.setZero(nr);
    cones.clear();
    double cost = 0;
    std::vector<char> inell(nr, 0);
    for (int r0 : groups) inell[r0] = inell[r0 + 1] = inell[r0 + 2] = 1;
    for (int r = 0; r < nr; ++r)
        if (!inell[r] && jar[r] < 0) { force[r] = -R[r].D * jar[r]; w[r] = R[r].D; cost += 0.5 * R[r].D * jar[r] * jar[r]; }
    for (int r0 : groups) {
        const double mu = R[r0].mu, fr = R[r0].fr;
        double U[3] = {jar[r0] * mu, jar[r0 + 1] * fr, jar[r0 + 2] * fr};
        double N = U[0], T = std::hypot(U[1], U[2]);
        if (N >= mu * T || (T <= 0 && N >= 0)) continue;
        if (mu * N + T <= 0 || (T <= 0 && N < 0)) {
            for (int j = 0; j < 3; ++j) {
                force[r0 + j] = -R[r0 + j].D * jar[r0 + j];
                w[r0 + j] = R[r0 + j].D;
                cost += 0.5 * R[r0 + j].D * jar[r0 + j] * jar[r0 + j];
            }
            continue;
        }
        double Dm = R[r0].D / (mu * mu * (1 + mu * mu));
        double NmT = N - mu * T;
        cost += 0.5 * Dm * NmT * NmT;
        double f0 = -Dm * NmT * mu;
        force[r0] = f0;
        force[r0 + 1] = -f0 / T * U[1] * fr;
        force[r0 + 2] = -f0 / T * U[2] * fr;
        Mat3 H = Mat3::Zero();
        H(0, 0) = 1.0;
        H(0, 1) = -mu / T * U[1];
        H(0, 2) = -mu / T * U[2];
        double sc = mu * N / (T * T * T);
        for (int k = 1; k < 3; ++k)
            for (int j = k; j < 3; ++j) H(k, j) = sc * U[j] * U[k];
        for (int j = 1; j < 3; ++j) H(j, j) += mu * mu - mu * N / T;
        double s3[3] = {mu, fr, fr};
        for (int k = 0; k < 3; ++k)
            for (int j = k; j < 3; ++j) H(k, j) *= Dm * s3[k] * s3[j];
        for (int k = 0; k < 3; ++k)
            for (int j = k + 1; j < 3; ++j) H(j, k) = H(k, j);
        cones.push_back({r0, H});
    }
    return cost;
}

// ------------------------------------------------------------------------------------------------ step
// Explicit spring/damper and Coulomb-limited tangential impulse at each active
// triangle pair. Share each vertex's mass budget among its simultaneous contacts.
void Engine::add_self_repulsion(double h, VecX& rhs) const {
    struct Pair {
        const Contact* contact;
        std::array<int, 6> vertices;
        std::array<double, 6> weights;
    };
    std::vector<Pair> pairs;
    std::vector<double> load(n, 0.0);
    for (const Contact& c : contacts) {
        if (c.geom >= 0) continue;
        Pair p;
        p.contact = &c;
        const Vec3 normal = c.frame.row(0);
        const double gap = std::max(0.0, c.dist + 2 * radius);
        for (int side = 0; side < 2; ++side) {
            const auto& tri = tris_[side ? c.e1 : c.e0];
            const double sign = side ? 1.0 : -1.0;
            const Vec3 point = c.pos + 0.5 * sign * gap * normal;
            const Vec3 weights = tri_weights(point, x[tri[0]], x[tri[1]], x[tri[2]]);
            for (int k = 0; k < 3; ++k) {
                p.vertices[3 * side + k] = tri[k];
                p.weights[3 * side + k] = sign * weights[k];
                load[tri[k]] += weights[k];
            }
        }
        pairs.push_back(p);
    }
    for (const Pair& p : pairs) {
        Vec3 rel = Vec3::Zero();
        double inv_mass = 0.0;
        for (int i = 0; i < 6; ++i) {
            const int j = p.vertices[i];
            const double w = p.weights[i];
            rel += w * v[j];
            if (free_[j]) inv_mass += std::abs(w) * load[j] / m_[j];
        }
        if (inv_mass <= 0) continue;
        const Contact& c = *p.contact;
        const Vec3 normal = c.frame.row(0);
        const double vn = normal.dot(rel);
        const Vec3 tangent = rel - vn * normal;
        const double damp = std::min(1.0, 2.0 * std::sqrt(self_repulsion_gain));
        const double dv = std::max(0.0, -self_repulsion_gain * c.dist / h - damp * vn);
        const Vec3 force = (dv * normal - std::min(1.0, c.friction * dv /
                            std::max(tangent.norm(), 1e-12)) * tangent) / (h * inv_mass);
        for (int i = 0; i < 6; ++i) {
            const int j = p.vertices[i];
            if (free_[j]) rhs.segment<3>(3 * j) += p.weights[i] * force;
        }
    }
}

StepInfo Engine::step(double h, const ArmInput* arm) {
    StepInfo info;
    double t0 = now();
    const int na = arm ? (int)arm->rhs.size() : 0;
    const int nc = 3 * n;
    contacts = collide(x);
    info.n_contacts = (int)contacts.size();
    for (auto& c : contacts) { if (c.geom < 0) ++info.n_self; info.min_dist = std::min(info.min_dist, c.dist); }
    // pattern blocks for self-contacts (rows couple the vertices of both elements)
    for (auto& c : contacts)
        if (c.geom < 0 && self_repulsion_gain == 0.0)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    int i = tris_[c.e0][a], j = tris_[c.e1][b];
                    if (!dirty_) block_rank(i, j);
                    else missing_.emplace_back(i, j);
                }
    if (!missing_.empty()) {
        // the pattern grows with the self-contacts; when it has grown by 30 % it is reset to the base graph plus the blocks of
        // the current self-contacts (it does not keep the fill of every pair that ever touched)
        long long nb = 0;
        for (auto& r : rows_) nb += (long long)r.size();
        if (nb > 1.3 * base_blocks_) {
            rows_ = base_rows_;
            missing_.clear();
            for (auto& c : contacts)
                if (c.geom < 0 && self_repulsion_gain == 0.0)
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b) missing_.emplace_back(tris_[c.e0][a], tris_[c.e1][b]);
        }
    }
    if (dirty_ || !missing_.empty()) { rebuild_pattern(); info.n_analyze++; }
    double t1 = now();
    info.t_collide = t1 - t0;
    std::vector<double> base;
    VecX rc;
    smooth(h, base, rc);
    if (self_repulsion_gain > 0.0 && info.n_self) add_self_repulsion(h, rc);
    double t2 = now();
    info.t_smooth = t2 - t1;
    std::vector<Row> R = rows(contacts, arm, h);
    const int nr = (int)R.size();
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int r = 0; r < nr; ++r)
        for (int p = 0; p < R[r].nvtx; ++p)
            for (int q = 0; q < R[r].nvtx; ++q) R[r].rk[6 * p + q] = rank_.at((long long)R[r].vtx[p] * n + R[r].vtx[q]);
    info.n_rows = nr;
    double t3 = now();
    info.t_rows = t3 - t2;

    // operators
    auto mul_base = [&](const VecX& a, VecX& out) {      // out = Mhat a (cloth part, full symmetric CSC with base values)
        out.setZero(nc);
        const int* op = H_.outerIndexPtr();
        const int* ip = H_.innerIndexPtr();
        for (int c = 0; c < nc; ++c) {
            double ac = a[c];
            for (int k = op[c]; k < op[c + 1]; ++k) out[ip[k]] += base[k] * ac;
        }
    };
    auto jmul = [&](const VecX& ac, const VecX& aa, VecX& out) {   // out = J a
        out.resize(nr);
        for (int r = 0; r < nr; ++r) {
            const Row& w = R[r];
            double s = 0;
            for (int k = 0; k < w.nvtx; ++k) s += w.c[k] * w.dir.dot(ac.segment<3>(3 * w.vtx[k]));
            if (w.arm_body >= 0) s += w.ja.dot(aa);
            out[r] = s;
        }
    };
    VecX aref(nr), Dv(nr);
    for (int r = 0; r < nr; ++r) { aref[r] = R[r].aref; Dv[r] = R[r].D; }
    std::vector<int> groups;                   // first rows of elliptic contacts
    for (int r = 0; r < nr; ++r)
        if (R[r].ell) groups.push_back(r);
    VecX ra = na ? arm->rhs : VecX();
    const double scale = 1.0 / (meaninertia * std::max(1, nc + na - 3 * (int)std::count(free_.begin(), free_.end(), 0)));

    std::vector<double> vals;
    MatX Hca, Haa, Y, S;               // arm blocks; Y = Z = L^-1 P H_ca (split_) or H_cc^-1 H_ca
    bool split_ = false;
    Eigen::LDLT<MatX> Sfac;
    VecX wrow;                                 // row weights of the current point
    std::vector<Cone> cones;                   // cone Hessians of the current point
    // Hessian contribution of one contact group: rows r0..r0+m-1 share vertices and coefficients; G (m x m) in row space
    auto add_group = [&](int r0, int m, const MatX& G) {
        const Row& w = R[r0];
        MatX Dm(m, 3);
        for (int j = 0; j < m; ++j) Dm.row(j) = R[r0 + j].dir.transpose();
        Mat3 Gw = Dm.transpose() * G * Dm;
        for (int p = 0; p < w.nvtx; ++p)
            for (int q = 0; q < w.nvtx; ++q) {
                int j = w.vtx[q];
                int rk = w.rk[6 * p + q];
                double cc = w.c[p] * w.c[q];
                for (int a2 = 0; a2 < 3; ++a2)
                    for (int b2 = 0; b2 < 3; ++b2) HBLK(vals, j, rk, a2, b2) += cc * Gw(a2, b2);
            }
    };   // (the arm block of the group: arm_schur)
    // Hessian factors (MuJoCo's FactorizeHessian / HessianIncremental / HessianCone): llt_ holds L = chol(Mhat + J'DJ) over the
    // rows quadratic in qs; with middle-zone elliptic contacts the solves use Lcone (llt_cone_), L plus the cone Hessians
    std::vector<char> qs(nr, 0);               // rows in L
    const femn::SupernodalLLT* F = &llt_;      // factor of the current Hessian (cloth block)
    auto add_row_blocks = [&](int r, double wr) {
        const Row& w = R[r];
        Mat3 Gw = wr * w.dir * w.dir.transpose();
        for (int p = 0; p < w.nvtx; ++p)
            for (int q = 0; q < w.nvtx; ++q) {
                int j = w.vtx[q], rk = w.rk[6 * p + q];
                double cc = w.c[p] * w.c[q];
                for (int a2 = 0; a2 < 3; ++a2)
                    for (int b2 = 0; b2 < 3; ++b2) HBLK(vals, j, rk, a2, b2) += cc * Gw(a2, b2);
            }
    };
    auto factor_values = [&](femn::SupernodalLLT& L) {
        Eigen::Map<VecX> hv_(H_.valuePtr(), H_.nonZeros());
        hv_ = Eigen::Map<VecX>(vals.data(), vals.size());
        L.set_threads(threads);
        if (!L.factorize(H_)) throw std::runtime_error("cloth_mj: factorisation of the Newton Hessian failed");
        info.n_factor++;
    };
    // arm block of the current Hessian and its Schur complement with the factor F of the cloth block
    auto arm_schur = [&]() {
        if (!na) return;
        Hca.setZero(nc, na);
        Haa = arm->Mhat;
        for (int r = 0; r < nr; ++r) {
            if (!(wrow[r] > 0) || R[r].arm_body < 0) continue;
            const Row& w = R[r];
            for (int p = 0; p < w.nvtx; ++p)
                for (int a2 = 0; a2 < 3; ++a2) Hca.row(3 * w.vtx[p] + a2) += (wrow[r] * w.c[p] * w.dir[a2]) * w.ja;
            Haa.noalias() += wrow[r] * w.ja.transpose() * w.ja;
        }
        for (auto& cn : cones) {
            const Row& w = R[cn.r0];
            if (w.arm_body < 0) continue;
            MatX Dm(3, 3), Ja(3, na);
            for (int j = 0; j < 3; ++j) { Dm.row(j) = R[cn.r0 + j].dir.transpose(); Ja.row(j) = R[cn.r0 + j].ja; }
            MatX GJ = cn.H * Ja;
            MatX DGJ = Dm.transpose() * GJ;
            for (int p = 0; p < w.nvtx; ++p)
                for (int a2 = 0; a2 < 3; ++a2) Hca.row(3 * w.vtx[p] + a2) += w.c[p] * DGJ.row(a2);
            Haa += Ja.transpose() * GJ;
        }
        double ts = now();
        // Schur complement of the cloth block: with H_cc = P^T L L^T P and Z = L^-1 P H_ca (forward solves only),
        // S = H_aa - Z^T Z; an LDL^T factor (indefinite pattern, not expected) uses the full solve Y = H_cc^-1 H_ca
        Y = Hca;
        split_ = !F->is_ldl();
        if (split_) {
            F->solve_forward(Y.data(), na);
            S = Haa - Y.transpose() * Y;
        } else {
            F->solve_inplace(Y.data(), na);
            S = Haa - Hca.transpose() * Y;
        }
        Sfac.compute(S);
        info.t_solve += now() - ts;
    };
    // full factorisation of everything into one factor (the smooth metric alone, or the whole Hessian): the old path and MuJoCo's
    // fold
    auto factor = [&](bool smooth_only) {
        double tf = now();
        vals = base;
        if (!smooth_only) {
            for (int r = 0; r < nr; ++r)
                if (wrow[r] > 0) add_row_blocks(r, wrow[r]);
            for (auto& cn : cones) add_group(cn.r0, 3, cn.H);
        }
        factor_values(llt_);
        for (int r = 0; r < nr; ++r) qs[r] = !smooth_only && wrow[r] > 0;
        F = &llt_;
        info.t_factor += now() - tf;
        if (smooth_only) {
            if (na) { Hca.setZero(nc, na); Haa = arm->Mhat; Y = Hca; S = Haa; Sfac.compute(S); split_ = !llt_.is_ldl(); }
        } else {
            arm_schur();
        }
    };
    // update vector of row r: sqrt(D) J_r over the cloth dofs
    std::vector<int> ui;
    std::vector<double> uv;
    auto row_vector = [&](int r, double scale_) {
        const Row& w = R[r];
        ui.clear(); uv.clear();
        for (int p = 0; p < w.nvtx; ++p)
            for (int a2 = 0; a2 < 3; ++a2) { ui.push_back(3 * w.vtx[p] + a2); uv.push_back(scale_ * w.c[p] * w.dir[a2]); }
    };
    // full factorisation of the whole current Hessian (quadratic rows and cones) into fac
    auto factor_all = [&](femn::SupernodalLLT& fac) {
        vals = base;
        for (int r = 0; r < nr; ++r)
            if (wrow[r] > 0) add_row_blocks(r, wrow[r]);
        for (auto& cn : cones) add_group(cn.r0, 3, cn.H);
        factor_values(fac);
    };
    // FactorizeHessian(recompute) without the cones: L of the current quadratic rows
    bool L_valid = false;
    auto factor_L = [&]() {
        vals = base;
        for (int r = 0; r < nr; ++r)
            if (wrow[r] > 0) add_row_blocks(r, wrow[r]);
        factor_values(llt_);
        for (int r = 0; r < nr; ++r) qs[r] = wrow[r] > 0;
        L_valid = true;
    };
    // HessianIncremental: rank-1 updates of L for the rows whose quadratic state changed; a downdate that loses definiteness
    // refactorises L
    auto update_L = [&]() {
        if (!L_valid) { factor_L(); return; }
        for (int r = 0; r < nr; ++r) {
            const char nq = wrow[r] > 0;
            if (nq == qs[r]) continue;
            qs[r] = nq;
            if (R[r].nvtx == 0) continue;
            row_vector(r, std::sqrt(Dv[r]));
            info.n_update++;
            if (!llt_.update_rank1((int)ui.size(), ui.data(), uv.data(), nq ? 1 : -1)) {
                info.n_update_fail++;
                factor_L();
                return;
            }
        }
    };
    // the Newton Hessian at the current point (MuJoCo's FactorizeHessian / HessianIncremental / HessianCone, engine_solver.c):
    // with middle-zone elliptic contacts MuJoCo forms Lcone = L + the cone Hessians by 3 rank-1 updates per contact, or, when its
    // flop model (HessianConeFoldFaster) says one factorisation is cheaper, factorises the cone-inclusive Hessian directly. Here L
    // is brought up to date only when it is used (while the Hessian is folded, its incremental updates would be discarded;
    // refactorising L at the next use gives the same matrix)
    auto hessian = [&](bool first) {
        double tf = now();
        info.n_hess++;
        info.n_cones_sum += (int)cones.size();
        if (first) L_valid = false;
        bool fold = false;
        if (!cones.empty()) {
            long long U = 0, Sfl = 0;
            for (int r = 0; r < nr; ++r)
                if (wrow[r] > 0) { long long z = 3LL * R[r].nvtx; Sfl += z * z; }
            for (auto& cn : cones) {
                const Row& w = R[cn.r0];
                long long pc = 0;
                for (int p = 0; p < w.nvtx; ++p) pc = std::max(pc, llt_.pathcost(3 * w.vtx[p]));
                U += 3 * pc;
                long long z = 3LL * w.nvtx;
                Sfl += 3 * z * z;
            }
            fold = opt.fold_ratio * (double)U > (double)(llt_.lflops() + 2 * Sfl);
        }
        if (fold) {
            factor_all(llt_cone_);
            for (int r = 0; r < nr; ++r) qs[r] = 0;
            L_valid = false;
            info.n_fold++;
            F = &llt_cone_;
        } else {
            update_L();
            F = &llt_;
            if (!cones.empty()) {
                llt_cone_ = llt_;
                bool ok = true;
                for (size_t ic = 0; ic < cones.size() && ok; ++ic) {
                    const Cone& cn = cones[ic];
                    Mat3 Lc = chol3(cn.H);
                    const Row& w = R[cn.r0];
                    for (int col = 0; col < 3 && ok; ++col) {      // row col of Lc^T J: sum_{r >= col} Lc(r, col) J_r
                        ui.clear(); uv.clear();
                        for (int p = 0; p < w.nvtx; ++p)
                            for (int a2 = 0; a2 < 3; ++a2) {
                                double s_ = 0;
                                for (int rr = col; rr < 3; ++rr) s_ += Lc(rr, col) * R[cn.r0 + rr].dir[a2];
                                ui.push_back(3 * w.vtx[p] + a2);
                                uv.push_back(s_ * w.c[p]);
                            }
                        info.n_cone_update++;
                        ok = llt_cone_.update_rank1((int)ui.size(), ui.data(), uv.data(), 1);
                    }
                }
                if (!ok) {     // an update (sigma = +1) of a valid factor does not fail; refactorise if it ever does
                    info.n_update_fail++;
                    factor_all(llt_cone_);
                }
                F = &llt_cone_;
            }
        }
        info.t_factor += now() - tf;
        arm_schur();
    };
    auto hessian_first = [&]() {
        if (!opt.incremental) { factor(false); return; }
        hessian(true);
    };
    auto hessian_next = [&]() {
        if (!opt.incremental) { factor(false); return; }
        hessian(false);
    };
    auto hsolve = [&](const VecX& gc, const VecX& ga, VecX& pc, VecX& pa) {   // [pc; pa] = H^-1 [gc; ga]
        double ts = now();
        pc = gc;
        if (na && split_) {         // y = L^-1 P g_c, p_a = S^-1 (g_a - Z^T y), p_c = P^T L^-T (y - Z p_a)
            F->solve_forward(pc.data(), 1);
            pa = Sfac.solve(ga - Y.transpose() * pc);
            pc -= Y * pa;
            F->solve_backward(pc.data(), 1);
        } else {
            F->solve_inplace(pc.data(), 1);
            if (na) {
                pa = Sfac.solve(ga - Hca.transpose() * pc);
                pc -= Y * pa;
            }
        }
        info.t_solve += now() - ts;
    };

    // state of a point a: cost, gradient, jar, row forces, Hessian weights
    VecX ac(nc), aa(na), Ma(nc), jar, gc(nc), ga(na), force;
    auto evaluate = [&](double& cost) {
        mul_base(ac, Ma);
        jmul(ac, aa, jar);
        jar -= aref;
        double cc = 0.5 * ac.dot(Ma) - rc.dot(ac);
        if (na) cc += 0.5 * aa.dot(arm->Mhat * aa) - ra.dot(aa);
        cc += constraint_update(R, groups, jar, force, wrow, cones);
        gc = Ma - rc;
        if (na) ga = arm->Mhat * aa - ra;
        for (int r = 0; r < nr; ++r) {
            if (force[r] == 0) continue;
            const Row& w = R[r];
            for (int k = 0; k < w.nvtx; ++k) gc.segment<3>(3 * w.vtx[k]) -= (force[r] * w.c[k]) * w.dir;
            if (w.arm_body >= 0) ga -= force[r] * w.ja.transpose();
        }
        cost = cc;
    };
    auto gnorm = [&]() { return std::sqrt(gc.squaredNorm() + (na ? ga.squaredNorm() : 0.0)); };

    // start: the smooth acceleration (no constraint force), or the previous step's acceleration (MuJoCo's warmstart rule)
    const bool have_warm = opt.warmstart && qacc_warm.size() == nc + na && nr > 0;
    VecX asc, asa;
    factor(true);
    hsolve(rc, ra, asc, asa);
    ac = asc;
    if (na) aa = asa;
    if (have_warm && qacc_warm.allFinite()) {
        auto cost_of = [&](const VecX& c, const VecX& a) {
            VecX dc = c - asc, Mdc;
            mul_base(dc, Mdc);
            double cc = 0.5 * dc.dot(Mdc);
            if (na) { VecX da = a - asa; cc += 0.5 * da.dot(arm->Mhat * da); }
            VecX j, f, w;
            std::vector<Cone> cn;
            jmul(c, a, j);
            j -= aref;
            double ccon = constraint_update(R, groups, j, f, w, cn);
            return cc + ccon;
        };
        VecX wc = qacc_warm.head(nc), wa = qacc_warm.tail(na);
        const double cw = cost_of(wc, wa), cs = cost_of(asc, asa);
        info.cost_warm = cw;
        info.cost_smooth = cs;
        if (cw < cs) { ac = wc; if (na) aa = wa; info.warm_used = 1; }
        if (warm_candidate.size() == nc + na && warm_candidate.allFinite()) {
            VecX c = warm_candidate.head(nc), a = warm_candidate.tail(na);
            if (cost_of(c, a) < std::min(cw, cs)) {
                ac = c;
                if (na) aa = a;
                info.warm_used = 2;
            }
        }
    }
    warm_candidate.resize(0);
    double cost;
    evaluate(cost);
    int it = 0;
    if (nr > 0) {
        hessian_first();
        VecX mgc, mga;
        hsolve(gc, ga, mgc, mga);
        double gn = scale * gnorm();
        double dec0 = 0.5 * scale * (gc.dot(mgc) + (na ? ga.dot(mga) : 0.0));
        if (!(gn < opt.tolerance && dec0 < opt.tolerance)) {
            VecX sc = -mgc, sa = na ? VecX(-mga) : VecX();
            int factor_age = 0;
            while (it < opt.iterations) {
                double tl = now();
                VecX Ms;
                mul_base(sc, Ms);
                double A = sc.dot(Ms), Bc = sc.dot(Ma - rc);
                if (na) { VecX Ms_a = arm->Mhat * sa; A += sa.dot(Ms_a); Bc += sa.dot(arm->Mhat * aa - ra); }
                VecX jv;
                jmul(sc, sa, jv);
                double alpha = 0.0;
                if (groups.empty()) {
                    // piecewise-linear non-decreasing derivative: sweep the sorted breakpoints of the rows (exact)
                    double Sl = A, Of = Bc;
                    std::vector<std::pair<double, int>> ev;
                    for (int r = 0; r < nr; ++r) {
                        bool act = jar[r] < 0 || (jar[r] == 0 && jv[r] < 0);
                        if (act) { Sl += Dv[r] * jv[r] * jv[r]; Of += Dv[r] * jar[r] * jv[r]; }
                        if (jv[r] != 0) { double b = -jar[r] / jv[r]; if (b > 0 && std::isfinite(b)) ev.emplace_back(b, r); }
                    }
                    if (Of < 0) {
                        std::sort(ev.begin(), ev.end());
                        alpha = -Of / Sl;
                        for (auto& e : ev) {
                            if (alpha <= e.first) break;
                            int r = e.second;
                            double sg = jv[r] > 0 ? -1.0 : 1.0;          // jv > 0: the row leaves the active set at b
                            Sl += sg * Dv[r] * jv[r] * jv[r];
                            Of += sg * Dv[r] * jar[r] * jv[r];
                            alpha = -Of / Sl;
                        }
                    }
                } else {
                    // elliptic cones: Newton steps on the derivative inside a bracket (bisection otherwise)
                    VecX f_, w_;
                    std::vector<Cone> c_;
                    auto dphi = [&](double al, double& d, double& dd) {
                        VecX j = jar + al * jv;
                        constraint_update(R, groups, j, f_, w_, c_);
                        d = A * al + Bc - f_.dot(jv);
                        dd = A + (w_.array() * jv.array() * jv.array()).sum();
                        for (auto& c : c_) { Vec3 g = jv.segment<3>(c.r0); dd += g.dot(c.H * g); }
                    };
                    double d0, dd0;
                    dphi(0.0, d0, dd0);
                    if (d0 < 0) {
                        double lo = 0.0, hi = -1.0, al = dd0 > 0 ? -d0 / dd0 : 1.0, d, dd;
                        for (int k = 0; k < 200; ++k) {
                            dphi(al, d, dd);
                            if (d >= 0) { hi = al; break; }
                            lo = al;
                            al *= 2.0;
                        }
                        if (hi < 0) alpha = lo;
                        else {
                            al = hi;
                            dphi(al, d, dd);
                            for (int k = 0; k < 50; ++k) {
                                if (std::abs(d) <= 1e-10 * std::abs(d0) || hi - lo <= 1e-14 * hi) break;
                                double nxt = dd > 0 ? al - d / dd : 0.5 * (lo + hi);
                                if (!(lo < nxt && nxt < hi)) nxt = 0.5 * (lo + hi);
                                al = nxt;
                                dphi(al, d, dd);
                                if (d < 0) lo = al; else hi = al;
                            }
                            alpha = al;
                        }
                    }
                }
                info.t_ls += now() - tl;
                if (alpha == 0.0 && factor_age > 0) {
                    hessian_next();
                    hsolve(gc, ga, mgc, mga);
                    sc = -mgc;
                    if (na) sa = -mga;
                    factor_age = 0;
                    continue;
                }
                if (alpha == 0.0) break;
                ac += alpha * sc;
                if (na) aa += alpha * sa;
                double cost_old = cost;
                evaluate(cost);
                ++it;
                double improvement = scale * (cost_old - cost);
                double gradient = scale * gnorm();
                // MuJoCo's stopping test is an OR: when improvement or gradient already stop, the Hessian at the new point
                // (needed only for the Newton decrement and the next direction) is not factorised
                const bool small_improvement = improvement > 0 && improvement < opt.tolerance;
                if ((factor_age == 0 && small_improvement) || gradient < opt.tolerance) {
                    int nactive = 0;
                    for (int r = 0; r < nr; ++r) nactive += force[r] != 0;
                    info.trace.insert(info.trace.end(), {alpha, improvement, gradient, -1.0, (double)nactive});
                    break;
                }
                ++factor_age;
                if (factor_age >= factor_reuse_interval || small_improvement) {
                    hessian_next();
                    factor_age = 0;
                }
                hsolve(gc, ga, mgc, mga);
                double decrement = std::max(0.0, 0.5 * scale * (gc.dot(mgc) + (na ? ga.dot(mga) : 0.0)));
                int nactive = 0;
                for (int r = 0; r < nr; ++r) nactive += force[r] != 0;
                info.trace.insert(info.trace.end(), {alpha, improvement, gradient, decrement, (double)nactive});
                if (factor_age == 0 && decrement < opt.tolerance) break;
                sc = -mgc;
                if (na) sa = -mga;
            }
        }
    }
    info.newton = it;
    info.converged = it < opt.iterations;
    info.cost = cost;
    info.gradient = scale * gnorm();
    qacc_warm.resize(nc + na);
    qacc_warm.head(nc) = ac;
    if (na) qacc_warm.tail(na) = aa;
    // forces of the cloth on the geoms
    int nact = 0;
    for (int r = 0; r < nr; ++r) nact += force[r] != 0;
    info.n_active = nact;
    info.gforce.assign(geoms_.size(), Vec3::Zero());
    info.gmoment.assign(geoms_.size(), Vec3::Zero());
    for (int r = 0; r < nr;) {
        int ic = R[r].cid;
        const Contact& con = contacts[ic];
        int cnt = con.condim == 1 ? 1 : (R[r].ell ? 3 : 4);
        if (con.geom >= 0) {
            Vec3 fcf;
            if (cnt == 1) fcf = Vec3(force[r], 0, 0);
            else if (cnt == 3) fcf = Vec3(force[r], force[r + 1], force[r + 2]);
            else fcf = Vec3(force[r] + force[r + 1] + force[r + 2] + force[r + 3], con.friction * (force[r] - force[r + 1]),
                            con.friction * (force[r + 2] - force[r + 3]));
            Vec3 fw = con.frame.transpose() * fcf;
            info.gforce[con.geom] -= fw;
            info.gmoment[con.geom] -= (con.pos - geoms_[con.geom].pos).cross(fw);
        }
        r += cnt;
    }
    if (na) info.a_arm = aa;
    for (int i = 0; i < n; ++i) {
        if (!free_[i]) continue;
        v[i] += h * ac.segment<3>(3 * i);
        x[i] += h * v[i];
    }
    t += h;
    return info;
}

}  // namespace mjc

// the supernodal Cholesky of cpp/fem asks femn::num_threads() for its default thread count (defined in cpp/fem's solid.cpp,
// not compiled here); this engine always sets the count explicitly (Engine::threads)
namespace femn {
int num_threads() { return 1; }
}  // namespace femn
