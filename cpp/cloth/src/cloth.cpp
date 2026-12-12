// Native cloth step, see cloth.hpp and src/cloth/reference.py (the reference it follows).
#include "cloth.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>

namespace cloth {

namespace {
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

void barrier(double s, double dhat, double& b, double& b1, double& b2) {
    if (s >= dhat) { b = b1 = b2 = 0.0; return; }
    const double L = std::log(s / dhat), e = s - dhat;
    b = -e * e * L;
    b1 = -2.0 * e * L - e * e / s;
    b2 = -2.0 * L - 4.0 * e / s + e * e / (s * s);
}
}  // namespace

// edge-edge mollifier of Li et al. 2020 (IPC, sec. 4.3): c = |e0 x e1|^2, eps_x = 1e-3 |e0_rest|^2 |e1_rest|^2,
// m = -c^2/eps_x^2 + 2 c/eps_x for c < eps_x, else 1; returns m, dm/dc and the gradient of c on the four points (12)
double ee_mollifier(const Vec3* X, double eps_x, double& dm, Eigen::Matrix<double, 12, 1>& dc) {
    const Vec3 e0 = X[1] - X[0], e1 = X[3] - X[2];
    const Vec3 nn = e0.cross(e1);
    const double c = nn.squaredNorm();
    const Vec3 g1 = 2.0 * e1.cross(nn), g3 = 2.0 * nn.cross(e0);
    dc.segment<3>(0) = -g1;
    dc.segment<3>(3) = g1;
    dc.segment<3>(6) = -g3;
    dc.segment<3>(9) = g3;
    if (c >= eps_x) { dm = 0.0; return 1.0; }
    const double r = c / eps_x;
    dm = (-2.0 * r + 2.0) / eps_x;
    return -r * r + 2.0 * r;
}

// ------------------------------------------------------------------------------------------------ geometry
void pt_closest(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c, double& b0, double& b1, double& b2) {
    const Vec3 ab = b - a, ac = c - a, ap = p - a;
    const double d1 = ab.dot(ap), d2 = ac.dot(ap);
    if (d1 <= 0.0 && d2 <= 0.0) { b0 = 1; b1 = 0; b2 = 0; return; }
    const Vec3 bp = p - b;
    const double d3 = ab.dot(bp), d4 = ac.dot(bp);
    if (d3 >= 0.0 && d4 <= d3) { b0 = 0; b1 = 1; b2 = 0; return; }
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { const double v = d1 / (d1 - d3); b0 = 1.0 - v; b1 = v; b2 = 0; return; }
    const Vec3 cp = p - c;
    const double d5 = ab.dot(cp), d6 = ac.dot(cp);
    if (d6 >= 0.0 && d5 <= d6) { b0 = 0; b1 = 0; b2 = 1; return; }
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { const double w = d2 / (d2 - d6); b0 = 1.0 - w; b1 = 0; b2 = w; return; }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); b0 = 0; b1 = 1.0 - w; b2 = w; return;
    }
    const double den = 1.0 / (va + vb + vc);
    const double v = vb * den, w = vc * den;
    b0 = 1.0 - v - w; b1 = v; b2 = w;
}

void ee_closest(const Vec3& p1, const Vec3& q1, const Vec3& p2, const Vec3& q2, double& s, double& t) {
    const Vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    const double a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r), c = d1.dot(r), b = d1.dot(d2);
    const double den = a * e - b * b;
    s = den > 1e-30 * a * e ? std::min(std::max((b * f - c * e) / den, 0.0), 1.0) : 0.0;
    t = (b * s + f) / e;
    if (t < 0.0) { t = 0.0; s = std::min(std::max(-c / a, 0.0), 1.0); }
    else if (t > 1.0) { t = 1.0; s = std::min(std::max((b - c) / a, 0.0), 1.0); }
}

Eigen::Vector4d pair_weights(int kind, const Vec3* X) {
    if (kind == 2) {
        const Vec3 e = X[2] - X[1];
        const double t = std::min(std::max((X[0] - X[1]).dot(e) / e.dot(e), 0.0), 1.0);
        return Eigen::Vector4d(1.0, -(1.0 - t), -t, 0.0);
    }
    if (kind == 0) {
        double b0, b1, b2;
        pt_closest(X[0], X[1], X[2], X[3], b0, b1, b2);
        return Eigen::Vector4d(1.0, -b0, -b1, -b2);
    }
    double s, t;
    ee_closest(X[0], X[1], X[2], X[3], s, t);
    return Eigen::Vector4d(1.0 - s, s, -(1.0 - t), -t);
}

static Vec3 wsum(const Eigen::Vector4d& w, const Vec3* X) { return w[0] * X[0] + w[1] * X[1] + w[2] * X[2] + w[3] * X[3]; }

double pair_distance(int kind, const Vec3* X) { return wsum(pair_weights(kind, X), X).norm(); }

double accd(int kind, const Vec3* X4, const Vec3* P4, double xi, double s, double tmax) {
    Vec3 P[4], X[4];
    const Vec3 mean = 0.25 * (P4[0] + P4[1] + P4[2] + P4[3]);
    double nn[4];
    for (int i = 0; i < 4; ++i) { P[i] = P4[i] - mean; nn[i] = P[i].norm(); X[i] = X4[i]; }
    const double lp = kind != 1 ? nn[0] + std::max(nn[1], std::max(nn[2], nn[3])) : std::max(nn[0], nn[1]) + std::max(nn[2], nn[3]);
    if (lp <= 0.0) return tmax;
    double d = pair_distance(kind, X);
    const double g = s * (d - xi);
    double t = 0.0, tl = (1.0 - s) * (d - xi) / lp;
    for (int it = 0; it < 100000; ++it) {
        for (int i = 0; i < 4; ++i) X[i] = X[i] + tl * P[i];
        d = pair_distance(kind, X);
        if (t > 0.0 && d - xi < g) break;
        t += tl;
        if (t >= tmax) return tmax;
        tl = 0.9 * (d - xi) / lp;
    }
    return t;
}

// ------------------------------------------------------------------------------------------------ engine
Engine::Engine(const std::vector<Vec3>& X, const std::vector<std::array<int, 3>>& tris,
               const std::vector<std::array<int, 2>>& edges, const std::vector<double>& mass,
               const std::vector<double>& Dm_inv, const std::vector<double>& A0, const std::vector<int>& Qp,
               const std::vector<int>& Qi, const std::vector<double>& Qd, const Params& prm)
    : x(X), v(X.size(), Vec3::Zero()), p(prm), n((int)X.size()), X0_(X), tris_(tris), edges_(edges), m_(mass), Dm_(Dm_inv), A0_(A0) {
    if ((int)m_.size() != n || Dm_.size() != 4 * tris_.size() || A0_.size() != tris_.size())
        throw std::invalid_argument("cloth engine: inconsistent mesh arrays");
    std::vector<Eigen::Triplet<double>> tq;
    for (int r = 0; r < n; ++r)
        for (int k = Qp[r]; k < Qp[r + 1]; ++k) tq.emplace_back(r, Qi[k], Qd[k]);
    Qs_.resize(n, n);
    Qs_.setFromTriplets(tq.begin(), tq.end());
    for (int c = 0; c < Qs_.outerSize(); ++c)
        for (SpMat::InnerIterator it(Qs_, c); it; ++it) { bend_row_.push_back((int)it.row()); bend_col_.push_back(c); bend_val_.push_back(it.value()); }
    double L = 0.0;
    for (const auto& e : edges_) L += (X[e[0]] - X[e[1]]).norm();
    cell_ = edges_.empty() ? 1e-2 : L / (double)edges_.size();
    // fixed blocks
    rows_.assign(n, {});
    auto add = [&](int i, int j) { rows_[j].push_back(i); };
    for (int i = 0; i < n; ++i) add(i, i);
    for (size_t k = 0; k < bend_row_.size(); ++k) add(bend_row_[k], bend_col_[k]);
    for (const auto& t : tris_)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) add(t[a], t[b]);
    rebuild_pattern();
}

void Engine::rebuild_pattern() {
    for (const auto& [i, j] : missing_) rows_[j].push_back(i);
    missing_.clear();
    rank_.clear();
    std::vector<int> outer(3 * n + 1, 0);
    for (int j = 0; j < n; ++j) {
        auto& r = rows_[j];
        std::sort(r.begin(), r.end());
        r.erase(std::unique(r.begin(), r.end()), r.end());
        for (size_t k = 0; k < r.size(); ++k) rank_[(long long)r[k] * n + j] = (int)k;
        for (int l = 0; l < 3; ++l) outer[3 * j + l + 1] = 3 * (int)r.size();
    }
    for (int c = 0; c < 3 * n; ++c) outer[c + 1] += outer[c];
    H_ = SpMat(3 * n, 3 * n);
    H_.resizeNonZeros(outer[3 * n]);
    std::copy(outer.begin(), outer.end(), H_.outerIndexPtr());
    for (int j = 0; j < n; ++j)
        for (int l = 0; l < 3; ++l) {
            int* in = H_.innerIndexPtr() + outer[3 * j + l];
            for (size_t k = 0; k < rows_[j].size(); ++k)
                for (int kk = 0; kk < 3; ++kk) in[3 * k + kk] = 3 * rows_[j][k] + kk;
        }
    tri_rank_.resize(9 * tris_.size());
    for (size_t e = 0; e < tris_.size(); ++e)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) tri_rank_[9 * e + 3 * a + b] = rank_.at((long long)tris_[e][a] * n + tris_[e][b]);
    bend_rank_.resize(bend_row_.size());
    for (size_t k = 0; k < bend_row_.size(); ++k) bend_rank_[k] = rank_.at((long long)bend_row_[k] * n + bend_col_[k]);
    pattern_dirty_ = true;     // the factorisation must analyse the new pattern
    factored_ = false;
}

int Engine::block_rank(int i, int j) {
    auto it = rank_.find((long long)i * n + j);
    if (it == rank_.end()) { missing_.emplace_back(i, j); return -1; }
    return it->second;
}

int Engine::add_obstacle(const Obstacle& o) {
    obst_off_.push_back(n_all());
    obst_.push_back(o);
    return (int)obst_.size() - 1;
}

int Engine::n_all() const {
    int k = n;
    for (const auto& o : obst_) k += (int)o.V.size();
    return k;
}

void Engine::all_positions(const std::vector<Vec3>& xx, const std::vector<std::vector<Vec3>>& XO, std::vector<Vec3>& out) const {
    out.assign(xx.begin(), xx.end());
    for (const auto& V : XO) out.insert(out.end(), V.begin(), V.end());
}

void Engine::cparams(const Pair& q, double& xi, double& kap, double& mu) const {
    xi = q.typ == SELF ? p.xi_self : p.xi_obst + obst_[q.ob].radius;
    kap = p.kappa[q.typ];
    mu = p.mu[q.typ];
}

// candidate pairs (the rules of the reference: no obstacle-obstacle pair, no pair sharing a vertex, edge-edge pairs start
// with a cloth edge): cloth triangles and edges in a uniform spatial hash, obstacle primitives brute force (few)
void Engine::pairs(const std::vector<Vec3>& Xa, const std::vector<Vec3>* Xb, double margin, std::vector<Pair>& out) const {
    out.clear();
    const int NA = (int)Xa.size();
    std::vector<Vec3> lo(NA), hi(NA);
    for (int i = 0; i < NA; ++i) {
        lo[i] = Xb ? Xa[i].cwiseMin((*Xb)[i]) : Xa[i];
        hi[i] = Xb ? Xa[i].cwiseMax((*Xb)[i]) : Xa[i];
    }
    const double c = cell_, inv = 1.0 / c;
    auto cidx = [&](double v) { return (long long)std::floor(v * inv); };
    auto key = [](long long a, long long b, long long d) { return ((a & 0x1FFFFF) << 42) | ((b & 0x1FFFFF) << 21) | (d & 0x1FFFFF); };
    struct Entry { long long k; int id; };
    // boxes spanning more than MAXC cells (a large step) are not hashed: they are tested against everything (brute force)
    const long long MAXC = 512;
    auto ncells = [&](const Vec3& l, const Vec3& h, double mg) {
        long long n3 = 1;
        for (int d = 0; d < 3; ++d) n3 *= cidx(h[d] + mg) - cidx(l[d] - mg) + 1;
        return n3;
    };
    std::vector<int> bigT, bigE;
    auto build = [&](const std::vector<std::pair<Vec3, Vec3>>& boxes, std::vector<Entry>& grid, std::vector<int>& big) {
        grid.clear();
        big.clear();
        for (int id = 0; id < (int)boxes.size(); ++id) {
            const auto& [l, h] = boxes[id];
            if (ncells(l, h, 0.0) > MAXC) { big.push_back(id); continue; }
            for (long long a = cidx(l[0]); a <= cidx(h[0]); ++a)
                for (long long b = cidx(l[1]); b <= cidx(h[1]); ++b)
                    for (long long d = cidx(l[2]); d <= cidx(h[2]); ++d) grid.push_back({key(a, b, d), id});
        }
        std::sort(grid.begin(), grid.end(), [](const Entry& x, const Entry& y) { return x.k < y.k || (x.k == y.k && x.id < y.id); });
    };
    auto query = [&](const std::vector<Entry>& grid, const std::vector<int>& big, int nprim, const Vec3& l, const Vec3& h,
                     std::vector<int>& stamp, int tag, std::vector<int>& outv) {
        outv.clear();
        if (ncells(l, h, margin) > MAXC) {          // large query box: all primitives
            for (int id = 0; id < nprim; ++id) outv.push_back(id);
            return;
        }
        for (int id : big)
            if (stamp[id] != tag) { stamp[id] = tag; outv.push_back(id); }
        for (long long a = cidx(l[0] - margin); a <= cidx(h[0] + margin); ++a)
            for (long long b = cidx(l[1] - margin); b <= cidx(h[1] + margin); ++b)
                for (long long d = cidx(l[2] - margin); d <= cidx(h[2] + margin); ++d) {
                    const long long k = key(a, b, d);
                    auto it = std::lower_bound(grid.begin(), grid.end(), k, [](const Entry& e, long long kk) { return e.k < kk; });
                    for (; it != grid.end() && it->k == k; ++it)
                        if (stamp[it->id] != tag) { stamp[it->id] = tag; outv.push_back(it->id); }
                }
    };
    auto overlap = [&](const Vec3& l1, const Vec3& h1, const Vec3& l2, const Vec3& h2) {
        for (int d = 0; d < 3; ++d)
            if (!(l1[d] <= h2[d] + margin && h1[d] >= l2[d] - margin)) return false;
        return true;
    };
    // cloth triangles and edges
    const int T = (int)tris_.size(), E = (int)edges_.size();
    std::vector<std::pair<Vec3, Vec3>> tb(T), eb(E);
    for (int k = 0; k < T; ++k) {
        const auto& t = tris_[k];
        tb[k] = {lo[t[0]].cwiseMin(lo[t[1]]).cwiseMin(lo[t[2]]), hi[t[0]].cwiseMax(hi[t[1]]).cwiseMax(hi[t[2]])};
    }
    for (int k = 0; k < E; ++k) eb[k] = {lo[edges_[k][0]].cwiseMin(lo[edges_[k][1]]), hi[edges_[k][0]].cwiseMax(hi[edges_[k][1]])};
    std::vector<Entry> gt, ge;
    std::vector<int> st(T, -1), se(E, -1), found;
    build(tb, gt, bigT);
    build(eb, ge, bigE);
    // obstacle primitives
    struct OP { std::array<int, 3> v; int body; Vec3 lo, hi; };
    std::vector<OP> otr, oed;
    for (size_t k = 0; k < obst_.size(); ++k) {
        const int off = obst_off_[k];
        const Vec3 rt = Vec3::Constant(obst_[k].radius);       // rounded obstacles: the boxes grow by the radius
        for (const auto& t : obst_[k].tris) {
            const int a = t[0] + off, b = t[1] + off, d = t[2] + off;
            otr.push_back({{a, b, d}, (int)k, lo[a].cwiseMin(lo[b]).cwiseMin(lo[d]) - rt, hi[a].cwiseMax(hi[b]).cwiseMax(hi[d]) + rt});
        }
        const Vec3 rr = Vec3::Constant(obst_[k].radius);
        for (const auto& e : obst_[k].edges) {
            const int a = e[0] + off, b = e[1] + off;
            oed.push_back({{a, b, -1}, (int)k, lo[a].cwiseMin(lo[b]) - rr, hi[a].cwiseMax(hi[b]) + rr});
        }
    }
    // point-triangle: cloth points against cloth (self) triangles and convex obstacles; obstacle points against cloth triangles.
    // Parallel over fixed chunks of the index range, the chunks concatenated in order: the pair list (and every sum over it)
    // is the same for any number of threads.
    const int NCH = 64;
    std::vector<std::vector<Pair>> pch(NCH), ech(NCH);
#pragma omp parallel num_threads(std::max(threads, 1))
    {
        std::vector<int> stl(T, -1), sel(E, -1), fl;
#pragma omp for schedule(static)
        for (int c = 0; c < NCH; ++c) {
            auto& outc = pch[c];
            const int i0 = (int)((long long)NA * c / NCH), i1 = (int)((long long)NA * (c + 1) / NCH);
            for (int i = i0; i < i1; ++i) {
        int pb = -1;
        for (int k = (int)obst_.size() - 1; k >= 0 && i >= n; --k) if (i >= obst_off_[k]) { pb = k; break; }
        if (pb >= 0 && obst_[pb].tris.empty()) continue;     // capsule axis ends are not surface points
        const Vec3 rp = Vec3::Constant(pb >= 0 ? obst_[pb].radius : 0.0);
        const Vec3 li = lo[i] - rp, hi_i = hi[i] + rp;
        if (pb >= 0 || p.self_contact) {
            query(gt, bigT, T, li, hi_i, stl, i, fl);
            std::sort(fl.begin(), fl.end());
            for (int j : fl) {
                const auto& t = tris_[j];
                if (!overlap(li, hi_i, tb[j].first, tb[j].second)) continue;
                if (t[0] == i || t[1] == i || t[2] == i) continue;
                outc.push_back(Pair{0, {i, t[0], t[1], t[2]}, pb < 0 ? SELF : obst_[pb].kind, pb});
            }
        }
        if (pb < 0) {
            // cloth point against a convex obstacle as a whole (distance to its surface = the smallest point-triangle distance):
            // one barrier per point and obstacle, no double count at the face diagonals and box edges
            for (size_t k = 0; k < obst_.size(); ++k) {
                if (obst_[k].tris.empty()) continue;
                Vec3 ol = Vec3::Constant(1e300), oh = Vec3::Constant(-1e300);
                for (size_t j = 0; j < obst_[k].V.size(); ++j) { ol = ol.cwiseMin(lo[obst_off_[k] + j]); oh = oh.cwiseMax(hi[obst_off_[k] + j]); }
                const Vec3 rr = Vec3::Constant(obst_[k].radius);
                if (overlap(lo[i], hi[i], ol - rr, oh + rr)) outc.push_back(Pair{3, {i, i, i, i}, obst_[k].kind, (int)k});
            }
            for (const auto& o : oed)      // cloth points against capsule axes
                if (obst_[o.body].tris.empty() && overlap(lo[i], hi[i], o.lo, o.hi))
                    outc.push_back(Pair{2, {i, o.v[0], o.v[1], o.v[1]}, obst_[o.body].kind, o.body});
        }
                }
        }
#pragma omp for schedule(static)
        for (int c = 0; c < NCH; ++c) {
            auto& outc = ech[c];
            const int a0 = (int)((long long)E * c / NCH), a1 = (int)((long long)E * (c + 1) / NCH);
            for (int a = a0; a < a1; ++a) {
                const auto& ea = edges_[a];
        if (p.self_contact) {
            query(ge, bigE, E, eb[a].first, eb[a].second, sel, a, fl);
            std::sort(fl.begin(), fl.end());
            for (int b : fl) {
                if (b <= a) continue;
                const auto& e2 = edges_[b];
                if (!overlap(eb[a].first, eb[a].second, eb[b].first, eb[b].second)) continue;
                if (ea[0] == e2[0] || ea[0] == e2[1] || ea[1] == e2[0] || ea[1] == e2[1]) continue;
                outc.push_back(Pair{1, {ea[0], ea[1], e2[0], e2[1]}, SELF, -1});
            }
        }
        for (const auto& o : oed)
            if (overlap(eb[a].first, eb[a].second, o.lo, o.hi))
                outc.push_back(Pair{1, {ea[0], ea[1], o.v[0], o.v[1]}, obst_[o.body].kind, o.body});
                }
        }
    }
    for (auto& v : pch) out.insert(out.end(), v.begin(), v.end());
    for (auto& v : ech) out.insert(out.end(), v.begin(), v.end());
}

double Engine::ee_eps(const Pair& q, const std::vector<Vec3>& X) const {
    // 1e-3 |e0|^2 |e1|^2 with rest lengths (cloth edges) or the current lengths (rigid obstacle edges)
    auto len2 = [&](int a, int b) {
        return (a < n && b < n) ? (X0_[a] - X0_[b]).squaredNorm() : (X[a] - X[b]).squaredNorm();
    };
    return 1e-3 * len2(q.idx[0], q.idx[1]) * len2(q.idx[2], q.idx[3]);
}

Pair Engine::resolve(const Pair& q, const std::vector<Vec3>& X, Eigen::Vector4d& w, double& d) const {
    // kind 3 (point against a convex obstacle): the obstacle triangle with the smallest distance, as a point-triangle pair
    if (q.kind != 3) {
        Vec3 X4[4] = {X[q.idx[0]], X[q.idx[1]], X[q.idx[2]], X[q.idx[3]]};
        w = pair_weights(q.kind, X4);
        d = wsum(w, X4).norm();
        return q;
    }
    const int off = obst_off_[q.ob];
    Pair best = q;
    d = std::numeric_limits<double>::infinity();
    for (const auto& t : obst_[q.ob].tris) {
        Vec3 X4[4] = {X[q.idx[0]], X[t[0] + off], X[t[1] + off], X[t[2] + off]};
        const Eigen::Vector4d wt = pair_weights(0, X4);
        const double dt = wsum(wt, X4).norm();
        if (dt < d) { d = dt; w = wt; best = Pair{0, {q.idx[0], t[0] + off, t[1] + off, t[2] + off}, q.typ, q.ob}; }
    }
    return best;
}

double Engine::accd_convex(const Pair& q, const std::vector<Vec3>& X, const std::vector<Vec3>& P, double xi, double s, double tmax) const {
    // additive CCD of a point against a moving convex obstacle (distance = smallest point-triangle distance); the bound of the
    // relative motion of the closest points is |P_point| + max |P_vertex|
    const int off = obst_off_[q.ob], nv = (int)obst_[q.ob].V.size();
    double pm = 0.0;
    for (int j = 0; j < nv; ++j) pm = std::max(pm, P[off + j].norm());
    const double lp = P[q.idx[0]].norm() + pm;
    if (lp <= 0.0) return tmax;
    auto dist = [&](double tt) {
        double dm = std::numeric_limits<double>::infinity();
        const Vec3 pt = X[q.idx[0]] + tt * P[q.idx[0]];
        for (const auto& t : obst_[q.ob].tris) {
            Vec3 X4[4] = {pt, X[t[0] + off] + tt * P[t[0] + off], X[t[1] + off] + tt * P[t[1] + off], X[t[2] + off] + tt * P[t[2] + off]};
            dm = std::min(dm, pair_distance(0, X4));
        }
        return dm;
    };
    double dd = dist(0.0);
    const double g = s * (dd - xi);
    double t = 0.0, tl = (1.0 - s) * (dd - xi) / lp;
    for (int it = 0; it < 100000; ++it) {
        dd = dist(t + tl);
        if (t > 0.0 && dd - xi < g) break;
        t += tl;
        if (t >= tmax) return tmax;
        tl = 0.9 * (dd - xi) / lp;
    }
    return t;
}

void Engine::lag_friction(const std::vector<Vec3>& Xall) {
    fric_.clear();
    std::vector<Pair> P;
    pairs(Xall, nullptr, p.dhat + p.xi_self, P);
    for (const auto& q0 : P) {
        double xi, kap, mu, d;
        Eigen::Vector4d w;
        const Pair q = resolve(q0, Xall, w, d);
        cparams(q, xi, kap, mu);
        Vec3 X4[4] = {Xall[q.idx[0]], Xall[q.idx[1]], Xall[q.idx[2]], Xall[q.idx[3]]};
        const Vec3 r = wsum(w, X4);
        if (d - xi >= p.dhat || mu <= 0.0) continue;
        double b, b1, b2;
        barrier(d - xi, p.dhat, b, b1, b2);
        double mol = 1.0;
        if (q.kind == 1) {
            double dm;
            Eigen::Matrix<double, 12, 1> dc;
            mol = ee_mollifier(X4, ee_eps(q, Xall), dm, dc);
        }
        const double lam = -kap * b1 * mol;
        const Vec3 nrm = r / d;
        const Vec3 a = std::abs(nrm[0]) < 0.9 ? Vec3(1, 0, 0) : Vec3(0, 1, 0);
        Vec3 t1 = nrm.cross(a);
        t1 /= t1.norm();
        Fric f;
        f.idx = q.idx;
        f.w = w;
        f.T.col(0) = t1;
        f.T.col(1) = nrm.cross(t1);
        f.ml = mu * lam;
        fric_.push_back(f);
    }
}

void Engine::drag_setup(const std::vector<Vec3>& xn) {
    dn_.resize(tris_.size());
    dA_.resize(tris_.size());
    for (size_t e = 0; e < tris_.size(); ++e) {
        const auto& t = tris_[e];
        const Vec3 nr = (xn[t[1]] - xn[t[0]]).cross(xn[t[2]] - xn[t[0]]);
        const double A = 0.5 * nr.norm();
        dA_[e] = A;
        dn_[e] = nr / (2.0 * A);
    }
}

double Engine::membrane_energy(const std::vector<Vec3>& xx) const {
    double e = 0.0;
    for (size_t k = 0; k < tris_.size(); ++k) {
        const auto& t = tris_[k];
        const double* D = &Dm_[4 * k];
        const Vec3 d1 = xx[t[1]] - xx[t[0]], d2 = xx[t[2]] - xx[t[0]];
        const Vec3 f0 = d1 * D[0] + d2 * D[2], f1 = d1 * D[1] + d2 * D[3];
        const double E11 = 0.5 * (f0.dot(f0) - 1.0), E22 = 0.5 * (f1.dot(f1) - 1.0), E12 = 0.5 * f0.dot(f1);
        e += A0_[k] * (0.5 * p.C11 * E11 * E11 + 0.5 * p.C22 * E22 * E22 + p.C12 * E11 * E22 + 2.0 * p.C33 * E12 * E12);
    }
    return e;
}

double Engine::bending_energy(const std::vector<Vec3>& xx) const {
    double e = 0.0;
    for (size_t k = 0; k < bend_row_.size(); ++k) e += 0.5 * bend_val_[k] * xx[bend_row_[k]].dot(xx[bend_col_[k]]);
    return e;
}

double Engine::gravity_energy(const std::vector<Vec3>& xx) const {
    double e = 0.0;
    for (int i = 0; i < n; ++i) e -= m_[i] * p.g.dot(xx[i]);
    return e;
}

double Engine::kinetic_energy() const {
    double e = 0.0;
    for (int i = 0; i < n; ++i) e += 0.5 * m_[i] * v[i].squaredNorm();
    return e;
}

double Engine::energy(const std::vector<Vec3>& xx, const std::vector<std::vector<Vec3>>& XO, const std::vector<Vec3>& xn,
                      const std::vector<std::vector<Vec3>>& XOn, const std::vector<Vec3>& xt, double h, bool hess,
                      Eigen::VectorXd* g, const std::vector<Pair>& C, StepInfo* info) {
    const auto t0 = Clock::now();
    std::vector<Vec3> Xall, Xalln;
    all_positions(xx, XO, Xall);
    all_positions(xn, XOn, Xalln);
    const int NA = (int)Xall.size();
    if (g) g->setZero(3 * NA);
    if (hess) Hloc_.clear();
    // ---- contacts
    double ec = 0.0;
    int n_act = 0;
    if (hess) s_min_ = std::numeric_limits<double>::infinity();
    // pair values in parallel (each pair on its own), then summed in the order of the list: the same for any number of threads
    struct CR { char state; Pair q; Eigen::Vector4d w; Vec3 u; double s, kap, b, b1, b2, m, dm; Eigen::Matrix<double, 12, 1> dc; };
    std::vector<CR> cr(C.size());
    const long long NCP = (long long)C.size();
#pragma omp parallel for schedule(static) num_threads(std::max(threads, 1))
    for (long long k = 0; k < NCP; ++k) {
        double xi, kap, mu, d;
        Eigen::Vector4d w;
        const Pair q = resolve(C[k], Xall, w, d);
        cparams(q, xi, kap, mu);
        CR& o = cr[k];
        o.state = 0;
        const double s = d - xi;
        if (s >= p.dhat) continue;
        if (s <= 0.0) { o.state = 2; continue; }
        Vec3 X4[4] = {Xall[q.idx[0]], Xall[q.idx[1]], Xall[q.idx[2]], Xall[q.idx[3]]};
        o.state = 1; o.q = q; o.w = w; o.u = wsum(w, X4) / d; o.s = s; o.kap = kap;
        barrier(s, p.dhat, o.b, o.b1, o.b2);
        o.m = 1.0; o.dm = 0.0;
        if (q.kind == 1) o.m = ee_mollifier(X4, ee_eps(q, Xall), o.dm, o.dc);
    }
    for (const auto& o : cr) {
        if (o.state == 2) return std::numeric_limits<double>::infinity();
        if (o.state != 1) continue;
        const Pair& q = o.q;
        const double s = o.s, kap = o.kap, b = o.b, b1 = o.b1, b2 = o.b2;
        const Eigen::Vector4d& w = o.w;
        const Vec3& u = o.u;
        ++n_act;
        if (s < s_min_) { s_min_ = s; smin_typ_ = q.typ * 10 + q.kind; }
        // energy m kap b: exact gradient; Hessian m kap b'' J J^T (positive semi-definite part)
        ec += o.m * kap * b;
        if (g)
            for (int i = 0; i < 4; ++i) {
                g->segment<3>(3 * q.idx[i]) += o.m * kap * b1 * w[i] * u;
                if (o.dm != 0.0) g->segment<3>(3 * q.idx[i]) += kap * b * o.dm * o.dc.segment<3>(3 * i);
            }
        if (hess) {
            Eigen::Matrix<double, 12, 1> J;
            for (int i = 0; i < 4; ++i) J.segment<3>(3 * i) = w[i] * u;
            Hloc_.emplace_back(q.idx, (o.m * kap * b2) * (J * J.transpose()));
        }
    }
    const double eps = p.eps_v * h;
    for (const auto& f : fric_) {
        Vec3 dr = Vec3::Zero();
        for (int i = 0; i < 4; ++i) dr += f.w[i] * (Xall[f.idx[i]] - Xalln[f.idx[i]]);
        const Eigen::Vector2d du = f.T.transpose() * dr;
        const double y = du.norm();
        double f0, f1y, f1p;
        if (y < eps) {
            f0 = -y * y * y / (3 * eps * eps) + y * y / eps + eps / 3.0;
            f1y = 2.0 / eps - y / (eps * eps);
            f1p = 2.0 / eps - 2.0 * y / (eps * eps);
        } else {
            f0 = y; f1y = 1.0 / y; f1p = 0.0;
        }
        ec += f.ml * f0;
        const Vec3 gt = f.T * (f.ml * f1y * du);
        if (g)
            for (int i = 0; i < 4; ++i) g->segment<3>(3 * f.idx[i]) += f.w[i] * gt;
        if (hess) {
            Eigen::Vector2d uh = y > 0 ? Eigen::Vector2d(du / y) : Eigen::Vector2d::Zero();
            const Eigen::Matrix2d Ht = f.ml * (f1p * uh * uh.transpose() + f1y * (Eigen::Matrix2d::Identity() - uh * uh.transpose()));
            const Mat3 H3 = f.T * Ht * f.T.transpose();
            Mat12 Hl;
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) Hl.block<3, 3>(3 * i, 3 * j) = f.w[i] * f.w[j] * H3;
            Hloc_.emplace_back(f.idx, Hl);
        }
    }
    n_active_ = n_act;
    if (info) { info->t_contact += secs(t0); info->n_energy++; }
    const auto t1 = Clock::now();
    if (hess) {   // contact blocks missing from the pattern: add them and rebuild
        for (const auto& [idx, Hl] : Hloc_)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    if (idx[i] < n && idx[j] < n) block_rank(idx[i], idx[j]);
        if (!missing_.empty()) rebuild_pattern();
        std::fill(H_.valuePtr(), H_.valuePtr() + H_.nonZeros(), 0.0);
    }
    // ---- inertia, gravity
    double e = 0.0;
    for (int i = 0; i < n; ++i) {
        const Vec3 dx = xx[i] - xt[i];
        e += 0.5 / (h * h) * m_[i] * dx.squaredNorm() - m_[i] * p.g.dot(xx[i]);
        if (g) g->segment<3>(3 * i) += m_[i] * dx / (h * h) - m_[i] * p.g;
        if (hess) {
            double* b = hv(i, rank_.at((long long)i * n + i));
            const int ld = 3 * (int)rows_[i].size();
            for (int k = 0; k < 3; ++k) b[k * ld + k] += m_[i] / (h * h);
        }
    }
    // ---- bending (constant matrix)
    for (size_t k = 0; k < bend_row_.size(); ++k) {
        const int r = bend_row_[k], c = bend_col_[k];
        const double q = bend_val_[k];
        e += 0.5 * q * xx[r].dot(xx[c]);
        if (g) g->segment<3>(3 * r) += q * xx[c];
        if (hess) {
            double* b = hv(c, bend_rank_[k]);
            const int ld = 3 * (int)rows_[c].size();
            for (int kk = 0; kk < 3; ++kk) b[kk * ld + kk] += q;
        }
    }
    // ---- membrane (orthotropic StVK): element values in parallel, then summed and scattered in element order (the same for
    // any number of threads)
    const double C11 = p.C11, C22 = p.C22, C12 = p.C12, C33 = p.C33;
    const long long NT = (long long)tris_.size();
    std::vector<double> me(NT), mg(g ? 6 * NT : 0), mh(hess ? 81 * NT : 0);
#pragma omp parallel for schedule(static) num_threads(std::max(threads, 1))
    for (long long k = 0; k < NT; ++k) {
        const auto& t = tris_[k];
        const double* D = &Dm_[4 * k];
        const double A0 = A0_[k];
        const Vec3 d1 = xx[t[1]] - xx[t[0]], d2 = xx[t[2]] - xx[t[0]];
        Eigen::Matrix<double, 3, 2> F;
        F.col(0) = d1 * D[0] + d2 * D[2];
        F.col(1) = d1 * D[1] + d2 * D[3];
        const double E11 = 0.5 * (F.col(0).dot(F.col(0)) - 1.0), E22 = 0.5 * (F.col(1).dot(F.col(1)) - 1.0);
        const double E12 = 0.5 * F.col(0).dot(F.col(1));
        me[k] = A0 * (0.5 * C11 * E11 * E11 + 0.5 * C22 * E22 * E22 + C12 * E11 * E22 + 2.0 * C33 * E12 * E12);
        if (!g) continue;
        Eigen::Matrix2d S;
        S(0, 0) = C11 * E11 + C12 * E22;
        S(1, 1) = C12 * E11 + C22 * E22;
        S(0, 1) = S(1, 0) = 2.0 * C33 * E12;
        const Eigen::Matrix<double, 3, 2> Pk = F * S;
        Eigen::Matrix2d Dm;
        Dm << D[0], D[1], D[2], D[3];
        const Eigen::Matrix<double, 3, 2> G = A0 * Pk * Dm.transpose();
        for (int c = 0; c < 2; ++c)
            for (int kk = 0; kk < 3; ++kk) mg[6 * k + 3 * c + kk] = G(kk, c);
        if (!hess) continue;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(S);
        const Eigen::Vector2d lam = es.eigenvalues().cwiseMax(0.0);
        const Eigen::Matrix2d Sp = es.eigenvectors() * lam.asDiagonal() * es.eigenvectors().transpose();
        double r[3][2] = {{-(D[0] + D[2]), -(D[1] + D[3])}, {D[0], D[1]}, {D[2], D[3]}};
        double dE[3][3][3];
        for (int a = 0; a < 3; ++a)
            for (int kk = 0; kk < 3; ++kk) {
                const double fk0 = F(kk, 0), fk1 = F(kk, 1);
                dE[a][kk][0] = r[a][0] * fk0;
                dE[a][kk][1] = r[a][1] * fk1;
                dE[a][kk][2] = 0.5 * (fk0 * r[a][1] + fk1 * r[a][0]);
            }
        // drag part of the same blocks
        Mat3 hf = Mat3::Zero();
        if (p.drag) {
            const Vec3 vbar = ((xx[t[0]] - xn[t[0]]) / h + (xx[t[1]] - xn[t[1]]) / h + (xx[t[2]] - xn[t[2]]) / h) / 3.0;
            const double sv = vbar.dot(dn_[k]);
            hf = (p.rho_air * p.Cd * dA_[k] * std::abs(sv) / (9.0 * h)) * dn_[k] * dn_[k].transpose();
        }
        double* hk = &mh[81 * k];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                const double geo = r[a][0] * (Sp(0, 0) * r[b][0] + Sp(0, 1) * r[b][1]) + r[a][1] * (Sp(1, 0) * r[b][0] + Sp(1, 1) * r[b][1]);
                for (int kk = 0; kk < 3; ++kk)
                    for (int l = 0; l < 3; ++l) {
                        const double* u = dE[a][kk];
                        const double* w = dE[b][l];
                        double val = C11 * u[0] * w[0] + C12 * u[0] * w[1] + C12 * u[1] * w[0] + C22 * u[1] * w[1] + 4.0 * C33 * u[2] * w[2];
                        if (kk == l) val += geo;
                        hk[27 * a + 9 * b + 3 * kk + l] = A0 * val + hf(kk, l);
                    }
            }
    }
    for (long long k = 0; k < NT; ++k) {
        const auto& t = tris_[k];
        e += me[k];
        if (!g) continue;
        const Vec3 G0(mg[6 * k], mg[6 * k + 1], mg[6 * k + 2]), G1(mg[6 * k + 3], mg[6 * k + 4], mg[6 * k + 5]);
        g->segment<3>(3 * t[1]) += G0;
        g->segment<3>(3 * t[2]) += G1;
        g->segment<3>(3 * t[0]) += -G0 - G1;
        if (!hess) continue;
        const double* hk = &mh[81 * k];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                double* blk = hv(t[b], tri_rank_[9 * k + 3 * a + b]);
                const int ld = 3 * (int)rows_[t[b]].size();
                for (int kk = 0; kk < 3; ++kk)
                    for (int l = 0; l < 3; ++l) blk[l * ld + kk] += hk[27 * a + 9 * b + 3 * kk + l];
            }
    }
    // ---- drag energy and gradient
    if (p.drag) {
        for (size_t k = 0; k < tris_.size(); ++k) {
            const auto& t = tris_[k];
            const Vec3 vbar = ((xx[t[0]] - xn[t[0]]) / h + (xx[t[1]] - xn[t[1]]) / h + (xx[t[2]] - xn[t[2]]) / h) / 3.0;
            const double s = vbar.dot(dn_[k]);
            const double c = p.rho_air * p.Cd * dA_[k];
            e += h * c / 6.0 * std::abs(s) * std::abs(s) * std::abs(s);
            if (!g) continue;
            const Vec3 gf = (c / 6.0 * s * std::abs(s)) * dn_[k];
            for (int a = 0; a < 3; ++a) g->segment<3>(3 * t[a]) += gf;
        }
    }
    if (hess)   // contact blocks of the cloth part
        for (const auto& [idx, Hl] : Hloc_)
            for (int i = 0; i < 4; ++i) {
                if (idx[i] >= n) continue;
                for (int j = 0; j < 4; ++j) {
                    if (idx[j] >= n) continue;
                    double* blk = hv(idx[j], rank_.at((long long)idx[i] * n + idx[j]));
                    const int ld = 3 * (int)rows_[idx[j]].size();
                    for (int kk = 0; kk < 3; ++kk)
                        for (int l = 0; l < 3; ++l) blk[l * ld + kk] += Hl(3 * i + kk, 3 * j + l);
                }
            }
    if (info) info->t_assemble += secs(t1);
    return e + ec;
}

double Engine::ccd(const std::vector<Vec3>& Xall, const std::vector<Vec3>& Pall, const std::vector<Pair>& C) const {
    // the smallest conservative time of impact over the pairs (each with tmax 1: the minimum does not depend on the order or the
    // number of threads)
    double alpha = 1.0;
    const long long NC = (long long)C.size();
#pragma omp parallel for schedule(dynamic, 256) reduction(min : alpha) num_threads(std::max(threads, 1))
    for (long long k = 0; k < NC; ++k) {
        const Pair& q = C[k];
        double xi, kap, mu;
        cparams(q, xi, kap, mu);
        if (q.kind == 3) { alpha = std::min(alpha, accd_convex(q, Xall, Pall, xi, 0.1, 1.0)); continue; }
        Vec3 X4[4] = {Xall[q.idx[0]], Xall[q.idx[1]], Xall[q.idx[2]], Xall[q.idx[3]]};
        Vec3 P4[4] = {Pall[q.idx[0]], Pall[q.idx[1]], Pall[q.idx[2]], Pall[q.idx[3]]};
        alpha = std::min(alpha, accd(q.kind, X4, P4, xi, 0.1, 1.0));
    }
    return alpha;
}

double Engine::system_energy(const std::vector<Vec3>& xx, const std::vector<Vec3>& vv, const std::vector<std::vector<Vec3>>& XO,
                             const std::vector<Pair>& C) const {
    // kinetic + gravity + membrane + bending + contact barrier
    double e = membrane_energy(xx) + bending_energy(xx) + gravity_energy(xx);
    for (int i = 0; i < n; ++i) e += 0.5 * m_[i] * vv[i].squaredNorm();
    std::vector<Vec3> Xall;
    all_positions(xx, XO, Xall);
    for (const auto& q0 : C) {
        double xi, kap, mu, d;
        Eigen::Vector4d w;
        const Pair q = resolve(q0, Xall, w, d);
        cparams(q, xi, kap, mu);
        const double s = d - xi;
        if (s >= p.dhat || s <= 0.0) continue;
        double b, b1, b2;
        barrier(s, p.dhat, b, b1, b2);
        double mol = 1.0;
        if (q.kind == 1) {
            Vec3 X4[4] = {Xall[q.idx[0]], Xall[q.idx[1]], Xall[q.idx[2]], Xall[q.idx[3]]};
            double dm;
            Eigen::Matrix<double, 12, 1> dc;
            mol = ee_mollifier(X4, ee_eps(q, Xall), dm, dc);
        }
        e += mol * kap * b;
    }
    return e;
}

void Engine::work_parts(const std::vector<Vec3>& xx, const std::vector<std::vector<Vec3>>& XO, const std::vector<Vec3>& xhat,
                        const std::vector<std::vector<Vec3>>& XOhat, double heff, const std::vector<Pair>& C,
                        Eigen::VectorXd& gd, Eigen::VectorXd& gf, Eigen::VectorXd& gb) const {
    // gradients of the drag dissipation (cloth), the friction potential and the barrier (all vertices) at the end of the step
    std::vector<Vec3> Xall, Xhat;
    all_positions(xx, XO, Xall);
    all_positions(xhat, XOhat, Xhat);
    const int NA = (int)Xall.size();
    gd.setZero(3 * n);
    gf.setZero(3 * NA);
    gb.setZero(3 * NA);
    for (const auto& q0 : C) {
        double xi, kap, mu, d;
        Eigen::Vector4d w;
        const Pair q = resolve(q0, Xall, w, d);
        cparams(q, xi, kap, mu);
        Vec3 X4[4] = {Xall[q.idx[0]], Xall[q.idx[1]], Xall[q.idx[2]], Xall[q.idx[3]]};
        const Vec3 r = wsum(w, X4);
        const double s = d - xi;
        if (s >= p.dhat || s <= 0.0) continue;
        double b, b1, b2;
        barrier(s, p.dhat, b, b1, b2);
        double mol = 1.0, dm = 0.0;
        Eigen::Matrix<double, 12, 1> dc;
        if (q.kind == 1) mol = ee_mollifier(X4, ee_eps(q, Xall), dm, dc);
        for (int i = 0; i < 4; ++i) {
            gb.segment<3>(3 * q.idx[i]) += mol * kap * b1 * w[i] * r / d;
            if (dm != 0.0) gb.segment<3>(3 * q.idx[i]) += kap * b * dm * dc.segment<3>(3 * i);
        }
    }
    const double eps = p.eps_v * heff;
    for (const auto& f : fric_) {
        Vec3 dr = Vec3::Zero();
        for (int i = 0; i < 4; ++i) dr += f.w[i] * (Xall[f.idx[i]] - Xhat[f.idx[i]]);
        const Eigen::Vector2d du = f.T.transpose() * dr;
        const double y = du.norm();
        const double f1y = y < eps ? 2.0 / eps - y / (eps * eps) : 1.0 / y;
        const Vec3 gt = f.T * (f.ml * f1y * du);
        for (int i = 0; i < 4; ++i) gf.segment<3>(3 * f.idx[i]) += f.w[i] * gt;
    }
    if (p.drag)
        for (size_t k = 0; k < tris_.size(); ++k) {
            const auto& t = tris_[k];
            const Vec3 vbar = ((xx[t[0]] - xhat[t[0]]) + (xx[t[1]] - xhat[t[1]]) + (xx[t[2]] - xhat[t[2]])) / (3.0 * heff);
            const double sv = vbar.dot(dn_[k]);
            const Vec3 g = (p.rho_air * p.Cd * dA_[k] / 6.0 * sv * std::abs(sv)) * dn_[k];
            for (int a = 0; a < 3; ++a) gd.segment<3>(3 * t[a]) += g;
        }
}

StepInfo Engine::step(double h, const std::vector<std::vector<Vec3>>& targets, const std::vector<Vec3>& ref_points) {
    StepInfo info;
    const std::vector<Vec3> xn = x;
    std::vector<Vec3> vn = v;
    const bool anyfix = std::any_of(fixed.begin(), fixed.end(), [](char c) { return c != 0; });
    for (int i = 0; i < n && anyfix; ++i)
        if (fixed[i]) vn[i] = Vec3::Zero();      // clamped nodes stay where they are
    std::vector<std::vector<Vec3>> XOn, XOt;
    for (const auto& o : obst_) XOn.push_back(o.V);
    XOt = targets.empty() ? XOn : targets;
    if (XOt.size() != obst_.size()) throw std::invalid_argument("cloth step: one target per obstacle");
    std::vector<std::vector<Vec3>> XO = XOn;
    // time integration: implicit Euler, or variable-step BDF2 (Hairer, Norsett, Wanner, "Solving ODEs I", III.5) written as the
    // same minimisation: with w = h / h_prev, beta = (1 + w) / (1 + 2 w), a = (1 + w)^2 / (1 + 2 w), b = w^2 / (1 + 2 w):
    //   x_hat = a x_n - b x_{n-1},  x_tilde = x_hat + beta h (a v_n - b v_{n-1}),  h_eff = beta h,
    //   v_{n+1} = (x_{n+1} - x_hat) / h_eff;  minimise 1/(2 h_eff^2) |x - x_tilde|_M^2 + Psi(x) + h_eff D((x - x_hat) / h_eff).
    // Implicit Euler on the first step, after set_state without history, and when the step grows more than twofold (w > 2,
    // within the zero-stability bound 1 + sqrt(2) of variable-step BDF2).
    double heff = h, ca = 1.0, cb = 0.0;
    const bool bdf2 = p.bdf2 && has_prev_ && h / hprev_ <= 2.0 + 1e-12;
    if (bdf2) {
        const double w = h / hprev_;
        heff = (1.0 + w) / (1.0 + 2.0 * w) * h;
        ca = (1.0 + w) * (1.0 + w) / (1.0 + 2.0 * w);
        cb = w * w / (1.0 + 2.0 * w);
    }
    info.bdf2 = bdf2;
    std::vector<Vec3> xhat(n), xt(n), Xalln, P0, Xb;
    std::vector<std::vector<Vec3>> XOhat = XOn;
    for (int i = 0; i < n; ++i) {
        xhat[i] = bdf2 ? Vec3(ca * xn[i] - cb * xprev_[i]) : xn[i];
        const Vec3 vt = bdf2 ? Vec3(ca * vn[i] - cb * (fixed.size() && fixed[i] ? Vec3::Zero() : vprev_[i])) : vn[i];
        xt[i] = xhat[i] + heff * vt;
    }
    for (size_t k = 0; k < obst_.size() && bdf2; ++k)
        for (size_t j = 0; j < XOn[k].size(); ++j) XOhat[k][j] = ca * XOn[k][j] - cb * XOprev_[k][j];
    all_positions(xn, XOn, Xalln);
    auto tc = Clock::now();
    lag_friction(Xalln);
    drag_setup(xn);
    P0.resize(Xalln.size());
    for (int i = 0; i < n; ++i) P0[i] = h * vn[i];
    for (size_t k = 0; k < obst_.size(); ++k)
        for (size_t j = 0; j < XO[k].size(); ++j) P0[obst_off_[k] + j] = XOt[k][j] - XO[k][j];
    // candidates over the sweep of the predictor (they cover the first Newton point)
    std::vector<Pair> C;
    Xb.resize(Xalln.size());
    for (size_t i = 0; i < Xalln.size(); ++i) Xb[i] = Xalln[i] + P0[i];
    pairs(Xalln, &Xb, p.dhat + p.xi_self, C);
    Eigen::VectorXd gb0;            // barrier gradient at the start (the work of the moving obstacles by the trapezoidal rule)
    if (p.books) {
        info.E_start = system_energy(xn, vn, XOn, C);       // the predictor's candidates cover the start state
        Eigen::VectorXd gd0, gf0;
        work_parts(xn, XOn, xn, XOn, h, C, gd0, gf0, gb0);
    }
    const double a0 = ccd(Xalln, P0, C);
    if (std::getenv("CLOTH_DEBUG")) std::fprintf(stderr, "predictor a0 %.3e cand %zu\n", a0, C.size());
    info.t_ccd += secs(tc);
    std::vector<Vec3> xx(n);
    for (int i = 0; i < n; ++i) xx[i] = xn[i] + a0 * h * vn[i];
    for (size_t k = 0; k < obst_.size(); ++k)
        for (size_t j = 0; j < XO[k].size(); ++j) XO[k][j] = XO[k][j] + a0 * (XOt[k][j] - XO[k][j]);
    info.alpha_min = a0;
    Eigen::VectorXd g, pvec(3 * n), rhs(3 * n);
    std::vector<Vec3> Xall, Pall, xtry(n);
    llt_.set_threads(threads);
    int n_short = 0;
    for (int it = 0; it < p.max_newton; ++it) {
        const double e = energy(xx, XO, xhat, XOhat, xt, heff, true, &g, C, &info);
        if (!std::isfinite(e)) throw std::runtime_error("cloth step: the start state intersects (a contact distance below its offset)");
        bool arrived = true;
        std::vector<Vec3> dxo;
        for (size_t k = 0; k < obst_.size(); ++k)
            for (size_t j = 0; j < XO[k].size(); ++j) {
                const Vec3 d = XOt[k][j] - XO[k][j];
                if (d.cwiseAbs().maxCoeff() != 0.0) arrived = false;
                dxo.push_back(d);
            }
        if (anyfix) {        // clamped nodes: their rows and columns of the Newton system become the identity, their step zero
            for (int c = 0; c < 3 * n; ++c)
                for (SpMat::InnerIterator itc(H_, c); itc; ++itc)
                    if (fixed[c / 3] || fixed[itc.row() / 3]) itc.valueRef() = (itc.row() == c) ? 1.0 : 0.0;
            for (int i = 0; i < n; ++i)
                if (fixed[i]) g.segment<3>(3 * i).setZero();
        }
        rhs = -g.head(3 * n);
        if (!arrived)
            for (const auto& [idx, Hl] : Hloc_)
                for (int i = 0; i < 4; ++i) {
                    if (idx[i] >= n) continue;
                    for (int j = 0; j < 4; ++j)
                        if (idx[j] >= n) rhs.segment<3>(3 * idx[i]) -= Hl.block<3, 3>(3 * i, 3 * j) * dxo[idx[j] - n];
                }
        for (int i = 0; i < n && anyfix; ++i)
            if (fixed[i]) rhs.segment<3>(3 * i).setZero();
        const auto ts = Clock::now();
        if (pattern_dirty_) { llt_.analyze(H_, 3); pattern_dirty_ = false; }
        if (!llt_.factorize(H_) || llt_.is_ldl()) {
            // round-off broke the Cholesky of the (positive definite) matrix (barrier terms near zero gap make it badly
            // scaled): Newton direction from H + mu I, mu growing from 1e-10 of the largest diagonal entry (Levenberg-
            // Marquardt; only the path of the iterations changes, not the converged solution)
            double dmax = 0.0;
            for (int c = 0; c < 3 * n; ++c) dmax = std::max(dmax, H_.coeff(c, c));
            double mu = 1e-10 * dmax;
            bool ok = false;
            for (int tr = 0; tr < 12 && !ok; ++tr, mu *= 10.0) {
                SpMat Hs = H_;
                for (int c = 0; c < 3 * n; ++c) Hs.coeffRef(c, c) += mu;
                ok = llt_.factorize(Hs) && !llt_.is_ldl();
            }
            info.n_shift++;
            if (!ok) {
                int nn = 0;
                for (int k = 0; k < H_.nonZeros(); ++k) nn += !std::isfinite(H_.valuePtr()[k]);
                throw std::runtime_error("cloth step: Hessian not positive definite (" + std::to_string(nn) + " non-finite entries, "
                                         "largest diagonal " + std::to_string(dmax) + ")");
            }
        }
        factored_ = true;
        pvec = rhs;
        llt_.solve_inplace(pvec.data(), 1);
        info.t_solve += secs(ts);
        const double res = pvec.cwiseAbs().maxCoeff() / h;
        double gmax = 0.0;
        for (int i = 0; i < n; ++i) gmax = std::max(gmax, g.segment<3>(3 * i).norm());
        info.newton = it;
        info.residual = res;
        info.force_residual = gmax;
        if (arrived && res < p.tol_v && gmax < p.tol_f) { info.converged = true; break; }
        all_positions(xx, XO, Xall);
        Pall.assign(Xall.size(), Vec3::Zero());
        for (int i = 0; i < n; ++i) Pall[i] = pvec.segment<3>(3 * i);
        for (size_t j = 0; j < dxo.size(); ++j) Pall[n + j] = dxo[j];
        tc = Clock::now();
        // candidates over the whole Newton step (they cover the line search and the next point)
        Xb.resize(Xall.size());
        for (size_t i = 0; i < Xall.size(); ++i) Xb[i] = Xall[i] + Pall[i];
        pairs(Xall, &Xb, p.dhat + p.xi_self, C);
        double alpha = ccd(Xall, Pall, C);
        info.t_ccd += secs(tc);
        info.alpha_min = std::min(info.alpha_min, alpha);
        // the prescribed obstacle motion is blocked (it would push the cloth through something): the CCD step stays short
        // while the obstacles have not arrived; give up (the caller cuts the step)
        n_short = (!arrived && alpha < 0.05) ? n_short + 1 : 0;
        if (!arrived && (alpha < 1e-6 || n_short >= 3)) {
            info.blocked = true;
            break;
        }
        info.trace.push_back(res);
        info.trace.push_back(alpha);
        if (std::getenv("CLOTH_DEBUG"))
            std::fprintf(stderr, "  it %d res %.3e ccd %.3e arrived %d cand %zu active %d smin %.3e typ %d g %.2e\n", it, res, alpha, (int)arrived, C.size(), n_active_, s_min_, smin_typ_, gmax);
        if (arrived) {
            const auto tl = Clock::now();
            const double gp = g.head(3 * n).dot(pvec);
            bool ok = true;
            double e1 = e;
            while (true) {
                for (int i = 0; i < n; ++i) xtry[i] = xx[i] + alpha * pvec.segment<3>(3 * i);
                e1 = energy(xtry, XO, xhat, XOhat, xt, heff, false, nullptr, C, &info);
                if (e1 <= e + 1e-4 * alpha * gp) break;
                if (alpha < 1e-12) { ok = false; break; }
                alpha *= 0.5;
            }
            info.t_ls += secs(tl);
            // no decrease of the incremental potential is resolvable any more (the line search fails, or the decrease it finds
            // is at the round-off of the potential): converged at round-off when the Newton step is within the step tolerance
            if (res < p.tol_v && (!ok || e - e1 <= 1e-12 * std::abs(e))) { info.converged = true; info.roundoff = true; break; }
        }
        info.trace.push_back(alpha);
        for (int i = 0; i < n; ++i) xx[i] = xx[i] + alpha * pvec.segment<3>(3 * i);
        for (size_t k = 0; k < obst_.size(); ++k)
            for (size_t j = 0; j < XO[k].size(); ++j) XO[k][j] = XO[k][j] + alpha * (XOt[k][j] - XO[k][j]);
        if (!arrived && alpha == 1.0) XO = XOt;
    }
    // energy books of the step (forces at the end of the step times the displacement over the step): air drag, frictional
    // slip, work of the moving obstacles; the rest of the change of the system energy is the integrator's (numerical) share
    for (int i = 0; i < n; ++i) v[i] = (xx[i] - xhat[i]) / heff;
    if (p.books) {
        Eigen::VectorXd gd, gf, gb;
        work_parts(xx, XO, xhat, XOhat, heff, C, gd, gf, gb);
        std::vector<Vec3> Xe, Xs;
        all_positions(xx, XO, Xe);
        all_positions(xn, XOn, Xs);
        for (int i = 0; i < n; ++i) info.W_drag -= gd.segment<3>(3 * i).dot(xx[i] - xn[i]);
        for (size_t i = 0; i < Xe.size(); ++i) info.W_slip -= gf.segment<3>(3 * i).dot(Xe[i] - Xs[i]);
        for (size_t i = n; i < Xe.size(); ++i)
            info.W_obst += (0.5 * (gb0.segment<3>(3 * i) + gb.segment<3>(3 * i)) + gf.segment<3>(3 * i)).dot(Xe[i] - Xs[i]);
    }
    xprev_ = xn;
    vprev_ = vn;
    XOprev_ = XOn;
    hprev_ = h;
    has_prev_ = true;
    x = xx;
    for (size_t k = 0; k < obst_.size(); ++k) obst_[k].V = XO[k];
    t += h;
    if (p.books) info.E_end = system_energy(x, v, XO, C);
    // end-of-step contact gradient (forces on the obstacles); the Hessian blocks of the last Newton system are kept for
    // the condensed tangent
    Eigen::VectorXd gend;
    auto keep = Hloc_;
    energy(x, XO, xhat, XOhat, xt, heff, false, &gend, C, nullptr);
    Hloc_ = std::move(keep);
    for (size_t k = 0; k < obst_.size(); ++k) {
        Vec3 F = Vec3::Zero(), M = Vec3::Zero();
        Vec3 c = Vec3::Zero();
        if (ref_points.size() == obst_.size()) c = ref_points[k];
        else { for (const auto& V : XO[k]) c += V; c /= (double)XO[k].size(); }
        for (size_t j = 0; j < XO[k].size(); ++j) {
            const Vec3 f = -gend.segment<3>(3 * (obst_off_[k] + j));
            F += f;
            M += (XO[k][j] - c).cross(f);
        }
        info.force.push_back(F);
        info.moment.push_back(M);
    }
    info.n_contacts = n_active_;
    return info;
}

Eigen::MatrixXd Engine::condensed_tangent(const std::vector<int>& ks) const {
    // joint stiffness of the forces of the cloth on the obstacles ks against rigid translations of each of them
    const int m = (int)ks.size();
    Eigen::MatrixXd Koo = Eigen::MatrixXd::Zero(3 * m, 3 * m), Kco = Eigen::MatrixXd::Zero(3 * n, 3 * m);
    auto slot = [&](int i) {
        for (int a = 0; a < m; ++a) {
            const int off = obst_off_[ks[a]], nv = (int)obst_[ks[a]].V.size();
            if (i >= off && i < off + nv) return a;
        }
        return -1;
    };
    for (const auto& [idx, Hl] : Hloc_)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                const int b = slot(idx[j]);
                if (b < 0) continue;
                const int a = slot(idx[i]);
                if (a >= 0) Koo.block<3, 3>(3 * a, 3 * b) += Hl.block<3, 3>(3 * i, 3 * j);
                else if (idx[i] < n && !(fixed.size() && fixed[idx[i]])) Kco.block<3, 3>(3 * idx[i], 3 * b) += Hl.block<3, 3>(3 * i, 3 * j);
            }
    if (!factored_) return Koo;
    Eigen::MatrixXd Y = Kco;
    llt_.solve_inplace(Y.data(), 3 * m);
    return Koo - Kco.transpose() * Y;
}

}  // namespace cloth

namespace femn {   // thread count of the supernodal factorisation when none is set (set_threads is always called here)
int num_threads() { return 1; }
}  // namespace femn
