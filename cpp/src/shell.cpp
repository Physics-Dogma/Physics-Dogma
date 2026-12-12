#include "shell.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rsim {

namespace {

inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline void cross3(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

// Plane-stress J2 radial return, see reference.py plane_stress_return.
inline void return_map(double* s, double& ep, const double* tab, int n, double dep, double E, double nu, double& wp) {
    const double G = E / (2 * (1 + nu)), a = E / (1 - nu), s6 = 6 * G;
    const double p = 0.5 * (s[0] + s[1]), q = 0.5 * (s[0] - s[1]), r = s[2];
    const double seq = std::sqrt(p * p + 3 * (q * q + r * r));
    double x = ep / dep;
    int i = (int)std::floor(x);
    i = std::min(std::max(i, 0), n - 2);
    const double sy0 = tab[i] + (x - i) * (tab[i + 1] - tab[i]);
    wp = 0.0;
    if (!(seq > sy0 * (1 + 1e-12))) return;
    double g = 0.0;
    for (int it = 0; it < 40; ++it) {
        const double dp_ = 1 + a * g, dq_ = 1 + s6 * g;
        const double pp = p / dp_, qq = q / dq_, rr = r / dq_;
        const double se = std::sqrt(pp * pp + 3 * (qq * qq + rr * rr));
        const double epn = ep + 2 * g * se;
        const double xx = epn / dep;
        int ii = (int)std::floor(xx);
        ii = std::min(std::max(ii, 0), n - 2);
        const double lo = tab[ii], hi = tab[ii + 1];
        const double sy = lo + (xx - ii) * (hi - lo);
        const double H = (hi - lo) / dep;
        const double F = se - sy;
        const double dsq = -2 * pp * pp * a / dp_ - 6 * (qq * qq + rr * rr) * s6 / dq_;
        const double dse = dsq / (2 * se);
        const double dF = dse * (1 - 2 * g * H) - 2 * H * se;
        if (std::fabs(F) <= 1e-13 * std::max(sy, 1.0)) break;
        g = std::max(g - F / dF, 0.0);
    }
    const double dp_ = 1 + a * g, dq_ = 1 + s6 * g;
    const double pp = p / dp_, qq = q / dq_, rr = r / dq_;
    const double se = std::sqrt(pp * pp + 3 * (qq * qq + rr * rr));
    s[0] = pp + qq;
    s[1] = pp - qq;
    s[2] = rr;
    const double de = 2 * g * se;
    ep += de;
    wp = de * se;
}

// Closest point weights of triangle (Ericson), same branch order as the numpy version.
inline void tri_closest(const double* p, const double* a, const double* b, const double* c, double* w) {
    double ab[3], ac[3], ap[3], bp[3], cp[3];
    for (int k = 0; k < 3; ++k) {
        ab[k] = b[k] - a[k];
        ac[k] = c[k] - a[k];
        ap[k] = p[k] - a[k];
        bp[k] = p[k] - b[k];
        cp[k] = p[k] - c[k];
    }
    const double d1 = dot3(ab, ap), d2 = dot3(ac, ap), d3 = dot3(ab, bp), d4 = dot3(ac, bp), d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d1 <= 0 && d2 <= 0) { w[0] = 1; w[1] = 0; w[2] = 0; return; }
    if (d3 >= 0 && d4 <= d3) { w[0] = 0; w[1] = 1; w[2] = 0; return; }
    const double vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { const double t = d1 / (d1 - d3); w[0] = 1 - t; w[1] = t; w[2] = 0; return; }
    if (d6 >= 0 && d5 <= d6) { w[0] = 0; w[1] = 0; w[2] = 1; return; }
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { const double t = d2 / (d2 - d6); w[0] = 1 - t; w[1] = 0; w[2] = t; return; }
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        const double t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        w[0] = 0; w[1] = 1 - t; w[2] = t; return;
    }
    double den = va + vb + vc;
    if (std::fabs(den) < 1e-300) den = 1e-300;
    const double v_ = vb / den, w_ = vc / den;
    w[0] = 1 - v_ - w_; w[1] = v_; w[2] = w_;
}

// Inverse of a symmetric positive definite 3x3 matrix (row major).
inline void inv3(const double* a, double* b) {
    b[0] = a[4] * a[8] - a[5] * a[7];
    b[1] = a[2] * a[7] - a[1] * a[8];
    b[2] = a[1] * a[5] - a[2] * a[4];
    b[3] = a[5] * a[6] - a[3] * a[8];
    b[4] = a[0] * a[8] - a[2] * a[6];
    b[5] = a[2] * a[3] - a[0] * a[5];
    b[6] = a[3] * a[7] - a[4] * a[6];
    b[7] = a[1] * a[6] - a[0] * a[7];
    b[8] = a[0] * a[4] - a[1] * a[3];
    const double det = a[0] * b[0] + a[1] * b[3] + a[2] * b[6];
    for (int k = 0; k < 9; ++k) b[k] /= det;
}

inline void mat3vec(const double* a, const double* x, double* y) {
    y[0] = a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
    y[1] = a[3] * x[0] + a[4] * x[1] + a[5] * x[2];
    y[2] = a[6] * x[0] + a[7] * x[1] + a[8] * x[2];
}

}  // namespace

void ShellSolver::set_gas(double p0, double V0, double gamma, double p_amb, double V_off) {
    gas.on = true; gas.p0 = p0; gas.V0 = V0; gas.gamma = gamma; gas.p_amb = p_amb; gas.V_off = V_off;
    gas_f.assign(3 * N, 0.0);
    std::vector<double> g;
    gas_volume = enclosed_volume(x, &g) - V_off;
    gas_pressure = p0 * std::pow(V0 / gas_volume, gamma);
}

void ShellSolver::set_prony(const double* g, const double* tau, int nb) {
    NB = nb;
    prony_g.assign(g, g + (size_t)M * nb);
    prony_tau.assign(tau, tau + nb);
    vis.assign((size_t)E * prm.nip * nb * 3, 0.0);
}

double ShellSolver::enclosed_volume(const std::vector<double>& xx, std::vector<double>* grad) const {
    // same triangles and summation order as reference.py (two triangles per quad), serial: deterministic
    double V = 0;
    if (grad) grad->assign(3 * N, 0.0);
    const int T = 2 * E;
    for (int t = 0; t < T; ++t) {
        const int ia = tri[3 * t], ib = tri[3 * t + 1], ic = tri[3 * t + 2];
        const double *a = &xx[3 * ia], *b = &xx[3 * ib], *c = &xx[3 * ic];
        double bc[3], ca[3], ab[3];
        cross3(b, c, bc); cross3(c, a, ca); cross3(a, b, ab);
        V += dot3(a, bc) / 6.0;
        if (grad)
            for (int k = 0; k < 3; ++k) {
                (*grad)[3 * ia + k] += bc[k] / 6.0;
                (*grad)[3 * ib + k] += ca[k] / 6.0;
                (*grad)[3 * ic + k] += ab[k] / 6.0;
            }
    }
    return V;
}

ShellSolver::ShellSolver(int N_, int E_, const double* x0_, const int32_t* quads_, const double* thick_, const int32_t* mat_, int M_,
                         const double* matE_, const double* matNu_, const double* tab_, int ntab_, const double* dep_, const double* xi_,
                         const double* wi_, const double* mass_, const double* inertia_, const double* node_thick_,
                         const double* free_v_, const double* free_w_, const ShellParams& prm_)
    : N(N_), E(E_), M(M_), ntab(ntab_), prm(prm_) {
    auto cp = [](std::vector<double>& d, const double* s, size_t n) { d.assign(s, s + n); };
    cp(x0, x0_, 3 * N); cp(thick, thick_, E); cp(matE, matE_, M); cp(matNu, matNu_, M); cp(tab, tab_, (size_t)M * ntab); cp(dep, dep_, M);
    cp(xi, xi_, prm.nip); cp(wi, wi_, prm.nip); cp(mass, mass_, N); cp(inertia, inertia_, N); cp(node_thick, node_thick_, N);
    cp(free_v, free_v_, 3 * N); cp(free_w, free_w_, 3 * N);
    quads.assign(quads_, quads_ + 4 * E);
    mat.assign(mat_, mat_ + E);
    x = x0; v.assign(3 * N, 0.0); w.assign(3 * N, 0.0);
    ext_f.assign(3 * N, 0.0); ext_m.assign(3 * N, 0.0);
    sig.assign((size_t)E * prm.nip * 3, 0.0); ep.assign((size_t)E * prm.nip, 0.0);
    qs.assign(2 * E, 0.0); hgt.assign(2 * E, 0.0); hgz.assign(E, 0.0); hgr.assign(2 * E, 0.0); e1p.assign(3 * E, 0.0);
    fe.assign((size_t)E * 12, 0.0); me.assign((size_t)E * 12, 0.0); fc.assign(3 * N, 0.0);
    // initial frames
    for (int e = 0; e < E; ++e) {
        const int* q = &quads[4 * e];
        double d1[3], d2[3], n[3], s[3], e1[3];
        for (int k = 0; k < 3; ++k) { d1[k] = x[3 * q[2] + k] - x[3 * q[0] + k]; d2[k] = x[3 * q[3] + k] - x[3 * q[1] + k]; }
        cross3(d1, d2, n);
        double nn = std::sqrt(dot3(n, n));
        for (int k = 0; k < 3; ++k) n[k] /= nn;
        for (int k = 0; k < 3; ++k) s[k] = x[3 * q[1] + k] - x[3 * q[0] + k] + x[3 * q[2] + k] - x[3 * q[3] + k];
        double sn = dot3(s, n);
        for (int k = 0; k < 3; ++k) e1[k] = s[k] - sn * n[k];
        double en = std::sqrt(dot3(e1, e1));
        for (int k = 0; k < 3; ++k) e1p[3 * e + k] = e1[k] / en;
    }
    // node -> (element corner) lists
    node_ptr.assign(N + 1, 0);
    for (int i = 0; i < 4 * E; ++i) node_ptr[quads[i] + 1]++;
    for (int i = 0; i < N; ++i) node_ptr[i + 1] += node_ptr[i];
    node_list.assign(4 * E, 0);
    std::vector<int> fill(node_ptr.begin(), node_ptr.end() - 1);
    for (int i = 0; i < 4 * E; ++i) node_list[fill[quads[i]]++] = i;
    tri.resize((size_t)6 * E);
    for (int e = 0; e < E; ++e) {
        const int* q = &quads[4 * e];
        tri[3 * e + 0] = q[0]; tri[3 * e + 1] = q[1]; tri[3 * e + 2] = q[2];
        tri[3 * (E + e) + 0] = q[0]; tri[3 * (E + e) + 1] = q[2]; tri[3 * (E + e) + 2] = q[3];
    }
}

void ShellSolver::set_ext(const double* f, const double* m_) {
    std::copy(f, f + 3 * N, ext_f.begin());
    std::copy(m_, m_ + 3 * N, ext_m.begin());
}

void ShellSolver::set_planes(const std::vector<ShellPlane>& pl) {
    planes = pl;
    plane_force.assign(3 * pl.size(), 0.0);
    plane_impulse.assign(3 * pl.size(), 0.0);
}

void ShellSolver::set_bodies(const std::vector<ShellBody>& b) {
    bodies = b;
    const size_t n = 3 * b.size();
    body_force.assign(n, 0.0);
    body_moment.assign(n, 0.0);
    body_impulse.assign(n, 0.0);
    body_moment_impulse.assign(n, 0.0);
}

void ShellSolver::set_free(const double* fv, const double* fw) {
    std::copy(fv, fv + 3 * N, free_v.begin());
    std::copy(fw, fw + 3 * N, free_w.begin());
}

namespace {
// Signed distance and outward normal of the rounded box, see reference.py body_sdf.
inline double body_sdf(const ShellBody& b, const double* x, double* nrm) {
    double d[3] = {x[0] - b.p[0], x[1] - b.p[1], x[2] - b.p[2]};
    double q[3], a[3], am[3], sg[3];
    for (int k = 0; k < 3; ++k) {
        q[k] = b.R[k] * d[0] + b.R[3 + k] * d[1] + b.R[6 + k] * d[2];  // R^T d
        a[k] = std::fabs(q[k]) - b.h[k];
        am[k] = std::max(a[k], 0.0);
        sg[k] = q[k] >= 0.0 ? 1.0 : -1.0;
    }
    const double out = std::sqrt(am[0] * am[0] + am[1] * am[1] + am[2] * am[2]);
    double nl[3], sd;
    if (out <= 1e-300) {
        int ax = 0;
        if (a[1] > a[ax]) ax = 1;
        if (a[2] > a[ax]) ax = 2;
        nl[0] = nl[1] = nl[2] = 0.0;
        nl[ax] = sg[ax];
        sd = a[ax] - b.r;
    } else {
        for (int k = 0; k < 3; ++k) nl[k] = sg[k] * am[k] / out;
        sd = out - b.r;
    }
    for (int k = 0; k < 3; ++k) nrm[k] = b.R[3 * k] * nl[0] + b.R[3 * k + 1] * nl[1] + b.R[3 * k + 2] * nl[2];  // R nl
    return sd;
}
}  // namespace

double ShellSolver::stable_dt(double safety) const {
    double dtmin = 1e300;
#pragma omp parallel for reduction(min : dtmin)
    for (int e = 0; e < E; ++e) {
        const int* q = &quads[4 * e];
        double xe[4][3];
        for (int I = 0; I < 4; ++I)
            for (int k = 0; k < 3; ++k) xe[I][k] = x[3 * q[I] + k];
        double d1[3], d2[3], n[3], s[3], e1[3], e2[3], cen[3];
        for (int k = 0; k < 3; ++k) { d1[k] = xe[2][k] - xe[0][k]; d2[k] = xe[3][k] - xe[1][k]; }
        cross3(d1, d2, n);
        double nn = std::sqrt(dot3(n, n));
        for (int k = 0; k < 3; ++k) n[k] /= nn;
        for (int k = 0; k < 3; ++k) s[k] = xe[1][k] - xe[0][k] + xe[2][k] - xe[3][k];
        double sn = dot3(s, n);
        for (int k = 0; k < 3; ++k) e1[k] = s[k] - sn * n[k];
        double en = std::sqrt(dot3(e1, e1));
        for (int k = 0; k < 3; ++k) e1[k] /= en;
        cross3(n, e1, e2);
        for (int k = 0; k < 3; ++k) cen[k] = 0.25 * (xe[0][k] + xe[1][k] + xe[2][k] + xe[3][k]);
        double xl[4][2];
        for (int I = 0; I < 4; ++I) {
            double r[3] = {xe[I][0] - cen[0], xe[I][1] - cen[1], xe[I][2] - cen[2]};
            xl[I][0] = dot3(r, e1);
            xl[I][1] = dot3(r, e2);
        }
        const double A = 0.5 * ((xl[2][0] - xl[0][0]) * (xl[3][1] - xl[1][1]) - (xl[3][0] - xl[1][0]) * (xl[2][1] - xl[0][1]));
        double L = 0;
        for (int a = 0; a < 2; ++a) {
            double dd[3];
            for (int k = 0; k < 3; ++k) dd[k] = xe[a + 2][k] - xe[a][k];
            L = std::max(L, std::sqrt(dot3(dd, dd)));
        }
        for (int a = 0; a < 4; ++a) {
            double dd[3];
            for (int k = 0; k < 3; ++k) dd[k] = xe[(a + 1) % 4][k] - xe[a][k];
            L = std::max(L, std::sqrt(dot3(dd, dd)));
        }
        const double le = A / L;
        dtmin = std::min(dtmin, le / wave[e]);
    }
    return safety * dtmin;
}

double ShellSolver::kinetic_trans() const {
    double s = 0;
    for (int i = 0; i < N; ++i) s += mass[i] * (v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2]);
    return 0.5 * s;
}
double ShellSolver::kinetic_rot() const {
    double s = 0;
    for (int i = 0; i < N; ++i) s += inertia[i] * (w[3 * i] * w[3 * i] + w[3 * i + 1] * w[3 * i + 1] + w[3 * i + 2] * w[3 * i + 2]);
    return 0.5 * s;
}

void ShellSolver::build_pairs() {
    const int T = 2 * E;
    double tmax = 0, qmax = 0;
    for (int i = 0; i < N; ++i) tmax = std::max(tmax, node_thick[i]);
    for (int e = 0; e < E; ++e) qmax = std::max(qmax, thick[e]);
    const double thr_max = 0.5 * (tmax + qmax) + prm.contact_skin;
    std::vector<double> cen(3 * T), rad(T);
    double rmax = 0;
    for (int t = 0; t < T; ++t) {
        const int* tr = &tri[3 * t];
        for (int k = 0; k < 3; ++k) cen[3 * t + k] = (x[3 * tr[0] + k] + x[3 * tr[1] + k] + x[3 * tr[2] + k]) / 3.0;
        double r = 0;
        for (int c = 0; c < 3; ++c) {
            double d[3] = {x[3 * tr[c]] - cen[3 * t], x[3 * tr[c] + 1] - cen[3 * t + 1], x[3 * tr[c] + 2] - cen[3 * t + 2]};
            r = std::max(r, std::sqrt(dot3(d, d)));
        }
        rad[t] = r;
        rmax = std::max(rmax, r);
    }
    // uniform grid of nodes
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], x[3 * i + k]); hi[k] = std::max(hi[k], x[3 * i + k]); }
    const double cs = std::max(rmax + thr_max, 1e-9);
    int dim[3];
    for (int k = 0; k < 3; ++k) dim[k] = std::max(1, (int)std::floor((hi[k] - lo[k]) / cs) + 1);
    const size_t ncell = (size_t)dim[0] * dim[1] * dim[2];
    std::vector<int> cstart(ncell + 1, 0), cnode(N);
    auto cell_of = [&](int i, int* c) {
        for (int k = 0; k < 3; ++k) { c[k] = (int)std::floor((x[3 * i + k] - lo[k]) / cs); c[k] = std::min(std::max(c[k], 0), dim[k] - 1); }
    };
    for (int i = 0; i < N; ++i) { int c[3]; cell_of(i, c); cstart[((size_t)c[0] * dim[1] + c[1]) * dim[2] + c[2] + 1]++; }
    for (size_t i = 0; i < ncell; ++i) cstart[i + 1] += cstart[i];
    {
        std::vector<int> f(cstart.begin(), cstart.end() - 1);
        for (int i = 0; i < N; ++i) { int c[3]; cell_of(i, c); cnode[f[((size_t)c[0] * dim[1] + c[1]) * dim[2] + c[2]]++] = i; }
    }
    std::vector<std::vector<int32_t>> pn, pt;
    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
#endif
    pn.resize(nth); pt.resize(nth);
#pragma omp parallel
    {
        int th = 0;
#ifdef _OPENMP
        th = omp_get_thread_num();
#endif
#pragma omp for schedule(dynamic, 64)
        for (int t = 0; t < T; ++t) {
            const int* tr = &tri[3 * t];
            const int el = t % E;
            const int* own = &quads[4 * el];
            const double R = rad[t] + thr_max;
            int c0[3], c1[3];
            for (int k = 0; k < 3; ++k) {
                c0[k] = (int)std::floor((cen[3 * t + k] - R - lo[k]) / cs); c1[k] = (int)std::floor((cen[3 * t + k] + R - lo[k]) / cs);
                c0[k] = std::max(c0[k], 0); c1[k] = std::min(c1[k], dim[k] - 1);
            }
            const double* a = &x[3 * tr[0]]; const double* b = &x[3 * tr[1]]; const double* c = &x[3 * tr[2]];
            for (int i0 = c0[0]; i0 <= c1[0]; ++i0)
                for (int i1 = c0[1]; i1 <= c1[1]; ++i1)
                    for (int i2 = c0[2]; i2 <= c1[2]; ++i2) {
                        const size_t cell = ((size_t)i0 * dim[1] + i1) * dim[2] + i2;
                        for (int jj = cstart[cell]; jj < cstart[cell + 1]; ++jj) {
                            const int ni = cnode[jj];
                            double dc[3] = {x[3 * ni] - cen[3 * t], x[3 * ni + 1] - cen[3 * t + 1], x[3 * ni + 2] - cen[3 * t + 2]};
                            if (std::sqrt(dot3(dc, dc)) > R) continue;
                            if (ni == own[0] || ni == own[1] || ni == own[2] || ni == own[3]) continue;
                            double wt[3];
                            tri_closest(&x[3 * ni], a, b, c, wt);
                            double d[3];
                            for (int k = 0; k < 3; ++k) d[k] = x[3 * ni + k] - (wt[0] * a[k] + wt[1] * b[k] + wt[2] * c[k]);
                            const double dist = std::sqrt(dot3(d, d));
                            const double thr = 0.5 * (node_thick[ni] + thick[el]) + prm.contact_skin;
                            if (dist < thr) { pn[th].push_back(ni); pt[th].push_back(t); }
                        }
                    }
        }
    }
    pair_node.clear(); pair_tri.clear();
    for (int th = 0; th < nth; ++th) {
        pair_node.insert(pair_node.end(), pn[th].begin(), pn[th].end());
        pair_tri.insert(pair_tri.end(), pt[th].begin(), pt[th].end());
    }
    n_pairs = (long)pair_node.size();
}

void ShellSolver::contact_forces(double dt) {
    std::fill(fc.begin(), fc.end(), 0.0);
    ctc_pot = 0.0;
    double pot = 0.0, diss = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : pot, diss)
    for (long pi = 0; pi < n_pairs; ++pi) {
        const int ni = pair_node[pi], t = pair_tri[pi];
        const int* tr = &tri[3 * t];
        const int el = t % E;
        const double* a = &x[3 * tr[0]]; const double* b = &x[3 * tr[1]]; const double* c = &x[3 * tr[2]];
        double wt[3];
        tri_closest(&x[3 * ni], a, b, c, wt);
        double dv[3];
        for (int k = 0; k < 3; ++k) dv[k] = x[3 * ni + k] - (wt[0] * a[k] + wt[1] * b[k] + wt[2] * c[k]);
        const double d = std::sqrt(dot3(dv, dv));
        const double thr = 0.5 * (node_thick[ni] + thick[el]);
        const double pen = thr - d;
        if (!(pen > 0 && d > 1e-14)) continue;
        double nh[3] = {dv[0] / d, dv[1] / d, dv[2] / d};
        const double mi = mass[ni];
        const double ms = 1.0 / (wt[0] * wt[0] / mass[tr[0]] + wt[1] * wt[1] / mass[tr[1]] + wt[2] * wt[2] / mass[tr[2]]);
        const double mu_ = mi * ms / (mi + ms);
        const double k = prm.contact_alpha * mu_ / (dt * dt);
        const double Fn = k * pen;
        pot += 0.5 * k * pen * pen;
        double F[3] = {Fn * nh[0], Fn * nh[1], Fn * nh[2]};
        if (prm.contact_mu > 0) {
            double vs[3], vr[3], vt[3];
            for (int kk = 0; kk < 3; ++kk) {
                vs[kk] = wt[0] * v[3 * tr[0] + kk] + wt[1] * v[3 * tr[1] + kk] + wt[2] * v[3 * tr[2] + kk];
                vr[kk] = v[3 * ni + kk] - vs[kk];
            }
            const double vn = dot3(vr, nh);
            for (int kk = 0; kk < 3; ++kk) vt[kk] = vr[kk] - vn * nh[kk];
            const double vtn = std::sqrt(dot3(vt, vt));
            const double sc = std::tanh(vtn / prm.contact_vreg) / std::max(vtn, 1e-30);
            double Ft[3];
            for (int kk = 0; kk < 3; ++kk) { Ft[kk] = -(prm.contact_mu * Fn * sc) * vt[kk]; diss += dt * (-Ft[kk] * vt[kk]); F[kk] += Ft[kk]; }
        }
        for (int kk = 0; kk < 3; ++kk) {
#pragma omp atomic
            fc[3 * ni + kk] += F[kk];
            for (int c3 = 0; c3 < 3; ++c3) {
#pragma omp atomic
                fc[3 * tr[c3] + kk] -= wt[c3] * F[kk];
            }
        }
    }
    ctc_pot = pot;
    eng[7] += diss;
}

void ShellSolver::step(int nsteps, double dt, double load) {
    const int nip = prm.nip;
    static const double HGV[4] = {1.0, -1.0, 1.0, -1.0};
    std::vector<double> ggrad;
    for (int it = 0; it < nsteps; ++it) {
        if (gas.on) {
            gas_volume = enclosed_volume(x, &ggrad) - gas.V_off;
            gas_pressure = gas.p0 * std::pow(gas.V0 / gas_volume, gas.gamma);
            const double dpg = gas_pressure - gas.p_amb;
            for (int i = 0; i < 3 * N; ++i) gas_f[i] = dpg * ggrad[i];
        }
        double e_int = 0, e_hg = 0, e_pl = 0, e_vis = 0;
        double pa[16], pfac[16];
        for (int b = 0; b < NB && b < 16; ++b) { pa[b] = std::exp(-dt / prony_tau[b]); pfac[b] = (1 - pa[b]) * prony_tau[b] / dt; }
#pragma omp parallel for schedule(static) reduction(+ : e_int, e_hg, e_pl, e_vis)
        for (int e = 0; e < E; ++e) {
            const int* q = &quads[4 * e];
            double xe[4][3], ve[4][3], we[4][3];
            for (int I = 0; I < 4; ++I)
                for (int k = 0; k < 3; ++k) { xe[I][k] = x[3 * q[I] + k]; ve[I][k] = v[3 * q[I] + k]; we[I][k] = w[3 * q[I] + k]; }
            double d1[3], d2[3], n[3], s[3], e1[3], e2[3], cen[3];
            for (int k = 0; k < 3; ++k) { d1[k] = xe[2][k] - xe[0][k]; d2[k] = xe[3][k] - xe[1][k]; }
            cross3(d1, d2, n);
            double nn = std::sqrt(dot3(n, n));
            for (int k = 0; k < 3; ++k) n[k] /= nn;
            for (int k = 0; k < 3; ++k) s[k] = xe[1][k] - xe[0][k] + xe[2][k] - xe[3][k];
            double sn = dot3(s, n);
            for (int k = 0; k < 3; ++k) e1[k] = s[k] - sn * n[k];
            double en = std::sqrt(dot3(e1, e1));
            for (int k = 0; k < 3; ++k) e1[k] /= en;
            cross3(n, e1, e2);
            for (int k = 0; k < 3; ++k) cen[k] = 0.25 * (xe[0][k] + xe[1][k] + xe[2][k] + xe[3][k]);
            double xl[4][2], vl[4][3], wl[4][3];
            for (int I = 0; I < 4; ++I) {
                double r[3] = {xe[I][0] - cen[0], xe[I][1] - cen[1], xe[I][2] - cen[2]};
                xl[I][0] = dot3(r, e1); xl[I][1] = dot3(r, e2);
                vl[I][0] = dot3(ve[I], e1); vl[I][1] = dot3(ve[I], e2); vl[I][2] = dot3(ve[I], n);
                wl[I][0] = dot3(we[I], e1); wl[I][1] = dot3(we[I], e2); wl[I][2] = dot3(we[I], n);
            }
            const double A = 0.5 * ((xl[2][0] - xl[0][0]) * (xl[3][1] - xl[1][1]) - (xl[3][0] - xl[1][0]) * (xl[2][1] - xl[0][1]));
            double bx[4], by[4];
            bx[0] = (xl[1][1] - xl[3][1]) / (2 * A); bx[1] = (xl[2][1] - xl[0][1]) / (2 * A);
            bx[2] = (xl[3][1] - xl[1][1]) / (2 * A); bx[3] = (xl[0][1] - xl[2][1]) / (2 * A);
            by[0] = (xl[3][0] - xl[1][0]) / (2 * A); by[1] = (xl[0][0] - xl[2][0]) / (2 * A);
            by[2] = (xl[1][0] - xl[3][0]) / (2 * A); by[3] = (xl[2][0] - xl[0][0]) / (2 * A);
            // frame change and material spin
            double c0 = dot3(&e1p[3 * e], e1), s0 = dot3(&e1p[3 * e], e2);
            const double h = std::hypot(c0, s0);
            c0 /= h; s0 /= h;
            double spin = 0;
            for (int I = 0; I < 4; ++I) spin += bx[I] * vl[I][1] - by[I] * vl[I][0];
            spin *= 0.5 * dt;
            // rigid-body projection (Belytschko and Leviathan 1994), see reference.py: the material spin above keeps the full velocity
            double rp[4][3], Jinv[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            if (prm.projection) {
                double Jp[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, cT[3] = {0, 0, 0}, bR[3] = {0, 0, 0}, cR[3];
                for (int I = 0; I < 4; ++I) {
                    double r[3] = {xe[I][0] - cen[0], xe[I][1] - cen[1], xe[I][2] - cen[2]};
                    rp[I][0] = xl[I][0]; rp[I][1] = xl[I][1]; rp[I][2] = dot3(r, n);
                }
                for (int I = 0; I < 4; ++I) {
                    const double rr = dot3(rp[I], rp[I]);
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b) Jp[3 * a + b] += (a == b ? rr : 0.0) - rp[I][a] * rp[I][b];
                    double rv[3];
                    cross3(rp[I], vl[I], rv);
                    for (int k = 0; k < 3; ++k) { cT[k] += 0.25 * vl[I][k]; bR[k] += rv[k] + A * wl[I][k]; }
                }
                for (int a = 0; a < 3; ++a) Jp[4 * a] += 4.0 * A;
                inv3(Jp, Jinv);
                mat3vec(Jinv, bR, cR);
                for (int I = 0; I < 4; ++I) {
                    double cr[3];
                    cross3(cR, rp[I], cr);
                    for (int k = 0; k < 3; ++k) { vl[I][k] -= cT[k] + cr[k]; wl[I][k] -= cR[k]; }
                }
            }
            const double cm = std::cos(spin), sm = std::sin(spin);
            const double c = c0 * cm - s0 * sm, sn_ = s0 * cm + c0 * sm;
            const double cc = c * c, ss = sn_ * sn_, cs = c * sn_;
            // rates
            double dmx = 0, dmy = 0, dmxy = 0, kx = 0, ky = 0, kxy = 0, gx = 0, gy = 0;
            for (int I = 0; I < 4; ++I) {
                dmx += bx[I] * vl[I][0]; dmy += by[I] * vl[I][1]; dmxy += by[I] * vl[I][0] + bx[I] * vl[I][1];
                kx += bx[I] * wl[I][1]; ky += -by[I] * wl[I][0]; kxy += by[I] * wl[I][1] - bx[I] * wl[I][0];
                gx += bx[I] * vl[I][2] + 0.25 * wl[I][1]; gy += by[I] * vl[I][2] - 0.25 * wl[I][0];
            }
            const double t = thick[e];
            const int mi = mat[e];
            const double Em = matE[mi], nu = matNu[mi];
            const double G = Em / (2 * (1 + nu)), f = Em / (1 - nu * nu);
            const double* tb = &tab[(size_t)mi * ntab];
            double N3[3] = {0, 0, 0}, M3[3] = {0, 0, 0};
            double wpl = 0, pe_gp = 0;
            for (int k = 0; k < nip; ++k) {
                double* sg = &sig[((size_t)e * nip + k) * 3];
                const double sxx = sg[0], syy = sg[1], sxy = sg[2];
                double st[3];
                st[0] = cc * sxx - 2 * cs * sxy + ss * syy;
                st[1] = ss * sxx + 2 * cs * sxy + cc * syy;
                st[2] = cs * (sxx - syy) + (cc - ss) * sxy;
                const double z = 0.5 * t * xi[k];
                const double de0 = (dmx + z * kx) * dt, de1 = (dmy + z * ky) * dt, de2 = (dmxy + z * kxy) * dt;
                double so0 = st[0], so1 = st[1], so2 = st[2];
                const double c0_ = f * (de0 + nu * de1), c1_ = f * (de1 + nu * de0), c2_ = G * de2;
                st[0] += c0_;
                st[1] += c1_;
                st[2] += G * de2;
                double wp;
                return_map(st, ep[(size_t)e * nip + k], tb, ntab, dep[mi], Em, nu, wp);
                sg[0] = st[0]; sg[1] = st[1]; sg[2] = st[2];
                const double wt = t * wi[k];
                double sv0 = 0, sv1 = 0, sv2 = 0;            // viscoelastic branches (see reference.py), rotated with the frame
                for (int b = 0; b < NB; ++b) {
                    double* vb = &vis[(((size_t)e * nip + k) * NB + b) * 3];
                    const double r0 = cc * vb[0] - 2 * cs * vb[2] + ss * vb[1];
                    const double r1 = ss * vb[0] + 2 * cs * vb[2] + cc * vb[1];
                    const double r2 = cs * (vb[0] - vb[1]) + (cc - ss) * vb[2];
                    const double gb = prony_g[(size_t)mi * NB + b];
                    const double n0 = pa[b] * r0 + gb * c0_ * pfac[b], n1 = pa[b] * r1 + gb * c1_ * pfac[b], n2 = pa[b] * r2 + gb * c2_ * pfac[b];
                    const double m0 = 0.5 * (r0 + n0), m1 = 0.5 * (r1 + n1), m2 = 0.5 * (r2 + n2);
                    e_vis += dt * A * wt * ((m0 * m0 + m1 * m1 - 2 * nu * m0 * m1) / Em + m2 * m2 / G) / (gb * prony_tau[b]);
                    so0 += r0; so1 += r1; so2 += r2;
                    sv0 += n0; sv1 += n1; sv2 += n2;
                    vb[0] = n0; vb[1] = n1; vb[2] = n2;
                }
                const double sa0 = st[0] + sv0, sa1 = st[1] + sv1, sa2 = st[2] + sv2;
                pe_gp += A * wt * (0.5 * (so0 + sa0) * de0 + 0.5 * (so1 + sa1) * de1 + 0.5 * (so2 + sa2) * de2);
                const double sa[3] = {sa0, sa1, sa2};
                for (int a = 0; a < 3; ++a) { N3[a] += wt * sa[a]; M3[a] += wt * z * sa[a]; }
                wpl += A * wt * wp;
            }
            // shear resultants, hourglass state rotated with the frame
            double* qsv = &qs[2 * e];
            double q0 = c * qsv[0] - sn_ * qsv[1], q1 = sn_ * qsv[0] + c * qsv[1];
            const double ks = prm.kappa_s * G * t;
            q0 += dt * ks * gx; q1 += dt * ks * gy;
            const double qo0 = c * qsv[0] - sn_ * qsv[1], qo1 = sn_ * qsv[0] + c * qsv[1];
            qsv[0] = q0; qsv[1] = q1;
            double sx = 0, sy_ = 0;
            for (int I = 0; I < 4; ++I) { sx += HGV[I] * xl[I][0]; sy_ += HGV[I] * xl[I][1]; }
            double gam[4];
            for (int I = 0; I < 4; ++I) gam[I] = HGV[I] - bx[I] * sx - by[I] * sy_;
            const double Emb = Em / (1 - nu * nu);
            const double D = Emb * t * t * t / 12.0;
            const double kt = prm.eps_t * Emb * t, kz = prm.eps_w * D / A, kr = prm.eps_r * D;
            double qt0 = 0, qt1 = 0, qz = 0, qr0 = 0, qr1 = 0;
            for (int I = 0; I < 4; ++I) { qt0 += gam[I] * vl[I][0]; qt1 += gam[I] * vl[I][1]; qz += gam[I] * vl[I][2]; qr0 += gam[I] * wl[I][0]; qr1 += gam[I] * wl[I][1]; }
            double* ht = &hgt[2 * e];
            double t0 = c * ht[0] - sn_ * ht[1], t1 = sn_ * ht[0] + c * ht[1];
            const double to0 = t0, to1 = t1;
            t0 += dt * kt * qt0; t1 += dt * kt * qt1;
            ht[0] = t0; ht[1] = t1;
            const double hzo = hgz[e];
            hgz[e] += dt * kz * qz;
            double* hr = &hgr[2 * e];
            double r0 = c * hr[0] - sn_ * hr[1], r1 = sn_ * hr[0] + c * hr[1];
            const double ro0 = r0, ro1 = r1;
            r0 += dt * kr * qr0; r1 += dt * kr * qr1;
            hr[0] = r0; hr[1] = r1;
            const double hz = hgz[e];
            if (!prm.projection) {
            for (int I = 0; I < 4; ++I) {
                const double fx = A * (bx[I] * N3[0] + by[I] * N3[2]) + gam[I] * t0;
                const double fy = A * (by[I] * N3[1] + bx[I] * N3[2]) + gam[I] * t1;
                const double fz = A * (bx[I] * q0 + by[I] * q1) + gam[I] * hz;
                const double my = A * (bx[I] * M3[0] + by[I] * M3[2] + 0.25 * q0) + gam[I] * r1;
                const double mx = -A * (by[I] * M3[1] + bx[I] * M3[2] + 0.25 * q1) + gam[I] * r0;
                for (int k = 0; k < 3; ++k) {
                    fe[(size_t)e * 12 + 3 * I + k] = fx * e1[k] + fy * e2[k] + fz * n[k];
                    me[(size_t)e * 12 + 3 * I + k] = mx * e1[k] + my * e2[k];
                }
            }
            } else {
                // force projection: zero resultant force and moment (dual of the velocity projection)
                double fl[4][3], ml[4][3], F[3] = {0, 0, 0}, Mm[3] = {0, 0, 0}, dR[3];
                for (int I = 0; I < 4; ++I) {
                    fl[I][0] = A * (bx[I] * N3[0] + by[I] * N3[2]) + gam[I] * t0;
                    fl[I][1] = A * (by[I] * N3[1] + bx[I] * N3[2]) + gam[I] * t1;
                    fl[I][2] = A * (bx[I] * q0 + by[I] * q1) + gam[I] * hz;
                    ml[I][1] = A * (bx[I] * M3[0] + by[I] * M3[2] + 0.25 * q0) + gam[I] * r1;
                    ml[I][0] = -A * (by[I] * M3[1] + bx[I] * M3[2] + 0.25 * q1) + gam[I] * r0;
                    ml[I][2] = 0.0;
                    double rf[3];
                    cross3(rp[I], fl[I], rf);
                    for (int k = 0; k < 3; ++k) { F[k] += fl[I][k]; Mm[k] += rf[k] + ml[I][k]; }
                }
                mat3vec(Jinv, Mm, dR);
                for (int I = 0; I < 4; ++I) {
                    double dr[3];
                    cross3(dR, rp[I], dr);
                    for (int k = 0; k < 3; ++k) { fl[I][k] -= 0.25 * F[k] + dr[k]; ml[I][k] -= A * dR[k]; }
                    for (int k = 0; k < 3; ++k) {
                        fe[(size_t)e * 12 + 3 * I + k] = fl[I][0] * e1[k] + fl[I][1] * e2[k] + fl[I][2] * n[k];
                        me[(size_t)e * 12 + 3 * I + k] = ml[I][0] * e1[k] + ml[I][1] * e2[k] + ml[I][2] * n[k];
                    }
                }
            }
            // trapezoidal internal work (old rotated and new state), see reference.py
            const double pe = pe_gp + dt * A * (0.5 * (qo0 + q0) * gx + 0.5 * (qo1 + q1) * gy);
            const double ph = 0.5 * (to0 + t0) * qt0 + 0.5 * (to1 + t1) * qt1 + 0.5 * (hzo + hz) * qz + 0.5 * (ro0 + r0) * qr0 + 0.5 * (ro1 + r1) * qr1;
            e_int += pe; e_hg += dt * ph; e_pl += wpl;
            for (int k = 0; k < 3; ++k) e1p[3 * e + k] = e1[k];
        }
        eng[0] += e_int; eng[2] += e_hg; eng[1] += e_pl; visc_work += e_vis;

        if (prm.self_contact) {
            if (steps % prm.contact_rebuild == 0) build_pairs();
            contact_forces(dt);
        }

        double w_damp = 0, w_ext = 0, w_gas = 0;
        const bool gon = gas.on;
        const int P = (int)planes.size();
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < 3; ++k) planes[p].p[k] += dt * planes[p].v[k];
        std::fill(plane_force.begin(), plane_force.end(), 0.0);
        const int NB = (int)bodies.size();
        for (int b = 0; b < NB; ++b)
            for (int k = 0; k < 3; ++k) bodies[b].p[k] += dt * bodies[b].v[k];
        std::fill(body_force.begin(), body_force.end(), 0.0);
        std::fill(body_moment.begin(), body_moment.end(), 0.0);
        double plate = 0, cdiss = 0;
#pragma omp parallel
        {
            std::vector<double> lf(3 * std::max(P, 1), 0.0);
            std::vector<double> lbf(3 * std::max(NB, 1), 0.0), lbm(3 * std::max(NB, 1), 0.0);
            double lplate = 0, lcdiss = 0;
#pragma omp for schedule(static) reduction(+ : w_damp, w_ext, w_gas)
            for (int i = 0; i < N; ++i) {
                double fi[3] = {0, 0, 0}, mi_[3] = {0, 0, 0};
                for (int jj = node_ptr[i]; jj < node_ptr[i + 1]; ++jj) {
                    const int c = node_list[jj];
                    for (int k = 0; k < 3; ++k) { fi[k] += fe[(size_t)c * 3 + k]; mi_[k] += me[(size_t)c * 3 + k]; }
                }
                const double m = mass[i], J = inertia[i];
                double vfree[3];
                for (int k = 0; k < 3; ++k) {
                    const double fx_ = ext_f[3 * i + k] * load, mx_ = ext_m[3 * i + k] * load;
                    double fk = -fi[k] + fc[3 * i + k] + fx_ - prm.damping * m * v[3 * i + k];
                    if (gon) { fk += gas_f[3 * i + k]; w_gas += dt * gas_f[3 * i + k] * v[3 * i + k]; }
                    const double mk = -mi_[k] + mx_ - prm.damping * J * w[3 * i + k];
                    w_damp += dt * prm.damping * (m * v[3 * i + k] * v[3 * i + k] + J * w[3 * i + k] * w[3 * i + k]);
                    w_ext += dt * (fx_ * v[3 * i + k] + mx_ * w[3 * i + k]);
                    vfree[k] = v[3 * i + k] + dt * fk / m * free_v[3 * i + k];
                    w[3 * i + k] = w[3 * i + k] + dt * mk / J * free_w[3 * i + k];
                }
                for (int p = 0; p < P; ++p) {
                    const ShellPlane& pl = planes[p];
                    double rel[3];
                    for (int k = 0; k < 3; ++k) rel[k] = x[3 * i + k] + dt * vfree[k] - pl.p[k];
                    const double g = dot3(rel, pl.n) - 0.5 * node_thick[i];
                    if (!(g < 0)) continue;
                    const double dvn = -g / dt;
                    double vc[3], vrel[3], vt[3], vnew[3], dv[3];
                    for (int k = 0; k < 3; ++k) { vc[k] = vfree[k] + dvn * pl.n[k]; vrel[k] = vc[k] - pl.v[k]; }
                    const double vn = dot3(vrel, pl.n);
                    for (int k = 0; k < 3; ++k) vt[k] = vrel[k] - vn * pl.n[k];
                    const double vtn = std::sqrt(dot3(vt, vt));
                    const double dvt = std::min(vtn, pl.mu * dvn);
                    const double sc = dvt / std::max(vtn, 1e-300);
                    for (int k = 0; k < 3; ++k) { vnew[k] = vc[k] - sc * vt[k]; dv[k] = vnew[k] - vfree[k]; }
                    for (int k = 0; k < 3; ++k) {
                        lf[3 * p + k] += -m * dv[k] / dt;
                        lplate += m * dv[k] * pl.v[k];
                        lcdiss += m * dv[k] * (pl.v[k] - 0.5 * (v[3 * i + k] + vnew[k]));
                        vfree[k] = vnew[k];
                    }
                }
                for (int b = 0; b < NB; ++b) {
                    const ShellBody& bd = bodies[b];
                    double xp[3], nrm[3];
                    for (int k = 0; k < 3; ++k) xp[k] = x[3 * i + k] + dt * vfree[k];
                    const double g = body_sdf(bd, xp, nrm) - 0.5 * node_thick[i];
                    if (!(g < 0)) continue;
                    const double dvn = -g / dt;
                    double vc[3], vrel[3], vt[3], vnew[3], dv[3];
                    for (int k = 0; k < 3; ++k) { vc[k] = vfree[k] + dvn * nrm[k]; vrel[k] = vc[k] - bd.v[k]; }
                    const double vn = dot3(vrel, nrm);
                    for (int k = 0; k < 3; ++k) vt[k] = vrel[k] - vn * nrm[k];
                    const double vtn = std::sqrt(dot3(vt, vt));
                    const double dvt = std::min(vtn, bd.mu * dvn);
                    const double sc = dvt / std::max(vtn, 1e-300);
                    double fb[3], rr[3];
                    for (int k = 0; k < 3; ++k) { vnew[k] = vc[k] - sc * vt[k]; dv[k] = vnew[k] - vfree[k]; fb[k] = -m * dv[k] / dt; rr[k] = x[3 * i + k] - bd.p[k]; }
                    for (int k = 0; k < 3; ++k) {
                        lbf[3 * b + k] += fb[k];
                        lplate += m * dv[k] * bd.v[k];
                        lcdiss += m * dv[k] * (bd.v[k] - 0.5 * (v[3 * i + k] + vnew[k]));
                        vfree[k] = vnew[k];
                    }
                    lbm[3 * b + 0] += rr[1] * fb[2] - rr[2] * fb[1];
                    lbm[3 * b + 1] += rr[2] * fb[0] - rr[0] * fb[2];
                    lbm[3 * b + 2] += rr[0] * fb[1] - rr[1] * fb[0];
                }
                for (int k = 0; k < 3; ++k) v[3 * i + k] = vfree[k];
            }
#pragma omp critical
            {
                for (int b = 0; b < NB; ++b)
                    for (int k = 0; k < 3; ++k) { body_force[3 * b + k] += lbf[3 * b + k]; body_moment[3 * b + k] += lbm[3 * b + k]; }
                for (int p = 0; p < P; ++p)
                    for (int k = 0; k < 3; ++k) plane_force[3 * p + k] += lf[3 * p + k];
                plate += lplate; cdiss += lcdiss;
            }
        }
        for (size_t i = 0; i < plane_force.size(); ++i) plane_impulse[i] += plane_force[i] * dt;
        for (size_t i = 0; i < body_force.size(); ++i) { body_impulse[i] += body_force[i] * dt; body_moment_impulse[i] += body_moment[i] * dt; }
        eng[3] += w_damp; eng[6] += w_ext; eng[4] += plate; eng[5] += cdiss; gas_work += w_gas;
        for (int i = 0; i < 3 * N; ++i) x[i] += dt * v[i];
        steps++;
    }
}

}  // namespace rsim
