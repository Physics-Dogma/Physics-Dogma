// Two-level grid refinement of the free-surface LBM (volumetric, mass conserving).
//
// Scheme: Rohde et al. (2006) in the form of Schornbaum and Ruede (2016) for the transfer between the
// levels, Thuerey and Ruede (2009) for the region (coarse only deep inside the liquid, every interface,
// wall, moving obstacle and port cell on the fine lattice, the coarse region follows the liquid).
//
// Geometry: a coarse cell is a block of 2x2x2 fine cells (dx_c = 2 dx, dt_c = 2 dt, acoustic scaling:
// the lattice velocities are the same on both levels). The distributions of a coarse cell live in
// separate coarse arrays; the fine cells it covers stay in the fine arrays ("covered"), carry its
// density and velocity for output and mass accounting, and take part in the transfer only:
//
//   explosion:   (before the first of the two fine steps) the post-collision populations of the coarse
//                cells of the first coarse layer A (cells with a D3Q19 neighbour that is not coarse) and
//                of their coarse neighbours are copied into their 8 children (both population buffers);
//   fine steps:  fine cells stream and collide; the children of A cells stream only (no collision);
//   coalescence: a coarse cell takes, for every population whose source cell is not coarse, the mean of
//                that population over its 8 children (the mass the fine cells sent in during the two
//                steps); the other populations stream between coarse cells; then it collides with its own
//                relaxation rates (tau_c - 1/2 = (tau - 1/2) / 2, magic parameter kept, Smagorinsky from
//                its own non-equilibrium in its own lattice units, acceleration 2 g).
//
// Region (recomputed after every coarse step): a coarse block qualifies when its 8 children and all
// cells within `refine_margin` coarse cells are plain liquid cells (no interface, gas, solid, moving or
// port cell). Qualifying cells enter the region when they pass with the full margin and leave it when
// they fail with the margin reduced by one (hysteresis). The region is then closed so that two coarse
// cells joined by a face-diagonal D3Q19 link have both other cells of their 2x2 rectangle coarse
// (without it, mass leaks at concave corners: see src/lbm/amr_research.md, finding 1). Cells that leave
// are exploded (copy), cells that enter are averaged (mean of the children): both exact in mass.
#include "lbm.hpp"

#include <stdexcept>

namespace rsim {

namespace {
constexpr int Q = 19;
constexpr int CX[Q] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
constexpr int CY[Q] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
constexpr int CZ[Q] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
constexpr double W0 = 1.0 / 3.0, WS = 1.0 / 18.0, WD = 1.0 / 36.0;
constexpr double WQ[Q] = {W0, WS, WS, WS, WS, WS, WS, WD, WD, WD, WD, WD, WD, WD, WD, WD, WD, WD, WD};

inline void equilibrium(double rho, double ux, double uy, double uz, double* feq) {
    const double usq = 1.5 * (ux * ux + uy * uy + uz * uz);
    feq[0] = W0 * (rho - 1.0) - W0 * rho * usq;
    for (int i = 1; i < Q; i += 2) {
        const double cu = CX[i] * ux + CY[i] * uy + CZ[i] * uz;
        const double sym = WQ[i] * (rho - 1.0) + WQ[i] * rho * (4.5 * cu * cu - usq);
        const double anti = WQ[i] * rho * 3.0 * cu;
        feq[i] = sym + anti;
        feq[i + 1] = sym - anti;
    }
}
}  // namespace

long long LBMSolver::coarse_cells() const {
    long long n = 0;
    for (uint8_t v : rcm) n += v != 0;
    return n;
}

void LBMSolver::refine_init() {
    if (periodic[0] || periodic[1] || periodic[2]) throw std::invalid_argument("LBM refinement: periodic axes are not supported");
    if (!free_surface) throw std::invalid_argument("LBM refinement needs the free surface model");
    if (refine_margin < 1) throw std::invalid_argument("LBM refinement: refine_margin must be >= 1");
    NCX = nx / 2 + 2;
    NCY = ny / 2 + 2;
    NCZ = nz / 2 + 2;
    NC = (size_t)NCX * NCY * NCZ;
    for (int i = 0; i < Q; ++i) coff[i] = (long long)CX[i] + (long long)NCX * (CY[i] + (long long)NCY * CZ[i]);
    fcg[0].assign((size_t)Q * NC, 0.0f);
    fcg[1].assign((size_t)Q * NC, 0.0f);
    ccur = 0;
    rcm.assign(NC, 0);
    rca.assign(NC, 0);
    rce.assign(NC, 0);
    rtmp.assign(NC, 0);
    cmask.assign(N, 0);
    rf_ready = true;
    rf_phase = 0;
    refine_adapt();
}

// first (children) fine cell of coarse cell c: interior coordinates 2 (cx - 1) + 1
#define CHILD_BASE(cx, cy, cz) ((long long)(2 * ((cx) - 1) + 1) + (long long)NX * ((2 * ((cy) - 1) + 1) + (long long)NY * (2 * ((cz) - 1) + 1)))

void LBMSolver::refine_explode(size_t c) {
    // coarse populations into the 8 children with a linear profile along each axis (offsets +-1/4 coarse
    // cell, zero mean: the mass is exactly the coarse mass). The slope is the centred difference of the
    // coarse neighbours, one-sided when only one neighbour is a coarse cell, zero when none is.
    const int cx = (int)(c % NCX), cy = (int)((c / NCX) % NCY), cz = (int)(c / ((size_t)NCX * NCY));
    const long long b = CHILD_BASE(cx, cy, cz);
    const long long st[3] = {1, NCX, (long long)NCX * NCY};
    const long long fst[3] = {1, NX, (long long)NX * NY};
    for (int i = 0; i < Q; ++i) {
        const float v = fcg[ccur][(size_t)i * NC + c];
        double slope[3];
        for (int a = 0; a < 3; ++a) {
            const bool hp = rcm[c + st[a]] != 0, hm = rcm[c - st[a]] != 0;
            const double fp = hp ? fcg[ccur][(size_t)i * NC + c + st[a]] : v, fm = hm ? fcg[ccur][(size_t)i * NC + c - st[a]] : v;
            slope[a] = (hp && hm) ? 0.5 * (fp - fm) : (hp ? (fp - v) : (hm ? (v - fm) : 0.0));
            if (!refine_linear) slope[a] = 0.0;
        }
        for (int k = 0; k < 8; ++k) {
            const int ox = k & 1, oy = (k >> 1) & 1, oz = (k >> 2) & 1;
            const long long p = b + ox * fst[0] + oy * fst[1] + oz * fst[2];
            const float val = (float)(v + 0.25 * ((ox ? 1 : -1) * slope[0] + (oy ? 1 : -1) * slope[1] + (oz ? 1 : -1) * slope[2]));
            f[0][(size_t)i * N + p] = val;
            f[1][(size_t)i * N + p] = val;
        }
    }
}

namespace {
// Chebyshev erosion of a mask on the padded coarse grid (outside = 0), separable
void erode(const std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::vector<uint8_t>& tmp, int NCX, int NCY, int NCZ, int r,
           bool par) {
    const size_t NC = in.size();
    out = in;
    for (int axis = 0; axis < 3; ++axis) {
        tmp = out;
        const long long st = axis == 0 ? 1 : (axis == 1 ? NCX : (long long)NCX * NCY);
        const int len = axis == 0 ? NCX : (axis == 1 ? NCY : NCZ);
#pragma omp parallel for schedule(static) if (par)
        for (long long c = 0; c < (long long)NC; ++c) {
            if (!tmp[c]) {
                out[c] = 0;
                continue;
            }
            const int pos = (int)((c / st) % len);
            uint8_t v = 1;
            for (int d = -r; d <= r && v; ++d) {
                const int q = pos + d;
                if (q < 0 || q >= len || !tmp[c + d * st]) v = 0;
            }
            out[c] = v;
        }
    }
}
}  // namespace

// parallel loop over the interior of the padded coarse grid (cx, cy, cz from 1 to NC? - 2), c the index
#define FOR_COARSE_ALL(...)                                                            \
    _Pragma("omp parallel for collapse(2) schedule(static) if (use_omp)")             \
    for (int cz = 1; cz < NCZ - 1; ++cz)                                               \
        for (int cy = 1; cy < NCY - 1; ++cy)                                           \
            for (int cx = 1; cx < NCX - 1; ++cx) {                                     \
                const long long c = cx + (long long)NCX * (cy + (long long)NCY * cz);  \
                __VA_ARGS__                                                            \
            }

void LBMSolver::refine_adapt() {
    const int hx = nx / 2, hy = ny / 2, hz = nz / 2;
    std::vector<uint8_t> ok(NC, 0), e_new, e_keep, tmp;
#pragma omp parallel for collapse(2) schedule(static) if (use_omp)
    for (int cz = 1; cz <= hz; ++cz)
        for (int cy = 1; cy <= hy; ++cy)
            for (int cx = 1; cx <= hx; ++cx) {
                const long long b = CHILD_BASE(cx, cy, cz);
                const long long kids[8] = {b, b + 1, b + NX, b + NX + 1, b + (long long)NX * NY, b + (long long)NX * NY + 1,
                                           b + (long long)NX * NY + NX, b + (long long)NX * NY + NX + 1};
                uint8_t v = 1;
                for (long long k : kids) v &= (flags[k] == LBM_FLUID);
                ok[(size_t)cx + (size_t)NCX * (cy + (size_t)NCY * cz)] = v;
            }
    erode(ok, e_new, tmp, NCX, NCY, NCZ, refine_margin, use_omp);
    erode(ok, e_keep, tmp, NCX, NCY, NCZ, refine_margin - 1, use_omp);
    std::vector<uint8_t> cand(NC, 0), bad(NC, 0);
#pragma omp parallel for schedule(static) if (use_omp)
    for (long long c = 0; c < (long long)NC; ++c) cand[c] = e_new[c] | (rcm[c] & e_keep[c]);
    // closure: two coarse cells joined by a face-diagonal link need the other two cells of their rectangle. A cell is bad when
    // it is one of such a pair with an incomplete rectangle (gather form); bad cells are removed, until none is left.
    long long dco[12], dp1[12], dp2[12];
    int ndiag = 0;
    for (int i = 1; i < Q; ++i) {
        if (std::abs(CX[i]) + std::abs(CY[i]) + std::abs(CZ[i]) != 2) continue;
        int ax[2], k = 0;
        const int cc[3] = {CX[i], CY[i], CZ[i]};
        for (int a = 0; a < 3; ++a)
            if (cc[a]) ax[k++] = a;
        const long long st[3] = {1, NCX, (long long)NCX * NCY};
        dco[ndiag] = coff[i];
        dp1[ndiag] = cc[ax[0]] * st[ax[0]];
        dp2[ndiag] = cc[ax[1]] * st[ax[1]];
        ++ndiag;
    }
    for (;;) {
        long long nbad = 0;
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : nbad) if (use_omp)
        for (int cz = 1; cz < NCZ - 1; ++cz)
            for (int cy = 1; cy < NCY - 1; ++cy)
                for (int cx = 1; cx < NCX - 1; ++cx) {
                    const long long c = cx + (long long)NCX * (cy + (long long)NCY * cz);
                    uint8_t b = 0;
                    if (cand[c]) {
                        for (int d = 0; d < ndiag && !b; ++d) {
                            if (cand[c - dco[d]] && !(cand[c - dp1[d]] && cand[c - dp2[d]])) b = 1;  // X as C
                            if (cand[c + dco[d]] && !(cand[c + dco[d] - dp1[d]] && cand[c + dco[d] - dp2[d]])) b = 1;  // X as S
                        }
                    }
                    bad[c] = b;
                    nbad += b;
                }
        if (!nbad) break;
#pragma omp parallel for schedule(static) if (use_omp)
        for (long long c = 0; c < (long long)NC; ++c)
            if (bad[c]) cand[c] = 0;
    }
    // transitions: blocks that leave the region are exploded, blocks that enter are averaged (both exact in mass)
    const std::vector<uint8_t> old = rcm;
#pragma omp parallel for collapse(2) schedule(static) if (use_omp)
    for (int cz = 1; cz <= hz; ++cz)
        for (int cy = 1; cy <= hy; ++cy)
            for (int cx = 1; cx <= hx; ++cx) {
                const size_t c = (size_t)cx + (size_t)NCX * (cy + (size_t)NCY * cz);
                if (old[c] && !cand[c]) refine_explode(c);  // uses fcg[ccur] and the old mask (rcm)
            }
    const double gcx = 2.0 * g_lat.x, gcy = 2.0 * g_lat.y, gcz = 2.0 * g_lat.z;
#pragma omp parallel for collapse(2) schedule(static) if (use_omp)
    for (int cz = 1; cz <= hz; ++cz)
        for (int cy = 1; cy <= hy; ++cy)
            for (int cx = 1; cx <= hx; ++cx) {
                const size_t c = (size_t)cx + (size_t)NCX * (cy + (size_t)NCY * cz);
                if (old[c] || !cand[c]) continue;
                const long long b = CHILD_BASE(cx, cy, cz);
                const long long kids[8] = {b, b + 1, b + NX, b + NX + 1, b + (long long)NX * NY, b + (long long)NX * NY + 1,
                                           b + (long long)NX * NY + NX, b + (long long)NX * NY + NX + 1};
                double rh = 1.0, jx = 0, jy = 0, jz = 0;
                for (int i = 0; i < Q; ++i) {
                    double s = 0.0;
                    for (long long k : kids) s += f[cur][(size_t)i * N + k];
                    const float v = (float)(s / 8.0);
                    fcg[0][(size_t)i * NC + c] = v;
                    fcg[1][(size_t)i * NC + c] = v;
                    rh += v;
                    jx += CX[i] * (double)v;
                    jy += CY[i] * (double)v;
                    jz += CZ[i] * (double)v;
                }
                const double ux = (jx + 0.5 * rh * gcx) / rh, uy = (jy + 0.5 * rh * gcy) / rh, uz = (jz + 0.5 * rh * gcz) / rh;
                for (long long k : kids) {
                    rho[k] = (float)rh;
                    mass[k] = (float)rh;
                    u[k] = (float)ux;
                    u[N + k] = (float)uy;
                    u[2 * N + k] = (float)uz;
                }
            }
    rcm = cand;
    // layer A, exploded set E and the blocks next to the region (their fine cells get the relaxation time floor)
    FOR_COARSE_ALL({
        uint8_t a = 0;
        if (rcm[c])
            for (int i = 1; i < Q && !a; ++i) a = !rcm[c + coff[i]];
        rca[c] = a;
    })
    FOR_COARSE_ALL({
        uint8_t e = 0, nr = 0;
        if (rcm[c]) {
            e = rca[c];
            for (int i = 1; i < Q && !e; ++i) e = rca[c + coff[i]] != 0;
        } else {
            for (int i = 1; i < Q && !nr; ++i) nr = rcm[c + coff[i]] != 0;
        }
        rce[c] = e;
        rtmp[c] = nr;
    })
    // fine cell masks
    const bool floor_on = refine_tau_floor > 0.0;
#pragma omp parallel for collapse(2) schedule(static) if (use_omp)
    for (int z = 1; z <= nz; ++z)
        for (int y = 1; y <= ny; ++y)
            for (int x = 1; x <= nx; ++x) {
                const long long n = x + (long long)NX * (y + (long long)NY * z);
                const size_t c = (size_t)((x - 1) / 2 + 1) + (size_t)NCX * (((y - 1) / 2 + 1) + (size_t)NCY * ((z - 1) / 2 + 1));
                cmask[n] = rcm[c] ? (rca[c] ? 1 : 2) : ((rtmp[c] && floor_on) ? 4 : 0);
            }
    // explosion of the transition layer
#pragma omp parallel for collapse(2) schedule(static) if (use_omp)
    for (int cz = 1; cz <= hz; ++cz)
        for (int cy = 1; cy <= hy; ++cy)
            for (int cx = 1; cx <= hx; ++cx) {
                const size_t c = (size_t)cx + (size_t)NCX * (cy + (size_t)NCY * cz);
                if (rce[c]) refine_explode(c);
            }
}

void LBMSolver::refine_stream_ghosts() {
    // children of the first coarse layer only stream (pull, no collision); src = f[cur], dst = f[1 - cur]
    const float* src = f[cur].data();
    float* dst = f[1 - cur].data();
#pragma omp parallel for collapse(2) schedule(static) if (use_omp)
    for (int z = 1; z <= nz; ++z)
        for (int y = 1; y <= ny; ++y)
            for (int x = 1; x <= nx; ++x) {
                const long long n = x + (long long)NX * (y + (long long)NY * z);
                if (cmask[n] != 1) continue;
                dst[n] = src[n];
                for (int i = 1; i < Q; ++i) dst[(size_t)i * N + n] = src[(size_t)i * N + n - off[i]];
            }
}

void LBMSolver::refine_coarse_step() {
    const int hx = nx / 2, hy = ny / 2, hz = nz / 2;
    const double tau_0 = 0.5 + 0.5 * (tau0 - 0.5);
    const double cs_term = 18.0 * std::sqrt(2.0) * smagorinsky * smagorinsky;
    const bool trt = collision == LBM_TRT;
    const double lam = trt_lambda;
    const double gx = 2.0 * g_lat.x, gy = 2.0 * g_lat.y, gz = 2.0 * g_lat.z;
    const double uc2 = u_clamp * u_clamp;
    const float* fine = f[cur].data();
    const float* src = fcg[ccur].data();
    float* dst = fcg[1 - ccur].data();
#pragma omp parallel for collapse(2) schedule(static) if (use_omp)
    for (int cz = 1; cz <= hz; ++cz)
        for (int cy = 1; cy <= hy; ++cy)
            for (int cx = 1; cx <= hx; ++cx) {
                const long long c = cx + (long long)NCX * (cy + (long long)NCY * cz);
                if (!rcm[c]) continue;
                const long long b = CHILD_BASE(cx, cy, cz);
                const long long kids[8] = {b, b + 1, b + NX, b + NX + 1, b + (long long)NX * NY, b + (long long)NX * NY + 1,
                                           b + (long long)NX * NY + NX, b + (long long)NX * NY + NX + 1};
                double fi[Q];
                fi[0] = src[c];
                for (int i = 1; i < Q; ++i) {
                    const long long s = c - coff[i];
                    if (rcm[s]) fi[i] = src[(size_t)i * NC + s];
                    else {
                        double a = 0.0;
                        for (long long k : kids) a += fine[(size_t)i * N + k];
                        fi[i] = a / 8.0;
                    }
                }
                double rh = 1.0, jx = 0, jy = 0, jz = 0;
                for (int i = 0; i < Q; ++i) {
                    rh += fi[i];
                    jx += CX[i] * fi[i];
                    jy += CY[i] * fi[i];
                    jz += CZ[i] * fi[i];
                }
                rh = std::max(rh, 1e-3);
                const double Fx = rh * gx, Fy = rh * gy, Fz = rh * gz;
                double ux = (jx + 0.5 * Fx) / rh, uy = (jy + 0.5 * Fy) / rh, uz = (jz + 0.5 * Fz) / rh;
                double usq = ux * ux + uy * uy + uz * uz;
                if (usq > uc2) {
                    const double sc = u_clamp / std::sqrt(usq);
                    ux *= sc;
                    uy *= sc;
                    uz *= sc;
                    usq = uc2;
                }
                double feq[Q];
                equilibrium(rh, ux, uy, uz, feq);
                double tau = tau_0;
                if (cs_term > 0.0) {
                    double pxx = 0, pyy = 0, pzz = 0, pxy = 0, pxz = 0, pyz = 0;
                    for (int i = 1; i < Q; ++i) {
                        const double d = fi[i] - feq[i];
                        pxx += CX[i] * CX[i] * d;
                        pyy += CY[i] * CY[i] * d;
                        pzz += CZ[i] * CZ[i] * d;
                        pxy += CX[i] * CY[i] * d;
                        pxz += CX[i] * CZ[i] * d;
                        pyz += CY[i] * CZ[i] * d;
                    }
                    const double Qn = std::sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz));
                    tau = 0.5 * (tau_0 + std::sqrt(tau_0 * tau_0 + cs_term * Qn / rh));
                }
                const double wp = 1.0 / tau;
                const double wm = trt ? 1.0 / (0.5 + lam / (tau - 0.5)) : wp;
                const double uF = ux * Fx + uy * Fy + uz * Fz;
                float* d0 = dst + c;
                d0[0] = (float)(fi[0] - wp * (fi[0] - feq[0]) + (1.0 - 0.5 * wp) * W0 * (-3.0 * uF));
                for (int i = 1; i < Q; i += 2) {
                    const int o = i + 1;
                    const double cu = CX[i] * ux + CY[i] * uy + CZ[i] * uz;
                    const double cF = CX[i] * Fx + CY[i] * Fy + CZ[i] * Fz;
                    const double fp = 0.5 * (fi[i] + fi[o]), fm = 0.5 * (fi[i] - fi[o]);
                    const double ep = 0.5 * (feq[i] + feq[o]), em = 0.5 * (feq[i] - feq[o]);
                    const double Sp = (1.0 - 0.5 * wp) * WQ[i] * (-3.0 * uF + 9.0 * cu * cF);
                    const double Sm = (1.0 - 0.5 * wm) * WQ[i] * 3.0 * cF;
                    const double cp = -wp * (fp - ep) + Sp;
                    const double cm = -wm * (fm - em) + Sm;
                    d0[(size_t)i * NC] = (float)(fi[i] + cp + cm);
                    d0[(size_t)o * NC] = (float)(fi[o] + cp - cm);
                }
                for (long long k : kids) {
                    rho[k] = (float)rh;
                    mass[k] = (float)rh;
                    u[k] = (float)ux;
                    u[N + k] = (float)uy;
                    u[2 * N + k] = (float)uz;
                }
            }
    ccur = 1 - ccur;
}

void LBMSolver::refine_cycle() {
    refine_coarse_step();
    refine_adapt();
}

}  // namespace rsim
