#include "mpm.hpp"

#include <chrono>
#include <stdexcept>

#include "svd3.hpp"

namespace rsim {

namespace {
constexpr int PAD = 3;    // grid nodes outside the domain on every side
constexpr int BLOCK = 4;  // nodes per block edge for the coloured P2G (must be >= 3)
using clk = std::chrono::steady_clock;
inline double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }
}  // namespace

void MPMMaterial::finalize() {
    if (E <= 0 || density <= 0 || nu <= -1.0 || nu >= 0.5) throw std::invalid_argument("MPM material: need E > 0, density > 0, -1 < nu < 0.5");
    mu = E / (2.0 * (1.0 + nu));
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    if (dp_fit < 0 || dp_fit > 2) throw std::invalid_argument("MPM material: dp_fit must be 0, 1 or 2");
    alpha = alpha_of(friction_deg);
    // isotropic log strain e*I gives mean Kirchhoff stress (3 lam + 2 mu) e
    eps_c = cohesion / (3.0 * lam + 2.0 * mu);
    wave_speed = std::sqrt((lam + 2.0 * mu) / density);
}

double MPMMaterial::alpha_of(double friction_deg) const {
    const double sphi = std::sin(std::max(friction_deg, 0.0) * M_PI / 180.0);
    double A;
    if (dp_fit == 1) A = sphi;
    else if (dp_fit == 2) A = 3.0 * sphi / std::sqrt(9.0 + 3.0 * sphi * sphi);
    else A = 6.0 * sphi / (std::sqrt(3.0) * (3.0 - sphi));
    return std::sqrt(2.0) * A / 3.0;
}

MPMSolver::MPMSolver(const V3& lo_, const V3& hi_, double dx_, const V3& g) : lo(lo_), hi(hi_), gravity(g), dx(dx_) {
    if (dx <= 0) throw std::invalid_argument("MPM: dx must be > 0");
    for (int a = 0; a < 3; ++a)
        if (!(hi[a] > lo[a])) throw std::invalid_argument("MPM: need hi > lo on every axis");
    inv_dx = 1.0 / dx;
    origin = lo - V3{PAD * dx, PAD * dx, PAD * dx};
    int n[3];
    for (int a = 0; a < 3; ++a) {
        int cells = (int)std::ceil((hi[a] - lo[a]) * inv_dx - 1e-9);
        n[a] = cells + 1 + 2 * PAD;
    }
    nx = n[0];
    ny = n[1];
    nz = n[2];
    if ((double)nx * ny * nz > 2.0e9) throw std::invalid_argument("MPM: grid too large");
    grid.assign((size_t)4 * nx * ny * nz, 0.0f);
    nbx = (nx + BLOCK - 1) / BLOCK;
    nby = (ny + BLOCK - 1) / BLOCK;
    nbz = (nz + BLOCK - 1) / BLOCK;
}

int MPMSolver::add_material(const MPMMaterial& m_) {
    MPMMaterial mm = m_;
    mm.finalize();
    materials.push_back(mm);
    return (int)materials.size() - 1;
}

void MPMSolver::add_particles(int n, const float* xin, const float* vin, const float* vol, int matid) {
    if (matid < 0 || matid >= (int)materials.size()) throw std::invalid_argument("MPM: unknown material id");
    const MPMMaterial& mm = materials[matid];
    size_t N0 = m.size(), N1 = N0 + n;
    x.resize(3 * N1);
    v.resize(3 * N1);
    C.resize(9 * N1, 0.0f);
    F.resize(9 * N1, 0.0f);
    tau.resize(6 * N1, 0.0f);
    rq.resize(4 * N1, 0.0f);
    vc.resize(N1, 0.0f);
    q.resize(N1, 0.0f);
    m.resize(N1);
    vol0.resize(N1);
    mat.resize(N1);
    for (int i = 0; i < n; ++i) {
        size_t p = N0 + i;
        for (int a = 0; a < 3; ++a) {
            x[3 * p + a] = xin[3 * i + a];
            v[3 * p + a] = vin ? vin[3 * i + a] : 0.0f;
        }
        for (int a = 0; a < 9; ++a) {
            C[9 * p + a] = 0.0f;
            F[9 * p + a] = (a % 4 == 0) ? 1.0f : 0.0f;
        }
        for (int a = 0; a < 6; ++a) tau[6 * p + a] = 0.0f;
        rq[4 * p] = 1.0f;
        rq[4 * p + 1] = rq[4 * p + 2] = rq[4 * p + 3] = 0.0f;
        vc[p] = 0.0f;
        q[p] = 0.0f;
        vol0[p] = vol[i];
        m[p] = (float)(mm.density * vol[i]);
        mat[p] = matid;
    }
}

void MPMSolver::set_colliders(const std::vector<OrientedBox>& c) {
    if (c.size() != colliders.size()) {
        col_force_last.assign(3 * c.size(), 0.0);
        col_torque_last.assign(3 * c.size(), 0.0);
        col_impulse.assign(3 * c.size(), 0.0);
        col_ang_impulse.assign(3 * c.size(), 0.0);
    }
    colliders = c;
}

void MPMSolver::set_wall(int face, int type, double friction) {
    if (face < 0 || face > 5) throw std::invalid_argument("MPM: wall face must be 0..5");
    if (type < 0 || type > 2) throw std::invalid_argument("MPM: wall type must be 0 (sticky), 1 (slip), 2 (separate)");
    wall_type[face] = type;
    wall_friction[face] = friction;
}

void MPMSolver::reset_force_accumulators() {
    std::fill(col_impulse.begin(), col_impulse.end(), 0.0);
    std::fill(col_ang_impulse.begin(), col_ang_impulse.end(), 0.0);
    for (int a = 0; a < 3; ++a) wall_impulse[a] = 0.0;
    acc_time = 0.0;
}

double MPMSolver::suggest_dt(double cfl) const {
    double c = 0.0;
    for (const auto& mm : materials) c = std::max(c, mm.wave_speed);
    double vb = vmax_particles;
    for (const auto& b : colliders) vb = std::max(vb, norm(b.v) + norm(b.w) * norm(b.h));
    if (steps == 0) {  // no G2P yet: take the speed from the particle array
        double vm = 0;
        for (size_t p = 0; p < m.size(); ++p) {
            double s = (double)v[3 * p] * v[3 * p] + (double)v[3 * p + 1] * v[3 * p + 1] + (double)v[3 * p + 2] * v[3 * p + 2];
            vm = std::max(vm, s);
        }
        vb = std::max(vb, std::sqrt(vm));
    }
    return cfl * dx / (c + vb + 1e-12);
}

// ------------------------------------------------------------------------------------------- binning

void MPMSolver::bin_particles() {
    const long long N = (long long)m.size();
    use_omp = N >= 2048;
    const int nblocks = nbx * nby * nbz;
    block_of.resize(N);
    order.resize(N);
    block_start.assign(nblocks + 1, 0);
    const double lox = lo.x - dx, loy = lo.y - dx, loz = lo.z - dx;
    const double hix = hi.x + dx, hiy = hi.y + dx, hiz = hi.z + dx;
    float* X = x.data();
    int32_t* bs = block_start.data();
#pragma omp parallel for schedule(static) if (use_omp)
    for (long long p = 0; p < N; ++p) {
        float* xp = X + 3 * p;
        xp[0] = (float)std::min(std::max((double)xp[0], lox), hix);
        xp[1] = (float)std::min(std::max((double)xp[1], loy), hiy);
        xp[2] = (float)std::min(std::max((double)xp[2], loz), hiz);
        int bi = (int)(((double)xp[0] - origin.x) * inv_dx - 0.5);
        int bj = (int)(((double)xp[1] - origin.y) * inv_dx - 0.5);
        int bk = (int)(((double)xp[2] - origin.z) * inv_dx - 0.5);
        int b = bi / BLOCK + nbx * (bj / BLOCK + nby * (bk / BLOCK));
        block_of[p] = b;
#pragma omp atomic
        bs[b + 1] += 1;
    }
    for (int b = 0; b < nblocks; ++b) bs[b + 1] += bs[b];
    cursor.assign(block_start.begin(), block_start.end() - 1);
    int32_t* cur = cursor.data();
#pragma omp parallel for schedule(static) if (use_omp)
    for (long long p = 0; p < N; ++p) {
        int b = block_of[p];
        int pos;
#pragma omp atomic capture
        pos = cur[b]++;
        order[pos] = (int32_t)p;
    }
    for (auto& l : active_blocks) l.clear();
    all_blocks.clear();
    for (int b = 0; b < nblocks; ++b) {
        if (bs[b + 1] == bs[b]) continue;
        int bi = b % nbx, bj = (b / nbx) % nby, bk = b / (nbx * nby);
        active_blocks[(bi & 1) | ((bj & 1) << 1) | ((bk & 1) << 2)].push_back(b);
        all_blocks.push_back(b);
    }
    // deterministic order inside each block (one parallel region over all non-empty blocks)
    const int na = (int)all_blocks.size();
#pragma omp parallel for schedule(dynamic, 16) if (use_omp)
    for (int t = 0; t < na; ++t) {
        int b = all_blocks[t];
        std::sort(order.begin() + bs[b], order.begin() + bs[b + 1]);
    }
}

// ------------------------------------------------------------------------------------------- P2G

void MPMSolver::p2g(double dt) {
    const size_t nn = (size_t)nx * ny * nz;
    float* G = grid.data();
    const bool par_grid = nn >= 32768;
#pragma omp parallel for schedule(static) if (par_grid)
    for (long long i = 0; i < (long long)(4 * nn); ++i) G[i] = 0.0f;

    const double stress_scale = -dt * 4.0 * inv_dx * inv_dx;
    const int sx = 1, sy = nx, sz = nx * ny;
#pragma omp parallel if (use_omp)
    {
        for (int color = 0; color < 8; ++color) {
            const std::vector<int32_t>& lst = active_blocks[color];
            const int nl = (int)lst.size();
#pragma omp for schedule(dynamic, 1)
            for (int t = 0; t < nl; ++t) {
                const int b = lst[t];
                for (int k = block_start[b]; k < block_start[b + 1]; ++k) {
                    const int p = order[k];
                    const float* xp = &x[3 * p];
                    double X[3] = {((double)xp[0] - origin.x) * inv_dx, ((double)xp[1] - origin.y) * inv_dx,
                                   ((double)xp[2] - origin.z) * inv_dx};
                    int base[3];
                    double fx[3], w[3][3];
                    for (int a = 0; a < 3; ++a) {
                        base[a] = (int)(X[a] - 0.5);
                        fx[a] = X[a] - base[a];
                        w[a][0] = 0.5 * (1.5 - fx[a]) * (1.5 - fx[a]);
                        w[a][1] = 0.75 - (fx[a] - 1.0) * (fx[a] - 1.0);
                        w[a][2] = 0.5 * (fx[a] - 0.5) * (fx[a] - 0.5);
                    }
                    const double mp = m[p];
                    const float* Cp = &C[9 * p];
                    const float* tp = &tau[6 * p];  // xx yy zz xy xz yz
                    const double s = stress_scale * vol0[p];
                    double A[9];
                    A[0] = s * tp[0] + mp * Cp[0];
                    A[1] = s * tp[3] + mp * Cp[1];
                    A[2] = s * tp[4] + mp * Cp[2];
                    A[3] = s * tp[3] + mp * Cp[3];
                    A[4] = s * tp[1] + mp * Cp[4];
                    A[5] = s * tp[5] + mp * Cp[5];
                    A[6] = s * tp[4] + mp * Cp[6];
                    A[7] = s * tp[5] + mp * Cp[7];
                    A[8] = s * tp[2] + mp * Cp[8];
                    const double mv[3] = {mp * v[3 * p], mp * v[3 * p + 1], mp * v[3 * p + 2]};
                    const size_t n0 = (size_t)base[0] * sx + (size_t)base[1] * sy + (size_t)base[2] * sz;
                    for (int c = 0; c < 3; ++c) {
                        const double dz = (c - fx[2]) * dx;
                        for (int bb = 0; bb < 3; ++bb) {
                            const double dy = (bb - fx[1]) * dx;
                            const double wyz = w[1][bb] * w[2][c];
                            float* g = G + 4 * (n0 + (size_t)bb * sy + (size_t)c * sz);
                            for (int a = 0; a < 3; ++a, g += 4) {
                                const double dxp = (a - fx[0]) * dx;
                                const double wt = w[0][a] * wyz;
                                g[0] += (float)(wt * (mv[0] + A[0] * dxp + A[1] * dy + A[2] * dz));
                                g[1] += (float)(wt * (mv[1] + A[3] * dxp + A[4] * dy + A[5] * dz));
                                g[2] += (float)(wt * (mv[2] + A[6] * dxp + A[7] * dy + A[8] * dz));
                                g[3] += (float)(wt * mp);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------- grid update

namespace {
// Boundary condition on velocity v for a boundary with outward (into the material) normal n
// and boundary velocity vb. Returns the new velocity.
inline V3 apply_bc(const V3& v, const V3& n, const V3& vb, int type, double mu) {
    V3 vr = v - vb;
    double vn = dot(vr, n);
    if (type == MPM_STICKY) return vb;
    if (type == MPM_SEPARATE && vn >= 0.0) return v;
    V3 vt = vr - vn * n;
    if (vn < 0.0 && mu > 0.0) {
        double nt = norm(vt);
        if (nt > 1e-30) {
            double f = std::max(0.0, 1.0 + mu * vn / nt);
            vt = f * vt;
        }
    }
    return vb + vt;
}
}  // namespace

void MPMSolver::grid_update(double dt) {
    const int K = (int)colliders.size();
    const int stride = 6 * K + 3;
    const int nt = num_threads();
    thread_acc.assign((size_t)nt * stride, 0.0);
    float* G = grid.data();
    const double eps = 1e-9 * dx;
    const bool par_grid = (long long)nx * ny * nz >= 32768;
#pragma omp parallel if (par_grid)
    {
        double* acc = thread_acc.data() + (size_t)thread_id() * stride;
#pragma omp for collapse(2) schedule(static)
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    float* g = G + 4 * ((size_t)i + (size_t)nx * ((size_t)j + (size_t)ny * k));
                    const double mass = g[3];
                    if (mass <= 0.0) {
                        g[0] = g[1] = g[2] = 0.0f;
                        continue;
                    }
                    V3 vel{g[0] / mass + dt * gravity.x, g[1] / mass + dt * gravity.y, g[2] / mass + dt * gravity.z};
                    const V3 pos{origin.x + i * dx, origin.y + j * dx, origin.z + k * dx};
                    // domain walls
                    const V3 v0 = vel;
                    for (int a = 0; a < 3; ++a) {
                        if (pos[a] <= lo[a] + eps) {
                            V3 n;
                            n[a] = 1.0;
                            vel = apply_bc(vel, n, V3{}, wall_type[2 * a], wall_friction[2 * a]);
                        } else if (pos[a] >= hi[a] - eps) {
                            V3 n;
                            n[a] = -1.0;
                            vel = apply_bc(vel, n, V3{}, wall_type[2 * a + 1], wall_friction[2 * a + 1]);
                        }
                    }
                    for (int a = 0; a < 3; ++a) acc[6 * K + a] += mass * (vel[a] - v0[a]);
                    // kinematic colliders
                    for (int c = 0; c < K; ++c) {
                        const OrientedBox& B = colliders[c];
                        V3 n;
                        double d = B.sdf(pos, n);
                        if (d >= B.padding) continue;
                        V3 vb = B.velocity_at(pos);
                        V3 vn = apply_bc(vel, n, vb, B.type, B.friction);
                        V3 dp = mass * (vn - vel);
                        V3 r = pos - B.c;
                        V3 tq = cross(r, dp);
                        for (int a = 0; a < 3; ++a) {
                            acc[6 * c + a] += dp[a];
                            acc[6 * c + 3 + a] += tq[a];
                        }
                        vel = vn;
                    }
                    g[0] = (float)vel.x;
                    g[1] = (float)vel.y;
                    g[2] = (float)vel.z;
                }
            }
    }
    // reduce: impulse / dt = force on the material
    for (int c = 0; c < K; ++c)
        for (int a = 0; a < 3; ++a) {
            double fi = 0, ti = 0;
            for (int t = 0; t < nt; ++t) {
                fi += thread_acc[(size_t)t * stride + 6 * c + a];
                ti += thread_acc[(size_t)t * stride + 6 * c + 3 + a];
            }
            col_force_last[3 * c + a] = fi / dt;
            col_torque_last[3 * c + a] = ti / dt;
            col_impulse[3 * c + a] += fi;
            col_ang_impulse[3 * c + a] += ti;
        }
    for (int a = 0; a < 3; ++a) {
        double fi = 0;
        for (int t = 0; t < nt; ++t) fi += thread_acc[(size_t)t * stride + 6 * K + a];
        wall_force_last[a] = fi / dt;
        wall_impulse[a] += fi;
    }
}

// ------------------------------------------------------------------------------------------- G2P + plasticity

namespace {

// Drucker-Prager return mapping in Hencky strain. eps: principal log strains (in/out),
// vc: volume correction (in/out), returns the plastic increment dq.
inline double sand_projection(double eps[3], double& vc, const MPMMaterial& mm, double alpha) {
    const double ec = mm.eps_c;
    double es[3] = {eps[0] - ec, eps[1] - ec, eps[2] - ec};
    double tr = es[0] + es[1] + es[2] + vc;
    if (tr >= 0.0) {  // expansion beyond the apex: stress free (or the cohesive apex stress)
        double dq = std::sqrt(es[0] * es[0] + es[1] * es[1] + es[2] * es[2]);
        vc = mm.volume_correction ? (float)tr : 0.0f;
        eps[0] = eps[1] = eps[2] = ec;
        return dq;
    }
    // absorb the remembered volume into the elastic strain (continuous), then project
    for (int a = 0; a < 3; ++a) es[a] += vc / 3.0;
    vc = 0.0;
    const double mean = tr / 3.0;
    double eh[3] = {es[0] - mean, es[1] - mean, es[2] - mean};
    double nh = std::sqrt(eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]);
    double dgamma = nh + (3.0 * mm.lam + 2.0 * mm.mu) / (2.0 * mm.mu) * tr * alpha;
    if (dgamma <= 0.0 || nh < 1e-30) {
        for (int a = 0; a < 3; ++a) eps[a] = es[a] + ec;
        return 0.0;
    }
    for (int a = 0; a < 3; ++a) eps[a] = es[a] - dgamma / nh * eh[a] + ec;
    return dgamma;
}

}  // namespace

void MPMSolver::g2p(double dt) {
    const long long N = (long long)m.size();
    const float* G = grid.data();
    const int sy = nx, sz = nx * ny;
    const double cscale = 4.0 * inv_dx * inv_dx;
    double vmax2 = 0.0;
    const double lox = lo.x - dx, loy = lo.y - dx, loz = lo.z - dx;
    const double hix = hi.x + dx, hiy = hi.y + dx, hiz = hi.z + dx;
#pragma omp parallel for schedule(static) reduction(max : vmax2) if (use_omp)
    for (long long p = 0; p < N; ++p) {
        float* xp = &x[3 * p];
        double X[3] = {((double)xp[0] - origin.x) * inv_dx, ((double)xp[1] - origin.y) * inv_dx,
                       ((double)xp[2] - origin.z) * inv_dx};
        int base[3];
        double fx[3], w[3][3];
        for (int a = 0; a < 3; ++a) {
            base[a] = (int)(X[a] - 0.5);
            fx[a] = X[a] - base[a];
            w[a][0] = 0.5 * (1.5 - fx[a]) * (1.5 - fx[a]);
            w[a][1] = 0.75 - (fx[a] - 1.0) * (fx[a] - 1.0);
            w[a][2] = 0.5 * (fx[a] - 0.5) * (fx[a] - 0.5);
        }
        double nv[3] = {0, 0, 0}, B[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        const size_t n0 = (size_t)base[0] + (size_t)base[1] * sy + (size_t)base[2] * sz;
        for (int c = 0; c < 3; ++c) {
            const double dz = (c - fx[2]) * dx;
            for (int bb = 0; bb < 3; ++bb) {
                const double dy = (bb - fx[1]) * dx;
                const double wyz = w[1][bb] * w[2][c];
                const float* g = G + 4 * (n0 + (size_t)bb * sy + (size_t)c * sz);
                for (int a = 0; a < 3; ++a, g += 4) {
                    const double dxp = (a - fx[0]) * dx;
                    const double wt = w[0][a] * wyz;
                    const double gv[3] = {wt * g[0], wt * g[1], wt * g[2]};
                    nv[0] += gv[0];
                    nv[1] += gv[1];
                    nv[2] += gv[2];
                    for (int r = 0; r < 3; ++r) {
                        B[3 * r + 0] += gv[r] * dxp;
                        B[3 * r + 1] += gv[r] * dy;
                        B[3 * r + 2] += gv[r] * dz;
                    }
                }
            }
        }
        float* vp = &v[3 * p];
        float* Cp = &C[9 * p];
        for (int a = 0; a < 3; ++a) vp[a] = (float)nv[a];
        for (int a = 0; a < 9; ++a) Cp[a] = (float)(cscale * B[a]);
        vmax2 = std::max(vmax2, nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);
        xp[0] = (float)std::min(std::max((double)xp[0] + dt * nv[0], lox), hix);
        xp[1] = (float)std::min(std::max((double)xp[1] + dt * nv[1], loy), hiy);
        xp[2] = (float)std::min(std::max((double)xp[2] + dt * nv[2], loz), hiz);

        // F <- (I + dt C) F
        M3 Fo, Fn;
        float* Fp = &F[9 * p];
        for (int a = 0; a < 9; ++a) Fo.m[a] = Fp[a];
        M3 L;
        for (int a = 0; a < 9; ++a) L.m[a] = dt * cscale * B[a];
        L.m[0] += 1.0;
        L.m[4] += 1.0;
        L.m[8] += 1.0;
        Fn = matmul(L, Fo);

        const MPMMaterial& mm = materials[mat[p]];
        M3 U, V;
        double sg[3];
        svd3_warm(Fn, quat_to_matrix(&rq[4 * p]), U, sg, V);
        matrix_to_quat(V, &rq[4 * p]);
        double eps[3];
        for (int a = 0; a < 3; ++a) eps[a] = std::log(std::max(std::fabs(sg[a]), 1e-6));
        if (mm.model == MPM_SAND) {
            double alpha = mm.alpha;
            if (mm.hardening) {
                double qq = q[p];
                double phi = mm.h0 + (mm.h1 * qq - mm.h3) * std::exp(-mm.h2 * qq);
                alpha = mm.alpha_of(phi);
            }
            double vcp = vc[p];
            double dq = sand_projection(eps, vcp, mm, alpha);
            vc[p] = (float)vcp;
            q[p] += (float)dq;
            // F = U exp(eps) V^T
            double se[3] = {std::exp(eps[0]), std::exp(eps[1]), std::exp(eps[2])};
            for (int r = 0; r < 3; ++r)
                for (int cc = 0; cc < 3; ++cc)
                    Fn(r, cc) = U(r, 0) * se[0] * V(cc, 0) + U(r, 1) * se[1] * V(cc, 1) + U(r, 2) * se[2] * V(cc, 2);
        }
        for (int a = 0; a < 9; ++a) Fp[a] = (float)Fn.m[a];
        // Kirchhoff stress tau = U diag(2 mu eps + lam tr eps) U^T
        const double tre = eps[0] + eps[1] + eps[2];
        double d[3];
        for (int a = 0; a < 3; ++a) d[a] = 2.0 * mm.mu * eps[a] + mm.lam * tre;
        auto T = [&](int r, int cc) { return U(r, 0) * d[0] * U(cc, 0) + U(r, 1) * d[1] * U(cc, 1) + U(r, 2) * d[2] * U(cc, 2); };
        float* tp = &tau[6 * p];
        tp[0] = (float)T(0, 0);
        tp[1] = (float)T(1, 1);
        tp[2] = (float)T(2, 2);
        tp[3] = (float)T(0, 1);
        tp[4] = (float)T(0, 2);
        tp[5] = (float)T(1, 2);
    }
    vmax_particles = std::sqrt(vmax2);
}

// ------------------------------------------------------------------------------------------- driver

void MPMSolver::step(double dt) {
    if (!(dt > 0)) throw std::invalid_argument("MPM: dt must be > 0");
    if (materials.empty() && !m.empty()) throw std::runtime_error("MPM: no material");
    auto t0 = clk::now();
    if (!m.empty()) bin_particles();
    auto t1 = clk::now();
    if (!m.empty()) p2g(dt);
    auto t2 = clk::now();
    grid_update(dt);
    auto t3 = clk::now();
    if (!m.empty()) g2p(dt);
    auto t4 = clk::now();
    for (auto& b : colliders) b.integrate(dt);
    t_bin = secs(t0, t1);
    t_p2g = secs(t1, t2);
    t_grid = secs(t2, t3);
    t_g2p = secs(t3, t4);
    time += dt;
    acc_time += dt;
    ++steps;
}

int MPMSolver::advance(double T, double cfl, double max_dt) {
    double t = 0.0;
    int n = 0;
    while (t < T * (1.0 - 1e-12)) {
        double dt = std::min(suggest_dt(cfl), max_dt);
        double rem = T - t;
        if (dt >= rem) dt = rem;
        else if (dt > 0.5 * rem) dt = 0.5 * rem;  // avoid a tiny last step
        step(dt);
        t += dt;
        ++n;
    }
    return n;
}

}  // namespace rsim
