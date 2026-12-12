#include "lbm.hpp"

#include <atomic>
#include <chrono>
#include <stdexcept>

namespace rsim {

namespace {
constexpr int Q = 19;
constexpr int CX[Q] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
constexpr int CY[Q] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
constexpr int CZ[Q] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
constexpr double W0 = 1.0 / 3.0, WS = 1.0 / 18.0, WD = 1.0 / 36.0;
constexpr double WQ[Q] = {W0, WS, WS, WS, WS, WS, WS, WD, WD, WD, WD, WD, WD, WD, WD, WD, WD, WD, WD};
constexpr int OPP[Q] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};

// transition flags (surface update only)
constexpr uint8_t T_TO_FLUID = 1, T_TO_GAS = 2, T_NEW_IF = 4, T_FLUID_TO_IF = 8, T_DROP = 16, T_CLIP = 32;
constexpr double KAPPA = 1e-3;   // conversion threshold on the mass
constexpr double KAPPA_L = 0.1;  // threshold for lonely interface cells (Thuerey)
constexpr int FRAG_NB = 3;       // droplet fragments: at most this many interface neighbours (a sheet has more)

using clk = std::chrono::steady_clock;
inline double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// shifted equilibrium f_eq - w for all directions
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

inline void atomic_or(uint8_t& t, uint8_t b) { std::atomic_ref<uint8_t>(t).fetch_or(b, std::memory_order_relaxed); }
inline void atomic_and(uint8_t& t, uint8_t b) { std::atomic_ref<uint8_t>(t).fetch_and(b, std::memory_order_relaxed); }
}  // namespace

LBMSolver::LBMSolver(int nx_, int ny_, int nz_, const V3& lo_, double dx_, double dt_, double rho_phys_)
    : nx(nx_), ny(ny_), nz(nz_), lo(lo_), dx(dx_), dt(dt_), rho_phys(rho_phys_) {
    if (nx < 1 || ny < 1 || nz < 1) throw std::invalid_argument("LBM: need at least one cell per axis");
    if (dx <= 0 || dt <= 0 || rho_phys <= 0) throw std::invalid_argument("LBM: dx, dt, rho_phys must be > 0");
    use_omp = (long long)nx * ny * nz >= 16384;
    NX = nx + 2;
    NY = ny + 2;
    NZ = nz + 2;
    N = (size_t)NX * NY * NZ;
    if ((double)N * Q > 4.0e9) throw std::invalid_argument("LBM: lattice too large");
    for (int i = 0; i < Q; ++i) off[i] = (long long)CX[i] + (long long)NX * (CY[i] + (long long)NY * CZ[i]);
    f[0].assign((size_t)Q * N, 0.0f);
    f[1].assign((size_t)Q * N, 0.0f);
    flags.assign(N, LBM_SOLID);
    mass.assign(N, 0.0f);
    phi.assign(N, 0.0f);
    rho.assign(N, 1.0f);
    u.assign(3 * N, 0.0f);
    obst.assign(N, -1);
    stamp.assign(N, -1);
    tflag.assign(N, 0);
    excess.assign(N, 0.0f);
    force_last.assign(3, 0.0);
    torque_last.assign(3, 0.0);
    impulse.assign(3, 0.0);
    ang_impulse.assign(3, 0.0);
}

long long LBMSolver::wrap(long long n) const {
    if (!(periodic[0] || periodic[1] || periodic[2])) return n;
    long long x = n % NX, y = (n / NX) % NY, z = n / ((long long)NX * NY);
    if (periodic[0]) x = (x == 0) ? nx : (x == nx + 1 ? 1 : x);
    if (periodic[1]) y = (y == 0) ? ny : (y == ny + 1 ? 1 : y);
    if (periodic[2]) z = (z == 0) ? nz : (z == nz + 1 ? 1 : z);
    return x + (long long)NX * (y + (long long)NY * z);
}

// parallel loop over the interior cells; the body sees x, y, z and the cell index n
#define FOR_INTERIOR(...)                                                    \
    _Pragma("omp parallel for collapse(2) schedule(static) if (use_omp)")   \
    for (int z = 1; z <= nz; ++z)                                            \
        for (int y = 1; y <= ny; ++y)                                        \
            for (int x = 1; x <= nx; ++x) {                                  \
                const long long n = x + (long long)NX * (y + (long long)NY * z); \
                __VA_ARGS__                                                  \
            }

void LBMSolver::sync_ghosts() {
    // copy the interior boundary planes into the ghost layer of periodic axes
    auto copy_cell = [&](long long d, long long s) {
        for (int i = 0; i < Q; ++i) f[cur][(size_t)i * N + d] = f[cur][(size_t)i * N + s];
        flags[d] = flags[s];
        mass[d] = mass[s];
        phi[d] = phi[s];
        rho[d] = rho[s];
        u[d] = u[s];
        u[N + d] = u[N + s];
        u[2 * N + d] = u[2 * N + s];
        obst[d] = obst[s];
    };
    if (periodic[0])
        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y) {
                long long b = (long long)NX * (y + (long long)NY * z);
                copy_cell(b + 0, b + nx);
                copy_cell(b + nx + 1, b + 1);
            }
    if (periodic[1])
        for (int z = 0; z < NZ; ++z)
            for (int x = 0; x < NX; ++x) {
                auto id = [&](int y) { return x + (long long)NX * (y + (long long)NY * z); };
                copy_cell(id(0), id(ny));
                copy_cell(id(ny + 1), id(1));
            }
    if (periodic[2])
        for (int y = 0; y < NY; ++y)
            for (int x = 0; x < NX; ++x) {
                auto id = [&](int z) { return x + (long long)NX * (y + (long long)NY * z); };
                copy_cell(id(0), id(nz));
                copy_cell(id(nz + 1), id(1));
            }
}

void LBMSolver::update_neighbour_status() {
    // new flags are staged in tflag so that neighbour reads never race with writes
    FOR_INTERIOR({
        uint8_t fl = flags[n] & (LBM_FLUID | LBM_INTERFACE | LBM_GAS | LBM_SOLID | LBM_MOVING);
        float ph = 0.0f;
        if (fl & LBM_FLUID) ph = 1.0f;
        else if (fl & LBM_INTERFACE) {
            ph = (float)std::min(std::max((double)mass[n] / std::max((double)rho[n], 1e-6), 0.0), 1.0);
            bool hf = false, hg = false;
            for (int i = 1; i < Q; ++i) {
                uint8_t g = flags[nb(n, i)];
                hf |= (g & LBM_FLUID) != 0;
                hg |= (g & LBM_GAS) != 0;
            }
            if (!hf) fl |= LBM_NO_FLUID_NB;
            if (!hg) fl |= LBM_NO_GAS_NB;
        }
        tflag[n] = fl;
        phi[n] = ph;
    })
    FOR_INTERIOR({
        flags[n] = tflag[n];
        tflag[n] = 0;
    })
}

void LBMSolver::initialize(const float* phi_in, const uint8_t* solid, const float* rho_in, const float* u_in) {
    std::fill(flags.begin(), flags.end(), (uint8_t)LBM_SOLID);
    std::fill(obst.begin(), obst.end(), (int16_t)-1);
    moving_cells.clear();
    obstacles_dirty = !obstacles.empty();
    mass_pool = mass_lost = mass_obstacles = mass_injected = mass_spread = mass_dropped = 0.0;
    drops.clear();
    clamped = 0;
    std::fill(mass.begin(), mass.end(), 0.0f);
    std::fill(u.begin(), u.end(), 0.0f);
    std::fill(rho.begin(), rho.end(), 1.0f);
    auto lin = [&](int x, int y, int z) { return (size_t)(x - 1) + (size_t)nx * ((size_t)(y - 1) + (size_t)ny * (z - 1)); };
    FOR_INTERIOR({
        size_t c = lin(x, y, z);
        uint8_t fl;
        if (solid && solid[c]) fl = LBM_SOLID;
        else if (!free_surface) fl = LBM_FLUID;
        else if (phi_in[c] >= 1.0f) fl = LBM_FLUID;
        else if (phi_in[c] <= 1e-6f) fl = LBM_GAS;
        else fl = LBM_INTERFACE;
        flags[n] = fl;
        rho[n] = rho_in ? rho_in[c] : 1.0f;
        if (u_in && fl != LBM_GAS && fl != LBM_SOLID) {
            u[n] = u_in[3 * c];
            u[N + n] = u_in[3 * c + 1];
            u[2 * N + n] = u_in[3 * c + 2];
        }
    })
    if (periodic[0] || periodic[1] || periodic[2]) sync_ghosts();
    // a fluid cell next to gas becomes interface (full)
    std::vector<uint8_t> tmp(flags);
    FOR_INTERIOR({
        if (flags[n] & LBM_FLUID) {
            for (int i = 1; i < Q; ++i)
                if (flags[nb(n, i)] & LBM_GAS) {
                    tmp[n] = LBM_INTERFACE;
                    break;
                }
        }
    })
    flags.swap(tmp);
    FOR_INTERIOR({
        size_t c = lin(x, y, z);
        uint8_t fl = flags[n];
        double r = rho[n];
        double feq[Q];
        equilibrium(r, u[n], u[N + n], u[2 * N + n], feq);
        for (int i = 0; i < Q; ++i) {
            f[0][(size_t)i * N + n] = (float)feq[i];
            f[1][(size_t)i * N + n] = (float)feq[i];
        }
        if (fl & LBM_FLUID) mass[n] = (float)r;
        else if (fl & LBM_INTERFACE) mass[n] = (float)(r * std::min(std::max((double)phi_in[c], 0.0), 1.0));
        else mass[n] = 0.0f;
        if (fl & (LBM_GAS | LBM_SOLID)) {
            rho[n] = 1.0f;
            u[n] = u[N + n] = u[2 * N + n] = 0.0f;
        }
    })
    cur = 0;
    update_neighbour_status();
    sync_ghosts();
    rf_ready = false;  // refinement starts after two uniform steps
    rf_warm = 0;
    rf_phase = 0;
    cmask.clear();
    rcm.clear();
}

void LBMSolver::set_obstacles(const std::vector<OrientedBox>& obs) {
    if (obs.size() > 32000) throw std::invalid_argument("LBM: too many obstacles");
    size_t K = obs.size();
    if (K != obstacles.size()) {
        force_last.assign(3 * (K + 1), 0.0);
        torque_last.assign(3 * (K + 1), 0.0);
        impulse.assign(3 * (K + 1), 0.0);
        ang_impulse.assign(3 * (K + 1), 0.0);
    }
    obstacles = obs;
    obstacles_dirty = true;
}

void LBMSolver::set_ports(const int16_t* ids, const std::vector<V3>& vel) {
    if ((int)vel.size() > LBM_MAX_PORTS) throw std::invalid_argument("LBM: too many ports");
    for (size_t n = 0; n < N; ++n) {
        if (flags[n] & LBM_PORT) {
            flags[n] &= (uint8_t)~LBM_PORT;
            obst[n] = -1;
        }
    }
    for (size_t n = 0; n < N; ++n) {
        if (ids[n] < 0) continue;
        if (ids[n] >= (int)vel.size()) throw std::invalid_argument("LBM: port id out of range");
        if (!(flags[n] & LBM_SOLID)) throw std::invalid_argument("LBM: a port cell must be solid (wall layer or solid cell)");
        flags[n] |= LBM_PORT;
        obst[n] = ids[n];
    }
    port_vel = vel;
    port_mass.assign(LBM_MAX_PORTS, 0.0);
}

void LBMSolver::set_port_velocity(const std::vector<V3>& vel) {
    if (vel.size() != port_vel.size()) throw std::invalid_argument("LBM: port count mismatch");
    port_vel = vel;
}

void LBMSolver::reset_force_accumulators() {
    std::fill(impulse.begin(), impulse.end(), 0.0);
    std::fill(ang_impulse.begin(), ang_impulse.end(), 0.0);
    acc_time = 0.0;
}

double LBMSolver::total_mass() const {
    double s = 0.0;
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : s) if (use_omp)
    for (int z = 1; z <= nz; ++z)
        for (int y = 1; y <= ny; ++y)
            for (int x = 1; x <= nx; ++x) {
                const long long n = x + (long long)NX * (y + (long long)NY * z);
                if (flags[n] & LBM_FLUID) s += rho[n];
                else if (flags[n] & LBM_INTERFACE) s += mass[n];
            }
    for (const Drop& d : drops) s += d.m;
    return s + mass_pool;
}

// ------------------------------------------------------------------------------------------- obstacles

void LBMSolver::voxelize_obstacles() {
    const int K = (int)obstacles.size();
    std::vector<int32_t> new_cells;
    for (int k = 0; k < K; ++k) {
        V3 blo, bhi;
        obstacles[k].aabb(0.0, blo, bhi);
        int i0 = std::max(1, (int)std::floor((blo.x - lo.x) / dx - 0.5) + 1), i1 = std::min(nx, (int)std::ceil((bhi.x - lo.x) / dx - 0.5) + 1);
        int j0 = std::max(1, (int)std::floor((blo.y - lo.y) / dx - 0.5) + 1), j1 = std::min(ny, (int)std::ceil((bhi.y - lo.y) / dx - 0.5) + 1);
        int k0 = std::max(1, (int)std::floor((blo.z - lo.z) / dx - 0.5) + 1), k1 = std::min(nz, (int)std::ceil((bhi.z - lo.z) / dx - 0.5) + 1);
        for (int z = k0; z <= k1; ++z)
            for (int y = j0; y <= j1; ++y)
                for (int x = i0; x <= i1; ++x) {
                    const long long n = x + (long long)NX * (y + (long long)NY * z);
                    if ((flags[n] & LBM_SOLID) && !(flags[n] & LBM_MOVING)) continue;  // static wall
                    if (stamp[n] >= 0) continue;
                    V3 p{lo.x + (x - 0.5) * dx, lo.y + (y - 0.5) * dx, lo.z + (z - 0.5) * dx};
                    if (!obstacles[k].inside(p)) continue;
                    stamp[n] = (int16_t)k;
                    new_cells.push_back((int32_t)n);
                }
    }
    float* fc = f[cur].data();
    auto is_new_solid = [&](long long n) { return stamp[n] >= 0; };
    // 1) newly covered cells: their liquid mass goes to the displacement pool, which is spread
    //    over the free surface after the step (raises the level instead of a local pressure spike)
    for (int32_t n : new_cells) {
        uint8_t fl = flags[n];
        if (fl & LBM_MOVING) continue;
        double mcell = (fl & LBM_FLUID) ? rho[n] : ((fl & LBM_INTERFACE) ? mass[n] : 0.0);
        mass_pool += mcell;
        mass_obstacles += std::fabs(mcell);
        flags[n] = LBM_SOLID | LBM_MOVING;
        mass[n] = 0.0f;
        phi[n] = 0.0f;
    }
    // 2) uncovered cells
    std::vector<int32_t> uncovered;
    for (int32_t n : moving_cells)
        if (!is_new_solid(n)) uncovered.push_back(n);
    for (int32_t n : uncovered) flags[n] = LBM_SOLID | LBM_MOVING;  // keep "not liquid" while deciding
    std::vector<uint8_t> decision(uncovered.size());
    std::vector<double> drho(uncovered.size());
    std::vector<V3> du(uncovered.size());
    // decide: liquid neighbours and no gas neighbour -> fluid, no liquid neighbour -> gas, else
    // interface (empty); a fluid decision next to a cell decided gas is downgraded to a full
    // interface cell. Mass given to new cells is taken from the displacement pool.
    for (size_t c = 0; c < uncovered.size(); ++c) {
        long long n = uncovered[c];
        bool has_liq = false, has_gas = false;
        double rs = 0;
        int cnt = 0;
        for (int i = 1; i < Q; ++i) {
            long long m = nb(n, i);
            uint8_t g = flags[m];
            if (g & (LBM_FLUID | LBM_INTERFACE)) {
                has_liq = true;
                rs += rho[m];
                ++cnt;
            }
            if (g & LBM_GAS) has_gas = true;
        }
        int k = obst[n];
        V3 p{lo.x + ((n % NX) - 0.5) * dx, lo.y + (((n / NX) % NY) - 0.5) * dx, lo.z + ((n / ((long long)NX * NY)) - 0.5) * dx};
        V3 uw = k >= 0 && k < K ? (dt / dx) * obstacles[k].velocity_at(p) : V3{};
        du[c] = uw;
        drho[c] = cnt ? rs / cnt : 1.0;
        decision[c] = !has_liq ? LBM_GAS : (has_gas ? LBM_INTERFACE : LBM_FLUID);
        if (!free_surface) decision[c] = LBM_FLUID;
    }
    std::vector<uint8_t> full_if(uncovered.size(), 0);
    if (free_surface) {
        for (size_t c = 0; c < uncovered.size(); ++c) obst[uncovered[c]] = (int16_t)(-2 - (int)decision[c]);  // temp tag
        for (size_t c = 0; c < uncovered.size(); ++c) {
            if (decision[c] != LBM_FLUID) continue;
            long long n = uncovered[c];
            for (int i = 1; i < Q; ++i)
                if (obst[nb(n, i)] == (int16_t)(-2 - (int)LBM_GAS)) {
                    full_if[c] = 1;
                    break;
                }
        }
        for (size_t c = 0; c < uncovered.size(); ++c) {
            if (full_if[c]) decision[c] = LBM_INTERFACE;
            obst[uncovered[c]] = -1;
        }
    }
    for (size_t c = 0; c < uncovered.size(); ++c) {
        long long n = uncovered[c];
        uint8_t d = decision[c];
        double r = (d == LBM_GAS) ? 1.0 : drho[c];
        V3 uw = (d == LBM_GAS) ? V3{} : du[c];
        double feq[Q];
        equilibrium(r, uw.x, uw.y, uw.z, feq);
        for (int i = 0; i < Q; ++i) fc[(size_t)i * N + n] = (float)feq[i];
        flags[n] = d;
        rho[n] = (float)r;
        u[n] = (float)uw.x;
        u[N + n] = (float)uw.y;
        u[2 * N + n] = (float)uw.z;
        if (d == LBM_FLUID || full_if[c]) {
            mass[n] = (float)r;
            phi[n] = 1.0f;
            mass_pool -= r;
            mass_obstacles += r;
        } else {
            mass[n] = 0.0f;
            phi[n] = 0.0f;
        }
    }
    for (int32_t n : moving_cells) obst[n] = -1;
    for (int32_t n : new_cells) {
        obst[n] = stamp[n];
        stamp[n] = -1;
    }
    moving_cells.swap(new_cells);
}

// ------------------------------------------------------------------------------------------- stream + collide

void LBMSolver::stream_collide() {
    const int K = (int)obstacles.size();
    const int NP = LBM_MAX_PORTS;
    const int stride = 6 * (K + 1) + 2 + NP;  // forces / torques, clamp count, wall mass injection, port mass
    const int nt = num_threads();
    thread_acc.assign((size_t)nt * stride, 0.0);
    const float* src = f[cur].data();
    float* dst = f[1 - cur].data();
    // obstacle kinematics in lattice units, positions relative to lo in cells
    std::vector<V3> oc(K), ov(K), ow(K);
    for (int k = 0; k < K; ++k) {
        oc[k] = (1.0 / dx) * (obstacles[k].c - lo);
        ov[k] = (dt / dx) * obstacles[k].v;
        ow[k] = dt * obstacles[k].w;
    }
    const double tau_0 = tau0;
    const double cs_term = 18.0 * std::sqrt(2.0) * smagorinsky * smagorinsky;
    const bool trt = collision == LBM_TRT;
    const double lam = trt_lambda;
    const double gx = g_lat.x, gy = g_lat.y, gz = g_lat.z;
    const double uc2 = u_clamp * u_clamp;
    const bool wgrav = interface_force_by_mass;
    const bool surf_hydro = surface_hydrostatic;
    const uint8_t* cmk = (refine && rf_ready) ? cmask.data() : nullptr;
    const double tau_floor_rf = refine_tau_floor;

#pragma omp parallel if (use_omp)
    {
        double* acc = thread_acc.data() + (size_t)thread_id() * stride;
#pragma omp for collapse(2) schedule(static)
        for (int z = 1; z <= nz; ++z)
            for (int y = 1; y <= ny; ++y)
                for (int x = 1; x <= nx; ++x) {
                    const long long n = x + (long long)NX * (y + (long long)NY * z);
                    const uint8_t fl = flags[n];
                    if (fl & (LBM_SOLID | LBM_GAS)) continue;
                    if (cmk && (cmk[n] & 3)) continue;  // covered by a coarse cell (refinement)
                    const double ux0 = u[n], uy0 = u[N + n], uz0 = u[2 * N + n];
                    const double rho0 = rho[n];
                    double wall_dm = 0.0;
                    double port_dm = 0.0;
                    // gas pressure at the links of interface cells: the hydrostatic pressure of a
                    // locally flat surface at distance phi - 1/2 from the cell centre along the normal
                    // n, taken at the link midpoint: p_i = rho (g . n) (n . (x_link - x_surface)),
                    // rho_A,i = 1 + 3 p_i (zero for a vertical surface, -(1 - phi) rho g for a level one)
                    double sn_d = 0.0, sn_gn = 0.0, snx = 0.0, sny = 0.0, snz = 0.0;
                    const bool scorr = surf_hydro && (fl & LBM_INTERFACE);
                    if (scorr) {
                        double gpx = 0, gpy = 0, gpz = 0;
                        const double ph0 = phi[n];
                        for (int i = 1; i < Q; ++i) {
                            const long long m = n + off[i];
                            const double pm = (flags[m] & LBM_SOLID) ? ph0 : (double)phi[m];
                            gpx += WQ[i] * CX[i] * pm;
                            gpy += WQ[i] * CY[i] * pm;
                            gpz += WQ[i] * CZ[i] * pm;
                        }
                        double gl = std::sqrt(gpx * gpx + gpy * gpy + gpz * gpz);
                        double nxs, nys, nzs;
                        if (gl > 1e-8) {
                            nxs = -gpx / gl;
                            nys = -gpy / gl;
                            nzs = -gpz / gl;
                        } else {
                            const double gg = std::sqrt(gx * gx + gy * gy + gz * gz);
                            nxs = gg > 0 ? -gx / gg : 0.0;
                            nys = gg > 0 ? -gy / gg : 0.0;
                            nzs = gg > 0 ? -gz / gg : 1.0;
                        }
                        sn_d = std::min(std::max(ph0, 0.0), 1.0) - 0.5;
                        sn_gn = gx * nxs + gy * nys + gz * nzs;
                        snx = nxs;
                        sny = nys;
                        snz = nzs;
                    }
                    double fi[Q];
                    fi[0] = src[n];
                    for (int i = 1; i < Q; ++i) {
                        const long long s = n - off[i];
                        const uint8_t fs = flags[s];
                        if (fs & LBM_SOLID) {
                            const double fout = src[(size_t)OPP[i] * N + n];
                            double fin = fout;
                            double uw[3] = {0, 0, 0};
                            int slot = K;
                            double r[3] = {x - 1.0 + 0.5 - 0.5 * CX[i], y - 1.0 + 0.5 - 0.5 * CY[i], z - 1.0 + 0.5 - 0.5 * CZ[i]};
                            if ((fs & LBM_MOVING) && obst[s] >= 0 && obst[s] < K) {
                                const int k = obst[s];
                                slot = k;
                                r[0] -= oc[k].x;
                                r[1] -= oc[k].y;
                                r[2] -= oc[k].z;
                                uw[0] = ov[k].x + ow[k].y * r[2] - ow[k].z * r[1];
                                uw[1] = ov[k].y + ow[k].z * r[0] - ow[k].x * r[2];
                                uw[2] = ov[k].z + ow[k].x * r[1] - ow[k].y * r[0];
                                const double inj = 6.0 * WQ[i] * rho0 * (CX[i] * uw[0] + CY[i] * uw[1] + CZ[i] * uw[2]);
                                fin += inj;
                                wall_dm += inj;  // mass pushed in (or drawn out) by the moving wall
                            }
                            double fi_port = 0.0;
                            if (fs & LBM_PORT) {  // velocity bounce-back of a port, reference density 1
                                const int pid = obst[s];
                                const V3& pv = port_vel[pid];
                                fi_port = 6.0 * WQ[i] * (CX[i] * pv.x + CY[i] * pv.y + CZ[i] * pv.z);
                                // a drawing link takes from an interface cell only its wetted part (as the
                                // moving wall below): a sink cannot draw liquid that is not there
                                const double dmp = (fi_port < 0.0 && (fl & LBM_INTERFACE)) ? fi_port * (double)phi[n] : fi_port;
                                port_dm += dmp;
                                acc[6 * (K + 1) + 2 + pid] += dmp;
                            }
                            fi[i] = fin + fi_port;
                            // force on the solid (Galilean invariant momentum exchange)
                            const double Fx = -CX[i] * (fout + fin) + uw[0] * (fin - fout);
                            const double Fy = -CY[i] * (fout + fin) + uw[1] * (fin - fout);
                            const double Fz = -CZ[i] * (fout + fin) + uw[2] * (fin - fout);
                            double* a = acc + 6 * slot;
                            a[0] += Fx;
                            a[1] += Fy;
                            a[2] += Fz;
                            a[3] += r[1] * Fz - r[2] * Fy;
                            a[4] += r[2] * Fx - r[0] * Fz;
                            a[5] += r[0] * Fy - r[1] * Fx;
                        } else if (fs & LBM_GAS) {
                            const double cu = CX[i] * ux0 + CY[i] * uy0 + CZ[i] * uz0;
                            const double usq = ux0 * ux0 + uy0 * uy0 + uz0 * uz0;
                            double rA = 1.0;
                            if (scorr) rA = 1.0 + 3.0 * rho0 * sn_gn * (-0.5 * (CX[i] * snx + CY[i] * sny + CZ[i] * snz) - sn_d);
                            fi[i] = 2.0 * WQ[i] * ((rA - 1.0) + rA * (4.5 * cu * cu - 1.5 * usq)) - src[(size_t)OPP[i] * N + n];
                        } else {
                            fi[i] = src[(size_t)i * N + s];
                        }
                    }
                    // mass exchange of interface cells
                    // the moving wall pushes (draws) liquid in proportion to the wetted part of the
                    // cell: full in liquid cells (their mass is rho), phi in interface cells
                    if (fl & LBM_INTERFACE) wall_dm *= (double)phi[n];
                    double dm = wall_dm + port_dm;
                    if (fl & LBM_INTERFACE) {
                        const int st_c = ((fl & LBM_NO_FLUID_NB) && !(fl & LBM_NO_GAS_NB)) ? 1 : (((fl & LBM_NO_GAS_NB) && !(fl & LBM_NO_FLUID_NB)) ? 2 : 0);
                        const double phn = phi[n];
                        for (int i = 1; i < Q; ++i) {
                            const long long m = n + off[i];
                            const uint8_t g = flags[m];
                            if (!(g & (LBM_FLUID | LBM_INTERFACE))) continue;
                            const double fin = src[(size_t)OPP[i] * N + m];
                            const double fout = src[(size_t)i * N + n];
                            if (g & LBM_FLUID) {
                                dm += fin - fout;
                            } else {
                                const int st_n = ((g & LBM_NO_FLUID_NB) && !(g & LBM_NO_GAS_NB)) ? 1 : (((g & LBM_NO_GAS_NB) && !(g & LBM_NO_FLUID_NB)) ? 2 : 0);
                                double se;
                                if (st_c == st_n) se = fin - fout;
                                else if (st_c == 0) se = (st_n == 1) ? fin : -fout;
                                else if (st_c == 1) se = -fout;
                                else se = fin;
                                dm += se * 0.5 * (phn + phi[m]);
                            }
                        }
                    }
                    // moments
                    double rh = 1.0, jx = 0, jy = 0, jz = 0;
                    for (int i = 0; i < Q; ++i) {
                        rh += fi[i];
                        jx += CX[i] * fi[i];
                        jy += CY[i] * fi[i];
                        jz += CZ[i] * fi[i];
                    }
                    if ((fl & LBM_INTERFACE) && (rh < 0.5 || rh > 1.5)) {
                        // degenerate interface cell (density collapsed or blown up, seen in thin
                        // sheets breaking up): its distributions are reset to the equilibrium at the
                        // nearest admissible density. Interface mass is tracked separately and the
                        // exchange with the neighbours uses the same distributions, so this keeps the
                        // mass; it stops such cells from turning into liquid cells of density ~0.
                        const double r0 = std::max(rh, 1e-3), rc = std::min(std::max(rh, 0.5), 1.5);
                        double vx = jx / r0, vy = jy / r0, vz = jz / r0;
                        const double vv = vx * vx + vy * vy + vz * vz;
                        if (vv > uc2) {
                            const double sc = u_clamp / std::sqrt(vv);
                            vx *= sc;
                            vy *= sc;
                            vz *= sc;
                        }
                        equilibrium(rc, vx, vy, vz, fi);
                        rh = rc;
                        jx = rc * vx;
                        jy = rc * vy;
                        jz = rc * vz;
                    }
                    rh = std::max(rh, 1e-3);
                    acc[6 * (K + 1) + 1] += wall_dm;
                    // body force: rho g. At the free surface the gas part of a partly filled cell is
                    // taken out of the weight by the surface pressure above (scorr); interface cells
                    // without a gas neighbour (no surface link to carry that correction) get phi rho g.
                    // Plain rho g everywhere made the walls carry sum rho (1 - phi) g more than the
                    // liquid's weight at rest. interface_force_by_mass: phi rho g in every interface cell.
                    const bool wcell = (fl & LBM_INTERFACE) && (wgrav || (surf_hydro && (fl & LBM_NO_GAS_NB)));
                    const double mg = wcell ? rh * (double)phi[n] : rh;
                    const double Fx = mg * gx, Fy = mg * gy, Fz = mg * gz;
                    double ux = (jx + 0.5 * Fx) / rh, uy = (jy + 0.5 * Fy) / rh, uz = (jz + 0.5 * Fz) / rh;
                    double usq = ux * ux + uy * uy + uz * uz;
                    if (usq > uc2) {
                        const double s = u_clamp / std::sqrt(usq);
                        ux *= s;
                        uy *= s;
                        uz *= s;
                        usq = uc2;
                        acc[6 * (K + 1)] += 1.0;
                    }
                    double feq[Q];
                    equilibrium(rh, ux, uy, uz, feq);
                    // relaxation rates (Smagorinsky on the viscous rate)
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
                    if (cmk && (cmk[n] & 4)) tau = std::max(tau, tau_floor_rf);  // fine cells next to the coarse region: relaxation time floor
                    const double wp = 1.0 / tau;
                    const double wm = trt ? 1.0 / (0.5 + lam / (tau - 0.5)) : wp;
                    const double uF = ux * Fx + uy * Fy + uz * Fz;
                    float* d0 = dst + n;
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
                        d0[(size_t)i * N] = (float)(fi[i] + cp + cm);
                        d0[(size_t)o * N] = (float)(fi[o] + cp - cm);
                    }
                    rho[n] = (float)rh;
                    u[n] = (float)ux;
                    u[N + n] = (float)uy;
                    u[2 * N + n] = (float)uz;
                    if (fl & LBM_FLUID) mass[n] = (float)rh;
                    else mass[n] += (float)dm;
                }
    }
    // reduce forces
    const double fscale = rho_phys * dx * dx * dx * dx / (dt * dt);
    const double tscale = fscale * dx;
    for (int k = 0; k <= K; ++k)
        for (int a = 0; a < 3; ++a) {
            double fs = 0, ts = 0;
            for (int t = 0; t < nt; ++t) {
                fs += thread_acc[(size_t)t * stride + 6 * k + a];
                ts += thread_acc[(size_t)t * stride + 6 * k + 3 + a];
            }
            force_last[3 * k + a] = fs * fscale;
            torque_last[3 * k + a] = ts * tscale;
            impulse[3 * k + a] += fs * fscale * dt;
            ang_impulse[3 * k + a] += ts * tscale * dt;
        }
    double cl = 0, inj = 0;
    for (int t = 0; t < nt; ++t) {
        cl += thread_acc[(size_t)t * stride + 6 * (K + 1)];
        inj += thread_acc[(size_t)t * stride + 6 * (K + 1) + 1];
    }
    clamped += (long long)cl;
    // The moving-wall term of the bounce-back adds (or draws) mass next to moving obstacles: this is
    // the liquid the wall pushes away before it covers the cell (or the liquid that follows it before
    // the cell is uncovered). Covered / uncovered cells already hand their mass to / take it from the
    // displacement pool, so the injected mass is taken back from the pool: the total is conserved
    // exactly, and only the small mismatch between the two (staircase timing, wetted area) is spread
    // over the free surface.
    for (int p = 0; p < NP && p < (int)port_mass.size(); ++p) {
        double pm = 0;
        for (int t = 0; t < nt; ++t) pm += thread_acc[(size_t)t * stride + 6 * (K + 1) + 2 + p];
        port_mass[p] += pm;
    }
    mass_pool -= inj;
    mass_injected += inj;
    if (cmk) refine_stream_ghosts();
    cur = 1 - cur;
}

// ------------------------------------------------------------------------------------------- free surface

void LBMSolver::surface_update() {
    float* fc = f[cur].data();
    // lattice direction along gravity (its largest component; 0: no gravity)
    int down = 0;
    {
        const double ga[3] = {g_lat.x, g_lat.y, g_lat.z};
        int a = 0;
        for (int b = 1; b < 3; ++b)
            if (std::fabs(ga[b]) > std::fabs(ga[a])) a = b;
        if (ga[a] != 0.0) down = 2 * a + (ga[a] < 0.0 ? 2 : 1);  // 1 / 2: +x / -x, 3 / 4: y, 5 / 6: z
    }
    // 1) mark interface cells that fill or empty
    FOR_INTERIOR({
        tflag[n] = 0;
        const uint8_t fl = flags[n];
        if (fl & LBM_INTERFACE) {
            const double r = rho[n], ms = mass[n];
            bool hf = false, hg = false, ha = false, hp = false;
            int ni = 0;
            for (int i = 1; i < Q; ++i) {
                uint8_t g = flags[nb(n, i)];
                hp |= (g & LBM_PORT) != 0;
                hf |= (g & LBM_FLUID) != 0;
                hg |= (g & LBM_GAS) != 0;
                ni += (g & LBM_INTERFACE) != 0;
                // an interface neighbour attached to the liquid (it has a liquid-cell neighbour itself)
                ha |= (g & LBM_INTERFACE) && !(g & LBM_NO_FLUID_NB);
            }
            // a droplet cannot move in the cell scheme (liquid enters a gas cell only next to a cell
            // that fills), so it would hang in the air for good: a single cell without liquid
            // neighbours, or a cell of a fragment of a few interface cells that touch only each other
            // (no liquid cell within two cells, at most FRAG_NB interface neighbours) with gas below
            // it, e.g. spray left above the surface by a wave or by a cup moved down under it (a film
            // resting on a wall and a thin sheet or stream keep moving through the lattice). It
            // leaves the lattice as a droplet particle (step 6, advance_drops) that flies
            // ballistically and is put back where it meets liquid (a fragment's cells merge into
            // each other until a single cell flies off); tested before filling, so that a fragment
            // cell does not become a liquid cell in the air.
            const bool frag = !ha && ni <= FRAG_NB && down && (flags[nb(n, down)] & LBM_GAS);
            // a cell next to a port that does not draw from it (a source, or a stopped port that may become one) is
            // kept as an interface cell: a source needs a cell in front of it to inject into. Next to a drawing port
            // (sink) the cell converts like any other. Net port injection into the cell, as in stream_collide: the
            // neighbour m = n + c_i streams into n along -c_i, 6 w_i (-c_i . v).
            bool keep = false;
            if (hp) {
                double inj = 0.0;
                for (int i = 1; i < Q; ++i) {
                    const long long m = nb(n, i);
                    if (!(flags[m] & LBM_PORT)) continue;
                    const V3& pv = port_vel[obst[m]];
                    inj -= WQ[i] * (CX[i] * pv.x + CY[i] * pv.y + CZ[i] * pv.z);
                }
                keep = inj >= 0.0;
            }
            if (!hf && (ni == 0 || frag) && !keep) tflag[n] = T_TO_GAS | T_DROP;
            else if (ms > (1.0 + KAPPA) * r || (ms >= (1.0 - KAPPA_L) * r && !hg)) tflag[n] = T_TO_FLUID;
            else if ((ms < -KAPPA * r || (ms <= KAPPA_L * r && !hf)) && !keep) tflag[n] = T_TO_GAS;
            // a kept cell that would empty: its negative mass goes to the neighbours as the excess of an emptied
            // cell (step 6) and its flag stays, so the mass stays bounded (it ran to -33 and below without this)
            else if (keep && ms < -KAPPA * r) tflag[n] = T_CLIP;
        }
    })
    // 2) filled cells: gas neighbours become interface, emptying neighbours are kept
    FOR_INTERIOR({
        if (tflag[n] & T_TO_FLUID) {
            for (int i = 1; i < Q; ++i) {
                long long m = nb(n, i);
                if (flags[m] & LBM_GAS) atomic_or(tflag[m], T_NEW_IF);
                else if (flags[m] & LBM_INTERFACE) atomic_and(tflag[m], (uint8_t)~T_TO_GAS);
            }
        }
    })
    // 3) initialise new interface cells from the average of their liquid neighbours
    FOR_INTERIOR({
        if (tflag[n] & T_NEW_IF) {
            double rs = 0, us[3] = {0, 0, 0};
            int cnt = 0;
            for (int i = 1; i < Q; ++i) {
                long long m = nb(n, i);
                if ((flags[m] & (LBM_FLUID | LBM_INTERFACE)) && !(tflag[m] & T_NEW_IF)) {
                    rs += rho[m];
                    us[0] += u[m];
                    us[1] += u[N + m];
                    us[2] += u[2 * N + m];
                    ++cnt;
                }
            }
            double r = cnt ? rs / cnt : 1.0;
            double ux = cnt ? us[0] / cnt : 0, uy = cnt ? us[1] / cnt : 0, uz = cnt ? us[2] / cnt : 0;
            double feq[Q];
            equilibrium(r, ux, uy, uz, feq);
            for (int i = 0; i < Q; ++i) fc[(size_t)i * N + n] = (float)feq[i];
            rho[n] = (float)r;
            u[n] = (float)ux;
            u[N + n] = (float)uy;
            u[2 * N + n] = (float)uz;
            mass[n] = 0.0f;
        }
    })
    // 4) emptied cells: fluid neighbours become interface
    FOR_INTERIOR({
        if (tflag[n] & T_TO_GAS) {
            for (int i = 1; i < Q; ++i) {
                long long m = nb(n, i);
                if (flags[m] & LBM_FLUID) atomic_or(tflag[m], T_FLUID_TO_IF);
            }
        }
    })
    // 5) apply the conversions, collect converted cells
    std::vector<std::vector<int32_t>> conv(num_threads());
#pragma omp parallel if (use_omp)
    {
        std::vector<int32_t>& mine = conv[thread_id()];
#pragma omp for collapse(2) schedule(static)
        for (int z = 1; z <= nz; ++z)
            for (int y = 1; y <= ny; ++y)
                for (int x = 1; x <= nx; ++x) {
                    const long long n = x + (long long)NX * (y + (long long)NY * z);
                    const uint8_t t = tflag[n];
                    if (!t) continue;
                    if (t & T_TO_FLUID) {
                        flags[n] = LBM_FLUID;
                        excess[n] = mass[n] - rho[n];
                        mass[n] = rho[n];
                        mine.push_back((int32_t)n);
                    } else if (t & T_TO_GAS) {
                        flags[n] = LBM_GAS;
                        excess[n] = mass[n];
                        mass[n] = 0.0f;
                        mine.push_back((int32_t)n);
                    } else if (t & T_CLIP) {  // kept interface cell next to a port, emptied: flag unchanged
                        excess[n] = mass[n];
                        mass[n] = 0.0f;
                        mine.push_back((int32_t)n);
                    } else if (t & T_NEW_IF) {
                        flags[n] = LBM_INTERFACE;
                    } else if (t & T_FLUID_TO_IF) {
                        flags[n] = LBM_INTERFACE;
                        mass[n] = rho[n];
                    }
                }
    }
    // 6) distribute the excess mass to interface neighbours (fluid neighbours if there is none)
    for (auto& lst : conv)
        for (int32_t n : lst) {
            const double ex = excess[n];
            excess[n] = 0.0f;
            if (ex == 0.0) continue;
            if ((tflag[n] & T_DROP) && ex > 0.0) {
                const long long xi = n % NX, yi = (n / NX) % NY, zi = n / ((long long)NX * NY);
                drops.push_back({V3{(double)xi, (double)yi, (double)zi}, V3{u[n], u[N + n], u[2 * N + n]}, ex});
                mass_dropped += ex;
                continue;
            }
            long long nbs[Q];
            int cnt = 0;
            for (int i = 1; i < Q; ++i) {
                long long m = nb(n, i);
                if (flags[m] & LBM_INTERFACE) nbs[cnt++] = m;
            }
            if (cnt > 0) {
                for (int c = 0; c < cnt; ++c) mass[nbs[c]] += (float)(ex / cnt);
                continue;
            }
            for (int i = 1; i < Q; ++i) {
                long long m = nb(n, i);
                if (flags[m] & LBM_FLUID) nbs[cnt++] = m;
            }
            if (cnt == 0) {
                // no liquid neighbour (an isolated cell, e.g. a droplet or a cell trapped at a moving
                // wall): the excess joins the displacement pool and is spread over the free surface
                mass_lost += ex;
                mass_pool += ex;
                continue;
            }
            for (int c = 0; c < cnt; ++c) add_to_fluid_cell(nbs[c], ex / cnt);
        }
    // 7) fill fractions and neighbour status, gas cells at rest
    update_neighbour_status();
}

void LBMSolver::add_to_fluid_cell(long long m, double dm) {
    // scale the distributions of a liquid cell (density change at the same velocity)
    float* fc = f[cur].data();
    const double r = rho[m], s = 1.0 + dm / r;
    for (int i = 0; i < Q; ++i) {
        float& fv = fc[(size_t)i * N + m];
        fv = (float)((fv + WQ[i]) * s - WQ[i]);
    }
    rho[m] = (float)(r * s);
    mass[m] = rho[m];
}

void LBMSolver::advance_drops() {
    // Droplet particles: droplet cells that left the lattice (surface_update). Each flies
    // with gravity (lattice units, positions in cell indices); where it reaches a cell that is or
    // touches liquid its mass goes back into the lattice (into an interface cell, or a liquid cell's
    // density). A solid in the way stops it (it takes the wall's velocity) and the momentum change
    // is booked as a force on that wall, so a droplet resting on a wall still weighs on it.
    if (drops.empty()) return;
    const int K = (int)obstacles.size();
    std::vector<double> fd(6 * (K + 1), 0.0);
    auto cell_of = [&](const V3& x) {
        long long i = std::min<long long>(std::max<long long>(std::llround(x.x), 0), nx + 1);
        long long j = std::min<long long>(std::max<long long>(std::llround(x.y), 0), ny + 1);
        long long k = std::min<long long>(std::max<long long>(std::llround(x.z), 0), nz + 1);
        return wrap(i + (long long)NX * (j + (long long)NY * k));
    };
    auto wall_velocity = [&](long long c, const V3& x) {
        const int k = obst[c];
        if ((flags[c] & LBM_MOVING) && k >= 0 && k < K) {
            V3 p{lo.x + (x.x - 0.5) * dx, lo.y + (x.y - 0.5) * dx, lo.z + (x.z - 0.5) * dx};
            return (dt / dx) * obstacles[k].velocity_at(p);
        }
        return V3{};
    };
    auto slot_of = [&](long long c) {
        const int k = obst[c];
        return ((flags[c] & LBM_MOVING) && k >= 0 && k < K) ? k : K;
    };
    size_t keep = 0;
    for (size_t q = 0; q < drops.size(); ++q) {
        Drop d = drops[q];
        bool alive = true;
        // a droplet whose cell was covered by a moving obstacle moves to a free neighbour
        long long c = cell_of(d.x);
        if (flags[c] & LBM_SOLID) {
            long long best = -1;
            for (int i = 1; i < Q && best < 0; ++i) {
                long long m = nb(c, i);
                if (!(flags[m] & LBM_SOLID)) best = m;
            }
            if (best < 0) {  // buried: its mass goes to the free surface
                mass_pool += d.m;
                continue;
            }
            const V3 uw = wall_velocity(c, d.x);
            d.x = V3{(double)(best % NX), (double)((best / NX) % NY), (double)(best / ((long long)NX * NY))};
            d.v = uw;
            c = best;
        }
        d.v = d.v + g_lat;
        const double sp = norm(d.v);
        const int nsub = std::max(1, (int)std::ceil(sp / 0.5));
        for (int s = 0; s < nsub && alive; ++s) {
            V3 xn = d.x + (1.0 / nsub) * d.v;
            for (int a = 0; a < 3; ++a)
                if (periodic[a]) {
                    const int na = a == 0 ? nx : (a == 1 ? ny : nz);
                    if (xn[a] < 0.5) xn[a] += na;
                    if (xn[a] >= na + 0.5) xn[a] -= na;
                }
            const long long cn = cell_of(xn);
            if (flags[cn] & LBM_SOLID) {
                const V3 uw = wall_velocity(cn, xn);
                const V3 dp = d.m * (d.v - uw);  // momentum given to the wall
                const int sl = slot_of(cn);
                V3 r{xn.x - 0.5, xn.y - 0.5, xn.z - 0.5};
                if (sl < K) r = r - (1.0 / dx) * (obstacles[sl].c - lo);
                double* a = fd.data() + 6 * sl;
                a[0] += dp.x;
                a[1] += dp.y;
                a[2] += dp.z;
                a[3] += r.y * dp.z - r.z * dp.y;
                a[4] += r.z * dp.x - r.x * dp.z;
                a[5] += r.x * dp.y - r.y * dp.x;
                d.v = uw;
                break;
            }
            d.x = xn;
            c = cn;
            // meets liquid: back into the lattice
            long long target = -1;
            if (flags[c] & (LBM_FLUID | LBM_INTERFACE)) target = c;
            else {
                double best = -1e300;
                for (int i = 1; i < Q; ++i) {
                    long long m = nb(c, i);
                    if (!(flags[m] & (LBM_FLUID | LBM_INTERFACE))) continue;
                    const double score = (flags[m] & LBM_INTERFACE ? 10.0 : 0.0) + CX[i] * d.v.x + CY[i] * d.v.y + CZ[i] * d.v.z;
                    if (score > best) {
                        best = score;
                        target = m;
                    }
                }
            }
            if (target >= 0) {
                if (flags[target] & LBM_INTERFACE) {
                    mass[target] += (float)d.m;
                    phi[target] = (float)std::min(std::max((double)mass[target] / std::max((double)rho[target], 1e-6), 0.0), 1.0);
                } else {
                    add_to_fluid_cell(target, d.m);
                }
                alive = false;
            }
        }
        if (alive) drops[keep++] = d;
    }
    drops.resize(keep);
    // droplet impacts on the walls and obstacles (lattice momentum per step -> N, N m)
    const double fscale = rho_phys * dx * dx * dx * dx / (dt * dt);
    for (int k = 0; k <= K; ++k)
        for (int a = 0; a < 3; ++a) {
            const double F = fd[6 * k + a] * fscale, T = fd[6 * k + 3 + a] * fscale * dx;
            force_last[3 * k + a] += F;
            torque_last[3 * k + a] += T;
            impulse[3 * k + a] += F * dt;
            ang_impulse[3 * k + a] += T * dt;
        }
}

void LBMSolver::distribute_pool() {
    if (mass_pool == 0.0) return;
    // release a fraction 1 / pool_relax of the pool per step: the mass a moving wall pushes ahead
    // (injection, every step) and the mass of the cells it covers (all at once, when the wall passes
    // a cell centre) cancel over a cell crossing, so the pool mostly holds this saw-tooth and only
    // its slowly varying part reaches the free surface
    const double pool = mass_pool * std::min(1.0, 1.0 / std::max(pool_relax, 1.0));
    if (std::fabs(pool) < 1e-12) return;
    float* fc = f[cur].data();
    long long nif = 0;
    double mfl = 0.0;
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : nif, mfl) if (use_omp)
    for (int z = 1; z <= nz; ++z)
        for (int y = 1; y <= ny; ++y)
            for (int x = 1; x <= nx; ++x) {
                const long long n = x + (long long)NX * (y + (long long)NY * z);
                if (flags[n] & LBM_INTERFACE) ++nif;
                else if (flags[n] & LBM_FLUID) mfl += rho[n];
            }
    mass_spread += std::fabs(pool);
    if (free_surface && nif > 0) {
        const float share = (float)(pool / nif);
        FOR_INTERIOR({
            if (flags[n] & LBM_INTERFACE) {
                mass[n] += share;
                phi[n] = (float)std::min(std::max((double)mass[n] / std::max((double)rho[n], 1e-6), 0.0), 1.0);
            }
        })
    } else if (mfl > 0.0) {
        // no free surface: scale the density of the whole liquid (uniform pressure change)
        const double s = 1.0 + pool / mfl;
        FOR_INTERIOR({
            if (flags[n] & LBM_FLUID) {
                for (int i = 0; i < Q; ++i) {
                    float& fv = fc[(size_t)i * N + n];
                    fv = (float)((fv + WQ[i]) * s - WQ[i]);
                }
                rho[n] = (float)(rho[n] * s);
                mass[n] = rho[n];
            }
        })
    } else {
        mass_lost += pool;
    }
    mass_pool -= pool;
}

// ------------------------------------------------------------------------------------------- driver

void LBMSolver::step() {
    auto t0 = clk::now();
    if (obstacles_dirty || !obstacles.empty()) {
        voxelize_obstacles();
        obstacles_dirty = false;
    }
    auto t1 = clk::now();
    if (periodic[0] || periodic[1] || periodic[2]) sync_ghosts();
    stream_collide();
    auto t2 = clk::now();
    if (free_surface) {
        surface_update();
        advance_drops();
    }
    distribute_pool();
    if (refine && rf_ready && (++rf_phase & 1) == 0) refine_cycle();
    else if (refine && !rf_ready && ++rf_warm >= 2) refine_init();  // two uniform steps first (the first voxelises the obstacles)
    auto t3 = clk::now();
    for (auto& b : obstacles) b.integrate(dt);
    t_obstacles = secs(t0, t1);
    t_collide = secs(t1, t2);
    t_surface = secs(t2, t3);
    acc_time += dt;
    ++steps;
}

}  // namespace rsim
