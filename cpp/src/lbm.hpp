// D3Q19 lattice Boltzmann solver with a mass-tracking free surface.
//
// Collision: TRT (two relaxation times, magic parameter 3/16 by default) or BGK, with a
// Smagorinsky LES eddy viscosity on the symmetric (viscous) relaxation rate and Guo forcing
// for gravity. Free surface: Koerner et al. (2005) / Thuerey (2007) volume-of-fluid style
// mass tracking with fluid / interface / gas cells, fill fractions, reconstruction of the
// distributions streaming in from the gas, and cell conversion with excess mass
// redistribution. The gas pressure at an interface cell's links is the hydrostatic pressure of
// a locally flat surface placed inside the cell by its fill fraction (phi - 1/2 along the
// normal), so the liquid column ends at the surface and the walls carry the liquid's weight at
// rest (with the plain reference pressure the gas part of every interface cell was weighed
// too). Droplets, which the cell scheme cannot move (single cells and fragments of a few interface
// cells with no liquid cell within two cells and gas below), leave the lattice as ballistic
// particles and return where they meet liquid. Walls: half-way bounce-back on the domain
// boundary (a one-cell solid layer), moving oriented boxes with the moving-wall correction, and
// the force on each box by Galilean-invariant momentum exchange (Wen et al. 2014).
//
// Liquid mass with moving obstacles: the moving-wall term injects (draws) the liquid the wall
// pushes away before it covers a cell (that follows it before it uncovers one); covered cells
// give their mass to a displacement pool, uncovered cells are initialised from their liquid
// neighbours (equilibrium at their mean density and the wall velocity; fluid, full interface,
// empty interface or gas by neighbourhood) with mass taken from the pool, and the injected mass
// is taken back from the pool. The total (lattice + pool + droplets) is conserved to round-off;
// the pool, the saw-tooth of the staircase wall, reaches the free surface with the time constant
// pool_relax.
//
// Layout: distributions are stored shifted by their weights (f - w_i) as float, structure
// of arrays f[i * N + cell], two copies (pull streaming). Cell index = x + NX (y + NY z)
// with NX = nx + 2 (one ghost / wall layer on every side). All quantities inside the solver
// are in lattice units; obstacles are given in physical units and converted with dx, dt.
#pragma once

#include <array>
#include <vector>

#include "common.hpp"

namespace rsim {

enum LBMCell : uint8_t {
    LBM_FLUID = 1,
    LBM_INTERFACE = 2,
    LBM_GAS = 4,
    LBM_SOLID = 8,
    LBM_MOVING = 16,      // combined with LBM_SOLID: cell covered by a kinematic obstacle
    LBM_NO_FLUID_NB = 32, // interface cell without fluid neighbours (Thuerey's mass exchange)
    LBM_NO_GAS_NB = 64,   // interface cell without gas neighbours
    LBM_PORT = 128,       // combined with LBM_SOLID: wall cell with a prescribed normal velocity (mass source / sink)
};
enum LBMCollision : int { LBM_BGK = 0, LBM_TRT = 1 };

constexpr int LBM_MAX_PORTS = 4;

class LBMSolver {
   public:
    // nx, ny, nz: interior cells. lo: physical position of the domain corner, dx [m], dt [s],
    // rho_phys [kg/m^3] for the force / pressure scales.
    LBMSolver(int nx, int ny, int nz, const V3& lo, double dx, double dt, double rho_phys);

    // relaxation: tau of the molecular viscosity (lattice units)
    double tau0 = 0.6;
    double smagorinsky = 0.0;      // Smagorinsky constant Cs (0: off)
    int collision = LBM_TRT;
    double trt_lambda = 3.0 / 16.0;
    V3 g_lat;                      // body acceleration in lattice units
    bool free_surface = true;
    std::array<bool, 3> periodic{{false, false, false}};
    bool surface_hydrostatic = true;      // hydrostatic gas pressure at interface links (surface inside the cell)
    bool interface_force_by_mass = false; // body force phi rho g on every interface cell (default: only on those without gas neighbours)
    double pool_relax = 64.0;      // the displacement pool reaches the free surface with this time constant [lattice steps]
    double u_clamp = 0.4;          // safety limiter on |u| (lattice units); counted when active
    bool use_omp = true;           // run the loops in parallel (off for small lattices: less overhead)

    // Grid refinement (lbm_refine.cpp): 0 = uniform lattice (default, unchanged), 1 = two levels with
    // 2x2x2 coarse cells (dx_c = 2 dx, dt_c = 2 dt) deep inside the liquid. Set before the first step.
    // The first two steps are uniform; then the coarse level advances every second step. The state is
    // consistent (and the total mass exact) after an even number of steps.
    int refine = 0;
    double refine_tau_floor = 0.55; // relaxation time floor of the fine cells in the blocks next to the coarse region (damps the staggering at the transition)
    int refine_linear = 1;         // linear (1) or piecewise constant (0) explosion
    int refine_margin = 2;         // coarse cells of pure liquid kept between the coarse region and any other cell

    // Initialise cells from interior arrays (shape nz, ny, nx in C order):
    // phi: fill fraction (>=1 fluid, <=0 gas, between: interface), solid: static wall mask
    // (may be null), rho, u: optional initial density and velocity (lattice units, may be null).
    void initialize(const float* phi, const uint8_t* solid, const float* rho, const float* u);

    void set_obstacles(const std::vector<OrientedBox>& obs);

    // Ports: solid cells (the domain wall layer or static solid cells) that inject (or draw) liquid with a
    // prescribed velocity, a velocity bounce-back with the reference density 1, so a port face of area A
    // delivers exactly the lattice mass u A per step (positive: into the liquid). ids: (NZ, NY, NX) padded
    // array (ghost layer included), -1 for no port, else the port number < LBM_MAX_PORTS; vel: lattice
    // velocities of the ports. Call after initialize(). The mass goes into the cells next to the port
    // (liquid or interface; gas cells receive nothing, so keep a liquid cell in front of a source) and is
    // counted in port_mass[port] (cumulative, lattice mass units), not through the displacement pool.
    // A link that draws (sink) takes from an interface cell only its wetted part, phi times the link term (as the
    // moving wall), so a sink cannot take liquid that is not there; a cell next to a drawing port converts like any
    // other cell. A cell next to a port that does not draw from it (source or stopped port) is kept as an interface
    // cell (a source needs a cell in front of it to inject into); when its mass falls below -KAPPA rho the negative
    // mass is handed to its neighbours as the excess of an emptied cell (flag kept), so it stays bounded.
    void set_ports(const int16_t* ids, const std::vector<V3>& vel);
    void set_port_velocity(const std::vector<V3>& vel);
    void step();
    void reset_force_accumulators();

    long long coarse_cells() const;   // number of coarse cells (0 when refinement is off)
    double total_mass() const;   // lattice units (cells of rho = 1): liquid cells, interface mass and the pending pool
    void refresh_periodic() { sync_ghosts(); }

    // ---- state
    int nx, ny, nz, NX, NY, NZ;
    size_t N;
    V3 lo;
    double dx, dt, rho_phys;
    long long steps = 0;
    std::vector<float> f[2];
    int cur = 0;  // f[cur] holds the current post-collision distributions
    std::vector<uint8_t> flags;
    std::vector<float> mass, phi, rho, u;  // u: 3 * N (SoA: ux block, uy block, uz block)
    std::vector<int16_t> obst;            // obstacle id of moving solid cells, -1 otherwise
    std::vector<uint8_t> cmask;           // refinement: 0 fine cell, 1 covered cell that streams (first coarse layer), 2 covered, +4 fine cell near the coarse region
    std::vector<OrientedBox> obstacles;

    // forces [N] / torques [N m] on obstacles (index K = static walls), last step and accumulated
    std::vector<double> force_last, torque_last, impulse, ang_impulse;
    double acc_time = 0.0;
    double mass_lost = 0.0;        // excess mass of converted cells without a liquid neighbour (cumulative; routed via the pool)
    double mass_obstacles = 0.0;   // liquid mass displaced by moving obstacles (cumulative, routed via the pool)
    double mass_pool = 0.0;        // displaced mass waiting to be spread over the free surface
    double mass_spread = 0.0;      // cumulative |mass| spread over the free surface by the pool (moved, not created)
    double mass_injected = 0.0;    // net mass added by the moving-wall bounce-back term (cumulative, compensated via the pool)
    std::vector<V3> port_vel;      // lattice velocity of each port
    std::vector<double> port_mass; // cumulative mass entering through each port [lattice units], negative for a sink
    long long clamped = 0;         // number of cell updates where the |u| limiter acted

    double t_collide = 0, t_surface = 0, t_obstacles = 0;  // timings of the last step [s]

    // droplet particles: single cells or small fragments taken off the lattice (no liquid cell near
    // them, so they cannot move there); x in cell indices (cell centre = integer index), v and m in lattice units
    struct Drop {
        V3 x, v;
        double m;
    };
    std::vector<Drop> drops;
    double mass_dropped = 0.0;     // cumulative mass that left the lattice as droplet particles

   private:
    // ---- refinement (lbm_refine.cpp)
    void refine_init();
    void refine_stream_ghosts();
    void refine_cycle();               // end of every second step: coalescence, coarse step, adaptation, explosion
    void refine_adapt();
    void refine_coarse_step();
    void refine_explode(size_t c);
    bool rf_ready = false;
    int rf_warm = 0;
    int rf_phase = 0;
    int NCX = 0, NCY = 0, NCZ = 0;
    size_t NC = 0;
    long long coff[19];
    std::vector<float> fcg[2];
    int ccur = 0;
    std::vector<uint8_t> rcm, rca, rce;  // coarse region, first coarse layer (A), exploded set (A and its coarse neighbours)
    std::vector<uint8_t> rtmp;
    void sync_ghosts();
    void stream_collide();
    void surface_update();
    void voxelize_obstacles();
    long long wrap(long long n) const;
    long long nb(long long n, int i) const { return wrap(n + off[i]); }
    void update_neighbour_status();
    void distribute_pool();
    void advance_drops();
    void add_to_fluid_cell(long long m, double dm);

    long long off[19];
    std::vector<uint8_t> tflag;
    std::vector<float> excess;
    std::vector<int16_t> stamp;
    std::vector<int32_t> moving_cells;
    std::vector<double> thread_acc;
    bool obstacles_dirty = false;
};

}  // namespace rsim
