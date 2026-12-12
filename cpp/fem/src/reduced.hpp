// Reduced implicit step of DynamicFEMObject (src/grasp/fem_dynamic.py), u = B z, B = [R6, Phi]: backward
// Euler, generalized-alpha during impacts, the impact substep control; shared pieces of the full step.
#pragma once

#include <algorithm>

#include "fem_native.hpp"

namespace femn {

struct StepOptions {
    double rtol = 1e-6, atol = 1e-10, budget = 180.0;  // budget: wall time left for the step [s]
    int max_iter = 25, max_depth = 6;
    double step_max = 0.0;  // largest contact node move of a Newton step [m] (0: none); set by step()
};

struct StepResult {
    int status = 0;          // 0 solved, 1 no convergence (PhysicsStepError), 2 inverted element at the predictor
    std::string message;
    int iterations = 0, substeps = 0, newton = 0, gmres = 0, refactor = 0;
    int missed = 0;
    double wall = 0.0;
    // profile of the step [s]: contact evaluation, internal force, contact tangent projection, dense or
    // sparse solves, commits, selection; number of residual evaluations
    double t_contact = 0.0, t_internal = 0.0, t_project = 0.0, t_solve = 0.0, t_commit = 0.0, t_select = 0.0;
    double t_factor = 0.0;  // full model: factorisations of the step operator (included in t_solve when inside it)
    int n_residual = 0;
    int impact_cuts = 0, impact_substeps = 0;  // rejected (impact under-resolved) and accepted impact substeps
    int plan_splits = 0;  // refinements of a frozen substep plan (SubstepPlan)
    // exact screening of the contact evaluation (reduced step): screened and full evaluations, candidate rows of
    // the screened ones (summed), screens built, time to build them [s]
    int n_screened = 0, n_full = 0, n_screens = 0;
    long cand_rows = 0, eval_rows = 0;
    double t_screen = 0.0;
    int verify_n = 0, verify_fail = 0;  // FEM_SCREEN_VERIFY=1: screened evaluations checked against the full one
};

// Time integration of a substep (DynamicFEMObject._scheme / _kinematics): backward Euler or generalized-alpha
// (Chung & Hulbert 1993). Residual for the increment D: M abar + C vbar + f_int(x0 + ce D) - f_c - f_g - f_d,
// tangent cI M + cV C + ce (K_t - K_c).
struct Scheme {
    bool ga = false;
    double h = 0.0, am = 0.0, af = 0.0, gam = 0.0, bet = 0.0, cI = 0.0, cV = 0.0, ce = 1.0;
    static Scheme make(double h, bool ga, double rho) {
        Scheme s;
        s.h = h;
        s.ga = ga;
        if (!ga) {
            s.cI = 1.0 / (h * h);
            s.cV = 1.0 / h;
            s.ce = 1.0;
            return s;
        }
        s.am = (2.0 * rho - 1.0) / (rho + 1.0);
        s.af = rho / (rho + 1.0);
        s.gam = 0.5 - s.am + s.af;
        s.bet = 0.25 * (1.0 - s.am + s.af) * (1.0 - s.am + s.af);
        s.cI = (1.0 - s.am) / (s.bet * (h * h));
        s.cV = (1.0 - s.af) * s.gam / (s.bet * h);
        s.ce = 1.0 - s.af;
        return s;
    }
    // abar, vbar, v1, a1 of the increment D from (v0, a0)
    void kinematics(const Vec& D, const Vec& v0, const Vec& a0, Vec& abar, Vec& vbar, Vec* v1, Vec* a1) const {
        if (!ga) {
            Vec v = D / h;
            abar = (D - h * v0) / (h * h);
            if (a1) *a1 = (v - v0) / h;
            vbar = v;
            if (v1) *v1 = v;
            return;
        }
        const Vec a = (D - h * v0 - (h * h * (0.5 - bet)) * a0) / (bet * h * h);
        const Vec v = v0 + h * ((1.0 - gam) * a0 + gam * a);
        abar = (1.0 - am) * a + am * a0;
        vbar = (1.0 - af) * v + af * v0;
        if (v1) *v1 = v;
        if (a1) *a1 = a;
    }
};

// Dynamics options of the object (DynamicFEMObject): beta = h / 2 of each substep (beta_auto) or fixed,
// generalized-alpha impact substeps (rho_inf), N_c substeps per contact time, total mass
struct Dynamics {
    bool beta_auto = false;
    bool ga = true;          // impact_integrator == "generalized-alpha"
    double rho_inf = 0.8;
    int impact_substeps = 20;
    double mass = 1.0;
};

// Impact control state, kept across control steps (DynamicFEMObject._in_impact, _h_cap, _h_ref; < 0: None)
struct ImpactState {
    bool in_impact = false;
    double h_cap = -1.0, h_ref = -1.0;
};

// Substep plan of one control step: the substep sizes (fractions of dt) and the integrator of each (1: generalized-
// alpha, 0: backward Euler). The interface iteration of the dynamic arm (src/grasp/dynamic_grasp.py) keeps it fixed
// within one coupling interval, so that every iteration solves the same discrete object problem.
// Free (frozen = false): the step chooses its substeps by the impact control (as without a plan) and records them.
// Frozen: the step takes the plan's substeps. Where the rules of the free step ask for a finer substep (an impact
// under-resolved: rejected and repeated; the cap of an impact or of an approach; the rotation limit of the floating
// frame; Newton not converging) the substep is split, and where they ask for the impact integrator it is switched on;
// the plan is refined in place and never coarsened (DynamicFEMObject.step, the same rules).
struct SubstepPlan {
    bool frozen = false;
    std::vector<double> hf;
    std::vector<uint8_t> ga;
    int splits = 0;  // refinements of a frozen plan in this step
    size_t i = 0;    // the substep being taken (frozen)
    void begin() {
        if (!frozen) hf.clear(), ga.clear();
        splits = 0;
        i = 0;
    }
    // frozen: split the current substep into equal parts of at most lim (at least two)
    void split(double lim) {
        const double p = hf[i];
        const int n = std::max(2, static_cast<int>(std::ceil(p / lim - 1e-9)));
        const uint8_t g = ga[i];
        hf.erase(hf.begin() + static_cast<long>(i));
        ga.erase(ga.begin() + static_cast<long>(i));
        hf.insert(hf.begin() + static_cast<long>(i), n, p / n);
        ga.insert(ga.begin() + static_cast<long>(i), n, g);
        ++splits;
    }
    // frozen: the next substep's fraction, the plan's refined to at most lim
    double next(double remaining, double lim) {
        if (i >= hf.size()) hf.push_back(remaining), ga.push_back(0);  // round-off of the fractions
        if (hf[i] > lim * (1.0 + 1e-12)) split(lim);
        return std::min(hf[i], remaining);
    }
    // the integrator of the current substep: the plan's, switched on where the free rule asks for it
    bool integrator(bool rule) {
        if (!frozen) return rule;
        if (rule) ga[i] = 1;
        return ga[i] != 0;
    }
    void taken(double hf_used, bool g) {
        if (frozen) ++i;
        else hf.push_back(hf_used), ga.push_back(g ? 1 : 0);
    }
};

constexpr int IMPACT_MAX_LEVEL = 20;    // impact substeps at least dt 2^-20
constexpr int IMPACT_MAX_REJECTS = 30;  // rejected substeps per control step at most
constexpr double NEWTON_STEP_MAX = 1.0;  // DynamicFEMObject: Newton step at most this fraction of h_mesh

// DynamicFEMObject._dyadic_floor: the largest dt 2^-k (k = 0 .. 20) not above h
double dyadic_floor(double h, double dt);

// DynamicFEMObject._impact_control after a converged substep h reaching the load factor t, from the contact
// info of the last evaluation, the mean velocities vc (of v1) and vc0 (of v0) and the faces (committed pose c0
// still): returns true to reject; h_imp the impact substep (< 0: none)
bool impact_control(const std::vector<FaceInfo>& info, const std::vector<Face>& faces, const double vc[3],
                    const double vc0[3], double h, double t, double dt, const Dynamics& dyn, ImpactState& st,
                    double& h_imp);

// Floating frame of DynamicFEMObject (reduced models, full linear model): world x = p + Q (y - Xc) of the body
// coordinates y; after every committed substep the rigid part of the state (translation t, linearised rotation
// a) moves into the frame (DynamicFEMObject._rebase), a substep turns the body by at most theta_max
struct Frame {
    bool on = false;
    double Q[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};  // row-major
    double p[3] = {0.0, 0.0, 0.0};
    double Xc[3] = {0.0, 0.0, 0.0};
    double g[3] = {0.0, 0.0, 0.0};  // gravity in the world
    double theta_max = 0.02;
    void gravity_body(double gb[3]) const;  // Q^T g
};

// fem_dynamic.rotation_matrix: exp([a]x) (row-major)
void rotation_matrix(const double a[3], double R[9]);

struct Face;
// The faces (committed and target poses) in the new body coordinates y' = Xc + Ra^T (y - Xc - t), and the frame
// moved: p += Q t, Q = Q Ra
void rebase_frame(Frame& fr, const double t[3], const double Ra[9], std::vector<Face>& faces);

// Contact state of a step (shared by the reduced and the full stepper)
struct ContactState {
    std::vector<Face> faces;            // committed -> target poses, target parameters
    std::vector<FaceHistory> hist;      // K per-point histories (anchors, states, gap0, vimp, sprev), updated at commits
    std::vector<int32_t> sel;           // faces evaluated in the step
    bool use_sel = true;
};

// Air drag of DynamicFEMObject._drag_force: F = -1/2 rho C_d A |v_c| v_c on the mass-weighted mean velocity
// v_c of the velocity at the start of a substep (explicit, no tangent); A = `area` if > 0, else the projected
// area normal to v_c of the world-frame bounding box (extents L) of the placed reference mesh
struct Drag {
    double cd = 0.0, rho = 1.2, area = 0.0, mass = 1.0;
    double L[3] = {0.0, 0.0, 0.0};
    bool on() const { return cd > 0.0; }
    // F (3) for the mean velocity vc; false (no force) when off or at rest
    bool force(const double vc[3], double F[3]) const {
        if (!on()) return false;
        const double speed = std::sqrt(vc[0] * vc[0] + vc[1] * vc[1] + vc[2] * vc[2]);
        if (speed <= 0.0) return false;
        double A = area;
        if (!(area > 0.0)) {
            const double nrm = std::max(speed, 1e-300);
            A = L[1] * L[2] * (std::abs(vc[0]) / nrm) + L[0] * L[2] * (std::abs(vc[1]) / nrm) +
                L[0] * L[1] * (std::abs(vc[2]) / nrm);
        }
        const double c = -0.5 * rho * cd * A * speed;
        for (int i = 0; i < 3; ++i) F[i] = c * vc[i];
        return true;
    }
};

// One substep: scheme, acceleration at its start, stiffness-proportional damping beta(h)
struct Substep {
    Scheme sch;
    const Vec* a0 = nullptr;
    double beta = 0.0;
};

// Substep monitor (off by default; on: set_monitor). After every accepted substep of a step (committed, or the
// pending last substep of a deferred step) one record of width 4 + 2 K (K rigid faces):
//   t_end (end of the substep, fraction of dt from the step start), h [s], integrator (1: generalized-alpha),
//   d_max = max_i |u_def,i| over all nodes, the deformation with the rigid motion removed as FEMObject.deformation
//   (reduced: u_def = Phi z[6:]; full: u_def = z - R6 (P6 z)), evaluated on the state after the substep (after the
//   rebase of the floating frame, as the Python object sees it),
//   then per face: the normal contact force f . n (compressive positive, of the substep's final evaluation, as
//   FaceContact.face_forces) and the number of active points.
// The records of a step are cleared at its start; the step's result returns them (substep_log). The monitor only
// reads the state: the step's arithmetic is unchanged.
struct SubstepMonitor {
    bool on = false;
    RowMat Phi;                                    // reduced: 3N x r
    Eigen::Matrix<double, Eigen::Dynamic, 6> R6;   // full: n x 6 rigid modes
    Eigen::Matrix<double, 6, Eigen::Dynamic> P6;   // full: 6 x n, rigid coordinates (t, a) = P6 u
    std::vector<double> rec;
    int width = 0;
    void clear() { rec.clear(); }
    static double max_norm(const Vec& u) {
        double m = 0.0;
        for (Eigen::Index j = 0; j + 2 < u.size(); j += 3)
            m = std::max(m, u[j] * u[j] + u[j + 1] * u[j + 1] + u[j + 2] * u[j + 2]);
        return std::sqrt(m);
    }
    double dmax_reduced(const Vec& z) const {
        const Vec u = Phi * z.tail(z.size() - 6);
        return max_norm(u);
    }
    double dmax_full(const Vec& z) const {
        const Eigen::Matrix<double, 6, 1> ta = P6 * z;
        const Vec u = z - R6 * ta;
        return max_norm(u);
    }
    void add(double t_end, double h, bool ga, double dmax, const std::vector<FaceInfo>& info) {
        const int K = static_cast<int>(info.size());
        width = 4 + 2 * K;
        rec.push_back(t_end);
        rec.push_back(h);
        rec.push_back(ga ? 1.0 : 0.0);
        rec.push_back(dmax);
        for (const FaceInfo& fi : info) {
            rec.push_back(fi.force[0] * fi.normal[0] + fi.force[1] * fi.normal[1] + fi.force[2] * fi.normal[2]);
            rec.push_back(static_cast<double>(fi.n_active));
        }
    }
};

class ReducedStepper {
public:
    mutable SubstepMonitor mon;  // substep monitor (off by default)
    // linear: K = B^T K B (nz x nz, the exact operator); nonlinear: K = Kd (damping tangent at rest),
    // internal force by ECSW (ecsw: the sampled elements, Phi_e (|E| x 30 x r), weights)
    ReducedStepper(std::shared_ptr<Surface> surf, RowMat Mr, RowMat K, RowMat Bc, Vec Bg, bool linear, double alpha,
                   double beta, std::shared_ptr<Hyperelastic> ecsw, std::vector<double> Phi_e, std::vector<double> weights);

    int nz, r;
    std::shared_ptr<Surface> surf;
    RowMat Mr, K, Bc;
    mutable Vec Bg;  // gravity load (floating frame: G3 Q^T g, updated in the step)
    bool linear;
    double alpha, beta;
    std::shared_ptr<Hyperelastic> ecsw;
    std::vector<double> Phi_e, weights;
    Drag drag;
    Dynamics dyn;
    RowMat Tm;  // mean-velocity operator v_c = Tm v (3 x nz) (drag force Tm^T F, impact check)
    mutable Frame frame;  // floating frame (on: set_frame; Q, p given with each step)
    RowMat G3;    // B^T (m (x) e_k) (nz x 3): the gravity load is G3 Q^T g

    double beta_of(double h) const { return dyn.beta_auto ? 0.5 * h : beta; }
    Substep substep(double h, bool ga, const Vec* a0) const { return {Scheme::make(h, ga, dyn.rho_inf), a0, beta_of(h)}; }

    // ReducedObjectModel.internal (ECSW): fr (r), Kr (r x r, symmetrised); throws InvertedElement
    double internal(const double* q, bool tangent, Vec& fr, RowMat* Kr) const;
    // ECSW elements in reduced coordinates (Hyperelastic::element_reduced; FEM_ECSW_REDUCED=0: element arrays and
    // projection): B_q = dF_q/dq of every sampled element and quadrature point (|E| x G x 9 x r)
    bool ecsw_reduced = true;
    int rpad = 0;                // r padded to a multiple of 8 (r <= 64): compile-time loop lengths of the kernel
    std::vector<double> Bq;

    // DynamicFEMObject._residual_dyn (reduced): R, T (if not null), scale; throws InvertedElement
    // keep: evaluate the contact and internal tangents too and cache them (the forces are the same), so that the
    // Newton matrix at this point can be assembled later by tangent_cached without evaluating the point again
    void residual(const Vec& D, const Vec& x0, const Vec& v0, const Substep& sub, double t, ContactState& cs, Vec& R,
                  RowMat* T, double& scale, bool keep = false) const;
    // the Newton matrix at the point of the last residual(..., keep = true): the same operations as residual(..., &T)
    void tangent_cached(const Substep& sub, RowMat& T) const;

    // DynamicFEMObject.step (reduced): z, vr, ar (acceleration), the impact state and the contact state updated
    // defer: the commit of the last substep waits (the step is pending): accept() commits it (history, state, frame),
    // discard() drops it and puts back the history of the step start if a substep before it was committed. Meanwhile
    // the pad wrench and the condensed interface tangent of the step are available from its final evaluation
    // (pad_wrench, interface_tangent) when the step was one backward-Euler substep.
    // plan: the substep plan (SubstepPlan; null: none, as before): recorded (free) or followed and refined (frozen)
    StepResult step(Vec& z, Vec& vr, Vec& ar, ImpactState& imp, ContactState& cs, double dt, double h_mesh,
                    const StepOptions& o, bool defer = false, SubstepPlan* plan = nullptr) const;
    StepResult accept(Vec& z, Vec& vr, Vec& ar, ContactState& cs) const;
    void discard(ContactState& cs) const;
    // world force and moment (about the pad centre) of the first n_pads faces on the object over the pending step
    // (fem_coupling.pad_interface: the contact force of the step residual at the end state, step-start history), the
    // active points of every face; false: not available (no pending single substep)
    bool pad_wrench(int n_pads, double* W, double* M, double* n_active) const;
    // S = dW/dc (3 n_pads square, world) of the pending step (fem_coupling.pad_interface with tangent), from the Newton
    // matrix at the end state and the point tangents of the pads
    bool interface_tangent(int n_pads, RowMat& S) const;
    void start_history(const ContactState& cs, std::vector<FaceHistory>& out) const;
    // The object's reported state after a step (FEMObject._finish_step / the tennis ball's light finish, reduced model,
    // 2026-11-16): the contact at the committed state u = B_c z (load factor 0, no damping, no tangent: Surface::evaluate
    // on the selection with the committed history) and, with dmax, the largest nodal deformation |Phi z[6:]|
    // (SubstepMonitor::dmax_reduced; Phi from set_monitor); NaN without. The same operations as the Python finish
    // except the products B_c z and Phi q (Eigen's instead of numpy's: equal to round-off).
    double finish(const Vec& z, const std::vector<Face>& faces, const std::vector<FaceHistory>& hist, bool use_sel,
                  const std::vector<int32_t>& sel, bool dmax, EvalResult& ev) const;
    bool pending() const { return pend_.on; }
    const Vec& pending_x1() const { return pend_.x1; }
    bool pending_single() const { return pend_.on && pend_.single; }

    // ---- exact screening of the contact evaluation inside one Newton solve (same t, h, poses and history):
    // at the predictor xe_ref the margins m_k(r) of every selected row (Surface::margins); a later evaluation at
    // xe moves every quadrature point by at most delta = N_s sum_c A_c |xe_c - xe_ref_c| (A_c = max over the contact
    // nodes of |B_c(node, c)|_2, N_s = max_q sum_a |N_qa|), so a row with m_k(r) > delta contributes nothing to rigid
    // face k and is skipped; rows with min_k m_k(r) <= screen_M are the candidates (their nodes' rows of B_c are
    // gathered), an evaluation with delta > screen_M is a full one. The results equal the full evaluation bit for bit.
    bool screen_on = true;
    double screen_M = 2e-4;          // [m] candidate margin
    bool screen_verify = false;
    std::vector<double> Acol;        // A_c (nz)
    double Nsum = 1.0;               // N_s
    void init_bounds();
    // contact tangent in quadrature-point form, B_c^T K_c B_c = sum_p Phi_p^T (w D)_p Phi_p with the reduced-basis rows
    // Phi_p = sum_a N_a B_c(node a) of every surface quadrature point (precomputed, 3 F NQ x nz): the same matrix as the
    // element-block form sum_e B_e^T K_e B_e (identical in exact arithmetic, different round-off) at a fraction of its
    // cost (FEM_POINT_TANGENT=0: the element-block form)
    bool point_tangent = true;
    RowMat Phq;
    mutable StepResult* prof_ = nullptr;  // profile target of the running step
    mutable Vec fdrag_;                   // drag force of the running substep (empty: none)
    const EvalResult& last_evaluation() const { return ev_; }

private:
    bool newton(const Vec& x0, const Vec& v0, const Substep& sub, double t, Vec& D, ContactState& cs,
                const StepOptions& o, double deadline, int& nit, double& res, int& n_newton) const;
    struct Screen {
        bool on = false;
        double t = 0.0, h = 0.0;            // load factor and damping step of the evaluations it is valid for
        Vec xe_ref;
        std::vector<double> m;              // K x n_sel margins
        int n_sel = 0;
        std::vector<int32_t> cand;          // candidate rows: indices into cs.sel (increasing)
        std::vector<int32_t> cand_faces;    // their face ids
        std::vector<int32_t> nodes;         // local nodes of the candidates, increasing
        std::vector<int32_t> pos;           // 6 per candidate row: the positions of its nodes in `nodes`
        RowMat Bn;                          // rows of B_c of `nodes` (3 |nodes| x nz)
        std::vector<int32_t> dofs;          // 3 nodes + i, increasing
    };
    mutable Screen scr_;
    // the impact control after this substep reads t_hit only when h_ref is set (h_ref >= 0; otherwise its result
    // is the same for any t_hit): then the screening keeps the points that may enter t_hit as well
    mutable bool need_hit_ = true;
    mutable std::vector<std::vector<int32_t>> krows_;
    mutable Vec uref_hint_, xref_hint_;  // positions of the screen reference from the step start's products
    mutable std::vector<double> xq_c_;
    void screen_build(const Vec& xe, double t, double h, const ContactState& cs) const;
    // the contact force fc = B_c^T f_l of the evaluation ev_ from its nonzero entries only, in the summation order of
    // the dense product (Eigen's column-major GEMV: blocks of 16 rows of B_c, a fused multiply-add chain per block)
    void project_force(const std::vector<int32_t>& dofs, Vec& fc) const;
    // the screened evaluation at xe (false: not applicable, nothing done)
    bool screened_eval(const Vec& xe, double t, double h, bool tangent, const ContactState& cs, Vec& fc) const;
    // the screening at the commit (the end state x1 of the solve, same t and h): rows out of reach per rigid face
    bool commit_skip(const Vec& x1, double t, double h, const ContactState& cs) const;
    mutable std::vector<std::vector<uint8_t>> skip_;
    mutable double skip_delta_ = 0.0;     // the motion bound of the last commit_skip
    // screening of finish() (2026-11-16): the rows the last commit screened out with a margin beyond 1 nm (out of reach of
    // rigid face k at the end state of the step with its damping; the margins without damping are not smaller and the
    // floating frame's rebase moves the points and faces together, to round-off), valid while z is the committed state
    mutable bool fin_ok_ = false;
    mutable Vec fin_z_;
    mutable std::vector<std::vector<uint8_t>> fin_skip_;
    void finish_mark(bool committed_with_skip, const Vec& z) const;
public:
    bool finish_verify = false;           // FEM_FINISH_VERIFY=1: every screened finish repeated in full, compared bit for bit
    mutable int finish_screened = 0, finish_full = 0, finish_verify_fail = 0;
private:
    struct Pending {
        bool on = false, single = false, saved = false, use_sel = true;
        Vec x1, v1, a1, a0;
        double tl = 0.0, h = 0.0, t_tangent = 0.0;
        Substep sub;
        std::vector<Face> faces;
        std::vector<int32_t> sel;
        double Q[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<std::vector<double>> sv;      // saved history (anchor, gap0, vimp, sprev) per face
        std::vector<std::vector<int8_t>> sv_state;
    };
    mutable Pending pend_;
    void save_history(const ContactState& cs) const;
    void rebase(Vec& z, Vec& vr, Vec& ar, std::vector<Face>& faces) const;
    void set_gravity_frame() const;
    mutable EvalResult ev_;
    mutable PointTangents pt_;
    mutable RowMat P_, DP_;
    mutable bool same_pt_ = true;
    PointTangents* ptp() const { return point_tangent ? &pt_ : nullptr; }
    mutable RowMat Kq_c_;      // internal tangent of the cached point (nonlinear; computed when first needed)
    mutable Vec xe_c_;         // the cached point (end-of-step state)
    mutable bool cache_ok_ = false, kq_ok_ = false;
};

}  // namespace femn
