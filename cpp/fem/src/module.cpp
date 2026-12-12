// nanobind bindings of the native FEM step (module src.native_fem._fem_native).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "fem_native.hpp"
#include "full.hpp"
#include "reduced.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace femn;

using CArr = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using WArr = nb::ndarray<double, nb::c_contig, nb::device::cpu>;
using CIdx = nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>;
using WI8 = nb::ndarray<int8_t, nb::c_contig, nb::device::cpu>;
template <class T>
using NP = nb::ndarray<nb::numpy, T>;

namespace {

template <class T>
NP<T> to_numpy(std::vector<T>&& v, std::initializer_list<size_t> shape) {
    auto* p = new std::vector<T>(std::move(v));
    nb::capsule owner(p, [](void* x) noexcept { delete static_cast<std::vector<T>*>(x); });
    return NP<T>(p->data(), shape, owner);
}

NP<double> vec_numpy(const Vec& v) { return to_numpy(std::vector<double>(v.data(), v.data() + v.size()), {(size_t)v.size()}); }

NP<double> mat_numpy(const RowMat& m) {
    return to_numpy(std::vector<double>(m.data(), m.data() + m.size()), {(size_t)m.rows(), (size_t)m.cols()});
}

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

RowMat to_mat(const CArr& a, const char* what) {
    need(a.ndim() == 2, what);
    return Eigen::Map<const RowMat>(a.data(), a.shape(0), a.shape(1));
}

Vec to_vec(const CArr& a) { return Eigen::Map<const Vec>(a.data(), a.size()); }

std::vector<Face> faces_of(const CArr& p) {
    need(p.ndim() == 2 && p.shape(1) == FACE_PARAMS, "faces: (K, 34) packed face parameters");
    return unpack_faces(p.data(), static_cast<int>(p.shape(0)));
}

std::vector<int32_t> idx_of(const CIdx& a) {
    std::vector<int32_t> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) out[i] = static_cast<int32_t>(a.data()[i]);
    return out;
}

NP<int64_t> idx_numpy(const std::vector<int32_t>& v) {
    return to_numpy(std::vector<int64_t>(v.begin(), v.end()), {v.size()});
}

void check_anchors(const Surface& s, const std::vector<WArr>& anchors, size_t K) {
    need(anchors.size() == K, "one anchor array per face");
    for (auto& a : anchors) need(a.size() == static_cast<size_t>(3 * NQ * s.F), "anchor arrays (F, 7, 3)");
}

nb::tuple info_tuple(const std::vector<FaceInfo>& info) {
    const size_t K = info.size();
    std::vector<double> force(3 * K), normal(3 * K), mp(K), kn(K), th(K);
    std::vector<int64_t> na(K), ns(K), ni(K);
    for (size_t k = 0; k < K; ++k) {
        for (int i = 0; i < 3; ++i) {
            force[3 * k + i] = info[k].force[i];
            normal[3 * k + i] = info[k].normal[i];
        }
        mp[k] = info[k].max_pen;
        na[k] = info[k].n_active;
        ns[k] = info[k].n_slip;
        kn[k] = info[k].k_n;
        ni[k] = info[k].n_impact;
        th[k] = info[k].t_hit;
    }
    return nb::make_tuple(to_numpy(std::move(force), {K, 3}), to_numpy(std::move(normal), {K, 3}),
                          to_numpy(std::move(mp), {K}), to_numpy(std::move(na), {K}), to_numpy(std::move(ns), {K}),
                          to_numpy(std::move(kn), {K}), to_numpy(std::move(ni), {K}), to_numpy(std::move(th), {K}));
}

// the per-point histories of the K faces: anchors (F, 7, 3), states (F, 7) int8, gap0 (F, 7), vimp (F, 7),
// sprev (F, 7, 3); states may be empty (evaluation only)
std::vector<FaceHistory> histories(const Surface& s, size_t K, std::vector<WArr>& anchors, std::vector<WI8>* states,
                                   std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev) {
    check_anchors(s, anchors, K);
    need(gap0.size() == K && vimp.size() == K && sprev.size() == K, "one gap0 / vimp / sprev array per face");
    if (states) need(states->size() == K, "one state array per face");
    const size_t P = static_cast<size_t>(NQ * s.F);
    std::vector<FaceHistory> h(K);
    for (size_t k = 0; k < K; ++k) {
        need(gap0[k].size() == P && vimp[k].size() == P, "gap0 / vimp arrays (F, 7)");
        need(sprev[k].size() == 3 * P, "sprev arrays (F, 7, 3)");
        h[k].anchor = anchors[k].data();
        h[k].gap0 = gap0[k].data();
        h[k].vimp = vimp[k].data();
        h[k].sprev = sprev[k].data();
        h[k].state = nullptr;
        if (states) {
            need((*states)[k].size() == P, "state arrays (F, 7)");
            h[k].state = (*states)[k].data();
        }
    }
    return h;
}

ContactState contact_state(const Surface& s, const CArr& faces, std::vector<WArr>& anchors, std::vector<WI8>& states,
                           std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev,
                           const std::optional<CIdx>& sel) {
    ContactState cs;
    cs.faces = faces_of(faces);
    cs.hist = histories(s, cs.faces.size(), anchors, &states, gap0, vimp, sprev);
    cs.use_sel = sel.has_value();
    if (sel) cs.sel = idx_of(*sel);
    return cs;
}

nb::tuple poses_tuple(const std::vector<Face>& faces) {
    const size_t K = faces.size();
    std::vector<double> c(3 * K), R(9 * K);
    for (size_t k = 0; k < K; ++k) {
        std::copy(faces[k].c0, faces[k].c0 + 3, c.begin() + 3 * k);
        std::copy(faces[k].R0, faces[k].R0 + 9, R.begin() + 9 * k);
    }
    return nb::make_tuple(to_numpy(std::move(c), {K, 3}), to_numpy(std::move(R), {K, 3, 3}));
}

nb::dict result_dict(const StepResult& r) {
    nb::dict d;
    d["status"] = r.status;
    d["message"] = r.message;
    d["iterations"] = r.iterations;
    d["substeps"] = r.substeps;
    d["newton"] = r.newton;
    d["gmres"] = r.gmres;
    d["refactor"] = r.refactor;
    d["missed"] = r.missed;
    d["wall_s"] = r.wall;
    d["impact_cuts"] = r.impact_cuts;
    d["impact_substeps"] = r.impact_substeps;
    nb::dict prof;
    prof["contact"] = r.t_contact;
    prof["internal"] = r.t_internal;
    prof["project"] = r.t_project;
    prof["solve"] = r.t_solve;
    prof["commit"] = r.t_commit;
    prof["select"] = r.t_select;
    prof["factor"] = r.t_factor;
    prof["residuals"] = r.n_residual;
    prof["screened"] = r.n_screened;
    prof["full_evals"] = r.n_full;
    prof["screens"] = r.n_screens;
    prof["cand_rows"] = r.cand_rows;
    prof["eval_rows"] = r.eval_rows;
    prof["screen"] = r.t_screen;
    prof["verify_n"] = r.verify_n;
    prof["verify_fail"] = r.verify_fail;
    d["profile"] = prof;
    return d;
}

Vec opt_vec(const std::optional<CArr>& a, int n) {
    if (!a) return Vec::Zero(n);
    need((int)a->size() == n, "vector size");
    return to_vec(*a);
}

ImpactState impact_state(bool in_impact, double h_cap, double h_ref) {
    ImpactState st;
    st.in_impact = in_impact;
    st.h_cap = h_cap;
    st.h_ref = h_ref;
    return st;
}

// substep plan of a step (SubstepPlan): given (plan_h, plan_ga) it is followed (frozen), otherwise recorded
SubstepPlan plan_in(const std::optional<CArr>& h, const std::optional<CArr>& ga) {
    SubstepPlan p;
    if (h) {
        need(ga.has_value() && ga->size() == h->size() && h->size() > 0, "plan_h, plan_ga: the same length (> 0)");
        p.frozen = true;
        p.hf.assign(h->data(), h->data() + h->size());
        for (size_t i = 0; i < ga->size(); ++i) p.ga.push_back(ga->data()[i] != 0.0 ? 1 : 0);
    }
    return p;
}

void plan_out(nb::dict& d, const SubstepPlan& p) {
    d["plan_h"] = to_numpy(std::vector<double>(p.hf), {p.hf.size()});
    std::vector<double> g(p.ga.begin(), p.ga.end());
    d["plan_ga"] = to_numpy(std::move(g), {p.ga.size()});
    d["plan_splits"] = p.splits;
}

void impact_out(nb::dict& d, const ImpactState& st) {
    d["in_impact"] = st.in_impact;
    d["h_cap"] = st.h_cap;
    d["h_ref"] = st.h_ref;
}

// records of the substep monitor of a step (SubstepMonitor): substep_log (n, 4 + 2 K)
void monitor_out(nb::dict& d, const SubstepMonitor& mon) {
    if (!mon.on) return;
    const size_t w = mon.width > 0 ? static_cast<size_t>(mon.width) : 4;
    d["substep_log"] = to_numpy(std::vector<double>(mon.rec), {mon.rec.size() / w, w});
}

Dynamics dynamics(bool beta_auto, bool ga, double rho_inf, int impact_substeps, double mass) {
    Dynamics dy;
    dy.beta_auto = beta_auto;
    dy.ga = ga;
    dy.rho_inf = rho_inf;
    dy.impact_substeps = impact_substeps;
    dy.mass = mass;
    return dy;
}

// pose of the floating frame at the start of a step (frame on: both given)
void set_frame_pose(Frame& fr, const std::optional<CArr>& Q, const std::optional<CArr>& p) {
    if (!fr.on) return;
    need(Q && p && Q->size() == 9 && p->size() == 3, "frame_Q (3, 3) and frame_p (3,) with the floating frame");
    std::copy(Q->data(), Q->data() + 9, fr.Q);
    std::copy(p->data(), p->data() + 3, fr.p);
}

void frame_out(nb::dict& d, const Frame& fr) {
    if (!fr.on) return;
    d["frame_Q"] = to_numpy(std::vector<double>(fr.Q, fr.Q + 9), {3, 3});
    d["frame_p"] = to_numpy(std::vector<double>(fr.p, fr.p + 3), {3});
}

StepOptions step_options(double rtol, double atol, int max_iter, int max_depth, double budget) {
    StepOptions o;
    o.rtol = rtol;
    o.atol = atol;
    o.max_iter = max_iter;
    o.max_depth = max_depth;
    o.budget = budget;
    return o;
}

CSR csr_of(const CArr& data, const nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu>& indices,
           const nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu>& indptr, int n) {
    need(indptr.size() == static_cast<size_t>(n + 1), "indptr (n + 1,)");
    need(indices.size() == data.size(), "indices / data sizes");
    CSR m;
    m.n = n;
    m.indptr.assign(indptr.data(), indptr.data() + indptr.size());
    m.indices.assign(indices.data(), indices.data() + indices.size());
    m.data.assign(data.data(), data.data() + data.size());
    return m;
}

using CI32 = nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu>;

void bind_full_model(nb::module_& m) {
    nb::class_<LowRankOp>(m, "LowRankOperator")
        .def(
            "__init__",
            [](LowRankOp* op, const CArr& data, const CI32& indices, const CI32& indptr, int n, const CIdx& cand) {
                CSR A = csr_of(data, indices, indptr, n);
                std::vector<int> c(cand.size());
                for (size_t i = 0; i < cand.size(); ++i) c[i] = static_cast<int>(cand.data()[i]);
                nb::gil_scoped_release rel;
                new (op) LowRankOp(A.to_sparse(), c);
            },
            "data"_a, "indices"_a, "indptr"_a, "n"_a, "cand"_a,
            "(A - E_S M E_S^T)^{-1} with the symmetric CSR matrix A factorised once (FactorizedLowRank).")
        .def_prop_ro("nnz_L", &LowRankOp::nnzL)
        .def_prop_ro("supernodal", [](const LowRankOp& op) { return !op.ldlt; })
        .def_prop_ro("indefinite", [](const LowRankOp& op) { return !op.ldlt && op.llt.is_ldl(); })
        .def_prop_ro("flops", [](const LowRankOp& op) { return op.llt.flops(); })
        .def_prop_ro("n_supernodes", [](const LowRankOp& op) { return op.llt.n_supernodes(); })
        .def(
            "solve_block",
            [](const LowRankOp& op, const CArr& B) {
                need(B.ndim() == 2 && (int)B.shape(0) == op.n, "B (n, k)");
                const size_t k = B.shape(1);
                std::vector<double> X(op.n * k);  // column-major
                for (size_t c = 0; c < k; ++c)
                    for (int i = 0; i < op.n; ++i) X[op.n * c + i] = B.data()[k * i + c];
                {
                    nb::gil_scoped_release rel;
                    op.solveA_block(X.data(), (int)k);
                }
                std::vector<double> out(op.n * k);
                for (size_t c = 0; c < k; ++c)
                    for (int i = 0; i < op.n; ++i) out[k * i + c] = X[op.n * c + i];
                return to_numpy(std::move(out), {(size_t)op.n, k});
            },
            "B"_a)
        .def_ro("n_columns", &LowRankOp::ncols)
        .def(
            "solve",
            [](LowRankOp& op, const CArr& b, const std::optional<CIdx>& S, const std::optional<CArr>& M) {
                need((int)b.size() == op.n, "b (n,)");
                ContactTangent kc;
                if (S) {
                    kc.S = std::vector<int>(S->data(), S->data() + S->size());
                    need(M.has_value() && M->ndim() == 2 && M->shape(0) == S->size() && M->shape(1) == S->size(),
                         "M (|S|, |S|)");
                    kc.M = Eigen::Map<const RowMat>(M->data(), M->shape(0), M->shape(1));
                }
                Vec x;
                {
                    nb::gil_scoped_release rel;
                    LowRankOp::Prepared p;
                    op.prepare(kc, p);
                    x = op.solve(to_vec(b), p);
                }
                return vec_numpy(x);
            },
            "b"_a, "S"_a = nb::none(), "M"_a = nb::none());

    nb::class_<FullStepper>(m, "FullStepper")
        .def(
            "__init__",
            [](FullStepper* fs, std::shared_ptr<Surface> surf, const CIdx& node_ids, const CArr& m3, const CArr& fg,
               const CArr& Kdata, const CI32& Kindices, const CI32& Kindptr, bool linear, double alpha, double beta,
               std::shared_ptr<Hyperelastic> solid, std::shared_ptr<Assembler> assembler,
               const std::optional<CArr>& Kref) {
                const int n = static_cast<int>(m3.size());
                std::vector<int> nid(node_ids.size());
                for (size_t i = 0; i < nid.size(); ++i) nid[i] = static_cast<int>(node_ids.data()[i]);
                std::vector<double> kr;
                if (Kref) kr.assign(Kref->data(), Kref->data() + Kref->size());
                new (fs) FullStepper(std::move(surf), std::move(nid), to_vec(m3), to_vec(fg),
                                     csr_of(Kdata, Kindices, Kindptr, n), linear, alpha, beta, std::move(solid),
                                     std::move(assembler), std::move(kr));
            },
            "surface"_a, "node_ids"_a, "m3"_a, "f_g"_a, "K_data"_a, "K_indices"_a, "K_indptr"_a, "linear"_a,
            "alpha"_a, "beta"_a, "solid"_a = nb::none(), "assembler"_a = nb::none(), "K_ref"_a = nb::none())
        .def(
            "set_drag",
            [](FullStepper& fs, double cd, double rho, double area, double mass, const CArr& L) {
                need(L.size() == 3, "L (3,)");
                fs.drag.cd = cd;
                fs.drag.rho = rho;
                fs.drag.area = area;
                fs.drag.mass = mass;
                for (int i = 0; i < 3; ++i) fs.drag.L[i] = L.data()[i];
            },
            "cd"_a, "rho"_a, "area"_a, "mass"_a, "L"_a,
            "Air drag (DynamicFEMObject._drag_force): C_d (0: off), air density, area (<= 0: bounding box), mass, "
            "bounding box extents.")
        .def_ro("n_refactor", &FullStepper::n_refactor)
        .def_ro("n_factor", &FullStepper::n_factor)
        .def_ro("t_factor", &FullStepper::t_factor)
        .def("clear_operators", [](FullStepper& fs) { fs.ops.clear(); })
        // access to the factorised substep operators for the self-verifying ROM (src/grasp/adaptive_dynamic.py):
        // the residual check of the reduced model uses exactly the operator the full model steps with
        .def(
            "set_gravity_load",
            [](FullStepper& fs, const CArr& fg) {
                need((int)fg.size() == fs.n, "f_g (3N,)");
                fs.fg = to_vec(fg);
            },
            "f_g"_a, "Gravity load vector of the following steps (full model without a floating frame).")
        .def(
            "has_operator",
            [](const FullStepper& fs, double h, bool ga) {
                return fs.ops.count(std::make_pair(static_cast<long long>(std::llround(h * 1e15)), ga)) > 0;
            },
            "h"_a, "ga"_a)
        .def(
            "erase_operator",
            [](FullStepper& fs, double h, bool ga) {
                fs.ops.erase(std::make_pair(static_cast<long long>(std::llround(h * 1e15)), ga));
            },
            "h"_a, "ga"_a)
        .def(
            "operator_solve_block",
            [](FullStepper& fs, double h, bool ga, const CArr& B) {
                need(B.ndim() == 2 && (int)B.shape(0) == fs.n, "B (n, k)");
                const size_t k = B.shape(1);
                std::vector<double> X(static_cast<size_t>(fs.n) * k);  // column-major
                for (size_t c = 0; c < k; ++c)
                    for (int i = 0; i < fs.n; ++i) X[static_cast<size_t>(fs.n) * c + i] = B.data()[k * i + c];
                {
                    nb::gil_scoped_release rel;
                    LowRankOp& op = fs.op(fs.substep(h, ga, nullptr));
                    op.solveA_block(X.data(), (int)k);
                }
                std::vector<double> out(static_cast<size_t>(fs.n) * k);
                for (size_t c = 0; c < k; ++c)
                    for (int i = 0; i < fs.n; ++i) out[k * i + c] = X[static_cast<size_t>(fs.n) * c + i];
                return to_numpy(std::move(out), {(size_t)fs.n, k});
            },
            "h"_a, "ga"_a, "B"_a,
            "A^{-1} B with the factorised operator of the substep (h, ga) (factorised now if missing).")
        .def("set_K_ref",
             [](FullStepper& fs, const CArr& data) {
                 need(data.size() == fs.Kref.indices.size(), "K_ref data: assembler pattern");
                 fs.Kref.data.assign(data.data(), data.data() + data.size());
                 fs.ops.clear();
             })
        .def(
            "residual",
            [](const FullStepper& fs, const CArr& D, const CArr& x0, const CArr& v0, double h, double t, bool tangent,
               const CArr& faces, std::vector<WArr>& anchors, std::vector<WI8>& states, std::vector<WArr>& gap0,
               std::vector<WArr>& vimp, std::vector<WArr>& sprev, const std::optional<CIdx>& sel, bool ga,
               const std::optional<CArr>& a0) {
                ContactState cs = contact_state(*fs.surf, faces, anchors, states, gap0, vimp, sprev, sel);
                Vec R;
                std::vector<double> Kt;
                ContactTangent kc;
                double scale;
                const Vec a = opt_vec(a0, fs.n);
                {
                    nb::gil_scoped_release rel;
                    if (!fs.linear) fs.rigid_projection(to_vec(x0) + 0.5 * to_vec(D), fs.rigidP_);
                    fs.residual(to_vec(D), to_vec(x0), to_vec(v0), fs.substep(h, ga, &a), t, cs, R, tangent, Kt, kc,
                                scale);
                }
                nb::object kt = nb::none(), S = nb::none(), M = nb::none();
                if (tangent) {
                    if (!fs.linear) kt = nb::cast(to_numpy(std::move(Kt), {fs.assembler->indices.size()}));
                    S = nb::cast(to_numpy(std::vector<int64_t>(kc.S.begin(), kc.S.end()), {kc.S.size()}));
                    M = nb::cast(mat_numpy(kc.M));
                }
                return nb::make_tuple(vec_numpy(R), kt, S, M, scale);
            },
            "D"_a, "x0"_a, "v0"_a, "h"_a, "t"_a, "tangent"_a, "faces"_a, "anchors"_a, "states"_a, "gap0"_a, "vimp"_a,
            "sprev"_a, "sel"_a = nb::none(), "ga"_a = false, "a0"_a = nb::none(),
            "Residual of a substep (nonlinear model: the rigid projection of beta K0 taken at x0 + D/2).")
        .def(
            "configure",
            [](FullStepper& fs, bool beta_auto, bool ga, double rho_inf, int impact_substeps, double mass,
               const CArr& X) {
                need((int)X.size() == fs.n, "X (3N,)");
                fs.dyn = dynamics(beta_auto, ga, rho_inf, impact_substeps, mass);
                fs.X = to_vec(X);
                fs.ops.clear();
            },
            "beta_auto"_a, "generalized_alpha"_a, "rho_inf"_a, "impact_substeps"_a, "mass"_a, "X"_a,
            "Dynamics options: beta = h/2 per substep, generalized-alpha impact substeps, N_c, mass, reference "
            "coordinates (rigid modes).")
        .def(
            "set_monitor",
            [](FullStepper& fs, bool on, const std::optional<CArr>& R6, const std::optional<CArr>& P6) {
                if (R6 || P6) {
                    need(R6 && P6, "R6 and P6 together");
                    need(R6->ndim() == 2 && (int)R6->shape(0) == fs.n && R6->shape(1) == 6, "R6 (3N, 6)");
                    need(P6->ndim() == 2 && P6->shape(0) == 6 && (int)P6->shape(1) == fs.n, "P6 (6, 3N)");
                    fs.mon.R6.resize(fs.n, 6);
                    fs.mon.P6.resize(6, fs.n);
                    for (int i = 0; i < fs.n; ++i)
                        for (int k = 0; k < 6; ++k)
                            fs.mon.R6(i, k) = R6->data()[6 * i + k], fs.mon.P6(k, i) = P6->data()[fs.n * k + i];
                }
                need(!on || fs.mon.R6.rows() == fs.n, "set_monitor: R6 and P6 needed once");
                fs.mon.on = on;
                fs.mon.clear();
            },
            "on"_a, "R6"_a = nb::none(), "P6"_a = nb::none(),
            "Substep monitor (SubstepMonitor): with on, every step returns substep_log (n, 4 + 2 K): end of the "
            "substep (fraction of dt), h, generalized-alpha flag, largest nodal deformation |z - R6 P6 z|, per face "
            "the normal force and active points. R6 (3N, 6), P6 (6, 3N): the rigid modes and coordinates.")
        .def(
            "set_frame",
            [](FullStepper& fs, const CArr& Xc, const CArr& g, double theta_max, const CArr& R6, const CArr& P6) {
                need(Xc.size() == 3 && g.size() == 3, "Xc, g (3,)");
                need(R6.ndim() == 2 && (int)R6.shape(0) == fs.n && R6.shape(1) == 6, "R6 (3N, 6)");
                need(P6.ndim() == 2 && P6.shape(0) == 6 && (int)P6.shape(1) == fs.n, "P6 (6, 3N)");
                fs.frame.on = true;
                for (int i = 0; i < 3; ++i) fs.frame.Xc[i] = Xc.data()[i], fs.frame.g[i] = g.data()[i];
                fs.frame.theta_max = theta_max;
                fs.R6f.resize(fs.n, 6);
                fs.P6f.resize(6, fs.n);
                for (int i = 0; i < fs.n; ++i)
                    for (int k = 0; k < 6; ++k) fs.R6f(i, k) = R6.data()[6 * i + k], fs.P6f(k, i) = P6.data()[fs.n * k + i];
            },
            "Xc"_a, "g"_a, "theta_max"_a, "R6"_a, "P6"_a,
            "Floating frame (DynamicFEMObject._rebase, full linear model): reference centre, gravity in the world, "
            "largest rotation per substep, rigid modes and rigid-coordinate operator (t, a) = P6 u.")
        .def(
            "step",
            [](FullStepper& fs, const CArr& z, const CArr& v, const CArr& a, const CArr& faces,
               std::vector<WArr>& anchors, std::vector<WI8>& states, std::vector<WArr>& gap0, std::vector<WArr>& vimp,
               std::vector<WArr>& sprev, double dt, double h_mesh, double rtol, double atol, int max_iter,
               int max_depth, double budget, bool in_impact, double h_cap, double h_ref,
               const std::optional<CArr>& D_prev, double h_prev, const std::optional<CArr>& frame_Q,
               const std::optional<CArr>& frame_p, const std::optional<CArr>& plan_h,
               const std::optional<CArr>& plan_ga) {
                need((int)z.size() == fs.n && (int)v.size() == fs.n && (int)a.size() == fs.n, "z, v, a (3N,)");
                set_frame_pose(fs.frame, frame_Q, frame_p);
                fs.D_prev = D_prev ? opt_vec(D_prev, fs.n) : Vec();
                fs.h_prev = D_prev ? h_prev : 0.0;
                ContactState cs = contact_state(*fs.surf, faces, anchors, states, gap0, vimp, sprev, std::nullopt);
                Vec zz = to_vec(z), vv = to_vec(v), aa = to_vec(a);
                ImpactState imp = impact_state(in_impact, h_cap, h_ref);
                StepResult r;
                const int nref = fs.n_refactor;
                SubstepPlan plan = plan_in(plan_h, plan_ga);
                {
                    nb::gil_scoped_release rel;
                    r = fs.step(zz, vv, aa, imp, cs, dt, h_mesh, step_options(rtol, atol, max_iter, max_depth, budget),
                                &plan);
                }
                nb::dict d = result_dict(r);
                plan_out(d, plan);
                d["z"] = vec_numpy(zz);
                d["v"] = vec_numpy(vv);
                d["a"] = vec_numpy(aa);
                impact_out(d, imp);
                d["poses"] = poses_tuple(cs.faces);
                d["sel"] = idx_numpy(cs.sel);
                d["refactor"] = fs.n_refactor - nref;
                d["D_prev"] = fs.D_prev.size() ? nb::object(nb::cast(vec_numpy(fs.D_prev))) : nb::none();
                d["h_prev"] = fs.h_prev;
                if (!fs.linear && fs.n_refactor != nref)
                    d["K_ref"] = to_numpy(std::vector<double>(fs.Kref.data), {fs.Kref.data.size()});
                frame_out(d, fs.frame);
                monitor_out(d, fs.mon);
                return d;
            },
            "z"_a, "v"_a, "a"_a, "faces"_a, "anchors"_a, "states"_a, "gap0"_a, "vimp"_a, "sprev"_a, "dt"_a, "h_mesh"_a,
            "rtol"_a, "atol"_a, "max_iter"_a, "max_depth"_a, "budget"_a, "in_impact"_a = false, "h_cap"_a = -1.0,
            "h_ref"_a = -1.0, "D_prev"_a = nb::none(), "h_prev"_a = 0.0, "frame_Q"_a = nb::none(),
            "frame_p"_a = nb::none(), "plan_h"_a = nb::none(), "plan_ga"_a = nb::none(),
            "One control step of the full model (as ReducedStepper.step); with a refactorisation the new reference "
            "tangent data is returned as K_ref.");
}

}  // namespace

NB_MODULE(_fem_native, m) {
    m.doc() = "Native per-step physics of the FEM objects (contact, hyperelastic elements, reduced and full steps)";
    nb::exception<InvertedElement>(m, "InvertedElementError", PyExc_FloatingPointError);
    m.attr("FACE_PARAMS") = FACE_PARAMS;
    m.def("set_threads", &set_num_threads, "n"_a, "Threads of the parallel parts (default: FEM_NATIVE_THREADS or 1).");
    m.def("get_threads", &num_threads);
#ifdef _OPENMP
    m.attr("OPENMP") = true;
#else
    m.attr("OPENMP") = false;
#endif

    m.def(
        "interpolate_pose",
        [](const CArr& face, double t) {
            need(face.size() == FACE_PARAMS, "face: 34 packed parameters");
            Face f = unpack_face(face.data());
            std::vector<double> c(3), R(9);
            interpolate_pose(f, t, c.data(), R.data());
            return nb::make_tuple(to_numpy(std::move(c), {3}), to_numpy(std::move(R), {3, 3}));
        },
        "face"_a, "t"_a);

    nb::class_<Surface>(m, "Surface")
        .def(
            "__init__",
            [](Surface* s, const CArr& X, const CIdx& tris, const CArr& N, const CArr& dA) {
                need(X.ndim() == 2 && X.shape(1) == 3, "X (n_local, 3)");
                need(tris.ndim() == 2 && tris.shape(1) == 6, "tris (F, 6)");
                need(N.ndim() == 2 && N.shape(0) == NQ && N.shape(1) == 6, "N (7, 6)");
                need(dA.ndim() == 2 && dA.shape(0) == tris.shape(0) && dA.shape(1) == NQ, "dA (F, 7)");
                new (s) Surface(static_cast<int>(X.shape(0)), X.data(), static_cast<int>(tris.shape(0)), tris.data(),
                                N.data(), dA.data());
            },
            "X"_a, "tris_local"_a, "N"_a, "dA"_a)
        .def_ro("n_local", &Surface::nl)
        .def_ro("n_faces", &Surface::F)
        .def(
            "quadrature_points",
            [](const Surface& s, const CArr& u, const std::optional<CIdx>& faces) {
                need(u.size() == static_cast<size_t>(3 * s.nl), "u (n_local, 3)");
                std::vector<int32_t> f = faces ? idx_of(*faces) : std::vector<int32_t>();
                const int nf = faces ? static_cast<int>(f.size()) : s.F;
                std::vector<double> xq(3 * NQ * nf);
                s.quadrature_points(u.data(), faces ? f.data() : nullptr, nf, xq.data());
                return to_numpy(std::move(xq), {(size_t)nf, (size_t)NQ, 3});
            },
            "u"_a, "faces"_a = nb::none())
        .def(
            "evaluate",
            [](const Surface& s, const CArr& u, double t, double h, bool tangent, const CArr& faces,
               std::vector<WArr>& anchors, std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev,
               const std::optional<CIdx>& sel) {
                need(u.size() == static_cast<size_t>(3 * s.nl), "u (n_local, 3)");
                std::vector<Face> fc = faces_of(faces);
                std::vector<FaceHistory> hist = histories(s, fc.size(), anchors, nullptr, gap0, vimp, sprev);
                std::vector<int32_t> sl = sel ? idx_of(*sel) : std::vector<int32_t>();
                EvalResult ev;
                {
                    nb::gil_scoped_release rel;
                    s.evaluate(u.data(), t, h, tangent, fc, hist, sel.has_value(), sl, ev);
                }
                const size_t na = ev.act.size();
                nb::object Ke = nb::none();
                if (tangent) Ke = nb::cast(to_numpy(std::move(ev.Ke), {na, 18, 18}));
                return nb::make_tuple(to_numpy(std::move(ev.fl), {(size_t)(3 * s.nl)}), idx_numpy(ev.act), Ke, ev.energy,
                                      info_tuple(ev.info));
            },
            "u"_a, "t"_a, "h"_a, "tangent"_a, "faces"_a, "anchors"_a, "gap0"_a, "vimp"_a, "sprev"_a,
            "sel"_a = nb::none(),
            "h: substep size [s] (<= 0: no damping). Contact force on the local nodes, active faces, their element tangents (n, 18, 18) or None, energy and the "
            "per-face info (force, normal, max_penetration, n_active, n_slip, k_n, n_impact, t_hit).")
        .def(
            "select",
            [](const Surface& s, const CArr& u, double margin, const CArr& faces) {
                need(u.size() == static_cast<size_t>(3 * s.nl), "u (n_local, 3)");
                return idx_numpy(s.select(u.data(), margin, faces_of(faces)));
            },
            "u"_a, "margin"_a, "faces"_a)
        .def(
            "onset_approach",
            [](const Surface& s, const CArr& u, double t, const CArr& faces, std::vector<WArr>& anchors,
               std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev,
               const std::optional<CIdx>& sel) {
                need(u.size() == static_cast<size_t>(3 * s.nl), "u (n_local, 3)");
                std::vector<Face> fc = faces_of(faces);
                std::vector<FaceHistory> hist = histories(s, fc.size(), anchors, nullptr, gap0, vimp, sprev);
                std::vector<int32_t> sl = sel ? idx_of(*sel) : std::vector<int32_t>();
                return s.onset_approach(u.data(), t, fc, hist, sel.has_value(), sl);
            },
            "u"_a, "t"_a, "faces"_a, "anchors"_a, "gap0"_a, "vimp"_a, "sprev"_a, "sel"_a = nb::none(),
            "Largest approach gap0 - g over the points active at (u, t) that were not at the committed state.")
        .def(
            "commit",
            [](const Surface& s, const CArr& u, double t, double h, const CArr& faces, std::vector<WArr>& anchors,
               std::vector<WI8>& states, std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev,
               const std::optional<CIdx>& sel) {
                need(u.size() == static_cast<size_t>(3 * s.nl), "u (n_local, 3)");
                ContactState cs = contact_state(s, faces, anchors, states, gap0, vimp, sprev, sel);
                int missed;
                {
                    nb::gil_scoped_release rel;
                    missed = s.commit(u.data(), t, h, cs.faces, cs.hist, cs.use_sel, cs.sel);
                }
                nb::object sl = nb::none();
                if (cs.use_sel) sl = nb::cast(idx_numpy(cs.sel));
                return nb::make_tuple(poses_tuple(cs.faces), sl, missed);
            },
            "u"_a, "t"_a, "h"_a, "faces"_a, "anchors"_a, "states"_a, "gap0"_a, "vimp"_a, "sprev"_a,
            "sel"_a = nb::none(),
            "Commit at load factor t after a substep h (<= 0: None): anchors, states, gap0, vimp, sprev updated in place; returns ((c, R) committed poses, new "
            "selection or None, number of faces added to it).");

    nb::class_<Hyperelastic>(m, "Hyperelastic")
        .def(
            "__init__",
            [](Hyperelastic* h, const CArr& g, const CArr& w, const CArr& V, double mu, double lam, double kappa,
               bool coupled, bool mean_dilatation) {
                need(g.ndim() == 4 && g.shape(2) == 10 && g.shape(3) == 3, "g (M, G, 10, 3)");
                need(g.shape(1) <= 8, "at most 8 quadrature points");
                need(w.ndim() == 2 && w.shape(0) == g.shape(0) && w.shape(1) == g.shape(1), "w (M, G)");
                need(V.size() == g.shape(0), "V (M,)");
                new (h) Hyperelastic(static_cast<int>(g.shape(0)), static_cast<int>(g.shape(1)), g.data(), w.data(),
                                     V.data(), Material{mu, lam, kappa, coupled}, mean_dilatation);
            },
            "g"_a, "w"_a, "V"_a, "mu"_a, "lam"_a, "kappa"_a, "coupled"_a, "mean_dilatation"_a)
        .def_ro("n_elements", &Hyperelastic::M)
        .def(
            "element_contributions",
            [](const Hyperelastic& h, const CArr& ue, const std::optional<CIdx>& elements, bool tangent) {
                std::vector<int32_t> el = elements ? idx_of(*elements) : std::vector<int32_t>();
                const size_t Ms = elements ? el.size() : static_cast<size_t>(h.M);
                need(ue.size() == 30 * Ms, "ue (M_s, 30)");
                for (int e : el) need(e >= 0 && e < h.M, "element index out of range");
                std::vector<double> We(Ms), fe(30 * Ms), Ke(tangent ? 900 * Ms : 0);
                {
                    nb::gil_scoped_release rel;
                    for (size_t i = 0; i < Ms; ++i) {
                        const int e = elements ? el[i] : static_cast<int>(i);
                        We[i] = h.element(e, ue.data() + 30 * i, tangent, fe.data() + 30 * i,
                                          tangent ? Ke.data() + 900 * i : nullptr);
                    }
                }
                nb::object K = nb::none();
                if (tangent) K = nb::cast(to_numpy(std::move(Ke), {Ms, 30, 30}));
                return nb::make_tuple(to_numpy(std::move(We), {Ms}), to_numpy(std::move(fe), {Ms, 30}), K);
            },
            "ue"_a, "elements"_a = nb::none(), "tangent"_a = true);

    nb::class_<Assembler>(m, "Assembler")
        .def(
            "__init__",
            [](Assembler* a, std::shared_ptr<Hyperelastic> h, int n_nodes, const CIdx& tets) {
                need(tets.ndim() == 2 && tets.shape(1) == 10 && (int)tets.shape(0) == h->M, "tets (M, 10)");
                nb::gil_scoped_release rel;
                new (a) Assembler(*h, n_nodes, tets.data());
            },
            "solid"_a, "n_nodes"_a, "tets"_a, nb::keep_alive<1, 2>())
        .def_ro("n_dof", &Assembler::n_dof)
        .def("pattern",
             [](const Assembler& a) {
                 return nb::make_tuple(to_numpy(std::vector<int64_t>(a.indptr), {a.indptr.size()}),
                                       to_numpy(std::vector<int32_t>(a.indices), {a.indices.size()}));
             })
        .def(
            "assemble",
            [](const Assembler& a, const CArr& u, bool tangent) {
                need(u.size() == static_cast<size_t>(a.n_dof), "u (3N,)");
                std::vector<double> f(a.n_dof), data(tangent ? a.indices.size() : 0);
                double E;
                {
                    nb::gil_scoped_release rel;
                    E = a.assemble(u.data(), tangent, f.data(), tangent ? data.data() : nullptr);
                }
                nb::object d = nb::none();
                if (tangent) d = nb::cast(to_numpy(std::move(data), {a.indices.size()}));
                return nb::make_tuple(E, to_numpy(std::move(f), {(size_t)a.n_dof}), d);
            },
            "u"_a, "tangent"_a = true);

    nb::class_<ReducedStepper>(m, "ReducedStepper")
        .def(
            "__init__",
            [](ReducedStepper* rs, std::shared_ptr<Surface> surf, const CArr& Mr, const CArr& K, const CArr& Bc,
               const CArr& Bg, bool linear, double alpha, double beta, std::shared_ptr<Hyperelastic> ecsw,
               const std::optional<CArr>& Phi_e, const std::optional<CArr>& weights) {
                std::vector<double> P, w;
                if (ecsw) {
                    need(Phi_e && weights, "ECSW needs Phi_e and weights");
                    need(Phi_e->ndim() == 3 && (int)Phi_e->shape(0) == ecsw->M && Phi_e->shape(1) == 30 &&
                             Phi_e->shape(2) + 6 == Mr.shape(0),
                         "Phi_e (|E|, 30, r)");
                    need((int)weights->size() == ecsw->M, "weights (|E|,)");
                    P.assign(Phi_e->data(), Phi_e->data() + Phi_e->size());
                    w.assign(weights->data(), weights->data() + weights->size());
                }
                new (rs) ReducedStepper(std::move(surf), to_mat(Mr, "Mr"), to_mat(K, "K"), to_mat(Bc, "Bc"),
                                        to_vec(Bg), linear, alpha, beta, std::move(ecsw), std::move(P), std::move(w));
            },
            "surface"_a, "Mr"_a, "K"_a, "Bc"_a, "Bg"_a, "linear"_a, "alpha"_a, "beta"_a, "ecsw"_a = nb::none(),
            "Phi_e"_a = nb::none(), "weights"_a = nb::none())
        .def_ro("nz", &ReducedStepper::nz)
        .def(
            "set_drag",
            [](ReducedStepper& rs, double cd, double rho, double area, double mass, const CArr& L, const CArr& Tm) {
                need(L.size() == 3, "L (3,)");
                need(Tm.ndim() == 2 && Tm.shape(0) == 3 && (int)Tm.shape(1) == rs.nz, "Tm (3, nz)");
                rs.drag.cd = cd;
                rs.drag.rho = rho;
                rs.drag.area = area;
                rs.drag.mass = mass;
                for (int i = 0; i < 3; ++i) rs.drag.L[i] = L.data()[i];
                rs.Tm = to_mat(Tm, "Tm");
            },
            "cd"_a, "rho"_a, "area"_a, "mass"_a, "L"_a, "Tm"_a,
            "Air drag (DynamicFEMObject._drag_force): C_d (0: off), air density, area (<= 0: bounding box), mass, "
            "bounding box extents, mean-velocity operator v_c = Tm v.")
        .def(
            "internal",
            [](const ReducedStepper& rs, const CArr& q, bool tangent) {
                need((int)q.size() == rs.r, "q (r,)");
                Vec fr;
                RowMat Kr;
                double W;
                {
                    nb::gil_scoped_release rel;
                    W = rs.internal(q.data(), tangent, fr, tangent ? &Kr : nullptr);
                }
                return nb::make_tuple(W, vec_numpy(fr), tangent ? nb::cast(mat_numpy(Kr)) : nb::none());
            },
            "q"_a, "tangent"_a = true)
        .def(
            "residual",
            [](const ReducedStepper& rs, const CArr& D, const CArr& x0, const CArr& v0, double h, double t,
               bool tangent, const CArr& faces, std::vector<WArr>& anchors, std::vector<WI8>& states,
               std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev,
               const std::optional<CIdx>& sel, bool ga, const std::optional<CArr>& a0) {
                ContactState cs = contact_state(*rs.surf, faces, anchors, states, gap0, vimp, sprev, sel);
                Vec R;
                RowMat T;
                double scale;
                const Vec a = opt_vec(a0, rs.nz);
                {
                    nb::gil_scoped_release rel;
                    rs.residual(to_vec(D), to_vec(x0), to_vec(v0), rs.substep(h, ga, &a), t, cs, R,
                                tangent ? &T : nullptr, scale);
                }
                return nb::make_tuple(vec_numpy(R), tangent ? nb::cast(mat_numpy(T)) : nb::none(), scale);
            },
            "D"_a, "x0"_a, "v0"_a, "h"_a, "t"_a, "tangent"_a, "faces"_a, "anchors"_a, "states"_a, "gap0"_a, "vimp"_a,
            "sprev"_a, "sel"_a = nb::none(), "ga"_a = false, "a0"_a = nb::none())
        .def(
            "configure",
            [](ReducedStepper& rs, bool beta_auto, bool ga, double rho_inf, int impact_substeps, double mass,
               const CArr& Tm) {
                need(Tm.ndim() == 2 && Tm.shape(0) == 3 && (int)Tm.shape(1) == rs.nz, "Tm (3, nz)");
                rs.dyn = dynamics(beta_auto, ga, rho_inf, impact_substeps, mass);
                rs.Tm = to_mat(Tm, "Tm");
            },
            "beta_auto"_a, "generalized_alpha"_a, "rho_inf"_a, "impact_substeps"_a, "mass"_a, "Tm"_a,
            "Dynamics options: beta = h/2 per substep, generalized-alpha impact substeps, N_c, mass, mean-velocity "
            "operator v_c = Tm v.")
        .def(
            "set_monitor",
            [](ReducedStepper& rs, bool on, const std::optional<CArr>& Phi) {
                if (Phi) {
                    need(Phi->ndim() == 2 && (int)Phi->shape(1) == rs.nz - 6, "Phi (3N, nz - 6)");
                    rs.mon.Phi = to_mat(*Phi, "Phi");
                }
                need(!on || rs.mon.Phi.cols() == rs.nz - 6, "set_monitor: Phi needed once");
                rs.mon.on = on;
                rs.mon.clear();
            },
            "on"_a, "Phi"_a = nb::none(),
            "Substep monitor (SubstepMonitor): with on, every step returns substep_log (n, 4 + 2 K): end of the "
            "substep (fraction of dt), h, generalized-alpha flag, largest nodal deformation |Phi z[6:]|, per face the "
            "normal force and active points. Phi (3N, r): the deformation basis.")
        .def(
            "set_frame",
            [](ReducedStepper& rs, const CArr& Xc, const CArr& g, double theta_max, const CArr& G3) {
                need(Xc.size() == 3 && g.size() == 3, "Xc, g (3,)");
                need(G3.ndim() == 2 && (int)G3.shape(0) == rs.nz && G3.shape(1) == 3, "G3 (nz, 3)");
                rs.frame.on = true;
                for (int i = 0; i < 3; ++i) rs.frame.Xc[i] = Xc.data()[i], rs.frame.g[i] = g.data()[i];
                rs.frame.theta_max = theta_max;
                rs.G3 = to_mat(G3, "G3");
            },
            "Xc"_a, "g"_a, "theta_max"_a, "G3"_a,
            "Floating frame (DynamicFEMObject._rebase, reduced): reference centre, gravity in the world, largest "
            "rotation per substep, gravity operator G3 (the load is G3 Q^T g).")
        .def(
            "step",
            [](const ReducedStepper& rs, const CArr& z, const CArr& vr, const CArr& ar, const CArr& faces,
               std::vector<WArr>& anchors, std::vector<WI8>& states, std::vector<WArr>& gap0, std::vector<WArr>& vimp,
               std::vector<WArr>& sprev, double dt, double h_mesh, double rtol, double atol, int max_iter,
               int max_depth, double budget, bool in_impact, double h_cap, double h_ref,
               const std::optional<CArr>& frame_Q, const std::optional<CArr>& frame_p, bool defer, int n_pads,
               bool tangent, const std::optional<CArr>& plan_h, const std::optional<CArr>& plan_ga) {
                need((int)z.size() == rs.nz && (int)vr.size() == rs.nz && (int)ar.size() == rs.nz, "z, vr, ar (nz,)");
                set_frame_pose(rs.frame, frame_Q, frame_p);
                ContactState cs = contact_state(*rs.surf, faces, anchors, states, gap0, vimp, sprev, std::nullopt);
                Vec zz = to_vec(z), vv = to_vec(vr), aa = to_vec(ar);
                ImpactState imp = impact_state(in_impact, h_cap, h_ref);
                StepResult r;
                RowMat S;
                bool have_S = false;
                SubstepPlan plan = plan_in(plan_h, plan_ga);
                {
                    nb::gil_scoped_release rel;
                    r = rs.step(zz, vv, aa, imp, cs, dt, h_mesh, step_options(rtol, atol, max_iter, max_depth, budget),
                                defer, &plan);
                    if (defer && tangent && r.status == 0) have_S = rs.interface_tangent(n_pads, S);
                }
                nb::dict d = result_dict(r);
                plan_out(d, plan);
                if (defer) {
                    d["pending"] = rs.pending();
                    if (rs.pending()) d["x1"] = vec_numpy(rs.pending_x1());
                    d["single"] = rs.pending_single();
                    if (rs.pending_single()) {
                        std::vector<double> W(3 * n_pads), M(3 * n_pads), na(cs.faces.size());
                        rs.pad_wrench(n_pads, W.data(), M.data(), na.data());
                        d["W"] = to_numpy(std::move(W), {(size_t)n_pads, 3});
                        d["M"] = to_numpy(std::move(M), {(size_t)n_pads, 3});
                        d["n_active_faces"] = to_numpy(std::move(na), {cs.faces.size()});
                    }
                    if (have_S) d["S"] = mat_numpy(S);
                }
                d["z"] = vec_numpy(zz);
                d["v"] = vec_numpy(vv);
                d["a"] = vec_numpy(aa);
                impact_out(d, imp);
                d["poses"] = poses_tuple(cs.faces);
                d["sel"] = idx_numpy(cs.sel);
                frame_out(d, rs.frame);
                monitor_out(d, rs.mon);
                return d;
            },
            "z"_a, "vr"_a, "ar"_a, "faces"_a, "anchors"_a, "states"_a, "gap0"_a, "vimp"_a, "sprev"_a, "dt"_a,
            "h_mesh"_a, "rtol"_a, "atol"_a, "max_iter"_a, "max_depth"_a, "budget"_a, "in_impact"_a = false,
            "h_cap"_a = -1.0, "h_ref"_a = -1.0, "frame_Q"_a = nb::none(), "frame_p"_a = nb::none(),
            "defer"_a = false, "n_pads"_a = 2, "tangent"_a = false, "plan_h"_a = nb::none(), "plan_ga"_a = nb::none(),
            "One control step (DynamicFEMObject.step, reduced): anchors and states updated in place; returns a dict "
            "with status (0 solved, 1 no convergence, 2 inverted element), message, z, v, committed poses, selection "
            "and counters. defer: the last substep's commit waits for accept() / discard(); the result then has "
            "pending, single and (single backward-Euler substep) the pads' world wrench W, M (n_pads, 3), the active "
            "points per face, and with tangent the condensed interface tangent S (3 n_pads square, world). plan_h, "
            "plan_ga: a substep plan to follow (fractions of dt, generalized-alpha flags; refined where the impact "
            "control needs finer substeps, never coarsened); without them the step chooses its substeps. The result "
            "has the plan taken (plan_h, plan_ga) and its refinements (plan_splits).")
        .def(
            "accept",
            [](const ReducedStepper& rs, const CArr& faces, std::vector<WArr>& anchors, std::vector<WI8>& states,
               std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev) {
                ContactState cs = contact_state(*rs.surf, faces, anchors, states, gap0, vimp, sprev, std::nullopt);
                Vec zz(rs.nz), vv(rs.nz), aa(rs.nz);
                StepResult r;
                {
                    nb::gil_scoped_release rel;
                    r = rs.accept(zz, vv, aa, cs);
                }
                nb::dict d;
                d["z"] = vec_numpy(zz);
                d["v"] = vec_numpy(vv);
                d["a"] = vec_numpy(aa);
                d["poses"] = poses_tuple(cs.faces);
                d["sel"] = idx_numpy(cs.sel);
                d["missed"] = r.missed;
                d["commit"] = r.t_commit;
                frame_out(d, rs.frame);
                return d;
            },
            "faces"_a, "anchors"_a, "states"_a, "gap0"_a, "vimp"_a, "sprev"_a,
            "Commit the pending step (the history arrays of the step call, updated in place): z, v, a, committed poses, "
            "selection, missed faces, frame.")
        .def(
            "discard",
            [](const ReducedStepper& rs, const CArr& faces, std::vector<WArr>& anchors, std::vector<WI8>& states,
               std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev) {
                ContactState cs = contact_state(*rs.surf, faces, anchors, states, gap0, vimp, sprev, std::nullopt);
                rs.discard(cs);
            },
            "faces"_a, "anchors"_a, "states"_a, "gap0"_a, "vimp"_a, "sprev"_a,
            "Drop the pending step; the history of the step start is put back if a substep before it was committed.")
        .def(
            "start_history",
            [](const ReducedStepper& rs, const CArr& faces, std::vector<WArr>& anchors, std::vector<WI8>& states,
               std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev, std::vector<WArr>& o_anchors,
               std::vector<WI8>& o_states, std::vector<WArr>& o_gap0, std::vector<WArr>& o_vimp,
               std::vector<WArr>& o_sprev) {
                ContactState cs = contact_state(*rs.surf, faces, anchors, states, gap0, vimp, sprev, std::nullopt);
                ContactState co = contact_state(*rs.surf, faces, o_anchors, o_states, o_gap0, o_vimp, o_sprev, std::nullopt);
                rs.start_history(cs, co.hist);
            },
            "faces"_a, "anchors"_a, "states"_a, "gap0"_a, "vimp"_a, "sprev"_a, "o_anchors"_a, "o_states"_a, "o_gap0"_a,
            "o_vimp"_a, "o_sprev"_a, "The history at the start of the pending step, written into the o_ arrays.")
        .def(
            "interface_tangent",
            [](const ReducedStepper& rs, int n_pads) -> nb::object {
                RowMat S;
                bool ok;
                {
                    nb::gil_scoped_release rel;
                    ok = rs.interface_tangent(n_pads, S);
                }
                if (!ok) return nb::none();
                return nb::cast(mat_numpy(S));
            },
            "n_pads"_a = 2, "Condensed interface tangent S (world) of the pending single-substep step, or None.")
        .def(
            "finish",
            [](const ReducedStepper& rs, const CArr& z, const CArr& faces, std::vector<WArr>& anchors,
               std::vector<WArr>& gap0, std::vector<WArr>& vimp, std::vector<WArr>& sprev,
               const std::optional<CIdx>& sel, bool dmax) {
                need((int)z.size() == rs.nz, "z (nz,)");
                std::vector<Face> fc = faces_of(faces);
                std::vector<FaceHistory> hist = histories(*rs.surf, fc.size(), anchors, nullptr, gap0, vimp, sprev);
                std::vector<int32_t> sl = sel ? idx_of(*sel) : std::vector<int32_t>();
                EvalResult ev;
                double d;
                {
                    nb::gil_scoped_release rel;
                    d = rs.finish(to_vec(z), fc, hist, sel.has_value(), sl, dmax, ev);
                }
                return nb::make_tuple(info_tuple(ev.info), d, ev.energy);
            },
            "z"_a, "faces"_a, "anchors"_a, "gap0"_a, "vimp"_a, "sprev"_a, "sel"_a = nb::none(), "dmax"_a = false,
            "The reported state after a step (FEMObject._finish_step, reduced): the per-face contact info (force, normal, "
            "max_penetration, n_active, n_slip, k_n, n_impact, t_hit) at the committed state u = B_c z (load factor 0, no "
            "damping), the largest nodal deformation |Phi z[6:]| (dmax; Phi from set_monitor; NaN without) and the energy.")
        .def("finish_counts",
             [](const ReducedStepper& rs) {
                 return nb::make_tuple(rs.finish_screened, rs.finish_full, rs.finish_verify_fail);
             },
             "Finishes so far: screened (the last commit's margins), full, and with FEM_FINISH_VERIFY=1 the screened ones "
             "that differed from the full evaluation (bit for bit; 0 expected).")
        .def("pending", &ReducedStepper::pending);

    bind_full_model(m);
}
