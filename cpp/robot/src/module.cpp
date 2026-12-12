// nanobind bindings of the native rigid-contact step (module src.robot._robot_native); the Python side is
// src/robot/robot_native.py (wrapper used by src/robot/nonsmooth.RigidWorld).
#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "rigid.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace rbn;

using CArr = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using CIdx = nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>;
template <class T>
using NP = nb::ndarray<nb::numpy, T>;

namespace {

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

template <class T>
NP<T> to_numpy(std::vector<T>&& v, std::initializer_list<size_t> shape) {
    auto* p = new std::vector<T>(std::move(v));
    nb::capsule owner(p, [](void* x) noexcept { delete static_cast<std::vector<T>*>(x); });
    return NP<T>(p->data(), shape, owner);
}

NP<double> vec_np(const Vec& v) { return to_numpy(std::vector<double>(v.data(), v.data() + v.size()), {(size_t)v.size()}); }

Mat3 mat3_of(const double* a) {   // row-major 9 values
    Mat3 R;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) R(i, j) = a[3 * i + j];
    return R;
}

std::vector<BodyState> states_of(const CArr& s) {
    std::vector<BodyState> out;
    if (s.size() == 0) return out;
    need(s.ndim() == 2 && s.shape(1) == 18, "body states: (n, 18) = x, R (row-major), v, w");
    for (size_t k = 0; k < s.shape(0); ++k) {
        const double* a = s.data() + 18 * k;
        BodyState b;
        b.x = Vec3(a[0], a[1], a[2]);
        b.R = mat3_of(a + 3);
        b.v = Vec3(a[12], a[13], a[14]);
        b.w = Vec3(a[15], a[16], a[17]);
        out.push_back(b);
    }
    return out;
}

Geom make_geom(int kind, const std::vector<double>& size, const Mat3& R, const Vec3& p, const RowMat& verts,
               const RowMat& normals, const Vec3& box_c, const Vec3& box_h, double bound) {
    Geom g;
    g.kind = kind;
    for (size_t i = 0; i < size.size() && i < 3; ++i) g.size[i] = size[i];
    g.R = R;
    g.p = p;
    for (Eigen::Index i = 0; i < verts.rows(); ++i) g.verts.push_back(verts.row(i).transpose());
    for (Eigen::Index i = 0; i < normals.rows(); ++i) g.normals.push_back(normals.row(i).transpose());
    g.box_c = box_c;
    g.box_h = box_h;
    g.bound = bound;
    return g;
}

nb::dict out_dict(const StepOut& r, int nA) {
    nb::dict d;
    d["active"] = r.active;
    d["impulse"] = r.impulse;
    d["z1"] = vec_np(r.z1);
    d["zd1"] = vec_np(r.zd1);
    const size_t nb_ = r.bodies.size();
    std::vector<double> x(3 * nb_), R(9 * nb_), v(3 * nb_), w(3 * nb_);
    for (size_t k = 0; k < nb_; ++k) {
        for (int i = 0; i < 3; ++i) {
            x[3 * k + i] = r.bodies[k].x[i];
            v[3 * k + i] = r.bodies[k].v[i];
            w[3 * k + i] = r.bodies[k].w[i];
            for (int j = 0; j < 3; ++j) R[9 * k + 3 * i + j] = r.bodies[k].R(i, j);
        }
    }
    d["bx"] = to_numpy(std::move(x), {nb_, 3});
    d["bR"] = to_numpy(std::move(R), {nb_, 3, 3});
    d["bv"] = to_numpy(std::move(v), {nb_, 3});
    d["bw"] = to_numpy(std::move(w), {nb_, 3});
    const size_t nc = r.contacts.size();
    std::vector<int64_t> pair(nc);
    std::vector<double> p(3 * nc), n(3 * nc), g0(nc), P(3 * nc), u1(3 * nc), u0n(nc), e(nc), mu(nc), iset(nc), t1(3 * nc), t2(3 * nc);
    for (size_t k = 0; k < nc; ++k) {
        const ContactOut& c = r.contacts[k];
        pair[k] = c.pair;
        for (int i = 0; i < 3; ++i) {
            p[3 * k + i] = c.p[i];
            n[3 * k + i] = c.n[i];
            P[3 * k + i] = c.P[i];
            u1[3 * k + i] = c.u1[i];
            t1[3 * k + i] = c.t1[i];
            t2[3 * k + i] = c.t2[i];
        }
        g0[k] = c.g0;
        u0n[k] = c.u0n;
        e[k] = c.e;
        mu[k] = c.mu;
        iset[k] = c.index_set ? 1.0 : 0.0;
    }
    d["c_pair"] = to_numpy(std::move(pair), {nc});
    d["c_p"] = to_numpy(std::move(p), {nc, 3});
    d["c_n"] = to_numpy(std::move(n), {nc, 3});
    d["c_g0"] = to_numpy(std::move(g0), {nc});
    d["c_P"] = to_numpy(std::move(P), {nc, 3});
    d["c_u1"] = to_numpy(std::move(u1), {nc, 3});
    d["c_t1"] = to_numpy(std::move(t1), {nc, 3});
    d["c_t2"] = to_numpy(std::move(t2), {nc, 3});
    d["c_u0n"] = to_numpy(std::move(u0n), {nc});
    d["c_e"] = to_numpy(std::move(e), {nc});
    d["c_mu"] = to_numpy(std::move(mu), {nc});
    d["c_index_set"] = to_numpy(std::move(iset), {nc});
    const size_t nl = r.limits.size();
    std::vector<int64_t> coord(nl), side(nl);
    std::vector<double> lg0(nl), lP(nl), lu1(nl), lis(nl);
    for (size_t k = 0; k < nl; ++k) {
        coord[k] = r.limits[k].coord;
        side[k] = r.limits[k].side;
        lg0[k] = r.limits[k].g0;
        lP[k] = r.limits[k].P;
        lu1[k] = r.limits[k].u1;
        lis[k] = r.limits[k].index_set ? 1.0 : 0.0;
    }
    d["l_coord"] = to_numpy(std::move(coord), {nl});
    d["l_side"] = to_numpy(std::move(side), {nl});
    d["l_g0"] = to_numpy(std::move(lg0), {nl});
    d["l_P"] = to_numpy(std::move(lP), {nl});
    d["l_u1"] = to_numpy(std::move(lu1), {nl});
    d["l_index_set"] = to_numpy(std::move(lis), {nl});
    d["n_active"] = r.n_active;
    d["iterations"] = r.iterations;
    d["newton"] = r.newton;
    d["residual"] = r.residual;
    d["hist"] = to_numpy(std::vector<double>(r.hist), {r.hist.size()});
    d["vhist"] = to_numpy(std::vector<double>(r.vhist), {r.vhist.size()});
    d["proj_before"] = r.proj_before;
    d["proj_after"] = r.proj_after;
    d["impulse_gen"] = vec_np(r.impulse_gen.size() ? r.impulse_gen : Vec::Zero(nA));
    d["skipped"] = r.skipped;
    d["fallback"] = r.fallback;
    d["warm_nonempty"] = r.warm_nonempty;
    return d;
}

nb::list contacts_list(const std::vector<Contact>& cs) {
    nb::list out;
    for (auto& c : cs) out.append(nb::make_tuple(vec_np(c.p), vec_np(c.n), c.g, c.feature));
    return out;
}

}  // namespace

struct PyWorld {
    World w;
    StepOut last;   // the last step's one-step problem (last_problem)
};

NB_MODULE(_robot_native, m) {
    m.doc() = "Native Moreau-Jean rigid-contact step of src/robot/nonsmooth.py (RigidWorld.step) and its kernels.";

    nb::class_<Geom>(m, "Geom")
        .def("__init__",
             [](Geom* g, int kind, const std::vector<double>& size, const Mat3& R, const Vec3& p, const RowMat& verts,
                const RowMat& normals, const Vec3& box_c, const Vec3& box_h, double bound) {
                 new (g) Geom(make_geom(kind, size, R, p, verts, normals, box_c, box_h, bound));
             },
             "kind"_a, "size"_a, "R"_a, "p"_a, "verts"_a, "normals"_a, "box_c"_a, "box_h"_a, "bound"_a);

    m.def("collide", [](const Geom& A, const Mat3& RA, const Vec3& pA, const Geom& B, const Mat3& RB, const Vec3& pB,
                        double margin) { return contacts_list(collide(A, RA, pA, B, RB, pB, margin)); },
          "Narrow phase (collision.collide): list of (p, n, g, feature).");
    m.def("gjk", [](const RowMat& VA, const RowMat& VB) {
        std::vector<Vec3> a, b;
        for (Eigen::Index i = 0; i < VA.rows(); ++i) a.push_back(VA.row(i).transpose());
        for (Eigen::Index i = 0; i < VB.rows(); ++i) b.push_back(VB.row(i).transpose());
        double dist;
        Vec3 cA, cB;
        int st = gjk(a, b, dist, cA, cB);
        return nb::make_tuple(dist, vec_np(cA), vec_np(cB), st);
    });
    m.def("set_lapack_dgelsd", [](uintptr_t p) { set_lapack_dgelsd(p); },
          "Address of LAPACK dgelsd (scipy.linalg.cython_lapack, the routine numba's lstsq calls); 0: Eigen's SVD.");
    m.def("have_lapack_dgelsd", &have_lapack_dgelsd);
    m.def("tangent_basis", [](const Vec3& n) {
        Vec3 t1, t2;
        tangent_basis(n, t1, t2);
        return nb::make_tuple(vec_np(t1), vec_np(t2));
    });
    m.def("expm_so3", [](const Vec3& w) { Mat3 R = expm_so3(w); return RowMat(R); });
    m.def("boxes_gap_lower_bound", &boxes_gap_lower_bound);
    m.def("pgs", [](const RowMat& G, const Vec& c, const std::vector<int64_t>& bstart, const std::vector<int64_t>& bsize,
                    const Vec& mu, const Vec& P0, int max_iter, double tol, int local_iter, double vtol) {
        Vec P = P0;
        std::vector<double> hist(max_iter, 0.0), vhist(max_iter, 0.0);
        int it = pgs(G, c, bstart, bsize, mu, P, max_iter, tol, local_iter, hist.data(), vtol, vhist.data());
        return nb::make_tuple(vec_np(P), it, to_numpy(std::move(hist), {(size_t)max_iter}),
                              to_numpy(std::move(vhist), {(size_t)max_iter}));
    });
    m.def("velocity_residual", [](const RowMat& G, const Vec& c, const std::vector<int64_t>& bstart,
                                  const std::vector<int64_t>& bsize, const Vec& mu, const Vec& P) {
        return velocity_residual(G, c, bstart, bsize, mu, P);
    });
    m.def("newton_ac", [](const RowMat& G, const Vec& c, const std::vector<int64_t>& bstart,
                          const std::vector<int64_t>& bsize, const Vec& mu, const Vec& P0, double tol, int max_iter) {
        int it = 0;
        double res = 0.0;
        Vec P = newton_ac(G, c, bstart, bsize, mu, P0, tol, max_iter, it, res);
        return nb::make_tuple(vec_np(P), it, res);
    });

    nb::class_<PyWorld>(m, "World")
        .def(nb::init<>())
        .def("set_arm",
             [](PyWorld& s, int n_arm, const std::vector<int64_t>& parent, const std::vector<int64_t>& jtype,
                const RowMat& axis, const RowMat& R_tree, const RowMat& p_tree, const Mat3& base_R, const Vec3& base_p,
                const RowMat& G) {
                 World& w = s.w;
                 w.n_arm = n_arm;
                 w.n_tree = static_cast<int>(parent.size());
                 w.parent = parent;
                 w.jtype = jtype;
                 w.axis.clear();
                 w.p_tree.clear();
                 w.R_tree.clear();
                 need(R_tree.cols() == 9 && R_tree.rows() == w.n_tree, "R_tree: (n, 9) row-major");
                 for (int i = 0; i < w.n_tree; ++i) {
                     w.axis.push_back(axis.row(i).transpose());
                     w.p_tree.push_back(p_tree.row(i).transpose());
                     w.R_tree.push_back(mat3_of(R_tree.row(i).data()));
                 }
                 w.base_R = base_R;
                 w.base_p = base_p;
                 w.Gz = G;
             })
        .def("set_limits", [](PyWorld& s, const Vec& lo, const Vec& hi) {
            s.w.lim_lo = lo;
            s.w.lim_hi = hi;
        })
        .def("add_geom", [](PyWorld& s, const Geom& g, int owner_kind, int64_t owner) {
            s.w.geoms.push_back(g);
            s.w.owner_kind.push_back(owner_kind);
            s.w.owner.push_back(owner);
        })
        .def("set_table",
             [](PyWorld& s, int n_static, int n_armg, const std::vector<int64_t>& arm_host) {
                 s.w.n_static = n_static;
                 s.w.n_armg = n_armg;
                 s.w.arm_host = arm_host;
             })
        .def("add_body",
             [](PyWorld& s, double mass, const Mat3& I, const Vec3& com, bool gravity, int64_t g0, int64_t gn) {
                 s.w.b_mass.push_back(mass);
                 s.w.b_I.push_back(I);
                 s.w.b_com.push_back(com);
                 s.w.b_gravity.push_back(gravity ? 1 : 0);
                 s.w.b_g0.push_back(g0);
                 s.w.b_gn.push_back(gn);
             })
        .def("set_pairs",
             [](PyWorld& s, const std::vector<int64_t>& pA, const std::vector<int64_t>& pB, const std::string& ka,
                const std::string& kb, const std::vector<int64_t>& oa, const std::vector<int64_t>& ob,
                const std::vector<double>& mu, const std::vector<double>& e, const std::vector<double>& k,
                const std::vector<int64_t>& eligible) {
                 World& w = s.w;
                 w.pA = pA;
                 w.pB = pB;
                 w.pair_kind_a.assign(ka.begin(), ka.end());
                 w.pair_kind_b.assign(kb.begin(), kb.end());
                 w.pair_owner_a = oa;
                 w.pair_owner_b = ob;
                 w.pmu = mu;
                 w.pe = e;
                 w.pk = k;
                 w.eligible.assign(eligible.begin(), eligible.end());
             })
        .def("set_params",
             [](PyWorld& s, const Vec3& gravity, double margin, double margin0, double tol, int max_iter, int local_iter,
                bool project, double vtol, int newton_iter, int max_iter_fallback, double proj_tol, bool warm_start,
                double warm_radius, bool warm_tangent, double limit_margin) {
                 World& w = s.w;
                 w.gravity = gravity;
                 w.margin = margin;
                 w.margin0 = margin0;
                 w.tol = tol;
                 w.max_iter = max_iter;
                 w.local_iter = local_iter;
                 w.project = project;
                 w.vtol = vtol;
                 w.newton_iter = newton_iter;
                 w.max_iter_fallback = max_iter_fallback;
                 w.proj_tol = proj_tol;
                 w.warm_start = warm_start;
                 w.warm_radius = warm_radius;
                 w.warm_tangent = warm_tangent;
                 w.limit_margin = limit_margin;
             })
        .def("set_coherence", [](PyWorld& s, bool coherent, const RowMat& Lz) {
            s.w.coherent = coherent;
            s.w.Lz = Lz;
        })
        .def("finalize", [](PyWorld& s) { s.w.finalize(); })
        .def("step",
             [](PyWorld& s, const Vec& z, const Vec& zd, const Vec& z1f, const Vec& zd1f, const RowMat& W, bool W_sym,
                double h, const CArr& states, const std::vector<CArr>& loads) {
                 std::vector<BodyState> bs = states_of(states);
                 need(bs.size() == s.w.b_mass.size(), "one state per free body");
                 std::vector<std::vector<Load>> L(loads.size());
                 for (size_t k = 0; k < loads.size(); ++k) {
                     const CArr& a = loads[k];
                     if (a.size() == 0) continue;
                     need(a.ndim() == 2 && a.shape(1) == 9, "loads: (L, 9) = force, point, torque");
                     for (size_t q = 0; q < a.shape(0); ++q) {
                         const double* r = a.data() + 9 * q;
                         L[k].push_back({Vec3(r[0], r[1], r[2]), Vec3(r[3], r[4], r[5]), Vec3(r[6], r[7], r[8])});
                     }
                 }
                 StepOut out;
                 {
                     nb::gil_scoped_release rel;
                     out = s.w.step(z, zd, z1f, zd1f, W, W_sym, h, bs, L);
                 }
                 nb::dict d = out_dict(out, s.w.n_arm);
                 s.last = std::move(out);
                 return d;
             },
             "z"_a, "zd"_a, "z1f"_a, "zd1f"_a, "W"_a, "W_sym"_a, "h"_a, "states"_a, "loads"_a)
        .def("commit_warm", [](PyWorld& s) { s.w.commit_warm(); })
        .def("clear_warm", [](PyWorld& s) { s.w.clear_warm(); })
        .def("last_problem", [](PyWorld& s) {
            const StepOut& r = s.last;
            if (!r.active) return nb::object(nb::none());
            return nb::object(nb::make_tuple(RowMat(r.G), vec_np(r.c), to_numpy(std::vector<int64_t>(r.bstart), {r.bstart.size()}),
                                             to_numpy(std::vector<int64_t>(r.bsize), {r.bsize.size()}), vec_np(r.mus),
                                             vec_np(r.P_ws)));
        })
        .def("lower_bounds", [](PyWorld& s) { return vec_np(s.w.lb); })
        .def("arm_poses", [](PyWorld& s, const Vec& z) {
            std::vector<Mat3> Rw;
            std::vector<Vec3> pw;
            s.w.arm_poses(z, Rw, pw);
            std::vector<double> R(9 * Rw.size()), p(3 * pw.size());
            for (size_t k = 0; k < Rw.size(); ++k)
                for (int i = 0; i < 3; ++i) {
                    p[3 * k + i] = pw[k][i];
                    for (int j = 0; j < 3; ++j) R[9 * k + 3 * i + j] = Rw[k](i, j);
                }
            return nb::make_tuple(to_numpy(std::move(R), {Rw.size(), 3, 3}), to_numpy(std::move(p), {pw.size(), 3}));
        });
}
