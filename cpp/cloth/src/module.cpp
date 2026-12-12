// nanobind bindings of the native cloth step (module src.cloth._cloth_native); the Python side is src/cloth/native.py.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include "cloth.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace cloth;

using CArr = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using CIdx = nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>;
using CInt = nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu>;
using NPd = nb::ndarray<nb::numpy, double>;

namespace {

std::vector<Vec3> vecs(const CArr& a) {
    if (a.ndim() != 2 || a.shape(1) != 3) throw std::invalid_argument("expected an (n, 3) float64 array");
    std::vector<Vec3> out(a.shape(0));
    for (size_t i = 0; i < a.shape(0); ++i) out[i] = Vec3(a.data()[3 * i], a.data()[3 * i + 1], a.data()[3 * i + 2]);
    return out;
}

template <int K>
std::vector<std::array<int, K>> idx(const CIdx& a) {
    if (a.ndim() != 2 || a.shape(1) != K) throw std::invalid_argument("index array of the wrong shape");
    std::vector<std::array<int, K>> out(a.shape(0));
    for (size_t i = 0; i < a.shape(0); ++i)
        for (int k = 0; k < K; ++k) out[i][k] = (int)a.data()[K * i + k];
    return out;
}

std::vector<double> flat(const CArr& a) { return std::vector<double>(a.data(), a.data() + a.size()); }

NPd np_vecs(const std::vector<Vec3>& v) {
    auto* p = new std::vector<double>(3 * v.size());
    for (size_t i = 0; i < v.size(); ++i)
        for (int k = 0; k < 3; ++k) (*p)[3 * i + k] = v[i][k];
    nb::capsule owner(p, [](void* x) noexcept { delete static_cast<std::vector<double>*>(x); });
    return NPd(p->data(), {v.size(), (size_t)3}, owner);
}

NPd np_mat3(const Mat3& M) {
    auto* p = new std::vector<double>(9);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) (*p)[3 * i + j] = M(i, j);
    nb::capsule owner(p, [](void* x) noexcept { delete static_cast<std::vector<double>*>(x); });
    return NPd(p->data(), {(size_t)3, (size_t)3}, owner);
}

}  // namespace

NB_MODULE(_cloth_native, m) {
    nb::class_<Params>(m, "Params")
        .def(nb::init<>())
        .def_rw("C11", &Params::C11).def_rw("C22", &Params::C22).def_rw("C12", &Params::C12).def_rw("C33", &Params::C33)
        .def_rw("rho_air", &Params::rho_air).def_rw("Cd", &Params::Cd).def_rw("drag", &Params::drag)
        .def_rw("dhat", &Params::dhat).def_rw("xi_self", &Params::xi_self).def_rw("xi_obst", &Params::xi_obst)
        .def_rw("eps_v", &Params::eps_v).def_rw("tol_v", &Params::tol_v).def_rw("bdf2", &Params::bdf2).def_rw("books", &Params::books).def_rw("tol_f", &Params::tol_f).def_rw("max_newton", &Params::max_newton)
        .def_rw("self_contact", &Params::self_contact)
        .def("set_kappa", [](Params& p, double a, double b, double c) { p.kappa[0] = a; p.kappa[1] = b; p.kappa[2] = c; })
        .def("set_mu", [](Params& p, double a, double b, double c) { p.mu[0] = a; p.mu[1] = b; p.mu[2] = c; })
        .def("set_gravity", [](Params& p, double a, double b, double c) { p.g = Vec3(a, b, c); });

    nb::class_<StepInfo>(m, "StepInfo")
        .def_ro("newton", &StepInfo::newton).def_ro("converged", &StepInfo::converged).def_ro("blocked", &StepInfo::blocked).def_ro("roundoff", &StepInfo::roundoff).def_ro("residual", &StepInfo::residual).def_ro("bdf2", &StepInfo::bdf2).def_ro("E_start", &StepInfo::E_start).def_ro("E_end", &StepInfo::E_end).def_ro("W_drag", &StepInfo::W_drag).def_ro("W_slip", &StepInfo::W_slip).def_ro("W_obst", &StepInfo::W_obst).def_ro("force_residual", &StepInfo::force_residual)
        .def_ro("n_contacts", &StepInfo::n_contacts).def_ro("alpha_min", &StepInfo::alpha_min)
        .def_ro("t_contact", &StepInfo::t_contact).def_ro("t_assemble", &StepInfo::t_assemble).def_ro("t_solve", &StepInfo::t_solve)
        .def_ro("t_ccd", &StepInfo::t_ccd).def_ro("t_ls", &StepInfo::t_ls).def_ro("n_energy", &StepInfo::n_energy).def_ro("n_shift", &StepInfo::n_shift).def_ro("trace", &StepInfo::trace)
        .def_prop_ro("force", [](const StepInfo& s) { return np_vecs(s.force); }, nb::rv_policy::move)
        .def_prop_ro("moment", [](const StepInfo& s) { return np_vecs(s.moment); }, nb::rv_policy::move);

    nb::class_<Engine>(m, "Engine")
        .def("__init__", [](Engine* self, const CArr& X, const CIdx& tris, const CIdx& edges, const CArr& mass, const CArr& Dm_inv,
                            const CArr& A0, const CInt& Qp, const CInt& Qi, const CArr& Qd, const Params& p) {
            new (self) Engine(vecs(X), idx<3>(tris), idx<2>(edges), flat(mass), flat(Dm_inv), flat(A0),
                              std::vector<int>(Qp.data(), Qp.data() + Qp.size()), std::vector<int>(Qi.data(), Qi.data() + Qi.size()),
                              flat(Qd), p);
        })
        .def("add_obstacle", [](Engine& e, const CArr& V, const CIdx& tris, const CIdx& edges, int kind, double radius) {
            Obstacle o;
            o.radius = radius;
            o.V = vecs(V);
            if (tris.size()) o.tris = idx<3>(tris);
            o.edges = idx<2>(edges);
            o.kind = kind;
            return e.add_obstacle(o);
        })
        .def("set_obstacle_vertices", [](Engine& e, int k, const CArr& V) { e.set_obstacle_vertices(k, vecs(V)); })
        .def("obstacle_vertices", [](const Engine& e, int k) { return np_vecs(e.obstacle_vertices(k)); })
        .def("set_fixed", [](Engine& e, const std::vector<int>& idx) {
            e.fixed.assign(e.n, 0);
            for (int i : idx) e.fixed.at(i) = 1;
        })
        .def("get_history", [](const Engine& e) {
            std::vector<Vec3> xp, vp;
            std::vector<std::vector<Vec3>> XOp;
            double hp;
            bool has;
            e.get_history(xp, vp, XOp, hp, has);
            nb::list L;
            for (const auto& V : XOp) L.append(np_vecs(V));
            return nb::make_tuple(np_vecs(xp), np_vecs(vp), L, hp, has);
        })
        .def("set_history", [](Engine& e, const CArr& xp, const CArr& vp, const std::vector<CArr>& XOp, double hp, bool has) {
            std::vector<std::vector<Vec3>> X;
            for (const auto& a : XOp) X.push_back(vecs(a));
            e.set_history(xp.size() ? vecs(xp) : std::vector<Vec3>(), vp.size() ? vecs(vp) : std::vector<Vec3>(), X, hp, has);
        })
        .def("get_x", [](const Engine& e) { return np_vecs(e.x); })
        .def("get_v", [](const Engine& e) { return np_vecs(e.v); })
        .def("set_x", [](Engine& e, const CArr& a) { e.x = vecs(a); })
        .def("set_v", [](Engine& e, const CArr& a) { e.v = vecs(a); })
        .def_rw("t", &Engine::t)
        .def_rw("params", &Engine::p).def_rw("threads", &Engine::threads)
        .def("step", [](Engine& e, double h, const std::vector<CArr>& targets, const CArr& refs) {
            std::vector<std::vector<Vec3>> T;
            for (const auto& a : targets) T.push_back(vecs(a));
            std::vector<Vec3> R = refs.size() ? vecs(refs) : std::vector<Vec3>();
            nb::gil_scoped_release rel;
            return e.step(h, T, R);
        })
        .def("condensed_tangent", [](const Engine& e, const std::vector<int>& ks) {
            const Eigen::MatrixXd S = e.condensed_tangent(ks);
            auto* p = new std::vector<double>(S.size());
            for (int i = 0; i < S.rows(); ++i)
                for (int j = 0; j < S.cols(); ++j) (*p)[S.cols() * i + j] = S(i, j);
            nb::capsule owner(p, [](void* x) noexcept { delete static_cast<std::vector<double>*>(x); });
            return NPd(p->data(), {(size_t)S.rows(), (size_t)S.cols()}, owner);
        })
        .def("energies", [](const Engine& e) {
            nb::dict d;
            d["kinetic"] = e.kinetic_energy();
            d["gravity"] = e.gravity_energy(e.x);
            d["membrane"] = e.membrane_energy(e.x);
            d["bending"] = e.bending_energy(e.x);
            return d;
        });

    m.def("accd", [](int kind, const CArr& X4, const CArr& P4, double xi, double s, double tmax) {
        auto X = vecs(X4), P = vecs(P4);
        return accd(kind, X.data(), P.data(), xi, s, tmax);
    });
    m.def("pair_distance", [](int kind, const CArr& X4) { auto X = vecs(X4); return pair_distance(kind, X.data()); });
}
