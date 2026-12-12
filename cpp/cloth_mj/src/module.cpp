// nanobind bindings of the MuJoCo-algorithm cloth step (module src.cloth._cloth_mj_native); Python side: src/cloth/mj_native.py.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include "mj.hpp"
#include "ccd.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace mjc;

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

std::vector<double> flat(const CArr& a) { return std::vector<double>(a.data(), a.data() + a.size()); }

NPd np_vecs(const std::vector<Vec3>& v) {
    auto* p = new std::vector<double>(3 * v.size());
    for (size_t i = 0; i < v.size(); ++i)
        for (int k = 0; k < 3; ++k) (*p)[3 * i + k] = v[i][k];
    nb::capsule owner(p, [](void* x) noexcept { delete static_cast<std::vector<double>*>(x); });
    return NPd(p->data(), {v.size(), (size_t)3}, owner);
}

NPd np_vec(const VecX& v) {
    auto* p = new std::vector<double>(v.data(), v.data() + v.size());
    nb::capsule owner(p, [](void* x) noexcept { delete static_cast<std::vector<double>*>(x); });
    return NPd(p->data(), {(size_t)v.size()}, owner);
}

MatX mat(const CArr& a, int rows) {
    int cols = rows ? (int)(a.size() / rows) : 0;
    MatX M(rows, cols);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) M(i, j) = a.data()[i * cols + j];
    return M;
}

}  // namespace

NB_MODULE(_cloth_mj_native, m) {
    // MuJoCo's mesh / flex-element collision (ccd.hpp) for one pair: (ncon, dist, pos, normal, gjk iterations, epa iterations,
    // epa status); verts (n, 3) hull vertices in the geom frame, gmat (3, 3) the geom rotation
    m.def("mesh_triangle", [](const CArr& verts, const CArr& gpos, const CArr& gmat, const CArr& t1, const CArr& t2, const CArr& t3,
                              double rt, double margin) {
        double dist = 0, pos[3] = {0, 0, 0}, nrm[3] = {0, 0, 0};
        int nc = ccd::mesh_triangle(verts.data(), (int)(verts.size() / 3), gpos.data(), gmat.data(), t1.data(), t2.data(),
                                    t3.data(), rt, margin, dist, pos, nrm);
        return nb::make_tuple(nc, dist, std::vector<double>(pos, pos + 3), std::vector<double>(nrm, nrm + 3));
    });
    nb::class_<Spec>(m, "Spec")
        .def(nb::init<>())
        .def_rw("friction", &Spec::friction).def_rw("condim", &Spec::condim).def_rw("priority", &Spec::priority)
        .def_rw("solmix", &Spec::solmix).def_rw("margin", &Spec::margin).def_rw("gap", &Spec::gap)
        .def("set_solref", [](Spec& s, double a, double b) { s.solref[0] = a; s.solref[1] = b; })
        .def("set_solimp", [](Spec& s, double a, double b, double c, double d, double e) {
            s.solimp[0] = a; s.solimp[1] = b; s.solimp[2] = c; s.solimp[3] = d; s.solimp[4] = e; });

    nb::class_<Options>(m, "Options")
        .def(nb::init<>())
        .def_rw("tolerance", &Options::tolerance).def_rw("iterations", &Options::iterations).def_rw("impratio", &Options::impratio)
        .def_rw("refsafe", &Options::refsafe).def_rw("warmstart", &Options::warmstart)
        .def_rw("self_collide", &Options::self_collide).def_rw("drag", &Options::drag).def_rw("rho_air", &Options::rho_air)
        .def_rw("Cd", &Options::Cd).def_rw("elliptic", &Options::elliptic)
        .def_rw("incremental", &Options::incremental).def_rw("fold_ratio", &Options::fold_ratio)
        .def_rw("nested_dissection", &Options::nested_dissection)
        .def("set_gravity", [](Options& o, double a, double b, double c) { o.gravity = Vec3(a, b, c); });

    nb::class_<StepInfo>(m, "StepInfo")
        .def_ro("newton", &StepInfo::newton).def_ro("converged", &StepInfo::converged).def_ro("n_contacts", &StepInfo::n_contacts)
        .def_ro("n_self", &StepInfo::n_self).def_ro("n_rows", &StepInfo::n_rows).def_ro("n_active", &StepInfo::n_active)
        .def_ro("min_dist", &StepInfo::min_dist).def_ro("cost", &StepInfo::cost).def_ro("gradient", &StepInfo::gradient)
        .def_ro("trace", &StepInfo::trace).def_ro("n_factor", &StepInfo::n_factor).def_ro("n_analyze", &StepInfo::n_analyze)
        .def_ro("n_update", &StepInfo::n_update).def_ro("n_fold", &StepInfo::n_fold).def_ro("n_cone_update", &StepInfo::n_cone_update)
        .def_ro("n_update_fail", &StepInfo::n_update_fail)
        .def_ro("warm_used", &StepInfo::warm_used).def_ro("cost_warm", &StepInfo::cost_warm)
        .def_ro("cost_smooth", &StepInfo::cost_smooth).def_ro("n_hess", &StepInfo::n_hess).def_ro("n_cones_sum", &StepInfo::n_cones_sum)
        .def_ro("t_collide", &StepInfo::t_collide).def_ro("t_smooth", &StepInfo::t_smooth).def_ro("t_rows", &StepInfo::t_rows)
        .def_ro("t_factor", &StepInfo::t_factor).def_ro("t_solve", &StepInfo::t_solve).def_ro("t_ls", &StepInfo::t_ls)
        .def_prop_ro("gforce", [](const StepInfo& s) { return np_vecs(s.gforce); }, nb::rv_policy::move)
        .def_prop_ro("gmoment", [](const StepInfo& s) { return np_vecs(s.gmoment); }, nb::rv_policy::move)
        .def_prop_ro("a_arm", [](const StepInfo& s) { return np_vec(s.a_arm); }, nb::rv_policy::move);

    nb::class_<Engine>(m, "Engine")
        .def("__init__", [](Engine* self, const CArr& X, const CIdx& tris, const CArr& mass, const CArr& K, const CInt& Qp,
                            const CInt& Qi, const CArr& Qd, double radius, const Spec& flex, const Options& opt, const CIdx& pinned,
                            const CArr& arm_diag) {
            std::vector<std::array<int, 3>> T(tris.shape(0));
            for (size_t i = 0; i < tris.shape(0); ++i)
                for (int k = 0; k < 3; ++k) T[i][k] = (int)tris.data()[3 * i + k];
            std::vector<int> pin(pinned.data(), pinned.data() + pinned.size());
            new (self) Engine(vecs(X), T, flat(mass), flat(K), std::vector<int>(Qp.data(), Qp.data() + Qp.size()),
                              std::vector<int>(Qi.data(), Qi.data() + Qi.size()), flat(Qd), radius, flex, opt, pin, flat(arm_diag));
        })
        .def_rw("threads", &Engine::threads)
        .def_prop_rw("factor_reuse_interval", [](const Engine& e) { return e.factor_reuse_interval; },
                     [](Engine& e, int interval) {
                         if (interval < 1) throw std::invalid_argument("factor reuse interval must be positive");
                         e.factor_reuse_interval = interval;
                     })
        .def_prop_rw("self_repulsion_gain", [](const Engine& e) { return e.self_repulsion_gain; },
                     [](Engine& e, double gain) {
                         if (!std::isfinite(gain) || gain < 0) throw std::invalid_argument("gain must be finite and nonnegative");
                         e.self_repulsion_gain = gain;
                     })
        .def_rw("t", &Engine::t)
        .def_ro("meaninertia", &Engine::meaninertia)
        .def_rw("opt", &Engine::opt)
        .def_rw("radius", &Engine::radius)
        .def("get_x", [](const Engine& e) { return np_vecs(e.x); }, nb::rv_policy::move)
        .def("get_v", [](const Engine& e) { return np_vecs(e.v); }, nb::rv_policy::move)
        .def("set_x", [](Engine& e, const CArr& a) { e.x = vecs(a); })
        .def("set_v", [](Engine& e, const CArr& a) { e.v = vecs(a); })
        .def("set_warm_candidate", [](Engine& e, const CArr& a) {
            e.warm_candidate = Eigen::Map<const VecX>(a.data(), a.size());
        })
        .def("get_warm", [](const Engine& e) { return np_vec(e.qacc_warm); }, nb::rv_policy::move)
        .def("set_warm", [](Engine& e, const CArr& a) { e.qacc_warm = Eigen::Map<const VecX>(a.data(), a.size()); })
        .def("clear_warm", [](Engine& e) { e.qacc_warm.resize(0); })
        .def("membrane_energy", [](const Engine& e) { return e.membrane_energy(e.x); })
        .def("bending_energy", [](const Engine& e) { return e.bending_energy(e.x); })
        .def("set_geoms", [](Engine& e, const std::vector<int>& kind, const CArr& size, const CArr& pos, const CArr& R,
                             const std::vector<Spec>& spec, const std::vector<int>& body) {
            std::vector<Geom> g(kind.size());
            for (size_t i = 0; i < kind.size(); ++i) {
                g[i].kind = kind[i];
                g[i].size = Vec3(size.data()[3 * i], size.data()[3 * i + 1], size.data()[3 * i + 2]);
                g[i].pos = Vec3(pos.data()[3 * i], pos.data()[3 * i + 1], pos.data()[3 * i + 2]);
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) g[i].R(a, b) = R.data()[9 * i + 3 * a + b];
                g[i].spec = spec[i];
                g[i].body = body[i];
            }
            e.set_geoms(g);
        })
        .def("set_geom_mesh", [](Engine& e, int i, const CArr& verts) {   // hull vertices (n, 3) in the geom frame
            auto& g = e.geoms();
            if (i < 0 || i >= (int)g.size()) throw std::out_of_range("geom index");
            g[i].mverts.assign(verts.data(), verts.data() + verts.size());
        })
        .def("set_geom_poses", [](Engine& e, const CArr& pos, const CArr& R) {
            auto& g = e.geoms();
            for (size_t i = 0; i < g.size(); ++i) {
                g[i].pos = Vec3(pos.data()[3 * i], pos.data()[3 * i + 1], pos.data()[3 * i + 2]);
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) g[i].R(a, b) = R.data()[9 * i + 3 * a + b];
            }
        })
        .def("contacts", [](const Engine& e) {   // (ncon, 7): dist, pos, geom, elem0, elem1
            auto* p = new std::vector<double>(7 * e.contacts.size());
            for (size_t i = 0; i < e.contacts.size(); ++i) {
                const Contact& c = e.contacts[i];
                double row[7] = {c.dist, c.pos[0], c.pos[1], c.pos[2], (double)c.geom, (double)c.e0, (double)c.e1};
                for (int k = 0; k < 7; ++k) (*p)[7 * i + k] = row[k];
            }
            nb::capsule owner(p, [](void* x) noexcept { delete static_cast<std::vector<double>*>(x); });
            return NPd(p->data(), {e.contacts.size(), (size_t)7}, owner);
        }, nb::rv_policy::move)
        .def("step", [](Engine& e, double h) { return e.step(h, nullptr); })
        .def("step_arm", [](Engine& e, double h, const CArr& Mhat, const CArr& rhs, const CArr& qvel, const CArr& origins,
                            const CArr& Jv, const CArr& Jw, const CArr& invweight) {
            ArmInput a;
            int na = (int)rhs.size();
            a.Mhat = mat(Mhat, na);
            a.rhs = Eigen::Map<const VecX>(rhs.data(), na);
            a.qvel = Eigen::Map<const VecX>(qvel.data(), na);
            int nb_ = (int)invweight.size();
            a.bodies.resize(nb_);
            for (int b = 0; b < nb_; ++b) {
                a.bodies[b].o = Vec3(origins.data()[3 * b], origins.data()[3 * b + 1], origins.data()[3 * b + 2]);
                a.bodies[b].Jv.resize(3, na);
                a.bodies[b].Jw.resize(3, na);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < na; ++c) {
                        a.bodies[b].Jv(r, c) = Jv.data()[(b * 3 + r) * na + c];
                        a.bodies[b].Jw(r, c) = Jw.data()[(b * 3 + r) * na + c];
                    }
                a.bodies[b].invweight = invweight.data()[b];
            }
            return e.step(h, &a);
        });
}
