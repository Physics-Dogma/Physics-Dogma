// nanobind bindings of the native rod engine (module src.rod._rod_native); the Python side is src/rod/native.py.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "rod.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace rodn;

using CArr = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
template <class T>
using NP = nb::ndarray<nb::numpy, T>;

namespace {

NP<double> np_of(std::vector<double>&& v, std::initializer_list<size_t> shape) {
    auto* p = new std::vector<double>(std::move(v));
    nb::capsule owner(p, [](void* x) noexcept { delete static_cast<std::vector<double>*>(x); });
    return NP<double>(p->data(), shape, owner);
}

std::vector<Vec3> vec3s(const CArr& a) {
    if (a.ndim() != 2 || a.shape(1) != 3) throw std::invalid_argument("expected (n, 3)");
    std::vector<Vec3> out(a.shape(0));
    for (size_t i = 0; i < a.shape(0); ++i) out[i] = Vec3(a.data()[3 * i], a.data()[3 * i + 1], a.data()[3 * i + 2]);
    return out;
}

std::vector<double> vecd(const CArr& a) { return std::vector<double>(a.data(), a.data() + a.size()); }

Vec3 v3(const CArr& a) {
    if (a.size() != 3) throw std::invalid_argument("expected 3 values");
    return Vec3(a.data()[0], a.data()[1], a.data()[2]);
}

Mat3 m3(const CArr& a) {
    if (a.size() != 9) throw std::invalid_argument("expected a 3x3 matrix");
    Mat3 R;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) R(i, j) = a.data()[3 * i + j];
    return R;
}

NP<double> np_vec3s(const std::vector<Vec3>& v) {
    std::vector<double> o;
    for (auto& x : v) o.insert(o.end(), {x(0), x(1), x(2)});
    return np_of(std::move(o), {v.size(), 3});
}

NP<double> np_mat3(const Mat3& R) {
    std::vector<double> o(9);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) o[3 * i + j] = R(i, j);
    return np_of(std::move(o), {3, 3});
}

}  // namespace

NB_MODULE(_rod_native, m) {
    m.doc() = "Discrete elastic rods: implicit Euler, Newton, contact (native path of src/rod)";
    nb::class_<Engine::State>(m, "State");
    nb::class_<Engine>(m, "Engine")
        .def(nb::init<>())
        .def("add_rod",
             [](Engine& e, CArr x, CArr d1, CArr l_bar, CArr kbar, CArr mbar, double EA, double EI, double GJ, double rhoA,
                double radius, double rot_inertia) {
                 return e.add_rod(vec3s(x), vec3s(d1), vecd(l_bar), vecd(kbar), vecd(mbar), EA, EI, GJ, rhoA, radius,
                                  rot_inertia);
             })
        .def("add_box", [](Engine& e, CArr c, CArr R, CArr half, double rounding, double k_line,
                           double mu) { return e.add_box(v3(c), m3(R), v3(half), rounding, k_line, mu); })
        .def("set_box_pose", [](Engine& e, int b, CArr c, CArr R) {
            e.boxes.at(b).c = v3(c);
            e.boxes.at(b).R = m3(R);
        })
        .def("set_box_start", [](Engine& e, int b, CArr c, CArr R) {
            e.boxes.at(b).c0 = v3(c);
            e.boxes.at(b).R0 = m3(R);
        })
        .def("set_box_active", [](Engine& e, int b, bool on) { e.boxes.at(b).active = on; })
        .def("set_box_material", [](Engine& e, int b, double k_line, double mu, double nu) {
            e.boxes.at(b).k_line = k_line;
            e.boxes.at(b).mu = mu;
            e.boxes.at(b).nu = nu;
        })
        .def("add_clamp", [](Engine& e, int rod, CArr X0, CArr X1, CArr m1, CArr R, CArr p,
                             int end) { return e.add_clamp(rod, v3(X0), v3(X1), v3(m1), m3(R), v3(p), end); })
        .def("set_clamp_pose", [](Engine& e, int c, CArr R, CArr p) {
            e.clamps.at(c).R = m3(R);
            e.clamps.at(c).p = v3(p);
        })
.def("set_all_clamps_pose", [](Engine& e, CArr R, CArr p) {
            Mat3 RR = m3(R);
            Vec3 pp = v3(p);
            for (auto& c : e.clamps) {
                c.R = RR;
                c.p = pp;
            }
        })
        .def("set_clamp_ref", [](Engine& e, int c, CArr ref) {
            e.clamps.at(c).ref = v3(ref);
            e.clamps.at(c).has_ref = true;
        })
        .def("set_params",
             [](Engine& e, CArr gravity, bool air, double rho_air, double mu_air, int n_quad, double delta_s, double nu,
                double k_rod, double mu_rod, int self_skip, double reach, double rtol, int max_iter, int max_cut, int ls_max,
                int threads, double skin, int min_cut) {
                 e.P.gravity = v3(gravity);
                 e.P.air = air;
                 e.P.rho_air = rho_air;
                 e.P.mu_air = mu_air;
                 e.P.n_quad = n_quad;
                 e.P.delta_s = delta_s;
                 e.P.nu = nu;
                 e.P.k_rod = k_rod;
                 e.P.mu_rod = mu_rod;
                 e.P.self_skip = self_skip;
                 e.P.reach = reach;
                 e.P.rtol = rtol;
                 e.P.max_iter = max_iter;
                 e.P.max_cut = max_cut;
                 e.P.ls_max = ls_max;
                 e.P.threads = threads;
                 e.P.pair_margin = skin;
                 e.P.min_cut = min_cut;
             })
        .def("step",
             [](Engine& e, double dt) {
                 {
                     nb::gil_scoped_release rel;
                     e.step(dt);
                 }
                 const StepInfo& s = e.last;
                 nb::dict d;
                 d["iters"] = s.iters;
                 d["cuts"] = s.cuts;
                 d["residual"] = s.residual;
                 d["pen_max"] = s.pen_max;
                 d["pen_rr"] = s.pen_rr;
                 d["n_contact"] = s.n_contact;
                 d["n_rr"] = s.n_rr;
                 d["gmres_its"] = s.gmres_its;
                 d["verlet_builds"] = e.n_builds_;
                 d["W_drag"] = s.W_drag;
                 d["W_body_n"] = s.W_body_n;
                 d["W_body_f"] = s.W_body_f;
                 d["W_rr_n"] = s.W_rr_n;
                 d["W_rr_f"] = s.W_rr_f;
                 d["W_clamp"] = s.W_clamp;
                 d["W_body_n_rel"] = s.W_body_n_rel;
                 d["W_body_f_rel"] = s.W_body_f_rel;
                 d["body_F"] = np_vec3s(s.body_F);
                 d["body_T"] = np_vec3s(s.body_T);
                 d["clamp_F"] = np_vec3s(s.clamp_F);
                 d["clamp_T"] = np_vec3s(s.clamp_T);
                 d["res_hist"] = np_of(std::vector<double>(s.res_hist), {s.res_hist.size()});
                 return d;
             })
        .def("condensed_stiffness",
             [](Engine& e, std::vector<int> bodies) {
                 Eigen::MatrixXd S = e.condensed_stiffness(bodies);
                 std::vector<double> o(S.size());
                 for (int i = 0; i < S.rows(); ++i)
                     for (int j = 0; j < S.cols(); ++j) o[i * S.cols() + j] = S(i, j);
                 return np_of(std::move(o), {(size_t)S.rows(), (size_t)S.cols()});
             })
        .def("energies", [](const Engine& e) {
            auto a = e.energies();
            return np_of(std::vector<double>(a.begin(), a.end()), {4});
        })
        .def("get_q", [](const Engine& e) { return np_of(std::vector<double>(e.q.data(), e.q.data() + e.q.size()), {(size_t)e.q.size()}); })
        .def("get_v", [](const Engine& e) { return np_of(std::vector<double>(e.v.data(), e.v.data() + e.v.size()), {(size_t)e.v.size()}); })
        .def("set_q", [](Engine& e, CArr a) {
            if ((int)a.size() != e.ndof) throw std::invalid_argument("size");
            for (int i = 0; i < e.ndof; ++i) e.q(i) = a.data()[i];
        })
        .def("set_v", [](Engine& e, CArr a) {
            if ((int)a.size() != e.ndof) throw std::invalid_argument("size");
            for (int i = 0; i < e.ndof; ++i) e.v(i) = a.data()[i];
            e.a.setZero();
        })
        .def("frames", [](const Engine& e, int k) {
            const Rod& r = e.rods.at(k);
            return nb::make_tuple(np_vec3s(r.d1), np_vec3s(r.tang), np_of(std::vector<double>(r.ref), {r.ref.size()}));
        })
        .def("set_frames", [](Engine& e, int k, CArr d1, CArr tang, CArr ref) {
            Rod& r = e.rods.at(k);
            r.d1 = vec3s(d1);
            r.tang = vec3s(tang);
            r.ref = vecd(ref);
        })
        .def("box_pose", [](const Engine& e, int b) {
            const Box& x = e.boxes.at(b);
            return nb::make_tuple(np_vec3s({x.c0}), np_mat3(x.R0), np_vec3s({x.c}), np_mat3(x.R));
        })
        .def("get_state", [](const Engine& e) { return e.get_state(); })
        .def("set_state", [](Engine& e, const Engine::State& s) { e.set_state(s); })
        .def_prop_ro("ndof", [](const Engine& e) { return e.ndof; })
        .def_prop_rw("t", [](const Engine& e) { return e.t; }, [](Engine& e, double t) { e.t = t; });
}
