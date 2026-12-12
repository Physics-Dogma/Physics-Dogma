// Python bindings (nanobind) of the native MPM and LBM engines: module src.native._native.
//
// These are thin, low-level bindings; the documented Python API lives in src/mpm and src/lbm.
// Field accessors return zero-copy numpy views whose lifetime is tied to the solver object;
// a view is invalidated when the particle arrays grow (add_particles), so fetch it again then.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "lbm.hpp"
#include "mpm.hpp"
#include "shell.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace rsim;

namespace {

template <typename T>
using carray = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

template <typename T>
nb::ndarray<nb::numpy, T> view(T* data, std::initializer_list<size_t> shape) {
    return nb::ndarray<nb::numpy, T>(data, shape.size(), shape.begin(), nb::handle());
}

template <typename T>
nb::ndarray<nb::numpy, T> owned_copy(const std::vector<T>& src, std::initializer_list<size_t> shape) {
    T* buf = new T[std::max<size_t>(src.size(), 1)];
    std::copy(src.begin(), src.end(), buf);
    nb::capsule owner(buf, [](void* p) noexcept { delete[] (T*)p; });
    return nb::ndarray<nb::numpy, T>(buf, shape.size(), shape.begin(), owner);
}

V3 to_v3(const std::tuple<double, double, double>& t) { return {std::get<0>(t), std::get<1>(t), std::get<2>(t)}; }
std::tuple<double, double, double> from_v3(const V3& v) { return {v.x, v.y, v.z}; }

void check_rows(const char* name, size_t got, size_t K) {
    if (got != K) throw std::invalid_argument(std::string("boxes: '") + name + "' has a different number of rows");
}

std::vector<OrientedBox> boxes_from_raw(size_t K, const double* c, const double* R, const double* h, const double* v,
                                        const double* w, const double* friction, const int32_t* type, const double* padding) {
    std::vector<OrientedBox> out(K);
    for (size_t k = 0; k < K; ++k) {
        OrientedBox& b = out[k];
        b.c = {c[3 * k], c[3 * k + 1], c[3 * k + 2]};
        for (int a = 0; a < 9; ++a) b.R.m[a] = R[9 * k + a];
        b.h = {h[3 * k], h[3 * k + 1], h[3 * k + 2]};
        b.v = {v[3 * k], v[3 * k + 1], v[3 * k + 2]};
        b.w = {w[3 * k], w[3 * k + 1], w[3 * k + 2]};
        b.friction = friction ? friction[k] : 0.0;
        b.type = type ? type[k] : 0;
        b.padding = padding ? padding[k] : 0.0;
    }
    return out;
}

size_t check_box_arrays(carray<double> c, carray<double> R, carray<double> h, carray<double> v, carray<double> w) {
    if (c.ndim() != 2 || c.shape(1) != 3) throw std::invalid_argument("boxes: centers must be (K, 3)");
    size_t K = c.shape(0);
    if (R.ndim() != 3 || R.shape(1) != 3 || R.shape(2) != 3) throw std::invalid_argument("boxes: rotations must be (K, 3, 3)");
    check_rows("rotations", R.shape(0), K);
    if (h.ndim() != 2 || h.shape(1) != 3) throw std::invalid_argument("boxes: half_extents must be (K, 3)");
    check_rows("half_extents", h.shape(0), K);
    if (v.ndim() != 2 || v.shape(1) != 3) throw std::invalid_argument("boxes: velocity must be (K, 3)");
    check_rows("velocity", v.shape(0), K);
    if (w.ndim() != 2 || w.shape(1) != 3) throw std::invalid_argument("boxes: omega must be (K, 3)");
    check_rows("omega", w.shape(0), K);
    return K;
}

nb::tuple box_state(const std::vector<OrientedBox>& boxes) {
    size_t K = boxes.size();
    std::vector<double> c(3 * K), R(9 * K);
    for (size_t k = 0; k < K; ++k) {
        for (int a = 0; a < 3; ++a) c[3 * k + a] = boxes[k].c[a];
        for (int a = 0; a < 9; ++a) R[9 * k + a] = boxes[k].R.m[a];
    }
    return nb::make_tuple(owned_copy(c, {K, 3}), owned_copy(R, {K, 3, 3}));
}

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "Native MLS-MPM (granular) and D3Q19 free-surface LBM engines (C++, OpenMP).";

    m.def("set_num_threads", &set_num_threads, "n"_a, "Set the number of OpenMP threads.");
    m.def("get_num_threads", &num_threads, "Number of OpenMP threads used by the engines.");
    m.def("build_info", []() {
        nb::dict d;
#ifdef _OPENMP
        d["openmp"] = true;
#else
        d["openmp"] = false;
#endif
#ifdef RSIM_MARCH_NATIVE
        d["march_native"] = true;
#else
        d["march_native"] = false;
#endif
#ifdef __VERSION__
        d["compiler"] = __VERSION__;
#endif
        return d;
    });

    // ----------------------------------------------------------------------------------- shell
    nb::class_<ShellSolver>(m, "ShellSolver")
        .def(
            "__init__",
            [](ShellSolver* self, carray<double> x0, carray<int32_t> quads, carray<double> thick, carray<int32_t> mat,
               carray<double> matE, carray<double> matNu, carray<double> tab, carray<double> dep, carray<double> xi,
               carray<double> wi, carray<double> mass, carray<double> inertia, carray<double> node_thick, carray<double> free_v,
               carray<double> free_w, int nip, double eps_t, double eps_w, double eps_r, double kappa_s, double damping,
               bool self_contact, double contact_alpha, double contact_mu, double contact_vreg, double contact_skin,
               int contact_rebuild) {
                ShellParams p;
                p.nip = nip; p.eps_t = eps_t; p.eps_w = eps_w; p.eps_r = eps_r; p.kappa_s = kappa_s; p.damping = damping;
                p.self_contact = self_contact; p.contact_alpha = contact_alpha; p.contact_mu = contact_mu;
                p.contact_vreg = contact_vreg; p.contact_skin = contact_skin; p.contact_rebuild = contact_rebuild;
                new (self) ShellSolver((int)x0.shape(0), (int)quads.shape(0), x0.data(), quads.data(), thick.data(), mat.data(),
                                       (int)matE.shape(0), matE.data(), matNu.data(), tab.data(), (int)tab.shape(1), dep.data(),
                                       xi.data(), wi.data(), mass.data(), inertia.data(), node_thick.data(), free_v.data(),
                                       free_w.data(), p);
            },
            "x0"_a, "quads"_a, "thick"_a, "mat"_a, "matE"_a, "matNu"_a, "tab"_a, "dep"_a, "xi"_a, "wi"_a, "mass"_a, "inertia"_a,
            "node_thick"_a, "free_v"_a, "free_w"_a, "nip"_a, "eps_t"_a, "eps_w"_a, "eps_r"_a, "kappa_s"_a, "damping"_a,
            "self_contact"_a, "contact_alpha"_a, "contact_mu"_a, "contact_vreg"_a, "contact_skin"_a, "contact_rebuild"_a)
        .def("set_wave", [](ShellSolver& s, carray<double> c) { s.set_wave(c.data()); })
        .def("stable_dt", [](const ShellSolver& s, double safety) { return s.stable_dt(safety); })
        .def("set_ext", [](ShellSolver& s, carray<double> f, carray<double> mm) { s.set_ext(f.data(), mm.data()); })
        .def("set_projection", [](ShellSolver& s, bool on) { s.prm.projection = on; })
        // full state (nodes, element stresses and hourglass state, energy accumulators) as one flat array, to restart from a stored state
        .def("export_state", [](const ShellSolver& s) {
            std::vector<double> o;
            for (const auto* a : {&s.x, &s.v, &s.w, &s.sig, &s.ep, &s.qs, &s.hgt, &s.hgz, &s.hgr, &s.e1p, &s.vis}) o.insert(o.end(), a->begin(), a->end());
            o.insert(o.end(), s.eng, s.eng + 8);
            o.push_back(s.gas_work);
            o.push_back(s.ctc_pot);
            o.push_back(s.visc_work);
            return owned_copy(o, {o.size()});
        })
        .def("import_state", [](ShellSolver& s, carray<double> a) {
            const double* d = a.data();
            size_t k = 0;
            for (auto* v : {&s.x, &s.v, &s.w, &s.sig, &s.ep, &s.qs, &s.hgt, &s.hgz, &s.hgr, &s.e1p, &s.vis}) { std::copy(d + k, d + k + v->size(), v->begin()); k += v->size(); }
            std::copy(d + k, d + k + 8, s.eng); k += 8;
            s.gas_work = d[k++];
            s.ctc_pot = d[k++];
            s.visc_work = d[k++];
            if (k != (size_t)a.shape(0)) throw std::runtime_error("import_state: wrong state size");
        })
        .def("set_damping", [](ShellSolver& s, double d) { s.prm.damping = d; })
        .def("set_prony", [](ShellSolver& s, carray<double> g, carray<double> tau) {
            if (tau.shape(0) > 16) throw std::runtime_error("at most 16 viscoelastic branches");
            s.set_prony(g.data(), tau.data(), (int)tau.shape(0));
        })
        .def("visc_work", [](const ShellSolver& s) { return s.visc_work; })
        .def("set_gas", &ShellSolver::set_gas, "p0"_a, "V0"_a, "gamma"_a, "p_amb"_a, "V_off"_a)
        .def("gas_state", [](const ShellSolver& s) { return std::make_tuple(s.gas_volume, s.gas_pressure, s.gas_work); })
        .def("enclosed_volume", [](const ShellSolver& s) { return s.enclosed_volume(s.x, nullptr); })
        .def("set_planes",
             [](ShellSolver& s, carray<double> p, carray<double> n, carray<double> v, carray<double> mu) {
                 std::vector<ShellPlane> pl(p.shape(0));
                 for (size_t i = 0; i < pl.size(); ++i) {
                     for (int k = 0; k < 3; ++k) { pl[i].p[k] = p.data()[3 * i + k]; pl[i].n[k] = n.data()[3 * i + k]; pl[i].v[k] = v.data()[3 * i + k]; }
                     pl[i].mu = mu.data()[i];
                 }
                 s.set_planes(pl);
             })
        .def("set_bodies",
             [](ShellSolver& s, carray<double> p, carray<double> R, carray<double> h, carray<double> r, carray<double> v, carray<double> mu) {
                 std::vector<ShellBody> bs(p.shape(0));
                 for (size_t i = 0; i < bs.size(); ++i) {
                     for (int k = 0; k < 3; ++k) { bs[i].p[k] = p.data()[3 * i + k]; bs[i].h[k] = h.data()[3 * i + k]; bs[i].v[k] = v.data()[3 * i + k]; }
                     for (int k = 0; k < 9; ++k) bs[i].R[k] = R.data()[9 * i + k];
                     bs[i].r = r.data()[i];
                     bs[i].mu = mu.data()[i];
                 }
                 s.set_bodies(bs);
             })
        .def("set_free", [](ShellSolver& s, carray<double> fv, carray<double> fw) { s.set_free(fv.data(), fw.data()); })
        .def("set_body_pose", [](ShellSolver& s, int i, carray<double> p, carray<double> R) {
            for (int k = 0; k < 3; ++k) s.bodies[i].p[k] = p.data()[k];
            for (int k = 0; k < 9; ++k) s.bodies[i].R[k] = R.data()[k];
        })
        .def("set_body_velocity", [](ShellSolver& s, int i, double a, double b, double c) { s.bodies[i].v[0] = a; s.bodies[i].v[1] = b; s.bodies[i].v[2] = c; })
        .def("body_positions", [](const ShellSolver& s) {
            std::vector<double> o(3 * s.bodies.size());
            for (size_t i = 0; i < s.bodies.size(); ++i) for (int k = 0; k < 3; ++k) o[3 * i + k] = s.bodies[i].p[k];
            return owned_copy(o, {s.bodies.size(), 3});
        })
        .def("body_impulse", [](const ShellSolver& s) { return owned_copy(s.body_impulse, {s.bodies.size(), 3}); })
        .def("body_moment_impulse", [](const ShellSolver& s) { return owned_copy(s.body_moment_impulse, {s.bodies.size(), 3}); })
        .def("reset_body_impulse", [](ShellSolver& s) {
            std::fill(s.body_impulse.begin(), s.body_impulse.end(), 0.0);
            std::fill(s.body_moment_impulse.begin(), s.body_moment_impulse.end(), 0.0);
        })
        .def("step", [](ShellSolver& s, int n, double dt, double load) { s.step(n, dt, load); }, "n"_a, "dt"_a, "load"_a = 1.0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("x", [](ShellSolver& s) { return view(s.x.data(), {(size_t)s.N, 3}); }, nb::rv_policy::reference_internal)
        .def("v", [](ShellSolver& s) { return view(s.v.data(), {(size_t)s.N, 3}); }, nb::rv_policy::reference_internal)
        .def("w", [](ShellSolver& s) { return view(s.w.data(), {(size_t)s.N, 3}); }, nb::rv_policy::reference_internal)
        .def("sig", [](ShellSolver& s) { return view(s.sig.data(), {(size_t)s.E, (size_t)s.prm.nip, 3}); }, nb::rv_policy::reference_internal)
        .def("ep", [](ShellSolver& s) { return view(s.ep.data(), {(size_t)s.E, (size_t)s.prm.nip}); }, nb::rv_policy::reference_internal)
        .def("energy_accumulators", [](const ShellSolver& s) { return std::vector<double>(s.eng, s.eng + 8); })
        .def("kinetic", [](const ShellSolver& s) { return std::make_tuple(s.kinetic_trans(), s.kinetic_rot()); })
        .def_prop_ro("contact_potential", [](const ShellSolver& s) { return s.ctc_pot; })
        .def_prop_ro("n_pairs", [](const ShellSolver& s) { return s.n_pairs; })
        .def_prop_ro("steps", [](const ShellSolver& s) { return s.steps; })
        .def("plane_force", [](const ShellSolver& s) { return owned_copy(s.plane_force, {s.planes.size(), 3}); })
        .def("plane_impulse", [](const ShellSolver& s) { return owned_copy(s.plane_impulse, {s.planes.size(), 3}); })
        .def("plane_positions", [](const ShellSolver& s) {
            std::vector<double> o(3 * s.planes.size());
            for (size_t i = 0; i < s.planes.size(); ++i) for (int k = 0; k < 3; ++k) o[3 * i + k] = s.planes[i].p[k];
            return owned_copy(o, {s.planes.size(), 3});
        })
        .def("set_plane_velocity", [](ShellSolver& s, int i, double a, double b, double c) { s.planes[i].v[0] = a; s.planes[i].v[1] = b; s.planes[i].v[2] = c; })
        .def("reset_plane_impulse", [](ShellSolver& s) { std::fill(s.plane_impulse.begin(), s.plane_impulse.end(), 0.0); });

    // ------------------------------------------------------------------------------------- MPM
    nb::class_<MPMSolver>(m, "MPMSolver")
        .def(
            "__init__",
            [](MPMSolver* self, std::tuple<double, double, double> lo, std::tuple<double, double, double> hi, double dx,
               std::tuple<double, double, double> g) { new (self) MPMSolver(to_v3(lo), to_v3(hi), dx, to_v3(g)); },
            "lo"_a, "hi"_a, "dx"_a, "gravity"_a)
        .def(
            "add_material",
            [](MPMSolver& s, int model, double E, double nu, double density, double friction_deg, double cohesion, bool hardening,
               double h0, double h1, double h2, double h3, bool volume_correction, int dp_fit) {
                MPMMaterial mm;
                mm.model = model;
                mm.E = E;
                mm.nu = nu;
                mm.density = density;
                mm.friction_deg = friction_deg;
                mm.cohesion = cohesion;
                mm.hardening = hardening;
                mm.h0 = h0;
                mm.h1 = h1;
                mm.h2 = h2;
                mm.h3 = h3;
                mm.volume_correction = volume_correction;
                mm.dp_fit = dp_fit;
                return s.add_material(mm);
            },
            "model"_a, "E"_a, "nu"_a, "density"_a, "friction_deg"_a, "cohesion"_a, "hardening"_a, "h0"_a, "h1"_a, "h2"_a, "h3"_a,
            "volume_correction"_a, "dp_fit"_a = 0)
        .def(
            "add_particles",
            [](MPMSolver& s, carray<float> x, nb::object v, carray<float> vol, int mat) {
                if (x.ndim() != 2 || x.shape(1) != 3) throw std::invalid_argument("x must be (n, 3) float32");
                size_t n = x.shape(0);
                if (vol.ndim() != 1 || vol.shape(0) != n) throw std::invalid_argument("vol must be (n,) float32");
                const float* vp = nullptr;
                carray<float> va;
                if (!v.is_none()) {
                    va = nb::cast<carray<float>>(v);
                    if (va.ndim() != 2 || va.shape(0) != n || va.shape(1) != 3) throw std::invalid_argument("v must be (n, 3) float32");
                    vp = va.data();
                }
                s.add_particles((int)n, x.data(), vp, vol.data(), mat);
            },
            "x"_a, "v"_a.none(), "vol"_a, "mat"_a)
        .def(
            "set_colliders",
            [](MPMSolver& s, carray<double> c, carray<double> R, carray<double> h, carray<double> v, carray<double> w,
               carray<double> friction, carray<int32_t> type, carray<double> padding) {
                size_t K = check_box_arrays(c, R, h, v, w);
                check_rows("friction", friction.size(), K);
                check_rows("type", type.size(), K);
                check_rows("padding", padding.size(), K);
                s.set_colliders(boxes_from_raw(K, c.data(), R.data(), h.data(), v.data(), w.data(), friction.data(), type.data(),
                                               padding.data()));
            },
            "centers"_a, "rotations"_a, "half_extents"_a, "velocity"_a, "omega"_a, "friction"_a, "type"_a, "padding"_a)
        .def("collider_state", [](const MPMSolver& s) { return box_state(s.colliders); })
        .def("set_wall", &MPMSolver::set_wall, "face"_a, "type"_a, "friction"_a)
        .def("set_gravity", [](MPMSolver& s, std::tuple<double, double, double> g) { s.set_gravity(to_v3(g)); })
        .def("suggest_dt", &MPMSolver::suggest_dt, "cfl"_a)
        .def("step", &MPMSolver::step, "dt"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("advance", &MPMSolver::advance, "T"_a, "cfl"_a, "max_dt"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("reset_force_accumulators", &MPMSolver::reset_force_accumulators)
        .def_prop_ro("num_particles", [](const MPMSolver& s) { return s.num_particles(); })
        .def_prop_ro("time", [](const MPMSolver& s) { return s.time; })
        .def_prop_ro("steps", [](const MPMSolver& s) { return s.steps; })
        .def_prop_ro("acc_time", [](const MPMSolver& s) { return s.acc_time; })
        .def_prop_ro("dx", [](const MPMSolver& s) { return s.dx; })
        .def_prop_ro("grid_shape", [](const MPMSolver& s) { return std::make_tuple(s.nx, s.ny, s.nz); })
        .def_prop_ro("origin", [](const MPMSolver& s) { return from_v3(s.origin); })
        .def_prop_ro("lo", [](const MPMSolver& s) { return from_v3(s.lo); })
        .def_prop_ro("hi", [](const MPMSolver& s) { return from_v3(s.hi); })
        .def_prop_ro("vmax", [](const MPMSolver& s) { return s.vmax_particles; })
        .def_prop_ro("timings", [](const MPMSolver& s) { return std::make_tuple(s.t_bin, s.t_p2g, s.t_grid, s.t_g2p); })
        .def("wave_speed", [](const MPMSolver& s, int mat) { return s.materials.at(mat).wave_speed; })
        .def("alpha", [](const MPMSolver& s, int mat) { return s.materials.at(mat).alpha; })
        // zero-copy particle views
        .def("x", [](MPMSolver& s) { return view(s.x.data(), {s.num_particles(), 3}); }, nb::rv_policy::reference_internal)
        .def("v", [](MPMSolver& s) { return view(s.v.data(), {s.num_particles(), 3}); }, nb::rv_policy::reference_internal)
        .def("C", [](MPMSolver& s) { return view(s.C.data(), {s.num_particles(), 3, 3}); }, nb::rv_policy::reference_internal)
        .def("F", [](MPMSolver& s) { return view(s.F.data(), {s.num_particles(), 3, 3}); }, nb::rv_policy::reference_internal)
        .def("tau", [](MPMSolver& s) { return view(s.tau.data(), {s.num_particles(), 6}); }, nb::rv_policy::reference_internal)
        .def("vc", [](MPMSolver& s) { return view(s.vc.data(), {s.num_particles()}); }, nb::rv_policy::reference_internal)
        .def("q", [](MPMSolver& s) { return view(s.q.data(), {s.num_particles()}); }, nb::rv_policy::reference_internal)
        .def("mass", [](MPMSolver& s) { return view(s.m.data(), {s.num_particles()}); }, nb::rv_policy::reference_internal)
        .def("vol0", [](MPMSolver& s) { return view(s.vol0.data(), {s.num_particles()}); }, nb::rv_policy::reference_internal)
        .def("mat", [](MPMSolver& s) { return view(s.mat.data(), {s.num_particles()}); }, nb::rv_policy::reference_internal)
        .def("grid", [](MPMSolver& s) { return view(s.grid.data(), {(size_t)s.nz, (size_t)s.ny, (size_t)s.nx, 4}); },
             nb::rv_policy::reference_internal)
        // forces (copies)
        .def("collider_force_last", [](const MPMSolver& s) { return owned_copy(s.col_force_last, {s.colliders.size(), 3}); })
        .def("collider_torque_last", [](const MPMSolver& s) { return owned_copy(s.col_torque_last, {s.colliders.size(), 3}); })
        .def("collider_impulse", [](const MPMSolver& s) { return owned_copy(s.col_impulse, {s.colliders.size(), 3}); })
        .def("collider_angular_impulse", [](const MPMSolver& s) { return owned_copy(s.col_ang_impulse, {s.colliders.size(), 3}); })
        .def("wall_force_last", [](const MPMSolver& s) { return from_v3(V3{s.wall_force_last[0], s.wall_force_last[1], s.wall_force_last[2]}); })
        .def("wall_impulse", [](const MPMSolver& s) { return from_v3(V3{s.wall_impulse[0], s.wall_impulse[1], s.wall_impulse[2]}); });

    // ------------------------------------------------------------------------------------- LBM
    nb::class_<LBMSolver>(m, "LBMSolver")
        .def(
            "__init__",
            [](LBMSolver* self, int nx, int ny, int nz, std::tuple<double, double, double> lo, double dx, double dt, double rho) {
                new (self) LBMSolver(nx, ny, nz, to_v3(lo), dx, dt, rho);
            },
            "nx"_a, "ny"_a, "nz"_a, "lo"_a, "dx"_a, "dt"_a, "rho_phys"_a)
        .def_rw("tau0", &LBMSolver::tau0)
        .def_rw("smagorinsky", &LBMSolver::smagorinsky)
        .def_rw("collision", &LBMSolver::collision)
        .def_rw("trt_lambda", &LBMSolver::trt_lambda)
        .def_rw("free_surface", &LBMSolver::free_surface)
        .def_rw("u_clamp", &LBMSolver::u_clamp)
        .def_rw("pool_relax", &LBMSolver::pool_relax)
        .def_rw("interface_force_by_mass", &LBMSolver::interface_force_by_mass)
        .def_rw("refine", &LBMSolver::refine)
        .def_rw("refine_margin", &LBMSolver::refine_margin)
        .def_rw("refine_linear", &LBMSolver::refine_linear)
        .def_rw("refine_tau_floor", &LBMSolver::refine_tau_floor)
        .def("coarse_cells", &LBMSolver::coarse_cells)
        .def_rw("surface_hydrostatic", &LBMSolver::surface_hydrostatic)
        .def_prop_rw(
            "g_lat", [](const LBMSolver& s) { return from_v3(s.g_lat); },
            [](LBMSolver& s, std::tuple<double, double, double> g) { s.g_lat = to_v3(g); })
        .def_prop_rw(
            "periodic", [](const LBMSolver& s) { return std::make_tuple(s.periodic[0], s.periodic[1], s.periodic[2]); },
            [](LBMSolver& s, std::tuple<bool, bool, bool> p) {
                s.periodic = {std::get<0>(p), std::get<1>(p), std::get<2>(p)};
            })
        .def(
            "initialize",
            [](LBMSolver& s, carray<float> phi, nb::object solid, nb::object rho, nb::object u) {
                size_t n = (size_t)s.nx * s.ny * s.nz;
                if (phi.size() != n) throw std::invalid_argument("phi must have nz*ny*nx entries");
                carray<uint8_t> sa;
                carray<float> ra, ua;
                const uint8_t* sp = nullptr;
                const float *rp = nullptr, *up = nullptr;
                if (!solid.is_none()) {
                    sa = nb::cast<carray<uint8_t>>(solid);
                    if (sa.size() != n) throw std::invalid_argument("solid must have nz*ny*nx entries");
                    sp = sa.data();
                }
                if (!rho.is_none()) {
                    ra = nb::cast<carray<float>>(rho);
                    if (ra.size() != n) throw std::invalid_argument("rho must have nz*ny*nx entries");
                    rp = ra.data();
                }
                if (!u.is_none()) {
                    ua = nb::cast<carray<float>>(u);
                    if (ua.size() != 3 * n) throw std::invalid_argument("u must have nz*ny*nx*3 entries");
                    up = ua.data();
                }
                s.initialize(phi.data(), sp, rp, up);
            },
            "phi"_a, "solid"_a.none(), "rho"_a.none(), "u"_a.none())
        .def(
            "set_ports",
            [](LBMSolver& s, carray<int16_t> ids, carray<double> vel) {
                if (ids.size() != s.N) throw std::invalid_argument("ids must have (nz+2)*(ny+2)*(nx+2) entries");
                if (vel.size() % 3 != 0) throw std::invalid_argument("vel must have 3 entries per port");
                std::vector<V3> v;
                for (size_t k = 0; k < vel.size() / 3; ++k) v.push_back(V3{vel.data()[3 * k], vel.data()[3 * k + 1], vel.data()[3 * k + 2]});
                s.set_ports(ids.data(), v);
            },
            "ids"_a, "vel"_a)
        .def(
            "set_port_velocity",
            [](LBMSolver& s, carray<double> vel) {
                std::vector<V3> v;
                for (size_t k = 0; k < vel.size() / 3; ++k) v.push_back(V3{vel.data()[3 * k], vel.data()[3 * k + 1], vel.data()[3 * k + 2]});
                s.set_port_velocity(v);
            },
            "vel"_a)
        .def_prop_ro("port_mass", [](const LBMSolver& s) { return s.port_mass; })
        .def(
            "set_obstacles",
            [](LBMSolver& s, carray<double> c, carray<double> R, carray<double> h, carray<double> v, carray<double> w) {
                size_t K = check_box_arrays(c, R, h, v, w);
                s.set_obstacles(boxes_from_raw(K, c.data(), R.data(), h.data(), v.data(), w.data(), nullptr, nullptr, nullptr));
            },
            "centers"_a, "rotations"_a, "half_extents"_a, "velocity"_a, "omega"_a)
        .def("obstacle_state", [](const LBMSolver& s) { return box_state(s.obstacles); })
        .def(
            "step",
            [](LBMSolver& s, int n) {
                for (int i = 0; i < n; ++i) s.step();
            },
            "n"_a = 1, nb::call_guard<nb::gil_scoped_release>())
        .def("reset_force_accumulators", &LBMSolver::reset_force_accumulators)
        .def("refresh_periodic", &LBMSolver::refresh_periodic)
        .def("total_mass", &LBMSolver::total_mass)
        .def_prop_ro("shape", [](const LBMSolver& s) { return std::make_tuple(s.nx, s.ny, s.nz); })
        .def_prop_ro("dx", [](const LBMSolver& s) { return s.dx; })
        .def_prop_ro("dt", [](const LBMSolver& s) { return s.dt; })
        .def_prop_ro("rho_phys", [](const LBMSolver& s) { return s.rho_phys; })
        .def_prop_ro("lo", [](const LBMSolver& s) { return from_v3(s.lo); })
        .def_prop_ro("steps", [](const LBMSolver& s) { return s.steps; })
        .def_prop_ro("acc_time", [](const LBMSolver& s) { return s.acc_time; })
        .def_prop_ro("mass_lost", [](const LBMSolver& s) { return s.mass_lost; })
        .def_prop_ro("mass_obstacles", [](const LBMSolver& s) { return s.mass_obstacles; })
        .def_prop_ro("mass_injected", [](const LBMSolver& s) { return s.mass_injected; })
        .def_prop_ro("mass_pool", [](const LBMSolver& s) { return s.mass_pool; })
        .def_prop_ro("mass_spread", [](const LBMSolver& s) { return s.mass_spread; })
        .def_prop_ro("mass_dropped", [](const LBMSolver& s) { return s.mass_dropped; })
        .def_prop_ro("num_drops", [](const LBMSolver& s) { return s.drops.size(); })
        .def(
            "drops",
            [](const LBMSolver& s) {
                // (D, 7): position [m], velocity [m/s], mass [lattice units] of the droplet particles
                std::vector<double> out(7 * s.drops.size());
                const double vs = s.dx / s.dt;
                for (size_t q = 0; q < s.drops.size(); ++q) {
                    const auto& d = s.drops[q];
                    double* o = out.data() + 7 * q;
                    o[0] = s.lo.x + (d.x.x - 0.5) * s.dx;
                    o[1] = s.lo.y + (d.x.y - 0.5) * s.dx;
                    o[2] = s.lo.z + (d.x.z - 0.5) * s.dx;
                    o[3] = d.v.x * vs;
                    o[4] = d.v.y * vs;
                    o[5] = d.v.z * vs;
                    o[6] = d.m;
                }
                return owned_copy(out, {s.drops.size(), 7});
            })
        .def_prop_ro("clamped", [](const LBMSolver& s) { return s.clamped; })
        .def_prop_ro("timings", [](const LBMSolver& s) { return std::make_tuple(s.t_obstacles, s.t_collide, s.t_surface); })
        // zero-copy views of the padded lattice (NZ, NY, NX), ghost / wall layer included
        .def("flags", [](LBMSolver& s) { return view(s.flags.data(), {(size_t)s.NZ, (size_t)s.NY, (size_t)s.NX}); },
             nb::rv_policy::reference_internal)
        .def("phi", [](LBMSolver& s) { return view(s.phi.data(), {(size_t)s.NZ, (size_t)s.NY, (size_t)s.NX}); },
             nb::rv_policy::reference_internal)
        .def("mass", [](LBMSolver& s) { return view(s.mass.data(), {(size_t)s.NZ, (size_t)s.NY, (size_t)s.NX}); },
             nb::rv_policy::reference_internal)
        .def("rho", [](LBMSolver& s) { return view(s.rho.data(), {(size_t)s.NZ, (size_t)s.NY, (size_t)s.NX}); },
             nb::rv_policy::reference_internal)
        .def("u", [](LBMSolver& s) { return view(s.u.data(), {3, (size_t)s.NZ, (size_t)s.NY, (size_t)s.NX}); },
             nb::rv_policy::reference_internal)
        .def("f", [](LBMSolver& s) { return view(s.f[s.cur].data(), {19, (size_t)s.NZ, (size_t)s.NY, (size_t)s.NX}); },
             nb::rv_policy::reference_internal)
        .def("obstacle_id", [](LBMSolver& s) { return view(s.obst.data(), {(size_t)s.NZ, (size_t)s.NY, (size_t)s.NX}); },
             nb::rv_policy::reference_internal)
        .def("force_last", [](const LBMSolver& s) { return owned_copy(s.force_last, {s.obstacles.size() + 1, 3}); })
        .def("torque_last", [](const LBMSolver& s) { return owned_copy(s.torque_last, {s.obstacles.size() + 1, 3}); })
        .def("impulse", [](const LBMSolver& s) { return owned_copy(s.impulse, {s.obstacles.size() + 1, 3}); })
        .def("angular_impulse", [](const LBMSolver& s) { return owned_copy(s.ang_impulse, {s.obstacles.size() + 1, 3}); });
}
