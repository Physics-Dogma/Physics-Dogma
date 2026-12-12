"""Build the penalty contact variant against the paper's native FEM sources."""
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BUILD = ROOT / "build" / "cloth_penalty_contact"
SOURCE = BUILD / "source" / "cloth_mj"

def replace(text, before, after, expected=1):
    if text.count(before) != expected:
        raise RuntimeError(f"Native adapter source mismatch for {before!r}")
    return text.replace(before, after)

def main():
    shutil.copytree(ROOT / "cpp/cloth_mj", SOURCE, dirs_exist_ok=True)
    fem = SOURCE.parent / "fem"
    if not fem.exists():
        fem.symlink_to(ROOT / "cpp/fem",target_is_directory=True)
    src = SOURCE / "src"
    for name in ("penalty_step.inc","penalty_forces.inc","penalty_commit.inc","penalty_checkpoint.inc","penalty_model.hpp"):
        shutil.copyfile(HERE/name,src/name)
    header = (src/"mj.hpp").read_text()
    header = replace(header,"#include <array>",'#include "penalty_model.hpp"\n#include <array>')
    header = replace(header,"    int geom;                    // -1: self-contact","    int feature=0;\n    int geom;                    // -1: self-contact")
    header = replace(header,"    double cost = 0.0, gradient = 0.0;","    double force_error=0.;\n    double cost = 0.0, gradient = 0.0;")
    header = replace(header,"    Options opt;", "    VecX archive_springs() const;\n    void restore_springs(const double* records,size_t count);\n    Options opt;")
    header = replace(header,"private:","""private:
    StepInfo penalty_inner(double h,const ArmInput* arm);
    void prepare_penalty_points();
    std::vector<double> rest_area, vertex_area, penalty_limits;
    std::map<PenaltyID,PenaltyHistory> penalty_history, penalty_candidate;
    std::vector<PenaltyPoint> penalty_points;
    double penalty_residual=0.;
""")
    (src/"mj.hpp").write_text(header)
    code = (src/"mj.cpp").read_text()
    code = replace(code,"    L2_.resize(3 * T);","""    rest_area.resize(T);
    vertex_area.assign(n,0.);
    for(int t=0;t<T;++t){
        const auto& tri=tris_[t];
        rest_area[t]=0.5*(X[tri[1]]-X[tri[0]]).cross(X[tri[2]]-X[tri[0]]).norm();
        for(int i:tri)vertex_area[i]+=rest_area[t]/3.;
    }
    L2_.resize(3 * T);""")
    code = replace(code,"struct Pre { double dist; Vec3 pos, nrm; };","struct Pre { double dist; Vec3 pos, nrm; int feature=0; };")
    code = replace(code,"                     double rt) {\n    Vec3 w = tri_weights","                     double rt, int feature=0) {\n    Vec3 w = tri_weights")
    code = replace(code,"s + nrm * (rs + dist / 2), nrm});","s + nrm * (rs + dist / 2), nrm, feature});")
    code = replace(code,"T[i] - n * (rt + dist * 0.5), n});","T[i] - n * (rt + dist * 0.5), n, i});",2)
    code = replace(code,"vec + pos, 0.0, T[0], T[1], T[2], rt);","vec + pos, 0.0, T[0], T[1], T[2], rt, i+3);")
    for end,feature in (("p1",3),("p2",4)):
        code=replace(code,f"{end}, radius, T[0], T[1], T[2], rt);",f"{end}, radius, T[0], T[1], T[2], rt, {feature});")
    code = replace(code,"vec * (radius - rt)), vec});","vec * (radius - rt)), vec, i});")
    code = replace(code,"fill(c, p.dist, p.pos, p.nrm, e, -1);","fill(c, p.dist, p.pos, p.nrm, e, -1); c.feature=p.feature;")
    code = replace(code,"StepInfo Engine::step(double h, const ArmInput* arm) {",'#include "penalty_step.inc"\n#include "penalty_checkpoint.inc"\nStepInfo Engine::penalty_inner(double h, const ArmInput* arm) {')
    code = replace(code,"    contacts = collide(x);","    contacts = collide(x);\n    prepare_penalty_points();")
    law = code.index("    const int nr = (int)R.size();",code.index("double Engine::constraint_update("))
    end = code.index("// ------------------------------------------------------------------------------------------------ step",law)
    code = code[:law] + '#include "penalty_forces.inc"\n}\n\n' + code[end:]
    code = replace(code,"    info.n_active = nact;",'#include "penalty_commit.inc"\n    info.n_active = nact;')
    begin=code.index("        double dA = (nr == 1 || ell)")
    end=code.index("        for (int j = 0; j < nr; ++j) {\n            Row row;",begin)
    code=code[:begin]+"""        if(!ell) throw std::runtime_error("penalty variant requires 3D elliptic contact rows");
        const auto& point = penalty_points[ic];
"""+code[end:]
    begin=code.index("            double I = imp;")
    end=code.index("            per[ic].push_back(row);",begin)
    code=code[:begin]+"""            const double extension=j==0 ? con.dist-con.incl : row.dir.dot(point.extension);
            row.cid=ic;
            row.aref=-(extension+h*vrow)/(h*h);
            row.D=h*h*(j==0?point.kn:point.kt);
            if(j==0) {row.ell=1;row.mu=fr;row.fr=fr;}
"""+code[end:]
    (src/"mj.cpp").write_text(code)
    bindings = (src/"module.cpp").read_text()
    bindings = replace(bindings,"NB_MODULE(_cloth_mj_native, m)","NB_MODULE(_cloth_penalty_native, m)")
    bindings = replace(bindings,'.def_ro("n_self", &StepInfo::n_self)', '.def_ro("force_error",&StepInfo::force_error).def_ro("n_self", &StepInfo::n_self)')
    bindings = replace(bindings,'.def_rw("threads", &Engine::threads)','''.def("archive_springs", [](const Engine& e) {return np_vec(e.archive_springs());},nb::rv_policy::move)
        .def("restore_springs", [](Engine& e,const CArr& records) {e.restore_springs(records.data(),records.size());})
        .def_rw("threads", &Engine::threads)''')
    (src/"module.cpp").write_text(bindings)
    cmake = (SOURCE/"CMakeLists.txt").read_text().replace("_cloth_mj_native","_cloth_penalty_native")
    cmake = replace(cmake,"NB_STATIC src/mj.cpp","NB_STATIC NB_DOMAIN cloth_penalty src/mj.cpp")
    (SOURCE/"CMakeLists.txt").write_text(cmake)
    subprocess.run(["cmake","-S",str(SOURCE),"-B",str(BUILD/"lib"),f"-DPython_EXECUTABLE={sys.executable}",
                    f"-DCLOTH_MJ_EIGEN_DIR={ROOT}/build/fem_native/_deps/eigen-src","-DCMAKE_BUILD_TYPE=Release"],check=True)
    subprocess.run(["cmake","--build",str(BUILD/"lib"),"--parallel","4"],check=True)
if __name__ == "__main__":
    main()
