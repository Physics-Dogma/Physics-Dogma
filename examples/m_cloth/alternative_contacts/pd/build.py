"""Build an isolated nanobind module using the paper engine's geometry and contact rows."""
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BUILD = ROOT / 'build/cloth_pd_contact'
SOURCE = BUILD / 'source/cloth_mj'

def replace_once(path, old, new):
    data = path.read_text()
    if data.count(old) != 1:
        raise RuntimeError(f'Cannot apply PD adapter to {path.name} at {old}')
    path.write_text(data.replace(old, new))

def build():
    shutil.copytree(ROOT/'cpp/cloth_mj',SOURCE,dirs_exist_ok=True)
    fem = SOURCE.parent/'fem'
    if not fem.exists():
        fem.symlink_to(ROOT/'cpp/fem',target_is_directory=True)
    for name in ('pd_state.hpp','pd_step.cpp','pd_correction.inc'):
        shutil.copy2(HERE/name,SOURCE/'src'/name)
    header=SOURCE/'src/mj.hpp'
    replace_once(header,'namespace mjc {','#include "pd_state.hpp"\n\nnamespace mjc {')
    replace_once(header,'    StepInfo step(double h, const ArmInput* arm);','''    StepInfo step(double h, const ArmInput* arm);
    void configure_pd(const std::vector<double>& basis,double h,double warp,double weft,double shear);
    PDState pd;
    StepInfo pd_step(double h,const ArmInput* arm);
''')
    module=SOURCE/'src/module.cpp'
    replace_once(module,'NB_MODULE(_cloth_mj_native, m)','NB_MODULE(_rsim_cloth_pd, m)')
    replace_once(module,'        .def_rw("threads", &Engine::threads)','''        .def("configure_pd", [](Engine& e, const CArr& basis, double dt, double warp, double weft, double shear){
            e.configure_pd(flat(basis),dt,warp,weft,shear);
        })
        .def("pd_limits", [](Engine& e,int outer,int inner,double pos,double force){
            if(outer<1||inner<1||pos<=0||force<=0)throw std::invalid_argument("invalid PD convergence settings");
            e.pd.outer_limit=outer;e.pd.inner_limit=inner;e.pd.position_tol=pos;e.pd.impulse_force_tol=force;
        })
        .def("checkpoint_pd_history", [](const Engine& e){
            std::vector<int> keys;
            std::vector<double> world;
            keys.reserve(5*e.pd.old_impulses.size());
            world.reserve(3*e.pd.old_impulses.size());
            for(const auto& item : e.pd.old_impulses){
                keys.insert(keys.end(),item.first.begin(),item.first.end());
                world.insert(world.end(),item.second.data(),item.second.data()+3);
            }
            return nb::make_tuple(keys,world,e.pd.lipschitz);
        })
        .def("restore_pd_history", [](Engine& e,const CInt& keys,const CArr& world,double lipschitz){
            if(keys.ndim()!=2 || keys.shape(1)!=5 || world.ndim()!=2 ||
               world.shape(1)!=3 || world.shape(0)!=keys.shape(0) ||
               !(lipschitz>0) || !std::isfinite(lipschitz))
                throw std::invalid_argument("invalid PD impulse cache or Lipschitz estimate");
            decltype(e.pd.old_impulses) restored;
            for(size_t i=0;i<keys.shape(0);++i){
                PDState::Key key;
                std::copy_n(keys.data()+5*i,5,key.begin());
                const Vec3 impulse=Eigen::Map<const Vec3>(world.data()+3*i);
                if(!impulse.allFinite() || !restored.emplace(key,impulse).second)
                    throw std::invalid_argument("invalid or duplicate contact impulse");
            }
            e.pd.old_impulses.swap(restored);
            e.pd.lipschitz=lipschitz;
        })
        .def("pd_residuals", [](const Engine& e){
            return nb::make_tuple(e.pd.last_position_change,e.pd.last_force_residual,e.pd.last_contact_iterations);
        })
        .def_rw("threads", &Engine::threads)''')
    replace_once(module,'return e.step(h, nullptr);','return e.pd_step(h, nullptr);')
    replace_once(module,'return e.step(h, &a);','return e.pd_step(h, &a);')
    cmake = SOURCE/'CMakeLists.txt'
    cmake.write_text(cmake.read_text().replace('_cloth_mj_native','_rsim_cloth_pd').replace('NB_STATIC src/mj.cpp','NB_STATIC NB_DOMAIN rsim_pd src/pd_step.cpp src/mj.cpp'))
    subprocess.run(['cmake','-S',str(SOURCE),'-B',str(BUILD/'lib'),f'-DPython_EXECUTABLE={sys.executable}',f'-DCLOTH_MJ_EIGEN_DIR={ROOT}/build/fem_native/_deps/eigen-src','-DCMAKE_BUILD_TYPE=Release'],check=True)
    subprocess.run(['cmake','--build',str(BUILD/'lib'),'-j3'],check=True)

if __name__=='__main__':
    build()
