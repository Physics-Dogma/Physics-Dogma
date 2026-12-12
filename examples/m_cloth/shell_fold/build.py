"""Build an isolated variant of the paper's native contact solver. Do not install over the paper engine."""
from pathlib import Path
import sys,shutil,subprocess,site
D=Path(__file__).resolve().parent; R=D.parents[2]
B=R/'build'/'cloth_fd_fold'; S=B/'source'/'cloth_mj'
S.mkdir(parents=True,exist_ok=True)
shutil.copytree(R/'cpp'/'cloth_mj',S,dirs_exist_ok=True)
fem=S.parent/'fem'
if not fem.exists(): fem.symlink_to(R/'cpp/fem',target_is_directory=True)
shutil.copy(D/'device_factor.hpp',S/'src')
paths=[Path(p) for p in sys.path if p]
def lookup(name):return next(p/name for p in paths if (p/name).exists())
cu=lookup('nvidia/cu13/include/cuda_runtime.h').parent
dss=lookup('nvidia/cu13/include/cudss.h').parent
crt=lookup('triton/backends/nvidia/include/crt/host_defines.h').parents[1]
ld=lookup('nvidia/cu13/lib/libcudss.so.0'); rt=lookup('nvidia/cu13/lib/libcudart.so.13')
with (S/'CMakeLists.txt').open('a') as f:f.write(f'\ntarget_include_directories(_cloth_mj_native PRIVATE "{dss}" "{cu}" "{crt}")\ntarget_link_libraries(_cloth_mj_native PRIVATE "{ld}" "{rt}")\n')
def sub(file,a,b):
 p=S/'src'/file;s=p.read_text();assert s.count(a)==1,a;p.write_text(s.replace(a,b))
sub('mj.hpp','#include <array>','#include "device_factor.hpp"\n#include <array>')
sub('mj.hpp','    Options opt;', '''    DeviceFactor gpu;
    std::vector<int> fd_row, fd_col, fd_rank;
    std::vector<double> fd_force,fd_K;
    void fd_pattern(std::vector<int> row,std::vector<int> col){
        if (!fd_row.empty() || row.empty() || row.size()!=col.size()) throw std::runtime_error("bad FD graph");
        fd_row=row; fd_col=col;
        for(size_t k=0;k<row.size();++k) rows_.at(col[k]).push_back(row[k]);
        for(auto& r:rows_) {std::sort(r.begin(),r.end());r.erase(std::unique(r.begin(),r.end()),r.end());}
        base_rows_=rows_;base_blocks_=0;for(auto& r:rows_)base_blocks_+=r.size();dirty_=true;
    }
    Options opt;''')
sub('module.cpp','        .def_rw("threads", &Engine::threads)','''        .def("fd_pattern",[](Engine& e,const CInt& i,const CInt& j){e.fd_pattern({i.data(),i.data()+i.size()},{j.data(),j.data()+j.size()});})
        .def("fd_values",[](Engine& e,const CArr& f,const CArr& k){
            if(f.size()!=3*size_t(e.n)||k.size()!=9*e.fd_row.size())throw std::runtime_error("bad FD values");
            e.fd_force.assign(f.data(),f.data()+f.size());e.fd_K.assign(k.data(),k.data()+k.size());})
        .def_rw("threads", &Engine::threads)''')
sub('mj.cpp','    llt_.analyze(H_, 3);','''    if(!fd_row.empty()){
        gpu.reset(); fd_rank.resize(fd_row.size());
        for(size_t k=0;k<fd_row.size();++k)fd_rank[k]=rank_.at((long long)fd_row[k]*n+fd_col[k]);
    }else llt_.analyze(H_, 3);''')
# Replace only FEM's per-triangle elastic contributions. Physical external forces, air drag and bending remain native.
sub('mj.cpp','        Vec3 ev[3];\n        double s[3], ten[3];','        if(fd_row.empty()){\n        Vec3 ev[3];\n        double s[3], ten[3];')
sub('mj.cpp','        if (opt.drag) {\n            Vec3 nn','        }\n        if (opt.drag) {\n            Vec3 nn')
sub('mj.cpp','    // forces and K v','    // forces and K v')
sub('mj.cpp','    VecX F = VecX::Zero(3 * n), KV = VecX::Zero(3 * n);\n    for', '''    VecX F = VecX::Zero(3 * n), KV = VecX::Zero(3 * n);
    if(!fd_row.empty()){
        if(fd_force.size()!=size_t(3*n))throw std::runtime_error("missing FD step");
        F=Eigen::Map<const VecX>(fd_force.data(),3*n);
        for(size_t k=0;k<fd_row.size();++k){
            int i=fd_row[k],j=fd_col[k],rk=fd_rank[k];
            Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>> K(fd_K.data()+9*k);
            KV.segment<3>(3*i)+=K*v[j];
            if(free_[i]&&free_[j])for(int a=0;a<3;a++)for(int b=0;b<3;b++)HBLK(base,j,rk,a,b)+=h*h*K(a,b);
        }
    }else for''')
sub('mj.cpp','                for (int r = 0; r < 3; ++r)\n                    for (int c = 0; c < 3; ++c) HBLK(base, j, rk, r, c) += h2 * Hb','                if(fd_row.empty()) for (int r = 0; r < 3; ++r)\n                    for (int c = 0; c < 3; ++c) HBLK(base, j, rk, r, c) += h2 * Hb')
sub('mj.cpp','        if (!L.factorize(H_))','        if(!fd_row.empty())gpu.factor(H_.rows(),H_.nonZeros(),H_.outerIndexPtr(),H_.innerIndexPtr(),H_.valuePtr());\n        else if (!L.factorize(H_))')
sub('mj.cpp','        split_ = !F->is_ldl();','        split_ = fd_row.empty() && !F->is_ldl();')
sub('mj.cpp','split_ = !llt_.is_ldl();','split_ = fd_row.empty() && !llt_.is_ldl();')
sub('mj.cpp','            F->solve_inplace(Y.data(), na);','            if(!fd_row.empty()){if(!Hca.isZero(0))gpu.solve(Y.data(),na);} else F->solve_inplace(Y.data(), na);')
sub('mj.cpp','            F->solve_inplace(pc.data(), 1);','            if(!fd_row.empty())gpu.solve(pc.data(),1);else F->solve_inplace(pc.data(), 1);')
subprocess.run(['cmake','-S',str(S),'-B',str(B/'lib'),f'-DPython_EXECUTABLE={sys.executable}',f'-DCLOTH_MJ_EIGEN_DIR={R}/build/fem_native/_deps/eigen-src','-DCMAKE_BUILD_TYPE=Release'],check=True)
subprocess.run(['cmake','--build',str(B/'lib'),'-j6'],check=True)
