// World units are metres, kilograms and seconds.
#include "../../cpp/ssdem/ssdem.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#ifdef SSDEM_CUDA
#include "../../cpp/ssdem/ssdem_cuda.cuh"
using Solver=ssdem::CudaBox;
#else
using Solver=ssdem::Box;
#endif
using namespace ssdem;
int main(int argc,char**argv){
    if(argc<7 || argc>9){std::cerr<<"pour OUTPUT N AXIS_X AXIS_Y AXIS_Z STEPS_PER_FRAME [grid|compact|hcp|fine|small|small_dense] [diameter_mm]\n";return 2;}
    std::filesystem::path out=argv[1];int N=std::stoi(argv[2]),sub=std::stoi(argv[6]);
    const std::string packing=argc>=8?argv[7]:"grid";
    const bool dense=packing=="small_dense", small=dense||packing=="small", fine=small||packing=="fine";
    if(packing!="grid" && packing!="hcp" && packing!="compact" && !fine)throw std::invalid_argument("unknown packing");
    if(N<1||sub<1||(packing=="grid" && N>1960))throw std::invalid_argument("invalid fill or timestep");
    const double w=small?.090:.21;
#ifdef GALTON_BOARD
    const double h=(small && N>3468)?.098:(small?.065:.15);
#else
    const double h=small?.065:.15;
#endif
    Vec center{std::stod(argv[3])-(.135+w/2),std::stod(argv[4]),std::stod(argv[5])};
    const double diameter_mm=argc==9?std::stod(argv[8]):(fine?5.:13.6);
    if(!std::isfinite(diameter_mm)||diameter_mm<3||diameter_mm>13.6||(!fine && diameter_mm!=13.6))throw std::invalid_argument("unsupported grain diameter");
    const double r=diameter_mm/2000,t=.003,dt=.02/sub, pi=std::acos(-1.),m=2000*4*pi*r*r*r/3;
    std::filesystem::create_directories(out);
    std::ofstream bin(out/"positions.f32",std::ios::binary),poses(out/"poses.txt"),report(out/"summary.txt");
    for(auto *s:{&bin,&poses,&report})s->exceptions(std::ios::badbit|std::ios::failbit);
    poses<<std::setprecision(13);
    std::array<Panel,5> panels={Panel{{0,0,-(h+t)/2},{w/2+t,w/2+t,t/2}},
        {{-(w+t)/2,0,0},{t/2,w/2+t,h/2}},{{(w+t)/2,0,0},{t/2,w/2+t,h/2}},
        {{0,-(w+t)/2,0},{w/2,t/2,h/2}},{{0,(w+t)/2,0},{w/2,t/2,h/2}}};
    std::vector<Sphere> grains;std::mt19937 rng(42);std::uniform_real_distribution<double> J(-.00015,.00015);
    if(packing=="grid")for(int i=0;i<N;++i){Vec u{(i%14-6.5)*.0147+J(rng),((i/14)%14-6.5)*.0147+J(rng),
        -h/2+r+.001+(i/196)*.0147+J(rng)};grains.push_back({center+u,{},{},r,m});}
    else if(fine){
        // Center the initial fill on the box floor. Use the original relative lattice clearance.
        const double pitch=2*r*(dense?1.035:(.0147/.0136));
        int nx=small?int(w/pitch):std::min(int(w/pitch),int(std::ceil(std::cbrt(1.5*N))));
        int nz=(N+nx*nx-1)/(nx*nx);
        if((nz-1)*pitch+2*r+.0002>=h)throw std::invalid_argument("fine fill exceeds box height");
        for(int i=0;i<N;++i){
            double jscale=r/.0068;
            Vec u{(i%nx-(nx-1)*.5)*pitch+jscale*J(rng),((i/nx)%nx-(nx-1)*.5)*pitch+jscale*J(rng),
                  -h/2+r+.0002+(i/(nx*nx))*pitch+jscale*J(rng)};
            grains.push_back({center+u,{},{},r,m});
        }
    }
    else if(packing=="compact"){
        if(N>2475)throw std::invalid_argument("compact grid capacity 2475");
        for(int i=0;i<N;++i){Vec u{(i%15-7)*.01395+J(rng),((i/15)%15-7)*.01395+J(rng),
            -h/2+r+.00005+(i/225)*.01362+.02*J(rng)};
            grains.push_back({center+u,{},{},r,m});}
    }
    else {
        // AB-stacked triangular layers. Clearance prevents initial overlaps; no pre-compression.
        const double pitch=.01375,dy=pitch*std::sqrt(3.)/2,dz=pitch*std::sqrt(2./3),margin=.00010;
        for(int k=0;r+margin+k*dz<=h-r-margin;++k)
          for(int j=0;r+margin+j*dy+(k%2)*dy/3<=w-r-margin;++j)
            for(int i=0;;++i){
                double x=r+margin+(i+.5*((j+k)%2))*pitch, y=r+margin+j*dy+(k%2)*dy/3;
                if(x>w-r-margin)break;
                if(int(grains.size())<N)grains.push_back({center+Vec{x-w/2,y-w/2,r+margin+k*dz-h/2},{},{},r,m});
            }
        if(int(grains.size())<N)throw std::invalid_argument("HCP fill capacity "+std::to_string(grains.size()));
    }
    Material mat;mat.kn=m*6e6*(fine?std::pow(.0068/r,2):1.);mat.kt=mat.kn/3;Solver sim(grains,panels,mat);
    auto ramp=[](double x){return std::clamp(x,0.,1.);};
    auto smooth=[](double x){return x*x*(3-2*x);};
    auto pose=[&](double time){double a=ramp((time-.40)/1.60),b=ramp((time-2.40)/1.20);
        double theta=(135*pi/180)*(smooth(a)-smooth(b));
        return Pose{center,std::cos(theta),std::sin(theta),(135*pi/180)*(6*a*(1-a)/1.6-6*b*(1-b)/1.2)};};
    std::array<double,210> block_wall{};
    double elapsed=0,overlap=0,minz=10;int outside=0,landed=0,lost=0;
    for(int fr=0;fr<=210;++fr){
        double time=fr*.02;auto po=pose(time);outside=landed=lost=0;
        for(const auto& g:sim.p){if(!std::isfinite(g.x.length()+g.v.length()))throw std::runtime_error("nonfinite");
            float xyz[]={(float)g.x.x,(float)g.x.y,(float)g.x.z};bin.write((char*)xyz,sizeof(xyz));auto u=po.local(g.x-center);
            outside+=std::abs(u.x)>w/2||std::abs(u.y)>w/2||std::abs(u.z)>h/2;
#ifdef GALTON_BOARD
            landed+=g.x.z>=0 && g.x.z<galton::lip && g.x.x>galton::left && g.x.x<galton::right && g.x.y>galton::front && g.x.y<galton::back;
#else
            landed+=g.x.z<.06 && g.x.x>.055&&g.x.x<.70&&g.x.y>-.38&&g.x.y<.32;
#endif
            lost+=g.x.x<.055-r||g.x.x>.70+r||g.x.y<-.38-r||g.x.y>.32+r;
            minz=std::min(minz,g.x.z);}
        poses<<time<<' '<<std::atan2(po.sn,po.cs)<<' '<<outside<<'\n';if(fr==210)break;
        auto tic=std::chrono::steady_clock::now();
        for(int j=0;j<sub;j++){sim.step(dt,pose(time+j*dt));overlap=std::max(overlap,sim.max_overlap);}
#ifdef SSDEM_CUDA
        sim.sync(); // finish every timed block before stopping the wall clock
#endif
        block_wall[fr]=std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count(); elapsed+=block_wall[fr];
#ifdef SSDEM_CUDA
        sim.snapshot(); overlap=std::max(overlap,sim.max_overlap);
#endif
    }
    std::ofstream timings(out/"block_timing.csv"); timings<<"begin_s,end_s,wall_s\n"<<std::setprecision(12);
    for(int i=0;i<210;++i)timings<<i*.02<<","<<(i+1)*.02<<","<<block_wall[i]<<"\n";
    report<<std::setprecision(12)<<"particles "<<N<<"\ndt_s "<<dt<<"\nsimulated_s 4.2\nwall_physics_s "<<elapsed
        <<"\nrtf "<<4.2/elapsed<<"\nmax_overlap_m "<<overlap<<"\nmin_center_z "<<minz<<"\nfinal_outside "<<outside
        <<"\nlanded "<<landed<<"\nlost "<<lost<<"\nradius "<<r<<"\nbox_width_m "<<w<<"\nbox_height_m "<<h<<"\n";
    std::cout<<N<<" grains, RTF "<<4.2/elapsed<<", landed "<<landed<<", outside "<<outside<<", lost "<<lost<<", overlap/diameter "<<overlap/(2*r)<<std::endl;
    return !(outside>=.95*N&&landed>=.95*N&&lost==0&&minz>0&&overlap<.10*2*r);
}
