#include "../../cpp/ssdem/ssdem_cuda.cuh"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <chrono>
#include <random>
#include <iomanip>
using namespace ssdem;
int main(int argc,char**argv){
 if(argc<3)return 2;
 std::filesystem::path out=argv[1];int sub=std::stoi(argv[2]);if(sub<1)return 2;
 std::filesystem::create_directories(out);
 const int N=argc>3?std::stoi(argv[3]):3468;if(N<1||N>5000)return 2;const double r=.0012, pitch=2.08*r,m=2500*4*acos(-1.)*r*r*r/3,dt=.02/sub;
 std::vector<Sphere> grains;std::mt19937 gen(42);std::uniform_real_distribution<double> wig(-.012*r,.012*r);
 for(int k=0;int(grains.size())<N;k++){
  double z=.072+k*pitch, R=fmin(.033,.0065+(z-.069)*(.033-.0065)/.043);
  if(z+r>.136)throw std::runtime_error("fill overflow");
  std::vector<Vec> layer;
  for(int i=-14;i<=14;i++)for(int j=-14;j<=14;j++){
    Vec p{i*pitch+wig(gen),j*pitch+wig(gen),z+wig(gen)};
    if(hypot(p.x,p.y)<R-1.5*r)layer.push_back(p);}
  std::shuffle(layer.begin(),layer.end(),gen);for(auto p:layer)if(int(grains.size())<N)grains.push_back({p,{},{},r,m});
 }
 Material mat;mat.kn=m*2.e7;mat.kt=mat.kn/3;
 CudaBox sim(grains,{},mat); std::ofstream xyz(out/"positions.f32",std::ios::binary),log(out/"frames.csv");
 log<<"time_s,below,wall_s\n";double wall=0,last=0,empty=-1,drainwall=0;
 for(int i=0;i<1501;i++){
   int lower=0;for(auto& a:sim.p){if(!std::isfinite(a.x.length()))throw std::runtime_error("nonfinite"); lower+=a.x.z+r<.065;float v[3]={float(a.x.x),float(a.x.y),float(a.x.z)};xyz.write((char*)v,sizeof(v));}
   log<<std::setprecision(12)<<i*.02<<","<<lower<<","<<last<<"\n";
   if(lower<N)empty=-1;else if(empty<0){empty=i;drainwall=wall;}
   if((empty>=0 && i-empty>=20)||i==1500){std::ofstream s(out/"summary.txt");s<<std::setprecision(12)<<"n "<<N<<"\ndt "<<dt<<"\nk_group "<<group<<"\ntotal_s "<<i*.02<<"\nwall_s "<<wall<<"\nrtf "<<i*.02/wall<<"\ndrain_s "<<empty*.02<<"\ndrain_rtf "<<(empty>=0?empty*.02/drainwall:0)<<"\nmax_overlap_fraction "<<sim.max_overlap/(2*r)<<"\nlower "<<lower<<"\n";std::cout<<out<<" "<<lower<<" "<<i*.02<<" "<<i*.02/wall<<" "<<sim.max_overlap/(2*r)<<std::endl;return lower==N&&sim.max_overlap<.2*r?0:1;}
   auto tic=std::chrono::steady_clock::now();for(int j=0;j<sub;j++)sim.step(dt,{});sim.sync();
   last=std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count();wall+=last;sim.snapshot();
 }
}
