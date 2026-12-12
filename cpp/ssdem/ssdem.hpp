// Soft-sphere DEM for solid spheres and finite moving box panels and a stationary catch tray. SI units.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#ifdef __CUDACC__
#define SSDEM_HD __host__ __device__
#else
#define SSDEM_HD
#endif
namespace ssdem {
struct Vec {
    double x{}, y{}, z{};
    SSDEM_HD Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    SSDEM_HD Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    SSDEM_HD Vec operator*(double a) const { return {x*a,y*a,z*a}; }
    SSDEM_HD double dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
    SSDEM_HD Vec cross(Vec b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    SSDEM_HD double length() const { return std::sqrt(dot(*this)); }
};
struct Sphere { Vec x,v,w; double r,m; };
struct Contact { Vec slip{}; };
struct Material {
    double kn=1.8e5, kt=6e4; // N/m
    double normal_damping_ratio=0.30, tangential_damping_ratio=0.20, mu=0.45;
};
struct Pose { Vec center; double cs=1,sn=0,omega=0;
    SSDEM_HD Vec rotate(Vec a) const {return {a.x,cs*a.y-sn*a.z,sn*a.y+cs*a.z};}
    SSDEM_HD Vec local(Vec a) const {return {a.x,cs*a.y+sn*a.z,-sn*a.y+cs*a.z};}
};
struct Panel {Vec center, half;};
SSDEM_HD inline Vec contact_force(const Material& mat, Contact& c, Vec n, double overlap, Vec relative, double mass, double dt) {
        const double vn=relative.dot(n);
        const double fn=std::max(0.,mat.kn*overlap-2*mat.normal_damping_ratio*std::sqrt(mat.kn*mass)*vn);
        if(fn==0){ c={}; return {}; }
        const Vec vt=relative-n*vn;
        c.slip=c.slip-n*c.slip.dot(n)+vt*dt;
        const Vec visc=vt*(-2*mat.tangential_damping_ratio*std::sqrt(mat.kt*mass));
        Vec ft=c.slip*(-mat.kt)+visc;
        const double mag=ft.length(), limit=mat.mu*fn;
        if(mag>limit){ ft=ft*(limit/mag); c.slip=(visc-ft)*(1/mat.kt); }
        return n*fn+ft;
    }
SSDEM_HD inline void wall_forces(const Sphere& a,const Pose& pose,const Panel* panels,const Material& mat,
                                  Contact* walls,double dt,Vec& f,Vec& tau,double& max_overlap){
            auto apply=[&](int k,double ov,Vec n,Vec wall_v){
                Vec arm=n*(ov-a.r); Vec F=contact_force(mat,walls[k],n,ov,a.v+a.w.cross(arm)-wall_v,a.m,dt);
                f=f+F; tau=tau+arm.cross(F);
                max_overlap=std::max(max_overlap,ov);
            };
            Vec v=pose.local(a.x-pose.center);
            for(int k=0;k<5;k++){auto panel=panels[k];Vec d=v-panel.center,H=panel.half;
                if(std::abs(d.x)>H.x+a.r||std::abs(d.y)>H.y+a.r||std::abs(d.z)>H.z+a.r){walls[k]={};continue;}
                Vec delta=d-Vec{std::clamp(d.x,-H.x,H.x),std::clamp(d.y,-H.y,H.y),std::clamp(d.z,-H.z,H.z)};
                double dist=delta.length(); if(dist>=a.r){walls[k]={};continue;}
                Vec n;
                if(dist>1e-14)n=delta*(1/dist);
                else {double x=H.x-std::abs(d.x),y=H.y-std::abs(d.y),z=H.z-std::abs(d.z);
                    dist=-std::min({x,y,z}); n=x<=y&&x<=z?Vec{std::copysign(1.,d.x),0,0}:
                        y<=z?Vec{0,std::copysign(1.,d.y),0}:Vec{0,0,std::copysign(1.,d.z)};}
                n=pose.rotate(n);Vec at=a.x-n*dist-pose.center;
                apply(k,a.r-dist,n,Vec{pose.omega,0,0}.cross(at));
            }
            // Shallow stationary receiving tray on the tabletop.
            const double gap[]={a.x.z,a.x.x-.055,.70-a.x.x,a.x.y+.38,.32-a.x.y};
            const Vec normal[]={{0,0,1},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0}};
            for(int k=0;k<5;++k){if(gap[k]<a.r && (k==0 || a.x.z<.032)) apply(5+k,a.r-gap[k],normal[k],{});
                else walls[5+k]={};}
}
class Box {
    std::vector<std::pair<int,int>> candidates;
    std::vector<Vec> reference;
    double skin;
    std::vector<int> heads,links;
    void rebuild(){
        candidates.clear(); reference.resize(p.size()); links.resize(p.size());
        Vec lo=p.front().x, hi=lo; double r=0;
        for(const auto& a:p){r=std::max(r,a.r); lo={std::min(lo.x,a.x.x),std::min(lo.y,a.x.y),std::min(lo.z,a.x.z)};
            hi={std::max(hi.x,a.x.x),std::max(hi.y,a.x.y),std::max(hi.z,a.x.z)};}
        const double cell=2*r+skin;
        int nx=int((hi.x-lo.x)/cell)+3, ny=int((hi.y-lo.y)/cell)+3,nz=int((hi.z-lo.z)/cell)+3;
        if(size_t(nx)*ny*nz>16000000u)throw std::runtime_error("unbounded particle trajectory: grid extent exceeded");
        heads.assign(size_t(nx)*ny*nz,-1);
        for(int i=0;i<int(p.size());++i){Vec pos=p[i].x-lo;reference[i]=p[i].x;
            int k=(1+int(pos.x/cell))+nx*((1+int(pos.y/cell))+ny*(1+int(pos.z/cell)));
            for(int z=-1;z<=1;++z) for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x)
                for(int j=heads[k+x+nx*(y+ny*z)];j>=0;j=links[j]){
                    Vec d=p[i].x-p[j].x;double cut=p[i].r+p[j].r+skin;
                    if(d.dot(d)<cut*cut)candidates.emplace_back(i,j);}
            links[i]=heads[k];heads[k]=i;
        }
    }
    std::vector<Contact> pairs,walls;
    std::vector<Vec> f,tau;

public:
    std::vector<Sphere> p;
    Vec gravity{0,0,-9.81};
    std::array<Panel,5> panels; // floor and four finite walls, in the rotating frame
    Material mat;
    double max_overlap{};
    Box(std::vector<Sphere> particles,std::array<Panel,5> panels_,Material material={})
      : pairs(particles.size()*(particles.size()-1)/2), walls(10*particles.size()),
        f(particles.size()), tau(particles.size()), p(particles),panels(panels_),mat(material) {
        if(p.empty()||mat.kn<=0||mat.kt<=0||mat.mu<0||mat.normal_damping_ratio<0||mat.tangential_damping_ratio<0)
            throw std::invalid_argument("invalid box or contact coefficients");
        for(auto& a:p) if(a.r<=0||a.m<=0) throw std::invalid_argument("invalid sphere");
        skin=p.front().r*.65;
    }
    void step(double dt,const Pose& pose){
        if(!(dt>0) || p.size()!=f.size()) throw std::invalid_argument("invalid step or particle count");
        max_overlap=0;
        bool dirty=reference.empty();
        for(size_t i=0;i<p.size();++i){f[i]=gravity*p[i].m; tau[i]={};
            if(!dirty){Vec d=p[i].x-reference[i];dirty=d.dot(d)>=skin*skin*.25;}}
        if(dirty) rebuild();
        for(auto [i,j]:candidates){
                const auto& a=p[i];
                const auto& b=p[j]; auto& c=pairs[size_t(i)*(i-1)/2+j];
                Vec d=a.x-b.x; double dist2=d.dot(d),rs=a.r+b.r;
                if(dist2>=rs*rs){c={};continue;}
                double dist=std::sqrt(dist2), ov=rs-dist;
                if(dist==0) throw std::runtime_error("coincident sphere centers");
                Vec n=d*(1/dist), ra=n*(-a.r*dist/rs), rb=n*(b.r*dist/rs);
                Vec F=contact_force(mat,c,n,ov,a.v+a.w.cross(ra)-b.v-b.w.cross(rb),a.m*b.m/(a.m+b.m),dt);
                max_overlap=std::max(max_overlap,ov);
                f[i]=f[i]+F; f[j]=f[j]-F; tau[i]=tau[i]+ra.cross(F); tau[j]=tau[j]-rb.cross(F);
            }
        for(size_t i=0;i<p.size();++i){
            wall_forces(p[i],pose,panels.data(),mat,&walls[10*i],dt,f[i],tau[i],max_overlap);
        }
        for(size_t i=0;i<p.size();++i){
            auto& a=p[i]; a.v=a.v+f[i]*(dt/a.m); a.x=a.x+a.v*dt;
            a.w=a.w+tau[i]*(dt/(0.4*a.m*a.r*a.r));
        }
    }
};
}
