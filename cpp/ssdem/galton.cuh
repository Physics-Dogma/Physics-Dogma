// Dense-pour Galton extension. All dimensions in metres. Rod axes run along y.
#pragma once
namespace ssdem {
namespace galton {
constexpr double left=.176,right=.484,front=-.072,back=-.040,top=.224,lip=.121,pitch=.028,pr=.0026;
constexpr int rows=7,bins=11;
SSDEM_HD inline void collide(const Sphere& a,const Material& m, Vec& f,double& overlap){
    auto push=[&](Vec n,double dist){
        double pen=a.r-dist;if(pen<=0)return;
        // Smooth, frictionless board fixtures; sphere pairs retain full frictional SSDEM.
        f=f+n*std::max(0.,m.kn*pen-2*m.normal_damping_ratio*std::sqrt(m.kn*a.m)*a.v.dot(n));
        overlap=std::max(overlap,pen);
    };
    auto slab=[&](Vec c,Vec h){
        Vec d=a.x-c;
        if(std::abs(d.x)>h.x+a.r||std::abs(d.y)>h.y+a.r||std::abs(d.z)>h.z+a.r)return;
        Vec v=d-Vec{std::clamp(d.x,-h.x,h.x),std::clamp(d.y,-h.y,h.y),std::clamp(d.z,-h.z,h.z)};
        double l=v.length();if(l>1.e-12){push(v*(1/l),l);return;}
        double x=h.x-std::abs(d.x),y=h.y-std::abs(d.y),z=h.z-std::abs(d.z);
        push(x<=y&&x<=z?Vec{std::copysign(1.,d.x),0,0}:y<=z?Vec{0,std::copysign(1.,d.y),0}:Vec{0,0,std::copysign(1.,d.z)},-std::min({x,y,z}));
    };
    // Flared feed lips are smooth finite plates. Distance to each line segment
    // in yz gives its rounded entry/exit edges; extrude across the board width.
    if(a.x.z>.260+a.r)return;
    if(a.x.z>top-a.r-.001 && a.x.x>=left && a.x.x<=right){
        for(int side=-1;side<=1;side+=2){
            double y0=(side<0?front:back)+side*.001;
            Vec v{0,(side<0?-.045:.077),.036};
            double u=fmin(1.,fmax(0.,((a.x.y-y0)*v.y+(a.x.z-top)*v.z)/v.dot(v)));
            Vec off{0,a.x.y-y0-u*v.y,a.x.z-top-u*v.z};
            double len=off.length();if(len>1e-12)push(off*(1/len),len-.001);
        }
    }
    if(a.x.z>top-a.r && a.x.z<=.261+a.r){
        for(double sign:{-1.,1.})slab({(left+right)/2+sign*((right-left)/2+.001),-.040,.242},{.001,.081,.018});
    }
    if(a.x.z>top+a.r)return;
    constexpr double cy=(front+back)/2,cx=(left+right)/2,dy=(back-front)/2,dx=(right-left)/2;
    for(double sign: {-1.,1.}){
        slab({cx+sign*(dx+.001),cy,top/2},{.001,dy+.002,top/2});
        slab({cx,cy+sign*(dy+.001),top/2},{dx,.001,top/2});
    }
    int div=int(std::round((a.x.x-left)/pitch));
    if(div>0&&div<bins)slab({left+div*pitch,cy,lip/2},{.0008,dy,lip/2});
    int row=int(std::round((.213-a.x.z)/.014));if(row<0||row>=rows)return;
    double base=left+(row%2?.5:1.)*pitch;
    int j=int(std::round((a.x.x-base)/pitch));double x=base+j*pitch;
    if(x<=left+1e-6||x>=right-1e-6)return;
    // Capsule ends are embedded in the front/back walls.
    Vec d=a.x-Vec{x,fmin(fmax(a.x.y,front),back),.213-row*.014};
    double len=d.length();if(len>1e-12)push(d*(1/len),len-pr);
}
}
}
