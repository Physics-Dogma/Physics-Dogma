// Double-precision CUDA implementation. One warp gathers all contacts of one sphere.
#pragma once
#include "ssdem.hpp"
#ifdef SSDEM_HOURGLASS
#include "hourglass.cuh"
#endif
#ifdef GALTON_BOARD
#include "galton.cuh"
#endif
#include <cuda_runtime.h>
#include <string>
#include <climits>
namespace ssdem {
inline void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> T* alloc(size_t n){T* p;ck(cudaMalloc(&p,n*sizeof(T)));return p;}
// Periodic hash buckets only. Pair distances are always evaluated in world coordinates.
__device__ inline int bucket(int x,int y,int z){return (x&63)|((y&63)<<6)|((z&31)<<12);}
__global__ void make_grid(const Sphere* p,int n,double cell,int epoch,unsigned long long* head,int* next,const int* rebuild){
    if(*rebuild!=epoch)return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Vec x=p[i].x;int k=bucket(int(floor(x.x/cell)),int(floor(x.y/cell)),int(floor(x.z/cell)));
    auto old=atomicExch(head+k,(static_cast<unsigned long long>(epoch)<<32)|unsigned(i));
    next[i]=int(old>>32)==epoch?int(old):-1;
}
// A buffered neighbor list is valid until any center moves half the skin.
// Rebuild on the next step if that condition is met (no skipped contacts).
constexpr int capacity=64;
#ifdef HOURGLASS_SKIN
constexpr double list_ratio=HOURGLASS_SKIN;
#else
constexpr double list_ratio=1.25;
#endif
constexpr double rebuild_ratio=(list_ratio-1)/(2*list_ratio);
__global__ void neighbors(const Sphere* p,int n,double cell,int epoch,const unsigned long long* head,
                          const int* next,int* ids,int* counts,Vec* ref,const int* rebuild,int* overflow){
    if(*rebuild!=epoch)return;
    int tid=blockIdx.x*blockDim.x+threadIdx.x,i=tid/32,lane=tid%32;if(i>=n)return;
    Vec pos=p[i].x;int x=int(floor(pos.x/cell))+lane%3-1,y=int(floor(pos.y/cell))+(lane/3)%3-1,z=int(floor(pos.z/cell))+lane/9-1;
    auto h=head[bucket(x,y,z)]; int j=(lane<27 && int(h>>32)==epoch)?int(h):-1;
    int cnt=0;
    while(__any_sync(~0u,j>=0)){
        bool active=false;
        if(j>=0 && j!=i){Vec d=pos-p[j].x;active=d.dot(d)<=cell*cell;}
        unsigned bits=__ballot_sync(~0u,active);
        if(active){int k=cnt+__popc(bits&((1u<<lane)-1));if(k<capacity)ids[i*capacity+k]=j;else atomicExch(overflow,1);}
        cnt+=__popc(bits);if(j>=0)j=next[j];
    }
#ifndef HOURGLASS_UNSORTED
    // Pad to 64 entries, then sort in registers using warp shuffles.
    __syncwarp();
    int lo=lane<cnt?ids[i*capacity+lane]:INT_MAX,hi=lane+32<cnt?ids[i*capacity+lane+32]:INT_MAX;
    for(int k=2;k<=64;k*=2)for(int d=k/2;d;d/=2){
        int b0=d==32?hi:__shfl_xor_sync(~0u,lo,d),b1=d==32?lo:__shfl_xor_sync(~0u,hi,d);
        lo=(((lane&k)==0)==((lane&d)==0))?min(lo,b0):max(lo,b0);
        hi=((((lane+32)&k)==0)==(((lane+32)&d)==0))?min(hi,b1):max(hi,b1);
    }
    ids[i*capacity+lane]=lo;ids[i*capacity+lane+32]=hi;
#endif
    if(lane==0){counts[i]=min(cnt,capacity);ref[i]=pos;}
}
#ifndef GROUP_SIZE
#define GROUP_SIZE 8
#endif
constexpr int group=GROUP_SIZE;
__device__ inline Vec warp_sum(Vec a,unsigned mask){
    for(int d=group/2;d;d/=2){a.x+=__shfl_down_sync(mask,a.x,d,group);a.y+=__shfl_down_sync(mask,a.y,d,group);a.z+=__shfl_down_sync(mask,a.z,d,group);}return a;
}
__global__ void advance(const Sphere* src,Sphere* dst,int n,int epoch,double dt,double cell,Pose pose,
                        const Panel* panels,Material mat,const int* ids,const int* counts,Vec* ref,int* rebuild,
                        Contact* history,int* stamp,Contact* walls,double* peaks){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,i=tid/group,lane=tid%group;if(i>=n)return;
    Sphere a=src[i];Vec f{},tau{};double ov=0;
    {
        for(int k=lane;k<counts[i];k+=group){
            int j=ids[i*capacity+k];
            const Sphere& b=src[j];Vec d=a.x-b.x;double d2=d.dot(d),rs=a.r+b.r;
            if(d2>=rs*rs)continue;
            double dist=sqrt(d2);Vec normal=d*(1/dist),ra=normal*(-a.r*dist/rs),rb=normal*(b.r*dist/rs);
            size_t id=size_t(i)*n+j;
            Contact c{};if(stamp[id]==epoch-1)c=history[id];
            Vec force=contact_force(mat,c,normal,rs-dist,a.v+a.w.cross(ra)-b.v-b.w.cross(rb),a.m*b.m/(a.m+b.m),dt);
            history[id]=c;stamp[id]=epoch;f=f+force;tau=tau+ra.cross(force);ov=fmax(ov,rs-dist);
        }
    }
    unsigned mask=unsigned((1ull<<group)-1) << ((threadIdx.x%32)/group*group);
    f=warp_sum(f,mask);tau=warp_sum(tau,mask);
    for(int d=group/2;d;d/=2)ov=fmax(ov,__shfl_down_sync(mask,ov,d,group));
    if(lane==0){
        f.z-=9.81*a.m;
#ifdef SSDEM_HOURGLASS
        hourglass::forces(a,mat,walls+10*i,dt,f,tau,ov);
#else
        wall_forces(a,pose,panels,mat,walls+10*i,dt,f,tau,ov);
#endif
#ifdef GALTON_BOARD
        galton::collide(a,mat,f,ov);
#endif
        a.v=a.v+f*(dt/a.m);a.x=a.x+a.v*dt;a.w=a.w+tau*(dt/(.4*a.m*a.r*a.r));
        Vec moved=a.x-ref[i];if(moved.dot(moved)>(cell*rebuild_ratio)*(cell*rebuild_ratio))atomicMax(rebuild,epoch+1);
        dst[i]=a;peaks[i]=fmax(peaks[i],ov);
    }
}
class CudaBox {
    Sphere *a,*b; Panel* panels; Contact *hist,*walls; int *stamp,*next,epoch=1;
    int *ids,*counts,*rebuild,*overflow; Vec* ref; unsigned long long* head; double* peak;std::vector<double> tmp;int n;double cell=0;Material mat;
public:
    std::vector<Sphere> p; double max_overlap=0;
    CudaBox(std::vector<Sphere> initial,std::array<Panel,5> bounds,Material material):tmp(initial.size()),n(initial.size()),mat(material),p(initial){
        for(auto s:p)cell=std::max(cell,2*s.r);
        cell*=list_ratio; ids=alloc<int>(n*capacity);counts=alloc<int>(n);ref=alloc<Vec>(n);rebuild=alloc<int>(1);overflow=alloc<int>(1);int one=1;ck(cudaMemcpy(rebuild,&one,4,cudaMemcpyHostToDevice));ck(cudaMemset(overflow,0,4));
        a=alloc<Sphere>(n);b=alloc<Sphere>(n);panels=alloc<Panel>(5);head=alloc<unsigned long long>(64*64*32);
        next=alloc<int>(n);hist=alloc<Contact>(size_t(n)*n);stamp=alloc<int>(size_t(n)*n);walls=alloc<Contact>(10*n);peak=alloc<double>(n);
        ck(cudaMemcpy(a,p.data(),n*sizeof(Sphere),cudaMemcpyHostToDevice));ck(cudaMemcpy(panels,bounds.data(),5*sizeof(Panel),cudaMemcpyHostToDevice));
        ck(cudaMemset(stamp,0xff,size_t(n)*n*sizeof(int)));ck(cudaMemset(walls,0,10*n*sizeof(Contact)));ck(cudaMemset(head,0,64*64*32*8));ck(cudaMemset(peak,0,n*sizeof(double)));ck(cudaDeviceSynchronize());
    }
    void step(double dt,const Pose& pose){
        make_grid<<<(n+127)/128,128>>>(a,n,cell,epoch,head,next,rebuild);
        neighbors<<<(n+3)/4,128>>>(a,n,cell,epoch,head,next,ids,counts,ref,rebuild,overflow);
        advance<<<(n*group+127)/128,128>>>(a,b,n,epoch++,dt,cell,pose,panels,mat,ids,counts,ref,rebuild,hist,stamp,walls,peak);
        std::swap(a,b);
    }
    void sync(){ck(cudaGetLastError());ck(cudaDeviceSynchronize());}
    void snapshot(){int failed;ck(cudaMemcpy(&failed,overflow,4,cudaMemcpyDeviceToHost));if(failed)throw std::runtime_error("neighbor capacity exceeded");ck(cudaMemcpy(p.data(),a,n*sizeof(Sphere),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(tmp.data(),peak,n*sizeof(double),cudaMemcpyDeviceToHost));max_overlap=*std::max_element(tmp.begin(),tmp.end());}
    ~CudaBox(){cudaFree(ids);cudaFree(counts);cudaFree(ref);cudaFree(rebuild);cudaFree(overflow);cudaFree(a);cudaFree(b);cudaFree(panels);cudaFree(hist);cudaFree(stamp);cudaFree(walls);cudaFree(peak);cudaFree(head);cudaFree(next);}
};
}
