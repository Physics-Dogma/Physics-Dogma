// Single-GPU FP64 Cholesky. The parent engine stores the FULL symmetric CSC,
// numerically equal to CSR of its transpose. Reanalyze after topology changes.
#pragma once
#include <cudss.h>
#include <stdexcept>
#include <string>
#include <vector>
struct DeviceFactor {
    cudssHandle_t h{}; cudssData_t data{}; cudssConfig_t cfg{};
    cudssMatrix_t A{},B{},X{}; int *ptr{},*idx{}; double *a{},*b{},*x{};
    int n=0, width=0; bool analyzed=false;
    static void ck(cudssStatus_t s){if(s!=CUDSS_STATUS_SUCCESS)throw std::runtime_error("cuDSS status "+std::to_string(int(s)));}
    static void ck(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
    void reset(){
        if(h) ck(cudaDeviceSynchronize());
        if(B)cudssMatrixDestroy(B); if(X)cudssMatrixDestroy(X);
        if(A)cudssMatrixDestroy(A); if(data)cudssDataDestroy(h,data);
        if(cfg)cudssConfigDestroy(cfg); if(h)cudssDestroy(h);
        cudaFree(ptr);cudaFree(idx);cudaFree(a);cudaFree(b);cudaFree(x);
        h={};cfg={};data={};A={};B={};X={};ptr=nullptr;idx=nullptr;a=b=x=nullptr;
        n=width=0;analyzed=false;
    }
    ~DeviceFactor(){if(h)reset();}
    void dense(int k){
        if(k==width)return;
        if(B){ck(cudssMatrixDestroy(B));ck(cudssMatrixDestroy(X));ck(cudaFree(b));ck(cudaFree(x));}
        size_t s=size_t(n)*k*sizeof(double);ck(cudaMalloc(&b,s));ck(cudaMalloc(&x,s));
        ck(cudssMatrixCreateDn(&B,n,k,n,b,CUDSS_R_64F,CUDSS_LAYOUT_COL_MAJOR));
        ck(cudssMatrixCreateDn(&X,n,k,n,x,CUDSS_R_64F,CUDSS_LAYOUT_COL_MAJOR));width=k;
    }
    void factor(int N,int nnz,const int*p,const int*i,const double*v){
        if(!h){
            n=N;ck(cudssCreate(&h));ck(cudssConfigCreate(&cfg));ck(cudssDataCreate(h,&data));
            ck(cudaMalloc(&ptr,(n+1)*sizeof(int)));ck(cudaMalloc(&idx,nnz*sizeof(int)));ck(cudaMalloc(&a,nnz*sizeof(double)));
            ck(cudaMemcpy(ptr,p,(n+1)*sizeof(int),cudaMemcpyHostToDevice));ck(cudaMemcpy(idx,i,nnz*sizeof(int),cudaMemcpyHostToDevice));
            ck(cudssMatrixCreateCsr(&A,n,n,nnz,ptr,nullptr,idx,a,CUDSS_R_32I,CUDSS_R_32I,CUDSS_R_64F,CUDSS_MTYPE_SPD,CUDSS_MVIEW_FULL,CUDSS_BASE_ZERO));dense(1);
        }
        ck(cudaMemcpy(a,v,nnz*sizeof(double),cudaMemcpyHostToDevice));
        if(!analyzed){ck(cudssExecute(h,CUDSS_PHASE_ANALYSIS,cfg,data,A,X,B));analyzed=true;}
        ck(cudssExecute(h,CUDSS_PHASE_FACTORIZATION,cfg,data,A,X,B));
    }
    void solve(double* v,int k){
        dense(k);size_t s=size_t(n)*k*sizeof(double);
        ck(cudaMemcpy(b,v,s,cudaMemcpyHostToDevice));ck(cudssExecute(h,CUDSS_PHASE_SOLVE,cfg,data,A,X,B));ck(cudaMemcpy(v,x,s,cudaMemcpyDeviceToHost));
    }
};
