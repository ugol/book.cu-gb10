#include "kernels.cuh"
#include "native.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <functional>
#include <limits>
#include <string>
#include <exception>
#include <climits>
#include <memory>

#define CUDA(call) do { cudaError_t e=(call); if(e!=cudaSuccess) { \
    fprintf(stderr,"%s:%d: %s: %s\n",__FILE__,__LINE__,#call,cudaGetErrorString(e)); \
    std::exit(EXIT_FAILURE); } } while(0)

template<class T> struct Device {
    T *p=nullptr;
    explicit Device(size_t n) { CUDA(cudaMalloc(&p,n*sizeof(T))); }
    explicit Device(const std::vector<T>& v):Device(v.size()) {
        CUDA(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~Device() { CUDA(cudaFree(p)); }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};

struct Reference {
    std::vector<double> y, absprod;
    explicit Reference(int m):y(m),absprod(m) {}
};

// Double accumulation of decoded operands, separately from the original FP32
// reference. Track absolute products for a cancellation-safe error bound.
template<class Weight,class Input>
Reference reference(int m,int k,Weight a,Input x) {
    Reference out(m);
    for(int r=0;r<m;++r) {
        double s=0,b=0;
        for(int j=0;j<k;++j) {
            double p=double(a(r,j))*double(x(j));
            s+=p; b+=std::abs(p);
        }
        out.y[r]=s; out.absprod[r]=b;
    }
    return out;
}

double rmse(const std::vector<double>& a,const std::vector<double>& b) {
    double e=0,n=0;
    for(size_t i=0;i<a.size();++i) {
        double d=a[i]-b[i]; e+=d*d; n+=b[i]*b[i];
    }
    return sqrt(e/std::max(n,1e-30));
}

struct Bench {
    int m,k,iters;
    Device<float> y;
    const Reference &fp32;
    bool ok=true;
    double baseline=0;
    Bench(int m_,int k_,int iters_,const Reference &ref):
        m(m_),k(k_),iters(iters_),y(m_),fp32(ref) {}
    template<class Kernel,class Launch>
    std::vector<float> run(const char *name,int blocks,int threads,int splits,size_t bytes,
             const Reference &ref,Kernel kernel,Launch launch) {
        int active=0; cudaFuncAttributes attr{};
        CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,threads,0));
        CUDA(cudaFuncGetAttributes(&attr,kernel));
        // Sentinel and correctness check before benchmarking.
        CUDA(cudaMemset(y.p,0xff,size_t(m)*sizeof(float)));
        launch(); CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
        std::vector<float> out(m);
        CUDA(cudaMemcpy(out.data(),y.p,size_t(m)*sizeof(float),cudaMemcpyDeviceToHost));
        double maxerr=0,normerr=0; int bad=0;
        for(int r=0;r<m;++r) {
            double err=std::abs(double(out[r])-ref.y[r]);
            // Absolute bound relative to sum of absolute products, not
            // relative to a near-zero result. Allow numerical reduction order.
            double tol=1e-5+2e-5*ref.absprod[r];
            if(!std::isfinite(out[r]) || err>tol) ++bad;
            maxerr=std::max(maxerr,err);
            normerr=std::max(normerr,err/std::max(ref.absprod[r],1e-20));
        }
        if(bad) { ok=false; }
        for(int i=0;i<5;++i) launch();
        CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
        cudaEvent_t start,stop;
        CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
        std::vector<float> samples;
        for(int repeat=0;repeat<3;++repeat) {
            CUDA(cudaEventRecord(start));
            for(int i=0;i<iters;++i) launch();
            CUDA(cudaEventRecord(stop)); CUDA(cudaEventSynchronize(stop));
            CUDA(cudaGetLastError());
            float elapsed; CUDA(cudaEventElapsedTime(&elapsed,start,stop));
            samples.push_back(elapsed/iters*1000); // us per launch/pipeline
        }
        CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
        std::sort(samples.begin(),samples.end());
        double us=samples[1]; if(!baseline && !bad) baseline=us;
        printf("%-17s %5d %4d %5d %4d %4d %10.3f %9.2f %8.2f %8.2f %10.3g %10.3g %10.3g %s\n",
            name,blocks,threads,splits,attr.numRegs,active,us,bytes/(us*1000),
            2.0*m*k/(us*1000),baseline/us,maxerr,normerr,rmse(ref.y,fp32.y),
            bad?"FAIL":"PASS");
        return out;
    }
};

int positive(const char *s,int max) {
    char *end=nullptr; long n=strtol(s,&end,10);
    if(!*s || *end || n<1 || n>max) { fprintf(stderr,"invalid integer: %s\n",s); exit(EXIT_FAILURE); }
    return int(n);
}
int divup(int n,int d) { return (n+d-1)/d; }

int main(int argc,char **argv) {
    if(argc>5 || (argc>1 && !strcmp(argv[1],"--help"))) {
        printf("usage: %s [M=8192] [K=8192, multiple of 64] [iterations=30] [all|k1..k12|sweep|layout|layout-control|layout-isolated|layout-isolated-reverse]\n",argv[0]);
        return argc>5?EXIT_FAILURE:EXIT_SUCCESS;
    }
    int m=argc>1?positive(argv[1],1<<22):8192;
    int k=argc>2?positive(argv[2],1<<22):8192;
    int iters=argc>3?positive(argv[3],100000):30;
    std::string mode=argc>4?argv[4]:"all";
    bool isolated=mode=="layout-isolated"||mode=="layout-isolated-reverse";
    bool control=mode=="layout-control";
    bool layout_mode=mode=="layout"||isolated||control;
    if(k%64) { fprintf(stderr,"K must be divisible by 64\n"); return EXIT_FAILURE; }
    size_t n=size_t(m)*k;
    if(n>(size_t(1)<<30)) { fprintf(stderr,"limit: 2^30 weights\n"); return EXIT_FAILURE; }
    if(mode!="all" && mode!="sweep" && !layout_mode &&
       mode!="k1" && mode!="k2" && mode!="k3" && mode!="k4" && mode!="k5" &&
       mode!="k6" && mode!="k7" && mode!="k8" && mode!="k9" && mode!="k10" && mode!="k11" && mode!="k12") {
        fprintf(stderr,"unknown kernel: %s\n",mode.c_str()); return EXIT_FAILURE;
    }
#ifndef ENABLE_MMA
    if(mode=="k10" || mode=="k11" || mode=="k12" || layout_mode) {
        fprintf(stderr,"Native FP4 requires make native and ./gemv-native\n"); return EXIT_FAILURE;
    }
#endif
    try {
        cudaDeviceProp p{}; int device;
        CUDA(cudaGetDevice(&device)); CUDA(cudaGetDeviceProperties(&p,device));
#ifdef ENABLE_MMA
        if(p.major!=12 || p.minor!=1) {
            fprintf(stderr,"gemv-native targets sm_121a; use gemv on other devices\n"); return EXIT_FAILURE;
        }
#endif
        printf("GPU: %s, SM %d.%d, %d SMs, L2 %d KiB, M=%d K=%d, %d iterations, 3 samples\n",
               p.name,p.major,p.minor,p.multiProcessorCount,p.l2CacheSize/1024,m,k,iters);
        if(p.major!=12 || p.minor!=1 || p.multiProcessorCount!=48)
            printf("Note: GB10 scheduling experiments use the actual reported SM count.\n");
        std::mt19937 rng(12345); std::uniform_real_distribution<float> dist(-1,1);
        std::vector<float> a(n),x(k);
        // Group-dependent ranges exercise distinct scale bytes, signs and zero groups.
        for(int r=0;r<m;++r) for(int j=0;j<k;++j) {
            float scale=((r+3*(j/16))%13)*0.125f;
            a[size_t(r)*k+j]=dist(rng)*scale;
        }
        for(int j=0;j<k;++j) x[j]=dist(rng)*((j/16)%7)*0.25f;
        auto fx=[&](int j){return x[j];};
        Reference base=reference(m,k,[&](int r,int j){return a[size_t(r)*k+j];},fx);
        Bench b(m,k,iters,base);
        Device<float> dx(x);
        auto want=[&](const char *id){return mode=="all" || mode==id;};
        constexpr int t=128, warps=t/32;
        int blocks=divup(m,warps);
        printf("%-17s %5s %4s %5s %4s %4s %10s %9s %8s %8s %10s %10s %10s %s\n",
            "kernel","CTA","TPB","split","regs","res.","median_us","W_GB/s","GF/s","speedup","max_abs","err/absdot","quant_NRMSE","check");
        if(want("k1")||want("k2")||want("k3")) {
            Device<float> da(a);
            if(want("k1")) b.run("K1 fp32 thread",divup(m,t),t,1,n*4,base,k1_naive,[&]{
                k1_naive<<<divup(m,t),t>>>(da.p,dx.p,b.y.p,m,k);});
            if(want("k2")) b.run("K2 fp32 warp",blocks,t,1,n*4,base,k2_warp,[&]{
                k2_warp<<<blocks,t>>>(da.p,dx.p,b.y.p,m,k);});
            if(want("k3")) b.run("K3 float4",blocks,t,1,n*4,base,k3_float4,[&]{
                k3_float4<<<blocks,t>>>(da.p,dx.p,b.y.p,m,k);});
        }
        if(want("k4")) {
            std::vector<__half> a16(n);
            for(size_t i=0;i<n;++i) a16[i]=__float2half(a[i]);
            Reference ref=reference(m,k,[&](int r,int j){return __half2float(a16[size_t(r)*k+j]);},fx);
            Device<__half> da(a16);
            b.run("K4 fp16 half2",blocks,t,1,n*2,ref,k4_half2,[&]{
                k4_half2<<<blocks,t>>>(da.p,dx.p,b.y.p,m,k);});
        }
        if(want("k5")) {
            std::vector<uint8_t> a8(n);
            for(size_t i=0;i<n;++i) a8[i]=fp8_encode(a[i]);
            Reference ref=reference(m,k,[&](int r,int j){return e4m3_decode(a8[size_t(r)*k+j]);},fx);
            Device<uint8_t> da(a8);
            b.run("K5 fp8 e4m3",blocks,t,1,n,ref,k5_fp8,[&]{
                k5_fp8<<<blocks,t>>>(da.p,dx.p,b.y.p,m,k);});
        }
        if(want("k6")||want("k7")||want("k8")||mode=="sweep") {
            std::vector<uint32_t> q(n/8); std::vector<float> s(n/32);
            for(int r=0;r<m;++r) quant_q4(a.data()+size_t(r)*k,q.data()+size_t(r)*(k/8),
                                             s.data()+size_t(r)*(k/32),k);
            Reference ref=reference(m,k,[&](int r,int j) {
                size_t i=size_t(r)*k+j; return q4_decode(q[i/8],j%8)*s[i/32];},fx);
            Device<uint32_t> dq(q); Device<float> ds(s);
            size_t bytes=q.size()*4+s.size()*4;
            if(want("k6")) b.run("K6 int4 scalar",blocks,t,1,bytes,ref,k6_int4,[&]{
                k6_int4<<<blocks,t>>>(dq.p,ds.p,dx.p,b.y.p,m,k);});
            auto vec=[&](const char *name,int nb,int nt) {
                b.run(name,nb,nt,1,bytes,ref,k7_int4_vec,[&]{
                    k7_int4_vec<<<nb,nt>>>(dq.p,ds.p,dx.p,b.y.p,m,k);});
            };
            if(want("k7")||mode=="sweep") vec("K7 int4 uint4",blocks,t);
            if(want("k8")) vec("K8 int4 4xSM",std::min(blocks,4*p.multiProcessorCount),t);
            if(mode=="sweep") {
                for(int nt:{64,128,256,512}) for(int waves:{1,2,4,8}) {
                    int nb=std::min(divup(m,nt/32),waves*p.multiProcessorCount);
                    char name[32]; snprintf(name,sizeof(name),"K8 %dxSM",waves);
                    vec(name,nb,nt);
                }
            }
        }
        if(want("k9")||want("k10")||want("k11")||want("k12")||mode=="sweep"||layout_mode) {
            std::vector<uint32_t> q(n/8),s(n/64),qx(k/8),sx(k/64);
            for(int r=0;r<m;++r) quant_nvfp4(a.data()+size_t(r)*k,q.data()+size_t(r)*(k/8),
                                               s.data()+size_t(r)*(k/64),k);
            quant_nvfp4(x.data(),qx.data(),sx.data(),k);
            Reference ref=reference(m,k,[&](int r,int j) {
                return nv_value(q.data()+size_t(r)*(k/8),s.data()+size_t(r)*(k/64),j);
            },[&](int j){return nv_value(qx.data(),sx.data(),j);});
            std::unique_ptr<Device<uint32_t>> dq,ds;
            auto upload_original=[&]{
                dq=std::make_unique<Device<uint32_t>>(q);
                ds=std::make_unique<Device<uint32_t>>(s);
            };

            // Preserve row-major-first allocation order in all pre-existing modes.
            if(!isolated) upload_original();
            Device<uint32_t> dqx(qx),dsx(sx);
            size_t bytes=q.size()*4+s.size()*4;
            if(want("k9")||mode=="sweep") b.run("K9 nvfp4 scalar",blocks,t,1,bytes,ref,k9_nvfp4,[&]{
                k9_nvfp4<<<blocks,t>>>(dq->p,ds->p,dqx.p,dsx.p,b.y.p,m,k);});
#ifdef ENABLE_MMA
            int nb=divup(m,16*warps);
            bool use_tiled=want("k12")||mode=="sweep"||mode=="layout";
            std::unique_ptr<Device<MmaATile>> tiled;
            size_t tiled_bytes=0;
            auto upload_tiled=[&](const std::vector<MmaATile>& packed) {
                tiled_bytes=packed.size()*sizeof(MmaATile);
                tiled=std::make_unique<Device<MmaATile>>(packed);
            };
            if(use_tiled) {
                // Preserve the original co-resident layout benchmark.
                auto packed=pack_mma_a(q.data(),s.data(),m,k);
                upload_tiled(packed);
            }
            auto direct=[&](bool interleaved,const char *label=nullptr) {
                if(interleaved) {
                    return b.run(label?label:"K12 tiled mma",nb,t,1,tiled_bytes,ref,k12_mma_tiled,[&]{
                        k12_mma_tiled<<<nb,t>>>(tiled->p,dqx.p,dsx.p,b.y.p,m,k);});
                } else {
                    return b.run(label?label:"K10 native mma",nb,t,1,bytes,ref,k10_mma,[&]{
                        k10_mma<<<nb,t>>>(dq->p,ds->p,dqx.p,dsx.p,b.y.p,m,k);});
                }
            };
            auto split=[&](int splits,bool interleaved) {
                Device<float> partial(size_t(m)*splits);
                if(interleaved) {
                    return b.run("K12 tiled split-K",nb*splits,t,splits,tiled_bytes,ref,k12_mma_tiled,[&]{
                        k12_mma_tiled<<<dim3(nb,splits),t>>>(tiled->p,dqx.p,dsx.p,partial.p,m,k);
                        k11_finish<<<divup(m,t),t>>>(partial.p,b.y.p,m,splits);
                    });
                } else {
                    return b.run("K11 mma split-K",nb*splits,t,splits,bytes,ref,k10_mma,[&]{
                        k10_mma<<<dim3(nb,splits),t>>>(dq->p,ds->p,dqx.p,dsx.p,partial.p,m,k);
                        k11_finish<<<divup(m,t),t>>>(partial.p,b.y.p,m,splits);
                    });
                }
            };
            // Same split heuristic and identical launch geometry for K11/K12.
            int target=divup(8*p.multiProcessorCount,nb);
            int default_splits=std::min({std::max(1,target),16,k/64});
            auto parity=[&](const std::vector<float>& original,const std::vector<float>& packed,int splits) {
                // Both kernels consume the same operand bits in the same
                // order, with the same split boundaries and finish kernel.
                // Compare pre-timing outputs bitwise, in addition to the CPU oracle.
                int mismatches=0;
                for(int r=0;r<m;++r)
                    if(std::memcmp(&original[r],&packed[r],sizeof(float))!=0) ++mismatches;
                if(mismatches) b.ok=false;
                printf("Layout parity (split=%d): %s (%d/%d bitwise mismatches)\n",
                       splits,mismatches?"FAIL":"PASS",mismatches,m);
            };
            if(control) {
                // Same K10 device addresses throughout. Separate the effects
                // of host prepacking, separately allocating and uploading a second weight
                // representation, executing K12, and freeing the tiled buffer.
                printf("Layout control: original weights remain at the same device addresses.\n");
                auto original=direct(false,"K10 before pack");
                {
                    auto packed=pack_mma_a(q.data(),s.data(),m,k);
                    parity(original,direct(false,"K10 host packed"),1);
                    tiled_bytes=packed.size()*sizeof(MmaATile);
                    tiled=std::make_unique<Device<MmaATile>>(packed.size());
                    parity(original,direct(false,"K10 tile allocated"),1);
                    CUDA(cudaMemcpy(tiled->p,packed.data(),tiled_bytes,cudaMemcpyHostToDevice));
                } // release the temporary host buffer as in layout mode
                parity(original,direct(false,"K10 co-resident"),1);
                parity(original,direct(true,"K12 co-resident"),1);
                parity(original,direct(false,"K10 after K12"),1);
                tiled.reset();
                parity(original,direct(false,"K10 tile freed"),1);
            } else if(isolated) {
                // Prepack on CPU before either device-weight upload. Keep
                // identical host operands alive throughout, and keep x/y on
                // the GPU, but only one device weight representation at a time.
                auto packed=pack_mma_a(q.data(),s.data(),m,k);
                std::vector<int> splits{1};
                for(int count:{2,4,8,16}) if(count<=k/64) splits.push_back(count);
                std::vector<std::vector<float>> original,packed_out;
                auto phase=[&](bool interleaved) {
                    if(interleaved) upload_tiled(packed);
                    else upload_original();
                    auto &results=interleaved?packed_out:original;
                    printf("Isolated phase: %s weights only.\n",interleaved?"tiled":"row-major");
                    for(int count:splits)
                        results.push_back(count==1?direct(interleaved):split(count,interleaved));
                    // Bench::run synchronizes the stop event and correctness
                    // copy before returning; free only after all launches finish.
                    if(interleaved) tiled.reset();
                    else {ds.reset(); dq.reset();}
                };
                bool reverse=mode=="layout-isolated-reverse";
                phase(reverse);
                phase(!reverse);
                for(size_t i=0;i<splits.size();++i)
                    parity(original[i],packed_out[i],splits[i]);
            } else if(mode=="sweep"||mode=="layout") {
                auto original=direct(false);
                auto packed_out=direct(true);
                parity(original,packed_out,1);
                for(int splits:{2,4,8,16}) if(splits<=k/64) {
                    original=split(splits,false);
                    packed_out=split(splits,true);
                    parity(original,packed_out,splits);
                }
            } else {
                if(want("k10")) direct(false);
                if(want("k11")) split(default_splits,false);
                if(want("k12")) {
                    direct(true);
                    split(default_splits,true);
                }
            }
#endif
        }
        printf("W_GB/s = packed weight+scale bytes (incl. K12 tail padding) / time, not measured DRAM bandwidth; GF/s = useful 2*M*K/time.\n");
        printf("speedup is relative to first passing row. res. = theoretical resident CTAs/SM; quant_NRMSE vs FP32.\n");
        return b.ok?EXIT_SUCCESS:EXIT_FAILURE;
    } catch(const std::exception& e) { fprintf(stderr,"%s\n",e.what());return EXIT_FAILURE; }
}
