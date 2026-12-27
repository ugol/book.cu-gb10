#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "quant.h"

__device__ __forceinline__ float warp_sum(float s) {
    for (int d=16; d>0; d/=2) s += __shfl_down_sync(0xffffffffu,s,d);
    return s;
}

// K1: one thread per output row. Poor inter-lane coalescing.
__global__ void k1_naive(const float *a, const float *x, float *y, int m, int k) {
    int row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row >= m) return;
    float s = 0;
    for (int j=0; j<k; ++j) s = fmaf(a[size_t(row)*k+j],x[j],s);
    y[row] = s;
}

// K2: one warp per row, scalar coalesced loads and shuffle reduction.
__global__ void k2_warp(const float *a, const float *x, float *y, int m, int k) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane = threadIdx.x%32;
    if (row >= m) return;
    float s = 0;
    const float *r = a+size_t(row)*k;
    for (int j=lane; j<k; j+=32) s = fmaf(r[j],x[j],s);
    s = warp_sum(s);
    if (!lane) y[row] = s;
}

// K3: same mapping, 128-bit vectorized loads (K divisible by 64).
__global__ void k3_float4(const float *a, const float *x, float *y, int m, int k) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane = threadIdx.x%32;
    if (row >= m) return;
    auto r = reinterpret_cast<const float4*>(a+size_t(row)*k);
    auto v = reinterpret_cast<const float4*>(x);
    float s0=0,s1=0,s2=0,s3=0;
    for (int j=lane; j<k/4; j+=32) {
        float4 w=r[j], t=v[j];
        s0=fmaf(w.x,t.x,s0); s1=fmaf(w.y,t.y,s1);
        s2=fmaf(w.z,t.z,s2); s3=fmaf(w.w,t.w,s3);
    }
    float s = warp_sum((s0+s1)+(s2+s3));
    if (!lane) y[row] = s;
}

// K4: half2 storage/load, convert to FP32 before FMA; no half accumulator.
__global__ void k4_half2(const __half *a, const float *x, float *y, int m, int k) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane = threadIdx.x%32;
    if (row >= m) return;
    auto r = reinterpret_cast<const __half2*>(a+size_t(row)*k);
    auto v = reinterpret_cast<const float2*>(x);
    float s0=0,s1=0;
    for (int j=lane; j<k/2; j+=32) {
        float2 w=__half22float2(r[j]), t=v[j];
        s0=fmaf(w.x,t.x,s0); s1=fmaf(w.y,t.y,s1);
    }
    float s=warp_sum(s0+s1);
    if (!lane) y[row]=s;
}

// K5: FP8 E4M3 weights, FP32 activation and accumulation.
__global__ void k5_fp8(const uint8_t *a, const float *x, float *y, int m, int k) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (row >= m) return;
    const uint8_t *r=a+size_t(row)*k;
    float s=0;
    for (int j=lane; j<k; j+=32) {
        __nv_fp8_e4m3 w; w.__x=r[j];
        s=fmaf(float(w),x[j],s);
    }
    s=warp_sum(s);
    if (!lane) y[row]=s;
}

// K6: one lane handles 8 packed INT4 values. Fused dequantization.
__global__ void k6_int4(const uint32_t *a, const float *sc, const float *x,
                        float *y, int m, int k) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (row>=m) return;
    const uint32_t *r=a+size_t(row)*(k/8);
    const float *s=sc+size_t(row)*(k/32);
    float acc=0;
    for (int j=lane; j<k/8; j+=32) {
        uint32_t w=r[j]; float local=0;
        #pragma unroll
        for (int i=0;i<8;++i) local=fmaf(float(q4_decode(w,i)),x[8*j+i],local);
        acc=fmaf(local,s[j/4],acc);
    }
    acc=warp_sum(acc);
    if (!lane) y[row]=acc;
}

// K7/K8: each lane consumes a whole 32-element quantization group via
// one aligned 128-bit load. The same kernel permits full-grid (K7)
// and SM-count-limited grid-stride scheduling (K8).
__global__ void k7_int4_vec(const uint32_t *a, const float *sc, const float *x,
                            float *y, int m, int k) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    int stride=gridDim.x*(blockDim.x/32);
    for (int row=warp; row<m; row+=stride) {
        auto r=reinterpret_cast<const uint4*>(a+size_t(row)*(k/8));
        const float *s=sc+size_t(row)*(k/32);
        float acc=0;
        for (int g=lane; g<k/32; g+=32) {
            uint4 v=r[g];
            uint32_t w[4]={v.x,v.y,v.z,v.w};
            float local=0;
            #pragma unroll
            for (int j=0;j<4;++j) {
                #pragma unroll
                for (int i=0;i<8;++i)
                    local=fmaf(float(q4_decode(w[j],i)),x[32*g+8*j+i],local);
            }
            acc=fmaf(local,s[g],acc);
        }
        acc=warp_sum(acc);
        if (!lane) y[row]=acc;
    }
}

// K9: both inputs NVFP4; CUDA core reference for the native MMA kernel.
__global__ void k9_nvfp4(const uint32_t *a, const uint32_t *sa,
                         const uint32_t *x, const uint32_t *sx, float *y, int m, int k) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (row>=m) return;
    const uint32_t *r=a+size_t(row)*(k/8), *sr=sa+size_t(row)*(k/64);
    float acc=0;
    for (int j=lane;j<k/8;j+=32) {
        uint32_t aw=r[j], bw=x[j]; float v=0;
        #pragma unroll
        for (int i=0;i<8;++i)
            v=fmaf(fp4_decode((aw>>(4*i))&15),fp4_decode((bw>>(4*i))&15),v);
        int g=(j%8)/2;
        acc=fmaf(v,nv_scale(sr[j/8],g)*nv_scale(sx[j/8],g),acc);
    }
    acc=warp_sum(acc);
    if (!lane) y[row]=acc;
}
