#pragma once
#include "mma_layout.h"
#ifdef ENABLE_MMA
// K10: native block-scaled FP4 MMA, sm_121a. One warp produces 16 rows.
// We replicate the vector across the 8 columns of the MMA instruction;
// only column zero is useful. This is deliberately a GEMV, not a GEMM.
// K11 uses the same instruction with split-K to increase the CTA count.
__global__ void k10_mma(const uint32_t *a, const uint32_t *sa,
                         const uint32_t *x, const uint32_t *sx, float *y, int m, int k) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane=threadIdx.x%32, group=lane/4, t=lane%4;
    int r0=warp*16+group, r1=r0+8;
    if (warp*16>=m) return; // warp-uniform, partial rows zero padded below

    int tiles=k/64, first=tiles*blockIdx.y/gridDim.y;
    int end=tiles*(blockIdx.y+1)/gridDim.y;
    float c0=0,c1=0,c2=0,c3=0;
    for (int tile=first;tile<end;++tile) {
        size_t off=size_t(tile)*8+t;
        uint32_t a0=0,a1=0,a2=0,a3=0, as=0;
        if (r0<m) {
            const uint32_t *r=a+size_t(r0)*(k/8)+off;
            a0=r[0]; a2=r[4];
        }
        if (r1<m) {
            const uint32_t *r=a+size_t(r1)*(k/8)+off;
            a1=r[0]; a3=r[4];
        }
        // Selector {0,0}: quad lanes 0 and 1 supply the four scale
        // bytes for the upper and lower eight rows respectively.
        int sr=t==0 ? r0 : r1;
        if (t<2 && sr<m) as=sa[size_t(sr)*(k/64)+tile];
        uint32_t b0=x[off], b1=x[off+4], bs=sx[tile];
        // Fragment mapping: PTX ISA 9.0, mma.m16n8k64, E2M1.
        // Full warp executes in convergence; no Hopper WGMMA or SM100 tcgen05.
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(as),"r"(bs));
    }
    // C/D fragment: lane t=0 owns column zero for both rows.
    size_t out=size_t(blockIdx.y)*m;
    if (!t) {
        if (r0<m) y[out+r0]=c0;
        if (r1<m) y[out+r1]=c2;
    }
}

// K12: same MMA, tile partitions and output mapping as K10/K11, but
// weight fragments and scale words are physically stored in warp order.
// A lane reads four consecutive packed words at a 16-byte aligned address.
// Across a warp the 32 fragments occupy a contiguous 512-byte range;
// scale providers (quad lanes 0,1) access the remaining 64 bytes.
__global__ void k12_mma_tiled(const MmaATile *a,
                              const uint32_t *x, const uint32_t *sx,
                              float *y, int m, int k) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane=threadIdx.x%32, group=lane/4, t=lane%4;
    int r0=warp*16+group, r1=r0+8;
    if (warp*16>=m) return;

    int tiles=k/64, first=tiles*blockIdx.y/gridDim.y;
    int end=tiles*(blockIdx.y+1)/gridDim.y;
    const MmaATile *row=a+size_t(warp)*tiles;
    float c0=0,c1=0,c2=0,c3=0;
    for(int tile=first;tile<end;++tile) {
        const MmaATile &at=row[tile];
        // The entire fragment is consumed by MMA. Verify in SASS whether
        // nvcc emits the expected single 128-bit load.
        uint4 w=*reinterpret_cast<const uint4*>(at.lane[lane]);
        uint32_t as=t<2 ? at.scale[2*group+t] : 0;
        size_t off=size_t(tile)*8+t;
        uint32_t b0=x[off], b1=x[off+4], bs=sx[tile];
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
            : "r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),"r"(b0),"r"(b1),"r"(as),"r"(bs));
    }
    size_t out=size_t(blockIdx.y)*m;
    if(!t) {
        if(r0<m) y[out+r0]=c0;
        if(r1<m) y[out+r1]=c2;
    }
}

__global__ void k11_finish(const float *partial, float *y, int m, int splits) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if (r>=m) return;
    float sum=0;
    for (int i=0;i<splits;++i) sum+=partial[size_t(i)*m+r];
    y[r]=sum;
}
#endif
