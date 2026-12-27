#include "quant.h"
#include "mma_layout.h"
#include <cassert>
#include <cstdio>
#include <array>
#include <vector>
#include <random>

// CPU-only tests with explicit expected values. No CUDA headers needed.
int main() {
    const float fp4[8]={0,.5f,1,1.5f,2,3,4,6};
    for(unsigned i=0;i<8;++i) {
        assert(fp4_decode(i)==fp4[i]);
        assert(fp4_decode(i|8)==-fp4[i]);
        assert(fp4_encode(fp4[i])==i);
        if(i) assert(fp4_encode(-fp4[i])==(i|8));
    }
    assert(fp4_encode(.25f)==0);
    assert(fp4_encode(.75f)==2);
    assert(fp4_encode(100)==7);
    assert(e4m3_decode(1)==1.0f/512);
    assert(e4m3_decode(8)==1.0f/64);
    assert(e4m3_decode(0x38)==1);
    assert(e4m3_decode(0x7e)==448);
    for(unsigned i=0;i<127;++i) {
        assert(fp8_encode(e4m3_decode(i))==i);
        if(i) assert(fp8_encode(-e4m3_decode(i))==(i|128));
    }
    for(unsigned i=0;i<126;++i) {
        float mid=(e4m3_decode(i)+e4m3_decode(i+1))/2;
        assert(e4m3_positive(mid)==(i%2?i+1:i));
    }

    std::array<float,128> a{};
    std::array<uint32_t,16> q{};
    std::array<float,4> qs{};
    std::array<uint32_t,2> fs{};
    // Exact representable Q4 groups at several scales, including zeros.
    for(int j=0;j<128;++j) a[j]=float(j%15-7)*float(j/32);
    quant_q4(a.data(),q.data(),qs.data(),128);
    assert(qs[0]==1);
    assert(q[0]==0x88888888u);
    for(int j=0;j<128;++j) assert(q4_decode(q[j/8],j%8)*qs[j/32]==a[j]);
    // Exact known word and nibble ordering.
    for(int j=0;j<32;++j) a[j]=float(j%8);
    quant_q4(a.data(),q.data(),qs.data(),32);
    assert(q[0]==0xfedcba98u && qs[0]==1);

    // Independent NVFP4 scale and nibble ordering test. 16 values share scale.
    for(int j=0;j<128;++j) {
        float scale=float((j/16)%4);
        a[j]=(j%16<8?1:-1)*fp4[j%8]*scale;
    }
    quant_nvfp4(a.data(),q.data(),fs.data(),128);
    assert(fs[0]==0x44403800u); // UE4M3 codes for [0,1,2,3]
    assert(q[2]==0x76543210u);
    assert(q[3]==0xfedcba98u);
    assert(fs[0]==fs[1]);
    for(int j=0;j<128;++j) assert(nv_value(q.data(),fs.data(),j)==a[j]);

    // Random nonrepresentable groups: verify Q4 error <= half a step,
    // verify NVFP4 nearest code using independently enumerated E2M1 levels.
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> d(-4,4);
    for(int trial=0;trial<1000;++trial) {
        for(auto &v:a) v=d(rng);
        quant_q4(a.data(),q.data(),qs.data(),128);
        for(int j=0;j<128;++j)
            assert(fabsf(q4_decode(q[j/8],j%8)*qs[j/32]-a[j])<=qs[j/32]*0.50001f);
        quant_nvfp4(a.data(),q.data(),fs.data(),128);
        for(int j=0;j<128;++j) {
            float s=nv_scale(fs[j/64],(j%64)/16);
            float e=fabsf(nv_value(q.data(),fs.data(),j)-a[j]);
            for(float v:fp4) {
                assert(e<=fabsf(v*s-a[j])+1e-6f);
                assert(e<=fabsf(-v*s-a[j])+1e-6f);
            }
        }
    }

    // CPU-side conservation test for PTX m16n8k64 operand mapping.
    int seen_a[16][64]={}, seen_b[64][8]={}, seen_c[16][8]={};
    for(int lane=0;lane<32;++lane) {
        int g=lane/4,t=lane%4;
        for(int reg=0;reg<4;++reg)
            for(int i=0;i<8;++i)
                ++seen_a[g+8*(reg%2)][32*(reg/2)+8*t+i];
        for(int reg=0;reg<2;++reg)
            for(int i=0;i<8;++i)
                ++seen_b[32*reg+8*t+i][g];
        for(int i=0;i<4;++i)
            ++seen_c[g+8*(i/2)][2*t+(i%2)];
    }
    for(auto &r:seen_a) for(int v:r) assert(v==1);
    for(auto &r:seen_b) for(int v:r) assert(v==1);
    for(auto &r:seen_c) for(int v:r) assert(v==1);
    // Check bit-exact tile repacking by reconstructing every source word
    // and scale through an independent lane-to-row mapping. Include several
    // tiles in each dimension and every kind of tail row.
    int layout_cases=0;
    for(int m:{1,8,15,16,17,31,32,33,65,129}) for(int k:{64,128,192,1024}) {
        int kt=k/64, mt=(m+15)/16;
        std::vector<uint32_t> qw(size_t(m)*k/8), sw(size_t(m)*kt);
        for(auto &v:qw) v=rng();
        for(auto &v:sw) v=rng();
        auto packed=pack_mma_a(qw.data(),sw.data(),m,k);
        assert(packed.size()==size_t(mt)*kt);
        std::vector<int> seen_q(qw.size()),seen_s(sw.size());
        for(int rt=0;rt<mt;++rt) for(int tile=0;tile<kt;++tile) {
            const auto &v=packed[size_t(rt)*kt+tile];
            assert(reinterpret_cast<uintptr_t>(&v)%16==0);
            for(int lane=0;lane<32;++lane) {
                assert(reinterpret_cast<uintptr_t>(v.lane[lane])%16==0);
                for(int reg=0;reg<4;++reg) {
                    int r=16*rt+lane/4+8*(reg%2);
                    int w=8*tile+(lane%4)+4*(reg/2);
                    if(r<m) {
                        size_t i=size_t(r)*(k/8)+w;
                        assert(v.lane[lane][reg]==qw[i]);
                        ++seen_q[i];
                    } else assert(v.lane[lane][reg]==0);
                }
                int t=lane%4;
                if(t<2) {
                    int r=rt*16+lane/4+8*t;
                    uint32_t scale=v.scale[2*(lane/4)+t];
                    if(r<m) {
                        size_t i=size_t(r)*kt+tile;
                        assert(scale==sw[i]);
                        ++seen_s[i];
                    } else assert(scale==0);
                }
            }
        }
        for(int i:seen_q) assert(i==1);
        for(int i:seen_s) assert(i==1);
        ++layout_cases;
    }
    printf("PASS: K12 bit-exact MMA tile packing, padding and alignment (%d cases)\n",layout_cases);
    puts("PASS: E2M1/E4M3 codes and rounding, INT4/NVFP4 packing, 1000 random groups, MMA fragment coverage");
}
