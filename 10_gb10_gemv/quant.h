#pragma once
#include <cmath>
#include <cstdint>
#include <algorithm>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

// Educational formats, row major. Every packed word stores eight values,
// with the first value in the least-significant nibble.
HD inline int q4_decode(uint32_t w, int i) {
    return int((w >> (4*i)) & 15u) - 8; // offset binary, not two's complement
}

HD inline float fp4_decode(unsigned v) {
    // E2M1 finite values: 0, .5, 1, 1.5, 2, 3, 4, 6.
    int e = (v >> 1) & 3, m = v & 1;
    float a = e == 0 ? 0.5f*m : float((2+m) << (e-1))*0.5f;
    return v & 8 ? -a : a;
}

HD inline float e4m3_decode(unsigned v) {
    int e = (v >> 3) & 15, m = v & 7;
    // Input is finite (code 0x7f/0xff is not produced by the encoder).
    float a = e ? ldexpf(float(8+m), e-10) : ldexpf(float(m), -9);
    return v & 128 ? -a : a;
}

// Nearest representable finite positive E4M3, ties to even.
inline unsigned e4m3_positive(float a) {
    if (a >= 448.0f) return 126;
    if (a <= 0) return 0;
    unsigned lo = 0, hi = 126;
    while (hi-lo > 1) {
        unsigned mid = (lo+hi)/2;
        if (e4m3_decode(mid) < a) lo = mid; else hi = mid;
    }
    float dl = a-e4m3_decode(lo), dh = e4m3_decode(hi)-a;
    return dl < dh || (dl == dh && !(lo & 1)) ? lo : hi;
}
inline uint8_t fp8_encode(float a) {
    return uint8_t(e4m3_positive(fabsf(a)) | (std::signbit(a) ? 128 : 0));
}

inline unsigned fp4_encode(float a) {
    float x = fabsf(a);
    unsigned best = 0;
    for (unsigned i=1; i<8; ++i) {
        float d = fabsf(x-fp4_decode(i)), b = fabsf(x-fp4_decode(best));
        if (d < b || (d == b && !(i & 1))) best = i;
    }
    return best | (std::signbit(a) ? 8 : 0);
}

// A 32-element symmetric INT4 group with one FP32 scale. Range [-7,7].
// Offset-binary encoding reserves the -8 value (not emitted here).
inline void quant_q4(const float *a, uint32_t *q, float *s, int k) {
    for (int j=0; j<k; j+=32) {
        float mx = 0;
        for (int i=0; i<32; ++i) mx = std::max(mx, fabsf(a[j+i]));
        float scale = mx == 0 ? 1 : mx/7;
        s[j/32] = scale;
        for (int w=0; w<4; ++w) {
            uint32_t word = 0;
            for (int i=0; i<8; ++i) {
                int v = std::clamp(int(roundf(a[j+8*w+i]/scale)), -7, 7);
                word |= uint32_t(v+8) << (4*i);
            }
            q[j/8+w] = word;
        }
    }
}

// NVFP4-compatible operand numbers: E2M1 with one UE4M3 scale per 16
// elements; tensor-level scale is fixed to 1 in this exercise.
// Four scale bytes are packed in a word per K=64 tile.
inline void quant_nvfp4(const float *a, uint32_t *q, uint32_t *s, int k) {
    for (int j=0; j<k; j+=64) {
        uint32_t scales = 0;
        for (int g=0; g<4; ++g) {
            int b = j+16*g;
            float mx = 0;
            for (int i=0; i<16; ++i) mx = std::max(mx, fabsf(a[b+i]));
            unsigned code = mx == 0 ? 0 : std::max(1u, e4m3_positive(mx/6));
            scales |= uint32_t(code) << (8*g);
            float scale = e4m3_decode(code);
            for (int w=0; w<2; ++w) {
                uint32_t word = 0;
                for (int i=0; i<8; ++i) {
                    unsigned v = scale == 0 ? 0 : fp4_encode(a[b+8*w+i]/scale);
                    word |= uint32_t(v) << (4*i);
                }
                q[b/8+w] = word;
            }
        }
        s[j/64] = scales;
    }
}
HD inline float nv_scale(uint32_t s, int group) {
    return e4m3_decode((s >> (8*group)) & 255u);
}
HD inline float nv_value(const uint32_t *q, const uint32_t *s, int j) {
    return fp4_decode((q[j/8] >> (4*(j%8))) & 15u)
           * nv_scale(s[j/64], (j%64)/16);
}
#undef HD
