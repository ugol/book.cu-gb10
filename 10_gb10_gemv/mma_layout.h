#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// One warp's A operand for mma.m16n8k64, plus its 16 UE4M3 scale words.
// Lane-major fragments: 32 lanes * 16 bytes, followed by 16 * 4 bytes.
// This is a private inference layout, not a checkpoint format.
struct alignas(16) MmaATile {
    uint32_t lane[32][4];
    uint32_t scale[16];
};
static_assert(sizeof(MmaATile)==576);
static_assert(alignof(MmaATile)==16);
static_assert(offsetof(MmaATile,scale)==512);

// Input: already quantized, row-major NVFP4. Reorder bits, never requantize.
// Tiles are [row tile][K tile]. Missing rows in the last tile are zero padded.
// K must be a positive multiple of 64, as enforced by the runner.
inline std::vector<MmaATile> pack_mma_a(const uint32_t *q, const uint32_t *s,
                                        int m, int k) {
    int kt=k/64, mt=(m+15)/16;
    std::vector<MmaATile> packed(size_t(mt)*kt); // zero-initialized padding
    for(int r=0;r<m;++r) {
        int rt=r/16, row=r%16, group=row%8, half=row/8;
        const uint32_t *w=q+size_t(r)*(k/8);
        const uint32_t *sc=s+size_t(r)*kt;
        for(int tile=0;tile<kt;++tile) {
            auto &dst=packed[size_t(rt)*kt+tile];
            for(int t=0;t<4;++t) {
                auto &reg=dst.lane[4*group+t];
                reg[half]=w[8*tile+t];
                reg[half+2]=w[8*tile+t+4];
            }
            // Quad lanes 0 and 1 supply scales for rows g and g+8.
            dst.scale[2*group+half]=sc[tile];
        }
    }
    return packed;
}
