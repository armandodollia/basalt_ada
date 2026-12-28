// src/kernels/cpu/exl3_avx512.cpp - the EXL3 rows on AVX-512 (F + BW + VL + DQ).  See exl3_cpu.hpp for the format
// and exl3_avx2.cpp for the table math; this widens the trellis state decode and dot product to 512 bits (16 states
// per register instead of 8), computing the exact same integers and float chain as the AVX2 and scalar kernels.
// Compiled for AVX-512 VNNI without VBMI and reached behind cpu_avx512_novbmi_ok(), so nothing here can fault on an older CPU.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <cstdlib>
#include <immintrin.h>
#include <type_traits>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#include "exl3_avx512_tables.hpp"

// bytesum(state * mul1) of 16 states, as int32 in [0, 1020] (the - 510 of the weight is taken from the block's sums once)
BASALT_FORCEINLINE __m512i weights16(__m512i st) {
    const __m512i x = _mm512_mullo_epi32(st, _mm512_set1_epi32((int) kExl3Mul1));
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), x, _mm512_set1_epi8(1));
}

BASALT_FORCEINLINE __m256i fold512(__m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

BASALT_FORCEINLINE void reduce8(const __m256i (&acc)[8], __m256i& lo, __m256i& hi) {
    __m256i q[2];
    for (int h = 0; h < 2; ++h) {
        const __m256i* x = acc + 4 * h;
        const __m256i b01 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[0], x[1]), _mm256_unpackhi_epi32(x[0], x[1]));
        const __m256i b23 = _mm256_add_epi32(_mm256_unpacklo_epi32(x[2], x[3]), _mm256_unpackhi_epi32(x[2], x[3]));
        q[h] = _mm256_add_epi32(_mm256_unpacklo_epi64(b01, b23), _mm256_unpackhi_epi64(b01, b23));
    }
    lo = _mm256_permute2x128_si256(q[0], q[1], 0x20);
    hi = _mm256_permute2x128_si256(q[0], q[1], 0x31);
}

using ActivationTile = std::remove_extent_t<decltype(Exl3Act::qp)>;

// Sums of the eight tiles of a block for group (lo, hi), per token.  Each int32 lane adds 16 products of a weight in
// [0, 1020] and an int16 in [-32767, 32767], and the fold adds two lanes: at most 1,069,514,880, under INT32_MAX / 2.
// One accumulator a token: a tile's state decode takes longer than vpdpwssd's latency, so more would only add sums.
template<int NT, int SH, bool FirstGroup>
BASALT_FORCEINLINE void group_sums(const uint8_t* tp, size_t tile, const Chunk512& lo, const Chunk512& hi,
                                   const ActivationTile* const (&qp)[NT], __m256i (&blk)[NT][8], int g) {
    const ChunkRegs512 rlo = load_chunk512(lo), rhi = load_chunk512(hi);
    __m512i acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
    for (int i = 0; i < 8; ++i, tp += tile) {
        __m512i v0, v1;
        windows512<SH, FirstGroup>(tp, tile, lo, hi, v0, v1);
        const __m512i w01 = _mm512_packs_epi32(weights16(states16(v0, rlo)), weights16(states16(v1, rhi)));
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm512_dpwssd_epi32(acc[t], w01, _mm512_load_si512((const __m512i*) qp[t][i]));
    }
    for (int t = 0; t < NT; ++t) blk[t][g] = fold512(acc[t]);
}

template<int NT, int SH>
void rows_nt_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const Tables512& tb = tables512(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            const ActivationTile* qp[NT];
            for (int t = 0; t < NT; ++t) qp[t] = &a[t]->qp[8 * b];
            __m256i blk[NT][8];
            group_sums<NT, SH, true>(bp, tile, tb.c[0], tb.c[1], qp, blk, 0);
            for (int g = 1; g < 8; ++g) group_sums<NT, SH, false>(bp, tile, tb.c[2 * g], tb.c[2 * g + 1], qp, blk, g);
            for (int t = 0; t < NT; ++t) {
                __m256i s0, s1;
                reduce8(blk[t], s0, s1);
                const __m256 d = _mm256_set1_ps(a[t]->d[b]);
                const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a[t]->qs[b] * 510u));
                facc[t][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, c510)), d, facc[t][0]);
                facc[t][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, c510)), d, facc[t][1]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256 kinv = _mm256_set1_ps(kExl3KInv), off = _mm256_set1_ps(a[t]->off);
            _mm256_storeu_ps(out[t] + 16 * band, _mm256_fmadd_ps(facc[t][0], kinv, off));
            _mm256_storeu_ps(out[t] + 16 * band + 8, _mm256_fmadd_ps(facc[t][1], kinv, off));
        }
    }
}

template<int SH>
void rows_sh_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_nt_512<1, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 2: rows_nt_512<2, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 3: rows_nt_512<3, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 4: rows_nt_512<4, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 5: rows_nt_512<5, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 6: rows_nt_512<6, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 7: rows_nt_512<7, SH>(k2, w, n_in, a, out, r0, r1); break;
        default: rows_nt_512<8, SH>(k2, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void rows_avx512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    const int sh = tables512(k2).share;
    if (sh == 4) rows_sh_512<4>(k2, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) rows_sh_512<2>(k2, w, n_in, a, nt, out, r0, r1);
    else rows_sh_512<1>(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
