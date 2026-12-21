// src/quant/sk_codecs.cpp - Native .strata v1.0 S_K codecs & AVX-512 VNNI / AVX2 / Scalar dot products
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(STRATA_SK_TIER_NS)
#define STRATA_SK_NS_OPEN namespace strata::quant::sk::STRATA_SK_TIER_NS {
#define STRATA_SK_NS_CLOSE }
#else
#define STRATA_SK_NS_OPEN namespace strata::quant::sk {
#define STRATA_SK_NS_CLOSE }
#endif

// Runtime-tiered x86 build (STRATA_SK_X86_TIERS, set by the CMake of the engines): this file is compiled four times, through the wrappers
// sk_codecs_base.cpp / x86/sk_codecs_avx2.cpp / x86/sk_codecs_avx512.cpp / x86/sk_codecs_avx512nov.cpp (AVX-512 F/BW without VNNI), each with its own
// instruction-set flags and its own namespace (strata::quant::sk::base / ::avx2 / ::avx512 / ::avx512nov), and sk_dispatch.cpp picks one from strata::quant::caps() at run time.  So a CPU without AVX2
// never executes an AVX2 instruction of this file (the SIGILL class of #6618), and no -march=native build host leaks wider code into the base
// tier (STRATA_SK_TIER_BASE forces plain C++).  The tier files are built with -ffp-contract=off: the float steps are the base tier's
// operations in the base tier's order, and the integer sums are exact in every tier, so the S_K dot products are BIT-identical across tiers.
// Without STRATA_SK_X86_TIERS (hy4flash, Metal, the SYCL script) the file is one compile-time-selected TU in strata::quant::sk, as before.
#if defined(STRATA_SK_TIER_BASE)
// plain C++ (no SIMD include)
#elif defined(STRATA_SK_TIER_AVX512)
#include <immintrin.h>
#define STRATA_SK_AVX512_VNNI 1
#elif defined(STRATA_SK_TIER_AVX512NOV)
// AVX-512 F/BW/VL/DQ WITHOUT VNNI (Skylake-SP / Cascade Lake-less CPUs): the AVX2 tier plus the 16-token zmm token-lane kernel
#include <immintrin.h>
#define STRATA_SK_AVX2 1
#define STRATA_SK_AVX512BW 1
#elif defined(STRATA_SK_TIER_AVX2)
#include <immintrin.h>
#define STRATA_SK_AVX2 1
#elif defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#define STRATA_SK_AVX512_VNNI 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define STRATA_SK_AVX2 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#endif
#define STRATA_SK_NEON_DOTPROD 1
#endif

STRATA_SK_NS_OPEN
namespace {

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t e = 127 - 14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// Exact match to S125_CODEBOOK in tools/squant/codecs.py
alignas(64) constexpr int8_t kS125Codebook[32][4] = {
    {-1, -1, -1, -1}, {-1, -1, -1,  1}, {-1, -1,  1, -1}, {-1, -1,  1,  1},
    {-1,  1, -1, -1}, {-1,  1, -1,  1}, {-1,  1,  1, -1}, {-1,  1,  1,  1},
    { 1, -1, -1, -1}, { 1, -1, -1,  1}, { 1, -1,  1, -1}, { 1, -1,  1,  1},
    { 1,  1, -1, -1}, { 1,  1, -1,  1}, { 1,  1,  1, -1}, { 1,  1,  1,  1},
    { 2,  0,  0,  0}, {-2,  0,  0,  0}, { 0,  2,  0,  0}, { 0, -2,  0,  0},
    { 0,  0,  2,  0}, { 0,  0, -2,  0}, { 0,  0,  0,  2}, { 0,  0,  0, -2},
    { 0,  0,  0,  0}, { 2,  2,  0,  0}, {-2, -2,  0,  0}, { 0,  0,  2,  2},
    { 0,  0, -2, -2}, { 2, -2,  0,  0}, { 0,  0,  2, -2}, { 2,  0,  2,  0},
};

struct Trit5Table {
    int8_t v[256][5]{};
    constexpr Trit5Table() {
        for (int b = 0; b < 243; ++b) {
            int x = b;
            for (int j = 0; j < 5; ++j) {
                v[b][j] = static_cast<int8_t>((x % 3) - 1);
                x /= 3;
            }
        }
    }
};
constexpr Trit5Table kT5{};

#if defined(STRATA_SK_NEON_DOTPROD)
static inline bool sk_has_neon_dp() noexcept {
    static const bool v = []() {
#if defined(__linux__)
        return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__ARM_FEATURE_DOTPROD) || defined(__APPLE__)
        return true;
#else
        return false;
#endif
    }();
    return v;
}
#if !defined(__ARM_FEATURE_DOTPROD) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("+dotprod")))
#endif
static inline int32_t dot_u8_i8_64_neon_dp(const uint8_t* w, const int8_t* x) noexcept {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vld1q_u8(w + 0)), vld1q_s8(x + 0));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vld1q_u8(w + 16)), vld1q_s8(x + 16));
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vld1q_u8(w + 32)), vld1q_s8(x + 32));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vld1q_u8(w + 48)), vld1q_s8(x + 48));
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}
#if !defined(__ARM_FEATURE_DOTPROD) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("+dotprod")))
#endif
static inline int32_t dot_i8_i8_64_neon_dp(const int8_t* w, const int8_t* x) noexcept {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    acc0 = vdotq_s32(acc0, vld1q_s8(w + 0), vld1q_s8(x + 0));
    acc1 = vdotq_s32(acc1, vld1q_s8(w + 16), vld1q_s8(x + 16));
    acc0 = vdotq_s32(acc0, vld1q_s8(w + 32), vld1q_s8(x + 32));
    acc1 = vdotq_s32(acc1, vld1q_s8(w + 48), vld1q_s8(x + 48));
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}
#endif

inline int32_t dot_u8_i8_64(const uint8_t* w, const int8_t* x) noexcept {
#if defined(STRATA_SK_AVX512_VNNI)
    __m512i vw = _mm512_loadu_si512(w);
    __m512i vx = _mm512_loadu_si512(x);
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), vw, vx);
    return _mm512_reduce_add_epi32(acc);
#elif defined(STRATA_SK_AVX2)
    __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32));
    __m256i p0 = _mm256_maddubs_epi16(w0, x0);
    __m256i p1 = _mm256_maddubs_epi16(w1, x1);
    __m256i ones = _mm256_set1_epi16(1);
    __m256i s = _mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones));
    __m128i lo = _mm256_castsi256_si128(s);
    __m128i hi = _mm256_extracti128_si256(s, 1);
    __m128i a = _mm_add_epi32(lo, hi);
    a = _mm_hadd_epi32(a, a);
    a = _mm_hadd_epi32(a, a);
    return _mm_cvtsi128_si32(a);
#elif defined(STRATA_SK_NEON_DOTPROD)
    if (sk_has_neon_dp()) return dot_u8_i8_64_neon_dp(w, x);
    int32_t s = 0;
    for (int i = 0; i < 64; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
#else
    int32_t s = 0;
    for (int i = 0; i < 64; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
#endif
}

inline int32_t dot_i8_i8_64(const int8_t* w, const int8_t* x) noexcept {
#if defined(STRATA_SK_AVX512_VNNI)
    // Shift w from [-127..127] to u8 [1..255] via XOR 0x80 (or add 128), then subtract 128*sum(x)
    __m512i vw = _mm512_loadu_si512(w);
    __m512i vx = _mm512_loadu_si512(x);
    __m512i bias = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i vwu = _mm512_xor_si512(vw, bias);  // w + 128 in u8
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), vwu, vx);
    __m512i sumx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(1), vx);
    return _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, _mm512_slli_epi32(sumx, 7)));   // acc - 128 * sumx, one reduction
#elif defined(STRATA_SK_AVX2)
    // |w| as u8 against sign(x, w): the product of each pair stays within int16 (|w| <= 128, |x| <= 127), so VPMADDUBSW is exact
    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32));
    const __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x0, w0));
    const __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x1, w1));
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i s = _mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones));
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    a = _mm_hadd_epi32(a, a);
    a = _mm_hadd_epi32(a, a);
    return _mm_cvtsi128_si32(a);
#elif defined(STRATA_SK_NEON_DOTPROD)
    if (sk_has_neon_dp()) return dot_i8_i8_64_neon_dp(w, x);
    int32_t s = 0;
    for (int i = 0; i < 64; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
#else
    int32_t s = 0;
    for (int i = 0; i < 64; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
#endif
}

#if defined(STRATA_SK_AVX2)
// AVX2 unpackers (the integer results are the same as the scalar loops': exact).  16 bytes of 2-bit fields -> 64 u8 in two ymm
// (element 4i + k = bits 2k..2k+1 of byte i); 32 bytes of nibbles -> 64 u8 (element 2i = low nibble of byte i); 8 bytes = 64 flag bits
// (element j <- bit j) -> `value` in the flagged bytes of two ymm.
inline void sk_avx2_2bit_16(const uint8_t* p, __m256i& u0, __m256i& u1) noexcept {
    const __m128i v  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i a0 = _mm_and_si128(v, m3);
    const __m128i a1 = _mm_and_si128(_mm_srli_epi16(v, 2), m3);
    const __m128i a2 = _mm_and_si128(_mm_srli_epi16(v, 4), m3);
    const __m128i a3 = _mm_and_si128(_mm_srli_epi16(v, 6), m3);
    const __m128i p01l = _mm_unpacklo_epi8(a0, a1), p01h = _mm_unpackhi_epi8(a0, a1);
    const __m128i p23l = _mm_unpacklo_epi8(a2, a3), p23h = _mm_unpackhi_epi8(a2, a3);
    u0 = _mm256_set_m128i(_mm_unpackhi_epi16(p01l, p23l), _mm_unpacklo_epi16(p01l, p23l));
    u1 = _mm256_set_m128i(_mm_unpackhi_epi16(p01h, p23h), _mm_unpacklo_epi16(p01h, p23h));
}
inline void sk_avx2_nibbles_32(const uint8_t* p, __m256i& u0, __m256i& u1) noexcept {
    const __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i lo  = _mm256_and_si256(v, m0f);
    const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
    const __m256i ul  = _mm256_unpacklo_epi8(lo, hi);
    const __m256i uh  = _mm256_unpackhi_epi8(lo, hi);
    u0 = _mm256_permute2x128_si256(ul, uh, 0x20);
    u1 = _mm256_permute2x128_si256(ul, uh, 0x31);
}
inline void sk_avx2_flag_bytes_8(const uint8_t* p8, int value, __m256i& f0, __m256i& f1) noexcept {
    const __m256i t = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8)));
    const __m256i idx0 = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i idx1 = _mm256_setr_epi8(4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i sel = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i val = _mm256_set1_epi8(static_cast<char>(value));
    f0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(t, idx0), sel), sel), val);
    f1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(t, idx1), sel), sel), val);
}
#endif

inline void unpack_s2k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX512_VNNI)
    // Load 64 bytes (256 x 2-bit values): unpack 4 lanes of 64 bytes in 8 instructions!
    const __m512i v = _mm512_loadu_si512(pl);
    const __m512i m3 = _mm512_set1_epi8(0x03);
    // Group order: byte i holds q[4i+0..3]; use 16-byte lane-wise shift-and-mask then interleave,
    // OR unpack 16 bytes -> 64 bytes via 4x _mm512_cvtepu8_epi32 + shifts!
    for (int c = 0; c < 4; ++c) {
        __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + c * 16));
        __m512i w = _mm512_cvtepu8_epi32(b16);  // 16 x uint32 (each holds 4 x 2-bit weights)
        __m512i q0 = _mm512_and_si512(w, _mm512_set1_epi32(0x03));
        __m512i q1 = _mm512_and_si512(_mm512_srli_epi32(w, 2), _mm512_set1_epi32(0x03));
        __m512i q2 = _mm512_and_si512(_mm512_srli_epi32(w, 4), _mm512_set1_epi32(0x03));
        __m512i q3 = _mm512_srli_epi32(w, 6);
        __m512i packed = _mm512_or_si512(
            _mm512_or_si512(q0, _mm512_slli_epi32(q1, 8)),
            _mm512_or_si512(_mm512_slli_epi32(q2, 16), _mm512_slli_epi32(q3, 24)));
        _mm512_storeu_si512(q + c * 64, packed);
    }
    (void)v; (void)m3;
#elif defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1;
        sk_avx2_2bit_16(pl + c * 16, u0, u1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), u0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), u1);
    }
#else
    for (int i = 0; i < 64; ++i) {
        const uint8_t b = pl[i];
        q[4 * i + 0] = b & 0x03u;
        q[4 * i + 1] = (b >> 2) & 0x03u;
        q[4 * i + 2] = (b >> 4) & 0x03u;
        q[4 * i + 3] = (b >> 6) & 0x03u;
    }
#endif
}

inline void unpack_s3k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX512_VNNI)
    unpack_s2k_sb(pl, q);
    const uint8_t* p_hi = pl + 64;
    const __m512i bit4 = _mm512_set1_epi8(4);
    for (int c = 0; c < 4; ++c) {
        uint64_t mask64;
        std::memcpy(&mask64, p_hi + c * 8, 8);
        __m512i vq = _mm512_loadu_si512(q + c * 64);
        vq = _mm512_mask_or_epi32(vq, static_cast<__mmask16>(0), vq, vq); // no-op, use byte mask below
        __m512i hi = _mm512_maskz_mov_epi8(static_cast<__mmask64>(mask64), bit4);
        _mm512_storeu_si512(q + c * 64, _mm512_or_si512(vq, hi));
    }
#elif defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1, f0, f1;
        sk_avx2_2bit_16(pl + c * 16, u0, u1);
        sk_avx2_flag_bytes_8(pl + 64 + c * 8, 4, f0, f1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), _mm256_or_si256(u0, f0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), _mm256_or_si256(u1, f1));
    }
#else
    const uint8_t* p_lo = pl;
    const uint8_t* p_hi = pl + 64;
    for (int i = 0; i < 64; ++i) {
        const uint8_t b = p_lo[i];
        q[4 * i + 0] = b & 0x03u;
        q[4 * i + 1] = (b >> 2) & 0x03u;
        q[4 * i + 2] = (b >> 4) & 0x03u;
        q[4 * i + 3] = (b >> 6) & 0x03u;
    }
    for (int i = 0; i < 32; ++i) {
        const uint8_t h = p_hi[i];
        for (int b = 0; b < 8; ++b) {
            q[8 * i + b] |= static_cast<uint8_t>(((h >> b) & 1u) << 2);
        }
    }
#endif
}

inline void unpack_s4k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX512_VNNI)
    for (int c = 0; c < 4; ++c) {
        __m256i b32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + c * 32));
        __m512i w = _mm512_cvtepu8_epi16(b32);  // 32 x uint16
        __m512i q0 = _mm512_and_si512(w, _mm512_set1_epi16(0x000F));
        __m512i q1 = _mm512_slli_epi16(_mm512_srli_epi16(w, 4), 8);
        _mm512_storeu_si512(q + c * 64, _mm512_or_si512(q0, q1));
    }
#elif defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1;
        sk_avx2_nibbles_32(pl + c * 32, u0, u1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), u0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), u1);
    }
#else
    for (int i = 0; i < 128; ++i) {
        const uint8_t b = pl[i];
        q[2 * i + 0] = b & 0x0Fu;
        q[2 * i + 1] = (b >> 4) & 0x0Fu;
    }
#endif
}

inline void unpack_s5k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX512_VNNI)
    unpack_s4k_sb(pl, q);
    const uint8_t* p_hi = pl + 128;
    const __m512i bit16 = _mm512_set1_epi8(16);
    for (int c = 0; c < 4; ++c) {
        uint64_t mask64;
        std::memcpy(&mask64, p_hi + c * 8, 8);
        __m512i vq = _mm512_loadu_si512(q + c * 64);
        __m512i hi = _mm512_maskz_mov_epi8(static_cast<__mmask64>(mask64), bit16);
        _mm512_storeu_si512(q + c * 64, _mm512_or_si512(vq, hi));
    }
#elif defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1, f0, f1;
        sk_avx2_nibbles_32(pl + c * 32, u0, u1);
        sk_avx2_flag_bytes_8(pl + 128 + c * 8, 16, f0, f1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), _mm256_or_si256(u0, f0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), _mm256_or_si256(u1, f1));
    }
#else
    const uint8_t* p_lo = pl;
    const uint8_t* p_hi = pl + 128;
    for (int i = 0; i < 128; ++i) {
        const uint8_t b = p_lo[i];
        q[2 * i + 0] = b & 0x0Fu;
        q[2 * i + 1] = (b >> 4) & 0x0Fu;
    }
    for (int i = 0; i < 32; ++i) {
        const uint8_t h = p_hi[i];
        for (int b = 0; b < 8; ++b) {
            q[8 * i + b] |= static_cast<uint8_t>(((h >> b) & 1u) << 4);
        }
    }
#endif
}

inline void unpack_s6k_sb(const uint8_t* pl, uint8_t q[256]) noexcept {
#if defined(STRATA_SK_AVX512_VNNI)
    unpack_s4k_sb(pl, q);
    alignas(64) uint8_t hi[256];
    unpack_s2k_sb(pl + 128, hi);
    for (int c = 0; c < 4; ++c) {
        __m512i vq = _mm512_loadu_si512(q + c * 64);
        __m512i vh = _mm512_slli_epi16(_mm512_loadu_si512(hi + c * 64), 4);
        vh = _mm512_and_si512(vh, _mm512_set1_epi8(0x30));
        _mm512_storeu_si512(q + c * 64, _mm512_or_si512(vq, vh));
    }
#elif defined(STRATA_SK_AVX2)
    for (int c = 0; c < 4; ++c) {
        __m256i u0, u1, h0, h1;
        sk_avx2_nibbles_32(pl + c * 32, u0, u1);
        sk_avx2_2bit_16(pl + 128 + c * 16, h0, h1);   // fields 0..3 in every byte: a 16-bit shift by 4 moves no bit across a byte
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64), _mm256_or_si256(u0, _mm256_slli_epi16(h0, 4)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 64 + 32), _mm256_or_si256(u1, _mm256_slli_epi16(h1, 4)));
    }
#else
    const uint8_t* p_lo = pl;
    const uint8_t* p_hi = pl + 128;
    for (int i = 0; i < 128; ++i) {
        const uint8_t b = p_lo[i];
        q[2 * i + 0] = b & 0x0Fu;
        q[2 * i + 1] = (b >> 4) & 0x0Fu;
    }
    for (int i = 0; i < 64; ++i) {
        const uint8_t h = p_hi[i];
        q[4 * i + 0] |= static_cast<uint8_t>((h & 0x03u) << 4);
        q[4 * i + 1] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
        q[4 * i + 2] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
        q[4 * i + 3] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
    }
#endif
}

inline void unpack_s15_sb(const uint8_t* pl, int8_t q[256]) noexcept {
    for (int i = 0; i < 51; ++i) {
        const int8_t* t = kT5.v[pl[i]];
        q[5 * i + 0] = t[0];
        q[5 * i + 1] = t[1];
        q[5 * i + 2] = t[2];
        q[5 * i + 3] = t[3];
        q[5 * i + 4] = t[4];
    }
    q[255] = kT5.v[pl[51]][0];
}

inline void unpack_s125_sb(const uint8_t* pl, int8_t q[256], float fine[4]) noexcept {
    for (int g = 0; g < 8; ++g) {
        const uint8_t* p = pl + g * 5;
        const uint64_t bits40 =
            (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) |
            ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32);
        for (int j = 0; j < 8; ++j) {
            const uint32_t idx = static_cast<uint32_t>((bits40 >> (5 * j)) & 0x1Fu);
            const int8_t* c = kS125Codebook[idx];
            const int base = (g * 8 + j) * 4;
            q[base + 0] = c[0];
            q[base + 1] = c[1];
            q[base + 2] = c[2];
            q[base + 3] = c[3];
        }
    }
    const uint8_t f0 = pl[40], f1 = pl[41];
    fine[0] = 0.5f + static_cast<float>(f0 & 0x0Fu) / 15.0f;
    fine[1] = 0.5f + static_cast<float>((f0 >> 4) & 0x0Fu) / 15.0f;
    fine[2] = 0.5f + static_cast<float>(f1 & 0x0Fu) / 15.0f;
    fine[3] = 0.5f + static_cast<float>((f1 >> 4) & 0x0Fu) / 15.0f;
}

}  // namespace

const char* active_sk_isa() noexcept {
#if defined(STRATA_SK_AVX512_VNNI)
    return "avx512-vnni";
#elif defined(STRATA_SK_AVX2)
    return "avx2";
#elif defined(STRATA_SK_NEON_DOTPROD)
    return sk_has_neon_dp() ? "neon-dotprod" : "scalar";
#else
    return "scalar";
#endif
}

void quantize_q8_1_g64(const float* x, BlockQ8_1_G64* out, size_t n) noexcept {
    const size_t nb = n / SUB_G;
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * SUB_G;
        float amax = 0.0f;
        for (int i = 0; i < SUB_G; ++i) {
            amax = std::max(amax, std::fabs(xb[i]));
        }
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int32_t sum = 0;
        for (int i = 0; i < SUB_G; ++i) {
            int v = static_cast<int>(std::nearbyintf(xb[i] * inv));
            v = std::clamp(v, -127, 127);
            out[b].qs[i] = static_cast<int8_t>(v);
            sum += v;
        }
        out[b].d = d;
        out[b].s = d * static_cast<float>(sum);
    }
}

void fwht64_f32(const float* in, float* out, size_t n) noexcept {
    const size_t nb = n / 64;
    constexpr float kInv8 = 0.125f;
    for (size_t b = 0; b < nb; ++b) {
        float tmp[64];
        std::memcpy(tmp, in + b * 64, 64 * sizeof(float));
        for (int len = 1; len < 64; len <<= 1) {
            for (int i = 0; i < 64; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float u = tmp[i + j];
                    const float v = tmp[i + j + len];
                    tmp[i + j] = u + v;
                    tmp[i + j + len] = u - v;
                }
            }
        }
        float* dst = out + b * 64;
        for (int i = 0; i < 64; ++i) dst[i] = tmp[i] * kInv8;
    }
}

void dequant_sk_row(const uint8_t* raw, SkCode code, float* out, size_t n) noexcept {
    const size_t n_sb = n / QK_S;
    const size_t sb_b = superblock_bytes(code);
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, 2);
        const float D = fp16_to_fp32(d_bits);
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        float* dst = out + s * QK_S;

        if (code == SkCode::S8_K) {
            const int8_t* q = reinterpret_cast<const int8_t*>(pl);
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                for (int i = 0; i < SUB_G; ++i) {
                    dst[g * SUB_G + i] = static_cast<float>(q[g * SUB_G + i]) * eff;
                }
            }
        } else if (code == SkCode::S1_5) {
            alignas(64) int8_t q[256];
            unpack_s15_sb(pl, q);
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                for (int i = 0; i < SUB_G; ++i) {
                    dst[g * SUB_G + i] = static_cast<float>(q[g * SUB_G + i]) * eff;
                }
            }
        } else if (code == SkCode::S1_25) {
            alignas(64) int8_t q[256];
            float fine[4];
            unpack_s125_sb(pl, q, fine);
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                for (int i = 0; i < SUB_G; ++i) {
                    dst[g * SUB_G + i] = static_cast<float>(q[g * SUB_G + i]) * eff;
                }
            }
        } else {
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            switch (code) {
                case SkCode::S2_K: unpack_s2k_sb(pl, q); half = 1.5f;  break;
                case SkCode::S3_K: unpack_s3k_sb(pl, q); half = 3.5f;  break;
                case SkCode::S4_K: unpack_s4k_sb(pl, q); half = 7.5f;  break;
                case SkCode::S5_K: unpack_s5k_sb(pl, q); half = 15.5f; break;
                case SkCode::S6_K: unpack_s6k_sb(pl, q); half = 31.5f; break;
                default: return;
            }
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                for (int i = 0; i < SUB_G; ++i) {
                    dst[g * SUB_G + i] = (static_cast<float>(q[g * SUB_G + i]) - half) * eff;
                }
            }
        }
    }
}


#if defined(STRATA_SK_AVX2)
// One super-block (4 sub-groups of 64) x one token for the S2_K..S6_K path.  The four integer dots share ONE reduction (a hadd tree) instead of
// four separate horizontal sums; the per-group float steps are exactly the scalar loop's operations in its order (no FMA: this file is built
// -ffp-contract=off), so the result is bit-identical to the scalar loop.  The integer sums are exact in any order.
inline __m128 sk_eff4_avx2(float D, const uint8_t* u) noexcept {
    uint32_t u4;
    std::memcpy(&u4, u, 4);
    const __m128 uf = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(u4))));
    return _mm_mul_ps(_mm_set1_ps(D), _mm_div_ps(uf, _mm_set1_ps(255.0f)));
}

inline void sk_sb_terms_avx2(const uint8_t* q, const BlockQ8_1_G64* const xp[4], __m128 effv, float half, float tt[4]) noexcept {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i sg[4];
    for (int g = 0; g < 4; ++g) {
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + g * SUB_G));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + g * SUB_G + 32));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[g]->qs));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[g]->qs + 32));
        sg[g] = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones),
                                 _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones));
    }
    const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(sg[0], sg[1]), _mm256_hadd_epi32(sg[2], sg[3]));
    const __m128i isum = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    const __m128 d = _mm_setr_ps(xp[0]->d, xp[1]->d, xp[2]->d, xp[3]->d);
    const __m128 xs4 = _mm_setr_ps(xp[0]->s, xp[1]->s, xp[2]->s, xp[3]->s);
    _mm_storeu_ps(tt, _mm_mul_ps(effv, _mm_sub_ps(_mm_mul_ps(d, _mm_cvtepi32_ps(isum)), _mm_mul_ps(_mm_set1_ps(half), xs4))));
}

inline float sk_sb_u8_avx2(const uint8_t* q, const BlockQ8_1_G64* xb, __m128 effv, float half, float acc) noexcept {
    const BlockQ8_1_G64* const xp[4] = {xb, xb + 1, xb + 2, xb + 3};
    float tt[4];
    sk_sb_terms_avx2(q, xp, effv, half, tt);
    acc += tt[0];
    acc += tt[1];
    acc += tt[2];
    acc += tt[3];
    return acc;
}
#endif

#if defined(STRATA_SK_AVX2)
// ---- Token-lane ("outer-product") kernel for S2_K..S6_K ---------------------------------------------------------------------------------------
// The activations of a tile of up to 16 tokens are re-packed ONCE per call into blocks of W tokens (W = 8 with ymm, 16 with zmm): for every 4
// consecutive K values (one dword) the W tokens' 4 bytes sit side by side (one vector), and the Q8_1 scales d / sums s of the W tokens sit side by
// side as floats.  A weight dword is then broadcast (vpbroadcastd) and VPMADDUBSW'd against that vector: each 32-bit lane is one TOKEN, so there is
// no horizontal reduction at all, and the per-group float steps (cvt, d*isum - half*s, *eff, += in group order) run on W tokens per instruction with
// exactly the scalar loop's operations per token (no FMA: the tier files are -ffp-contract=off), i.e. bit-identical to the base tier.  R weight
// rows share every x load, NB token blocks share every weight broadcast.
//
// Why the int16 additions cannot saturate: a VPMADDUBSW lane holds a pair w0*x0 + w1*x1 with w in [0, qmax] (u8 code) and |x| <= 128 (an int8),
// so |lane| <= 2*qmax*128; CH such lanes are added in int16 (VPADDW wraps, but this bound keeps every partial sum exact) before one VPMADDWD(.,1)
// widens to int32:
//   S2_K qmax  3: CH=16 -> 16*2*3*128  = 12288;  S3_K qmax  7: CH=16 -> 16*2*7*128  = 28672;  S4_K qmax 15: CH=8 -> 8*2*15*128  = 30720;
//   S5_K qmax 31: CH=4  -> 4*2*31*128  = 31744;  S6_K qmax 63: CH=2 -> 2*2*63*128  = 32256     (all <= 32767; every partial sum is bounded by the
// same products).  A group has 16 dwords and CH divides 16; the chunks are widened and added in int32 (exact).  sk_tier_test checks the worst
// cases (all codes at qmax against +127 / -127 / -128 activations) bit for bit against the scalar tier.
struct SkV256 {
    using I = __m256i;
    using F = __m256;
    static constexpr int W = 8;
    static I set1_i32(int32_t v) noexcept { return _mm256_set1_epi32(v); }
    static I load_i(const void* p) noexcept { return _mm256_load_si256(reinterpret_cast<const __m256i*>(p)); }
    static I maddubs(I w, I x) noexcept { return _mm256_maddubs_epi16(w, x); }
    static I add16(I a, I b) noexcept { return _mm256_add_epi16(a, b); }
    static I widen(I a) noexcept { return _mm256_madd_epi16(a, _mm256_set1_epi16(1)); }
    static I add32(I a, I b) noexcept { return _mm256_add_epi32(a, b); }
    static F cvt(I a) noexcept { return _mm256_cvtepi32_ps(a); }
    static F loadf(const float* p) noexcept { return _mm256_load_ps(p); }
    static F zerof() noexcept { return _mm256_setzero_ps(); }
    static F set1f(float v) noexcept { return _mm256_set1_ps(v); }
    static F mul(F a, F b) noexcept { return _mm256_mul_ps(a, b); }
    static F sub(F a, F b) noexcept { return _mm256_sub_ps(a, b); }
    static F add(F a, F b) noexcept { return _mm256_add_ps(a, b); }
    static void storef(float* p, F a) noexcept { _mm256_store_ps(p, a); }
};
#if defined(STRATA_SK_AVX512BW)
// AVX-512 F/BW without VNNI: the same operations on 16 tokens per instruction (VPMADDUBSW / VPMADDWD / VPADDW are AVX512BW, the rest AVX512F).
struct SkV512 {
    using I = __m512i;
    using F = __m512;
    static constexpr int W = 16;
    static I set1_i32(int32_t v) noexcept { return _mm512_set1_epi32(v); }
    static I load_i(const void* p) noexcept { return _mm512_load_si512(p); }
    static I maddubs(I w, I x) noexcept { return _mm512_maddubs_epi16(w, x); }
    static I add16(I a, I b) noexcept { return _mm512_add_epi16(a, b); }
    static I widen(I a) noexcept { return _mm512_madd_epi16(a, _mm512_set1_epi16(1)); }
    static I add32(I a, I b) noexcept { return _mm512_add_epi32(a, b); }
    static F cvt(I a) noexcept { return _mm512_cvtepi32_ps(a); }
    static F loadf(const float* p) noexcept { return _mm512_load_ps(p); }
    static F zerof() noexcept { return _mm512_setzero_ps(); }
    static F set1f(float v) noexcept { return _mm512_set1_ps(v); }
    static F mul(F a, F b) noexcept { return _mm512_mul_ps(a, b); }
    static F sub(F a, F b) noexcept { return _mm512_sub_ps(a, b); }
    static F add(F a, F b) noexcept { return _mm512_add_ps(a, b); }
    static void storef(float* p, F a) noexcept { _mm512_store_ps(p, a); }
};
#endif

// Weight layouts of the token-lane kernel.  The dot product does not care in which ORDER the 256 K values of a super-block are held, as long as the
// weight dword and the activation dword broadcast against it cover the same K values: so the unpackers do not interleave back to natural order but
// stop at "planes" (the fields of a packed byte stay in separate vectors), and the activation re-pack (sk_pack_tokens, once per call) applies the same
// permutation.  Layout 0 = natural order (q[e]).  Layout 1 (S2_K, S3_K): plane k (0..3) holds the elements e = 4i + k at byte i of q + 64k, so the dword
// kd = 4k + j of group g is q + 64k + 16g + 4j and holds e = 64g + 16j + 4b + k (b = byte in the dword).  Layout 2 (S4_K): plane k (0..1) holds
// e = 2B + k at byte B of q + 128k, so the dword kd = 8k + j of group g is q + 128k + 32g + 4j and holds e = 64g + 8j + 2b + k.
template <int LAY>
inline size_t sk_q_dword_off(int g, int kd) noexcept {
    if constexpr (LAY == 1) return static_cast<size_t>(kd >> 2) * 64 + g * 16 + (kd & 3) * 4;
    else if constexpr (LAY == 2) return static_cast<size_t>(kd >> 3) * 128 + g * 32 + (kd & 7) * 4;
    else return static_cast<size_t>(g) * 64 + kd * 4;
}
template <int LAY>
inline int sk_x_byte_idx(int kd, int b) noexcept {   // position within the 64-element group of byte b of activation dword kd
    if constexpr (LAY == 1) return 16 * (kd & 3) + 4 * b + (kd >> 2);
    else if constexpr (LAY == 2) return 8 * (kd & 7) + 2 * b + (kd >> 3);
    else return 4 * kd + b;
}

#if defined(STRATA_SK_AVX512BW)
// 2-bit planes (S2_K; S3_K adds the flag bit 4 of element 8B + j from bit j of byte B of the 32 flag bytes), as zmm: VPTESTMB gives the byte mask directly.
template <bool HI>
inline void sk_unpack_planes_a(const uint8_t* pl, uint8_t* q) noexcept {
    const __m512i v = _mm512_loadu_si512(pl);
    const __m512i m3 = _mm512_set1_epi8(3);
    __m512i p0 = _mm512_and_si512(v, m3);
    __m512i p1 = _mm512_and_si512(_mm512_srli_epi16(v, 2), m3);
    __m512i p2 = _mm512_and_si512(_mm512_srli_epi16(v, 4), m3);
    __m512i p3 = _mm512_and_si512(_mm512_srli_epi16(v, 6), m3);
    if constexpr (HI) {
        const __m512i h = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 64)));
        const __m512i dup = _mm512_or_si512(h, _mm512_slli_epi16(h, 8));   // lane i = flag byte i >> 1
        const __m512i four = _mm512_set1_epi8(4);
        p0 = _mm512_mask_add_epi8(p0, _mm512_test_epi8_mask(dup, _mm512_set1_epi16(static_cast<short>((16 << 8) | 1))), p0, four);
        p1 = _mm512_mask_add_epi8(p1, _mm512_test_epi8_mask(dup, _mm512_set1_epi16(static_cast<short>((32 << 8) | 2))), p1, four);
        p2 = _mm512_mask_add_epi8(p2, _mm512_test_epi8_mask(dup, _mm512_set1_epi16(static_cast<short>((64 << 8) | 4))), p2, four);
        p3 = _mm512_mask_add_epi8(p3, _mm512_test_epi8_mask(dup, _mm512_set1_epi16(static_cast<short>((128 << 8) | 8))), p3, four);
    }
    _mm512_store_si512(q, p0);
    _mm512_store_si512(q + 64, p1);
    _mm512_store_si512(q + 128, p2);
    _mm512_store_si512(q + 192, p3);
}
inline void sk_unpack_planes_b(const uint8_t* pl, uint8_t* q) noexcept {   // S4_K: low / high nibble planes of the 128 bytes
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int c = 0; c < 2; ++c) {
        const __m512i v = _mm512_loadu_si512(pl + c * 64);
        _mm512_store_si512(q + c * 64, _mm512_and_si512(v, m0f));
        _mm512_store_si512(q + 128 + c * 64, _mm512_and_si512(_mm512_srli_epi16(v, 4), m0f));
    }
}
#else
template <bool HI>
inline void sk_unpack_planes_a(const uint8_t* pl, uint8_t* q) noexcept {
    const __m256i m3 = _mm256_set1_epi8(3);
    for (int h = 0; h < 2; ++h) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 32 * h));
        __m256i p0 = _mm256_and_si256(v, m3);
        __m256i p1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m3);
        __m256i p2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m3);
        __m256i p3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m3);
        if constexpr (HI) {
            const __m128i h16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 64 + 16 * h));
            const __m256i dup = _mm256_set_m128i(_mm_unpackhi_epi8(h16, h16), _mm_unpacklo_epi8(h16, h16));   // lane i = flag byte (32h + i) >> 1
            const __m256i four = _mm256_set1_epi8(4);
            const __m256i k0 = _mm256_set1_epi16(static_cast<short>((16 << 8) | 1)), k1 = _mm256_set1_epi16(static_cast<short>((32 << 8) | 2));
            const __m256i k2 = _mm256_set1_epi16(static_cast<short>((64 << 8) | 4)), k3 = _mm256_set1_epi16(static_cast<short>((128 << 8) | 8));
            p0 = _mm256_or_si256(p0, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(dup, k0), k0), four));
            p1 = _mm256_or_si256(p1, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(dup, k1), k1), four));
            p2 = _mm256_or_si256(p2, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(dup, k2), k2), four));
            p3 = _mm256_or_si256(p3, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(dup, k3), k3), four));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(q + 32 * h), p0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q + 64 + 32 * h), p1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q + 128 + 32 * h), p2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q + 192 + 32 * h), p3);
    }
}
inline void sk_unpack_planes_b(const uint8_t* pl, uint8_t* q) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (int c = 0; c < 4; ++c) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + c * 32));
        _mm256_store_si256(reinterpret_cast<__m256i*>(q + c * 32), _mm256_and_si256(v, m0f));
        _mm256_store_si256(reinterpret_cast<__m256i*>(q + 128 + c * 32), _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f));
    }
}
#endif

struct SkXPack {
    std::vector<uint8_t> raw;
    const uint8_t* xq = nullptr;   // [blk][sub][kd 0..15][W tokens x 4 B]   (64 B aligned)
    const float* xd = nullptr;     // [blk][sub][W tokens]
    const float* xs = nullptr;     // [blk][sub][W tokens]
    size_t nsub = 0;
    size_t blk_q = 0, blk_f = 0;   // per-block strides: bytes of xq, floats of xd / xs
    int nblk = 0;
};

template <int LAY>
inline void sk_pack_tokens(const BlockQ8_1_G64* x, size_t x_stride, size_t m_tile, size_t ncols, int W, SkXPack& P) {
    const size_t nsub = ncols / SUB_G;
    const int nblk = static_cast<int>((m_tile + W - 1) / W);
    const size_t blk_q = nsub * 16 * static_cast<size_t>(W) * 4, blk_f = nsub * static_cast<size_t>(W);
    const size_t q_bytes = static_cast<size_t>(nblk) * blk_q, f_bytes = static_cast<size_t>(nblk) * blk_f * sizeof(float);
    P.raw.assign(q_bytes + 2 * f_bytes + 128, 0);
    uint8_t* base = P.raw.data() + ((64 - (reinterpret_cast<uintptr_t>(P.raw.data()) & 63)) & 63);
    uint8_t* xq = base;
    float* xd = reinterpret_cast<float*>(base + q_bytes);
    float* xs = reinterpret_cast<float*>(base + q_bytes + f_bytes);
    for (int b = 0; b < nblk; ++b) {
        for (size_t sub = 0; sub < nsub; ++sub) {
            for (int t = 0; t < W; ++t) {
                const size_t tok = static_cast<size_t>(b) * W + t;
                if (tok >= m_tile) break;   // padding lanes stay zero
                const BlockQ8_1_G64& blk = x[tok * x_stride + sub];
                uint8_t* dst = xq + b * blk_q + sub * 16 * W * 4 + t * 4;
                for (int kd = 0; kd < 16; ++kd) {
                    if constexpr (LAY == 0) {
                        std::memcpy(dst + kd * W * 4, blk.qs + kd * 4, 4);
                    } else {
                        for (int bb = 0; bb < 4; ++bb) dst[kd * W * 4 + bb] = static_cast<uint8_t>(blk.qs[sk_x_byte_idx<LAY>(kd, bb)]);
                    }
                }
                xd[b * blk_f + sub * W + t] = blk.d;
                xs[b * blk_f + sub * W + t] = blk.s;
            }
        }
    }
    P.xq = xq; P.xd = xd; P.xs = xs; P.nsub = nsub; P.nblk = nblk; P.blk_q = blk_q; P.blk_f = blk_f;
}

// R weight rows (or row pairs) x all token blocks of P (NB of them at a time, P.nblk % NB == 0) over n_sb super-blocks; the R rows are unpacked once per
// super-block and reused for every token block.  `spr` = sub-groups per output row (SIZE_MAX for a plain row: every group goes to accumulator 0; for a row
// pair, groups >= spr belong to the second row and read the activation group G - spr).  The next block of R units is prefetched while this one computes.
constexpr int SK_MAX_BLK = 4;   // token blocks per tile (W tokens each): 32 tokens with ymm, 16..32 with zmm

template <class V, int LAY, int R, int NBT, int NB, int CH>
inline void sk_outer_rows(const uint8_t* const* rows, size_t unit_bytes, SkCode code, size_t n_sb, size_t sb_b, size_t spr, const SkXPack& P,
                          typename V::F (*acc)[2][SK_MAX_BLK]) noexcept {
    constexpr int W = V::W;
    float half_f = 0.0f;
    switch (code) {
        case SkCode::S2_K: half_f = 1.5f; break;
        case SkCode::S3_K: half_f = 3.5f; break;
        case SkCode::S4_K: half_f = 7.5f; break;
        case SkCode::S5_K: half_f = 15.5f; break;
        default: half_f = 31.5f; break;
    }
    const typename V::F halfv = V::set1f(half_f);
    for (size_t s = 0; s < n_sb; ++s) {
        for (int r = 0; r < R; ++r)   // (a prefetch past the end of the weights is harmless)
            for (size_t off = 0; off < sb_b + 63; off += 64) _mm_prefetch(reinterpret_cast<const char*>(rows[r]) + R * unit_bytes + s * sb_b + off, _MM_HINT_T0);
        alignas(64) uint8_t q[R][256];
        alignas(16) float eff[R][4];
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = rows[r] + s * sb_b;
            uint16_t d_bits;
            std::memcpy(&d_bits, blk, 2);
            _mm_store_ps(eff[r], sk_eff4_avx2(fp16_to_fp32(d_bits), blk + 2));
            const uint8_t* pl = blk + 6;
            if constexpr (LAY == 1) {
                if (code == SkCode::S3_K) sk_unpack_planes_a<true>(pl, q[r]); else sk_unpack_planes_a<false>(pl, q[r]);
            } else if constexpr (LAY == 2) {
                sk_unpack_planes_b(pl, q[r]);
            } else {
                if (code == SkCode::S5_K) unpack_s5k_sb(pl, q[r]); else unpack_s6k_sb(pl, q[r]);
            }
        }
        for (int g = 0; g < NUM_SUB; ++g) {
            const size_t G = s * NUM_SUB + g;
            const int dest = G >= spr ? 1 : 0;
            const size_t xg = dest ? G - spr : G;
            for (int b0 = 0; b0 < NBT; b0 += NB) {
                typename V::I I[R][NB];
#pragma GCC unroll 16
                for (int c = 0; c < 16 / CH; ++c) {
                    typename V::I a[R][NB];
#pragma GCC unroll 16
                    for (int d = 0; d < CH; ++d) {
                        const int kd = c * CH + d;
                        typename V::I xv[NB];
                        for (int b = 0; b < NB; ++b) xv[b] = V::load_i(P.xq + (b0 + b) * P.blk_q + (xg * 16 + kd) * (W * 4));
                        for (int r = 0; r < R; ++r) {
                            int32_t wd;
                            std::memcpy(&wd, q[r] + sk_q_dword_off<LAY>(g, kd), 4);
                            const typename V::I wb = V::set1_i32(wd);
                            for (int b = 0; b < NB; ++b) {
                                const typename V::I p = V::maddubs(wb, xv[b]);
                                a[r][b] = d == 0 ? p : V::add16(a[r][b], p);
                            }
                        }
                    }
                    for (int r = 0; r < R; ++r)
                        for (int b = 0; b < NB; ++b) {
                            const typename V::I w32 = V::widen(a[r][b]);
                            I[r][b] = c == 0 ? w32 : V::add32(I[r][b], w32);
                        }
                }
                typename V::F dv[NB], sv[NB];
                for (int b = 0; b < NB; ++b) {
                    dv[b] = V::loadf(P.xd + (b0 + b) * P.blk_f + xg * W);
                    sv[b] = V::loadf(P.xs + (b0 + b) * P.blk_f + xg * W);
                }
                for (int r = 0; r < R; ++r) {
                    const typename V::F ev = V::set1f(eff[r][g]);
                    for (int b = 0; b < NB; ++b) {
                        const typename V::F term = V::mul(ev, V::sub(V::mul(dv[b], V::cvt(I[r][b])), V::mul(halfv, sv[b])));
                        acc[r][dest][b0 + b] = V::add(acc[r][dest][b0 + b], term);
                    }
                }
            }
        }
    }
}

// Units [u_begin, u_end) in blocks of R (rows, or row pairs when `paired`) for the token tile in P; results to out (the tile's first token):
// gemm out[tok * nrows + unit], paired out[tok * nrows + 2 * unit + dest].
template <class V, int LAY, int R, int NBT, int NB, int CH>
inline void sk_outer_blocks(const uint8_t* weights, SkCode code, size_t unit_bytes, size_t n_sb, size_t sb_b, size_t spr, bool paired, const SkXPack& P,
                            float* out, size_t nrows, size_t m_tile, size_t u_begin, size_t u_end) noexcept {
    constexpr int W = V::W;
    for (size_t u = u_begin; u + R <= u_end; u += R) {
        const uint8_t* rows[R];
        for (int r = 0; r < R; ++r) rows[r] = weights + (u + r) * unit_bytes;
        typename V::F acc[R][2][SK_MAX_BLK];
        for (int r = 0; r < R; ++r)
            for (int d = 0; d < 2; ++d)
                for (int b = 0; b < NBT; ++b) acc[r][d][b] = V::zerof();
        sk_outer_rows<V, LAY, R, NBT, NB, CH>(rows, unit_bytes, code, n_sb, sb_b, spr, P, acc);
        for (int r = 0; r < R; ++r)
            for (int d = 0; d < (paired ? 2 : 1); ++d)
                for (int b = 0; b < NBT; ++b) {
                    alignas(64) float tmp[W];
                    V::storef(tmp, acc[r][d][b]);
                    for (int t = 0; t < W; ++t) {
                        const size_t tok = static_cast<size_t>(b) * W + t;
                        if (tok >= m_tile) break;
                        out[tok * nrows + (paired ? 2 * (u + r) + d : (u + r))] = tmp[t];
                    }
                }
    }
}

template <class V, int LAY, int NBT, int NB, int CH>
inline void sk_outer_all(const uint8_t* weights, SkCode code, size_t units, size_t unit_bytes, size_t n_sb, size_t sb_b, size_t spr, bool paired,
                         const SkXPack& P, float* out, size_t nrows, size_t m_tile) noexcept {
    size_t u = 0;
    for (; u + 4 <= units; u += 4) sk_outer_blocks<V, LAY, 4, NBT, NB, CH>(weights, code, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile, u, u + 4);
    for (; u < units; ++u) sk_outer_blocks<V, LAY, 1, NBT, NB, CH>(weights, code, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile, u, u + 1);
}

// NBT token blocks in the tile (W tokens each; 1..2 with zmm, 1..4 with ymm), processed NB = 2 (even NBT) or 1 at a time.
template <class V, int LAY, int CH>
inline void sk_outer_by_nb(const uint8_t* weights, SkCode code, size_t units, size_t unit_bytes, size_t n_sb, size_t sb_b, size_t spr, bool paired,
                           const SkXPack& P, float* out, size_t nrows, size_t m_tile) noexcept {
    switch (P.nblk) {
        case 1: sk_outer_all<V, LAY, 1, 1, CH>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile); break;
        case 2: sk_outer_all<V, LAY, 2, 2, CH>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile); break;
        default:
            if constexpr (V::W == 8) {
                if (P.nblk == 3) sk_outer_all<V, LAY, 3, 1, CH>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile);
                else sk_outer_all<V, LAY, 4, 2, CH>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile);
            }
            break;
    }
}

template <class V>
inline void sk_outer_by_code(const uint8_t* weights, SkCode code, size_t units, size_t unit_bytes, size_t n_sb, size_t sb_b, size_t spr, bool paired,
                             const SkXPack& P, float* out, size_t nrows, size_t m_tile) noexcept {
    switch (code) {
        case SkCode::S2_K:
        case SkCode::S3_K: sk_outer_by_nb<V, 1, 16>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile); break;
        case SkCode::S4_K: sk_outer_by_nb<V, 2, 8>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile); break;
        case SkCode::S5_K: sk_outer_by_nb<V, 0, 4>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile); break;
        default: sk_outer_by_nb<V, 0, 2>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile); break;
    }
}

inline bool sk_is_u8_code(SkCode c) noexcept { return c == SkCode::S2_K || c == SkCode::S3_K || c == SkCode::S4_K || c == SkCode::S5_K || c == SkCode::S6_K; }

// Tokens per tile: 32 (4 ymm blocks, or 2 zmm blocks).  Measured on the Xeon Gold 6138: a 64-token zmm tile is slower per token than two 32-token tiles
// (S3_K gate/up 4.14 ms vs 2 x 1.8 ms), the unpack that a second tile repeats costs less than that.
constexpr size_t SK_TILE_MAX = 32;

inline void sk_pack_for_code(const BlockQ8_1_G64* xs, size_t x_stride, size_t m_tile, size_t ncols, int W, SkCode code, SkXPack& P) {
    if (code == SkCode::S2_K || code == SkCode::S3_K) sk_pack_tokens<1>(xs, x_stride, m_tile, ncols, W, P);
    else if (code == SkCode::S4_K) sk_pack_tokens<2>(xs, x_stride, m_tile, ncols, W, P);
    else sk_pack_tokens<0>(xs, x_stride, m_tile, ncols, W, P);
}

// One tile (m_tile in 2..SK_TILE_MAX tokens at xs) of a plain-row or row-pair GEMM through the token-lane kernel.
inline void sk_outer_tile(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs, size_t x_stride, size_t units, size_t unit_bytes, size_t n_sb,
                          size_t spr, bool paired, float* out, size_t nrows, size_t m_tile, size_t ncols) {
    SkXPack P;
    const size_t sb_b = superblock_bytes(code);
#if defined(STRATA_SK_AVX512BW)
    if (m_tile > 8) {
        sk_pack_for_code(xs, x_stride, m_tile, ncols, SkV512::W, code, P);
        sk_outer_by_code<SkV512>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile);
        return;
    }
#endif
    sk_pack_for_code(xs, x_stride, m_tile, ncols, SkV256::W, code, P);
    sk_outer_by_code<SkV256>(weights, code, units, unit_bytes, n_sb, sb_b, spr, paired, P, out, nrows, m_tile);
}
#endif

float dot_sk_q8_1_row(const uint8_t* raw, SkCode code, const BlockQ8_1_G64* x, size_t n) noexcept {
    const size_t n_sb = n / QK_S;
    const size_t sb_b = superblock_bytes(code);
    float total = 0.0f;

    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, 2);
        const float D = fp16_to_fp32(d_bits);
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        const BlockQ8_1_G64* xb = x + s * NUM_SUB;

        if (code == SkCode::S8_K) {
            const int8_t* q = reinterpret_cast<const int8_t*>(pl);
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                const int32_t isum = dot_i8_i8_64(q + g * SUB_G, xb[g].qs);
                total += eff * xb[g].d * static_cast<float>(isum);
            }
        } else if (code == SkCode::S1_5) {
            alignas(64) int8_t q[256];
            unpack_s15_sb(pl, q);
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                const int32_t isum = dot_i8_i8_64(q + g * SUB_G, xb[g].qs);
                total += eff * xb[g].d * static_cast<float>(isum);
            }
        } else if (code == SkCode::S1_25) {
            alignas(64) int8_t q[256];
            float fine[4];
            unpack_s125_sb(pl, q, fine);
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                const int32_t isum = dot_i8_i8_64(q + g * SUB_G, xb[g].qs);
                total += eff * xb[g].d * static_cast<float>(isum);
            }
        } else {
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            switch (code) {
                case SkCode::S2_K: unpack_s2k_sb(pl, q); half = 1.5f;  break;
                case SkCode::S3_K: unpack_s3k_sb(pl, q); half = 3.5f;  break;
                case SkCode::S4_K: unpack_s4k_sb(pl, q); half = 7.5f;  break;
                case SkCode::S5_K: unpack_s5k_sb(pl, q); half = 15.5f; break;
                case SkCode::S6_K: unpack_s6k_sb(pl, q); half = 31.5f; break;
                default: return 0.0f;
            }
#if defined(STRATA_SK_AVX2)
            total = sk_sb_u8_avx2(q, xb, sk_eff4_avx2(D, u), half, total);
#else
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                const int32_t isum = dot_u8_i8_64(q + g * SUB_G, xb[g].qs);
                total += eff * (xb[g].d * static_cast<float>(isum) - half * xb[g].s);
            }
#endif
        }
    }
    return total;
}

void gemm_sk_q8_1(
    const uint8_t* weights,
    SkCode code,
    const BlockQ8_1_G64* xs,
    float* out,
    size_t nrows,
    size_t ncols,
    size_t m) noexcept {
    const size_t n_sb = ncols / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t row_bytes = n_sb * sb_b;
    const size_t x_stride = ncols / SUB_G;

#if defined(STRATA_SK_AVX2)
    if (m >= 2 && sk_is_u8_code(code)) {
        // token-lane kernel: tiles of up to SK_TILE_MAX tokens; a single left-over token takes the row-dot path
        for (size_t t0 = 0; t0 < m;) {
            const size_t m_tile = std::min<size_t>(SK_TILE_MAX, m - t0);
            if (m_tile == 1) {
                for (size_t r = 0; r < nrows; ++r) out[t0 * nrows + r] = (dot_sk_q8_1_row)(weights + r * row_bytes, code, xs + t0 * x_stride, ncols);
            } else {
                sk_outer_tile(weights, code, xs + t0 * x_stride, x_stride, nrows, row_bytes, n_sb, SIZE_MAX, false, out + t0 * nrows, nrows, m_tile, ncols);
            }
            t0 += m_tile;
        }
        return;
    }
#endif
    // Decode each weight row once and dot against all m tokens (2x-16x weight reuse; tiled for m > 16)
    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        for (size_t r = 0; r < nrows; ++r) {
            const uint8_t* row = weights + r * row_bytes;
            if (m_tile == 1) {
                out[t0 * nrows + r] = (dot_sk_q8_1_row)(row, code, xs + t0 * x_stride, ncols);   // (f)(...): no ADL, so a tier calls its own copy, not the public dispatcher
                continue;
            }
            float acc[16]{};
            for (size_t s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row + s * sb_b;
                uint16_t d_bits;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32(d_bits);
                const uint8_t* u = blk + 2;
                const uint8_t* pl = blk + 6;

                if (code == SkCode::S8_K) {
                    const int8_t* q = reinterpret_cast<const int8_t*>(pl);
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * x_stride + s * NUM_SUB + g];
                            acc[t] += eff * xb.d * static_cast<float>(dot_i8_i8_64(q + g * SUB_G, xb.qs));
                        }
                    }
                } else if (code == SkCode::S1_5 || code == SkCode::S1_25) {
                    alignas(64) int8_t q[256];
                    float fine[4] = {1.f, 1.f, 1.f, 1.f};
                    if (code == SkCode::S1_5) unpack_s15_sb(pl, q);
                    else unpack_s125_sb(pl, q, fine);
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * x_stride + s * NUM_SUB + g];
                            acc[t] += eff * xb.d * static_cast<float>(dot_i8_i8_64(q + g * SUB_G, xb.qs));
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    switch (code) {
                        case SkCode::S2_K: unpack_s2k_sb(pl, q); half = 1.5f;  break;
                        case SkCode::S3_K: unpack_s3k_sb(pl, q); half = 3.5f;  break;
                        case SkCode::S4_K: unpack_s4k_sb(pl, q); half = 7.5f;  break;
                        case SkCode::S5_K: unpack_s5k_sb(pl, q); half = 15.5f; break;
                        case SkCode::S6_K: unpack_s6k_sb(pl, q); half = 31.5f; break;
                        default: break;
                    }
#if defined(STRATA_SK_AVX2)
                    const __m128 effv = sk_eff4_avx2(D, u);
                    for (size_t t = 0; t < m_tile; ++t)
                        acc[t] = sk_sb_u8_avx2(q, xs + (t0 + t) * x_stride + s * NUM_SUB, effv, half, acc[t]);
#else
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * x_stride + s * NUM_SUB + g];
                            const int32_t isum = dot_u8_i8_64(q + g * SUB_G, xb.qs);
                            acc[t] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
                        }
                    }
#endif
                }
            }
            for (size_t t = 0; t < m_tile; ++t) out[(t0 + t) * nrows + r] = acc[t];
        }
    }
}

namespace {

alignas(64) constexpr float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Exact 2x integer LUT for 1-instruction pshufb / vqtbl1q E2M1 decode (scaled by 0.5f via block scale)
alignas(16) constexpr int8_t kE2M1Lut2xI8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

struct E4M3Table {
    float v[256];
    constexpr E4M3Table() : v{} {
        for (int c = 0; c < 256; ++c) {
            const int exp = (c & 0x7F) >> 3;
            const int man = c & 0x07;
            float val = 0.0f;
            if ((c & 0x7F) == 0x7F) {
                val = 0.0f;  // NaN sentinel guarded in encoder
            } else if (exp == 0) {
                val = static_cast<float>(man) * (1.0f / 512.0f);
            } else {
                const int shift = exp - 7;
                const float base = 1.0f + static_cast<float>(man) * 0.125f;
                float p2 = 1.0f;
                if (shift > 0) {
                    for (int k = 0; k < shift; ++k) p2 *= 2.0f;
                } else if (shift < 0) {
                    for (int k = 0; k < -shift; ++k) p2 *= 0.5f;
                }
                val = base * p2;
            }
            v[c] = (c & 0x80) ? -val : val;
        }
    }
};

constexpr E4M3Table kE4M3Lut{};

inline float ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 5.877471754111438e-39f;  // 2^-127
    if (e == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

}  // namespace

void dequant_sf4_row(
    const uint8_t* packed_e2m1,
    const uint8_t* scales_e4m3,
    float outer_scale,
    float* out,
    size_t ncols) noexcept {
    const size_t n_blk = ncols / 16;
#if defined(STRATA_SK_AVX512_VNNI)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    for (size_t b = 0; b < n_blk; ++b) {
        const __m512 sc = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i idx = _mm_unpacklo_epi8(lo, hi);
        const __m128i w2x = _mm_shuffle_epi8(lut, idx);
        const __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x));
        _mm512_storeu_ps(out + b * 16, _mm512_mul_ps(wf, sc));
    }
#elif defined(STRATA_SK_AVX2)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    for (size_t b = 0; b < n_blk; ++b) {
        const __m256 sc = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i idx = _mm_unpacklo_epi8(lo, hi);
        const __m128i w2x = _mm_shuffle_epi8(lut, idx);
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x, 8)));
        _mm256_storeu_ps(out + b * 16,     _mm256_mul_ps(w0, sc));
        _mm256_storeu_ps(out + b * 16 + 8, _mm256_mul_ps(w1, sc));
    }
#elif defined(STRATA_SK_NEON_DOTPROD)
    const int8x16_t lut = vld1q_s8(kE2M1Lut2xI8);
    const uint8x8_t mask0f = vdup_n_u8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    for (size_t b = 0; b < n_blk; ++b) {
        const float32x4_t sc = vdupq_n_f32(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const uint8x8_t raw = vld1_u8(packed_e2m1 + b * 8);
        const uint8x8_t lo = vand_u8(raw, mask0f);
        const uint8x8_t hi = vshr_n_u8(raw, 4);
        const uint8x8x2_t zp = vzip_u8(lo, hi);
        const uint8x16_t idx = vcombine_u8(zp.val[0], zp.val[1]);
        const int8x16_t w2x = vqtbl1q_s8(lut, idx);
        const int16x8_t wlo = vmovl_s8(vget_low_s8(w2x));
        const int16x8_t whi = vmovl_s8(vget_high_s8(w2x));
        float* dst = out + b * 16;
        vst1q_f32(dst + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wlo))),  sc));
        vst1q_f32(dst + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wlo))), sc));
        vst1q_f32(dst + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(whi))),  sc));
        vst1q_f32(dst + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(whi))), sc));
    }
#else
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = kE4M3Lut.v[scales_e4m3[b]] * outer_scale;
        const uint8_t* p = packed_e2m1 + b * 8;
        float* dst = out + b * 16;
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = p[j];
            dst[2 * j]     = kE2M1Lut[byte & 0x0F] * sc;
            dst[2 * j + 1] = kE2M1Lut[byte >> 4] * sc;
        }
    }
#endif
}

float dot_sf4_f32_row(
    const uint8_t* packed_e2m1,
    const uint8_t* scales_e4m3,
    float outer_scale,
    const float* x,
    size_t ncols) noexcept {
    const size_t n_blk = ncols / 16;
#if defined(STRATA_SK_AVX512_VNNI)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    __m512 vacc = _mm512_setzero_ps();
    for (size_t b = 0; b < n_blk; ++b) {
        const __m512 sc = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i idx = _mm_unpacklo_epi8(lo, hi);
        const __m128i w2x = _mm_shuffle_epi8(lut, idx);
        const __m512 wf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x)), sc);
        const __m512 xv = _mm512_loadu_ps(x + b * 16);
        vacc = _mm512_fmadd_ps(wf, xv, vacc);
    }
    return _mm512_reduce_add_ps(vacc);
#elif defined(STRATA_SK_AVX2)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blk; ++b) {
        const __m256 sc = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i idx = _mm_unpacklo_epi8(lo, hi);
        const __m128i w2x = _mm_shuffle_epi8(lut, idx);
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x)), sc);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x, 8))), sc);
        const float* xb = x + b * 16;
        vacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), vacc0);
        vacc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), vacc1);
    }
    const __m256 v = _mm256_add_ps(vacc0, vacc1);
    const __m128 hi4 = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), hi4);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
#elif defined(STRATA_SK_NEON_DOTPROD)
    const int8x16_t lut = vld1q_s8(kE2M1Lut2xI8);
    const uint8x8_t mask0f = vdup_n_u8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < n_blk; ++b) {
        const float32x4_t sc = vdupq_n_f32(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const uint8x8_t raw = vld1_u8(packed_e2m1 + b * 8);
        const uint8x8_t lo = vand_u8(raw, mask0f);
        const uint8x8_t hi = vshr_n_u8(raw, 4);
        const uint8x8x2_t zp = vzip_u8(lo, hi);
        const uint8x16_t idx = vcombine_u8(zp.val[0], zp.val[1]);
        const int8x16_t w2x = vqtbl1q_s8(lut, idx);
        const int16x8_t wlo = vmovl_s8(vget_low_s8(w2x));
        const int16x8_t whi = vmovl_s8(vget_high_s8(w2x));
        const float* xb = x + b * 16;
        acc0 = vfmaq_f32(acc0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wlo))),  sc), vld1q_f32(xb + 0));
        acc1 = vfmaq_f32(acc1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wlo))), sc), vld1q_f32(xb + 4));
        acc0 = vfmaq_f32(acc0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(whi))),  sc), vld1q_f32(xb + 8));
        acc1 = vfmaq_f32(acc1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(whi))), sc), vld1q_f32(xb + 12));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = kE4M3Lut.v[scales_e4m3[b]] * outer_scale;
        const uint8_t* p = packed_e2m1 + b * 8;
        const float* xb = x + b * 16;
        float acc = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = p[j];
            acc += kE2M1Lut[byte & 0x0F] * xb[2 * j] + kE2M1Lut[byte >> 4] * xb[2 * j + 1];
        }
        total += acc * sc;
    }
    return total;
#endif
}

void dequant_mx8_row(
    const uint8_t* weights_e4m3,
    const uint8_t* scales_ue8m0,
    float* out,
    size_t ncols) noexcept {
    const size_t n_blk = ncols / 32;
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = ue8m0_to_f32(scales_ue8m0[b]);
        const uint8_t* w = weights_e4m3 + b * 32;
        float* dst = out + b * 32;
        for (int j = 0; j < 32; ++j) {
            dst[j] = kE4M3Lut.v[w[j]] * sc;
        }
    }
}

float dot_f32(const float* a, const float* b, size_t n) noexcept {
    size_t i = 0;
#if defined(STRATA_SK_AVX512_VNNI)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    for (; i + 64 <= n; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    for (; i + 16 <= n; i += 16) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
#elif defined(STRATA_SK_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    const __m256 v = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    float s = _mm_cvtss_f32(h);
#elif defined(STRATA_SK_NEON_DOTPROD)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f), s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    // the plain 4-accumulator sum the CPU backend used before (the base tier is bit-identical to it)
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

float dot_mx8_f32_row(
    const uint8_t* weights_e4m3,
    const uint8_t* scales_ue8m0,
    const float* x,
    size_t ncols) noexcept {
    const size_t n_blk = ncols / 32;
    float total = 0.0f;
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = ue8m0_to_f32(scales_ue8m0[b]);
        const uint8_t* w = weights_e4m3 + b * 32;
        const float* xb = x + b * 32;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int j = 0; j < 32; j += 4) {
            acc0 += kE4M3Lut.v[w[j + 0]] * xb[j + 0];
            acc1 += kE4M3Lut.v[w[j + 1]] * xb[j + 1];
            acc2 += kE4M3Lut.v[w[j + 2]] * xb[j + 2];
            acc3 += kE4M3Lut.v[w[j + 3]] * xb[j + 3];
        }
        total += ((acc0 + acc1) + (acc2 + acc3)) * sc;
    }
    return total;
}

void dequant_paired2_sk_rows(
    const uint8_t* pair_raw,
    SkCode code,
    float* out_row0,
    float* out_row1,
    size_t ncols) noexcept {
    std::vector<float> tmp(2 * ncols);
    (dequant_sk_row)(pair_raw, code, tmp.data(), 2 * ncols);   // no ADL: this tier's copy
    std::memcpy(out_row0, tmp.data(), ncols * sizeof(float));
    std::memcpy(out_row1, tmp.data() + ncols, ncols * sizeof(float));
}

void gemv_paired2_sk_q8_1(
    const uint8_t* weights,
    SkCode code,
    const BlockQ8_1_G64* x,
    float* out,
    size_t nrows,
    size_t ncols) noexcept {
    const size_t n_pairs = nrows / 2;
    const size_t sb_per_pair = (2 * ncols) / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t pair_bytes = sb_per_pair * sb_b;
    const size_t sub_per_row = ncols / SUB_G;

    for (size_t p = 0; p < n_pairs; ++p) {
        const uint8_t* pr = weights + p * pair_bytes;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        size_t sub_global = 0;
        for (size_t s = 0; s < sb_per_pair; ++s) {
            const uint8_t* blk = pr + s * sb_b;
            uint16_t d_bits;
            std::memcpy(&d_bits, blk, 2);
            const float D = fp16_to_fp32(d_bits);
            const uint8_t* u = blk + 2;
            const uint8_t* pl = blk + 6;

            if (code == SkCode::S8_K) {
                const int8_t* q = reinterpret_cast<const int8_t*>(pl);
                for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                    const bool is_r1 = (sub_global >= sub_per_row);
                    const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                    const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                    const float term = eff * x[xg].d * static_cast<float>(dot_i8_i8_64(q + g * SUB_G, x[xg].qs));
                    if (is_r1) acc1 += term; else acc0 += term;
                }
            } else if (code == SkCode::S1_5 || code == SkCode::S1_25) {
                alignas(64) int8_t q[256];
                float fine[4] = {1.f, 1.f, 1.f, 1.f};
                if (code == SkCode::S1_5) unpack_s15_sb(pl, q);
                else unpack_s125_sb(pl, q, fine);
                for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                    const bool is_r1 = (sub_global >= sub_per_row);
                    const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                    const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                    const float term = eff * x[xg].d * static_cast<float>(dot_i8_i8_64(q + g * SUB_G, x[xg].qs));
                    if (is_r1) acc1 += term; else acc0 += term;
                }
            } else {
                alignas(64) uint8_t q[256];
                float half = 0.0f;
                switch (code) {
                    case SkCode::S2_K: unpack_s2k_sb(pl, q); half = 1.5f;  break;
                    case SkCode::S3_K: unpack_s3k_sb(pl, q); half = 3.5f;  break;
                    case SkCode::S4_K: unpack_s4k_sb(pl, q); half = 7.5f;  break;
                    case SkCode::S5_K: unpack_s5k_sb(pl, q); half = 15.5f; break;
                    case SkCode::S6_K: unpack_s6k_sb(pl, q); half = 31.5f; break;
                    default: break;
                }
#if defined(STRATA_SK_AVX2)
                {
                    const BlockQ8_1_G64* xp[4];
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const size_t sg_ = sub_global + g;
                        xp[g] = x + (sg_ >= sub_per_row ? sg_ - sub_per_row : sg_);
                    }
                    float tt[4];
                    sk_sb_terms_avx2(q, xp, sk_eff4_avx2(D, u), half, tt);
                    for (int g = 0; g < NUM_SUB; ++g) {
                        if (sub_global + g >= sub_per_row) acc1 += tt[g]; else acc0 += tt[g];
                    }
                    sub_global += NUM_SUB;
                }
#else
                for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                    const bool is_r1 = (sub_global >= sub_per_row);
                    const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                    const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                    const int32_t isum = dot_u8_i8_64(q + g * SUB_G, x[xg].qs);
                    const float term = eff * (x[xg].d * static_cast<float>(isum) - half * x[xg].s);
                    if (is_r1) acc1 += term; else acc0 += term;
                }
#endif
            }
        }
        out[2 * p]     = acc0;
        out[2 * p + 1] = acc1;
    }
}

void gemm_paired2_sk_q8_1(
    const uint8_t* weights,
    SkCode code,
    const BlockQ8_1_G64* xs,
    float* out,
    size_t nrows,
    size_t ncols,
    size_t m) noexcept {
    if (m == 1) {
        (gemv_paired2_sk_q8_1)(weights, code, xs, out, nrows, ncols);   // no ADL: this tier's copy
        return;
    }
    const size_t n_pairs = nrows / 2;
    const size_t sb_per_pair = (2 * ncols) / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t pair_bytes = sb_per_pair * sb_b;
    const size_t sub_per_row = ncols / SUB_G;

#if defined(STRATA_SK_AVX2)
    if (sk_is_u8_code(code)) {   // m >= 2 here (m == 1 went to the gemv above); tiles as in gemm_sk_q8_1
        const size_t x_stride = ncols / SUB_G;
        for (size_t t0 = 0; t0 < m;) {
            const size_t m_tile = std::min<size_t>(SK_TILE_MAX, m - t0);
            if (m_tile == 1) (gemv_paired2_sk_q8_1)(weights, code, xs + t0 * x_stride, out + t0 * nrows, nrows, ncols);
            else sk_outer_tile(weights, code, xs + t0 * x_stride, x_stride, n_pairs, pair_bytes, sb_per_pair, sub_per_row, true, out + t0 * nrows, nrows, m_tile, ncols);
            t0 += m_tile;
        }
        return;
    }
#endif
    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        for (size_t p = 0; p < n_pairs; ++p) {
            const uint8_t* pr = weights + p * pair_bytes;
            float acc0[16]{};
            float acc1[16]{};
            size_t sub_global = 0;
            for (size_t s = 0; s < sb_per_pair; ++s) {
                const uint8_t* blk = pr + s * sb_b;
                uint16_t d_bits;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32(d_bits);
                const uint8_t* u = blk + 2;
                const uint8_t* pl = blk + 6;

                if (code == SkCode::S8_K) {
                    const int8_t* q = reinterpret_cast<const int8_t*>(pl);
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            const float term = eff * xb.d * static_cast<float>(dot_i8_i8_64(q + g * SUB_G, xb.qs));
                            if (is_r1) acc1[t] += term; else acc0[t] += term;
                        }
                    }
                } else if (code == SkCode::S1_5 || code == SkCode::S1_25) {
                    alignas(64) int8_t q[256];
                    float fine[4] = {1.f, 1.f, 1.f, 1.f};
                    if (code == SkCode::S1_5) unpack_s15_sb(pl, q);
                    else unpack_s125_sb(pl, q, fine);
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            const float term = eff * xb.d * static_cast<float>(dot_i8_i8_64(q + g * SUB_G, xb.qs));
                            if (is_r1) acc1[t] += term; else acc0[t] += term;
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    switch (code) {
                        case SkCode::S2_K: unpack_s2k_sb(pl, q); half = 1.5f;  break;
                        case SkCode::S3_K: unpack_s3k_sb(pl, q); half = 3.5f;  break;
                        case SkCode::S4_K: unpack_s4k_sb(pl, q); half = 7.5f;  break;
                        case SkCode::S5_K: unpack_s5k_sb(pl, q); half = 15.5f; break;
                        case SkCode::S6_K: unpack_s6k_sb(pl, q); half = 31.5f; break;
                        default: break;
                    }
#if defined(STRATA_SK_AVX2)
                    {
                        const __m128 effv = sk_eff4_avx2(D, u);
                        size_t xg4[4];
                        for (int g = 0; g < NUM_SUB; ++g) {
                            const size_t sg_ = sub_global + g;
                            xg4[g] = sg_ >= sub_per_row ? sg_ - sub_per_row : sg_;
                        }
                        for (size_t t = 0; t < m_tile; ++t) {
                            const BlockQ8_1_G64* xr = xs + (t0 + t) * sub_per_row;
                            const BlockQ8_1_G64* xp[4] = {xr + xg4[0], xr + xg4[1], xr + xg4[2], xr + xg4[3]};
                            float tt[4];
                            sk_sb_terms_avx2(q, xp, effv, half, tt);
                            for (int g = 0; g < NUM_SUB; ++g) {
                                if (sub_global + g >= sub_per_row) acc1[t] += tt[g]; else acc0[t] += tt[g];
                            }
                        }
                        sub_global += NUM_SUB;
                    }
#else
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            const int32_t isum = dot_u8_i8_64(q + g * SUB_G, xb.qs);
                            const float term = eff * (xb.d * static_cast<float>(isum) - half * xb.s);
                            if (is_r1) acc1[t] += term; else acc0[t] += term;
                        }
                    }
#endif
                }
            }
            for (size_t t = 0; t < m_tile; ++t) {
                out[(t0 + t) * nrows + 2 * p]     = acc0[t];
                out[(t0 + t) * nrows + 2 * p + 1] = acc1[t];
            }
        }
    }
}

STRATA_SK_NS_CLOSE
