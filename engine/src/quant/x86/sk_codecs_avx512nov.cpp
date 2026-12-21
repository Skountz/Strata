// src/quant/x86/sk_codecs_avx512nov.cpp - sk_codecs.cpp as the AVX-512-without-VNNI tier (strata::quant::sk::avx512nov), compiled with -mavx512f -mavx512bw
// -mavx512vl -mavx512dq -mavx2 -mfma -mf16c -ffp-contract=off (no -mavx512vnni; keep the compiler's auto-vectorisation at 256 bit: -mprefer-vector-width=256).
// It is the AVX2 tier plus the 16-token zmm token-lane GEMM kernel.  Called only after caps().avx512 && !caps().avx512_vnni (sk_dispatch.cpp).
#define STRATA_SK_TIER_AVX512NOV 1
#define STRATA_SK_TIER_NS avx512nov
#include "../sk_codecs.cpp"
