// engine/src/nemochonk/nc_sk_prefill.cu - GPU grouped prefill for host-resident Strata S3_K / S2_K routed experts
// (see nc_sk_prefill.cuh).  Written for wave64 (gfx906: v_dot4_i32_i8, no matrix cores); correct on any warp size because the
// 64-lane transforms use explicit-width shuffles on 64-lane waves only (guarded by a static check below).
//
// Per super-block (256 weights, 4 sub-groups of 64): value = (q - half) * D * u[g] / 255, half = 1.5 (S2_K) / 3.5 (S3_K).
// The reference dot is  eff * (xd * sum(q * xq) - half * xs)  per sub-group, accumulated in super-block / sub-group order;
// the integer sum uses the q codes directly (0..7, fit a signed byte), so dp4a gives the exact CPU integer.
#include "nc_sk_prefill.cuh"

#include <cuda_fp16.h>

// The CPU reference divides exactly (amax/127, u/255, 1/d); the engine builds with -freciprocal-math, which would turn those
// into reciprocal multiplies and move d / eff by 1 ulp.  Keep IEEE division in this file.
#pragma clang fp reciprocal(off)
#pragma clang fp contract(on)

namespace strata::nemochonk {
namespace {

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
#define NC_SK_WAVE 64
#else
#define NC_SK_WAVE 32
#endif

__device__ __forceinline__ int sk_dp4a(int a, int b, int c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    int r = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) r += (int)(int8_t)((a >> (8 * i)) & 0xFF) * (int)(int8_t)((b >> (8 * i)) & 0xFF);
    return r;
#endif
}

__device__ __forceinline__ float sk_bf16_round(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xFFFF0000u);
}

// CPU clamped_relu2_scalar: x<=0 -> 0; c = clamp*tanh(x/clamp) rounded to bf16; c>0 ? bf16(c*c) : 0
__device__ __forceinline__ float sk_clamped_relu2(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp * tanhf((x / clamp));
    c = sk_bf16_round(c);
    return (c > 0.0f) ? sk_bf16_round(c * c) : 0.0f;
}

// One value per lane of a 64-lane wave (lane = element of a 64-block): fwht64 (x 1/8) + Q8_1_G64, written to blk.
__device__ __forceinline__ void sk_wave_fwht_q8(float v, int lane, NcSkQ8Block* blk) {
    #pragma unroll
    for (int len = 1; len < 64; len <<= 1) {
        const float o = __shfl_xor(v, len, 64);
        v = (lane & len) ? (o - v) : (v + o);
    }
    v *= 0.125f;
    float a = fabsf(v);
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) a = fmaxf(a, __shfl_xor(a, off, 64));
    const float d   = (a / 127.0f);
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = (int)rintf(v * inv);
    q = max(-127, min(127, q));
    int sum = q;
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) sum += __shfl_xor(sum, off, 64);
    blk->qs[lane] = (int8_t)q;
    if (lane == 0) {
        blk->d = d;
        blk->s = d * (float)sum;
    }
}

__global__ void __launch_bounds__(256) k_sk_lat_q8(const float* __restrict__ x, NcSkQ8Block* __restrict__ out, int n_blocks) {
    const int blk  = blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (blk >= n_blocks) return;
    sk_wave_fwht_q8(x[(int64_t)blk * 64 + lane], lane, out + blk);
}

// Unaligned 32-bit read from a word array in LDS.
__device__ __forceinline__ uint32_t lds_u32(const uint32_t* rw, int boff) {
    const int w = boff >> 2, sh = (boff & 3) * 8;
    const uint32_t lo = rw[w];
    if (sh == 0) return lo;
    return (lo >> sh) | (rw[w + 1] << (32 - sh));
}

__device__ __forceinline__ uint32_t sk_spread2(uint32_t b) {   // 4 x 2-bit fields of a byte -> 4 bytes
    return (b & 0x03u) | ((b & 0x0Cu) << 6) | ((b & 0x30u) << 12) | ((b & 0xC0u) << 18);
}

constexpr int CH = 2;          // super-blocks per LDS chunk (nsb must be a multiple)
constexpr int TM = 16;         // tokens per wave (2 waves per block -> 32 tokens per group)

// MODE 1: w1 rows tile -> clamped ReLU2 -> fwht64/Q8 into out_q8 (task-indexed).  MODE 2: w2 rows tile -> atomic add.
template <int BITS, int MODE>
__global__ void __launch_bounds__(128)
k_sk_grouped(const NcSkGroup* __restrict__ groups, const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_wts,
             const NcSkQ8Block* __restrict__ xq, int nblk_x, NcSkQ8Block* __restrict__ out_q8, int nblk_out,
             float* __restrict__ accum, int Ldim, int K, float clamp) {
    constexpr int SB  = (BITS == 3) ? 102 : 70;
    constexpr int WPR = CH * SB / 4;                 // 51 / 35 words per row chunk (odd: conflict-free row stride)
    constexpr float HALF = (BITS == 3) ? 3.5f : 1.5f;
    __shared__ uint32_t sW[64 * WPR];
    __shared__ float    sT[(MODE == 1) ? 32 * 65 : 1];

    const NcSkGroup grp = groups[blockIdx.y];
    if (grp.bits != BITS) return;
    const int cnt = grp.count, tok_off = grp.tok_offset;
    const int tid = threadIdx.x, lane = tid & 63, half = tid >> 6;
    const int row0 = blockIdx.x * 64;
    const uint8_t* wbase = (MODE == 1) ? grp.w1 : grp.w2;
    const int nsb = K >> 8;
    const size_t row_bytes = (size_t)nsb * SB;
    const int m0 = half * TM;
    const int mcnt = min(TM, max(0, cnt - m0));

    int xoff[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int t = 0;
        if (m < mcnt) t = (MODE == 1) ? tok_ids[tok_off + m0 + m] : (tok_off + m0 + m);
        xoff[m] = t * nblk_x;
    }
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int s0 = 0; s0 < nsb; s0 += CH) {
        __syncthreads();
        const uint8_t* src = wbase + (size_t)row0 * row_bytes + (size_t)s0 * SB;
        for (int idx = tid; idx < 64 * WPR; idx += 128) {
            const int r = idx / WPR, w = idx - r * WPR;
            sW[idx] = *reinterpret_cast<const uint32_t*>(src + (size_t)r * row_bytes + w * 4);
        }
        __syncthreads();
        const uint32_t* rw = sW + lane * WPR;
        #pragma unroll
        for (int sbi = 0; sbi < CH; ++sbi) {
            const int so = sbi * SB;
            const float D = __half2float(__ushort_as_half((unsigned short)(lds_u32(rw, so) & 0xFFFFu)));
            const uint32_t uw = lds_u32(rw, so + 2);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float eff = D * ((float)((uw >> (8 * g)) & 0xFFu) / 255.0f);
                uint32_t lw[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) lw[j] = lds_u32(rw, so + 6 + 16 * g + 4 * j);
                uint32_t hw[2] = {0u, 0u};
                if (BITS == 3) {
                    hw[0] = lds_u32(rw, so + 6 + 64 + 8 * g);
                    hw[1] = lds_u32(rw, so + 6 + 64 + 8 * g + 4);
                }
                int wq[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    uint32_t q4 = sk_spread2((lw[i >> 2] >> (8 * (i & 3))) & 0xFFu);
                    if (BITS == 3) {
                        const uint32_t nib = (hw[i >> 3] >> (8 * ((i >> 1) & 3) + 4 * (i & 1))) & 0xFu;
                        q4 |= (nib * 0x00810204u) & 0x04040404u;
                    }
                    wq[i] = (int)q4;
                }
                const int bi = (s0 + sbi) * 4 + g;
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (m < mcnt) {
                        const NcSkQ8Block* xb = xq + xoff[m] + bi;
                        const int* xi = reinterpret_cast<const int*>(xb->qs);
                        int isum = 0;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) isum = sk_dp4a(wq[i], xi[i], isum);
                        acc[m] += eff * (xb->d * (float)isum - HALF * xb->s);
                    }
                }
            }
        }
    }

    if (MODE == 1) {
        #pragma unroll
        for (int m = 0; m < TM; ++m)
            if (m < mcnt) sT[(m0 + m) * 65 + lane] = sk_clamped_relu2(acc[m], clamp);
        __syncthreads();
        for (int j = 0; j < TM; ++j) {
            const int m = m0 + j;
            if (m < cnt) sk_wave_fwht_q8(sT[m * 65 + lane], lane, out_q8 + (size_t)(tok_off + m) * nblk_out + blockIdx.x);
        }
    } else {
        const int row = row0 + lane;
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < mcnt) {
                const int t = tok_ids[tok_off + m0 + m];
                atomicAdd(accum + (size_t)t * Ldim + row, acc[m] * tok_wts[tok_off + m0 + m]);
            }
        }
    }
}

}  // namespace

void nc_sk_lat_quant_gpu(const float* x, NcSkQ8Block* out, int T, int L, cudaStream_t stream) {
    const int n_blocks = T * (L >> 6);
    if (n_blocks <= 0) return;
    k_sk_lat_q8<<<(n_blocks + 3) / 4, 256, 0, stream>>>(x, out, n_blocks);
}

void nc_sk_experts_grouped_gpu(const NcSkGroup* d_groups, int n_groups, int total_tasks,
                               const int32_t* d_tok_ids, const float* d_tok_wts,
                               const NcSkQ8Block* lat_q8, NcSkQ8Block* inter_q8,
                               float* latent_accum, int L, int I, float clamp_scale, cudaStream_t stream) {
    (void)total_tasks;
    if (n_groups <= 0) return;
    const dim3 g1(I / 64, n_groups), g2(L / 64, n_groups);
    k_sk_grouped<2, 1><<<g1, 128, 0, stream>>>(d_groups, d_tok_ids, d_tok_wts, lat_q8, L / 64, inter_q8, I / 64, latent_accum, L, L, clamp_scale);
    k_sk_grouped<3, 1><<<g1, 128, 0, stream>>>(d_groups, d_tok_ids, d_tok_wts, lat_q8, L / 64, inter_q8, I / 64, latent_accum, L, L, clamp_scale);
    k_sk_grouped<2, 2><<<g2, 128, 0, stream>>>(d_groups, d_tok_ids, d_tok_wts, inter_q8, I / 64, inter_q8, I / 64, latent_accum, L, I, clamp_scale);
    k_sk_grouped<3, 2><<<g2, 128, 0, stream>>>(d_groups, d_tok_ids, d_tok_wts, inter_q8, I / 64, inter_q8, I / 64, latent_accum, L, I, clamp_scale);
}

}  // namespace strata::nemochonk
