// engine/src/nemochonk/nc_sk_prefill.cuh - GPU grouped prefill for host-resident Strata S3_K / S2_K routed experts
// (safetensors Strata-Q148 layout: per expert w1 [I x L] then w2 [L x I], 256-weight super-blocks, fwht64 + Q8_1_G64).
// Streams cold experts over PCIe into VRAM staging and runs w1 -> clamped ReLU2 -> fwht64/Q8_1 -> w2 there.
// Math is the CPU reference of strata::quant::sk::dot_sk_q8_1_row: same integer sums, same float formula.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::nemochonk {

struct NcSkQ8Block {          // layout of strata::quant::sk::BlockQ8_1_G64 / NcBlockQ8_1_G64
    int8_t qs[64];
    float  d;
    float  s;                 // d * sum(qs)
};
static_assert(sizeof(NcSkQ8Block) == 72, "NcSkQ8Block must be 72 B");

constexpr int NC_SK_MAX_GROUP = 32;   // tokens per group (kernel accumulators are sized for it)

struct NcSkGroup {
    const uint8_t* w1;        // [I rows][L/256 super-blocks]
    const uint8_t* w2;        // [L rows][I/256 super-blocks]
    int32_t tok_offset;       // first task of this group in the batch task arrays
    int32_t count;            // 1..NC_SK_MAX_GROUP
    int32_t bits;             // 2 (S2_K) or 3 (S3_K)
    int32_t pad;
};
static_assert(sizeof(NcSkGroup) == 32, "NcSkGroup must be 32 B");

// x [T][L] float -> out [T][L/64] : fwht64 + Q8_1_G64 (bit-exact twin of the CPU sk::fwht64_f32 + quantize_q8_1_g64)
void nc_sk_lat_quant_gpu(const float* x, NcSkQ8Block* out, int T, int L, cudaStream_t stream);

// One staged batch: w1 -> clamped ReLU2 -> fwht64/Q8_1 -> w2, atomically added (times weight) into latent_accum [T][L].
//   lat_q8   [T][L/64]       from nc_sk_lat_quant_gpu
//   inter_q8 [tasks][I/64]   scratch
void nc_sk_experts_grouped_gpu(const NcSkGroup* d_groups, int n_groups, int total_tasks,
                               const int32_t* d_tok_ids, const float* d_tok_wts,
                               const NcSkQ8Block* lat_q8, NcSkQ8Block* inter_q8,
                               float* latent_accum, int L, int I, float clamp_scale, cudaStream_t stream);

}  // namespace strata::nemochonk
