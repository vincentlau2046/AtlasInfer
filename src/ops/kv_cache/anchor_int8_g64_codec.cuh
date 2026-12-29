#pragma once

#include "ops/common/warp.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// Symmetric INT8-group64 quantizer for a 256-dim key row already in the normalized D256 Hadamard
// basis (`values[r]` holds dim `lane + 32 * r`, so group `g` in 0..3 spans `values[2*g]` and
// `values[2*g + 1]` across all 32 lanes). Writes 256 int8 codes and 4 FP16 scales per row.
__device__ __forceinline__ void kv_cache_anchor_write_int8_g64_row(
    const float (&values)[8], int lane, std::int8_t* __restrict__ anchor_k,
    __half* __restrict__ anchor_scale_k, std::int64_t row_idx) {
    constexpr unsigned FullMask = 0xffffffffU;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float local_absmax = fmaxf(fabsf(values[2 * g]), fabsf(values[2 * g + 1]));
        const float max_v        = warp_max(local_absmax, FullMask);
        const __half scale_h     = __float2half_rn(max_v > 0.0F ? (max_v / 127.0F) : 0.0F);
        const float scale_f      = __half2float(scale_h);
        const float inv_scale    = scale_f > 0.0F ? (1.0F / scale_f) : 0.0F;
        int q0                   = __float2int_rn(values[2 * g] * inv_scale);
        int q1                   = __float2int_rn(values[2 * g + 1] * inv_scale);
        q0                       = max(-127, min(127, q0));
        q1                       = max(-127, min(127, q1));
        anchor_k[row_idx * 256 + lane + 64 * g]      = static_cast<std::int8_t>(q0);
        anchor_k[row_idx * 256 + lane + 64 * g + 32] = static_cast<std::int8_t>(q1);
        if (lane == 0) { anchor_scale_k[row_idx * 4 + g] = scale_h; }
    }
}

} // namespace ninfer::ops
