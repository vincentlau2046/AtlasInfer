// ninfer::ops::detail - asymmetric FP8-K/NVFP4-V append launch ownership & Anchor Key Overlay write.
#include "ops/kv_cache/append/launch.h"

#include "core/device_launch.h"
#include "ninfer/kv_policy.h"
#include "ops/common/math.h"
#include "ops/kv_cache/anchor_int8_g64_codec.cuh"
#include "ops/kv_cache/append/k8v4_kernel.cuh"
#include "ops/kv_cache/plane_types.h"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kBlock = 256;

template <typename Geometry, typename CacheView, typename Metadata>
void launch_k8v4_for(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                     Metadata metadata, cudaStream_t stream) {
    constexpr auto kStorage = KvCacheStorage::Fp8KeyNvfp4Value;
    const auto tokens       = static_cast<std::int32_t>(k.ne[2]);
    const auto sequences    = static_cast<unsigned>(k.ne[3]);
    auto* cache_k           = static_cast<KvKeyCodeT<kStorage>*>(cache.k_pages.data);
    auto* cache_v           = static_cast<KvValueCodeT<kStorage>*>(cache.v_pages.data);
    auto* scale_k           = static_cast<KvKeyScaleT<kStorage>*>(cache.k_scale_pages.data);
    auto* scale_v           = static_cast<KvValueScaleT<kStorage>*>(cache.v_scale_pages.data);
    assert_kv_planes<kStorage, decltype(cache_k), decltype(cache_v), decltype(scale_k),
                     decltype(scale_v)>();
    if (tokens >= 128 && Geometry::KVHeads <= 2 && sequences == 1) {
        constexpr int TokensPerTile = 8;
        const int max_tiles         = div_up(tokens + TokensPerTile - 1, TokensPerTile);
        const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>(Geometry::KVHeads));
        kv_cache_append_full_k8v4_page_kernel<Geometry, Metadata><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(positions.data), metadata, cache_k, cache_v, scale_k,
            scale_v, tokens);
    } else {
        constexpr int FillWarps       = kBlock / 32;
        const std::int64_t fill_units = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
        const int grid = static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(FillWarps)));
        kv_cache_append_full_k8v4_kernel<Geometry, Metadata>
            <<<dim3(grid, sequences), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(positions.data), metadata, cache_k, cache_v, scale_k,
            scale_v, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename CacheView, typename Metadata>
void dispatch_k8v4(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                   Metadata metadata, cudaStream_t stream) {
    with_kv_append_geometry(k.ne[1], [&]<typename Geometry>() {
        launch_k8v4_for<Geometry>(k, v, positions, cache, metadata, stream);
    });
}

__device__ __forceinline__ int anchor_phys_page(const std::int32_t* __restrict__ block_table,
                                                int logical_pg) {
    return block_table != nullptr ? block_table[logical_pg] : logical_pg;
}

template <typename Geometry>
__launch_bounds__(256) __global__ void kv_cache_write_anchor_key_page_kernel(
    const __nv_bfloat16* __restrict__ k, std::int8_t* __restrict__ anchor_k,
    __half* __restrict__ anchor_scale_k, std::int32_t anchor_slot, std::int32_t tokens) {
    constexpr int Warps = 8;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int unit      = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units     = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head = unit % Geometry::KVHeads;
    const int token   = unit / Geometry::KVHeads;
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        values[r] =
            __bfloat162float(k[kv_cache_fp8_src_index(kv_head, d, token, Geometry::KVHeads)]);
    }
    normalized_hadamard_d256_inplace(values, lane);
    const std::int64_t row_idx =
        ((static_cast<std::int64_t>(anchor_slot) * Geometry::KVHeads + kv_head)
         << kPagedKVPageShift) +
        token;
    kv_cache_anchor_write_int8_g64_row(values, lane, anchor_k, anchor_scale_k, row_idx);
}

__launch_bounds__(256) __global__ void qsa_anchor_overlay_reset_kernel(
    std::int32_t* page_to_slot, std::int32_t* slot_to_page, std::uint32_t* slot_hits,
    std::uint64_t* stats, const std::int32_t* block_table, std::int32_t total_pages,
    std::int32_t anchor_pages, std::int32_t root_pinned_pages) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int pinned = root_pinned_pages < anchor_pages
                           ? (root_pinned_pages < total_pages ? root_pinned_pages : total_pages)
                           : (anchor_pages < total_pages ? anchor_pages : total_pages);
    for (int p = tid; p < total_pages; p += stride) {
        page_to_slot[p] = -1;
    }
    __syncthreads();
    for (int s = tid; s < anchor_pages; s += stride) {
        if (s < pinned) {
            const int phys = anchor_phys_page(block_table, s);
            if (phys >= 0 && phys < total_pages) {
                page_to_slot[phys] = s;
                slot_to_page[s]    = phys;
            } else {
                slot_to_page[s] = -1;
            }
            slot_hits[s] = 0x7fffffffU;
        } else {
            slot_to_page[s] = -1;
            slot_hits[s]    = 0U;
        }
    }
    if (tid == 0 && stats != nullptr) {
        stats[2] = static_cast<std::uint64_t>(pinned);
    }
}

__global__ void qsa_anchor_overlay_rewind_kernel(std::int32_t* page_to_slot,
                                                 std::int32_t* slot_to_page,
                                                 std::uint32_t* slot_hits, std::uint64_t* stats,
                                                 const std::int32_t* block_table,
                                                 std::int32_t total_pages,
                                                 std::int32_t anchor_pages,
                                                 std::int32_t root_pinned_pages,
                                                 std::int32_t keep_pages) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    std::uint64_t used = 0;
    for (int s = 0; s < anchor_pages; ++s) {
        const std::int32_t phys = slot_to_page[s];
        if (phys < 0 || phys >= total_pages) continue;
        bool evict = (keep_pages < 0);
        if (!evict && s >= root_pinned_pages) {
            if (block_table == nullptr) {
                evict = (phys >= keep_pages);
            } else {
                bool kept = false;
                for (int lp = 0; lp < keep_pages && lp < total_pages; ++lp) {
                    if (block_table[lp] == phys) {
                        kept = true;
                        break;
                    }
                }
                evict = !kept;
            }
        }
        if (evict) {
            if (page_to_slot[phys] == s) { page_to_slot[phys] = -1; }
            slot_to_page[s] = -1;
            slot_hits[s]    = 0U;
        } else if (page_to_slot[phys] == s) {
            ++used;
        }
    }
    if (stats != nullptr) { stats[2] = used; }
}

__launch_bounds__(256) __global__
    void qsa_anchor_overlay_plan_kernel(const std::int32_t* __restrict__ first_position,
                                        const std::int32_t* __restrict__ selected,
                                        const std::int32_t* __restrict__ counts,
                                        std::int32_t* __restrict__ page_to_slot,
                                        std::int32_t* __restrict__ slot_to_page,
                                        std::uint32_t* __restrict__ slot_hits,
                                        std::uint64_t* __restrict__ stats,
                                        const std::int32_t* __restrict__ block_table,
                                        std::int32_t total_pages, std::int32_t anchor_pages,
                                        std::int32_t root_pinned_pages, std::int32_t tokens,
                                        std::int32_t top_blocks) {
    constexpr int kMaxTouched = 64;
    __shared__ std::uint32_t touched_hits[kMaxTouched];
    __shared__ int s_free[kBlock];
    __shared__ std::uint32_t s_vhits[kBlock];
    __shared__ int s_vslot[kBlock];
    __shared__ std::uint32_t s_used[kBlock];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kMaxTouched) { touched_hits[tid] = 0U; }
    __syncthreads();

    const int pos0     = *first_position;
    const int start_pg = pos0 >> kPagedKVPageShift;
    const int end_pg   = (pos0 + tokens - 1) >> kPagedKVPageShift;
    const int n_touch  = min(kMaxTouched, max(0, end_pg - start_pg + 1));

    // Tally QSA Indexer selection hits across queries in this pass (strided by 8 on large prefill
    // chunks >= 512 tokens with exact sub-window weight so total query mass equals `tokens`).
    // On multi-page prefill chunks (`tokens >= 512`), filter out same-page self-attention
    // (`q_pos < (lp + 1) * 64`) so intra-page local diagonal hits cannot inflate chunk-tail pages,
    // while still allowing cross-page anchors to promote on 1024-token chunks.
    const int q_stride        = (tokens >= 512) ? 8 : 1;
    const bool filter_self_pg = (tokens >= 512);
    for (int step = 0; step < tokens; step += q_stride) {
        const int weight = min(q_stride, tokens - step);
        const int t      = step + weight - 1;
        const int q_pos  = pos0 + t;
        const auto w_u32 = static_cast<std::uint32_t>(weight);
        const int cnt    = min(counts[t], top_blocks);
        const std::int32_t* row = selected + static_cast<std::int64_t>(t) * top_blocks;
        for (int b = tid; b < cnt; b += kBlock) {
            const int blk = row[b];
            if (blk < 0) continue;
            const int lp = blk >> 4; // 16 4-token blocks per 64-token logical page
            if (lp < 0 || lp >= total_pages) continue;
            if (filter_self_pg && q_pos < ((lp + 1) << kPagedKVPageShift)) continue;
            if (lp >= start_pg && lp < start_pg + n_touch) {
                atomicAdd(&touched_hits[lp - start_pg], w_u32);
            } else if (lp >= 0 && lp < total_pages) {
                const int phys = anchor_phys_page(block_table, lp);
                if (phys >= 0 && phys < total_pages) {
                    const int s = page_to_slot[phys];
                    if (s >= root_pinned_pages && s < anchor_pages) {
                        atomicAdd(&slot_hits[s], w_u32);
                    }
                }
            }
        }
    }
    __syncthreads();

    // Parallel gentle decay at chunk boundaries across all 256 threads.
    if (tokens >= 64) {
        for (int s = root_pinned_pages + tid; s < anchor_pages; s += kBlock) {
            if (slot_to_page[s] >= 0) {
                slot_hits[s] = (slot_hits[s] * 7U) >> 3U;
            }
        }
        __syncthreads();
    }

    const int partial_head_phys =
        (pos0 > (start_pg << kPagedKVPageShift) && start_pg >= 0 && start_pg < total_pages)
            ? anchor_phys_page(block_table, start_pg)
            : -1;

    std::uint64_t prom = 0, dem = 0;
    for (int off = 0; off < n_touch; ++off) {
        const int lp = start_pg + off;
        if (lp < 0 || lp >= total_pages) continue;
        const int phys = anchor_phys_page(block_table, lp);
        if (phys < 0 || phys >= total_pages) continue;

        const std::uint32_t score =
            ninfer::compute_anchor_chunk_page_score(touched_hits[off], pos0, tokens, lp);
        const int cur_s = page_to_slot[phys];
        if (cur_s >= 0) {
            if (tid == 0 && cur_s >= root_pinned_pages && cur_s < anchor_pages) {
                slot_hits[cur_s] += score;
            }
            __syncthreads();
            continue;
        }
        // Only promote a previously unanchored page when this chunk covers it from offset 0
        // (pos0 <= lp * 64), and reject zero-hit non-root pages so free slots never blind-fill.
        if (pos0 > (lp << kPagedKVPageShift) || score == 0U) continue;

        int local_free            = anchor_pages;
        std::uint32_t local_vhits = 0xffffffffU;
        int local_vslot           = -1;
        for (int s = root_pinned_pages + tid; s < anchor_pages; s += kBlock) {
            const int sp = slot_to_page[s];
            if (sp < 0 || sp >= total_pages || page_to_slot[sp] != s) {
                if (s < local_free) { local_free = s; }
            } else if (sp != partial_head_phys) {
                const std::uint32_t sh = slot_hits[s];
                if (sh < local_vhits || (sh == local_vhits && s < local_vslot)) {
                    local_vhits = sh;
                    local_vslot = s;
                }
            }
        }
        s_free[tid]  = local_free;
        s_vhits[tid] = local_vhits;
        s_vslot[tid] = local_vslot;
        __syncthreads();

        for (int stride = kBlock >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_free[tid + stride] < s_free[tid]) {
                    s_free[tid] = s_free[tid + stride];
                }
                const std::uint32_t rh = s_vhits[tid + stride];
                const int rs           = s_vslot[tid + stride];
                if (rs >= 0 &&
                    (s_vslot[tid] < 0 || rh < s_vhits[tid] ||
                     (rh == s_vhits[tid] && rs < s_vslot[tid]))) {
                    s_vhits[tid] = rh;
                    s_vslot[tid] = rs;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            const int free_s = s_free[0];
            if (free_s < anchor_pages) {
                slot_to_page[free_s] = phys;
                page_to_slot[phys]   = free_s;
                slot_hits[free_s]    = score + 1U;
                ++prom;
            } else {
                const int victim_s              = s_vslot[0];
                const std::uint32_t victim_hits = s_vhits[0];
                if (victim_s >= 0 && score >= victim_hits) {
                    const int old_phys = slot_to_page[victim_s];
                    if (old_phys >= 0 && old_phys < total_pages &&
                        page_to_slot[old_phys] == victim_s) {
                        page_to_slot[old_phys] = -1;
                    }
                    slot_to_page[victim_s] = phys;
                    page_to_slot[phys]     = victim_s;
                    slot_hits[victim_s]    = score + 1U;
                    ++dem;
                    ++prom;
                }
            }
        }
        __syncthreads();
    }

    if (stats != nullptr) {
        std::uint32_t local_used = 0U;
        for (int s = tid; s < anchor_pages; s += kBlock) {
            const int sp = slot_to_page[s];
            if (sp >= 0 && sp < total_pages && page_to_slot[sp] == s) { ++local_used; }
        }
        s_used[tid] = local_used;
        __syncthreads();
        for (int stride = kBlock >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) { s_used[tid] += s_used[tid + stride]; }
            __syncthreads();
        }
        if (tid == 0) {
            if (prom > 0) { stats[0] += prom; }
            if (dem > 0) { stats[1] += dem; }
            stats[2] = static_cast<std::uint64_t>(s_used[0]);
        }
    }
}

template <typename Geometry>
__launch_bounds__(256) __global__ void qsa_anchor_overlay_write_keys_kernel(
    const __nv_bfloat16* __restrict__ ko, const std::int32_t* __restrict__ first_position,
    const std::int32_t* __restrict__ page_to_slot, const std::int32_t* __restrict__ block_table,
    std::int8_t* __restrict__ anchor_k, __half* __restrict__ anchor_scale_k,
    std::int32_t total_pages, std::int32_t anchor_pages, std::int32_t tokens) {
    constexpr int Warps = 8;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int unit      = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units     = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head = unit % Geometry::KVHeads;
    const int token   = unit / Geometry::KVHeads;
    const int pos     = *first_position + token;
    const int lp      = pos >> kPagedKVPageShift;
    if (lp < 0 || lp >= total_pages) return;
    const int phys = anchor_phys_page(block_table, lp);
    if (phys < 0 || phys >= total_pages) return;
    const int slot = page_to_slot[phys];
    if (slot < 0 || slot >= anchor_pages) return;

    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        values[r] =
            __bfloat162float(ko[kv_cache_fp8_src_index(kv_head, d, token, Geometry::KVHeads)]);
    }
    normalized_hadamard_d256_inplace(values, lane);
    const int in_page          = pos & kPagedKVPageMask;
    const std::int64_t row_idx =
        ((static_cast<std::int64_t>(slot) * Geometry::KVHeads + kv_head) << kPagedKVPageShift) +
        in_page;
    kv_cache_anchor_write_int8_g64_row(values, lane, anchor_k, anchor_scale_k, row_idx);
}

} // namespace

void kv_cache_append_k8v4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                 PagedKVLayerView cache, cudaStream_t stream) {
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data),
                                         cache.page_stride, cache.page_residue};
    dispatch_k8v4(k, v, positions, cache, metadata, stream);
}

void kv_cache_append_k8v4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                       const Tensor& valid_columns, const Tensor& table_rows,
                                       PagedKVBatchLayerView cache, cudaStream_t stream) {
    const auto launch = [&]<bool Masked>() {
        const PagedKVBatchMetadata<Masked> metadata{
            .tables = static_cast<const std::int32_t*>(cache.block_tables.data),
            .valid_columns =
                Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
            .table_rows   = static_cast<const std::int32_t*>(table_rows.data),
            .table_stride = cache.block_tables.ne[0],
            .page_stride  = cache.page_stride,
            .page_residue = cache.page_residue,
        };
        dispatch_k8v4(k, v, positions, cache, metadata, stream);
    };
    if (valid_columns.data == nullptr) {
        launch.template operator()<false>();
    } else {
        launch.template operator()<true>();
    }
}

void kv_cache_write_anchor_key_page_launch(const Tensor& k_bf16, std::int32_t anchor_slot,
                                           AnchorKeyOverlayView overlay, std::int32_t kv_heads,
                                           cudaStream_t stream) {
    const auto tokens = static_cast<std::int32_t>(k_bf16.ne[2]);
    with_kv_append_geometry(kv_heads, [&]<typename Geometry>() {
        constexpr int FillWarps       = kBlock / 32;
        const std::int64_t fill_units = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
        const int grid = static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(FillWarps)));
        kv_cache_write_anchor_key_page_kernel<Geometry><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16.data),
            static_cast<std::int8_t*>(overlay.k_int8),
            static_cast<__half*>(overlay.k_scale_fp16), anchor_slot, tokens);
    });
    CUDA_CHECK(cudaGetLastError());
}

void qsa_anchor_overlay_reset_launch(const QsaAnchorOverlayState& state, cudaStream_t stream) {
    qsa_anchor_overlay_reset_kernel<<<1, kBlock, 0, stream>>>(
        state.page_to_anchor_slot, state.slot_to_page, state.slot_hits, state.stats,
        state.block_table, state.total_pages, state.anchor_pages, state.root_pinned_pages);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_anchor_overlay_rewind_launch(const QsaAnchorOverlayState& state,
                                      std::int32_t keep_positions, cudaStream_t stream) {
    const std::int32_t keep_pages =
        keep_positions < 0 ? -1 : (keep_positions == 0 ? 0 : (keep_positions / kPagedKVPageSize));
    qsa_anchor_overlay_rewind_kernel<<<1, 1, 0, stream>>>(
        state.page_to_anchor_slot, state.slot_to_page, state.slot_hits, state.stats,
        state.block_table, state.total_pages, state.anchor_pages, state.root_pinned_pages,
        keep_pages);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_anchor_overlay_update_launch(const QsaAnchorOverlayState& state, const Tensor& ko_bf16,
                                      const Tensor& first_position, const Tensor& selected,
                                      const Tensor& counts, std::int32_t kv_heads,
                                      cudaStream_t stream) {
    const auto tokens     = static_cast<std::int32_t>(ko_bf16.ne[2]);
    const auto top_blocks = static_cast<std::int32_t>(selected.ne[0]);
    qsa_anchor_overlay_plan_kernel<<<1, kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(first_position.data),
        static_cast<const std::int32_t*>(selected.data),
        static_cast<const std::int32_t*>(counts.data), state.page_to_anchor_slot,
        state.slot_to_page, state.slot_hits, state.stats, state.block_table, state.total_pages,
        state.anchor_pages, state.root_pinned_pages, tokens, top_blocks);
    with_kv_append_geometry(kv_heads, [&]<typename Geometry>() {
        constexpr int FillWarps       = kBlock / 32;
        const std::int64_t fill_units = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
        const int grid = static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(FillWarps)));
        qsa_anchor_overlay_write_keys_kernel<Geometry><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(ko_bf16.data),
            static_cast<const std::int32_t*>(first_position.data), state.page_to_anchor_slot,
            state.block_table, static_cast<std::int8_t*>(state.k_int8),
            static_cast<__half*>(state.k_scale_fp16), state.total_pages, state.anchor_pages,
            tokens);
    });
    CUDA_CHECK(cudaGetLastError());
}

__launch_bounds__(256) __global__
    void quantize_fp32_to_int8_row128_kernel(const float* __restrict__ src,
                                             std::int8_t* __restrict__ dst,
                                             __half* __restrict__ scales, std::size_t num_rows) {
    constexpr int Warps         = kBlock / 32;
    constexpr unsigned FullMask = 0xffffffffU;
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const std::size_t row       = static_cast<std::size_t>(blockIdx.x) * Warps + warp;
    if (row >= num_rows) return;

    constexpr float kMaxFp16Scale = 65504.0F;
    constexpr float kMaxQuantVal  = kMaxFp16Scale * 127.0F;
    const float* srow             = src + row * 128ULL;
    float v[4];
    float local_max = 0.0F;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float raw = srow[lane + 32 * r];
        if (isfinite(raw)) {
            const float clamped = fminf(fmaxf(raw, -kMaxQuantVal), kMaxQuantVal);
            v[r]                = clamped;
            local_max           = fmaxf(local_max, fabsf(clamped));
        } else if (isinf(raw)) {
            const float clamped = raw > 0.0F ? kMaxQuantVal : -kMaxQuantVal;
            v[r]                = clamped;
            local_max           = kMaxQuantVal;
        } else {
            v[r] = 0.0F;
        }
    }
    const float row_max   = warp_max(local_max, FullMask);
    const float raw_scale = row_max > 0.0F ? fminf(row_max / 127.0F, kMaxFp16Scale) : 0.0F;
    const __half scale_h  = __float2half_rn(raw_scale);
    const float scale_f   = __half2float(scale_h);
    const float inv_scale = (scale_f > 0.0F && isfinite(scale_f)) ? (1.0F / scale_f) : 0.0F;
    std::int8_t* drow     = dst + row * 128ULL;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int q               = inv_scale > 0.0F ? __float2int_rn(v[r] * inv_scale) : 0;
        q                   = max(-127, min(127, q));
        drow[lane + 32 * r] = static_cast<std::int8_t>(q);
    }
    if (lane == 0) { scales[row] = scale_h; }
}

__launch_bounds__(256) __global__
    void dequantize_int8_row128_to_fp32_kernel(const std::int8_t* __restrict__ src,
                                               const __half* __restrict__ scales,
                                               float* __restrict__ dst, std::size_t num_rows) {
    constexpr int Warps   = kBlock / 32;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * Warps + warp;
    if (row >= num_rows) return;

    const float raw_scale   = __half2float(scales[row]);
    const float scale       = isfinite(raw_scale) ? raw_scale : 0.0F;
    const std::int8_t* srow = src + row * 128ULL;
    float* drow             = dst + row * 128ULL;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        drow[lane + 32 * r] = static_cast<float>(srow[lane + 32 * r]) * scale;
    }
}

void quantize_fp32_to_int8_row128_launch(const void* src_fp32, void* dst_int8, void* dst_scale_fp16,
                                         std::size_t num_rows, cudaStream_t stream) {
    constexpr std::size_t Warps = kBlock / 32;
    const unsigned grid         = static_cast<unsigned>((num_rows + Warps - 1) / Warps);
    quantize_fp32_to_int8_row128_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const float*>(src_fp32), static_cast<std::int8_t*>(dst_int8),
        static_cast<__half*>(dst_scale_fp16), num_rows);
    CUDA_CHECK(cudaGetLastError());
}

void dequantize_int8_row128_to_fp32_launch(const void* src_int8, const void* src_scale_fp16,
                                           void* dst_fp32, std::size_t num_rows,
                                           cudaStream_t stream) {
    constexpr std::size_t Warps = kBlock / 32;
    const unsigned grid         = static_cast<unsigned>((num_rows + Warps - 1) / Warps);
    dequantize_int8_row128_to_fp32_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const std::int8_t*>(src_int8), static_cast<const __half*>(src_scale_fp16),
        static_cast<float*>(dst_fp32), num_rows);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
