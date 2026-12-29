#pragma once

#include "ninfer/ops/kv_cache_append.h"

namespace ninfer::ops::detail {

void kv_cache_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                            PagedKVLayerView cache, cudaStream_t stream);

void kv_cache_append_nvfp4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  PagedKVLayerView cache, cudaStream_t stream);

void kv_cache_append_nvfp4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& table_rows,
                                        PagedKVBatchLayerView cache, cudaStream_t stream);

void kv_cache_append_k8v4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                 PagedKVLayerView cache, cudaStream_t stream);

void kv_cache_write_anchor_key_page_launch(const Tensor& k_bf16, std::int32_t anchor_slot,
                                           AnchorKeyOverlayView overlay, std::int32_t kv_heads,
                                           cudaStream_t stream);

void qsa_anchor_overlay_reset_launch(const QsaAnchorOverlayState& state, cudaStream_t stream);
void qsa_anchor_overlay_rewind_launch(const QsaAnchorOverlayState& state,
                                      std::int32_t keep_positions, cudaStream_t stream);
void qsa_anchor_overlay_update_launch(const QsaAnchorOverlayState& state, const Tensor& ko_bf16,
                                      const Tensor& first_position, const Tensor& selected,
                                      const Tensor& counts, std::int32_t kv_heads,
                                      cudaStream_t stream);

void quantize_fp32_to_int8_row128_launch(const void* src_fp32, void* dst_int8, void* dst_scale_fp16,
                                         std::size_t num_rows, cudaStream_t stream);
void dequantize_int8_row128_to_fp32_launch(const void* src_int8, const void* src_scale_fp16,
                                           void* dst_fp32, std::size_t num_rows,
                                           cudaStream_t stream);

void kv_cache_append_k8v4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                       const Tensor& valid_columns, const Tensor& table_rows,
                                       PagedKVBatchLayerView cache, cudaStream_t stream);

// Packed BF16 rows (KvCacheStorage::Bf16Packed, ops/kv_cache/bf16p_codec.cuh).
void kv_cache_append_bf16p_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  PagedKVLayerView cache, cudaStream_t stream);

void kv_cache_append_bf16p_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& table_rows,
                                        PagedKVBatchLayerView cache, cudaStream_t stream);

void kv_cache_append_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  const Tensor& valid_columns, const Tensor& table_rows,
                                  PagedKVBatchLayerView cache, cudaStream_t stream);

struct KVCacheAppendPrefixPlan {
    std::int32_t tokens;
    std::int32_t min_count;
    std::int32_t max_count;
};

[[nodiscard]] KVCacheAppendPrefixPlan
kv_cache_append_prefix_resolve_plan(std::int32_t tokens,
                                    KVCacheAppendPrefixExecutionEnvelope envelope);

void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& table_rows,
                                   PagedKVBatchLayerView cache, const KVCacheAppendPrefixPlan& plan,
                                   cudaStream_t stream);
void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& lanes,
                                   CyclicKVCacheLayerView cache,
                                   const KVCacheAppendPrefixPlan& plan, cudaStream_t stream);

} // namespace ninfer::ops::detail
