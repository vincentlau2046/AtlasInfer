// Gate-0 FP64 Oracle & bit-exact symmetry test for AnchorKeyOverlayView over Nvfp4Group16 QSA KV.
#include "core/device_launch.h"
#include "core/paged_kv_storage.h"
#include "cuda_availability.h"
#include "ninfer/kv_policy.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/sparse_attention.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kDim = 256, kKvHeads = 2, kGroup = 8, kQHeads = kKvHeads * kGroup;
constexpr int kTop = 512, kPage = 64;
namespace codec = ninfer::test::quantized_weight::detail;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void hadamard(double* x) {
    for (int stride = 1; stride < kDim; stride *= 2) {
        for (int base = 0; base < kDim; base += 2 * stride) {
            for (int offset = 0; offset < stride; ++offset) {
                const double low          = x[base + offset];
                const double high         = x[base + offset + stride];
                x[base + offset]          = low + high;
                x[base + offset + stride] = low - high;
            }
        }
    }
    for (int d = 0; d < kDim; ++d) x[d] *= 0x1p-4;
}

std::uint8_t nibble(std::uint8_t byte, int d) {
    return static_cast<std::uint8_t>((d & 1) != 0 ? (byte >> 4) : (byte & 0x0fu));
}

struct HostPlane {
    std::vector<std::uint8_t> bytes;
    std::int32_t leading = 0;
    std::size_t element  = 1;
    int heads            = kKvHeads;

    template <class T>
    T at(int page, int head, int slot, int index) const {
        const std::size_t offset =
            ((static_cast<std::size_t>(page) * heads + head) * kPage + slot) * leading + index;
        T value;
        std::memcpy(&value, bytes.data() + offset * element, sizeof(T));
        return value;
    }
};

void run_anchor_case(int first_position, int tokens, std::uint32_t seed) {
    const int length       = first_position + tokens;
    const int pages        = (length + kPage - 1) / kPage;
    const int anchor_pages = std::max(1, pages / 4); // 25% anchored for dense test coverage

    // Fragmented block table
    std::vector<std::int32_t> table(pages);
    std::iota(table.begin(), table.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(table.begin(), table.end(), rng);

    std::vector<float> k(static_cast<std::size_t>(length) * kKvHeads * kDim);
    std::vector<float> v(k.size());
    std::vector<float> q(static_cast<std::size_t>(tokens) * kQHeads * kDim);
    fill_uniform(k, seed + 1, -1.2f, 1.2f);
    fill_uniform(v, seed + 2, -1.8f, 1.8f);
    fill_uniform(q, seed + 3, -1.0f, 1.0f);
    round_to_bf16(k);
    round_to_bf16(v);
    round_to_bf16(q);

    const auto logical = [](int pos, int head) {
        return (static_cast<std::size_t>(pos) * kKvHeads + head) * kDim;
    };
    const auto encode_bf16 = [](const std::vector<float>& vals) {
        std::vector<std::uint16_t> bits(vals.size());
        for (std::size_t i = 0; i < vals.size(); ++i) bits[i] = f32_to_bf16(vals[i]);
        return bits;
    };
    const auto kb = encode_bf16(k), vb = encode_bf16(v), qb = encode_bf16(q);

    const auto alloc_cache = [&](KvCacheStorage st, int num_pages) {
        const PagedKVStorageLayout lay = paged_kv_storage_layout(st, kDim);
        struct Backing {
            std::unique_ptr<GuardedDeviceBuffer> k, v, ks, vs;
            PagedKVLayerView view{};
        } b;
        const auto mk = [&](std::int32_t lead, DType dt) {
            return std::make_unique<GuardedDeviceBuffer>(
                std::max<std::size_t>(std::size_t(lead) * kPage * kKvHeads * num_pages * dtype_size(dt), 1));
        };
        b.k  = mk(lay.key.data_leading_extent, lay.key.data_dtype);
        b.v  = mk(lay.value.data_leading_extent, lay.value.data_dtype);
        b.ks = mk(lay.key.scale_leading_extent, lay.key.scale_dtype);
        b.vs = mk(lay.value.scale_leading_extent, lay.value.scale_dtype);
        b.view.k_pages = Tensor(b.k->data(), lay.key.data_dtype,
                                {lay.key.data_leading_extent, kPage, kKvHeads, num_pages});
        b.view.v_pages = Tensor(b.v->data(), lay.value.data_dtype,
                                {lay.value.data_leading_extent, kPage, kKvHeads, num_pages});
        b.view.k_scale_pages = Tensor(b.ks->data(), lay.key.scale_dtype,
                                      {lay.key.scale_leading_extent, kPage, kKvHeads, num_pages});
        b.view.v_scale_pages = Tensor(b.vs->data(), lay.value.scale_dtype,
                                      {lay.value.scale_leading_extent, kPage, kKvHeads, num_pages});
        b.view.head_dim      = kDim;
        b.view.num_kv_heads  = kKvHeads;
        b.view.storage       = st;
        return b;
    };

    auto nvfp4_cache = alloc_cache(KvCacheStorage::Nvfp4Group16, pages);
    auto k8v4_cache  = alloc_cache(KvCacheStorage::Fp8KeyNvfp4Value, pages);

    GuardedDeviceBuffer d_table(table.size() * 4), d_first(4), d_kin(kb.size() * 2),
        d_vin(vb.size() * 2), d_pos(length * 4);
    d_table.copy_from_host(table.data(), d_table.bytes());
    d_first.copy_from_host(&first_position, 4);
    d_kin.copy_from_host(kb.data(), d_kin.bytes());
    d_vin.copy_from_host(vb.data(), d_vin.bytes());
    std::vector<std::int32_t> pos(length);
    std::iota(pos.begin(), pos.end(), 0);
    d_pos.copy_from_host(pos.data(), d_pos.bytes());

    nvfp4_cache.view.block_table = Tensor(d_table.data(), DType::I32, {pages});
    k8v4_cache.view.block_table  = Tensor(d_table.data(), DType::I32, {pages});

    const Tensor t_kin(d_kin.data(), DType::BF16, {kDim, kKvHeads, length});
    const Tensor t_vin(d_vin.data(), DType::BF16, {kDim, kKvHeads, length});
    const Tensor t_pos(d_pos.data(), DType::I32, {length});
    ops::kv_cache_append(t_kin, t_vin, t_pos, nvfp4_cache.view, nullptr);
    ops::kv_cache_append(t_kin, t_vin, t_pos, k8v4_cache.view, nullptr);

    // Allocate static Anchor Key Overlay slab (symmetric INT8-group64 keys + 4 FP16 scales/row)
    GuardedDeviceBuffer d_anc_k(std::size_t(kDim) * kPage * kKvHeads * anchor_pages);
    GuardedDeviceBuffer d_anc_ks(std::size_t(4) * kPage * kKvHeads * anchor_pages * 2);
    GuardedDeviceBuffer d_page_to_slot(pages * sizeof(std::int32_t));

    // Anchor logical pages 0, 3, 7, ... up to anchor_pages
    std::vector<std::int32_t> host_page_to_slot(pages, -1);
    std::vector<int> anchored_logical_pages;
    for (int s = 0; s < anchor_pages; ++s) {
        const int lp = std::min(pages - 1, s * 3);
        if (host_page_to_slot[table[lp]] >= 0) continue;
        host_page_to_slot[table[lp]] = s;
        anchored_logical_pages.push_back(lp);

        // Write this logical page's BF16 keys into anchor slot `s`
        const int p_begin = lp * kPage;
        const int p_count = std::min(kPage, length - p_begin);
        const Tensor page_k(static_cast<std::byte*>(d_kin.data()) + logical(p_begin, 0) * 2,
                            DType::BF16, {kDim, kKvHeads, p_count});
        AnchorKeyOverlayView ov{
            .k_int8              = d_anc_k.data(),
            .k_scale_fp16        = d_anc_ks.data(),
            .page_to_anchor_slot = static_cast<const std::int32_t*>(d_page_to_slot.data()),
            .anchor_pages        = anchor_pages,
        };
        ops::kv_cache_write_anchor_key_page(page_k, s, ov, kKvHeads, nullptr);
    }
    d_page_to_slot.copy_from_host(host_page_to_slot.data(), d_page_to_slot.bytes());
    cuda_synchronize();

    // Prepare selections & query tensors
    std::vector<int> selected(static_cast<std::size_t>(kTop) * tokens, -1), counts(tokens);
    for (int t = 0; t < tokens; ++t) {
        const int blocks = (first_position + t + 1) / 4;
        std::vector<int> all(blocks);
        std::iota(all.begin(), all.end(), 0);
        if (blocks > kTop) {
            std::shuffle(all.begin(), all.end(), rng);
            all.resize(kTop);
            std::sort(all.begin(), all.end());
        }
        counts[t] = static_cast<int>(all.size());
        std::copy(all.begin(), all.end(), selected.begin() + static_cast<std::ptrdiff_t>(t) * kTop);
    }
    GuardedDeviceBuffer d_q(qb.size() * 2), d_sel(selected.size() * 4), d_cnt(counts.size() * 4);
    GuardedDeviceBuffer d_out_nvfp4(qb.size() * 2), d_out_k8v4(qb.size() * 2),
        d_out_mixed(qb.size() * 2), d_out_disabled(qb.size() * 2);
    d_q.copy_from_host(qb.data(), d_q.bytes());
    d_sel.copy_from_host(selected.data(), d_sel.bytes());
    d_cnt.copy_from_host(counts.data(), d_cnt.bytes());

    const Tensor t_q(d_q.data(), DType::BF16, {kDim, kQHeads, tokens});
    const Tensor t_first(d_first.data(), DType::I32, {1});
    const Tensor t_sel(d_sel.data(), DType::I32, {kTop, tokens});
    const Tensor t_cnt(d_cnt.data(), DType::I32, {tokens});
    const float scale = 1.0f / 16.0f;
    WorkspaceArena workspace(ops::sparse_softmax_attention_workspace_bytes(tokens));

    // 1. Pure Nvfp4Group16 baseline
    Tensor t_out_nvfp4(d_out_nvfp4.data(), DType::BF16, {kDim, kQHeads, tokens});
    ops::sparse_softmax_attention(t_q, t_first, t_sel, t_cnt, nvfp4_cache.view, scale, workspace,
                                  t_out_nvfp4, nullptr);

    // 2. Bit-exact check when overlay attached with all -1 slots
    std::vector<std::int32_t> all_neg1(pages, -1);
    GuardedDeviceBuffer d_all_neg1(pages * 4);
    d_all_neg1.copy_from_host(all_neg1.data(), d_all_neg1.bytes());
    AnchorKeyOverlayView disabled_ov{
        .k_int8              = d_anc_k.data(),
        .k_scale_fp16        = d_anc_ks.data(),
        .page_to_anchor_slot = static_cast<const std::int32_t*>(d_all_neg1.data()),
        .anchor_pages        = anchor_pages,
    };
    PagedKVLayerView disabled_view = nvfp4_cache.view;
    disabled_view.anchor_overlay   = &disabled_ov;
    Tensor t_out_disabled(d_out_disabled.data(), DType::BF16, {kDim, kQHeads, tokens});
    ops::sparse_softmax_attention(t_q, t_first, t_sel, t_cnt, disabled_view, scale, workspace,
                                  t_out_disabled, nullptr);
    cuda_synchronize();

    const auto bits_nvfp4    = from_device<std::uint16_t>(d_out_nvfp4.data(), q.size());
    const auto bits_disabled = from_device<std::uint16_t>(d_out_disabled.data(), q.size());
    check(bits_nvfp4 == bits_disabled,
          "all -1 page_to_anchor_slot must be bit-for-bit identical to Nvfp4Group16");

    // 3. Mixed Anchor Key Overlay run vs independent FP64 Oracle
    AnchorKeyOverlayView active_ov{
        .k_int8              = d_anc_k.data(),
        .k_scale_fp16        = d_anc_ks.data(),
        .page_to_anchor_slot = static_cast<const std::int32_t*>(d_page_to_slot.data()),
        .anchor_pages        = anchor_pages,
    };
    PagedKVLayerView mixed_view = nvfp4_cache.view;
    mixed_view.anchor_overlay   = &active_ov;
    Tensor t_out_mixed(d_out_mixed.data(), DType::BF16, {kDim, kQHeads, tokens});
    ops::sparse_softmax_attention(t_q, t_first, t_sel, t_cnt, mixed_view, scale, workspace,
                                  t_out_mixed, nullptr);
    cuda_synchronize();

    // Build independent FP64 Oracle by decoding main NVFP4 planes + FP8 Anchor Overlay planes on host
    const auto read_plane = [&](GuardedDeviceBuffer& mem, std::int32_t lead, DType dt, int np) {
        HostPlane hp;
        hp.leading = lead;
        hp.element = dtype_size(dt);
        hp.heads   = kKvHeads;
        hp.bytes = from_device<std::uint8_t>(mem.data(), std::size_t(lead) * kPage * kKvHeads * np * hp.element);
        return hp;
    };
    const HostPlane hk_nv4  = read_plane(*nvfp4_cache.k, 128, DType::U8, pages);
    const HostPlane hv_nv4  = read_plane(*nvfp4_cache.v, 128, DType::U8, pages);
    const HostPlane hks_nv4 = read_plane(*nvfp4_cache.ks, 16, DType::U8, pages);
    const HostPlane hvs_nv4 = read_plane(*nvfp4_cache.vs, 16, DType::U8, pages);
    const HostPlane hk_anc  = read_plane(d_anc_k, 256, DType::I8, anchor_pages);
    const HostPlane hks_anc = read_plane(d_anc_ks, 4, DType::FP16, anchor_pages);

    std::vector<double> oracle_k(k.size()), oracle_v(v.size());
    for (int p = 0; p < length; ++p) {
        const int phys_page   = table[p / kPage];
        const int slot_in_pg  = p % kPage;
        const int anchor_slot = host_page_to_slot[phys_page];
        for (int h = 0; h < kKvHeads; ++h) {
            for (int d = 0; d < kDim; ++d) {
                if (anchor_slot >= 0) {
                    oracle_k[logical(p, h) + d] =
                        double(hk_anc.at<std::int8_t>(anchor_slot, h, slot_in_pg, d)) *
                        double(codec::f16_to_f32(
                            hks_anc.at<std::uint16_t>(anchor_slot, h, slot_in_pg, d / 64)));
                } else {
                    oracle_k[logical(p, h) + d] =
                        codec::decode_e2m1(nibble(hk_nv4.at<std::uint8_t>(phys_page, h, slot_in_pg, d / 2), d)) *
                        codec::decode_e4m3fn(hks_nv4.at<std::uint8_t>(phys_page, h, slot_in_pg, d / 16));
                }
                oracle_v[logical(p, h) + d] =
                    codec::decode_e2m1(nibble(hv_nv4.at<std::uint8_t>(phys_page, h, slot_in_pg, d / 2), d)) *
                    codec::decode_e4m3fn(hvs_nv4.at<std::uint8_t>(phys_page, h, slot_in_pg, d / 16));
            }
        }
    }

    const auto bits_mixed = from_device<std::uint16_t>(d_out_mixed.data(), q.size());
    double max_abs_err = 0.0;
    for (int t = 0; t < tokens; ++t) {
        const int p = first_position + t, tail = (p + 1) / 4 * 4;
        std::vector<int> positions;
        for (int i = 0; i < counts[t]; ++i)
            for (int j = 0; j < 4; ++j)
                positions.push_back(selected[static_cast<std::size_t>(t) * kTop + i] * 4 + j);
        for (int j = tail; j <= p; ++j) positions.push_back(j);

        for (int h = 0; h < kQHeads; ++h) {
            const int kv = h / kGroup;
            std::array<double, kDim> query{};
            for (int d = 0; d < kDim; ++d)
                query[d] = q[(static_cast<std::size_t>(t) * kQHeads + h) * kDim + d];
            hadamard(query.data());
            std::vector<double> logits(positions.size());
            double mx = -INFINITY;
            for (std::size_t i = 0; i < positions.size(); ++i) {
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) dot += query[d] * oracle_k[logical(positions[i], kv) + d];
                logits[i] = dot * scale;
                mx        = std::max(mx, logits[i]);
            }
            double sum = 0.0;
            for (double& l : logits) sum += (l = std::exp(l - mx));
            std::array<double, kDim> out_row{};
            for (int d = 0; d < kDim; ++d) {
                double o = 0.0;
                for (std::size_t i = 0; i < positions.size(); ++i)
                    o += logits[i] * oracle_v[logical(positions[i], kv) + d];
                out_row[d] = o / sum;
            }
            hadamard(out_row.data());
            for (int d = 0; d < kDim; ++d) {
                const std::size_t idx = (static_cast<std::size_t>(t) * kQHeads + h) * kDim + d;
                const double actual   = double(bf16_to_f32(bits_mixed[idx]));
                max_abs_err           = std::max(max_abs_err, std::abs(actual - out_row[d]));
            }
        }
    }
    check(max_abs_err <= 2e-3, "mixed AnchorKeyOverlay QSA output exceeded 2e-3 FP64 oracle error");

    // 4. 100% anchored INT8-group64 overlay must also match independent FP64 Hadamard oracle <= 2e-3
    GuardedDeviceBuffer d_anc_all_k(std::size_t(kDim) * kPage * kKvHeads * pages);
    GuardedDeviceBuffer d_anc_all_ks(std::size_t(4) * kPage * kKvHeads * pages * 2);
    GuardedDeviceBuffer d_all_mapped(pages * 4);
    std::vector<std::int32_t> host_all_mapped(pages, -1);
    for (int lp = 0; lp < pages; ++lp) {
        host_all_mapped[table[lp]] = lp;
        const int p_begin = lp * kPage;
        const int p_count = std::min(kPage, length - p_begin);
        const Tensor page_k(static_cast<std::byte*>(d_kin.data()) + logical(p_begin, 0) * 2,
                            DType::BF16, {kDim, kKvHeads, p_count});
        AnchorKeyOverlayView full_ov{
            .k_int8              = d_anc_all_k.data(),
            .k_scale_fp16        = d_anc_all_ks.data(),
            .page_to_anchor_slot = static_cast<const std::int32_t*>(d_all_mapped.data()),
            .anchor_pages        = pages,
        };
        ops::kv_cache_write_anchor_key_page(page_k, lp, full_ov, kKvHeads, nullptr);
    }
    d_all_mapped.copy_from_host(host_all_mapped.data(), d_all_mapped.bytes());

    AnchorKeyOverlayView full_ov{
        .k_int8              = d_anc_all_k.data(),
        .k_scale_fp16        = d_anc_all_ks.data(),
        .page_to_anchor_slot = static_cast<const std::int32_t*>(d_all_mapped.data()),
        .anchor_pages        = pages,
    };
    PagedKVLayerView all_anchored_view = nvfp4_cache.view;
    all_anchored_view.anchor_overlay   = &full_ov;

    ops::sparse_softmax_attention(t_q, t_first, t_sel, t_cnt, all_anchored_view, scale, workspace,
                                  t_out_mixed, nullptr);
    cuda_synchronize();

    const HostPlane hk_all  = read_plane(d_anc_all_k, 256, DType::I8, pages);
    const HostPlane hks_all = read_plane(d_anc_all_ks, 4, DType::FP16, pages);
    std::vector<double> oracle_k_all(k.size());
    for (int p = 0; p < length; ++p) {
        const int lp         = p / kPage;
        const int slot_in_pg = p % kPage;
        for (int h = 0; h < kKvHeads; ++h) {
            for (int d = 0; d < kDim; ++d) {
                oracle_k_all[logical(p, h) + d] =
                    double(hk_all.at<std::int8_t>(lp, h, slot_in_pg, d)) *
                    double(codec::f16_to_f32(hks_all.at<std::uint16_t>(lp, h, slot_in_pg, d / 64)));
            }
        }
    }
    const auto bits_full = from_device<std::uint16_t>(d_out_mixed.data(), q.size());
    double max_full_err  = 0.0;
    for (int t = 0; t < tokens; ++t) {
        const int p = first_position + t, tail = (p + 1) / 4 * 4;
        std::vector<int> positions;
        for (int i = 0; i < counts[t]; ++i)
            for (int j = 0; j < 4; ++j)
                positions.push_back(selected[static_cast<std::size_t>(t) * kTop + i] * 4 + j);
        for (int j = tail; j <= p; ++j) positions.push_back(j);
        for (int h = 0; h < kQHeads; ++h) {
            const int kv = h / kGroup;
            std::array<double, kDim> query{};
            for (int d = 0; d < kDim; ++d)
                query[d] = q[(static_cast<std::size_t>(t) * kQHeads + h) * kDim + d];
            hadamard(query.data());
            std::vector<double> logits(positions.size());
            double mx = -INFINITY;
            for (std::size_t i = 0; i < positions.size(); ++i) {
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) dot += query[d] * oracle_k_all[logical(positions[i], kv) + d];
                logits[i] = dot * scale;
                mx        = std::max(mx, logits[i]);
            }
            double sum = 0.0;
            for (double& l : logits) sum += (l = std::exp(l - mx));
            std::array<double, kDim> out_row{};
            for (int d = 0; d < kDim; ++d) {
                double o = 0.0;
                for (std::size_t i = 0; i < positions.size(); ++i)
                    o += logits[i] * oracle_v[logical(positions[i], kv) + d];
                out_row[d] = o / sum;
            }
            hadamard(out_row.data());
            for (int d = 0; d < kDim; ++d) {
                const std::size_t idx = (static_cast<std::size_t>(t) * kQHeads + h) * kDim + d;
                const double actual   = double(bf16_to_f32(bits_full[idx]));
                max_full_err          = std::max(max_full_err, std::abs(actual - out_row[d]));
            }
        }
    }
    check(max_full_err <= 2e-3,
          "100% anchored INT8-group64 overlay exceeded 2e-3 FP64 Hadamard oracle error");
    (void)k8v4_cache;
    (void)d_out_k8v4;
}

void test_kv_policy_parsing() {
    check(parse_kv_policy("nvfp4-vanilla") == KvPolicy::Vanilla, "parse nvfp4-vanilla");
    check(parse_kv_policy("nvfp4-anchor-qsa") == KvPolicy::AnchorQsa, "parse nvfp4-anchor-qsa");
    check(!parse_kv_policy("unknown-policy").has_value(), "reject unknown kv-policy");
    check(resolve_kv_anchor_budget_pct(KvPolicy::Vanilla, std::nullopt) == 0U, "vanilla default 0");
    check(resolve_kv_anchor_budget_pct(KvPolicy::AnchorQsa, std::nullopt) == 8U,
          "anchor-qsa default 8");
    check(resolve_kv_anchor_budget_pct(KvPolicy::AnchorQsa, 12U) == 12U,
          "anchor-qsa explicit 12 preserved regardless of arg order");
    bool threw_zero = false;
    try {
        (void)resolve_kv_anchor_budget_pct(KvPolicy::AnchorQsa, 0U);
    } catch (const std::invalid_argument&) { threw_zero = true; }
    check(threw_zero, "explicit --kv-anchor-budget-pct 0 with anchor-qsa must throw");

    // Long-range Empirical-Bayes normalization & root logical-page priority:
    // 1) Non-root page (lp >= 4) with 0 long-range hits gets 0 score (never blind-fills free slots).
    check(compute_anchor_chunk_page_score(/*raw_hits=*/0U, /*pos0=*/0, /*tokens=*/2048,
                                          /*lp=*/10) == 0U,
          "zero-hit non-root page must score 0");
    // 2) Root logical pages (lp < 4) get positive priority floor even before downstream hits.
    check(compute_anchor_chunk_page_score(/*raw_hits=*/0U, /*pos0=*/0, /*tokens=*/2048,
                                          /*lp=*/0) >= 2048U,
          "root logical page lp < 4 must receive root priority floor");
    // 3) Empirical-Bayes shrinkage prior tau_0=256: a page with 1000 long-range hits over 1024
    //    eligible distant queries (density ~0.98) beats a tiny-sample page with 32 hits over 64
    //    eligible queries (density 0.50 shrunk by 64/(64+256)).
    const std::uint32_t strong_long =
        compute_anchor_chunk_page_score(/*raw_hits=*/1000U, /*pos0=*/0, /*tokens=*/2048, /*lp=*/8);
    const std::uint32_t tiny_tail =
        compute_anchor_chunk_page_score(/*raw_hits=*/32U, /*pos0=*/0, /*tokens=*/2048, /*lp=*/23);
    check(strong_long > tiny_tail && tiny_tail > 0U,
          "Empirical-Bayes shrinkage must favor high-confidence long-range anchor over tiny sample");
    // 4) Small chunk (< 512 tokens) clamps denominator safely without div-by-zero.
    check(compute_anchor_chunk_page_score(/*raw_hits=*/8U, /*pos0=*/2040, /*tokens=*/12,
                                          /*lp=*/31) > 0U,
          "partial tail page denominator clamp must stay positive");
    check(parse_resting_state_codec("int8") == RestingStateCodec::Int8PerRow128, "parse int8 codec");
    check(parse_resting_state_codec("fp32") == RestingStateCodec::Fp32, "parse fp32 codec");
    check(!parse_resting_state_codec("fp4").has_value(), "reject invalid resting codec");
}

void test_anchor_overlay_budget_overflow_zero_copy_demotion() {
    constexpr int pages        = 32;
    constexpr int anchor_pages = 4;
    constexpr int root_pages   = 1;

    GuardedDeviceBuffer d_anc_k(std::size_t(kDim) * kPage * kKvHeads * anchor_pages);
    GuardedDeviceBuffer d_anc_ks(std::size_t(4) * kPage * kKvHeads * anchor_pages * 2);
    GuardedDeviceBuffer d_page_to_slot(pages * 4);
    GuardedDeviceBuffer d_slot_to_page(anchor_pages * 4);
    GuardedDeviceBuffer d_slot_hits(anchor_pages * 4);
    GuardedDeviceBuffer d_stats(3 * sizeof(std::uint64_t));

    ops::QsaAnchorOverlayState state{
        .k_int8              = d_anc_k.data(),
        .k_scale_fp16        = d_anc_ks.data(),
        .page_to_anchor_slot = static_cast<std::int32_t*>(d_page_to_slot.data()),
        .slot_to_page        = static_cast<std::int32_t*>(d_slot_to_page.data()),
        .slot_hits           = static_cast<std::uint32_t*>(d_slot_hits.data()),
        .stats               = static_cast<std::uint64_t*>(d_stats.data()),
        .total_pages         = pages,
        .anchor_pages        = anchor_pages,
        .root_pinned_pages   = root_pages,
    };
    ops::qsa_anchor_overlay_reset(state, nullptr);

    // Prepare 12 pages (768 tokens) of BF16 keys and QSA selections heavily hitting page 0 (root) and page 2, 5, 9
    constexpr int chunk_tokens = 64;
    std::vector<float> k_f32(std::size_t(chunk_tokens) * kKvHeads * kDim, 0.5f);
    std::vector<std::uint16_t> k_bf16(k_f32.size());
    for (std::size_t i = 0; i < k_f32.size(); ++i) k_bf16[i] = f32_to_bf16(k_f32[i]);
    GuardedDeviceBuffer d_ko(k_bf16.size() * 2), d_first(4), d_sel(kTop * chunk_tokens * 4),
        d_cnt(chunk_tokens * 4);
    d_ko.copy_from_host(k_bf16.data(), d_ko.bytes());

    for (int pg = 0; pg < 12; ++pg) {
        const int first_pos = pg * kPage;
        d_first.copy_from_host(&first_pos, 4);
        std::vector<int> sel(kTop * chunk_tokens, 0);
        std::vector<int> cnt(chunk_tokens, 8);
        // Queries heavily attend to blocks in logical page 2 (blocks 32..35) and page 5 (blocks 80..83)
        for (int t = 0; t < chunk_tokens; ++t) {
            sel[t * kTop + 0] = 0; // root page 0
            sel[t * kTop + 1] = pg >= 2 ? 32 : 0;
            sel[t * kTop + 2] = pg >= 2 ? 33 : 0;
            sel[t * kTop + 3] = pg >= 5 ? 80 : 0;
            sel[t * kTop + 4] = pg >= 5 ? 81 : 0;
            sel[t * kTop + 5] = pg * 16;
            sel[t * kTop + 6] = pg * 16 + 1;
            sel[t * kTop + 7] = pg * 16 + 2;
        }
        d_sel.copy_from_host(sel.data(), d_sel.bytes());
        d_cnt.copy_from_host(cnt.data(), d_cnt.bytes());

        const Tensor t_ko(d_ko.data(), DType::BF16, {kDim, kKvHeads, chunk_tokens});
        const Tensor t_first(d_first.data(), DType::I32, {1});
        const Tensor t_sel(d_sel.data(), DType::I32, {kTop, chunk_tokens});
        const Tensor t_cnt(d_cnt.data(), DType::I32, {chunk_tokens});
        ops::qsa_anchor_overlay_update(state, t_ko, t_first, t_sel, t_cnt, kKvHeads, nullptr);
    }
    cuda_synchronize();

    const auto p2s   = from_device<std::int32_t>(d_page_to_slot.data(), pages);
    const auto s2p   = from_device<std::int32_t>(d_slot_to_page.data(), anchor_pages);
    const auto stats = from_device<std::uint64_t>(d_stats.data(), 2);

    check(p2s[0] == 0 && s2p[0] == 0, "root page 0 must remain permanently pinned in slot 0");
    int mapped_count = 0;
    for (int p = 0; p < pages; ++p) {
        if (p2s[p] >= 0) {
            check(p2s[p] < anchor_pages, "anchor slot out of range");
            check(s2p[p2s[p]] == p, "bijection mismatch between page_to_slot and slot_to_page");
            ++mapped_count;
        }
    }
    check(mapped_count == anchor_pages, "all 4 anchor slots must be utilized without overflow");
    check(p2s[2] >= 0 && p2s[5] >= 0, "QSA high-hit pages 2 and 5 must be retained over cold pages");
    check(stats[0] >= 4 && stats[1] >= 1, "promotions and O(1) demotions must both be recorded");

    // Sequence rewind to position 192 (3 pages -> pages >= 3 must demote cleanly to -1)
    ops::qsa_anchor_overlay_rewind(state, /*keep_positions=*/192, nullptr);
    cuda_synchronize();
    const auto p2s_rew = from_device<std::int32_t>(d_page_to_slot.data(), pages);
    check(p2s_rew[0] == 0 && p2s_rew[2] >= 0, "pages < 3 preserved across rewind");
    for (int p = 3; p < pages; ++p) {
        check(p2s_rew[p] == -1, "pages >= rewind frontier must demote to -1");
    }
}

void test_anchor_overlay_shuffled_block_table_physical_mapping() {
    constexpr int pages        = 16;
    constexpr int anchor_pages = 4;
    constexpr int root_pages   = 1;

    // Reversed block_table: logical page lp -> physical page (pages - 1 - lp)
    std::vector<std::int32_t> rev_table(pages);
    for (int lp = 0; lp < pages; ++lp) rev_table[lp] = (pages - 1) - lp;

    GuardedDeviceBuffer d_anc_k(std::size_t(kDim) * kPage * kKvHeads * anchor_pages);
    GuardedDeviceBuffer d_anc_ks(std::size_t(4) * kPage * kKvHeads * anchor_pages * 2);
    GuardedDeviceBuffer d_page_to_slot(pages * 4);
    GuardedDeviceBuffer d_slot_to_page(anchor_pages * 4);
    GuardedDeviceBuffer d_slot_hits(anchor_pages * 4);
    GuardedDeviceBuffer d_stats(3 * sizeof(std::uint64_t));
    GuardedDeviceBuffer d_table(pages * 4);
    d_table.copy_from_host(rev_table.data(), d_table.bytes());

    ops::QsaAnchorOverlayState state{
        .k_int8              = d_anc_k.data(),
        .k_scale_fp16        = d_anc_ks.data(),
        .page_to_anchor_slot = static_cast<std::int32_t*>(d_page_to_slot.data()),
        .slot_to_page        = static_cast<std::int32_t*>(d_slot_to_page.data()),
        .slot_hits           = static_cast<std::uint32_t*>(d_slot_hits.data()),
        .stats               = static_cast<std::uint64_t*>(d_stats.data()),
        .block_table         = static_cast<const std::int32_t*>(d_table.data()),
        .total_pages         = pages,
        .anchor_pages        = anchor_pages,
        .root_pinned_pages   = root_pages,
    };
    ops::qsa_anchor_overlay_reset(state, nullptr);

    constexpr int chunk_tokens = 64;
    std::vector<std::uint16_t> k_bf16(std::size_t(chunk_tokens) * kKvHeads * kDim, f32_to_bf16(0.5f));
    GuardedDeviceBuffer d_ko(k_bf16.size() * 2), d_first(4), d_sel(kTop * chunk_tokens * 4),
        d_cnt(chunk_tokens * 4);
    d_ko.copy_from_host(k_bf16.data(), d_ko.bytes());

    for (int lp = 0; lp < 8; ++lp) {
        const int first_pos = lp * kPage;
        d_first.copy_from_host(&first_pos, 4);
        std::vector<int> sel(kTop * chunk_tokens, 0);
        std::vector<int> cnt(chunk_tokens, 6);
        for (int t = 0; t < chunk_tokens; ++t) {
            sel[t * kTop + 0] = 0;
            sel[t * kTop + 1] = lp >= 2 ? 32 : 0; // logical page 2
            sel[t * kTop + 2] = lp >= 2 ? 33 : 0;
            sel[t * kTop + 3] = lp >= 5 ? 80 : 0; // logical page 5
            sel[t * kTop + 4] = lp >= 5 ? 81 : 0;
            sel[t * kTop + 5] = lp * 16;
        }
        d_sel.copy_from_host(sel.data(), d_sel.bytes());
        d_cnt.copy_from_host(cnt.data(), d_cnt.bytes());
        const Tensor t_ko(d_ko.data(), DType::BF16, {kDim, kKvHeads, chunk_tokens});
        const Tensor t_first(d_first.data(), DType::I32, {1});
        const Tensor t_sel(d_sel.data(), DType::I32, {kTop, chunk_tokens});
        const Tensor t_cnt(d_cnt.data(), DType::I32, {chunk_tokens});
        ops::qsa_anchor_overlay_update(state, t_ko, t_first, t_sel, t_cnt, kKvHeads, nullptr);
    }
    cuda_synchronize();

    const auto p2s = from_device<std::int32_t>(d_page_to_slot.data(), pages);
    check(p2s[rev_table[0]] == 0, "root physical page rev_table[0] must be pinned in slot 0");
    check(p2s[0] == -1, "logical page 0 physical index 0 must NOT be falsely mapped under reversed table");
    check(p2s[rev_table[2]] >= 0 && p2s[rev_table[5]] >= 0,
          "high-hit logical pages 2 and 5 must map at their physical pages rev_table[2], rev_table[5]");

    // Verify sparse_softmax_attention reading through the reversed block_table + updated overlay
    // matches the exact analytical FP64 value (constant V=0.25 -> Hadamard-invariant output=0.25) <= 2e-3.
    const int attn_len = 8 * kPage;
    std::vector<std::uint16_t> k_all_bf16(std::size_t(attn_len) * kKvHeads * kDim, f32_to_bf16(0.5f));
    std::vector<std::uint16_t> v_all_bf16(std::size_t(attn_len) * kKvHeads * kDim, f32_to_bf16(0.375f));
    std::vector<std::int32_t> pos_all(attn_len);
    std::iota(pos_all.begin(), pos_all.end(), 0);
    GuardedDeviceBuffer d_k_all(k_all_bf16.size() * 2), d_v_all(v_all_bf16.size() * 2),
        d_pos_all(attn_len * 4);
    d_k_all.copy_from_host(k_all_bf16.data(), d_k_all.bytes());
    d_v_all.copy_from_host(v_all_bf16.data(), d_v_all.bytes());
    d_pos_all.copy_from_host(pos_all.data(), d_pos_all.bytes());

    const PagedKVStorageLayout lay = paged_kv_storage_layout(KvCacheStorage::Nvfp4Group16, kDim);
    GuardedDeviceBuffer d_kv_k(std::size_t(lay.key.data_leading_extent) * kPage * kKvHeads * pages *
                               dtype_size(lay.key.data_dtype));
    GuardedDeviceBuffer d_kv_v(std::size_t(lay.value.data_leading_extent) * kPage * kKvHeads * pages *
                               dtype_size(lay.value.data_dtype));
    GuardedDeviceBuffer d_kv_ks(std::size_t(lay.key.scale_leading_extent) * kPage * kKvHeads * pages *
                                dtype_size(lay.key.scale_dtype));
    GuardedDeviceBuffer d_kv_vs(std::size_t(lay.value.scale_leading_extent) * kPage * kKvHeads * pages *
                                dtype_size(lay.value.scale_dtype));
    PagedKVLayerView nv4_view{};
    nv4_view.k_pages       = Tensor(d_kv_k.data(), lay.key.data_dtype,
                                    {lay.key.data_leading_extent, kPage, kKvHeads, pages});
    nv4_view.v_pages       = Tensor(d_kv_v.data(), lay.value.data_dtype,
                                    {lay.value.data_leading_extent, kPage, kKvHeads, pages});
    nv4_view.k_scale_pages = Tensor(d_kv_ks.data(), lay.key.scale_dtype,
                                    {lay.key.scale_leading_extent, kPage, kKvHeads, pages});
    nv4_view.v_scale_pages = Tensor(d_kv_vs.data(), lay.value.scale_dtype,
                                    {lay.value.scale_leading_extent, kPage, kKvHeads, pages});
    nv4_view.block_table   = Tensor(d_table.data(), DType::I32, {pages});
    nv4_view.head_dim      = kDim;
    nv4_view.num_kv_heads  = kKvHeads;
    nv4_view.storage       = KvCacheStorage::Nvfp4Group16;

    const Tensor t_k_all(d_k_all.data(), DType::BF16, {kDim, kKvHeads, attn_len});
    const Tensor t_v_all(d_v_all.data(), DType::BF16, {kDim, kKvHeads, attn_len});
    const Tensor t_pos_all(d_pos_all.data(), DType::I32, {attn_len});
    ops::kv_cache_append(t_k_all, t_v_all, t_pos_all, nv4_view, nullptr);

    std::vector<std::uint16_t> q_bf16(std::size_t(kQHeads) * kDim, f32_to_bf16(0.125f));
    GuardedDeviceBuffer d_q_one(q_bf16.size() * 2), d_out_one(q_bf16.size() * 2),
        d_qpos(4), d_qsel(kTop * 4), d_qcnt(4);
    d_q_one.copy_from_host(q_bf16.data(), d_q_one.bytes());
    int qpos = attn_len - 1;
    std::vector<int> qsel(kTop, 0);
    qsel[0] = 0;
    qsel[1] = 32; // logical page 2 (anchored at rev_table[2])
    qsel[2] = 80; // logical page 5 (anchored at rev_table[5])
    int qcnt = 3;
    d_qpos.copy_from_host(&qpos, 4);
    d_qsel.copy_from_host(qsel.data(), d_qsel.bytes());
    d_qcnt.copy_from_host(&qcnt, 4);

    AnchorKeyOverlayView ov_view{
        .k_int8              = d_anc_k.data(),
        .k_scale_fp16        = d_anc_ks.data(),
        .page_to_anchor_slot = static_cast<const std::int32_t*>(d_page_to_slot.data()),
        .anchor_pages        = anchor_pages,
    };
    nv4_view.anchor_overlay = &ov_view;
    WorkspaceArena rev_ws(ops::sparse_softmax_attention_workspace_bytes(1));
    const Tensor t_q_one(d_q_one.data(), DType::BF16, {kDim, kQHeads, 1});
    Tensor t_out_one(d_out_one.data(), DType::BF16, {kDim, kQHeads, 1});
    const Tensor t_qpos(d_qpos.data(), DType::I32, {1});
    const Tensor t_qsel(d_qsel.data(), DType::I32, {kTop, 1});
    const Tensor t_qcnt(d_qcnt.data(), DType::I32, {1});
    ops::sparse_softmax_attention(t_q_one, t_qpos, t_qsel, t_qcnt, nv4_view, 1.0f / 16.0f, rev_ws,
                                  t_out_one, nullptr);
    cuda_synchronize();
    const auto out_bits = from_device<std::uint16_t>(d_out_one.data(), q_bf16.size());
    double max_err_rev = 0.0;
    for (std::uint16_t b : out_bits) {
        max_err_rev = std::max(max_err_rev, std::abs(double(bf16_to_f32(b)) - 0.375));
    }
    check(max_err_rev <= 2e-3,
          "sparse_softmax_attention on reversed block_table after qsa_anchor_overlay_update exceeded 2e-3");

    // Rewind to logical position 192 (keep logical pages < 3 -> rev_table[5] must demote to -1)
    ops::qsa_anchor_overlay_rewind(state, /*keep_positions=*/192, nullptr);
    cuda_synchronize();
    const auto p2s_rew = from_device<std::int32_t>(d_page_to_slot.data(), pages);
    check(p2s_rew[rev_table[0]] == 0 && p2s_rew[rev_table[2]] >= 0,
          "physical pages for logical < 3 preserved across rewind");
    check(p2s_rew[rev_table[5]] == -1, "physical page for logical page 5 must demote to -1");
}

void test_long_range_anchor_beats_local_diagonal_noise() {
    // 2048-token prefill starting at position 256 (logical pages 4..35, all non-root) with only
    // 4 anchor slots:
    // - Pages 28..35 receive ONLY local diagonal self-attention hits (< 512 tokens away) -> MUST be
    //   filtered out (score == 0, never admitted!).
    // - Pages 6, 8, 10, 12 receive genuine long-range hits (>= 512 tokens away from later queries)
    //   -> MUST win all 4 anchor slots!
    constexpr int total_pages  = 40;
    constexpr int anchor_pages = 4;
    constexpr int pos0         = 256; // logical page 4
    constexpr int chunk_tokens = 2048;

    std::vector<std::int32_t> table(total_pages);
    for (int i = 0; i < total_pages; ++i) table[i] = (total_pages - 1) - i;

    GuardedDeviceBuffer d_anc_k(std::size_t(kDim) * kPage * kKvHeads * anchor_pages);
    GuardedDeviceBuffer d_anc_ks(std::size_t(4) * kPage * kKvHeads * anchor_pages * 2);
    GuardedDeviceBuffer d_page_to_slot(total_pages * 4);
    GuardedDeviceBuffer d_slot_to_page(anchor_pages * 4);
    GuardedDeviceBuffer d_slot_hits(anchor_pages * 4);
    GuardedDeviceBuffer d_stats(3 * sizeof(std::uint64_t));
    GuardedDeviceBuffer d_table(total_pages * 4);
    d_table.copy_from_host(table.data(), d_table.bytes());

    ops::QsaAnchorOverlayState state{
        .k_int8              = d_anc_k.data(),
        .k_scale_fp16        = d_anc_ks.data(),
        .page_to_anchor_slot = static_cast<std::int32_t*>(d_page_to_slot.data()),
        .slot_to_page        = static_cast<std::int32_t*>(d_slot_to_page.data()),
        .slot_hits           = static_cast<std::uint32_t*>(d_slot_hits.data()),
        .stats               = static_cast<std::uint64_t*>(d_stats.data()),
        .block_table         = static_cast<const std::int32_t*>(d_table.data()),
        .total_pages         = total_pages,
        .anchor_pages        = anchor_pages,
        .root_pinned_pages   = 0,
    };
    ops::qsa_anchor_overlay_reset(state, nullptr);

    std::vector<std::uint16_t> k_bf16(std::size_t(chunk_tokens) * kKvHeads * kDim, f32_to_bf16(0.5f));
    std::vector<int> sel(std::size_t(kTop) * chunk_tokens, -1);
    std::vector<int> cnt(chunk_tokens, 0);

    for (int t = 0; t < chunk_tokens; ++t) {
        const int abs_pos = pos0 + t;
        const int cur_lp  = abs_pos / kPage;
        int c             = 0;
        // Every page gets heavy local diagonal hits (< 512 tok distance)
        sel[std::size_t(t) * kTop + c++] = cur_lp * 16;
        sel[std::size_t(t) * kTop + c++] = cur_lp * 16 + 1;
        // Distant queries (t >= 1024 -> abs_pos >= 1280) attend long-range (>= 512 tok) to lp 6,8,10,12
        if (abs_pos >= 12 * kPage + 512) {
            sel[std::size_t(t) * kTop + c++] = 6 * 16;
            sel[std::size_t(t) * kTop + c++] = 8 * 16;
            sel[std::size_t(t) * kTop + c++] = 10 * 16;
            sel[std::size_t(t) * kTop + c++] = 12 * 16;
        }
        cnt[t] = c;
    }

    GuardedDeviceBuffer d_ko(k_bf16.size() * 2), d_first(4), d_sel(sel.size() * 4),
        d_cnt(cnt.size() * 4);
    d_ko.copy_from_host(k_bf16.data(), d_ko.bytes());
    d_first.copy_from_host(&pos0, 4);
    d_sel.copy_from_host(sel.data(), d_sel.bytes());
    d_cnt.copy_from_host(cnt.data(), d_cnt.bytes());

    const Tensor t_ko(d_ko.data(), DType::BF16, {kDim, kKvHeads, chunk_tokens});
    const Tensor t_first(d_first.data(), DType::I32, {1});
    const Tensor t_sel(d_sel.data(), DType::I32, {kTop, chunk_tokens});
    const Tensor t_cnt(d_cnt.data(), DType::I32, {chunk_tokens});
    ops::qsa_anchor_overlay_update(state, t_ko, t_first, t_sel, t_cnt, kKvHeads, nullptr);
    cuda_synchronize();

    const auto p2s = from_device<std::int32_t>(d_page_to_slot.data(), total_pages);
    for (int lp : {6, 8, 10, 12}) {
        check(p2s[table[lp]] >= 0, "long-range anchor page must win an anchor slot");
    }
    for (int lp = 28; lp <= 35; ++lp) {
        check(p2s[table[lp]] == -1,
              "tail pages with only <512-tok local diagonal hits must NOT enter anchor pool");
    }
}

void test_resting_int8_row128_codec_roundtrip() {
    constexpr std::size_t kRows  = 4096; // Exact 1 GDN layer ssm size (32 heads x 128 x 128)
    constexpr std::size_t kElems = kRows * 128;
    std::vector<float> src(kElems, 0.0f);
    fill_uniform(src, 20261225, -4.0f, 4.0f);
    // Zero out row 0 and row 1234 completely to verify zero-row safety (no NaN/Inf)
    for (std::size_t d = 0; d < 128; ++d) {
        src[d]              = 0.0f;
        src[1234 * 128 + d] = 0.0f;
    }
    GuardedDeviceBuffer d_src(kElems * sizeof(float)), d_i8(kElems), d_sc(kRows * 2),
        d_dst(kElems * sizeof(float));
    d_src.copy_from_host(src.data(), d_src.bytes());
    ops::quantize_fp32_to_int8_row128(d_src.data(), d_i8.data(), d_sc.data(), kRows, nullptr);
    ops::dequantize_int8_row128_to_fp32(d_i8.data(), d_sc.data(), d_dst.data(), kRows, nullptr);
    cuda_synchronize();

    const auto dst = from_device<float>(d_dst.data(), kElems);
    double max_err = 0.0;
    for (std::size_t i = 0; i < kElems; ++i) {
        check(std::isfinite(dst[i]), "Rest-INT8 dequantized value must be finite");
        if (i < 128 || (i >= 1234 * 128 && i < 1235 * 128)) {
            check(dst[i] == 0.0f, "all-zero row must round-trip to exact 0.0f");
        }
        max_err = std::max(max_err, std::abs(double(dst[i]) - double(src[i])));
    }
    // Symmetric INT8 over [-4, 4] has step ~4/127 = 0.0315 -> max rounding error <= 0.025
    check(max_err <= 0.025, "Rest-INT8 row128 round-trip error exceeded bound");

    // Non-finite & FP16-scale-overflow outlier guard: single 1e7f, +Inf, -Inf, or NaN must NEVER
    // poison a 128-element row with NaN/Inf on dequantize.
    std::vector<float> edge(4 * 128, 1.0f);
    edge[0 * 128 + 3] = 1.0e7f;                                    // > 65504 * 127
    edge[1 * 128 + 5] = std::numeric_limits<float>::infinity();    // +Inf
    edge[2 * 128 + 7] = -std::numeric_limits<float>::infinity();   // -Inf
    edge[3 * 128 + 9] = std::numeric_limits<float>::quiet_NaN();   // NaN
    GuardedDeviceBuffer de_src(edge.size() * sizeof(float)), de_i8(edge.size()), de_sc(4 * 2),
        de_dst(edge.size() * sizeof(float));
    de_src.copy_from_host(edge.data(), de_src.bytes());
    ops::quantize_fp32_to_int8_row128(de_src.data(), de_i8.data(), de_sc.data(), 4, nullptr);
    ops::dequantize_int8_row128_to_fp32(de_i8.data(), de_sc.data(), de_dst.data(), 4, nullptr);
    cuda_synchronize();
    const auto ed = from_device<float>(de_dst.data(), edge.size());
    for (float v : ed) {
        check(std::isfinite(v), "Rest-INT8 outlier/Inf/NaN guard must produce only finite values");
    }
}

void test_parallel_plan_kernel_non_aligned_anchor_pages_and_speed() {
    // Prime non-256-aligned anchor_pages = 1637, total_pages = 4096, tokens = 2048:
    // verifies bijection invariant + 100 launches complete in < 25 ms on GPU.
    constexpr int total_pages  = 4096;
    constexpr int anchor_pages = 1637;
    constexpr int chunk_tokens = 2048;

    std::vector<std::int32_t> table(total_pages);
    std::iota(table.begin(), table.end(), 0);
    std::mt19937 rng(20261225);
    std::shuffle(table.begin(), table.end(), rng);

    GuardedDeviceBuffer d_anc_k(std::size_t(kDim) * kPage * kKvHeads * anchor_pages);
    GuardedDeviceBuffer d_anc_ks(std::size_t(4) * kPage * kKvHeads * anchor_pages * 2);
    GuardedDeviceBuffer d_page_to_slot(total_pages * 4);
    GuardedDeviceBuffer d_slot_to_page(anchor_pages * 4);
    GuardedDeviceBuffer d_slot_hits(anchor_pages * 4);
    GuardedDeviceBuffer d_stats(3 * sizeof(std::uint64_t));
    GuardedDeviceBuffer d_table(total_pages * 4);
    d_table.copy_from_host(table.data(), d_table.bytes());

    ops::QsaAnchorOverlayState state{
        .k_int8              = d_anc_k.data(),
        .k_scale_fp16        = d_anc_ks.data(),
        .page_to_anchor_slot = static_cast<std::int32_t*>(d_page_to_slot.data()),
        .slot_to_page        = static_cast<std::int32_t*>(d_slot_to_page.data()),
        .slot_hits           = static_cast<std::uint32_t*>(d_slot_hits.data()),
        .stats               = static_cast<std::uint64_t*>(d_stats.data()),
        .block_table         = static_cast<const std::int32_t*>(d_table.data()),
        .total_pages         = total_pages,
        .anchor_pages        = anchor_pages,
        .root_pinned_pages   = 2,
    };
    ops::qsa_anchor_overlay_reset(state, nullptr);

    std::vector<std::uint16_t> k_bf16(std::size_t(chunk_tokens) * kKvHeads * kDim, f32_to_bf16(0.25f));
    std::vector<int> sel(std::size_t(kTop) * chunk_tokens, 0);
    std::vector<int> cnt(chunk_tokens, 64);
    for (int t = 0; t < chunk_tokens; ++t) {
        for (int b = 0; b < 64; ++b) {
            sel[std::size_t(t) * kTop + b] = ((t / 4 + b * 7) % 512);
        }
    }
    GuardedDeviceBuffer d_ko(k_bf16.size() * 2), d_first(4), d_sel(sel.size() * 4),
        d_cnt(cnt.size() * 4);
    d_ko.copy_from_host(k_bf16.data(), d_ko.bytes());
    d_sel.copy_from_host(sel.data(), d_sel.bytes());
    d_cnt.copy_from_host(cnt.data(), d_cnt.bytes());
    int pos0 = 0;
    d_first.copy_from_host(&pos0, 4);

    const Tensor t_ko(d_ko.data(), DType::BF16, {kDim, kKvHeads, chunk_tokens});
    const Tensor t_first(d_first.data(), DType::I32, {1});
    const Tensor t_sel(d_sel.data(), DType::I32, {kTop, chunk_tokens});
    const Tensor t_cnt(d_cnt.data(), DType::I32, {chunk_tokens});

    // Warmup 2 calls
    ops::qsa_anchor_overlay_update(state, t_ko, t_first, t_sel, t_cnt, kKvHeads, nullptr);
    cuda_synchronize();

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int iter = 0; iter < 100; ++iter) {
        const int p0 = (iter % 64) * 1024;
        d_first.copy_from_host(&p0, 4);
        ops::qsa_anchor_overlay_update(state, t_ko, t_first, t_sel, t_cnt, kKvHeads, nullptr);
    }
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    const auto p2s = from_device<std::int32_t>(d_page_to_slot.data(), total_pages);
    const auto s2p = from_device<std::int32_t>(d_slot_to_page.data(), anchor_pages);
    check(p2s[table[0]] == 0 && p2s[table[1]] == 1, "root pinned slots 0..1 must stay intact");
    int valid_slots = 0;
    for (int p = 0; p < total_pages; ++p) {
        const int s = p2s[p];
        if (s >= 0) {
            check(s < anchor_pages && s2p[s] == p, "bijection invariant broken on parallel plan kernel");
            ++valid_slots;
        }
    }
    check(valid_slots > 2 && valid_slots <= anchor_pages, "expected populated valid anchor slots");
    std::cout << "  [AnchorQsa Parallel Plan] 100 x 2048-tok updates (anchor_pages=1637): "
              << elapsed_ms << " ms\n";
    check(elapsed_ms < 25.0f, "100 x 2048-tok qsa_anchor_overlay_update must complete in < 25 ms");
}

} // namespace

int main() {
    test_kv_policy_parsing();

    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(err) || count <= 0) {
        std::cout << "SKIP: no physical CUDA device available at build time (exit 77)\n";
        return 77;
    }

    run_anchor_case(/*first_position=*/1023, /*tokens=*/1, /*seed=*/42);
    run_anchor_case(/*first_position=*/1016, /*tokens=*/8, /*seed=*/1337);
    run_anchor_case(/*first_position=*/2048, /*tokens=*/16, /*seed=*/9001);
    test_anchor_overlay_budget_overflow_zero_copy_demotion();
    test_anchor_overlay_shuffled_block_table_physical_mapping();
    test_long_range_anchor_beats_local_diagonal_noise();
    test_resting_int8_row128_codec_roundtrip();
    test_parallel_plan_kernel_non_aligned_anchor_pages_and_speed();
    std::cout << "PASS: atlas_qsa_anchor_kv_test (T=1, T=8, T=16 FP64 oracle, bit-exact boundaries, overflow demotion, causal tail fairness & parallel speed)\n";
    return 0;
}
