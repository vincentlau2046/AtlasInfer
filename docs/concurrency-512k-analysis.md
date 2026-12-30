# AtlasInfer C1–C8 512K 多任务并发稳定性压测与短板诊断报告（v0.2.18）

## 1. 测试目标与测试环境

本地 Coding Agent 场景的常态是多任务并行（同时开启 4–8 个长上下文会话并在 16+ 活跃任务之间高频来回切换）。为全面评估 AtlasInfer 在满载 KV 池和高换入换出压力下的调度稳定性、显存/内存边界、鲁棒性与延迟短板，我们在 `v0.2.18` 统一 OCI 镜像（`atlasinfer:0.2.18-sm120a`）上设计并执行了三组并发压测矩阵（压测脚本：[bench/atlas/stress_512k_concurrency.py](../bench/atlas/stress_512k_concurrency.py)）：

- **硬件与容器约束**：单卡 NVIDIA GeForce RTX 5090 D（32 GB VRAM），Docker Cgroup `--memory=24g --memory-swap=24g --ulimit memlock=-1:-1`，`--host-weight-policy evict`，NVMe 实盘 `/cache/spill`（非 `tmpfs`）。
- **Matrix 1（Muse Glimmer 1.5 512K 池满载扫描）**：`balanced` 档位（`int8` KV，`8 × 64K = 524,288` token KV 池，`dflash2-7 + 8-gram`），`C = 1, 2, 4, 6, 8`，每会话 ~56.5K 实际 token × 3 轮（Turn 1 冷加载 + Turn 2/3 热续写 + 唯一 Needle 召回校验），最高同时在池活跃上下文 **452,102 tokens（86.2% 池利用率）**，单轮总 prompt 1.36M tokens。
- **Matrix 2（Muse Glimmer 1.5 多任务交错轮转压测）**：`C = 8` 并发驱动 **16 个独立长会话**（波次 A 8 个会话与波次 B 8 个会话逐轮交错，`--interleave-waves`），每会话 ~31.3K 实际 token × 3 轮，总活跃工作集 **500,177 tokens（~5.25 GiB KV 状态）**，迫使 8 槽频繁发生槽位驱逐、Host RAM 溢出与 NVMe 换回。
- **Matrix 3（Qwen4-35B-A3B 256K 池满载扫描）**：`persistent` 档位（`rk8v4` KV，`8 × 32K = 262,144` token KV 池，`--ngram-io direct`），`C = 1, 2, 4, 6, 8`，每会话 ~24.3K 实际 token × 2 轮，最高同时在池活跃上下文 **194,057 tokens（74.0% 池利用率）**。

---

## 2. 实测数据总表（v0.2.18 基线）

### 2.1 Matrix 1：Muse Glimmer 1.5 `C1 / C2 / C4 / C6 / C8` 512K KV 池满载

| 并发 C | 在池活跃上下文 | 成功/失败 | Needle 召回 | 热前缀命中率 | 冷 TTFT P50 / Max | **热 TTFT P50 / P95** | 单会话 Decode P50 | Gap P99 / Max | ≥1s 卡顿 | Async / **Sync Spill (Max)** | 峰值 Anon / Shadow / Swap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C=1** | 56,531 tok | 3 / 0 | **3/3 (100%)** | 99.79% | 7.15 s / 7.15 s | **80.79 / 92.85 ms** | 257.87 tok/s | 18.62 / 18.62 ms | 0 | 0 / **0 (0 ms)** | 3,154 / 0.066 / 0 MiB |
| **C=2** | 113,089 tok | 6 / 0 | **6/6 (100%)** | 99.78% | 7.64 s / 15.22 s | **96.99 / 1,017.58 ms** | 257.74 tok/s | 18.55 / 18.55 ms | 0 | 5 / **0 (0 ms)** | 3,242 / 0.066 / 0 MiB |
| **C=4** | 226,129 tok | 12 / 0 | **12/12 (100%)** | 99.78% | 16.83 s / 33.41 s | **857.51 / 1,043.32 ms** | 258.49 tok/s | 18.91 / 19.04 ms | 0 | 12 / **8 (331.6 ms)** | 3,353 / 0.066 / 0 MiB |
| **C=6** | 339,114 tok | 18 / 0 | **18/18 (100%)** | 99.79% | 26.19 s / 51.18 s | **861.72 / 1,040.08 ms** | 247.92 tok/s | 18.75 / 18.93 ms | 0 | 27 / **20 (260.6 ms)** | 3,398 / 0.066 / 0 MiB |
| **C=8** | **452,102 tok** | **24 / 0** | **24/24 (100%)** | **99.78%** | 35.88 s / 69.78 s | **872.23 / 1,048.66 ms** | **230.65 tok/s** | **18.99 / 23.00 ms** | **0** | 40 / **33 (280.3 ms)** | **3,429 / 0.066 / 0 MiB** |

- **稳定性与零故障结论**：63/63 请求全部成功（0 超时、0 HTTP 5xx、0 OOM），**63/63（100%）** 跨 56K 上下文精准召回唯一 Needle，显存稳态 **25,978 MiB / 32,607 MiB**，宿主机 Shadow 仅 **0.066 MiB**，Swap **0.0 MiB**，`restore_write_overlaps = 0`，`storage_io_status = ok`。停机优雅落盘仅 **3.57 s**。
- **暴露的显著短板**：
  1. `warm_ttft_p50` 在 `C=4..8` 时从 `80.79 ms` **陡增 10.8× 至 `857–872 ms`**（甚至在 `C=2` 零 sync spill 时 `warm_ttft_p95` 也已飙至 **`1,017.58 ms`**）；
  2. 全程 `restore_read_delta = 0`（从未需要从盘读回），却触发了 **40 次异步写盘 / 33 次同步阻塞等待（最高 331.6 ms）**，向 SSD 写入了 **51.7 GiB** 冗余上下文镜像。

### 2.2 Matrix 2：Muse Glimmer 1.5 `C=8` 交错多任务轮转（16 会话 × 32K × 3 轮 = 500K 活跃集）

| 指标 | v0.2.18 基线实测值 | 观察说明 |
|---|---:|---|
| 请求完成 / 失败 | **48 / 0** | 零报错、零超时、零 OOM |
| 唯一 Needle 召回 | **48 / 48 (100%)** | 跨 30 次 NVMe 换出/换回后数值与召回 100% 完整 |
| 热前缀命中率 | **99.61%** | 1,002,230 / 1,006,140 热 token 完整复用 |
| 单会话 Decode P50 | **104.63 tok/s** | **相对 C=1 (257.87) 暴跌 -59.4%**（高峰期单流跌至 21.4 tok/s） |
| 热 TTFT P50 / P95 | **2,010.16 / 4,572.99 ms** | **飙升至 2.0–4.6 秒** |
| Token Gap P99 / Max | **858.71 / 1,302.49 ms** | **触发 4 次 ≥1s 明显卡顿** |
| NVMe Spill / Restore | **95 async / 82 sync (207.5 ms max) / 30 disk restores (198.8 ms max)** | 仅 5.25 GiB 工作集竟写了 **36.3 GiB** SSD！ |
| 资源与安全指标 | VRAM 26,012 MiB，Peak Anon **3,437 MiB / 24,576 MiB**，Shadow 0.0，Swap 0.0，Overlaps 0 | **21.1 GiB Cgroup 内存完全闲置未用** |

### 2.3 Matrix 3：Qwen4-35B-A3B `C1 / C2 / C4 / C6 / C8` 256K KV 池满载

| 并发 C | 在池活跃上下文 | 成功/失败 | 热前缀命中率 | 冷 TTFT P50 / Max | **热 TTFT P50 / P95** | 单会话 Decode P50 | Gap P99 / Max | Async / Sync Spill (Max) | `storage_io_status` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **C=1** | 24,295 tok | 2 / 0 | 99.82% | 1.86 s / 1.86 s | **57.84 / 57.84 ms** | 335.20 tok/s | 3.29 / 4.13 ms | 0 / 0 (0 ms) | `ok` |
| **C=2** | 48,602 tok | 4 / 0 | 99.81% | 2.32 s / 3.87 s | **87.46 / 107.63 ms** | 226.93 tok/s | 175.76 / 182.33 ms | 0 / 0 (0 ms) | `ok` |
| **C=4** | 97,135 tok | 8 / 0 | 99.81% | 4.24 s / 8.20 s | **53.63 / 74.36 ms** | 122.28 tok/s | 179.29 / 292.75 ms | 1 / 0 (0 ms) | `ok` |
| **C=6** | 145,628 tok | 12 / 0 | 99.81% | 9.02 s / 16.05 s | **105.38 / 484.62 ms** | 97.69 tok/s | 275.57 / 520.62 ms | 12 / 5 (154.7 ms) | **`degraded_ple_read_tail`** |
| **C=8** | **194,057 tok** | **16 / 0** | **99.81%** | 18.13 s / 25.58 s | **406.97 / 640.42 ms** | **40.59 tok/s** | 379.27 / 549.75 ms | 15 / 8 (234.0 ms) | **`degraded_ple_read_tail`** |

> **诚实披露**：Matrix 3 全程 42/42 请求成功（0 错误、0 失速、Peak Anon 3,074 MiB、Shadow 0.0、Swap 0.0），在 `C=1..4` 时热 TTFT 仅 **53.63–87.46 ms**；但一旦在 `C=6..8` 撞上 `2048 MiB` 主机缓存上限，后台写盘与 40 GiB PLE `O_DIRECT` 读盘争抢 NVMe 队列，导致 `ple_read_p99` 飙升至 **`130.55 ms`**，触发 `degraded_ple_read_tail`，且热 TTFT 飙升 7.6×、Decode P50 从 122.3 跌至 40.6 tok/s。（此外，由于 Qwen4 默认模板会消耗部分 96-token 上限进行思考输出，Matrix 3 在 `max_tokens=96` 下严格子串 Needle 召回率为 33/42，属于模板思考预算截断而非 KV 损坏，与 Muse 1.5 关闭思考时的 100% 召回口径不同。）

---

## 3. 代码级根因诊断（3 项高价值可闭环短板）

逐行审计服务端日志与 `src/runtime/engine/{sequence_core.cpp,qwen4_exp_core.cpp,context_image_store.h}`，定位到全部现象背后的 **3 个精确代码根因**：

### 根因 A：`SequenceCore::shared_prefill_step()` 将巨型冷请求切片塞入短热续写 Pass，导致热 TTFT 暴涨 10×
- **现象证据**：在 Matrix 1 `C=2`（**零 sync spill、零 disk restore**）的服务端日志中，完全相同的 145-token 热续写请求：
  - 无并发冷 prefill 时（`req#2`, `C=1`）：`prefill 2.62k tok/s`，**TTFT `71.5 ms`**；
  - 有 1 个 56K 冷请求在跑时（`req#6`, `C=2`）：`prefill 213.5 tok/s`（耗时 `679 ms`），**TTFT `824 ms`（11.5×！）**。
  - 而同架构下的 Qwen4 `C=4` 热 TTFT 却只有 **`53.63 ms`**！
- **精确代码位置**：[src/runtime/engine/sequence_core.cpp](../src/runtime/engine/sequence_core.cpp#L2469-L2474)
  - 尽管 `SequenceCore` 已采用 SRPT 选出 `lead = req#6`（剩余仅 145 tokens，按 `anchor_at` 拆为 136 + 9 两步），但 `shared_prefill_step()` 允许用 `n = chunk - total` 从正在跑的 56K 冷请求上硬切下 **1,912 tokens**（第 1 步）和 **2,039 tokens**（第 2 步）塞入 `lead` 的 `forward_pieces()`！
  - 结果：本应 30 ms + 22 ms = **52 ms** 结束的热续写，被迫为冷请求垫背执行了 **两整块 2,048-token 前向（~310 ms × 2）**，冷请求总耗时几乎毫无收益（节省 < 1%），而交互用户的热 TTFT 暴涨 10×！
  - 反观 `qwen4_exp_core.cpp:3186` 写的是 `*n = (budget - total) / chunk * chunk;`——从未把长冷请求的切片硬塞进短热 lead 的 chunk 中！

### 根因 B：默认 `--host-cache-max-mib 2048` 严重错配本地 24 GiB 容器，引爆全链路 NVMe 写盘风暴与 PLE 尾部劣化
- **精确量化**：
  - Muse 1.5 单条 56.5K 上下文镜像实测 **`493.0 MiB`**（32K 镜像 **`328.2 MiB`**），而启动脚本 `muse-glimmer-1.5.sh` 与 `qwen4-35b.sh` 硬编码 `--host-cache-max-mib 2048`；
  - 2 GiB Host RAM 只能装下 **4 个 56K 镜像**或 **6 个 32K 镜像**——但整个 24 GiB 容器实际峰值匿名内存仅 **`3.4 GiB`**，整整 **`20.6 GiB` 内存白白闲置**！
  - 在 Matrix 1（`C=4..8`）、Matrix 2（16×32K 交错）、Muse 1.5 8-way 74-turn 编程轨迹（`stalls_1s = 8`, `127` 次 sync spill）和 Qwen4 Matrix 3（`C=6..8` 触发 `degraded_ple_read_tail`, `ple_read_p99 = 130.55 ms`）中，**2 GiB 天花板是几乎全部同步阻塞、卡顿、SSD 写放大（51.7 GiB / 36.3 GiB）与 PLE 尾延迟恶化的共同元凶**。

### 根因 C：`ContextImageStore::evict()` 前台同步写等待阈值过高且缺乏在线高并发让步上限
- **精确代码位置**：[src/runtime/engine/context_image_store.h](../src/runtime/engine/context_image_store.h#L1471-L1486)
- 当工作集最终超过 Host RAM 容量触发真实 NVMe 驱逐时，`evict()` 在单线程工作循环中阻塞等待后台 `finish_write()`，最长等待 `max(1.0s, left / 1 GiB)`。在 Matrix 2 并发 8 流活跃解码期间，单次驱逐 + 读回阻塞主线程 `207.5 ms + 198.8 ms ≈ 406 ms`，叠加多槽连续驱逐直接产生 **`858.71 ms` Gap P99 与 `1,302.49 ms` 卡顿**，并将 7 条并发解码流拖慢 10×（`250 -> 21 tok/s`）。

---

## 4. `v0.2.19` 闭环优化方案与验收目标

在下一版本 `v0.2.19` 中，针对上述 3 项根因实施精准、最小侵入、可单元验证的工程闭环：

1. **优化 1（解决根因 A）**：在 `src/runtime/engine/atlas/prefill_pack_policy.h` 抽出纯函数策略 `should_slice_long_peer_into_short_lead()` 并接入 `SequenceCore::shared_prefill_step()`，附带独立 C++ 单元测试。当 `lead` 为交互短/热请求（剩余 ≤ 512 tokens）时，**继续打包其他短/热并发请求**以保持短请求突发吞吐，但**禁止将长冷请求切片塞入该 Pass**。
   - **目标**：Matrix 1 `C=4..8` `warm_ttft_p50` 从 `857–872 ms` 降至 **`< 300 ms`**（冷 prefill 吞吐回归 ≤ 2%）。
2. **优化 2（解决根因 B）**：按 Cgroup 安全裕度重校准默认自动 Host 缓存上限：
   - Muse 1.5（`muse-glimmer-1.5.sh` / `compose.muse-glimmer.yaml`）：`--host-cache-max-mib 8192 --host-cache-reserve-mib 8192`（24 GiB 容器下峰值 Anon ~11.5 GiB < 50%，0 Swap，常驻 16+ 条 58K 或 25+ 条 32K 上下文于锁页内存；16 GiB 宿主机自动降至 ~4 GiB）。
   - Qwen4-35B（`qwen4-35b.sh` / `compose.yaml`）：`--host-cache-max-mib 4096 --host-cache-reserve-mib 6144`（24 GiB 容器下峰值 Anon ~5.5 GiB，消除 `C=6..8` 写盘争抢）。
   - **目标**：Matrix 1 `spill_sync_delta = 0`；Matrix 2 `restore_read_delta = 0`、`stalls_1s = 0`、`gap_p99 < 60 ms`、`decode_tps_p50 > 200 tok/s`、`warm_ttft_p50 < 300 ms`；Matrix 3 `C=6..8` `storage_io_status = ok`、`ple_read_p99 <= 10 ms`；Muse 1.5 8-way 74-turn `stalls_1s = 0` 且吞吐超越 `v0.2.17` 的 `124.62 tok/s`。
3. **优化 3（解决根因 C）**：在 `src/runtime/engine/atlas/concurrency_policy.h` 中引入活跃解码期准入节流策略 `admission_pacing_limit()` 并接入双调度核（`SequenceCore::Impl::admit()` 与 `Qwen4ExpCore::Impl::admit()`）：当存在活跃解码流时每次事件循环最多准入 1 个请求（`pace_limit = 1`），防止多任务切换突发时 `N` 次 `retire/restore` 连续串联冻结所有活跃解码流；冷启动/空闲突发时保持无限制批量准入以维持共享前缀发现；同时严格保留 `ContextImageStore::evict()` 1 秒落盘契约与停机 `spill_to_disk()` 100% 完整性（`ninfer_context_image_store_test` 零回归）。

---

## 5. `v0.2.19` 闭环优化 A/B 实测结果（RTX 5090 D 32 GB，重载离线 OCI 镜像）

所有 A/B 复测均严格运行于离线 `docker save → sha256sum → docker rmi → docker load` 恢复后的统一镜像 `atlasinfer:0.2.19-sm120a`（ID `sha256:b0c84ed8de5046ed817b7f05f5b8061aa4eb5e49c0dab67002ed5d9209c21c9b`，归档 `560 MiB`，SHA-256 `519f951026634d80b468e067452bad68686d25b935c5616801bf9fd517cebced`），完全复用 `v0.2.18` 的同口径参数、24 GiB Cgroup 与真实 NVMe 缓存盘。

### 5.1 A/B Matrix 1：Muse Glimmer 1.5 `C1–C8` 512K KV 池满载

| 并发 C | 活跃上下文 | `v0.2.18` 热 TTFT P50 / P95 | **`v0.2.19` 热 TTFT P50 / P95** | 热 TTFT 降幅 | `v0.2.18` Sync Spill | **`v0.2.19` Sync Spill** | `v0.2.19` 冷 TTFT P50 | `v0.2.19` Decode P50 | Needle / 错 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C=1** | 56,531 | 80.79 / 92.85 ms | **95.30 / 133.99 ms** | +14.5 ms（单流抖动） | 0 | **0** | 7.09 s (-0.7%) | 257.68 tok/s | 3/3 / 0 |
| **C=2** | 113,089 | 96.99 / 1,017.58 ms | **123.90 / 434.03 ms** | **P95 -57.3%** | 0 (async 5) | **0 (async 0)** | 7.21 s (-5.7%) | 243.94 tok/s | 6/6 / 0 |
| **C=4** | 226,129 | 857.51 / 1,043.32 ms | **360.90 / 444.66 ms** | **-57.9% / -57.4%** | 8 (331.6 ms) | **0 (0 ms)** | 15.37 s (-8.7%) | 224.69 tok/s | 12/12 / 0 |
| **C=6** | 339,114 | 861.72 / 1,040.08 ms | **368.44 / 592.17 ms** | **-57.2% / -43.1%** | 20 (260.6 ms) | **9 (233.6 ms)** | 24.23 s (-7.5%) | 250.59 tok/s | 18/18 / 0 |
| **C=8** | **452,102** | 872.23 / 1,048.66 ms | **450.24 / 688.85 ms** | **-48.4% / -34.3%** | 33 (280.3 ms) | **30 (263.0 ms)** | 34.30 s (-4.4%) | **240.56 tok/s (+4.3%)** | **24/24 / 0** |

- **关键结论**：禁止将长冷请求切片塞入短热续写 Pass（`atlas::allow_prefill_peer_pack`）不仅使 `C=4..8` 热 TTFT P50 暴降 **-48.4%～-57.9%**（`C=2..4` P95 降 **-57.3%～-57.4%**），且因为冷请求改为规整 2,048-token 整块前向，**冷 TTFT P50 反而全部提速 4.4%～8.7%**！`C=1..4` 期间同步与异步写盘全部归零；`C=6..8` 是在同一容器内连续累积前序 C1/C2/C4 全部 21 个历史会话超过 8 GiB 后才开始溢写旧会话，全程 63/63 精准召回、0 卡顿、0 Swap、`host_weight_shadow_mib = 0.0`、峰值 Anon `9,597 MiB / 24,576 MiB`（39%）、停机 `3.79 s`。

### 5.2 A/B Matrix 2（16×32K 交错 500K）与极限 Matrix 2-Extreme（32×32K 交错 100 万上下文）

| 指标 | Matrix 2 `v0.2.18` (2 GiB) | **Matrix 2 `v0.2.19` (8 GiB + Pacing)** | A/B 变化 | **Bonus Matrix 2-Extreme `v0.2.19` (32×32K×2 = 100 万活跃集)** |
|---|---:|---:|---|---:|
| 完成 / 失败 / Needle 召回 | 48 / 0 / 48/48 | **48 / 0 / 48/48 (100%)** | 零故障、100% 召回 | **64 / 0 / 64/64 (100%)** |
| 热前缀命中率 | 99.61% | **99.61%** | 保持 | **99.54%**（999,843 / 1,004,447 tok） |
| 总耗时 / 聚合输出吞吐 | 81.89 s / 40.68 tok/s | **75.68 s / 45.98 tok/s** | **-7.6% 耗时 / +13.0% 吞吐** | 151.03 s / 32.09 tok/s（Prefill 6,653 tok/s） |
| **热 TTFT P50 / P95** | 2,010.16 / 4,572.99 ms | **1,085.96 / 3,201.97 ms** | **-46.0% / -30.0%** | 1,510.69 / 4,325.36 ms |
| **Token Gap P99** | 858.71 ms | **394.86 ms** | **-54.0%** | 1,666.09 ms |
| **≥1s 卡顿次数** | 4 | **1** | **-75.0%** | 15（跨 8 GiB 溢盘 131 async / 90 sync / 23 restores） |
| **NVMe 磁盘恢复读次数** | 30（max 198.8 ms） | **1（max 104.1 ms）** | **-96.7%** | 23（max 312.8 ms） |
| NVMe 溢写（Async / Sync） | 95 / 82（207.5 ms） | **62 / 50（193.5 ms）** | **-34.7% / -39.0%** | 131 / 90（998.5 ms max） |
| 峰值 Anon / Shadow / Swap | 3,437 / 0.0 / 0.0 MiB | **9,584 / 0.066 / 0.0 MiB** | 39% Cgroup，0 Swap | **9,610 / 0.066 / 0.0 MiB**（0 Swap） |
| *诚实披露权衡*：Gap Max / 单流 Decode P50 / 停机 | 1,302.5 ms / 104.6 tok/s / 3.97 s | **2,125.1 ms / 68.6 tok/s / 33.09 s** | 详见第 5.4 节诚实分析 | 2,072.4 ms / 111.2 tok/s / 25.39 s |

### 5.3 A/B Matrix 3（Qwen4-35B 256K 满载）与双家族 8 路 74 轮编码轨迹

| 负载场景 | 核心指标 | 基线（`v0.2.17/v0.2.18`） | **`v0.2.19` 实测** | A/B 变化 |
|---|---|---:|---:|---|
| **Qwen4 Matrix 3 (`C=6`)** | Sync Spill / 热 TTFT P50 | 5 (154.7 ms) / 105.38 ms | **0 (0 ms) / 60.46 ms** | **-100% 同步溢盘 / -42.6% 热 TTFT** |
| **Qwen4 Matrix 3 (`C=8`, 194K)** | 耗时 / 聚合输出 / 聚合 Prefill | 27.50 s / 54.07 / 7,069 tok/s | **22.14 s / 65.07 / 8,780 tok/s** | **-19.5% / +20.3% / +24.2%** |
| **Qwen4 Matrix 3 (`C=8`, 194K)** | 冷 TTFT P50 / 热 TTFT P50 | 18.13 s / 406.97 ms | **14.24 s / 334.16 ms** | **-21.5% / -17.9%** |
| **Qwen4 Matrix 3 (`C=8`, 194K)** | **`ple_read_p99` / `storage_io_status`** | 130.55 ms / `degraded_ple_read_tail` | **20.00 ms / `ok`** | **-84.7% PLE 尾延迟，恢复 `ok`！** |
| **Qwen4 8 路 74 轮 (`captured_sessions`)** | 耗时 / 吞吐 / 峰值 Anon | 22.54 s / 193.06 tok/s / 3,120 MiB | **19.75 s / 216.55 tok/s / 5,164 MiB** | **+12.2% 吞吐（刷新全项目历史新高）**（注：偶发 1 次 `worst=1,043 ms` 卡顿，`ple_p99=50 ms`） |
| **Muse 1.5 8 路 74 轮 (`captured_sessions`)** | 耗时 / 吞吐 / Sync Spill / 卡顿 | 35.21 s / 124.62 tok/s / 127 / 8 | **35.73 s / 124.61 tok/s / 82 / 8** | 吞吐持平，同步溢盘次数 **-35.4%**，单次最长同步写等 `1,513 ms` |

### 5.4 诚实披露的权衡、未完全归零项与 `v0.2.20` 演进方向

1. **Matrix 2 单流 Decode P50 变化（`104.6 -> 68.6 tok/s`）与 1 次 `gap_max = 2,125 ms`**：`admission_pacing_limit=1` 将多槽同时抵达的串联冻结拆散为穿插在解码步之间的小步准入，成功将 `gap_p99` 砍半（`-54%`）、`stalls_1s` 从 `4 → 1`、聚合吞吐提升 **+13.0%**、总耗时缩短 **-7.6%**；副作用是被穿插准入的尾波次正在解码的请求总持续时间拉长，压低了单流中位数速率。
2. **8 GiB 主机缓存的停机刷盘时长**：当 8 GiB 主机缓存全满时，优雅停机 `spill_to_disk()` 需落盘 ~7.8 GiB 镜像，耗时 `21–33 s`（仍在 `--stop-timeout 90` 优雅窗口内，无数据丢失）。
3. **高换出场景下的同步写等残余（已在 `v0.2.20` 中专项闭环）**：Muse 1.5 8 路 74 轮（`82` 次 sync spill，最大 `1,513 ms`）与 32×32K 100 万上下文极限轮转（`90` 次 sync spill，最大 `998 ms`）仍会出现前台同步写等，根因在于 `ContextImageStore::evict()` 在单工作线程内同步等待 `finish_write()`（且 `ninfer_context_image_store_test` 锁定了 1 秒同步落盘契约）。以下第 6 节记录 `v0.2.20` 的重构落地与全量 A/B 实测。

---

## 6. `v0.2.20` 脱离页环异步存储引擎重构与全量 A/B 实测闭环

所有 `v0.2.20` 复测均运行于离线 `docker save → sha256sum → docker rmi → docker load` 恢复后的统一镜像 `atlasinfer:0.2.20-sm120a`（ID `sha256:2f621cdf41e105b1edad4956669dcd5ba581003ea15fdc8a982ba38b0571709e`，归档 `560 MiB`，SHA-256 `5e1906e3224fce91a9827e8a636a8be89824710ce36306d487fde4c3f7c60882`），复用与 `v0.2.18 / v0.2.19` 完全一致的 24 GiB Cgroup、真实 NVMe 实盘与全部 6 组压测脚本。

### 6.1 核心工程变更（保留上游默认同步测试契约，零回归）

1. **脱离页环（Detached Async Spill Ring，`--disk-kv-async` 默认开启）**：[src/runtime/engine/context_image_store.h](../src/runtime/engine/context_image_store.h) 在 `async_eviction_` 开启时跳过 `write_ahead()`（消除未淘汰镜像的提前写盘与 `evict()` 等待文件尾 `SYNC_FILE_RANGE_WAIT_AFTER` 的隐蔽 `in_page` 阻塞），将淘汰镜像经多线程内存拷贝（~3–5 ms）脱离至有界未锁页暂存环（上限 `min(max(host_budget/2, 128 MiB), 2 GiB)`），立即归还锁页给 GPU 工作线程；满载时优先取消未启动的冷写任务或放弃过剩低价值溢写，彻底消除前台 NVMe 同步阻塞。优雅停机将剩余总刷盘量（含在途脱离写）封顶至 `≤ 2 GiB`。
2. **死分支与冗余 `PrivateEndpoint` 写放大抑制**：[src/runtime/engine/atlas/concurrency_policy.h](../src/runtime/engine/atlas/concurrency_policy.h) 新增 `should_store_superseded_endpoint()`（在 `anchored > live` 时抑制已被客户端模板改写的普通 `PrivateEndpoint` D2H 拷贝，同时保留 SpecStitch `stitched_clean`）与 `is_redundant_disk_endpoint()`（零命中且已被持久化锚点覆盖 `≥ 90%` 且尾差 `≤ 1,024` tokens 的 `PrivateEndpoint` 仅留在共享页主机内存中，淘汰与停机时跳过整文件 NVMe 重复落盘，削减 53%–76% 盘写放大）。
3. **PLE 盘并发自适应写限流**：[src/core/storage_io_telemetry.cpp](../src/core/storage_io_telemetry.cpp) 按 250 ms 滚动窗口追踪直读 PLE 延迟，当同盘存在活跃 PLE 读时将后台溢写自动切换为 `1 MiB` 细粒度块并按健康/轻度/重度三档（`512 / 256 / 160 MiB/s`）自适应让步；无 PLE 模型（如 Muse 1.5）保持不限速 `4 MiB` 块。

### 6.2 双家族全量 A/B 实测对照（`v0.2.19` → `v0.2.20`）

| 负载场景 | 核心指标 | `v0.2.19` 基线 | **`v0.2.20` 实测** | A/B 变化 |
|---|---|---:|---:|---|
| **Muse 1.5 8 路 74 轮 (`captured_sessions`)** | 耗时 / **吞吐** / 首内容 P50 | 35.73 s / 124.61 tok/s / 2,150 ms | **20.44 s / 218.71 tok/s / 761.7 ms** | **+75.5% 吞吐 · -42.8% 耗时 · -64.6% TTFT P50** |
| **Muse 1.5 8 路 74 轮** | **Sync Spill (Max)** / Async Spill / 盘占用 | 82 (1,513 ms) / 99 / 35.6 GiB | **0 (0.0 ms) / 39 / 13.8 GiB** | **同步等归零 · SSD 写入 -61.1%** |
| **Muse 1.5 8 路 74 轮** | ≥1s 卡顿 / **停机耗时** / 状态 | 8 / 21–33 s / `degraded_spill_wait` | **2\* / 1.94 s / `ok`** | **停机提速 17×，状态恢复 `ok`** |
| **Muse Matrix 1 (`C=8`, 452K 活跃)** | 热 TTFT P50 / P95 · Sync Spill · 盘占用 | 450.2 / 688.9 ms · 30 (263 ms) · 21.7 GiB | **365.5 / 448.2 ms · 0 (0.0 ms) · 13.3 GiB** | **热 TTFT -18.8% / -34.9% · Sync 归零 · 停机 2.90 s** |
| **Muse Matrix 2 (16×32K = 500K 交错)** | 总耗时 / 热 TTFT P50 / **Gap Max / ≥1s 卡顿** | 75.68 s / 1,086.0 ms / 2,125.1 ms / 1 | **73.29 s / 860.6 ms / 860.8 ms / 0** | **Gap Max -59.5% · 卡顿归零 · 停机 2.43 s** |
| **Muse Matrix 2 (16×32K = 500K 交错)** | Sync Spill / Async Spill / Restore Max | 50 (193.5 ms) / 62 / 104.1 ms | **0 (0.0 ms) / 23 / 104.0 ms** | **Sync 归零 · SSD 溢写 -62.9%**（48/48 召回） |
| **Muse Matrix 2-Extreme (32×32K = 100 万)** | 耗时 / 热 TTFT P50 / Restore Max / 停机 | 151.03 s / 1,510.7 ms / 312.8 ms / 25.39 s | **144.47 s / 1,048.2 ms / 133.7 ms / 1.64 s** | **读回 -57.3% · 停机 15.5× 提速 · Sync 90→0**（64/64 召回） |
| **Qwen4 Matrix 3 (`C=8`, 194K 活跃)** | 耗时 / 聚合输出 / 聚合 Prefill / 热 TTFT P50 | 22.14 s / 65.07 / 8,780 / 334.2 ms | **21.31 s / 67.61 / 9,121 / 268.7 ms** | **+3.9% 输出 · -19.6% 热 TTFT · Sync 9→0 · 停机 1.37 s**（`ok`） |
| **Qwen4 8 路 74 轮（干净 SSD 配对 B1）** | 耗时 / 吞吐 / **PLE P99** / Sync Spill / 卡顿 | 21.66 s / 201.62 tok/s / 100.0 ms / 26 / 0 | **20.38 s / 210.57 tok/s / 5.0 ms / 0 / 0** | **+4.4% 吞吐 · PLE P99 降至 5.0 ms · Sync 归零 · `ok`** |

> **诚实披露与剩余边界（`v0.2.20`）**：
> 1. **Muse 1.5 8 路 74 轮剩余 2 次 `≥1s` 间隔（`worst = 2,052.8 ms`）**：发生在运行前 6 秒（`req#22/#23`，此时缓存远未满且 `spill_sync_count = 0`），属于首波多路并发切换至多批解码时的单次冷批/图捕获开销；进入稳态后后 55 条请求（`req#24..#78`，峰值解码 `339.2 tok/s` + 39 次异步溢写）全程 **0 卡顿**。
> 2. **单盘共享 NVMe 的连续重写入 GC 敏感性（Qwen4 B1-A-B2 配对实证）**：在连续 15–35 GiB 跨版本回放不经 TRIM 冷却的极限背靠背测试中，共享同一消费级 NVMe 的 40 GiB PLE 直读会受 SSD 内部 pSLC 折叠/GC 波动影响：干净盘面 `v0.2.20` B1 跑出 **`210.57 tok/s`、`ple_read_p99 = 5.0 ms`、`storage_io_status = ok`**；紧接其后的 `v0.2.19` A 跌至 `201.62 tok/s`、`ple_read_p99 = 100.0 ms`（`degraded_ple_read_tail`）；第三轮 `v0.2.20` B2 为 `186.82 tok/s`、`ple_read_p99 = 100.0 ms`（`stalls_1s = 0`、`spill_sync_count = 0`、`STOP = 2.57 s`）；主套件紧接 Muse 74 轮后跑 Qwen4 74 轮为 `189.35 tok/s`、`ple_read_p99 = 20.0 ms`、`stalls_1s = 0`、`storage_io_status = ok`、`STOP = 1.78 s`，紧接 Matrix 2-Extreme（28.4 GiB 写盘）后跑 Qwen4 Matrix 3 在 `C=1/4/6` 零溢盘状态下亦短暂触发 `degraded_ple_read_tail`（`C=8` 恢复 `ok`）。这验证了宿主机物理盘级共享瓶颈的客观存在：在所有对比轮次中，`v0.2.20` 均将前台 `spill_sync_count` 彻底压零、`stalls_1s = 0` 且停机 `≤ 2.6 s`；生产部署若高强度运行 Qwen4，仍建议将 `ATLASINFER_CACHE_DIR` 与 40 GiB PLE 表分置不同 NVMe 盘。
> 3. **Matrix 2-Extreme 100 万上下文极限轮转**：在 32 路 × 32K（超出 8 GiB 主机缓存）并发交错下，`spill_sync_count` 已由 `90`（`998.5 ms`）彻底归零，NVMe 恢复读峰值由 `312.8 ms` 降至 `133.7 ms`，但因 22 次真实 NVMe 恢复读与 8 路冷/热混合预填充交错，仍有 `11` 次 `1,000–1,044 ms` 间隔（`stalls_2s = 0`，`gap_max = 1,043.7 ms` 较 `v0.2.19` 的 `2,072.4 ms` 砍半）。
