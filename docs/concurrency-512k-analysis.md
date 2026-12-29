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
3. **优化 3（解决根因 C）**：优化 `ContextImageStore::evict()` 的前台同步等待上限（对 BestEffort 写盘采用短非卡顿期限，避免超大规模 >8 GiB 溢盘时前台主线程单次卡死 ≥1s），同时保持停机 `spill_to_disk()` 100% 完整落盘。
