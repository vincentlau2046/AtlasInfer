# Qwen4-35B 容器验证记录

2026-12-29，Ubuntu 26.04.1 x86_64，一张 RTX 5090 D 32 GB，驱动 615.71.09，Docker 29.1.3，NVIDIA Container Toolkit 1.20.1。使用已有工具链缓存离线构建 `sm_120a` 镜像（`./scripts/build-image.sh --offline`）。实测 `nvcc 13.1.115`、`libcudart 13.1.80`、`cuBLAS 13.2.2.2`。产品版本以 [ORIGIN.json](../ORIGIN.json)（`0.2.15`）为准，镜像内原生程序报告 `ninfer-serve untagged+unknown`，需用镜像摘要核对具体构建。模型与表的摘要见[部署说明](qwen4-deployment.md)。仅复核此单卡 Linux 平台，未测 Windows、多 GPU、其他 GPU 架构、长时间压测或客户现场。镜像构建和归档不包含模型权重。

## 交付物与离线加载演练（v0.2.15）

| 交付物 | 值 |
|---|---|
| 镜像标签 | `atlasinfer:qwen4-35b-0.2.15-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:1a166c6e2693fca8ef97fb3071bb0a761481c0e0dc9c8922bea77a1ee4381e63` |
| `docker save` 离线归档大小 | `541 MiB`（展开镜像 `1.43 GB`） |
| `docker save` 归档 SHA-256 | `dc79248fc45fa7d31a2942ac6eebace2517d1c17af0378b07acc9c15a57d3d0d` |

已在本机完整执行离线交付闭环：`docker save -o atlasinfer-0.2.15.tar` → `sha256sum -c` 通过 → `docker rmi` 删除本地镜像 → `docker load -i` 恢复且镜像 ID 完全一致 → 通过 [scripts/qwen4-35b.sh](../scripts/qwen4-35b.sh) 分别启动 `persistent` 与 `desktop` 档位。尚未在另一台独立物理机验证 `docker load` 或 Docker Compose 编排。

## 单元测试、编译器告警与服务冒烟

- **C++ 单元测试（RTX 5090 D 实跑全部通过，0 跳过）**：`ninfer_context_image_store_test`（含同步无休眠零页缓存写盘与后台限速写盘重启校验）、`ninfer_serve_options_test`（含 `--disk-kv-write-mib-s` 依赖校验）、`atlas_qwen4_vram_prefix_tree_test`、`atlas_quartet_tier_planner_test`、`atlas_qsa_anchor_kv_test`（FP64 独立 Oracle、边界一致与溢出零拷贝降级）。
- **编译器告警清零**：重构 `src/models/qwen4_exp/model.cpp` 中 `bind_attention_share` 的 1D/2D 绑定分支后，GCC 13 在 `-O3 -DNDEBUG -Wall -Wextra -Warray-bounds -Wstringop-overflow` 下已彻底消除此前 `std::vector` 复制形状向量的越界告警。
- **Python 契约测试（7/7 通过）**：`tests/atlas/test_release_profile.py`（覆盖 4 档位、默认 `rk8v4`/`quartet-cost-aware` 与环境变量覆盖）与 `tests/atlas/test_gateway_bootstrap.py`（覆盖独立数据根、不完整流拒绝及 `/v1/status` 零污染不变量断言）。
- **生产入口与服务冒烟**：`scripts/qwen4-35b.sh` 在 `persistent`（停机 `0.70 s`）与 `desktop`（停机 `0.67 s`）档位下均通过 `scripts/atlasfabric.py direct` 全部 5 项检查（`/readyz`、`/v1/models`、`/v1/status` 不变量、以及 `/v1/chat/completions` 与 `/v1/messages` 的流式/非流式共 4 路）；`/v1/status` 实测 `state=L0_ACTIVE`、`gpu_pstate_p0_ok=true`、`cgroup_limit_mib=24576.0`、`kv_dtype=rk8v4`、`tier_planner=quartet-cost-aware`、`kv_pool_total_tokens=262144`、`host_weight_shadow_mib=0.0`、`swap_delta_mib=0.0`。本轮未重跑 AtlasFabric 0.1.69 外部网关守护进程（沿用 v0.2.14 经验证的 `init`/`check` 路径）。

## v0.2.14 vs v0.2.15 配对 A-B-B-A 实测

统一条件：单卡 RTX 5090 D 32 GB、`--memory=24g --memory-swap=24g`、32,768 上下文、8 槽、`--ngram-residency disk --ngram-io direct --host-weight-policy evict`、每轮独立空缓存目录、回环端口 `18990/18991`，使用 [stream_replay.py](../bench/atlas/stream_replay.py)。所有延迟列单位为毫秒，总耗时与停机列单位为秒。

- **基线 A（v0.2.14 默认）**：`atlasinfer:qwen4-35b-0.2.14-sm120a`，`--kv-dtype nvfp4`，`lru-uniform`，同步写盘含 128 MiB/s 内联休眠。
- **候选 B（v0.2.15 默认）**：`atlasinfer:qwen4-35b-0.2.15-sm120a`，`--kv-dtype rk8v4 --tier-planner quartet-cost-aware`，同步写盘保留 4 MiB `fdatasync + POSIX_FADV_DONTNEED` 零页缓存污染但移除内联休眠。

### 1. 三波共享代码前缀压力（256 MiB 主机缓存，24 请求 × 160 tokens，A-B-B-A）

| 组别 | 耗时（s） | token/s | 首内容 P50 | 首内容 P95 | 间隔 P99 | 最大间隔 | 停机（s） | 显存（MiB） | Shadow / Swap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| v0.2.14 A1 | 7.88 | 487.16 | 1601.51 | 1739.99 | 9.82 | 77.73 | 2.13 | 30736 | 0.000 / 0.0 |
| v0.2.15 B1 | 5.52 | 695.82 | 499.44 | 533.40 | 10.10 | 89.52 | 0.90 | 30864 | 0.000 / 0.0 |
| v0.2.15 B2 | 5.48 | 700.10 | 497.39 | 530.95 | 9.80 | 75.40 | 0.89 | 30868 | 0.000 / 0.0 |
| v0.2.14 A2 | 7.85 | 489.38 | 1600.65 | 1759.60 | 10.11 | 46.03 | 2.10 | 30735 | 0.000 / 0.0 |
| v0.2.15 + `--disk-kv-async --disk-kv-write-mib-s 256` | 14.24 | 269.72 | 4616.57 | 5195.73 | 10.75 | 56.04 | 5.38 | 30848 | 0.000 / 0.0 |

相比 v0.2.14，v0.2.15 默认配置吞吐提升 **+43.0%**（698.0 vs 488.3 tok/s），首内容 P95 从 1750 ms 降至 532 ms（**-69.6%**），显存仅增加 ~130 MiB，且 Cgroup 页缓存影子与 Swap 增量保持为 0。同时实测表明：在 256 MiB 极紧主机缓存下对单线程后台写盘强行限速 `256 MiB/s` 会触发锁页背压（吞吐降至 269.72 tok/s，P95 升至 5196 ms），因此 `--disk-kv-write-mib-s` 默认保持 `0`（不限速）且 `--disk-kv-async` 保持显式 opt-in。

### 2. 八路 74 轮真实 Coding Agent 轨迹（1024 MiB 主机缓存，关闭思考、温度 0、上限 64 tokens）

| 组别 | 耗时（s） | token/s | 首内容 P50 | 首内容 P95 | 间隔 P99 | 最大间隔 | ≥1s 卡顿 | 停机（s） | 显存（MiB） | 宿主匿名峰值（MiB） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.2.14 A1 (`persistent`) | 40.40 | 108.17 | 2483.29 | 6124.46 | 405.28 | 4147.90 | 3 | 2.75 | 30725 | 2004 |
| v0.2.15 B1 (`persistent`) | 24.30 | 180.48 | 1070.41 | 6250.36 | 238.85 | 806.83 | 0 | 0.78 | 30911 | 2022 |
| v0.2.15 B2 (`persistent`) | 25.14 | 172.77 | 1045.51 | 6079.62 | 352.91 | 1279.81 | 2 | 1.24 | 30829 | 2020 |
| v0.2.14 A2 (`persistent`) | 40.36 | 107.91 | 2609.86 | 6148.22 | 316.31 | 3557.88 | 3 | 2.89 | 30738 | 2006 |
| v0.2.15 `memory` 1 | 20.37 | 213.46 | 804.72 | 5919.70 | 171.65 | 810.62 | 0 | 0.56 | 30812 | 2012 |
| v0.2.15 `memory` 2 | 20.61 | 211.40 | 714.92 | 5956.05 | 184.74 | 909.29 | 0 | 0.55 | 30812 | 2021 |
| v0.2.15 `fixed` 1 | 26.41 | 162.30 | 1809.48 | 4270.22 | 136.40 | 517.97 | 0 | 0.53 | 31115 | 972 |
| v0.2.15 `fixed` 2 | 26.16 | 163.90 | 1665.58 | 4140.40 | 126.81 | 608.80 | 0 | 0.53 | 31014 | 970 |

全部运行无空响应，`host_weight_shadow_mib = 0.000`，`swap_delta_mib = 0.0`。v0.2.15 默认 `persistent` 较 v0.2.14 吞吐提升 **+63.5%**（176.6 vs 108.0 tok/s），首内容 P50 降低 **-58.4%**，停机耗时降至 0.78–1.24 s；`memory` 档在不读写磁盘时可达 211–213 tok/s 且 0 次 ≥1 s 卡顿；`fixed` 档保持 162–164 tok/s 且 0 次 ≥1 s 卡顿。

### 3. 单路 10 轮真实 Coding Agent 轨迹（1024 MiB 主机缓存）

| 组别 | 耗时（s） | token/s | 首内容 P50 | 首内容 P95 | 间隔 P99 | 最大间隔 | 停机（s） | 显存（MiB） | 与 v0.2.15 persistent 摘要差异 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.2.14 (`persistent`) | 11.45 | 50.99 | 559.53 | 2325.05 | 6.88 | 104.23 | 3.84 | 30736 | 3 / 10（`nvfp4` vs `rk8v4`） |
| v0.2.15 (`persistent`) | 8.92 | 65.23 | 294.05 | 2361.81 | 7.25 | 104.35 | 1.22 | 30854 | 0 / 10 |
| v0.2.15 (`desktop`) | 8.21 | 70.89 | 237.95 | 2322.95 | 34.26 | 34.26 | 1.27 | 31166 | **0 / 10（完全无损一致）** |

`desktop` 档（MTP-4 + 8-gram + `--think-stitch tool-gap-spec`）在单路交互下相对 v0.2.14 提速 **+39.0%**（相对 v0.2.15 `persistent` 提速 **+8.7%**），最大输出间隔下降 **-67.1%**（34.26 ms vs 104.35 ms），且 10 轮贪心输出摘要与非推测 `persistent` **0/10 差异**。

## 八路输出确定性诊断结论

对同一 8 路 74 轮回放（温度 0）两次独立容器运行逐请求比对可见输出 SHA-256 摘要：

| 对照组 | 两次独立运行摘要差异 | 说明 |
|---|---:|---|
| v0.2.14 `persistent` A1 vs A2 | `26 / 74` | 动态批 + 磁盘恢复 |
| v0.2.15 `persistent` B1 vs B2 | `26 / 74` | 动态批 + 磁盘恢复（与 v0.2.14 持平） |
| v0.2.15 `memory` 1 vs 2 | `24 / 74` | 动态批，**无磁盘读写** |
| **v0.2.15 `fixed` 1 vs 2** | **`0 / 74`** | `--qwen4-fixed-rows` + FP32 循环状态快照，**100% 比特级复现** |

结论：
1. 关闭磁盘落盘的 `memory` 档仍有 `24/74` 重复差异，而隔离动态批形状与状态量化的 `fixed` 档在满 8 路并发下实现 **`0/74` 严格比特级复现**。这证明动态批下的摘要漂移源自并发请求到达时序导致的 GEMM/GDN 批形状浮点非结合性与静默态量化舍入，**不是写盘竞态或内存越界**。
2. 另外确认 `--invariant-attention` 仅支持 `Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM`，在 `Qwen4ExpForCausalLM` 上启动时显式报错拒绝。
3. 跨精度对比 `v0.2.14 (nvfp4)` vs `v0.2.15 (rk8v4)` 时，3 波共享前缀（24/24）、8 路轨迹（38/74）和单路轨迹（3/10）均存在预期中的数值精度切换差异（`rk8v4` 为更高精度的旋转 8-bit Key 量化格式）。对需要严格贪心比特复现的场景，请使用 `ATLASINFER_PROFILE=fixed`。

## 从源码运行 HTTPS 测试

测试构建需要 Python 解释器和 OpenSSL 命令行工具。仅在构建连接本地 TLS 服务的相关测试时，通过 CMake 在构建目录生成专用证书与临时密钥。发布的源码和推理镜像不包含这些测试密钥。不要公开测试构建目录或测试镜像。
