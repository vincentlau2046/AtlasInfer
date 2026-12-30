# Meta Muse Glimmer 1.5 30B NVFP4 部署与配置指南

本指南覆盖 `AtlasInfer 0.2.26` 在单卡 32 GB NVIDIA Blackwell（RTX 5090 / 5090 D）与 24 GiB 容器内存上限下运行 **Meta Muse Glimmer 1.5 30B NVFP4** 的模型准备、精度-性能权衡及运行时调优。

## 1. 架构与硬件预算

- **模型结构**：52 层 Dense Transformer（`hidden_size=6656`、SwiGLU `19968`、32 Q / 2 KV、`head_dim=128`），按 `[SWA-2048, SWA-2048, SWA-2048, Global-NoPE]` 周期交替（39 层滑窗 F16 环形缓冲 + 13 层全注意力），词表 `202,048`；内置 5 层 NVFP4 DFlash2 草稿器与 50 块 ViT-G/14 视觉塔。无外部磁盘 PLE 表。
- **单卡 32 GB 显存分配**：
  - 文本 NVFP4 权重约 **16.1 GiB** + DFlash2 约 **2.4 GiB**（纯文本默认不驻留视觉塔）
  - 剩余 **~13.5 GiB** 供 39 层滑窗环与 13 层全局 KV、多路并发和显存前缀复用
  - 若开启 `ATLASINFER_VISION=1`，默认 `--vision-residency overlay` 从固定主机内存流式加载视觉塔，不挤占常驻显存

## 2. 模型文件准备

使用官方兼容的 v4 单文件转换产物（Apache-2.0 许可，含 `text` + `vision` + `dflash2`）：

- 目录（默认）：`$HOME/models/muse-glimmer-1.5-nvfp4/`
- 文件名：`Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`（19,305,465,860 字节，约 17.98 GiB）
- SHA-256：`8233f24ad7c3e6c3572f78cb4946a2f8f8c2b12426ab5721e39ef08fc0de86da`

```bash
sha256sum "$HOME/models/muse-glimmer-1.5-nvfp4/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer"
```

也可以用 `tools/convert/muse_glimmer.py` 从 Hugging Face `meta-models/Muse-Glimmer-1.5-30B` 或 ModelOpt NVFP4 权重自行转换。

## 3. 四个本地配置档位（`ATLASINFER_PROFILE`）

| 档位 | 权重 / KV 路径 | 推测解码 | 上下文 / 并发 | 适用场景 |
|---|---|---|---|---|
| **`balanced`（默认）** | 原生 NVFP4 W4A4 + `int8` KV | DFlash2 (7) + 8-gram | 64K / 8 路 | 本地生产默认：显存减半、精度与 F16 持平，吞吐最优 |
| **`desktop`** | 同 `balanced` + `--think-stitch tool-gap-spec` | DFlash2 (7) + 8-gram | 64K / 8 路 | 单用户 Coding Agent 多轮交互：后台剔除 ATEM `to=self` 推理并预缝合 `CP_clean` |
| **`longctx`** | 原生 NVFP4 W4A4 + `k8v4` KV | DFlash2 (7) + 8-gram | 128K / 4 路 | 长上下文整仓代码分析与多文件审查 |
| **`exact`** | `--nvfp4-w4a16` + `bf16` KV | DFlash2 (7) + `--draft-gemv-order` | 32K / 1 路 | 单槽严格贪心数值对齐与精度回归标定 |

示例：

```bash
# 默认 balanced（64K / INT8 KV / DFlash2-7）
./scripts/muse-glimmer-1.5.sh

# 桌面 Coding Agent 模式（开启 Muse ATEM Tool-Gap SpecStitch）
ATLASINFER_PROFILE=desktop ./scripts/muse-glimmer-1.5.sh

# 128K 长上下文模式
ATLASINFER_PROFILE=longctx ./scripts/muse-glimmer-1.5.sh

# 开启多模态视觉输入（流式 overlay 驻留）
ATLASINFER_VISION=1 ./scripts/muse-glimmer-1.5.sh
```

也可以通过 `docker compose -f compose.muse-glimmer.yaml up` 运行默认 `balanced` 档位。

## 4. 适配到 Muse Glimmer 1.5 的 AtlasInfer 核心机制

1. **零影子页缓存加载（`--host-weight-policy evict`）**：17.98 GiB v4 文件加载完成即通过 `fdatasync + POSIX_FADV_DONTNEED` 回收 Linux 页缓存，保证 24 GiB Cgroup 下 `host_weight_shadow_mib ≈ 0`、`swap_delta_mib == 0`。
2. **Quartet-GDS 代价感知淘汰（`--tier-planner quartet-cost-aware`）**：主机/磁盘多层前缀镜像淘汰按复用频次、前缀恢复计算代价与占用字节打分，替代均匀 LRU。
3. **脱离页环异步落盘与 Read-Priority Yield（`--disk-kv-async` 默认开启）**：淘汰镜像经多线程内存拷贝脱离至有界未锁页暂存环（上限 2 GiB），立即归还锁页给 GPU 工作线程（`spill_sync_count == 0`），同时抑制已被持久化锚点覆盖 ≥90% 的零命中 `PrivateEndpoint` 冗余写盘并将优雅停机刷盘封顶至 ≤2 GiB（停机 1.6–2.9 s）；后台写盘以 4 MiB 块 `sync_file_range(SYNC_FILE_RANGE_WRITE) + POSIX_FADV_DONTNEED` 零页缓存推进，并发恢复读立即让步（`restore_write_overlaps == 0`）。
4. **Cgroup 自适配主机缓存与并发保护（`--host-cache-mib auto` + `atlas::concurrency_policy`）**：24 GiB 容器下默认解析为 `8,192 MiB` 主机缓存（保留 `8,192 MiB` 内存裕度，低内存宿主机自动下调），配合短热续写防冷切片预填充保护与活跃解码期准入节流，大幅降低多任务并发热 TTFT 与 NVMe 换回。
5. **Muse ATEM `to=self` Tool-Gap SpecStitch（`desktop` 档位）**：Muse Glimmer 1.5 采用 ATEM 协议（`<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=<tool>...`）。在工具调用间隙、低并发空闲窗口，引擎基于 O(1) 显存快照（含 39 层滑窗环）后台预缝合剔除 `to=self` 推理段的干净上下文 `CP_clean`，下轮工具回传直接复用。
6. **运行期不变式自愈（`--recover-invariant-failures`）**：默认开启，防范长序列高并发下的异常数值污染单槽并避免整进程崩溃。

## 5. 运维与遥测

- **就绪探针**：`GET http://127.0.0.1:18090/readyz`
- **管理状态**：`GET http://127.0.0.1:18091/v1/status`（包含真实 `build_version`、`kv_dtype`、`tier_planner`、`runtime_knobs_generation`、`host_cache_budget_mib`、`host_weight_shadow_mib`、`swap_delta_mib`、`disk_cache_{budget,used}_mib`、`disk_cache_evictions`、`spill_ple_backoffs`、`restore_write_overlaps`、`specstitch`、`tier_restore`、`tool_loop_guarded` 与 `storage_io_status`）
- **RSI 调试配置**：`GET http://127.0.0.1:18091/debug/config`（按 `model_family=muse_glimmer` 返回动态 `kv_dtype` 白名单 `["int8","k8v4","bf16","nvfp4"]`、`disk_kv_gib`/`disk_kv_write_mib_s` 及当前 `runtime_knobs` 快照）
- **无锁 Class A 运行期热调优与零 Prompt 负载画像**：`GET/PATCH /admin/runtime-knobs`（支持免重启事务性调整 11 项 Class A 参数）、`POST /admin/runtime-knobs/reset`（一键回滚至启动基线）、`GET /v1/rsi/workload-profile`（输出零 Prompt 直方图、`idle_seconds`、`foreground_active_requests` 与瓶颈信号）及 `POST /v1/rsi/workload-profile/reset`；所有写接口受 `ATLASINFER_ADMIN_TOKEN` 保护。
- **闲时自优化与标准 `/v1/rsi/*` 审批端口（RSI Phase 2）**：通过 `scripts/atlasinfer-rsi daemon`（或用户级 `deploy/systemd/atlasinfer-rsi.service`）经共享缓存目录 `/cache/rsi/control.sock` 无缝接入 `:18091`，暴露 `GET /v1/rsi/{status,policy,proposals,proposals/{id},ledger}`、`PUT /v1/rsi/policy`、`POST /v1/rsi/{trigger,calibrate-nvme}` 及 `POST /v1/rsi/proposals/{id}/{approve,reject,rollback}`；所有试验请求自动携带鉴权 `X-Atlas-Rsi-Probe: 1` 不污染用户画像，真实请求到达 `:18090` 时经 `/v1/rsi/preempt-watch` 在毫秒级中断并还原基线，批准生效后由 24h 灰度看门狗持续监控并在退化时自动回滚。
- **商用安全与磁盘配额**：启动脚本与 Compose 默认启用只读根文件系统（`--read-only --tmpfs /tmp:rw,nosuid,nodev,size=256m --cap-drop=ALL`）与 `ATLASINFER_DISK_KV_GIB=32`（32 GiB 自动磁盘配额，启动时自动清理残留 `.tmp` 并在超配额时按最旧文件裁剪）；设置 `ATLASINFER_ADMIN_TOKEN` 后所有 `/admin/*` 与 `/v1/rsi/workload-profile/reset` 写接口均强制校验 `Bearer` 或 `x-api-key` 令牌。
- **Prometheus 指标**：`GET http://127.0.0.1:18091/metrics`（含 `atlas_runtime_knobs_generation`、`atlas_idle_seconds` 与 `atlas_workload_requests_total`）
- **优雅停机**：`docker stop -t 90 atlasinfer-muse-glimmer`（保证内存中未刷盘的上下文镜像安全持久化至 `/cache/spill`）

实测精度、吞吐与创新消融数据见 [docs/muse-glimmer-validation.md](muse-glimmer-validation.md)。
