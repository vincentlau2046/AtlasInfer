# Qwen4-35B 容器验证记录

2027-01-01，Ubuntu 26.04.1 x86_64，一张 RTX 5090 D 32 GB，驱动 620.85.02，Docker 29.1.3，NVIDIA Container Toolkit 1.20.1。使用已有工具链缓存离线构建 `sm_120a` 统一镜像（`./scripts/build-image.sh --offline`）。实测 `nvcc 13.1.115`、`libcudart 13.1.80`、`cuBLAS 13.2.2.2`。当前交付版本构建期自动注入 `ORIGIN.json` 版本号与提交短 SHA，镜像内二进制、`/healthz`、`X-NInfer-Version` 与 `/v1/status.build_version` 均统一上报真实版本 `0.2.27+341ff08ea`。模型与表的摘要见[部署说明](qwen4-deployment.md)。**当前认证硬件边界仅限单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，`sm_120a`，Linux x86_64）**；未测 Windows、其他代际 GPU、多 GPU、跨夜多小时长烤或客户现场。镜像构建和归档不包含模型权重。

## 内建 `--profile auto`、跨格式外部 PLE 自动发现与 0600 密钥闭环验收（v0.2.27）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.27-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:ae7eafecf99b2be1a411b4f7aa3cd9382f699b1533a0474b04279eeccad1f417` |
| 容器内真实二进制版本 | `ninfer-serve 0.2.27+341ff08ea (nvcc 13.1.115, 120a)` |
| 离线归档大小 / SHA-256 | `559.4 MiB`（`586,579,456` 字节）/ `d070a8217af204ddb1b495fa1f4543a07cd552e32ca2bcdd37441d521e49bf75` |

- **实机联调捕获并修复的跨格式 PLE 表发现缺陷**：初版 `find_matching_sibling_ngram_table()` 仅按精确 `table_sha256` 匹配同目录外部表，但在真实生产产物上 `qwen4-35b-a3b-nvfp4.ninfer` 记录的是 `gguf_q8_0` 哈希而同目录 `Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer` 为 `bf16` 行格式（二者 11 项哈希常量与几何完全一致，符合 `ngram_component.cpp` 跨行格式替换契约）。升级为两级自动发现（优先精确 `table_sha256`，次选 11 项哈希常量/几何完全一致的同目录表）并新增 `atlas_profile_test` 跨格式单测（`7/7 PASS`）。
- **AtlasFabric `0.1.72+` 硬隔离裸启动零回归实证（未传 `--ngram-table`）**：以 `--user uid:gid --read-only --tmpfs /tmp:rw,noexec,nosuid,size=512m --cap-drop=ALL -e HOME=/tmp --mount ...:ro:/run/af-secrets/serve.conf` 仅执行 `serve /models/qwen4-35b-a3b-nvfp4.ninfer --config /run/af-secrets/serve.conf`：自动解析 `active_profile=persistent`、`kv_dtype=rk8v4`、`max_concurrency=8`、`max_context=32768`、`tier_planner=quartet-cost-aware`、`host_weight_policy=evict`、`host_cache=4,096 MiB`、`vram=29,305.9 MiB`、`kv_pool=262,144 tok`，并自动发现绑定同目录 `bf16` 外部 PLE 表（`disk+direct`）；`docker inspect` 与 `/debug/config` 零明文令牌泄漏，写接口 `401/200` 生效，OpenAI（`'READY'`）与 Anthropic 均返回 `200 OK`，优雅停机 **`624 ms`**。
- **0600 密钥脚本与活体回归校验**（`scripts/qwen4-35b.sh` + `ATLASINFER_SECRET_CONFIG` `0600` 文件）：
  - `docker inspect` 零明文令牌；`test_phase1_hot_knobs_live.py` **8/8 PASS**；`test_http_negative_boundaries.py` **10/10 PASS**（观测 22/22 指标 0 缺失）。
  - 标准 8 路 74 轮 `--direct`（`cap=64`，独立空缓存）：**`74/74`（`empty=0`）、`21.51 s`、`199.43 tok/s`、`first50=1,103.82 ms`、`first95=5,223.45 ms`、`gap99=184.97 ms`、`worst=875.93 ms`、`stalls_1s=0`**、`ple_read_p50/p99/max = 0.5 / 5.0 / 11.20 ms`、`spill_async=42`、`spill_ple_backoffs=2`、`spill_sync=0`、`restore_write_overlaps=0`、`swap=0.0`、`storage_io_status=ok`、`prefix_reuse_rate=95.68%`、停机 **`1.76 s`**（与 `v0.2.26` `202.01 tok/s` / `ple_p99=5.0 ms` 基本持平）。
  - `scripts/atlasinfer-release-gate.py` 总门禁 **`5/5 PASS`**。
- **AtlasFabric `0.1.78` 受管部署与 Qwen4 4 档全长上下文典配实测验收**（[`workstation-512k-c6.conf`](../configs/atlasinfer/presets/qwen4-35b-a3b-nvfp4/workstation-512k-c6.conf) 等 4 档全部 `rk8v4 + qsa-indexer-dtype=int8 + 64 GiB SSD + 0 Swap + INFER=OK`）：
  - `workstation-512k-c6`（主力推荐，`512K×6`, `kv-resident=auto`, `8 GiB` 热 KV）：`vram=30,968 MiB`、`cgroup=27.8 GiB`、`kv_pool=3,145,728`、自动发现同目录 `bf16` 外部 PLE 表（`disk+direct`）、P4 9 字段 `collection_state=ok`、双协议 `200`、与 `atlasinfer-muse` 单卡热切换 `48.1 s`；
  - `workstation-512k-c4`（`512K×4`, `kv-resident=auto`, **`16 GiB` 热 KV**）：READY `22s`、`vram=28,923 MiB`（余 `3,246 MiB`）、`kv_pool=2,097,152`、`peak_anon=20.0 GiB`、`swap=0.0`、停机 `1s`；
  - `monorepo-1m-c2`（`1M×2`, `kv-resident=auto`, **`16 GiB` 热 KV**）：READY `25s`、`vram=28,919 MiB`（余 `3,250 MiB`）、`kv_pool=2,097,152`、`peak_anon=20.7 GiB`、`swap=0.0`、停机 `1s`；
  - `swarm-256k-c12`（`256K×12`, `kv-resident=2048`, `8 GiB` 热 KV）：READY `24s`、`vram=30,610 MiB`（余 `1,559 MiB`）、`kv_pool=3,145,728`、`peak_anon=25.8 GiB`、`swap=0.0`（*实测对比：`256K×16` 在 32 GB/61 GiB 下 `kv-resident=4096` 显存高达 `32,013 MiB` 余仅 `156 MiB` 且产生 `300.8 MiB` Swap，`kv-resident=2048` 捕获 CUDA Graph OOM，故将 Qwen4 256K 蜂群安全上限实测定档为 `BS=12`*）；分模型独立典配规范见[分模型典配规范](atlasinfer-model-presets-spec.md)。

## RSI Phase 2：闲时可抢占自优化、NVMe 拐点标定与 `:8081` 统一审批控制面验收（v0.2.26）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.26-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:a6394e33e37899c27b9798b46a4280e2119618615767726b4472bed46755243d` |
| 容器内真实二进制版本 | `ninfer-serve 0.2.26+0015d7881 (nvcc 13.1.115, 120a)`（RSI 去混杂修补 `4aa6fbbef`） |
| 离线归档大小 / SHA-256 | `559.4 MiB`（`586,550,784` 字节）/ `90fca938ff0b36b5a501f5df83e84abbe0beb6fd7dba24e15188a17466ffb7c8` |

- **实机联调捕获并修复的 A/B 混杂偏差**：初版影子基准（`0015d7881`）在基线与候选间复用固定 `SHARED_REPO_PREFIX`，导致候选首轮误吃基线残留的前缀缓存（放大 Qwen4 吞吐收益至 `+52.7%`）。`4aa6fbbef` 为每轮 trial 注入唯一 `trial_nonce`，使基线与候选经历严格同构的“首轮冷预填 + 后续热复用”，消除跨 trial 混杂后重测实得真实增益 `+8.0%`。
- **Phase 2 活体 E2E（`tests/atlas/test_phase2_rsi_live.py`，`persistent` + `--admin-token`，5/5 PASS）**：
  - 统一 `:18091` 经 `/cache/rsi/control.sock` 挂载 `attached=true, state=IDLE_WAIT`，写接口 `401/200` 鉴权严格生效。
  - **零污染探针**：`X-Atlas-Rsi-Probe: 1` 请求返回 `200`，`foreground_request_seq` 与 `requests_total` 增量均为 `0`，`idle_seconds` 持续递增（`0.361 → 0.428 s`）。
  - **Class C NVMe `O_DIRECT` 标定**：`0.97 s` 完成 4 档（`64/128/256/512 MiB/s`、`32 MiB/tier`）`O_DIRECT` 并发读测（P99 `0.051 / 0.050 / 0.048 / 0.019 ms`，零探针残留；注：长写拐点标定请闲时加大至 `--probe-mib 256..1024`）。
  - **实时前台抢占**：RSI 试验中被 `:18090` 真实请求抢占，**`4.83 ms`** 完成基线还原（`overridden_after_preempt=[]`），前台请求 `51.64 ms` 返回 `HTTP 200`。
  - **去混杂影子基准 + 审批 → 灰度 → 回滚全闭环**：候选 `decode_rounds_per_prefill=16, ple_backoff_pause_ms=18.0` 实测 **`TPS +8.0%`（`263.5 → 284.7 tok/s`）、`TTFT P50 -5.7%`（`70.2 → 66.2 ms`）、`Gap P99 -1.8%`（`12.3 → 12.1 ms`）、`Canary 100% (4/4)`、`0 Swap`、`0 Overlaps`**；经 `:18091` 审批热生效至 `16` 并进入 `CANARY_WATCH`，回滚原子还原至 `32`，审计账本完整落盘。
- **零回归校验**：`test_phase1_hot_knobs_live.py` **8/8 PASS**（含 `think_stitch_enabled` 热切 `queued_delta=1, completed=1`）；`test_http_negative_boundaries.py` **10/10 PASS**（观测 22/22 指标 0 缺失）；标准 8 路 74 轮 `--direct` 回归 **`74/74`（`empty=0`）、`21.46 s`、`202.01 tok/s`、`first50=988.03 ms`、`first95=5,372.77 ms`、`gap99=274.74 ms`、`worst=520.54 ms`、`stalls_1s=0`、`ple_read_p99=5.0 ms`、`spill_sync=0`、`restore_write_overlaps=0`、`storage_io_status=ok`、停机 `1.70 s`**；`scripts/atlasinfer-release-gate.py` 总门禁 **`5/5 PASS`**。

## RSI Phase 1：无锁 Class A 运行期热调优与零 Prompt 负载画像验收（v0.2.25）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.25-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:7e3e0a6120877953dc2469dec085bcbe9381bda957fec7f9408b9db61eba0523` |
| 容器内真实二进制版本 | `ninfer-serve 0.2.25+b617e77fd (nvcc 13.1.115, 120a)` |
| 离线归档大小 / SHA-256 | `559.4 MiB`（`586,526,208` 字节）/ `b2f6586c3c7c7401d56f5bb66a6c1e4f0ace0bb4a0214b857521911e91004d73` |

- **实机联调捕获并修复的关键缺陷**：初版（`653d8c529`）在 Qwen4 `persistent` 档位（启动参数 `--think-stitch off`）下，`src/runtime/engine/qwen4_exp_core.cpp` 启动阶段未预先 tokenize `<think>`/`</think>`，导致运行期通过 `PATCH /admin/runtime-knobs` 将 `think_stitch_enabled` 热切为 `true` 后 SpecStitch 队列因 `think_close_tokens.empty()` 静默跳过。`b617e77fd` 修复为非 `fixed_rows` 模式始终准备思考边界 token，重测即 100% 生效。
- **Phase 1 在线热调优专项验证（`tests/atlas/test_phase1_hot_knobs_live.py`，`persistent` + `--admin-token`，8/8 PASS）**：
  - 管理令牌写接口鉴权 `401/401/401/401` 生效；未知键与越界值事务性整体拒绝 `400` 且 `generation` 不变。
  - 在线批量热更新 5 项调度与存储参数（`decode_rounds_per_prefill`、`prefill_max_skip`、`disk_kv_write_mib_s`、`ple_backoff_pause_ms`、`disk_redundant_tail_gap`）零重启生效，推理正常完成（`446.75 ms`）。
  - **免重启 `think_stitch_enabled` 热切实证**：以默认 `--think-stitch off` 启动后热切 `think_stitch_enabled=true`，单轮思考工具调用即成功触发后台 SpecStitch 缝合（`finish_reason=tool_calls`、`has_reasoning=true`、`has_tool_calls=true`、`queued_delta=1`、`completed=1`）。
  - 零 Prompt 金丝雀泄漏检验通过（`zero_prompt_leak=true`），准确触发 `context_overflow_pressure` 信号并上报 `idle_seconds`；一键回滚 `POST /admin/runtime-knobs/reset` 归零覆盖项（`final_gen=4`），Prometheus 指标新增项齐全。
- **HTTP 负向边界与 `/metrics` 契约**（`tests/atlas/test_http_negative_boundaries.py` **10/10 PASS**）：畸形 JSON / 空消息 / 负 `max_tokens` / `>32768` 上下文溢出均返回清晰 `400`，观测告警/看板 **22/22 指标 0 缺失**（共 40 项指标）。
- **标准 8 路 74 轮回归门禁（`--direct`，`cap=64`）**：`74/74`（`empty=0`）、`21.15 s`、**`202.80 tok/s`**、`first50=915.26 ms`、`first95=5,285.98 ms`、`gap99=253.63 ms`、`worst=834.54 ms`、**`stalls_1s=0`**、`ple_read_p50/p99/max = 0.5 / 5.0 / 32.66 ms`、`spill_async=45`、`spill_sync=0`、`spill_ple_backoffs=1`、`restore_write_overlaps=0`、`host_weight_shadow_mib=0.0234`、`disk_cache_used_mib=10,312.49`、`disk_spill_errors=0`、`storage_io_status=ok`、停机 **`1.59 s`**。
- **74 轮后实时负载指纹与真实瓶颈信号**：`/v1/rsi/workload-profile` 精准记录 `requests_ok=74`、**`prefix_reuse_rate=95.88%`**（`1,516,845 / 1,581,950`）、`requests_produced_tools=59/74`、并发分布 `c1=7, c2_3=22, c4_6=32, c7_plus=13`，并自然触发 **`shared_nvme_ple_contention`**（`warning`，`suggested_knob_class=A_hot_reload`，`ple_p99=5.0 ms, backoffs=1`），验证了 Phase 2 闲时自动调优输入信号的真实灵敏度。
- **自动化发布门禁**：`scripts/atlasinfer-release-gate.py` 汇总双模型 74 轮回归与全部离线守卫/单测 **`5/5 PASS`**。

## 交付物、负向边界、15 分钟耐力烤机与总发布门禁验收（v0.2.24）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.24-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:1f9cd328964b269bc3b704757fc74a62f3a705e81707c4cb91ff05df019b3c7c` |
| 容器内真实二进制版本 | `ninfer-serve 0.2.24+95fedd2a9 (nvcc 13.1.115, 120a)` |
| 离线归档大小 / SHA-256 | `559.3 MiB`（`586,478,592` 字节）/ `cd9964b7cf5079b3b3c78a05b7ebe6fff37426d0afd8547b255a4632c8b08c91` |

- **只读容器健康探针、负向边界与 `/metrics` 契约**：以 `--read-only --cap-drop=ALL --tmpfs /tmp -e ATLASINFER_ADMIN_TOKEN=... --health-cmd="curl -fsS http://127.0.0.1:8080/readyz"` 启动后 **26 s** 进入 Docker `healthy`；`tests/atlas/test_http_negative_boundaries.py` **10/10 PASS**（畸形 JSON / 空消息 / 负 `max_tokens` / `>32768` 上下文溢出均返回清晰 `400`，环境变量注入管理令牌 `401/401/200/200` 生效，实抓 `/metrics` 与 `deploy/observability/*` **22/22 指标 0 缺失**）；`scripts/atlasfabric.py direct` **5/5 PASS**（`ple_p99=4.42 ms`、`shadow=0.023 MiB`、`swap=0.0`、`io=ok`）。
- **标准 8 路 74 轮回归门禁（`--direct`，`cap=64`）**：`74/74`（`empty=0`）、`21.51 s`、**`200.00 tok/s`**、`first50=901.26 ms`、`first95=5,333.41 ms`、`gap99=378.51 ms`、`worst=722.93 ms`、**`stalls_1s=0`**、`ple_read_p50/p99/max = 0.5 / 5.0 / 23.99 ms`、`spill_sync=0`、`restore_write_overlaps=0`、`swap=0.0`、`storage_io_status=ok`、停机 **`1.75 s`**（`1,754 ms`）。
- **15 分钟中长时商业耐力烤机 + 8 GiB 在线磁盘 LRU 驱逐实证**（`bench/atlas/soak_commercial.py --duration-s 900 --concurrency 4 --evict-every 60`，`--disk-kv-gib 8`）：
  - 耗时 **`900.86 s`**，完成 **`282` 周期 / `3,384` 轮**混合 OpenAI+Anthropic 流式推理（`216,522` 输出 tokens），全程 **`stalls_1s = 0`**、`max_gap_ms = 190.43 ms`、`ttft_p95_ms = 1,455.21 ms`；
  - 异常中止与取消恢复：SSE abort **282/282**（最大回收 `131.54 ms`）、显式 `/v1/requests/:id/cancel` **282/282**（最大回收 `180.33 ms`）、周期 `/admin/cache/evict` **4/4**；
  - 在线磁盘 LRU 驱逐与 PLE 读尾自愈：`peak_disk_cache_used = 8,184.03 MiB`（严格 < 8,192 MiB 配额）、**在线 LRU 驱逐 `1,331` 次**、`spill_async = 1,552`、`spill_sync = 9`（max `12.07 ms`）、`restore_write_overlaps = 0`、`disk_spill_errors = 0`；在同块消费级 NVMe 连续 15 分钟高强度写盘叠加 `57,479` 批次 PLE 直读期间，4 档 PLE 退避自动触发 **389 次**（诚实披露：中段采样 `max_ple_read_p99_ms` 曾短暂触及 `50.0 ms`、`ple_read_max_ms = 161.82 ms`，随后自动回落至终态 **`ple_read_p99_ms = 10.0 ms`、`storage_io_status = ok`**，且全程流式 `stalls_1s = 0`）；
  - 中点（7.5 分钟）→ 终点（15 分钟）平坦度：`vram_drift = -30.00 MiB`、`cgroup_anon_drift = +30.87 MiB`、`swap = 0.0 MiB`、**`fd_drift = 0`**、**`pass = true`**，优雅停机 **`1.51 s`**（`1,512 ms`）。
- **自动化发布门禁**：`scripts/atlasinfer-release-gate.py` 汇总双模型 15 分钟烤机 + 74 轮回归 + 全部离线守卫/单测通过 **`7/7 PASS`**。

## 历史交付物、多周期商业稳态烤机与 8 路 74 轮回归验收（v0.2.23）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.23-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:05f8026ddef2bd16545acc0da0b31ee7abbe0455e4380a0fd2861cc433260408` |
| 容器内真实二进制版本 | `ninfer-serve 0.2.23+6bff54d81 (nvcc 13.1.115, 120a)` |
| `docker save` 离线归档大小 | `559.3 MiB`（`586,478,592` 字节） |
| `docker save` 归档 SHA-256 | `78e8e18d1393e754e6b92f56e3ae9c184716bcf9808eeda40ba70776ca4f33f7` |

- **16 周期加速商业稳态烤机（`bench/atlas/soak_commercial.py`，`persistent` 档位，`--cycles 16 --concurrency 4`）**：
  - 耗时 `47.02 s`，完成 **192 轮**混合 OpenAI+Anthropic 流式推理（`12,287` 输出 tokens），全程 **`stalls_1s = 0`**、**`max_gap_ms = 40.94 ms`**、`ttft_p95_ms = 1,285.06 ms`；
  - 异常中止与显式取消恢复：**16/16** 中途断链 `SSE abort` 槽位回收（最大 `73.19 ms`），**16/16** `POST /v1/requests/:id/cancel` 显式取消回收（最大 `120.23 ms`）；
  - 资源平坦度与存储健康（中点第 8 周期 → 第 16 周期，4 GiB 主机缓存已饱和并经 66 次异步落盘写入 **`11,371.33 MiB`** 至 NVMe）：`vram_drift = +6.37 MiB`（`30,852.38 → 30,858.75 MiB`）、`cgroup_anon_drift = -141.18 MiB`（`5,758.95 → 5,617.77 MiB`）、`fd_drift = 0`（`47 → 47`）、`swap = 0.0`、`spill_sync_count = 0`、`spill_ple_backoffs = 8`、`ple_read_p50 / p99 = 0.5 / 10.0 ms`、`restore_write_overlaps = 0`、`disk_spill_errors = 0`、`storage_io_status = ok`，**`pass = true`**，优雅停机 **`1.40 s`**（`1,395 ms`）。
  - *注：首轮 5 周期（`13.23 s`）因 4 GiB 延迟固定主机缓存尚在爬坡（`disk_cache_used_mib = 0`）未达稳态；扩展至 16 周期后在第 6–7 周期打满 4 GiB 并稳定进入异步落盘平顶阶段。本测试为高周转加速烤机，尚未执行跨夜 4–8 小时无人值守烤机。*
- **标准 8 路 74 轮 Coding Agent 轨迹回归校验（`--direct`，`cap=64`，独立空缓存）**：
  - **`74/74`**（`empty=0`）、耗时 **`21.49 s`**、吞吐 **`198.78 tok/s`**、`first50 = 1,067.07 ms`、`first95 = 5,416.38 ms`、`gap99 = 311.38 ms`、`worst = 658.31 ms`、**`stalls_1s = 0`**；
  - `ple_read_p50 / p99 / max = 0.5 / 5.0 / 7.39 ms`、`spill_async_count = 48`、`spill_sync_count = 0`、`spill_ple_backoffs = 1`、`restore_write_overlaps = 0`、`swap = 0.0`、`host_weight_shadow_mib = 0.0234`、`disk_cache_used_mib = 11,964.60`、`disk_spill_errors = 0`、`storage_io_status = ok`、停机 **`1.74 s`**（`1,737 ms`），相对 `v0.2.22` Run #1（`200.83 tok/s`、`21.52 s`、`ple_p99 5.0 ms`）零回归。
- **预检工具实测**：`scripts/atlasinfer-doctor.py --model both` 校验 `qwen4-35b-a3b-nvfp4.ninfer`（`20.94 GiB, v3 OK`）与 `Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer`（`38.15 GiB, v3 OK`）通过，并准确识别同盘部署 PLE 表与落盘目录并给出独立 NVMe 告警提示。

## 历史交付物、只读容器安全加固与连续 3 轮同盘 PLE 退避实测（v0.2.22）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.22-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:b6998be0fdef78137bdf037e884c2465a0b9bc2dfe83243f539f871f841dc364` |
| 容器内真实二进制版本 | `ninfer-serve 0.2.22+496b5aae7 (nvcc 13.1.115, 120a)` |
| `docker save` 离线归档大小 | `560 MiB` |
| `docker save` 归档 SHA-256 | `abee0f883374092b9c1fa225820f262dd0f6631691493d05d6e4e11a70ee68ca` |

- **只读容器与动态配置核验**：`scripts/qwen4-35b.sh` 默认以 `--read-only --tmpfs /tmp:rw,nosuid,nodev,size=256m --cap-drop=ALL --disk-kv-gib 32` 启动 `persistent` 档位；`/debug/config` 返回 `model_family=qwen4_exp`、`kv_dtype.allowed=["rk8v4","nvfp4","rk4v4","fp8","bf16"]`、`disk_kv_gib=32`；`scripts/atlasfabric.py direct` 5/5 全过。
- **共享单块 NVMe 连续 3 轮背靠背 8 路 74 轮压力实测（紧接 Muse 14 GiB 写入后零冷却，累计连续写入 ~41 GiB）**：

| 连续轮次 | 耗时（s） | token/s | 首内容 P50 | 首内容 P95 | Gap P99 / Max (ms) | ≥1s 卡顿 | Sync Spill | PLE P50/P99/Max (ms) | 读让路 / 退避 | 磁盘缓存 (MiB) | 状态 |
|---|---:|---:|---:|---:|---|---:|---:|---|---|---:|---|
| Run #1（+11 GiB） | 21.52 | **200.83** | 1065.4 | 5316.1 | 338.1 / **447.0** | **0** | **0** | **0.5 / 5.0 / 19.6** | 0 / 1 | 10,967 | **`ok`** |
| Run #2（累计 ~40 GiB） | 24.98 | 173.77 | 1183.7 | 3976.4 | 292.2 / 1008.2 | 1 | **0** | **1.0 / 20.0 / 23.0** | **37** / 1 | 25,654 | **`ok`** |
| Run #3（热盘恢复） | **20.69** | **210.53** | 1343.7 | **2123.1** | **178.1** / 1353.7 | 1 | **0** | 1.0 / 50.0 / 58.0 | 17 / 1 | 26,682 | `degraded_ple_read_tail` |

- **停机与不变量**：`STOP = 0.77 s`，全部 3 轮 `spill_sync_count=0`、`restore_write_overlaps=0`、`swap_delta_mib=0.0`、`host_weight_shadow_mib=0.0`。4 档 PLE 读尾退避（新增 `15–25 ms → 96 MiB/s 512 KiB` 与 `>=25 ms` 暂停退避）将连续写入第 2 轮的 PLE P99 从 `v0.2.20` 的 `100.0 ms` 压低至 **`20.0 ms`（5× 改善，保持 `ok`）**；诚实披露：第 3 轮在同块消费级 NVMe 累计持续写入 ~41 GiB 叠加大量磁盘恢复读后，物理盘内部 GC 仍引发 50 ms P99（较 `v0.2.20` 100 ms 减半），高持续负载生产场景仍建议将 `ATLASINFER_CACHE_DIR` 与 40 GiB PLE 表分置不同 NVMe。

## 历史交付物与真实 AtlasFabric 网关闭环（v0.2.21）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.21-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:5c1db74a9bfc3468dc76098db9477335aa72a4b686559a6f41a16cdd4e01fd7e` |
| `docker save` 离线归档大小 | `560 MiB`（展开镜像 `1.48 GB`） |
| `docker save` 归档 SHA-256 | `45424a0a907fac9983d8875bc38ce2e70d06ff8d5c14f2345da070896b50fdc5` |

- **真实网关 E2E 暴露并修复的双核一致缺陷**：`v0.2.21` 首次接入真实 `atlasfabric` 网关（`:19200`）执行 [bench/atlas/e2e_atlasfabric_multitool.py](../bench/atlas/e2e_atlasfabric_multitool.py) 时，发现 `Qwen4ExpCore::enqueue_spec_stitch()` 对含结构化工具调用的短回复（24–38 tokens）仍按 64-token 纯文本门槛过滤，导致常规工具调用漏触发 `SpecStitch`。已抽象统一策略 `ninfer::specstitch_min_suffix_tokens()` 接入双调度核并补齐 GPU 单测。
- **真实 AtlasFabric 网关实测（重载 `atlasinfer:0.2.21-sm120a`，`:19200` 隔离根）**：
  - **`desktop` 档位（`--think-stitch tool-gap-spec` + MTP-4）**：`HTTP 401` 鉴权隔离通过；Phase A（`C=1` 工具调用链）在 Turn 2 含思考工具调用后成功缝合 `CP_clean`（`queued=1, completed=1, hits=1`），Turn 3 缓存命中 **`4,617 / 4,681 (98.6%)`**、TTFT **`160.84 ms`**（对照 `persistent` 关缝合的 `4,558 / 4,681` 与 `272.80 ms` 降低 **-41.0%**）；Phase B（`C=6` 混合 3 路 OpenAI + 3 路 Anthropic 并发工具调用）**18/18 全过**、**12/12 合法工具调用**、耗时 `5.01 s`、聚合输出 **`412.06 tok/s`**、最大间隔 `690.44 ms`（0 卡顿）、`SpecStitch` 在高并发下 **`queued=0`（100% 自动让步）**、`ple_read_p99 = 5.0 ms`、`swap=0.0`、`shadow=0.0`、`spill_sync=0`、`overlaps=0`、`storage_io_status=ok`。
  - **`persistent` 档位**：同样通过全部 `HTTP 401` 鉴权隔离、4 轮工具链与 `C=6` 混合双协议并发（**18/18 全过**、**12/12 合法工具调用**、耗时 `4.89 s`、聚合输出 **`402.66 tok/s`**、最大间隔 `623.98 ms`、`ple_read_p99 = 5.0 ms`、`storage_io_status=ok`）。

## 历史交付物与性能 A/B 记录（v0.2.20）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.20-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:2f621cdf41e105b1edad4956669dcd5ba581003ea15fdc8a982ba38b0571709e` |
| `docker save` 离线归档大小 | `560 MiB`（展开镜像 `1.48 GB`） |
| `docker save` 归档 SHA-256 | `5e1906e3224fce91a9827e8a636a8be89824710ce36306d487fde4c3f7c60882` |

已在本机完整执行离线交付闭环：`docker save` → `sha256sum` → `docker rmi` 删除本地镜像 → `docker load` 恢复且镜像 ID 完全一致 → 基于重载镜像通过 [scripts/qwen4-35b.sh](../scripts/qwen4-35b.sh) 完成 `persistent` 档位 `atlasfabric.py direct` 5/5 验收、Matrix 3（`C1–C8` 256K 满载）与 8 路 74 轮编码轨迹复测及同机 B-A-B 配对验证。

### v0.2.20 并发与异步存储优化实测（对比 v0.2.16 → v0.2.19）

| 版本 | 耗时（s） | token/s | 首内容 P50 | 首内容 P95 | 最大间隔 | ≥1s 卡顿 | 停机（s） | 宿主匿名峰值（MiB） | Sync Spill | PLE P50/P99 (ms) | 重叠数 | 状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| v0.2.16 交付镜像 (`auto=2 GiB`) | 23.18 | 187.81 | 984.32 | 5832.15 | 631.94 | 0 | 1.23 | 3048 | — | 0.50 / 5.00 | 0 | `ok` |
| v0.2.17 初测（per-4MiB `fdatasync` 退化，已修） | 34.41 | 126.72 | 1979.90 | 7429.37 | 806.85 | 0 | 8.75 | 3121 | — | 0.50 / 20.00 | 0 | `degraded_spill_wait` |
| v0.2.17 最终交付镜像（`sync_file_range` 修复） | 22.54 | 193.06 | 1013.01 | 5243.72 | 453.04 | 0 | 2.03 | 3120 | 50 | 0.50 / 20.00 | 0 | `ok` |
| v0.2.19 交付镜像（`auto=4 GiB` + 准入节流） | 19.75 | 216.55 | 820.65 | 6018.23 | 1042.94 | 1 | 3.53 | 5164 | 30 | 0.50 / 50.00 | 0 | `degraded_ple_read_tail` |
| **v0.2.20 最终镜像（干净 SSD 配对 B1）** | **20.38** | **210.57** | **948.69** | **5455.67** | **878.13** | **0** | **1.78–2.57** | 6439 | **0 (0 ms)** | **0.50 / 5.00** | **0** | **`ok`** |
| v0.2.19 同条件配对对照组 A（紧接 B1 后） | 21.66 | 201.62 | 1158.84 | 5286.73 | 913.75 | 0 | 2.24 | 5164 | 26 (256 ms) | 0.50 / 100.00 | 0 | `degraded_ple_read_tail` |
| v0.2.20 连续写入复测（主套件 / 配对 B2） | 22.84 / 22.97 | 189.35 / 186.82 | 1188.1 / 1061.9 | 6065.6 / 6444.5 | **546.4 / 880.2** | **0 / 0** | **1.78 / 2.57** | 5683 / 5921 | **0 / 0** | 0.50 / 20.00 · 100.00 | **0** | `ok` / `degraded_ple_read_tail` |

- **脱离页环 + PLE 三档自适应限流实证**：`v0.2.20` 在全部 3 组 Qwen4 8 路 74 轮实测中均实现 **`spill_sync_count = 0 (0.0 ms)`**（`v0.2.19` 为 `26–30` 次）、**`stalls_1s = 0`**、停机 **`1.78–2.57 s`**、`swap = 0.0`、`shadow = 0.0`、`restore_write_overlaps = 0`。干净盘面配对首轮 B1 达到 **`210.57 tok/s`**、**`ple_read_p99 = 5.00 ms`**（`storage_io_status = ok`），显著优于紧接对照组 `v0.2.19` A（`201.62 tok/s`、`ple_read_p99 = 100.0 ms`、`26` 次同步溢盘）；诚实披露：在单块共享消费级 NVMe 上连续无冷却写入 15–35 GiB 缓存文件后，SSD 内部 GC/pSLC 折叠会导致后续轮次（主套件紧接 Muse 后 `189.35 tok/s / ple_p99 20 ms ok`，以及 B2 `186.82 tok/s / ple_p99 100 ms`）出现物理盘读尾抖动，建议高负载 Qwen4 部署将缓存目录与 40 GiB PLE 表分置不同 NVMe。
- **256K 满载并发（Matrix 3 `C1–C8`）继续提速**：在 `C=8`（194,057 tokens 在池活跃上下文）下，`v0.2.20` 将聚合输出由 `v0.2.19` 的 `65.07 → 67.61 tok/s`（**+3.9%**，相对 `v0.2.18` **+25.0%**）、聚合 Prefill 由 `8,780 → 9,121 tok/s`、总耗时由 `22.14 → 21.31 s`、热 TTFT P50 由 `334.2 → 268.7 ms`（**-19.6%**），`spill_sync_count` 由 `9 → 0 (0.0 ms)`，停机 **`1.37 s`**，`storage_io_status = ok`（详见[512K 多任务并发压测分析](concurrency-512k-analysis.md)）。

## 历史交付物记录（v0.2.19）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.19-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:b0c84ed8de5046ed817b7f05f5b8061aa4eb5e49c0dab67002ed5d9209c21c9b` |
| `docker save` 离线归档大小 | `560 MiB`（展开镜像 `1.48 GB`） |
| `docker save` 归档 SHA-256 | `519f951026634d80b468e067452bad68686d25b935c5616801bf9fd517cebced` |

## 历史交付物记录（v0.2.17）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.17-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:1ab9de471a20e953be86b46fb4f7de1270a8876af73a89fb12012cb8c0659075` |
| `docker save` 离线归档大小 | `560 MiB`（展开镜像 `1.48 GB`） |
| `docker save` 归档 SHA-256 | `ff26f769080087c5a48ed470d5a3d2c682217d6988ffcc282560ee47a9bf3c72` |

## 历史交付物记录（v0.2.16）

| 交付物 | 值 |
|---|---|
| 镜像标签 | `atlasinfer:qwen4-35b-0.2.16-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:a060e3a74832fd9075210749db413d65171df8f197f32c9a0ea2f123287e64a4` |
| `docker save` 离线归档大小 | `541 MiB`（展开镜像 `1.43 GB`） |
| `docker save` 归档 SHA-256 | `222df1023819481be5759caaed160ec12bc61ad4a4dda454c95134e72b188de0` |

已在本机完整执行离线交付闭环：`docker save -o atlasinfer-0.2.16.tar` → `sha256sum -c` 通过 → `docker rmi` 删除本地镜像 → `docker load -i` 恢复且镜像 ID 完全一致 → 通过 [scripts/qwen4-35b.sh](../scripts/qwen4-35b.sh) 分别启动 `persistent` 与 `desktop` 档位。尚未在另一台独立物理机验证 `docker load` 或 Docker Compose 编排。

## 单元测试与服务冒烟

- **C++ 单元测试（RTX 5090 D 实跑 6/6 全部通过，0 跳过）**：`atlas_storage_io_telemetry_test`（页归属下界 48/16/64 MiB 公式校验、多线程恢复读让路 `overlaps == 0`、`ple_read_p99` 解码过滤与窗口重置）、`ninfer_context_image_store_test`（同步无休眠落盘、后台异步限速及 `restore_write_overlaps == 0`）、`ninfer_serve_options_test`、`atlas_qwen4_vram_prefix_tree_test`、`atlas_quartet_tier_planner_test`、`atlas_qsa_anchor_kv_test`。
- **Python 契约测试（7/7 通过）**：`tests/atlas/test_release_profile.py`（覆盖 4 档位、默认 `--host-cache-mib auto --host-cache-max-mib 2048 --host-cache-reserve-mib 6144` 及显式覆盖与非法值拒绝）与 `tests/atlas/test_gateway_bootstrap.py`（覆盖 `/v1/status` 中 `restore_write_overlaps == 0`、`swap == 0`、`shadow < 64 MiB` 不变量断言）。
- **生产入口与服务冒烟**：`scripts/qwen4-35b.sh` 在 `persistent`（完整 8 路 74 轮回放后停机 `1.23 s`）与 `desktop`（停机 `0.74 s`）档位下均通过 `scripts/atlasfabric.py direct` 全部 5 项检查；刚启动进入 `L0_ACTIVE` 时 `/v1/status` 实测 `host_cache_budget_mib=2048`、`host_cache_advisory=healthy`、`ple_read_p99_ms=0.00`、`restore_write_overlaps=0`、`storage_io_status=ok`、`host_weight_shadow_mib=0.0`、`swap_delta_mib=0.0`。本轮未重跑 AtlasFabric 0.1.69 外部网关守护进程（沿用 v0.2.14 验证路径）。

## v0.2.15 vs v0.2.16 配对实测与存储协同验证

统一条件：单卡 RTX 5090 D 32 GB、`--memory=24g --memory-swap=24g`、32,768 上下文、8 槽、`--kv-dtype rk8v4 --tier-planner quartet-cost-aware`、每轮独立空缓存目录、回环端口 `18990/18991`，使用 [stream_replay.py](../bench/atlas/stream_replay.py)。所有延迟列单位为毫秒，耗时与停机列单位为秒。

### 1. 八路 74 轮真实 Coding Agent 轨迹 A-B-B-A（`v0.2.15` 1024 MiB vs `v0.2.16` `auto` 2048 MiB）

| 组别 | 耗时（s） | token/s | 首内容 P50 | 首内容 P95 | 最大间隔 | ≥1s 卡顿 | 停机（s） | 宿主匿名峰值（MiB） | 主机缓存 / 建议 | PLE P50/P99 (ms) | 重叠数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| v0.2.15 A1 (`1024 MiB`) | 25.10 | 173.07 | 1048.53 | 6105.43 | 1091.06 | 1 | 1.26 | 2021 | 1024 / — | — | — |
| v0.2.16 B1 (`auto=2048 MiB`) | 23.62 | 184.39 | 1004.11 | 5897.41 | 1637.15 | 1 | 1.33 | 3048 | 2048 / `healthy` | 1.00 / 5.00 | 0 |
| v0.2.16 B2 (`auto=2048 MiB`) | 23.82 | 182.42 | 1021.27 | 5849.15 | 1068.89 | 1 | 1.07 | 3047 | 2048 / `healthy` | 1.00 / 5.00 | 0 |
| v0.2.15 A2 (`1024 MiB`) | 25.04 | 173.66 | 1323.15 | 5976.86 | 1071.11 | 1 | 1.27 | 2019 | 1024 / — | — | — |
| v0.2.16 最终交付镜像 (`qwen4-35b.sh`) | 23.18 | **187.81** | **984.32** | **5832.15** | **631.94** | **0** | 1.23 | 3048 | 2048 / `healthy` | **0.50 / 5.00** (max `41.86`) | **0** |

在 24 GiB Cgroup 内，`--host-cache-mib auto --host-cache-max-mib 2048 --host-cache-reserve-mib 6144` 自动解析为 `2048 MiB`（`host_cache_advisory=healthy`、`sync_wait_lower_bound_mib=0.0`），8 路配对吞吐提升 **+5.8%**（183.4 vs 173.4 tok/s；最终交付镜像复验达 **187.81 tok/s**，0 次 ≥1 s 卡顿），宿主匿名内存峰值约 `3.05 GiB`（距 24 GiB 上限余量充足），`host_weight_shadow_mib = 0.0`、`swap_delta_mib = 0.0`。

### 2. 紧缓存异步写盘恢复读让路实证（`256 MiB + --disk-kv-async`）

| 负载 | 耗时（s） | token/s | 首内容 P50 | 首内容 P95 | 最大间隔 | ≥1s 卡顿 | 异步落盘数 | 读让路次数 | 读写重叠数 | 主机缓存建议 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3 波共享前缀压力（24 请求） | 5.22 | **735.15** | 424.61 | 473.05 | 44.44 | 0 | 17 | 0 | **0** | `undersized` |
| 8 路 74 轮编码轨迹 | 23.12 | **187.29** | 903.55 | 6051.29 | 845.09 | 0 | 55 | **4** | **0** | `undersized` |

在 `256 MiB` 极紧缓存与 55 次后台异步落盘下，启动诊断与 `/v1/status` 准确给出 `host_cache_advisory=undersized`，且后台写盘在 4 MiB 块边界主动向磁盘恢复读让路 **4 次**，将恢复期读写重叠严格压至 **`0`**。

### 3. 运行期存储 I/O 可观测性与排查记录

- **发现并修复的真实计时缺陷**：初版 `v0.2.16` 在 `NgramTableReader::wait()` 中沿用 `now() - batch_start_` 统计 PLE 延迟，导致启动阶段 ~8.86 s 的 CUDA Graph 捕获时间被误计入 PLE 读延迟并使开机 `/v1/status` 误报 `degraded_ple_read_tail`。修订版改为在 I/O 工作线程内直接计时 `io_uring`/`O_DIRECT` 读耗时，并在模型进入 `L0_ACTIVE` 时复位启动预热窗口，最终交付镜像在开机时报告 `ple_read_p99_ms=0.00`、`storage_io_status=ok`，8 路 74 轮运行中实测 `ple_read_p50_ms=0.50`、`ple_read_p99_ms=5.00`、`ple_read_max_ms=41.86`。
- **外部写盘干扰实测与局限**：在单路推理期间叠加单线程 `dd bs=16M oflag=direct` 外部写盘时，`spill_sync_wait_ms_max` 由 `50.8 ms` 升至 `74.0 ms`（+45.7%），而该 NVMe 上 `io_uring+O_DIRECT` 解码读 `ple_read_p99_ms` 保持 `4.26 ms`（未触及 `25 ms` 告警阈值），`POST /admin/metrics/reset` 正常将窗口计数清零。`>25 ms` 触发 `degraded_ple_read_tail` 的告警分支由 C++ 单元测试 `atlas_storage_io_telemetry_test` 覆盖验证。

## 历史基线对照摘要（v0.2.14 → v0.2.15 → v0.2.16）

- **3 波共享前缀压力**：`v0.2.14` 487.2–489.4 tok/s（P95 1740–1760 ms）→ `v0.2.15` 695.8–700.1 tok/s（P95 531–533 ms）→ `v0.2.16`（紧缓存异步）735.15 tok/s（P95 473.1 ms）。
- **8 路 74 轮编码轨迹**：`v0.2.14` 107.9–108.2 tok/s → `v0.2.15` 172.8–180.5 tok/s → `v0.2.16` 182.4–187.8 tok/s（`fixed` 档在满 8 路并发下保持 `0/74` 严格比特级复现）。
- **单路 10 轮编码轨迹**：`v0.2.14` 50.99 tok/s → `v0.2.15` `persistent` 65.23 tok/s / `desktop` 70.89 tok/s（与非推测 `0/10` 无损一致）。

## 从源码运行 HTTPS 测试

测试构建需要 Python 解释器和 OpenSSL 命令行工具。仅在构建连接本地 TLS 服务的相关测试时，通过 CMake 在构建目录生成专用证书与临时密钥。发布的源码和推理镜像不包含这些测试密钥。不要公开测试构建目录或测试镜像。
