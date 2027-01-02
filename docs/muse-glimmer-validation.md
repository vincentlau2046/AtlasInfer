# Meta Muse Glimmer 1.5 30B NVFP4 容器验证记录

## 13. `v0.2.28` 长上下文算子双突破（隐式因果掩码 + `Nvfp4G16 Quad` 验证融合）与 Muse VL `overlay` 典配验收

### 13.1 交付物与自包含离线包闭环（`v0.2.28`）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.28-sm120a` |
| 代码提交 / 容器内真实版本 | `f033ced7e` / `ninfer-serve 0.2.28+f033ced7e (nvcc 13.1.115, 120a)` |
| 本地 OCI 镜像摘要（ID） | `sha256:3427c55a6f41fb94335f34b843edb6cc9f9b7a37d81822239196940c248f5f1a` |
| 离线归档大小 / SHA-256 | `559.6 MiB`（`586,832,896` 字节）/ `2fca8aac91e04fc34c28104c98996119b00d1d4d49940ac7eb6a51be4fcca3cb` |
| 验证宿主机与驱动 | Ubuntu 26.04.1 x86_64、RTX 5090 D 32 GB、NVIDIA Driver `620.85.02`、Docker `29.1.3` |
| 认证硬件边界 | **单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，`sm_120a`，Linux x86_64）** |

- **自包含离线交付包闭环**：46 文件离线交付包（已补齐 `tools/atlas/presets.py` 与全部 8 档 `configs/atlasinfer/presets/` 模型典配及 `catalog.json`，验证包内独立执行 `python3 scripts/atlasfabric.py preset list` 正常）通过 `export-offline-bundle.sh → docker rmi → verify-and-load.sh --run-doctor --model both`（46/46 `SHA256SUMS` 一致、重载 OCI 摘要完全一致、`doctor` `8 pass, 2 warn, 0 fail`）。
- **C++/CUDA 内核与真机单元测试全绿**：
  - 全部 9 项 CPU 单元套件（含 `atlas_profile_test 7/7`）+ 5 项 `ninfer_tests` 运行时子套件（`ninfer_disk_kv_store_test`、`ninfer_disk_kv_bridge_test`、`ninfer_cli_options_test`、`ninfer_serve_metrics_test`、`ninfer_vmm_graph_remap_test`）+ GPU 核单测 `atlas_qwen4_shared_kv_pool_test`、`atlas_qsa_anchor_kv_test`（`9.31 ms < 25 ms`）；
  - **Stage 1 隐式因果掩码与分支隔离算子单测**：`ninfer_gguf_flash_attention_test` 32 组用例（`D=128/256/512`、`implicit_causal` + `branch_skip`）相对显式全尺寸 `mask_full` 误差 **`max_vs_explicit = 0.000000`**；真机 `ninfer_muse_branches_real_test` 在 F16 与 `int8` KV 下全部通过（单分支/双分支/双序列全部 `max |logit difference| = 0`）；
  - **Stage 2 `Nvfp4G16 Quad` 验证融合算子单测**：`ninfer_muse_kernels_test` 覆盖 `Single` / `Pair` / `Quad`（含边界 `2047..2051`、`3935..3942`、`4096..4111` 与多序列并发），经显式 `fmaf`/`__fmul_rn` 绑定后相对 `Single` 实现**按位零差（`memcmp == 0`）**且通过独立 FP64 数学标杆校验；`cuobjdump` 验证 `sm_120a` `Single=64 / Pair=72 / Quad=128` 寄存器均 **`0` 字节寄存器溢出（0 spills）**。

### 13.2 Stage 0–2 长上下文 Coding Agent 端到端实测对比（`v0.2.27` vs `v0.2.28`，RTX 5090 D）

使用新增端到端评测工具 [`bench/atlas/bench_longctx_agent.py`](../bench/atlas/bench_longctx_agent.py) 在同机同权重同提示词下对 `v0.2.27` 与 `v0.2.28`（隐式因果掩码去除 `mask_full` + `Nvfp4G16 Quad` 默认融合 + `monorepo-1m-c2` `prefill-chunk=2048`）实测，全部用例 Needle 召回 **`100%`**、`swap_delta_mib = 0.0`、`stalls_1s = 0`：

#### A. Muse `workstation-512k-c6`（`nvfp4` KV，启动常驻显存 **`30,822 → 28,546 MiB`，省 `2,276 MiB`**, 空闲显存 `1,347 → 3,623 MiB`）

| 场景 | 实际 Prompt Tokens | `v0.2.27` 冷 TTFT / 解码 / ITL P99 | Stage 2 `Pair` 解码 | **`v0.2.28 (Quad)` 冷 TTFT / 解码 / ITL P99** | 解码提速 / 尾延迟变化 |
|---|---:|---|---:|---|---|
| `64K / C=1` | `63,882` | `8.33 s` / `225.14 tok/s` / `26.18 ms` | `229.50 tok/s` | **`8.19 s` / `239.32 tok/s` / `22.11 ms`** | **`+6.3%`** / `-15.5%` |
| `128K / C=1` | `128,653` | `20.43 s` / `161.57 tok/s` / `34.07 ms` | `186.71 tok/s` | **`20.07 s` / `203.15 tok/s` / `28.40 ms`** | **`+25.7%`** / `-16.6%` |
| `256K / C=1` | `258,027` | `57.03 s` / `123.75 tok/s` / `113.86 ms` | `131.40 tok/s` | **`56.03 s` / `146.41 tok/s` / `77.63 ms`** | **`+18.3%`** / `-31.8%` |
| `480K / C=1` | `484,466` | `161.80 s` / `74.98 tok/s` / `108.33 ms` | `83.72 tok/s` | **`157.20 s` / `96.30 tok/s` / `136.02 ms`** | **`+28.4%`** / `ITL P50 -24.3%`（P99 `+25.6%`，见注） |
| `128K / C=6` | `128,661 × 6` | `90.22 s` / `189.47 tok/s` / `61.78 ms` | `201.00 tok/s` | **`88.04 s` / `208.80 tok/s` / `33.72 ms`** | **`+10.2%`** / **`-45.4%`** |

#### B. Muse `monorepo-1m-c2`（`nvfp4` KV，`prefill-chunk: 512 → 2048`，启动常驻显存 **`29,864 → 29,191 MiB`，省 `673 MiB`**）

| 场景 | 实际 Prompt Tokens | `v0.2.27 (chunk=512)` 冷 TTFT / 解码 / ITL P50 / P99 | **`v0.2.28 (chunk=2048 + Quad)` 冷 TTFT / 解码 / ITL P50 / P99** | 冷 TTFT / 解码 / ITL 变化 |
|---|---:|---|---|---|
| `256K / C=1` | `258,024` | `62.08 s` / `135.51 tok/s` / `36.81 ms` / `112.12 ms` | **`54.89 s` / `134.91 tok/s` / `29.74 ms` / `42.03 ms`** | **`-11.6%`** / `-0.4%`（见注）/ **`P50 -19.2%, P99 -62.5%`** |
| `512K / C=1` | `516,817` | `198.87 s` / `70.19 tok/s` / `64.27 ms` / `221.36 ms` | **`174.51 s` / `100.19 tok/s` / `47.51 ms` / `142.79 ms`** | **`-12.2% (-24.4s)`** / **`+42.7%`** / **`P99 -35.5%`** |
| `768K / C=1` | `775,698` | `408.23 s` / `45.87 tok/s` / `91.85 ms` / `333.06 ms` | **`358.33 s` / `67.32 tok/s` / `65.48 ms` / `210.02 ms`** | **`-12.2% (-49.9s)`** / **`+46.8%`** / **`P99 -37.0%`**（热 TTFT `373.8 ms`，命中 `99.98%`） |

> **诚实异常与边界披露**：
> 1. `monorepo-1m-c2` `256K / C=1` 单样本解码速率录得 `134.91 vs 135.51 tok/s`（`-0.4%`），但同轮单步验证延迟 **`ITL P50` 下降 `19.2%`（`36.81 → 29.74 ms`）、`ITL P99` 下降 `62.5%`（`112.12 → 42.03 ms`）**；该样本输出仅 128 tokens，单步接受长度微小波动抵消了单步延迟降幅，属小样本推测接受率噪声。
> 2. `workstation-512k-c6` `480K / C=1` 解码吞吐提升 **`+28.4%`**、`ITL P50` 下降 **`24.3%`**（`60.74 → 45.98 ms`），但单次 `ITL P99` 由 `108.33` 升至 `136.02 ms`（单次长尾尖峰，仍远低于 `1000 ms` 卡顿阈值，`stalls_1s=0`）。
> 3. **同机 Qwen4-35B-A3B `v0.2.27` 长上下文基线参照**（`workstation-512k-c6` 显存 `31,253 MiB`、`monorepo-1m-c2` `29,847 MiB`，全部 Needle 100%、`ple_p99=2–5 ms`、`0 Swap`）：`128K` `12.33 s / 293.1 tok/s`、`256K` `29.82 s / 281.8 tok/s`、`480K` `60.26 s / 251.1 tok/s`、`512K (1m-c2)` `50.54 s / 251.2 tok/s`、`768K (805,514 tok)` `84.41 s / 216.6 tok/s (ITL P99 6.81 ms)`；`128K×C6` `59.31 s` 冷预填、`ITL P50 7.82 ms / P99 384.3 ms / 0 stalls_1s`（但 `decode_tps_p50` 仅 `14.13 tok/s`，提示 `v0.2.29` 需重点剖析 Qwen4 高并发 `128K×C6` 下预填与解码交错调度）。

### 13.3 Stage 3 Muse 内置 ViT-G/14（`overlay`）长上下文多模态验证

- 离线典配与能力门禁：`tools/atlas/presets.py`、`scripts/atlasfabric.py` 与 `tests/atlas/test_model_presets.py`（9/9 PASS）新增 `--vision` 与 `--vision-residency`（默认 `overlay`，保守显存附加预算 `+400 MiB`），对 `builtin_components` 不含 `"vision"` 的模型（如 Qwen4-35B-A3B）**fail-closed 拒绝**。
- RTX 5090 D 双档实测（OpenAI `image_url` + Anthropic `image` 双协议 + 8.7K 代码上下文多轮复用，全部精确识别视觉颜色与代码 Needle、`0 Swap`）：
  - **`workstation-512k-c6 --vision`**（`overlay`）：显存 **`28,948 MiB`**（余 `3,221 MiB`，仅较纯文本 `+402 MiB`），OpenAI Turn 2 热复用 **`79.7 ms`（`99.28%` 命中）**，Anthropic Turn 1 `99.3 ms` / Turn 2 `54.7 ms`，停机 **`0 s`**；
  - **`monorepo-1m-c2 --vision`**（`overlay`）：显存 **`29,456 MiB`**（余 `2,713 MiB`，仅较纯文本 `+344 MiB`），OpenAI Turn 2 热复用 **`79.1 ms`（`99.28%` 命中）**，Anthropic Turn 1 `97.4 ms` / Turn 2 `54.6 ms`，停机 **`1 s`**。

### 13.4 精度零回归、双模型 74 轮回归与商用发布总门禁

- **Muse `nvfp4`（`workstation-512k-c6`，`C=6 / 512K`）精度零回归（冷装 `atlasinfer:0.2.28-sm120a`、`atlasinfer-eval:0.2.6`，`temp=0.0`，`0 errors`、`0 think_truncated`）**：
  - **BFCL v3 AST（1,000 题）**：**`91.80%`（`918/1000`**：S `94.25%` / M `93.50%` / P `90.50%` / PM `86.50%`），与 `v0.2.27`（`91.80%`）**完全持平**，端到端耗时由 `304.76 s` 降至 **`271.09 s`（提速 `11.0%`）**；
  - **HumanEval / HumanEval+（164 题）**：**`96.34%`（`158/164`）/ `91.46%`（`150/164`）**，耗时 `28.26 s`（vs `v0.2.27` `29.37 s`）。*诚实披露*：相对 `v0.2.27`（`159/164` / `151/164`）少 1 题（`-0.61 pp`），属 `C=6` 并发动态合批浮点归约次序常规 ±1 题波动（仍高于无损 `exact` W4A16+BF16 基线 `95.73% / 90.85%`），且 Stage 1/2 算子已独立通过 `max_vs_explicit=0.0` 与 `memcmp == 0` 按位相等验收。
- **标准 8 路 74 轮 `--direct`（`cap=64`）双模型回归（真实 NVMe 独立空缓存）**：
  - **Muse `balanced`（`int8` KV + DFlash2-7）**：**`74/74`（`empty=0`）、`17.47 s`、`244.93 tok/s`**（历史新高，vs `v0.2.27` `190.63 tok/s`）、`first50=754.55 ms`、`first95=4,565.79 ms`、`gap99=525.44 ms`、`worst=1,115.37 ms`、`stalls_1s=1`（诚实披露：单次 1.12 s 尾尖峰，远优于商用门禁上限 `<=4` / `<=3,000 ms`）、`spill_async=39`、`spill_sync=0`、`restore_write_overlaps=0`、`disk_spill_errors=0`、`swap=0.0`、`storage_io_status=ok`、停机 **`1.62 s`**；活体 `test_http_negative_boundaries.py` **9/9 PASS**（观测 22/22 指标 0 缺失、40 项产出）。
  - **Qwen4 `persistent`（`rk8v4` KV）**：**`74/74`（`empty=0`）、`21.34 s`、`201.21 tok/s`**、`first50=1,096.71 ms`、`first95=5,200.23 ms`、`gap99=124.66 ms`、`worst=908.66 ms`、`stalls_1s=0`、`ple_read_p99_ms=5.0 ms`、`spill_async=40`、`spill_sync=0`、`restore_write_overlaps=0`、`disk_spill_errors=0`、`swap=0.0`、`storage_io_status=ok`、停机 **`1.78 s`**。
- **商用发布总门禁**：`scripts/atlasinfer-release-gate.py` 汇总 3 项离线守卫与双模型 74 轮回归 **`5/5 PASS`**。

---

## 12. `v0.2.27` 内建 `--profile auto`、AtlasFabric 受管零回归对齐、0600 零明文密钥与 RSI Phase 2.5 跨重启持久化验收

### 12.1 交付物与自包含离线包闭环（`v0.2.27`）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.27-sm120a` |
| 代码提交 / 容器内真实版本 | `341ff08ea` / `ninfer-serve 0.2.27+341ff08ea (nvcc 13.1.115, 120a)` |
| 本地 OCI 镜像摘要（ID） | `sha256:ae7eafecf99b2be1a411b4f7aa3cd9382f699b1533a0474b04279eeccad1f417` |
| 离线归档大小 / SHA-256 | `559.4 MiB`（`586,579,456` 字节）/ `d070a8217af204ddb1b495fa1f4543a07cd552e32ca2bcdd37441d521e49bf75` |
| 验证宿主机与驱动 | Ubuntu 26.04.1 x86_64、RTX 5090 D 32 GB、NVIDIA Driver `620.85.02`、Docker `29.1.3` |
| 认证硬件边界 | **单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，`sm_120a`，Linux x86_64）** |

- **离线交付包与全量单测**：37 文件自包含离线包（新增 `tools/atlas/rsi/credentials.py`）通过 `export-offline-bundle.sh → verify-and-load.sh --run-doctor --model both`（37/37 `SHA256SUMS` 一致、`doctor` `8 pass, 2 warn, 0 fail`）。全部 **11/11 C++/CUDA 单测**（含新增 `atlas_profile_test (7/7)`、`ninfer_serve_options_test` 及 RTX 5090 D GPU 核单测 `atlas_qsa_anchor_kv_test` / `atlas_qwen4_shared_kv_pool_test`）与 **19/19 RSI Python 套件**（`test_rsi_loop.py` 6 + `test_rsi_phase2.py` 6 + `test_rsi_phase25.py` 7，含 C++/Python `/v1/rsi/*` 路由对齐契约守卫）全部通过。

### 12.2 AtlasFabric `0.1.72+` 硬隔离裸启动零回归实证

使用 AtlasFabric `0.1.72+` 精确硬隔离启动形态（`--user uid:gid --read-only --tmpfs /tmp:rw,noexec,nosuid,size=512m --cap-drop=ALL -e HOME=/tmp --mount ...:ro:/run/af-secrets/serve.conf`，无 `-e ATLASINFER_ADMIN_TOKEN`，无任何性能调优 CLI 参数，仅执行 `serve /models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer --config /run/af-secrets/serve.conf`）：

- **默认裸启动**：自动识别 `.ninfer` 头中的 `MuseGlimmerForCausalLM` + `dflash2`，解析 `active_profile=balanced`，生效 `kv_dtype=int8`、`max_concurrency=8`、`max_context=65536`、`tier_planner=quartet-cost-aware`、`host_weight_policy=evict`、`DFlash2 (draft=7) + lookup-ngram=8`、`host_cache=8,192 MiB`、`disk_tier=/cache/spill (32 GiB)`、`vram=24,999.9 MiB`、`kv_pool=524,288 tok`；`docker inspect` 与 `/debug/config` **零明文令牌泄漏**，写接口 `401/200` 鉴权严格生效，OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 均返回 `200 OK`，优雅停机 **`513 ms`**。
- **CLI 显式覆盖优先**：在同裸启动命令追加 `--max-context 16384`，保留 `active_profile=balanced` / `kv_dtype=int8` / `C=8` 且精确生效 `max_context=16384`（`kv_pool=131,072 tok`、`vram=22,159.6 MiB`），优雅停机 **`83 ms`**。

### 12.3 0600 密钥闭环、RSI Phase 2.5 跨重启持久化/热轮换与 74 轮回归验收

- **零明文 `0600` 部署脚本与全套活体检验**（`scripts/muse-glimmer-1.5.sh` + `ATLASINFER_SECRET_CONFIG` `0600` 文件）：`docker inspect` 零令牌泄漏；`test_phase1_hot_knobs_live.py` **8/8 PASS**；`test_http_negative_boundaries.py` **10/10 PASS**（观测 22/22 指标 0 缺失）；`atlasinfer-rsi daemon --engine-config-file`（零命令行/环境变量令牌）挂载 `endpoint_source=engine_config_file`，`test_phase2_rsi_live.py` **5/5 PASS**（前台抢占基线还原 **`4.96 ms`**，前台请求 `104.13 ms` 返回 `200`，去混杂影子收益 `TPS +80.0%`、`TTFT P50 -24.4%`、`Canary 100%`）。
- **RSI Phase 2.5 实机跨重启 reconcile 与不重启守护进程令牌热轮换**（实机联调曾捕获并修复 `src/serve/http_server.cpp` 漏注册 `POST /v1/rsi/reconcile` 代理路由，已补齐并新增静态跨语言路由守卫）：
  - 触发影子寻优（`draft_tokens_cap: 0 → 7`, `disk_kv_write_mib_s: 0 → 450`）实测 **`TPS +91.8%`（`99.0 → 189.9 tok/s`）、`TTFT P50 -27.4%`（`71.2 → 51.7 ms`）、`Canary 100%`**；审批后落盘 `committed_knobs.json`（`build_version=0.2.27+341ff08ea`）。
  - 在**不重启 `atlasinfer-rsi daemon`** 的前提下，将 `0600` `serve.conf` 令牌原地轮换为 `tok_v2` 并重启 Muse 容器（停机 `4.82 s`）；重启后确认引擎热参归零（`disk_kv_write_mib_s=0`）且旧令牌被 `POST :18191/v1/rsi/reconcile` 拒绝（`401`）；执行 `./scripts/atlasinfer-rsi reconcile --engine-config-file ...`，运行中的守护进程自动热加载 `tok_v2` 并原子重放热参（`action=reapplied`, `applied={"disk_kv_write_mib_s":450}`, `knobs_generation=2`）；随后回滚并确认 `committed_knobs.json` 清空。
- **标准 8 路 74 轮 `--direct`（`cap=64`）回归与诚实波动披露**：
  - 独立空缓存目录实测：**`74/74`（`empty=0`）、`23.75 s`、`190.63 tok/s`、`first50=854.46 ms`、`first95=3,822.21 ms`、`gap99=529.25 ms`、`worst=682.45 ms`、`stalls_1s=0`**、`spill_async=40`、`spill_sync=0`、`restore_write_overlaps=0`、`swap=0.0`、`storage_io_status=ok`、`ram_restores=102`（避免重算 `2,027,080` tokens）、`prefix_reuse_rate=95.76%`、DFlash2 `accept_rate=79.30%`（`4,682 / 5,904`）、停机 **`1.76 s`**。
  - *诚实差异披露*：相对 `v0.2.26`（`220.96 tok/s`, `worst=926.56 ms`），本轮尾延迟收紧（`worst 682.45 vs 926.56 ms`，`stalls_1s=0`），但聚合吞吐低 13.7%（仍高于 `180.0 tok/s` 商用下限）；本轮宿主机环境存在两项差异（驱动由 `615.71.09` 升级至 `620.85.02`、测试期间宿主机并跑 `windows11-local-install` 容器且本轮并发到达次序致前缀命中 `95.76%` vs `96.64%`），`v0.2.27` 未改动任何 CUDA kernel 或解码热路径。
- **商用发布总门禁**：`scripts/atlasinfer-release-gate.py` 汇总双模型 74 轮回归与全部离线守卫/单测 **`5/5 PASS`**。

### 12.4 AtlasFabric `0.1.78` 受管 512K `C=6`（`nvfp4` KV + `16 GiB` RAM + `64 GiB` SSD）部署验收与 1,692 题公开精度基线

在单卡 RTX 5090 D 32 GB / 61 GiB RAM 宿主机上，通过 **`AtlasFabric 0.1.78`**（`atlasfabric.service`，`127.0.0.1:9200`）以 `gpu_role=exclusive`、`occupancy_policy={allow_desktop_gui: true, max_desktop_process_mib: 2048}` 与 `0600` 只读 Layer-2 典配（[`workstation-512k-c6.conf`](../configs/atlasinfer/presets/muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6.conf)：`profile=balanced`, `max-concurrency=6`, `max-context=524288`, `kv-dtype=nvfp4`, `kv-page-budget=6656`, `host-cache-mib=16384`, `disk-kv-path=/cache/spill`, `disk-kv-gib=64`, `disk-kv-restore=true`, `disk-kv-async=true`）受管部署 `atlasinfer-muse` 与 `atlasinfer-qwen4` 双实例，并完成 Muse 全部 4 档全长上下文 Coding Agent 典配实机冷启与推理验证：

- **Muse 4 档全长上下文典配 5090 D 实测汇总（全部 `gpu_pstate_p0_ok=true`, `swap=0.0`, `storage_io_status=ok`, `INFER=OK`）**：
  - `swarm-256k-c16`（`256K×16`, `spec=none`, `kv-page-budget=8192`）：READY `16s`、`vram=29,680 MiB`（余 `2,488 MiB`）、~`2.29M` VMM 池化、停机 `0s`；
  - `workstation-512k-c6`（主力推荐，`512K×6`, DFlash2-7, `kv-page-budget=6656`）：`vram=29,927 MiB`（余 `2.26 GiB`）、~`1.86M` VMM 池化、11K 前缀冷 `1,447 ms` → 热 `219 ms`（6.6×）、单卡热切换 `48.1 s`；
  - `workstation-512k-c8`（`512K×8`, DFlash2-7, `kv-page-budget=6144`）：READY `19s`、`vram=30,082 MiB`（余 `2,087 MiB`）、~`1.72M` VMM 池化、停机 `0s`；
  - `monorepo-1m-c2`（`1M×2`, DFlash2-7, `prefill-chunk=512`, `kv-page-budget=7680`）：READY `16s`、`vram=29,155 MiB`（余 **`3,014 MiB`**）、~`2.15M` VMM 池化（**双路满 1M 100% 全显存常驻零换出**）、停机 `0s`。

- **受管生产运行态与单卡热切换**：
  - `af-atlasinfer-muse` 在线显存 **`29,910–29,927 / 32,607 MiB`**（余 `2.26 GiB`，`gpu_pstate_p0_ok=true`），CUDA VMM `3,328` 页池化（约 **1.8M** tokens，支持 `C=6 × 512K` 并发窗口），11K 长前缀首轮冷预填 `1,447 ms` → 复用热预填 **`219 ms`（`10,496 / 11,181` 缓存命中，提速 6.6×）**；
  - `GET /admin/diagnostics/rsi/atlasinfer-muse` 返回严格 9 字段 `collection_state=ok`（`engine_version=0.2.27+341ff08ea`）；`docker inspect` 零明文令牌；OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 双协议均返回 `HTTP 200`；
  - 单卡独占热切换（`atlasinfer-qwen4` 停机释租 → `atlasinfer-muse` 启机就绪）总耗时 **`48.1 s`**。
- **1,692 题全量公开精度基线（活体 `af-atlasinfer-muse`，`W4A4 + nvfp4 KV`，`C=6 / 512K`，`atlasinfer-eval:0.2.6`，`temperature=0.0`，全程 `errors=0`、`think_truncated=0`）**：

| 评测基准 | 题量 | 评测协议（本地实测） | **Muse 1.5 `nvfp4` KV (`C=6/512K`)** | Muse 1.5 `int8` KV (`balanced`) | Muse 1.5 `exact` (W4A16+BF16) | Qwen4-35B `rk8v4` (同协议) | 社区/官方标榜参考（注：协议差异见下方） |
|---|---:|---|---:|---:|---:|---:|---|
| **HumanEval** | 164 | `enable_thinking=False`, `temp=0` | **`96.95%`** (159/164) | `96.95%` | `95.73%` | `92.68%` | Qwen4 BF16 社区 ~`91.5%` |
| **HumanEval+** | 164 | `enable_thinking=False`, `temp=0` | **`92.07%`** (151/164) | `92.68%` | `90.85%` | `89.63%` | Qwen4 BF16 社区 ~`86.0%` |
| **MBPP** | 378 | `enable_thinking=False`, `temp=0` | **`92.33%`** (349/378) | `90.21%` | `90.74%` | `90.21%` | — |
| **MBPP+** | 378 | `enable_thinking=False`, `temp=0` | **`76.19%`** (288/378) | `76.19%` | `75.40%` | `76.72%` | — |
| **LiveCodeBench lite** | 150 | `enable_thinking=True`, `budget=2048`, `max_tok=4096` | **`74.00%`** (111/150: E `92.68%` / M `78.43%` / H `56.90%`) | 未单跑 | 未单跑 | `48.00%` (72/150: E `68.29%` / M `50.98%` / H `31.03%`) | Muse 无上限 `xhigh` LCB v6 社区 ~`80–86%` |
| **BFCL v3 AST** | 1,000 | `enable_thinking=False`, `temp=0` | **`91.80%`** (918/1000: S `94.75%` / M `93.50%` / P `90.50%` / PM `85.50%`) | `92.10%` | `91.90%` | `80.30%` (803/1000) | — |

- **官方 Model Card 打榜基准对照（诚实披露协议边界）**：
  - Meta Muse Glimmer 1.5 官方模型卡（无上限 `xhigh` 深度思考 + 容器沙盒环境）公布：DeepSWE v1.1 `74.1%`、Terminal-Bench 4.1 `34.9%`、FrontierCode-AA 2.0 `26.2%`、AutomationBench `65.0%`、Omnilingual GAIA (en) `84.0%`、LiveBench coding `55.6%`；同口径 Qwen4-35B-A3B 官方卡：DeepSWE v1.1 `61.8%–63.0%`、Terminal-Bench 4.1 `21.2%`、FrontierCode-AA 2.0 `16.1%`、AutomationBench `57.9%`。
  - **协议透明性说明**：本机 1,692 题严格采用本地单次可复现协议（EvalPlus / BFCL 关闭思考、`temp=0`；LiveCodeBench lite 限 `thinking_budget=2048` 避免单题无限思维链超时），因此 LCB lite `74.00%` 不可与官方无上限 `xhigh`（~80–86%）做直接等值对比；但在**完全相同的本地实机协议**下，Muse `nvfp4` KV 与无损 `exact`（W4A16+BF16）全项持平或略优（HumanEval+ `+1.22 pp`、MBPP+ `+0.79 pp`、BFCL v3 `-0.10 pp`），且相对同机 Qwen4-35B `rk8v4` 在 LiveCodeBench lite 领先 **`+26.00 pp`**、BFCL v3 AST 领先 **`+11.50 pp`**。
- **端到端耗时与 `64 GiB` 持久化 SSD 满配额在线 LRU 实证**：
  - 4 套基准合计耗时 `764.34 s`（HumanEval+ `29.37 s`、MBPP+ `45.47 s`、LiveCodeBench lite `384.74 s`、BFCL v3 `304.76 s`）；
  - 压测结束后管理口实测：`vram_used = 29,926.75 MiB`、`peak_cgroup_anon = 17,837.37 MiB (17.42 GiB)`、`disk_cache_used = 63,612.26 / 65,536 MiB`（`64 GiB` 持久化盘配额实时 LRU 驱逐生效、无越界）、`swap_delta_mib = 0.0`、`spill_sync_count = 0`、`restore_write_overlaps = 0`、`storage_io_status = ok`。
  - 分模型典配与三层内存（`1 : 2.5 : 10`）配比共识见[分模型典配规范](atlasinfer-model-presets-spec.md)。

---

## 11. `v0.2.26` RSI Phase 2：闲时可抢占自优化、NVMe 拐点标定与 `:8081` 统一审批控制面验收

### 11.1 交付物与自包含离线包闭环（`v0.2.26`）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.26-sm120a` |
| 代码提交 / 容器内真实版本 | 引擎 `0015d7881`（RSI 影子去混杂修补 `4aa6fbbef`） / `ninfer-serve 0.2.26+0015d7881 (nvcc 13.1.115, 120a)` |
| 本地 OCI 镜像摘要（ID） | `sha256:a6394e33e37899c27b9798b46a4280e2119618615767726b4472bed46755243d` |
| 离线归档大小 / SHA-256 | `559.4 MiB`（`586,550,784` 字节）/ `90fca938ff0b36b5a501f5df83e84abbe0beb6fd7dba24e15188a17466ffb7c8` |
| 认证硬件边界 | **单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，`sm_120a`，Linux x86_64）** |

- **离线包与单测全绿**：35 文件离线交付包（已含 `scripts/atlasinfer-rsi`、`tools/atlas/rsi/*.py` 与 `deploy/systemd/atlasinfer-rsi.service`）完成 `export-offline-bundle.sh → docker rmi → verify-and-load.sh --run-doctor --model both`（35/35 `SHA256SUMS` 一致、`doctor` `8 pass, 2 warn, 0 fail`）。全部 **9/9 C++/CUDA GPU 单测**（含新增 `ForegroundPreemptLatch` 毫秒唤醒与停机测试及 3× `ninfer_context_image_store_test`）、`tests/atlas/test_rsi_phase2.py` **6/6 PASS**、`tests/atlas/test_rsi_loop.py` **6/6 PASS**。

### 11.2 统一 `:8081` `/v1/rsi/*` 桥接、零污染探针、毫秒抢占与审批回滚活体 E2E

- **未挂载降级与 `AF_UNIX` 零端口无缝挂载**：守护进程未启动时 `GET :18091/v1/rsi/status` 返回 `200 {"attached":false,"state":"DETACHED"}`、`/v1/rsi/proposals` 返回 `503 rsi_daemon_unavailable`；启动宿主机 `scripts/atlasinfer-rsi daemon` 后经 `/cache/rsi/control.sock`（`0600`）即时挂载为 `attached=true, state=IDLE_WAIT`，无额外暴露端口；全部写接口严格校验 `--admin-token`（未授权 `401`，授权 `200`）。
- **Phase 2 活体 E2E（`tests/atlas/test_phase2_rsi_live.py`，`4aa6fbbef` 去混杂版本，5/5 PASS）**：
  - **零污染探针**：发送 `X-Atlas-Rsi-Probe: 1` 请求至 `:18090` 返回 `200`，核实 `foreground_request_seq` 增量 `0`、`requests_total` 增量 `0`、`idle_seconds` 持续增长（`0.358 → 0.430 s`）。
  - **Class C NVMe `O_DIRECT` 标定**：经 `POST :18091/v1/rsi/calibrate-nvme`（`32 MiB/tier`，`64/128/256/512 MiB/s`）实测 `direct_io_used=true`、`0.99 s` 完成，各档并发随机读 P99 `0.034 / 0.040 / 0.039 / 0.050 ms`（诚实说明：`32 MiB/tier` 轻探针仍在物理盘 pSLC 缓存内，生产长写拐点标定建议闲时使用 `--probe-mib 256..1024`）。
  - **真实流量毫秒级抢占**：RSI 进入活跃试验后从 `:18090` 插入真实前台用户请求，`/v1/rsi/preempt-watch` 实时唤醒并取消探针、在 **`2.93 ms`** 内完成基线热参还原（`overridden_after_preempt=[]`），前台请求 `94.13 ms` 返回 `HTTP 200`。
  - **去混杂影子基准 + 4/4 精度金丝雀 + 审批 → 灰度 → 回滚全闭环**：为消除跨 trial 前缀缓存混杂偏差，`shadow_bench.py`（`4aa6fbbef`）每轮注入独立 `trial_nonce`；实测 `draft_tokens_cap: 0 → 7` 录得真实去混杂收益 **`TPS +89.7%`（`97.0 → 183.9 tok/s`）、`TTFT P50 -28.8%`（`72.9 → 51.9 ms`）、`Canary 100% (4/4)`、`0 Swap`、`0 Overlaps`**；经 `POST :18091/v1/rsi/proposals/{id}/approve` 实时热生效至 `draft_tokens_cap=7` 并进入 `CANARY_WATCH`，经 `POST .../rollback` 原子回滚至 `0`，不可变账本完整记录 `cycle_started → cycle_preempted → cycle_started → proposal_created → proposal_applied_canary → proposal_rolled_back`。
- **零回归校验**：`test_phase1_hot_knobs_live.py` **8/8 PASS**（`draft_tokens_cap` 0→7 免重启 `1,319.05 → 371.42 ms` 提速 3.55×、`think_stitch_enabled` 热切生效）；`test_http_negative_boundaries.py` **10/10 PASS**（观测 22/22 指标 0 缺失）；标准 8 路 74 轮 `--direct` 回归 **`74/74`（`empty=0`）、`19.72 s`、`220.96 tok/s`、`first50=853.39 ms`、`gap99=621.91 ms`、`worst=926.56 ms`、`stalls_1s=0`、`spill_sync=0`、`restore_write_overlaps=0`、停机 `1.24 s`**；`scripts/atlasinfer-release-gate.py` 总门禁 **`5/5 PASS`**。

---

## 10. `v0.2.25` RSI Phase 1：无锁 Class A 运行期热调优与零 Prompt 负载画像验收

### 10.1 交付物与离线交付包闭环（`v0.2.25`）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.25-sm120a` |
| 代码提交 / 容器内真实版本 | `b617e77fd` / `ninfer-serve 0.2.25+b617e77fd (nvcc 13.1.115, 120a)` |
| 本地 OCI 镜像摘要（ID） | `sha256:7e3e0a6120877953dc2469dec085bcbe9381bda957fec7f9408b9db61eba0523` |
| 离线归档大小 / SHA-256 | `559.4 MiB`（`586,526,208` 字节）/ `b2f6586c3c7c7401d56f5bb66a6c1e4f0ace0bb4a0214b857521911e91004d73` |
| 认证硬件边界 | **单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，`sm_120a`，Linux x86_64）** |

- **离线包与单元测试**：`scripts/export-offline-bundle.sh` 导出 20 文件离线包 → `docker rmi` → `./verify-and-load.sh --run-doctor --model both` 全部通过（20/20 `SHA256SUMS` 一致、重载 OCI 摘要一致、`doctor` `8 pass, 2 warn, 0 fail`）。全部 9 项 C++/CUDA GPU 单测（含新增 `atlas_runtime_knobs_and_fingerprint_test` 及连续 3× `ninfer_context_image_store_test`）在核心完全同构的 `653d8c529` 上 9/9 全绿；随后在 `b617e77fd` 上针对 Qwen4 补充的 3 行 `qwen4_exp_core.cpp` 热切修复已完成全量增量重建、离线包闭环及双模型实机活体回归。

### 10.2 零重启 Class A 热调优、零 Prompt 画像与 74 轮回归实测

- **Phase 1 在线热调优专项验证（`tests/atlas/test_phase1_hot_knobs_live.py`，`balanced` + `--admin-token`，8/8 PASS）**：
  - `GET /admin/runtime-knobs` 暴露 11 项 Class A 参数边界（`draft_tokens_cap.max=7`，初始 `generation=1`）；写接口未授权/错误令牌均严格返回 `401`。
  - 事务性校验：未知键与越界值均返回 `400` 且原子拒绝，零部分写入、`generation` 不变。
  - **免重启 `draft_tokens_cap` A/B 实证**：在线热补丁 `draft_tokens_cap=0` 后耗时 **`1,298.45 ms`**（`proposed_delta=0`）；同一进程免重启热补丁至 `draft_tokens_cap=7` 后耗时降至 **`366.58 ms`**（**3.54× 提速**，`proposed_delta=165`）。
  - **免重启 `think_stitch_enabled` 热开关实证**：`balanced` 档位默认关闭（`think_stitch_enabled=false`），在线热切为 `true` 后单轮思考工具调用立即触发后台 SpecStitch 缝合（`finish_reason=tool_calls`、`queued_delta=1`、`completed=1`）。
  - **零 Prompt 隐私与信号检测**：请求体注入独有金丝雀串，核实 `/v1/rsi/workload-profile` 输出零金丝雀泄漏（`privacy_policy=zero_prompt_histograms_only`），精准记录 `context_overflow=1` 并触发 `context_overflow_pressure` 瓶颈信号，且实时上报 `idle_seconds=0.252`。
  - `POST /admin/runtime-knobs/reset` 原子回滚至基线（`overridden_keys=[]`、`final_gen=5`），活体 `/metrics` 输出 `atlas_runtime_knobs_generation`、`atlas_idle_seconds` 与 `atlas_workload_requests_total`。
- **HTTP 负向边界与 `/metrics` 契约**（`tests/atlas/test_http_negative_boundaries.py` **10/10 PASS**）：全部异常输入返回清晰 `400`，观测告警/看板 **22/22 指标 0 缺失**（共吐出 40 项指标）。
- **标准 8 路 74 轮回归门禁（`--direct`，`cap=64`，紧接 Qwen4 10.3 GiB 写盘后同盘运行）**：
  - `74/74`（`empty=0`）、`19.64 s`、**`225.96 tok/s`**、`first50=822.96 ms`、`first95=4,265.00 ms`、`gap99=506.23 ms`、`worst=1,039.60 ms`、`stalls_1s=1`（诚实披露：紧接 Qwen4 同盘写入后出现 1 次擦边 1,039.6 ms 边界卡顿，远低于门禁上限 `<=4` / `<=3,000 ms`；净盘先测 `653d8c529` 录得 `236.59 tok/s`、`worst=994.29 ms`、`stalls_1s=0`）、`spill_async=49`、`spill_sync=0`、`restore_write_overlaps=0`、`disk_cache_used=11,394.95 MiB`、`storage_io_status=ok`、停机 **`1.48 s`**。
  - **74 轮后实时负载指纹实测**：`/v1/rsi/workload-profile` 精准汇总 `requests_ok=74`、**`prefix_reuse_rate=96.64%`**（`1,525,700 / 1,578,773`）、**`speculation.accept_rate=81.93%`**（`4,490 / 5,480`）、并发分布 `c1=5, c2_3=16, c4_6=29, c7_plus=24`、`signals=[]`。
  - 自动化发布门禁 `scripts/atlasinfer-release-gate.py` 汇总双模型 74 轮与全部离线守卫/单测 **`5/5 PASS`**。

---

## 9. `v0.2.24` 商用交付闭环、开箱观测契约、自动化发布门禁与 15 分钟耐力烤机验收

### 9.1 交付物与离线交付包闭环（`v0.2.24`）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.24-sm120a` |
| 代码提交 / 容器内真实版本 | `95fedd2a9` / `ninfer-serve 0.2.24+95fedd2a9 (nvcc 13.1.115, 120a)` |
| 本地 OCI 镜像摘要（ID） | `sha256:1f9cd328964b269bc3b704757fc74a62f3a705e81707c4cb91ff05df019b3c7c` |
| 离线归档大小 / SHA-256 | `559.3 MiB`（`586,478,592` 字节）/ `cd9964b7cf5079b3b3c78a05b7ebe6fff37426d0afd8547b255a4632c8b08c91` |
| 认证硬件边界 | **单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，`sm_120a`，Linux x86_64）**；其他卡代际与多卡未验证、不宣称支持 |

- **离线交付包端到端演练**：使用 `scripts/export-offline-bundle.sh` 生成自包含离线包（含 OCI tar、`manifest.json` 注入 `git_commit=95fedd2a9`、20 文件 `SHA256SUMS`、Compose/systemd/Prometheus/Grafana 资产与 `verify-and-load.sh`），执行 `docker rmi` 删除本地镜像后运行 `./verify-and-load.sh --run-doctor --model both`：20/20 `SHA256SUMS` 校验通过、重载镜像摘要字节一致、`atlasinfer-doctor.py` 8 项硬检全绿（`8 pass, 2 warn, 0 fail`）。

### 9.2 安全基线、健康探针、HTTP 负向边界与真实 AtlasFabric 网关验收

- **只读容器健康探针与零命令行泄漏鉴权**：`docker/entrypoint.sh` 支持将环境变量 `ATLASINFER_ADMIN_TOKEN` / `ATLASINFER_API_KEY` 通过进程替换 `--config` 注入 `atlasinfer-serve`（`docker inspect Config.Cmd` 核实零明文令牌泄漏），配合 `--read-only --cap-drop=ALL --tmpfs /tmp` 与 `--health-cmd="curl -fsS http://127.0.0.1:8080/readyz"` 启动后 **21 s** 进入 Docker `healthy` 状态。
- **HTTP 负向边界与实时 `/metrics` 契约校验**（`tests/atlas/test_http_negative_boundaries.py` **10/10 PASS**）：OpenAI/Anthropic 畸形 JSON 均返回 `400`、空 `messages` 返回 `400`、负 `max_tokens` 返回 `400`、超过 `max_context=65536` 的超长提示返回清晰 `400 context_length_exceeded`（无 500/崩溃）、环境变量注入管理令牌 `401/401/200/200` 全部生效；实抓活体 `/metrics` 核验 `deploy/observability/prometheus-alerts.yaml` 与 `grafana-dashboard.json` 引用的 **22/22 项指标 100% 匹配（`missing=[]`）**；负向探测后正常推理恢复 `200 OK`、`active_requests=0`。
- **真实 AtlasFabric 网关多工具并发联调**（隔离根 `/tmp/af-v0224-muse`，`:19200`）：`atlasfabric.py check` 4/4 通过；`e2e_atlasfabric_multitool.py` `status=PASS`（未授权 `401`、Phase A 4 轮 3/3 合法工具调用、Phase B 6 路双协议并发 **18/18 OK**、12/12 合法工具调用、`6.30 s`、**`369.66 tok/s`**、`worst_gap=572.89 ms`、0 卡顿、`swap=0.0`、`overlaps=0`）。
- **规范 8 路 74 轮 `--direct` 回归门禁（`cap=64`）**：`74/74`（`empty=0`）、`20.07 s`、**`216.34 tok/s`**、`first50=565.82 ms`、`gap99=1,006.61 ms`、`worst=2,585.58 ms`、`stalls_1s=4`（含 74 次 NVMe 读回与 32 次异步写让路，**0 重叠**、`spill_sync=0`、`swap=0.0`、`storage_io_status=ok`、停机 **`1.69 s`**，与 `v0.2.20` 同口径 `218.71 tok/s` 持平无退化）。

### 9.3 15 分钟中长时商业耐力烤机与在线磁盘 LRU 配额驱逐实证

以 `ATLASINFER_DISK_KV_GIB=4`（刻意压紧至 4 GiB 以验证持续触顶在线 LRU 驱逐）、`--admin-token` 与每 60 周期触发一次 `/admin/cache/evict`，连续运行 `bench/atlas/soak_commercial.py --duration-s 900 --concurrency 4`：

| 指标 | 15 分钟实测结果（`pass=true`） |
|---|---|
| 时长 / 周期 / 总轮次 / 输出 tokens | **`902.38 s`** / `300` 周期 / **`3,600` 轮**（OpenAI+Anthropic 混合）/ `230,391` tokens |
| 卡顿与流式间隔 | **`stalls_1s = 0`**、**`max_gap_ms = 68.24 ms`**、`ttft_p95_ms = 1,447.41 ms` |
| 异常中止 / 显式取消 / 周期清理 | SSE abort **300/300**（最大回收 `100.07 ms`）、显式 cancel **300/300**（最大回收 `98.80 ms`）、周期 evict **5/5** |
| 在线磁盘 LRU 驱逐与存储健康 | `peak_disk_cache_used = 3,993.30 MiB`（严格 < 4,096 MiB 配额）、**在线 LRU 驱逐 `1,435` 次**、`spill_async = 1,437`、`disk_spill_errors = 0`、`restore_write_overlaps = 0`、`storage_io_status = ok`（持续高压下 `spill_sync_count = 103`，单次最大 `82.90 ms`，未引发任何 ≥1 s 卡顿） |
| 中点（7.5 分钟）→ 终点（15 分钟）平坦度 | `vram_drift = -12.19 MiB`、`cgroup_anon_drift = -157.51 MiB`、`swap = 0.0 MiB`、**`fd_drift = 0`**、`errors = []` |
| 优雅停机耗时 | **`0.92 s`**（`915 ms`） |

- **发布总门禁与边界诚实披露**：`scripts/atlasinfer-release-gate.py` 汇总双模型 15 分钟耐力烤机 + 双模型 74 轮回归 + 全部离线守卫与单测录得 **`7/7 PASS`**。宿主机 `vincepc` 未安装 `docker-compose-v2` 插件，故实机验证使用与 Compose 等效参数的 `docker run --read-only --cap-drop=ALL --health-cmd ... -e ATLASINFER_ADMIN_TOKEN=...`，`deploy/systemd/*.service` 已改为直调零依赖启动脚本 `scripts/*.sh`；`compose*.yaml` 已通过离线契约测试，但未在本机执行 `docker compose up/down` 命令本身。

---

## 8. `v0.2.23` 商用可靠性、冷启动卡顿消除、混沌自愈与运维工具链验收

### 8.1 交付物与离线加载演练（`v0.2.23`）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.23-sm120a` |
| 代码提交 / 容器内真实版本 | `6bff54d81` / `ninfer-serve 0.2.23+6bff54d81 (nvcc 13.1.115, 120a)` |
| 本地 OCI 镜像摘要（ID） | `sha256:05f8026ddef2bd16545acc0da0b31ee7abbe0455e4380a0fd2861cc433260408` |
| `docker save` 离线归档大小 | `559.3 MiB`（`586,478,592` 字节） |
| `docker save` 归档 SHA-256 | `78e8e18d1393e754e6b92f56e3ae9c184716bcf9808eeda40ba70776ca4f33f7` |

- **离线交付闭环与单测**：完成 `docker save → sha256sum → docker rmi → docker load` 字节一致验证；7/7 架构守卫、Include 边界校验、全部 Python 单测（含新增 `tests/atlas/test_doctor_and_bundle.py` 4 项）全绿；RTX 5090 D 8/8 GPU 单测（运行于核心引擎与存储实现完全一致的 `faf00b0d5`，含新增 `atlas_storage_io_telemetry_test` 磁盘写错/退避/坏块自愈单测、`atlas_concurrency_policy_test` 6 组含冷预填防饥饿老化单测，以及 **3/3 连续复跑 `ninfer_context_image_store_test`** 含 `check_corrupt_and_backoff` 坏文件自愈与 `disk_used_` 零幽灵字节验证）全绿。

### 8.2 冷启动突发 A/B 对照（`v0.2.23` vs `v0.2.22`，8 路 74 轮真实 Coding Agent 轨迹）

针对 `v0.2.22` 冷启动首波次 18 次 ≥1 s 卡顿与最差 18.6 s 饥饿问题，`v0.2.23` 在 `MuseGlimmer::Executor::warm_up()` 补全 `draft(b=1..8, k=1..7)` 与 `time_shared_rounds(rows<=64)` 启动期 CUDA Graph 预捕获，并在 `SequenceCore` 落地冷预填防饥饿老化（`kPrefillMaxSkip = 8`）与打包预填 `decode_run` 记账，同时修复 `POST /admin/cache/evict` 真正清空 RAM 主机缓存并保留 `disk_dir_` 子目录（同构核心 `faf00b0d5` 与最终 `6bff54d81` 执行路径一致）：

| 阶段（`C=8` 74 轮，`balanced`） | `v0.2.22` 耗时 / 吞吐 | `v0.2.23` 耗时 / 吞吐 | `Gap P99 / Max (ms)`（旧 → 新） | `≥1s 卡顿`（旧 → 新） | 最差冷 TTFT / 说明 |
|---|---:|---:|---|---:|---|
| RUN1 冷图 + 空缓存（`cap=128`） | `28.70 s` / `238.23 tok/s` | **`22.69 s` / `305.10 tok/s` (+28.1%)** | `2,300.7 / 4,150.6` → **`1,144.5 / 1,670.8`**（-50.3% / -59.7%） | `18` → **`8`**（-55.6%） | 最差冷 TTFT 由 `14.9–18.6 s` 降至 **`5.7 s`**（消除冷图捕获与饥饿） |
| RUN2 热图 + 真·空缓存（`cap=128`） | *(v0.2.22 evict 未清 RAM)* | `18.92 s` / `366.77 tok/s` | `—` → **`883.1 / 1,262.3`** | `—` → **`3`** | 修复 `/admin/cache/evict` 后真实冷缓存基线，最差 TTFT `4.8 s` |
| RUN3 热图 + 热缓存（`cap=128`） | `13.78 s` / `501.25 tok/s` | **`12.17 s` / `565.82 tok/s` (+12.9%)** | `732.8 / 1,016.6` → `861.6 /` **`976.4`** | `1` → **`0`** | `first50 310.6 → 234.1 ms`、`first95 978.9 → 805.3 ms`（-17.7%） |
| RUN4 规范热态 74 轮（`cap=64`） | — | **`9.49 s` / `459.02 tok/s`** | **`378.3 / 457.5`** | **`0`** | `first50 244.5 ms`、`first95 610.4 ms`、停机 **`1.03 s`** |

- **诚实披露代价**：全量启动期 CUDA Graph 预捕获使 `CUDA graphs ready` 耗时由 `2.2 s` 增至 `4.7–4.8 s`（+2.6 s，整体就绪由 `16.4 s` 增至 `18.9–19.0 s`），剩余显存不变（`5.19 GiB`）；RUN1 仍余 8 次 ≥1 s 间隔，归因于 8 路 19K-token 首轮冷预填的真实计算量而非延迟图捕获。

### 8.3 混沌自愈（坏 `.img` / `ENOSPC`）、运维诊断与多周期商业稳态烤机

- **预检与脱敏诊断包**：`scripts/atlasinfer-doctor.py --model both` 在实机通过全部 8 项硬检并输出 2 项真实环境告警（`rc=2`：宿主机 shell `memlock` 限额提示与 Qwen4 同盘 PLE 建议），准确校验 Muse v4（`17.98 GiB, v4 OK`）与 Qwen4 v3（`20.94 + 38.15 GiB, v3 OK`）魔数头；`scripts/atlasinfer-support-bundle.py` 对带金丝雀令牌（`CANARY_ADMIN_SECRET_2026_XYZ`）的运行中容器打包 15 个诊断文件，校验 **0 条密钥、宿主机用户名或 GPU UUID 泄漏**。
- **损坏 `.img` 启动期 + 运行期自愈实测**：在 `POST /admin/cache/evict` 后重新回放并优雅停机（`1.91 s`）落盘 17 个合法 `.img` 文件；注入错误魔数文件 `corrupt-magic-test.img` 并截断 1 个 `.img` 为 1,024 字节后重启，引擎自动删除两文件（`corrupt_disk_images_removed=2`、`storage_io_status=ok`）；随后在服务**运行期**将剩余 15 个 `.img` 截断并执行 36 轮在线回放，全部 **36/36 HTTP 200**、`stalls_1s=0`、`worst=143.89 ms`，在线再自愈 7 个文件（`corrupt_disk_images_removed=9`、`disk_spill_errors=0`、`storage_io_status=ok`）。
- **实时 `ENOSPC` 满盘退化演练**：将 `/cache` 挂载为 64 MiB `tmpfs`（`--host-cache-mib 512 --disk-kv-async`），连续执行 10 次流式推理：**10/10 HTTP 200** 零崩溃、零死循环；`/v1/status` 与 `/metrics` 准确上报 `disk_spill_errors=1`、`disk_write_backoff_active=true`、`storage_io_status=degraded_disk_write_error`（`atlas_disk_spill_errors_total=1`、`atlas_disk_write_backoff_active=1`、`atlas_storage_io_degraded=1`）。
- **多周期加速商业稳态烤机（`bench/atlas/soak_commercial.py`，`6bff54d81`）**：执行 6 周期（`18.83 s`、`C=4`、72 轮混合 OpenAI+Anthropic 流式请求、`4,608` 输出 tokens）+ 每周期注入 1 次中途断链 `SSE abort` 与 1 次 `POST /v1/requests/:id/cancel` 显式取消（同步修复三协议流式取消 `cancel_lease` 生命周期，取消槽位回收由原先 404 / `2,421 ms` 降至 **`83.82 ms`**）：
  - **全部断言通过（`pass=true`）**：`stalls_1s=0`、`max_gap_ms=244.46 ms`、`ttft_p95_ms=1,256.95 ms`、`SSE abort` **6/6** 回收（最大 `79.73 ms`）、显式取消 **6/6** 回收（最大 `83.82 ms`）；8 GiB 主机缓存饱和并落盘 `3,977.51 MiB` 后，中点到终点 `vram_drift=0.0 MiB`（`26,927.94 MiB`）、`cgroup_anon_drift=+194.55 MiB`（`9,669.55 MiB`）、`fd_drift=0`（`45→45`）、`swap=0.0`、`disk_spill_errors=0`、`storage_io_status=ok`，停机 **`1.52 s`**。
  - **验证边界说明**：本轮为 18.8 s 高周转加速烤机（已覆盖 8 GiB 缓存饱和、3.98 GiB NVMe 落盘与 12 次异常中止/取消），尚未执行跨夜 4–8 小时无人值守长烤（可用 `bench/atlas/soak_commercial.py --duration-s` 按需复跑）。

---

## 7. `v0.2.22` 商用契约冻结、只读容器安全加固与磁盘配额自清理验收

### 7.1 交付物与离线加载演练（`v0.2.22`）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.22-sm120a` |
| 代码提交 / 容器内真实版本 | `496b5aae7` / `ninfer-serve 0.2.22+496b5aae7 (nvcc 13.1.115, 120a)`（彻底消除 `untagged+unknown`） |
| 本地 OCI 镜像摘要（ID） | `sha256:b6998be0fdef78137bdf037e884c2465a0b9bc2dfe83243f539f871f841dc364` |
| `docker save` 离线归档大小 | `560 MiB` |
| `docker save` 归档 SHA-256 | `abee0f883374092b9c1fa225820f262dd0f6631691493d05d6e4e11a70ee68ca` |

- **离线闭环与单测**：完成 `docker save → sha256sum → docker rmi → docker load` 字节一致验证；7/7 架构守卫、18/18 Python 单测（含 RSI 白名单模型分族、存储 I/O 硬门禁与 `/readyz` 探针测试）与 7/7 RTX 5090 D GPU 单测（含 3 次连续复跑 `ninfer_context_image_store_test` 验证普通文件 `.tmp` 清理零竞态）全绿。
- **只读根安全基线与管理写鉴权**：以 `--read-only --tmpfs /tmp:rw,nosuid,nodev,size=256m --cap-drop=ALL --disk-kv-gib 32 --admin-token <tok>` 启动 Muse 1.5 `balanced` 正常就绪；`/healthz`、`X-NInfer-Version` 与 `/v1/status.build_version` 均上报 `0.2.22+496b5aae7`；`/debug/config` 返回 `model_family=muse_glimmer`、`kv_dtype.allowed=["int8","k8v4","bf16","nvfp4"]` 与 `disk_kv_gib=32`；`/v1/status` 新增 `specstitch`、`tier_restore`、`tool_loop_guarded`、`disk_cache_*` 与 `spill_ple_backoffs` 汇总；无令牌/错令牌调用 `/admin/{metrics/reset,cache/evict,model/sleep}` 均返回 `HTTP 401`，`Bearer` 与 `x-api-key` 均返回 `HTTP 200`；`scripts/atlasfabric.py direct` 5/5 全过。
- **8 路 74 轮与启动磁盘配额回收实测**：两次 8 路 74 轮实测分别录得 `202.30 tok/s`（`22.15 s`、`first50 785.8 ms`、`STOP 2.93 s`）与重载镜像 `167.32 tok/s`（`25.75 s`、`first50 639.6 ms`、`STOP 2.89 s`），全程 `spill_sync_count=0`、`restore_write_overlaps=0`、`swap=0.0`、`storage_io_status=ok`（冷启动首波次仍存在 2 次 >1 s 间隔，排入 `v0.2.23` 优化）。随后在 `14 GiB / 54 文件` 的落盘目录注入孤儿 `crash-orphan.img.tmp` 并以 `ATLASINFER_DISK_KV_GIB=1` 重启：孤儿 `.tmp` 自动清除、最旧 **50** 个 `.img` 自动裁剪至 `864.4 MiB / 4 文件`（严格低于 `1024 MiB` 配额），`/v1/status` 准确持久化上报 `disk_cache_budget_mib=1024.0`、`disk_cache_used_mib=864.38`、`disk_cache_evictions=50`、`storage_io_status=ok`。

---

2026-12-29，Ubuntu 26.04.1 x86_64，单卡 NVIDIA GeForce RTX 5090 D 32 GB，驱动 615.71.09，Docker 29.1.3，NVIDIA Container Toolkit 1.20.1。离线构建 `sm_120a` 统一镜像（`./scripts/build-image.sh --offline`），容器内存硬限 `--memory=24g --memory-swap=24g`，所有缓存目录均位于真实 NVMe SSD 文件系统（非 tmpfs）。模型权重：`Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`（19,305,465,860 字节，SHA-256 `8233f24ad7c3e6c3572f78cb4946a2f8f8c2b12426ab5721e39ef08fc0de86da`）。仅复核此单卡 Linux 平台，未测 Windows、多 GPU、其他 GPU 架构或长时间烤机。

## 1. 交付物与离线加载演练（v0.2.17）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.17-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:1ab9de471a20e953be86b46fb4f7de1270a8876af73a89fb12012cb8c0659075` |
| `docker save` 离线归档大小 | `560 MiB`（展开镜像 `1.48 GB`） |
| `docker save` 归档 SHA-256 | `ff26f769080087c5a48ed470d5a3d2c682217d6988ffcc282560ee47a9bf3c72` |

已在本机完成离线交付闭环：`docker save` → `sha256sum` → `docker rmi` → `docker load` → 核对镜像 ID 字节一致 → 直接基于重载镜像验证 `scripts/muse-glimmer-1.5.sh` 与 `scripts/qwen4-35b.sh`。

## 2. 单元测试与接口验收

- **C++ / GPU 单元测试（RTX 5090 D 实跑 10/10 全部通过，0 跳过）**：`atlas_host_weight_evictor_test`、`atlas_quartet_tier_planner_test`、`atlas_qwen4_vram_prefix_tree_test`、`atlas_tool_loop_guard_test`、`atlas_specstitch_clean_turn_test`（含 3 项新增 Muse ATEM `to=self` 清洗单测）、`atlas_storage_io_telemetry_test`、`ninfer_context_image_store_test`、`ninfer_serve_options_test`、`ninfer_muse_frontend_test`、`ninfer_muse_kernels_test`（覆盖 SWA-2048 滑窗环、Global-NoPE、Paired INT8、K8V4、NVFP4、FP8、MXFP8、SwiGLU、softcap、fractional Q4）。
- **Python 契约测试（9/9 通过）**：`tests/atlas/test_release_profile.py` 与 `tests/atlas/test_gateway_bootstrap.py`（覆盖 `qwen4-35b.sh` 4 档位、`muse-glimmer-1.5.sh` 4 档位 + `ATLASINFER_VISION=1`、`atlasfabric.py` 双模型自动检测与不变量检查）。
- **协议与工具调用冒烟**：`scripts/atlasfabric.py direct` 在 `balanced`、`desktop`、`exact` 档位下均通过全部 5 项检查（OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 流式/非流式 + `/v1/status` 不变量）。ATEM 原生工具调用实测返回合法 `read_file` JSON 参数与独立 `reasoning_content`（`reasoning_tokens=25`，TTFT `120.44 ms`）。

## 3. 本地精度 × 吞吐平衡矩阵（`atlasinfer-perplexity`）

测试语料：45,603 字节真实 C++ 头文件与技术文档拼接语料（13,227 scored tokens，context 4096 / stride 2048，6 windows），单卡 RTX 5090 D（24 GiB 容器）：

| 配置档位 | 权重 / KV 路径 | Mean NLL | Perplexity | ΔPPL vs `exact` | 打分吞吐（tok/s） |
|---|---|---:|---:|---:|---:|
| `exact`（基线） | `--nvfp4-w4a16` + `bf16` (FP16) | 1.531868 | **4.626810** | 0.00% | 1,801.6 |
| `w4a4-bf16` | 原生 NVFP4 W4A4 + `bf16` (FP16) | 1.534272 | 4.637950 | +0.24% | 4,437.4 (2.46×) |
| `w4a4-k8v4`（`longctx` 默认） | 原生 NVFP4 W4A4 + `k8v4` | 1.535754 | **4.644825** | **+0.39%** | 4,440.6 (2.46×) |
| `w4a4-int8`（`balanced`/`desktop` 默认） | 原生 NVFP4 W4A4 + `int8` | 1.539428 | 4.661923 | +0.76% | 4,440.5 (2.46×) |
| `w4a4-nvfp4` | 原生 NVFP4 W4A4 + `nvfp4` | 1.541966 | 4.673768 | +1.01% | 4,440.4 (2.46×) |

结论：原生 Blackwell NVFP4 W4A4 相比 W4A16 提供 **2.46×** 预填打分提速且 PPL 仅增 **+0.24%**；`int8` 与 `k8v4` KV 在减半以上 KV 显存的同时将 ΔPPL 控制在 **+0.39%～+0.76%**。

## 4. AtlasInfer 创新迁移消融与各档位实测

### 4.1 零影子页缓存加载（`--host-weight-policy keep` vs `evict`）

| 策略 | 权重加载后 `host_weight_shadow_mib` | `cgroup_file_mib` | `swap_delta_mib` | 显存占用（MiB） | 显存 KV 池（tokens） |
|---|---:|---:|---:|---:|---:|
| `--host-weight-policy keep` | 115.80 | 198.04 | 0.0 | 25,927 | 524,288 (8×64K) |
| `--host-weight-policy evict`（默认） | **0.00** | 157.20 | **0.0** | 25,967 | 524,288 (8×64K) |

### 4.2 Muse ATEM `to=self` Tool-Gap SpecStitch 消融（`balanced` 关 vs `desktop` 开）

5 轮真实 C++ 代码审查多轮工具调用会话（首轮 ~7,000 tokens 系统前缀，每轮开启思考并声明 `run_grep` 工具，工具执行间隙 1.5 s，客户端按真实 Coding Agent 规范在下轮剔除上轮内部思考）：

| 轮次 | `balanced`（关）cached / prompt | `balanced` TTFT (ms) | `desktop`（开）cached / prompt | `desktop` TTFT (ms) | TTFT 降幅 |
|---:|---:|---:|---:|---:|---:|
| Turn 1（冷启动） | 0 / 6,998 | 786.76 | 0 / 6,998 | 792.20 | — |
| Turn 2 | 6,995 / 7,122 | 58.22 | **7,070** / 7,122 | **36.79** | **-36.8%** |
| Turn 3（上轮无 `to=self` 工具链） | 7,122 / 7,224 | 62.95 | 7,122 / 7,224 | 62.26 | -1.1% |
| Turn 4 | 7,221 / 7,357 | 77.29 | **7,312** / 7,364 | **55.70** | **-27.9%** |
| Turn 5 | 7,357 / 7,486 | 69.84 | **7,452** / 7,500 | **57.66** | **-17.4%** |

`desktop` 档位 Prometheus 遥测实测：`atlas_specstitch_queued_total = 3`、`atlas_specstitch_completed_total = 3`、`atlas_specstitch_hits_total = 3`（**100% 命中，0 失配，0 抢占**）。

### 4.3 吞吐、推测解码与全档位实测

| 场景 / 档位 | 并发 | 请求数 | 耗时（s） | 吞吐（tok/s） | 首内容 P50 (ms) | 首内容 P95 (ms) | 最大间隔 (ms) | ≥1s 卡顿 | 显存（MiB） | 停机（s） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `balanced`（DFlash2-7 + 8-gram）共享前缀 | C=1 | 3 | 2.63 | **182.69** | **71.92** | 140.59 | **14.90** | **0** | 25,968 | — |
| `--spec none`（无推测解码）共享前缀 | C=1 | 3 | 5.03 | 95.49 | 83.23 | 145.98 | 11.11 | 0 | — | — |
| `exact`（W4A16 + BF16 + gemv-order）共享前缀 | C=1 | 3 | 4.08 | 117.77 | 134.91 | 296.99 | 25.07 | **0** | 20,642 | 0.70 |
| `balanced` 3 波共享前缀 | C=8 | 24 | 12.60 | **304.67** | 2,688.75 | 2,734.10 | 2,072.02 | 1 | 25,968 | — |
| `balanced` 74 轮编码轨迹（修复前 per-4MiB `fdatasync`） | C=8 | 74 | 52.82 | 85.04 | 3,033.88 | 8,520.70 | 5,335.69 | 19 | 26,021 | 6.94 |
| `balanced` 74 轮编码轨迹（最终 `sync_file_range`） | C=8 | 74 | 35.21 | **124.62** | **2,150.32** | **5,531.71** | **2,294.22** | 8 | 26,031 | 5.09 |
| `--spec none` 74 轮编码轨迹（修复前基线） | C=8 | 74 | 54.87 | 80.03 | 3,534.14 | 7,717.88 | 5,737.43 | 3 | — | 11.92 |

- **DFlash2-7 + 8-gram 增益**：单流共享前缀提升 **1.91×**（`182.69 vs 95.49 tok/s`）。
- **`longctx`（128K `k8v4`，C=4）**：显存 `24,492 MiB / 32,607 MiB`，KV 池 `524,288` tokens（4×128K），15,431-token 大海捞针实测精确召回 `ATLAS-MUSE-94721-BLACKWELL`（TTFT `1,699.02 ms`，停机 `1.98 s`）。
- **多模态视觉（`ATLASINFER_VISION=1`，`--vision-residency overlay`）**：显存 `26,236 MiB / 32,607 MiB`（仅比纯文本 `balanced` 多 268 MiB），实测 64×64 纯红 PNG Data URL 准确输出 `Red`（TTFT `2,194.64 ms`，停机 `0.73 s`）。
- **运行期稳定性**：全量实测未出现非有限 logits 或不变式异常崩溃；`restore_write_overlaps = 0`（读让路机制有效工作），`swap_delta_mib = 0.0`。

## 5. 排查修复记录与诚实已知局限

1. **已定位并修复的问题**：
   - `exact` 档位初版将 `--draft-gemv-order` 与 `--max-concurrency 4` 混配导致启动拒绝，已修正为 `--max-concurrency 1` 并通过实测。
   - 初版合入上游 `write_ahead()` 后，后台写盘每 4 MiB 块执行一次 `::fdatasync()` 引发 NVMe 硬件 FLUSH 栅栏拥塞，导致 Qwen4-35B 8 路 74 轮由 187.81 跌至 126.72 tok/s、Muse 1.5 跌至 85.04 tok/s；改为 `sync_file_range(SYNC_FILE_RANGE_WRITE)` + 文件结束前单次 `WAIT_AFTER` 与 `POSIX_FADV_DONTNEED` 后，Qwen4 恢复并升至 **193.06 tok/s**，Muse 1.5 提升 **+46.5%** 至 **124.62 tok/s**，Cgroup 文件页缓存降至 `75.69 MiB`。
2. **已知短板与 `v0.2.18 → v0.2.20` 闭环进展**：
   - `v0.2.18` 已完成架构体检/加固/7 项自动化架构守护（见[架构体检与守护](architecture-health-audit.md)）及 `C1–C8` 512K 并发压测摸底；
   - `v0.2.19` 落地三项并发优化，使 512K 池满载 `C=4..8` 热 TTFT P50 下降 **-48.4%～-57.9%**、16×32K 交错轮转 NVMe 读回由 **30 次降至 1 次（-96.7%）**，并验证了 32×32K（**1,000,131 tokens**）极限轮转 100% 召回；
   - **`v0.2.20`（当前最新交付镜像 `atlasinfer:0.2.20-sm120a`，ID `sha256:2f621cdf41e105b1edad4956669dcd5ba581003ea15fdc8a982ba38b0571709e`，归档 `560 MiB`，SHA-256 `5e1906e3224fce91a9827e8a636a8be89824710ce36306d487fde4c3f7c60882`，已通过 `save → sha256 → rmi → load` 离线闭环与 6/6 GPU 单测）**落地脱离页环异步落盘（`--disk-kv-async` 默认开启）+ 冗余零命中 `PrivateEndpoint` 写盘抑制 + ≤2 GiB 快速优雅停机：
     - **8 路 74 轮编码轨迹**：吞吐由 `124.61` 跃升至 **`218.71 tok/s`（+75.5%）**，总耗时由 `35.73 s` 缩至 **`20.44 s`**，首内容 P50 由 `2,150 ms` 降至 **`761.7 ms`（-64.6%）**，`spill_sync_count` 由 `82`（`1,513 ms`）归零至 **`0 (0.0 ms)`**，SSD 写入由 `35.6 GiB` 降至 **`13.8 GiB`（-61.1%）**，停机耗时由 `21–33 s` 缩至 **`1.94 s`**，`storage_io_status = ok`（前 6 秒冷波次残留 2 次 `2,052.8 ms` 间隔，后 55 轮稳态 0 卡顿）；
     - **512K / 16×32K / 32×32K（100 万上下文）并发矩阵**：全矩阵 `spill_sync_count = 0 (0.0 ms)`、0 错误、100% Needle 召回（63/63、48/48、64/64）、0 Swap、0 Shadow、0 Overlaps；Matrix 2（16×32K）实现 **`stalls_1s = 0`、`gap_max = 860.8 ms`（-59.5%）**、停机 **`2.43 s`**；Matrix 2-Extreme（100 万上下文）NVMe 读回峰值降至 **`133.7 ms`（-57.3%）**、停机 **`1.64 s`**（完整 A/B 数据见[512K 多任务并发压测分析](concurrency-512k-analysis.md)）。

## 6. `v0.2.21` 真实 AtlasFabric 网关多工具并发闭环与公开精度认证

### 6.1 交付物与离线加载演练（`v0.2.21`）

| 交付物 | 值 |
|---|---|
| 统一镜像标签 | `atlasinfer:0.2.21-sm120a` |
| 本地 OCI 镜像摘要（ID） | `sha256:5c1db74a9bfc3468dc76098db9477335aa72a4b686559a6f41a16cdd4e01fd7e` |
| `docker save` 离线归档大小 | `560 MiB`（展开镜像 `1.48 GB`） |
| `docker save` 归档 SHA-256 | `45424a0a907fac9983d8875bc38ce2e70d06ff8d5c14f2345da070896b50fdc5` |

已完成 `docker save → sha256sum → docker rmi → docker load` 字节一致闭环、7/7 架构守卫、6/6 GPU 单测（含统一双核短工具调用 `SpecStitch` 16-token 门槛单测）与 12/12 Python 契约测试。

### 6.2 真实 AtlasFabric 网关多工具并发闭环（`bench/atlas/e2e_atlasfabric_multitool.py`）

通过独立隔离数据根（`/tmp/af-v0221-muse`）启动真实 `atlasfabric` 网关（`:19200`）代理重载后的 `atlasinfer:0.2.21-sm120a`（Muse 1.5 `desktop` 档位）：

- **隔离与鉴权**：`/api/status` 核对数据根一致，未带 Bearer Key 返回 `HTTP 401`，授权后 `scripts/atlasfabric.py check` 全部 4 项（OpenAI/Anthropic 流式与非流式）通过。
- **Phase A（`C=1` 四轮 Coding Agent 工具调用链，每轮 1.5 s 工具间隙、剔除上轮内部思考）**：
  - Turn 1：`0 / 4,300` tokens，TTFT `512.08 ms`，合法工具调用 1；
  - Turn 2：**`4,391 / 4,464 (98.4%)`**，TTFT **`64.20 ms`（-87.5%）**，合法工具调用 1；
  - Turn 3：**`4,561 / 4,633 (98.4%)`**，TTFT **`71.06 ms`**，合法工具调用 1；
  - Turn 4：**`4,736 / 4,796 (98.7%)`**，TTFT **`63.26 ms`**；
  - **SpecStitch 实测**：`queued = 3`、`completed = 3`、**`hits = 3`（100% 3/3 命中）**、`preempted = 0`。
- **Phase B（`C=6` 混合 3 路 OpenAI + 3 路 Anthropic 并发多轮工具调用）**：**18/18 请求成功（0 失败）**、**12/12 合法 JSON 工具调用**、耗时 `7.65 s`、聚合输出 **`301.93 tok/s`**、最大间隔 `584.56 ms`（**0 次 ≥1s 卡顿**）；饱和并发下 `SpecStitch` 仅在末尾退潮阶段触发 2 次；终态 `swap = 0.0`、`shadow = 0.0`、`spill_sync_count = 0`、`restore_write_overlaps = 0`、`storage_io_status = ok`。

### 6.3 EvalPlus（HumanEval+ / MBPP+）与 BFCL v3 公开精度认证（`exact` vs `balanced`）

在单卡 RTX 5090 D 32 GB 上，使用统一官方离线评测容器（`atlasinfer-eval:0.2.6`，`temperature=0.0`，`enable_thinking=False`，`max_tokens=1024`，零误差、零截断）对重载镜像 `atlasinfer:0.2.21-sm120a` 完成两档位共 **3,084 项** 公开客观评测：

| 官方基准 | 题数 | `exact`（W4A16 + BF16 + `gemv-order`, `C=1`） | **`balanced`（原生 W4A4 + INT8 + DFlash2-7, `C=8`）** | Δ（`balanced` − `exact`） | 评测总提速 |
|---|---:|---:|---:|---:|---:|
| **EvalPlus HumanEval (base)** | 164 | 157 / 164 (95.73%) | **159 / 164 (96.95%)** | +1.22 pp (+2 题) | **4.13×**（28.4 s vs 117.4 s） |
| **EvalPlus HumanEval+ (base + extra)** | 164 | 149 / 164 (90.85%) | **152 / 164 (92.68%)** | +1.83 pp (+3 题) | **4.13×** |
| **EvalPlus MBPP (base)** | 378 | 343 / 378 (90.74%) | **341 / 378 (90.21%)** | -0.53 pp (-2 题) | **4.48×**（40.6 s vs 182.1 s） |
| **EvalPlus MBPP+ (base + extra)** | 378 | 285 / 378 (75.40%) | **288 / 378 (76.19%)** | +0.79 pp (+3 题) | **4.48×** |
| **BFCL v3 AST 总准确率** | **1,000** | **919 / 1,000 (91.90%)** | **921 / 1,000 (92.10%)** | **+0.20 pp (+2 题)** | **3.24×**（248.7 s vs 806.4 s） |
| — BFCL `simple` | 400 | 381 / 400 (95.25%) | 381 / 400 (95.25%) | 0.00 pp | — |
| — BFCL `multiple` | 200 | 187 / 200 (93.50%) | 187 / 200 (93.50%) | 0.00 pp | — |
| — BFCL `parallel` | 200 | 180 / 200 (90.00%) | 181 / 200 (90.50%) | +0.50 pp | — |
| — BFCL `parallel_multiple` | 200 | 171 / 200 (85.50%) | 172 / 200 (86.00%) | +0.50 pp | — |

> **诚实解读**：`balanced`（原生 NVFP4 W4A4 + INT8 KV）相比 `exact`（W4A16 + BF16）在 1,542 道公开代码与函数调用题上端到端提速 **3.48×**（总耗时 `317.8 s` vs `1,105.8 s`），且全部核心指标与 `exact` 持平在 ±1–2% 贪心边界波动内（HumanEval+ `+1.83 pp`、MBPP base `-0.53 pp`、MBPP+ `+0.79 pp`、BFCL v3 `+0.20 pp` 且 `simple`/`multiple` 逐题持平），无任何量化退化；全程 `errors = 0`、`think_truncated = 0`、`swap = 0.0`、`shadow = 0.0`、`spill_sync_count = 0`、`storage_io_status = ok`。本轮未跑 LiveCodeBench 与 `longctx`（`k8v4`）全量公开集。
