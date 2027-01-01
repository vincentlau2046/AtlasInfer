# AtlasInfer 分模型典型配置（典配）规范与端侧三层内存配比共识

> **规范版本**：`schema_version: 1`（对应 `AtlasInfer 0.2.27` / `atlasinfer:0.2.27-sm120a`）
> **认证硬件边界**：单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，`sm_120a`，Linux x86_64）
> **机器可读单一事实源**：[`configs/atlasinfer/presets/catalog.json`](../configs/atlasinfer/presets/catalog.json) 与各模型独立 `.conf` 文件

## 1. 为什么必须按模型提供独立典配

AtlasInfer 主力服务的两款端侧编码模型在底层注意力拓扑、KV 缓存表示与主机内存路径上存在根本差异，**绝不可共享同一套调优参数模板**：

| 维度 | Meta Muse Glimmer 1.5 30B NVFP4 (`MuseGlimmerForCausalLM`) | Qwen4-35B-A3B NVFP4 (`Qwen4ExpForCausalLM`) |
|---|---|---|
| 制品形态 | 单文件 v4（`17.98 GiB`），内置 `text` + `dflash2` + `vision`；**无外置 PLE** | 双文件 v3：主权重 `20.94 GiB` + 同目录外置 `38.15 GiB` BF16 `O_DIRECT` PLE 表 |
| 注意力布局 | 52 层 Dense（39 层 SWA-2048 滑窗 + 13 层 Global-NoPE） | 40 层混合 MoE（30 层 GDN + 10 层 QSA 稀疏注意力） |
| 512K `C=6` KV 路径 | 未封口 `nvfp4` KV + **CUDA VMM 动态池化**（`kv-page-budget = 6656` MiB，~1.8M 池化 tokens） | `rk8v4` KV + `qsa-indexer-dtype = int8` + **主机流式稀疏 KV**（`kv-resident = auto`，`3,145,728` 槽位） |
| 固定流式 KV 占 RAM | **`0 MiB`**（全部活跃 KV 位于显存 VMM 池） | **`25,088 MiB`（`24.5 GiB` 锁页主机内存）** |
| 64 GiB RAM 下推荐热 KV 缓存 | **`16,384 MiB`（`16 GiB`）**（峰值 RSS `17.4 GiB`，0 Swap） | **`8,192 MiB`（`8 GiB`）**（受安全上限封顶，峰值 RSS ~`36 GiB`，0 Swap） |
| 专属参数隔离 | 允许 `kv-page-budget`、`nvfp4-w4a16`、`draft-gemv-order`；**禁止** `kv-resident` / `qsa-indexer-dtype` / `qwen4-fixed-rows` | 允许 `kv-resident`、`qsa-indexer-dtype`、`qwen4-fixed-rows`、`resting-state-codec`；**禁止** `kv-page-budget` / `nvfp4-w4a16` |
| 单卡 5090 D 实测显存（`C=6 / 512K`） | `29,927 / 32,607 MiB`（余 `2.26 GiB`，P0 稳态） | `30,968 / 32,607 MiB`（余 `1.60 GiB`，P0 稳态） |

## 2. 端侧三层内存（VRAM : RAM : SSD）配比共识

针对单机本地 Coding Agent 长上下文并发场景，确定主机热 KV 缓存（`host-cache-mib`）的通用计算规则如下：

$$R_{\text{safe\_ceiling}} = \left\lfloor \frac{(\text{RAM}_{\text{total}} - \text{RAM}_{\text{os\_desktop}} - \text{RAM}_{\text{streamed\_kv}} - \text{RAM}_{\text{runtime\_headroom}}) \times 0.85}{1024} \right\rfloor \times 1024\ \text{MiB}$$

$$R_{\text{hot\_kv}} = \mathrm{clamp}\!\left(\min(R_{\text{safe\_ceiling}},\; R_{\text{workload\_demand}}),\; 2048\ \text{MiB},\; R_{\text{max\_preset}}\right)$$

其中默认工程常数为：
- $\text{RAM}_{\text{os\_desktop}} = 12{,}288\ \text{MiB}$（12 GiB：Linux 桌面、IDE、浏览器、多路 Agent CLI 工具进程）
- $\text{RAM}_{\text{runtime\_headroom}} = 4{,}096\ \text{MiB}$（4 GiB：引擎运行期缓冲、CUDA 驱动上下文与 Cgroup 安全裕度）
- **安全系数 `0.85`**、**1 GiB（`1024 MiB`）向下取整步长**、**严格零 Swap 不变量（`swap_delta_mib == 0`）**
- 若 $R_{\text{safe\_ceiling}} < 2048\ \text{MiB}$，规划器必须 **fail-closed 阻断**并建议切换至低内存典配（例如 32 GiB RAM 宿主机拒绝 Qwen4 512K 流式典配，引导改用 `qwen4-35b-a3b-nvfp4/persistent-32k-c8-rk8v4`）。

### 2.1 四档场景 × 主机内存规划矩阵

| 场景档位 (`scenario`) | 典型工作负载 | 需求系数（相对 VRAM KV） | 64 GiB RAM（Muse 512K `C=6`） | 64 GiB RAM（Qwen4 512K `C=6`） | 32 GiB RAM 推荐 |
|---|---|---|---|---|---|
| `single_agent_short` | 单会话短上下文 / 数值对齐复现 | `1.0×` | `4 GiB` RAM / `0 GiB` SSD (`exact`) | `4 GiB` RAM / `0 GiB` SSD (`fixed`) | 同左 |
| `multi_agent_standard` | 32K–64K 8 路并发 Coding Agent | `1.5×` | `8 GiB` RAM / `32–64 GiB` SSD (`balanced`/`desktop`) | `4 GiB` RAM / `64 GiB` SSD (`persistent`/`desktop`) | 32 GiB 主机首选 |
| `workstation_coding_512k` | **主力端侧工作站（`C=6`, `512K`）** | **`2.5×`（`1 : 2.5 : 10` 金字塔）** | **`16 GiB` RAM / `64 GiB` SSD**（`6.5 : 16 : 64`） | **`8 GiB` RAM / `64 GiB` SSD**（受 24.5 GiB 流式 KV 封顶） | 不适用（Fail-closed） |
| `heavy_monorepo_team` | 128 GiB+ RAM 超大仓重度多代理 | `4.0×` | `24–32 GiB` RAM / `128 GiB` SSD | `16–24 GiB` RAM / `128 GiB` SSD | 不适用 |

> **金字塔直觉（`1 : 2.5 : 10`）**：在 `Muse 512K C=6` 实机上，`6.5 GiB` VRAM VMM 活跃池 : `16 GiB` 锁页 RAM 热缓存（毫秒级换入，避免高频 SSD 写放大）: `64 GiB` NVMe SSD 持久化缓存（跨任务/跨重启复用，满额自动 LRU 驱逐），实测 1,692 题全量压测下 `disk_cache_used = 63,612 / 65,536 MiB`、`peak_cgroup_anon = 17.42 GiB`、`swap = 0.0`、`spill_sync = 0`、`restore_write_overlaps = 0`。

## 3. 预置分模型典配清单（已入库）

目录：`configs/atlasinfer/presets/`

### 3.1 Meta Muse Glimmer 1.5 30B NVFP4（4 档）

| `preset_id` | 配置文件 | 并发 / 上下文 | KV / 池化 | RAM / SSD | 适用定位 |
|---|---|---|---|---|---|
| **`muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6-nvfp4`**（默认推荐） | `workstation-512k-c6-nvfp4.conf` | `C=6` / `512K` | `nvfp4` + `kv-page-budget=6656` | `16 GiB` / `64 GiB` | 64 GiB 工作站主力 Coding Agent（1,692 题精度认证） |
| `muse-glimmer-1.5-30b-nvfp4/balanced-64k-c8-int8` | `balanced-64k-c8-int8.conf` | `C=8` / `64K` | `int8` | `8 GiB` / `32 GiB` | 32 GiB RAM 安全均衡基线（~25.0 GiB VRAM） |
| `muse-glimmer-1.5-30b-nvfp4/desktop-64k-c8-specstitch` | `desktop-64k-c8-specstitch.conf` | `C=8` / `64K` | `int8` + `tool-gap-spec` | `8 GiB` / `64 GiB` | 单用户高频工具调用零重算提速 |
| `muse-glimmer-1.5-30b-nvfp4/exact-32k-c1-bf16` | `exact-32k-c1-bf16.conf` | `C=1` / `32K` | `bf16` + `nvfp4-w4a16` + `draft-gemv-order` | `4 GiB` / `0` | 单槽无损贪心数值标杆 |

### 3.2 Qwen4-35B-A3B NVFP4（4 档）

| `preset_id` | 配置文件 | 并发 / 上下文 | KV / 流式 / QSA | RAM / SSD | 适用定位 |
|---|---|---|---|---|---|
| **`qwen4-35b-a3b-nvfp4/workstation-512k-c6-stream`**（默认推荐） | `workstation-512k-c6-stream.conf` | `C=6` / `512K` | `rk8v4` + `kv-resident=auto` + `qsa-indexer-dtype=int8` | `8 GiB` / `64 GiB` | 64 GiB 工作站 512K 长上下文并发（3.15M 槽位） |
| `qwen4-35b-a3b-nvfp4/persistent-32k-c8-rk8v4` | `persistent-32k-c8-rk8v4.conf` | `C=8` / `32K` | `rk8v4`（全显存） | `4 GiB` / `64 GiB` | 32 GiB RAM 安全高吞吐（8 路 74 轮 `199–202 tok/s`） |
| `qwen4-35b-a3b-nvfp4/desktop-32k-c8-mtp` | `desktop-32k-c8-mtp.conf` | `C=8` / `32K` | `rk8v4` + MTP-4 + `tool-gap-spec` | `4 GiB` / `64 GiB` | 桌面单用户交互 + MTP 推测解码 |
| `qwen4-35b-a3b-nvfp4/fixed-32k-c8-repro` | `fixed-32k-c8-repro.conf` | `C=8` / `32K` | `rk8v4` + `qwen4-fixed-rows` + `fp32` 静息态 | `4 GiB` / `0` | 固定行确定性数值复现 |

## 4. 三层配置优先级与安全白名单契约

在 AtlasFabric 受管容器（`atlasinfer:0.2.27-sm120a`）中，`docker/entrypoint.sh` 与 `atlasinfer-serve` 按从低到高严格覆盖三层配置：

1. **Layer 1（内建基线）**：`--profile <name>`（默认 `auto`）注入的模型族默认参数与外部 PLE 自动发现；
2. **Layer 2（分模型典配文件）**：通过环境变量 `ATLASINFER_SECRET_CONFIG=/run/atlasinfer/tuning.conf` 挂载宿主机 `0600` 只读常规文件（禁止符号链接），承载该模型的典配参数；
3. **Layer 3（网关受管权威层）**：AtlasFabric 原子生成的 `/run/af-secrets/serve.conf`（含回环端口、`model-id`、随机 64-hex `admin-token`）及显式 CLI 参数（如 `--max-context`）。

**硬安全红线**：
- 典配 `.conf` 文件**仅允许**使用 `catalog.json` `allowed_tuning_keys` 白名单内的性能/存储/推理参数；
- **严禁出现** `forbidden_keys`（`admin-token`、`api-key`、`host`、`port`、`admin-host`、`admin-port`、`model`、`models-dir`、`models-preset`、`tls-cert`、`tls-key`）；
- 典配写出必须遵循 `O_NOFOLLOW` + 临时文件 `fsync` + 原子 `os.replace` + `0600` 权限校验；
- 持久化磁盘目录必须独立建为 `0700` 且与模型只读目录互不嵌套，容器内固定挂载至 `/cache`，落盘路径限定 `/cache/spill`。

## 5. CLI 使用方法（立即可用）

`scripts/atlasfabric.py` 已内置完整 `preset` 子命令组（校验、列举、查看、硬件规划、渲染 `0600` 典配与一键导入 AtlasFabric `0.1.78+`）：

```bash
# 1. 校验内置 catalog.json 与全部 .conf 文件的一致性与能力隔离约束
python3 scripts/atlasfabric.py preset validate

# 2. 列出全部预置分模型典配（可按 --model 过滤，支持 --json）
python3 scripts/atlasfabric.py preset list
python3 scripts/atlasfabric.py preset list --model muse-glimmer-1.5-30b-nvfp4

# 3. 查看某典配完整定义（支持简写 model_id 自动解析默认推荐典配）
python3 scripts/atlasfabric.py preset show muse-glimmer-1.5-30b-nvfp4 --json

# 4. 基于宿主机内存自动规划 VRAM/RAM/SSD 三层配比（默认 --ram-gib auto）
python3 scripts/atlasfabric.py preset plan muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6-nvfp4 --ram-gib 64
python3 scripts/atlasfabric.py preset plan qwen4-35b-a3b-nvfp4/workstation-512k-c6-stream --ram-gib 64

# 5. 渲染并原子写出 0600 Layer-2 tuning.conf
python3 scripts/atlasfabric.py preset render muse-glimmer-1.5-30b-nvfp4 --ram-gib 64 --ssd-gib 64 \
  --out "$HOME/.config/atlasinfer/muse-512k-c6.conf"

# 6. 预览（默认 dry-run）或一键导入（加 --apply）到本机 AtlasFabric 0.1.78+ 网关（CAS PUT /admin/engines）
python3 scripts/atlasfabric.py preset import muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6-nvfp4 \
  --engine-id atlasinfer-muse \
  --model-path "$HOME/models/muse-glimmer-1.5-nvfp4/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer" \
  --cache-dir "$HOME/.cache/atlasinfer/muse-glimmer-1.5" \
  --tuning-out "$HOME/.config/atlasinfer/muse-512k-c6.conf" \
  --device GPU-00000000-0000-0000-0000-000000000000 \
  --data-port 18090 --admin-port 18091 --ram-gib 64 --ssd-gib 64
```
