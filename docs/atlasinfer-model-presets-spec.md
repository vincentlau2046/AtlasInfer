# AtlasInfer 分模型长上下文 Coding Agent 典配规范与端侧三层内存配比共识

> **规范版本**：`schema_version: 1`（对应 `AtlasInfer 0.2.28` / `atlasinfer:0.2.28-sm120a`）
> **产品定位**：面向单卡端侧 **长上下文 Coding Agent（`256K / 512K / 1M`）**，**不含任何 `32K/64K` 短序列典配**；**每个模型各自独立定义场景与硬件边界**。
> **认证硬件边界**：单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，`sm_120a`，Linux x86_64，61–64 GiB RAM + 64 GiB NVMe SSD）
> **机器可读单一事实源**：[`configs/atlasinfer/presets/catalog.json`](../configs/atlasinfer/presets/catalog.json) 与各模型独立 `.conf` 文件

## 1. 为什么每个模型必须独立定义场景与典配

Meta Muse Glimmer 1.5 与 Qwen4-35B-A3B 虽然原生都支持 **`1,048,576`（1M）** 上下文，但在底层注意力拓扑、显存池化、流式主机 KV、草稿器并发上限与外置 PLE 上存在本质差异，**不仅调优键互斥，连同一套工作负载能安全落地的并发上限（BS）和热 RAM 上限也截然不同**：

| 维度 | Meta Muse Glimmer 1.5 30B NVFP4 (`MuseGlimmerForCausalLM`) | Qwen4-35B-A3B NVFP4 (`Qwen4ExpForCausalLM`) |
|---|---|---|
| 制品形态 | 单文件 v4（`17.98 GiB`），内置 `text` + `dflash2` + `vision`；无外置 PLE | 双文件 v3：主权重 `20.94 GiB` + 同目录外置 `38.15 GiB` BF16 `O_DIRECT` PLE 表 |
| 长上下文 KV 机制 | 未封口 `nvfp4` KV + **CUDA VMM 动态池化**（`kv-page-budget`）；1M `nvfp4` KV 仅 `3.66 GiB` | `rk8v4` KV + `qsa-indexer-dtype=int8` + **主机锁页流式稀疏 KV**（`kv-resident`） |
| 固定流式 KV 占 RAM | **`0 MiB`**（全部活跃 KV 驻留显存 VMM 池） | 随总槽位线性增长：`2.10M` 槽位约 **`16.4 GiB`**，`3.15M` 槽位约 **`24.5 GiB`** |
| 256K 蜂群实测安全上限 | **`BS=16`**（须设 `spec=none` 解除 DFlash2 `BS≤8` 限制并腾出 2.4 GiB 给 8 GiB VMM 池；实测 `29.7 GiB` VRAM, 0 Swap） | **`BS=12`**（`kv-resident=2048`；实测 `30.6 GiB` VRAM, 0 Swap。*实测证明 `BS=16` 下 `r4096` 压至 `32.0 GiB` VRAM 且产生 `300.8 MiB` Swap、`r2048` 捕获 CUDA Graph OOM*） |
| 1M 整仓重构特性 | `1M × BS=2` 借 `v0.2.28` 隐式因果掩码消除 `mask_full` 解锁 **`prefill-chunk=2048`** + `kv-page-budget=7680` → **双路满 1M（2.10M tokens）100% 全显存常驻零换出**，仍余 `3.06 GiB` VRAM；支持 `--vision` 启用 50L ViT-G/14 `overlay`（`+0.34–0.40 GiB`） | `1M × BS=2`（2.10M 槽位）比 `512K × 6` 更宽裕：仅 `28.9 GiB` VRAM（余 `3.25 GiB`）+ `16.4 GiB` 流式 RAM，解锁 **`16 GiB` RAM 热 KV**（当前制品无 `vision` 组件，`--vision` 自动 fail-closed） |
| 能力互斥校验 | 允许 `kv-page-budget` / `prefill-chunk` / `nvfp4-w4a16`；`BS>8` 强检 `spec=none`；**禁止** `kv-resident` / `qsa-indexer-dtype` / `qwen4-fixed-rows` | 允许 `kv-resident` / `qsa-indexer-dtype` / `qwen4-fixed-rows`；**禁止** `kv-page-budget` / `nvfp4-w4a16` / `draft-gemv-order` |

## 2. 端侧三层内存（VRAM : RAM : SSD）配比共识

针对单机长上下文 Coding Agent 工作站，主机热 KV 缓存（`host-cache-mib`）由以下确定性规则与各模型独立场景表共同决定：

$$R_{\text{safe\_ceiling}} = \left\lfloor \frac{(\text{RAM}_{\text{total}} - \text{RAM}_{\text{os\_desktop}} - \text{RAM}_{\text{streamed\_kv}} - \text{RAM}_{\text{runtime\_headroom}}) \times 0.85}{1024} \right\rfloor \times 1024\ \text{MiB}$$

$$R_{\text{hot\_kv}} = \mathrm{clamp}\!\left(\min(R_{\text{safe\_ceiling}},\; R_{\text{workload\_demand}}),\; 2048\ \text{MiB},\; R_{\text{max\_preset}}\right)$$

- 默认工程常数：$\text{RAM}_{\text{os\_desktop}} = 12{,}288\ \text{MiB}$（12 GiB 桌面/IDE/多路 Agent）、$\text{RAM}_{\text{runtime\_headroom}} = 4{,}096\ \text{MiB}$（4 GiB 引擎与驱动裕度）、安全系数 `0.85`、步长 `1024 MiB`、**严格零 Swap 不变量（`swap_delta_mib == 0`）**；
- 目标三层金字塔 **`1 : 2.5 : 10`**（VRAM KV : Host RAM 热 KV : NVMe SSD 持久化 KV），当主机内存不足以支撑流式 KV + 系统余量（$R_{\text{safe\_ceiling}} < 2048\ \text{MiB}$，如 32 GiB RAM 主机导入 Qwen4 `512K×6`）时规划器 **fail-closed 拒绝**；
- 每个模型在 `catalog.json` 的 `models.<model_id>.scenarios` 中**独立声明**各自的场景集合与 `vram_kv_multiplier`，严禁跨模型借用场景定义。

## 3. 已入库全长上下文预置典配（8 档全部经 RTX 5090 D 32 GB 实机冷启 + 推理验收）

目录：`configs/atlasinfer/presets/`

### 3.1 Meta Muse Glimmer 1.5 30B NVFP4（4 个独立场景）

| `preset_id` | 独立场景键 | 上下文 × 并发 | 关键调优参数 | 5090 D 实测 VRAM（余量） | RAM 热 KV / SSD | 实测状态 |
|---|---|---|---|---|---|---|
| `muse-glimmer-1.5-30b-nvfp4/swarm-256k-c16` | `muse_swarm_256k_c16` | `256K × BS=16` | `spec=none`, `nvfp4`, `kv-page-budget=8192` (~2.29M) | `29,680 MiB` (`2,488 MiB`) | `16 GiB` / `64 GiB` | READY `16s`, `0 Swap`, `OK` |
| **`muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6`**（默认推荐） | `muse_workstation_512k_c6` | `512K × BS=6` | DFlash2-7 (`Quad` verify), `nvfp4`, `kv-page-budget=6656` (~1.86M), 支持 `--vision` (`overlay`) | `28,546 MiB` (`3,623 MiB`) | `16 GiB` / `64 GiB` | **1,692 题精度认证**, `64 GiB` LRU 实证, `0 Swap` |
| `muse-glimmer-1.5-30b-nvfp4/workstation-512k-c8` | `muse_workstation_512k_c8` | `512K × BS=8` | DFlash2-7 (`Quad` verify), `nvfp4`, `kv-page-budget=6144` (~1.72M) | `30,082 MiB` (`2,087 MiB`) | `16 GiB` / `64 GiB` | READY `19s`, `0 Swap`, `OK` |
| `muse-glimmer-1.5-30b-nvfp4/monorepo-1m-c2` | `muse_monorepo_1m_c2` | `1M × BS=2` | DFlash2-7 (`Quad` verify), `prefill-chunk=2048`, `nvfp4`, `kv-page-budget=7680` (**~2.15M 双路全常驻**), 支持 `--vision` | `29,112 MiB` (`3,057 MiB`) | `16 GiB` / `64 GiB` | READY `18s`, 512K Decode `100.2 tok/s`, `0 Swap`, `OK` |

### 3.2 Qwen4-35B-A3B NVFP4（4 个独立场景）

| `preset_id` | 独立场景键 | 上下文 × 并发 | 关键调优参数 | 5090 D 实测 VRAM（余量） | 流式 RAM + 热 KV / SSD | 实测状态 |
|---|---|---|---|---|---|---|
| `qwen4-35b-a3b-nvfp4/swarm-256k-c12` | `qwen4_swarm_256k_c12` | `256K × BS=12` | `rk8v4`, `kv-resident=2048`, `qsa-indexer-dtype=int8` (3.15M) | `30,610 MiB` (`1,559 MiB`) | `24.5G` + `8 GiB` / `64 GiB` | READY `24s`, `0 Swap`, `OK` |
| `qwen4-35b-a3b-nvfp4/workstation-512k-c4` | `qwen4_workstation_512k_c4` | `512K × BS=4` | `rk8v4`, `kv-resident=auto`, `qsa-indexer-dtype=int8` (2.10M) | `28,923 MiB` (`3,246 MiB`) | `16.4G` + **`16 GiB`** / `64 GiB` | READY `22s`, `0 Swap`, `OK` |
| **`qwen4-35b-a3b-nvfp4/workstation-512k-c6`**（默认推荐） | `qwen4_workstation_512k_c6` | `512K × BS=6` | `rk8v4`, `kv-resident=auto`, `qsa-indexer-dtype=int8` (3.15M) | `30,968 MiB` (`1,639 MiB`) | `24.5G` + `8 GiB` / `64 GiB` | AtlasFabric `0.1.78` 热切换 `48.1s`, `0 Swap` |
| `qwen4-35b-a3b-nvfp4/monorepo-1m-c2` | `qwen4_monorepo_1m_c2` | `1M × BS=2` | `rk8v4`, `kv-resident=auto`, `qsa-indexer-dtype=int8` (2.10M) | `28,919 MiB` (`3,250 MiB`) | `16.4G` + **`16 GiB`** / `64 GiB` | READY `25s`, `0 Swap`, `OK` |

## 4. 三层配置优先级与安全白名单契约

在 AtlasFabric 受管容器（`atlasinfer:0.2.28-sm120a`）中，`docker/entrypoint.sh` 与 `atlasinfer-serve` 按从低到高严格覆盖：

1. **Layer 1（内建基线）**：`--profile <name>`（默认 `auto`）注入模型族基线与跨格式外部 PLE 自动发现；
2. **Layer 2（分模型典配文件）**：通过 `ATLASINFER_SECRET_CONFIG=/run/atlasinfer/tuning.conf` 只读挂载 `0600` 常规文件（拒绝符号链接），承载该模型所选长上下文场景的参数；
3. **Layer 3（网关受管权威层）**：AtlasFabric 原子生成的 `/run/af-secrets/serve.conf`（回环端口、`model-id`、随机 64-hex `admin-token`）与显式 CLI 参数。

**硬安全红线**：
- 仅允许 `catalog.json` `allowed_tuning_keys` 白名单键，**严禁**出现 `forbidden_keys`（`admin-token`、`api-key`、`host`、`port`、`admin-host`、`admin-port`、`model`、`models-dir`、`models-preset`、`tls-cert`、`tls-key`）；
- 所有内置典配强制满足 `max-context >= 262144` 且 `scenario ∈ models.<model_id>.scenarios`；
- 写出强制 `O_NOFOLLOW` + 临时文件 `fsync` + `os.replace` + `0600` 权限核验；`/cache` 独立 `0700` 且与模型只读目录互不嵌套。

## 5. CLI 使用方法（`scripts/atlasfabric.py preset`）

```bash
# 校验内置目录、分模型独立场景与 .conf 一致性
python3 scripts/atlasfabric.py preset validate

# 列出全部长上下文分模型典配（支持 --model 过滤与 --json）
python3 scripts/atlasfabric.py preset list
python3 scripts/atlasfabric.py preset list --model muse-glimmer-1.5-30b-nvfp4

# 查看某典配详情或按宿主机 RAM 自动规划（Muse 支持追加 --vision 启用 50L ViT-G/14 overlay）
python3 scripts/atlasfabric.py preset show muse-glimmer-1.5-30b-nvfp4/monorepo-1m-c2 --json
python3 scripts/atlasfabric.py preset plan muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6 --vision --ram-gib 64
python3 scripts/atlasfabric.py preset plan qwen4-35b-a3b-nvfp4/swarm-256k-c12 --ram-gib 64

# 渲染 0600 Layer-2 tuning.conf 或导入到 AtlasFabric 0.1.78+（默认 dry-run，加 --apply 生效）
python3 scripts/atlasfabric.py preset import muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6 \
  --engine-id atlasinfer-muse \
  --model-path "$HOME/models/muse-glimmer-1.5-nvfp4/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer" \
  --cache-dir "$HOME/.cache/atlasinfer/muse-glimmer-1.5" \
  --tuning-out "$HOME/.config/atlasinfer/muse-512k-c6.conf" \
  --device GPU-00000000-0000-0000-0000-000000000000 \
  --data-port 18090 --admin-port 18091 --ram-gib 64 --ssd-gib 64
```
