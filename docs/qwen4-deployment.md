# Qwen4-35B 部署

## 交付方式

运行端使用 OCI 容器。驱动由主机提供，CUDA 用户态库和编译好的引擎随镜像交付。同一权重可以在不同引擎版本之间复用。运行端无须安装 PyTorch 或配置编译器。将来可以通过 pip 分发轻量 Python 客户端、制品检查和转换工具。已有 OpenAI 或 Anthropic 客户端可直接接 HTTP，AtlasFabric 用户继续沿用自己的启动器。

使用已构建镜像做离线交付时，在构建机执行以下命令，并通过可信渠道分别传递归档和校验值。归档不含模型。

```bash
# 推荐：一键导出完整离线交付包（含 OCI 归档、manifest.json、SHA256SUMS、启动/运维/RSI 脚本与校验脚本）
./scripts/export-offline-bundle.sh --out-dir dist/atlasinfer-0.2.26-offline-sm120a
# 在目标离线机校验 SHA-256、导入镜像并执行主机预检
cd atlasinfer-0.2.26-offline-sm120a && ./verify-and-load.sh --run-doctor --model both
```

## 模型准备

使用已获授权的模型制品。验证机的模型来自 `RadixArk/Qwen4-35B-A3B-NVFP4`，以 `qwen3_8_flash_next_nvfp4` 转换为文本和 MTP 组件。BF16 表来自 `WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3`。默认不启用推测解码。将两件制品放入同一目录，以下为验证样本的 SHA-256，其他转换的文件可以不同。

```text
b867f5769ab52645f2cc30ce19624e69e9f581612781c2ed72e32626c993902f  qwen4-35b-a3b-nvfp4.ninfer
2dae82829102881527d4f8401146638d121c784cdbd622dd7661d9a6ae3d5c7b  Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer
```

若手头是原始 ModelOpt safetensors，以下为转换参考，需另备完整 checkpoint、分词器、转换用 Python 环境和独立 BF16 表。本轮复用现有制品，未重跑转换。请先核验来源和文件摘要，再为自己的转换产物生成本地清单。

```bash
export ATLASINFER_MODEL_DIR="$HOME/models/qwen4-35b-a3b-ninfer"
mkdir -p "$ATLASINFER_MODEL_DIR"
src="$HOME/models/RadixArk-Qwen4-35B-A3B-NVFP4"
python3.11 -m tools.convert --model "$src" --source "ngram=$src" \
  --recipe qwen3_8_flash_next_nvfp4 --components text,mtp \
  --name qwen4-35b-a3b-nvfp4 --device cpu --rows-per-chunk 65536 \
  --out "$ATLASINFER_MODEL_DIR/qwen4-35b-a3b-nvfp4.ninfer"
python3.11 tools/atlas/verify_artifact.py --model-dir "$ATLASINFER_MODEL_DIR" --write-manifest
python3.11 tools/atlas/verify_artifact.py --model-dir "$ATLASINFER_MODEL_DIR"
```

## 容器与网关

首选 [Docker 启动脚本](../scripts/qwen4-35b.sh)。指定单卡编号 `ATLASINFER_GPU_ID`，可设置 `ATLASINFER_IMAGE` 为本机已加载的完整镜像 ID。通过 `ATLASINFER_DATA_PORT`、`ATLASINFER_ADMIN_PORT`、`ATLASINFER_CACHE_DIR` 更换端口和缓存目录，通过 `ATLASINFER_KV_DTYPE`（默认 `rk8v4`，可显式切回 `nvfp4`）、`ATLASINFER_TIER_PLANNER`（默认 `quartet-cost-aware`）、`ATLASINFER_HOST_CACHE_MIB`（默认 `auto`，在 24 GiB 容器下按页归属与预留策略安全解析为 4096 MiB，亦可显式填正整数 MiB 或通过 `ATLASINFER_HOST_CACHE_MAX_MIB` 调整上限）、`ATLASINFER_DISK_KV_GIB`（默认 `32` GiB 自动磁盘配额，启动时自动清理残留 `.tmp` 并在缩容时裁剪最旧镜像）、`ATLASINFER_DISK_KV_WRITE_MIB_S`（后台写盘硬上限，`0` 为 4 档 PLE 自适应含 `>=25 ms` 暂停退避）与可选 `ATLASINFER_ADMIN_TOKEN`（开启全部 `/admin/*` 写接口鉴权）覆盖默认配置。容器默认启用 `--read-only --tmpfs /tmp:rw,nosuid,nodev,size=256m --cap-drop=ALL` 只读根安全基线。把脚本以普通用户运行，缓存与模型目录不得嵌套。缓存存放提示词和模型状态，切勿纳入 Git 或镜像。

也提供 [Compose 配置](../compose.yaml)。先构建镜像，再在启用 Compose 的主机运行以下命令。两种启动方式只能选一种。

```bash
export ATLASINFER_UID="$(id -u)" ATLASINFER_GID="$(id -g)"
export ATLASINFER_CACHE_DIR="$HOME/.cache/atlasinfer/qwen4-35b"
mkdir -p -m 700 "$ATLASINFER_CACHE_DIR"
docker compose up -d --no-build
```

[网关配置工具](../scripts/atlasfabric.py)针对 AtlasFabric 0.1.69。新建根目录时验证数据口就绪和目标模型，写入 profiles、bindings 和凭据引用。外部上游的两种基址都用回环地址，不附加 /v1，网关会补上协议路径。配置中的 cloud 是该版本对外部上游的分类，推理请求发到本机。网关检查先核对 /api/status 的根目录。脚本不会启动、接管或卸载现有网关。容器由 Docker 管理。

## 缓存与复现模式

通过启动脚本的 ATLASINFER_PROFILE 选择。每个进程在启动时固定模式，切换前要停掉本实例。Compose 保留持久化配置。

| 模式 | 使用场景 | 代价 |
|---|---|---|
| persistent（默认） | 跨重启复用提示词，自适配主机缓存（24 GiB 容器上限 4 GiB）加脱离页环异步磁盘恢复（`--disk-kv-async`），默认 `rk8v4` + `quartet-cost-aware` | 写盘采用 `1–4 MiB` 分块 `sync_file_range + POSIX_FADV_DONTNEED` 零页缓存写入，并在检测到同盘活跃 PLE 直读时自适应切换为 `1 MiB` 块三档限速（`512/256/160 MiB/s`），优雅停机刷盘封顶 ≤2 GiB |
| desktop | 单用户低并发桌面 Coding Agent（如 Claude Code）交互加速：在 `persistent` 基础上启用 `--spec mtp --draft-tokens 4 --lookup-ngram 8 --think-stitch tool-gap-spec` | 高并发下推测验证开销高于直解，建议仅用于 1–2 路交互 |
| memory | 无跨重启需求的低延迟业务，1 GiB 主机缓存及显存前缀树 | 不读写磁盘缓存，重启后冷启动，批形状仍受同伴请求影响 |
| fixed | Qwen4 文本贪心解码复现检查，使用 `--qwen4-fixed-rows` 和 FP32 循环状态快照 | 不打包不同请求的预填充，逐请求执行解码，每轮仍轮转全部活跃槽。只复用完整分块边界的显存快照，关闭主机和磁盘恢复。完全并发时吞吐下降 |

```bash
ATLASINFER_PROFILE=desktop ./scripts/qwen4-35b.sh
# 或减少磁盘竞争
ATLASINFER_PROFILE=memory ./scripts/qwen4-35b.sh
# 或在独立测试中选择复现模式
ATLASINFER_PROFILE=fixed ./scripts/qwen4-35b.sh
```

fixed 限定本次单 GPU、无草稿、纯文本服务配置。每四个预填充分块及最后一个完整前缀边界可保留显存快照。解码结束状态、部分尾块和由其他请求到达时机决定的前缀不用于恢复。该模式强制使用 FP32 循环状态快照，显存中可留存的快照数可能减少。只要有活跃解码请求，预填充之间就按 --decode-rounds-per-prefill 指定的轮数运行解码，启动脚本的 fixed 配置指定 32 轮，直接运行引擎且省略该参数时按预填充块大小除以 64 计算。较长的连续解码会推迟新请求的预填充。它不承诺跨机型、跨版本或非零温度采样的输出一致性。不要与磁盘缓存、前缀复查、思考缝合或视觉选项组合。

## 可选调度策略

下列参数可单独附在 `scripts/qwen4-35b.sh` 后。`--disk-kv-async` 已在 `persistent` 与 `desktop` 档位默认开启，其余三项默认关闭。

| 参数 | 适用范围与成本 |
|---|---|
| `--prefix-recheck` | Flash-Next 系列的纯文本非草稿请求已部分命中时，在首次预填充前复查更长的可用显存前缀。新增一次查找。 |
| `--admission-batch 2` | Flash-Next 每轮至多新接收两个请求，取值 1 到 64。保持 FIFO，可能改变批形状、输出和尾延迟。 |
| `--disk-kv-async` | Linux ContextImageStore 脱离页环异步落盘（`persistent`/`desktop` 默认开启）。淘汰时将镜像拷贝至 ≤2 GiB 未锁页暂存环立即归还锁页（`spill_sync_count == 0`），并发恢复读自动让路（`restore_write_overlaps == 0`），同盘活跃 PLE 直读期间自动降为 `1 MiB` 块三档让步限流。 |
| `--disk-kv-write-mib-s N` | 与 `--disk-kv-async` 组合使用：设置后台写入速率硬上限（单位 MiB/s，`0` 表示交由 PLE 自适应限流控制）。 |

组合仅供显式对照，结果见[验证记录](qwen4-validation.md)。如出现抖动，关闭容器并去掉附加参数重启。

## 存储 I/O 可观测性与共享 SSD 运维

管理口 `GET http://127.0.0.1:18091/v1/status` 与 `/metrics` 持续上报运行期存储健康指标，可用于判断尾延迟来自 GPU 还是同盘 SSD 竞争（调用 `POST /admin/metrics/reset` 可清零当前观察窗口）：

- `host_cache_budget_mib` / `host_cache_advisory` / `sync_wait_lower_bound_mib`：当前主机缓存预算及按页归属下界给出的健康度（`healthy` / `tight` / `undersized`）。
- `ple_read_p50_ms` / `ple_read_p99_ms` / `ple_read_max_ms`：解码路径小批 PLE `O_DIRECT` 直读延迟分位。
- `spill_sync_wait_ms_max` / `spill_read_yields` / `spill_ple_backoffs` / `restore_write_overlaps`：同步写盘等待峰值、异步写盘向恢复读让路次数、PLE 严重读尾暂停退避次数及读写重叠计数（正常恒为 `0`）。
- `disk_cache_budget_mib` / `disk_cache_used_mib` / `disk_cache_evictions`：磁盘缓存配额上限、当前磁盘占用与配额回收累计次数。
- `specstitch` / `tier_restore` / `tool_loop_guarded`：Coding Agent 思考缝合命中率、分层恢复与工具环路拦截结构化汇总。
- `storage_io_status`：正常为 `ok`；当解码 PLE P99 超过 `25 ms` 报 `degraded_ple_read_tail`，同步写盘等待峰值超过 `500 ms` 报 `degraded_spill_wait`。
- **无锁运行期热调优与零 Prompt 负载画像（RSI Phase 1）**：`GET/PATCH http://127.0.0.1:18091/admin/runtime-knobs` 支持零重启事务性调整 11 项 Class A 参数（含 `persistent` 下免重启热切 `think_stitch_enabled`、`disk_kv_write_mib_s`、`ple_backoff_pause_ms` 等）；`POST /admin/runtime-knobs/reset` 一键回滚至启动基线；`GET /v1/rsi/workload-profile` 输出零 Prompt 分布直方图、`idle_seconds` 及自动瓶颈信号（如共享 NVMe 竞争时的 `shared_nvme_ple_contention`）。
- **闲时自优化、Class C NVMe 拐点标定与标准 `/v1/rsi/*` 审批端口（RSI Phase 2）**：启动 `scripts/atlasinfer-rsi daemon`（或 `deploy/systemd/atlasinfer-rsi.service`）后，`:18091` 自动经 `/cache/rsi/control.sock` 暴露 `/v1/rsi/{status,policy,proposals,trigger,calibrate-nvme,ledger}` 完整控制面（所有写接口受 `ATLASINFER_ADMIN_TOKEN` 保护），真实前台流量到达 `:18090` 时在毫秒级抢占试验并还原基线；对于共享消费级 NVMe，建议在闲时执行 `scripts/atlasinfer-rsi calibrate-nvme --probe-mib 256`（大探针量以穿透 pSLC 缓存测出真实持续写入拐点）。

若宿主机同盘存在备份、构建或其他重写入容器导致 `degraded_ple_read_tail`，建议在宿主机通过 Linux Cgroup v2 `io.max` 限制其他重写入容器的写带宽，或将 `ATLASINFER_CACHE_DIR` 与模型文件拆放到不同 NVMe 设备。
