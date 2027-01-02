# AtlasInfer

AtlasInfer 0.2.28 用一张 NVIDIA GPU 为本机应用和 Coding Agent 提供 OpenAI Chat Completions 与 Anthropic Messages 接口。当前统一容器镜像（`atlasinfer:0.2.28-sm120a`）验证于 **Linux x86_64、RTX 5090 D 32 GB**，支持两大 NVFP4 本地主力模型：

- **Meta Muse Glimmer 1.5 30B NVFP4**（52 层 Dense SWA/Global-NoPE + 内置 DFlash2 推测草稿器 + ViT-G/14 视觉塔，默认 64K 上下文、8 路并发、INT8 KV + 7-token DFlash2 + Quartet-GDS + 零影子页缓存 + 自适配主机缓存 + Muse ATEM `to=self` SpecStitch）
- **Qwen4-35B-A3B NVFP4**（MoE + 40 GiB 磁盘直读 PLE 表，默认 32K 上下文、8 路并发、`rk8v4` KV + `quartet-cost-aware` + 自适配主机缓存）

版本策略固定在 **0.2.x**，后续只递增 patch 位。版本以 [ORIGIN.json](ORIGIN.json) 为准。

## 从源码构建

准备 Docker Engine、Buildx、NVIDIA Container Toolkit、兼容 CUDA 13.1 的驱动，以及支持直接读的本地 SSD。容器的宿主内存上限为 24 GiB。首次构建需联网获取基础镜像和校验过的编译依赖；准备好两个构建缓存镜像后可用 `./scripts/build-image.sh --offline` 完全离线构建。

```bash
git clone https://github.com/vincentlau2046/AtlasInfer.git
cd AtlasInfer
./scripts/build-image.sh
```

统一镜像标签为 `atlasinfer:0.2.28-sm120a`。容器默认启用只读根文件系统（`--read-only --cap-drop=ALL`）、内建模型族感知部署档位（`--profile auto|balanced|desktop|longctx|persistent|memory|exact|raw`，受管裸启动 `serve /models/<file> --config /run/af-secrets/serve.conf` 自动套用已认证生产默认且显式参数始终优先）、32 GiB 磁盘缓存自动配额（可写 `/cache` 自动启用）与 `0600` 只读秘钥文件管理写鉴权（`ATLASINFER_SECRET_CONFIG`，零 `docker inspect Config.Env` / 命令行明文令牌）；模型只读挂载，缓存留在宿主机，启动脚本仅使用本地镜像。本版本未发布公共镜像或 pip 包。

## 启动 Meta Muse Glimmer 1.5 30B NVFP4

启动前按[Muse Glimmer 1.5 部署说明](docs/muse-glimmer-deployment.md)放好单文件 v4 产物 `Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`（17.98 GiB，内含文本、视觉与 DFlash2 草稿权重）。

```bash
export ATLASINFER_MODEL_DIR="$HOME/models/muse-glimmer-1.5-nvfp4"
./scripts/muse-glimmer-1.5.sh
```

提供四个本地精度-性能配置（`ATLASINFER_PROFILE`）：

- `balanced`（默认）：原生 NVFP4 W4A4 + `int8` KV（显存减半、Paired INT8 校验）+ DFlash2 7-token 草稿 + 8-gram + 64K 上下文 + 8 路并发 + 脱离页环异步持久化磁盘 KV（`--disk-kv-async`）+ `quartet-cost-aware` + 自适配主机缓存（24 GiB 容器默认上限 8 GiB、保留 8 GiB 裕度）+ 多任务预填充/准入并发保护 + `--recover-invariant-failures`。
- `desktop`：在 `balanced` 基础上开启 Muse ATEM `to=self` 工具间隔思考缝合（`--think-stitch tool-gap-spec`），面向单用户桌面 Coding Agent 交互零重算提速。
- `longctx`：`k8v4` KV + 128K 上下文 + 4 路并发，面向整仓长上下文分析。
- `exact`：`--nvfp4-w4a16` + `bf16` KV + `--draft-gemv-order` + 32K 上下文，用于贪心数值对齐与精度回归标定。
- 可选视觉多模态：设置 `ATLASINFER_VISION=1`（默认 `ATLASINFER_VISION_RESIDENCY=overlay` 从固定内存流式加载视觉塔，不额外挤占常驻显存）。

客户端使用 `http://127.0.0.1:18090/v1` 和模型 ID `muse-glimmer-1.5-30b-nvfp4`。关闭前台容器用 `docker stop -t 90 atlasinfer-muse-glimmer`。

## 启动 Qwen4-35B-A3B NVFP4

启动前按[Qwen4 部署说明](docs/qwen4-deployment.md)放好两个 v3 文件。

```bash
export ATLASINFER_MODEL_DIR="$HOME/models/qwen4-35b-a3b-ninfer"
./scripts/qwen4-35b.sh
```

启动脚本提供四个收敛配置（`ATLASINFER_PROFILE`）：

- `persistent`（默认）：脱离页环异步磁盘 KV 恢复（`--disk-kv-async`）+ PLE 并发自适应写限流 + 自适配主机缓存（24 GiB 容器默认上限 4 GiB）+ `rk8v4` + `quartet-cost-aware`，面向多路常驻服务。
- `desktop`：在 `persistent` 基础上开启 MTP 4-token 推测解码、8-gram 上下文草稿与工具间隔思考缝合（`--think-stitch tool-gap-spec`）。
- `memory`：仅保留自适配主机缓存与显存前缀树，不读写磁盘缓存。
- `fixed`：纯文本贪心解码复现模式（`--qwen4-fixed-rows` + FP32 循环状态快照）。

客户端使用 `http://127.0.0.1:18090/v1` 和模型 ID `qwen4-35b-a3b-nvfp4`。关闭前台容器用 `docker stop -t 90 atlasinfer-qwen4`。

## 分模型全长上下文 Coding Agent 预置典配（256K / 512K / 1M）与 AtlasFabric 导入

AtlasInfer 在 [`configs/atlasinfer/presets/`](configs/atlasinfer/presets/catalog.json) 为两款主力模型**各自独立**预置 4 档经 RTX 5090 D 32 GB 实机验收的长上下文 Coding Agent 典配（零短序列档位，全部 `0 Swap` + `64 GiB` 持久化 SSD，详见[分模型典配规范](docs/atlasinfer-model-presets-spec.md)）：

- **Meta Muse Glimmer 1.5 30B NVFP4**（全部 `nvfp4` VMM + `16 GiB` RAM + `64 GiB` SSD，支持 `--vision` 启用内置 50L ViT-G/14 `overlay` 多模态）：`swarm-256k-c16`（`256K×16`, `spec=none`, `8G` VMM）、**`workstation-512k-c6`（默认推荐，隐式因果掩码省 2.1 GiB VRAM + `Nvfp4G16 Quad` 验证融合，1,692 题精度认证）**、`workstation-512k-c8`（`512K×8`）、`monorepo-1m-c2`（`1M×2`, `prefill-chunk=2048`, `7.5G` VMM 双路全常驻，512K 解码 `100.2 tok/s`）。
- **Qwen4-35B-A3B NVFP4**（全部 `rk8v4` + `qsa-indexer-dtype=int8` + `64 GiB` SSD）：`swarm-256k-c12`（`256K×12`, `kv-resident=2048`, `8G` RAM）、`workstation-512k-c4`（`512K×4`, `16G` RAM）、**`workstation-512k-c6`（默认推荐，`8G` RAM）**、`monorepo-1m-c2`（`1M×2`, `16G` RAM）。

```bash
python3 scripts/atlasfabric.py preset list
python3 scripts/atlasfabric.py preset plan muse-glimmer-1.5-30b-nvfp4 --ram-gib 64
python3 scripts/atlasfabric.py preset validate
```

## 运维诊断、离线交付包、观测资产与发布门禁

```bash
# 上线前主机/GPU/Docker/磁盘配额/制品魔数一键体检（退出码: 0 通过, 2 告警, 1 阻断）
python3.11 scripts/atlasinfer-doctor.py --model both

# 一键导出自包含离线交付包（OCI tar + manifest.json + SHA256SUMS + verify-and-load.sh + 部署模板）
./scripts/export-offline-bundle.sh --out-dir dist/atlasinfer-0.2.28-offline-sm120a

# 采集严格脱敏的排障压缩包（零 Prompt、零令牌、零 GPU UUID、脱敏用户名）
python3.11 scripts/atlasinfer-support-bundle.py --admin-url http://127.0.0.1:18091 --container atlasinfer-muse-glimmer -o /tmp/atlasinfer-support.tar.gz

# 商业耐力烤机（混合 OpenAI+Anthropic + SSE 断链 + POST /v1/requests/:id/cancel + 在线 LRU 驱逐 + 泄漏断言）
python3.11 bench/atlas/soak_commercial.py --model-id muse-glimmer-1.5-30b-nvfp4 --container atlasinfer-muse-glimmer --duration-s 900

# 自动化发布门禁（架构守卫 + 离线契约 + 可选活体负向探测、烤机与 74 轮回归阈值）
python3.11 scripts/atlasinfer-release-gate.py --offline-only
```

### 运行期无锁热调优与零 Prompt 负载画像（RSI Phase 1）

管理端口（`127.0.0.1:18091`）内置 11 项无锁 Class A 运行期可调参数（调度批次、推测草稿上限、SpecStitch 热开关、工具环路守卫与存储写盘限速/PLE 退避阈值）与零 Prompt 匿名负载指纹，供外部调优器或运维脚本免重启热生效与闲时感知（所有写接口受 `ATLASINFER_ADMIN_TOKEN` 保护）：

```bash
# 查看当前热调优参数、基线、边界与生效代次（generation）
curl -fsS http://127.0.0.1:18091/admin/runtime-knobs

# 事务性热更新（任一越界或未知键整体拒绝返回 400，零重启实时生效）
curl -fsS -X PATCH http://127.0.0.1:18091/admin/runtime-knobs \
  -H "Content-Type: application/json" -H "Authorization: Bearer $ATLASINFER_ADMIN_TOKEN" \
  -d '{"changes":{"draft_tokens_cap":4,"think_stitch_enabled":true}}'

# 一键回滚全部热调优覆盖项到启动基线
curl -fsS -X POST http://127.0.0.1:18091/admin/runtime-knobs/reset \
  -H "Authorization: Bearer $ATLASINFER_ADMIN_TOKEN"

# 读取零 Prompt 负载分布指纹、实时空闲时长（idle_seconds）与瓶颈信号
curl -fsS http://127.0.0.1:18091/v1/rsi/workload-profile
```

### 闲时自优化编排器、NVMe 拐点标定、跨重启持久化与标准审批端口（RSI Phase 2 / 2.5）

启动轻量级宿主机守护进程后，容器管理端口 `:18091` 自动通过共享缓存目录中的 Unix Socket（`/cache/rsi/control.sock`，权限 `0600`）聚合全部标准 `/v1/rsi/*` 审批与控制 API（无需开放额外端口，支持 `--engine-config-file` / `--admin-token-file` 与 `--atlasfabric-root` 自动跟随换代令牌，真实请求进入 `:18090` 后通过 `/v1/rsi/preempt-watch` 在毫秒级中断试验并还原基线；已签收的 Class A 热参持久化至 `committed_knobs.json` 并在引擎重启后经 `POST /v1/rsi/reconcile` 或周期 tick 自动重放）：

```bash
# 独立部署：通过 0600 serve.conf 启动守护进程（零环境变量明文令牌）
./scripts/atlasinfer-rsi daemon \
  --engine-config-file "$HOME/.config/atlasinfer/serve.conf" \
  --state-dir "$HOME/.cache/atlasinfer/muse-glimmer-1.5/rsi"

# AtlasFabric 0.1.72+ 受管部署：只读跟随受管实例端口与换代 0600 令牌
./scripts/atlasinfer-rsi daemon \
  --atlasfabric-root "$HOME/.atlasfabric" --deployment-id atlasinfer-muse \
  --state-dir "$HOME/.cache/atlasinfer/muse-glimmer-1.5/rsi"

# 查看状态 / 策略 / 跨重启重放 / 手动触发单次二阶段寻优 / Class C NVMe 拐点标定
./scripts/atlasinfer-rsi status
./scripts/atlasinfer-rsi policy --engine-config-file "$HOME/.config/atlasinfer/serve.conf" \
  --set-json '{"autonomy_mode":"propose_and_approve","idle_window_start":"02:00","idle_window_end":"05:00"}'
./scripts/atlasinfer-rsi calibrate-nvme --engine-config-file "$HOME/.config/atlasinfer/serve.conf" --probe-mib 256
./scripts/atlasinfer-rsi trigger --engine-config-file "$HOME/.config/atlasinfer/serve.conf"
./scripts/atlasinfer-rsi reconcile --engine-config-file "$HOME/.config/atlasinfer/serve.conf"

# 审批提案（Class A 零重启热生效并持久化 + 24h 灰度自动回滚看门狗）、回滚与审计账本
./scripts/atlasinfer-rsi proposals --status pending
./scripts/atlasinfer-rsi approve <proposal_id> --engine-config-file "$HOME/.config/atlasinfer/serve.conf"
./scripts/atlasinfer-rsi rollback-proposal <proposal_id> --engine-config-file "$HOME/.config/atlasinfer/serve.conf"
./scripts/atlasinfer-rsi ledger
```

生产级常驻与观测资产位于 [deploy/systemd/](deploy/systemd/README.md)（用户级 systemd 服务模板）与 [deploy/observability/](deploy/observability/README.md)（11 条 Prometheus 告警规则 + 10 面板 Grafana Dashboard JSON）。当前认证硬件范围仅限 **单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，`sm_120a`，Linux x86_64）**；其他卡代际与多卡拓扑未经实机验证。

## 服务验收与接入 AtlasFabric

另开终端验收服务，`/readyz` 在加载期间返回 503。`scripts/atlasfabric.py` 默认自动检测 `/v1/models` 中的模型（也可通过 `--model` 显式指定）。

```bash
curl -fsS http://127.0.0.1:18090/readyz
python3.11 scripts/atlasfabric.py direct
curl -fsS http://127.0.0.1:18091/v1/status
```

已安装 AtlasFabric 的用户可在独立数据根将本机 AtlasInfer 设为外部默认上游（初始化只运行一次，已有目录会被拒绝；若 9200 已被占用，给启动命令加 `--port 19200`，给检查命令加 `--gateway-port 19200`）：

```bash
python3.11 scripts/atlasfabric.py init
atlasfabric start --root "$HOME/.atlasfabric-atlasinfer" --no-tray
python3.11 scripts/atlasfabric.py check
# 多工具混合双协议（OpenAI + Anthropic）并发与 SpecStitch 端到端闭环验收：
python3.11 bench/atlas/e2e_atlasfabric_multitool.py --root "$HOME/.atlasfabric-atlasinfer" --gateway-port 9200 --admin-port 18091
```

网关的客户端基址为 `http://127.0.0.1:9200/v1`，客户端凭据位于独立数据根的 `secrets/keys/local`。请勿分享、上传或记录该文件。两个端口均绑定回环地址，默认直连服务没有鉴权，仅用于可信单用户主机。

[架构体检与守护](docs/architecture-health-audit.md) · [512K 多任务并发压测分析](docs/concurrency-512k-analysis.md) · [Muse Glimmer 1.5 部署说明](docs/muse-glimmer-deployment.md) · [Muse Glimmer 1.5 验证结果](docs/muse-glimmer-validation.md) · [Qwen4 部署说明](docs/qwen4-deployment.md) · [Qwen4 验证结果](docs/qwen4-validation.md) · [上游归属](NOTICE) · [许可证](LICENSE)
