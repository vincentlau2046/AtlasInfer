# AtlasInfer 架构体检、架构加固与架构守护报告（v0.2.18）

## 1. 架构体检（Health Audit）

在 `v0.2.17` 合并上游 `ninfer-all`（`e86a9ad4`）并引入 **Meta Muse Glimmer 1.5 30B NVFP4** 之后，我们对整个产品仓执行了系统性静态结构体检，覆盖模型族隔离、双调度核重复、模板硬编码、分叉技术债和存储 I/O 退化防线五个维度：

### 1.1 模块所有权与跨族隔离（健康）

| 模块 | 文件数 | 代码行数 | 职责边界 | 跨模型族依赖检查 |
|---|---:|---:|---|---|
| `src/models/muse_glimmer/` | 19 | 8,261 | Muse 1.5 权重/配置/CUDA 算子（SWA-2048、Global-NoPE、Paired INT8/K8V4）/ViT-G/14 视觉塔 | 仅依赖共享前端 `qwen3_5` 与共享草稿器 `dflash2`/`dspine`（**0** 处引用 `qwen4_exp` 或其他模型族） |
| `src/models/qwen4_exp/` | 44 | ~16,500 | Qwen4-35B-A3B MoE、40 GiB 磁盘直读 PLE、VRAM Prefix Tree | 仅依赖共享前端 `qwen3_5` 与 `dspine`（**0** 处引用 `muse_glimmer`） |
| `src/ops/` | 28 子目录 | — | 模型无关底层 CUDA 算子（NVFP4 线性层、KV 编解码、RoPE/RMSNorm、采样） | 无模型层反向依赖 |
| `src/runtime/engine/` | — | — | `SequenceCore<Instance>`（4,574 行）与 `Qwen4ExpCore`（5,019 行）+ 共享 `ContextImageStore`（2,153 行） | 需消除模板内模型硬编码与双核重复逻辑 |

### 1.2 体检发现的 4 项真实结构脆弱点

1. **模板调度核中的模型硬编码（中风险，已在 `v0.2.18` 消除）**
   - `v0.2.17` 的 `src/runtime/engine/sequence_core.cpp` 存在 **5 处** `if constexpr (std::is_same_v<Instance, MuseGlimmerInstance>)` 编译期特判（2 处 SpecStitch + 3 处 DFlash2 树草稿）以及 `MuseSpecStitchJob` / `muse_stitch_queue` 等模型命名耦合。随着未来接入更多模型族，泛型调度核会迅速退化为不可维护的分支集合。
2. **双调度核创新接入漂移（中风险，已在 `v0.2.18` 收敛）**
   - `SequenceCore`（驱动 Muse 1.5）与 `Qwen4ExpCore`（驱动 Qwen4-35B）各自复制了 Cgroup 主机缓存页下界计算与诊断告警逻辑，缺乏统一的扩展层目录，后续极易出现“改了 A 漏了 B”的漂移。
3. **写盘路径无回归护栏（高风险，已在 `v0.2.18` 固化守护）**
   - `v0.2.17` 实测期间曾因 `ContextImageStore::Writer::write_page()` 误保留每 4 MiB 块 `::fdatasync()` 导致 Qwen4-35B 吞吐暴跌 **-32.5%**（`187.81 -> 126.72 tok/s`）。此类性能杀手必须通过自动化静态门禁永久封堵。
4. **`qwen4_exp` 冻结分叉债（已量化建账，受控跟踪）**
   - 为确保 Qwen4-35B 在单卡 32 GB 上维持 `193+ tok/s` 与零回归，`src/models/qwen4_exp/executor.{h,cpp}` 及 `src/runtime/engine/qwen4_exp_core.cpp` 仍基于 `v0.2.16` 并通过最小适配接口对接新版 `src/ops/`（相对 `v0.2.16` 上游锚点的真实自研增量集中在 VRAM Prefix Tree、QSA Anchor 与 PLE 计时约 +1,640 行，且 `kv_page_allocator.h` 与 `qwen4_vram_prefix_tree.h` 已独立成头文件）。在无更高收益驱动前不盲目做高风险的 5,170 行手工 rebase，而通过守护脚本持续追踪其分叉规模不膨胀。

---

## 2. 架构加固（Hardening — v0.2.18 实施）

1. **建立模型无关 Atlas 扩展层 `src/runtime/engine/atlas/`**：
   - [specstitch_traits.h](../src/runtime/engine/atlas/specstitch_traits.h)：定义主模板 `atlas::SpecStitchTraits<Instance>`（默认 `kSupported = false`）与结构化能力概念 `atlas::kHasDraftTree<Executor>`。
   - [muse_glimmer_core.h](../src/runtime/engine/muse_glimmer_core.h)：由模型自身特化 `SpecStitchTraits<MuseGlimmerInstance>`（声明 `muse-atem-to-self` 方言清洗函数），所有权归位到模型侧。
   - [sequence_core.cpp](../src/runtime/engine/sequence_core.cpp)：**彻底移除全部 5 处 `std::is_same_v<Instance, MuseGlimmerInstance>` 与模型命名变量**，改为纯泛型 trait / concept 派发（`SpecStitchJob`、`specstitch_queue`、`step_specstitch`）。
2. **统一双调度核的主机缓存页下界顾问**：
   - [storage_cache_advisor.h](../src/runtime/engine/atlas/storage_cache_advisor.h)：提供 `atlas::publish_host_cache_advisory(...)`，由 `SequenceCore<Instance>` 与 `Qwen4ExpCore` 共同调用，保证双家族在 `/v1/status` 与诊断日志上的页下界行为严格一致。

---

## 3. 架构守护（Automated Guardrails）

新增自动化守卫工具 [scripts/check_architecture.py](../scripts/check_architecture.py) 及单元测试 [tests/atlas/test_architecture_guard.py](../tests/atlas/test_architecture_guard.py)，在每次构建与提交前执行 7 项硬性门禁：

| 门禁编号 | 守护目标 | 失败条件 |
|---|---|---|
| **G1** | 模型族跨目录隔离 | `muse_glimmer` 与 `qwen4_exp` 相互引用或引用非白名单模型族 |
| **G2** | `sequence_core.cpp` 零模型硬编码 | 出现 `is_same_v<Instance, MuseGlimmerInstance>` 或模型命名 SpecStitch 标识符 |
| **G3** | 双调度核 Atlas 扩展一致性 | 任一核心漏接 `atlas/storage_cache_advisor.h` 或 `options.tier_planner` |
| **G4** | 零逐块 `fdatasync` 退化防线 | `ContextImageStore::Writer::write_page()` 重新引入 `::fdatasync(` 或缺失 `sync_file_range` + `POSIX_FADV_DONTNEED` |
| **G5** | 单源版本与统一 OCI 标签一致 | `ORIGIN.json` 偏离 `0.2.x` 或 8 处启动脚本/Compose/文档/测试夹具标签失配 |
| **G6** | 零内部/论文信息泄漏 | 产品仓出现非产品目录或内部研究标识 |
| **G7** | 分叉技术债监控 | 持续汇报 `qwen4_exp` 相对 `upstream/master` 的冻结差异 |
