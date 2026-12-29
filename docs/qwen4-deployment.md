# Qwen4-35B 部署

## 交付方式

运行端使用 OCI 容器。驱动由主机提供，CUDA 用户态库和编译好的引擎随镜像交付。同一权重可以在不同引擎版本之间复用。运行端无须安装 PyTorch 或配置编译器。将来可以通过 pip 分发轻量 Python 客户端、制品检查和转换工具。已有 OpenAI 或 Anthropic 客户端可直接接 HTTP，AtlasFabric 用户继续沿用自己的启动器。

使用已构建镜像做离线交付时，在构建机执行以下命令，并通过可信渠道分别传递归档和校验值。归档不含模型。

```bash
docker save -o atlasinfer-0.2.14.tar atlasinfer:qwen4-35b-0.2.14-sm120a
sha256sum atlasinfer-0.2.14.tar > atlasinfer-0.2.14.tar.sha256
# 在目标机执行
sha256sum -c atlasinfer-0.2.14.tar.sha256
docker load -i atlasinfer-0.2.14.tar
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

首选 [Docker 启动脚本](../scripts/qwen4-35b.sh)。指定单卡编号 `ATLASINFER_GPU_ID`，可设置 `ATLASINFER_IMAGE` 为本机已加载的完整镜像 ID。通过 `ATLASINFER_DATA_PORT`、`ATLASINFER_ADMIN_PORT` 和 `ATLASINFER_CACHE_DIR` 更换端口和缓存目录。把脚本以普通用户运行，缓存与模型目录不得嵌套。缓存存放提示词和模型状态，切勿纳入 Git 或镜像。

也提供 [Compose 配置](../compose.yaml)。先构建镜像，再在启用 Compose 的主机运行以下命令。两种启动方式只能选一种。

```bash
export ATLASINFER_UID="$(id -u)" ATLASINFER_GID="$(id -g)"
export ATLASINFER_CACHE_DIR="$HOME/.cache/atlasinfer/qwen4-35b"
mkdir -p -m 700 "$ATLASINFER_CACHE_DIR"
docker compose up -d --no-build
```

[网关配置工具](../scripts/atlasfabric.py)针对 AtlasFabric 0.1.69。新建根目录时验证数据口就绪和目标模型，写入 profiles、bindings 和凭据引用。外部上游的两种基址都用回环地址，不附加 /v1，网关会补上协议路径。配置中的 cloud 是该版本对外部上游的分类，推理请求发到本机。网关检查先核对 /api/status 的根目录。脚本不会启动、接管或卸载现有网关。容器由 Docker 管理。

## 可选调度策略

下列参数可单独附在 `scripts/qwen4-35b.sh` 后。三项均默认关闭，保留原来按可用槽位准入、前缀匹配和同步限速写盘的行为。

| 参数 | 适用范围与成本 |
|---|---|
| `--prefix-recheck` | Flash-Next 系列的纯文本非草稿请求已部分命中时，在首次预填充前复查更长的可用显存前缀。新增一次查找。 |
| `--admission-batch 2` | Flash-Next 每轮至多新接收两个请求，取值 1 到 64。保持 FIFO，可能改变批形状、输出和尾延迟。 |
| `--disk-kv-async` | Linux ContextImageStore 需设置磁盘路径。最多一个后台驱逐写入任务，页仍计入锁页预算。逐块同步后释放已读页，完成后才发布文件。可能竞争 SSD 带宽，恢复和退出仍可能等待。 |

组合仅供显式对照，结果见[验证记录](qwen4-validation.md)。如出现抖动，关闭容器并去掉附加参数重启。
