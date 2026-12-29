# AtlasInfer

AtlasInfer 0.2.16 用一张 NVIDIA GPU 为本机应用和 Coding Agent 提供 OpenAI Chat Completions 与 Anthropic Messages 接口。当前容器配置验证于 **Linux x86_64、RTX 5090 D 32 GB、Qwen4-35B-A3B NVFP4 文本推理**。默认每请求 32,768 tokens，最多 8 路并发，默认高精度旋转 8-bit KV（`rk8v4`）、代价感知多层调度（`quartet-cost-aware`）、Cgroup 自适配主机缓存（`--host-cache-mib auto`，24 GiB 容器上限 2 GiB）以及运行期存储 I/O 遥测。其他模型和硬件不在本次验收范围。Muse Glimmer 1.5 尚未适配。

版本策略固定在 **0.2.x**，后续只递增 patch 位。版本以 [ORIGIN.json](ORIGIN.json) 为准。

## 从源码启动

准备 Docker Engine、Buildx、NVIDIA Container Toolkit、兼容 CUDA 13.1 的驱动，以及支持直接读的本地 SSD。验证机使用驱动 615.71.09、Docker 29.1.3、Container Toolkit 1.20.1。保持 GPU 空闲，模型目录约 60 GiB，另留至少 64 GiB 缓存空间及镜像构建空间。容器的宿主内存上限为 24 GiB。首次构建需联网获取基础镜像和校验过的编译依赖。

```bash
git clone https://github.com/vincentlau2046/AtlasInfer.git
cd AtlasInfer
export ATLASINFER_MODEL_DIR="$HOME/models/qwen4-35b-a3b-ninfer"
./scripts/build-image.sh
./scripts/qwen4-35b.sh
```

启动前按[模型准备说明](docs/qwen4-deployment.md)放好两个 v3 文件。镜像标签为 `atlasinfer:qwen4-35b-0.2.16-sm120a`。模型只读挂载，缓存留在宿主机，启动脚本仅使用本地镜像。准备好两个构建缓存镜像后可用 `./scripts/build-image.sh --offline`。本版本未发布公共镜像或 pip 包。

另开终端验收服务，`/readyz` 在加载期间返回 503。Python 3.11 仅用于以下检查及配置工具。

```bash
cd AtlasInfer
curl -fsS http://127.0.0.1:18090/readyz
python3.11 scripts/atlasfabric.py direct
curl -fsS http://127.0.0.1:18091/v1/status
```

客户端使用 `http://127.0.0.1:18090/v1` 和模型 ID `qwen4-35b-a3b-nvfp4`。管理口 18091 只用于本机运维。两个端口均绑定回环地址，默认直连服务没有鉴权，仅用于可信单用户主机。用 `docker stop -t 90 atlasinfer-qwen4` 关闭前台容器，缓存会保留，按业务数据管理其访问权限。每个实例需要独立缓存和端口。

## 调度配置

启动脚本提供四个收敛配置（`ATLASINFER_PROFILE`），切换前先停止现有实例：

- `persistent`（默认）：跨重启持久化磁盘 KV 恢复 + 自适配主机缓存（24 GiB 容器默认解析为 2 GiB）+ `rk8v4` + `quartet-cost-aware`，面向多路常驻服务。
- `desktop`：在 `persistent` 基础上开启 MTP 4-token 推测解码、8-gram 上下文草稿与工具间隔思考缝合（`--think-stitch tool-gap-spec`），面向单用户低并发桌面 Coding Agent 交互提速。
- `memory`：仅保留自适配主机缓存与显存前缀树，不读写磁盘缓存，避免磁盘 I/O 竞争。
- `fixed`：纯文本贪心解码复现模式（`--qwen4-fixed-rows` + FP32 循环状态快照），隔离批形状漂移。

参见[适用范围和取舍](docs/qwen4-deployment.md)。

## 接入 AtlasFabric

已安装 AtlasFabric 的用户可在独立数据根将本机 AtlasInfer 设为外部默认上游。先让容器就绪，再运行以下命令。初始化只运行一次，已有目录会被拒绝。若 9200 已被占用，给启动命令加 `--port 19200`，给检查命令加 `--gateway-port 19200`。

```bash
python3.11 scripts/atlasfabric.py init
atlasfabric start --root "$HOME/.atlasfabric-atlasinfer" --no-tray
python3.11 scripts/atlasfabric.py check
```

网关的客户端基址为 `http://127.0.0.1:9200/v1`，客户端凭据位于独立数据根的 `secrets/keys/local`。请勿分享、上传或记录该文件。停用时执行 `atlasfabric stop --root "$HOME/.atlasfabric-atlasinfer"`，再单独停止容器。原 AtlasFabric 配置、云端路由和平台内置推荐都不变。

[部署与缓存选项](docs/qwen4-deployment.md) · [验证范围和结果](docs/qwen4-validation.md) · [上游归属](NOTICE) · [许可证](LICENSE)
