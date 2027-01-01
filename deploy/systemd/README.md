# AtlasInfer systemd 用户服务部署模板

面向单卡 NVIDIA Blackwell（RTX 5090 / RTX 5090 D 32 GB，Linux x86_64）本地常驻部署。服务模板直接调用 `scripts/muse-glimmer-1.5.sh` / `scripts/qwen4-35b.sh` 启动只读根容器（无需额外安装 `docker-compose-v2` 插件），并设置 `TimeoutStopSec=95`（配合 `docker stop -t 90` 确保停机前完整刷盘）。

## 安装与启用（以 Muse Glimmer 1.5 为例）

```bash
mkdir -p ~/.config/systemd/user ~/.config/atlasinfer
cp deploy/systemd/atlasinfer-muse-glimmer.service ~/.config/systemd/user/

# 1) 创建 0600 无明文环境变量秘钥文件（仅只读挂载为 --config，绝不进 docker inspect Config.Env 或 ps）
cat > ~/.config/atlasinfer/serve.conf <<'EOF'
admin-token = replace-with-64-hex-random-token
EOF
chmod 600 ~/.config/atlasinfer/serve.conf

# 2) 创建非敏感环境变量文件并引用上述 0600 配置文件
cat > ~/.config/atlasinfer/muse-glimmer.env <<'EOF'
ATLASINFER_UID=1000
ATLASINFER_GID=1000
ATLASINFER_MODEL_DIR=/path/to/models/muse-glimmer-1.5-nvfp4
ATLASINFER_CACHE_DIR=/path/to/cache/muse-glimmer-1.5
ATLASINFER_DISK_KV_GIB=32
ATLASINFER_SECRET_CONFIG=/path/to/.config/atlasinfer/serve.conf
EOF
chmod 600 ~/.config/atlasinfer/muse-glimmer.env

# 若仓库未放在 ~/AtlasInfer，请同步修改 service 文件中的 WorkingDirectory 与 compose 路径
systemctl --user daemon-reload
systemctl --user enable --now atlasinfer-muse-glimmer.service

# 启用用户级开机驻留（无交互登录时亦自动拉起）
sudo loginctl enable-linger "$USER"
```

## 常用运维命令

```bash
systemctl --user status atlasinfer-muse-glimmer.service
journalctl --user -u atlasinfer-muse-glimmer.service -f
curl -fsS http://127.0.0.1:18090/readyz
systemctl --user stop atlasinfer-muse-glimmer.service
```

> 切勿同时在单张 32 GB GPU 上启用 `atlasinfer-muse-glimmer.service` 与 `atlasinfer-qwen4.service`（两者各自占用约 26–31 GiB 显存）。

## 可选：启用 RSI 闲时自优化编排器（`atlasinfer-rsi.service`）

`deploy/systemd/atlasinfer-rsi.service` 运行轻量级宿主机 Python 守护进程，通过共享缓存目录中的 `control.sock`（权限 `0600`）自动接入容器管理面 `:18091/v1/rsi/*`，无需开放任何额外端口：

```bash
cp deploy/systemd/atlasinfer-rsi.service ~/.config/systemd/user/
cat > ~/.config/atlasinfer/rsi.env <<'EOF'
ATLASINFER_CACHE_DIR=/path/to/cache/muse-glimmer-1.5
# 模式 A：跟随独立部署的 0600 serve.conf（零环境变量明文令牌）
ATLASINFER_ENGINE_CONFIG_FILE=/path/to/.config/atlasinfer/serve.conf
# 模式 B：或直接只读跟随 AtlasFabric 0.1.72+ 受管根（自动感知重启换代后的新端口与 0600 令牌）
# ATLASINFER_ATLASFABRIC_ROOT=/path/to/.atlasfabric
# ATLASINFER_DEPLOYMENT_ID=atlasinfer-muse
EOF
chmod 600 ~/.config/atlasinfer/rsi.env
systemctl --user daemon-reload
systemctl --user enable --now atlasinfer-rsi.service
curl -fsS http://127.0.0.1:18091/v1/rsi/status
```
