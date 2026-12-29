#!/usr/bin/env bash
# Launch AtlasInfer container aligned with AtlasFabric / InferFabric security & isolation rules.
set -euo pipefail

# The argument-free entry point runs the qualified Qwen4 service in the foreground.
if (( $# == 0 )); then
  exec "$(dirname -- "$0")/qwen4-35b.sh"
fi

image="${ATLASINFER_IMAGE:-atlasinfer:qwen4-35b-0.2.14-sm120a}"
name="${ATLASINFER_CONTAINER_NAME:-atlasinfer-p0}"
gpu_id="${ATLASINFER_GPU_ID:-0}"
model_dir="${ATLASINFER_MODEL_DIR:-$HOME/models/qwen4-35b-a3b-ninfer}"
cache_dir="${ATLASINFER_CACHE_DIR:-$HOME/projects/AtlasInfer/runs/cache}"
data_port="${ATLASINFER_DATA_PORT:-18090}"
admin_port="${ATLASINFER_ADMIN_PORT:-18091}"
mem_limit="${ATLASINFER_CGROUP_MEM:-}"
detach=1

extra_docker_args=()
if [[ -n "$mem_limit" ]]; then
  extra_docker_args+=(--memory="$mem_limit" --memory-swap="$mem_limit")
fi
if [[ "${ATLASINFER_FOREGROUND:-0}" == "1" ]]; then
  detach=0
fi

mkdir -p "$cache_dir/ephemeral" "$cache_dir/persistent"

mode_args=(-d)
if (( ! detach )); then
  mode_args=()
fi

exec docker run "${mode_args[@]}" --rm \
  --name "$name" \
  --gpus "device=${gpu_id}" \
  --user "$(id -u):$(id -g)" \
  --ulimit memlock=-1:-1 \
  --shm-size=1g \
  --memory-swappiness=0 \
  --log-opt max-size=50m --log-opt max-file=3 \
  "${extra_docker_args[@]}" \
  -v "${model_dir}:/models:ro" \
  -v "${cache_dir}:/cache:rw" \
  -p "127.0.0.1:${data_port}:8080" \
  -p "127.0.0.1:${admin_port}:8081" \
  "$image" "$@"
