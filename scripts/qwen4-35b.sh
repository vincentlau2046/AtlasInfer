#!/usr/bin/env bash
# Foreground OCI launcher. Docker owns shutdown, with a grace period for flushing images.
set -euo pipefail
image=${ATLASINFER_IMAGE:-atlasinfer:0.2.25-sm120a}
models=${ATLASINFER_MODEL_DIR:-$HOME/models/qwen4-35b-a3b-ninfer}
cache=${ATLASINFER_CACHE_DIR:-$HOME/.cache/atlasinfer/qwen4-35b}
gpu=${ATLASINFER_GPU_ID:-0}
data=${ATLASINFER_DATA_PORT:-18090}
admin=${ATLASINFER_ADMIN_PORT:-18091}
kv_dtype=${ATLASINFER_KV_DTYPE:-rk8v4}
tier_planner=${ATLASINFER_TIER_PLANNER:-quartet-cost-aware}
host_cache=${ATLASINFER_HOST_CACHE_MIB:-auto}
host_cache_max=${ATLASINFER_HOST_CACHE_MAX_MIB:-4096}
host_cache_reserve=${ATLASINFER_HOST_CACHE_RESERVE_MIB:-6144}
disk_kv_gib=${ATLASINFER_DISK_KV_GIB:-32}
disk_write_mib_s=${ATLASINFER_DISK_KV_WRITE_MIB_S:-0}
admin_token=${ATLASINFER_ADMIN_TOKEN:-}
model=qwen4-35b-a3b-nvfp4.ninfer
table=Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer

[[ $gpu =~ ^[0-9]+$ ]] || { echo "Select one numeric GPU ID" >&2; exit 2; }
[[ $disk_kv_gib =~ ^[1-9][0-9]*$ ]] || { echo "ATLASINFER_DISK_KV_GIB must be a positive integer (GiB)" >&2; exit 2; }
[[ $disk_write_mib_s =~ ^[0-9]+$ ]] || { echo "ATLASINFER_DISK_KV_WRITE_MIB_S must be a non-negative integer" >&2; exit 2; }
for port in "$data" "$admin"; do
  [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || { echo "Invalid port" >&2; exit 2; }
done
[[ $data != "$admin" ]] || { echo "Use distinct data and admin ports" >&2; exit 2; }
for file in "$model" "$table"; do
  [[ -f "$models/$file" && -s "$models/$file" && -r "$models/$file" ]] ||
    { echo "Missing or unreadable artifact: $models/$file" >&2; exit 2; }
done
docker image inspect "$image" >/dev/null || { echo "Build first with scripts/build-image.sh" >&2; exit 2; }
umask 077
mkdir -p -- "$cache"
models=$(cd -- "$models" && pwd -P)
cache=$(cd -- "$cache" && pwd -P)
[[ -w $cache && $cache != / && $models != / && $cache/ != "$models/"* && $models/ != "$cache/"* ]] ||
  { echo "Provide a separate writable cache directory" >&2; exit 2; }
if [[ $host_cache == auto ]]; then
  host_cache_args=(--host-cache-mib auto --host-cache-max-mib "$host_cache_max" --host-cache-reserve-mib "$host_cache_reserve")
elif [[ $host_cache =~ ^[1-9][0-9]*$ ]]; then
  host_cache_args=(--host-cache-mib "$host_cache")
else
  echo "ATLASINFER_HOST_CACHE_MIB must be auto or a positive integer (MiB)" >&2
  exit 2
fi
disk_rate_args=()
if (( disk_write_mib_s > 0 )); then
  disk_rate_args=(--disk-kv-write-mib-s "$disk_write_mib_s")
fi
admin_token_args=()
if [[ -n "$admin_token" ]]; then
  admin_token_args=(--admin-token "$admin_token")
fi
# Keep the persistent and desktop profiles explicit. memory/fixed never read old spill files.
case "${ATLASINFER_PROFILE:-persistent}" in
  persistent) tier=(--spec none "${host_cache_args[@]}" --disk-kv-path /cache/spill --disk-kv-gib "$disk_kv_gib" --disk-kv-restore --disk-kv-async ${disk_rate_args[@]+"${disk_rate_args[@]}"}) ;;
  desktop) tier=(--spec mtp --draft-tokens 4 --lookup-ngram 8 --think-stitch tool-gap-spec "${host_cache_args[@]}" --disk-kv-path /cache/spill --disk-kv-gib "$disk_kv_gib" --disk-kv-restore --disk-kv-async ${disk_rate_args[@]+"${disk_rate_args[@]}"}) ;;
  memory) tier=(--spec none "${host_cache_args[@]}") ;;
  fixed) tier=(--spec none --qwen4-fixed-rows --resting-state-codec fp32 --decode-rounds-per-prefill 32) ;;
  *) echo "ATLASINFER_PROFILE must be persistent, desktop, memory or fixed" >&2; exit 2 ;;
esac
exec docker run --rm --pull=never --stop-timeout 90 \
  --read-only --tmpfs /tmp:rw,nosuid,nodev,size=256m --cap-drop=ALL \
  --name "${ATLASINFER_CONTAINER_NAME:-atlasinfer-qwen4}" \
  --user "$(id -u):$(id -g)" --gpus "device=$gpu" --ulimit memlock=-1:-1 \
  --shm-size=1g --memory=24g --memory-swap=24g \
  --mount "type=bind,src=$models,dst=/models,readonly" \
  --mount "type=bind,src=$cache,dst=/cache" \
  -p "127.0.0.1:$data:8080" -p "127.0.0.1:$admin:8081" \
  "$image" atlasinfer-serve "/models/$model" --ngram-table "/models/$table" \
  --ngram-residency disk --ngram-io direct --host-weight-policy evict \
  --kv-dtype "$kv_dtype" --tier-planner "$tier_planner" \
  --max-context 32768 --max-concurrency 8 \
  ${admin_token_args[@]+"${admin_token_args[@]}"} "${tier[@]}" "$@"
