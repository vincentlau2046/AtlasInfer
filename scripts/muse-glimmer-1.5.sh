#!/usr/bin/env bash
# Foreground OCI launcher for Meta Muse Glimmer 1.5 30B NVFP4 on a single Blackwell GPU.
# Docker owns shutdown, with a grace period for flushing context images.
set -euo pipefail
image=${ATLASINFER_IMAGE:-atlasinfer:0.2.27-sm120a}
models=${ATLASINFER_MODEL_DIR:-$HOME/models/muse-glimmer-1.5-nvfp4}
cache=${ATLASINFER_CACHE_DIR:-$HOME/.cache/atlasinfer/muse-glimmer-1.5}
gpu=${ATLASINFER_GPU_ID:-0}
data=${ATLASINFER_DATA_PORT:-18090}
admin=${ATLASINFER_ADMIN_PORT:-18091}
tier_planner=${ATLASINFER_TIER_PLANNER:-quartet-cost-aware}
host_cache=${ATLASINFER_HOST_CACHE_MIB:-auto}
host_cache_max=${ATLASINFER_HOST_CACHE_MAX_MIB:-8192}
host_cache_reserve=${ATLASINFER_HOST_CACHE_RESERVE_MIB:-8192}
disk_kv_gib=${ATLASINFER_DISK_KV_GIB:-32}
disk_write_mib_s=${ATLASINFER_DISK_KV_WRITE_MIB_S:-0}
secret_config=${ATLASINFER_SECRET_CONFIG:-}
admin_token=${ATLASINFER_ADMIN_TOKEN:-}
model_file=${ATLASINFER_MODEL_FILE:-Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer}
model_id=${ATLASINFER_MODEL_ID:-muse-glimmer-1.5-30b-nvfp4}
vision=${ATLASINFER_VISION:-0}
vision_residency=${ATLASINFER_VISION_RESIDENCY:-overlay}

[[ $gpu =~ ^[0-9]+$ ]] || { echo "Select one numeric GPU ID" >&2; exit 2; }
[[ $disk_kv_gib =~ ^[1-9][0-9]*$ ]] || { echo "ATLASINFER_DISK_KV_GIB must be a positive integer (GiB)" >&2; exit 2; }
[[ $disk_write_mib_s =~ ^[0-9]+$ ]] || { echo "ATLASINFER_DISK_KV_WRITE_MIB_S must be a non-negative integer" >&2; exit 2; }
for port in "$data" "$admin"; do
  [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || { echo "Invalid port" >&2; exit 2; }
done
[[ $data != "$admin" ]] || { echo "Use distinct data and admin ports" >&2; exit 2; }
[[ -f "$models/$model_file" && -s "$models/$model_file" && -r "$models/$model_file" ]] ||
  { echo "Missing or unreadable artifact: $models/$model_file" >&2; exit 2; }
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
# Zero-plaintext secret passing: prefer a 0600 regular file mounted read-only as --config;
# when legacy ATLASINFER_ADMIN_TOKEN env var is set, materialize it into a 0600 ephemeral config
# file so neither `docker inspect Config.Env` nor host CLI args expose the plaintext token.
secret_mount_args=()
secret_cli_args=()
ephemeral_secret_conf=""
if [[ -n "$secret_config" ]]; then
  [[ ! -L "$secret_config" && -f "$secret_config" && -r "$secret_config" ]] ||
    { echo "ATLASINFER_SECRET_CONFIG must be a readable regular file (no symlinks): $secret_config" >&2; exit 2; }
  perm=$(stat -c '%a' "$secret_config" 2>/dev/null || stat -f '%Lp' "$secret_config" 2>/dev/null || echo "")
  if [[ -n "$perm" && $((8#$perm & 8#077)) -ne 0 ]]; then
    echo "ATLASINFER_SECRET_CONFIG must be private (mode 0600 or 0400), got $perm" >&2
    exit 2
  fi
  secret_dir=$(cd -- "$(dirname -- "$secret_config")" && pwd -P)
  secret_real="$secret_dir/$(basename -- "$secret_config")"
  secret_mount_args=(--mount "type=bind,src=$secret_real,dst=/run/atlasinfer/serve.conf,readonly")
  secret_cli_args=(--config /run/atlasinfer/serve.conf)
elif [[ -n "$admin_token" ]]; then
  if [[ "$admin_token" == *$'\n'* || "$admin_token" == *$'\r'* ]]; then
    echo "ATLASINFER_ADMIN_TOKEN must be single-line" >&2
    exit 2
  fi
  ephemeral_secret_conf="$cache/.atlasinfer-serve-secret.$$.conf"
  rm -f -- "$ephemeral_secret_conf"
  printf 'admin-token = %s\n' "$admin_token" > "$ephemeral_secret_conf"
  chmod 600 "$ephemeral_secret_conf"
  secret_mount_args=(--mount "type=bind,src=$ephemeral_secret_conf,dst=/run/atlasinfer/serve.conf,readonly")
  secret_cli_args=(--config /run/atlasinfer/serve.conf)
fi

vision_args=()
if [[ $vision == 1 ]]; then
  case "$vision_residency" in
    auto|resident|overlay|cpu) vision_args=(--vision --vision-residency "$vision_residency") ;;
    *) echo "ATLASINFER_VISION_RESIDENCY must be auto, resident, overlay or cpu" >&2; exit 2 ;;
  esac
elif [[ $vision != 0 ]]; then
  echo "ATLASINFER_VISION must be 0 or 1" >&2
  exit 2
fi

# Four local precision-throughput profiles for 32 GB RTX 5090 / 5090 D:
#   balanced (default): NVFP4 W4A4 + INT8 KV + DFlash2-7 + 8-gram + persistent disk KV
#   desktop:            balanced + Muse ATEM to=self Tool-Gap SpecStitch for low-concurrency coding
#   longctx:            NVFP4 W4A4 + k8v4 KV + 128K context (4 concurrent slots)
#   exact:              NVFP4 W4A16 + BF16 KV + --draft-gemv-order (deterministic parity)
profile=${ATLASINFER_PROFILE:-balanced}
case "$profile" in
  balanced)
    kv_dtype=${ATLASINFER_KV_DTYPE:-int8}
    profile_args=(--profile balanced --kv-dtype "$kv_dtype" --spec dflash2 --draft-tokens 7 --lookup-ngram 8
                  --max-context 65536 --max-concurrency 8
                  "${host_cache_args[@]}" --disk-kv-path /cache/spill --disk-kv-gib "$disk_kv_gib"
                  --disk-kv-restore --disk-kv-async ${disk_rate_args[@]+"${disk_rate_args[@]}"})
    ;;
  desktop)
    kv_dtype=${ATLASINFER_KV_DTYPE:-int8}
    profile_args=(--profile desktop --kv-dtype "$kv_dtype" --spec dflash2 --draft-tokens 7 --lookup-ngram 8
                  --think-stitch tool-gap-spec --max-context 65536 --max-concurrency 8
                  "${host_cache_args[@]}" --disk-kv-path /cache/spill --disk-kv-gib "$disk_kv_gib"
                  --disk-kv-restore --disk-kv-async ${disk_rate_args[@]+"${disk_rate_args[@]}"})
    ;;
  longctx)
    kv_dtype=${ATLASINFER_KV_DTYPE:-k8v4}
    profile_args=(--profile longctx --kv-dtype "$kv_dtype" --spec dflash2 --draft-tokens 7 --lookup-ngram 8
                  --max-context 131072 --max-concurrency 4
                  "${host_cache_args[@]}" --disk-kv-path /cache/spill --disk-kv-gib "$disk_kv_gib"
                  --disk-kv-restore --disk-kv-async ${disk_rate_args[@]+"${disk_rate_args[@]}"})
    ;;
  exact)
    kv_dtype=${ATLASINFER_KV_DTYPE:-bf16}
    profile_args=(--profile exact --nvfp4-w4a16 --kv-dtype "$kv_dtype" --spec dflash2 --draft-tokens 7
                  --draft-gemv-order --max-context 32768 --max-concurrency 1
                  "${host_cache_args[@]}")
    ;;
  *)
    echo "ATLASINFER_PROFILE must be balanced, desktop, longctx or exact" >&2
    exit 2
    ;;
esac

docker_cmd=(
  docker run --rm --pull=never --stop-timeout 90
  --read-only --tmpfs /tmp:rw,nosuid,nodev,size=256m --cap-drop=ALL
  --name "${ATLASINFER_CONTAINER_NAME:-atlasinfer-muse-glimmer}"
  --user "$(id -u):$(id -g)" --gpus "device=$gpu" --ulimit memlock=-1:-1
  --shm-size=1g --memory=24g --memory-swap=24g
  --mount "type=bind,src=$models,dst=/models,readonly"
  --mount "type=bind,src=$cache,dst=/cache"
  ${secret_mount_args[@]+"${secret_mount_args[@]}"}
  -p "127.0.0.1:$data:8080" -p "127.0.0.1:$admin:8081"
  "$image" atlasinfer-serve "/models/$model_file"
  --model-id "$model_id"
  --host-weight-policy evict
  --tier-planner "$tier_planner"
  --recover-invariant-failures
  ${secret_cli_args[@]+"${secret_cli_args[@]}"}
  ${vision_args[@]+"${vision_args[@]}"} "${profile_args[@]}" "$@"
)

if [[ -n "$ephemeral_secret_conf" ]]; then
  trap 'rm -f -- "$ephemeral_secret_conf"' EXIT INT TERM
  "${docker_cmd[@]}"
  exit $?
fi
exec "${docker_cmd[@]}"
