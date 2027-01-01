#!/usr/bin/env bash
# AtlasInfer container entrypoint.
# Selects the architecture directory matching visible GPUs (defaulting to sm120a on RTX 5090 / 5090 D),
# enforces safe bind addresses across Docker bridge vs host networking, and dispatches atlasinfer* / ninfer*.
set -euo pipefail

home=/opt/atlasinfer
if [[ "${ATLASINFER_NETWORK_MODE:-bridge}" == "host" ]]; then
  : "${NINFER_HOST:=127.0.0.1}" "${NINFER_PORT:=18090}"
  : "${ATLASINFER_ADMIN_HOST:=127.0.0.1}" "${ATLASINFER_ADMIN_PORT:=18091}"
else
  : "${NINFER_HOST:=0.0.0.0}" "${NINFER_PORT:=8080}"
  : "${ATLASINFER_ADMIN_HOST:=0.0.0.0}" "${ATLASINFER_ADMIN_PORT:=8081}"
fi

build_of() {
  case "${1// /}" in
    6.0|6.1) printf 'sm61' ;;
    7.0) printf 'sm70' ;;
    7.5) printf 'sm75' ;;
    8.0|8.6|8.7|8.9) printf 'sm86' ;;
    12.0) printf 'sm120a' ;;
  esac
}

is_meta_flag_only() {
  for arg in "$@"; do
    case "$arg" in
      --version|-V|--help|-h|--list) return 0 ;;
    esac
  done
  return 1
}

select_arch() {
  if [[ -n "${ATLASINFER_IMAGE_ARCH:-}" ]]; then
    printf '%s' "$ATLASINFER_IMAGE_ARCH"
    return
  fi
  if [[ -n "${NINFER_IMAGE_ARCH:-}" ]]; then
    printf '%s' "$NINFER_IMAGE_ARCH"
    return
  fi
  local capabilities
  if ! capabilities="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)" ||
     [[ -z "$capabilities" ]]; then
    if is_meta_flag_only "$@" && [[ -d "$home/sm120a" ]]; then
      printf 'sm120a'
      return
    fi
    printf 'No GPU visible in the container. Start it with --gpus device=0 (docker run) and NVIDIA Container Toolkit.\n' >&2
    exit 1
  fi
  local builds=() capability build
  while read -r capability; do
    [[ -n "$capability" ]] || continue
    build="$(build_of "$capability")"
    if [[ -z "$build" ]]; then
      printf 'Unsupported GPU compute capability %s (expected 12.0 Blackwell sm120a).\n' "$capability" >&2
      exit 1
    fi
    builds+=("$build")
  done <<<"$capabilities"
  local unique
  unique="$(printf '%s\n' "${builds[@]}" | sort -u)"
  if [[ -x "$home/multi/atlasinfer-serve" && ( "$(wc -l <<<"$unique")" -gt 1 || ! -d "$home/${builds[0]}" ) ]]; then
    printf 'multi'
  elif [[ "$(wc -l <<<"$unique")" -gt 1 ]]; then
    for build in sm61 sm70 sm75 sm86 sm120a; do
      grep -qxF "$build" <<<"$unique" && break
    done
    printf '%s' "$build"
  else
    printf '%s' "${builds[0]}"
  fi
}

command="${1:-atlasinfer-serve}"
(( $# )) && shift

case "$command" in
  download)
    exec "$home/download-model.sh" "$@" ;;
  kernel-audit)
    cat "$home"/kernel_audit_*.txt
    exit 0 ;;
esac

arch="$(select_arch "$@")"
bin="$home/$arch"
[[ -x "$bin/atlasinfer-serve" ]] || { printf 'This image has no %s build.\n' "$arch" >&2; exit 1; }
export PATH="$bin:$PATH"

is_router_mode() {
  for arg in "$@"; do
    case "$arg" in
      --models-dir|--models-preset) return 0 ;;
    esac
  done
  return 1
}

emit_serve_config() {
  local emit_profile="${1:-1}"
  printf 'host = %s\nport = %s\nadmin-host = %s\nadmin-port = %s\n' \
    "$NINFER_HOST" "$NINFER_PORT" "$ATLASINFER_ADMIN_HOST" "$ATLASINFER_ADMIN_PORT"
  if [[ "$emit_profile" == "1" ]]; then
    local prof="${ATLASINFER_PROFILE:-auto}"
    if [[ "$prof" == *$'\n'* || "$prof" == *$'\r'* ]]; then
      printf 'ATLASINFER_PROFILE must be single-line.\n' >&2
      exit 2
    fi
    printf 'profile = %s\n' "$prof"
  fi
  if [[ -n "${ATLASINFER_ADMIN_TOKEN:-}" ]]; then
    if [[ "$ATLASINFER_ADMIN_TOKEN" == *$'\n'* || "$ATLASINFER_ADMIN_TOKEN" == *$'\r'* ]]; then
      printf 'ATLASINFER_ADMIN_TOKEN must be single-line.\n' >&2
      exit 2
    fi
    printf 'atlasinfer-entrypoint: notice: ATLASINFER_ADMIN_TOKEN env var is deprecated; prefer a 0600 read-only --config file.\n' >&2
    printf 'admin-token = %s\n' "$ATLASINFER_ADMIN_TOKEN"
  fi
  if [[ -n "${ATLASINFER_API_KEY:-}" ]]; then
    if [[ "$ATLASINFER_API_KEY" == *$'\n'* || "$ATLASINFER_API_KEY" == *$'\r'* ]]; then
      printf 'ATLASINFER_API_KEY must be single-line.\n' >&2
      exit 2
    fi
    printf 'atlasinfer-entrypoint: notice: ATLASINFER_API_KEY env var is deprecated; prefer a 0600 read-only --config file.\n' >&2
    printf 'api-key = %s\n' "$ATLASINFER_API_KEY"
  fi
}

secret_config_args=()
if [[ -n "${ATLASINFER_SECRET_CONFIG:-}" ]]; then
  if [[ -L "$ATLASINFER_SECRET_CONFIG" || ! -f "$ATLASINFER_SECRET_CONFIG" || ! -r "$ATLASINFER_SECRET_CONFIG" ]]; then
    printf 'ATLASINFER_SECRET_CONFIG must be a readable regular file (no symlinks): %s\n' "$ATLASINFER_SECRET_CONFIG" >&2
    exit 2
  fi
  secret_config_args=(--config "$ATLASINFER_SECRET_CONFIG")
fi

case "$command" in
  run)
    model="${1:-qwen4-35b-a3b}"
    graft_dir="${NINFER_GRAFT_DIR:-/grafts/$model}"
    exec env NINFER_SERVER="$bin/atlasinfer-serve" NINFER_GRAFT_DIR="$graft_dir" \
      "$home/run.sh" "$model" "${@:2}" ;;
  atlasinfer|ninfer)
    exec "$bin/atlasinfer" "$@" ;;
  atlasinfer-serve|ninfer-serve|serve)
    if is_meta_flag_only "$@"; then
      exec "$bin/atlasinfer-serve" "$@"
    fi
    emit_profile=1
    if is_router_mode "$@"; then
      emit_profile=0
    fi
    if [[ $# -gt 0 && "$1" != -* ]]; then
      exec "$bin/atlasinfer-serve" "$1" --config <(emit_serve_config "$emit_profile") \
        ${secret_config_args[@]+"${secret_config_args[@]}"} "${@:2}"
    fi
    exec "$bin/atlasinfer-serve" --config <(emit_serve_config "$emit_profile") \
      ${secret_config_args[@]+"${secret_config_args[@]}"} "$@" ;;
  atlasinfer-perplexity|ninfer-perplexity|perplexity)
    exec "$bin/atlasinfer-perplexity" "$@" ;;
  atlasinfer-calibrate|ninfer-calibrate|calibrate)
    exec "$bin/atlasinfer-calibrate" "$@" ;;
  atlasinfer-ngram-profile|ninfer-ngram-profile|ngram-profile)
    exec "$bin/atlasinfer-ngram-profile" "$@" ;;
  *)
    exec "$command" "$@" ;;
esac
