#!/usr/bin/env bash
# Multi-stage BuildKit builder for AtlasInfer slim sm_120a OCI image and Gate-0 unit tests.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

tag="atlasinfer:0.2.23-sm120a"
archs="120a"
offline=0
run_unit_tests=0
unit_targets="atlas_host_weight_evictor_test"
jobs=""
origin_version="$(python3 -c 'import json; print(json.load(open("ORIGIN.json"))["version"])' 2>/dev/null || echo "0.2.23")"
git_build_id="$(git rev-parse --short=9 HEAD 2>/dev/null || echo "local")"
if [[ -n "$(git status --porcelain -- src include apps cmake third_party CMakeLists.txt 2>/dev/null || true)" ]]; then
  git_build_id="${git_build_id}-dirty"
fi
ninfer_version="${NINFER_VERSION:-$origin_version}"
ninfer_build_id="${NINFER_BUILD_ID:-$git_build_id}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag|-t) tag="$2"; shift 2 ;;
    --archs) archs="$2"; shift 2 ;;
    --offline) offline=1; shift ;;
    --run-unit-tests) run_unit_tests=1; shift ;;
    --unit-targets) unit_targets="$2"; shift 2 ;;
    --jobs|-j) jobs="$2"; shift 2 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

mkdir -p third_party/media-sources

if command -v python3 >/dev/null 2>&1 && [[ -f scripts/check_architecture.py ]]; then
  python3 scripts/check_architecture.py
fi

build_cmd=(docker buildx build --load)
if ! docker buildx version >/dev/null 2>&1; then
  if [[ -x "$PWD/.local/docker-cli-plugins/docker-buildx" ]]; then
    build_cmd=("$PWD/.local/docker-cli-plugins/docker-buildx" build --load)
  else
    printf 'docker buildx not found system-wide or in .local/docker-cli-plugins/docker-buildx\n' >&2
    exit 1
  fi
fi

toolchain_cache_img="atlasinfer-cache-toolchain:local"
runtime_os_cache_img="atlasinfer-cache-runtime-os:local"

net_args=()
base_args=()
if (( offline )); then
  if ! docker image inspect "$toolchain_cache_img" >/dev/null 2>&1 || ! docker image inspect "$runtime_os_cache_img" >/dev/null 2>&1; then
    printf 'Offline base cache images missing (%s, %s). Run a standard build once first.\n' \
      "$toolchain_cache_img" "$runtime_os_cache_img" >&2
    exit 1
  fi
  net_args=(--network=none --pull=false)
  base_args=(
    --build-arg "TOOLCHAIN_BASE=$toolchain_cache_img"
    --build-arg "RUNTIME_OS_BASE=$runtime_os_cache_img"
  )
else
  DOCKER_BUILDKIT=1 "${build_cmd[@]}" --target toolchain -t "$toolchain_cache_img" .
  DOCKER_BUILDKIT=1 "${build_cmd[@]}" --target runtime-os -t "$runtime_os_cache_img" .
fi

if (( run_unit_tests )); then
  DOCKER_BUILDKIT=1 "${build_cmd[@]}" \
    "${net_args[@]}" \
    "${base_args[@]}" \
    --target unit-test \
    --build-arg ARCHS="$archs" \
    --build-arg UNIT_TEST_TARGETS="$unit_targets" \
    --build-arg JOBS="$jobs" \
    --build-arg NINFER_VERSION="$ninfer_version" \
    --build-arg NINFER_BUILD_ID="$ninfer_build_id" \
    -t "${tag}-ut" .
  exit 0
fi

DOCKER_BUILDKIT=1 "${build_cmd[@]}" \
  "${net_args[@]}" \
  "${base_args[@]}" \
  --target runtime \
  --build-arg ARCHS="$archs" \
  --build-arg JOBS="$jobs" \
  --build-arg NINFER_VERSION="$ninfer_version" \
  --build-arg NINFER_BUILD_ID="$ninfer_build_id" \
  -t "$tag" .
