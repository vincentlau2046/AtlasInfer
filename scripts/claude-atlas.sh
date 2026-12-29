#!/usr/bin/env bash
# Zero-config-pollution wrapper to launch Claude Code against a local or tunneled AtlasInfer server.
# Does NOT modify ~/.claude/, ~/.zshrc, or ~/.ssh/config.
set -euo pipefail

ATLAS_URL="${ATLASINFER_URL:-http://127.0.0.1:18090}"
ATLAS_MODEL="${ATLASINFER_MODEL:-qwen4-35b-a3b-nvfp4}"
ATLAS_API_KEY="${ATLASINFER_API_KEY:-atlas-local}"
ISOLATED_CONFIG="${ATLASINFER_CLAUDE_ISOLATED:-1}"

if [[ "$ISOLATED_CONFIG" == "1" ]]; then
  tmp_cfg="$(mktemp -d "${TMPDIR:-/tmp}/claude-atlas.XXXXXX")"
  trap 'rm -rf "$tmp_cfg"' EXIT
  export CLAUDE_CONFIG_DIR="$tmp_cfg"
fi

env \
  ANTHROPIC_BASE_URL="$ATLAS_URL" \
  ANTHROPIC_API_KEY="$ATLAS_API_KEY" \
  ANTHROPIC_MODEL="$ATLAS_MODEL" \
  claude --model "$ATLAS_MODEL" "$@"
