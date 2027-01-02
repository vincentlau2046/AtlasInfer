#!/usr/bin/env bash
# Export a self-contained, SHA-256 verified offline delivery bundle for air-gapped Linux sm_120a hosts.
# Contains the OCI image tarball, manifest.json, SHA256SUMS, compose/systemd/observability assets,
# operational scripts, and verify-and-load.sh. Never includes model weights or secrets.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
VERSION="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["version"])' "$REPO_ROOT/ORIGIN.json")"
IMAGE="${ATLASINFER_IMAGE:-atlasinfer:${VERSION}-sm120a}"
OUT_DIR=""
TAR_OUT=""

usage() {
  cat <<'EOF'
Usage: scripts/export-offline-bundle.sh --out-dir DIR [--image TAG] [--archive FILE.tar.gz]

Exports a self-contained offline deployment bundle containing:
  - atlasinfer-<version>-sm120a.tar (OCI image saved via docker save)
  - manifest.json (version, commit, OCI digest, tar sha256, supported hardware boundary)
  - SHA256SUMS (all files in the bundle)
  - verify-and-load.sh (verifies SHA256SUMS, loads OCI image, checks digest, optional doctor run)
  - scripts/, compose.yaml, compose.muse-glimmer.yaml, deploy/, ORIGIN.json, NOTICE, LICENSE
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir|-o) OUT_DIR="$2"; shift 2 ;;
    --image|-i) IMAGE="$2"; shift 2 ;;
    --archive|-a) TAR_OUT="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$REPO_ROOT/dist/atlasinfer-${VERSION}-offline-sm120a"
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  printf 'Local OCI image not found: %s (build first with ./scripts/build-image.sh)\n' "$IMAGE" >&2
  exit 1
fi

OCI_ID="$(docker image inspect --format '{{.Id}}' "$IMAGE")"
GIT_SHA="${ATLASINFER_GIT_SHA:-$(git -C "$REPO_ROOT" rev-parse --short=9 HEAD 2>/dev/null || true)}"
if [[ -z "$GIT_SHA" ]]; then
  ver_line="$(docker run --rm --gpus device=0 "$IMAGE" atlasinfer-serve --version 2>/dev/null || true)"
  GIT_SHA="$(python3 -c 'import re,sys; m=re.search(r"\+([0-9a-f]{7,12}(?:-dirty)?)", sys.argv[1]); print(m.group(1) if m else "unknown")' "$ver_line")"
fi
TAR_NAME="atlasinfer-${VERSION}-sm120a.tar"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/scripts"

printf '[bundle] Exporting OCI image %s (%s)...\n' "$IMAGE" "$OCI_ID"
docker save -o "$OUT_DIR/$TAR_NAME" "$IMAGE"

for f in ORIGIN.json NOTICE LICENSE compose.yaml compose.muse-glimmer.yaml; do
  cp -a "$REPO_ROOT/$f" "$OUT_DIR/$f"
done
for s in muse-glimmer-1.5.sh qwen4-35b.sh atlasinfer-doctor.py atlasinfer-support-bundle.py atlasfabric.py atlasinfer-release-gate.py atlasinfer-rsi; do
  if [[ -f "$REPO_ROOT/scripts/$s" ]]; then
    cp -a "$REPO_ROOT/scripts/$s" "$OUT_DIR/scripts/$s"
  fi
done
if [[ -d "$REPO_ROOT/tools/atlas/rsi" ]]; then
  mkdir -p "$OUT_DIR/tools/atlas/rsi"
  cp -a "$REPO_ROOT/tools/atlas/__init__.py" "$OUT_DIR/tools/atlas/__init__.py" 2>/dev/null || true
  cp -a "$REPO_ROOT/tools/__init__.py" "$OUT_DIR/tools/__init__.py" 2>/dev/null || true
  cp -a "$REPO_ROOT/tools/atlas/rsi/"*.py "$OUT_DIR/tools/atlas/rsi/"
fi
if [[ -f "$REPO_ROOT/tools/atlas/presets.py" ]]; then
  mkdir -p "$OUT_DIR/tools/atlas"
  cp -a "$REPO_ROOT/tools/__init__.py" "$OUT_DIR/tools/__init__.py" 2>/dev/null || true
  cp -a "$REPO_ROOT/tools/atlas/__init__.py" "$OUT_DIR/tools/atlas/__init__.py" 2>/dev/null || true
  cp -a "$REPO_ROOT/tools/atlas/presets.py" "$OUT_DIR/tools/atlas/presets.py"
fi
if [[ -d "$REPO_ROOT/configs/atlasinfer/presets" ]]; then
  mkdir -p "$OUT_DIR/configs/atlasinfer"
  cp -a "$REPO_ROOT/configs/atlasinfer/presets" "$OUT_DIR/configs/atlasinfer/presets"
fi
if [[ -d "$REPO_ROOT/deploy" ]]; then
  cp -a "$REPO_ROOT/deploy" "$OUT_DIR/deploy"
fi

cat > "$OUT_DIR/verify-and-load.sh" <<'EOF'
#!/usr/bin/env bash
# Offline receiver verification & OCI image loader for AtlasInfer delivery bundle.
set -euo pipefail

BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
RUN_DOCTOR=0
DOCTOR_MODEL="both"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-doctor) RUN_DOCTOR=1; shift ;;
    --model) DOCTOR_MODEL="$2"; shift 2 ;;
    --help|-h)
      echo "Usage: ./verify-and-load.sh [--run-doctor] [--model muse|qwen4|both]"
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

cd "$BUNDLE_DIR"
echo "[1/3] Verifying SHA256SUMS..."
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi

read -r EXPECTED_TAG EXPECTED_ID TAR_FILE <<<"$(python3 -c '
import json
m = json.load(open("manifest.json"))
print(m["image_tag"], m["oci_image_id"], m["tar_file"])
')"

echo "[2/3] Loading OCI image $TAR_FILE..."
docker load -i "$TAR_FILE"

LOADED_ID="$(docker image inspect --format '{{.Id}}' "$EXPECTED_TAG")"
if [[ "$LOADED_ID" != "$EXPECTED_ID" ]]; then
  echo "ERROR: Loaded image ID mismatch: got $LOADED_ID, expected $EXPECTED_ID" >&2
  exit 1
fi
echo "[3/3] Verified OCI digest: $EXPECTED_TAG -> $LOADED_ID"

if (( RUN_DOCTOR )); then
  echo "[doctor] Running host preflight check (--model $DOCTOR_MODEL)..."
  set +e
  python3 "$BUNDLE_DIR/scripts/atlasinfer-doctor.py" --model "$DOCTOR_MODEL" --image "$EXPECTED_TAG"
  rc=$?
  set -e
  if (( rc == 1 )); then
    echo "ERROR: atlasinfer-doctor reported blocking failures (rc=1)" >&2
    exit 1
  fi
fi

echo "OK: AtlasInfer offline bundle verified and loaded."
EOF
chmod 0755 "$OUT_DIR/verify-and-load.sh"

python3 - "$OUT_DIR" "$VERSION" "$GIT_SHA" "$IMAGE" "$OCI_ID" "$TAR_NAME" <<'PY'
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
version, git_sha, image, oci_id, tar_name = sys.argv[2:7]
tar_path = out_dir / tar_name

h = hashlib.sha256()
with tar_path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
tar_sha = h.hexdigest()

manifest = {
    "schema_version": 1,
    "project": "AtlasInfer",
    "version": version,
    "git_commit": git_sha,
    "image_tag": image,
    "oci_image_id": oci_id,
    "tar_file": tar_name,
    "tar_bytes": tar_path.stat().st_size,
    "tar_sha256": tar_sha,
    "supported_hardware": "Single NVIDIA Blackwell GPU (RTX 5090 / RTX 5090 D 32 GB, sm_120a, Linux x86_64)",
    "unsupported_unverified": "Other GPU architectures (Ampere/Ada/Hopper/Turing) and multi-GPU topologies are not certified in this bundle.",
    "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
}
(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

checksum_lines = []
for p in sorted(out_dir.rglob("*")):
    if not p.is_file() or p.name == "SHA256SUMS":
        continue
    rel = p.relative_to(out_dir).as_posix()
    fh = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            fh.update(chunk)
    checksum_lines.append(f"{fh.hexdigest()}  {rel}")
(out_dir / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
print(json.dumps(manifest, indent=2))
PY

if [[ -n "$TAR_OUT" ]]; then
  mkdir -p "$(dirname -- "$TAR_OUT")"
  tar -czf "$TAR_OUT" -C "$(dirname -- "$OUT_DIR")" "$(basename -- "$OUT_DIR")"
  printf '[bundle] Archive written: %s\n' "$TAR_OUT"
fi
printf '[bundle] Offline delivery bundle ready: %s\n' "$OUT_DIR"
