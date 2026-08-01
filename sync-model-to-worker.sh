#!/usr/bin/env bash
# Download once on head, mirror to the worker over the 200G fabric.
#
# Replaces the worker half of prepare-dspark-model-cache.sh, which makes the
# worker run its own snapshot_download() straight from HF. Over enp1s0f0np0
# this is ~2-4 min instead of ~4-5 h, and it cannot drift from head's copy.
#
#   ./sync-model-to-worker.sh                      # uses .env.dspark
#   ENV_FILE=.env.dspark.0731 ./sync-model-to-worker.sh
#   DRY_RUN=1 ENV_FILE=.env.dspark.0731 ./sync-model-to-worker.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENV_FILE="${ENV_FILE:-$SCRIPT_DIR/.env.dspark}"

if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

: "${DSPARK_MODEL:?DSPARK_MODEL must be set in $ENV_FILE}"
: "${WORKER_HOST:?WORKER_HOST must be set in $ENV_FILE}"
: "${HF_CACHE:=$HOME/.cache/huggingface}"
: "${WORKER_HF_CACHE:=$HF_CACHE}"

# aes128-gcm is hardware-accelerated on GB10's ARM cores; the default cipher
# is what makes scp feel like a 1GbE link on a 200GbE fabric.
SSH_CIPHER="${SSH_CIPHER:-aes128-gcm@openssh.com}"
SSH_CMD="ssh -c $SSH_CIPHER -o Compression=no"

MODEL_DIR="models--${DSPARK_MODEL//\//--}"
SRC="$HF_CACHE/hub/$MODEL_DIR"
DST_PARENT="$WORKER_HF_CACHE/hub"

echo "model  : $DSPARK_MODEL"
echo "source : $SRC"
echo "target : ${WORKER_HOST}:${DST_PARENT}/${MODEL_DIR}"
echo

[ -d "$SRC" ] || { echo "ERROR: $SRC does not exist on this node." >&2; exit 1; }

# ---- 1. refuse to mirror a half-finished download -------------------------
incomplete=$(find "$SRC" -name '*.incomplete' 2>/dev/null | wc -l)
if [ "$incomplete" -gt 0 ]; then
  echo "ERROR: $incomplete .incomplete file(s) in the head cache." >&2
  echo "The download is still running. Wait for it to finish." >&2
  exit 1
fi

snapshot=$(find "$SRC/snapshots" -mindepth 1 -maxdepth 1 -type d | head -1)
[ -n "$snapshot" ] || { echo "ERROR: no snapshot dir under $SRC/snapshots" >&2; exit 1; }

if [ -f "$snapshot/model.safetensors.index.json" ]; then
  python3 - "$snapshot" <<'PY'
import json, sys
from pathlib import Path
snap = Path(sys.argv[1])
index = json.loads((snap / "model.safetensors.index.json").read_text())
needed = sorted(set(index["weight_map"].values()))
missing = [n for n in needed if not (snap / n).exists()]
print(f"shards: {len(needed)} required, {len(missing)} missing")
if missing:
    for n in missing[:20]:
        print(f"  missing {n}")
    raise SystemExit("head cache is incomplete — not syncing a partial model")
PY
else
  echo "note: no safetensors index (GGUF or single-file repo?), skipping shard check"
fi

# ---- 2. make sure the worker can actually hold it -------------------------
need=$(du -sb "$SRC" | cut -f1)
$SSH_CMD "$WORKER_HOST" "mkdir -p '$DST_PARENT'"
have=$($SSH_CMD "$WORKER_HOST" "df --output=avail -B1 '$DST_PARENT' | tail -1")
# already-synced bytes on the worker count toward the budget
existing=$($SSH_CMD "$WORKER_HOST" "du -sb '$DST_PARENT/$MODEL_DIR' 2>/dev/null | cut -f1" || echo 0)
existing=${existing:-0}

echo
printf 'need %.1f GB / worker free %.1f GB (already there: %.1f GB)\n' \
  "$(echo "$need/1000000000" | bc -l)" \
  "$(echo "$have/1000000000" | bc -l)" \
  "$(echo "$existing/1000000000" | bc -l)"

if [ "$((need - existing))" -gt "$have" ]; then
  echo "ERROR: not enough free space on $WORKER_HOST." >&2
  echo "Free at least $(( (need - existing - have) / 1000000000 + 1 )) GB and re-run." >&2
  exit 1
fi

# ---- 3. mirror ------------------------------------------------------------
# -a keeps snapshots/*/x.safetensors as *symlinks* into ../../blobs/<sha>.
# Never add -L: it would dereference them and write ~2x the bytes.
RSYNC_FLAGS=(-a --partial --info=progress2 --human-readable --exclude='*.incomplete')
[ -n "${DRY_RUN:-}" ] && RSYNC_FLAGS+=(--dry-run) && echo ">>> DRY RUN <<<"

echo
echo "syncing over $SSH_CIPHER ..."
time rsync "${RSYNC_FLAGS[@]}" -e "$SSH_CMD" "$SRC" "${WORKER_HOST}:${DST_PARENT}/"

[ -n "${DRY_RUN:-}" ] && exit 0

# ---- 4. verify the copy actually landed -----------------------------------
echo
echo "verifying on $WORKER_HOST ..."
$SSH_CMD "$WORKER_HOST" "python3 - '$DST_PARENT/$MODEL_DIR'" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
snaps = [d for d in (root / "snapshots").iterdir() if d.is_dir()]
if not snaps:
    raise SystemExit("no snapshot dir on worker")
snap = snaps[0]
idx = snap / "model.safetensors.index.json"
if not idx.exists():
    print("no index; checked structure only")
    raise SystemExit(0)
index = json.loads(idx.read_text())
needed = sorted(set(index["weight_map"].values()))
missing, dangling = [], []
for n in needed:
    p = snap / n
    if not p.exists():          # follows the symlink into blobs/
        (dangling if p.is_symlink() else missing).append(n)
print(f"shards: {len(needed)} required, {len(missing)} missing, {len(dangling)} dangling symlinks")
for n in (missing + dangling)[:20]:
    print(f"  bad {n}")
if missing or dangling:
    raise SystemExit("worker cache is NOT usable")
print("worker cache verified OK")
PY

echo
echo "Done. Both nodes hold $DSPARK_MODEL."
echo "Launch with:"
echo "  ENV_FILE=$(basename "$ENV_FILE") COMPOSE_FILE=docker-compose.dspark.0731.yml ./start-deepseek-v4-flash-dspark.sh"
