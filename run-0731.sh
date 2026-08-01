#!/usr/bin/env bash
# run-0731.sh -- Resync the model to the worker, then launch the
# DeepSeek-V4-Flash-0731 DSpark cluster.
#
# Always resyncs first (sync-model-to-worker.sh), even when nothing changed
# on head, so the worker can never launch a stale/partial copy of the
# checkpoint. rsync no-ops in a few seconds when the two caches already
# match — it's a full walk of 157 files, not a full re-transfer, so this is
# cheap on the common "nothing changed" path and only slow the one time the
# checkpoint was actually updated on head.
#
# Then hands off to start-deepseek-v4-flash-dspark.sh pinned to the 0731
# profile (.env.dspark.0731 / docker-compose.dspark.0731.yml), so you don't
# have to remember the ENV_FILE/COMPOSE_FILE overrides every time.
#
# Usage:
#   ./run-0731.sh
#
# To stop: ./kill-0731.sh  (fast, matches the aiden-dspark kill.sh pattern)
#       or ENV_FILE=.env.dspark.0731 COMPOSE_FILE=docker-compose.dspark.0731.yml \
#          ./stop-deepseek-v4-flash-dspark.sh  (graceful, docker compose down)

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "==> Resyncing model to worker..."
ENV_FILE=.env.dspark.0731 ./sync-model-to-worker.sh

echo
echo "==> Launching cluster..."
ENV_FILE=.env.dspark.0731 COMPOSE_FILE=docker-compose.dspark.0731.yml \
  ./start-deepseek-v4-flash-dspark.sh

# The start script's own "warmup" is a single 8-token greedy request, which
# leaves the sampled spec-decode path and the chunked-prefill kernels
# uncompiled -- they then JIT mid-flight on your first real IDE request and
# stall it for minutes with no log output. Pay that cost here instead.
# Skip with SKIP_WARMUP=1 if you just want the server up.
if [ -z "${SKIP_WARMUP:-}" ]; then
  echo
  ./warmup-0731.sh
fi
