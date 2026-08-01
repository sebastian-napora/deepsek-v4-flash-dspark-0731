#!/usr/bin/env bash
# kill-0731.sh -- Stop the DeepSeek-V4-Flash-0731 DSpark containers.
#
# Same logic as ~/ai-projects/deepseek-v-4-flash-aiden-dspark/kill.sh:
# plain `docker rm -f` on each node over ssh, no docker-compose involved.
# (For the graceful compose-based stop, use stop-deepseek-v4-flash-dspark.sh
# with COMPOSE_FILE=docker-compose.dspark.0731.yml instead.)
#
# Tries both container names, like kill-026.sh's two-name pattern:
#   - vllm-dspark-0731                                        (fixed name, from container_name: in compose — used after the next recreate)
#   - deepseek-v4-flash-dspark-1m-nvfp4-kv-2x-dgx-spark-vllm-dspark-1  (compose's auto-generated name — what's running right now)
#
# Usage:
#   ./kill-0731.sh

set -euo pipefail

WORKER_IP="10.100.48.2"
WORKER_USER="sna"
NAMES=(vllm-dspark-0731 deepseek-v4-flash-dspark-1m-nvfp4-kv-2x-dgx-spark-vllm-dspark-1)

echo "============================================================"
echo "  Stopping DeepSeek-V4-Flash-0731 DSpark services"
echo "============================================================"

echo ""
echo "Stopping head containers..."
for name in "${NAMES[@]}"; do
  docker rm -f "$name" 2>/dev/null && echo "  head: $name stopped" || echo "  head: $name not running"
done

echo "Stopping worker containers..."
for name in "${NAMES[@]}"; do
  ssh -n "$WORKER_USER@$WORKER_IP" "docker rm -f $name 2>/dev/null" && echo "  worker: $name stopped" || echo "  worker: $name not running"
done

echo ""
echo "Done."
