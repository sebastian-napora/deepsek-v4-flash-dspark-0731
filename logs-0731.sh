#!/usr/bin/env bash
# logs-0731.sh -- Self-service log viewer for the DeepSeek-V4-Flash-0731
# DSpark cluster, so you don't need to ask for a manual docker logs check.
#
# Usage:
#   ./logs-0731.sh                 # last 100 lines, head node
#   ./logs-0731.sh -f               # live tail, head node (Ctrl-C to stop)
#   ./logs-0731.sh requests         # completed chat requests (POST ... 200 OK)
#   ./logs-0731.sh spec             # spec-decode acceptance metrics
#   ./logs-0731.sh errors           # errors / tracebacks
#   ./logs-0731.sh jit              # Triton JIT compile stalls (one-time cold-start cost)
#   ./logs-0731.sh worker           # last 100 lines, worker node instead of head
#   ./logs-0731.sh worker -f        # live tail, worker node
#   ./logs-0731.sh both             # last 100 lines, both nodes
#
# Env vars:
#   TAIL=100     lines to show in tail mode (default 100)
#   SINCE=10m    only look back this far, e.g. for requests/spec/errors/jit
#                (default: unbounded -- whole container history)
#
# Examples:
#   TAIL=300 ./logs-0731.sh
#   SINCE=5m ./logs-0731.sh spec
#   SINCE=1h ./logs-0731.sh errors

set -euo pipefail

WORKER_HOST="10.100.48.2"
CONTAINER="vllm-dspark-0731"
TAIL="${TAIL:-100}"
SINCE="${SINCE:-}"

MODE="tail"
TARGET="head"
FOLLOW=0

for arg in "$@"; do
  case "$arg" in
    -f|--follow) FOLLOW=1 ;;
    requests|spec|errors|jit|tail) MODE="$arg" ;;
    worker) TARGET="worker" ;;
    both) TARGET="both" ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: $0 [-f] [requests|spec|errors|jit|tail] [worker|both]" >&2
      exit 1
      ;;
  esac
done

since_flag=()
[ -n "$SINCE" ] && since_flag=(--since "$SINCE")

run_local() {
  if [ "$FOLLOW" = 1 ]; then
    docker logs -f -t "${since_flag[@]}" "$CONTAINER" 2>&1
  else
    case "$MODE" in
      tail)     docker logs -t --tail "$TAIL" "${since_flag[@]}" "$CONTAINER" 2>&1 ;;
      requests) docker logs -t "${since_flag[@]}" "$CONTAINER" 2>&1 | grep 'POST /v1/chat' ;;
      spec)     docker logs -t "${since_flag[@]}" "$CONTAINER" 2>&1 | grep 'SpecDecoding' ;;
      errors)   docker logs -t "${since_flag[@]}" "$CONTAINER" 2>&1 | grep -iE 'error|traceback' ;;
      jit)      docker logs -t "${since_flag[@]}" "$CONTAINER" 2>&1 | grep 'JIT compilation' ;;
    esac
  fi
}

run_remote() {
  if [ "$FOLLOW" = 1 ]; then
    ssh "$WORKER_HOST" "docker logs -f -t ${since_flag[*]} $CONTAINER" 2>&1
  else
    case "$MODE" in
      tail)     ssh "$WORKER_HOST" "docker logs -t --tail $TAIL ${since_flag[*]} $CONTAINER" 2>&1 ;;
      requests) ssh "$WORKER_HOST" "docker logs -t ${since_flag[*]} $CONTAINER" 2>&1 | grep 'POST /v1/chat' ;;
      spec)     ssh "$WORKER_HOST" "docker logs -t ${since_flag[*]} $CONTAINER" 2>&1 | grep 'SpecDecoding' ;;
      errors)   ssh "$WORKER_HOST" "docker logs -t ${since_flag[*]} $CONTAINER" 2>&1 | grep -iE 'error|traceback' ;;
      jit)      ssh "$WORKER_HOST" "docker logs -t ${since_flag[*]} $CONTAINER" 2>&1 | grep 'JIT compilation' ;;
    esac
  fi
}

case "$TARGET" in
  head)   run_local ;;
  worker) run_remote ;;
  both)
    echo "== head =="
    run_local || true
    echo
    echo "== worker =="
    run_remote || true
    ;;
esac
