#!/usr/bin/env bash
# warmup-0731.sh -- Force the one-time Triton JIT compiles to happen HERE,
# not in the middle of your first real IDE requests.
#
# Why this exists
# ---------------
# vLLM JIT-compiles Triton kernels lazily, per kernel *and per code path*.
# The first request that reaches an uncompiled path blocks for minutes while
# ptxas runs -- GPU pinned ~96%, no scheduler log output, request appears hung.
# vLLM's own warning says it outright:
#   "Triton kernel JIT compilation during inference ... causes a latency spike;
#    consider extending warmup to cover this shape/config."
#
# start-deepseek-v4-flash-dspark.sh only sends ONE trivial 8-token greedy
# request ("Reply with OK.", temperature 0). That covers almost nothing:
#
#   * temperature 0 takes the GREEDY spec-decode path, so the sampled path's
#     rejection_random_sample_kernel / sample_recovered_tokens_kernel never
#     compile -- they hit you on your first ds4-max/ds4-high call, which use
#     temperature 1.0.
#   * an 8-token prompt never triggers chunked prefill, so
#     _build_prefill_chunk_metadata_kernel / _compute_prefill_metadata_kernel
#     never compile -- they hit you on your first real (long) IDE prompt,
#     which is the worst possible time.
#
# Observed on this cluster: 6 distinct kernels compiled during normal use,
# each stalling a live request. This script pays that cost up front instead.
#
# The compiles persist across restarts (TRITON_CACHE_DIR and VLLM_CACHE_ROOT
# both live under ~/.cache/huggingface, which is bind-mounted), so a fully
# warmed cache stays warm -- this is slow the first time and fast after.
#
# Usage:
#   ./warmup-0731.sh                 # all phases
#   TIMEOUT=600 ./warmup-0731.sh     # raise per-request timeout (default 300s)
#   PORT=8890 ./warmup-0731.sh
set -euo pipefail

PORT="${PORT:-8890}"
MODEL="${MODEL:-deepseek-v4-flash-0731}"
URL="http://127.0.0.1:${PORT}/v1/chat/completions"
TIMEOUT="${TIMEOUT:-300}"
CONTAINER="${CONTAINER:-vllm-dspark-0731}"

if ! curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "ERROR: vLLM not reachable at 127.0.0.1:${PORT}. Start it first (./run-0731.sh)." >&2
  exit 1
fi

jit_count() {
  docker logs "$CONTAINER" 2>&1 | grep -c 'JIT compilation' || true
}

# $1 = label, $2 = json body
warm() {
  local label="$1" body="$2"
  local before after start end
  before="$(jit_count)"
  start="$(date +%s%N)"
  if curl -fsS --max-time "$TIMEOUT" "$URL" \
       -H 'Content-Type: application/json' -d "$body" >/dev/null 2>&1; then
    end="$(date +%s%N)"
    after="$(jit_count)"
    printf '  %-38s %6.1fs   (+%s JIT compiles)\n' \
      "$label" "$(echo "scale=1; ($end - $start)/1000000000" | bc)" "$((after - before))"
  else
    end="$(date +%s%N)"
    printf '  %-38s %6.1fs   FAILED/TIMEOUT\n' \
      "$label" "$(echo "scale=1; ($end - $start)/1000000000" | bc)"
  fi
}

# A prompt long enough to exceed max_num_batched_tokens (8192) and force the
# chunked-prefill path, which is where _build_prefill_chunk_metadata_kernel and
# friends live. ~60k chars is comfortably past 8192 tokens.
LONG_PROMPT="$(python3 -c "
import json
para = ('The quick brown fox jumps over the lazy dog while refactoring a '
        'distributed inference server across two accelerator nodes. ')
print(json.dumps('Summarize this in one sentence.\n\n' + para * 700))
")"

echo "============================================================"
echo "  Warming up $MODEL on :$PORT"
echo "  (first run is slow -- that is the whole point)"
echo "============================================================"
echo "starting JIT compile count: $(jit_count)"
echo

echo "Phase 1: greedy path (temperature 0) -- short"
warm "short greedy" \
  '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16,"temperature":0}'

echo
echo "Phase 2: sampled path (temperature 1.0) -- compiles the spec-decode"
echo "         rejection/recovery kernels that greedy never touches"
warm "short sampled" \
  '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Write one sentence about the sea."}],"max_tokens":64,"temperature":1.0,"top_p":1.0}'
warm "sampled + thinking" \
  '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"What is 6*7? Think briefly."}],"max_tokens":128,"temperature":1.0,"top_p":1.0,"chat_template_kwargs":{"thinking":true}}'

echo
echo "Phase 3: medium prompt -- ordinary prefill shapes"
warm "medium greedy" \
  '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Write a Python function that merges two sorted lists, with type hints and a docstring. Explain the complexity."}],"max_tokens":256,"temperature":0}'

echo
echo "Phase 4: long prompt -- forces CHUNKED PREFILL kernels."
echo "         This is the one that otherwise ambushes your first real"
echo "         IDE request with a multi-minute stall."
warm "long greedy (chunked prefill)" \
  '{"model":"'"$MODEL"'","messages":[{"role":"user","content":'"$LONG_PROMPT"'}],"max_tokens":64,"temperature":0}'
warm "long sampled (chunked prefill)" \
  '{"model":"'"$MODEL"'","messages":[{"role":"user","content":'"$LONG_PROMPT"'}],"max_tokens":64,"temperature":1.0,"top_p":1.0}'

echo
echo "============================================================"
echo "  ending JIT compile count: $(jit_count)"
echo
echo "  Kernels compiled so far this container:"
docker logs "$CONTAINER" 2>&1 | grep 'JIT compilation' \
  | sed 's/.*inference: //; s/\. This causes.*//' | sort -u | sed 's/^/    /'
echo
echo "  Re-run this after any config change that alters kernel shapes"
echo "  (MTP_NUM_TOKENS, MAX_NUM_SEQS, MAX_NUM_BATCHED_TOKENS, dtype)."
echo "============================================================"
