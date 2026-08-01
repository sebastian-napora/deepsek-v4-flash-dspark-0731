#!/usr/bin/env bash
# bench-0731.sh -- bash wrapper around bench-0731.py.
#
# Exists so `bash bench-0731.sh ...` works the same way as the other scripts
# here (run-0731.sh, kill-0731.sh, logs-0731.sh, warmup-0731.sh). The real
# implementation is Python -- running `bash bench-0731.py` directly fails,
# because bash cannot interpret Python source.
#
# All arguments pass straight through:
#   ./bench-0731.sh --mode monitor              # watch YOUR IDE traffic, 5 min
#   ./bench-0731.sh --mode monitor --minutes 10
#   ./bench-0731.sh --mode peak                 # README's 78.4 tok/s benchmark
#   ./bench-0731.sh --mode suite                # per-content-type
#   ./bench-0731.sh --mode compare              # proxy aliases head-to-head
#   ./bench-0731.sh --mode all
#   ./bench-0731.sh --help

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/bench-0731.py" "$@"
