#!/usr/bin/env bash
# 3_stop_llama.sh — Stop the Qwen4-35B-A3B-Uncensored stack (loop proxy + llama-server).
# Same as `./2_start_llama.sh stop`. Pass --port / --engine-port if you started
# on non-default ports.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/2_start_llama.sh" stop "$@"
