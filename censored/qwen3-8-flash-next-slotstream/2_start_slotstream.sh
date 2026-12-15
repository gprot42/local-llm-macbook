#!/usr/bin/env bash
# =============================================================================
# 2_start_slotstream.sh — Qwen3.8-Flash-Next via Slotstream + loop proxy
#
# Public API:  http://127.0.0.1:8097/v1
# Engine:      http://127.0.0.1:8107/v1   (not :11434 — that is Ollama here)
#
# One Slotstream model process per user. Default budget is an adaptive 64 GB
# ceiling on this 128 GB Mac, not upstream's 33 GB auto ceiling. The model
# stays on SSD; the ceiling is the expert cache plus runtime, not a promise
# to resident the whole 105 GB pack.
#
#   ./2_start_slotstream.sh
#   ./2_start_slotstream.sh stop
#   ./2_start_slotstream.sh status
#   ./2_start_slotstream.sh --memory-limit-gb 48 --max-context 65536
#   ./2_start_slotstream.sh --no-harness-gate
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROXY_PORT=8097
ENGINE_PORT=8107
MEMORY_LIMIT_GB=64
MAX_CONTEXT=262144
HARNESS_GATE=true
RUN_MODE="start"
PREFIX_CACHE="${HOME}/.slotstream/prefix-cache"
WEIGHTS="${HOME}/.slotstream/models/qwen38-flash-next-mlx-4bit"
ENGINE_PID="${SCRIPT_DIR}/.slotstream_engine.pid"
PROXY_PID="${SCRIPT_DIR}/.slotstream_proxy.pid"
ENGINE_LOG="${SCRIPT_DIR}/.slotstream_engine.log"
PROXY_LOG="${SCRIPT_DIR}/.slotstream_proxy.log"

for arg in "$@"; do
    [[ "$arg" == "--help" || "$arg" == "-h" ]] && {
        sed -n '3,18p' "$0" | sed 's/^# \?//'
        exit 0
    }
done

args=("$@")
i=0
while [[ $i -lt ${#args[@]} ]]; do
    case "${args[$i]}" in
        start) RUN_MODE="start"; i=$((i + 1)) ;;
        stop) RUN_MODE="stop"; i=$((i + 1)) ;;
        status) RUN_MODE="status"; i=$((i + 1)) ;;
        restart) RUN_MODE="restart"; i=$((i + 1)) ;;
        --proxy-port) PROXY_PORT="${args[$((i + 1))]}"; i=$((i + 2)) ;;
        --engine-port) ENGINE_PORT="${args[$((i + 1))]}"; i=$((i + 2)) ;;
        --memory-limit-gb) MEMORY_LIMIT_GB="${args[$((i + 1))]}"; i=$((i + 2)) ;;
        --max-context) MAX_CONTEXT="${args[$((i + 1))]}"; i=$((i + 2)) ;;
        --harness-gate) HARNESS_GATE=true; i=$((i + 1)) ;;
        --no-harness-gate) HARNESS_GATE=false; i=$((i + 1)) ;;
        *)
            echo "ERROR: unknown argument '${args[$i]}'. Use --help."
            exit 1
            ;;
    esac
done

resolve_slotstream() {
    if [[ -x "${HOME}/.slotstream/bin/slotstream" ]]; then
        echo "${HOME}/.slotstream/bin/slotstream"
        return
    fi
    if command -v slotstream >/dev/null 2>&1; then
        command -v slotstream
        return
    fi
    echo "ERROR: slotstream is not installed. Run ./1_setup_download.sh" >&2
    exit 1
}

port_pids() {
    lsof -ti ":$1" 2>/dev/null || true
}

stop_port() {
    local port="$1"
    local pids
    pids="$(port_pids "${port}")"
    if [[ -z "${pids}" ]]; then
        return 0
    fi
    echo "→ Stopping port ${port}: ${pids//$'\n'/ }"
    # shellcheck disable=SC2086
    kill -TERM ${pids} 2>/dev/null || true
    sleep 2
    pids="$(port_pids "${port}")"
    if [[ -n "${pids}" ]]; then
        # shellcheck disable=SC2086
        kill -KILL ${pids} 2>/dev/null || true
    fi
}

http_ok() {
    curl -sf --max-time 3 "$1" >/dev/null 2>&1
}

do_stop() {
    local bin
    bin="$(resolve_slotstream)"
    "${bin}" stop --port "${ENGINE_PORT}" || true
    stop_port "${PROXY_PORT}"
    stop_port "${ENGINE_PORT}"
    rm -f "${ENGINE_PID}" "${PROXY_PID}"
    echo "→ Stopped proxy :${PROXY_PORT} and engine :${ENGINE_PORT}"
}

do_status() {
    if http_ok "http://127.0.0.1:${PROXY_PORT}/v1/models"; then
        echo "proxy  :${PROXY_PORT}  up"
    else
        echo "proxy  :${PROXY_PORT}  down"
    fi
    if http_ok "http://127.0.0.1:${ENGINE_PORT}/v1/models"; then
        echo "engine :${ENGINE_PORT}  up"
    else
        echo "engine :${ENGINE_PORT}  down"
    fi
}

wait_ready() {
    local url="$1"
    local i
    for i in $(seq 1 90); do
        if http_ok "${url}"; then
            return 0
        fi
        sleep 2
    done
    return 1
}

do_start() {
    local bin
    bin="$(resolve_slotstream)"
    if [[ ! -d "${WEIGHTS}" ]]; then
        echo "ERROR: weights not found at ${WEIGHTS}"
        echo "  ./1_setup_download.sh --pull"
        exit 1
    fi
    if http_ok "http://127.0.0.1:${PROXY_PORT}/v1/models"; then
        echo "→ Already up at http://127.0.0.1:${PROXY_PORT}/v1"
        if [[ "${HARNESS_GATE}" == true ]]; then
            python3 "${SCRIPT_DIR}/test_harness.py" --gate \
                --base "http://127.0.0.1:${PROXY_PORT}" \
                --model "qwen3.8-flash-next:4bit" || true
        fi
        return 0
    fi

    mkdir -p "${PREFIX_CACHE}"
    echo "→ Engine :${ENGINE_PORT}  memory-limit-gb=${MEMORY_LIMIT_GB}  max-context=${MAX_CONTEXT}"
    # shellcheck disable=SC2086
    nohup "${bin}" serve \
        --port "${ENGINE_PORT}" \
        --memory-limit-gb "${MEMORY_LIMIT_GB}" \
        --max-context "${MAX_CONTEXT}" \
        --prefix-cache-dir "${PREFIX_CACHE}" \
        --idle-exit 0 \
        >"${ENGINE_LOG}" 2>&1 &
    echo $! >"${ENGINE_PID}"

    if ! wait_ready "http://127.0.0.1:${ENGINE_PORT}/v1/models"; then
        echo "ERROR: engine did not answer on :${ENGINE_PORT}. Tail ${ENGINE_LOG}"
        exit 1
    fi

    echo "→ Proxy :${PROXY_PORT} → 127.0.0.1:${ENGINE_PORT}"
    nohup python3 "${SCRIPT_DIR}/loop_proxy.py" \
        --listen "${PROXY_PORT}" \
        --upstream "127.0.0.1:${ENGINE_PORT}" \
        >"${PROXY_LOG}" 2>&1 &
    echo $! >"${PROXY_PID}"

    if ! wait_ready "http://127.0.0.1:${PROXY_PORT}/v1/models"; then
        echo "ERROR: proxy did not answer on :${PROXY_PORT}. Tail ${PROXY_LOG}"
        exit 1
    fi

    echo "→ http://127.0.0.1:${PROXY_PORT}/v1   model qwen3.8-flash-next:4bit"
    echo "  Kilo from this folder, or ./install-opencode-json.sh --force"
    if [[ "${HARNESS_GATE}" == true ]]; then
        echo "→ Post-start harness gate (cold prefill can take minutes) ..."
        if ! python3 "${SCRIPT_DIR}/test_harness.py" --gate \
            --base "http://127.0.0.1:${PROXY_PORT}" \
            --model "qwen3.8-flash-next:4bit"; then
            echo "→ Gate failed. The server is still running."
            echo "  Re-run: python3 test_harness.py --gate"
        fi
    fi
}

case "${RUN_MODE}" in
    stop) do_stop ;;
    status) do_status ;;
    restart) do_stop; do_start ;;
    start) do_start ;;
esac
