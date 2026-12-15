#!/usr/bin/env bash
# 2_start_llama.sh — Serve Inkling 2 Mini (GGUF) as an OpenAI API via llama.cpp.
# Public API on :8110/v1 (loop proxy) -> engine on :8120.
# Run ./1_setup_download.sh first.
#
#   --port PORT       Public API port — the loop proxy (default: 8110)
#   --engine-port N   llama-server port behind the proxy (default: 8120)
#   --host HOST       Bind host for the public port (default: 127.0.0.1)
#   --ctx N           Context window (default: 65536; card max 1M)
#   --effort LEVEL    Reasoning effort: none|minimal|low|medium|high|xhigh|max
#                     (default: low; the model's own default is high)
#   --think-budget N  Cap reasoning at N tokens (default: 4096; -1 = unlimited)
#   status | stop
#
# Reasoning cannot be switched fully off: the card says the minimum effort still
# reasons, and that the model can get stuck in long reasoning loops, especially
# when debugging code. So this stack serves a low effort with a token budget and
# puts the loop proxy in front, instead of offering a no-think mode.
#
# Sampling is the checkpoint's own generation_config (temperature 1.0, nothing
# else set). The card gives no coding preset; none is invented here.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${SCRIPT_DIR}/engine/build/bin/llama-server"
CONFIG="${SCRIPT_DIR}/.inkling2mini_config"
ALIAS="inkling2mini/inkling-2-mini"
HOST=127.0.0.1
PORT=8110
ENGINE_PORT="${INK2M_ENGINE_PORT:-8120}"
PROXY="${SCRIPT_DIR}/loop_proxy.py"
CTX="${INK2M_CTX:-65536}"
SLOTS="${INK2M_SLOTS:-1}"
CACHE_RAM="${INK2M_CACHE_RAM:-8192}"
TEMP="${INK2M_TEMP:-1.0}"
EFFORT="${INK2M_EFFORT:-low}"
THINK_BUDGET="${INK2M_THINK_BUDGET:-4096}"
CMD=start
MODEL=""
MMPROJ=""

if [[ -f "${CONFIG}" ]]; then
  # shellcheck disable=SC1090
  source "${CONFIG}"
  MODEL="${MODEL_PATH}"
  MMPROJ="${MMPROJ_PATH:-}"
fi

args=("$@")
for ((i=0; i<${#args[@]}; )); do
  case "${args[$i]}" in
    --port) PORT="${args[$((i+1))]:-$PORT}"; ((i+=2)) ;;
    --engine-port) ENGINE_PORT="${args[$((i+1))]:-$ENGINE_PORT}"; ((i+=2)) ;;
    --host) HOST="${args[$((i+1))]:-$HOST}"; ((i+=2)) ;;
    --ctx)  CTX="${args[$((i+1))]:-$CTX}"; ((i+=2)) ;;
    --model) MODEL="${args[$((i+1))]:-$MODEL}"; ((i+=2)) ;;
    --effort) EFFORT="${args[$((i+1))]:-$EFFORT}"; ((i+=2)) ;;
    --think-budget) THINK_BUDGET="${args[$((i+1))]:-$THINK_BUDGET}"; ((i+=2)) ;;
    --help|-h) sed -n '2,21p' "$0" | sed -E 's/^# ?//'; exit 0 ;;
    status|stop|start) CMD="${args[$i]}"; ((i+=1)) ;;
    *) echo "unknown arg: ${args[$i]}" >&2; exit 2 ;;
  esac
done

case "${EFFORT}" in
  none|minimal|low|medium|high|xhigh|max) ;;
  *) echo "ERROR: --effort must be none|minimal|low|medium|high|xhigh|max (got '${EFFORT}')" >&2; exit 2 ;;
esac

pid_on() { lsof -nP -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null | head -1; }
stop_port() { local pid; pid="$(pid_on "$1" || true)"; [[ -n "${pid}" ]] && { echo "→ stopping :$1 (pid ${pid})"; kill -TERM "${pid}" 2>/dev/null || true; } || echo "→ nothing on :$1"; }

case "${CMD}" in
  status)
    ppid="$(pid_on "${PORT}" || true)"; epid="$(pid_on "${ENGINE_PORT}" || true)"
    [[ -n "${ppid}" ]] && echo "→ loop proxy on :${PORT} (pid ${ppid})" || echo "→ loop proxy not running on :${PORT}"
    [[ -n "${epid}" ]] && echo "→ llama-server on :${ENGINE_PORT} (pid ${epid})" || echo "→ llama-server not running on :${ENGINE_PORT}"
    [[ -n "${ppid}" ]] && curl -s -m3 "http://${HOST}:${PORT}/v1/models" | python3 -m json.tool 2>/dev/null || true
    exit 0 ;;
  stop)
    stop_port "${PORT}"; stop_port "${ENGINE_PORT}"
    exit 0 ;;
esac

[[ -x "${BIN}" ]] || { echo "ERROR: llama-server not built — run ./1_setup_download.sh first." >&2; exit 1; }
[[ -n "${MODEL}" && -f "${MODEL}" ]] || { echo "ERROR: model missing (${MODEL:-unset}) — run ./1_setup_download.sh." >&2; exit 1; }
[[ -f "${PROXY}" ]] || { echo "ERROR: loop proxy missing: ${PROXY}" >&2; exit 1; }
[[ -n "$(pid_on "${PORT}" || true)" ]] && { echo "→ already serving on :${PORT} (pid $(pid_on "${PORT}")). Use: $0 stop"; exit 0; }
[[ -n "$(pid_on "${ENGINE_PORT}" || true)" ]] && { echo "→ engine port :${ENGINE_PORT} busy (pid $(pid_on "${ENGINE_PORT}")). Use: $0 stop"; exit 1; }

MMPROJ_ARGS=()
VISION="text only"
if [[ -n "${MMPROJ}" && -f "${MMPROJ}" ]]; then
  MMPROJ_ARGS=(--mmproj "${MMPROJ}")
  VISION="text + image"
fi

REASON_ARGS=(--reasoning-effort "${EFFORT}" --reasoning-budget "${THINK_BUDGET}")
SAMPLING=(--temp "${TEMP}")
MODE="${EFFORT} (budget $([[ "${THINK_BUDGET}" == "-1" ]] && echo unlimited || echo "${THINK_BUDGET} tokens"))"

echo "=== Inkling 2 Mini — llama.cpp on http://${HOST}:${PORT}/v1 (engine :${ENGINE_PORT}) ==="
echo "→ model $(basename "${MODEL}") | ${VISION} | ctx ${CTX} | slots ${SLOTS} | cache-ram ${CACHE_RAM} MiB | --jinja | temp ${TEMP} | reasoning ${MODE}"
LOG="${SCRIPT_DIR}/.inkling2mini_llama.log"
PROXY_LOG="${SCRIPT_DIR}/.inkling2mini_proxy.log"
nohup "${BIN}" -m "${MODEL}" ${MMPROJ_ARGS[@]+"${MMPROJ_ARGS[@]}"} --alias "${ALIAS}" \
  --host 127.0.0.1 --port "${ENGINE_PORT}" -ngl 999 -fa on -c "${CTX}" -np "${SLOTS}" \
  --cache-ram "${CACHE_RAM}" --jinja "${REASON_ARGS[@]}" "${SAMPLING[@]}" \
  >>"${LOG}" 2>&1 &
SRV=$!
echo "→ engine pid ${SRV}; log ${LOG}; waiting for readiness ..."
READY=false
for _ in $(seq 1 300); do
  if curl -sf -m2 "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null 2>&1; then READY=true; break; fi
  kill -0 "${SRV}" 2>/dev/null || { echo "ERROR: engine exited — see ${LOG}"; tail -20 "${LOG}"; exit 1; }
  sleep 1
done
[[ "${READY}" == true ]] || { echo "ERROR: engine not ready in 300s — see ${LOG}"; tail -20 "${LOG}"; exit 1; }

nohup python3 "${PROXY}" --listen "${HOST}:${PORT}" --upstream "127.0.0.1:${ENGINE_PORT}" >>"${PROXY_LOG}" 2>&1 &
PXY=$!
for _ in $(seq 1 20); do
  if curl -sf -m2 "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "✅ ready — OpenAI API http://${HOST}:${PORT}/v1 (model id: ${ALIAS}) | loop proxy pid ${PXY} -> engine :${ENGINE_PORT}"
    exit 0
  fi
  kill -0 "${PXY}" 2>/dev/null || { echo "ERROR: loop proxy exited — see ${PROXY_LOG}"; tail -20 "${PROXY_LOG}"; stop_port "${ENGINE_PORT}"; exit 1; }
  sleep 1
done
echo "ERROR: loop proxy not answering on :${PORT} — see ${PROXY_LOG}"; tail -20 "${PROXY_LOG}"; stop_port "${ENGINE_PORT}"; exit 1
