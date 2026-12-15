#!/usr/bin/env bash
# 2_start_llama.sh — Serve Qwen4-35B-A3B-Uncensored (GGUF) as an OpenAI API via llama.cpp.
# Public API on :8111/v1 (loop proxy) -> engine on :8121. Runs detached.
# Run ./1_setup_download.sh first.
#
#   ./2_start_llama.sh              start (returns once the API answers)
#   ./2_start_llama.sh stop         stop proxy + engine   (same as ./3_stop_llama.sh)
#   ./2_start_llama.sh restart      stop, then start with the given flags
#   ./2_start_llama.sh status       what is running, and the live model id
#   ./2_start_llama.sh logs         follow the engine log
#
#   --ctx N           Context window (default: 131072; card max 1048576)
#   --think           Reasoning on (default effort high, the model's own default)
#   --effort LEVEL    Reasoning on at low|high|xhigh
#   --think-budget N  Cap reasoning at N tokens (default with --think: 8192; -1 = unlimited)
#   --no-think        Reasoning off (default) — direct tool calls
#   --no-mtp          No speculative decoding (MTP head off)
#   --port PORT       Public API port — the loop proxy (default: 8111)
#   --engine-port N   llama-server port behind the proxy (default: 8121)
#   --host HOST       Bind host for the public port (default: 127.0.0.1)
#
# N-gram offload: Qwen4 carries a 20B-parameter n-gram embedding table. The
# official GGUFs run with `--lazy-mode auto` (llama.cpp's default), which reads
# that table's rows from disk on demand instead of holding it in RAM. This
# script passes the flag explicitly so the behaviour does not depend on a
# default, and keeps mmap on, which lazy mode needs (never add --no-mmap).
#
# Sampling is Qwen's card preset. Thinking off: temp 0.7, top-p 0.8, top-k 20,
# presence 1.5. Thinking on: temp 1.0, top-p 0.95, top-k 20, presence 0.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${SCRIPT_DIR}/engine/build/bin/llama-server"
CONFIG="${SCRIPT_DIR}/.qwen4unc_config"
ALIAS="qwen4unc/qwen4-35b-a3b-uncensored"
HOST=127.0.0.1
PORT=8111
ENGINE_PORT="${Q4U_ENGINE_PORT:-8121}"
PROXY="${SCRIPT_DIR}/loop_proxy.py"
CTX="${Q4U_CTX:-131072}"
SLOTS="${Q4U_SLOTS:-1}"
CACHE_RAM="${Q4U_CACHE_RAM:-16384}"
LAZY_MODE="${Q4U_LAZY_MODE:-auto}"
PRESENCE="${Q4U_PRESENCE:-1.5}"
THINK="${Q4U_THINK:-0}"
EFFORT="${Q4U_EFFORT:-high}"
THINK_BUDGET="${Q4U_THINK_BUDGET:-8192}"
USE_MTP="${Q4U_MTP:-1}"
DRAFT_N_MAX="${Q4U_DRAFT_N_MAX:-3}"
LOG="${SCRIPT_DIR}/.qwen4unc_llama.log"
PROXY_LOG="${SCRIPT_DIR}/.qwen4unc_proxy.log"
CMD=start
MODEL=""
MMPROJ=""
MTP=""

if [[ -f "${CONFIG}" ]]; then
  # shellcheck disable=SC1090
  source "${CONFIG}"
  MODEL="${MODEL_PATH}"
  MMPROJ="${MMPROJ_PATH:-}"
  MTP="${MTP_PATH:-}"
fi

args=("$@")
for ((i=0; i<${#args[@]}; )); do
  case "${args[$i]}" in
    --port) PORT="${args[$((i+1))]:-$PORT}"; ((i+=2)) ;;
    --engine-port) ENGINE_PORT="${args[$((i+1))]:-$ENGINE_PORT}"; ((i+=2)) ;;
    --host) HOST="${args[$((i+1))]:-$HOST}"; ((i+=2)) ;;
    --ctx)  CTX="${args[$((i+1))]:-$CTX}"; ((i+=2)) ;;
    --model) MODEL="${args[$((i+1))]:-$MODEL}"; ((i+=2)) ;;
    --think) THINK=1; ((i+=1)) ;;
    --no-think) THINK=0; ((i+=1)) ;;
    --effort) THINK=1; EFFORT="${args[$((i+1))]:-$EFFORT}"; ((i+=2)) ;;
    --think-budget) THINK=1; THINK_BUDGET="${args[$((i+1))]:-$THINK_BUDGET}"; ((i+=2)) ;;
    --mtp) USE_MTP=1; ((i+=1)) ;;
    --no-mtp) USE_MTP=0; ((i+=1)) ;;
    --help|-h) sed -n '2,29p' "$0" | sed -E 's/^# ?//'; exit 0 ;;
    status|stop|start|restart|logs) CMD="${args[$i]}"; ((i+=1)) ;;
    *) echo "unknown arg: ${args[$i]}" >&2; exit 2 ;;
  esac
done

case "${EFFORT}" in
  low|high|xhigh) ;;
  *) echo "ERROR: --effort must be low|high|xhigh (got '${EFFORT}'); use --no-think for off" >&2; exit 2 ;;
esac
case "${LAZY_MODE}" in
  auto|on|off) ;;
  *) echo "ERROR: Q4U_LAZY_MODE must be auto|on|off (got '${LAZY_MODE}')" >&2; exit 2 ;;
esac

pid_on() { lsof -nP -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null | head -1; }

# Stop whatever listens on a port and wait until the port is really free, so a
# restart never races the old process. TERM first, KILL after 20 s.
stop_port() {
  local port="$1" pid
  pid="$(pid_on "${port}" || true)"
  if [[ -z "${pid}" ]]; then echo "→ nothing on :${port}"; return 0; fi
  echo "→ stopping :${port} (pid ${pid})"
  kill -TERM "${pid}" 2>/dev/null || true
  for _ in $(seq 1 40); do
    [[ -z "$(pid_on "${port}" || true)" ]] && return 0
    sleep 0.5
  done
  echo "→ :${port} still up after 20s; sending KILL"
  kill -KILL "${pid}" 2>/dev/null || true
  sleep 1
}

do_stop() { stop_port "${PORT}"; stop_port "${ENGINE_PORT}"; }

case "${CMD}" in
  status)
    ppid="$(pid_on "${PORT}" || true)"; epid="$(pid_on "${ENGINE_PORT}" || true)"
    [[ -n "${ppid}" ]] && echo "→ loop proxy on :${PORT} (pid ${ppid})" || echo "→ loop proxy not running on :${PORT}"
    [[ -n "${epid}" ]] && echo "→ llama-server on :${ENGINE_PORT} (pid ${epid})" || echo "→ llama-server not running on :${ENGINE_PORT}"
    if [[ -n "${ppid}" ]]; then
      curl -s -m3 "http://${HOST}:${PORT}/v1/models" \
        | python3 -c 'import sys,json; print("→ model id: " + json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null \
        || echo "→ API on :${PORT} not answering"
    fi
    [[ -n "${ppid}" && -n "${epid}" ]] && exit 0 || exit 1 ;;
  stop)
    do_stop; exit 0 ;;
  logs)
    exec tail -n 60 -f "${LOG}" ;;
  restart)
    do_stop ;;
esac

[[ -x "${BIN}" ]] || { echo "ERROR: llama-server not built — run ./1_setup_download.sh first." >&2; exit 1; }
[[ -n "${MODEL}" && -f "${MODEL}" ]] || { echo "ERROR: model missing (${MODEL:-unset}) — run ./1_setup_download.sh." >&2; exit 1; }
[[ -f "${PROXY}" ]] || { echo "ERROR: loop proxy missing: ${PROXY}" >&2; exit 1; }
if [[ -n "$(pid_on "${PORT}" || true)" && -n "$(pid_on "${ENGINE_PORT}" || true)" ]]; then
  echo "→ already serving on :${PORT} (proxy pid $(pid_on "${PORT}"), engine pid $(pid_on "${ENGINE_PORT}")). Use: $0 restart"
  exit 0
fi
# Half-up (one of the two died): clear the survivor so start is always clean.
if [[ -n "$(pid_on "${PORT}" || true)" || -n "$(pid_on "${ENGINE_PORT}" || true)" ]]; then
  echo "→ found a half-running stack; cleaning up first"
  do_stop
fi

MMPROJ_ARGS=()
VISION="text only"
if [[ -n "${MMPROJ}" && -f "${MMPROJ}" ]]; then
  # llama.cpp warns that Qwen-VL models need at least 1024 image tokens for grounding.
  MMPROJ_ARGS=(--mmproj "${MMPROJ}" --image-min-tokens 1024)
  VISION="text + image"
fi

SPEC_ARGS=()
SPEC="off"
if [[ "${USE_MTP}" == "1" && -n "${MTP}" && -f "${MTP}" ]]; then
  SPEC_ARGS=(--spec-type draft-mtp --spec-draft-n-max "${DRAFT_N_MAX}" --spec-draft-model "${MTP}")
  SPEC="MTP (n-max ${DRAFT_N_MAX})"
fi

if [[ "${THINK}" == "1" ]]; then
  REASON_ARGS=(--reasoning on --reasoning-effort "${EFFORT}" --reasoning-budget "${THINK_BUDGET}")
  SAMPLING=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0)
  MODE="${EFFORT} (budget $([[ "${THINK_BUDGET}" == "-1" ]] && echo unlimited || echo "${THINK_BUDGET} tokens"))"
else
  REASON_ARGS=(--reasoning off)
  SAMPLING=(--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty "${PRESENCE}" --repeat-penalty 1.0)
  MODE=off
fi

echo "=== Qwen4-35B-A3B-Uncensored — llama.cpp on http://${HOST}:${PORT}/v1 (engine :${ENGINE_PORT}) ==="
echo "→ model $(basename "${MODEL}") | ${VISION} | ctx ${CTX} | slots ${SLOTS} | cache-ram ${CACHE_RAM} MiB"
echo "→ n-gram table: --lazy-mode ${LAZY_MODE} | drafts: ${SPEC} | reasoning: ${MODE}"
{ echo; echo "===== start $(date '+%Y-%m-%d %H:%M:%S') ====="; } >>"${LOG}"
nohup "${BIN}" -m "${MODEL}" ${MMPROJ_ARGS[@]+"${MMPROJ_ARGS[@]}"} --alias "${ALIAS}" \
  --host 127.0.0.1 --port "${ENGINE_PORT}" -ngl 999 -fa on -c "${CTX}" -np "${SLOTS}" \
  --lazy-mode "${LAZY_MODE}" --cache-ram "${CACHE_RAM}" --jinja \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} "${REASON_ARGS[@]}" "${SAMPLING[@]}" \
  >>"${LOG}" 2>&1 </dev/null &
SRV=$!
disown "${SRV}" 2>/dev/null || true
echo "→ engine pid ${SRV}; log ${LOG}; waiting for readiness ..."
READY=false
for _ in $(seq 1 600); do
  if curl -sf -m2 "http://127.0.0.1:${ENGINE_PORT}/health" >/dev/null 2>&1; then READY=true; break; fi
  kill -0 "${SRV}" 2>/dev/null || { echo "ERROR: engine exited — see ${LOG}"; tail -20 "${LOG}"; exit 1; }
  sleep 1
done
[[ "${READY}" == true ]] || { echo "ERROR: engine not ready in 600s — see ${LOG}"; tail -20 "${LOG}"; stop_port "${ENGINE_PORT}"; exit 1; }

nohup python3 "${PROXY}" --listen "${HOST}:${PORT}" --upstream "127.0.0.1:${ENGINE_PORT}" >>"${PROXY_LOG}" 2>&1 </dev/null &
PXY=$!
disown "${PXY}" 2>/dev/null || true
for _ in $(seq 1 20); do
  if curl -sf -m2 "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "✅ ready — OpenAI API http://${HOST}:${PORT}/v1 (model id: ${ALIAS}) | loop proxy pid ${PXY} -> engine :${ENGINE_PORT}"
    echo "   stop: ./3_stop_llama.sh   status: ./2_start_llama.sh status   logs: ./2_start_llama.sh logs"
    exit 0
  fi
  kill -0 "${PXY}" 2>/dev/null || { echo "ERROR: loop proxy exited — see ${PROXY_LOG}"; tail -20 "${PROXY_LOG}"; stop_port "${ENGINE_PORT}"; exit 1; }
  sleep 1
done
echo "ERROR: loop proxy not answering on :${PORT} — see ${PROXY_LOG}"; tail -20 "${PROXY_LOG}"; do_stop; exit 1
