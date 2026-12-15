#!/usr/bin/env bash
# 1_setup_download.sh — Build mainline llama.cpp (Metal) + fetch Qwen4-35B-A3B-Uncensored GGUF.
#
# Model:  https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored (Apache-2.0)
# GGUFs:  https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF
#   Qwen/Qwen4-35B-A3B (35B MoE, 3B active, plus a 20B n-gram embedding table and a
#   2B MTP head; text + image in) with refusals removed by directional ablation.
#   Same recipe as ggml-org's official Qwen4 GGUFs, file for file.
#
# Engine: mainline ggml-org/llama.cpp. qwen4_moe support landed in #33626
# (2026-12-03, first release b12973). Homebrew's llama.cpp 0.7.0 on this machine
# predates it, so this stack builds its own copy in ./engine.
#
# Usage:
#   ./1_setup_download.sh                 # build + Q4_K_M (36 GB) + vision + MTP head
#   ./1_setup_download.sh q6|q8           # Q6_K (51 GB) / Q8_0 (59 GB)
#   ./1_setup_download.sh --no-mmproj     # text only (skip the vision encoder)
#   ./1_setup_download.sh --no-mtp        # skip the MTP draft head
#   ./1_setup_download.sh --build-only    # llama-server only, no weights
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="${SCRIPT_DIR}/engine"
MODELS_DIR="${SCRIPT_DIR}/models"
VENV_DIR="${SCRIPT_DIR}/venv"
LLAMACPP_URL="${Q4U_LLAMACPP_URL:-https://github.com/ggml-org/llama.cpp.git}"
LLAMACPP_REF="${Q4U_LLAMACPP_REF:-b13269}"
MIN_BUILD=12973

HF_REPO="OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF"
STEM="Qwen4-35B-A3B-Uncensored"
MMPROJ_FILE="mmproj-${STEM}-BF16.gguf"
MTP_FILE="mtp-${STEM}-Q8_0.gguf"

QUANT="q4"
BUILD_ONLY=false
WITH_MMPROJ=true
WITH_MTP=true

args=("$@")
for ((i=0; i<${#args[@]}; )); do
  case "${args[$i]}" in
    q4|q6|q8) QUANT="${args[$i]}"; ((i+=1)) ;;
    --mmproj) WITH_MMPROJ=true; ((i+=1)) ;;
    --no-mmproj) WITH_MMPROJ=false; ((i+=1)) ;;
    --mtp) WITH_MTP=true; ((i+=1)) ;;
    --no-mtp) WITH_MTP=false; ((i+=1)) ;;
    --build-only) BUILD_ONLY=true; ((i+=1)) ;;
    --help|-h)
      sed -n '2,19p' "$0" | sed -E 's/^# ?//'
      exit 0
      ;;
    *) echo "unknown arg: ${args[$i]}" >&2; exit 2 ;;
  esac
done

case "${QUANT}" in
  q4) GGUF_FILE="${STEM}-Q4_K_M.gguf"; DESC="Q4_K_M (36.0 GB, imatrix)" ;;
  q6) GGUF_FILE="${STEM}-Q6_K.gguf";   DESC="Q6_K (51.0 GB)" ;;
  q8) GGUF_FILE="${STEM}-Q8_0.gguf";   DESC="Q8_0 (59.4 GB)" ;;
esac
MODEL_PATH="${MODELS_DIR}/${GGUF_FILE}"

echo "=== Qwen4-35B-A3B-Uncensored (GGUF / llama.cpp) setup ==="
echo "→ ${DESC}"
echo "→ ${HF_REPO} / ${GGUF_FILE}"
for tool in git cmake clang; do command -v "$tool" >/dev/null || { echo "ERROR: $tool missing" >&2; exit 1; }; done

if [[ "${LLAMACPP_REF}" =~ ^b([0-9]+)$ ]] && (( BASH_REMATCH[1] < MIN_BUILD )); then
  echo "ERROR: llama.cpp ${LLAMACPP_REF} is older than b${MIN_BUILD}; it has no qwen4_moe support." >&2
  exit 1
fi

if [[ ! -d "${ENGINE_DIR}/.git" ]]; then
  echo "→ Cloning ${LLAMACPP_URL} @ ${LLAMACPP_REF}"
  git clone --filter=blob:none "${LLAMACPP_URL}" "${ENGINE_DIR}"
  git -C "${ENGINE_DIR}" checkout "${LLAMACPP_REF}"
else
  echo "→ llama.cpp already cloned at ${ENGINE_DIR}"
fi

BIN="${ENGINE_DIR}/build/bin/llama-server"
if [[ ! -x "${BIN}" ]]; then
  echo "→ Building llama-server (Metal) — this takes a few minutes"
  cmake -B "${ENGINE_DIR}/build" -S "${ENGINE_DIR}" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
  cmake --build "${ENGINE_DIR}/build" --config Release -j "$(sysctl -n hw.ncpu)" --target llama-server
else
  echo "→ llama-server already built: ${BIN}"
fi
"${BIN}" --version 2>&1 | head -2 || true

# A CPU-only build would be far too slow; an earlier stack hit a stock build
# that registered no Metal device on this M5 Max, so check instead of assuming.
if ! "${BIN}" --list-devices 2>&1 | grep -qiE "metal|mtl"; then
  echo "WARNING: this llama-server build lists no Metal device:" >&2
  "${BIN}" --list-devices 2>&1 | sed 's/^/    /' >&2 || true
  echo "         It will run on CPU. Try another Q4U_LLAMACPP_REF (not below b${MIN_BUILD})." >&2
fi

if [[ "${BUILD_ONLY}" == true ]]; then
  echo "✅ llama.cpp built (no model pull). Re-run without --build-only to fetch weights."
  exit 0
fi

if ! command -v hf >/dev/null 2>&1; then
  if [[ ! -d "${VENV_DIR}" ]]; then python3 -m venv "${VENV_DIR}"; fi
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  python3 -m pip install -q --upgrade "huggingface_hub[cli]" >/dev/null
fi
mkdir -p "${MODELS_DIR}"

echo "→ Downloading ${GGUF_FILE}"
hf download "${HF_REPO}" "${GGUF_FILE}" --local-dir "${MODELS_DIR}"

MMPROJ_PATH=""
if [[ "${WITH_MMPROJ}" == true ]]; then
  echo "→ Downloading ${MMPROJ_FILE} (vision encoder)"
  hf download "${HF_REPO}" "${MMPROJ_FILE}" --local-dir "${MODELS_DIR}"
  MMPROJ_PATH="${MODELS_DIR}/${MMPROJ_FILE}"
fi

MTP_PATH=""
if [[ "${WITH_MTP}" == true ]]; then
  echo "→ Downloading ${MTP_FILE} (MTP draft head for speculative decoding)"
  hf download "${HF_REPO}" "${MTP_FILE}" --local-dir "${MODELS_DIR}"
  MTP_PATH="${MODELS_DIR}/${MTP_FILE}"
fi

cat > "${SCRIPT_DIR}/.qwen4unc_config" << EOF
# Written by 1_setup_download.sh — do not edit manually
HF_REPO="${HF_REPO}"
QUANT="${QUANT}"
GGUF_FILE="${GGUF_FILE}"
MODEL_PATH="${MODEL_PATH}"
MMPROJ_PATH="${MMPROJ_PATH}"
MTP_PATH="${MTP_PATH}"
EOF

echo "✅ Ready. Start the server with: ./2_start_llama.sh"
echo "   Model: ${MODEL_PATH}"
