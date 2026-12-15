#!/usr/bin/env bash
# 1_setup_download.sh — Build mainline llama.cpp (Metal) + fetch an Inkling 2 Mini GGUF.
#
# Model: https://huggingface.co/thinkingmachines/Inkling-2-Mini (Apache-2.0)
#   26.4B looped MoE (3.4B active; layers 6-17 run three times per token), text +
#   image in, text out. model_type inkling2_loop.
#
# Engine: mainline ggml-org/llama.cpp. Inkling 2 Mini landed in #32694, and #32704
# (builds from b12611 on) fixes the per-expert NVFP4 scales on the 2nd and 3rd loop
# passes. Older builds load the file and give WRONG output (perplexity ~130 instead
# of ~7.65) with no error, so the pin below must not go under b12611. Homebrew's
# llama.cpp 0.7.0 on this machine predates all of that; this stack builds its own.
#
# Weights:
#   default  ggml-org IQ4_NL (17.6 GB): 4-bit experts in layers 0-19, rest Q8_0
#   q8       ggml-org Q8_0 (27.8 GB), near-lossless
#   ud-q4    unsloth Mainline_Support UD-Q4_K_M (16.6 GB)
#   ud-q8    unsloth Mainline_Support UD-Q8_K_XL (22.9 GB)
# unsloth's root GGUFs use their own looped layout and do NOT load in mainline;
# only the Mainline_Support files do. They ship as `.gguf_file` on purpose and are
# renamed to `.gguf` here.
#
# Usage:
#   ./1_setup_download.sh                 # build + IQ4_NL + vision projector
#   ./1_setup_download.sh q8|ud-q4|ud-q8  # another quant
#   ./1_setup_download.sh --no-mmproj     # text only (skip the vision projector)
#   ./1_setup_download.sh --build-only    # llama-server only, no weights
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="${SCRIPT_DIR}/engine"
MODELS_DIR="${SCRIPT_DIR}/models"
VENV_DIR="${SCRIPT_DIR}/venv"
LLAMACPP_URL="${INK2M_LLAMACPP_URL:-https://github.com/ggml-org/llama.cpp.git}"
# b12651 (2026-11-23) includes #32694, #32704 and the chat parser fix #32833.
LLAMACPP_REF="${INK2M_LLAMACPP_REF:-b12651}"
MIN_BUILD=12611

GGML_REPO="ggml-org/Inkling-2-Mini-GGUF"
UNSLOTH_REPO="unsloth/Inkling-2-Mini-GGUF"
MMPROJ_FILE="mmproj-Inkling-2-Mini-Q8_0.gguf"

QUANT="iq4"
BUILD_ONLY=false
WITH_MMPROJ=true

args=("$@")
for ((i=0; i<${#args[@]}; )); do
  case "${args[$i]}" in
    iq4|q8|ud-q4|ud-q8) QUANT="${args[$i]}"; ((i+=1)) ;;
    --mmproj) WITH_MMPROJ=true; ((i+=1)) ;;
    --no-mmproj) WITH_MMPROJ=false; ((i+=1)) ;;
    --build-only) BUILD_ONLY=true; ((i+=1)) ;;
    --help|-h)
      sed -n '2,27p' "$0" | sed -E 's/^# ?//'
      exit 0
      ;;
    *) echo "unknown arg: ${args[$i]}" >&2; exit 2 ;;
  esac
done

# REMOTE_FILE is the path inside the HF repo; GGUF_FILE is the local name.
case "${QUANT}" in
  iq4)   HF_REPO="${GGML_REPO}";    REMOTE_FILE="Inkling-2-Mini-IQ4_NL.gguf"
         GGUF_FILE="Inkling-2-Mini-IQ4_NL.gguf";    DESC="IQ4_NL (17.6 GB)" ;;
  q8)    HF_REPO="${GGML_REPO}";    REMOTE_FILE="Inkling-2-Mini-Q8_0.gguf"
         GGUF_FILE="Inkling-2-Mini-Q8_0.gguf";      DESC="Q8_0 (27.8 GB)" ;;
  ud-q4) HF_REPO="${UNSLOTH_REPO}"; REMOTE_FILE="Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file"
         GGUF_FILE="Inkling-2-Mini-UD-Q4_K_M.gguf"; DESC="UD-Q4_K_M, mainline layout (16.6 GB)" ;;
  ud-q8) HF_REPO="${UNSLOTH_REPO}"; REMOTE_FILE="Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file"
         GGUF_FILE="Inkling-2-Mini-UD-Q8_K_XL.gguf"; DESC="UD-Q8_K_XL, mainline layout (22.9 GB)" ;;
esac
MODEL_PATH="${MODELS_DIR}/${GGUF_FILE}"

echo "=== Inkling 2 Mini (GGUF / llama.cpp) setup ==="
echo "→ ${DESC}"
echo "→ ${HF_REPO} / ${REMOTE_FILE}"
for tool in git cmake clang; do command -v "$tool" >/dev/null || { echo "ERROR: $tool missing" >&2; exit 1; }; done

# Refuse a pin that predates the loop-scale fix: it would serve wrong tokens silently.
if [[ "${LLAMACPP_REF}" =~ ^b([0-9]+)$ ]] && (( BASH_REMATCH[1] < MIN_BUILD )); then
  echo "ERROR: llama.cpp ${LLAMACPP_REF} is older than b${MIN_BUILD}; Inkling 2 Mini gives wrong output there." >&2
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

# The DeepSeek 9B stack found that a stock ggml-org build registered no Metal
# device on this M5 Max. Check instead of assuming: a CPU-only server would run
# this model far too slowly to be useful.
if ! "${BIN}" --list-devices 2>&1 | grep -qiE "metal|mtl"; then
  echo "WARNING: this llama-server build lists no Metal device:" >&2
  "${BIN}" --list-devices 2>&1 | sed 's/^/    /' >&2 || true
  echo "         It will run on CPU. Try a newer INK2M_LLAMACPP_REF (not below b${MIN_BUILD})." >&2
fi

if [[ "${BUILD_ONLY}" == true ]]; then
  echo "✅ llama.cpp built (no model pull). Re-run without --build-only to fetch weights."
  exit 0
fi

if [[ ! -d "${VENV_DIR}" ]]; then python3 -m venv "${VENV_DIR}"; fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python3 -m pip install -q --upgrade "huggingface_hub[cli]" >/dev/null
mkdir -p "${MODELS_DIR}"

if [[ -f "${MODEL_PATH}" ]]; then
  echo "→ Already have ${GGUF_FILE}"
else
  echo "→ Downloading ${REMOTE_FILE} from ${HF_REPO}"
  hf download "${HF_REPO}" "${REMOTE_FILE}" --local-dir "${MODELS_DIR}"
  if [[ "${MODELS_DIR}/${REMOTE_FILE}" != "${MODEL_PATH}" ]]; then
    mv "${MODELS_DIR}/${REMOTE_FILE}" "${MODEL_PATH}"   # .gguf_file -> .gguf
    rmdir "${MODELS_DIR}/Mainline_Support" 2>/dev/null || true
  fi
fi

MMPROJ_PATH=""
if [[ "${WITH_MMPROJ}" == true ]]; then
  echo "→ Downloading ${MMPROJ_FILE} from ${GGML_REPO} (vision projector)"
  hf download "${GGML_REPO}" "${MMPROJ_FILE}" --local-dir "${MODELS_DIR}"
  MMPROJ_PATH="${MODELS_DIR}/${MMPROJ_FILE}"
fi

cat > "${SCRIPT_DIR}/.inkling2mini_config" << EOF
# Written by 1_setup_download.sh — do not edit manually
HF_REPO="${HF_REPO}"
QUANT="${QUANT}"
GGUF_FILE="${GGUF_FILE}"
MODEL_PATH="${MODEL_PATH}"
MMPROJ_PATH="${MMPROJ_PATH}"
EOF

echo "✅ Ready. Start the server with: ./2_start_llama.sh"
echo "   Model: ${MODEL_PATH}"
