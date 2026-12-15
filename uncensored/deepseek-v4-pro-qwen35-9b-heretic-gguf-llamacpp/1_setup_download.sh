#!/usr/bin/env bash
# 1_setup_download.sh — Build llama.cpp (Metal) + fetch the Heretic 9B GGUF.
#
# Tweet: https://x.com/0x0SojalSec/status/2119172737608634811
# Source weights (BF16, ~19 GB, not what the 5.6 GB claim refers to):
#   https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic
# The 5.6 GB file is mradermacher Q4_K_S. Default pull is the imatrix twin
# (same quant, better quality) from the i1 repo. Pass --static for the
# non-imatrix file the size claim matches.
#
# Architecture is qwen35 (Qwen3.5-9B distilled from DeepSeek-V4-Pro, then
# Heretic). Same PrismML llama.cpp pin as the OrcaSAQ stack: stock ggml-org
# master registered no Metal device on this M5 Max.
#
# Usage:
#   ./1_setup_download.sh                 # i1 Q4_K_S (~5.6 GB class)
#   ./1_setup_download.sh q4m             # i1 Q4_K_M
#   ./1_setup_download.sh iq4             # i1 IQ4_XS
#   ./1_setup_download.sh q5|q6           # i1 Q5_K_M / Q6_K
#   ./1_setup_download.sh --static q4s    # non-imatrix Q4_K_S (the ~5.6 GB file)
#   ./1_setup_download.sh --static q8     # non-imatrix Q8_0
#   ./1_setup_download.sh --mmproj        # also pull static mmproj-Q8_0 (vision)
#   ./1_setup_download.sh --build-only    # llama-server only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="${SCRIPT_DIR}/engine"
MODELS_DIR="${SCRIPT_DIR}/models"
VENV_DIR="${SCRIPT_DIR}/venv"
LLAMACPP_URL="${DSV4P_LLAMACPP_URL:-https://github.com/PrismML-Eng/llama.cpp.git}"
LLAMACPP_REF="${DSV4P_LLAMACPP_REF:-prism-b10743-adfffbe}"

I1_REPO="mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-i1-GGUF"
STATIC_REPO="mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF"
STEM="DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic"

QUANT="q4s"
PACK="i1"
BUILD_ONLY=false
WITH_MMPROJ=false

args=("$@")
for ((i=0; i<${#args[@]}; )); do
  case "${args[$i]}" in
    q4s|q4m|iq4|q5|q6|q8) QUANT="${args[$i]}"; ((i+=1)) ;;
    --static) PACK="static"; ((i+=1)) ;;
    --i1) PACK="i1"; ((i+=1)) ;;
    --mmproj) WITH_MMPROJ=true; ((i+=1)) ;;
    --build-only) BUILD_ONLY=true; ((i+=1)) ;;
    --help|-h)
      sed -n '3,22p' "$0" | sed 's/^# \?//'
      exit 0
      ;;
    *) echo "unknown arg: ${args[$i]}" >&2; exit 2 ;;
  esac
done

if [[ "${PACK}" == "i1" && "${QUANT}" == "q8" ]]; then
  echo "ERROR: Q8_0 is only in the static repo. Re-run with: ./1_setup_download.sh --static q8" >&2
  exit 2
fi

case "${QUANT}" in
  q4s) SUFFIX="Q4_K_S"; DESC="Q4_K_S (~5.6 GB; tweet size)" ;;
  q4m) SUFFIX="Q4_K_M"; DESC="Q4_K_M (~5.9 GB)" ;;
  iq4) SUFFIX="IQ4_XS"; DESC="IQ4_XS (~5.5 GB)" ;;
  q5)  SUFFIX="Q5_K_M"; DESC="Q5_K_M (~6.7 GB)" ;;
  q6)  SUFFIX="Q6_K";   DESC="Q6_K (~7.7 GB)" ;;
  q8)  SUFFIX="Q8_0";   DESC="Q8_0 (~9.9 GB)" ;;
esac

if [[ "${PACK}" == "i1" ]]; then
  HF_REPO="${I1_REPO}"
  GGUF_FILE="${STEM}.i1-${SUFFIX}.gguf"
else
  HF_REPO="${STATIC_REPO}"
  GGUF_FILE="${STEM}.${SUFFIX}.gguf"
fi
MODEL_PATH="${MODELS_DIR}/${GGUF_FILE}"

echo "=== DeepSeek-V4-Pro-Qwen3.5-9B Heretic (GGUF / llama.cpp) setup ==="
echo "→ pack ${PACK} | ${DESC}"
echo "→ ${HF_REPO} / ${GGUF_FILE}"
for tool in git cmake clang; do command -v "$tool" >/dev/null || { echo "ERROR: $tool missing" >&2; exit 1; }; done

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

if [[ "${BUILD_ONLY}" == true ]]; then
  echo "✅ llama.cpp built (no model pull). Re-run without --build-only to fetch weights."
  exit 0
fi

if [[ ! -d "${VENV_DIR}" ]]; then python3 -m venv "${VENV_DIR}"; fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python3 -m pip install -q --upgrade "huggingface_hub[cli]" >/dev/null
mkdir -p "${MODELS_DIR}"

echo "→ Downloading ${GGUF_FILE} from ${HF_REPO}"
hf download "${HF_REPO}" "${GGUF_FILE}" --local-dir "${MODELS_DIR}"

MMPROJ_PATH=""
if [[ "${WITH_MMPROJ}" == true ]]; then
  MMPROJ_FILE="${STEM}.mmproj-Q8_0.gguf"
  echo "→ Downloading ${MMPROJ_FILE} from ${STATIC_REPO}"
  hf download "${STATIC_REPO}" "${MMPROJ_FILE}" --local-dir "${MODELS_DIR}"
  MMPROJ_PATH="${MODELS_DIR}/${MMPROJ_FILE}"
fi

cat > "${SCRIPT_DIR}/.dsv4p9b_config" << EOF
# Written by 1_setup_download.sh — do not edit manually
HF_REPO="${HF_REPO}"
PACK="${PACK}"
QUANT="${QUANT}"
GGUF_FILE="${GGUF_FILE}"
MODEL_PATH="${MODEL_PATH}"
MMPROJ_PATH="${MMPROJ_PATH}"
EOF

echo "✅ Ready. Start the server with: ./2_start_llama.sh"
echo "   Model: ${MODEL_PATH}"
