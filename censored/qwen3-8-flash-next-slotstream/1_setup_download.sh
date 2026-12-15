#!/usr/bin/env bash
# =============================================================================
# 1_setup_download.sh — Install pinned Slotstream and optionally pull weights
#
# Pins Slotstream v0.2.30 (arm64 tarball + sha256 from the GitHub release).
# Does not use upstream install.sh: that script offers to start `serve` on
# :11434, which is Ollama's port in this repo.
#
# The binary lands in ~/.slotstream/bin. Weights (~105 GB) are not downloaded
# unless you pass --pull.
#
#   ./1_setup_download.sh
#   ./1_setup_download.sh --pull
#   ./1_setup_download.sh --pull --verify
# =============================================================================
set -euo pipefail

VERSION="v0.2.30"
SHA256="e7a3e6532ae0931ea3538abe1974dead0fc741d9d8a529e1f02517b7ac78335c"
BASE="https://github.com/carloslfu/slotstream/releases/download/${VERSION}"
ROOT="${SLOTSTREAM_ROOT_DIR:-${HOME}/.slotstream}"
BIN_DIR="${ROOT}/bin"
DO_PULL=false
DO_VERIFY=false

for arg in "$@"; do
    case "$arg" in
        --pull) DO_PULL=true ;;
        --verify) DO_VERIFY=true ;;
        --help|-h)
            sed -n '3,16p' "$0" | sed 's/^# \?//'
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument '${arg}'. Use --help."
            exit 1
            ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "ERROR: Slotstream needs an Apple Silicon Mac (got $(uname -s) $(uname -m))."
    exit 1
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "→ Downloading Slotstream ${VERSION} ..."
curl -fL --retry 3 -o "${TMP}/slotstream.tar.gz" "${BASE}/slotstream-arm64.tar.gz"
GOT="$(shasum -a 256 "${TMP}/slotstream.tar.gz" | awk '{print $1}')"
if [[ "${GOT}" != "${SHA256}" ]]; then
    echo "ERROR: sha256 mismatch (got ${GOT}, want ${SHA256})"
    exit 1
fi

mkdir -p "${TMP}/stage"
tar xzf "${TMP}/slotstream.tar.gz" -C "${TMP}/stage"
test -s "${TMP}/stage/slotstream"
test -s "${TMP}/stage/mlx.metallib"
chmod +x "${TMP}/stage/slotstream"

RELEASE_DIR="${ROOT}/releases/${SHA256}"
mkdir -p "${ROOT}/releases"
if [[ -d "${RELEASE_DIR}" ]]; then
    cmp -s "${TMP}/stage/slotstream" "${RELEASE_DIR}/slotstream" \
        && cmp -s "${TMP}/stage/mlx.metallib" "${RELEASE_DIR}/mlx.metallib" \
        || {
            echo "ERROR: ${RELEASE_DIR} exists but does not match the pinned tarball."
            echo "Remove that directory and rerun."
            exit 1
        }
else
    mv "${TMP}/stage" "${RELEASE_DIR}"
fi

ln -sfn "releases/${SHA256}" "${ROOT}/.bin.next"
if [[ -L "${BIN_DIR}" || ! -e "${BIN_DIR}" ]]; then
    mv -fh "${ROOT}/.bin.next" "${BIN_DIR}"
else
    echo "ERROR: ${BIN_DIR} exists and is not a symlink. Move it aside and rerun."
    rm -f "${ROOT}/.bin.next"
    exit 1
fi

SLOTSTREAM="${BIN_DIR}/slotstream"
echo "→ Installed $("${SLOTSTREAM}" --version) at ${BIN_DIR}"

if [[ -d /usr/local/bin && -w /usr/local/bin ]]; then
    cat > /usr/local/bin/slotstream <<'EOF'
#!/bin/sh
exec "$HOME/.slotstream/bin/slotstream" "$@"
EOF
    chmod +x /usr/local/bin/slotstream
    echo "→ Linked /usr/local/bin/slotstream"
else
    echo "→ /usr/local/bin is not writable. Start scripts call ${SLOTSTREAM} directly."
fi

echo "→ doctor (does not load the model):"
"${SLOTSTREAM}" doctor || true

if [[ "${DO_PULL}" == true ]]; then
    echo "→ Pulling qwen3.8-flash-next:4bit (~105 GB, resumable) ..."
    if [[ "${DO_VERIFY}" == true ]]; then
        "${SLOTSTREAM}" pull --verify
    fi
    "${SLOTSTREAM}" pull
    echo "→ Weights are under ~/.slotstream/models/qwen38-flash-next-mlx-4bit"
else
    echo ""
    echo "Binary only. Download the 105 GB checkpoint when you want to serve:"
    echo "  ./1_setup_download.sh --pull"
    echo "Then: ./2_start_slotstream.sh"
fi
