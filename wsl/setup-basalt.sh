#!/usr/bin/env bash
set -euo pipefail

# One-shot WSL2 setup for Basalt (https://github.com/jesdga95/basalt),
# a Blackwell-native (sm_120) local inference engine with NVFP4/MXFP8 kernels
# and built-in DSpark speculative drafting for Inkling 2 Mini & Qwen4-35B-A3B.
#
# Requirements:
#   - NVIDIA Blackwell GPU (compute capability 12.0 / 12.1)
#   - Ubuntu 24.04+ in WSL2 (glibc >= 2.38, GLIBCXX_3.4.32) for prebuilt archive
#   - CUDA 13 toolkit / libcublas.so.13 and NVIDIA driver R580+
#
# Usage:
#   bash wsl/setup-basalt.sh                  # installs Basalt + runs `basalt doctor`
#   bash wsl/setup-basalt.sh --start          # also downloads & starts basalt-inkling2 + verifies

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
INSTALL_DIR="${HOME}/.local/share/fury-llm"
BIN_DIR="${HOME}/.local/bin"

# shellcheck disable=SC1091
source "${REPO_DIR}/configs/models.env"
[[ -f "${HOME}/.config/fury-llm/overrides.env" ]] && source "${HOME}/.config/fury-llm/overrides.env"

START_AFTER=0
START_PROFILE="basalt-inkling2"
FORCE_INSTALL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --start)
            START_AFTER=1
            shift
            ;;
        --profile)
            START_PROFILE="${2:-basalt-inkling2}"
            shift 2
            ;;
        --force)
            FORCE_INSTALL=1
            shift
            ;;
        *)
            echo "Unknown option: $1 (supported: --start, --profile <basalt-inkling2|basalt-qwen4>, --force)" >&2
            exit 1
            ;;
    esac
done

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[1;32m[OK]\033[0m %s\n' "$*"; }
warn() { printf '    \033[1;33m[WARN]\033[0m %s\n' "$*"; }
err()  { printf '    \033[1;31m[ERR]\033[0m %s\n' "$*" >&2; }

# ---------------------------------------------------------------------------
# 1. Preflight checks: Blackwell sm_120, glibc >= 2.38, CUDA 13 cuBLAS
# ---------------------------------------------------------------------------
log "Checking Basalt hardware & OS requirements (Blackwell sm_120 + glibc >= 2.38 + CUDA 13)"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    err "nvidia-smi not found in WSL2. Install the NVIDIA R580+ driver on Windows first."
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)
COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | xargs || true)
ok "Detected GPU: ${GPU_NAME} (compute capability: ${COMPUTE_CAP:-unknown})"

if [[ "${COMPUTE_CAP}" != "12.0" && "${COMPUTE_CAP}" != "12.1" ]]; then
    err "Basalt is strictly Blackwell-only (requires compute capability 12.0 or 12.1; detected '${COMPUTE_CAP:-unknown}' on ${GPU_NAME})."
    echo "    On non-Blackwell GPUs, use the llama.cpp profiles instead:" >&2
    echo "      fury-llm start inkling2-iq3   # Inkling 2 Mini GGUF via llama.cpp" >&2
    echo "      fury-llm start qwen35         # Qwen3.5-35B-A3B GGUF via llama.cpp" >&2
    exit 2
fi

GLIBC_VER=$(ldd --version 2>/dev/null | head -n1 | grep -oE '[0-9]+\.[0-9]+$' || echo "0.0")
GLIBC_OK=$(python3 -c "v=tuple(int(x) for x in '${GLIBC_VER}'.split('.')); print(1 if v >= (2, 38) else 0)" 2>/dev/null || echo "0")
if [[ "${GLIBC_OK}" != "1" ]]; then
    err "Basalt prebuilt Linux archives require glibc >= 2.38 (Ubuntu 24.04+). Detected glibc ${GLIBC_VER}."
    echo "    Upgrade WSL distro to Ubuntu 24.04 (wsl --install -d Ubuntu-24.04) or build Basalt from source with GCC 13+." >&2
    exit 2
fi
ok "glibc ${GLIBC_VER} >= 2.38 (Ubuntu 24.04+ compatible)."

# Ensure CUDA 13 libcublas.so.13 is discoverable if installed in /usr/local/cuda*
CUBLAS_FOUND=""
for p in /usr/local/cuda/lib64/libcublas.so.13 /usr/local/cuda-13*/lib64/libcublas.so.13 /usr/lib/x86_64-linux-gnu/libcublas.so.13; do
    if [[ -e "$p" ]]; then
        CUBLAS_FOUND="$p"
        break
    fi
done
if [[ -z "${CUBLAS_FOUND}" ]]; then
    warn "libcublas.so.13 not found yet. Basalt requires CUDA 13 toolkit (libcublas.so.13)."
    echo "    If 'basalt doctor' reports missing cuBLAS 13, install CUDA 13 toolkit in WSL2:"
    echo "      wget -qO /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb"
    echo "      sudo dpkg -i /tmp/cuda-keyring.deb && sudo apt-get update && sudo apt-get install -y cuda-toolkit"
else
    ok "Found CUDA 13 cuBLAS: ${CUBLAS_FOUND}"
fi

# ---------------------------------------------------------------------------
# 2. Install updated fury-llm CLI, models.env, verify.py
# ---------------------------------------------------------------------------
log "Updating fury-llm CLI & configs in ${INSTALL_DIR}"
mkdir -p "${INSTALL_DIR}" "${BIN_DIR}"
cp "${REPO_DIR}/configs/models.env" "${INSTALL_DIR}/models.env"
cp "${REPO_DIR}/wsl/fury-llm" "${INSTALL_DIR}/fury-llm"
cp "${REPO_DIR}/wsl/verify.py" "${INSTALL_DIR}/verify.py"
chmod +x "${INSTALL_DIR}/fury-llm" "${INSTALL_DIR}/verify.py"
ln -sf "${INSTALL_DIR}/fury-llm" "${BIN_DIR}/fury-llm"
export PATH="${BIN_DIR}:${HOME}/.local/bin:${PATH}"
ok "Updated fury-llm."

# ---------------------------------------------------------------------------
# 3. Ensure uv is installed (Basalt's server venv manager)
# ---------------------------------------------------------------------------
log "Ensuring uv is installed"
if ! command -v uv >/dev/null 2>&1; then
    curl -4 -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
ok "uv available: $(command -v uv)"

# ---------------------------------------------------------------------------
# 4. Download & unpack Basalt Linux x64 release archive
# ---------------------------------------------------------------------------
ARCHIVE_NAME="basalt-${BASALT_RELEASE_TAG}-linux-x64.tar.gz"
ARCHIVE_URL="https://github.com/jesdga95/basalt/releases/download/${BASALT_RELEASE_TAG}/${ARCHIVE_NAME}"

if [[ "${FORCE_INSTALL}" -eq 1 || ! -x "${BASALT_DIR}/bin/basalt" ]]; then
    log "Downloading Basalt ${BASALT_RELEASE_TAG} (${ARCHIVE_NAME})"
    TMP_TGZ="/tmp/${ARCHIVE_NAME}"
    curl -4 -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "${TMP_TGZ}" "${ARCHIVE_URL}"

    TMP_EXTRACT="/tmp/basalt-extract-$$"
    rm -rf "${TMP_EXTRACT}"
    mkdir -p "${TMP_EXTRACT}"
    tar -xzf "${TMP_TGZ}" -C "${TMP_EXTRACT}"
    rm -f "${TMP_TGZ}"

    # Handle either top-level folder inside tarball or flat archive
    EXTRACTED_ROOT="${TMP_EXTRACT}"
    SUBDIR=$(find "${TMP_EXTRACT}" -mindepth 1 -maxdepth 1 -type d | head -n1 || true)
    if [[ -n "${SUBDIR}" && -x "${SUBDIR}/bin/basalt" ]]; then
        EXTRACTED_ROOT="${SUBDIR}"
    fi

    rm -rf "${BASALT_DIR}"
    mkdir -p "$(dirname "${BASALT_DIR}")"
    mv "${EXTRACTED_ROOT}" "${BASALT_DIR}"
    rm -rf "${TMP_EXTRACT}"
    ok "Installed Basalt ${BASALT_RELEASE_TAG} -> ${BASALT_DIR}"
else
    ok "Basalt already installed at ${BASALT_DIR} (pass --force to reinstall)"
fi

# ---------------------------------------------------------------------------
# 5. Create Basalt's Python server venv via uv sync & run basalt doctor
# ---------------------------------------------------------------------------
log "Syncing Basalt Python server environment (uv sync)"
(cd "${BASALT_DIR}" && uv sync)
ok "Basalt Python server venv ready."

log "Running basalt doctor"
EXTRA_LD=""
for d in /usr/local/cuda/lib64 /usr/local/cuda-13*/lib64; do
    [[ -d "$d" ]] && EXTRA_LD="${d}:${EXTRA_LD}"
done
LD_LIBRARY_PATH="${EXTRA_LD}${LD_LIBRARY_PATH:-}" "${BASALT_DIR}/bin/basalt" doctor || {
    warn "'basalt doctor' reported warnings/errors above. Fix any missing CUDA 13 / driver items before serving."
}

if [[ "${START_AFTER}" -eq 1 ]]; then
    log "Starting ${START_PROFILE} and running verification"
    fury-llm start "${START_PROFILE}"
    fury-llm verify
fi

echo ""
echo "=================================================================="
ok "Basalt ${BASALT_RELEASE_TAG} setup complete!"
echo "=================================================================="
echo ""
echo "Start Inkling 2 Mini (NVFP4/MXFP8 + DSpark drafter, ~2,400 tok/s prompt read):"
echo "  fury-llm start basalt-inkling2 && fury-llm verify"
echo ""
echo "Or Qwen4-35B-A3B on Basalt:"
echo "  fury-llm start basalt-qwen4 && fury-llm verify"
echo ""
echo "Then launch OpenCode as usual (same http://127.0.0.1:8080/v1 alias 'local-coder'):"
echo "  fury-llm opencode"
echo ""
