#!/usr/bin/env bash
set -euo pipefail

# WSL2 setup script for HP ZBook Fury (64GB RAM, 16GB RTX PRO 4000 Blackwell).
# Installs CUDA Toolkit (without Linux GPU driver), builds llama.cpp natively
# for Blackwell (sm_120) with FlashAttention all-quants, installs OpenCode TUI,
# installs the `fury-llm` launcher, and runs verification.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

INSTALL_DIR="${HOME}/.local/share/fury-llm"
BIN_DIR="${HOME}/.local/bin"
CONFIG_DIR="${HOME}/.config/fury-llm"
STATE_DIR="${HOME}/.local/state/fury-llm"
LLAMA_SRC_DIR="${HOME}/src/llama.cpp"

MODEL_CHOICE="qwen35"
SKIP_VERIFY=0
SKIP_BUILD=0
SKIP_WINDOWS=0
NEEDS_WSL_RESTART=0
ROO_IMPORT_WIN_PATH=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            MODEL_CHOICE="${2:-qwen35}"
            shift 2
            ;;
        --skip-verify)
            SKIP_VERIFY=1
            shift
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        --skip-windows)
            SKIP_WINDOWS=1
            shift
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[1;32m[OK]\033[0m %s\n' "$*"; }
warn() { printf '    \033[1;33m[WARN]\033[0m %s\n' "$*"; }
err()  { printf '    \033[1;31m[ERR]\033[0m %s\n' "$*" >&2; }

# ---------------------------------------------------------------------------
# 1. Preflight checks: WSL2 RAM & GPU passthrough
# ---------------------------------------------------------------------------
log "Checking WSL2 hardware visibility (RAM + NVIDIA GPU)"

MEM_GB=$(awk '/MemTotal/ { printf "%d", $2 / 1024 / 1024 }' /proc/meminfo)
if [[ "${MEM_GB}" -lt 40 ]]; then
    warn "WSL2 currently sees ${MEM_GB} GB RAM (expected ~48 GB). Re-run setup.ps1 or run 'wsl --shutdown' on Windows so .wslconfig takes effect."
else
    ok "WSL2 sees ${MEM_GB} GB system RAM."
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
    err "nvidia-smi is not available inside WSL2. Install the latest NVIDIA Windows driver on the host first."
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)
GPU_VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | xargs)
COMPUTE_CAP_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | xargs || true)
CUDA_ARCH=$(echo "${COMPUTE_CAP_RAW}" | tr -d '.')
if [[ -z "${CUDA_ARCH}" || ! "${CUDA_ARCH}" =~ ^[0-9]+$ ]]; then
    warn "Could not parse CUDA compute capability ('${COMPUTE_CAP_RAW}'); falling back to CMake 'native'."
    CUDA_ARCH="native"
elif [[ "${CUDA_ARCH}" == "120" ]]; then
    # Use sm_120a on Blackwell so native block-scaled FP4/MXFP4 Tensor Core kernels compile in
    CUDA_ARCH="120a"
fi

ok "GPU: ${GPU_NAME} | VRAM: ${GPU_VRAM_MB} MiB | Compute Capability: ${COMPUTE_CAP_RAW:-unknown} (CMake arch=${CUDA_ARCH})"

# ---------------------------------------------------------------------------
# 1b. Optional Windows-side conveniences via WSL interop (zero Windows git/PS needed)
# ---------------------------------------------------------------------------
if [[ "${SKIP_WINDOWS}" -eq 0 ]]; then
    log "Configuring Windows .wslconfig & VS Code extensions via WSL interop (non-fatal if blocked by IT)"
    WIN_HOME_RAW=""
    if command -v cmd.exe >/dev/null 2>&1; then
        WIN_HOME_RAW=$(cmd.exe /c "echo %USERPROFILE%" 2>/dev/null | tr -d '\r' | tail -n1 || true)
    fi
    WIN_HOME_WSL=""
    if [[ -n "${WIN_HOME_RAW}" && "${WIN_HOME_RAW}" != "%USERPROFILE%" ]] && command -v wslpath >/dev/null 2>&1; then
        WIN_HOME_WSL=$(wslpath -u "${WIN_HOME_RAW}" 2>/dev/null || true)
    fi

    if [[ -n "${WIN_HOME_WSL}" && -d "${WIN_HOME_WSL}" ]]; then
        WIN_WSLCONFIG="${WIN_HOME_WSL}/.wslconfig"
        TEMPLATE_WSLCONFIG="${REPO_DIR}/configs/wslconfig.template"
        if [[ -f "${WIN_WSLCONFIG}" ]] && cmp -s "${WIN_WSLCONFIG}" "${TEMPLATE_WSLCONFIG}"; then
            ok "Windows .wslconfig already configured (${WIN_HOME_RAW}\\.wslconfig)."
        else
            if [[ -f "${WIN_WSLCONFIG}" ]]; then
                cp "${WIN_WSLCONFIG}" "${WIN_WSLCONFIG}.bak.$(date +%Y%m%d-%H%M%S)" || true
            fi
            if cp "${TEMPLATE_WSLCONFIG}" "${WIN_WSLCONFIG}" 2>/dev/null; then
                ok "Wrote 48GB WSL2 config to ${WIN_HOME_RAW}\\.wslconfig"
                if [[ "${MEM_GB}" -lt 40 ]]; then
                    NEEDS_WSL_RESTART=1
                    warn "WSL currently sees ${MEM_GB} GB RAM. Run 'wsl --shutdown' in Windows Terminal/PowerShell once after setup finishes so the 48GB cap activates."
                fi
            else
                warn "Could not write ${WIN_WSLCONFIG} (permissions/IT policy). You can copy configs/wslconfig.template manually if needed."
            fi
        fi

        # Copy Roo Code settings JSON to Windows Downloads for 1-click import in VS Code
        if [[ -d "${WIN_HOME_WSL}/Downloads" ]]; then
            if cp "${REPO_DIR}/configs/roo-code-settings.json" "${WIN_HOME_WSL}/Downloads/roo-code-settings.json" 2>/dev/null; then
                ROO_IMPORT_WIN_PATH="${WIN_HOME_RAW}\\Downloads\\roo-code-settings.json"
                ok "Copied Roo Code import profile to ${ROO_IMPORT_WIN_PATH}"
            fi
        fi
    else
        warn "Could not resolve Windows %USERPROFILE% via WSL interop (skipping .wslconfig / Downloads copy)."
    fi

    if command -v code >/dev/null 2>&1; then
        for ext in ms-vscode-remote.remote-wsl rooveterinaryinc.roo-cline; do
            if code --install-extension "${ext}" --force >/dev/null 2>&1; then
                ok "Installed VS Code extension: ${ext}"
            else
                warn "Could not auto-install VS Code extension ${ext}; install it from VS Code Marketplace."
            fi
        done
    else
        warn "'code' CLI not on WSL PATH. Install 'Remote - WSL' and 'Roo Code' from the VS Code Marketplace."
    fi
fi

# ---------------------------------------------------------------------------
# 2. System build dependencies
# ---------------------------------------------------------------------------
log "Installing build dependencies via apt"
sudo apt-get update -y
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    pkg-config \
    libcurl4-openssl-dev \
    python3 \
    jq \
    ca-certificates
ok "Base build tools installed."

# ---------------------------------------------------------------------------
# 3. Ensure CUDA Toolkit for WSL2 (new enough for Blackwell sm_120 -> CUDA 12.8+)
# ---------------------------------------------------------------------------
ensure_cuda_path() {
    for d in /usr/local/cuda/bin /usr/local/cuda-13*/bin /usr/local/cuda-12*/bin; do
        if [[ -d "$d" && ":$PATH:" != *":$d:"* ]]; then
            export PATH="$d:$PATH"
        fi
    done
}
ensure_cuda_path

need_cuda_toolkit=0
if ! command -v nvcc >/dev/null 2>&1; then
    warn "nvcc not found in WSL2; will install NVIDIA CUDA Toolkit (wsl-ubuntu repo, toolkit only)."
    need_cuda_toolkit=1
else
    NVCC_VER=$(nvcc --version | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n1)
    NVCC_MAJOR="${NVCC_VER%%.*}"
    NVCC_MINOR="${NVCC_VER#*.}"
    ok "Found nvcc ${NVCC_VER} at $(command -v nvcc)"
    if [[ "${CUDA_ARCH}" =~ ^[0-9]+$ && "${CUDA_ARCH}" -ge 120 ]]; then
        if [[ "${NVCC_MAJOR}" -lt 12 || ( "${NVCC_MAJOR}" -eq 12 && "${NVCC_MINOR}" -lt 8 ) ]]; then
            warn "Blackwell (sm_${CUDA_ARCH}) requires CUDA Toolkit >= 12.8 (found ${NVCC_VER}). Upgrading cuda-toolkit..."
            need_cuda_toolkit=1
        fi
    fi
fi

if [[ "${need_cuda_toolkit}" -eq 1 ]]; then
    log "Installing NVIDIA CUDA Toolkit for WSL2 Ubuntu (without touching Windows GPU driver)"
    KEYRING_DEB="/tmp/cuda-keyring_1.1-1_all.deb"
    wget -qO "${KEYRING_DEB}" "https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb"
    sudo dpkg -i "${KEYRING_DEB}"
    rm -f "${KEYRING_DEB}"
    sudo apt-get update -y
    # IMPORTANT: Install ONLY cuda-toolkit inside WSL2, never the Linux `cuda` driver metapackage.
    sudo apt-get install -y cuda-toolkit
    ensure_cuda_path
    if ! command -v nvcc >/dev/null 2>&1; then
        err "nvcc still not found after installing cuda-toolkit."
        exit 1
    fi
    ok "Installed $(nvcc --version | grep release | xargs)"
fi

# Persist CUDA & ~/.local/bin in ~/.bashrc
if ! grep -q '# fury-llm PATH' "${HOME}/.bashrc" 2>/dev/null; then
    cat << 'EOF' >> "${HOME}/.bashrc"

# fury-llm PATH
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
EOF
    ok "Added ~/.local/bin and /usr/local/cuda/bin to ~/.bashrc"
fi

# ---------------------------------------------------------------------------
# 4. Clone / update and build llama.cpp natively for Blackwell + FA all quants
# ---------------------------------------------------------------------------
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    log "Building llama.cpp natively for CUDA arch=${CUDA_ARCH} (with FlashAttention all-quants + HF curl)"
    mkdir -p "$(dirname "${LLAMA_SRC_DIR}")"
    if [[ -d "${LLAMA_SRC_DIR}/.git" ]]; then
        echo "    Updating existing ${LLAMA_SRC_DIR}..."
        git -C "${LLAMA_SRC_DIR}" fetch --depth 1 origin master
        git -C "${LLAMA_SRC_DIR}" reset --hard origin/master
    else
        git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_SRC_DIR}"
    fi

    # Clean old CMake cache if CUDA arch changed
    rm -rf "${LLAMA_SRC_DIR}/build"

    cmake -S "${LLAMA_SRC_DIR}" -B "${LLAMA_SRC_DIR}/build" \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_FA=ON \
        -DGGML_CUDA_FA_ALL_QUANTS=ON \
        -DLLAMA_CURL=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        -DCMAKE_BUILD_TYPE=Release

    cmake --build "${LLAMA_SRC_DIR}/build" \
        --config Release \
        --target llama-server llama-cli llama-bench \
        -j"$(nproc)"

    ok "Built llama-server, llama-cli, llama-bench at ${LLAMA_SRC_DIR}/build/bin"
else
    log "Skipping llama.cpp build (--skip-build)"
fi

# ---------------------------------------------------------------------------
# 5. Install fury-llm CLI, profiles, and verify.py
# ---------------------------------------------------------------------------
log "Installing fury-llm launcher & verification scripts"
mkdir -p "${INSTALL_DIR}" "${BIN_DIR}" "${CONFIG_DIR}" "${STATE_DIR}"

cp "${REPO_DIR}/configs/models.env" "${INSTALL_DIR}/models.env"
cp "${REPO_DIR}/wsl/fury-llm" "${INSTALL_DIR}/fury-llm"
cp "${REPO_DIR}/wsl/verify.py" "${INSTALL_DIR}/verify.py"
chmod +x "${INSTALL_DIR}/fury-llm" "${INSTALL_DIR}/verify.py"

ln -sf "${INSTALL_DIR}/fury-llm" "${BIN_DIR}/fury-llm"
ln -sf "${LLAMA_SRC_DIR}/build/bin/llama-server" "${BIN_DIR}/llama-server"
ln -sf "${LLAMA_SRC_DIR}/build/bin/llama-cli" "${BIN_DIR}/llama-cli"
ln -sf "${LLAMA_SRC_DIR}/build/bin/llama-bench" "${BIN_DIR}/llama-bench"

export PATH="${BIN_DIR}:${PATH}"
ok "Installed fury-llm -> ${BIN_DIR}/fury-llm"

# ---------------------------------------------------------------------------
# 6. Install OpenCode TUI & pre-wire opencode.json
# ---------------------------------------------------------------------------
log "Installing OpenCode TUI & configuring ~/.config/opencode/opencode.json"
if ! command -v opencode >/dev/null 2>&1; then
    if curl -fsSL https://opencode.ai/v2/install | bash; then
        ok "Installed OpenCode (v2 installer)."
    elif curl -fsSL https://opencode.ai/install | bash; then
        ok "Installed OpenCode (standard installer)."
    else
        warn "Could not install OpenCode automatically. Install manually inside WSL with: curl -fsSL https://opencode.ai/install | bash"
    fi
else
    ok "OpenCode already installed: $(command -v opencode)"
fi

OPENCODE_CFG_DIR="${HOME}/.config/opencode"
OPENCODE_CFG_FILE="${OPENCODE_CFG_DIR}/opencode.json"
mkdir -p "${OPENCODE_CFG_DIR}"
if [[ -f "${OPENCODE_CFG_FILE}" ]]; then
    cp "${OPENCODE_CFG_FILE}" "${OPENCODE_CFG_FILE}.bak.$(date +%Y%m%d-%H%M%S)"
fi
cp "${REPO_DIR}/configs/opencode.json" "${OPENCODE_CFG_FILE}"
ok "Wrote OpenCode config to ${OPENCODE_CFG_FILE}"

# ---------------------------------------------------------------------------
# 7. Pull model(s), start server, and run end-to-end verification
# ---------------------------------------------------------------------------
if [[ "${MODEL_CHOICE}" != "none" ]]; then
    START_PROFILE="qwen35"
    if [[ "${MODEL_CHOICE}" == "qwen3-coder" ]]; then
        START_PROFILE="qwen3-coder"
    elif [[ "${MODEL_CHOICE}" == "both" ]]; then
        log "Pre-downloading Qwen3-Coder-30B-A3B GGUF (first of two profiles)"
        fury-llm pull qwen3-coder
        START_PROFILE="qwen35"
    fi

    log "Starting llama-server with profile '${START_PROFILE}' (first run downloads GGUF to ~/models/llama-cache)"
    fury-llm start "${START_PROFILE}"

    if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
        log "Running end-to-end verification suite (CUDA kernels, tok/s, reasoning, and OpenAI tool_calls)"
        fury-llm verify
    else
        log "Skipping verification (--skip-verify)"
    fi
else
    log "Skipping initial model download (--model none). Start anytime with: fury-llm start qwen35"
fi

echo ""
echo "=================================================================="
ok "WSL2 setup complete! Here is how to start coding in VS Code (WSL):"
echo "=================================================================="
echo ""
if [[ "${NEEDS_WSL_RESTART}" -eq 1 ]]; then
    echo "NOTE (one-time RAM boost): WSL currently sees ${MEM_GB} GB RAM."
    echo "   Your .wslconfig was updated to 48 GB. When ready, run 'wsl --shutdown'"
    echo "   in Windows PowerShell/CMD once, then reopen WSL and run: fury-llm start qwen35"
    echo ""
fi
echo "1) Open your codebase in VS Code (WSL):"
echo "   - In VS Code, click the blue '><' icon (bottom-left) -> 'Connect to WSL',"
echo "     OR cd into your project in WSL and run:  code ."
echo ""
echo "2A) Try Roo Code (VS Code GUI agent - one-time 2-click import):"
echo "   - Open Roo Code sidebar -> Settings (gear icon) -> scroll to bottom -> Import Settings."
if [[ -n "${ROO_IMPORT_WIN_PATH}" ]]; then
    echo "   - Select: ${ROO_IMPORT_WIN_PATH}"
else
    echo "   - Select: ${REPO_DIR}/configs/roo-code-settings.json"
fi
echo ""
echo "2B) Try OpenCode TUI (inside VS Code's WSL terminal - already configured):"
echo "   - Open a WSL terminal in any repo (or open a new shell so PATH reloads) and run:"
echo "     source ~/.bashrc && fury-llm opencode"
echo ""
echo "3) Switch models or auto-tune anytime (auto-downloads if not cached):"
echo "   fury-llm start qwen35        # Qwen3.5-35B-A3B (tuned thinking, budget 2048)"
echo "   fury-llm start qwen35-fast   # Qwen3.5-35B-A3B (instant non-thinking)"
echo "   fury-llm start qwen3-coder   # Qwen3-Coder-30B-A3B (fast dedicated coder)"
echo "   fury-llm tune qwen35         # Benchmark & lock in fastest VRAM/MoE split"
echo "   fury-llm verify              # Re-run CUDA + tok/s + non-truncation + tool_calls checks"
echo ""
