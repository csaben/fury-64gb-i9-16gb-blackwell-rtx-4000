#!/usr/bin/env bash
set -euo pipefail

# Build Clark's fused-CUDA Inkling 2 Mini llama.cpp fork (csaben/llama.cpp@inkling-3090)
# natively for the detected GPU (sm_120a on Blackwell Fury, sm_86 on 3090, etc.)
# into a side-by-side binary (~/.local/bin/llama-server-inkling) so upstream llama.cpp
# stays untouched for Qwen3.5 / Qwen3-Coder.
#
# Pairs with the 9.26 GB calibrated 2-bit GGUF (arelius/Inkling-2-Mini-Q2-3090-GGUF),
# which fits 100% inside 16 GB VRAM with ~6.7 GB free for 64K-128K KV cache and ZERO CPU spill.
#
# Usage:
#   bash wsl/setup-inkling-fused.sh          # build llama-server-inkling + install configs
#   bash wsl/setup-inkling-fused.sh --start  # also download 9.26 GB GGUF, start, and verify

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
INSTALL_DIR="${HOME}/.local/share/fury-llm"
BIN_DIR="${HOME}/.local/bin"
SRC_DIR="${HOME}/src/llama.cpp-inkling"

START_AFTER=0
BRANCH="inkling-3090"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --start)
            START_AFTER=1
            shift
            ;;
        --branch)
            BRANCH="${2:-inkling-3090}"
            shift 2
            ;;
        *)
            echo "Unknown option: $1 (supported: --start, --branch <name>)" >&2
            exit 1
            ;;
    esac
done

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[1;32m[OK]\033[0m %s\n' "$*"; }
warn() { printf '    \033[1;33m[WARN]\033[0m %s\n' "$*"; }
err()  { printf '    \033[1;31m[ERR]\033[0m %s\n' "$*" >&2; }

# ---------------------------------------------------------------------------
# 1. Detect GPU & CUDA toolkit
# ---------------------------------------------------------------------------
log "Detecting GPU & CUDA Toolkit for csaben/llama.cpp@${BRANCH}"

for d in /usr/local/cuda/bin /usr/local/cuda-13*/bin /usr/local/cuda-12*/bin; do
    if [[ -d "$d" && ":$PATH:" != *":$d:"* ]]; then
        export PATH="$d:$PATH"
    fi
done

if ! command -v nvidia-smi >/dev/null 2>&1; then
    err "nvidia-smi not found in WSL2."
    exit 1
fi
if ! command -v nvcc >/dev/null 2>&1; then
    err "nvcc not found in WSL2. Run wsl/setup-wsl.sh first to install the WSL2 CUDA Toolkit."
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)
COMPUTE_CAP_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | xargs || true)
CUDA_ARCH=$(echo "${COMPUTE_CAP_RAW}" | tr -d '.')
if [[ -z "${CUDA_ARCH}" || ! "${CUDA_ARCH}" =~ ^[0-9]+$ ]]; then
    CUDA_ARCH="native"
elif [[ "${CUDA_ARCH}" == "120" ]]; then
    CUDA_ARCH="120a"
fi
ok "GPU: ${GPU_NAME} | Compute Cap: ${COMPUTE_CAP_RAW:-unknown} (CMake arch=${CUDA_ARCH}) | $(nvcc --version | grep release | xargs)"

# ---------------------------------------------------------------------------
# 2. Clone / update csaben/llama.cpp@inkling-3090 and build side-by-side binary
# ---------------------------------------------------------------------------
log "Cloning/updating csaben/llama.cpp (branch ${BRANCH}) -> ${SRC_DIR}"
mkdir -p "$(dirname "${SRC_DIR}")"
if [[ -d "${SRC_DIR}/.git" ]]; then
    git -C "${SRC_DIR}" fetch --depth 1 origin "${BRANCH}"
    git -C "${SRC_DIR}" checkout -B "${BRANCH}" "origin/${BRANCH}"
else
    git clone --depth 1 --branch "${BRANCH}" https://github.com/csaben/llama.cpp.git "${SRC_DIR}"
fi

log "Applying CUDA 13 / GCC 13+ compatibility patch (strip __restrict__ from __global__ param lists)"
# CUDA 13 cudafe++ drops __restrict__ on generated __wrapper__device_stub_* template specializations
# while keeping it on the primary template declaration, causing GCC 13/14 to reject templated __global__ kernels.
python3 - "${SRC_DIR}/ggml/src/ggml-cuda" << 'PY'
import pathlib, re, sys

root = pathlib.Path(sys.argv[1])
patched_files = 0

def skip_parens(src, pos):
    depth = 1
    k = pos + 1
    n = len(src)
    while k < n and depth > 0:
        if src[k] == "(":
            depth += 1
        elif src[k] == ")":
            depth -= 1
        k += 1
    return k

def strip_restrict_in_global_params(src):
    out = []
    i = 0
    n = len(src)
    count = 0
    marker = "__global__"
    while i < n:
        idx = src.find(marker, i)
        if idx == -1:
            out.append(src[i:])
            break
        out.append(src[i:idx])
        j = idx + len(marker)
        # Advance past return type, __launch_bounds__(...), attributes, and function name to reach param '('
        paren_start = -1
        while j < n:
            if src[j] in "{;":
                break
            m_lb = re.match(r"__launch_bounds__\s*\(", src[j:])
            if m_lb:
                j = skip_parens(src, j + m_lb.end() - 1)
                continue
            if src[j] == "(":
                paren_start = j
                break
            j += 1
        if paren_start == -1:
            out.append(src[idx:j])
            i = j
            continue
        k = skip_parens(src, paren_start)
        params = src[paren_start:k]
        new_params = re.sub(r"\b(?:GGML_CUDA_RESTRICT|__restrict__|__restrict)\b", "", params)
        if new_params != params:
            count += 1
        out.append(src[idx:paren_start] + new_params)
        i = k
    return "".join(out), count

for name in ("mmvq.cu", "inkling.cu"):
    p = root / name
    if not p.is_file():
        continue
    original = p.read_text(encoding="utf-8")
    updated, cnt = strip_restrict_in_global_params(original)
    if cnt > 0:
        p.write_text(updated, encoding="utf-8")
        patched_files += 1
        print(f"    Patched {cnt} __global__ kernel signature(s) in {name}")

if patched_files == 0:
    print("    No __global__ __restrict__ signatures needed patching.")
PY

log "Compiling llama-server & llama-bench with fused Inkling ops for CUDA arch=${CUDA_ARCH}"
rm -rf "${SRC_DIR}/build"
cmake -S "${SRC_DIR}" -B "${SRC_DIR}/build" \
    -DGGML_CUDA=ON \
    -DGGML_CUDA_FA=ON \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DLLAMA_CURL=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "${SRC_DIR}/build" \
    --config Release \
    --target llama-server llama-bench \
    -j"$(nproc)"

# ---------------------------------------------------------------------------
# 3. Install side-by-side binaries & update fury-llm CLI
# ---------------------------------------------------------------------------
log "Installing ~/.local/bin/llama-server-inkling and updating fury-llm"
mkdir -p "${INSTALL_DIR}" "${BIN_DIR}"
cp "${REPO_DIR}/configs/models.env" "${INSTALL_DIR}/models.env"
cp "${REPO_DIR}/wsl/fury-llm" "${INSTALL_DIR}/fury-llm"
cp "${REPO_DIR}/wsl/verify.py" "${INSTALL_DIR}/verify.py"
chmod +x "${INSTALL_DIR}/fury-llm" "${INSTALL_DIR}/verify.py"

ln -sf "${INSTALL_DIR}/fury-llm" "${BIN_DIR}/fury-llm"
ln -sf "${SRC_DIR}/build/bin/llama-server" "${BIN_DIR}/llama-server-inkling"
ln -sf "${SRC_DIR}/build/bin/llama-bench" "${BIN_DIR}/llama-bench-inkling"
export PATH="${BIN_DIR}:${PATH}"
ok "Installed llama-server-inkling -> ${BIN_DIR}/llama-server-inkling"

if [[ "${START_AFTER}" -eq 1 ]]; then
    log "Downloading 9.26 GB Inkling-2-Mini-Q2K-Q2_0.gguf (if needed), starting inkling2-q2, and verifying"
    fury-llm start inkling2-q2
    fury-llm verify
    fury-llm bench
fi

echo ""
echo "=================================================================="
ok "Fused Inkling 2 Mini (csaben/llama.cpp@${BRANCH}) ready!"
echo "=================================================================="
echo ""
echo "Start & benchmark 9.26 GB 100%-VRAM-resident Inkling 2 Mini:"
echo "  fury-llm start inkling2-q2 && fury-llm verify && fury-llm bench"
echo ""
echo "Compare head-to-head with Basalt NVFP4/MXFP8:"
echo "  fury-llm start basalt-inkling2 && fury-llm bench"
echo ""
