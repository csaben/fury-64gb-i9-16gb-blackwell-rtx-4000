#!/usr/bin/env bash
set -euo pipefail

# One-shot 100%-WSL2 setup for local CPU Qwen3-ASR (0 MB VRAM)
# PLUS native live voice dictation right inside OpenCode's terminal UI!
#
# Backends:
#   --backend c      (DEFAULT): Compiles antirez/qwen-asr as libqwen_asr.so + OpenBLAS.
#                    Loads in ~1-2s via mmap safetensors (10-20x faster startup than ONNX!),
#                    zero Python ML packages needed, and supports prompt biasing.
#   --backend sherpa (OPTIONAL): sherpa-onnx INT8 ONNX runtime (smaller disk, slower cold load).
#
# Usage:
#   bash wsl/setup-asr.sh                    # default: pure-C Qwen3-ASR-0.6B (~1.8 GB, ~1-2s load)
#   bash wsl/setup-asr.sh --1.7b             # pure-C Qwen3-ASR-1.7B (~4.4 GB, highest accuracy)
#   bash wsl/setup-asr.sh --backend sherpa   # fallback sherpa-onnx INT8 backend

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

INSTALL_DIR="${HOME}/.local/share/fury-llm"
BIN_DIR="${HOME}/.local/bin"
ASR_VENV="${INSTALL_DIR}/asr-venv"
QWEN_ASR_SRC="${HOME}/src/qwen-asr"
LIB_QWEN_ASR="${INSTALL_DIR}/libqwen_asr.so"
OPENCODE_CFG_DIR="${HOME}/.config/opencode"
OPENCODE_PLUGIN_DIR="${OPENCODE_CFG_DIR}/plugins/fury-voice"
OPENCODE_VOICE_CFG="${OPENCODE_CFG_DIR}/fury-voice.json"

ASR_VARIANT="0.6b"
ASR_BACKEND="c"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --0.6b|0.6b)
            ASR_VARIANT="0.6b"
            shift
            ;;
        --1.7b|1.7b)
            ASR_VARIANT="1.7b"
            shift
            ;;
        --model)
            ASR_VARIANT="${2:-0.6b}"
            shift 2
            ;;
        --backend)
            ASR_BACKEND="${2:-c}"
            shift 2
            ;;
        *)
            echo "Unknown option: $1 (supported: --0.6b, --1.7b, --backend <c|sherpa>)" >&2
            exit 1
            ;;
    esac
done

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[1;32m[OK]\033[0m %s\n' "$*"; }
warn() { printf '    \033[1;33m[WARN]\033[0m %s\n' "$*"; }

# ---------------------------------------------------------------------------
# 1. Ensure system packages
# ---------------------------------------------------------------------------
log "Checking system packages for Qwen3-ASR (backend=${ASR_BACKEND})"
NEED_APT=()
if ! command -v curl >/dev/null 2>&1; then NEED_APT+=(curl); fi
if ! command -v git >/dev/null 2>&1; then NEED_APT+=(git); fi
if ! command -v parec >/dev/null 2>&1 || ! command -v pactl >/dev/null 2>&1; then
    NEED_APT+=(pulseaudio-utils)
fi

if [[ "${ASR_BACKEND}" == "c" ]]; then
    if ! command -v gcc >/dev/null 2>&1; then NEED_APT+=(build-essential); fi
    if [[ ! -f /usr/include/openblas/cblas.h && ! -f /usr/include/x86_64-linux-gnu/cblas.h && ! -f /usr/include/cblas.h ]]; then
        NEED_APT+=(libopenblas-dev)
    fi
else
    if ! python3 -c "import venv, ensurepip" >/dev/null 2>&1; then NEED_APT+=(python3-venv); fi
    if ! command -v bzip2 >/dev/null 2>&1; then NEED_APT+=(bzip2); fi
fi

if [[ ${#NEED_APT[@]} -gt 0 ]]; then
    SUDO_CMD=(sudo)
    if [[ ! -t 0 ]]; then
        SUDO_CMD=(sudo -n)
    fi
    if "${SUDO_CMD[@]}" apt-get update -y && "${SUDO_CMD[@]}" apt-get install -y "${NEED_APT[@]}"; then
        ok "Installed apt packages: ${NEED_APT[*]}"
    elif [[ "${ASR_BACKEND}" == "c" ]] && command -v gcc >/dev/null 2>&1; then
        warn "Could not install optional apt packages (${NEED_APT[*]}) without sudo; will compile pure-C AVX2 without OpenBLAS."
    else
        echo "[ERR] Failed to install required packages: ${NEED_APT[*]}" >&2
        exit 1
    fi
fi
ok "System prerequisites & PulseAudio mic tools (parec/pactl) ready."

# Ensure PULSE_SERVER points to WSLg PulseAudio socket when present
if [[ -S /mnt/wslg/PulseServer ]] && ! grep -q 'PULSE_SERVER=/mnt/wslg/PulseServer' "${HOME}/.bashrc" 2>/dev/null; then
    cat << 'EOF' >> "${HOME}/.bashrc"

# WSLg microphone passthrough for fury-voice
export PULSE_SERVER="${PULSE_SERVER:-/mnt/wslg/PulseServer}"
EOF
    ok "Added PULSE_SERVER=/mnt/wslg/PulseServer to ~/.bashrc"
fi
export PULSE_SERVER="${PULSE_SERVER:-/mnt/wslg/PulseServer}"

# ---------------------------------------------------------------------------
# 2. Install updated fury-llm CLI, models.env, verify.py, and asr-server.py
# ---------------------------------------------------------------------------
log "Installing fury-llm ASR scripts into ${INSTALL_DIR}"
mkdir -p "${INSTALL_DIR}" "${BIN_DIR}"
cp "${REPO_DIR}/configs/models.env" "${INSTALL_DIR}/models.env"
cp "${REPO_DIR}/wsl/fury-llm" "${INSTALL_DIR}/fury-llm"
cp "${REPO_DIR}/wsl/asr-server.py" "${INSTALL_DIR}/asr-server.py"
cp "${REPO_DIR}/wsl/verify.py" "${INSTALL_DIR}/verify.py"
chmod +x "${INSTALL_DIR}/fury-llm" "${INSTALL_DIR}/asr-server.py" "${INSTALL_DIR}/verify.py"
ln -sf "${INSTALL_DIR}/fury-llm" "${BIN_DIR}/fury-llm"
export PATH="${BIN_DIR}:${PATH}"
ok "Updated fury-llm & asr-server.py."

# ---------------------------------------------------------------------------
# 3. Install OpenCode TUI voice plugin (~/.config/opencode/plugins/fury-voice)
# ---------------------------------------------------------------------------
log "Installing OpenCode TUI voice dictation plugin -> ${OPENCODE_PLUGIN_DIR}"
mkdir -p "${OPENCODE_PLUGIN_DIR}"
cp "${REPO_DIR}/opencode-plugin/fury-voice/package.json" "${OPENCODE_PLUGIN_DIR}/package.json"
cp "${REPO_DIR}/opencode-plugin/fury-voice/tui.tsx" "${OPENCODE_PLUGIN_DIR}/tui.tsx"

if [[ ! -f "${OPENCODE_VOICE_CFG}" ]]; then
    cp "${REPO_DIR}/configs/fury-voice.json" "${OPENCODE_VOICE_CFG}"
fi
python3 - "${OPENCODE_VOICE_CFG}" "qwen3-asr-${ASR_VARIANT}" << 'PY'
import json, sys
path, model_id = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
data["model"] = model_id
data.setdefault("baseUrl", "http://127.0.0.1:8001/v1")
with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
PY
ok "Installed OpenCode TUI plugin & config (${OPENCODE_VOICE_CFG})."

# ---------------------------------------------------------------------------
# 4. Build pure-C libqwen_asr.so (default) OR set up sherpa-onnx venv
# ---------------------------------------------------------------------------
if [[ "${ASR_BACKEND}" == "c" ]]; then
    log "Building pure-C antirez/qwen-asr shared library (${LIB_QWEN_ASR}) with OpenBLAS"
    mkdir -p "$(dirname "${QWEN_ASR_SRC}")"
    if [[ -d "${QWEN_ASR_SRC}/.git" ]]; then
        git -C "${QWEN_ASR_SRC}" fetch --depth 1 origin main
        git -C "${QWEN_ASR_SRC}" reset --hard origin/main
    else
        git clone --depth 1 https://github.com/antirez/qwen-asr.git "${QWEN_ASR_SRC}"
    fi

    BLAS_FLAGS=()
    BLAS_LIBS=()
    for d in /usr/include/openblas /usr/include/x86_64-linux-gnu /usr/include; do
        if [[ -f "${d}/cblas.h" ]]; then
            BLAS_FLAGS=(-DUSE_BLAS -DUSE_OPENBLAS "-I${d}")
            BLAS_LIBS=(-lopenblas)
            break
        fi
    done
    if [[ ${#BLAS_FLAGS[@]} -eq 0 ]]; then
        warn "NO OpenBLAS headers found — building without BLAS is ~50x slower at inference!"
        warn "On your target machine, run: sudo apt install -y libopenblas-dev && bash wsl/setup-asr.sh"
    fi

    (
        cd "${QWEN_ASR_SRC}"
        gcc -O3 -march=native -ffast-math -fPIC -shared \
            "${BLAS_FLAGS[@]}" \
            qwen_asr.c \
            qwen_asr_kernels.c \
            qwen_asr_kernels_generic.c \
            qwen_asr_kernels_neon.c \
            qwen_asr_kernels_avx.c \
            qwen_asr_audio.c \
            qwen_asr_encoder.c \
            qwen_asr_decoder.c \
            qwen_asr_tokenizer.c \
            qwen_asr_safetensors.c \
            -o "${LIB_QWEN_ASR}" \
            "${BLAS_LIBS[@]}" -lpthread -lm
    )
    ok "Built ${LIB_QWEN_ASR} ($(du -sh "${LIB_QWEN_ASR}" | awk '{print $1}')) — zero Python ML packages needed!"
else
    log "Setting up lightweight CPU sherpa-onnx venv at ${ASR_VENV}"
    if [[ ! -x "${ASR_VENV}/bin/python" || ! -x "${ASR_VENV}/bin/pip" ]]; then
        rm -rf "${ASR_VENV}"
        python3 -m venv "${ASR_VENV}"
    fi
    "${ASR_VENV}/bin/python" -m pip install --upgrade pip
    "${ASR_VENV}/bin/python" -m pip install --upgrade sherpa-onnx numpy
    "${ASR_VENV}/bin/python" -c "import sherpa_onnx, numpy; assert hasattr(sherpa_onnx.OfflineRecognizer, 'from_qwen3_asr'), 'sherpa-onnx build missing from_qwen3_asr'"
    ok "sherpa-onnx ready with Qwen3-ASR support."
fi

# ---------------------------------------------------------------------------
# 5. Check WSLg PulseAudio microphone visibility
# ---------------------------------------------------------------------------
log "Checking WSLg microphone passthrough"
if [[ -S /mnt/wslg/PulseServer ]] && pactl list short sources >/dev/null 2>&1; then
    SOURCES=$(pactl list short sources 2>/dev/null || true)
    echo "${SOURCES}" | sed 's/^/    /'
    if echo "${SOURCES}" | grep -qv '\.monitor'; then
        ok "WSLg microphone source detected!"
    else
        warn "Only .monitor sources found. Check Windows Settings -> Privacy -> Microphone."
    fi
else
    warn "Could not reach /mnt/wslg/PulseServer right now. If mic capture fails, run 'wsl --shutdown' once on Windows."
fi

# ---------------------------------------------------------------------------
# 6. Start Qwen3-ASR server & run live transcription test
# ---------------------------------------------------------------------------
log "Starting Qwen3-ASR (${ASR_VARIANT}, backend=${ASR_BACKEND}, 0 MB VRAM) & running test"
fury-llm asr start "${ASR_VARIANT}" --backend "${ASR_BACKEND}"
fury-llm asr test

echo ""
echo "=================================================================="
ok "Local Qwen3-ASR (backend=${ASR_BACKEND}) + OpenCode Voice Plugin are ready!"
echo "=================================================================="
echo ""
echo "How to dictate right inside OpenCode (100% WSL, no Windows .exe needed):"
echo "  1. Open OpenCode in any project:   fury-llm opencode"
echo "  2. Start dictating any of 3 ways:"
echo "       - Click  [ Mic alt+m ]  in OpenCode's prompt footer bar"
echo "       - Press  Alt+M"
echo "       - Type   /mic"
echo "  3. Speak naturally — words stream live into OpenCode's typing bar."
echo "  4. Click [ Rec ] or press Alt+M again to finish, then hit Enter to send."
echo ""
echo "Useful commands:"
echo "  fury-llm asr mic-test        # Record 3s from WSLg mic & transcribe via Qwen3-ASR"
echo "  fury-llm asr start 1.7b      # Switch to Qwen3-ASR 1.7B (pure-C mmap, 0 VRAM)"
echo "  fury-llm asr start 0.6b      # Switch back to 0.6B (~1-2s load, fastest)"
echo "  fury-llm asr status | stop"
echo ""
