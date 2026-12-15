#!/usr/bin/env bash
set -euo pipefail

# One-shot 100%-WSL2 setup for local CPU Qwen3-ASR (0 MB VRAM, ~1.5-4 GB RAM)
# PLUS native live voice dictation right inside OpenCode's terminal UI!
#
# Zero Windows .exe installers or IT exceptions required:
#   - Captures Windows laptop mic directly inside WSL2 via WSLg PulseAudio (parec)
#   - Runs Qwen3-ASR INT8 on CPU (http://127.0.0.1:8001/v1/audio/transcriptions)
#   - Installs OpenCode TUI plugin (~/.config/opencode/plugins/fury-voice/)
#     which adds a clickable [ 🎙 Mic ] button + Alt+M hotkey + /mic command
#     and streams words live right into OpenCode's typing bar!
#
# Usage:
#   bash wsl/setup-asr.sh          # default: Qwen3-ASR-0.6B INT8 (~700 MB, fastest live partials)
#   bash wsl/setup-asr.sh --1.7b   # optional: Qwen3-ASR-1.7B INT8 (~2.3 GB, highest accuracy)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

INSTALL_DIR="${HOME}/.local/share/fury-llm"
BIN_DIR="${HOME}/.local/bin"
ASR_VENV="${INSTALL_DIR}/asr-venv"
OPENCODE_CFG_DIR="${HOME}/.config/opencode"
OPENCODE_PLUGIN_DIR="${OPENCODE_CFG_DIR}/plugins/fury-voice"
OPENCODE_VOICE_CFG="${OPENCODE_CFG_DIR}/fury-voice.json"

ASR_VARIANT="0.6b"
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
        *)
            echo "Unknown option: $1 (supported: --0.6b, --1.7b)" >&2
            exit 1
            ;;
    esac
done

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[1;32m[OK]\033[0m %s\n' "$*"; }
warn() { printf '    \033[1;33m[WARN]\033[0m %s\n' "$*"; }

# ---------------------------------------------------------------------------
# 1. Ensure minimal packages (python3-venv, bzip2, pulseaudio-utils for WSLg mic)
# ---------------------------------------------------------------------------
log "Checking system packages (python3-venv, bzip2, curl, pulseaudio-utils)"
NEED_APT=()
# NOTE: On Ubuntu, `python3 -m venv --help` exits 0 even when python3-venv (ensurepip) is missing!
if ! python3 -c "import venv, ensurepip" >/dev/null 2>&1; then
    NEED_APT+=(python3-venv)
fi
if ! command -v bzip2 >/dev/null 2>&1; then
    NEED_APT+=(bzip2)
fi
if ! command -v curl >/dev/null 2>&1; then
    NEED_APT+=(curl)
fi
if ! command -v parec >/dev/null 2>&1 || ! command -v pactl >/dev/null 2>&1; then
    NEED_APT+=(pulseaudio-utils)
fi
if [[ ${#NEED_APT[@]} -gt 0 ]]; then
    sudo apt-get update -y
    sudo apt-get install -y "${NEED_APT[@]}"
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
# 2. Install updated fury-llm CLI, models.env, and asr-server.py
# ---------------------------------------------------------------------------
log "Installing fury-llm ASR scripts into ${INSTALL_DIR}"
mkdir -p "${INSTALL_DIR}" "${BIN_DIR}"
cp "${REPO_DIR}/configs/models.env" "${INSTALL_DIR}/models.env"
cp "${REPO_DIR}/wsl/fury-llm" "${INSTALL_DIR}/fury-llm"
cp "${REPO_DIR}/wsl/asr-server.py" "${INSTALL_DIR}/asr-server.py"
chmod +x "${INSTALL_DIR}/fury-llm" "${INSTALL_DIR}/asr-server.py"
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
# 4. Create tiny CPU-only sherpa-onnx venv (~25 MB, zero PyTorch/CUDA bloat)
# ---------------------------------------------------------------------------
log "Setting up lightweight CPU sherpa-onnx venv at ${ASR_VENV}"
# Recreate venv if an earlier run left a partial venv without pip
if [[ ! -x "${ASR_VENV}/bin/python" || ! -x "${ASR_VENV}/bin/pip" ]]; then
    rm -rf "${ASR_VENV}"
    python3 -m venv "${ASR_VENV}"
fi
"${ASR_VENV}/bin/python" -m pip install --upgrade pip
"${ASR_VENV}/bin/python" -m pip install --upgrade sherpa-onnx numpy
"${ASR_VENV}/bin/python" -c "import sherpa_onnx, numpy; assert hasattr(sherpa_onnx.OfflineRecognizer, 'from_qwen3_asr'), 'sherpa-onnx build missing from_qwen3_asr'"
ok "sherpa-onnx ($( "${ASR_VENV}/bin/python" -c 'import sherpa_onnx; print(getattr(sherpa_onnx, "__version__", "ok"))' )) ready with Qwen3-ASR support."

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
log "Starting Qwen3-ASR (${ASR_VARIANT}, CPU-only, 0 MB VRAM) & running test"
fury-llm asr start "${ASR_VARIANT}"
fury-llm asr test

echo ""
echo "=================================================================="
ok "Local Qwen3-ASR + OpenCode Voice Plugin are ready!"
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
echo "Config file (auto-reloaded on every mic press, no restart needed):"
echo "  ${OPENCODE_VOICE_CFG}"
echo ""
echo "Useful commands:"
echo "  fury-llm asr mic-test        # Record 3s from WSLg mic & transcribe via Qwen3-ASR"
echo "  fury-llm asr start 1.7b      # Switch to Qwen3-ASR 1.7B INT8 (~3.5 GB RAM, 0 VRAM)"
echo "  fury-llm asr start 0.6b      # Switch back to 0.6B INT8 (~1.5 GB RAM, fastest)"
echo "  fury-llm asr status | stop"
echo ""
