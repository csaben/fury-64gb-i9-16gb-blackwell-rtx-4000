#!/usr/bin/env bash
set -euo pipefail

# One-shot WSL2 setup for local CPU Qwen3-ASR (0 MB VRAM, ~1.5-4 GB RAM)
# exposing OpenAI-compatible POST http://127.0.0.1:8001/v1/audio/transcriptions
# for sucklesswhispr / OpenWhispr alongside llama-server on the HP ZBook Fury.
#
# Usage:
#   bash wsl/setup-asr.sh          # default: Qwen3-ASR-0.6B INT8 (~700 MB, fastest live partials)
#   bash wsl/setup-asr.sh --1.7b   # optional: Qwen3-ASR-1.7B INT8 (~2.3 GB, highest accuracy)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

INSTALL_DIR="${HOME}/.local/share/fury-llm"
BIN_DIR="${HOME}/.local/bin"
ASR_VENV="${INSTALL_DIR}/asr-venv"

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
# 1. Ensure minimal packages (python3-venv, bzip2)
# ---------------------------------------------------------------------------
log "Checking system packages for Qwen3-ASR (python3-venv, bzip2, curl)"
NEED_APT=()
if ! python3 -m venv --help >/dev/null 2>&1; then
    NEED_APT+=(python3-venv)
fi
if ! command -v bzip2 >/dev/null 2>&1; then
    NEED_APT+=(bzip2)
fi
if ! command -v curl >/dev/null 2>&1; then
    NEED_APT+=(curl)
fi
if [[ ${#NEED_APT[@]} -gt 0 ]]; then
    sudo apt-get update -y
    sudo apt-get install -y "${NEED_APT[@]}"
fi
ok "System prerequisites ready."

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
# 3. Create tiny CPU-only sherpa-onnx venv (~25 MB, zero PyTorch/CUDA bloat)
# ---------------------------------------------------------------------------
log "Setting up lightweight CPU sherpa-onnx venv at ${ASR_VENV}"
if [[ ! -x "${ASR_VENV}/bin/python" ]]; then
    python3 -m venv "${ASR_VENV}"
fi
"${ASR_VENV}/bin/pip" install --quiet --upgrade pip
"${ASR_VENV}/bin/pip" install --quiet --upgrade sherpa-onnx numpy
"${ASR_VENV}/bin/python" -c "import sherpa_onnx, numpy; assert hasattr(sherpa_onnx.OfflineRecognizer, 'from_qwen3_asr'), 'sherpa-onnx build missing from_qwen3_asr'"
ok "sherpa-onnx ($( "${ASR_VENV}/bin/python" -c 'import sherpa_onnx; print(getattr(sherpa_onnx, "__version__", "ok"))' )) ready with Qwen3-ASR support."

# ---------------------------------------------------------------------------
# 4. Pre-configure Windows sucklesswhispr settings.json via WSL interop (non-fatal)
# ---------------------------------------------------------------------------
log "Pre-configuring Windows sucklesswhispr settings (if accessible via WSL interop)"
WIN_APPDATA_RAW=""
if command -v cmd.exe >/dev/null 2>&1; then
    WIN_APPDATA_RAW=$(cmd.exe /c "echo %APPDATA%" 2>/dev/null | tr -d '\r' | tail -n1 || true)
fi
WIN_APPDATA_WSL=""
if [[ -n "${WIN_APPDATA_RAW}" && "${WIN_APPDATA_RAW}" != "%APPDATA%" ]] && command -v wslpath >/dev/null 2>&1; then
    WIN_APPDATA_WSL=$(wslpath -u "${WIN_APPDATA_RAW}" 2>/dev/null || true)
fi

if [[ -n "${WIN_APPDATA_WSL}" && -d "${WIN_APPDATA_WSL}" ]]; then
    SW_DIR="${WIN_APPDATA_WSL}/sucklesswhispr"
    SW_SETTINGS="${SW_DIR}/settings.json"
    mkdir -p "${SW_DIR}" 2>/dev/null || true
    if python3 - "${SW_SETTINGS}" "qwen3-asr-${ASR_VARIANT}" << 'PY' 2>/dev/null
import json, os, sys
path, model_id = sys.argv[1], sys.argv[2]
data = {}
if os.path.isfile(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
data["transcriptionMode"] = "self-hosted"
data["remoteTranscriptionUrl"] = "http://127.0.0.1:8001/v1"
data["remoteTranscriptionModel"] = model_id
data.setdefault("remoteTranscriptionApiKey", "")
with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
PY
    then
        ok "Configured ${WIN_APPDATA_RAW}\\sucklesswhispr\\settings.json -> http://127.0.0.1:8001/v1 (model: qwen3-asr-${ASR_VARIANT})"
    else
        warn "Could not write ${SW_SETTINGS} (permissions/IT policy). Enter http://127.0.0.1:8001/v1 manually in sucklesswhispr Settings."
    fi
else
    warn "Could not resolve Windows %APPDATA% via WSL interop. Enter http://127.0.0.1:8001/v1 manually in sucklesswhispr Settings."
fi

# ---------------------------------------------------------------------------
# 5. Start Qwen3-ASR server & run live transcription test
# ---------------------------------------------------------------------------
log "Starting Qwen3-ASR (${ASR_VARIANT}, CPU-only, 0 MB VRAM) & running test"
fury-llm asr start "${ASR_VARIANT}"
fury-llm asr test

echo ""
echo "=================================================================="
ok "Local Qwen3-ASR is live at http://127.0.0.1:8001/v1"
echo "=================================================================="
echo ""
echo "In sucklesswhispr (Settings -> Speech-to-Text -> Self-Hosted):"
echo "  Base URL:  http://127.0.0.1:8001/v1"
echo "  Model:     qwen3-asr-${ASR_VARIANT}"
echo "  API Key:   (leave blank)"
echo ""
echo "Daily ASR commands:"
echo "  fury-llm asr status          # Check PID & health"
echo "  fury-llm asr start 1.7b      # Switch to 1.7B INT8 (~3.5 GB RAM, 0 MB VRAM)"
echo "  fury-llm asr start 0.6b      # Switch back to 0.6B INT8 (~1.5 GB RAM, fastest)"
echo "  fury-llm asr stop            # Stop ASR server"
echo ""
