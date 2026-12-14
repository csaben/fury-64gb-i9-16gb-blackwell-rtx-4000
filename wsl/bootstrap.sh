#!/usr/bin/env bash
set -euo pipefail

# Zero-Windows-tools WSL2 bootstrap for HP ZBook Fury (64GB RAM, 16GB RTX PRO 4000 Blackwell).
# Run directly inside WSL2 Ubuntu:
#   curl -fsSL https://raw.githubusercontent.com/csaben/fury-64gb-i9-16gb-blackwell-rtx-4000/main/wsl/bootstrap.sh | bash
# Or with options (e.g. pre-download both models):
#   curl -fsSL https://raw.githubusercontent.com/csaben/fury-64gb-i9-16gb-blackwell-rtx-4000/main/wsl/bootstrap.sh | bash -s -- --model both

REPO_URL="https://github.com/csaben/fury-64gb-i9-16gb-blackwell-rtx-4000.git"
TARGET_DIR="${HOME}/fury-llm-setup"

if ! command -v git >/dev/null 2>&1; then
    echo "==> Installing git inside WSL2..."
    sudo apt-get update -y
    sudo apt-get install -y git
fi

if [[ -d "${TARGET_DIR}/.git" ]]; then
    echo "==> Updating ${TARGET_DIR}..."
    git -C "${TARGET_DIR}" fetch --depth 1 origin main
    git -C "${TARGET_DIR}" reset --hard origin/main
else
    echo "==> Cloning ${REPO_URL} -> ${TARGET_DIR}..."
    git clone --depth 1 "${REPO_URL}" "${TARGET_DIR}"
fi

chmod +x "${TARGET_DIR}/wsl/setup-wsl.sh" "${TARGET_DIR}/wsl/fury-llm" "${TARGET_DIR}/wsl/verify.py"
exec bash "${TARGET_DIR}/wsl/setup-wsl.sh" "$@"
