#!/usr/bin/env bash
# Set up a pinned Python 3.12 virtual environment in WSL2 for Open3D GUI,
# OpenCV stereo depth, plotting, and local pytest/ruff verification.
set -euo pipefail

VENV_DIR="${1:-$HOME/venvs/egovio}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v uv >/dev/null 2>&1; then
    echo "[setup_wsl_venv] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "[setup_wsl_venv] Creating Python 3.12 venv at ${VENV_DIR}..."
uv venv --python 3.12 "${VENV_DIR}"

echo "[setup_wsl_venv] Installing egovio[vision,dev] from ${REPO_DIR}..."
uv pip install --python "${VENV_DIR}/bin/python" -e "${REPO_DIR}[vision,dev]"

echo "[setup_wsl_venv] Done. Activate with: source ${VENV_DIR}/bin/activate"
