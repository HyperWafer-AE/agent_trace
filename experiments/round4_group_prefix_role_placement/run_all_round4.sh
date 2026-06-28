#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-/home/duzc/data/agent_wafer/.venv/bin/python}"
"${PYTHON}" run_round4.py
