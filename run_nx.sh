#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SUDO_USER:-}" ]]; then
    USER_HOME="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
else
    USER_HOME="$HOME"
fi

source "$USER_HOME/miniconda3/etc/profile.d/conda.sh"
conda activate deploy_mimic

export PYTHONPATH="$USER_HOME/ws_small/magicbot-z1_sdk-1.2.x/lib/aarch64${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$USER_HOME/ws_small/magicbot-z1_sdk-1.2.x/lib/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "$SCRIPT_DIR"
exec python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
