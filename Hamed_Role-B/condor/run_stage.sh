#!/bin/bash
# HTCondor job wrapper for one Role B stage. Runs on an ISyE execution node; the project
# lives on the shared home filesystem, so nothing is transferred.
set -euo pipefail
export HOME="${HOME:-/home/hkhosravi7}"   # HTCondor does not set HOME
cd "$HOME/isye6740_project"
source .venv/bin/activate
export HF_HUB_OFFLINE=1            # TabICL weights are pre-copied to ~/.cache/huggingface
echo "stage $1 on $(hostname), cpus ${B_THREADS:-?}, start $(date '+%F %T')"
if [ "$1" = "tests" ]; then
  python -m pytest tests/ -q -p no:cacheprovider
else
  python -W ignore "Hamed_Role-B/$1.py" "${@:2}"
fi
echo "stage $1 end $(date '+%F %T')"
