#!/bin/bash
# HTCondor wrapper for one Role D training run. The project lives on the shared home
# filesystem, so nothing is transferred; checkpoints go to Role-D/runs/ under home.
set -euo pipefail
: "${HOME:?HOME must be set (the submit file passes it)}"
cd "$HOME/isye6740_project"
source "${D_VENV:-.venv}/bin/activate"
echo "run $* on $(hostname), threads ${D_THREADS:-?}, start $(date '+%F %T')"
python -W ignore Role-D/train.py "$@"
echo "end $(date '+%F %T')"
