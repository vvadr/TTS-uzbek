#!/usr/bin/env bash
# Run the pipeline notebooks headless, one after another, each with its own venv, and save what every cell prints
# into the notebook. For the DGX Spark; start it inside tmux:
#
#   tmux new -s pipeline
#   scripts/run_pipeline.sh              # 01 to 07
#   scripts/run_pipeline.sh 04 05 06     # only these steps
#
# Logs: <run folder>/logs/<step>.log (the run folder is set by RUN in pipeline/config.py).
# It stops at the first step that fails.
set -euo pipefail
cd "$(dirname "$0")/.."

kernel() {   # NeMo (Nemotron, TitaNet) needs Python 3.12: .venv-nemo; everything else runs in .venv-denoise
  case "$1" in
    02|07) echo .venv-nemo ;;
    *) echo .venv-denoise ;;
  esac
}

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(01 02 03 04 05 06 07)
logs=$(.venv-denoise/bin/python -c "import sys; sys.path.insert(0, 'pipeline'); import config as C; print(C.LOG_DIR)")
mkdir -p "$logs"
for s in "${steps[@]}"; do
  nb=$(ls pipeline/"$s"_*.ipynb)
  k=$(kernel "$s")
  echo "[$(date '+%F %T')] $nb  ($k)  log: $logs/$s.log"
  if ! "$k/bin/python" scripts/run_notebook.py --save "$nb" > "$logs/$s.log" 2>&1; then
    echo "[$(date '+%F %T')] FAILED: $nb, see $logs/$s.log"
    exit 1
  fi
done
echo "[$(date '+%F %T')] done: ${steps[*]}"
