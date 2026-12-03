#!/usr/bin/env bash
#
# Runs the pipeline notebooks one after another, without VS Code, in the project's venv (.venv), each as a separate
# program (so a step's models leave the GPU when the step ends).
# What every cell prints is saved into its notebook (pipeline/full.ipynb does the same from VS Code).
#
# On the DGX Spark, start it inside tmux, so it keeps running when you disconnect:
#
#   tmux new -s pipeline
#   scripts/run_pipeline.sh              # all the steps, 01 to 08
#   scripts/run_pipeline.sh 04 05 06     # only these steps
#
# The log of every step: <run folder>/logs/<step>.log (the run folder is set by RUN in pipeline/config.py).
# It stops at the first step that fails.

# Stop on any error.
set -euo pipefail

# Work from the project folder (the folder above scripts/).
cd "$(dirname "$0")/.."


# The project's Python (scripts/make_venv.sh makes it).
python=.venv/bin/python

# The log folder of the run, from pipeline/config.py.
logs=$("$python" -c "import sys; sys.path.insert(0, 'pipeline'); import config as C; print(C.LOG_DIR)")


# The steps to run: the ones given, or all of them.
steps=("$@")
if [ ${#steps[@]} -eq 0 ]; then
  steps=(01 02 03 04 05 06 07 08)
fi

mkdir -p "$logs"


for step in "${steps[@]}"; do
  notebook=$(ls pipeline/"$step"_*.ipynb)

  echo "[$(date '+%F %T')] $notebook  log: $logs/$step.log"

  if ! "$python" scripts/run_notebook.py --save "$notebook" > "$logs/$step.log" 2>&1; then
    echo "[$(date '+%F %T')] FAILED: $notebook, see $logs/$step.log"
    exit 1
  fi
done


echo "[$(date '+%F %T')] done: ${steps[*]}"
