#!/usr/bin/env bash
#
# Runs the pipeline notebooks one after another, without VS Code, each in its own venv.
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


# Read three things from pipeline/config.py (the step lists come comma-separated, e.g. "02,07"):
#   logs      the log folder
#   nemo      the steps that must run in .venv-nemo (NeMo needs Python 3.12)
#   diarizen  the steps that must run in .venv-diarizen (DiariZen needs torch 2.1.1)
read -r logs nemo diarizen < <(.venv-denoise/bin/python -c "import sys; sys.path.insert(0, 'pipeline'); import config as C; \
print(C.LOG_DIR, ','.join(C.NEMO_STEPS), ','.join(C.DIARIZEN_STEPS))")


# The venv of a step: .venv-nemo for the steps in NEMO_STEPS, .venv-diarizen for the steps in DIARIZEN_STEPS,
# .venv-denoise for the others.
kernel() {
  case ",$nemo," in
    *",$1,"*) echo .venv-nemo; return ;;
  esac
  case ",$diarizen," in
    *",$1,"*) echo .venv-diarizen; return ;;
  esac
  echo .venv-denoise
}


# The steps to run: the ones given, or all of them.
steps=("$@")
if [ ${#steps[@]} -eq 0 ]; then
  steps=(01 02 03 04 05 06 07 08)
fi

mkdir -p "$logs"


for step in "${steps[@]}"; do
  notebook=$(ls pipeline/"$step"_*.ipynb)
  venv=$(kernel "$step")

  echo "[$(date '+%F %T')] $notebook  ($venv)  log: $logs/$step.log"

  if ! "$venv/bin/python" scripts/run_notebook.py --save "$notebook" > "$logs/$step.log" 2>&1; then
    echo "[$(date '+%F %T')] FAILED: $notebook, see $logs/$step.log"
    exit 1
  fi
done


echo "[$(date '+%F %T')] done: ${steps[*]}"
