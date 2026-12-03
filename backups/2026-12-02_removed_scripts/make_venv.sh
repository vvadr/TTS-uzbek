#!/usr/bin/env bash
#
# Makes the project's one venv on the DGX Spark: .venv (Python 3.12). Every pipeline step, the test notebooks and the
# VS Code kernel use it. It installs every package at the version the pipeline was tested with (requirements-spark.txt):
#
#   torch 2.14.1+cu130 (the GB10 GPU needs CUDA 13), numpy 2, transformers 5
#   NeMo (Nemotron for 02 / 08, TitaNet for 07)
#   the Inworld Voice Isolator (01) and SAVA (03)
#   DiariZen with its own pyannote-audio 3.1.1 (02 / 08), installed from ~/projects/DiariZen
#   MMS and the Vocal Burst Locator (06, through transformers), pyloudnorm (07)
#   what the dereverberation tests import (StoRM and BUDDy, test/denoise.ipynb)
#
# Run it from anywhere:
#
#   bash scripts/make_venv.sh
#
# Needs ~/.local/bin/uv and the DiariZen repository:
#   git clone https://github.com/BUTSpeechFIT/DiariZen.git ~/projects/DiariZen
#
# It stops when .venv exists: move the old one to backups/<date>_venv/ first.
# VENV=<folder> makes the venv somewhere else (to test this script without touching .venv).

# Stop on any error.
set -euo pipefail

# Work from the project folder (the folder above scripts/).
cd "$(dirname "$0")/.."

UV=~/.local/bin/uv
VENV=${VENV:-.venv}
PYTHON=$VENV/bin/python

if [ -e "$VENV" ]; then
  echo "$VENV exists already: move it to backups/<date>_venv/ first"
  exit 1
fi


# 1. Python 3.12 (NeMo needs 3.12 or newer).
"$UV" venv "$VENV" --python 3.12


# 2. Every package at its tested version. torch, torchaudio and torchcodec come from PyTorch's CUDA 13.0 index.
"$UV" pip install --python "$PYTHON" \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
  -r requirements-spark.txt


# 3. DiariZen and its own copy of pyannote-audio 3.1.1, from the DiariZen folder. --no-deps: their packages came in
#    step 2 (DiariZen asks for torch 2.1.1 and numpy 1.26, which would undo step 2; it works with the newer ones).
"$UV" pip install --python "$PYTHON" --no-deps -e ~/projects/DiariZen -e ~/projects/DiariZen/pyannote-audio


# 4. A short check.
"$PYTHON" -c "import torch, numpy, transformers; \
print('torch', torch.__version__, '| numpy', numpy.__version__, '| transformers', transformers.__version__, \
'| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
echo "done: $VENV"
