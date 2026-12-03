"""Runs a notebook with a real Jupyter kernel of this venv and saves it with its outputs (players and figures too)."""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

path = Path(sys.argv[1]).resolve()
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})

started = time.time()
try:
    client.execute()
    print(f"done in {(time.time() - started) / 60:.1f} min")
finally:
    nbformat.write(notebook, path)
    print("saved:", path)
