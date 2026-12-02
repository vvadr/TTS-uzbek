"""full.ipynb: the whole pipeline from one notebook. Each step runs its own notebook (pipeline/<step>_*.ipynb) with
scripts/run_notebook.py, in its own venv (C.NEMO_STEPS in .venv-nemo, the others in .venv-denoise), as
scripts/run_pipeline.sh does: the step's notebook gets its output and players, its log goes to C.LOG_DIR/<step>.log,
and full.ipynb shows the output as it comes, then the step's players. The kernel of full.ipynb can be either venv.
"""
import json
import subprocess
import time

PROGRESS_SEC = 15.0   # a progress bar's line is shown at most this often (and when it reaches 100%)


def venv(C, step):
    return C.ROOT / (".venv-nemo" if step in C.NEMO_STEPS else ".venv-denoise")


def notebook(C, step):
    found = sorted((C.ROOT / "pipeline").glob(f"{step}_*.ipynb"))
    assert len(found) == 1, f"step {step}: expected one notebook pipeline/{step}_*.ipynb, found {[p.name for p in found]}"
    return found[0]


def is_progress(line):
    return "%|" in line and ("it/s]" in line or "s/it]" in line or "<?" in line or "chunk/s]" in line)


def run(C, step):
    """Runs one step in its venv; raises when it fails. Shows its output while it runs and its players at the end."""
    nb, py = notebook(C, step), venv(C, step) / "bin" / "python"
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = C.LOG_DIR / f"{step}.log"
    print(f"[{time.strftime('%H:%M:%S')}] {nb.name} in {py.parent.parent.name}; log: {log_path}", flush=True)
    proc = subprocess.Popen([str(py), str(C.ROOT / "scripts" / "run_notebook.py"), "--save", str(nb)], cwd=C.ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = 0.0
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            for line in proc.stdout:              # a progress bar's updates come as lines too: show a few of them
                if is_progress(line) and "100%" not in line and time.monotonic() - last < PROGRESS_SEC:
                    continue
                if is_progress(line):
                    last = time.monotonic()
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
        code = proc.wait()
    except BaseException:                         # interrupted in the notebook: stop the step too
        proc.terminate()
        proc.wait()
        raise
    if code:
        raise RuntimeError(f"step {step} ({nb.name}) failed with exit code {code}: see {log_path}")
    show(nb)


def players(nb):
    """The HTML the step's notebook displayed (its review players), in order."""
    book = json.loads(nb.read_text(encoding="utf-8"))
    return ["".join(o["data"]["text/html"]) for c in book["cells"] for o in c.get("outputs", [])
            if o.get("output_type") == "display_data" and "text/html" in o.get("data", {})]


def show(nb):
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
    except ImportError:
        return
    if get_ipython() is not None:
        for page in players(nb):
            display(HTML(page))
