"""
full.ipynb: the whole pipeline from one notebook.

Every cell of full.ipynb calls run(config, "01"), run(config, "02"), ... Each step runs its own notebook
(pipeline/<step>_*.ipynb) with scripts/run_notebook.py, in its own venv (the steps in config.NEMO_STEPS in .venv-nemo,
the others in .venv-denoise), just like scripts/run_pipeline.sh does:

    - the step's own notebook gets its output and players,
    - its log goes to config.LOG_DIR/<step>.log,
    - full.ipynb shows the output while it comes, and then the step's players.

The kernel of full.ipynb itself can be either venv.
"""

import json
import subprocess
import time


# A progress bar prints many lines; show at most one every this many seconds (and the one at 100%).
PROGRESS_SEC = 15.0


def venv(config, step):
    """The venv folder a step runs in."""
    if step in config.NEMO_STEPS:
        return config.ROOT / ".venv-nemo"
    if step in config.DIARIZEN_STEPS:
        return config.ROOT / ".venv-diarizen"
    return config.ROOT / ".venv-denoise"


def notebook(config, step):
    """The notebook of a step: pipeline/<step>_*.ipynb (there must be exactly one)."""
    found = sorted((config.ROOT / "pipeline").glob(f"{step}_*.ipynb"))
    names = [path.name for path in found]
    assert len(found) == 1, f"step {step}: expected one notebook pipeline/{step}_*.ipynb, found {names}"
    return found[0]


def is_progress(line):
    """True for a line of a progress bar (tqdm)."""
    if "%|" not in line:
        return False
    return "it/s]" in line or "s/it]" in line or "<?" in line or "chunk/s]" in line


def run(config, step):
    """Runs one step in its venv. Shows its output while it runs, and its players at the end. Stops on an error."""
    step_notebook = notebook(config, step)
    python = venv(config, step) / "bin" / "python"

    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.LOG_DIR / f"{step}.log"

    print(f"[{time.strftime('%H:%M:%S')}] {step_notebook.name} in {python.parent.parent.name}; log: {log_path}",
          flush=True)

    command = [str(python), str(config.ROOT / "scripts" / "run_notebook.py"), "--save", str(step_notebook)]
    process = subprocess.Popen(command, cwd=config.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)

    last_progress_shown = 0.0

    try:
        with open(log_path, "w", encoding="utf-8") as log:
            for line in process.stdout:

                # Skip most of the lines of a progress bar.
                if is_progress(line):
                    too_soon = time.monotonic() - last_progress_shown < PROGRESS_SEC
                    if too_soon and "100%" not in line:
                        continue
                    last_progress_shown = time.monotonic()

                log.write(line)
                log.flush()
                print(line, end="", flush=True)

        exit_code = process.wait()

    except BaseException:
        # Stopped in the notebook (the stop button): stop the step too.
        process.terminate()
        process.wait()
        raise

    if exit_code:
        raise RuntimeError(f"step {step} ({step_notebook.name}) failed with exit code {exit_code}: see {log_path}")

    show(step_notebook)


def players(step_notebook):
    """The HTML pages of players that the step's notebook shows, in order."""
    book = json.loads(step_notebook.read_text(encoding="utf-8"))

    pages = []
    for cell in book["cells"]:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "display_data" and "text/html" in output.get("data", {}):
                pages.append("".join(output["data"]["text/html"]))

    return pages


def show(step_notebook):
    """Shows the step's players in this notebook (when it runs in a notebook)."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
    except ImportError:
        return

    if get_ipython() is not None:
        for page in players(step_notebook):
            display(HTML(page))
