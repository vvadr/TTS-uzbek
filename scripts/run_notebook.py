"""
Runs the code cells of a notebook in order, without Jupyter (for example on the DGX Spark, inside tmux).

    python scripts/run_notebook.py pipeline/04_chunk.ipynb
    python scripts/run_notebook.py --save pipeline/07_finalize.ipynb

--save   writes what every cell prints into the notebook, as that cell's output, after every cell. So the notebook
         shows the run when you open it (the code itself is not changed; reload the notebook in VS Code if it is open).
         The before / after players of pipeline/scripts/review.py go in too: while a cell runs, the folder in the
         environment variable RUN_NOTEBOOK_HTML collects them.

--set NAME=VALUE   replaces a line `NAME = ...` inside a notebook cell. (The pipeline's settings are in
                   pipeline/config.py instead: edit that file before a run. The pipeline notebooks have no such lines.)

The notebook runs in its own folder, like in Jupyter, and that folder is on sys.path, so the notebook can import the
files next to it (config.py, scripts/). Figures are saved, not shown (MPLBACKEND=Agg).
"""

import argparse
import io
import json
import os
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path


class Tee(io.TextIOBase):
    """Prints to the terminal, and keeps a copy of everything for the notebook."""

    def __init__(self, terminal):
        self.terminal = terminal
        self.copy = io.StringIO()

    def write(self, text):
        self.terminal.write(text)
        self.terminal.flush()
        return self.copy.write(text)

    def flush(self):
        self.terminal.flush()


def stamp(message):
    """Prints a message with the date and time in front."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def set_values(cells, assignments):
    """--set: replaces the line `NAME = ...` of the first cell that has one with `NAME = VALUE`."""
    for assignment in assignments:
        name, equals, value = assignment.partition("=")
        name = name.strip()
        assert equals and name.isidentifier(), f"--set needs NAME=VALUE, got {assignment!r}"

        line = re.compile(rf"^{re.escape(name)}\s*=.*$", re.MULTILINE)

        index = None
        for i, cell in enumerate(cells):
            if line.search(cell):
                index = i
                break
        assert index is not None, f"no cell has a line `{name} = ...`"

        # The new line is given as a function's result, so a backslash in VALUE is kept as it is.
        new_line = f"{name} = {value}"
        cells[index] = line.sub(lambda match, text=new_line: text, cells[index], count=1)


def save_outputs(notebook_path, book, cell_index, text, count, error=None, pages=()):
    """Writes one cell's outputs into the notebook (through a temporary file)."""
    cell = book["cells"][cell_index]
    cell["execution_count"] = count
    cell["outputs"] = []

    # What the cell printed.
    if text:
        cell["outputs"].append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})

    # The players it showed.
    for page in pages:
        cell["outputs"].append({"output_type": "display_data", "metadata": {},
                                "data": {"text/html": page.splitlines(keepends=True)}})

    # The error, if it failed.
    if error:
        cell["outputs"].append({"output_type": "error", "ename": type(error).__name__, "evalue": str(error),
                                "traceback": traceback.format_exception(error)})

    temporary = notebook_path.with_name(notebook_path.name + ".tmp")
    temporary.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, notebook_path)


def collected_pages(folder):
    """The HTML pages that the players of a cell left in `folder`, in order."""
    return [page.read_text(encoding="utf-8") for page in sorted(Path(folder).glob("*.html"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--save", action="store_true", help="write the printed output into the notebook")
    args = parser.parse_args()

    notebook_path = Path(args.notebook).resolve()
    book = json.load(open(notebook_path, encoding="utf-8"))

    # The code cells: where each is in the notebook, and its code.
    code_cell_indexes = [i for i, cell in enumerate(book["cells"]) if cell["cell_type"] == "code"]
    cells = ["".join(book["cells"][i]["source"]) for i in code_cell_indexes]

    set_values(cells, args.set)

    # Like Jupyter: run in the notebook's folder, which is on sys.path.
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(notebook_path.parent)
    sys.path.insert(0, str(notebook_path.parent))

    message = f"{notebook_path.name}: {len(cells)} code cells"
    for assignment in args.set:
        message += f"\n    --set {assignment}"
    stamp(message)

    # This run's outputs replace the old ones.
    if args.save:
        for i in code_cell_indexes:
            book["cells"][i]["outputs"] = []
            book["cells"][i]["execution_count"] = None

    variables = {"__name__": "__main__"}           # shared by all cells, like in a notebook
    started = time.time()

    for number, code in enumerate(cells, start=1):
        first_line = next((line for line in code.splitlines() if line.strip()), "")
        stamp(f"cell {number}/{len(cells)}: {first_line[:80]}")

        # Print to the terminal and keep a copy.
        tee = Tee(sys.stdout)
        terminal, sys.stdout = sys.stdout, tee

        # A folder where review.Page.show() leaves the players of this cell.
        players_folder = tempfile.TemporaryDirectory()
        os.environ["RUN_NOTEBOOK_HTML"] = players_folder.name

        try:
            exec(compile(code, f"{notebook_path.name} cell {number}", "exec"), variables)
        except BaseException as error:
            sys.stdout = terminal
            if args.save:
                save_outputs(notebook_path, book, code_cell_indexes[number - 1], tee.copy.getvalue(), number, error,
                             collected_pages(players_folder.name))
            raise
        finally:
            sys.stdout = terminal

        if args.save:
            save_outputs(notebook_path, book, code_cell_indexes[number - 1], tee.copy.getvalue(), number,
                         pages=collected_pages(players_folder.name))

        players_folder.cleanup()

    stamp(f"all cells done in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
