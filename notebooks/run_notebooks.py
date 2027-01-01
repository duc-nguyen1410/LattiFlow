"""Run the notebooks from the command line and report whether their checks pass.

    pip install lattiflow matplotlib jupyter
    python run_notebooks.py                  # the seven notebooks of this folder
    python run_notebooks.py N01 N04          # some of them
    python run_notebooks.py --solutions N01  # the solutions of the exercises
    python run_notebooks.py --save N01       # also store the new output in the file

A notebook passes when every cell runs and its check cell prints "all checks
passed". The script prints the time and the check results of each notebook and
ends with exit code 1 if one of them fails. The continuous integration runs the
same script (.github/workflows/ci.yml).
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

FOLDER = Path(__file__).resolve().parent
PASSED = "all checks passed"


def printed(cell):
    """The text that a cell printed."""
    return "".join(o["text"] for o in cell.get("outputs", []) if o["output_type"] == "stream")


def run(path, cell_timeout, save):
    """Execute one notebook; returns (passed, seconds, text to show)."""
    book = nbformat.read(path, as_version=4)
    metadata = book.metadata.copy()
    client = NotebookClient(book, timeout=cell_timeout, kernel_name="python3", record_timing=False,
                            resources={"metadata": {"path": str(path.parent)}})
    start = time.perf_counter()
    try:
        client.execute()
    except (CellExecutionError, CellTimeoutError, DeadKernelError) as error:
        text = re.sub(r"\x1b\[[0-9;]*m", "", str(error))      # without the colours of the traceback
        return False, time.perf_counter() - start, text
    seconds = time.perf_counter() - start
    check = printed([c for c in book.cells if c.cell_type == "code"][-1])
    if PASSED not in check:
        return False, seconds, f'the last code cell did not print "{PASSED}":\n{check}'
    if save:
        book.metadata = metadata                              # nothing about this machine in the file
        nbformat.write(book, path)
    return True, seconds, check


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="first letters of the file names, for example N01 (default: all)")
    parser.add_argument("--solutions", action="store_true", help="run the notebooks in solutions/ instead")
    parser.add_argument("--threads", type=int, help="CPU threads of the solver (default: every core)")
    parser.add_argument("--cell-timeout", type=int, default=900, help="longest time of one cell in seconds (default 900)")
    parser.add_argument("--save", action="store_true", help="write the new output into the notebooks that pass")
    args = parser.parse_args()

    os.environ.pop("MPLBACKEND", None)      # with "Agg", a notebook stores a warning in place of each figure
    if args.threads:
        os.environ["LATTIFLOW_NUM_THREADS"] = str(args.threads)     # the notebook kernels inherit it
    folder = FOLDER / "solutions" if args.solutions else FOLDER
    books = sorted(folder.glob("N*.ipynb"))
    for name in args.names:
        if not any(b.name.startswith(name) for b in books):
            parser.error(f"no notebook starts with {name} in {folder}")
    if args.names:
        books = [b for b in books if b.name.startswith(tuple(args.names))]

    results = []
    for book in books:
        print(f"=== {book.name}", flush=True)
        passed, seconds, text = run(book, args.cell_timeout, args.save)
        print(f"{text.rstrip()}\n--- {'passed' if passed else 'FAILED'} in {seconds:.0f} s\n", flush=True)
        results.append((book.name, passed, seconds))

    print(f"{'notebook':38s}  result   time (s)")
    for name, passed, seconds in results:
        print(f"{name:38s}  {'passed' if passed else 'FAILED'}   {seconds:6.0f}")
    print(f"{'total':38s}           {sum(r[2] for r in results):6.0f}")
    return 0 if results and all(r[1] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
