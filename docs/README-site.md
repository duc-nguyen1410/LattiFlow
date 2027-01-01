# Building the documentation site

The site is built with [Sphinx](https://www.sphinx-doc.org) from the Markdown
files of `docs/` (MyST-Parser, PyData theme). A local build deploys nothing: the pages
are written to `build/site`, which git ignores.

## Build

Create a virtual environment outside the repository and install the packages
of `docs/requirements.txt` (once), then build from the repository root:

```bash
python3 -m venv ~/venvs/lattiflow-docs
source ~/venvs/lattiflow-docs/bin/activate
pip install -r docs/requirements.txt
sphinx-build -b html docs build/site
```

Open `build/site/index.html` in a browser. Python 3.12 or newer is needed
(Sphinx 9.1); the build takes about a minute.

## The Python API pages

The API pages are generated from the docstrings of `python/lattiflow`. The
package imports its compiled module `lattiflow._core`, which Sphinx looks for
in `build/release/python` (written by `bash scripts/build.sh release`), or in
the folder named by `LATTIFLOW_BUILD_PYTHON`:

```bash
LATTIFLOW_BUILD_PYTHON=/path/to/build/release/python sphinx-build -b html docs build/site
```

Without the compiled module the build still succeeds: the API pages then come
from the Python sources alone and say so.

## Rules

- The guides stay readable on GitHub: plain Markdown, relative links, `$...$`
  math. Links to files that are not pages (scripts, data, source files) become
  links to the repository on GitHub (`link_files_to_github` in `docs/conf.py`).
  They point to `development` while the version has `dev` in it, and to `main` for a
  release. Always write such a link as a relative path.
- Every page has one place in the menus: a `toctree` of a section page
  (`docs/user-guide/index.md`, `docs/methodology/index.md`, ...). Without one
  Sphinx warns that it is not included.
- The pages of a topic (guide, tutorial, theory, code, example, validation) stand together in the
  table `TOPICS` of `docs/conf.py`. It makes the line with links below the title of these pages,
  and the longer pages that fold out below the guide in the menu. A new page of a topic goes into
  that table.
- `docs/api/generated/` is written by the build and ignored by git.
- `docs/notebooks/` too: one page per notebook of `notebooks/`, with the results saved in
  it (`write_notebook_pages` in `docs/conf.py`). The build does not run the notebooks.
  Save new results with `python notebooks/run_notebooks.py --save`; a strict build stops
  when a cell draws a figure and none is saved.
  Link to a notebook by its relative path, `../../notebooks/<name>.ipynb`: the link
  opens the page on the site and the notebook on GitHub. A new notebook needs a place in
  the `toctree` and a card in `docs/getting-started/student-quickstart.md`;
  `docs/pictures/notebook_tiles.py` cuts the picture of the card from a figure of the notebook.
- The reference to cite, with the version and the year, stands in `readme.md` and in
  `docs/resources/citing.md`. Change both with every new version.
- Check a change with `sphinx-build -b html -W --keep-going docs build/site`,
  which fails on any warning.
