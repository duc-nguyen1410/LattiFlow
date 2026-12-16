"""Sphinx configuration of the Lattiflow documentation site.

Build (see docs/README-site.md):

    sphinx-build -b html docs build/site
"""

import importlib.util
import os
import sys
import tomllib
from pathlib import Path

from docutils import nodes
from sphinx import addnodes

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent

project = "Lattiflow"
author = "ducnguyen"
copyright = "2026, ducnguyen"
release = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
version = release

github_url = "https://github.com/duc-nguyen1410/LattiFlow"
# branch that links to files of the repository point to: main has only what is released
github_branch = "development" if "dev" in release else "main"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
]

# The guides are Markdown; the pages that autosummary generates are reStructuredText.
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
templates_path = ["_templates"]
exclude_patterns = []

# -- Markdown (MyST) -----------------------------------------------------------
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_dmath_double_inline = True         # $$...$$ right after a line of text, as on GitHub
myst_heading_anchors = 4                # GitHub-style anchors: [text](guide.md#section)
myst_fence_as_directive = ["mermaid"]   # ```mermaid blocks are drawn as on GitHub

# -- The lattiflow package -----------------------------------------------------
# Docstrings are read from python/lattiflow of this checkout. The compiled module
# lattiflow._core comes from a build: the folder named by LATTIFLOW_BUILD_PYTHON,
# or build/release/python. Without it _core is mocked: the Python API is still
# documented, and the API page says that the compiled module was missing.
source_package = ROOT / "python" / "lattiflow"
build_package = Path(os.environ.get("LATTIFLOW_BUILD_PYTHON",
                                    ROOT / "build" / "release" / "python")) / "lattiflow"
spec = importlib.util.spec_from_file_location(
    "lattiflow", source_package / "__init__.py",
    submodule_search_locations=[str(source_package), str(build_package)])
module = importlib.util.module_from_spec(spec)
sys.modules["lattiflow"] = module
try:
    spec.loader.exec_module(module)
    tags.add("have_core")  # noqa: F821  (tags is defined by Sphinx)
except ImportError as error:
    print(f"lattiflow._core not available ({error}): documenting the Python sources only")
    for name in [n for n in sys.modules if n == "lattiflow" or n.startswith("lattiflow.")]:
        del sys.modules[name]
    sys.path.insert(0, str(ROOT / "python"))
    autodoc_mock_imports = ["lattiflow._core"]

autosummary_generate = True
autodoc_default_options = {"members": True, "undoc-members": True, "member-order": "bysource"}
autodoc_typehints = "description"
napoleon_google_docstring = False
intersphinx_mapping = {"numpy": ("https://numpy.org/doc/stable/", None)}

# -- HTML ----------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "Lattiflow"
html_theme_options = {
    "github_url": github_url,
    "header_links_before_dropdown": 8,
    "navbar_align": "left",
    "show_toc_level": 2,
}


def link_files_to_github(app, doctree):
    """Point links to files that are not pages of the site to the repository.

    The guides link to scripts, logs, data, source files and folders with
    relative paths, which work on GitHub. Here such a link becomes a link to
    the same file on GitHub (instead of a download, or a missing target).
    """
    folder = Path(app.env.doc2path(app.env.docname)).parent
    links = list(doctree.findall(addnodes.download_reference))
    for node in doctree.findall(addnodes.pending_xref):
        if node.get("reftype") != "myst":
            continue
        if not node.get("refdomain"):       # a folder
            links.append(node)
        elif node["refdomain"] == "doc" and node["reftarget"] not in app.env.found_docs:
            links.append(node)              # a Markdown file outside docs/ (the readme)
    for node in links:
        target, _, fragment = node["reftarget"].partition("#")
        if node.get("refdomain") == "doc":
            target, fragment = target + ".md", node.get("reftargetid")
        path = Path(os.path.normpath(folder / target))
        if not path.exists():               # in a slice of the readme: relative to the root
            path = Path(os.path.normpath(ROOT / target))
        if not path.exists() or not path.is_relative_to(ROOT):
            continue
        kind = "tree" if path.is_dir() else "blob"
        uri = f"{github_url}/{kind}/{github_branch}/{path.relative_to(ROOT).as_posix()}"
        if fragment:
            uri += "#" + fragment
        node.replace_self(nodes.reference("", "", *node.children, refuri=uri))


def docstring_marks(app, what, name, obj, options, lines):
    """The docstrings write |u| for a magnitude and a . b for a scalar product.

    reStructuredText reads |...| as a substitution, and autosummary ends the
    summary of a function at the first ". ": a . b is shown as a · b.
    """
    for i, line in enumerate(lines):
        parts = line.replace(" . ", " \u00b7 ").split("``")   # leave |...| in ``literals`` alone
        parts[::2] = [part.replace("|", "\\|") for part in parts[::2]]
        lines[i] = "``".join(parts)


def setup(app):
    # Before Sphinx collects the download links (priority 500).
    app.connect("doctree-read", link_files_to_github, priority=400)
    app.connect("autodoc-process-docstring", docstring_marks)
