"""Sphinx configuration of the LattiFlow documentation site.

Build (see docs/README-site.md):

    sphinx-build -b html docs build/site
"""

import base64
import importlib.util
import json
import os
import re
import sys
import tomllib
from pathlib import Path

from docutils import nodes
from sphinx import addnodes

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent

project = "LattiFlow"
author = "Van Duc Nguyen"
copyright = "2026, Van Duc Nguyen"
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
    "home_page",                       # docs/home/home_page.py: the moving parts of index.md
]
sys.path.insert(0, str(DOCS / "home"))

# The guides are Markdown; the pages that autosummary generates are reStructuredText.
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
templates_path = ["_templates"]
# solver.py and refined.py hold the code of lattiflow.Solver and lattiflow.RefinedSolver, which the
# API pages show under the package (the module template leaves the two modules out too)
exclude_patterns = ["api/generated/lattiflow.solver*.rst", "api/generated/lattiflow.refined*.rst", "api/generated/combinations-*.md"]

# -- Markdown (MyST) -----------------------------------------------------------
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_dmath_double_inline = True         # $$...$$ right after a line of text, as on GitHub
myst_heading_anchors = 4                # GitHub-style anchors: [text](guide.md#section)
# A formula wider than the text goes on in a new line; without this, its end is cut off.
mathjax4_config = {"output": {"displayOverflow": "linebreak"}}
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
html_title = "LattiFlow"
html_favicon = "_static/logo/lattiflow-icon.svg"
html_theme_options = {
    "github_url": github_url,
    "logo": {"text": 'Latti<span class="lf-flow">Flow</span>'},
    "header_links_before_dropdown": 6,  # the others are in the menu "More"
    "navbar_align": "left",
    "show_toc_level": 2,
    "secondary_sidebar_items": ["page-toc"],
    "footer_start": ["footer-logo", "copyright"],
}
html_sidebars = {"**": ["sidebar-nav-bs"]}
html_static_path = ["_static"]
html_css_files = ["theme.css",          # the look of every page
                  "cards.css"]          # cards that open a page: docs/examples/index.md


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
        if path.suffix == ".ipynb":         # a notebook: its page on this site
            uri = app.builder.get_relative_uri(app.env.docname, f"notebooks/{path.stem}")
            node.replace_self(nodes.reference("", "", *node.children, refuri=uri))
            continue
        kind = "tree" if path.is_dir() else "blob"
        uri = f"{github_url}/{kind}/{github_branch}/{path.relative_to(ROOT).as_posix()}"
        if fragment:
            uri += "#" + fragment
        node.replace_self(nodes.reference("", "", *node.children, refuri=uri))


def keep_numbers_together(app, doctree):
    """No line break inside a number (41 004, 2.4 · 10¹⁰) or between a number and its unit (12 %, 3.4 s)."""
    space = re.compile(r"(?<=\d) (?=(\d{3}|%|s|ms|min|h|kB|MB|GB)(?!\w))"
                       r"|(?<=\d) (?=[·×] 10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹])|(?<=\d [·×]) (?=10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹])")
    code = (nodes.literal, nodes.literal_block, nodes.math, nodes.math_block, nodes.raw)
    for text in list(doctree.findall(nodes.Text)):
        if not isinstance(text.parent, code):
            text.parent.replace(text, nodes.Text(space.sub("\u00a0", text)))


def write_notebook_pages(app):
    """Write docs/notebooks/<name>.md for every notebook and solution: text, code and saved results.

    The notebooks are not run here.
    """
    folder = DOCS / "notebooks"
    folder.mkdir(exist_ok=True)
    for notebook in sorted((ROOT / "notebooks").rglob("N*.ipynb")):
        page = []
        for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "markdown":
                page.append(source)
                continue
            page.append(f"```python\n{source}\n```")
            for output in cell["outputs"]:
                if output["output_type"] == "stream":
                    page.append(f"```text\n{''.join(output['text']).rstrip()}\n```")
                elif "image/png" in output.get("data", {}):
                    image = f"{notebook.stem}_{len(page)}.png"
                    (folder / image).write_bytes(base64.b64decode("".join(output["data"]["image/png"])))
                    page.append(f"![Figure drawn by the code above]({image})")
        title, _, rest = page[0].partition("\n")
        file = f"{github_branch}/{notebook.relative_to(ROOT).as_posix()}"
        note = (f"This page shows the notebook with its saved results. To run it yourself: "
                f"[download]({github_url}/raw/{file}) or "
                f"[open on GitHub]({github_url}/blob/{file}).")
        page[0] = f"{title}\n\n:::{{note}}\n{note}\n:::\n{rest}"
        (folder / f"{notebook.stem}.md").write_text("\n\n".join(page) + "\n", encoding="utf-8")


def write_combinations(app):
    """Write the two parts of user-guide/combinations.md from the table in python/lattiflow/combinations.py."""
    spec = importlib.util.spec_from_file_location("combinations", ROOT / "python" / "lattiflow" / "combinations.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    name = {k: re.sub(r"^(an?|the) ", "", v[0]) for k, v in table.FEATURES.items()}
    short = {k: v.split(" (")[0] for k, v in name.items()}
    where = {"": "both", "regular": "regular", "refined": "refined", "2D": "both, only 2D"}
    count = {}
    for _, b, *_ in table.NOT_TOGETHER:
        count[b] = count.get(b, 0) + 1
    columns = sorted(count, key=lambda k: -count[k])

    def code(text, mark):
        return re.sub(r'(\w+="[^"]*"|"\w+"|\b(?:set|add|start)_\w+)', mark, text)

    pairs = {}
    for a, b, grid, reason, way in table.NOT_TOGETHER:
        pairs[a, b] = pairs[b, a] = (grid, reason, way)
    html = ['<div class="lf-matrix"><table><thead><tr><th></th>'
            + "".join(f"<th><span>{short[c]}</span></th>" for c in columns) + "</tr></thead><tbody>"]
    for a in [k for k in name if any((k, c) in pairs for c in columns)]:
        cells = ""
        for c in columns:
            if a == c:
                cells += '<td class="self"></td>'
            elif (a, c) in pairs:
                grid, reason, way = pairs[a, c]
                note = (f"{where[grid]}: " if grid else "") + reason + (f". Way out: {way}" if way else "")
                cells += (f'<td class="{"part" if grid else "no"}" title="{note.replace(chr(34), "&quot;")}">'
                          f'{"○" if grid else "✕"}</td>')
            else:
                cells += "<td></td>"
        label = code(name[a], r"<code>\1</code>")
        html.append(f"<tr><th>{label}</th>{cells}</tr>")
    lists, tick = [], r"`\1`"
    for c in columns:
        rows = [(a, *pairs[a, c]) for a in name if (a, c) in pairs]
        lists += [f":::{{dropdown}} {short[c][0].upper()}{short[c][1:]}: {len(rows)}", "| Not with | Grid | Reason | Way out |", "|---|---|---|---|"]
        lists += [f"| {code(name[a], tick)} | {where[grid]} | {reason} | {code(way, tick)} |" for a, grid, reason, way in rows]
        lists += [":::", ""]
    folder = DOCS / "api" / "generated"
    folder.mkdir(exist_ok=True)
    for part, text in (("matrix", "\n".join(html) + "\n</tbody></table></div>\n"), ("lists", "\n".join(lists))):
        (folder / f"combinations-{part}.md").write_text(text, encoding="utf-8")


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
    app.connect("builder-inited", write_notebook_pages)
    app.connect("builder-inited", write_combinations)
    # Before Sphinx collects the download links (priority 500).
    app.connect("doctree-read", link_files_to_github, priority=400)
    app.connect("doctree-read", keep_numbers_together)
    app.connect("autodoc-process-docstring", docstring_marks)
