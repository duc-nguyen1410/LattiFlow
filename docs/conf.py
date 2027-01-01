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
from sphinx.util import logging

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
    "header_links_before_dropdown": 7,  # the others are in the menu "More"
    "navbar_align": "left",
    "show_toc_level": 2,
    "secondary_sidebar_items": ["page-toc"],
    "footer_start": ["footer-logo", "copyright"],
}
html_sidebars = {"**": ["sidebar-nav-bs"],
                 "resources/validation": []}          # no pages below it: the tables get the free column
html_static_path = ["_static"]
html_css_files = ["theme.css",          # the look of every page
                  "cards.css"]          # cards that open a page, and the line of a topic


# The pages of one topic, in all parts of the site: topic_line() links them on every one of them.
# "below": longer pages that fold out below the guide in the menu. "also": pages with their own place in the menu.
# "code": the pages of the source files, the most important one first.
TOPICS = {
    "Walls, inlets and outlets": {
        "guide": "boundaries/boundary-guide",
        "below": {"Open outlets": "boundaries/outflow-guide"},
        "theory": "methods#6-boundary-conditions",
        "code": ["algorithms/boundary", "algorithms/boundary_table", "algorithms/outflow"],
        "example": "examples/river_outfall",
        "validation": "resources/validation#walls-inlets-and-outlets"},
    "Your own terms": {
        "guide": "user-guide/own-terms",
        "also": {"Ready formulas": "user-guide/ready-formulas"},
        "code": ["algorithms/formula"],
        "example": "examples/heart_waves"},
    "Collision models and turbulence": {
        "guide": "collision-guide",
        "theory": "methods#4-one-time-step-pull-streaming--bgk-collision",
        "code": ["algorithms/collision"],
        "example": "examples/taylor_green_turbulence",
        "validation": "resources/validation#collision-models-and-turbulence"},
    "Heat, salt and other scalars": {
        "guide": "user-guide/scalars",
        "below": {"Tutorial": "scalar-porous-guide", "Sources and sponges": "source-sponge-guide"},
        "theory": "methods#7-scalar-transport",
        "code": ["algorithms/scalar", "algorithms/weno_scalar", "algorithms/fine_scalar"],
        "example": "examples/rayleigh_benard",
        "validation": "resources/validation#heat-salt-and-other-scalars"},
    "Ice": {
        "guide": "user-guide/ice",
        "code": ["algorithms/ice"],
        "example": "examples/melting_ice",
        "validation": "resources/validation#ice"},
    "Two-phase flow": {
        "guide": "user-guide/two-phase",
        "below": {"Tutorial": "multiphase-guide", "Scripts": "multiphase/README"},
        "theory": "methods#18-two-phase-flow-conservative-phase-field",
        "code": ["algorithms/phase_field", "algorithms/phase_step", "algorithms/refined_phase"],
        "example": "examples/rising_bubble",
        "validation": "resources/validation#two-phase-flow"},
    "Porous media": {
        "guide": "user-guide/porous-media",
        "also": {"Tutorial": "scalar-porous-guide#5-porous-media"},
        "theory": "methods#9-porous-media-brinkmanforchheimer",
        "example": "examples/porous_channel",
        "validation": "resources/validation#porous-media"},
    "Bodies": {
        "guide": "user-guide/bodies",
        "below": {"Shapes": "geometry-guide", "On refined grids": "refined-ibm-guide", "On springs": "viv/README"},
        "theory": "methods#13-immersed-boundary-method-moving-bodies",
        "code": ["algorithms/ibm", "algorithms/geometry", "algorithms/refined_ibm", "algorithms/momentum_exchange"],
        "example": "examples/viv_cylinder",
        "validation": "resources/validation#bodies"},
    "Dye and grains": {
        "guide": "user-guide/particles",
        "code": ["algorithms/particles"],
        "example": "examples/settling_grains",
        "validation": "resources/validation#dye-and-grains"},
    "Grid refinement": {
        "guide": "user-guide/grid-refinement",
        "theory": "methods#14-grid-refinement-refinedsolver",
        "code": ["algorithms/refinement", "algorithms/refined_blocks", "algorithms/level_coupling",
                 "algorithms/refined_step", "algorithms/refined_follow"],
        "example": "examples/cylinder_refined",
        "validation": "resources/validation#grid-refinement"},
    "ParaView output": {
        "guide": "user-guide/paraview-output",
        "theory": "methods#15-output-vtk-files",
        "code": ["algorithms/vtk", "algorithms/refined_output"]},
    "Checkpoint and restart": {
        "guide": "user-guide/checkpoint",
        "code": ["algorithms/checkpoint"],
        "example": "examples/long_run"},
    "Post-processing": {
        "guide": "user-guide/post-processing",
        "below": {"Tutorial": "post-guide"},
        "theory": "methods#19-post-processing",
        "code": ["algorithms/derivatives", "algorithms/reductions", "algorithms/statistics"],
        "example": "examples/statistics"},
    "Adjoint optimization": {
        "guide": "workflows/adjoint-usage",
        "below": {"Tutorial": "adjoint-guide"},
        "code": ["algorithms/adjoint"],
        "example": "examples/adjoint_shape",
        "validation": "resources/validation#adjoint-optimization"},
    "Steady states and stability": {
        "guide": "workflows/ecs-usage",
        "below": {"Tutorial": "ecs-guide"},
        "theory": "methods#17-exact-coherent-structures-newton-arnoldi-continuation",
        "code": ["algorithms/ecs"],
        "example": "examples/ecs_couette",
        "validation": "resources/validation#steady-states-and-stability"}}

# Records of the project and notes for its developers: the search of the site leaves them out.
NOT_SEARCHED = ["decisions", "feature-catalogue", "baseline", "compressible/design", "release-checklist",
                "README-site", "home/README"]


def topic_line(app, docname, source):
    """Below the title of each page of a topic: a line with links to its other pages (TOPICS).

    The guide of the topic also gets the menu entries of the longer pages that fold out below it.
    """
    def path(page):
        page, _, section = page.partition("#")
        folder = os.path.dirname(docname) or "."
        return os.path.relpath(page, folder).replace(os.sep, "/") + ".md" + (f"#{section}" if section else "")

    for name, topic in TOPICS.items():
        below, also, code = topic.get("below", {}), topic.get("also", {}), topic.get("code", [None])
        if docname not in (topic["guide"], *below.values(), *also.values(), *code):
            continue
        links = {"Guide": topic["guide"], **below, **also, "Theory": topic.get("theory"), "Code": code[0],
                 "Example": topic.get("example"), "Validation": topic.get("validation")}
        line = " ".join(f"**{label}**" if page == docname else f"[{label}]({path(page)})"
                        for label, page in links.items() if page)
        text = source[0].split("\n")
        title = next(i for i, row in enumerate(text) if row.startswith("# "))
        text[title + 1:title + 1] = ["", ":::{div} lf-topic", f"{name} {line}", ":::"]
        if below and docname == topic["guide"]:
            text += ["", "```{toctree}", ":hidden:", ":maxdepth: 1", "",
                     *(f"{label} <{path(page)[:-3]}>" for label, page in below.items()), "```"]
        source[0] = "\n".join(text)


def leave_out_of_search(app, env):
    """Mark the pages of NOT_SEARCHED, so that the search index has no words of them."""
    for page in NOT_SEARCHED:
        env.metadata[page]["nosearch"] = True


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

    The notebooks are not run here. A cell that draws but has no stored figure gives a warning, which stops a strict build.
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
            if "plt.show()" in source and not any("image/png" in output.get("data", {}) for output in cell["outputs"]):
                logging.getLogger(__name__).warning("%s: a cell draws a figure, but none is stored; run notebooks/run_notebooks.py "
                                                    "with --save", notebook.name)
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
    app.connect("source-read", topic_line)
    app.connect("env-updated", leave_out_of_search)
    # Before Sphinx collects the download links (priority 500).
    app.connect("doctree-read", link_files_to_github, priority=400)
    app.connect("doctree-read", keep_numbers_together)
    app.connect("autodoc-process-docstring", docstring_marks)
