"""Merge all LattiFlow documentation into one PDF.

    python scripts/build_docs_pdf.py            # writes docs/Lattiflow_documentation.pdf

Needs Python 3 (standard library only), Microsoft Edge or Google Chrome, and an
internet connection (marked, KaTeX and Mermaid are loaded from a CDN to render
the Markdown, the LaTeX math and the flowcharts).
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ALG = ["README", "lattice", "grid", "boundary_table", "equilibrium", "streaming",
       "boundary", "moments", "forcing", "collision", "scalar", "time_step",
       "fields", "momentum_exchange", "solver", "geometry", "ibm", "refinement", "vtk",
       "ecs"]
# Pages added later: in the order of the algorithms index, then any others.
_index = (ROOT / "docs/algorithms/README.md").read_text(encoding="utf-8")
for n in re.findall(r"\]\(([a-z_0-9]+)\.md\)", _index) + sorted(
        p.stem for p in (ROOT / "docs/algorithms").glob("*.md")):
    if n not in ALG and (ROOT / f"docs/algorithms/{n}.md").exists():
        ALG.append(n)
# Not in the PDF: the site pages (getting started, examples, resources) and the status lists.
GUIDES = [g for g in ("docs/lbm-guide.md", "docs/multiphase-guide.md", "docs/collision-guide.md", "docs/multiphase/README.md",
                       "docs/adjoint-guide.md", "docs/scalar-porous-guide.md", "docs/ecs-guide.md", "docs/post-guide.md",
                       "docs/mpi-guide.md", "docs/gpu-guide.md", "docs/boundaries/outflow-guide.md",
                       "docs/boundaries/boundary-guide.md",
                       "docs/refined-ibm-guide.md",
                       "docs/user-guide/equations.md", "docs/user-guide/own-terms.md", "docs/user-guide/ready-formulas.md",
                       "docs/units-guide.md", "docs/user-guide/domains.md", "docs/geometry-guide.md", "docs/source-sponge-guide.md",
                       "docs/viz-guide.md",
                       "docs/user-guide/running.md", "docs/user-guide/preflight.md",
                       "docs/user-guide/checkpoint.md", "docs/user-guide/scalars.md",
                       "docs/user-guide/ice.md", "docs/user-guide/bodies.md", "docs/user-guide/particles.md", "docs/user-guide/porous-media.md",
                       "docs/user-guide/two-phase.md", "docs/user-guide/grid-refinement.md",
                       "docs/user-guide/post-processing.md", "docs/user-guide/paraview-output.md")
          if (ROOT / g).exists()]
DOCS = (["readme.md", "docs/methods.md", "docs/code-guide.md"] + GUIDES
        + [f"docs/algorithms/{n}.md" for n in ALG])
OUT_HTML = ROOT / "build" / "docs_pdf" / "lattiflow_docs.html"
OUT_PDF = ROOT / "docs" / "Lattiflow_documentation.pdf"
SITE = "https://duc-nguyen1410.github.io/LattiFlow/"
CODE = "https://github.com/duc-nguyen1410/LattiFlow/"


def doc_id(path):
    return "doc-" + re.sub(r"[^A-Za-z0-9]", "-", str(path.relative_to(ROOT)))


IDS = {(ROOT / d).resolve(): doc_id(ROOT / d) for d in DOCS}


def online(file, target):
    """Address of a page or a file that is not in the PDF: on the site, or on GitHub."""
    path = file.relative_to(ROOT).as_posix()
    if path.startswith("docs/") and path.endswith(".md"):
        return SITE + path[len("docs/"):-len(".md")] + ".html" + target[len(target.split("#")[0]):]
    return f"{CODE}{'tree' if file.is_dir() else 'blob'}/main/{path}"


def prepare(path):
    """Return (markdown, math list): links and images resolved, math protected."""
    text = path.read_text(encoding="utf-8")

    def picture(m):  # a MyST image directive: marked knows none and would print the block as code
        alt = re.search(r"^:alt: *(.*)$", m.group(2), flags=re.M)
        return f"![{alt.group(1) if alt else ''}]({(path.parent / m.group(1)).resolve().as_uri()})"

    text = re.sub(r"```\{image\} *(\S+)\n(.*?)```", picture, text, flags=re.S)
    text = text.replace(" Click the picture to enlarge it.", "")
    # Badges of the readme (they change with time) and label lines of the site.
    text = re.sub(r'<a href="[^"]*"><img alt="[^"]*" src="[^"]*(?:shields\.io|badge\.svg)[^"]*"></a>\n?', "", text)
    text = re.sub(r"^\([\w-]+\)=\n", "", text, flags=re.M)

    def image(m):  # absolute file URL
        alt, target = m.groups()
        return m.group(0) if re.match(r"[a-z]+:", target) else f"![{alt}]({(path.parent / target).resolve().as_uri()})"

    def link(m):  # only the target: the label can hold code or a formula, which are not in this part
        target = m.group(1)
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            return m.group(0)
        file = (path.parent / target.split("#")[0]).resolve()
        return f"](#{IDS[file]})" if file in IDS else f"]({online(file, target)})"

    # A box of the site: its title in bold, its text as a quotation.
    text = re.sub(r"^:::\{admonition\} (.+)\n(?::class:.*\n)?(.*?)^:::$",
                  lambda m: "\n".join("> " + line for line in f"**{m.group(1)}**\n\n{m.group(2).strip()}".split("\n")),
                  text, flags=re.S | re.M)
    # Keep code (fenced and inline) out of link and math processing.
    parts = re.split(r"(```.*?```|`[^`\n]*`)", text, flags=re.S)
    math = []

    def stash(m):
        math.append((m.group(0).startswith("$$"), m.group(1)))
        return f"MATHPH{len(math) - 1}X"

    for k in range(0, len(parts), 2):
        s = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", image, parts[k])
        s = re.sub(r"\$\$(.+?)\$\$", stash, s, flags=re.S)
        s = re.sub(r"(?<![\\$])\$((?:[^$\n]|\n(?!\s*\n))+?)\$", stash, s)
        parts[k] = re.sub(r"\]\(([^)\s]+)\)", link, s)
    return "".join(parts), math


def main():
    docs = []
    for d in DOCS:
        md, math = prepare(ROOT / d)
        docs.append({"id": doc_id(ROOT / d), "path": d, "md": md, "math": math})
    html = TEMPLATE.replace("__DOCS__", json.dumps(docs).replace("</", "<\\/"))
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    browsers = [shutil.which(b) for b in ("msedge", "google-chrome", "chromium", "chrome")]
    browsers += [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    exe = next((b for b in browsers if b and pathlib.Path(b).exists()), None)
    if exe is None:
        sys.exit(f"No Edge/Chrome found; open {OUT_HTML} in a browser and print to PDF.")
    # Own profile: otherwise an Edge/Chrome already open takes the job and no PDF is written.
    profile = OUT_HTML.parent / "browser_profile"
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={profile}",
                    "--virtual-time-budget=60000", "--run-all-compositor-stages-before-draw",
                    f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()], check=True)
    print(f"wrote {OUT_PDF}")


TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>LattiFlow documentation</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/marked@12/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<style>
 @page { size: A4; margin: 18mm 16mm; }
 body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #222; }
 h1 { font-size: 20pt; border-bottom: 2px solid #0072B2; padding-bottom: 4px; }
 h2 { font-size: 14pt; margin-top: 1.4em; border-bottom: 1px solid #ccc; }
 h3 { font-size: 12pt; } h1, h2, h3 { break-after: avoid; }
 .doc { break-before: page; }
 .path { color: #888; font-size: 9pt; font-family: Consolas, monospace; }
 pre { background: #f6f8fa; padding: 8px 10px; border-radius: 4px; font-size: 8.5pt;
       white-space: pre-wrap; word-break: break-word; break-inside: avoid; }
 code { font-family: Consolas, Menlo, monospace; font-size: 9pt; }
 :not(pre) > code { background: #f2f2f2; padding: 0 3px; border-radius: 3px; }
 table { border-collapse: collapse; margin: 0.8em 0; font-size: 9.5pt; break-inside: avoid; }
 th, td { border: 1px solid #ccc; padding: 3px 7px; vertical-align: top; }
 th { background: #eef4f9; }
 img { max-width: 100%; display: block; margin: 0.6em auto; break-inside: avoid; }
 td img { max-width: 180px; margin: 0; }
 .mermaid { text-align: center; break-inside: avoid; margin: 0.8em 0; }
 .mermaid svg { max-height: 150mm; max-width: 100%; height: auto; }
 .katex-display { overflow-x: auto; overflow-y: hidden; }
 blockquote { border-left: 3px solid #ccc; margin-left: 0; padding-left: 10px; color: #555; }
 .cover { text-align: center; padding-top: 30vh; }
 .cover h1 { border: none; font-size: 32pt; }
 .toc { break-before: page; } .toc li { margin: 2px 0; }
 a { color: #0072B2; text-decoration: none; }
</style></head><body>
<div class="cover"><h1>LattiFlow</h1><p style="font-size:14pt">Documentation: readme, methods, code guide, topic guides and algorithm pages</p></div>
<div class="toc"><h1>Contents</h1><ol id="toc"></ol></div>
<div id="content"></div>
<script>
const DOCS = __DOCS__;
const content = document.getElementById("content"), toc = document.getElementById("toc");
for (const d of DOCS) {
  let html = marked.parse(d.md);
  html = html.replace(/MATHPH(\d+)X/g, (_, k) => {
    const [display, tex] = d.math[+k];
    try { return katex.renderToString(tex, {displayMode: display, throwOnError: false}); }
    catch (e) { return tex; }
  });
  const sec = document.createElement("section");
  sec.className = "doc"; sec.id = d.id;
  sec.innerHTML = `<div class="path">${d.path}</div>` + html;
  sec.querySelectorAll("pre > code.language-mermaid").forEach(c => {
    const div = document.createElement("div");
    div.className = "mermaid"; div.textContent = c.textContent;
    c.parentElement.replaceWith(div);
  });
  content.appendChild(sec);
  const h = sec.querySelector("h1, h2");
  toc.insertAdjacentHTML("beforeend",
    `<li><a href="#${d.id}">${h ? h.textContent : d.path}</a> <span class="path">${d.path}</span></li>`);
}
mermaid.initialize({startOnLoad: false, theme: "neutral", flowchart: {htmlLabels: false}});
mermaid.run({querySelector: ".mermaid"});
</script></body></html>
"""

if __name__ == "__main__":
    main()
