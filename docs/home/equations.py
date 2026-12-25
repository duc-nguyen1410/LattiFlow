r"""Draw the equations of the window on the home page: equations/<script>.svg.

    python docs/home/equations.py            # all of steps.toml
    python docs/home/equations.py body       # one step

Only needed when an equation in steps.toml changes: the site build uses the
finished pictures. Needs LaTeX (standalone, amsmath, TikZ) and dvisvgm.
"""
import pathlib
import re
import subprocess
import sys
import tempfile

import steps

HERE = pathlib.Path(__file__).resolve().parent
# Placeholders: the picture gets a class for each colour, home.css has the colours (light and dark).
COLOURS = {"teal": ("0B7A73", "E1F3F1"), "amber": ("B45309", "FBEBDD"), "blue": ("1D4ED8", "E3EAFD")}
HEAD = r"\documentclass[border=1pt,dvisvgm]{standalone}\usepackage{amsmath,xcolor,tikz}"
HEAD += r"\newcommand\term[2]{\tikz[baseline=(X.base)]\node[fill=#1bg,rounded corners=2pt,inner xsep=2.4pt,"
HEAD += r"inner ysep=2.2pt,text=#1](X){$\displaystyle #2$};}"
for name, (text, back) in COLOURS.items():
    HEAD += rf"\definecolor{{{name}}}{{HTML}}{{{text}}}\definecolor{{{name}bg}}{{HTML}}{{{back}}}"
    HEAD += rf"\newcommand\{name}[1]{{\term{{{name}}}{{#1}}}}"

LATEX = ["latex", "-interaction=nonstopmode", "-halt-on-error"]
if "MiKTeX" in subprocess.run(["latex", "--version"], capture_output=True, text=True).stdout:
    LATEX.append("--disable-installer")          # MiKTeX would ask in a window for optional packages


def picture(name, equation):
    """The equation as SVG text, sized in em, with classes instead of colours."""
    tex = HEAD + r"\begin{document}$\displaystyle\begin{aligned}" + equation.strip().replace("\\\\\n", "\\\\[3pt]\n")
    with tempfile.TemporaryDirectory() as folder:
        pathlib.Path(folder, "eq.tex").write_text(tex + r"\end{aligned}$\end{document}", encoding="utf-8")
        run = subprocess.run(LATEX + ["eq.tex"], cwd=folder, capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(f"{name}: LaTeX failed\n" + "\n".join(line for line in run.stdout.split("\n") if line.startswith("!")))
        subprocess.run(["dvisvgm", "--no-fonts", "--exact-bbox", "--precision=2", "-o", "eq.svg", "eq.dvi"], cwd=folder, check=True, capture_output=True)
        svg = pathlib.Path(folder, "eq.svg").read_text(encoding="utf-8")
    svg = re.sub(r"<\?xml.*?\?>|<!--.*?-->", "", svg, flags=re.S).strip()
    for colour, (text, back) in COLOURS.items():
        svg = re.sub(rf"fill=(['\"])#{text}\1", f'class="lf-{colour}"', svg, flags=re.I)
        svg = re.sub(rf"fill=(['\"])#{back}\1", f'class="lf-{colour}-bg"', svg, flags=re.I)
    svg = re.sub(r"id='g(\d+-\d+)'", rf"id='{name}-\1'", svg)          # names of glyphs are unique on the page
    svg = re.sub(r"xlink:href='#g(\d+-\d+)'", rf"href='#{name}-\1'", svg)
    width = float(re.search(r"width='([\d.]+)pt'", svg).group(1))
    svg = re.sub(r"width='[\d.]+pt' height='[\d.]+pt'", f'style="width:{width / 10:.3f}em" aria-hidden="true"', svg, count=1)
    return re.sub(r"\s*\n\s*", "", svg) + "\n"


if __name__ == "__main__":
    equations = {step["script"]: step["equation"] for tab in steps.read() for step in tab["step"]}
    for name in sys.argv[1:] or equations:
        svg = picture(name, equations[name])
        (HERE / "equations" / f"{name}.svg").write_text(svg, encoding="utf-8", newline="\n")
        print(f"{name}: {len(svg) / 1000:.0f} kB, colours left: {sorted(set(re.findall('#[0-9a-fA-F]{6}', svg))) or 'none'}")
