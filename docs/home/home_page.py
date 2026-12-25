"""The moving parts of the home page (docs/index.md), a Sphinx extension.

    ```{home-window}
    ```

is the window with the steps of steps.toml, and

    ```{home-slider} wake
    ```

is a clip with a chart whose marker is moved by a slider: sliders/wake.json and
sliders/wake.svg. Both are made from these files at every build of the site;
README.md in this folder tells how to change them.
"""
import html
import json
from pathlib import Path

from docutils import nodes
from sphinx.util.docutils import SphinxDirective

import steps

HERE = Path(__file__).resolve().parent
MEDIA = "_static/home"                           # as seen from index.html


def escape(text):
    return html.escape(text, quote=False)


class Widget(SphinxDirective):
    """What both directives need."""

    def read(self, name):
        """A file of this folder; the page is built again when it changes."""
        path = HERE / name
        if not path.is_file():
            raise self.error(f"docs/home/{name} is missing")
        self.env.note_dependency(str(path))
        return path.read_text(encoding="utf-8")

    def video(self, name, label, first=False):
        """A clip. Only the first one of the page has its still picture from the start."""
        for file in (f"{name}.mp4", f"{name}.webp"):
            if not (HERE.parent / MEDIA / file).is_file():
                raise self.error(f"docs/{MEDIA}/{file} is missing")
        return (f'<video muted playsinline preload="none" {"" if first else "data-"}poster="{MEDIA}/{name}.webp" '
                f'data-src="{MEDIA}/{name}.mp4" aria-label="{html.escape(label)}"></video>')


class HomeWindow(Widget):
    """The window: one script that changes step by step."""

    def run(self):
        tabs, chips, panels = [], [], []
        self.read("steps.toml")
        for t, tab in enumerate(steps.tabs()):
            tabs.append(f'<button type="button" data-go="{len(panels)}" data-tab="{t}">{escape(tab["title"])}</button>')
            row = []
            for step in tab["step"]:
                row.append(f'<button type="button" data-go="{len(panels)}"><i></i>{escape(step["title"])}</button>')
                panels.append(self.panel(step, t, first=not panels))
            chips.append(f'<div class="lf-chips" data-tab="{t}">{"".join(row)}</div>')
        return [nodes.raw("", f'''<div class="lf-win" role="group" aria-label="One script, changed step by step">
<div class="lf-tabs">{"".join(tabs)}</div>
<div class="lf-bar">{"".join(chips)}<div class="lf-ctl"><button type="button" data-do="back" aria-label="Step back">&#8249;</button>\
<button type="button" data-do="play">Play</button><button type="button" data-do="next" aria-label="Next step">&#8250;</button></div></div>
<div class="lf-stack">{"".join(panels)}</div>
</div>''', format="html")]

    def panel(self, step, tab, first):
        """Equation, script, clip and sentence of one step."""
        name = step["script"]
        pages = [page.partition("#") for page in step["page"] if page.partition("#")[0] in self.env.found_docs]
        if not pages:
            raise self.error(f"steps.toml, {name}: there is no page {' or '.join(step['page'])}")
        page, hash_sign, section = pages[0]
        link = self.env.app.builder.get_relative_uri(self.env.docname, page) + hash_sign + section
        return f'''<div class="lf-step{" lf-on" if first else ""}" id="{name}" data-tab="{tab}">
<div class="lf-eq" role="math" aria-label="{html.escape(step["read"])}">{self.read(f"equations/{name}.svg")}</div>
<div class="highlight"><pre tabindex="0">{self.script(step)}</pre></div>
{self.video(name, step["say"], first)}
<p>{escape(step["say"])} <a href="{link}">Example</a></p></div>'''

    def script(self, step):
        """The printed script; the marked parts have the colour of their term."""
        name = step["script"]
        lines = self.read(f"scripts/{name}.py").rstrip("\n").split("\n")
        shown, bars = [escape(line) for line in lines], [""] * len(lines)
        for colour in ("teal", "amber", "blue"):
            for mark in step.get(colour, []):
                before, _, text = mark.rpartition("|")
                hits = [i for i, line in enumerate(lines) if before + text in line]
                if len(hits) != 1:
                    raise self.error(f'steps.toml, {name}: "{before + text}" stands in {len(hits)} lines of the script, not in one')
                i, old = hits[0], escape(before + text)
                shown[i] = shown[i].replace(old, f'{escape(before)}<mark class="lf-{colour}">{escape(text)}</mark>', 1)
                if colour in step["new"]:
                    bars[i] = f" lf-new lf-{colour}"
        return "".join(f'<span class="lf-ln{bar}">{line}\n</span>' for bar, line in zip(bars, shown))


class HomeSlider(Widget):
    """A clip and a chart; the slider chooses the state that both show."""

    required_arguments = 1

    def run(self):
        name = self.arguments[0]
        data = json.loads(self.read(f"sliders/{name}.json"))
        *_, value, x, y, text = data["states"][-1]
        chart = self.read(f"sliders/{name}.svg").replace(
            "</svg>", f'<text class="lf-now" x="9" y="14">{text}</text><circle class="lf-dot" r="6" cx="{x}" cy="{y}"/></svg>')
        low, middle, high = data["axis"]
        return [nodes.raw("", f'''<div class="lf-clip">{self.video(name, data["clip"])}</div>
<div class="lf-chart" data-states="{html.escape(json.dumps(data["states"]))}">{chart}
<input type="range" min="{data["min"]}" max="{data["max"]}" step="1" value="{value}" aria-label="{html.escape(data["name"])}" aria-valuetext="{text}">
<div class="lf-ends"><span>{low}</span><span>{middle}</span><span>{high}</span></div></div>''', format="html")]


def add_files(app, pagename, templatename, context, doctree):
    """The style and the script of the home page, for that page only."""
    if pagename == "index":
        app.add_css_file("home/home.css", priority=900)       # after theme.css
        app.add_js_file("home/home.js", loading_method="defer")


def setup(app):
    app.add_directive("home-window", HomeWindow)
    app.add_directive("home-slider", HomeSlider)
    app.connect("html-page-context", add_files)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
