"""Rebuild the LattiFlow logos: edit the settings, run python make_logo.py."""
from pathlib import Path

TAGLINE = "Flow simulation, stability and optimization"
FONT = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
WIDTH, PAD, NAME_SIZE, TAG_SIZE = 220, 20, 44, 12  # px
THEMES = {  # Latti, Flow, tagline
    "light": ("#0B2545", "#13A89E", "#5A6B82"),
    "dark": ("#FFFFFF", "#2EC4B6", "#A9B8CC"),
}


def text(y, size, weight, extra, body):
    return (f'  <text x="{PAD}" y="{y}" textLength="{WIDTH}" lengthAdjust="spacing" '
            f'font-family="{FONT}" font-size="{size}" font-weight="{weight}"{extra}>{body}</text>\n')


def save(kind, theme, h, title, body):
    w = WIDTH + 2 * PAD
    Path(__file__).with_name(f"lattiflow-{kind}-{theme}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}">\n  <title>{title}</title>\n{body}</svg>\n')


for theme, (a, b, c) in THEMES.items():
    name = text(50, NAME_SIZE, 600, "", f'<tspan fill="{a}">Latti</tspan><tspan fill="{b}">Flow</tspan>')
    save("name", theme, 70, "LattiFlow", name)
    save("tagline", theme, 92, f"LattiFlow: {TAGLINE}",
         name + text(74, TAG_SIZE, 400, f' fill="{c}"', TAGLINE))
