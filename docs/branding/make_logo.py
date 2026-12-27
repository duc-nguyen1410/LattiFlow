"""Rebuild the LattiFlow logos: edit the settings, run python make_logo.py.

This writes the four SVG files beside the script. Their letters are text, so they look right only where the font Inter
is installed. With the font file (variable font, https://rsms.me/inter, SIL Open Font License 1.1)

    python make_logo.py path/to/Inter-VariableFont_opsz,wght.ttf

it also writes the files for docs/resources/logo.md, the footer and the tab icon of the site into docs/_static/logo:
SVG with the letters as outlines, and PNG. They look the same on every computer. This part needs matplotlib, which
brings fontTools.
"""
import sys
from pathlib import Path

TAGLINE = "Flow simulation, stability and optimization"
FONT = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
WIDTH, PAD, NAME_SIZE, TAG_SIZE = 220, 20, 44, 12  # px
PNG_WIDTH = 2080, 1024  # px: logo, icon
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
        f'width="{w}" height="{h}">\n  <title>{title}</title>\n{body}</svg>\n', newline="\n")


for theme, (a, b, c) in THEMES.items():
    name = text(50, NAME_SIZE, 600, "", f'<tspan fill="{a}">Latti</tspan><tspan fill="{b}">Flow</tspan>')
    save("name", theme, 70, "LattiFlow", name)
    save("tagline", theme, 92, f"LattiFlow: {TAGLINE}",
         name + text(74, TAG_SIZE, 400, f' fill="{c}"', TAGLINE))


def kerning(font, a, b):
    """What the font adds between two glyphs (table GPOS, pair adjustment)."""
    for lookup in font["GPOS"].table.LookupList.Lookup:
        for t in lookup.SubTable:
            t = getattr(t, "ExtSubTable", t)
            if t.LookupType != 2 or a not in t.Coverage.glyphs:
                continue
            if t.Format == 1:
                pairs = {r.SecondGlyph: r.Value1 for r in t.PairSet[t.Coverage.glyphs.index(a)].PairValueRecord}
                if b not in pairs:
                    continue
                value = pairs[b]
            else:
                value = t.Class1Record[t.ClassDef1.classDefs.get(a, 0)].Class2Record[t.ClassDef2.classDefs.get(b, 0)].Value1
            return getattr(value, "XAdvance", 0)
    return 0


def outline(font, line, size, y):
    """The outline of each letter of a line, WIDTH px wide: the rest is shared out between the letters, as in the SVG with text."""
    from fontTools.pens.basePen import BasePen
    from matplotlib.path import Path as Curve

    class Pen(BasePen):
        def add(self, code, *points):
            self.points += [(x + k * a, y - k * b) for a, b in points]
            self.codes += [code] * len(points)

        def _moveTo(self, p): self.add(Curve.MOVETO, p)
        def _lineTo(self, p): self.add(Curve.LINETO, p)
        def _qCurveToOne(self, p, q): self.add(Curve.CURVE3, p, q)
        def _closePath(self): self.add(Curve.CLOSEPOLY, (0, 0))

    glyphs, k = font.getGlyphSet(), size / font["head"].unitsPerEm
    names = [font.getBestCmap()[ord(c)] for c in line]
    steps = [k * (font["hmtx"][a][0] + (kerning(font, a, b) if b else 0)) for a, b in zip(names, names[1:] + [None])]
    gap, x, letters = (WIDTH - sum(steps)) / (len(line) - 1), PAD, []
    for name, step in zip(names, steps):
        pen = Pen(glyphs)
        pen.points, pen.codes = [], []
        glyphs[name].draw(pen)
        if pen.codes:  # not a space
            letters.append(Curve(pen.points, pen.codes))
        x += step + gap
    return letters


def icon():
    """The nine numbers of a lattice cell (D2Q9), longer where the flow goes: lines (x, y, x, y, colour) in a square of 64."""
    x, y, d = 24, 32, 0.5 ** 0.5
    white, teal, _ = THEMES["dark"]
    rays = ([(a, b, 0, 16, white) for a, b in ((0, -1), (0, 1), (-1, 0), (-d, -d), (-d, d))]
            + [(a, b, 9.5, 32, teal) for a, b in ((1, 0), (d, -d), (d, d))])
    return [(x + r * a, y + r * b, x + s * a, y + s * b, colour) for a, b, r, s, colour in rays]


def site_files(font_file):
    """SVG with outlines and PNG with a transparent background, in docs/_static/logo."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    from matplotlib.figure import Figure
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path as Curve

    folder = Path(__file__).resolve().parent.parent / "_static" / "logo"
    folder.mkdir(exist_ok=True)

    def canvas(w, h):
        ax = Figure((w / 100, h / 100)).add_axes((0, 0, 1, 1))  # 1 unit = 0.01 in = 0.72 pt
        ax.set(xlim=(0, w), ylim=(h, 0))
        ax.axis("off")
        return ax

    def write(file, w, h, body, ax, png_width):
        (folder / f"{file}.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">\n'
                                            f"  <title>LattiFlow</title>\n{body}</svg>\n", newline="\n")
        ax.figure.savefig(folder / f"{file}.png", dpi=100 * png_width / w, transparent=True, metadata={"Software": None})

    bold, regular = (instantiateVariableFont(TTFont(font_file), {"wght": w, "opsz": 14}) for w in (600, 400))
    name, tag = outline(bold, "LattiFlow", NAME_SIZE, 50), outline(regular, TAGLINE, TAG_SIZE, 74)
    svg = {Curve.MOVETO: "M", Curve.LINETO: "L", Curve.CURVE3: "Q", Curve.CLOSEPOLY: "Z"}
    for theme, (a, b, c) in THEMES.items():
        for kind, h, parts in (("name", 70, [(a, name[:5]), (b, name[5:])]),
                               ("tagline", 92, [(a, name[:5]), (b, name[5:]), (c, tag)])):
            w = WIDTH + 2 * PAD
            ax, body = canvas(w, h), ""
            for colour, letters in parts:
                ax.add_patch(PathPatch(Curve.make_compound_path(*letters), facecolor=colour, edgecolor="none"))
                d = "".join(svg[code] + ("" if code == Curve.CLOSEPOLY else " ".join(f"{v:.2f}" for v in points))
                            for letter in letters for points, code in letter.iter_segments(simplify=False))
                body += f'  <path fill="{colour}" d="{d}"/>\n'
            write(f"lattiflow-{kind}-{theme}", w, h, body, ax, PNG_WIDTH[0])

    navy, ax = THEMES["light"][0], canvas(64, 64)
    ax.add_patch(Rectangle((14, 14), 36, 36, facecolor=navy, edgecolor=navy, linewidth=28 * 0.72, joinstyle="round"))
    body = f'  <rect width="64" height="64" rx="14" fill="{navy}"/>\n  <g stroke-width="7" stroke-linecap="round">\n'
    for x, y, x2, y2, colour in icon():
        ax.plot((x, x2), (y, y2), color=colour, linewidth=7 * 0.72, solid_capstyle="round")
        body += f'    <path stroke="{colour}" d="M{x:.2f} {y:.2f}L{x2:.2f} {y2:.2f}"/>\n'
    write("lattiflow-icon", 64, 64, body + "  </g>\n", ax, PNG_WIDTH[1])


if len(sys.argv) > 1:
    site_files(sys.argv[1])
