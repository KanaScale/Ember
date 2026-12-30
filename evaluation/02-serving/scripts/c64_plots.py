"""Render the C64 paper figures from summary.csv. Dimensions and engine styles follow Section 2.5."""

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Group, Line, Rect, String
from reportlab.lib.colors import HexColor, black, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
# Order, colours and hatches are the same as 01-end-to-end/launch-to-reply.
ENGINES = {
    "V": ("vLLM", "#94cffa", "x"),
    "S": ("SGLang", "#ffb43f", "/"),
    "C": ("SGLang + Foundry", "#ffe1c9", "."),
    "B": ("Ember (vLLM ops)", "#c5b3ed", "-"),
    "A": ("Ember (native ops)", "#7eca81", "\\"),
}
PHASES = [
    ("First 25%", "#aacfe9", "/"),
    ("Middle 50%", "#e2e5e9", ""),
    ("Last 25%", "#ffb654", "\\"),
]
FONT = "PaperSans"
WIDTH = 514
BOTTOM, TOP = 32, 158


def register_font():
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path(reportlab.__file__).parent / "fonts/Vera.ttf",
    ]
    pdfmetrics.registerFont(TTFont(FONT, str(next(p for p in candidates if p.is_file()))))


def figure(width):
    fig = Drawing(width, 185, initialFontName=FONT)
    fig.add(Rect(0, 0, width, fig.height, strokeColor=None, fillColor=white))
    return fig


def save(fig, output, stem, title, description):
    description = (
        "Qwen3-32B BF16, 4 H20 GPUs, TP4, 32 GiB/GPU, 128 requests at concurrency 64, "
        "2,048 input and 1,024 output tokens per request. " + description
    )
    pdf = Canvas(
        str(output / (stem + ".pdf")), pagesize=(fig.width, fig.height), initialFontName=FONT, invariant=True
    )
    pdf.setTitle(title)
    pdf.setAuthor("Ember")
    pdf.setSubject(description)
    renderPDF.draw(fig, pdf, 0, 0)
    pdf.save()
    # Keep the same point coordinates in both vector formats. Display SVGs at 2x in the README.
    svg = renderSVG.drawToString(fig)
    svg = svg.replace(' transform=""', "")
    svg = svg.replace("<title>...</title>", f"<title>{escape(title)}</title>")
    svg = svg.replace("<desc>...</desc>", f"<desc>{escape(description)}</desc>")
    svg = svg.replace(f"font-family: {FONT};", "font-family: Arial, Liberation Sans, sans-serif;")
    svg = svg.replace(
        f'<svg width="{fig.width}" height="{fig.height}"',
        f'<svg width="{fig.width * 2}" height="{fig.height * 2}"',
    )
    svg = svg.replace('id="clip"', f'id="{stem}-clip"').replace("url(#clip)", f"url(#{stem}-clip)")
    svg = svg.replace('id="group"', f'id="{stem}"')
    (output / (stem + ".svg")).write_text(svg, encoding="utf8", newline="\n")


def label(fig, x, y, text, size=8.25, anchor="middle", vertical=False):
    group = Group()
    group.translate(x, y)
    if vertical:
        group.rotate(90)
    group.add(String(0, 0, text, fontName=FONT, fontSize=size, textAnchor=anchor, fillColor=black))
    fig.add(group)


def line(fig, x1, y1, x2, y2, width=0.55):
    fig.add(Line(x1, y1, x2, y2, strokeColor=black, strokeWidth=width))


def bar(fig, x, y, w, h, style):
    """Draw finite hatch strokes so both SVG and PDF also work in monochrome."""
    _, color, hatch = style
    fig.add(Rect(x, y, w, h, fillColor=HexColor(color), strokeColor=None))
    if hatch in ("/", "\\", "x"):
        for offset in range(4, int(w + h) + 1, 8):
            a, b = max(0, offset - h), min(w, offset)
            if hatch in ("\\", "x"):
                line(fig, x + a, y + offset - a, x + b, y + offset - b, 0.45)
            if hatch in ("/", "x"):
                line(fig, x + w - a, y + offset - a, x + w - b, y + offset - b, 0.45)
    elif hatch == "-":
        for dy in range(2, int(h), 4):
            line(fig, x, y + dy, x + w, y + dy, 0.45)
    elif hatch == ".":
        for row, dy in enumerate(range(2, int(h), 3)):
            dx = 1.5 + (row % 2) * 2
            while dx < w - 0.6:
                fig.add(Circle(x + dx, y + dy, 0.53, fillColor=black, strokeColor=None))
                dx += 4
    fig.add(Rect(x, y, w, h, strokeColor=black, strokeWidth=0.58, fillColor=None))


def legend(fig, styles, y, gap, swatch=17):
    styles = list(styles)
    size = 8.7
    widths = [swatch + 4 + pdfmetrics.stringWidth(name, FONT, size) for name, _, _ in styles]
    x = (fig.width - sum(widths) - (len(styles) - 1) * gap) / 2
    for style, width in zip(styles, widths):
        bar(fig, x, y - 3.4, swatch, 6.8, style)
        label(fig, x + swatch + 4, y - 3, style[0], size, "start")
        x += width + gap


def panel(fig, x, w, maximum, ticks, unit, caption, unit_offset=21):
    center = (TOP + BOTTOM) / 2

    def scale(value):
        return (TOP - BOTTOM) * value / maximum

    fig.add(Rect(x, BOTTOM, w, TOP - BOTTOM, fillColor=white, strokeWidth=0.58))
    for value in ticks:
        y = BOTTOM + scale(value)
        line(fig, x - 2.5, y, x, y)
        label(fig, x - 4.5, y - 2.7, str(value), 8, "end")
    label(fig, x - unit_offset, center, unit, 9, vertical=True)
    if caption:
        label(fig, x + w / 2, 7, caption, 9.5)
    return scale


def category(fig, x, text):
    line(fig, x, BOTTOM, x, BOTTOM - 2.5)
    label(fig, x, BOTTOM - 11, text)


def group_bars(fig, center, scale, values, width, digits, vertical=False, pad=3):
    for i, (value, style) in enumerate(zip(values, ENGINES.values(), strict=True)):
        x = center + (i - 2) * width
        h = scale(value)
        bar(fig, x - width / 2, BOTTOM, width, h, style)
        text = f"{value:.{digits}f}"
        if vertical:
            label(fig, x + 2.3, BOTTOM + h + 2, text, 6.9, "start", True)
        else:
            label(fig, x, BOTTOM + h + pad, text, 7.25)


def throughput(rows, output):
    fig = figure(WIDTH)
    legend(fig, ENGINES.values(), 176, 15)
    scale = panel(fig, 40, 277, 2200, range(0, 2001, 500), "Output tokens/s", "(a) Output throughput", 28)
    for x, title, field in [(109, "Full batch", "batch_tps"), (248, "Steady state", "steady_tps")]:
        category(fig, x, title)
        group_bars(fig, x, scale, [float(r[field]) for r in rows], 25, 1)
    scale = panel(fig, 355, 151, 38, range(0, 33, 8), "Memory (GiB/GPU)", "(b) Peak memory")
    category(fig, 430.5, "32 GiB budget")
    group_bars(fig, 430.5, scale, [float(r["peak_mib"]) / 1024 for r in rows], 25, 2, pad=6)
    y = BOTTOM + scale(32)
    fig.add(Line(355, y, 506, y, strokeWidth=0.6, strokeDashArray=[3, 2]))
    save(
        fig,
        output,
        "c64-throughput",
        "Output throughput and peak memory",
        "Full batch covers all 128 requests. Steady state covers the middle 65,536 output tokens. "
        "The dashed line marks the per-GPU memory limit of 32 GiB.",
    )


def latency(rows, output):
    fig = figure(WIDTH)
    legend(fig, ENGINES.values(), 176, 15)
    panels = [
        ("ttft_ms", 1000, 42, "TTFT (s)", "(a) Time to first token"),
        ("tpot_ms", 1, 42, "TPOT (ms)", "(b) Time per output token"),
        ("latency_ms", 1000, 80, "Latency (s)", "(c) End-to-end latency"),
    ]
    for i, (metric, divisor, limit, unit, caption) in enumerate(panels):
        left = 33 + 169 * i
        scale = panel(fig, left, 136, limit, range(0, limit + 1, 20 if limit == 80 else 10), unit, caption)
        for j, pct in enumerate((50, 95, 99)):
            center = left + 23 + 45 * j
            category(fig, center, f"P{pct}")
            values = [float(r[f"{metric}_p{pct}"]) / divisor for r in rows]
            group_bars(
                fig, center, scale, values, 7.6, 2 if metric == "ttft_ms" and pct == 50 else 1, vertical=True
            )
    save(
        fig,
        output,
        "c64-latency",
        "Request latency percentiles",
        "P50, P95 and P99 of 128 requests per engine. TTFT and end-to-end latency use seconds. "
        "TPOT uses milliseconds per token.",
    )


def timeline(rows, output):
    fig = figure(252)
    legend(fig, PHASES, 176, 15, 15)
    scale = panel(fig, 32, 215, 95, range(0, 91, 15), "Elapsed time (s)", "")
    names = [
        ("vLLM", ""),
        ("SGLang", ""),
        ("SGLang", "+ Foundry"),
        ("Ember", "(vLLM ops)"),
        ("Ember", "(native ops)"),
    ]
    for i, (row, name) in enumerate(zip(rows, names, strict=True)):
        center = 32 + (i + 0.5) * 215 / 5
        phases = float(row["steady_begin_ns"]) / 1e9, float(row["steady_s"]), float(row["after_steady_s"])
        if abs(sum(phases) - float(row["batch_s"])) > 1e-8:
            raise ValueError(f"Time segments disagree with total for {row['engine']}")
        y = BOTTOM
        for part, style in zip(phases, PHASES, strict=True):
            height = scale(part)
            bar(fig, center - 15, y, 30, height, style)
            fig.add(
                Rect(
                    center - 8.7,
                    y + height / 2 - 4.2,
                    17.4,
                    8.4,
                    fillColor=HexColor(style[1]),
                    strokeColor=None,
                )
            )
            label(fig, center, y + height / 2 - 2.35, f"{part:.1f}", 7.3)
            y += height
        label(fig, center, y + 3.2, f"{float(row['batch_s']):.2f}", 7.8)
        line(fig, center, BOTTOM, center, BOTTOM - 2.5)
        for j, part in enumerate(name):
            label(fig, center, BOTTOM - 11 - j * 9, part, 7.8)
    save(
        fig,
        output,
        "c64-timeline",
        "Batch duration by fraction of output tokens",
        "Time from first submission to output token 32,768, then to token 98,304, then to the last "
        "complete reply. Each stacked bar sums to the full batch duration.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=ROOT / "data/c64")
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "figures/c64")
    args = parser.parse_args()
    with (args.source / "summary.csv").open(encoding="utf8") as f:
        by_engine = {r["group"]: r for r in csv.DictReader(f)}
    results = [by_engine[key] for key in ENGINES]
    args.output.mkdir(parents=True, exist_ok=True)
    register_font()
    for draw in (throughput, latency, timeline):
        draw(results, args.output)
