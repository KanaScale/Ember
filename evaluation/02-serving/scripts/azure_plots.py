"""Offline serving paper figures. Use measured rows in the same order and styles as the C64 figures."""

import argparse
import csv
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics import renderPDF, renderSVG
from reportlab.pdfgen.canvas import Canvas

from c64_plots import (
    ENGINES,
    FONT,
    category,
    figure,
    group_bars,
    legend,
    panel,
    register_font,
)

TOPIC = Path(__file__).resolve().parents[1]
TRACES = {
    "azure": ("Azure LMM", "azure"),
    "toolagent": ("Mooncake Tool & Agent", "Mooncake-toolagent"),
}
WIDTH = 656


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(fig, out, name, title, about):
    out.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(
        str(out / (name + ".pdf")), pagesize=(fig.width, fig.height), initialFontName=FONT, invariant=True
    )
    pdf.setTitle(title)
    pdf.setSubject(about)
    pdf.setAuthor("Ember")
    renderPDF.draw(fig, pdf, 0, 0)
    pdf.save()
    svg = renderSVG.drawToString(fig).replace(' transform=""', "")
    svg = svg.replace("<title>...</title>", f"<title>{escape(title)}</title>")
    svg = svg.replace("<desc>...</desc>", f"<desc>{escape(about)}</desc>")
    svg = svg.replace(f"font-family: {FONT};", "font-family: Arial, Liberation Sans, sans-serif;")
    svg = svg.replace(
        f'<svg width="{fig.width}" height="{fig.height}"',
        f'<svg width="{fig.width * 2}" height="{fig.height * 2}"',
    )
    svg = (
        svg.replace('id="clip"', f'id="{name}-clip"')
        .replace("url(#clip)", f"url(#{name}-clip)")
        .replace('id="group"', f'id="{name}"')
    )
    svg = "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
    (out / (name + ".svg")).write_text(svg, encoding="utf8", newline="\n")


def bars(fig, x, w, unit, title, labels, groups, width, decimals, vertical=False):
    peak = max(map(max, groups))
    raw = peak / 5
    power = 10 ** math.floor(math.log10(raw))
    step = next(q * power for q in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if q * power >= raw)
    ticks = [round(i * step, 2) for i in range(6)]
    ticks = [int(t) if int(t) == t else t for t in ticks]
    scale = panel(
        fig,
        x,
        w,
        5 * step * (1.23 if vertical else 1.10),
        ticks,
        unit,
        title,
        27 if max(ticks) >= 100 else 22,
    )
    for i, (label, ys) in enumerate(zip(labels, groups, strict=True)):
        center = x + (i + 0.5) * w / len(labels)
        category(fig, center, label)
        group_bars(fig, center, scale, ys, width, decimals, vertical=vertical)


def paper_figure(data):
    fig = figure(WIDTH)
    legend(fig, [(data[g]["engine"], *style[1:]) for g, style in ENGINES.items()], 176, 25)
    return fig


def main(trace="azure", out=None):
    import pypdfium2 as pdfium

    register_font()
    label, directory = TRACES[trace]
    config = json.loads((TOPIC / "config/serving.json").read_text(encoding="utf8"))["offline"]
    count = config["sample_sizes"][trace]
    points = [n for n in config["milestones"] if n <= count]
    source = TOPIC / "data" / directory
    out = out or TOPIC / "figures" / directory
    data = {r["group"]: r for r in read(source / "summary.csv")}
    times = {(r["group"], int(r["n"])): float(r["elapsed_s"]) for r in read(source / "milestones.csv")}
    assert data.keys() == ENGINES.keys() and times.keys() == {(g, n) for g in ENGINES for n in points}
    for g, row in data.items():
        assert int(row["requests"]) == count and times[g, count] == float(row["total_s"])
        assert math.isclose(float(row["ready_s"]) + float(row["processing_s"]), times[g, count])

    def export(fig, suffix, title, about):
        stem = f"{trace}-{suffix}"
        save(fig, out, stem, title, about)
        with pdfium.PdfDocument(out / f"{stem}.pdf") as pdf:
            pdf[0].render(scale=3).to_pil().save(out / f"{stem}.png")

    def values(field, divisor=1):
        return [float(data[g][field]) / divisor for g in ENGINES]

    fig = paper_figure(data)
    bars(fig, 32, 113, "Time (s)", "(a) Startup", ["Process to Ready"], [values("ready_s")], 21, 2)
    windows = ["After Ready", "Including startup"]
    bars(fig, 180, 216, "Time (min)", "(b) Job completion", windows,
         [values("processing_s", 60), values("total_s", 60)], 20, 2)
    bars(fig, 432, 216, "Output tokens/s", "(c) Throughput", windows,
         [values("after_ready_tps"), values("throughput")], 20, 1)
    export(fig, "offline", f"{label} offline serving",
           f"Qwen3-32B BF16, 4 H20 GPUs, 32 GiB each. Time and output throughput over {count:,} requests "
           "from engine readiness and from process launch, both including the final drain.")

    fig = paper_figure(data)
    for i, (subset, unit, denom, caption) in enumerate(
        [
            ([n for n in points if n <= 128], "Time (s)", 1, "(a) First 128 completions"),
            ([n for n in points if n > 128], "Time (min)", 60, "(b) Later completions"),
        ]
    ):
        bars(
            fig,
            40 + 324 * i,
            284,
            unit,
            caption,
            [f"{n:,}" for n in subset],
            [[times[g, n] / denom for g in ENGINES] for n in subset],
            12,
            2,
            True,
        )
    export(fig, "milestones", f"Time from process launch to the Nth complete {label} response",
           f"{label} length replay, {count:,} requests, Qwen3-32B BF16, TP4, 32 GiB per H20. "
           "Measured from before process creation.")

    fig = paper_figure(data)
    for i, (field, unit, divisor, caption) in enumerate([
        ("ttft_ms", "TTFT (s)", 1000, "(a) Time to first token"),
        ("tpot_ms", "TPOT (ms)", 1, "(b) Time per output token"),
        ("latency_ms", "Latency (s)", 1000, "(c) Request latency"),
    ]):
        bars(fig, 37 + i * 218, 175, unit, caption, ["P50", "P95", "P99"],
             [values(f"{field}_p{p}", divisor) for p in (50, 95, 99)], 10, 2 if i == 0 else 1, True)
    export(fig, "latency", f"{label} offline request latency",
           "Per-request percentiles from submission, excluding startup. TPOT excludes single-token outputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", choices=TRACES, default="azure")
    parser.add_argument("--out", type=Path, help="Override the figure output directory")
    args = parser.parse_args()
    main(args.trace, args.out)
