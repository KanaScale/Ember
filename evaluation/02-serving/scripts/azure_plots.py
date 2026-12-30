"""Azure LMM paper figures. Use measured rows in the same order and styles as the C64 figures."""

import csv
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
FIGURES = TOPIC / "figures/azure"
DIR = TOPIC / "data/azure"
WIDTH = 656


def read(name):
    with (DIR / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(fig, name, title, about=None):
    out = FIGURES
    out.mkdir(parents=True, exist_ok=True)
    if about is None:
        about = "Azure LMM length replay, 4,096 requests, Qwen3-32B BF16, TP4, 32 GiB per H20. Measured from before process creation."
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


def export(fig, stem, title, about=None):
    import pypdfium2 as pdfium

    save(fig, stem, title, about)
    path = FIGURES / stem
    with pdfium.PdfDocument(path.with_suffix(".pdf")) as pdf:
        pdf[0].render(scale=3).to_pil().save(path.with_suffix(".png"))


def main():
    register_font()
    data = {r["group"]: r for r in read("summary.csv")}
    times = {(r["group"], int(r["n"])): float(r["elapsed_s"]) for r in read("milestones.csv")}
    assert data.keys() == ENGINES.keys() and len(times) == 40
    for g, row in data.items():
        assert int(row["requests"]) == 4096 and times[g, 4096] == float(row["total_s"])
        assert math.isclose(float(row["ready_s"]) + float(row["processing_s"]), times[g, 4096])

    def values(field, divisor=1):
        return [float(data[g][field]) / divisor for g in ENGINES]

    fig = paper_figure(data)
    bars(fig, 32, 113, "Time (s)", "(a) Startup", ["Process to Ready"], [values("ready_s")], 21, 2)
    windows = ["After Ready", "Including startup"]
    bars(fig, 180, 216, "Time (min)", "(b) Job completion", windows,
         [values("processing_s", 60), values("total_s", 60)], 20, 2)
    bars(fig, 432, 216, "Output tokens/s", "(c) Throughput", windows,
         [values("after_ready_tps"), values("throughput")], 20, 1)
    export(fig, "azure-offline", "Azure LMM offline serving",
           "Qwen3-32B BF16, 4 H20 GPUs, 32 GiB each. Time and output throughput over 4,096 requests "
           "from engine readiness and from process launch, both including the final drain.")

    fig = paper_figure(data)
    for i, (subset, unit, denom, caption) in enumerate(
        [
            ([1, 16, 64, 128], "Time (s)", 1, "(a) First 128 completions"),
            ([512, 1024, 2048, 4096], "Time (min)", 60, "(b) Later completions"),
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
    export(fig, "azure-milestones", "Time from process launch to the Nth complete Azure LMM response")

    fig = paper_figure(data)
    for i, (field, unit, divisor, caption) in enumerate([
        ("ttft_ms", "TTFT (s)", 1000, "(a) Time to first token"),
        ("tpot_ms", "TPOT (ms)", 1, "(b) Time per output token"),
        ("latency_ms", "Latency (s)", 1000, "(c) Request latency"),
    ]):
        bars(fig, 37 + i * 218, 175, unit, caption, ["P50", "P95", "P99"],
             [values(f"{field}_p{p}", divisor) for p in (50, 95, 99)], 10, 2 if i == 0 else 1, True)
    export(fig, "azure-latency", "Azure LMM offline request latency",
           "Per-request percentiles from submission, excluding startup. TPOT excludes single-token outputs.")


if __name__ == "__main__":
    main()
