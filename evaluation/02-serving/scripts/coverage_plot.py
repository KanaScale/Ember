"""Plot the fraction of requests that fit each context. Reads CPU statistics only."""
from html import escape

import pandas as pd

from datasets import DATA, ROOT
from workloads import LABELS

cov = pd.read_csv(DATA / "sources/coverage.csv").set_index(["trace", "context"])
fig = ROOT / "figures/workloads"
fig.mkdir(parents=True, exist_ok=True)
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 444" width="1060" height="444" role="img" aria-labelledby="title desc">',
       '<title id="title">Context coverage of six production traces</title>',
       '<desc id="desc">Share of requests with positive input and output whose combined length fits the stated token budget. Numeric columns are cumulative. The final column counts overlength requests.</desc>',
       '<rect width="1060" height="444" fill="white"/>',
       '<g font-family="Inter, Segoe UI, Arial, sans-serif" fill="#172d40" font-variant="tabular-nums">']


def rect(x, y, w, h, fill):
    svg.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"/>')


def label(x, y, value, size=15, bold=400, anchor="start", fill="#172d40"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{fill}">{escape(value)}</text>')


label(26, 35, "How much of each trace fits the context budget?", 24, 650)
label(26, 62, "Input + output tokens per request   /   Positive lengths only   /   No truncation", 15, fill="#435971")
colors = ("#18598B", "#80C6B6", "#E18244")
for x, name, color in zip((26, 209, 425), ("1–4,096 tokens", "4,097–40,960 tokens", "Over 40,960 tokens"), colors):
    rect(x, 83, 15, 15, color)
    label(x+23, 96, name, 14)
label(26, 134, "Trace", 14, 600)
label(274, 134, "Share of requests", 14, 600)
for x, title in zip((773, 895, 1032), ("≤ 4,096", "≤ 40,960", "Over 40,960 (n)")):
    label(x, 134, title, 14, 600, "end")
for i, trace in enumerate(t for t in LABELS if t != "synthetic"):
    y = 147 + i*44
    rect(26, y, 1006, 1, "#dce4eb")
    label(26, y+28, LABELS[trace], 15, 500)
    short, long, total = [int(cov.loc[(trace, key), "requests"]) for key in ("4096", "40960", "all")]
    start = 274
    for count, color in zip((short, long-short, total-long), colors):
        width = 396*count/total
        rect(start, y+13, width, 19, color)
        start += width
    for x, k in ((773, short), (895, long)):
        label(x, y+28, f"{100*k/total:.2f}%", 15, 600, "end")
    label(1032, y+28, f"{total-long:,}", 15, 500, "end")
rect(26, 411, 1006, 1, "#dce4eb")
label(26, 433, "Coverage is computed from metadata. It does not establish engine support for a given context length.", 13, fill="#435971")
svg.append("</g></svg>")
(fig / "context-coverage.svg").write_text("\n".join(svg) + "\n", encoding="utf8", newline="\n")
