"""Render the weight transfer figure with ReportLab and pdftoppm (no GPU)."""
from html import escape
from pathlib import Path
import os
import subprocess
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from ember.weights.weight_transfer import SLOT_BYTES, compile_reads

MIB = 1 << 20
STEM = 'weight-transfer-plan'
PDF = ROOT / 'output' / 'pdf' / (STEM + '.pdf')
W, H = 524, 211
INK, NOTE, LINE = '#142939', '#364E5D', '#B7C8D3'
BLUE, TEAL = '#20598D', '#006B64'
WHITE = '#FFFFFF'
PALETTE = [(BLUE, '#D4E8FB'), (TEAL, '#C6EBE3'), ('#984819', '#FBE1C3')]


def example():
    # Flat reads at distinct file offsets. The GPU offsets are relative to
    # the start of this example. The diagram shows one of the two host slots.
    spans = [(0, 20, 0, 12), (20, 32, 1, 6), (52, 12, 2, 30)]
    ranges = [(dst*MIB, n*MIB, 1, 1, file, offset*MIB, 0, 0)
              for dst, n, file, offset in spans]
    plan = compile_reads(ranges, SLOT_BYTES)
    rows = [(r[0]//MIB, r[1]//MIB, r[-1]//MIB) for r in plan]
    assert rows == [(0, 20, 0), (20, 32, 0), (52, 12, 64)]
    return rows


def register_fonts():
    for folder, regular, bold in [
        (Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts', 'arial.ttf', 'arialbd.ttf'),
        (Path('/usr/share/fonts/truetype/liberation2'), 'LiberationSans-Regular.ttf', 'LiberationSans-Bold.ttf'),
        (Path('/usr/share/fonts/truetype/liberation'), 'LiberationSans-Regular.ttf', 'LiberationSans-Bold.ttf'),
        (Path('/System/Library/Fonts/Supplemental'), 'Arial.ttf', 'Arial Bold.ttf'),
    ]:
        if (folder/regular).exists() and (folder/bold).exists():
            for key, face in [('R', regular), ('B', bold)]:
                pdfmetrics.registerFont(TTFont(key, str(folder/face)))
            return
    raise RuntimeError('Install Arial or Liberation Sans to build the figure.')


class Figure:
    def __init__(self, *, stem=STEM, height=H, title='Ember weight transfer plan', desc=None):
        register_fonts()
        self.stem, self.h = stem, height
        self.pdf = PDF.with_name(stem+'.pdf')
        self.pdf.parent.mkdir(parents=True, exist_ok=True)
        self.c = Canvas(str(self.pdf), pagesize=(W, height), invariant=1, initialFontName='R')
        desc = desc or ('SAVE groups weight ranges by GPU destination. At LOAD, the CPU reads '
                '20, 32 and 12 MiB from separate checkpoint files into adjacent regions '
                'of one pinned host buffer. One 64 MiB copy fills the GPU weight range.')
        self.c.setTitle(title)
        self.c.setSubject(desc)
        self.c.setAuthor('Ember')
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{height}pt" '
            f'viewBox="0 0 {W} {height}" font-family="Arial, Liberation Sans, sans-serif" '
            'role="img" aria-labelledby="title desc">',
            f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
        ]
        self.rect(0, 0, W, height, WHITE)

    def text(self, x, y, s, size=9.4, color=INK, bold=False, align='middle'):
        font = 'B' if bold else 'R'
        width = pdfmetrics.stringWidth(s, font, size)
        left = x - width * {'start': 0, 'middle': .5, 'end': 1}[align]
        assert left >= 0 and left + width < W and size <= y < self.h, s
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(left, self.h-y, s)
        self.svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                        f'font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke=None, sw=.75):
        self.c.setFillColor(HexColor(fill))
        self.c.setLineWidth(sw)
        if stroke:
            self.c.setStrokeColor(HexColor(stroke))
        self.c.rect(x, self.h-y-h, w, h, fill=1, stroke=int(bool(stroke)))
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" '
                        f'stroke="{stroke or "none"}" stroke-width="{sw}"/>')

    def path(self, points, color=NOTE, sw=.85, fill=False):
        p = self.c.beginPath()
        commands = []
        for part in points:
            op, args = part[0], part[1:]
            coords = [self.h-v if i%2 else v for i,v in enumerate(args)]
            {'M': p.moveTo, 'L': p.lineTo, 'C': p.curveTo, 'Z': p.close}[op](*coords)
            commands.append(op + ' '.join(f'{n:g}' for n in args))
        self.c.setLineWidth(sw)
        self.c.setStrokeColor(HexColor(color))
        self.c.setFillColor(HexColor(color))
        self.c.drawPath(p, fill=int(fill), stroke=int(not fill))
        d = ' '.join(commands)
        self.svg.append(f'<path d="{d}" fill="{color if fill else "none"}" '
                        f'stroke="{"none" if fill else color}" stroke-width="{sw}"/>')

    def line(self, x, y, x2, y2, color=LINE, sw=.65):
        self.path([('M',x,y),('L',x2,y2)], color, sw)

    def tip(self, x, y, color, w=5, h=5):
        self.path([('M',x-w/2,y-h),('L',x,y),('L',x+w/2,y-h),('Z',)], color, fill=True)

    def save(self, directory=HERE):
        self.c.showPage()
        self.c.save()
        (directory/(self.stem+'.svg')).write_text('\n'.join(self.svg+['</svg>'])+'\n', encoding='utf-8')
        subprocess.run(['pdftoppm', '-singlefile', '-png', '-r', '360', str(self.pdf),
                        str(directory/self.stem)], check=True)


def save_panel(f, rows):
    f.svg.append('<g id="save">')
    f.text(7, 15, '(a)  SAVE', 11.4, BLUE, True, 'start')
    f.text(68, 15, 'Plan weight transfers', 10.6, INK, True, 'start')
    f.line(7, 22, 192, 22, LINE, .8)
    for x, label in [(49, 'Weight index'), (150, 'GPU layout')]:
        f.rect(x-41.5, 32, 83, 21, '#EAF3FC', BLUE)
        f.text(x, 45.8, label, 9.55, BLUE, True)
        f.line(x, 53.5, x, 60, NOTE, .9)
    f.line(48.55, 60, 150.45, 60, NOTE, .9)
    f.line(99.5, 60, 99.5, 65, NOTE, .9)
    f.tip(99.5, 69, NOTE)
    f.text(99.5, 80, 'Per-rank transfer plan (MiB)', 9.6, INK, True)
    xs = [25, 63, 111, 167]
    f.line(7, 86.5, 192, 86.5, NOTE, .85)
    for x, title in zip(xs, ['Range', 'Size', 'GPU offset', 'H2D copy']):
        f.text(x, 98, title, 8.6, NOTE, True)
    f.line(7, 103, 192, 103)
    for i, (offset, count, copy) in enumerate(rows):
        ink, tint = PALETTE[i]
        y = 113 + 20*i
        f.rect(13, y-6.3, 24, 12.6, tint, ink, .65)
        f.text(xs[0], y+3.25, 'ABC'[i], 9.2, ink, True)
        f.text(xs[1], y+3.25, str(count), 9.5)
        f.text(xs[2], y+3.25, str(offset), 9.5)
        if copy:
            f.rect(144, y-9.5, 48, 19, '#E5EDF4')
        f.text(xs[3], y+3.25, str(copy), 10 if copy else 9.5, INK if copy else NOTE, bool(copy))
        if i < 2:
            f.line(7, y+10, 192, y+10, '#D2DCE4', .5)
    f.line(7, 163, 192, 163, NOTE, .85)
    f.text(7, 181, 'Group contiguous GPU ranges that fit', 9.45, NOTE, False, 'start')
    f.text(7, 194, 'in one 64 MiB host buffer.', 9.45, NOTE, False, 'start')
    f.svg.append('</g>')


def load_panel(f, rows):
    f.svg.append('<g id="load">')
    f.text(215, 15, '(b)  LOAD', 11.4, TEAL, True, 'start')
    f.text(281, 15, 'Three checkpoint files, one GPU copy', 10.6, INK, True, 'start')
    f.line(215, 22, 517, 22, LINE, .8)
    x0, scale = 288, 3.375
    # Show an excerpt of each file at the same scale as the memory bars.
    for i, (offset, count, _) in enumerate(rows):
        color, tint = PALETTE[i]
        x, w, left = [(215, 90, 7), (315, 126, 11.5), (451, 66, 12.5)][i]
        span = count*scale
        f.text(x+w/2, 40, f'File {i+1}', 9.65, NOTE, True)
        f.rect(x, 46, w, 19, '#E6ECF1', '#8497A6', .65)
        f.rect(x+left, 46, span, 19, tint, color, .95)
        src = x+left+span/2
        dst = x0+scale*(offset+count/2)
        f.text(src, 59, 'ABC'[i], 10.25, color, True)
        f.path([('M',src,65.5), ('C',src,81.5,dst,76,dst,92.5)], color, 1.55)
        f.tip(dst, 98, color, 6, 6.5)
    f.text(215, 88, 'CPU reads', 9.2, NOTE, False, 'start')
    f.text(215, 109, 'Pinned host', 9.45, INK, True, 'start')
    f.text(215, 120.5, 'buffer', 9.45, INK, True, 'start')
    f.text(215, 170, 'GPU', 9.45, INK, True, 'start')
    f.text(215, 181.5, 'weights', 9.45, INK, True, 'start')
    for i, (offset, count, _) in enumerate(rows):
        color, tint = PALETTE[i]
        x, w = x0+offset*scale, count*scale
        f.rect(x, 100, w, 26, tint, color, .9)
        f.text(x+w/2, 111.5, 'ABC'[i], 10, color, True)
        f.text(x+w/2, 122, f'{count} MiB', 8.7, color)
        f.rect(x, 161, w, 26, tint, color, .9)
        f.text(x+w/2, 177.5, 'ABC'[i], 10.5, color, True)
    f.path([('M',x0,129),('L',x0,133),('L',504,133),('L',504,129)], INK, 1)
    f.line(396, 133, 396, 152, INK, 2.35)
    f.tip(396, 159, INK, 9.5, 8)
    f.text(386, 150, 'One 64 MiB H2D copy', 9.7, INK, True, 'end')
    f.text(406, 150, 'cudaMemcpyAsync', 9.3, NOTE, False, 'start')
    f.text(215, 202, 'Offset (MiB)', 8.8, NOTE, False, 'start')
    for offset in [r[0] for r in rows] + [rows[-1][-1]]:
        x = x0+scale*offset
        f.line(x, 187.6, x, 191.5, NOTE, .7)
        f.text(x, 202, str(offset), 9, NOTE)
    f.svg.append('</g>')


if __name__ == '__main__':
    rows = example()
    fig = Figure()
    save_panel(fig, rows)
    fig.line(203.5, 5, 203.5, 204, LINE, .75)
    load_panel(fig, rows)
    fig.save()
