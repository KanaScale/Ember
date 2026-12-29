"""Render the conceptual Ember GPU memory layout as PDF, SVG and PNG.

Run with python -B figures/resource-layout/render.py.
Widths are schematic. Separate storage boxes denote resource classes, with
no placement assumptions between them. The expanded weight slot follows
ember/weights/weight_layout.py and ember/resources/resource_runtime.py.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'weight-transfer'))
from build import Figure, INK, NOTE, LINE, BLUE, TEAL, PALETTE

STEM = 'ember-resource-layout'
TITLE = 'Ember GPU memory layout'
DESCRIPTION = ('SAVE records each tensor view and its byte offset within a storage slot. '
               'LOAD binds the view at the slot base plus that offset. The expanded '
               'weight slot illustrates how the offset of weight B includes weight A '
               'and alignment padding. Widths are schematic.')


def arrow(f, x, y, end):
    f.line(x, y, end-4, y, NOTE, 1)
    f.path([('M', end-5, y-2.5), ('L', end, y), ('L', end-5, y+2.5), ('Z',)],
           NOTE, fill=True)


def padding(f, left, top, width, height):
    """Clip diagonal hatch segments to the padding range in both vector formats."""
    f.rect(left, top, width, height, '#F2F5F7')
    for k in range(3, width+height, 4):
        a, b = max(0, k-height), min(k, width)
        f.line(left+a, top+k-a, left+b, top+k-b, '#8296A6', .65)
    f.path([('M', left, top), ('L', left+width, top),
            ('L', left+width, top+height), ('L', left, top+height), ('Z',)],
           NOTE, .65)


def header(f):
    f.svg.append('<g id="layout-contract">')
    f.text(8, 16, TITLE, 13, INK, True, 'start')
    padding(f, 417, 7, 14, 9)
    f.text(516, 15.2, 'Alignment padding', 9.45, NOTE, False, 'end')
    f.line(8, 24, 516, 24, NOTE, .95)

    f.text(8, 40, 'SAVE', 10.5, BLUE, True, 'start')
    f.text(8, 53, 'Assign aligned byte ranges', 9.55, INK, False, 'start')
    arrow(f, 139, 44, 168)
    f.rect(175, 30, 174, 29, '#F0F4F7', '#94A9B9', .7)
    f.text(262, 41, 'Archived layout', 9.8, INK, True)
    f.text(262, 53, 'Slot, byte offset, shape, data type', 9.25, NOTE)
    arrow(f, 356, 44, 385)
    f.text(394, 40, 'LOAD', 10.5, TEAL, True, 'start')
    f.text(394, 53, 'Bind views at base + offset', 9.55, INK, False, 'start')
    f.line(8, 65, 516, 65, LINE, .8)
    f.svg.append('</g>')


def dimension(f, x, end, y, label, color):
    f.line(x, y, end, y, color, .75)
    for edge, sign in ((x, 1), (end, -1)):
        f.path([('M', edge, y), ('L', edge+sign*4, y-1.9),
                ('L', edge+sign*4, y+1.9), ('Z',)], color, fill=True)
    f.text((x+end)/2, y-4.5, label, 9.4, color, True)


def layout(f):
    f.svg.append('<g id="gpu-storage">')
    left, mid, last, right = 99, 240, 409, 516
    top, height = 145, 30
    # Device buffers are distinct from the pinned host slots used for H2D.
    roots = [(left, 188, 'KV cache'), (198, 316, 'Weights'),
             (326, 391, 'Activations'), (397, 462, 'Workspace'),
             (468, right, 'Buffers')]

    # The zoom connects only the weight slot to its byte ranges.
    lo, hi, _ = roots[1]
    f.path([('M', lo, 99), ('L', hi, 99), ('L', hi, 103), ('L', right, 115),
            ('L', right, top), ('L', left, top), ('L', left, 115), ('L', lo, 103),
            ('Z',)], '#F2F7FB', fill=True)
    for start, end in ((lo, left), (hi, right)):
        f.path([('M', start, 99), ('L', start, 103), ('L', end, 115)], '#86A8C1', .8)
    f.text(8, 90, 'GPU storage', 10.15, INK, True, 'start')
    for start, end, label in roots:
        selected = label == 'Weights'
        color, fill = PALETTE[0] if selected else (NOTE, '#F0F4F7')
        f.rect(start, 74, end-start, 25, fill, color if selected else '#94A9B9',
               1.1 if selected else .7)
        f.text((start+end)/2, 90, label, 10.25, color, True)
    f.svg.append('</g>')

    f.svg.append('<g id="weight-slot">')
    f.text(8, top+18.5, 'Weight slot', 10.15, INK, True, 'start')
    for x in (left, mid, last-11):
        f.line(x, top-15.5, x, top, NOTE, .7)
    dimension(f, left, mid, top-12, 'Byte offset of B', BLUE)
    dimension(f, mid, last-11, top-12, 'Size of B', TEAL)
    for x, end, label in [(left, mid-11, 'A'), (mid, last-11, 'B'), (last, right, 'C')]:
        color, fill = PALETTE[1 if label == 'B' else 0]
        f.rect(x, top, end-x, height, fill, color, .9)
        f.text((x+end)/2, top+18.6, 'Weight '+label, 10.8, color, True)
    for edge in (mid, last):
        padding(f, edge-11, top, 11, height)
    f.svg.append('</g>')

    f.svg.append('<g id="tensor-addresses">')
    f.text(8, top+height+19, 'GPU address', 10.15, INK, True, 'start')
    for x, label, color in ((left, 'Base', BLUE), (mid, 'Base + offset of B', TEAL),
                            (last, 'Base + offset of C', BLUE)):
        f.line(x, top+height, x, top+height+7, color, .9)
        f.text(x, top+height+19, label, 9.8, color, True)
    f.svg.append('</g>')


if __name__ == '__main__':
    fig = Figure(stem=STEM, height=203, title=TITLE, desc=DESCRIPTION)
    header(fig)
    layout(fig)
    fig.save(HERE)
