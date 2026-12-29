"""Render the dense TP execution image diagram with the Ember figure styles.

Run python -B figures/execution-image/render.py. The two references are a
schematic excerpt of compile_image in ember/execution/image.py. Stack in
ember/execution/image_ops.py binds a transposed QKV weight and an output
buffer, then calls mm with out=qkv[:rows]. No checkpoint or GPU is needed.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'weight-transfer'))
from build import Figure, INK, NOTE, LINE, BLUE, TEAL, PALETTE, WHITE

TITLE = 'Ember execution image'
DESC = ('SAVE records the ordered decoder blocks and their named references in a '
        'per-rank execution image. The resource layout describes tensor placement. '
        'At LOAD, BoundImage resolves the names to GPU views without rebuilding '
        'the model hierarchy. For a QKV projection, X is the normalized input, W is its '
        'weight and Y is the activation buffer that receives the result.')
PAPER = '#F2F5F8'
BORDER = '#90A6B6'


def arrow(f, x, end, y, color=NOTE):
    f.line(x, y, end-3.8, y, color, 1)
    f.path([('M', end-5, y-2.55), ('L', end, y), ('L', end-5, y+2.55),
            ('Z',)], color, fill=True)


def header(f):
    f.text(8, 16, TITLE, 13, INK, True, 'start')
    for x, name, (color, tint) in zip((373, 432), ('Weight', 'Activation buffer'), PALETTE):
        f.rect(x, 8, 11, 8, tint, color, .8)
        f.text(x+15, 15.5, name, 9.5, NOTE, False, 'start')
    f.line(8, 24, 516, 24, NOTE, .95)


def save(f):
    f.svg.append('<g id="save-model-shard">')
    f.text(8, 41, 'SAVE', 10.6, BLUE, True, 'start')
    f.text(48, 41, 'Record the structure of a model shard', 10.6, INK, True, 'start')
    f.text(294, 41, 'Per-rank archive', 10.6, INK, True, 'start')
    # The offset outlines denote a sequence of decoder modules.
    for shift in (6, 3):
        f.rect(91+shift, 69-shift, 81, 25, WHITE, BORDER, .72)
    for x, width, label in ((8, 65, 'Embedding'), (91, 81, 'Decoder blocks'),
                            (195, 71, 'Norm + head')):
        f.rect(x, 69, width, 25, PAPER, BORDER, .75)
        f.text(x+width/2, 84.8, label, 9.45, INK, True)
    arrow(f, 75, 89, 81.5)
    arrow(f, 180, 193, 81.5)
    f.line(266, 81.5, 278, 81.5, NOTE, 1)
    f.line(278, 62, 278, 101, NOTE, 1)
    for center, key, heading, details in (
            (62, 'image', 'Execution image', 'Block order, weight names and buffer names'),
            (101, 'layout', 'Resource layout', 'Storage slots, byte offsets, shapes and data types')):
        f.svg.append(f'<g id="archive-{key}">')
        arrow(f, 278, 292, center)
        f.rect(294, center-15, 222, 30, PAPER, BORDER, .75)
        f.text(303, center-2.7, heading, 10, INK, True, 'start')
        f.text(303, center+9.2, details, 9.05, NOTE, False, 'start')
        f.svg.append('</g>')
    f.svg.append('</g>')
    f.line(8, 125, 516, 125, LINE, .8)


def reference(f, y, name, symbol, start, end, colors):
    """Trace one archived operand through its storage slot to the bound call."""
    color, tint = colors
    f.svg.append(f'<g id="bind-{symbol}">')
    f.rect(8, y-12, 111, 24, tint, color, .8)
    f.text(63.5, y+3.4, name, 9.8, color, True)
    arrow(f, 124, 147, y, color)
    f.rect(151, y-12, 191, 24, PAPER, BORDER, .75)
    f.rect(start, y-12, end-start, 24, tint, color, 1)
    f.text((start+end)/2, y+3.5, 'View '+symbol, 10, color, True)
    arrow(f, 347, 370, y, color)
    f.svg.append('</g>')


def load(f):
    f.svg.append('<g id="load-bindings">')
    f.text(8, 142, 'LOAD', 10.6, TEAL, True, 'start')
    f.text(48, 142, 'Bind tensor views without rebuilding the model hierarchy',
           10.6, INK, True, 'start')
    for x, label in ((63.5, 'Names in the image'), (246.5, 'GPU views from the resource layout'),
                     (445, 'BoundImage')):
        f.text(x, 161, label, 9.9, NOTE, True)
    reference(f, 181, 'QKV weight name', 'W', 200, 287, PALETTE[0])
    reference(f, 217, 'Output buffer name', 'Y', 151, 214, PALETTE[1])

    f.svg.append('<g id="bound-projection">')
    f.rect(374, 169, 142, 60, WHITE, NOTE, .9)
    f.text(445, 183, 'QKV projection', 10.25, INK, True)
    # Y is the output view supplied to mm, and W is stored untransposed.
    f.text(417, 206, 'Y', 15, TEAL, True)
    f.text(433, 206, '=', 14, INK)
    f.text(449, 206, 'X', 15, INK, True)
    f.text(464, 206, 'W', 15, BLUE, True)
    f.text(474, 199, 'T', 8.7, BLUE, True)
    f.text(445, 222, 'X is the normalized input', 9.15, NOTE)
    f.svg.append('</g>')
    f.text(246.5, 244, 'View address = slot base + byte offset', 9.35, NOTE)
    f.svg.append('</g>')


if __name__ == '__main__':
    fig = Figure(stem='ember-execution-image', height=252, title=TITLE, desc=DESC)
    header(fig)
    save(fig)
    load(fig)
    fig.save(HERE)
